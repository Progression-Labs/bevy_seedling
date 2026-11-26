//! Components that abstract over different backends.

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_log::{debug, info, warn};
use bevy_platform::time::Instant;
use core::{fmt::Display, num::NonZeroU32, time::Duration};
use firewheel::FirewheelContext;

use crate::{
    context::{AudioContext, SampleRate, StreamRestartEvent, StreamStartEvent},
    prelude::SeedlingStartupSystems,
    resource_changed_without_insert,
};

#[cfg(feature = "cpal")]
pub mod cpal;

#[cfg(feature = "rtaudio")]
pub mod rtaudio;

#[cfg(feature = "web_audio")]
pub mod web_audio;

#[cfg(any(feature = "profiling", test))]
pub mod mock;

/// A [`Resource`] containing the audio context's stream configuration.
///
/// Mutating this resource will cause the audio stream to stop
/// and restart, applying the latest changes.
#[derive(Resource, Debug, Default)]
#[cfg_attr(feature = "reflect", derive(bevy_reflect::Reflect))]
pub struct AudioStreamConfig<C>(pub C);

/// When triggered globally, this attempts to automatically
/// restart the audio stream.
///
/// If the current devices are no longer available, this will
/// attempt to select the default input and output.
#[derive(Event, Debug)]
#[cfg_attr(feature = "reflect", derive(bevy_reflect::Reflect))]
pub struct RestartAudioStream;

/// Bookkeeping that should be called following stream initialization.
///
/// For example, once a backend has initialized a stream and knows
/// the active sample rate, it can finish startup bookkeeping.
/// ```
/// # use bevy::prelude::*;
/// # use bevy_seedling::context::SampleRate;
/// # use bevy_seedling::platform::initialize_stream;
/// # use std::num::NonZeroU32;
/// fn start_stream(commands: Commands) {
///     let sample_rate = SampleRate::new(NonZeroU32::new(48000).unwrap());
///     initialize_stream(sample_rate, commands);
/// }
/// ```
pub fn initialize_stream(sample_rate: SampleRate, mut commands: Commands) {
    let raw_sample_rate = sample_rate.get();
    commands.insert_resource(sample_rate.clone());
    commands.trigger(StreamStartEvent {
        sample_rate: raw_sample_rate,
    });
}

/// The sample rate a graph runs at while no stream could be started and its configuration names
/// none: the common rate of output devices.
pub(crate) const DEFAULT_SILENT_RATE: NonZeroU32 = NonZeroU32::new(48_000).unwrap();

/// A backend's stream as the start, restart and retry systems build it.
///
/// [`add_stream_lifecycle`] gives a backend those systems, so every backend survives a stream
/// that cannot be built the same way: see [`StreamOutage`].
pub(crate) trait StreamBackend: 'static {
    /// The backend's [`AudioStreamConfig`] contents.
    type Config: Clone + Send + Sync + 'static;
    /// The stream, kept in the audio context's store while it plays.
    type Stream: 'static;
    /// Why a stream could not be built.
    type Error: Display + Send + 'static;

    /// Build and start a stream on `context`, returning it with its sample rate.
    fn build(
        context: &mut FirewheelContext,
        config: Self::Config,
    ) -> Result<(Self::Stream, NonZeroU32), Self::Error>;

    /// The sample rate the graph runs at while no stream could be started: the configured one
    /// if there is one. The stream that is eventually built says its own rate, and the restart
    /// event carries the change.
    fn silent_rate(config: &Self::Config) -> NonZeroU32;

    /// The devices a configuration names, which a failure is remembered by: see
    /// [`StreamOutage`].
    type Devices: PartialEq + Send + Sync + 'static;

    /// The devices `config` names.
    fn devices(config: &Self::Config) -> Self::Devices;

    /// `config` with its named devices given up one side at a time, nearest first: the input on
    /// the default keeping the named output, then everything on the default. Empty when it names
    /// no device (or the backend has none to name). A stream that cannot be built as configured
    /// is built from the first of these that builds before the app goes silent.
    fn fallbacks(config: &Self::Config) -> Vec<Self::Config>;
}

/// Audio that is silent because its stream could not be started or restarted.
///
/// A stream that cannot be built on the devices its configuration names (a device that is there
/// and gives no configuration, one unplugged under a restart), or that stops within
/// [`StreamOutage::FIRST_RETRY`] of being built on them (an exclusive device another program
/// holds), is built on its fallbacks instead ([`StreamBackend::fallbacks`]: a microphone that
/// will not open gives up the microphone, not the named output), which is logged as a warning
/// once per reason ([`StreamOutage::default_device_reason`]). The devices given up are remembered:
/// a restart whose configuration names them again (the microphone opened, a rate changed) goes
/// straight to the fallbacks rather than paying for a build that fails, and only a
/// [`RestartAudioStream`] tries them again. Nothing tries them on a timer, since each try drops the
/// playing stream for a moment. Only when no fallback builds either is there an outage.
///
/// A stream that cannot be built at all (the output device went away, the sound server is down:
/// "PulseAudio disconnected") leaves the app running without sound rather than failing the
/// system that built it, which Bevy's default error handler turns into a panic. The failure is
/// logged once as a warning, later failures at debug (a backend may log its own attempt: cpal's
/// "Attempting to start CPAL audio stream..." comes with every retry), and the stream is built
/// again after [`StreamOutage::FIRST_RETRY`], each further failure doubling the wait up to
/// [`StreamOutage::MAX_RETRY`]. A build enumerates the host's devices on the main thread (a
/// frame's hitch), so a sound server that stays down costs one every half minute, not one a
/// frame. A stream that stops again within [`StreamOutage::FIRST_RETRY`] of being built counts
/// as one more failure, so a device that fails as soon as it opens backs off the same way. A
/// stream back up is logged at info.
///
/// While silent, [`SeedlingSystems::Queue`] and [`SeedlingSystems::Flush`] do not run: nothing
/// would process the events, and Firewheel would keep them until a stream took them. Parameter
/// changes wait in the components' diff baselines and go out as one diff when the stream is
/// back, and [`PreStreamRestartEvent`][crate::context::PreStreamRestartEvent] is not sent for
/// the retries (the snapshot taken when the stream was lost stands).
///
/// [`SeedlingSystems::Queue`]: crate::SeedlingSystems::Queue
/// [`SeedlingSystems::Flush`]: crate::SeedlingSystems::Flush
#[derive(Resource, Debug, Default)]
pub struct StreamOutage {
    outage: Option<Outage>,
    /// When the playing stream was built, and how many failures came before it.
    built: Option<(Instant, u32)>,
    /// Why the playing stream is on the default device rather than the configured one.
    on_default: Option<String>,
    /// The last reason warned of, kept through outages so a reason is warned of once.
    warned: Option<String>,
}

/// The devices a configuration named that were given up, and why (see [`StreamOutage`]).
#[derive(Resource)]
struct GivenUp<D>(Option<(D, String)>);

impl<D> Default for GivenUp<D> {
    fn default() -> Self {
        Self(None)
    }
}

#[derive(Debug)]
struct Outage {
    failures: u32,
    retry_at: Instant,
}

impl StreamOutage {
    /// The wait before the first retry, and how long a stream must play to end an outage.
    pub const FIRST_RETRY: Duration = Duration::from_secs(1);
    /// The longest wait between retries.
    pub const MAX_RETRY: Duration = Duration::from_secs(30);

    /// Whether audio is silent for want of a stream.
    pub fn is_silent(&self) -> bool {
        self.outage.is_some()
    }

    /// Why the playing stream is on the host's default devices instead of those its
    /// configuration names: the error the named devices gave. `None` while the configured
    /// devices play, and while silent.
    pub fn default_device_reason(&self) -> Option<&str> {
        self.on_default.as_deref()
    }

    /// How many failures in a row the outage has seen (0 while a stream plays).
    pub fn failures(&self) -> u32 {
        self.outage.as_ref().map_or(0, |outage| outage.failures)
    }

    /// The wait after the `failures`th failure in a row.
    fn wait(failures: u32) -> Duration {
        Self::FIRST_RETRY
            .saturating_mul(1 << failures.saturating_sub(1).min(16))
            .min(Self::MAX_RETRY)
    }

    /// The failures before the playing stream, if it was built too recently to have ended them.
    fn recent_failures(&self) -> Option<u32> {
        self.built
            .filter(|(at, _)| at.elapsed() < Self::FIRST_RETRY)
            .map(|(_, failures)| failures)
    }

    fn failed(&mut self, error: &dyn Display) {
        let before = match &self.outage {
            Some(outage) => outage.failures,
            None => self.recent_failures().unwrap_or(0),
        };
        let failures = before + 1;
        let wait = Self::wait(failures);
        if failures == 1 {
            warn!(
                "audio stream unavailable: {error}; audio is silent until it can be built, \
                 retrying from {:?} to every {:?}",
                Self::FIRST_RETRY,
                Self::MAX_RETRY,
            );
        } else {
            debug!("audio stream still unavailable ({failures} tries): {error}; next in {wait:?}");
        }
        self.outage = Some(Outage {
            failures,
            retry_at: Instant::now() + wait,
        });
        self.built = None;
        self.on_default = None;
    }

    /// A stream was built: on the configured device, or (`on_default`, the configured device's
    /// error) on the default one.
    fn built(&mut self, on_default: Option<String>) {
        let failures = self.outage.take().map_or(0, |outage| outage.failures);
        if failures > 0 {
            info!("audio stream built after {failures} failed tries; audio is back");
        }
        match (&self.warned, &on_default) {
            (was, Some(reason)) if was.as_ref() != Some(reason) => {
                warn!(
                    "audio device unavailable: {reason}; playing on the default device until a \
                     RestartAudioStream tries the configured one again"
                );
                self.warned = Some(reason.clone());
            }
            (Some(_), None) => {
                info!("the configured audio device opened; audio is back on it");
                self.warned = None;
            }
            _ => {}
        }
        self.on_default = on_default;
        self.built = Some((Instant::now(), failures));
    }

    fn due(&self) -> bool {
        self.outage
            .as_ref()
            .is_some_and(|outage| Instant::now() >= outage.retry_at)
    }
}

/// A run condition: a stream is playing (no [`StreamOutage`], or not silent).
pub fn stream_playing(outage: Option<Res<StreamOutage>>) -> bool {
    outage.is_none_or(|outage| !outage.is_silent())
}

/// Give a backend its stream's start (in [`PostStartup`]), its restart (in [`PostUpdate`], when
/// [`AudioStreamConfig`] changes or [`RestartAudioStream`] is triggered) and its retries while
/// silent ([`StreamOutage`]).
pub(crate) fn add_stream_lifecycle<B: StreamBackend>(app: &mut App) {
    use crate::SeedlingSystems;

    app.init_resource::<StreamOutage>()
        .init_resource::<GivenUp<B::Devices>>()
        .configure_sets(Last, SeedlingSystems::Queue.run_if(stream_playing))
        .configure_sets(Last, SeedlingSystems::Flush.run_if(stream_playing))
        .add_systems(
            PostStartup,
            start_stream::<B>.in_set(SeedlingStartupSystems::StreamInitialization),
        )
        .add_systems(Update, retry_stream::<B::Config>)
        .add_systems(
            PostUpdate,
            (
                crate::context::pre_restart_stream.run_if(stream_playing),
                restart_stream::<B>,
            )
                .chain()
                .run_if(resource_changed_without_insert::<AudioStreamConfig<B::Config>>),
        )
        .add_observer(observe_restart::<B>);
}

/// A stream [`build_stream`] put in the store.
struct Built {
    rate: NonZeroU32,
    /// The configured device's error, when the stream is on the default device instead.
    on_default: Option<String>,
}

/// Replace the stream in `context`'s store with a newly built one: as configured (unless
/// `given_up` holds its devices), else on the first of its fallbacks that builds
/// ([`StreamBackend::fallbacks`]), else leave none and say why.
fn build_stream<B: StreamBackend>(
    context: &mut AudioContext,
    config: &AudioStreamConfig<B::Config>,
    given_up: &mut GivenUp<B::Devices>,
) -> Result<Built, String> {
    let config = config.0.clone();
    let devices = B::devices(&config);
    let fallbacks = B::fallbacks(&config);
    let mut skip = match given_up.0.take() {
        Some((was, reason)) if was == devices && !fallbacks.is_empty() => Some(reason),
        _ => None,
    };
    let built = context.with_store(move |context, store| {
        // drop it like it's hot
        let _ = store.remove::<B::Stream>();

        let reason = match skip.take() {
            Some(reason) => reason,
            None => match B::build(context, config) {
                Ok((stream, rate)) => {
                    store.insert(stream);
                    return Ok((rate, None));
                }
                Err(error) => error.to_string(),
            },
        };
        let mut errors = Vec::new();
        for fallback in fallbacks {
            match B::build(context, fallback) {
                Ok((stream, rate)) => {
                    store.insert(stream);
                    return Ok((rate, Some(reason)));
                }
                Err(error) => errors.push(error.to_string()),
            }
        }
        Err(match errors.is_empty() {
            true => reason,
            false => format!("{reason}; and on the default device: {}", errors.join("; ")),
        })
    });
    match built {
        Ok((rate, on_default)) => {
            given_up.0 = on_default.clone().map(|reason| (devices, reason));
            Ok(Built { rate, on_default })
        }
        // Nothing built: the next try tries everything again.
        Err(error) => Err(error),
    }
}

/// Start the stream. One that cannot be built still starts the graph, at
/// [`StreamBackend::silent_rate`], so the graph's I/O is wired and samples load; the stream the
/// retry builds sends [`StreamRestartEvent`] with its own rate.
fn start_stream<B: StreamBackend>(
    mut context: ResMut<AudioContext>,
    config: Res<AudioStreamConfig<B::Config>>,
    mut outage: ResMut<StreamOutage>,
    mut given_up: ResMut<GivenUp<B::Devices>>,
    commands: Commands,
) {
    let rate = match build_stream::<B>(&mut context, &config, &mut given_up) {
        Ok(built) => {
            outage.built(built.on_default);
            built.rate
        }
        Err(error) => {
            outage.failed(&error);
            B::silent_rate(&config.0)
        }
    };

    initialize_stream(SampleRate::new(rate), commands);
}

fn restart_stream<B: StreamBackend>(
    mut context: ResMut<AudioContext>,
    config: Res<AudioStreamConfig<B::Config>>,
    sample_rate: Res<SampleRate>,
    mut outage: ResMut<StreamOutage>,
    mut given_up: ResMut<GivenUp<B::Devices>>,
    mut commands: Commands,
) {
    match build_stream::<B>(&mut context, &config, &mut given_up) {
        Ok(built) => {
            outage.built(built.on_default);
            let current_rate = built.rate;

            let previous_rate = sample_rate.get();
            sample_rate.set(current_rate);

            commands.trigger(StreamRestartEvent {
                previous_rate,
                current_rate,
            });
        }
        Err(error) => outage.failed(&error),
    }
}

/// Build the stream again once an outage's wait is over.
fn retry_stream<C: Send + Sync + 'static>(
    outage: Res<StreamOutage>,
    mut config: ResMut<AudioStreamConfig<C>>,
) {
    if outage.due() {
        config.set_changed();
    }
}

/// A backend asks for a restart when its stream stops, and so may anyone to try the configured
/// devices again. While silent the retry decides when the stream is built next. A stream that
/// stops within [`StreamOutage::FIRST_RETRY`] of being built on the configured devices gives them
/// up and is built on the fallbacks at once; one that does on the fallbacks (or with none) is one
/// more failure rather than a rebuild this frame.
fn observe_restart<B: StreamBackend>(
    _: On<RestartAudioStream>,
    mut config: ResMut<AudioStreamConfig<B::Config>>,
    mut outage: ResMut<StreamOutage>,
    mut given_up: ResMut<GivenUp<B::Devices>>,
) {
    if outage.is_silent() {
        return;
    }
    const STOPPED: &str = "the stream stopped within a second of starting";
    if outage.recent_failures().is_some() {
        if outage.on_default.is_none() && !B::fallbacks(&config.0).is_empty() {
            given_up.0 = Some((B::devices(&config.0), STOPPED.to_string()));
            config.set_changed();
        } else {
            outage.failed(&STOPPED);
        }
        return;
    }
    given_up.0 = None;
    config.set_changed();
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::prelude::*;
    use bevy::prelude::*;
    use firewheel::{ActivateInfo, processor::FirewheelProcessor};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    };

    /// A backend whose stream builds only while its sound server is up, and on a named device
    /// (output or microphone) only while that device opens too.
    struct Flaky;

    #[derive(Clone, Default)]
    struct SoundServer(Arc<AtomicBool>);

    /// A stream's configuration: the server, the output device and the microphone it names
    /// (`None`: the default one), and a count of the builds tried with it.
    #[derive(Clone, Default)]
    struct Output {
        server: SoundServer,
        device: Option<SoundServer>,
        input: Option<SoundServer>,
        builds: Arc<AtomicU32>,
    }

    const SILENT: NonZeroU32 = NonZeroU32::new(48_000).unwrap();
    const BUILT: NonZeroU32 = NonZeroU32::new(44_100).unwrap();
    /// The named device's rate.
    const DEVICE: NonZeroU32 = NonZeroU32::new(96_000).unwrap();

    impl StreamBackend for Flaky {
        type Config = Output;
        type Stream = FirewheelProcessor;
        type Error = &'static str;

        fn build(
            context: &mut FirewheelContext,
            output: Output,
        ) -> Result<(FirewheelProcessor, NonZeroU32), &'static str> {
            output.builds.fetch_add(1, Ordering::Relaxed);
            if !output.server.0.load(Ordering::Relaxed) {
                return Err("Failed to build audio stream: PulseAudio disconnected");
            }
            if output
                .input
                .as_ref()
                .is_some_and(|input| !input.0.load(Ordering::Relaxed))
            {
                return Err("Failed to get audio input device config: no config");
            }
            let rate = match &output.device {
                Some(device) if !device.0.load(Ordering::Relaxed) => {
                    return Err("Failed to get audio device config: no config");
                }
                Some(_) => DEVICE,
                None => BUILT,
            };
            let processor = context
                .activate(ActivateInfo {
                    sample_rate: rate,
                    max_block_frames: NonZeroU32::new(128).unwrap(),
                    num_stream_in_channels: 2,
                    num_stream_out_channels: 2,
                    input_to_output_latency_seconds: 0.0,
                })
                .unwrap();
            Ok((processor, rate))
        }

        fn silent_rate(_: &Output) -> NonZeroU32 {
            SILENT
        }

        type Devices = (bool, bool);

        fn devices(output: &Output) -> (bool, bool) {
            (output.device.is_some(), output.input.is_some())
        }

        fn fallbacks(output: &Output) -> Vec<Output> {
            let mut fallbacks = Vec::new();
            let mut output = output.clone();
            if output.input.take().is_some() {
                fallbacks.push(output.clone());
            }
            if output.device.take().is_some() {
                fallbacks.push(output);
            }
            fallbacks
        }
    }

    #[derive(Resource, Default)]
    struct Restarts(Vec<(NonZeroU32, NonZeroU32)>);

    fn app(server: &SoundServer) -> App {
        app_on(Output {
            server: server.clone(),
            ..default()
        })
    }

    fn app_on(output: Output) -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            crate::SeedlingCorePlugin,
            TransformPlugin,
        ))
        .insert_resource(AudioGraphTemplate::Empty)
        .insert_resource(AudioStreamConfig(output))
        .init_resource::<Restarts>()
        .add_observer(
            |restart: On<StreamRestartEvent>, mut restarts: ResMut<Restarts>| {
                restarts
                    .0
                    .push((restart.previous_rate, restart.current_rate));
            },
        );
        add_stream_lifecycle::<Flaky>(&mut app);
        app.init_resource::<Flushes>().add_systems(
            Last,
            (|mut flushes: ResMut<Flushes>| flushes.0 += 1).in_set(crate::SeedlingSystems::Flush),
        );
        app.finish();
        app.cleanup();
        app
    }

    fn outage(app: &App) -> &StreamOutage {
        app.world().resource::<StreamOutage>()
    }

    fn rate(app: &App) -> NonZeroU32 {
        app.world().resource::<SampleRate>().get()
    }

    fn retry_now(app: &mut App) {
        app.world_mut()
            .resource_mut::<StreamOutage>()
            .outage
            .as_mut()
            .expect("an outage to retry")
            .retry_at = Instant::now();
    }

    /// Hold the next retry off for as long as the test runs, whatever the clock does.
    fn retry_later(app: &mut App) {
        app.world_mut()
            .resource_mut::<StreamOutage>()
            .outage
            .as_mut()
            .expect("an outage to hold")
            .retry_at = Instant::now() + Duration::from_secs(3600);
    }

    #[derive(Resource, Default)]
    struct Flushes(u32);

    fn flushes(app: &App) -> u32 {
        app.world().resource::<Flushes>().0
    }

    /// Lets the stream built in a test play past [`StreamOutage::FIRST_RETRY`].
    fn age_stream(app: &mut App) {
        let mut outage = app.world_mut().resource_mut::<StreamOutage>();
        let (at, _) = outage.built.as_mut().expect("a playing stream");
        *at -= StreamOutage::FIRST_RETRY;
    }

    /// The sound server going away (#800: "PulseAudio disconnected" under a running game) leaves
    /// the app updating without sound, and a retry once it is back brings the stream back.
    #[test]
    fn a_stream_that_cannot_be_built_leaves_the_app_running_silent() {
        let server = SoundServer::default();
        let mut app = app(&server);

        app.update();
        assert_eq!(outage(&app).failures(), 1, "the start failed and said so");
        assert_eq!(
            rate(&app),
            SILENT,
            "the graph runs at the configured rate meanwhile"
        );
        retry_later(&mut app);

        // What `poll_stream` does on "audio stream stopped": while silent, the retry decides.
        app.world_mut().trigger(RestartAudioStream);
        for _ in 0..10 {
            app.update();
        }
        assert_eq!(outage(&app).failures(), 1, "no rebuild a frame");
        assert_eq!(
            flushes(&app),
            0,
            "nothing is flushed to a context with no stream"
        );

        retry_now(&mut app);
        app.update();
        assert_eq!(outage(&app).failures(), 2, "the retry failed and backs off");
        retry_later(&mut app);
        assert!(app.world().resource::<Restarts>().0.is_empty());

        server.0.store(true, Ordering::Relaxed);
        retry_now(&mut app);
        app.update();
        assert!(!outage(&app).is_silent(), "the retry built the stream");
        assert_eq!(rate(&app), BUILT);
        assert_eq!(app.world().resource::<Restarts>().0, [(SILENT, BUILT)]);
        app.update();
        assert!(flushes(&app) > 0, "events flow again");

        // A playing stream lost, and its restart failing: the panic #800 saw.
        age_stream(&mut app);
        server.0.store(false, Ordering::Relaxed);
        app.world_mut().trigger(RestartAudioStream);
        app.update();
        assert_eq!(outage(&app).failures(), 1, "a new outage, warned anew");
        assert_eq!(rate(&app), BUILT, "the rate stays the last stream's");
        let flushed = flushes(&app);
        for _ in 0..10 {
            app.update();
        }
        assert_eq!(flushes(&app), flushed);
    }

    fn up() -> SoundServer {
        SoundServer(Arc::new(AtomicBool::new(true)))
    }

    /// A named device that is there and will not open (the desk's Audio page stepped to an ALSA
    /// device that gives no config) plays on the default device and says why, the named one is
    /// tried again at each RestartAudioStream, and with the default gone too the app runs silent.
    #[test]
    fn a_device_that_cannot_open_plays_on_the_default() {
        let (server, device) = (up(), SoundServer::default());
        let mut app = app_on(Output {
            server: server.clone(),
            device: Some(device.clone()),
            ..default()
        });
        let reason = |app: &App| outage(app).default_device_reason().map(str::to_owned);
        let restart = |app: &mut App| {
            age_stream(app);
            app.world_mut().trigger(RestartAudioStream);
            app.update();
        };

        app.update();
        assert!(!outage(&app).is_silent(), "the default device plays");
        assert_eq!(rate(&app), BUILT);
        assert_eq!(
            reason(&app).as_deref(),
            Some("Failed to get audio device config: no config")
        );

        restart(&mut app);
        assert!(!outage(&app).is_silent(), "still on the default");
        assert_eq!(rate(&app), BUILT);
        assert!(reason(&app).is_some());

        device.0.store(true, Ordering::Relaxed);
        restart(&mut app);
        assert_eq!(rate(&app), DEVICE, "the named device opens at a restart");
        assert_eq!(reason(&app), None);

        // The named device and the default both gone under a restart: silent, not a panic.
        device.0.store(false, Ordering::Relaxed);
        server.0.store(false, Ordering::Relaxed);
        restart(&mut app);
        assert_eq!(outage(&app).failures(), 1);
        assert_eq!(reason(&app), None, "nothing plays");
        assert_eq!(rate(&app), DEVICE, "the rate stays the last stream's");

        server.0.store(true, Ordering::Relaxed);
        retry_now(&mut app);
        app.update();
        assert!(!outage(&app).is_silent(), "the retry built the default");
        assert_eq!(rate(&app), BUILT);
        assert!(reason(&app).is_some());
    }

    /// A configuration that names the devices given up again (the microphone opened, push to
    /// talk) goes straight to the default rather than paying for a build that fails each time.
    #[test]
    fn a_device_given_up_is_not_built_again_until_asked() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut app = app_on(Output {
            server: up(),
            device: Some(SoundServer::default()),
            builds: builds.clone(),
            ..default()
        });
        app.update();
        assert_eq!(
            builds.load(Ordering::Relaxed),
            2,
            "the named device, then the default"
        );

        for _ in 0..3 {
            age_stream(&mut app);
            app.world_mut()
                .resource_mut::<AudioStreamConfig<Output>>()
                .set_changed();
            app.update();
        }
        assert_eq!(
            builds.load(Ordering::Relaxed),
            5,
            "one build each, on the default"
        );
        assert!(outage(&app).default_device_reason().is_some());

        age_stream(&mut app);
        app.world_mut().trigger(RestartAudioStream);
        app.update();
        assert_eq!(
            builds.load(Ordering::Relaxed),
            7,
            "asked: the named device again"
        );
    }

    /// A named microphone that will not open fails the whole stream; giving it up keeps the
    /// named output rather than the default's.
    #[test]
    fn a_microphone_that_cannot_open_keeps_the_named_output() {
        let mut app = app_on(Output {
            server: up(),
            device: Some(up()),
            input: Some(SoundServer::default()),
            ..default()
        });
        app.update();
        assert!(!outage(&app).is_silent());
        assert_eq!(rate(&app), DEVICE, "still on the named output");
        assert_eq!(
            outage(&app).default_device_reason(),
            Some("Failed to get audio input device config: no config")
        );
    }

    /// A named device that builds and stops at once (an exclusive device another program holds)
    /// is given up for the default at once, not retried on a backoff in silence.
    #[test]
    fn a_named_device_that_stops_as_it_starts_falls_back() {
        let mut app = app_on(Output {
            server: up(),
            device: Some(up()),
            ..default()
        });
        app.update();
        assert_eq!(rate(&app), DEVICE);

        app.world_mut().trigger(RestartAudioStream);
        app.update();
        assert!(!outage(&app).is_silent(), "on the default, not silent");
        assert_eq!(rate(&app), BUILT);
        assert_eq!(
            outage(&app).default_device_reason(),
            Some("the stream stopped within a second of starting")
        );

        app.world_mut().trigger(RestartAudioStream);
        app.update();
        assert_eq!(
            outage(&app).failures(),
            1,
            "the default stopping too is an outage"
        );
        retry_now(&mut app);
        app.update();
        assert_eq!(rate(&app), BUILT, "the retry stays off the device given up");
        assert_eq!(
            outage(&app).warned.as_deref(),
            Some("the stream stopped within a second of starting"),
            "the reason is remembered through the outage, so it is not warned again"
        );
    }

    /// A stream that builds and stops at once (a device that fails as it opens) backs off like
    /// one that will not build, instead of being rebuilt every frame.
    #[test]
    fn a_stream_that_stops_as_it_starts_backs_off() {
        let server = SoundServer(Arc::new(AtomicBool::new(true)));
        let mut app = app(&server);
        app.update();
        assert!(!outage(&app).is_silent());

        let builds = |app: &App| app.world().resource::<Restarts>().0.len();
        for attempt in 1..=3 {
            app.world_mut().trigger(RestartAudioStream);
            app.update();
            assert_eq!(outage(&app).failures(), attempt, "stopped as it started");
            assert_eq!(builds(&app), attempt as usize - 1);
            retry_now(&mut app);
            app.update();
            assert!(!outage(&app).is_silent(), "the retry built it");
            assert_eq!(builds(&app), attempt as usize);
        }
        assert_eq!(
            StreamOutage::wait(outage(&app).recent_failures().unwrap() + 1),
            Duration::from_secs(8),
            "the next stop waits longer"
        );

        age_stream(&mut app);
        app.world_mut().trigger(RestartAudioStream);
        app.update();
        assert!(
            !outage(&app).is_silent(),
            "a stream that played a while restarts at once"
        );
        assert_eq!(builds(&app), 4);
    }

    /// Retries back off from a second to half a minute: a build is a hitch on the main thread.
    #[test]
    fn retries_back_off_to_half_a_minute() {
        let waits: Vec<_> = (1..=7).map(|n| StreamOutage::wait(n).as_secs()).collect();
        assert_eq!(waits, [1, 2, 4, 8, 16, 30, 30]);
        assert_eq!(StreamOutage::wait(u32::MAX), StreamOutage::MAX_RETRY);
    }
}
