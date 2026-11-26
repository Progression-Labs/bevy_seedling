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

    /// `config` on the host's default devices, or `None` when it names no device (it is the
    /// default already, or the backend has no device to name). A stream that cannot be built as
    /// configured is built from this before the app goes silent: see [`StreamOutage`].
    fn default_device(config: &Self::Config) -> Option<Self::Config>;
}

/// Audio that is silent because its stream could not be started or restarted.
///
/// A stream that cannot be built on the device its configuration names (a device that is there
/// and gives no configuration, one unplugged under a restart) is built on the host's default
/// device instead, which is logged once as a warning with the reason
/// ([`StreamOutage::default_device_reason`]); the named device is tried again at each later
/// restart. Only when the default cannot be built either is there an outage.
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

    /// Why the playing stream is on the host's default device instead of the one its
    /// configuration names: the error the named device gave. `None` while the configured device
    /// plays, and while silent.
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
        match (&self.on_default, &on_default) {
            (was, Some(reason)) if was.as_ref() != Some(reason) => warn!(
                "audio device unavailable: {reason}; playing on the default device, and trying \
                 the configured one again at the next restart"
            ),
            (Some(_), None) => info!("the configured audio device opened; audio is back on it"),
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
        .add_observer(observe_restart::<B::Config>);
}

/// A stream [`build_stream`] put in the store.
struct Built {
    rate: NonZeroU32,
    /// The configured device's error, when the stream is on the default device instead.
    on_default: Option<String>,
}

/// Replace the stream in `context`'s store with a newly built one: as configured, else on the
/// default device ([`StreamBackend::default_device`]), else leave none and say why.
fn build_stream<B: StreamBackend>(
    context: &mut AudioContext,
    config: &AudioStreamConfig<B::Config>,
) -> Result<Built, String> {
    let config = config.0.clone();
    context.with_store(move |context, store| {
        // drop it like it's hot
        let _ = store.remove::<B::Stream>();

        let default = B::default_device(&config);
        let (stream, rate, on_default) = match B::build(context, config) {
            Ok((stream, rate)) => (stream, rate, None),
            Err(error) => {
                let Some(default) = default else {
                    return Err(error.to_string());
                };
                match B::build(context, default) {
                    Ok((stream, rate)) => (stream, rate, Some(error.to_string())),
                    Err(default_error) => {
                        return Err(format!(
                            "{error}; and on the default device: {default_error}"
                        ));
                    }
                }
            }
        };
        store.insert(stream);

        Ok(Built { rate, on_default })
    })
}

/// Start the stream. One that cannot be built still starts the graph, at
/// [`StreamBackend::silent_rate`], so the graph's I/O is wired and samples load; the stream the
/// retry builds sends [`StreamRestartEvent`] with its own rate.
fn start_stream<B: StreamBackend>(
    mut context: ResMut<AudioContext>,
    config: Res<AudioStreamConfig<B::Config>>,
    mut outage: ResMut<StreamOutage>,
    commands: Commands,
) {
    let rate = match build_stream::<B>(&mut context, &config) {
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
    mut commands: Commands,
) {
    match build_stream::<B>(&mut context, &config) {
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

/// A backend asks for a restart when its stream stops. While silent the retry decides when the
/// stream is built next, and a stream that stops within [`StreamOutage::FIRST_RETRY`] of being
/// built is one more failure rather than a rebuild this frame.
fn observe_restart<C: Send + Sync + 'static>(
    _: On<RestartAudioStream>,
    mut config: ResMut<AudioStreamConfig<C>>,
    mut outage: ResMut<StreamOutage>,
) {
    if outage.is_silent() {
        return;
    }
    if outage.recent_failures().is_some() {
        outage.failed(&"the stream stopped within a second of starting");
        return;
    }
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
        atomic::{AtomicBool, Ordering},
    };

    /// A backend whose stream builds only while its sound server is up, and on a named device
    /// only while that device opens too.
    struct Flaky;

    #[derive(Clone, Default)]
    struct SoundServer(Arc<AtomicBool>);

    /// A stream's configuration: the server, and the device it names (`None`: the default one).
    #[derive(Clone, Default)]
    struct Output {
        server: SoundServer,
        device: Option<SoundServer>,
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
            if !output.server.0.load(Ordering::Relaxed) {
                return Err("Failed to build audio stream: PulseAudio disconnected");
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

        fn default_device(output: &Output) -> Option<Output> {
            output.device.is_some().then(|| Output {
                server: output.server.clone(),
                device: None,
            })
        }
    }

    #[derive(Resource, Default)]
    struct Restarts(Vec<(NonZeroU32, NonZeroU32)>);

    fn app(server: &SoundServer) -> App {
        app_on(Output {
            server: server.clone(),
            device: None,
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

    /// A named device that is there and will not open (the desk's Audio page stepped to an ALSA
    /// device that gives no config) plays on the default device and says why, the named one is
    /// tried again at each restart, and with the default gone too the app runs silent.
    #[test]
    fn a_device_that_cannot_open_plays_on_the_default() {
        let up = || SoundServer(Arc::new(AtomicBool::new(true)));
        let (server, device) = (up(), SoundServer::default());
        let mut app = app_on(Output {
            server: server.clone(),
            device: Some(device.clone()),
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
