//! Components that abstract over different backends.

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_log::{debug, info, warn};
use bevy_platform::time::Instant;
use core::{fmt::Display, num::NonZeroU32, time::Duration};
use firewheel::FirewheelContext;
use std::sync::{Mutex, mpsc};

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

/// One side of a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Output,
    Input,
}

/// A backend's stream as the start, restart and retry systems build it.
///
/// [`add_stream_lifecycle`] gives a backend those systems, so every backend survives a stream
/// that cannot be built the same way: see [`StreamOutage`].
///
/// Building has two parts. [`StreamBackend::open`] waits on the devices, for as long as they take,
/// on a thread of its own; [`StreamBackend::start`] puts the graph on them, on the thread that owns
/// the context. Every system that talks to the context waits for that thread, so what `start` (or
/// [`StreamBackend::close`]) waits for, a frame waits for.
pub(crate) trait StreamBackend: 'static {
    /// The backend's [`AudioStreamConfig`] contents.
    type Config: Clone + Send + Sync + 'static;
    /// The open devices, waiting for the graph.
    type Opened: Send + 'static;
    /// The stream, kept in the audio context's store while it plays.
    type Stream: 'static;
    /// What is left of a stream to drop, off the context's thread.
    type Closing: Send + 'static;
    /// Why a stream could not be built.
    type Error: Display + Send + 'static;
    /// The device a configuration names for a side, the default included.
    type Device: Clone + PartialEq + Send + Sync + 'static;

    /// Open and start the devices of `config`. An input that will not open is an error.
    fn open(config: Self::Config) -> Result<Self::Opened, Self::Error>;

    /// Put the graph on open devices, returning the stream with its sample rate.
    fn start(
        context: &mut FirewheelContext,
        opened: Self::Opened,
    ) -> Result<(Self::Stream, NonZeroU32), Self::Error>;

    /// Take a stream off the context's thread, to be closed.
    fn close(stream: Self::Stream) -> Self::Closing;

    /// The sample rate the graph runs at while no stream could be started: the configured one
    /// if there is one. The stream that is eventually built says its own rate, and the restart
    /// event carries the change.
    fn silent_rate(config: &Self::Config) -> NonZeroU32;

    /// The device `config` names for `side`; `None` for an input it does not have.
    fn device(config: &Self::Config, side: Side) -> Option<Self::Device>;

    /// The side whose device `error` is about, when it is a device's.
    fn side(error: &Self::Error, config: &Self::Config) -> Option<Side>;

    /// `config` with the next choice for `side`: the default device for a named one, then no
    /// input for a default one. `None` when there is no choice left. This may ask the host which
    /// device is the default, so it is called where [`StreamBackend::open`] is.
    fn without(config: &Self::Config, side: Side) -> Option<Self::Config>;
}

/// Audio that is silent because its stream is not there: being opened, or not to be had.
///
/// A stream is opened off the main loop: devices take tens of milliseconds to open, and some
/// never do. No frame waits for one. Audio is silent from the start or restart until the stream
/// is there, and [`StreamRestartEvent`] says when it is, for the first stream too.
///
/// A device that cannot be opened (one that is there and gives no configuration, one unplugged
/// under a restart, a microphone that never starts), or an output that stops within
/// [`StreamOutage::FIRST_RETRY`] of being built (an exclusive device another program holds), is
/// given up for the next choice for its side: the default device for a named one, and for an
/// input no input at all, so a microphone never costs the output. Each side's reason is logged as
/// a warning once, and kept ([`StreamOutage::default_device_reason`],
/// [`StreamOutage::microphone`]). The devices given up are remembered: a restart whose
/// configuration names them again (the microphone opened, a rate changed) goes straight to the
/// next choice rather than waiting for them again. A side's are tried again when its
/// configuration names another device, and all of them at a [`RestartAudioStream`]. Nothing tries
/// them on a timer, since each try drops the playing stream for a moment. Only when the output has
/// no choice left is there an outage.
///
/// A stream that cannot be built at all (the output device went away, the sound server is down:
/// "PulseAudio disconnected") leaves the app running without sound rather than failing the
/// system that built it, which Bevy's default error handler turns into a panic. The failure is
/// logged once as a warning, later failures at debug (a backend may log its own attempt: cpal's
/// "Attempting to start CPAL audio stream..." comes with every retry), and the stream is built
/// again after [`StreamOutage::FIRST_RETRY`], each further failure doubling the wait up to
/// [`StreamOutage::MAX_RETRY`]. A stream that stops again within [`StreamOutage::FIRST_RETRY`] of
/// being built counts as one more failure, so a device that fails as soon as it opens backs off
/// the same way. A stream back up is logged at info.
///
/// A sound system that has not answered at all after [`StreamOutage::STUCK`] is said once; from
/// then on a changed configuration or a [`RestartAudioStream`] starts afresh instead of waiting
/// for the answer.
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
    /// A stream is being opened.
    opening: bool,
    /// When the playing stream was built, and how many failures came before it.
    built: Option<(Instant, u32)>,
    /// What the playing stream goes without.
    lost: Lost,
    /// The last reason warned of for each side, kept through outages so a reason is warned of
    /// once.
    warned: Lost,
}

/// The devices a playing stream's configuration names and it does not play on.
#[derive(Debug, Default, Clone)]
struct Lost {
    output: Option<String>,
    input: Option<LostMicrophone>,
}

/// A microphone that would not open, and what the stream does instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LostMicrophone {
    /// The error it gave.
    pub reason: String,
    /// The default microphone is open in its place; otherwise there is none.
    pub on_default: bool,
}

/// The devices given up for each side, and why (see [`StreamOutage`]).
#[derive(Resource, Clone)]
struct GivenUp<D> {
    /// The device last configured for each side: another one forgets that side's.
    chosen: Vec<(Side, D)>,
    lost: Vec<(Side, D, String)>,
}

impl<D> Default for GivenUp<D> {
    fn default() -> Self {
        Self {
            chosen: Vec::new(),
            lost: Vec::new(),
        }
    }
}

impl<D: Clone + PartialEq> GivenUp<D> {
    /// `device` is what the configuration names for `side` now. A side it does not have (the
    /// microphone closed) says nothing about the devices given up for it.
    fn choose(&mut self, side: Side, device: Option<D>) {
        let Some(device) = device else {
            return;
        };
        if self.chosen.contains(&(side, device.clone())) {
            return;
        }
        self.chosen.retain(|(was, _)| *was != side);
        self.lost.retain(|(was, ..)| *was != side);
        self.chosen.push((side, device));
    }

    fn reason(&self, side: Side, device: &D) -> Option<&str> {
        self.lost
            .iter()
            .find(|(was, lost, _)| *was == side && lost == device)
            .map(|(.., reason)| reason.as_str())
    }

    fn give_up(&mut self, side: Side, device: D, reason: String) {
        if self.reason(side, &device).is_none() {
            self.lost.push((side, device, reason));
        }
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
    /// How long the sound system gets to answer at all: longer than every device of a
    /// configuration takes to be given up in turn.
    pub const STUCK: Duration = Duration::from_secs(12);

    /// Whether audio is silent for want of a stream, one being opened included.
    pub fn is_silent(&self) -> bool {
        self.opening || self.outage.is_some()
    }

    /// Whether a stream is being opened now.
    pub fn is_opening(&self) -> bool {
        self.opening
    }

    /// Why the playing stream is on the host's default output instead of the one its
    /// configuration names: the error the named one gave. `None` while the configured output
    /// plays, and while silent.
    pub fn default_device_reason(&self) -> Option<&str> {
        self.lost.output.as_deref()
    }

    /// The configured microphone, when the playing stream goes without it. `None` while it is
    /// open, while none is asked for, and while silent.
    pub fn microphone(&self) -> Option<&LostMicrophone> {
        self.lost.input.as_ref()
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
        self.lost = Lost::default();
    }

    /// A stream was built, without what is `lost`. `input`: its configuration has a microphone.
    fn built(&mut self, lost: Lost, input: bool) {
        let failures = self.outage.take().map_or(0, |outage| outage.failures);
        if failures > 0 {
            info!("audio stream built after {failures} failed tries; audio is back");
        }
        match (&self.warned.output, &lost.output) {
            (was, Some(reason)) if was.as_ref() != Some(reason) => {
                warn!(
                    "audio output unavailable: {reason}; playing on the default device until \
                     another is chosen or a RestartAudioStream tries it again"
                );
                self.warned.output = Some(reason.clone());
            }
            (Some(_), None) => {
                info!("the configured audio output opened; audio is back on it");
                self.warned.output = None;
            }
            _ => {}
        }
        match (&self.warned.input, &lost.input) {
            (was, Some(microphone)) if was.as_ref() != Some(microphone) => {
                let instead = match microphone.on_default {
                    true => "the default microphone is open in its place",
                    false => "audio goes on without a microphone",
                };
                warn!(
                    "microphone unavailable: {}; {instead} until another is chosen or a \
                     RestartAudioStream tries it again",
                    microphone.reason
                );
                self.warned.input = Some(microphone.clone());
            }
            (Some(_), None) if input => {
                info!("the configured microphone opened");
                self.warned.input = None;
            }
            _ => {}
        }
        self.lost = lost;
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
/// silent ([`StreamOutage`]). Each opens the stream on a thread of its own, and [`poll_opening`]
/// (in [`Update`]) puts the graph on it once it is open.
pub(crate) fn add_stream_lifecycle<B: StreamBackend>(app: &mut App) {
    use crate::SeedlingSystems;

    app.init_resource::<StreamOutage>()
        .init_resource::<GivenUp<B::Device>>()
        .init_resource::<Opening<B>>()
        .configure_sets(Last, SeedlingSystems::Queue.run_if(stream_playing))
        .configure_sets(Last, SeedlingSystems::Flush.run_if(stream_playing))
        .add_systems(
            PostStartup,
            start_stream::<B>.in_set(SeedlingStartupSystems::StreamInitialization),
        )
        .add_systems(
            Update,
            (poll_opening::<B>, retry_stream::<B::Config>).chain(),
        )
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

/// The stream being opened, if one is.
#[derive(Resource)]
struct Opening<B: StreamBackend>(Option<Job<B>>);

impl<B: StreamBackend> Default for Opening<B> {
    fn default() -> Self {
        Self(None)
    }
}

/// A stream being opened on a thread of its own. Dropped before it answers, that thread closes
/// what it opened.
struct Job<B: StreamBackend> {
    answer: Mutex<mpsc::Receiver<Answer<B>>>,
    since: Instant,
    /// It was said that nothing answers.
    said: bool,
    /// Asked for since with another configuration or to try every device again: what this one
    /// opens is not used.
    again: Option<Again>,
}

impl<B: StreamBackend> Job<B> {
    fn stuck(&self) -> bool {
        self.since.elapsed() >= StreamOutage::STUCK
    }
}

/// Why a stream is opened again as soon as the one being opened answers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Again {
    /// The configuration changed.
    Changed,
    /// The devices given up are to be tried again.
    Forget,
}

/// What came of opening a stream.
struct Answer<B: StreamBackend> {
    /// The open devices and the configuration they are open with, or why there are none.
    opened: Result<(B::Opened, B::Config), String>,
    given_up: GivenUp<B::Device>,
}

/// Open `config`'s devices, or for each side the first of its choices that opens
/// ([`StreamBackend::without`]) and is not `given_up`.
fn open_stream<B: StreamBackend>(
    mut config: B::Config,
    mut given_up: GivenUp<B::Device>,
) -> Answer<B> {
    for side in [Side::Output, Side::Input] {
        given_up.choose(side, B::device(&config, side));
    }
    let mut errors: Vec<String> = Vec::new();
    loop {
        for side in [Side::Output, Side::Input] {
            while let Some(device) = B::device(&config, side)
                && given_up.reason(side, &device).is_some()
                && let Some(next) = B::without(&config, side)
            {
                config = next;
            }
        }
        let error = match B::open(config.clone()) {
            Ok(opened) => {
                return Answer {
                    opened: Ok((opened, config)),
                    given_up,
                };
            }
            Err(error) => error,
        };
        errors.push(error.to_string());
        let next = B::side(&error, &config)
            .and_then(|side| Some((side, B::device(&config, side)?, B::without(&config, side)?)));
        let Some((side, device, next)) = next else {
            // Nothing opened: the next try tries everything again.
            return Answer {
                opened: Err(errors.join("; then ")),
                given_up: GivenUp::default(),
            };
        };
        given_up.give_up(side, device, error.to_string());
        config = next;
    }
}

/// Close the stream that plays, if one does, and open one as configured, off the main loop.
fn begin_opening<B: StreamBackend>(
    context: &mut AudioContext,
    config: &AudioStreamConfig<B::Config>,
    given_up: &GivenUp<B::Device>,
    opening: &mut Opening<B>,
    outage: &mut StreamOutage,
) {
    let closing = context.with_store(|_, store| store.remove::<B::Stream>().map(B::close));
    let (config, given_up) = (config.0.clone(), given_up.clone());
    let (tx, answer) = mpsc::channel();
    let open = move || {
        // The old stream first: a device may take only one, and the context takes the next one
        // only once this one's processor is back.
        drop(closing);
        let _ = tx.send(open_stream::<B>(config, given_up));
    };
    // There is one thread on the web, and its audio API does not wait.
    #[cfg(target_arch = "wasm32")]
    open();
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::spawn(open);

    opening.0 = Some(Job {
        answer: Mutex::new(answer),
        since: Instant::now(),
        said: false,
        again: None,
    });
    outage.opening = true;
}

/// Start the graph, at [`StreamBackend::silent_rate`] so its I/O is wired and samples load, and
/// begin to open its stream, which sends [`StreamRestartEvent`] with its own rate.
fn start_stream<B: StreamBackend>(
    mut context: ResMut<AudioContext>,
    config: Res<AudioStreamConfig<B::Config>>,
    mut outage: ResMut<StreamOutage>,
    mut opening: ResMut<Opening<B>>,
    given_up: Res<GivenUp<B::Device>>,
    commands: Commands,
) {
    begin_opening(&mut context, &config, &given_up, &mut opening, &mut outage);
    initialize_stream(SampleRate::new(B::silent_rate(&config.0)), commands);
}

fn restart_stream<B: StreamBackend>(
    mut context: ResMut<AudioContext>,
    config: Res<AudioStreamConfig<B::Config>>,
    mut outage: ResMut<StreamOutage>,
    mut opening: ResMut<Opening<B>>,
    given_up: Res<GivenUp<B::Device>>,
) {
    if let Some(job) = &mut opening.0
        && !job.stuck()
    {
        job.again.get_or_insert(Again::Changed);
        return;
    }
    begin_opening(&mut context, &config, &given_up, &mut opening, &mut outage);
}

/// Put the graph on the stream being opened once it is open.
fn poll_opening<B: StreamBackend>(
    mut context: ResMut<AudioContext>,
    config: Res<AudioStreamConfig<B::Config>>,
    sample_rate: Res<SampleRate>,
    mut outage: ResMut<StreamOutage>,
    mut opening: ResMut<Opening<B>>,
    mut given_up: ResMut<GivenUp<B::Device>>,
    mut commands: Commands,
) {
    let Some(job) = &mut opening.bypass_change_detection().0 else {
        return;
    };
    let answer = job.answer.get_mut().unwrap().try_recv();
    let answer = match answer {
        Ok(answer) => answer,
        Err(mpsc::TryRecvError::Empty) => {
            if job.stuck() && !job.said {
                job.said = true;
                warn!(
                    "the sound system has not answered in {:?}; audio is silent until it does",
                    StreamOutage::STUCK
                );
            }
            return;
        }
        Err(mpsc::TryRecvError::Disconnected) => Answer {
            opened: Err("opening the stream panicked".into()),
            given_up: GivenUp::default(),
        },
    };
    let again = job.again;
    opening.0 = None;
    outage.opening = false;

    let Answer {
        opened,
        given_up: found,
    } = answer;
    if again != Some(Again::Forget) {
        *given_up = found;
    }
    if again.is_some() {
        // Closed off the main loop too.
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::spawn(move || drop(opened));
        begin_opening(&mut context, &config, &given_up, &mut opening, &mut outage);
        return;
    }

    let (opened, played) = match opened {
        Ok(opened) => opened,
        Err(error) => return outage.failed(&error),
    };
    let started = context.with_store(move |context, store| {
        B::start(context, opened).map(|(stream, rate)| {
            store.insert(stream);
            rate
        })
    });
    match started {
        Ok(current_rate) => {
            let reason = |side| {
                let device = B::device(&config.0, side)?;
                given_up.reason(side, &device).map(str::to_owned)
            };
            let lost = Lost {
                output: reason(Side::Output),
                input: reason(Side::Input).map(|reason| LostMicrophone {
                    reason,
                    on_default: B::device(&played, Side::Input).is_some(),
                }),
            };
            outage.built(lost, B::device(&config.0, Side::Input).is_some());

            let previous_rate = sample_rate.get();
            sample_rate.set(current_rate);
            commands.trigger(StreamRestartEvent {
                previous_rate,
                current_rate,
            });
        }
        Err(error) => {
            // A backend that opens its devices as it starts says here which one will not.
            match B::side(&error, &played)
                .filter(|side| B::without(&played, *side).is_some())
                .and_then(|side| Some((side, B::device(&played, side)?)))
            {
                Some((side, device)) => {
                    given_up.give_up(side, device, error.to_string());
                    begin_opening(&mut context, &config, &given_up, &mut opening, &mut outage);
                }
                None => {
                    *given_up = GivenUp::default();
                    outage.failed(&error);
                }
            }
        }
    }
}

/// Build the stream again once an outage's wait is over.
fn retry_stream<C: Send + Sync + 'static>(
    outage: Res<StreamOutage>,
    mut config: ResMut<AudioStreamConfig<C>>,
) {
    if outage.due() && !outage.is_opening() {
        config.set_changed();
    }
}

/// A backend asks for a restart when its stream stops, and so may anyone to try the configured
/// devices again. While silent the retry decides when the stream is built next. An output that
/// stops within [`StreamOutage::FIRST_RETRY`] of being built on the configured device gives it up
/// for the default at once; one that does on the default is one more failure rather than a
/// rebuild this frame.
fn observe_restart<B: StreamBackend>(
    _: On<RestartAudioStream>,
    mut config: ResMut<AudioStreamConfig<B::Config>>,
    mut outage: ResMut<StreamOutage>,
    mut opening: ResMut<Opening<B>>,
    mut given_up: ResMut<GivenUp<B::Device>>,
) {
    if let Some(job) = &mut opening.0 {
        *given_up = GivenUp::default();
        job.again = Some(Again::Forget);
        if job.stuck() {
            config.set_changed();
        }
        return;
    }
    if outage.is_silent() {
        return;
    }
    const STOPPED: &str = "the stream stopped within a second of starting";
    if outage.recent_failures().is_some() {
        if outage.lost.output.is_none()
            && B::without(&config.0, Side::Output).is_some()
            && let Some(device) = B::device(&config.0, Side::Output)
        {
            given_up.give_up(Side::Output, device, STOPPED.to_string());
            config.set_changed();
        } else {
            outage.failed(&STOPPED);
        }
        return;
    }
    *given_up = GivenUp::default();
    config.set_changed();
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::prelude::*;
    use bevy::prelude::*;
    use firewheel::{ActivateInfo, processor::FirewheelProcessor};
    use std::sync::{
        Arc, Condvar,
        atomic::{AtomicBool, AtomicU32, Ordering},
    };

    /// A backend whose stream builds only while its sound server is up, and on a named device
    /// (output or microphone) only while that device opens too.
    struct Flaky;

    #[derive(Clone, Default)]
    struct SoundServer(Arc<AtomicBool>);

    /// A stream's configuration: the server, the output device it names (`None`: the default
    /// one), its microphone if it has one, and a count of the builds tried with it.
    #[derive(Clone, Default)]
    struct Output {
        server: SoundServer,
        device: Option<SoundServer>,
        input: Option<Input>,
        builds: Arc<AtomicU32>,
    }

    /// The microphone named (`None`: the default one) and the default one.
    #[derive(Clone)]
    struct Input {
        named: Option<Microphone>,
        default: Microphone,
    }

    #[derive(Clone)]
    enum Microphone {
        Opens,
        /// It is there and gives no configuration.
        NoConfig,
        /// It takes a stream and never starts it: given up only once the test opens the gate.
        Dead(Gate),
    }

    #[derive(Clone, Default)]
    struct Gate(Arc<(Mutex<bool>, Condvar)>);

    impl Gate {
        fn open(&self) {
            *self.0.0.lock().unwrap() = true;
            self.0.1.notify_all();
        }

        fn wait(&self) {
            let gate = self.0.0.lock().unwrap();
            drop(self.0.1.wait_while(gate, |open| !*open).unwrap());
        }
    }

    const DEAD: &str = "audio input device Webcam: it did not start within 2 s";

    struct Failed(Side, &'static str);

    impl core::fmt::Display for Failed {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str(self.1)
        }
    }

    const SILENT: NonZeroU32 = NonZeroU32::new(48_000).unwrap();
    const BUILT: NonZeroU32 = NonZeroU32::new(44_100).unwrap();
    /// The named device's rate.
    const DEVICE: NonZeroU32 = NonZeroU32::new(96_000).unwrap();

    impl StreamBackend for Flaky {
        type Config = Output;
        type Opened = NonZeroU32;
        type Stream = FirewheelProcessor;
        type Closing = FirewheelProcessor;
        type Error = Failed;
        /// Whether it is a named one.
        type Device = bool;

        fn open(output: Output) -> Result<NonZeroU32, Failed> {
            output.builds.fetch_add(1, Ordering::Relaxed);
            if !output.server.0.load(Ordering::Relaxed) {
                return Err(Failed(
                    Side::Output,
                    "Failed to build audio stream: PulseAudio disconnected",
                ));
            }
            match output
                .input
                .map(|input| input.named.unwrap_or(input.default))
            {
                Some(Microphone::Dead(gate)) => {
                    gate.wait();
                    return Err(Failed(Side::Input, DEAD));
                }
                Some(Microphone::NoConfig) => {
                    return Err(Failed(
                        Side::Input,
                        "Failed to get audio input device config: no config",
                    ));
                }
                Some(Microphone::Opens) | None => {}
            }
            match &output.device {
                Some(device) if !device.0.load(Ordering::Relaxed) => Err(Failed(
                    Side::Output,
                    "Failed to get audio device config: no config",
                )),
                Some(_) => Ok(DEVICE),
                None => Ok(BUILT),
            }
        }

        fn start(
            context: &mut FirewheelContext,
            rate: NonZeroU32,
        ) -> Result<(FirewheelProcessor, NonZeroU32), Failed> {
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

        fn close(processor: FirewheelProcessor) -> FirewheelProcessor {
            processor
        }

        fn silent_rate(_: &Output) -> NonZeroU32 {
            SILENT
        }

        fn device(output: &Output, side: Side) -> Option<bool> {
            match side {
                Side::Output => Some(output.device.is_some()),
                Side::Input => output.input.as_ref().map(|input| input.named.is_some()),
            }
        }

        fn side(error: &Failed, _: &Output) -> Option<Side> {
            Some(error.0)
        }

        fn without(output: &Output, side: Side) -> Option<Output> {
            let mut output = output.clone();
            match side {
                Side::Output => {
                    output.device.take()?;
                }
                Side::Input => {
                    if output.input.as_mut()?.named.take().is_none() {
                        output.input = None;
                    }
                }
            }
            Some(output)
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

    /// Updates the app until what it opens is open or given up, and says how many frames that was.
    fn settle(app: &mut App) -> u32 {
        let start = Instant::now();
        let mut frames = 0;
        loop {
            app.update();
            frames += 1;
            if !outage(app).is_opening() {
                return frames;
            }
            assert!(start.elapsed().as_secs() < 10, "nothing answered in 10 s");
            std::thread::sleep(Duration::from_millis(1));
        }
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

        settle(&mut app);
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
        settle(&mut app);
        assert_eq!(outage(&app).failures(), 2, "the retry failed and backs off");
        retry_later(&mut app);
        assert!(app.world().resource::<Restarts>().0.is_empty());

        server.0.store(true, Ordering::Relaxed);
        retry_now(&mut app);
        settle(&mut app);
        assert!(!outage(&app).is_silent(), "the retry built the stream");
        assert_eq!(rate(&app), BUILT);
        assert_eq!(app.world().resource::<Restarts>().0, [(SILENT, BUILT)]);
        app.update();
        assert!(flushes(&app) > 0, "events flow again");

        // A playing stream lost, and its restart failing: the panic #800 saw.
        age_stream(&mut app);
        server.0.store(false, Ordering::Relaxed);
        app.world_mut().trigger(RestartAudioStream);
        settle(&mut app);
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
            settle(app);
        };

        settle(&mut app);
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
        settle(&mut app);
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
        settle(&mut app);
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
            settle(&mut app);
        }
        assert_eq!(
            builds.load(Ordering::Relaxed),
            5,
            "one build each, on the default"
        );
        assert!(outage(&app).default_device_reason().is_some());

        age_stream(&mut app);
        app.world_mut().trigger(RestartAudioStream);
        settle(&mut app);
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
            input: Some(Input {
                named: Some(Microphone::NoConfig),
                default: Microphone::Opens,
            }),
            ..default()
        });
        settle(&mut app);
        assert!(!outage(&app).is_silent());
        assert_eq!(rate(&app), DEVICE, "still on the named output");
        assert_eq!(outage(&app).default_device_reason(), None);
        assert_eq!(
            outage(&app).microphone(),
            Some(&LostMicrophone {
                reason: "Failed to get audio input device config: no config".into(),
                on_default: true,
            })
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
        settle(&mut app);
        assert_eq!(rate(&app), DEVICE);

        app.world_mut().trigger(RestartAudioStream);
        settle(&mut app);
        assert!(!outage(&app).is_silent(), "on the default, not silent");
        assert_eq!(rate(&app), BUILT);
        assert_eq!(
            outage(&app).default_device_reason(),
            Some("the stream stopped within a second of starting")
        );

        app.world_mut().trigger(RestartAudioStream);
        settle(&mut app);
        assert_eq!(
            outage(&app).failures(),
            1,
            "the default stopping too is an outage"
        );
        retry_now(&mut app);
        settle(&mut app);
        assert_eq!(rate(&app), BUILT, "the retry stays off the device given up");
        assert_eq!(
            outage(&app).warned.output.as_deref(),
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
        settle(&mut app);
        assert!(!outage(&app).is_silent());

        let builds = |app: &App| app.world().resource::<Restarts>().0.len();
        for attempt in 1..=3 {
            app.world_mut().trigger(RestartAudioStream);
            settle(&mut app);
            assert_eq!(outage(&app).failures(), attempt, "stopped as it started");
            assert_eq!(builds(&app), attempt as usize);
            retry_now(&mut app);
            settle(&mut app);
            assert!(!outage(&app).is_silent(), "the retry built it");
            assert_eq!(builds(&app), attempt as usize + 1);
        }
        assert_eq!(
            StreamOutage::wait(outage(&app).recent_failures().unwrap() + 1),
            Duration::from_secs(8),
            "the next stop waits longer"
        );

        age_stream(&mut app);
        app.world_mut().trigger(RestartAudioStream);
        settle(&mut app);
        assert!(
            !outage(&app).is_silent(),
            "a stream that played a while restarts at once"
        );
        assert_eq!(builds(&app), 5);
    }

    /// A microphone that takes a stream and never starts it (a USB webcam whose capture is stuck:
    /// zero#1142 froze on it until the frame watchdog ended the game) costs no frame: the app
    /// goes on while it is waited for, then the output plays without a microphone, which is said
    /// once and not waited for again until asked.
    #[test]
    fn a_microphone_that_never_starts_holds_up_no_frame() {
        let gate = Gate::default();
        let builds = Arc::new(AtomicU32::new(0));
        let mut app = app_on(Output {
            server: up(),
            device: Some(up()),
            builds: builds.clone(),
            ..default()
        });
        settle(&mut app);
        assert_eq!(rate(&app), DEVICE);
        age_stream(&mut app);

        let input = |app: &mut App, input: Option<Input>| {
            app.world_mut()
                .resource_mut::<AudioStreamConfig<Output>>()
                .0
                .input = input;
        };
        let dead = Input {
            named: None,
            default: Microphone::Dead(gate.clone()),
        };
        input(&mut app, Some(dead.clone()));
        for _ in 0..50 {
            app.update();
        }
        assert!(outage(&app).is_opening(), "it is still waited for");

        gate.open();
        settle(&mut app);
        assert!(!outage(&app).is_silent(), "the output plays");
        assert_eq!(rate(&app), DEVICE, "the named one still");
        let lost = LostMicrophone {
            reason: DEAD.into(),
            on_default: false,
        };
        assert_eq!(outage(&app).microphone(), Some(&lost));
        assert_eq!(outage(&app).warned.input.as_ref(), Some(&lost));
        assert_eq!(builds.load(Ordering::Relaxed), 3);

        // Closed and opened again (the Audio page, push to talk): not waited for again, and
        // the warning stands.
        input(&mut app, None);
        settle(&mut app);
        assert_eq!(outage(&app).microphone(), None, "none is asked for");
        assert_eq!(outage(&app).warned.input.as_ref(), Some(&lost));
        input(&mut app, Some(dead.clone()));
        settle(&mut app);
        assert_eq!(outage(&app).microphone(), Some(&lost));
        assert_eq!(builds.load(Ordering::Relaxed), 5, "one build each");

        // Another microphone is chosen: it opens, without a restart of the app.
        input(
            &mut app,
            Some(Input {
                named: Some(Microphone::Opens),
                ..dead
            }),
        );
        settle(&mut app);
        assert_eq!(outage(&app).microphone(), None);
        assert_eq!(outage(&app).warned.input, None);
        assert_eq!(builds.load(Ordering::Relaxed), 6);
    }

    /// The first stream is opened off the main loop too, and what is asked for while one is
    /// being opened is what plays in the end.
    #[test]
    fn a_configuration_changed_while_opening_is_the_one_that_plays() {
        let gate = Gate::default();
        let mut app = app_on(Output {
            server: up(),
            input: Some(Input {
                named: Some(Microphone::Dead(gate.clone())),
                default: Microphone::Opens,
            }),
            ..default()
        });
        for _ in 0..10 {
            app.update();
        }
        assert!(outage(&app).is_opening() && outage(&app).is_silent());
        assert_eq!(rate(&app), SILENT);
        assert_eq!(
            flushes(&app),
            0,
            "nothing is flushed while there is no stream"
        );

        {
            let mut config = app.world_mut().resource_mut::<AudioStreamConfig<Output>>();
            config.0.device = Some(up());
            config.0.input = None;
        }
        app.update();
        gate.open();
        settle(&mut app);
        assert_eq!(rate(&app), DEVICE);
        assert_eq!(outage(&app).microphone(), None);
        assert_eq!(
            app.world().resource::<Restarts>().0,
            [(SILENT, DEVICE)],
            "one stream, not one for each"
        );
    }

    /// A sound system that never answers at all is left behind: after
    /// [`StreamOutage::STUCK`] another choice starts afresh, and the late answer is dropped.
    #[test]
    fn another_choice_does_not_wait_for_a_stuck_one() {
        let gate = Gate::default();
        let mut app = app_on(Output {
            server: up(),
            input: Some(Input {
                named: None,
                default: Microphone::Dead(gate.clone()),
            }),
            ..default()
        });
        app.update();
        let said = |app: &mut App, age: Duration| {
            let mut opening = app.world_mut().resource_mut::<Opening<Flaky>>();
            let job = opening.0.as_mut().expect("a stream being opened");
            job.since -= age;
            job.said
        };
        assert!(!said(&mut app, StreamOutage::STUCK));
        app.update();
        assert!(said(&mut app, Duration::ZERO), "it is said, once");

        app.world_mut()
            .resource_mut::<AudioStreamConfig<Output>>()
            .0
            .input = None;
        settle(&mut app);
        assert!(!outage(&app).is_silent());
        assert_eq!(rate(&app), BUILT);

        gate.open();
        std::thread::sleep(Duration::from_millis(20));
        app.update();
        assert_eq!(app.world().resource::<Restarts>().0, [(SILENT, BUILT)]);
    }

    /// Retries back off from a second to half a minute.
    #[test]
    fn retries_back_off_to_half_a_minute() {
        let waits: Vec<_> = (1..=7).map(|n| StreamOutage::wait(n).as_secs()).collect();
        assert_eq!(waits, [1, 2, 4, 8, 16, 30, 30]);
        assert_eq!(StreamOutage::wait(u32::MAX), StreamOutage::MAX_RETRY);
    }
}
