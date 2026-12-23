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

    /// The longest [`StreamBackend::open`] waits for one device. A backend that opens its devices
    /// as it starts waits for none there.
    const START_TIMEOUT: Duration = Duration::from_secs(1);

    /// How long the sound system gets to answer at all: longer than every device a configuration
    /// can come to takes to be given up in turn (a named and a default one for each side), and as
    /// long as one of them again for the system itself.
    const STUCK: Duration = Self::START_TIMEOUT.saturating_mul(4 + 1);

    /// Open and start the devices of `config`. An input that will not open is an error, and so is
    /// a device an earlier call still waits for, at once.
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

    /// Whether `error` is of a device that was waited for in vain, not of one that said no.
    fn unanswered(_: &Self::Error) -> bool {
        false
    }

    /// A person chose a device or asked for every one again: [`StreamBackend::open`] opens even one
    /// that an earlier call still waits for.
    fn retry_unanswered() {}
}

/// Audio that is silent because its stream is not there: being opened, or not to be had.
///
/// A stream is opened off the main loop: devices take tens of milliseconds to open, and some
/// never do. No frame waits for one. Audio is silent from the start or restart until the stream
/// is there. The first one there sends [`StreamStartEvent`] (as does giving it up: audio then
/// starts at a rate of its own), every later one [`StreamRestartEvent`]. Samples load from the
/// first of them on, since they are resampled to the stream's rate as they load.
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
/// A sound system that has not answered at all in the time all of its devices could take is said
/// once, and a configuration changed or a [`RestartAudioStream`] sent since it was asked, or from
/// then on, starts afresh instead of waiting for the answer.
///
/// While silent, [`SeedlingSystems::Queue`] and [`SeedlingSystems::Flush`] do not run: nothing
/// would process the events, and Firewheel would keep them until a stream took them. Parameter
/// changes wait in the components' diff baselines and go out as one diff when the stream is
/// back, and [`PreStreamRestartEvent`][crate::context::PreStreamRestartEvent] is not sent for
/// the retries (the snapshot taken when the stream was lost stands). A microphone that did not
/// answer stays given up through them, since each would wait for it; one that said no, as every
/// device does while the sound server is down, is tried again with the output. An output that hangs
/// is tried again by itself only once the attempt that waits for it has ended; until then it takes
/// another device chosen or a [`RestartAudioStream`].
///
/// [`SeedlingSystems::Queue`]: crate::SeedlingSystems::Queue
/// [`SeedlingSystems::Flush`]: crate::SeedlingSystems::Flush
#[derive(Resource, Debug, Default)]
pub struct StreamOutage {
    outage: Option<Outage>,
    /// A stream is being opened.
    opening: bool,
    /// The stream being opened has had longer than it could take, and may never answer.
    hung: bool,
    /// [`StreamStartEvent`] was sent.
    started: bool,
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
    lost: Vec<GaveUp<D>>,
}

#[derive(Clone)]
struct GaveUp<D> {
    side: Side,
    device: D,
    reason: String,
    /// It did not answer ([`StreamBackend::unanswered`]).
    unanswered: bool,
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
    /// microphone closed) says nothing about the devices given up for it. Whether it is another
    /// than before.
    fn choose(&mut self, side: Side, device: Option<D>) -> bool {
        let Some(device) = device else {
            return false;
        };
        if self.chosen.contains(&(side, device.clone())) {
            return false;
        }
        self.chosen.retain(|(was, _)| *was != side);
        self.lost.retain(|lost| lost.side != side);
        self.chosen.push((side, device));
        true
    }

    fn reason(&self, side: Side, device: &D) -> Option<&str> {
        self.lost
            .iter()
            .find(|lost| lost.side == side && lost.device == *device)
            .map(|lost| lost.reason.as_str())
    }

    fn give_up(&mut self, side: Side, device: D, reason: String, unanswered: bool) {
        if self.reason(side, &device).is_none() {
            self.lost.push(GaveUp {
                side,
                device,
                reason,
                unanswered,
            });
        }
    }

    /// What stays given up when no stream could be built: every output is tried again, since one
    /// of them has to be back for there to be sound, and so is a microphone that said no, but not
    /// one that did not answer, which each retry would wait for.
    fn after_failure(mut self) -> Self {
        self.lost
            .retain(|lost| lost.side == Side::Input && lost.unanswered);
        self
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

/// A run condition: [`SampleRate`] is not about to be another stream's (none is being opened). For
/// what makes samples at that rate itself; loaded ones see to it on their own. It holds too once the
/// sound system has not answered for longer than it could take: nothing waits on one that hangs.
pub fn sample_rate_known(outage: Option<Res<StreamOutage>>) -> bool {
    outage.is_none_or(|outage| !outage.is_opening() || outage.hung)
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
        self.since.elapsed() >= B::STUCK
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
        if given_up.choose(side, B::device(&config, side)) {
            B::retry_unanswered();
        }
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
            return Answer {
                opened: Err(errors.join("; then ")),
                given_up: given_up.after_failure(),
            };
        };
        given_up.give_up(side, device, error.to_string(), B::unanswered(&error));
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
    outage.hung = false;
}

/// Wire the graph's I/O, and begin to open its stream, which says at which rate audio starts
/// ([`say_started`]). [`SampleRate`] is there from now on, a guess until then.
fn start_stream<B: StreamBackend>(
    mut context: ResMut<AudioContext>,
    config: Res<AudioStreamConfig<B::Config>>,
    mut outage: ResMut<StreamOutage>,
    mut opening: ResMut<Opening<B>>,
    given_up: Res<GivenUp<B::Device>>,
    mut commands: Commands,
) {
    begin_opening(&mut context, &config, &given_up, &mut opening, &mut outage);
    commands.insert_resource(SampleRate::new(B::silent_rate(&config.0)));
    commands.trigger(GraphReady);
}

/// The graph can be wired to its I/O, whose stream may still be to come.
#[derive(Event)]
pub(crate) struct GraphReady;

/// Say that audio starts, at the rate of its stream or, without one, at the one it is given, if
/// that was not said yet.
fn say_started(outage: &mut StreamOutage, sample_rate: &SampleRate, commands: &mut Commands) {
    if !outage.started {
        outage.started = true;
        commands.trigger(StreamStartEvent {
            sample_rate: sample_rate.get(),
        });
    }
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
            if !job.stuck() {
                return;
            }
            if !job.said {
                job.said = true;
                outage.hung = true;
                warn!(
                    "the sound system has not answered in {:?}; audio is silent until it does",
                    B::STUCK
                );
                // What waits for samples does not wait for a sound system that is not there.
                say_started(&mut outage, &sample_rate, &mut commands);
            }
            if job.again.is_some() {
                begin_opening(&mut context, &config, &given_up, &mut opening, &mut outage);
            }
            return;
        }
        Err(mpsc::TryRecvError::Disconnected) => Answer {
            opened: Err("opening the stream panicked".into()),
            given_up: given_up.clone().after_failure(),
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
        Err(error) => {
            outage.failed(&error);
            say_started(&mut outage, &sample_rate, &mut commands);
            return;
        }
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
            if outage.started {
                commands.trigger(StreamRestartEvent {
                    previous_rate,
                    current_rate,
                });
            }
            say_started(&mut outage, &sample_rate, &mut commands);
        }
        Err(error) => {
            // A backend that opens its devices as it starts says here which one will not.
            match B::side(&error, &played)
                .filter(|side| B::without(&played, *side).is_some())
                .and_then(|side| Some((side, B::device(&played, side)?)))
            {
                Some((side, device)) => {
                    given_up.give_up(side, device, error.to_string(), B::unanswered(&error));
                    begin_opening(&mut context, &config, &given_up, &mut opening, &mut outage);
                }
                None => {
                    *given_up = given_up.clone().after_failure();
                    outage.failed(&error);
                    say_started(&mut outage, &sample_rate, &mut commands);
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
/// devices again, those given up included. While silent the retry decides when. An output that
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
        B::retry_unanswered();
        job.again = Some(Again::Forget);
        if job.stuck() {
            config.set_changed();
        }
        return;
    }
    if outage.is_silent() {
        *given_up = GivenUp::default();
        B::retry_unanswered();
        return;
    }
    const STOPPED: &str = "the stream stopped within a second of starting";
    if outage.recent_failures().is_some() {
        if outage.lost.output.is_none()
            && B::without(&config.0, Side::Output).is_some()
            && let Some(device) = B::device(&config.0, Side::Output)
        {
            given_up.give_up(Side::Output, device, STOPPED.to_string(), false);
            config.set_changed();
        } else {
            outage.failed(&STOPPED);
        }
        return;
    }
    *given_up = GivenUp::default();
    B::retry_unanswered();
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
        /// While the sound server is up; otherwise it says no.
        Opens,
        /// It is there and gives no configuration.
        NoConfig,
        /// It takes a stream and never starts it: given up only once the test opens the gate.
        Dead(Gate),
    }

    /// Whether it is open, and how often it was waited at.
    #[derive(Clone, Default)]
    struct Gate(Arc<(Mutex<bool>, Condvar)>, Arc<AtomicU32>);

    impl Gate {
        fn waits(&self) -> u32 {
            self.1.load(Ordering::Relaxed)
        }

        fn open(&self) {
            *self.0.0.lock().unwrap() = true;
            self.0.1.notify_all();
        }

        fn wait(&self) {
            self.1.fetch_add(1, Ordering::Relaxed);
            let gate = self.0.0.lock().unwrap();
            drop(self.0.1.wait_while(gate, |open| !*open).unwrap());
        }
    }

    const DEAD: &str = "audio input device Webcam: it did not start within 5 s";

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
                Some(Microphone::Opens) if !output.server.0.load(Ordering::Relaxed) => {
                    return Err(Failed(Side::Input, "there is no input device"));
                }
                Some(Microphone::Opens) | None => {}
            }
            // After the microphone, as Firewheel opens them.
            if !output.server.0.load(Ordering::Relaxed) {
                return Err(Failed(
                    Side::Output,
                    "Failed to build audio stream: PulseAudio disconnected",
                ));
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

        fn unanswered(error: &Failed) -> bool {
            error.1 == DEAD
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

    /// Each start (at a rate, from none) and restart (from one rate to another) said.
    #[derive(Resource, Default)]
    struct Restarts(Vec<(Option<NonZeroU32>, NonZeroU32)>);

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
                    .push((Some(restart.previous_rate), restart.current_rate));
            },
        )
        .add_observer(
            |start: On<StreamStartEvent>, mut restarts: ResMut<Restarts>| {
                restarts.0.push((None, start.sample_rate));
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
        assert_eq!(app.world().resource::<Restarts>().0, [(None, SILENT)]);

        server.0.store(true, Ordering::Relaxed);
        retry_now(&mut app);
        settle(&mut app);
        assert!(!outage(&app).is_silent(), "the retry built the stream");
        assert_eq!(rate(&app), BUILT);
        assert_eq!(
            app.world().resource::<Restarts>().0,
            [(None, SILENT), (Some(SILENT), BUILT)]
        );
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
            [(None, DEVICE)],
            "one stream, not one for each"
        );
    }

    /// A sound system that never answers at all is left behind: after
    /// [`StreamBackend::STUCK`] another choice starts afresh, and the late answer is dropped.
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
        let known = |app: &mut App| app.world_mut().run_system_cached(sample_rate_known);
        assert!(!said(&mut app, Flaky::STUCK));
        assert!(app.world().resource::<Restarts>().0.is_empty());
        assert!(!known(&mut app).unwrap());
        app.update();
        assert!(said(&mut app, Duration::ZERO), "it is said, once");
        assert_eq!(
            app.world().resource::<Restarts>().0,
            [(None, SILENT)],
            "samples load without it"
        );
        assert!(known(&mut app).unwrap(), "and are made without it");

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
        assert_eq!(
            app.world().resource::<Restarts>().0,
            [(None, SILENT), (Some(SILENT), BUILT)]
        );
    }

    /// A choice made while the sound system hangs, before it counts as stuck, is opened once it
    /// does: nobody has to choose again.
    #[test]
    fn a_choice_made_before_it_is_stuck_is_opened() {
        for ask in [false, true] {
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
            let mut config = app.world_mut().resource_mut::<AudioStreamConfig<Output>>();
            config.0.input = None;
            app.update();
            if ask {
                app.world_mut().trigger(RestartAudioStream);
            }
            for _ in 0..10 {
                app.update();
            }
            assert!(outage(&app).is_opening(), "the first is still waited for");

            let mut opening = app.world_mut().resource_mut::<Opening<Flaky>>();
            opening.0.as_mut().unwrap().since -= Flaky::STUCK;
            settle(&mut app);
            assert!(!outage(&app).is_silent());
            assert_eq!(rate(&app), BUILT);
            gate.open();
        }
    }

    /// While the output cannot be opened, the retries wait for a dead microphone once, not each:
    /// every wait is seconds and a thread and stream left behind.
    #[test]
    fn retries_do_not_wait_for_a_dead_microphone_again() {
        let (server, gate) = (SoundServer::default(), Gate::default());
        gate.open();
        let mut app = app_on(Output {
            server: server.clone(),
            input: Some(Input {
                named: None,
                default: Microphone::Dead(gate.clone()),
            }),
            ..default()
        });
        settle(&mut app);
        for failures in 1..6 {
            assert_eq!(outage(&app).failures(), failures);
            retry_now(&mut app);
            settle(&mut app);
        }
        assert_eq!(gate.waits(), 1);

        // The output is back, and the microphone is said to be lost.
        server.0.store(true, Ordering::Relaxed);
        retry_now(&mut app);
        settle(&mut app);
        assert!(!outage(&app).is_silent());
        assert_eq!(
            outage(&app).microphone().map(|lost| lost.reason.as_str()),
            Some(DEAD)
        );
        assert_eq!(gate.waits(), 1);

        // Asked for, it is waited for again.
        age_stream(&mut app);
        app.world_mut().trigger(RestartAudioStream);
        settle(&mut app);
        assert_eq!(gate.waits(), 2);
    }

    /// The sound server restarts with the microphone open: both sides say no at once, and both are
    /// back when it is, with nobody touching anything.
    #[test]
    fn a_microphone_lost_with_the_output_comes_back_with_it() {
        let server = up();
        let mut app = app_on(Output {
            server: server.clone(),
            input: Some(Input {
                named: Some(Microphone::Opens),
                default: Microphone::Opens,
            }),
            ..default()
        });
        settle(&mut app);
        assert!(!outage(&app).is_silent());
        assert_eq!(outage(&app).microphone(), None);

        age_stream(&mut app);
        server.0.store(false, Ordering::Relaxed);
        app.world_mut().trigger(RestartAudioStream);
        settle(&mut app);
        for failures in 1..4 {
            assert_eq!(outage(&app).failures(), failures);
            retry_now(&mut app);
            settle(&mut app);
        }

        server.0.store(true, Ordering::Relaxed);
        retry_now(&mut app);
        settle(&mut app);
        assert!(!outage(&app).is_silent());
        assert_eq!(outage(&app).microphone(), None, "it is open again");
        assert_eq!(outage(&app).warned.input, None, "nothing was said of it");
    }

    /// Samples are resampled to the stream's rate as they load, so none loads before that rate is
    /// known, and what was asked for during startup plays at it. No frame waits for either.
    #[test]
    fn nothing_loads_before_the_streams_rate_is_known() {
        #[derive(PoolLabel, Clone, Debug, PartialEq, Eq, Hash)]
        struct Startup;

        let gate = Gate::default();
        let mut app = app_on(Output {
            server: up(),
            input: Some(Input {
                named: None,
                default: Microphone::Dead(gate.clone()),
            }),
            ..default()
        });
        let caw = app.world().resource::<AssetServer>().load("caw.ogg");
        app.world_mut().spawn(SamplerPool(Startup));
        let player = app
            .world_mut()
            .spawn((Startup, SamplePlayer::new(caw.clone()).looping()))
            .id();
        let at = |app: &App| {
            let samples = app.world().resource::<Assets<AudioSample>>();
            samples.get(&caw).and_then(|s| s.get().sample_rate())
        };
        // Longer than it takes to load.
        for _ in 0..200 {
            app.update();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(at(&app), None, "loaded at a guess");
        let known = |app: &mut App| app.world_mut().run_system_cached(sample_rate_known);
        assert!(!known(&mut app).unwrap());

        gate.open();
        plays_at(&mut app, player, &at, BUILT);
        assert!(known(&mut app).unwrap());
    }

    /// Runs the app until `player` plays, and holds its sample to `rate` when it does.
    fn plays_at(
        app: &mut App,
        player: Entity,
        at: &dyn Fn(&App) -> Option<NonZeroU32>,
        rate: NonZeroU32,
    ) {
        let start = Instant::now();
        while app.world().get::<crate::pool::Sampler>(player).is_none() {
            assert!(start.elapsed().as_secs() < 10, "it never plays");
            app.update();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(at(app), Some(rate));
    }

    /// What was asked for while no stream could be built, and so loaded at the silent rate, plays
    /// at the stream's once there is one.
    #[test]
    fn what_waits_through_an_outage_plays_at_the_streams_rate() {
        #[derive(PoolLabel, Clone, Debug, PartialEq, Eq, Hash)]
        struct Outage;

        let server = SoundServer::default();
        let mut app = app(&server);
        let caw = app.world().resource::<AssetServer>().load("caw.ogg");
        app.world_mut().spawn(SamplerPool(Outage));
        let player = app
            .world_mut()
            .spawn((Outage, SamplePlayer::new(caw.clone()).looping()))
            .id();
        let at = |app: &App| {
            let samples = app.world().resource::<Assets<AudioSample>>();
            samples.get(&caw).and_then(|s| s.get().sample_rate())
        };
        settle(&mut app);
        retry_later(&mut app);
        plays_at(&mut app, player, &at, SILENT);

        server.0.store(true, Ordering::Relaxed);
        retry_now(&mut app);
        settle(&mut app);
        assert!(
            app.world().get::<crate::pool::Sampler>(player).is_none(),
            "it still plays what was loaded at the silent rate"
        );
        plays_at(&mut app, player, &at, BUILT);
    }

    /// Retries back off from a second to half a minute.
    #[test]
    fn retries_back_off_to_half_a_minute() {
        let waits: Vec<_> = (1..=7).map(|n| StreamOutage::wait(n).as_secs()).collect();
        assert_eq!(waits, [1, 2, 4, 8, 16, 30, 30]);
        assert_eq!(StreamOutage::wait(u32::MAX), StreamOutage::MAX_RETRY);
    }
}
