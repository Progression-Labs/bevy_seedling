//! Stream management for `cpal`.

use bevy_log::{error, warn};
use firewheel::cpal::{self};

use core::{num::NonZeroU32, time::Duration};
use firewheel::FirewheelContext;

use crate::{SeedlingSystems, context::AudioContext, platform::*};

pub use firewheel::cpal::*;

use cpal::cpal::ErrorKind;

/// `bevy_seedling`'s `cpal` platform plugin.
///
/// This plugin spawns and manages a `cpal` audio stream.
#[derive(Debug, Default)]
pub struct CpalPlatformPlugin;

impl Plugin for CpalPlatformPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(all(feature = "web_audio", target_arch = "wasm32"))]
        if app
            .world()
            .contains_resource::<AudioStreamConfig<crate::platform::web_audio::WebAudioConfig>>()
        {
            return;
        }

        #[cfg(feature = "rtaudio")]
        if app
            .world()
            .contains_resource::<AudioStreamConfig<crate::platform::rtaudio::RtAudioConfig>>()
        {
            return;
        }

        app.init_resource::<AudioStreamConfig<CpalConfig>>()
            .add_systems(Last, poll_stream.in_set(SeedlingSystems::PollStream));
        add_stream_lifecycle::<CpalBackend>(app);
    }
}

struct CpalBackend;

impl StreamBackend for CpalBackend {
    type Config = CpalConfig;
    type Opened = cpal::OpenCpalStream;
    type Stream = cpal::CpalStream;
    type Closing = cpal::CpalStream;
    type Error = StartStreamError;
    /// `None`: the default one.
    type Device = Option<DeviceId>;

    const START_TIMEOUT: Duration = cpal::START_TIMEOUT;

    fn open(mut config: CpalConfig) -> Result<cpal::OpenCpalStream, StartStreamError> {
        // Without this firewheel-cpal goes on with no input and says so in the log alone; the
        // choice of what to do about it is the lifecycle's.
        if let Some(input) = &mut config.input {
            input.fail_on_no_input = true;
        }
        cpal::OpenCpalStream::open(config)
    }

    fn start(
        context: &mut FirewheelContext,
        opened: cpal::OpenCpalStream,
    ) -> Result<(cpal::CpalStream, NonZeroU32), StartStreamError> {
        let stream = opened.activate(context)?;
        let sample_rate = stream.info().sample_rate;
        Ok((stream, sample_rate))
    }

    fn close(stream: cpal::CpalStream) -> cpal::CpalStream {
        stream
    }

    fn silent_rate(config: &CpalConfig) -> NonZeroU32 {
        config
            .output
            .desired_sample_rate
            .and_then(NonZeroU32::new)
            .unwrap_or(DEFAULT_SILENT_RATE)
    }

    fn device(config: &CpalConfig, side: Side) -> Option<Option<DeviceId>> {
        match side {
            Side::Output => Some(config.output.device_id.clone()),
            Side::Input => config.input.as_ref().map(|input| input.device_id.clone()),
        }
    }

    fn side(error: &StartStreamError, _: &CpalConfig) -> Option<Side> {
        match error {
            StartStreamError::Input { .. } => Some(Side::Input),
            // The context's, not a device's.
            StartStreamError::AlreadyActive | StartStreamError::GraphCompileError(_) => None,
            _ => Some(Side::Output),
        }
    }

    fn without(config: &CpalConfig, side: Side) -> Option<CpalConfig> {
        let mut config = config.clone();
        match side {
            Side::Output => {
                config.output.device_id.take()?;
            }
            Side::Input => {
                let input = config.input.as_mut()?;
                let named = input.device_id.take();
                // The default may be the very device that will not open.
                if named.is_none() || named == default_input(input.host) {
                    config.input = None;
                }
            }
        }
        Some(config)
    }

    fn unanswered(error: &StartStreamError) -> bool {
        match error {
            StartStreamError::NotAnswering(_) => true,
            StartStreamError::Input { error, .. } | StartStreamError::Output { error, .. } => {
                Self::unanswered(error)
            }
            _ => false,
        }
    }

    fn retry_unanswered() {
        cpal::retry_unanswered();
    }
}

/// The device the default input opens now.
fn default_input(host: Option<HostId>) -> Option<DeviceId> {
    use cpal::cpal::traits::{DeviceTrait, HostTrait};

    let host = host
        .and_then(|host| cpal::cpal::host_from_id(host).ok())
        .unwrap_or_else(cpal::cpal::default_host);
    host.default_input_device()?.id().ok()
}

fn poll_stream(mut context: ResMut<AudioContext>, mut commands: Commands) -> Result {
    let errors = context.with_store(|_, store| {
        store
            .get_mut::<cpal::CpalStream>()
            .map(|stream| stream.poll_status().collect::<Vec<_>>())
    });

    for error in errors.into_iter().flatten() {
        match error {
            IoStreamError::Input(error) => match error.kind() {
                // nothing to do here
                ErrorKind::DeviceChanged => {}
                ErrorKind::Xrun => {
                    warn!("audio input stream encountered underrun or overrun");
                }
                ErrorKind::StreamInvalidated | ErrorKind::DeviceNotAvailable => {
                    warn!("audio input stream stopped: {error:?}");
                }
                kind => match error.message() {
                    Some(message) => {
                        error!("audio input error: {message}");
                    }
                    None => {
                        error!("audio input error: {kind}");
                    }
                },
            },
            IoStreamError::Output(error) => match error.kind() {
                // nothing to do here
                ErrorKind::DeviceChanged => {}
                ErrorKind::Xrun => {
                    warn!("audio output stream encountered underrun or overrun");
                }
                ErrorKind::StreamInvalidated
                | ErrorKind::DeviceNotAvailable
                | ErrorKind::DeviceBusy
                | ErrorKind::HostUnavailable => {
                    warn!("audio stream stopped: {error:?}");
                    commands.trigger(RestartAudioStream);
                }
                kind => match error.message() {
                    Some(message) => {
                        error!("audio output error: {message}");
                    }
                    None => {
                        error!("audio output error: {kind}");
                    }
                },
            },
        }
    }

    Ok(())
}
