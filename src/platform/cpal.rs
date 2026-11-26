//! Stream management for `cpal`.

use bevy_log::{error, warn};
use firewheel::cpal::{self};

use core::num::NonZeroU32;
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
    type Stream = cpal::CpalStream;
    type Error = StartStreamError;

    fn build(
        context: &mut FirewheelContext,
        config: CpalConfig,
    ) -> Result<(cpal::CpalStream, NonZeroU32), StartStreamError> {
        let stream = cpal::CpalStream::new(context, config)?;
        let sample_rate = stream.info().sample_rate;
        Ok((stream, sample_rate))
    }

    fn silent_rate(config: &CpalConfig) -> NonZeroU32 {
        config
            .output
            .desired_sample_rate
            .and_then(NonZeroU32::new)
            .unwrap_or(DEFAULT_SILENT_RATE)
    }

    fn default_device(config: &CpalConfig) -> Option<CpalConfig> {
        let named = config.output.device_id.is_some()
            || config
                .input
                .as_ref()
                .is_some_and(|input| input.device_id.is_some());
        named.then(|| {
            let mut config = config.clone();
            config.output.device_id = None;
            if let Some(input) = &mut config.input {
                input.device_id = None;
            }
            config
        })
    }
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
