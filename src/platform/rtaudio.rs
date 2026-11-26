//! Stream management for `rtaudio`.

use bevy_app::prelude::*;

/// `bevy_seedling`'s `rtaudio` platform plugin.
///
/// This plugin spawns and manages an `rtaudio` audio stream.
#[derive(Debug, Default)]
pub struct RtAudioPlatformPlugin;

#[cfg(target_arch = "wasm32")]
compile_error!(
    "RtAudio cannot target the web. Activate the `cpal` feature or provide a custom backend instead."
);

#[cfg(not(target_arch = "wasm32"))]
pub use firewheel::rtaudio::*;

#[cfg(not(target_arch = "wasm32"))]
mod inner {
    use super::*;
    use bevy_log::{error, warn};
    use firewheel::rtaudio::rtaudio::{DeviceID, DeviceParams, RtAudioErrorType};
    use std::num::NonZeroU32;

    use crate::{SeedlingSystems, context::AudioContext, platform::*};

    pub(super) fn build_plugin(app: &mut App) {
        app.init_resource::<AudioStreamConfig<RtAudioConfig>>()
            .add_systems(Last, poll_stream.in_set(SeedlingSystems::PollStream));
        add_stream_lifecycle::<RtAudioBackend>(app);
    }

    struct RtAudioBackend;

    impl StreamBackend for RtAudioBackend {
        type Config = RtAudioConfig;
        type Stream = RtAudioStream;
        type Error = StartStreamError;

        fn build(
            context: &mut firewheel::FirewheelContext,
            config: RtAudioConfig,
        ) -> Result<(RtAudioStream, NonZeroU32), StartStreamError> {
            let stream = RtAudioStream::new(context, config)?;
            let sample_rate = stream_sample_rate(&stream);
            Ok((stream, sample_rate))
        }

        fn silent_rate(config: &RtAudioConfig) -> NonZeroU32 {
            config
                .config
                .sample_rate
                .and_then(NonZeroU32::new)
                .unwrap_or(DEFAULT_SILENT_RATE)
        }

        /// The output's device and the input's.
        type Devices = (Option<DeviceID>, Option<DeviceID>);

        fn devices(config: &RtAudioConfig) -> Self::Devices {
            let id = |device: &Option<DeviceParams>| {
                device.as_ref().and_then(|device| device.device_id.clone())
            };
            (
                id(&config.config.output_device),
                id(&config.config.input_device),
            )
        }

        /// The input given up first, keeping the named output; then the output.
        fn fallbacks(config: &RtAudioConfig) -> Vec<RtAudioConfig> {
            let mut fallbacks = Vec::new();
            let mut config = config.clone();
            if let Some(input) = &mut config.config.input_device
                && input.device_id.take().is_some()
            {
                fallbacks.push(config.clone());
            }
            if let Some(output) = &mut config.config.output_device
                && output.device_id.take().is_some()
            {
                fallbacks.push(config);
            }
            fallbacks
        }
    }

    fn poll_stream(mut context: ResMut<AudioContext>, mut commands: Commands) -> Result {
        let status = context.with_store(|_, store| {
            store.get_mut::<RtAudioStream>().map(|stream| {
                let errors = stream.poll_status();
                let is_running = stream.is_running();

                (errors, is_running)
            })
        });

        if let Some((errors, is_running)) = status {
            for error in errors {
                match error.type_ {
                    RtAudioErrorType::Warning => {
                        warn!("RtAudio stream warning: {error}");
                    }
                    _ => {
                        error!("RtAudio stream error: {error}");
                    }
                }
            }

            if !is_running {
                warn!("RtAudio stream stopped");
                commands.trigger(RestartAudioStream);
            }
        }

        Ok(())
    }

    fn stream_sample_rate(stream: &RtAudioStream) -> NonZeroU32 {
        NonZeroU32::new(stream.stream_info().sample_rate)
            .expect("RtAudio streams should always report a non-zero sample rate")
    }
}

impl Plugin for RtAudioPlatformPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(not(target_arch = "wasm32"))]
        inner::build_plugin(app);

        #[cfg(target_arch = "wasm32")]
        let _ = app;
    }
}
