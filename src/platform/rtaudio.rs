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
        /// RtAudio's stream stays on the thread that made it, so it is opened as it starts, on
        /// the context's: a frame waits for it.
        type Opened = RtAudioConfig;
        type Stream = RtAudioStream;
        type Closing = ();
        type Error = StartStreamError;
        /// `None`: the default one.
        type Device = Option<DeviceID>;

        fn open(config: RtAudioConfig) -> Result<RtAudioConfig, StartStreamError> {
            Ok(config)
        }

        fn start(
            context: &mut firewheel::FirewheelContext,
            config: RtAudioConfig,
        ) -> Result<(RtAudioStream, NonZeroU32), StartStreamError> {
            let stream = RtAudioStream::new(context, config)?;
            let sample_rate = stream_sample_rate(&stream);
            Ok((stream, sample_rate))
        }

        fn close(stream: RtAudioStream) {
            drop(stream);
        }

        fn silent_rate(config: &RtAudioConfig) -> NonZeroU32 {
            config
                .config
                .sample_rate
                .and_then(NonZeroU32::new)
                .unwrap_or(DEFAULT_SILENT_RATE)
        }

        fn device(config: &RtAudioConfig, side: Side) -> Option<Option<DeviceID>> {
            let id = |device: &DeviceParams| device.device_id.clone();
            match side {
                Side::Output => Some(config.config.output_device.as_ref().and_then(id)),
                Side::Input => config.config.input_device.as_ref().map(id),
            }
        }

        /// RtAudio opens both sides as one and does not say which would not: the named input
        /// goes first, then the named output, then the default input.
        fn side(_: &StartStreamError, config: &RtAudioConfig) -> Option<Side> {
            let named = |side| Self::device(config, side).flatten().is_some();
            if named(Side::Input) {
                Some(Side::Input)
            } else if named(Side::Output) {
                Some(Side::Output)
            } else {
                config.config.input_device.as_ref().map(|_| Side::Input)
            }
        }

        fn without(config: &RtAudioConfig, side: Side) -> Option<RtAudioConfig> {
            let mut config = config.clone();
            match side {
                Side::Output => {
                    config.config.output_device.as_mut()?.device_id.take()?;
                }
                Side::Input => {
                    if config
                        .config
                        .input_device
                        .as_mut()?
                        .device_id
                        .take()
                        .is_none()
                    {
                        config.config.input_device = None;
                    }
                }
            }
            Some(config)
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
