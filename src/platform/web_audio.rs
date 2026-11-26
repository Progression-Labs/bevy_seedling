//! Stream management for Web Audio worklets.

use bevy_app::prelude::*;

pub use firewheel_web_audio::WebAudioConfig;

/// `bevy_seedling`'s multi-threaded Web Audio platform plugin.
#[derive(Debug, Default)]
pub struct WebAudioPlatformPlugin;

impl Plugin for WebAudioPlatformPlugin {
    fn build(&self, app: &mut App) {
        // this plugin is completely useless outside of wasm,
        // so we'll gate it

        #[cfg(target_arch = "wasm32")]
        inner::build(app);

        #[cfg(not(target_arch = "wasm32"))]
        let _ = app;
    }
}

#[cfg(target_arch = "wasm32")]
mod inner {
    use bevy_log::warn;
    use core::num::NonZeroU32;

    use crate::{SeedlingSystems, context::AudioContext, platform::*};

    use firewheel_web_audio::{WebAudioBackend, WebAudioConfig, WebAudioStartError};

    pub fn build(app: &mut App) {
        app.init_resource::<AudioStreamConfig<WebAudioConfig>>()
            .add_systems(Last, poll_stream.in_set(SeedlingSystems::PollStream));
        add_stream_lifecycle::<WebAudio>(app);
    }

    struct WebAudio;

    impl StreamBackend for WebAudio {
        type Config = WebAudioConfig;
        type Stream = WebAudioBackend;
        type Error = WebAudioStartError;

        fn build(
            context: &mut firewheel::FirewheelContext,
            config: WebAudioConfig,
        ) -> Result<(WebAudioBackend, NonZeroU32), WebAudioStartError> {
            let stream = WebAudioBackend::new(context, config)?;
            let sample_rate = stream.sample_rate();
            Ok((stream, sample_rate))
        }

        fn silent_rate(config: &WebAudioConfig) -> NonZeroU32 {
            config.sample_rate.unwrap_or(DEFAULT_SILENT_RATE)
        }

        /// The page's audio context has one output and names no device.
        type Devices = ();

        fn devices(_: &WebAudioConfig) {}

        fn fallbacks(_: &WebAudioConfig) -> Vec<WebAudioConfig> {
            Vec::new()
        }
    }

    fn poll_stream(mut context: ResMut<AudioContext>, mut commands: Commands) {
        let status = context.with_store(|_, store| {
            store
                .get_mut::<WebAudioBackend>()
                .map(|context| context.poll())
                .unwrap_or(Ok(()))
        });

        if let Err(error) = status {
            warn!("audio stream stopped: {error:?}");
            commands.trigger(RestartAudioStream);
        }
    }
}
