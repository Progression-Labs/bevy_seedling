//! All of `bevy_seedling`'s audio nodes.

use crate::{SeedlingSystems, prelude::RegisterNode};
use bevy_app::prelude::*;
use bevy_ecs::prelude::*;

pub mod itd;
pub mod limiter;
pub mod send;

#[cfg(feature = "loudness")]
pub mod loudness;

/// Core Firewheel nodes.
pub mod core {
    pub use firewheel::nodes::{
        StereoToMonoNode,
        sampler::{PlayFrom, PlaybackSpeedQuality, RepeatMode, SamplerConfig, SamplerNode},
        spatial_basic::SpatialBasicNode,
        volume::{VolumeNode, VolumeNodeConfig},
        volume_pan::VolumePanNode,
    };
}

/// Effects and analysis nodes from Firewheel.
#[cfg(feature = "effects")]
pub mod effects {
    pub use firewheel::nodes::{
        convolution::{ConvolutionNode, ConvolutionNodeConfig},
        delay_compensation::{DelayCompNodeConfig, DelayCompensationNode},
        fast_filters::{
            bandpass::FastBandpassNode, highpass::FastHighpassNode, lowpass::FastLowpassNode,
        },
        fast_rms::{FastRmsNode, FastRmsState},
        freeverb::FreeverbNode,
        mix::{MixNode, MixNodeConfig},
        noise_generator::{
            pink::{PinkNoiseGenConfig, PinkNoiseGenNode},
            white::{WhiteNoiseGenConfig, WhiteNoiseGenNode},
        },
        peak_meter::{PeakMeterNode, PeakMeterState},
        svf::{SvfNode, SvfNodeConfig},
    };
}

/// Registration and logic for `bevy_seedling`'s audio nodes.
pub(crate) struct SeedlingNodesPlugin;

impl Plugin for SeedlingNodesPlugin {
    fn build(&self, app: &mut App) {
        use core::*;

        // seedling nodes
        app.register_node::<send::SendNode>()
            .register_node::<limiter::LimiterNode>()
            .register_node::<itd::ItdNode>()
            .add_systems(
                Last,
                (send::connect_sends, send::update_remote_sends).before(SeedlingSystems::Acquire),
            );

        #[cfg(feature = "loudness")]
        app.register_node::<loudness::LoudnessNode>()
            .register_node_state::<loudness::LoudnessNode, loudness::LoudnessState>();

        #[cfg(feature = "hrtf")]
        app.register_node::<firewheel_ircam_hrtf::HrtfNode>()
            .add_observer(prepare_sphere);

        // core Firewheel nodes
        app.register_node::<VolumeNode>()
            .register_node::<VolumePanNode>()
            .register_node::<SpatialBasicNode>()
            .register_simple_node::<StereoToMonoNode>();

        #[cfg(feature = "effects")]
        {
            use effects::*;

            app.register_simple_node::<DelayCompensationNode>()
                .register_node_state::<FastRmsNode, FastRmsState>()
                .register_node_state::<PeakMeterNode, PeakMeterState>()
                .register_node::<FreeverbNode>()
                .register_node::<SvfNode>()
                .register_node::<FastBandpassNode>()
                .register_node::<FastHighpassNode>()
                .register_node::<FastLowpassNode>()
                .register_node::<MixNode>()
                .register_node::<PinkNoiseGenNode>()
                .register_node::<WhiteNoiseGenNode>()
                .register_node::<ConvolutionNode>();
        }
    }
}

/// The default sphere is made as the stream starts, on a thread of its own: made with the first
/// sound that is heard through it, it held that frame for 40 ms.
#[cfg(feature = "hrtf")]
fn prepare_sphere(start: On<crate::context::StreamStartEvent>) {
    let rate = start.sample_rate.get();
    let made = std::thread::Builder::new()
        .name("hrtf sphere".into())
        .spawn(move || {
            let config = firewheel_ircam_hrtf::HrtfConfig::default();
            if let Err(e) = firewheel_ircam_hrtf::prepare(&config.hrir_sphere, rate) {
                bevy_log::error!("the HRTF's sphere: {e}");
            }
        });
    if let Err(e) = made {
        bevy_log::warn!("the HRTF's sphere is made with the first sound: {e}");
    }
}
