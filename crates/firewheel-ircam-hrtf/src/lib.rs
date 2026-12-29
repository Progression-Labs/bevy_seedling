//! A head-related transfer function (HRTF) node for
//! [Firewheel](https://github.com/BillyDM/Firewheel),
//! powered by [Fyrox](https://docs.rs/hrtf/latest/hrtf/)'s
//! [IRCAM](http://recherche.ircam.fr/equipes/salles/listen/download.html)-based HRIR.
//!
//! HRTFs can provide far more convincing spatialization compared to
//! simpler techniques. They simulate the way our bodies filter sounds
//! based on where they're coming from, allowing you to distinguish up/down,
//! front/back, and the more typical left/right.
//!
//! This simulation is moderately expensive. You'll generally want to avoid more
//! than 32-64 HRTF emitters, especially on less powerful devices.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_debug_implementations)]
#![warn(missing_docs)]

use firewheel::{
    channel_config::{ChannelConfig, NonZeroChannelCount},
    diff::{Diff, Patch},
    dsp::{coeff_update::CoeffUpdateFactor, distance_attenuation::DistanceAttenuatorStereoDsp},
    event::ProcEvents,
    node::{
        AudioNode, AudioNodeInfo, AudioNodeProcessor, NodeError, ProcBuffers, ProcExtra, ProcInfo,
        ProcessStatus,
    },
};
use glam::Vec3;
use hrtf::{HrirSphere, HrtfContext, HrtfProcessor};
use std::io::Cursor;
use std::sync::{Mutex, PoisonError};

mod subjects;

pub use firewheel::dsp::distance_attenuation::{DistanceAttenuation, DistanceModel};
pub use subjects::{Subject, SubjectBytes};

/// Head-related transfer function (HRTF) node.
///
/// HRTFs can provide far more convincing spatialization
/// compared to simpler techniques. They simulate the way
/// our bodies filter sounds based on where they’re coming from,
/// allowing you to distinguish up/down, front/back,
/// and the more typical left/right.
///
/// This simulation is moderately expensive. You’ll generally
/// want to avoid more than 32-64 HRTF emitters, especially on
/// less powerful devices.
#[derive(Debug, Clone, Diff, Patch)]
#[cfg_attr(feature = "bevy", derive(bevy_ecs::component::Component))]
#[cfg_attr(feature = "bevy_reflect", derive(bevy_reflect::Reflect))]
pub struct HrtfNode {
    /// The positional offset from the listener to the emitter.
    pub offset: Vec3,

    /// The amount of muffling (lowpass) in the range `[20.0, 20_480.0]`,
    /// where `20_480.0` is no muffling and `20.0` is maximum muffling.
    ///
    /// This can be used to give the effect of a sound being played behind a wall
    /// or underwater.
    ///
    /// By default this is set to `20_480.0`.
    ///
    /// See <https://www.desmos.com/calculator/jxp8t9ero4> for an interactive graph of
    /// how these parameters affect the final lowpass cuttoff frequency.
    pub muffle_cutoff_hz: f32,

    /// Distance attenuation parameters.
    pub distance_attenuation: DistanceAttenuation,

    /// The time in seconds of the internal smoothing filter.
    ///
    /// By default this is set to `0.015` (15ms).
    pub smooth_seconds: f32,

    /// If the resutling gain (in raw amplitude, not decibels) is less than or equal
    /// to this value, the the gain will be clamped to `0` (silence).
    ///
    /// By default this is set to "0.0001" (-80 dB).
    pub min_gain: f32,

    /// An exponent representing the rate at which DSP coefficients are
    /// updated when parameters are being smoothed.
    ///
    /// Smaller values will produce less "stair-stepping" artifacts,
    /// but will also consume more CPU.
    ///
    /// The resulting number of frames (samples in a single channel of audio)
    /// that will elapse between each update is calculated as
    /// `2^coeff_update_factor`.
    ///
    /// By default this is set to `5`.
    pub coeff_update_factor: CoeffUpdateFactor,
}

impl Default for HrtfNode {
    fn default() -> Self {
        Self {
            offset: Vec3::ZERO,
            muffle_cutoff_hz: 20480.0,
            distance_attenuation: Default::default(),
            smooth_seconds: 0.015,
            min_gain: 0.0001,
            coeff_update_factor: CoeffUpdateFactor(5),
        }
    }
}

/// Configuration for [`HrtfNode`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy_ecs::component::Component))]
#[cfg_attr(feature = "bevy_reflect", derive(bevy_reflect::Reflect))]
pub struct HrtfConfig {
    /// The number of input channels.
    ///
    /// The inputs are downmixed to a mono signal
    /// before spatialization is applied.
    ///
    /// Defaults to [`NonZeroChannelCount::STEREO`].
    pub input_channels: NonZeroChannelCount,

    /// The head-related impulse-response sphere.
    ///
    /// The data for this sphere is captured from subjects. Short
    /// "impulses" are played from all angles and recorded at the
    /// ear canal. The resulting recordings capture how sounds are affected
    /// by the subject's torso, head, and ears.
    ///
    /// Defaults to `HrirSource::Embedded(Subject::Irc1040)`.
    pub hrir_sphere: HrirSource,

    /// The size of the FFT processing block, which can be
    /// tuned for performance.
    pub fft_size: FftSize,
}

impl Default for HrtfConfig {
    fn default() -> Self {
        Self {
            input_channels: NonZeroChannelCount::STEREO,
            hrir_sphere: Subject::Irc1040.into(),
            fft_size: FftSize::default(),
        }
    }
}

/// Describes the size of the FFT processing block.
///
/// Generally, you should try to match the FFT size (the product of
/// [`slice_count`][FftSize::slice_count] and [`slice_len`][FftSize::slice_len])
/// to the audio's processing buffer size if possible.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "bevy_reflect", derive(bevy_reflect::Reflect))]
pub struct FftSize {
    /// The number of slices the audio stream is split into for overlap-save.
    ///
    /// Defaults to 4.
    pub slice_count: usize,

    /// The size of each slice.
    ///
    /// Defaults to 128.
    pub slice_len: usize,
}

impl Default for FftSize {
    fn default() -> Self {
        Self {
            slice_count: 4,
            slice_len: 128,
        }
    }
}

/// Provides a source for the HRIR sphere data.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "bevy_reflect", derive(bevy_reflect::Reflect))]
pub enum HrirSource {
    /// Load data from the subjects embedded in the binary itself.
    Embedded(Subject),
    /// Load arbitrary data from an in-memory slice.
    InMemory(SubjectBytes),
}

impl HrirSource {
    fn sphere(&self, sample_rate: u32) -> Result<HrirSphere, hrtf::HrtfError> {
        match &self {
            HrirSource::Embedded(subject) => HrirSphere::new(Cursor::new(*subject), sample_rate),
            HrirSource::InMemory(subject) => {
                HrirSphere::new(Cursor::new(subject.clone()), sample_rate)
            }
        }
    }

    /// A renderer over this sphere for a stream of `sample_rate`, a clone of the one kept: they
    /// share the sphere, which nothing writes.
    fn renderer(&self, sample_rate: u32, fft: &FftSize) -> Result<HrtfProcessor, HrtfError> {
        let make = || {
            let sphere = self.sphere(sample_rate).map_err(HrtfError)?;
            Ok(HrtfProcessor::new(sphere, fft.slice_count, fft.slice_len))
        };
        let HrirSource::Embedded(subject) = self else {
            return make();
        };
        // Resampling a sphere takes tens of milliseconds and its spectra 2.5 more, of the frame a
        // sound starts in: one is made for each subject, rate and block. Held while one is made, so
        // nobody makes it twice.
        type Renderers = Vec<((Subject, u32, usize, usize), HrtfProcessor)>;
        static RENDERERS: Mutex<Renderers> = Mutex::new(Vec::new());
        let mut renderers = RENDERERS.lock().unwrap_or_else(PoisonError::into_inner);
        let of = (*subject, sample_rate, fft.slice_count, fft.slice_len);
        if let Some((_, renderer)) = renderers.iter().find(|(made, _)| *made == of) {
            return Ok(renderer.clone());
        }
        let renderer = make()?;
        renderers.push((of, renderer.clone()));
        Ok(renderer)
    }
}

/// Makes what `config`'s nodes share for a stream of `sample_rate`, so the first node that needs it
/// finds it there: for a thread nothing waits on, as the stream starts.
///
/// # Errors
///
/// Fails where the source is not a sphere's data.
pub fn prepare(config: &HrtfConfig, sample_rate: u32) -> Result<(), HrtfError> {
    let made = config.hrir_sphere.renderer(sample_rate, &config.fft_size);
    made.map(drop)
}

impl From<Subject> for HrirSource {
    fn from(value: Subject) -> Self {
        Self::Embedded(value)
    }
}

impl From<SubjectBytes> for HrirSource {
    fn from(value: SubjectBytes) -> Self {
        Self::InMemory(value)
    }
}

/// A wrapper for [`hrtf::HrtfError`] that implements [`std::error::Error`].
#[derive(Debug)]
pub struct HrtfError(pub hrtf::HrtfError);

impl core::fmt::Display for HrtfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            hrtf::HrtfError::InvalidFileFormat => write!(f, "Failed to parse file as HRIR sphere"),
            hrtf::HrtfError::InvalidLength(len) => write!(f, "Invalid HRIR length `{len}`"),
            hrtf::HrtfError::IoError(e) => write!(f, "{e}"),
        }
    }
}

impl core::error::Error for HrtfError {}

impl AudioNode for HrtfNode {
    type Configuration = HrtfConfig;

    fn info(&self, config: &Self::Configuration) -> Result<AudioNodeInfo, NodeError> {
        Ok(AudioNodeInfo::new()
            .debug_name("hrtf node")
            .channel_config(ChannelConfig::new(config.input_channels.get(), 2)))
    }

    fn construct_processor(
        &self,
        config: &Self::Configuration,
        cx: firewheel::node::ConstructProcessorContext,
    ) -> Result<impl firewheel::node::AudioNodeProcessor, NodeError> {
        let sample_rate = cx.stream_info.sample_rate.get();

        let renderer = config.hrir_sphere.renderer(sample_rate, &config.fft_size)?;

        let fft_buffer_len = config.fft_size.slice_count * config.fft_size.slice_len;

        let buffer_size = cx.stream_info.max_block_frames.get() as usize;
        let mut processor = FyroxHrtfProcessor {
            renderer,
            attenuation: self.distance_attenuation,
            attenuation_processor: DistanceAttenuatorStereoDsp::new(
                firewheel::param::smoother::SmootherConfig {
                    smooth_seconds: self.smooth_seconds,
                    ..Default::default()
                },
                cx.stream_info.sample_rate,
                self.coeff_update_factor,
            ),
            muffle_cutoff_hz: self.muffle_cutoff_hz,
            distance: 0.0,
            direction: Vec3::Y,
            previous_direction: Vec3::Y,
            min_gain: self.min_gain,
            fft_input: Vec::with_capacity(fft_buffer_len),
            fft_output: Vec::with_capacity(buffer_size.max(fft_buffer_len)),
            prev_left_samples: Vec::with_capacity(fft_buffer_len),
            prev_right_samples: Vec::with_capacity(fft_buffer_len),
            sphere_source: config.hrir_sphere.clone(),
            fft_size: config.fft_size.clone(),
        };
        processor.place(self.offset);
        processor.previous_direction = processor.direction;
        processor.attenuate();
        // It starts at its level, not on a slide down from full.
        processor.attenuation_processor.reset();
        Ok(processor)
    }
}

struct FyroxHrtfProcessor {
    renderer: HrtfProcessor,
    distance: f32,
    direction: Vec3,
    previous_direction: Vec3,
    attenuation: DistanceAttenuation,
    attenuation_processor: DistanceAttenuatorStereoDsp,
    muffle_cutoff_hz: f32,
    min_gain: f32,
    fft_input: Vec<f32>,
    fft_output: Vec<(f32, f32)>,
    prev_left_samples: Vec<f32>,
    prev_right_samples: Vec<f32>,
    sphere_source: HrirSource,
    fft_size: FftSize,
}

impl FyroxHrtfProcessor {
    fn place(&mut self, offset: Vec3) {
        self.distance = offset.length().max(0.01);
        self.direction = offset.normalize_or(Vec3::Y);
    }

    /// Works the gain and the muffling out again, after anything they depend on has changed.
    fn attenuate(&mut self) {
        self.attenuation_processor.compute_values(
            self.distance,
            &self.attenuation,
            self.muffle_cutoff_hz,
            self.min_gain,
        );
    }
}

impl AudioNodeProcessor for FyroxHrtfProcessor {
    fn events(&mut self, info: &ProcInfo, events: &mut ProcEvents, _extra: &mut ProcExtra) {
        for patch in events.drain_patches::<HrtfNode>() {
            match patch {
                HrtfNodePatch::Offset(offset) => {
                    self.place(offset);
                    self.attenuate();
                }
                HrtfNodePatch::MuffleCutoffHz(muffle) => {
                    self.muffle_cutoff_hz = muffle;
                    self.attenuate();
                }
                HrtfNodePatch::DistanceAttenuation(a) => {
                    self.attenuation.apply(a);
                    self.attenuate();
                }
                HrtfNodePatch::SmoothSeconds(s) => {
                    self.attenuation_processor
                        .set_smooth_seconds(s, info.sample_rate);
                }
                HrtfNodePatch::MinGain(g) => {
                    self.min_gain = g;
                    self.attenuate();
                }
                HrtfNodePatch::CoeffUpdateFactor(c) => {
                    self.attenuation_processor.set_coeff_update_factor(c);
                }
            }
        }
    }

    fn process(
        &mut self,
        proc_info: &ProcInfo,
        ProcBuffers { inputs, outputs }: ProcBuffers,
        _: &mut ProcExtra,
    ) -> ProcessStatus {
        if proc_info.in_silence_mask.all_channels_silent(inputs.len()) {
            self.attenuation_processor.reset();

            return ProcessStatus::ClearAllOutputs;
        }

        for frame in 0..proc_info.frames {
            let mut downmixed = 0.0;
            for channel in inputs {
                downmixed += channel[frame];
            }
            downmixed /= inputs.len() as f32;

            self.fft_input.push(downmixed);

            // Buffer full, process FFT
            if self.fft_input.len() == self.fft_input.capacity() {
                let fft_len = self.fft_input.len();

                let output_start = self.fft_output.len();
                self.fft_output
                    .extend(std::iter::repeat_n((0.0, 0.0), fft_len));

                // let (left, right) = outputs.split_at_mut(1);
                let context = HrtfContext {
                    source: &self.fft_input,
                    output: &mut self.fft_output[output_start..],
                    new_sample_vector: hrtf::Vec3::new(
                        self.direction.x,
                        self.direction.y,
                        self.direction.z,
                    ),
                    prev_sample_vector: hrtf::Vec3::new(
                        self.previous_direction.x,
                        self.previous_direction.y,
                        self.previous_direction.z,
                    ),
                    prev_left_samples: &mut self.prev_left_samples,
                    prev_right_samples: &mut self.prev_right_samples,
                    new_distance_gain: 1.0,
                    prev_distance_gain: 1.0,
                };

                self.renderer.process_samples(context);

                self.previous_direction = self.direction;
                self.fft_input.clear();
            }
        }

        for (i, (left, right)) in self
            .fft_output
            .drain(..proc_info.frames.min(self.fft_output.len()))
            .enumerate()
        {
            outputs[0][i] = left;
            outputs[1][i] = right;
        }

        let (left, rest) = outputs.split_first_mut().unwrap();
        let clear_outputs = self.attenuation_processor.process(
            proc_info.frames,
            left,
            rest[0],
            proc_info.sample_rate_recip,
        );

        if clear_outputs {
            self.attenuation_processor.reset();
            ProcessStatus::ClearAllOutputs
        } else {
            ProcessStatus::OutputsModified
        }
    }

    fn new_stream(
        &mut self,
        stream_info: &firewheel::StreamInfo,
        _store: &mut firewheel::node::ProcStreamCtx,
    ) {
        if stream_info.prev_sample_rate != stream_info.sample_rate {
            let sample_rate = stream_info.sample_rate.get();

            self.renderer = self
                .sphere_source
                .renderer(sample_rate, &self.fft_size)
                .expect("HRIR data should be in a valid format");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use audioadapter_buffers::direct::InterleavedSlice;
    use firewheel::{
        ActivateInfo, FirewheelConfig, FirewheelContext,
        backend::BackendProcessInfo,
        channel_config::ChannelCount,
        diff::Memo,
        node::{NodeID, StreamStatus},
        processor::FirewheelProcessor,
    };
    use std::{num::NonZeroU32, time::Duration};

    const FRAMES: usize = 512;
    const NEAR: Vec3 = Vec3::new(0.0, 0.0, -1.0);
    const FAR: Vec3 = Vec3::new(0.0, 0.0, -23.0);

    /// A graph run by hand, block by block: noise in, through the node, out.
    struct Rig {
        context: FirewheelContext,
        processor: FirewheelProcessor,
        id: NodeID,
        node: Memo<HrtfNode>,
        noise: u32,
    }

    impl Rig {
        fn new(node: HrtfNode) -> Self {
            let mut context = FirewheelContext::new(FirewheelConfig {
                num_graph_inputs: ChannelCount::STEREO,
                ..Default::default()
            });
            let processor = context
                .activate(ActivateInfo {
                    sample_rate: NonZeroU32::new(48_000).unwrap(),
                    max_block_frames: NonZeroU32::new(FRAMES as u32).unwrap(),
                    num_stream_in_channels: 2,
                    num_stream_out_channels: 2,
                    input_to_output_latency_seconds: 0.0,
                })
                .unwrap();
            let id = context.add_node(node.clone(), None).unwrap();
            let (graph_in, graph_out) = (context.graph_in_node_id(), context.graph_out_node_id());
            for (from, to) in [(graph_in, id), (id, graph_out)] {
                context.connect(from, to, &[(0, 0), (1, 1)], false).unwrap();
            }
            Self {
                context,
                processor,
                id,
                node: Memo::new(node),
                noise: 1,
            }
        }

        fn patch(&mut self, change: impl FnOnce(&mut HrtfNode)) {
            change(&mut self.node);
            self.node
                .update_memo(&mut self.context.event_queue(self.id));
        }

        /// The loudness (RMS) of each of the next `count` blocks.
        fn blocks(&mut self, count: usize) -> Vec<f32> {
            self.context.update().unwrap();
            (0..count)
                .map(|_| {
                    let mut input = [0.0_f32; FRAMES * 2];
                    for frame in input.chunks_mut(2) {
                        // xorshift32
                        self.noise ^= self.noise << 13;
                        self.noise ^= self.noise >> 17;
                        self.noise ^= self.noise << 5;
                        frame.fill(self.noise as f32 / u32::MAX as f32 - 0.5);
                    }
                    let mut output = [0.0_f32; FRAMES * 2];
                    self.processor.process(
                        &InterleavedSlice::new(&input, 2, FRAMES).unwrap(),
                        &mut InterleavedSlice::new_mut(&mut output, 2, FRAMES).unwrap(),
                        BackendProcessInfo {
                            frames: FRAMES,
                            process_timestamp: None,
                            duration_since_stream_start: Duration::ZERO,
                            input_stream_status: StreamStatus::empty(),
                            output_stream_status: StreamStatus::empty(),
                            dropped_frames: 0,
                            process_to_playback_delay: None,
                        },
                    );
                    (output.iter().map(|s| s * s).sum::<f32>() / output.len() as f32).sqrt()
                })
                .collect()
        }

        /// The loudness once the smoothing has settled.
        fn settled(&mut self) -> f32 {
            self.blocks(20);
            self.blocks(40).iter().sum::<f32>() / 40.0
        }
    }

    fn at(offset: Vec3) -> HrtfNode {
        HrtfNode {
            offset,
            ..Default::default()
        }
    }

    fn assert_as_loud(what: &str, a: f32, b: f32) {
        assert!((a - b).abs() <= 0.05 * b, "{what}: {a} against {b}");
    }

    #[test]
    fn a_source_built_far_off_is_as_quiet_as_one_moved_there() {
        let near = Rig::new(at(NEAR)).settled();
        let mut moved = Rig::new(at(NEAR));
        moved.settled();
        moved.patch(|node| node.offset = FAR);
        let moved = moved.settled();
        assert!(moved < 0.3 * near, "23 m off {moved}, 1 m off {near}");

        assert_as_loud("built there", Rig::new(at(FAR)).settled(), moved);
    }

    /// The sphere is resampled and transformed once: a node made after another costs next to
    /// nothing.
    #[test]
    fn the_second_node_is_made_without_the_work_of_the_first() {
        // A rate no other test here plays at.
        let made = |rate: u32| {
            let from = std::time::Instant::now();
            let source = HrirSource::from(Subject::Irc1040);
            let _renderer = source.renderer(rate, &FftSize::default()).unwrap();
            from.elapsed()
        };
        let (first, second) = (made(47_000), made(47_000));
        println!("a renderer: {first:?} the first time, {second:?} the second");
        assert!(second * 50 < first, "{second:?} after {first:?}");
    }

    #[test]
    fn a_source_built_far_off_does_not_start_loud() {
        let mut far = Rig::new(at(FAR));
        let start = far.blocks(6).into_iter().fold(0.0, f32::max);
        let settled = far.settled();
        assert!(start < 1.3 * settled, "starts at {start}, then {settled}");
    }

    #[test]
    fn a_change_to_the_attenuation_is_heard_without_a_move() {
        type Change = fn(&mut HrtfNode);
        let changes: [(&str, Change); 3] = [
            ("muffled", |node| node.muffle_cutoff_hz = 200.0),
            ("a shorter reach", |node| {
                node.distance_attenuation.reference_distance = 1.0;
            }),
            ("under the least gain", |node| node.min_gain = 0.5),
        ];
        for (what, change) in changes {
            let mut still = Rig::new(at(FAR));
            let before = still.settled();
            still.patch(change);
            let after = still.settled();
            assert!(after < 0.7 * before, "{what}: {before}, then {after}");

            let mut built = at(FAR);
            change(&mut built);
            assert_as_loud(what, after, Rig::new(built).settled());
        }
    }
}
