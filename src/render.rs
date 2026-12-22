//! HDR planet pass, bloom pyramid and tone mapping.

use crate::camera::{SQUASH, View};
use crate::gpu::{Gpu, mip_view};
use crate::sim::{CYCLE, Sim};
use crate::volume::{self, Volume};
use bytemuck::{Pod, Zeroable};
use wgpu::*;

const HDR: TextureFormat = TextureFormat::Rgba16Float;
const BLOOM_LEVELS: u32 = 7;
/// Larger than Jupiter's true 0.05 degrees so the disc reads on screen.
const SUN_ANGULAR_RADIUS: f32 = 0.0035;
const SUN_INTENSITY: f32 = 1.2;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    cam_pos: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    sun: [f32; 4],
    rotation: f32,
    blend: f32,
    dt: f32,
    samples: u32,
    resolution: [f32; 2],
    volume: f32,
    sky: f32,
    time: f32,
    exposure: f32,
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Post {
    fade: f32,
    bloom: f32,
    encode_srgb: f32,
    frame: f32,
    slider: [f32; 4],
    stops: f32,
    range: f32,
    slider_opacity: f32,
    _pad: f32,
}

/// The exposure slider, in pixels from the top left of the window.
#[derive(Clone, Copy)]
pub struct Slider {
    pub x: f32,
    pub top: f32,
    pub bottom: f32,
    /// Size of its parts relative to a window 1080 pixels high.
    pub unit: f32,
}

impl Slider {
    /// Stops up and down from normal exposure. The interior of the planet is a million
    /// times brighter than its clouds by day, and those outshine the night as much.
    pub const RANGE: f32 = 24.0;

    pub fn new(width: u32, height: u32) -> Self {
        let (w, h) = (width as f32, height as f32);
        let unit = (h / 1080.0).max(0.7);
        Self {
            x: w - 44.0 * unit,
            top: h * 0.28,
            bottom: h * 0.72,
            unit,
        }
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        let margin = 24.0 * self.unit;
        (x - self.x).abs() < margin && y > self.top - margin && y < self.bottom + margin
    }

    /// Stops of exposure at a height on the slider.
    pub fn stops(&self, y: f32) -> f32 {
        let t = (self.bottom - y) / (self.bottom - self.top);
        let stops = (t.clamp(0.0, 1.0) * 2.0 - 1.0) * Self::RANGE;
        // Normal exposure is easy to find again.
        if stops.abs() < 0.6 { 0.0 } else { stops }
    }
}

/// Everything that depends on the output size.
struct Targets {
    size: (u32, u32),
    hdr: TextureView,
    levels: Vec<TextureView>,
    down: Vec<BindGroup>,
    up: Vec<BindGroup>,
    composite: BindGroup,
}

pub struct Frame<'a> {
    pub view: &'a View,
    pub rotation: f64,
    /// Position between the two newest simulation states, 0..1.
    pub blend: f32,
    /// Stops of exposure, for the slider, and the same as a factor.
    pub stops: f32,
    pub exposure: f32,
    /// 0 is a black picture, 1 the normal one.
    pub fade: f32,
    /// How clearly the exposure slider shows.
    pub slider: f32,
    pub samples: u32,
    pub index: u32,
}

pub struct Renderer {
    planet: RenderPipeline,
    planet_groups: Vec<BindGroup>,
    down: RenderPipeline,
    up: RenderPipeline,
    composite: RenderPipeline,
    globals: Buffer,
    post: Buffer,
    sampler: Sampler,
    encode_srgb: bool,
    targets: Targets,
    volume: Volume,
}

impl Renderer {
    pub fn new(
        gpu: &Gpu,
        sim: &Sim,
        format: TextureFormat,
        size: (u32, u32),
        volume_scale: f32,
    ) -> Self {
        let common = include_str!("shaders/common.wgsl");
        let planet_module = gpu.shader(
            "planet",
            [
                common,
                include_str!("shaders/clouds.wgsl"),
                include_str!("shaders/planet.wgsl"),
            ]
            .concat(),
        );
        let post_module = gpu.shader("post", [common, include_str!("shaders/post.wgsl")].concat());

        let globals = gpu.buffer(
            "globals",
            size_of::<Globals>() as u64,
            BufferUsages::UNIFORM,
        );
        let post = gpu.buffer("post", size_of::<Post>() as u64, BufferUsages::UNIFORM);
        let map_sampler = gpu.device.create_sampler(&SamplerDescriptor {
            label: Some("clouds"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        let sampler = gpu.device.create_sampler(&SamplerDescriptor {
            label: Some("post"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        let planet = gpu.fullscreen(&planet_module, "fs", HDR, None);
        let layout = planet.get_bind_group_layout(0);
        let volume = Volume::new(gpu, sim, size, volume_scale);
        let planet_groups = (0..CYCLE)
            .map(|phase| {
                let [velocity, older, newest] = sim.shown(phase);
                gpu.bind(
                    &layout,
                    &[
                        (0, globals.as_entire_binding()),
                        (1, BindingResource::TextureView(velocity)),
                        (2, BindingResource::TextureView(older)),
                        (3, BindingResource::TextureView(newest)),
                        (4, BindingResource::Sampler(&map_sampler)),
                        (5, BindingResource::TextureView(&volume.noise_view)),
                        (6, BindingResource::Sampler(&volume.tile)),
                    ],
                )
            })
            .collect();

        // Each upsample is averaged with the level it lands on.
        let half = BlendComponent {
            src_factor: BlendFactor::Constant,
            dst_factor: BlendFactor::OneMinusConstant,
            operation: BlendOperation::Add,
        };
        let down = gpu.fullscreen(&post_module, "down", HDR, None);
        let up = gpu.fullscreen(
            &post_module,
            "up",
            HDR,
            Some(BlendState {
                color: half,
                alpha: half,
            }),
        );
        let composite = gpu.fullscreen(&post_module, "composite", format, None);
        let targets = Self::targets(gpu, size, [&down, &up, &composite], &sampler, &post);
        Self {
            planet,
            planet_groups,
            down,
            up,
            composite,
            globals,
            post,
            sampler,
            encode_srgb: format.remove_srgb_suffix() == format,
            targets,
            volume,
        }
    }

    fn targets(
        gpu: &Gpu,
        (w, h): (u32, u32),
        [down, up, composite]: [&RenderPipeline; 3],
        sampler: &Sampler,
        post: &Buffer,
    ) -> Targets {
        let usage = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
        let hdr = gpu
            .texture("hdr", (w, h), 1, HDR, usage)
            .create_view(&Default::default());
        let half = ((w / 2).max(1), (h / 2).max(1));
        let count = BLOOM_LEVELS.min(half.0.max(half.1).ilog2() + 1);
        let pyramid = gpu.texture("bloom", half, count, HDR, usage);
        let levels: Vec<_> = (0..count).map(|i| mip_view(&pyramid, i)).collect();
        let bind = |pipeline: &RenderPipeline, view: &TextureView| {
            gpu.bind(
                &pipeline.get_bind_group_layout(0),
                &[
                    (0, BindingResource::TextureView(view)),
                    (1, BindingResource::Sampler(sampler)),
                ],
            )
        };
        Targets {
            size: (w, h),
            down: (0..levels.len())
                .map(|i| bind(down, if i == 0 { &hdr } else { &levels[i - 1] }))
                .collect(),
            up: (1..levels.len()).map(|i| bind(up, &levels[i])).collect(),
            composite: gpu.bind(
                &composite.get_bind_group_layout(0),
                &[
                    (0, BindingResource::TextureView(&hdr)),
                    (1, BindingResource::Sampler(sampler)),
                    (2, BindingResource::TextureView(&levels[0])),
                    (3, post.as_entire_binding()),
                ],
            ),
            hdr,
            levels,
        }
    }

    /// Trade cloud resolution for speed when they take over `budget` milliseconds.
    pub fn limit_cloud_time(&mut self, gpu: &Gpu, budget: f32) {
        self.volume.limit_time(gpu, budget);
    }

    pub fn resize(&mut self, gpu: &Gpu, size: (u32, u32)) {
        if size != self.targets.size {
            self.targets = Self::targets(
                gpu,
                size,
                [&self.down, &self.up, &self.composite],
                &self.sampler,
                &self.post,
            );
        }
        self.volume.resize(gpu, size);
    }

    pub fn draw(&mut self, gpu: &Gpu, sim: &Sim, frame: &Frame, output: &TextureView) {
        let (w, h) = self.targets.size;
        let v = frame.view;
        let tan = (v.fov_y * 0.5).tan();
        let altitude = (v.position * SQUASH).length() - 1.0;
        let weight = volume::weight(altitude);
        let globals = Globals {
            cam_pos: v.position.as_vec3().extend(SUN_ANGULAR_RADIUS).to_array(),
            cam_right: (v.right * tan * w as f32 / h as f32).extend(0.0).to_array(),
            cam_up: (v.up * tan).extend(0.0).to_array(),
            cam_fwd: v.forward.extend(2.0 * tan / h as f32).to_array(),
            sun: v.sun.extend(SUN_INTENSITY).to_array(),
            rotation: frame.rotation as f32,
            blend: frame.blend,
            dt: sim.last_dt,
            samples: frame.samples,
            resolution: [w as f32, h as f32],
            volume: weight,
            // Blue sky fades in on the way down.
            sky: 15.0 * volume::weight(altitude * 1.2),
            time: sim.shown_time(frame.blend),
            exposure: frame.exposure,
            _pad: [0.0; 2],
        };
        gpu.queue
            .write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        let slider = Slider::new(w, h);
        let post = Post {
            fade: frame.fade,
            bloom: 0.035,
            encode_srgb: self.encode_srgb as u32 as f32,
            frame: (frame.index % 1024) as f32,
            slider: [slider.x, slider.top, slider.bottom, slider.unit],
            stops: frame.stops,
            range: Slider::RANGE,
            slider_opacity: frame.slider,
            _pad: 0.0,
        };
        gpu.queue
            .write_buffer(&self.post, 0, bytemuck::bytes_of(&post));

        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        if weight > 0.0 {
            self.volume
                .render(gpu, sim, &mut encoder, frame, SUN_INTENSITY);
        } else {
            self.volume.reset();
        }
        let mut pass = |view: &TextureView,
                        load: LoadOp<Color>,
                        pipeline: &RenderPipeline,
                        group: &BindGroup,
                        mix: f64| {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load,
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.set_blend_constant(Color {
                r: mix,
                g: mix,
                b: mix,
                a: mix,
            });
            pass.draw(0..3, 0..1);
        };
        let clear = LoadOp::Clear(Color::BLACK);
        let t = &self.targets;
        // Nothing outside is visible from deep below the clouds.
        let buried = altitude < -0.035;
        if !buried {
            let group = &self.planet_groups[sim.phase()];
            pass(&t.hdr, clear, &self.planet, group, 0.0);
        }
        if weight > 0.0 {
            let (pipeline, group) = self.volume.overlay();
            let load = if buried { clear } else { LoadOp::Load };
            pass(&t.hdr, load, pipeline, group, 0.0);
        }
        for (view, group) in t.levels.iter().zip(&t.down) {
            pass(view, clear, &self.down, group, 0.0);
        }
        for i in (0..t.up.len()).rev() {
            pass(&t.levels[i], LoadOp::Load, &self.up, &t.up[i], 0.55);
        }
        pass(output, clear, &self.composite, &t.composite, 0.0);
        gpu.queue.submit([encoder.finish()]);
        if weight > 0.0 {
            self.volume.submitted();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slider_spans_its_range() {
        for (w, h) in [(1920, 1080), (640, 400), (3840, 2160)] {
            let s = Slider::new(w, h);
            assert!(s.contains(s.x, s.top) && s.contains(s.x, s.bottom));
            assert!(!s.contains(w as f32 * 0.5, h as f32 * 0.5));
            assert_eq!(s.stops(s.top), Slider::RANGE);
            assert_eq!(s.stops(s.bottom + 50.0), -Slider::RANGE);
            assert_eq!(s.stops((s.top + s.bottom) * 0.5), 0.0);
        }
    }
}
