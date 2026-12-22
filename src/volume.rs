//! The cloud volume seen from inside the atmosphere. See volume.wgsl.

use crate::camera::SQUASH;
use crate::gpu::Gpu;
use crate::render::Frame;
use crate::sim::{CYCLE, Sim};
use bytemuck::{Pod, Zeroable};
use glam::{DQuat, DVec3, Vec3};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use wgpu::*;

const HDR: TextureFormat = TextureFormat::Rgba16Float;
const NOISE_SIZE: u32 = 128;
const MAP_SIZE: u32 = 1024;
/// Noise tiles per planet radius: broad towers, billows, fine and
/// medium erosion, cirrus, then two very fine octaves for clouds close by.
const NOISE_FREQUENCY: [f64; 7] = [21.7, 118.3, 1130.0, 391.0, 26.3, 4270.0, 17900.0];
pub const FLASHES: usize = 2;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    eye: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    fwd: [f32; 4],
    sun: [f32; 4],
    prev_right: [f32; 4],
    prev_up: [f32; 4],
    prev_fwd: [f32; 4],
    moved: [f32; 4],
    map_east: [f32; 4],
    map_north: [f32; 4],
    map_up: [f32; 4],
    noise: [[f32; 4]; 7],
    flash: [[f32; 4]; FLASHES],
    tan: [f32; 2],
    prev_tan: [f32; 2],
    jitter: [f32; 2],
    size: [f32; 2],
    frame: u32,
    blend: f32,
    dt: f32,
    pixel: f32,
    time: f32,
    exposure: f32,
    exposed: f32,
    _pad: f32,
}

/// A lightning flash at a fixed place in the (stretched) planet frame.
#[derive(Clone, Copy, Default)]
pub struct Flash {
    pub position: DVec3,
    pub power: f32,
}

/// The camera in the unstretched planet frame, kept for reprojection.
#[derive(Clone, Copy)]
struct Pose {
    position: DVec3,
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
    tan: [f32; 2],
}

/// Times the ray march on the GPU, and lowers its resolution to fit a budget.
struct Governor {
    queries: QuerySet,
    resolved: Buffer,
    staging: Buffer,
    /// Nanoseconds per timestamp tick.
    period: f32,
    state: Arc<AtomicU8>,
    budget: f32,
    /// Fraction of the full ray-march resolution in use, per side.
    scale: f32,
}

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const READY: u8 = 2;

impl Governor {
    fn new(gpu: &Gpu, budget: f32) -> Option<Self> {
        if !gpu.device.features().contains(Features::TIMESTAMP_QUERY) {
            return None;
        }
        Some(Self {
            queries: gpu.device.create_query_set(&QuerySetDescriptor {
                label: Some("ray march time"),
                ty: QueryType::Timestamp,
                count: 2,
            }),
            resolved: gpu.buffer(
                "ray march time",
                16,
                BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            ),
            staging: gpu.buffer("ray march time", 16, BufferUsages::MAP_READ),
            period: gpu.queue.get_timestamp_period(),
            state: Arc::new(AtomicU8::new(IDLE)),
            budget,
            scale: 0.8,
        })
    }

    /// Picks up the last measurement, if one has arrived, and adapts to it.
    fn adapt(&mut self) {
        if self.state.load(Ordering::Acquire) != READY {
            return;
        }
        let ticks = self.staging.slice(..).get_mapped_range().ok().map(|bytes| {
            let time = |i: usize| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            time(8).saturating_sub(time(0))
        });
        self.staging.unmap();
        self.state.store(IDLE, Ordering::Release);
        if let Some(ticks) = ticks.filter(|t| *t > 0) {
            let ms = ticks as f32 * self.period * 1e-6;
            // Cost follows the pixel count. Drop fast, recover gently.
            let ideal = self.scale * (self.budget / ms).sqrt();
            let rate = if ideal < self.scale { 0.5 } else { 0.06 };
            self.scale = (self.scale + (ideal - self.scale) * rate).clamp(0.4, 1.0);
            log::debug!("ray march {ms:.2} ms, scale {:.2}", self.scale);
        }
    }

    /// Copies the timestamps somewhere readable. Call `submitted` after the submit.
    fn collect(&self, encoder: &mut CommandEncoder) {
        if self.state.load(Ordering::Acquire) == IDLE {
            encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
            encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.staging, 0, 16);
        }
    }

    fn submitted(&self) {
        if self.state.load(Ordering::Acquire) == IDLE {
            self.state.store(MAPPING, Ordering::Release);
            let state = self.state.clone();
            self.staging
                .slice(..)
                .map_async(MapMode::Read, move |result| {
                    state.store(if result.is_ok() { READY } else { IDLE }, Ordering::Release);
                });
        }
    }
}

struct Targets {
    size: (u32, u32),
    march_size: (u32, u32),
    march: BindGroup,
    /// Indexed by the history texture being written.
    resolve: [BindGroup; 2],
    overlay: [BindGroup; 2],
}

pub struct Volume {
    uniforms: Buffer,
    overlay_uniforms: Buffer,
    map: ComputePipeline,
    map_groups: Vec<BindGroup>,
    march: ComputePipeline,
    resolve: ComputePipeline,
    overlay: RenderPipeline,
    map_view: TextureView,
    pub noise_view: TextureView,
    pub tile: Sampler,
    edge: Sampler,
    targets: Targets,
    scale: f32,
    governor: Option<Governor>,
    previous: Option<Pose>,
    current: usize,
    frame: u32,
    /// Exposure of the last frame, which the history was drawn with.
    exposure: f32,
}

/// How much of the picture the volume provides: none from orbit, all within the clouds.
pub fn weight(altitude: f64) -> f32 {
    let t = ((altitude.max(1e-4) / 0.018).ln() / (0.075f64 / 0.018).ln()).clamp(0.0, 1.0) as f32;
    1.0 - t * t * (3.0 - 2.0 * t)
}

fn four(v: Vec3, w: f32) -> [f32; 4] {
    v.extend(w).to_array()
}

/// Low-discrepancy sequence in [0, 1).
fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

fn noise_texture(gpu: &Gpu) -> TextureView {
    let mips = NOISE_SIZE.ilog2() - 1;
    let texture = gpu.device.create_texture(&TextureDescriptor {
        label: Some("cloud noise"),
        size: Extent3d {
            width: NOISE_SIZE,
            height: NOISE_SIZE,
            depth_or_array_layers: NOISE_SIZE,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: TextureDimension::D3,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let source = [
        include_str!("shaders/common.wgsl"),
        include_str!("shaders/noise.wgsl"),
    ]
    .concat();
    let module = gpu.shader("noise", source);
    let generate = gpu.compute(&module, "generate");
    let shrink = gpu.compute(&module, "shrink");
    let views: Vec<_> = (0..mips)
        .map(|i| crate::gpu::mip_view(&texture, i))
        .collect();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for level in 0..mips as usize {
            let out = (0, BindingResource::TextureView(&views[level]));
            let (pipeline, entries) = if level == 0 {
                (&generate, vec![out])
            } else {
                (
                    &shrink,
                    vec![out, (1, BindingResource::TextureView(&views[level - 1]))],
                )
            };
            let group = gpu.bind(&pipeline.get_bind_group_layout(0), &entries);
            let n = (NOISE_SIZE >> level).div_ceil(4);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(n, n, n);
        }
    }
    gpu.queue.submit([encoder.finish()]);
    texture.create_view(&Default::default())
}

impl Volume {
    /// `scale` is the ray-march resolution relative to the output.
    pub fn new(gpu: &Gpu, sim: &Sim, size: (u32, u32), scale: f32) -> Self {
        let source = [
            include_str!("shaders/common.wgsl"),
            include_str!("shaders/clouds.wgsl"),
            include_str!("shaders/volume.wgsl"),
        ]
        .concat();
        let module = gpu.shader("volume", source);
        let overlay_module = gpu.shader("overlay", include_str!("shaders/overlay.wgsl").into());
        let map = gpu.compute(&module, "local_map");
        let march = gpu.compute(&module, "raymarch");
        let resolve = gpu.compute(&module, "resolve");
        let over = BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::SrcAlpha,
            operation: BlendOperation::Add,
        };
        let overlay = gpu.fullscreen(
            &overlay_module,
            "overlay",
            HDR,
            Some(BlendState {
                color: over,
                alpha: over,
            }),
        );

        let uniforms = gpu.buffer(
            "volume",
            size_of::<Uniforms>() as u64,
            BufferUsages::UNIFORM,
        );
        let overlay_uniforms = gpu.buffer("overlay", 16, BufferUsages::UNIFORM);
        let sampler = |u: AddressMode, v: AddressMode| {
            gpu.device.create_sampler(&SamplerDescriptor {
                address_mode_u: u,
                address_mode_v: v,
                address_mode_w: u,
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                mipmap_filter: MipmapFilterMode::Linear,
                ..Default::default()
            })
        };
        let globe = sampler(AddressMode::Repeat, AddressMode::ClampToEdge);
        let tile = sampler(AddressMode::Repeat, AddressMode::Repeat);
        let edge = sampler(AddressMode::ClampToEdge, AddressMode::ClampToEdge);

        let usage = TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING;
        let map_view = gpu
            .texture("local weather", (MAP_SIZE, MAP_SIZE), 1, HDR, usage)
            .create_view(&Default::default());
        let map_groups = (0..CYCLE)
            .map(|phase| {
                let [velocity, older, newest] = sim.shown(phase);
                gpu.bind(
                    &map.get_bind_group_layout(0),
                    &[
                        (0, uniforms.as_entire_binding()),
                        (1, BindingResource::Sampler(&globe)),
                        (2, BindingResource::TextureView(velocity)),
                        (3, BindingResource::TextureView(older)),
                        (4, BindingResource::TextureView(newest)),
                        (5, BindingResource::TextureView(&map_view)),
                    ],
                )
            })
            .collect();
        let noise_view = noise_texture(gpu);
        let targets = Self::targets(
            gpu,
            size,
            scale,
            (&march, &resolve, &overlay),
            (&uniforms, &overlay_uniforms),
            (&map_view, &noise_view),
            (&tile, &edge),
        );
        Self {
            uniforms,
            overlay_uniforms,
            map,
            map_groups,
            march,
            resolve,
            overlay,
            map_view,
            noise_view,
            tile,
            edge,
            targets,
            scale,
            governor: None,
            exposure: 1.0,
            previous: None,
            current: 0,
            frame: 0,
        }
    }

    fn targets(
        gpu: &Gpu,
        size: (u32, u32),
        scale: f32,
        (march, resolve, overlay): (&ComputePipeline, &ComputePipeline, &RenderPipeline),
        (uniforms, overlay_uniforms): (&Buffer, &Buffer),
        (map, noise): (&TextureView, &TextureView),
        (tile, edge): (&Sampler, &Sampler),
    ) -> Targets {
        let part = |n: u32| ((n as f32 * scale).ceil() as u32).max(1);
        let march_size = (part(size.0), part(size.1));
        let usage = TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING;
        let make = |label, size, format| {
            gpu.texture(label, size, 1, format, usage)
                .create_view(&Default::default())
        };
        let color = make("volume color", march_size, HDR);
        let depth = make("volume depth", march_size, TextureFormat::R32Float);
        let history = [0, 1].map(|_| make("volume history", size, HDR));
        Targets {
            size,
            march_size,
            march: gpu.bind(
                &march.get_bind_group_layout(0),
                &[
                    (0, uniforms.as_entire_binding()),
                    (6, BindingResource::TextureView(map)),
                    (7, BindingResource::TextureView(noise)),
                    (8, BindingResource::Sampler(tile)),
                    (9, BindingResource::TextureView(&color)),
                    (10, BindingResource::TextureView(&depth)),
                    (14, BindingResource::Sampler(edge)),
                ],
            ),
            resolve: [0, 1].map(|out: usize| {
                gpu.bind(
                    &resolve.get_bind_group_layout(0),
                    &[
                        (0, uniforms.as_entire_binding()),
                        (9, BindingResource::TextureView(&history[out])),
                        (11, BindingResource::TextureView(&color)),
                        (12, BindingResource::TextureView(&depth)),
                        (13, BindingResource::TextureView(&history[1 - out])),
                        (14, BindingResource::Sampler(edge)),
                    ],
                )
            }),
            overlay: [0, 1].map(|i: usize| {
                gpu.bind(
                    &overlay.get_bind_group_layout(0),
                    &[
                        (0, overlay_uniforms.as_entire_binding()),
                        (1, BindingResource::TextureView(&history[i])),
                    ],
                )
            }),
        }
    }

    pub fn resize(&mut self, gpu: &Gpu, size: (u32, u32)) {
        if size != self.targets.size {
            self.targets = Self::targets(
                gpu,
                size,
                self.scale,
                (&self.march, &self.resolve, &self.overlay),
                (&self.uniforms, &self.overlay_uniforms),
                (&self.map_view, &self.noise_view),
                (&self.tile, &self.edge),
            );
            self.previous = None;
        }
    }

    /// Keep the ray march within `budget` milliseconds by lowering its resolution.
    pub fn limit_time(&mut self, gpu: &Gpu, budget: f32) {
        self.governor = Governor::new(gpu, budget);
    }

    /// Call once the encoder passed to `render` has been submitted.
    pub fn submitted(&self) {
        if let Some(governor) = &self.governor {
            governor.submitted();
        }
    }

    /// Forget accumulated frames; call when the volume is not being shown.
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Renders the volume into its history buffer.
    pub fn render(
        &mut self,
        gpu: &Gpu,
        sim: &Sim,
        encoder: &mut CommandEncoder,
        frame: &Frame,
        sun_intensity: f32,
    ) {
        let view = frame.view;
        let (w, h) = self.targets.size;
        let part = self.governor.as_mut().map_or(1.0, |g| {
            g.adapt();
            g.scale
        });
        let (full_w, full_h) = self.targets.march_size;
        let march = [full_w, full_h].map(|n| ((n as f32 * part).ceil() as u32).clamp(1, n));
        let size = march.map(|n| n as f32);
        let to_planet = DQuat::from_rotation_z(-frame.rotation);
        let turn = |v: Vec3| (to_planet * v.as_dvec3()).as_vec3();
        let tan_y = (view.fov_y * 0.5).tan();
        let pose = Pose {
            position: to_planet * view.position,
            right: turn(view.right),
            up: turn(view.up),
            fwd: turn(view.forward),
            tan: [tan_y * w as f32 / h as f32, tan_y],
        };
        let eye = pose.position * SQUASH;
        let altitude = eye.length() - 1.0;

        // Map axes: any tangent basis works; prefer east/north away from the poles.
        let zenith = eye.normalize();
        let side = if zenith.z.abs() > 0.999 {
            DVec3::Y
        } else {
            DVec3::Z
        };
        let east = side.cross(zenith).normalize();
        let north = zenith.cross(east);
        let horizon = (2.0 * altitude.max(0.0)).sqrt();
        let extent = (horizon * 1.15 + 0.13).min(0.97) as f32;

        let previous = self.previous.unwrap_or(pose);
        let index = self.frame % 64 + 1;
        let uniforms = Uniforms {
            eye: four(eye.as_vec3(), altitude as f32),
            right: four(pose.right, 0.0),
            up: four(pose.up, 0.0),
            fwd: four(pose.fwd, 0.0),
            sun: four(turn(view.sun), sun_intensity),
            prev_right: four(previous.right, 0.0),
            prev_up: four(previous.up, 0.0),
            prev_fwd: four(previous.fwd, 0.0),
            moved: four(
                (pose.position - previous.position).as_vec3(),
                self.previous.is_some() as u32 as f32,
            ),
            map_east: four(east.as_vec3(), 1.0 / extent),
            map_north: four(north.as_vec3(), 0.0),
            map_up: four(zenith.as_vec3(), 0.0),
            noise: std::array::from_fn(|i| {
                let f = NOISE_FREQUENCY[i];
                // Cirrus is stretched along the wind; see `cirrus` in the shader.
                let stretch = DVec3::new(1.0, 1.0, if i == 4 { 3.6 } else { 1.0 });
                four(
                    (eye * stretch * f).map(|c| c.rem_euclid(1.0)).as_vec3(),
                    f as f32,
                )
            }),
            flash: view
                .flashes
                .map(|f| four((f.position - eye).as_vec3(), f.power)),
            tan: pose.tan,
            prev_tan: previous.tan,
            jitter: [halton(index, 2) - 0.5, halton(index, 3) - 0.5],
            size,
            frame: self.frame,
            blend: frame.blend,
            dt: sim.last_dt,
            pixel: 2.0 * tan_y / size[1],
            time: view.time,
            exposure: frame.exposure,
            exposed: frame.exposure / self.exposure,
            _pad: 0.0,
        };
        gpu.queue
            .write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        self.exposure = frame.exposure;
        let overlay = [weight(altitude), 0.0, 0.0, 0.0];
        gpu.queue
            .write_buffer(&self.overlay_uniforms, 0, bytemuck::bytes_of(&overlay));

        self.previous = Some(pose);
        self.frame = self.frame.wrapping_add(1);
        self.current ^= 1;
        let work = [
            (&self.map, &self.map_groups[sim.phase()], [MAP_SIZE; 2]),
            (&self.march, &self.targets.march, march),
            (&self.resolve, &self.targets.resolve[self.current], [w, h]),
        ];
        for (i, (pipeline, group, [x, y])) in work.into_iter().enumerate() {
            let timed = self.governor.as_ref().filter(|_| i == 1);
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: None,
                timestamp_writes: timed.map(|g| ComputePassTimestampWrites {
                    query_set: &g.queries,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(x.div_ceil(8), y.div_ceil(8), 1);
        }
        if let Some(governor) = &self.governor {
            governor.collect(encoder);
        }
    }

    /// Pipeline and bindings that lay the finished volume over the frame.
    pub fn overlay(&self) -> (&RenderPipeline, &BindGroup) {
        (&self.overlay, &self.targets.overlay[self.current])
    }
}

/// Schedules lightning around a camera deep in the atmosphere.
pub struct Lightning {
    bolts: [Bolt; FLASHES],
    seed: u32,
}

#[derive(Clone, Copy, Default)]
struct Bolt {
    position: DVec3,
    age: f32,
    wait: f32,
    power: f32,
}

impl Lightning {
    pub fn new() -> Self {
        Self {
            bolts: [
                Bolt {
                    wait: 1.0,
                    ..Default::default()
                },
                Bolt {
                    wait: 2.4,
                    ..Default::default()
                },
            ],
            seed: 1,
        }
    }

    /// `eye` is the camera in the stretched planet frame.
    pub fn update(&mut self, seconds: f32, eye: DVec3) -> [Flash; FLASHES] {
        let seed = &mut self.seed;
        let mut random = || {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*seed >> 8) as f64 / (1u32 << 24) as f64
        };
        self.bolts.each_mut().map(|bolt| {
            bolt.age += seconds;
            if bolt.age > bolt.wait {
                let up = eye.normalize();
                let side = up.any_orthonormal_vector();
                let angle = random() * std::f64::consts::TAU;
                let away = side * angle.cos() + up.cross(side) * angle.sin();
                // Lightning needs water clouds.
                let radius = 1.0 - 0.001 * (14.0 + 9.0 * random());
                bolt.position = (up + away * 0.001 * (5.0 + 26.0 * random())).normalize() * radius;
                bolt.power = 2.5 + 5.0 * random() as f32;
                bolt.wait = 2.5 + 9.0 * random() as f32;
                bolt.age = 0.0;
            }
            // A stroke and two weaker return strokes.
            let stroke = |at: f32, decay: f32| {
                let t = bolt.age - at;
                if t < 0.0 { 0.0 } else { (-t * decay).exp() }
            };
            let glow = stroke(0.0, 22.0) + 0.7 * stroke(0.11, 16.0) + 0.45 * stroke(0.27, 9.0);
            let lit = bolt.power > 0.0 && glow > 0.004;
            Flash {
                position: bolt.position,
                power: if lit { bolt.power * glow } else { 0.0 },
            }
        })
    }
}
