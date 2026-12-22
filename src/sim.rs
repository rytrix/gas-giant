//! Atmosphere simulation: vorticity dynamics on a latitude-longitude grid driving
//! high-resolution cloud tracers. See the shaders for the equations.
//!
//! Everything cycles with the step counter: step `s` reads flow state `s % 2` and
//! cloud map `s % 3` and writes the next ones, so the two newest cloud maps can be
//! displayed while a third is being computed a slice at a time.

use crate::gpu::{Gpu, mip_view};
use crate::profile;
use bytemuck::{Pod, Zeroable};
use std::f32::consts::{PI, TAU};
use wgpu::*;

const MAX_STORMS: usize = 16;
/// Combined period of the flow and cloud buffer cycles.
pub const CYCLE: usize = 6;
/// The clouds form on a map no wider than this, then sharpen at full size.
const DRAFT_WIDTH: u32 = 4096;
/// Width of the clouds that show the wind while it develops, before there is a draft.
const SKETCH_WIDTH: u32 = 1024;

/// Step used while running live.
const LIVE_DT: f32 = 0.003;
/// The semi-Lagrangian scheme is stable at any step, so spin-up takes bigger ones.
const SPIN_UP_DT: f32 = 0.012;
/// Steps that develop the flow alone, then with draft clouds, then with final ones.
const SPIN_UP_FLOW: u32 = 800;
const SPIN_UP_DRAFT: u32 = 620;
const SPIN_UP_FINAL: u32 = 180;
/// First step at full size.
const SPIN_UP_FULL: u32 = SPIN_UP_FLOW + SPIN_UP_DRAFT;
const SPIN_UP_STEPS: u32 = SPIN_UP_FULL + SPIN_UP_FINAL;

/// The spot must move at the speed a free vortex would, or the flow tears it apart.
const SPOT_DRIFT: f32 = -0.20;
const SPOT_LAT: f32 = -22.6 * PI / 180.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    dt: f32,
    time: f32,
    step: u32,
    drag: f32,
    forcing: f32,
    inject: f32,
    storm_count: u32,
    spot_aspect: f32,
    spot_moat: f32,
    row_offset: u32,
    _pad: [f32; 2],
    spot: [f32; 4],
    storms: [[f32; 4]; MAX_STORMS],
}

struct Storm {
    lon: f32,
    lat: f32,
    radius: f32,
    strength: f32,
    age: f32,
    life: f32,
}

/// Small deterministic generator (SplitMix64), so a given run is reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

/// A pipeline with one bind group for each point of its buffer cycle.
struct Pass {
    pipeline: ComputePipeline,
    groups: Vec<BindGroup>,
    size: (u32, u32),
}

impl Pass {
    fn run(&self, pass: &mut ComputePass, step: usize) {
        self.run_rows(pass, step, self.size.1);
    }

    fn run_rows(&self, pass: &mut ComputePass, step: usize, rows: u32) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[step % self.groups.len()], &[]);
        pass.dispatch_workgroups(self.size.0, rows, 1);
    }
}

/// Cloud advection variants: which mip level is read and written.
struct CloudPasses {
    init: Pass,
    sketch: Pass,
    /// Turns the sketch into the first draft.
    trace: Pass,
    draft: Pass,
    enlarge: Pass,
    full: Pass,
}

pub struct Sim {
    params: Buffer,
    flow: Vec<Pass>,
    clouds: CloudPasses,
    /// Mip levels that hold the sketch and the draft.
    sketch: u32,
    draft: u32,
    mip_pipeline: ComputePipeline,
    mips: [Vec<(BindGroup, u32, u32)>; 3],
    velocity: [TextureView; 2],
    dye: [TextureView; 3],
    /// Completed steps.
    step: usize,
    /// Slices a live cloud step is cut into, and how much of the next step is done.
    slices: u32,
    progress: u32,
    pending: Params,
    time: f32,
    /// Length of the most recent step.
    pub last_dt: f32,
    storms: Vec<Storm>,
    rng: Rng,
}

/// Long-lived white ovals strung along two southern latitudes.
fn ovals() -> Vec<Storm> {
    [
        (-2.6, -41.6, 0.024),
        (-1.7, -41.6, 0.020),
        (-1.0, -41.6, 0.026),
        (-0.35, -41.6, 0.021),
        (0.25, -41.6, 0.025),
        (1.2, -41.6, 0.022),
        (2.3, -41.6, 0.024),
        (0.7, -33.8, 0.034),
        (-2.1, -33.8, 0.029),
    ]
    .map(|(lon, lat, radius): (f32, f32, f32)| Storm {
        lon,
        lat: lat.to_radians(),
        radius,
        strength: 40.0,
        age: 0.0,
        life: f32::INFINITY,
    })
    .into()
}

/// 64^3 white noise for the forcing and the cloud injector.
fn noise_volume(gpu: &Gpu) -> (TextureView, Sampler) {
    const N: u32 = 64;
    let mut rng = Rng(0x00C1_00D5);
    let texels: Vec<u8> = (0..N * N * N * 4)
        .map(|_| (rng.next() * 256.0) as u8)
        .collect();
    let size = Extent3d {
        width: N,
        height: N,
        depth_or_array_layers: N,
    };
    let texture = gpu.device.create_texture(&TextureDescriptor {
        label: Some("noise"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D3,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let layout = TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(N * 4),
        rows_per_image: Some(N),
    };
    gpu.queue
        .write_texture(texture.as_image_copy(), &texels, layout, size);
    let sampler = gpu.device.create_sampler(&SamplerDescriptor {
        label: Some("noise"),
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::Repeat,
        address_mode_w: AddressMode::Repeat,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..Default::default()
    });
    (texture.create_view(&Default::default()), sampler)
}

/// Three cloud maps, halving the size until they fit in GPU memory.
fn cloud_maps(gpu: &Gpu, mut width: u32, usage: TextureUsages) -> ([Texture; 3], u32) {
    loop {
        let mips = (width / 2).ilog2() - 2;
        let scope = gpu.device.push_error_scope(ErrorFilter::OutOfMemory);
        let maps = [0, 1, 2].map(|_| {
            let size = (width, width / 2);
            gpu.texture("clouds", size, mips, TextureFormat::Rgba16Float, usage)
        });
        if pollster::block_on(scope.pop()).is_none() || width <= 2048 {
            return (maps, width);
        }
        log::warn!("no room for {width}-wide cloud maps, halving them");
        width /= 2;
    }
}

impl Sim {
    pub fn new(gpu: &Gpu, dye_width: u32) -> Self {
        // The Fourier transform keeps a whole row in workgroup memory.
        let limits = gpu.device.limits();
        let fits = limits.max_compute_workgroup_storage_size >= 4096 * 8;
        let w: u32 = if fits { 4096 } else { 2048 };
        let h = w / 2;
        let grid = format!(
            "const W: u32 = {w}u;\nconst H: u32 = {h}u;\nconst LOG_W: u32 = {}u;\n",
            w.ilog2()
        );
        let common = include_str!("shaders/common.wgsl");
        let shared = include_str!("shaders/sim_common.wgsl");
        let flow_source = include_str!("shaders/vorticity.wgsl");
        let flow_module = gpu.shader("vorticity", [common, shared, &grid, flow_source].concat());
        let dye_source = include_str!("shaders/dye.wgsl");
        let dye_module = gpu.shader("dye", [common, shared, dye_source].concat());

        let storage = BufferUsages::STORAGE;
        let cells = (w * h) as u64;
        let params = gpu.buffer("params", size_of::<Params>() as u64, BufferUsages::UNIFORM);
        let table = gpu.buffer_with("latitudes", &profile::lat_table(), storage);
        // wgpu zero-initialises: the flow starts as undisturbed jets.
        let q = [0, 1].map(|_| gpu.buffer("vorticity", cells * 4, storage));
        let spec = gpu.buffer("spectrum", cells * 8, storage);
        let twiddles: Vec<[f32; 2]> = (0..w / 2)
            .map(|k| {
                let a = -std::f64::consts::TAU * k as f64 / w as f64;
                [a.cos() as f32, a.sin() as f32]
            })
            .collect();
        let twiddle = gpu.buffer_with("twiddles", &twiddles, storage);
        let tri = profile::poisson_factors(w as usize, h as usize);
        let factors = gpu.buffer_with("poisson factors", &tri.factors, storage);
        let lower = gpu.buffer_with("poisson sub-diagonal", &tri.lower, storage);

        let usage = TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING;
        let velocity = [0, 1].map(|_| {
            gpu.texture("velocity", (w, h), 1, TextureFormat::Rgba16Float, usage)
                .create_view(&Default::default())
        });
        let sampler = gpu.device.create_sampler(&SamplerDescriptor {
            label: Some("map"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let (noise, noise_sampler) = noise_volume(gpu);

        let flow_pass = |entry: &str, size: (u32, u32), used: &[u32]| {
            let pipeline = gpu.compute(&flow_module, entry);
            let layout = pipeline.get_bind_group_layout(0);
            // Phase 0 and 1 advect; the later stages work on the freshly written state.
            let groups = (0..2)
                .map(|s: usize| {
                    let (from, to) = if entry == "advect" {
                        (s, 1 - s)
                    } else {
                        (1 - s, s)
                    };
                    let all = [
                        params.as_entire_binding(),
                        table.as_entire_binding(),
                        q[from].as_entire_binding(),
                        q[to].as_entire_binding(),
                        spec.as_entire_binding(),
                        twiddle.as_entire_binding(),
                        factors.as_entire_binding(),
                        lower.as_entire_binding(),
                        BindingResource::TextureView(&velocity[s]),
                        BindingResource::TextureView(&velocity[1 - s]),
                        BindingResource::Sampler(&sampler),
                        BindingResource::TextureView(&noise),
                        BindingResource::Sampler(&noise_sampler),
                    ];
                    let entries: Vec<_> =
                        used.iter().map(|&i| (i, all[i as usize].clone())).collect();
                    gpu.bind(&layout, &entries)
                })
                .collect();
            Pass {
                pipeline,
                groups,
                size,
            }
        };
        let flow = vec![
            flow_pass("advect", (w / 8, h / 8), &[0, 1, 2, 3, 8, 10, 11, 12]),
            flow_pass("fft_forward", (h, 1), &[2, 4, 5]),
            flow_pass("solve", (w / 64, 1), &[4, 6, 7]),
            flow_pass("fft_inverse", (h, 1), &[4, 5]),
            flow_pass("derive_velocity", (w / 8, h / 8), &[1, 2, 4, 9]),
        ];

        let (maps, dye_width) = cloud_maps(gpu, dye_width, usage);
        let mip_count = maps[0].mip_level_count();
        let draft = (dye_width / DRAFT_WIDTH).max(1).ilog2();
        let sketch = (dye_width / SKETCH_WIDTH).max(1).ilog2();
        let level = |i: usize, l: u32| mip_view(&maps[i % 3], l);
        let groups_at = |l: u32| ((dye_width >> l) / 8, (dye_width >> l) / 16);
        let cloud_pass = |entry: &str, from: u32, to: u32| {
            let pipeline = gpu.compute(&dye_module, entry);
            let layout = pipeline.get_bind_group_layout(0);
            let groups = (0..CYCLE)
                .map(|s| {
                    // The initial map is what step `s` will read.
                    let out = if entry == "init" {
                        level(s, to)
                    } else {
                        level(s + 1, to)
                    };
                    let input = level(s, from);
                    let mut entries = vec![
                        (1, table.as_entire_binding()),
                        (4, BindingResource::TextureView(&out)),
                    ];
                    if entry == "advect" {
                        entries.extend([
                            (0, params.as_entire_binding()),
                            (2, BindingResource::TextureView(&velocity[(s + 1) % 2])),
                            (3, BindingResource::TextureView(&input)),
                            (5, BindingResource::Sampler(&sampler)),
                            (8, BindingResource::TextureView(&noise)),
                            (9, BindingResource::Sampler(&noise_sampler)),
                        ]);
                    }
                    gpu.bind(&layout, &entries)
                })
                .collect();
            Pass {
                pipeline,
                groups,
                size: groups_at(to),
            }
        };
        let clouds = CloudPasses {
            init: cloud_pass("init", sketch, sketch),
            sketch: cloud_pass("advect", sketch, sketch),
            trace: cloud_pass("advect", sketch, draft),
            draft: cloud_pass("advect", draft, draft),
            enlarge: cloud_pass("advect", draft, 0),
            full: cloud_pass("advect", 0, 0),
        };

        let mip_pipeline = gpu.compute(&dye_module, "downsample");
        let mip_layout = mip_pipeline.get_bind_group_layout(0);
        let mips = [0, 1, 2].map(|i: usize| {
            (1..mip_count)
                .map(|l| {
                    let (src, dst) = (level(i, l - 1), level(i, l));
                    let group = gpu.bind(
                        &mip_layout,
                        &[
                            (6, BindingResource::TextureView(&src)),
                            (7, BindingResource::TextureView(&dst)),
                        ],
                    );
                    (
                        group,
                        (dye_width >> l).div_ceil(8),
                        (dye_width >> l).div_ceil(16),
                    )
                })
                .collect()
        });
        log::info!("flow grid {w}x{h}, cloud map {dye_width}x{}", dye_width / 2);

        Self {
            params,
            flow,
            clouds,
            sketch,
            draft,
            mip_pipeline,
            mips,
            velocity,
            dye: maps.map(|t| t.create_view(&Default::default())),
            step: 0,
            // Quarter-size slices for 8K maps, a few milliseconds each at 16K.
            slices: (dye_width / 1024).clamp(1, 16),
            progress: 0,
            pending: Params::zeroed(),
            time: 0.0,
            last_dt: SPIN_UP_DT,
            storms: ovals(),
            rng: Rng(0x06A5_617A),
        }
    }

    pub fn spin_up_done(&self) -> bool {
        self.step >= SPIN_UP_STEPS as usize
    }

    /// Fraction of the spin-up that is done, in time rather than steps.
    pub fn spin_up_progress(&self) -> f32 {
        // Steps at full size take longer, about in proportion to the map's area.
        let (x, y) = self.clouds.full.size;
        let area = (x * 8 * y * 8) as f32 / (DRAFT_WIDTH * DRAFT_WIDTH / 2) as f32;
        let slow = 0.73 + 0.27 * area;
        let done = |step: u32| {
            step.min(SPIN_UP_FULL) as f32 + step.saturating_sub(SPIN_UP_FULL) as f32 * slow
        };
        (done(self.step as u32) / done(SPIN_UP_STEPS)).min(1.0)
    }

    /// What the unfinished atmosphere is going through, for the loading screen.
    pub fn spin_up_stage(&self) -> &'static str {
        match self.step as u32 {
            0..SPIN_UP_FLOW => "STIRRING UP THE WINDS",
            SPIN_UP_FLOW..SPIN_UP_FULL => "FORMING THE CLOUDS",
            _ => "ADDING FINE DETAIL",
        }
    }

    /// Finest mip level of the cloud maps that has been filled in so far.
    pub fn finest_level(&self) -> u32 {
        match self.step as u32 {
            step if step <= SPIN_UP_FLOW => self.sketch,
            step if step <= SPIN_UP_FULL => self.draft,
            _ => 0,
        }
    }

    /// Mip levels that `finest_level` can return.
    pub fn levels(&self) -> [u32; 3] {
        [self.sketch, self.draft, 0]
    }

    /// Makes the newest unfinished clouds fit to be looked at.
    pub fn prepare_preview(&self, gpu: &Gpu) {
        if self.step > 0 {
            self.submit(gpu, |pass| {
                self.run_mips(pass, self.step, self.finest_level())
            });
        }
    }

    /// Where the display is in the buffer cycle; indexes bind groups built from `shown`.
    pub fn phase(&self) -> usize {
        self.step % CYCLE
    }

    /// Velocity, previous and newest cloud map at a point of the buffer cycle.
    pub fn shown(&self, phase: usize) -> [&TextureView; 3] {
        [
            &self.velocity[phase % 2],
            &self.dye[(phase + 2) % 3],
            &self.dye[phase % 3],
        ]
    }

    /// Simulation time on display, `blend` of the way between the two newest states.
    pub fn shown_time(&self, blend: f32) -> f32 {
        if !self.spin_up_done() {
            // Hold the small cloud cells still: at this pace they would only flicker.
            return (SPIN_UP_STEPS - 2) as f32 * SPIN_UP_DT + LIVE_DT;
        }
        self.time - self.last_dt * (1.0 - blend)
    }

    /// Longitude of the great spot in the rotating frame.
    pub fn spot_lon(&self) -> f32 {
        (self.time * SPOT_DRIFT + PI).rem_euclid(TAU) - PI
    }

    fn update_storms(&mut self, dt: f32) {
        for s in &mut self.storms {
            s.age += dt;
            // Vortices ride the local wind but lag it, like any planetary wave.
            let speed = profile::wind_at(s.lat) / s.lat.cos() - 0.16;
            s.lon = (s.lon + speed * dt + PI).rem_euclid(TAU) - PI;
        }
        self.storms.retain(|s| s.age < s.life);
        // Bright convective plumes break out mostly in the turbulent belts.
        if self.storms.len() < MAX_STORMS && self.rng.next() < dt * 9.0 {
            let belts = [
                -15.0, -13.0, -9.0, 13.0, 15.0, 27.0, -30.0, -41.0, 40.0, -55.0, 52.0, 66.0, -68.0,
            ];
            let pick = (self.rng.next() * belts.len() as f32) as usize;
            let lat = (belts[pick.min(belts.len() - 1)] + self.rng.range(-2.0, 2.0)).to_radians();
            // Mostly anticyclones; the sign flips with the hemisphere.
            let spin = if self.rng.next() < 0.75 {
                -lat.signum()
            } else {
                lat.signum()
            };
            self.storms.push(Storm {
                lon: self.rng.range(-PI, PI),
                lat,
                radius: self.rng.range(0.008, 0.024),
                strength: spin * self.rng.range(50.0, 140.0),
                age: 0.0,
                life: self.rng.range(0.25, 0.8),
            });
        }
    }

    fn write_params(&self, gpu: &Gpu, row_offset: u32) {
        let params = Params {
            row_offset,
            ..self.pending
        };
        gpu.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    fn submit(&self, gpu: &Gpu, work: impl FnOnce(&mut ComputePass)) {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        work(&mut encoder.begin_compute_pass(&Default::default()));
        gpu.queue.submit([encoder.finish()]);
    }

    /// Fixes the parameters of the next step and advances the flow.
    fn begin(&mut self, dt: f32) {
        self.update_storms(dt);
        let mut storms = [[0.0; 4]; MAX_STORMS];
        for (slot, s) in storms.iter_mut().zip(&self.storms) {
            let envelope = if s.life.is_finite() {
                (PI * s.age / s.life).sin()
            } else {
                1.0
            };
            *slot = [s.lon, s.lat, s.radius, s.strength * envelope];
        }
        self.pending = Params {
            dt,
            time: self.time,
            step: self.step as u32,
            drag: 0.10,
            forcing: 17.0,
            inject: 0.17,
            storm_count: self.storms.len() as u32,
            spot_aspect: 1.35,
            spot_moat: 3.0,
            row_offset: 0,
            _pad: [0.0; 2],
            spot: [self.spot_lon(), SPOT_LAT, 0.078, 75.0],
            storms,
        };
    }

    fn run_flow(&self, pass: &mut ComputePass) {
        if self.step == 0 {
            // Phase 1 fills the velocity that the first step reads.
            self.flow[4].run(pass, 1);
        }
        for stage in &self.flow {
            stage.run(pass, self.step);
        }
    }

    /// Fills the levels below `from` of the map that `step` reads.
    fn run_mips(&self, pass: &mut ComputePass, step: usize, from: u32) {
        pass.set_pipeline(&self.mip_pipeline);
        for (group, x, y) in &self.mips[step % 3][from as usize..] {
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(*x, *y, 1);
        }
    }

    fn finish(&mut self) {
        self.step += 1;
        self.time += self.pending.dt;
        self.last_dt = self.pending.dt;
        self.progress = 0;
    }

    /// One large step towards a developed atmosphere.
    pub fn spin_up_step(&mut self, gpu: &Gpu) {
        // The final steps are live-sized and leave both maps ready for display.
        let step = self.step as u32;
        let left = SPIN_UP_STEPS.saturating_sub(step);
        self.begin(if left <= 2 { LIVE_DT } else { SPIN_UP_DT });
        self.write_params(gpu, 0);
        self.submit(gpu, |pass| {
            self.run_flow(pass);
            if step == 0 {
                self.clouds.init.run(pass, self.step);
            }
            if step < SPIN_UP_FLOW {
                self.clouds.sketch.run(pass, self.step);
            } else if step == SPIN_UP_FLOW {
                self.clouds.trace.run(pass, self.step);
            } else if step == SPIN_UP_FULL {
                self.clouds.enlarge.run(pass, self.step);
            } else if step > SPIN_UP_FULL {
                self.clouds.full.run(pass, self.step);
            } else {
                self.clouds.draft.run(pass, self.step);
            }
            if left <= 2 {
                self.run_mips(pass, self.step + 1, 0);
            }
        });
        self.finish();
    }

    /// Works on the next step until `fraction` of it is done, a little per call, so no
    /// single frame pays for all of it. The step takes effect in `complete`.
    pub fn work(&mut self, gpu: &Gpu, fraction: f32) {
        // One unit for the flow, one per slice of the cloud map, one for its mips.
        let units = self.slices + 2;
        let target = ((fraction * units as f32).ceil() as u32).min(units);
        while self.progress < target {
            if self.progress == 0 {
                self.begin(LIVE_DT);
                self.write_params(gpu, 0);
                self.submit(gpu, |pass| self.run_flow(pass));
            } else if self.progress <= self.slices {
                let rows = self.clouds.full.size.1.div_ceil(self.slices);
                self.write_params(gpu, (self.progress - 1) * rows * 8);
                self.submit(gpu, |pass| self.clouds.full.run_rows(pass, self.step, rows));
            } else {
                self.submit(gpu, |pass| self.run_mips(pass, self.step + 1, 0));
            }
            self.progress += 1;
        }
    }

    /// Finishes the step in progress and makes it the newest state.
    pub fn complete(&mut self, gpu: &Gpu) {
        self.work(gpu, 1.0);
        self.finish();
    }
}
