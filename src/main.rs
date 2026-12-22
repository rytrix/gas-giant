//! A photorealistic gas giant: simulated atmosphere, ray-traced in real time.

mod app;
mod camera;
mod capture;
mod gpu;
mod profile;
mod render;
mod sim;
mod volume;

use camera::Camera;
use std::path::PathBuf;
use std::time::Instant;

const HELP: &str = "\
gas-giant: a simulated, ray-traced gas giant

USAGE: gas-giant [OPTIONS]

  --quality low|medium|high|ultra   cloud map 2K / 4K / 8K / 16K (default: ultra on
                                    discrete GPUs, medium otherwise)
  --samples N                       rays per pixel (default 4, or 2 on other GPUs)
  --distance R                      camera distance in planet radii (default 4.9)
  --latitude D  --longitude D       camera position in degrees
  --sun D       --sun-latitude D    sun direction; 0 is behind the initial camera
  --screenshot FILE                 render one image without a window, then exit
  --size WxH                        window or screenshot size (default 1600x1000)
  --steps N                         extra simulation steps before the screenshot
  --altitude H                      take the screenshot inside the atmosphere, H
                                    thousandths of a radius above the cloud tops
                                    (-199 to 50; negative is below them)
  --heading D  --pitch D            where to look with --altitude, in degrees
  --exposure N                      stops brighter (+) or darker (-), -24 to 24
  --then                            start the options of another screenshot; the
                                    planet is only simulated once

CONTROLS
  right click  grab the mouse to look around: click to toggle, or hold
  w a s d      move             q e          roll left, right
  left drag    move the sun     shift        move faster
  scroll       movement speed   r            back to the start
  [ ]          weather speed    , .          spin speed
  - =          darker, brighter (or drag the slider at the right edge)
  0            normal exposure  space        pause the weather
  f            fullscreen       F12          save a PNG
  esc          release the mouse, or quit

Speed scales with height: just fly at the planet to go inside.";

pub struct Options {
    dye_width: Option<u32>,
    samples: Option<u32>,
    distance: f32,
    latitude: f32,
    longitude: f32,
    sun: f32,
    sun_latitude: f32,
    screenshot: Option<PathBuf>,
    size: (u32, u32),
    steps: u32,
    altitude: Option<f32>,
    heading: Option<f32>,
    pitch: f32,
    stops: f32,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Self>, String> {
        let mut o = Self {
            dye_width: None,
            samples: None,
            distance: 4.9,
            latitude: -9.0,
            longitude: 0.0,
            sun: -38.0,
            sun_latitude: 3.0,
            screenshot: None,
            size: (1600, 1000),
            steps: 0,
            altitude: None,
            heading: None,
            pitch: -6.0,
            stops: 0.0,
        };
        while let Some(arg) = args.next() {
            if arg == "-h" || arg == "--help" {
                return Ok(None);
            }
            let value = args
                .next()
                .ok_or_else(|| format!("{arg} needs a value (see --help)"))?;
            let bad = || format!("invalid value for {arg}: {value}");
            let number = || {
                value
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(bad)
            };
            match arg.as_str() {
                "--quality" => {
                    o.dye_width = Some(match value.as_str() {
                        "low" => 2048,
                        "medium" => 4096,
                        "high" => 8192,
                        "ultra" => 16384,
                        _ => return Err(bad()),
                    })
                }
                "--samples" => {
                    o.samples = Some(value.parse().map_err(|_| bad())?).map(|n: u32| n.clamp(1, 64))
                }
                "--distance" => o.distance = number()?.clamp(1.45, 40.0),
                "--latitude" => o.latitude = number()?.clamp(-88.0, 88.0),
                "--longitude" => o.longitude = number()?,
                "--altitude" => o.altitude = Some(number()?.clamp(-199.0, 50.0)),
                "--heading" => o.heading = Some(number()?),
                "--pitch" => o.pitch = number()?.clamp(-86.0, 86.0),
                "--exposure" => {
                    o.stops = number()?.clamp(-render::Slider::RANGE, render::Slider::RANGE)
                }
                "--sun" => o.sun = number()?,
                "--sun-latitude" => o.sun_latitude = number()?,
                "--screenshot" => o.screenshot = Some(value.clone().into()),
                "--size" => {
                    let (w, h) = value.split_once('x').ok_or_else(bad)?;
                    let side = |s: &str| {
                        s.parse()
                            .ok()
                            .filter(|v| (16..=8192).contains(v))
                            .ok_or_else(bad)
                    };
                    o.size = (side(w)?, side(h)?);
                }
                "--steps" => o.steps = value.parse().map_err(|_| bad())?,
                _ => return Err(format!("unknown option {arg} (see --help)")),
            }
        }
        Ok(Some(o))
    }

    fn camera(&self) -> Camera {
        let sun = (self.sun, self.sun_latitude);
        Camera::new(self.latitude, self.longitude, self.distance, sun)
    }

    fn samples(&self, gpu: &gpu::Gpu) -> u32 {
        self.samples.unwrap_or(if discrete(gpu) { 4 } else { 2 })
    }

    /// Ray-march resolution of the cloud volume relative to the window.
    fn volume_scale(&self, gpu: &gpu::Gpu) -> f32 {
        if discrete(gpu) { 0.75 } else { 0.34 }
    }

    fn dye_width(&self, gpu: &gpu::Gpu) -> u32 {
        let wanted = self
            .dye_width
            .unwrap_or(if discrete(gpu) { 16384 } else { 4096 });
        wanted.min(gpu.device.limits().max_texture_dimension_2d)
    }
}

fn discrete(gpu: &gpu::Gpu) -> bool {
    gpu.adapter.get_info().device_type == wgpu::DeviceType::DiscreteGpu
}

/// Renders each set of options in turn; the first decides how to simulate the planet.
fn screenshots(shots: &[Options]) -> Result<(), String> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let gpu = gpu::Gpu::new(&instance, None)?;
    let mut sim = sim::Sim::new(&gpu, shots[0].dye_width(&gpu));
    let start = Instant::now();
    while !sim.spin_up_done() {
        for _ in 0..25 {
            if !sim.spin_up_done() {
                sim.spin_up_step(&gpu);
            }
        }
        gpu.wait();
    }
    println!("spin-up: {:.1} s", start.elapsed().as_secs_f32());
    shots
        .iter()
        .try_for_each(|options| screenshot(&gpu, &mut sim, options))
}

fn screenshot(gpu: &gpu::Gpu, sim: &mut sim::Sim, options: &Options) -> Result<(), String> {
    let path = options
        .screenshot
        .as_ref()
        .ok_or("every --then needs its own --screenshot")?;
    if options.steps > 0 {
        let start = Instant::now();
        for i in 0..options.steps {
            sim.complete(gpu);
            if i % 25 == 24 {
                gpu.wait();
            }
        }
        gpu.wait();
        println!(
            "live step: {:.2} ms",
            start.elapsed().as_secs_f32() * 1e3 / options.steps as f32
        );
    }
    // Keep longitude 0 on the great spot.
    let rotation = -sim.spot_lon() as f64;
    let mut camera = options.camera();
    if let Some(altitude) = options.altitude {
        camera.descend(altitude as f64 * 0.001, options.heading, options.pitch);
        // Among the storms, wait for a good flash of lightning.
        for _ in 0..2000 {
            camera.update(0.01, Default::default(), 0.0, rotation);
            if !(-32.0..-8.0).contains(&altitude) || camera.brightest_flash() > 3.2 {
                break;
            }
        }
    }
    let frame = render::Frame {
        view: &camera.view(),
        rotation,
        blend: 0.5,
        stops: options.stops,
        exposure: options.stops.exp2(),
        fade: 1.0,
        slider: 0.0,
        loading: Default::default(),
        samples: options.samples(gpu),
        index: 0,
    };
    capture::save_png(
        gpu,
        sim,
        &frame,
        options.size,
        options.volume_scale(gpu),
        path,
    )?;
    println!(
        "one frame: {:.2} ms",
        capture::time_frame(gpu, sim, &frame, options.size, options.volume_scale(gpu))
    );
    println!("wrote {}", path.display());
    Ok(())
}

fn main() {
    env_logger::init();
    let args: Vec<_> = std::env::args().skip(1).collect();
    let shots: Result<Option<Vec<_>>, _> = args
        .split(|a| a == "--then")
        .map(|part| Options::parse(part.iter().cloned()))
        .collect();
    let result = match shots {
        Ok(None) => {
            println!("{HELP}");
            Ok(())
        }
        Ok(Some(mut shots)) => {
            if shots.len() > 1 || shots[0].screenshot.is_some() {
                screenshots(&shots)
            } else {
                app::run(shots.remove(0))
            }
        }
        Err(e) => Err(e),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
