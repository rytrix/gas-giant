//! Window, input and the frame loop.

use crate::camera::{Camera, Controls, View};
use crate::gpu::Gpu;
use crate::render::{Frame, Loading, Renderer, Slider};
use crate::sim::Sim;
use crate::{Options, capture};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use wgpu::{CurrentSurfaceTexture, PresentMode, Surface, SurfaceConfiguration};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{
    DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

/// Simulation steps per second at normal weather speed.
const STEPS_PER_SECOND: f32 = 3.0;
/// Radians per second at normal spin speed: one turn in about five minutes.
const SPIN: f64 = 0.02;
const MAX_STEPS_PER_FRAME: u32 = 2;
const FADE_SECONDS: f32 = 1.8;
/// A right click shorter than this keeps the mouse grabbed; a longer press is a hold.
const CLICK: Duration = Duration::from_millis(250);
/// Stops per second while a brightness key is held.
const DIAL_SPEED: f32 = 7.0;
const TITLE: &str = "Gas Giant (right click: look, w a s d: move, q e: roll, left drag: sun, scroll: speed, - =: brightness)";
/// GPU time spent forming the initial weather between window updates.
const SPIN_UP_SLICE: Duration = Duration::from_millis(28);
/// How long the loading screen takes to disappear.
const UNVEIL_SECONDS: f32 = 1.0;

struct State {
    window: Arc<Window>,
    surface: Surface<'static>,
    config: SurfaceConfiguration,
    gpu: Gpu,
    sim: Sim,
    renderer: Renderer,
    camera: Camera,
    samples: u32,
    last: Instant,
    frame: u32,
    /// Frame statistics for the log, in seconds.
    total: f32,
    worst: f32,
    /// When the program started.
    started: Instant,
    /// When the swapchain was last configured.
    configured: Instant,
    /// Fraction of the next simulation step already shown.
    phase: f32,
    rotation: f64,
    fade: f32,
    /// Opacity of the loading screen.
    veil: f32,
    paused: bool,
    weather: f32,
    spin: f32,
    /// Stops of exposure: each doubles the brightness.
    stops: f32,
    /// The brightness key being held, and its direction.
    dial: Option<(PhysicalKey, f32)>,
    /// Is the mouse dragging the exposure slider?
    sliding: bool,
    /// Seconds since the exposure last changed.
    untouched: f32,
    cursor: PhysicalPosition<f64>,
    /// While the left button is down: was the sun ahead when it was pressed?
    sun_drag: Option<bool>,
    /// When the right button grabbed the mouse, if it is grabbed.
    grabbed: Option<Instant>,
    held: HashSet<KeyCode>,
    volume_scale: f32,
}

struct App {
    options: Options,
    state: Option<State>,
    error: Option<String>,
}

pub fn run(options: Options) -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("no window system: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App {
        options,
        state: None,
        error: None,
    };
    event_loop.run_app(&mut app).map_err(|e| e.to_string())?;
    app.error.map_or(Ok(()), Err)
}

impl State {
    fn new(event_loop: &ActiveEventLoop, options: &Options) -> Result<Self, String> {
        let started = Instant::now();
        let attributes = Window::default_attributes()
            .with_title("Gas Giant")
            .with_inner_size(LogicalSize::new(options.size.0, options.size.1));
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .map_err(|e| e.to_string())?,
        );
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(
                Box::new(event_loop.owned_display_handle()),
            ));
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let gpu = Gpu::new(&instance, Some(&surface))?;

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .ok_or("the GPU cannot draw to this window")?;
        let caps = surface.get_capabilities(&gpu.adapter);
        if let Some(srgb) = caps.formats.iter().find(|f| f.remove_srgb_suffix() != **f) {
            config.format = *srgb;
        }
        // Waiting for the screen would only slow down the loading; `update` turns it on.
        config.present_mode = PresentMode::AutoNoVsync;
        surface.configure(&gpu.device, &config);

        let sim = Sim::new(&gpu, options.dye_width(&gpu));
        let mut renderer = Renderer::new(
            &gpu,
            &sim,
            config.format,
            (config.width, config.height),
            options.volume_scale(&gpu),
        );
        // The clouds may use half of each frame; the rest is for everything else.
        let hertz = window
            .current_monitor()
            .and_then(|m| m.refresh_rate_millihertz())
            .map_or(60.0, |mhz| mhz as f32 * 1e-3);
        renderer.limit_cloud_time(&gpu, (500.0 / hertz).clamp(3.0, 8.5));
        Ok(Self {
            samples: options.samples(&gpu),
            volume_scale: options.volume_scale(&gpu),
            camera: options.camera(),
            window,
            surface,
            config,
            gpu,
            sim,
            renderer,
            last: Instant::now(),
            frame: 0,
            total: 0.0,
            worst: 0.0,
            started,
            configured: Instant::now(),
            phase: 0.0,
            rotation: 0.0,
            fade: 0.0,
            veil: 1.0,
            paused: false,
            weather: 1.0,
            spin: 1.0,
            stops: 0.0,
            dial: None,
            sliding: false,
            untouched: 0.0,
            cursor: PhysicalPosition::new(0.0, 0.0),
            sun_drag: None,
            grabbed: None,
            held: HashSet::new(),
        })
    }

    fn configure(&mut self) {
        self.surface.configure(&self.gpu.device, &self.config);
        self.configured = Instant::now();
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        let max = self.gpu.device.limits().max_texture_dimension_2d;
        self.config.width = width.min(max);
        self.config.height = height.min(max);
        self.configure();
        self.renderer
            .resize(&self.gpu, (self.config.width, self.config.height));
    }

    fn update(&mut self) {
        let elapsed = self.last.elapsed().as_secs_f32();
        self.last = Instant::now();
        self.worst = self.worst.max(elapsed);
        self.total += elapsed;
        if self.frame % 240 == 239 {
            log::info!(
                "frame time: mean {:.2} ms, worst {:.2} ms",
                self.total / 0.24,
                self.worst * 1e3
            );
            (self.total, self.worst) = (0.0, 0.0);
        }
        let seconds = elapsed.min(0.1);

        self.fade = (self.fade + seconds / FADE_SECONDS).min(1.0);
        if !self.sim.spin_up_done() {
            // Work in slices so the window stays responsive. Timing the GPU itself keeps
            // this quick even when the compositor throttles a hidden window.
            if self.frame == 0 {
                log::info!("set up in {:.1} s", self.started.elapsed().as_secs_f32());
            }
            let start = Instant::now();
            while start.elapsed() < SPIN_UP_SLICE && !self.sim.spin_up_done() {
                for _ in 0..2 {
                    if !self.sim.spin_up_done() {
                        self.sim.spin_up_step(&self.gpu);
                    }
                }
                self.gpu.wait();
            }
            self.sim.prepare_preview(&self.gpu);
            // Keep the great spot in view, facing longitude 0.
            self.rotation = -self.sim.spot_lon() as f64;
            let percent = (self.sim.spin_up_progress() * 100.0) as u32;
            self.window
                .set_title(&format!("Gas Giant: forming weather {percent}%"));
            if self.sim.spin_up_done() {
                self.window.set_title(TITLE);
                log::info!("ready after {:.1} s", self.started.elapsed().as_secs_f32());
                self.config.present_mode = PresentMode::AutoVsync;
                self.configure();
            }
            return;
        }

        self.untouched += seconds;
        if let Some((_, direction)) = self.dial {
            self.expose(self.stops + direction * DIAL_SPEED * seconds);
        }
        self.veil = (self.veil - seconds / UNVEIL_SECONDS).max(0.0);
        let time = if self.paused {
            0.0
        } else {
            self.camera.time_scale()
        };
        let turned = SPIN * self.spin as f64 * time * seconds as f64;
        self.rotation = (self.rotation + turned) % std::f64::consts::TAU;
        self.camera
            .update(seconds, self.controls(), turned, self.rotation);
        self.phase += STEPS_PER_SECOND * self.weather * time as f32 * seconds;
        let steps = (self.phase as u32).min(MAX_STEPS_PER_FRAME);
        for _ in 0..steps {
            self.sim.complete(&self.gpu);
        }
        self.phase = (self.phase - steps as f32).min(1.0);
        self.sim.work(&self.gpu, self.phase);
    }

    fn controls(&self) -> Controls {
        let axis = |plus: KeyCode, minus: KeyCode| {
            self.held.contains(&plus) as i32 as f32 - self.held.contains(&minus) as i32 as f32
        };
        Controls {
            forward: axis(KeyCode::KeyW, KeyCode::KeyS),
            right: axis(KeyCode::KeyD, KeyCode::KeyA),
            roll: axis(KeyCode::KeyE, KeyCode::KeyQ),
            boost: self.held.contains(&KeyCode::ShiftLeft)
                || self.held.contains(&KeyCode::ShiftRight),
        }
    }

    fn grab(&mut self) {
        // Not every platform can lock the pointer; confining it still gives raw motion.
        let grabbed = self
            .window
            .set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined));
        match grabbed {
            Ok(()) => {
                self.window.set_cursor_visible(false);
                self.grabbed = Some(Instant::now());
            }
            Err(e) => log::warn!("could not grab the mouse: {e}"),
        }
    }

    fn release(&mut self) {
        if self.grabbed.take().is_some() {
            if let Err(e) = self.window.set_cursor_grab(CursorGrabMode::None) {
                log::warn!("could not release the mouse: {e}");
            }
            self.window.set_cursor_visible(true);
        }
    }

    /// Hold to look around, or click once to grab the mouse and again to let go.
    fn right_button(&mut self, down: bool) {
        match (down, self.grabbed) {
            (true, None) => self.grab(),
            (true, Some(_)) => self.release(),
            (false, Some(since)) if since.elapsed() > CLICK => self.release(),
            _ => {}
        }
    }

    fn mouse_moved(&mut self, dx: f64, dy: f64) {
        if let Some(ahead) = self.sun_drag {
            let scale = 1.0 / self.config.height as f64;
            self.camera.drag_sun(dx * scale, dy * scale, ahead);
        } else if self.grabbed.is_some() {
            self.camera.look(dx, dy);
        }
    }

    fn frame_info<'a>(&self, view: &'a View, samples: u32) -> Frame<'a> {
        let fade = self.fade * self.fade * (3.0 - 2.0 * self.fade);
        let loading = !self.sim.spin_up_done();
        // Quiet until it is wanted.
        let slider = if self.sliding || self.over_slider() {
            1.0
        } else {
            1.0 - 0.6 * (self.untouched - 1.5).clamp(0.0, 1.0)
        };
        Frame {
            view,
            rotation: self.rotation,
            // The older of two unfinished states is not fit to be seen.
            blend: if loading { 1.0 } else { self.phase },
            stops: self.stops,
            exposure: self.stops.exp2(),
            fade,
            slider,
            loading: Loading {
                opacity: self.veil,
                progress: self.sim.spin_up_progress(),
                stage: self.sim.spin_up_stage(),
            },
            samples,
            index: self.frame,
        }
    }

    fn redraw(&mut self) -> Result<(), String> {
        self.update();
        let (texture, suboptimal) = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(t) => (t, false),
            CurrentSurfaceTexture::Suboptimal(t) => (t, true),
            CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                self.configure();
                return Ok(());
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => {
                // Nothing is visible, so there is no vsync to pace the loop.
                std::thread::sleep(Duration::from_millis(30));
                return Ok(());
            }
            CurrentSurfaceTexture::Validation => {
                return Err("could not acquire a window frame".into());
            }
        };
        let view = self.camera.view();
        let output = texture.texture.create_view(&Default::default());
        self.renderer.draw(
            &self.gpu,
            &self.sim,
            &self.frame_info(&view, self.samples),
            &output,
        );
        self.window.pre_present_notify();
        self.gpu.queue.present(texture);
        // Some compositors report this persistently, so do not chase it every frame.
        if suboptimal && self.configured.elapsed() > Duration::from_secs(2) {
            self.configure();
        }
        self.frame = self.frame.wrapping_add(1);
        Ok(())
    }

    fn save(&self) {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let path = PathBuf::from(format!("gas-giant-{stamp}.png"));
        let view = self.camera.view();
        let size = (self.config.width, self.config.height);
        let mut frame = self.frame_info(&view, self.samples.max(16));
        frame.slider = 0.0;
        frame.loading = Loading::default();
        match capture::save_png(&self.gpu, &self.sim, &frame, size, self.volume_scale, &path) {
            Ok(()) => println!("saved {}", path.display()),
            Err(e) => eprintln!("{e}"),
        }
    }

    fn scroll(&mut self, notches: f32) {
        let throttle = self.camera.throttle * 1.2f64.powf(notches as f64);
        self.camera.throttle = throttle.clamp(0.05, 20.0);
    }

    fn expose(&mut self, stops: f32) {
        self.stops = stops.clamp(-Slider::RANGE, Slider::RANGE);
        self.untouched = 0.0;
    }

    fn slider(&self) -> Slider {
        Slider::new(self.config.width, self.config.height)
    }

    fn over_slider(&self) -> bool {
        self.grabbed.is_none()
            && self
                .slider()
                .contains(self.cursor.x as f32, self.cursor.y as f32)
    }

    fn left_button(&mut self, down: bool) {
        self.sliding = down && self.over_slider();
        if self.sliding {
            self.expose(self.slider().stops(self.cursor.y as f32));
        } else {
            self.sun_drag = down.then(|| self.camera.sun_ahead());
        }
    }

    fn key(
        &mut self,
        event_loop: &ActiveEventLoop,
        key: &Key,
        code: PhysicalKey,
        options: &Options,
    ) {
        match key {
            Key::Named(NamedKey::Escape) if self.grabbed.is_some() => self.release(),
            Key::Named(NamedKey::Escape) => event_loop.exit(),
            Key::Named(NamedKey::F12) if self.sim.spin_up_done() => self.save(),
            Key::Named(NamedKey::Space) => self.paused = !self.paused,
            Key::Character(c) => match c.to_lowercase().as_str() {
                "[" => self.weather = (self.weather / 1.5).max(0.1),
                "]" => self.weather = (self.weather * 1.5).min(30.0),
                "," => self.spin = (self.spin / 1.5).max(0.05),
                "." => self.spin = (self.spin * 1.5).min(40.0),
                "-" | "_" => self.dial = Some((code, -1.0)),
                "=" | "+" => self.dial = Some((code, 1.0)),
                "0" => self.expose(0.0),
                "r" => {
                    self.camera = options.camera();
                    (self.weather, self.spin) = (1.0, 1.0);
                    self.expose(0.0);
                }
                "f" => {
                    let full = self
                        .window
                        .fullscreen()
                        .is_none()
                        .then_some(Fullscreen::Borderless(None));
                    self.window.set_fullscreen(full);
                }
                _ => {}
            },
            _ => {}
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        match State::new(event_loop, &self.options) {
            Ok(state) => {
                state.window.request_redraw();
                self.state = Some(state);
            }
            Err(e) => {
                self.error = Some(e);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(state) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                if let Err(e) = state.redraw() {
                    self.error = Some(e);
                    event_loop.exit();
                    return;
                }
                state.window.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    if pressed {
                        state.held.insert(code);
                    } else {
                        state.held.remove(&code);
                    }
                }
                if pressed && !event.repeat {
                    let code = event.physical_key;
                    state.key(event_loop, &event.logical_key, code, &self.options);
                }
                if !pressed && state.dial.is_some_and(|d| d.0 == event.physical_key) {
                    state.dial = None;
                }
            }
            WindowEvent::Focused(false) => {
                state.held.clear();
                state.dial = None;
                state.sliding = false;
                state.sun_drag = None;
                state.release();
            }
            WindowEvent::MouseInput {
                state: pressed,
                button,
                ..
            } => {
                let down = pressed == ElementState::Pressed;
                match button {
                    MouseButton::Left => state.left_button(down),
                    MouseButton::Right => state.right_button(down),
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let (dx, dy) = (position.x - state.cursor.x, position.y - state.cursor.y);
                state.cursor = position;
                // A grabbed mouse reports through `device_event` instead.
                if state.sliding {
                    state.expose(state.slider().stops(position.y as f32));
                } else if state.grabbed.is_none() {
                    state.mouse_moved(dx, dy);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => state.scroll(match delta {
                MouseScrollDelta::LineDelta(_, y) => y,
                MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
            }),
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let (Some(state), DeviceEvent::MouseMotion { delta: (dx, dy) }) =
            (&mut self.state, event)
            && state.grabbed.is_some()
        {
            state.mouse_moved(dx, dy);
        }
    }
}
