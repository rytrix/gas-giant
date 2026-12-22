//! Off-screen rendering to PNG.

use crate::camera::SQUASH;
use crate::gpu::Gpu;
use crate::render::{Frame, Renderer};
use crate::sim::Sim;
use crate::volume;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::time::Instant;
use wgpu::*;

const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const ACCUMULATE: u32 = 96;

pub fn save_png(
    gpu: &Gpu,
    sim: &Sim,
    frame: &Frame,
    size: (u32, u32),
    volume_scale: f32,
    path: &Path,
) -> Result<(), String> {
    let (w, h) = size;
    let mut renderer = Renderer::new(gpu, sim, FORMAT, size, volume_scale);
    let usage = TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC;
    let target = gpu.texture("capture", size, 1, FORMAT, usage);
    let view = target.create_view(&Default::default());
    // The cloud volume converges over many jittered frames.
    let inside = volume::weight((frame.view.position * SQUASH).length() - 1.0) > 0.0;
    for _ in 0..if inside { ACCUMULATE } else { 1 } {
        renderer.draw(gpu, sim, frame, &view);
        gpu.wait();
    }

    let stride = (w * 4).next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = gpu.buffer("capture", (stride * h) as u64, BufferUsages::MAP_READ);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &staging,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    slice.map_async(MapMode::Read, |_| {});
    gpu.wait();
    // Fails if the mapping above did.
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("reading back the image failed: {e}"))?;
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for row in mapped.chunks(stride as usize) {
        pixels.extend_from_slice(&row[..(w * 4) as usize]);
    }

    let write = || -> Result<(), Box<dyn std::error::Error>> {
        let mut encoder = png::Encoder::new(BufWriter::new(File::create(path)?), w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        encoder.write_header()?.write_image_data(&pixels)?;
        Ok(())
    };
    write().map_err(|e| format!("could not write {}: {e}", path.display()))
}

/// Average GPU time to draw one frame, in milliseconds.
pub fn time_frame(gpu: &Gpu, sim: &Sim, frame: &Frame, size: (u32, u32), volume_scale: f32) -> f32 {
    const FRAMES: u32 = 50;
    let mut renderer = Renderer::new(gpu, sim, FORMAT, size, volume_scale);
    let target = gpu.texture("timing", size, 1, FORMAT, TextureUsages::RENDER_ATTACHMENT);
    let view = target.create_view(&Default::default());
    renderer.draw(gpu, sim, frame, &view);
    gpu.wait();
    let start = Instant::now();
    for _ in 0..FRAMES {
        renderer.draw(gpu, sim, frame, &view);
    }
    gpu.wait();
    start.elapsed().as_secs_f32() * 1e3 / FRAMES as f32
}
