//! Rendering without a window: used to write a picture of a model to a PNG.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use eframe::wgpu;

use crate::camera::Camera;
use crate::renderer::{Renderer, Target, ViewStyle};
use crate::scene::Scene;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Render `scene` and write it to a PNG file.
pub fn render_png(
    path: &Path,
    scene: &Scene,
    camera: &Camera,
    style: &ViewStyle,
    (width, height): (u32, u32),
) -> Result<()> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;

    let mut renderer = Renderer::new(&device);
    renderer.set_scene(&device, scene);
    let target = Target::new(&device, width, height);
    renderer.render(&device, &queue, &target, camera, style);

    let pixels = read_pixels(&device, &queue, &target)?;
    write_png(path, width, height, &pixels)
}

/// Copy the finished image of a target to memory, as RGBA bytes.
fn read_pixels(device: &wgpu::Device, queue: &wgpu::Queue, target: &Target) -> Result<Vec<u8>> {
    // Rows in the copy buffer must be padded to a multiple of 256 bytes.
    let row = 4 * target.width;
    let padded_row = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screenshot"),
        size: u64::from(padded_row) * u64::from(target.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.resolved.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: target.width,
            height: target.height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let mapped = buffer.slice(..).get_mapped_range()?;
    let mut pixels = Vec::with_capacity((row * target.height) as usize);
    for padded in mapped.chunks(padded_row as usize) {
        pixels.extend_from_slice(&padded[..row as usize]);
    }
    Ok(pixels)
}

pub fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let mut encoder = png::Encoder::new(BufWriter::new(File::create(path)?), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(rgba)?;
    Ok(())
}
