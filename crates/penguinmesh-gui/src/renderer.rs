//! Draws a scene into an off-screen texture with wgpu.
//!
//! The renderer knows nothing about windows or egui: the GUI shows the
//! texture as an image, and the screenshot mode writes it to a PNG.

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use glam::Vec2;
use wgpu::util::DeviceExt;

use crate::camera::Camera;
use crate::scene::{LineInstance, PointInstance, Scene, SurfaceVertex, color};

/// The shaders write sRGB-encoded colors themselves; see shader.wgsl.
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Samples per pixel, for smooth edges.
const SAMPLES: u32 = 4;

/// What to draw and how, besides the scene itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewStyle {
    pub dark: bool,
    pub triangle_edges: bool,
    pub patch_colors: bool,
    pub ridges: bool,
    pub corners: bool,
    pub grid_points: bool,
    /// The layers as they will be made, before the surface mesh is.
    pub layers: bool,
    pub mesh_points: bool,
    pub hovered: Option<usize>,
    /// Whether patches are selected (see
    /// [`Renderer::set_selected_patches`]): they keep their colors and the
    /// others are drawn faded toward gray. With patch colors off, the
    /// selected ones are tinted in the color of selections. A line in the
    /// color of selections goes around them where neither ridges nor grid
    /// points are drawn: there, these mark the borders of patches, and the
    /// line would hide the grid points or look like selected ridges.
    pub patch_selection: bool,
    /// Size of one logical pixel in physical pixels, to keep line widths
    /// the same on high-resolution screens.
    pub pixels_per_point: f32,
    /// Planes that the picture is cut at, in the coordinates of the scene:
    /// nothing is drawn where the product of the first three numbers and
    /// the position is larger than the fourth. All zero for none.
    pub cuts: [[f32; 4]; 3],
}

impl Default for ViewStyle {
    fn default() -> Self {
        ViewStyle {
            dark: true,
            triangle_edges: true,
            patch_colors: true,
            ridges: true,
            corners: true,
            grid_points: true,
            layers: true,
            mesh_points: false,
            hovered: None,
            patch_selection: false,
            pixels_per_point: 1.0,
            cuts: [[0.0; 4]; 3],
        }
    }
}

/// Uniform block shared by all shaders; mirrors `Globals` in shader.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    viewport: [f32; 4],
    style: [f32; 4],
    sizes: [f32; 4],
    surface_color: [f32; 4],
    back_color: [f32; 4],
    edge_color: [f32; 4],
    ridge_color: [f32; 4],
    selected_color: [f32; 4],
    hovered_color: [f32; 4],
    corner_color: [f32; 4],
    vertex_color: [f32; 4],
    cuts: [[f32; 4]; 3],
}

/// Color, depth and resolved textures of one size.
pub struct Target {
    pub width: u32,
    pub height: u32,
    multisampled: wgpu::TextureView,
    depth: wgpu::TextureView,
    /// The finished image, one sample per pixel.
    pub resolved: wgpu::Texture,
    pub resolved_view: wgpu::TextureView,
}

impl Target {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let texture = |label, format, sample_count, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let multisampled = texture("view color", COLOR_FORMAT, SAMPLES, attachment);
        let depth = texture("view depth", DEPTH_FORMAT, SAMPLES, attachment);
        let resolved = texture(
            "view image",
            COLOR_FORMAT,
            1,
            attachment | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        Target {
            width,
            height,
            multisampled: view(&multisampled),
            depth: view(&depth),
            resolved_view: view(&resolved),
            resolved,
        }
    }
}

/// A vertex buffer and the number of vertices or instances in it.
struct Batch {
    buffer: wgpu::Buffer,
    count: u32,
}

impl Batch {
    /// `None` for empty data: wgpu has no empty buffers, and there is nothing to draw.
    fn new<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> Option<Self> {
        if data.is_empty() {
            return None;
        }
        Some(Batch {
            buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            count: data.len() as u32,
        })
    }
}

pub struct Renderer {
    surface_pipeline: wgpu::RenderPipeline,
    /// The faces of patches, drawn a little nearer than they are, so that
    /// a cell face that lies on one does not flicker through it.
    faces_pipeline: wgpu::RenderPipeline,
    /// See-through surfaces: blended over what is behind, without hiding
    /// what is drawn after them.
    transparent_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    point_pipeline: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    bind_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    /// One bit for every patch, set for the selected ones: the words of
    /// 32 bits are the texels of the texture, row by row. With it, how
    /// many rows it has.
    selection: wgpu::Texture,
    selection_rows: u32,
    /// The cells of the volume mesh and of the layers.
    cells: Option<Batch>,
    /// The faces of the patches (of the parts or of the surface mesh).
    surface: Option<Batch>,
    transparent: Option<Batch>,
    ridges: Option<Batch>,
    corners: Option<Batch>,
    grid_points: Option<Batch>,
    layers: Option<Batch>,
    mesh_points: Option<Batch>,
    overlay_lines: Option<Batch>,
    overlay_points: Option<Batch>,
    /// The edges of the scene between faces of two patches, and at the
    /// border of the surface, for the line around selected patches.
    borders: Vec<Border>,
    /// The bits last given to [`Renderer::set_selected_patches`].
    selected_bits: Vec<u32>,
    /// The line around the selected patches.
    selection_border: Option<Batch>,
    /// The patch whose row is pointed at, and the line around it.
    pointed: Option<usize>,
    pointed_border: Option<Batch>,
}

impl Renderer {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("view shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("view globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("view globals"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let selection_rows = 1;
        let selection = selection_texture(device, selection_rows);
        let bind_group = bind_group_of(device, &bind_layout, &globals, &selection);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("view"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });

        let pipeline = |label,
                        vertex,
                        fragment,
                        buffer: wgpu::VertexBufferLayout,
                        see_through: bool,
                        bias: wgpu::DepthBiasState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: &[Some(buffer)],
                },
                // Both sides of every triangle are drawn: the inside of an
                // open or inside-out surface must stay visible.
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(!see_through),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias,
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLES,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR_FORMAT,
                        blend: see_through.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let surface_attributes = wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x3, 4 => Float32
        ];
        let line_attributes =
            wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32];
        let point_attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32];
        let surface_layout = || wgpu::VertexBufferLayout {
            array_stride: size_of::<SurfaceVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &surface_attributes,
        };
        let none = wgpu::DepthBiasState::default();
        let surface_pipeline = pipeline(
            "surface",
            "surface_vs",
            "surface_fs",
            surface_layout(),
            false,
            none,
        );
        // Pulled towards the eye by a few steps of depth, more where the
        // face is seen at a slant, as polygon offset does.
        let nearer = wgpu::DepthBiasState {
            constant: -2,
            slope_scale: -1.0,
            clamp: 0.0,
        };
        let faces_pipeline = pipeline(
            "faces of patches",
            "surface_vs",
            "surface_fs",
            surface_layout(),
            false,
            nearer,
        );
        let transparent_pipeline = pipeline(
            "see-through surface",
            "surface_vs",
            "surface_fs",
            surface_layout(),
            true,
            none,
        );
        let line_pipeline = pipeline(
            "lines",
            "line_vs",
            "line_fs",
            wgpu::VertexBufferLayout {
                array_stride: size_of::<LineInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &line_attributes,
            },
            false,
            none,
        );
        let point_pipeline = pipeline(
            "points",
            "point_vs",
            "point_fs",
            wgpu::VertexBufferLayout {
                array_stride: size_of::<PointInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &point_attributes,
            },
            false,
            none,
        );

        Renderer {
            surface_pipeline,
            faces_pipeline,
            transparent_pipeline,
            line_pipeline,
            point_pipeline,
            globals,
            bind_layout,
            bind_group,
            selection,
            selection_rows,
            cells: None,
            surface: None,
            transparent: None,
            ridges: None,
            corners: None,
            grid_points: None,
            layers: None,
            mesh_points: None,
            overlay_lines: None,
            overlay_points: None,
            borders: Vec::new(),
            selected_bits: Vec::new(),
            selection_border: None,
            pointed: None,
            pointed_border: None,
        }
    }

    /// Upload a scene, replacing the previous one.
    pub fn set_scene(&mut self, device: &wgpu::Device, scene: &Scene) {
        // The faces of patches apart from the cells, to draw them nearer.
        let (faces, cells): (Vec<[SurfaceVertex; 3]>, Vec<[SurfaceVertex; 3]>) = scene
            .surface
            .as_chunks::<3>()
            .0
            .iter()
            .partition(|triangle| triangle[0].patch >= 0.0);
        self.cells = Batch::new(device, "cells", cells.as_flattened());
        self.surface = Batch::new(device, "surface", faces.as_flattened());
        self.transparent = Batch::new(device, "see-through surface", &scene.transparent);
        self.ridges = Batch::new(device, "ridges", &scene.lines);
        self.corners = Batch::new(device, "corners", &scene.corners);
        self.grid_points = Batch::new(device, "grid points", &scene.grid_points);
        self.layers = Batch::new(device, "layers", &scene.layer_lines);
        self.mesh_points = Batch::new(device, "mesh points", &scene.mesh_points);
        self.borders = patch_borders(scene.surface.iter().chain(&scene.transparent));
        self.selection_border = Batch::new(
            device,
            "selection border",
            &selection_border(&self.borders, &self.selected_bits),
        );
        let pointed = self.pointed.take();
        self.set_pointed_patch(device, pointed);
    }

    /// Draw a line around the patch whose row is pointed at, whatever is
    /// selected; `None` takes it away.
    pub fn set_pointed_patch(&mut self, device: &wgpu::Device, patch: Option<usize>) {
        if patch == self.pointed && (patch.is_none() || self.pointed_border.is_some()) {
            return;
        }
        self.pointed = patch;
        self.pointed_border = patch.and_then(|patch| {
            let mut lines = selection_border(&self.borders, &patch_bits([patch]));
            for line in &mut lines {
                line.ridge = LineInstance::POINTED_BORDER;
            }
            Batch::new(device, "pointed border", &lines)
        });
    }

    /// Mark the selected patches: bit `i % 32` of word `i / 32` is set for
    /// patch `i`. Shown when [`ViewStyle::patch_selection`] is set.
    pub fn set_selected_patches(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        words: &[u32],
    ) {
        let needed = (words.len() as u32).div_ceil(SELECTION_WIDTH).max(1);
        if needed > self.selection_rows {
            self.selection = selection_texture(device, needed);
            self.selection_rows = needed;
            self.bind_group =
                bind_group_of(device, &self.bind_layout, &self.globals, &self.selection);
        }
        // Words past the end of the given ones are cleared.
        let mut all = vec![0u32; (SELECTION_WIDTH * self.selection_rows) as usize];
        all[..words.len()].copy_from_slice(words);
        queue.write_texture(
            self.selection.as_image_copy(),
            bytemuck::cast_slice(&all),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * SELECTION_WIDTH),
                rows_per_image: None,
            },
            self.selection.size(),
        );
        self.selected_bits = words.to_vec();
        self.selection_border = Batch::new(
            device,
            "selection border",
            &selection_border(&self.borders, words),
        );
    }

    /// Upload the temporary marks of the tool in use, replacing the previous ones.
    pub fn set_overlay(
        &mut self,
        device: &wgpu::Device,
        lines: &[LineInstance],
        points: &[PointInstance],
    ) {
        self.overlay_lines = Batch::new(device, "overlay lines", lines);
        self.overlay_points = Batch::new(device, "overlay points", points);
    }

    /// Draw the scene into `target`.
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &Target,
        camera: &Camera,
        style: &ViewStyle,
    ) {
        let size = Vec2::new(target.width as f32, target.height as f32);
        let background: u32 = if style.dark { 0x1c2128 } else { 0xeef1f4 };
        let index = |ridge: Option<usize>| ridge.map_or(-1.0, |i| i as f32);
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let scale = style.pixels_per_point;
        let globals = Globals {
            view_proj: camera.view_proj(size).to_cols_array_2d(),
            eye: camera.eye_or_direction().to_array(),
            viewport: [
                size.x,
                size.y,
                camera.near(),
                self.pointed.map_or(0.0, |patch| patch as f32 + 1.0),
            ],
            style: [
                flag(style.triangle_edges),
                flag(style.patch_colors),
                flag(style.patch_selection),
                index(style.hovered),
            ],
            sizes: [2.5 * scale, 5.0 * scale, 9.0 * scale, 5.0 * scale],
            surface_color: color(0xc3ccd6, 1.0),
            back_color: color(0xb5475f, 1.0),
            edge_color: color(0x27323d, 0.45),
            ridge_color: color(0x1463d8, 1.0),
            selected_color: color(0xff2d6f, 1.0),
            hovered_color: color(0xffb000, 1.0),
            corner_color: color(0xffffff, 1.0),
            vertex_color: color(0x27323d, 1.0),
            cuts: style.cuts,
        };
        queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));

        // The clear color bypasses the shaders, so it is given sRGB-encoded.
        let channel = |shift: u32| f64::from((background >> shift) & 0xff) / 255.0;
        let (r, g, b, a) = (channel(16), channel(8), channel(0), 1.0);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("view"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("view"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.multisampled,
                    depth_slice: None,
                    resolve_target: Some(&target.resolved_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);

            if let Some(batch) = &self.cells {
                pass.set_pipeline(&self.surface_pipeline);
                pass.set_vertex_buffer(0, batch.buffer.slice(..));
                pass.draw(0..batch.count, 0..1);
            }
            if let Some(batch) = &self.surface {
                pass.set_pipeline(&self.faces_pipeline);
                pass.set_vertex_buffer(0, batch.buffer.slice(..));
                pass.draw(0..batch.count, 0..1);
            }
            // Lines and points are rectangles of six vertices per instance.
            let mut instanced = |pipeline, batch: &Option<Batch>, visible: bool| {
                if let (Some(batch), true) = (batch, visible) {
                    pass.set_pipeline(pipeline);
                    pass.set_vertex_buffer(0, batch.buffer.slice(..));
                    pass.draw(0..6, 0..batch.count);
                }
            };
            instanced(&self.point_pipeline, &self.mesh_points, style.mesh_points);
            instanced(&self.line_pipeline, &self.layers, style.layers);
            instanced(&self.line_pipeline, &self.ridges, style.ridges);
            // Where ridges are drawn, they mark the borders of the patches,
            // and the line would look like selected ridges. It lies over the
            // grid points, which are wider and show on both sides of it.
            instanced(
                &self.line_pipeline,
                &self.selection_border,
                style.patch_selection && !style.ridges,
            );
            instanced(&self.line_pipeline, &self.pointed_border, true);
            instanced(&self.point_pipeline, &self.grid_points, style.grid_points);
            instanced(&self.point_pipeline, &self.corners, style.corners);
            instanced(&self.line_pipeline, &self.overlay_lines, true);
            instanced(&self.point_pipeline, &self.overlay_points, true);
            // Last, so that everything behind see-through parts shows through.
            if let Some(batch) = &self.transparent {
                pass.set_pipeline(&self.transparent_pipeline);
                pass.set_vertex_buffer(0, batch.buffer.slice(..));
                pass.draw(0..batch.count, 0..1);
            }
        }
        queue.submit([encoder.finish()]);
    }
}

/// How many words of 32 bits a row of the texture of the selected patches
/// holds: the bits of 2048 patches.
const SELECTION_WIDTH: u32 = 64;

fn selection_texture(device: &wgpu::Device, rows: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("selected patches"),
        size: wgpu::Extent3d {
            width: SELECTION_WIDTH,
            height: rows,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn bind_group_of(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    globals: &wgpu::Buffer,
    selection: &wgpu::Texture,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("view globals"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: globals.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(
                    &selection.create_view(&wgpu::TextureViewDescriptor::default()),
                ),
            },
        ],
    })
}

/// An edge of the faces of patches: its two ends, and the patches of the
/// faces on its sides (one at the border of the surface).
#[derive(Debug, Clone, PartialEq)]
struct Border {
    ends: [[f32; 3]; 2],
    patches: Vec<u32>,
}

/// The edges between faces of different patches, and those of one face
/// alone, of the faces of patches among `vertices` (three to a face). Faces
/// without a patch (cells) are left out. Ends that are the same point have
/// the same coordinates, as the faces are made from the same points.
fn patch_borders<'a>(vertices: impl Iterator<Item = &'a SurfaceVertex>) -> Vec<Border> {
    let vertices: Vec<&SurfaceVertex> = vertices.collect();
    let key = |v: &SurfaceVertex| v.position.map(f32::to_bits);
    // Every edge of every face, by its ends in order, with the patch.
    let mut edges: Vec<([[u32; 3]; 2], u32)> = Vec::new();
    for face in vertices.as_chunks::<3>().0 {
        if face[0].patch < 0.0 {
            continue;
        }
        let patch = face[0].patch.round() as u32;
        for k in 0..3 {
            let (a, b) = (key(face[k]), key(face[(k + 1) % 3]));
            edges.push(([a.min(b), a.max(b)], patch));
        }
    }
    edges.sort_unstable();
    let mut borders = Vec::new();
    for same in edges.chunk_by(|a, b| a.0 == b.0) {
        let mut patches: Vec<u32> = same.iter().map(|&(_, patch)| patch).collect();
        patches.dedup();
        if same.len() == 1 || patches.len() > 1 {
            borders.push(Border {
                ends: same[0].0.map(|end| end.map(f32::from_bits)),
                patches,
            });
        }
    }
    borders
}

/// The line around the patches whose bits are set: the borders with a
/// selected patch on one side and none on the other, or with nothing on
/// the other.
fn selection_border(borders: &[Border], bits: &[u32]) -> Vec<LineInstance> {
    let selected = |patch: u32| {
        let i = patch as usize;
        bits.get(i / 32)
            .is_some_and(|word| (word >> (i % 32)) & 1 == 1)
    };
    borders
        .iter()
        .filter(|border| {
            let n = border.patches.iter().filter(|&&p| selected(p)).count();
            n > 0 && (n < border.patches.len() || border.patches.len() == 1)
        })
        .map(|border| LineInstance {
            a: border.ends[0],
            b: border.ends[1],
            ridge: LineInstance::PATCH_BORDER,
        })
        .collect()
}

/// The bits of [`Renderer::set_selected_patches`] for a set of patches.
pub fn patch_bits(patches: impl IntoIterator<Item = usize>) -> Vec<u32> {
    let mut words = Vec::new();
    for patch in patches {
        if words.len() <= patch / 32 {
            words.resize(patch / 32 + 1, 0);
        }
        words[patch / 32] |= 1 << (patch % 32);
    }
    words
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    fn face(points: [[f32; 3]; 3], patch: f32) -> [SurfaceVertex; 3] {
        points.map(|position| SurfaceVertex {
            position,
            normal: [0.0, 0.0, 1.0],
            color: [1.0; 4],
            bary: [0.0; 3],
            patch,
        })
    }

    /// Patch 0 is one triangle, patch 1 two beside it; a cell (no patch)
    /// shares an edge with patch 0.
    fn faces() -> Vec<SurfaceVertex> {
        let p = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        [
            face([p[0], p[1], p[2]], 0.0),
            face([p[1], p[3], p[2]], 1.0),
            face([p[1], p[4], p[3]], 1.0),
            face([p[0], p[1], p[5]], -1.0),
        ]
        .concat()
    }

    #[test]
    fn the_line_goes_round_the_selected_patches_and_not_between_them() {
        let borders = patch_borders(faces().iter());
        // All edges but the one inside patch 1; the cell is left out.
        assert_eq!(borders.len(), 6);
        assert_eq!(selection_border(&borders, &patch_bits([0])).len(), 3);
        // Patches 0 and 1 together: not the edge between them.
        assert_eq!(selection_border(&borders, &patch_bits([0, 1])).len(), 5);
        assert!(selection_border(&borders, &[]).is_empty());
    }
}

#[cfg(test)]
mod shader_tests {
    /// The shaders are compiled only when a window or a picture is made;
    /// a mistake in them would otherwise show up only there.
    #[test]
    fn the_shaders_parse_and_validate() {
        let module = eframe::wgpu::naga::front::wgsl::parse_str(include_str!("shader.wgsl"))
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(include_str!("shader.wgsl"))));
        eframe::wgpu::naga::valid::Validator::new(
            eframe::wgpu::naga::valid::ValidationFlags::all(),
            eframe::wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}
