//! Geometry prepared for the GPU.
//!
//! Positions are stored relative to the centre of the model, in `f32`. This
//! keeps precision for models that sit far from the origin of their file.

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};
use penguinmesh_core::TriMesh;
use penguinmesh_core::ridge::RidgeGraph;
use penguinmesh_core::spacing::RidgePoints;
use penguinmesh_core::surface::SurfaceMesh;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SurfaceVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Colour of the vertex's patch, linear RGB.
    pub color: [f32; 3],
    /// Barycentric coordinate, used to draw the triangle edges.
    pub bary: [f32; 3],
}

/// One segment of a ridge.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LineInstance {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub ridge: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct PointInstance {
    pub position: [f32; 3],
    pub kind: f32,
}

impl PointInstance {
    /// A corner of the ridge graph.
    pub const CORNER: f32 = 0.0;
    /// A point of the mesh, shown as a possible click target.
    pub const MESH_POINT: f32 = 1.0;
    /// A point the draw tool is using.
    pub const MARKER: f32 = 2.0;
    /// A grid point on a ridge.
    pub const GRID_POINT: f32 = 3.0;
}

impl LineInstance {
    /// `ridge` value of a segment that belongs to a path being drawn.
    pub const PREVIEW: f32 = -2.0;
    /// `ridge` value of a segment of a selected ridge, drawn over the ridge.
    pub const SELECTED: f32 = -3.0;
}

pub struct Scene {
    /// Centre of the model in file coordinates; the local origin.
    pub origin: DVec3,
    /// Radius of a sphere around the origin that contains the model.
    pub radius: f32,
    pub surface: Vec<SurfaceVertex>,
    pub lines: Vec<LineInstance>,
    /// Corners of the ridge graph.
    pub corners: Vec<PointInstance>,
    /// Every point of the mesh.
    pub mesh_points: Vec<PointInstance>,
    /// Grid points on the ridges, without those at corners.
    pub grid_points: Vec<PointInstance>,
}

impl Scene {
    pub fn new(mesh: &TriMesh, graph: &RidgeGraph) -> Self {
        let (origin, radius) = match mesh.bounding_box() {
            Some(bb) => {
                let (min, max) = (DVec3::from(bb.min), DVec3::from(bb.max));
                (0.5 * (min + max), 0.5 * (max - min).length())
            }
            None => (DVec3::ZERO, 0.0),
        };
        let local = |i: u32| (DVec3::from(mesh.points[i as usize]) - origin).as_vec3();

        const BARY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut surface = Vec::with_capacity(mesh.triangles.len() * 3);
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let corners = tri.map(local);
            let normal = (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .normalize_or_zero();
            let color = patch_color(graph.triangle_patch[t]);
            for (corner, bary) in corners.iter().zip(BARY) {
                surface.push(SurfaceVertex {
                    position: corner.to_array(),
                    normal: normal.to_array(),
                    color,
                    bary,
                });
            }
        }

        let mut lines = Vec::new();
        for (id, ridge) in graph.ridges.iter().enumerate() {
            for segment in ridge.points.windows(2) {
                lines.push(LineInstance {
                    a: local(segment[0]).to_array(),
                    b: local(segment[1]).to_array(),
                    ridge: id as f32,
                });
            }
        }

        let corners = graph
            .corners
            .iter()
            .map(|corner| PointInstance {
                position: local(corner.point).to_array(),
                kind: PointInstance::CORNER,
            })
            .collect();
        let mesh_points = (0..mesh.points.len() as u32)
            .map(|i| PointInstance {
                position: local(i).to_array(),
                kind: PointInstance::MESH_POINT,
            })
            .collect();

        Scene {
            origin,
            // A single point or an empty mesh still needs a usable view.
            radius: if radius > 0.0 { radius as f32 } else { 1.0 },
            surface,
            lines,
            corners,
            mesh_points,
            grid_points: Vec::new(),
        }
    }

    /// The scene of a generated surface mesh, in the frame of the scene of
    /// the surface it was made from, so that the view does not jump.
    pub fn of_surface(&self, surface: &SurfaceMesh) -> Scene {
        let mesh = &surface.mesh;
        let local = |i: u32| self.to_local(mesh.points[i as usize]);
        const BARY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut triangles = Vec::with_capacity(mesh.triangles.len() * 3);
        for (tri, &patch) in mesh.triangles.iter().zip(&surface.triangle_patch) {
            let corners = tri.map(local);
            let normal = (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .normalize_or_zero();
            let color = patch_color(patch);
            for (corner, bary) in corners.iter().zip(BARY) {
                triangles.push(SurfaceVertex {
                    position: corner.to_array(),
                    normal: normal.to_array(),
                    color,
                    bary,
                });
            }
        }
        let mut lines = Vec::new();
        let mut ends: Vec<u32> = Vec::new();
        let mut grid_points = Vec::new();
        for (id, ridge) in surface.ridge_points.iter().enumerate() {
            for segment in ridge.windows(2) {
                lines.push(LineInstance {
                    a: local(segment[0]).to_array(),
                    b: local(segment[1]).to_array(),
                    ridge: id as f32,
                });
            }
            let closed = ridge.first() == ridge.last();
            if !closed {
                ends.extend([ridge[0], ridge[ridge.len() - 1]]);
            }
            let inner = if closed {
                0..ridge.len() - 1
            } else {
                1..ridge.len() - 1
            };
            grid_points.extend(ridge[inner].iter().map(|&v| PointInstance {
                position: local(v).to_array(),
                kind: PointInstance::GRID_POINT,
            }));
        }
        ends.sort_unstable();
        ends.dedup();
        Scene {
            origin: self.origin,
            radius: self.radius,
            surface: triangles,
            lines,
            corners: ends
                .into_iter()
                .map(|v| PointInstance {
                    position: local(v).to_array(),
                    kind: PointInstance::CORNER,
                })
                .collect(),
            mesh_points: Vec::new(),
            grid_points,
        }
    }

    /// Set the grid points on the ridges, one entry per ridge. The end
    /// points of open ridges are corners, which are shown as such.
    pub fn set_grid(&mut self, graph: &RidgeGraph, ridges: &[RidgePoints]) {
        self.grid_points.clear();
        for (ridge, grid) in graph.ridges.iter().zip(ridges) {
            let n = grid.points.len();
            let inner = if ridge.is_closed() {
                0..n - 1
            } else {
                1..n - 1
            };
            for &point in &grid.points[inner] {
                self.grid_points.push(PointInstance {
                    position: self.to_local(point).to_array(),
                    kind: PointInstance::GRID_POINT,
                });
            }
        }
    }

    /// Convert a point from file coordinates to the local frame.
    pub fn to_local(&self, point: [f64; 3]) -> Vec3 {
        (DVec3::from(point) - self.origin).as_vec3()
    }
}

/// A light, distinct colour per patch. Neighbouring indices get hues far
/// apart by stepping around the colour wheel with the golden ratio.
fn patch_color(patch: u32) -> [f32; 3] {
    let hue = (patch as f32 * 0.618_034).fract();
    let (saturation, value) = (0.28, 0.92);
    let k = |n: f32| {
        let k = (n + hue * 6.0) % 6.0;
        value - value * saturation * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    [k(5.0), k(3.0), k(1.0)].map(srgb_to_linear)
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear RGBA from a `0xRRGGBB` colour and an alpha.
pub fn color(hex: u32, alpha: f32) -> [f32; 4] {
    let channel = |shift: u32| srgb_to_linear(((hex >> shift) & 0xff) as f32 / 255.0);
    [channel(16), channel(8), channel(0), alpha]
}

#[cfg(test)]
mod tests {
    use super::*;
    use penguinmesh_core::ridge::{RidgeOptions, extract_ridges};

    fn tetrahedron() -> TriMesh {
        TriMesh {
            points: vec![
                [10.0, 10.0, 10.0],
                [12.0, 10.0, 10.0],
                [10.0, 12.0, 10.0],
                [10.0, 10.0, 12.0],
            ],
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        }
    }

    #[test]
    fn scene_is_centred_and_complete() {
        let mesh = tetrahedron();
        let graph = extract_ridges(&mesh, &RidgeOptions::default());
        let scene = Scene::new(&mesh, &graph);
        assert_eq!(scene.origin, DVec3::splat(11.0));
        assert!((scene.radius - 3f32.sqrt()).abs() < 1e-6);
        assert_eq!(scene.surface.len(), 12);
        assert_eq!(scene.lines.len(), 6);
        assert_eq!(scene.corners.len(), 4);
        assert_eq!(scene.mesh_points.len(), 4);
        for vertex in &scene.surface {
            assert!(Vec3::from(vertex.position).length() <= scene.radius * 1.0001);
        }
        // Outward normal of the first face (z = 10) points down.
        assert_eq!(scene.surface[0].normal, [0.0, 0.0, -1.0]);
    }

    #[test]
    fn patch_colours_are_light_and_distinct() {
        let colors: Vec<_> = (0..8).map(patch_color).collect();
        for (i, a) in colors.iter().enumerate() {
            assert!(a.iter().all(|&c| (0.2..=1.0).contains(&c)));
            for b in &colors[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn hex_colours_convert_to_linear() {
        assert_eq!(color(0xffffff, 1.0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(color(0x000000, 0.5), [0.0, 0.0, 0.0, 0.5]);
        assert!((color(0x808080, 1.0)[0] - 0.2159).abs() < 1e-3);
    }
}
