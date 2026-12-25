//! Geometry prepared for the GPU.
//!
//! Positions are stored relative to the center of the model, in `f32`. This
//! keeps precision for models that sit far from the origin of their file.

use std::collections::{BTreeMap, HashMap};

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};
use penguinmesh_core::TriMesh;
use penguinmesh_core::ridge::RidgeGraph;
use penguinmesh_core::surface::{Quads, SurfaceMesh};
use penguinmesh_core::volume::quality::{pyramid_angles_deg, tet_dihedral_angles_deg};
use penguinmesh_core::volume::{
    HEXAHEDRON_FACES, PRISM_FACES, PYRAMID_FACES, TET_FACES, VolumeMesh,
    hexahedron_scaled_jacobian, prism_scaled_jacobian,
};

use crate::camera::Camera;
use crate::clip::Plane;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SurfaceVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Color of the vertex's patch, linear RGB, and the opacity of its part.
    pub color: [f32; 4],
    /// Barycentric coordinate, used to draw the triangle edges.
    pub bary: [f32; 3],
    /// The patch of the triangle, so that a selected patch can be shown;
    /// -1 for none (tetrahedra of a volume mesh).
    pub patch: f32,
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
    /// `ridge` value of an edge of the layers drawn before they are made.
    pub const LAYER: f32 = -4.0;
    /// `ridge` value of an edge of the layers that only one of their faces
    /// has: where they end.
    pub const LAYER_EDGE: f32 = -5.0;
    /// `ridge` value of an edge that marks where something is wrong.
    pub const DEFECT: f32 = -6.0;
    /// `ridge` values of the edges of layers that do not fit each other,
    /// drawn each as they would be alone: an edge, and one where they end.
    pub const LAYER_UNFIT: f32 = -7.0;
    pub const LAYER_UNFIT_EDGE: f32 = -8.0;
    /// `ridge` value of a segment of a ridge with a fan of the volume
    /// layers, drawn in the Volume step.
    pub const FAN: f32 = -9.0;
    /// `ridge` value of a segment of a ridge that could have a fan, drawn
    /// dashed.
    pub const FAN_OFFERED: f32 = -10.0;
    /// `ridge` values of a segment of the ridge of a fan that is pointed
    /// at, and of a selected one.
    pub const FAN_HOVERED: f32 = -11.0;
    pub const FAN_SELECTED: f32 = -12.0;
    /// `ridge` value of a segment of a ridge linked to a selected one,
    /// drawn dashed.
    pub const LINKED: f32 = -13.0;
    /// `ridge` value of an edge of the line around selected patches, drawn
    /// over the grid points.
    pub const PATCH_BORDER: f32 = -14.0;
    /// `ridge` value of an edge of the line around the patch whose row is
    /// pointed at.
    pub const POINTED_BORDER: f32 = -15.0;
}

pub struct Scene {
    /// Center of the model in file coordinates; the local origin.
    pub origin: DVec3,
    /// Radius of a sphere around the origin that contains the model.
    pub radius: f32,
    /// Triangles of parts that hide what lies behind them.
    pub surface: Vec<SurfaceVertex>,
    /// Triangles of see-through parts, drawn after everything else.
    pub transparent: Vec<SurfaceVertex>,
    pub lines: Vec<LineInstance>,
    /// Corners of the ridge graph.
    pub corners: Vec<PointInstance>,
    /// Every point of the mesh.
    pub mesh_points: Vec<PointInstance>,
    /// Grid points on the ridges, without those at corners.
    pub grid_points: Vec<PointInstance>,
    /// The edges of the layers as they will be made (see [`Scene::set_layers`]).
    pub layer_lines: Vec<LineInstance>,
    /// The opacity of the part of each point of the mesh: 0 for a hidden
    /// part, which is neither drawn nor picked; below 1 for a see-through
    /// part, which hides nothing from picking. Empty if every part is
    /// opaque. A point at which parts are joined has the opacity of the
    /// part that is seen best.
    pub opacity: Vec<f32>,
    /// The opacity of the part of each triangle of the mesh. Empty if the
    /// first point of a triangle tells it.
    face_opacity: Vec<f32>,
    /// For each ridge, whether it is drawn: whether a patch beside it is.
    /// Empty if the first point of a ridge tells it.
    ridge_shown: Vec<bool>,
}

impl Scene {
    /// The scene of a surface with its ridges. `opacity` gives for every
    /// point the opacity of its part (see [`Scene::opacity`]); an empty
    /// list draws everything opaque.
    pub fn new(mesh: &TriMesh, graph: &RidgeGraph, opacity: Vec<f32>) -> Self {
        Self::with_quads(mesh, &Quads::default(), graph, opacity, Vec::new())
    }

    /// [`Scene::new`], with the quadrilaterals of the surface, each as two
    /// of its triangles, drawn without their diagonals. `face_opacity`
    /// gives for every triangle the opacity of its part, where the points
    /// do not tell it: parts that are joined share points (an empty list
    /// takes the opacity of the first point of each triangle).
    pub fn with_quads(
        mesh: &TriMesh,
        quads: &Quads,
        graph: &RidgeGraph,
        opacity: Vec<f32>,
        face_opacity: Vec<f32>,
    ) -> Self {
        let (origin, radius) = match mesh.bounding_box() {
            Some(bb) => {
                let (min, max) = (DVec3::from(bb.min), DVec3::from(bb.max));
                (0.5 * (min + max), 0.5 * (max - min).length())
            }
            None => (DVec3::ZERO, 0.0),
        };
        let local = |i: u32| (DVec3::from(mesh.points[i as usize]) - origin).as_vec3();
        let alpha = |i: u32| opacity.get(i as usize).copied().unwrap_or(1.0);
        let is_shown = |i: u32| alpha(i) > 0.0;
        let face_alpha = |t: usize| {
            let own = face_opacity.get(t).copied();
            own.unwrap_or_else(|| alpha(mesh.triangles[t][0]))
        };
        // A ridge is drawn with the patches beside it.
        let ridge_shown: Vec<bool> = graph
            .ridges
            .iter()
            .map(|ridge| {
                let mut beside = ridge.patches.iter().filter_map(|&patch| {
                    let first = graph.patches[patch as usize].triangles.first()?;
                    Some(face_alpha(*first as usize) > 0.0)
                });
                match beside.next() {
                    Some(first) => first || beside.any(|shown| shown),
                    None => is_shown(ridge.points[0]),
                }
            })
            .collect();

        const BARY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut surface = Vec::with_capacity(mesh.triangles.len() * 3);
        let mut transparent = Vec::new();
        let diagonal = diagonal_corners(mesh, quads);
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let a = face_alpha(t);
            if a <= 0.0 {
                continue;
            }
            let corners = tri.map(local);
            let normal = (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .normalize_or_zero();
            let [r, g, b] = patch_color(graph.triangle_patch[t]);
            let color = [r, g, b, a];
            let list = if a < 1.0 {
                &mut transparent
            } else {
                &mut surface
            };
            let patch = graph.triangle_patch[t] as f32;
            for (corner, mut bary) in corners.iter().zip(BARY) {
                if let Some(k) = diagonal[t] {
                    bary[k] = 1.0;
                }
                list.push(SurfaceVertex {
                    position: corner.to_array(),
                    normal: normal.to_array(),
                    color,
                    bary,
                    patch,
                });
            }
        }

        let mut lines = Vec::new();
        for (id, ridge) in graph.ridges.iter().enumerate() {
            if !ridge_shown[id] {
                continue;
            }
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
            .filter(|corner| is_shown(corner.point))
            .map(|corner| PointInstance {
                position: local(corner.point).to_array(),
                kind: PointInstance::CORNER,
            })
            .collect();
        let mesh_points = (0..mesh.points.len() as u32)
            .filter(|&i| is_shown(i))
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
            transparent,
            lines,
            corners,
            mesh_points,
            grid_points: Vec::new(),
            layer_lines: Vec::new(),
            opacity,
            face_opacity,
            ridge_shown,
        }
    }

    /// A camera that looks at the parts that are shown.
    pub fn fitted_camera(&self) -> Camera {
        let points = || {
            self.surface
                .iter()
                .chain(&self.transparent)
                .map(|v| Vec3::from(v.position))
                .chain(
                    self.lines
                        .iter()
                        .flat_map(|l| [Vec3::from(l.a), Vec3::from(l.b)]),
                )
        };
        let Some(first) = points().next() else {
            return Camera::fit_to(self.radius, self.origin, self.origin, self.radius);
        };
        let (min, max) = points().fold((first, first), |(min, max), p| (min.min(p), max.max(p)));
        let radius = 0.5 * (max - min).length();
        Camera::fit_to(
            self.radius,
            self.origin,
            self.origin + (0.5 * (min + max)).as_dvec3(),
            radius.max(1e-6 * self.radius),
        )
    }

    /// The opacity of the part of a point of the mesh.
    pub fn opacity(&self, point: u32) -> f32 {
        self.opacity.get(point as usize).copied().unwrap_or(1.0)
    }

    /// Whether a point of the mesh is drawn.
    pub fn is_shown(&self, point: u32) -> bool {
        self.opacity(point) > 0.0
    }

    /// The opacity of the part of a triangle of `mesh`, the mesh of the
    /// scene.
    pub fn face_opacity(&self, mesh: &TriMesh, triangle: usize) -> f32 {
        let own = self.face_opacity.get(triangle).copied();
        own.unwrap_or_else(|| self.opacity(mesh.triangles[triangle][0]))
    }

    /// Whether a ridge of `graph`, the ridge graph of the scene, is drawn.
    pub fn ridge_is_shown(&self, graph: &RidgeGraph, ridge: usize) -> bool {
        let own = self.ridge_shown.get(ridge).copied();
        own.unwrap_or_else(|| self.is_shown(graph.ridges[ridge].points[0]))
    }

    /// The scene of a generated surface mesh: its faces, and the grid points
    /// and corners of the ridges where a face that is drawn has them. The
    /// lines of the ridges belong to the steps before it. It is in the
    /// frame of the scene of the surface it was made from, so
    /// that the view does not jump. `patch_opacity` gives the opacity of
    /// every patch, 0 for one not drawn.
    pub fn of_surface(&self, surface: &SurfaceMesh, patch_opacity: &[f32]) -> Scene {
        let mesh = &surface.mesh;
        let local = |i: u32| self.to_local(mesh.points[i as usize]);
        const BARY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut triangles = Vec::with_capacity(mesh.triangles.len() * 3);
        let mut transparent = Vec::new();
        let hidden = diagonal_corners(mesh, &surface.quads);
        let mut drawn = vec![false; mesh.points.len()];
        for (t, (tri, &patch)) in mesh
            .triangles
            .iter()
            .zip(&surface.triangle_patch)
            .enumerate()
        {
            let a = patch_opacity.get(patch as usize).copied().unwrap_or(1.0);
            if a <= 0.0 {
                continue;
            }
            for &v in tri {
                drawn[v as usize] = true;
            }
            let corners = tri.map(local);
            let normal = (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .normalize_or_zero();
            let [r, g, b] = patch_color(patch);
            let color = [r, g, b, a];
            let list = if a < 1.0 {
                &mut transparent
            } else {
                &mut triangles
            };
            let diagonal = hidden[t];
            for (corner, mut bary) in corners.iter().zip(BARY) {
                if let Some(k) = diagonal {
                    bary[k] = 1.0;
                }
                list.push(SurfaceVertex {
                    position: corner.to_array(),
                    normal: normal.to_array(),
                    color,
                    bary,
                    patch: patch as f32,
                });
            }
        }
        // The grid points, each once, without the ends of a ridge that is
        // not closed: those are corners. The grid points of a closed ridge
        // begin and end at the same point.
        let mut taken = vec![false; mesh.points.len()];
        for points in &surface.ridge_points {
            if let (Some(&first), Some(&last)) = (points.first(), points.last())
                && first != last
            {
                taken[first as usize] = true;
                taken[last as usize] = true;
            }
        }
        // The corners, each once, where a face that is drawn has them.
        let mut corners = Vec::new();
        let mut corner_taken = vec![false; mesh.points.len()];
        for points in &surface.ridge_points {
            if let (Some(&first), Some(&last)) = (points.first(), points.last())
                && first != last
            {
                for v in [first, last] {
                    if drawn[v as usize] && !std::mem::replace(&mut corner_taken[v as usize], true)
                    {
                        corners.push(PointInstance {
                            position: local(v).to_array(),
                            kind: PointInstance::CORNER,
                        });
                    }
                }
            }
        }
        let mut grid_points = Vec::new();
        for &v in surface.ridge_points.iter().flatten() {
            if drawn[v as usize] && !taken[v as usize] {
                taken[v as usize] = true;
                grid_points.push(PointInstance {
                    position: local(v).to_array(),
                    kind: PointInstance::GRID_POINT,
                });
            }
        }
        Scene {
            origin: self.origin,
            radius: self.radius,
            surface: triangles,
            transparent,
            lines: Vec::new(),
            corners,
            mesh_points: Vec::new(),
            grid_points,
            layer_lines: Vec::new(),
            opacity: Vec::new(),
            face_opacity: Vec::new(),
            ridge_shown: Vec::new(),
        }
    }

    /// This scene with the faces of `other`, which is in the same frame,
    /// drawn together; the lines and points of `other` are left out.
    /// Nothing of the result is picked.
    pub fn with_faces_of(&self, other: &Scene) -> Scene {
        Scene {
            origin: self.origin,
            radius: self.radius.max(other.radius),
            surface: [&self.surface[..], &other.surface[..]].concat(),
            transparent: [&self.transparent[..], &other.transparent[..]].concat(),
            lines: self.lines.clone(),
            corners: self.corners.clone(),
            mesh_points: self.mesh_points.clone(),
            grid_points: self.grid_points.clone(),
            layer_lines: self.layer_lines.clone(),
            opacity: Vec::new(),
            face_opacity: Vec::new(),
            ridge_shown: Vec::new(),
        }
    }

    /// This scene with the faces of all of `others`, as
    /// [`Scene::with_faces_of`] puts two together.
    pub fn with_faces_of_all(&self, others: &[&Scene]) -> Scene {
        let mut all = self.with_faces_of(&self.without_faces());
        for other in others {
            all.radius = all.radius.max(other.radius);
            all.surface.extend_from_slice(&other.surface);
            all.transparent.extend_from_slice(&other.transparent);
        }
        all
    }

    /// How far along a ray, from `origin` in the direction `direction`
    /// in the local frame, the nearest face of this scene lies, if the
    /// ray meets one.
    pub fn face_along(&self, origin: Vec3, direction: Vec3) -> Option<f32> {
        let mut nearest: Option<f32> = None;
        let (opaque, clear) = (
            self.surface.as_chunks::<3>().0,
            self.transparent.as_chunks::<3>().0,
        );
        for face in opaque.iter().chain(clear) {
            let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(face[k].position));
            let (edge1, edge2) = (b - a, c - a);
            let p = direction.cross(edge2);
            let determinant = edge1.dot(p);
            if determinant == 0.0 {
                continue;
            }
            let s = origin - a;
            let u = s.dot(p) / determinant;
            let q = s.cross(edge1);
            let v = direction.dot(q) / determinant;
            if u < 0.0 || v < 0.0 || u + v > 1.0 {
                continue;
            }
            let distance = edge2.dot(q) / determinant;
            if distance > 0.0 && nearest.is_none_or(|n| distance < n) {
                nearest = Some(distance);
            }
        }
        nearest
    }

    /// The frame of this scene with nothing in it.
    pub fn without_faces(&self) -> Scene {
        Scene {
            origin: self.origin,
            radius: self.radius,
            surface: Vec::new(),
            transparent: Vec::new(),
            lines: Vec::new(),
            corners: Vec::new(),
            mesh_points: Vec::new(),
            grid_points: Vec::new(),
            layer_lines: Vec::new(),
            opacity: Vec::new(),
            face_opacity: Vec::new(),
            ridge_shown: Vec::new(),
        }
    }

    /// The scene of a volume mesh cut open, in the frame of this scene.
    ///
    /// The cells whose middle the plane keeps are drawn whole: their faces
    /// on the boundary, and the faces they show where their neighbors
    /// were taken away. Without a plane all are kept. The color of a face tells the smallest
    /// dihedral angle of its tetrahedron, and for a prism or a hexahedron
    /// of the layers the angle whose sine is its scaled Jacobian. With
    /// `opacity` below 1 the faces let what lies behind them show through.
    /// The faces of the cells of the layers whose corners, in increasing
    /// order and filled up with `u32::MAX`, are in `left_out` are not
    /// drawn: something else draws them.
    #[allow(clippy::too_many_arguments)]
    pub fn of_volume(
        &self,
        mesh: &VolumeMesh,
        neighbors: &[[u32; 4]],
        left_out: &std::collections::HashSet<[u32; 4]>,
        plane: Option<&Plane>,
        opacity: f32,
    ) -> Scene {
        const BARY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        // Whether the cell with these corners is kept: its middle is.
        let keeps = |corners: &mut dyn Iterator<Item = [f64; 3]>| {
            let Some(plane) = plane else {
                return true;
            };
            let (mut sum, mut count) = ([0.0; 3], 0.0);
            for p in corners {
                for k in 0..3 {
                    sum[k] += p[k];
                }
                count += 1.0;
            }
            plane.keeps(sum.map(|x| x / count))
        };
        let at = |v: u32| mesh.points[v as usize];
        let kept: Vec<bool> = mesh
            .tets
            .iter()
            .map(|tet| keeps(&mut tet.iter().map(|&v| at(v))))
            .collect();
        // The pyramids are cells like the tetrahedra. A tetrahedron and a
        // pyramid meet at a side of the pyramid.
        let kept_pyramid: Vec<bool> = mesh
            .pyramids
            .iter()
            .map(|p| keeps(&mut p.iter().map(|&v| at(v))))
            .collect();
        let side_key = |p: &[u32; 5], k: usize| {
            let mut key = [p[k], p[(k + 1) % 4], p[4]];
            key.sort_unstable();
            key
        };
        // For every side of a pyramid: its points, the pyramid, and the
        // tetrahedron on its other side.
        let mut sides: Vec<([u32; 3], usize, Option<usize>)> = mesh
            .pyramids
            .iter()
            .enumerate()
            .flat_map(|(k, p)| (0..4).map(move |i| (side_key(p, i), k, None)))
            .collect();
        sides.sort_unstable();
        let side_at = |sides: &[([u32; 3], usize, Option<usize>)], key: [u32; 3]| {
            sides.binary_search_by(|s| s.0.cmp(&key)).ok()
        };
        let face_of = |tet: &[u32; 4], slot: usize| {
            let mut key = [
                tet[(slot + 1) % 4],
                tet[(slot + 2) % 4],
                tet[(slot + 3) % 4],
            ];
            key.sort_unstable();
            key
        };
        if !sides.is_empty() {
            for (t, tet) in mesh.tets.iter().enumerate() {
                for (slot, &neighbor) in neighbors[t].iter().enumerate() {
                    if neighbor == u32::MAX
                        && let Some(at) = side_at(&sides, face_of(tet, slot))
                    {
                        sides[at].2 = Some(t);
                    }
                }
            }
        }
        // The cells of the layers, prisms first: whether each is kept,
        // and the cells at every one of their faces.
        let layer_cells: Vec<&[u32]> = mesh
            .prisms
            .iter()
            .map(|p| &p[..])
            .chain(mesh.hexahedra.iter().map(|h| &h[..]))
            .chain(mesh.layer_tets.iter().map(|t| &t[..]))
            .chain(mesh.layer_pyramids.iter().map(|p| &p[..]))
            .collect();
        let layer_faces = |cell: &[u32]| -> &'static [&'static [usize]] {
            match cell.len() {
                4 => &TET_FACES,
                5 => &PYRAMID_FACES,
                6 => &PRISM_FACES,
                _ => &HEXAHEDRON_FACES,
            }
        };
        let kept_layer: Vec<bool> = layer_cells
            .iter()
            .map(|cell| keeps(&mut cell.iter().map(|&v| at(v))))
            .collect();
        let padded = |corners: &[u32]| {
            let mut key = [u32::MAX; 4];
            key[..corners.len()].copy_from_slice(corners);
            key.sort_unstable();
            key
        };
        let mut at_face: HashMap<[u32; 4], Vec<usize>> = HashMap::new();
        for (c, cell) in layer_cells.iter().enumerate() {
            for face in layer_faces(cell) {
                let corners: Vec<u32> = face.iter().map(|&k| cell[k]).collect();
                at_face.entry(padded(&corners)).or_default().push(c);
            }
        }
        // Whether a cell of the layers that is kept has this face.
        let layer_kept_at = |corners: &[u32]| {
            at_face
                .get(&padded(corners))
                .is_some_and(|cells| cells.iter().any(|&c| kept_layer[c]))
        };
        // The tetrahedra and the pyramids at the outer faces of the
        // layers.
        let mut tet_at: HashMap<[u32; 4], usize> = HashMap::new();
        let mut pyramid_at: HashMap<[u32; 4], usize> = HashMap::new();
        if !layer_cells.is_empty() {
            for (t, tet) in mesh.tets.iter().enumerate() {
                for (slot, &neighbor) in neighbors[t].iter().enumerate() {
                    if neighbor == u32::MAX {
                        tet_at.insert(padded(&face_of(tet, slot)), t);
                    }
                }
            }
            for (k, pyramid) in mesh.pyramids.iter().enumerate() {
                pyramid_at.insert(padded(&pyramid[..4]), k);
            }
        }
        let mut surface = Vec::new();
        // A face of a cell, seen from outside the cell: its corners go
        // around counterclockwise, as those of a surface seen from its front.
        // `hidden` is the corner across from an edge that is not drawn.
        let mut draw =
            |mut face: [Vec3; 3], inside: Vec3, color: [f32; 3], hidden: Option<usize>| {
                let mut hidden = hidden;
                if (face[1] - face[0])
                    .cross(face[2] - face[0])
                    .dot(inside - face[0])
                    > 0.0
                {
                    face.swap(1, 2);
                    hidden = hidden.map(|k| [0, 2, 1][k]);
                }
                let normal = (face[1] - face[0])
                    .cross(face[2] - face[0])
                    .normalize_or_zero();
                let [r, g, b] = color;
                for (corner, mut bary) in face.iter().zip(BARY) {
                    if let Some(k) = hidden {
                        bary[k] = 1.0;
                    }
                    surface.push(SurfaceVertex {
                        position: corner.to_array(),
                        normal: normal.to_array(),
                        color: [r, g, b, opacity],
                        bary,
                        patch: -1.0,
                    });
                }
            };
        for (t, tet) in mesh.tets.iter().enumerate() {
            if !kept[t] {
                continue;
            }
            let shown: Vec<usize> = (0..4)
                .filter(|&slot| {
                    let n = neighbors[t][slot];
                    if n != u32::MAX {
                        return !kept[n as usize];
                    }
                    // On the boundary, or at a pyramid or a cell of the
                    // layers that was taken away.
                    side_at(&sides, face_of(tet, slot)).is_none_or(|at| !kept_pyramid[sides[at].1])
                        && !layer_kept_at(&face_of(tet, slot))
                })
                .collect();
            if shown.is_empty() {
                continue;
            }
            let angles = tet_dihedral_angles_deg(&mesh.corners(t));
            let smallest = angles.iter().copied().fold(f64::INFINITY, f64::min);
            let color = angle_color(smallest as f32);
            let local = tet.map(|v| self.to_local(mesh.points[v as usize]));
            for slot in shown {
                let face: Vec<Vec3> = (0..4).filter(|&k| k != slot).map(|k| local[k]).collect();
                draw([face[0], face[1], face[2]], local[slot], color, None);
            }
        }
        for (k, pyramid) in mesh.pyramids.iter().enumerate() {
            if !kept_pyramid[k] {
                continue;
            }
            let corners = pyramid.map(|v| mesh.points[v as usize]);
            let angles = pyramid_angles_deg(&corners);
            let smallest = angles.iter().copied().fold(f64::INFINITY, f64::min);
            let color = angle_color(smallest as f32);
            let local = corners.map(|p| self.to_local(p));
            let middle = local.iter().copied().sum::<Vec3>() / 5.0;
            // The base is on the boundary, or on a cell of the layers: two
            // triangles, without the edge between them.
            if !layer_kept_at(&pyramid[..4]) {
                draw([local[0], local[1], local[2]], middle, color, Some(1));
                draw([local[0], local[2], local[3]], middle, color, Some(2));
            }
            for i in 0..4 {
                let key = side_key(pyramid, i);
                // A side another kept pyramid shares is inside.
                let first = sides.partition_point(|s| s.0 < key);
                let shared = sides[first..]
                    .iter()
                    .take_while(|s| s.0 == key)
                    .any(|s| s.1 != k && kept_pyramid[s.1]);
                let across = side_at(&sides, key).and_then(|at| sides[at].2);
                if !shared && across.is_none_or(|t| !kept[t]) {
                    draw(
                        [local[i], local[(i + 1) % 4], local[4]],
                        middle,
                        color,
                        None,
                    );
                }
            }
        }
        for (c, cell) in layer_cells.iter().enumerate() {
            if !kept_layer[c] {
                continue;
            }
            // Prisms and hexahedra by their scaled Jacobian, as an angle;
            // tetrahedra and pyramids by their least angle, as those of
            // the rest are.
            let at = |v: u32| mesh.points[v as usize];
            let least = |angles: &[f64]| angles.iter().copied().fold(f64::INFINITY, f64::min);
            let degrees = match cell.len() {
                4 => least(&tet_dihedral_angles_deg(&[
                    at(cell[0]),
                    at(cell[1]),
                    at(cell[2]),
                    at(cell[3]),
                ])),
                5 => least(&pyramid_angles_deg(&[
                    at(cell[0]),
                    at(cell[1]),
                    at(cell[2]),
                    at(cell[3]),
                    at(cell[4]),
                ])),
                6 => prism_scaled_jacobian(
                    &mesh.points,
                    &<[u32; 6]>::try_from(*cell).expect("six corners"),
                )
                .clamp(0.0, 1.0)
                .asin()
                .to_degrees(),
                _ => hexahedron_scaled_jacobian(
                    &mesh.points,
                    &<[u32; 8]>::try_from(*cell).expect("eight corners"),
                )
                .clamp(0.0, 1.0)
                .asin()
                .to_degrees(),
            };
            let color = angle_color(degrees as f32);
            let local: Vec<Vec3> = cell
                .iter()
                .map(|&v| self.to_local(mesh.points[v as usize]))
                .collect();
            let middle = local.iter().copied().sum::<Vec3>() / local.len() as f32;
            for face in layer_faces(cell) {
                let corners: Vec<u32> = face.iter().map(|&k| cell[k]).collect();
                let key = padded(&corners);
                // A face another kept cell has is inside: a cell of the
                // layers, a tetrahedron or a pyramid.
                let shared = at_face[&key]
                    .iter()
                    .any(|&other| other != c && kept_layer[other])
                    || tet_at.get(&key).is_some_and(|&t| kept[t])
                    || pyramid_at.get(&key).is_some_and(|&k| kept_pyramid[k]);
                if shared || left_out.contains(&key) {
                    continue;
                }
                let p: Vec<Vec3> = face.iter().map(|&k| local[k]).collect();
                if p.len() == 3 {
                    draw([p[0], p[1], p[2]], middle, color, None);
                } else {
                    draw([p[0], p[1], p[2]], middle, color, Some(1));
                    draw([p[0], p[2], p[3]], middle, color, Some(2));
                }
            }
        }
        let (surface, transparent) = if opacity < 1.0 {
            (Vec::new(), surface)
        } else {
            (surface, Vec::new())
        };
        Scene {
            origin: self.origin,
            radius: self.radius,
            surface,
            transparent,
            lines: Vec::new(),
            corners: Vec::new(),
            mesh_points: Vec::new(),
            grid_points: Vec::new(),
            layer_lines: Vec::new(),
            opacity: Vec::new(),
            face_opacity: Vec::new(),
            ridge_shown: Vec::new(),
        }
    }

    /// Set the grid points on the ridges, one entry per ridge. The end
    /// points of open ridges are corners, which are shown as such.
    pub fn set_grid(&mut self, graph: &RidgeGraph, ridges: &[Vec<[f64; 3]>]) {
        self.grid_points.clear();
        for (id, (ridge, points)) in graph.ridges.iter().zip(ridges).enumerate() {
            if !self.ridge_is_shown(graph, id) {
                continue;
            }
            let n = points.len();
            let inner = if ridge.is_closed() {
                0..n - 1
            } else {
                1..n - 1
            };
            for &point in &points[inner] {
                self.grid_points.push(PointInstance {
                    position: self.to_local(point).to_array(),
                    kind: PointInstance::GRID_POINT,
                });
            }
        }
    }

    /// Set the faces of the layers as they will be made, each with the
    /// patch it lies on; those on patches whose part is hidden are left out
    /// (`patch_opacity` 0). An edge of one face only is drawn wider: there
    /// the layers end. `unfit` are the faces of layers that do not fit
    /// the layers they meet, drawn in red.
    pub fn set_layers(
        &mut self,
        faces: &[(u32, Vec<[f64; 3]>)],
        unfit: &[(u32, Vec<[f64; 3]>)],
        patch_opacity: &[f32],
    ) {
        self.layer_lines = self.layer_edges(faces, patch_opacity, false);
        let wrong = self.layer_edges(unfit, patch_opacity, true);
        self.layer_lines.extend(wrong);
    }

    /// The edges of faces of layers, as lines.
    fn layer_edges(
        &self,
        faces: &[(u32, Vec<[f64; 3]>)],
        patch_opacity: &[f32],
        unfit: bool,
    ) -> Vec<LineInstance> {
        let (inner, end) = if unfit {
            (LineInstance::LAYER_UNFIT, LineInstance::LAYER_UNFIT_EDGE)
        } else {
            (LineInstance::LAYER, LineInstance::LAYER_EDGE)
        };
        let bits = |p: [f64; 3]| p.map(f64::to_bits);
        // By their two ends: the edge, and how many faces have it.
        type Edge = ([f64; 3], [f64; 3], usize);
        let mut edges: BTreeMap<([u64; 3], [u64; 3]), Edge> = BTreeMap::new();
        for (patch, corners) in faces {
            if patch_opacity.get(*patch as usize) == Some(&0.0) {
                continue;
            }
            for (i, &a) in corners.iter().enumerate() {
                let b = corners[(i + 1) % corners.len()];
                let key = if bits(a) < bits(b) {
                    (bits(a), bits(b))
                } else {
                    (bits(b), bits(a))
                };
                edges.entry(key).or_insert((a, b, 0)).2 += 1;
            }
        }
        edges
            .into_values()
            .map(|(a, b, faces)| LineInstance {
                a: self.to_local(a).to_array(),
                b: self.to_local(b).to_array(),
                ridge: if faces == 1 { end } else { inner },
            })
            .collect()
    }

    /// Convert a point from file coordinates to the local frame.
    pub fn to_local(&self, point: [f64; 3]) -> Vec3 {
        (DVec3::from(point) - self.origin).as_vec3()
    }
}

/// A quadrilateral is drawn as its two triangles, without the edge between
/// them: the barycentric coordinate that is zero on that edge is set to
/// one at all three corners. For every triangle that is half of one of
/// `quads`, the corner of that coordinate: the one off the diagonal.
fn diagonal_corners(mesh: &TriMesh, quads: &Quads) -> Vec<Option<usize>> {
    let mut corner = vec![None; mesh.triangles.len()];
    for &[first, second] in &quads.triangles {
        for (t, other) in [(first, second), (second, first)] {
            let other = mesh.triangles[other as usize];
            corner[t as usize] = mesh.triangles[t as usize]
                .iter()
                .position(|v| !other.contains(v));
        }
    }
    corner
}

/// The color for a tetrahedron whose smallest dihedral angle is `degrees`:
/// red at 0, yellow at 30, green from 70 on. Linear RGB.
pub fn angle_color(degrees: f32) -> [f32; 3] {
    angle_srgb(degrees).map(srgb_to_linear)
}

/// The angle at which the colors of [`angle_color`] stop changing.
pub const GREEN_FROM: f32 = 70.0;

/// The same color in sRGB from 0 to 1, as the legend of the view draws it.
pub fn angle_srgb(degrees: f32) -> [f32; 3] {
    const STOPS: [(f32, [f32; 3]); 3] = [
        (0.0, [0.80, 0.15, 0.12]),
        (30.0, [0.93, 0.80, 0.30]),
        (GREEN_FROM, [0.35, 0.72, 0.55]),
    ];
    let d = degrees.clamp(0.0, GREEN_FROM);
    let (low, high) = if d < STOPS[1].0 {
        (STOPS[0], STOPS[1])
    } else {
        (STOPS[1], STOPS[2])
    };
    let t = (d - low.0) / (high.0 - low.0);
    std::array::from_fn(|k| low.1[k] + t * (high.1[k] - low.1[k]))
}

/// A light, distinct color per patch. Neighboring indices get hues far
/// apart by stepping around the color wheel with the golden ratio.
fn patch_color(patch: u32) -> [f32; 3] {
    patch_srgb(patch).map(srgb_to_linear)
}

/// The color of a patch as the view draws it, in sRGB from 0 to 1.
fn patch_srgb(patch: u32) -> [f32; 3] {
    let hue = (patch as f32 * 0.618_034).fract();
    let (saturation, value) = (0.28, 0.92);
    let k = |n: f32| {
        let k = (n + hue * 6.0) % 6.0;
        value - value * saturation * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    [k(5.0), k(3.0), k(1.0)]
}

/// The color of a patch, to show it beside its number in the panels.
pub fn patch_swatch(patch: u32) -> eframe::egui::Color32 {
    let [r, g, b] = patch_srgb(patch).map(|c| (c * 255.0).round() as u8);
    eframe::egui::Color32::from_rgb(r, g, b)
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear RGBA from a `0xRRGGBB` color and an alpha.
pub fn color(hex: u32, alpha: f32) -> [f32; 4] {
    let channel = |shift: u32| srgb_to_linear(((hex >> shift) & 0xff) as f32 / 255.0);
    [channel(16), channel(8), channel(0), alpha]
}

#[cfg(test)]
mod tests {
    use super::*;
    use penguinmesh_core::ridge::{RidgeOptions, extract_ridges};

    /// The plane across an axis at a value that keeps what lies below
    /// it, or with `flip` what lies above.
    fn across(axis: usize, value: f64, flip: bool) -> Plane {
        let away = if flip { -1.0 } else { 1.0 };
        let mut normal = [0.0; 3];
        normal[axis] = away;
        Plane {
            normal,
            offset: away * value,
        }
    }

    // Parts that are joined share points (ADR 0018): a hidden part is
    // told by its triangles, and a ridge is drawn while a patch beside it
    // is.
    #[test]
    fn a_hidden_part_joined_to_a_shown_one_is_not_drawn() {
        use penguinmesh_core::ridge::RidgeSet;
        // Two triangles of two parts, joined along the edge 1-2.
        let mesh = TriMesh {
            points: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2], [1, 3, 2]],
        };
        let mut ridges = RidgeSet::default();
        assert!(ridges.add(&mesh, &[1, 2]));
        assert!(ridges.add(&mesh, &[2, 3]));
        let graph = ridges.graph_bounded(&mesh, &[(1, 2)]);
        // The points 1 and 2 are points of both parts.
        let (opacity, faces) = (vec![1.0, 1.0, 1.0, 0.0], vec![1.0, 0.0]);
        let scene = Scene::with_quads(&mesh, &Quads::default(), &graph, opacity, faces);
        assert_eq!(scene.surface.len(), 3);
        assert_eq!(scene.face_opacity(&mesh, 0), 1.0);
        assert_eq!(scene.face_opacity(&mesh, 1), 0.0);
        assert!(scene.ridge_is_shown(&graph, 0));
        assert!(!scene.ridge_is_shown(&graph, 1));
        assert_eq!(scene.lines.len(), 1);
    }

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
    fn scene_is_centered_and_complete() {
        let mesh = tetrahedron();
        let graph = extract_ridges(&mesh, &RidgeOptions::default());
        let scene = Scene::new(&mesh, &graph, Vec::new());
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
    fn patch_colors_are_light_and_distinct() {
        let colors: Vec<_> = (0..8).map(patch_color).collect();
        for (i, a) in colors.iter().enumerate() {
            assert!(a.iter().all(|&c| (0.2..=1.0).contains(&c)));
            for b in &colors[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn hex_colors_convert_to_linear() {
        assert_eq!(color(0xffffff, 1.0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(color(0x000000, 0.5), [0.0, 0.0, 0.0, 0.5]);
        assert!((color(0x808080, 1.0)[0] - 0.2159).abs() < 1e-3);
    }

    #[test]
    fn a_volume_mesh_is_cut_open_along_whole_tetrahedra() {
        use penguinmesh_core::volume::delaunay::neighbors_of;
        // Two tetrahedra side by side along x, sharing the face x = 0.
        let mesh = VolumeMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            tets: vec![[0, 1, 2, 3], [0, 2, 1, 4]],
            depth: vec![1, 1],
            pyramids: Vec::new(),
            prisms: Vec::new(),
            hexahedra: Vec::new(),
            layer_tets: Vec::new(),
            layer_pyramids: Vec::new(),
            core: None,
        };
        let surface = tetrahedron();
        let graph = extract_ridges(&surface, &RidgeOptions::default());
        let frame = Scene::new(&surface, &graph, Vec::new());
        let neighbors = neighbors_of(&mesh.tets);
        // With the cut beyond the mesh, the boundary is drawn: 6 faces.
        let whole = frame.of_volume(&mesh, &neighbors, &Default::default(), None, 1.0);
        assert_eq!(whole.surface.len(), 6 * 3);
        // Cut between the two, the one on the lower side is drawn whole:
        // its 4 faces, one of them where the other was taken away.
        let lower = across(0, 0.0, false);
        let lower = Some(&lower);
        let half = frame.of_volume(&mesh, &neighbors, &Default::default(), lower, 1.0);
        assert_eq!(half.surface.len(), 4 * 3);
        let upper = across(0, 0.0, true);
        let other = frame.of_volume(&mesh, &neighbors, &Default::default(), Some(&upper), 1.0);
        assert_eq!(other.surface.len(), 4 * 3);
        // See-through, the same faces are drawn after everything else.
        let glass = frame.of_volume(&mesh, &neighbors, &Default::default(), lower, 0.4);
        assert!(glass.surface.is_empty());
        assert_eq!(glass.transparent.len(), 4 * 3);
        assert_eq!(glass.transparent[0].color[3], 0.4);
        // Every face is seen from outside its tetrahedron: its normal
        // points away from the middle of the tetrahedron it belongs to.
        let middle = frame.to_local([-0.25, 0.25, 0.25]);
        for face in half.surface.chunks(3) {
            let corner = Vec3::from(face[0].position);
            assert!(Vec3::from(face[0].normal).dot(corner - middle) > 0.0);
            let turn = (Vec3::from(face[1].position) - corner)
                .cross(Vec3::from(face[2].position) - corner);
            assert!(turn.dot(Vec3::from(face[0].normal)) > 0.0);
        }
    }

    #[test]
    fn pyramids_are_drawn_with_their_base_as_one_face() {
        use penguinmesh_core::volume::delaunay::neighbors_of;
        // A pyramid under the unit square, and a tetrahedron at its side
        // along the x axis.
        let mesh = VolumeMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.5, 0.5, -0.5],
                [0.5, -1.0, -0.5],
            ],
            tets: vec![[0, 1, 4, 5]],
            depth: vec![1],
            pyramids: vec![[0, 1, 2, 3, 4]],
            prisms: Vec::new(),
            hexahedra: Vec::new(),
            layer_tets: Vec::new(),
            layer_pyramids: Vec::new(),
            core: None,
        };
        let surface = tetrahedron();
        let graph = extract_ridges(&surface, &RidgeOptions::default());
        let frame = Scene::new(&surface, &graph, Vec::new());
        let neighbors = neighbors_of(&mesh.tets);
        // Whole: the base as two triangles and three sides of the pyramid,
        // and three faces of the tetrahedron. The side they share is
        // inside.
        let whole = frame.of_volume(
            &mesh,
            &neighbors,
            &Default::default(),
            Some(&across(1, 5.0, false)),
            1.0,
        );
        assert_eq!(whole.surface.len(), (2 + 3 + 3) * 3);
        // The two triangles of the base have no line between them: one
        // barycentric coordinate is one at all their corners.
        let hidden = whole
            .surface
            .chunks(3)
            .filter(|face| (0..3).any(|k| face.iter().all(|v| v.bary[k] == 1.0)))
            .count();
        assert_eq!(hidden, 2);
        // Every face is seen from outside its cell.
        let middles = [
            frame.to_local([0.5, 0.5, -0.1]),
            frame.to_local([0.5, -0.25, -0.25]),
        ];
        for face in whole.surface.chunks(3) {
            let corner = Vec3::from(face[0].position);
            let normal = Vec3::from(face[0].normal);
            assert!(middles.iter().any(|m| normal.dot(corner - *m) > 0.0));
            let turn = (Vec3::from(face[1].position) - corner)
                .cross(Vec3::from(face[2].position) - corner);
            assert!(turn.dot(normal) > 0.0);
        }
        // Cut between the two (the middle of the tetrahedron is at
        // y = -0.25, that of the pyramid at 0.5): each is drawn whole.
        let pyramid = frame.of_volume(
            &mesh,
            &neighbors,
            &Default::default(),
            Some(&across(1, 0.0, true)),
            1.0,
        );
        assert_eq!(pyramid.surface.len(), (2 + 4) * 3);
        let tetrahedron = frame.of_volume(
            &mesh,
            &neighbors,
            &Default::default(),
            Some(&across(1, 0.0, false)),
            1.0,
        );
        assert_eq!(tetrahedron.surface.len(), 4 * 3);
    }

    #[test]
    fn the_cells_of_layers_are_drawn_with_the_cells_on_them() {
        use penguinmesh_core::volume::delaunay::neighbors_of;
        // A prism under a triangle with a tetrahedron below it, and
        // beside the prism a hexahedron with a pyramid below it.
        let mesh = VolumeMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, -1.0],
                [0.0, 1.0, -1.0],
                [0.3, 0.3, -2.0],
                [0.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [0.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [0.5, -0.5, -2.0],
            ],
            tets: vec![[3, 4, 5, 6]],
            depth: vec![1],
            pyramids: vec![[9, 10, 4, 3, 11]],
            prisms: vec![[0, 1, 2, 3, 4, 5]],
            hexahedra: vec![[7, 8, 1, 0, 9, 10, 4, 3]],
            layer_tets: Vec::new(),
            layer_pyramids: Vec::new(),
            core: None,
        };
        let surface = tetrahedron();
        let graph = extract_ridges(&surface, &RidgeOptions::default());
        let frame = Scene::new(&surface, &graph, Vec::new());
        let neighbors = neighbors_of(&mesh.tets);
        // Whole: of the prism its upper triangle and two sides (two
        // triangles each), the third being shared with the hexahedron;
        // of the hexahedron its upper face and three sides; three faces
        // of the tetrahedron and four sides of the pyramid.
        let whole = frame.of_volume(
            &mesh,
            &neighbors,
            &Default::default(),
            Some(&across(2, 5.0, false)),
            1.0,
        );
        assert_eq!(whole.surface.len(), (1 + 2 * 2 + 2 * 4 + 3 + 4) * 3);
        // Cut below the layers, the tetrahedron and the pyramid are taken
        // away, and the lower faces of the layers show.
        let layers = frame.of_volume(
            &mesh,
            &neighbors,
            &Default::default(),
            Some(&across(2, -1.1, true)),
            1.0,
        );
        assert_eq!(layers.surface.len(), (2 + 2 * 2 + 2 * 5) * 3);
        // And the other way around the faces they stood on.
        let rest = frame.of_volume(
            &mesh,
            &neighbors,
            &Default::default(),
            Some(&across(2, -1.1, false)),
            1.0,
        );
        assert_eq!(rest.surface.len(), (4 + 2 + 4) * 3);
    }

    #[test]
    fn the_color_of_an_angle_runs_from_red_to_green() {
        let [r, g, _] = angle_color(0.0);
        assert!(r > g);
        let [r, g, _] = angle_color(70.0);
        assert!(g > r);
        assert_eq!(angle_color(70.0), angle_color(120.0));
    }
}
