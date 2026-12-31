//! Finding what is under the pointer.
//!
//! Everything here is a plain loop over the mesh. That is fast enough for
//! CAD-sized surfaces; large meshes will need a spatial index.

use glam::{DVec3, Vec2};
use penguinmesh_core::TriMesh;
use penguinmesh_core::bvh::Bvh;
use penguinmesh_core::knife::Cut;
use penguinmesh_core::ridge::{Edge, RidgeGraph};
use penguinmesh_core::score::Place;

use crate::camera::{Camera, LineOfSight};
use crate::scene::Scene;
use crate::stroke::PointOrEdge;

/// How close, in pixels, the pointer must be to a ridge or a point.
pub const REACH: f32 = 9.0;
/// The same for a finger on a touch screen.
pub const FINGER_REACH: f32 = 18.0;
/// Candidates checked for visibility before giving up.
const MAX_CANDIDATES: usize = 8;

/// The pointer and the view it is in, in the same units.
pub struct Pointer<'a> {
    pub camera: &'a Camera,
    pub scene: &'a Scene,
    pub position: Vec2,
    pub view_size: Vec2,
    /// Planes that the view is cut at: what lies on the side of one that
    /// goes is not drawn, and is not under the pointer.
    pub cuts: &'a [Cut],
    /// The triangles of the mesh that are not drawn although their part is
    /// shown, as the faces of a patch hidden in the surface mesh: they are
    /// not under the pointer, and hide nothing. Empty if there are none.
    pub hidden: &'a [bool],
    /// How far from the pointer a line or a point is picked: [`REACH`], or
    /// [`FINGER_REACH`] for a finger, which hides what it points at.
    pub reach: f32,
}

impl Pointer<'_> {
    fn project(&self, point: [f64; 3]) -> Option<Vec2> {
        self.camera
            .project(self.scene.to_local(point), self.view_size)
            .map(|(pixel, _)| pixel)
    }

    /// How far a triangle of the mesh is drawn: 0 if it is not, 1 if
    /// nothing shows through it.
    fn opacity(&self, mesh: &TriMesh, triangle: usize) -> f32 {
        if self.hidden.get(triangle) == Some(&true) {
            0.0
        } else {
            self.scene.face_opacity(mesh, triangle)
        }
    }

    /// Whether nothing of the surface lies between the camera and `point`.
    fn sees(&self, mesh: &TriMesh, point: DVec3) -> bool {
        let sight = self.camera.line_of_sight(point);
        let distance = sight.from.distance(point);
        let direction = (point - sight.from) / distance;
        // The point lies on the surface, so the ray reaches the surface there
        // at the latest; anything clearly nearer hides it.
        nearest_hit(mesh, self.scene, self.hidden, sight.from, direction)
            .is_none_or(|hit| hit > distance - sight.slack)
    }

    /// The line of sight under the pointer, in the coordinates of the
    /// model: where it starts, and its direction.
    fn ray(&self) -> (DVec3, DVec3) {
        let (from, direction) = self.camera.ray(self.position, self.view_size);
        (self.scene.origin + from.as_dvec3(), direction.as_dvec3())
    }
}

/// Where on the segment from `a` to `b` the pointer is nearest, as a share
/// of the way from `a`, and how far it is from there in pixels.
fn nearest_on_segment(position: Vec2, a: Vec2, b: Vec2) -> (f32, f32) {
    let along = b - a;
    let t = if along.length_squared() > 0.0 {
        ((position - a).dot(along) / along.length_squared()).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (t, position.distance(a + t * along))
}

/// The visible ridge nearest to the pointer, within reach.
pub fn pick_ridge(mesh: &TriMesh, graph: &RidgeGraph, pointer: &Pointer) -> Option<usize> {
    pick_ridge_among(mesh, graph, pointer, |_| true)
}

/// The visible ridge nearest to the pointer, within reach, of those that
/// `among` keeps.
pub fn pick_ridge_among(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    pointer: &Pointer,
    among: impl Fn(usize) -> bool,
) -> Option<usize> {
    let mut candidates = Vec::new();
    for (id, ridge) in graph.ridges.iter().enumerate() {
        if !among(id) || !pointer.scene.ridge_is_shown(graph, id) {
            continue;
        }
        for segment in ridge.points.windows(2) {
            let (a, b) = (
                mesh.points[segment[0] as usize],
                mesh.points[segment[1] as usize],
            );
            let (Some(pa), Some(pb)) = (pointer.project(a), pointer.project(b)) else {
                continue;
            };
            let (t, distance) = nearest_on_segment(pointer.position, pa, pb);
            if distance <= pointer.reach {
                let nearest = DVec3::from(a).lerp(DVec3::from(b), f64::from(t));
                candidates.push((distance, id, nearest));
            }
        }
    }
    first_visible(mesh, pointer, candidates).map(|(_, id)| id)
}

/// What the draw tool points at: a visible mesh point or mesh edge within
/// reach. A point wins when the pointer is within `REACH / 2` of it, about
/// the size of its dot, so that the ends of edges can still be clicked;
/// farther off, the nearest edge wins, and a point only when no edge is
/// within reach.
pub fn pick_point_or_edge(
    mesh: &TriMesh,
    edges: impl IntoIterator<Item = Edge>,
    pointer: &Pointer,
) -> Option<PointOrEdge> {
    let point = nearest_point(mesh, pointer);
    if let Some((distance, point)) = point
        && distance <= pointer.reach / 2.0
    {
        return Some(PointOrEdge::Point(point));
    }
    pick_edge(mesh, edges, pointer).or(point.map(|(_, point)| PointOrEdge::Point(point)))
}

/// The visible mesh edge nearest to the pointer, within reach, with its
/// end nearer to the pointer first.
pub fn pick_edge(
    mesh: &TriMesh,
    edges: impl IntoIterator<Item = Edge>,
    pointer: &Pointer,
) -> Option<PointOrEdge> {
    let mut candidates = Vec::new();
    let mut ends = Vec::new();
    for (a, b) in edges {
        if !(pointer.scene.is_shown(a) && pointer.scene.is_shown(b)) {
            continue;
        }
        let (pa, pb) = (mesh.points[a as usize], mesh.points[b as usize]);
        let (Some(sa), Some(sb)) = (pointer.project(pa), pointer.project(pb)) else {
            continue;
        };
        let (t, distance) = nearest_on_segment(pointer.position, sa, sb);
        if distance <= pointer.reach {
            let nearest = DVec3::from(pa).lerp(DVec3::from(pb), f64::from(t));
            candidates.push((distance, ends.len(), nearest));
            ends.push(if t <= 0.5 { (a, b) } else { (b, a) });
        }
    }
    first_visible(mesh, pointer, candidates).map(|(_, i)| {
        let (near, far) = ends[i];
        PointOrEdge::Edge { near, far }
    })
}

/// The visible mesh point nearest to the pointer within reach, with its
/// distance in pixels.
fn nearest_point(mesh: &TriMesh, pointer: &Pointer) -> Option<(f32, u32)> {
    let mut candidates = Vec::new();
    for (id, &point) in mesh.points.iter().enumerate() {
        if !pointer.scene.is_shown(id as u32) {
            continue;
        }
        if let Some(pixel) = pointer.project(point) {
            let distance = pointer.position.distance(pixel);
            if distance <= pointer.reach {
                candidates.push((distance, id, DVec3::from(point)));
            }
        }
    }
    first_visible(mesh, pointer, candidates).map(|(distance, id)| (distance, id as u32))
}

/// The ridges that have any part inside a rectangle of the view, given by
/// two opposite corners in pixels. Ridges hidden behind the surface count
/// too: the rectangle selects through the model.
pub fn pick_ridges_in_rect(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    pointer: &Pointer,
    corner: Vec2,
    opposite: Vec2,
) -> Vec<usize> {
    let (min, max) = (corner.min(opposite), corner.max(opposite));
    let inside = |ridge: &penguinmesh_core::ridge::Ridge| {
        ridge.points.windows(2).any(|segment| {
            let ends = (
                pointer.project(mesh.points[segment[0] as usize]),
                pointer.project(mesh.points[segment[1] as usize]),
            );
            matches!(ends, (Some(a), Some(b)) if segment_meets_rect(a, b, min, max))
        })
    };
    (0..graph.ridges.len())
        .filter(|&id| pointer.scene.ridge_is_shown(graph, id))
        .filter(|&id| inside(&graph.ridges[id]))
        .collect()
}

/// The patches seen in a rectangle of the view, given by two opposite
/// corners in pixels. The shown triangles are drawn, the nearest in front,
/// into a grid of cells of at most two pixels over the rectangle, and the
/// patches of the triangles in front in some cell are taken: patches that
/// are hidden behind others are not.
pub fn pick_patches_in_rect(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    pointer: &Pointer,
    corner: Vec2,
    opposite: Vec2,
) -> std::collections::BTreeSet<usize> {
    let (min, max) = (corner.min(opposite), corner.max(opposite));
    let extent = max - min;
    // Cells of two pixels, or larger for a large rectangle.
    let cell = (extent.x.max(extent.y) / 512.0).max(2.0);
    let columns = ((extent.x / cell).ceil() as usize).max(1);
    let rows = ((extent.y / cell).ceil() as usize).max(1);
    let mut depth = vec![f32::INFINITY; columns * rows];
    let mut front = vec![u32::MAX; columns * rows];
    for (t, triangle) in mesh.triangles.iter().enumerate() {
        if pointer.opacity(mesh, t) <= 0.0 {
            continue;
        }
        let projected: Option<Vec<(Vec2, f32)>> = triangle
            .iter()
            .map(|&v| {
                pointer.camera.project(
                    pointer.scene.to_local(mesh.points[v as usize]),
                    pointer.view_size,
                )
            })
            .collect();
        let Some(projected) = projected else {
            continue; // behind the camera, at least in part
        };
        let [(a, wa), (b, wb), (c, wc)] = [projected[0], projected[1], projected[2]];
        let area = (b - a).perp_dot(c - a);
        if area == 0.0 {
            continue;
        }
        let low = a.min(b).min(c).max(min);
        let high = a.max(b).max(c).min(max);
        if low.x > high.x || low.y > high.y {
            continue;
        }
        let first = ((low - min) / cell).floor();
        let last = ((high - min) / cell).floor();
        for row in first.y as usize..=(last.y as usize).min(rows - 1) {
            for column in first.x as usize..=(last.x as usize).min(columns - 1) {
                let center = min + Vec2::new(column as f32 + 0.5, row as f32 + 0.5) * cell;
                // Barycentric coordinates in the view; the triangle covers
                // the center when they all have the sign of the area.
                let (u, v, w) = (
                    (c - b).perp_dot(center - b) / area,
                    (a - c).perp_dot(center - c) / area,
                    (b - a).perp_dot(center - a) / area,
                );
                if u < 0.0 || v < 0.0 || w < 0.0 {
                    continue;
                }
                let distance = (pointer.camera).depth_between([wa, wb, wc], [u, v, w]);
                let at = row * columns + column;
                if distance < depth[at] {
                    depth[at] = distance;
                    front[at] = t as u32;
                }
            }
        }
    }
    front
        .into_iter()
        .filter(|&t| t != u32::MAX)
        .filter_map(|t| graph.triangle_patch.get(t as usize))
        .map(|&p| p as usize)
        .collect()
}

/// Whether the segment from `a` to `b` has a point in the rectangle
/// (Liang–Barsky clipping).
fn segment_meets_rect(a: Vec2, b: Vec2, min: Vec2, max: Vec2) -> bool {
    let d = b - a;
    let (mut enter, mut leave) = (0.0f32, 1.0f32);
    // Each side: the segment is inside where p * t <= q.
    for (p, q) in [
        (-d.x, a.x - min.x),
        (d.x, max.x - a.x),
        (-d.y, a.y - min.y),
        (d.y, max.y - a.y),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return false; // parallel to this side and outside it
            }
        } else if p < 0.0 {
            enter = enter.max(q / p);
        } else {
            leave = leave.min(q / p);
        }
    }
    enter <= leave
}

/// The candidate nearest to the pointer that is not hidden behind the
/// surface, as its distance and number.
fn first_visible(
    mesh: &TriMesh,
    pointer: &Pointer,
    mut candidates: Vec<(f32, usize, DVec3)>,
) -> Option<(f32, usize)> {
    candidates.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    candidates
        .into_iter()
        .take(MAX_CANDIDATES)
        .find(|&(_, _, point)| pointer.sees(mesh, point))
        .map(|(distance, id, _)| (distance, id))
}

/// Distance along a ray to the nearest triangle of an opaque part that it
/// hits: hidden and see-through parts hide nothing.
fn nearest_hit(
    mesh: &TriMesh,
    scene: &Scene,
    hidden: &[bool],
    origin: DVec3,
    direction: DVec3,
) -> Option<f64> {
    first_hit(mesh, origin, direction, &[], |t| {
        hidden.get(t) != Some(&true) && scene.face_opacity(mesh, t) >= 1.0
    })
    .map(|(distance, _)| distance)
}

/// The triangle of a shown part under the pointer, the nearest to the eye.
pub fn pick_triangle(mesh: &TriMesh, pointer: &Pointer) -> Option<usize> {
    let (eye, direction) = pointer.ray();
    first_hit(mesh, eye, direction, pointer.cuts, |t| {
        pointer.opacity(mesh, t) > 0.0
    })
    .map(|(_, t)| t)
}

/// The place of the surface of a shown part under the pointer, for a line
/// that is cut into it: the triangle there, the place and its position.
/// With `snap`, the place is a corner of the triangle if the pointer is
/// within reach of one, and an edge of it if it is within half the reach
/// of one; else it is the position in the triangle.
pub fn pick_place(
    mesh: &TriMesh,
    pointer: &Pointer,
    snap: bool,
) -> Option<(usize, Place, [f64; 3])> {
    let (eye, direction) = pointer.ray();
    let (distance, t) = first_hit(mesh, eye, direction, pointer.cuts, |t| {
        pointer.opacity(mesh, t) > 0.0
    })?;
    let at = eye + distance * direction;
    if !snap {
        return Some((t, Place::Face(t as u32, at.to_array()), at.to_array()));
    }
    let ids = mesh.triangles[t];
    let corners = ids.map(|v| mesh.points[v as usize]);
    let pixels = corners.map(|corner| pointer.project(corner));
    let away = |pixel: Option<Vec2>| pixel.map_or(f32::INFINITY, |p| p.distance(pointer.position));
    let nearest = (0..3)
        .min_by(|&a, &b| away(pixels[a]).total_cmp(&away(pixels[b])))
        .expect("three corners");
    if away(pixels[nearest]) <= pointer.reach {
        return Some((t, Place::Point(ids[nearest]), corners[nearest]));
    }
    let mut on_edge: Option<(f32, usize)> = None;
    for k in 0..3 {
        if let (Some(a), Some(b)) = (pixels[k], pixels[(k + 1) % 3]) {
            let (_, off) = nearest_on_segment(pointer.position, a, b);
            if off <= pointer.reach / 2.0 && on_edge.is_none_or(|(least, _)| off < least) {
                on_edge = Some((off, k));
            }
        }
    }
    if let Some((_, k)) = on_edge {
        // Where the edge passes the line of sight most closely.
        let (a, b) = (DVec3::from(corners[k]), DVec3::from(corners[(k + 1) % 3]));
        let (along, to) = (b - a, a - eye);
        let (bd, cd) = (direction.dot(along), along.dot(along));
        let (dd, ed) = (direction.dot(to), along.dot(to));
        let part = (bd * dd - ed) / (cd - bd * bd);
        if part > 0.0 && part < 1.0 {
            let at = a + part * along;
            let place = Place::Edge(ids[k], ids[(k + 1) % 3], part);
            return Some((t, place, at.to_array()));
        }
    }
    Some((t, Place::Face(t as u32, at.to_array()), at.to_array()))
}

/// How far from the eye the surface of a shown part lies under the
/// pointer, if one does.
pub fn pick_distance(mesh: &TriMesh, pointer: &Pointer) -> Option<f64> {
    let (eye, direction) = pointer.ray();
    first_hit(mesh, eye, direction, pointer.cuts, |t| {
        pointer.opacity(mesh, t) > 0.0
    })
    .map(|(distance, _)| distance)
}

/// The nearest triangle a ray hits (Möller–Trumbore), with the distance
/// along the ray, among the triangles that `counts`. Where the ray hits a
/// triangle on the side of a plane of `cuts` that goes, it passes.
fn first_hit(
    mesh: &TriMesh,
    origin: DVec3,
    direction: DVec3,
    cuts: &[Cut],
    counts: impl Fn(usize) -> bool,
) -> Option<(f64, usize)> {
    let mut nearest: Option<(f64, usize)> = None;
    for t in 0..mesh.triangles.len() {
        if !counts(t) {
            continue;
        }
        let Some(distance) = ray_meets(origin, direction, mesh.corners(t)) else {
            continue;
        };
        if nearest.is_none_or(|(n, _)| distance < n) {
            let at = (origin + distance * direction).to_array();
            if cuts.iter().any(|cut| cut.cuts_away(at)) {
                continue;
            }
            nearest = Some((distance, t));
        }
    }
    nearest
}

/// How far along a ray, in units of `direction`, it meets a triangle in
/// front of its origin (Moeller and Trumbore). None if it passes by, is
/// parallel to it, or meets it behind.
fn ray_meets(origin: DVec3, direction: DVec3, corners: [[f64; 3]; 3]) -> Option<f64> {
    let [a, b, c] = corners.map(DVec3::from);
    let (edge1, edge2) = (b - a, c - a);
    let p = direction.cross(edge2);
    let determinant = edge1.dot(p);
    if determinant == 0.0 {
        return None; // the ray is parallel to the triangle, or the triangle has no area
    }
    let s = origin - a;
    let u = s.dot(p) / determinant;
    let q = s.cross(edge1);
    let v = direction.dot(q) / determinant;
    if u < 0.0 || v < 0.0 || u + v > 1.0 {
        return None;
    }
    let distance = edge2.dot(q) / determinant;
    (distance > 0.0).then_some(distance)
}

/// The triangles of the surface that hide what lies behind them, those of
/// opaque parts that are drawn, in a tree of boxes: whether a point is
/// seen is then told without going through every triangle, quickly
/// enough for many points in every frame.
pub struct Occluders {
    tree: Bvh,
}

impl Occluders {
    /// `hidden` as in [`Pointer::hidden`].
    pub fn new(mesh: &TriMesh, scene: &Scene, hidden: &[bool]) -> Self {
        let triangles = (0..mesh.triangles.len())
            .filter(|&t| hidden.get(t) != Some(&true) && scene.face_opacity(mesh, t) >= 1.0)
            .map(|t| mesh.corners(t))
            .collect();
        Occluders {
            tree: Bvh::new(triangles),
        }
    }

    /// Whether `point`, on the surface, is seen by this line of sight:
    /// nothing of the surface that is drawn lies clearly nearer on the way,
    /// as a click finds it.
    pub fn sees(&self, sight: LineOfSight, point: DVec3) -> bool {
        let eye = sight.from;
        let distance = eye.distance(point);
        if distance == 0.0 {
            return true;
        }
        let direction = (point - eye) / distance;
        // Anything clearly nearer than the point hides it.
        let reach = distance - sight.slack;
        let crosses = |min: [f64; 3], max: [f64; 3]| {
            // The part of the ray in the box, by its three slabs.
            let (mut near, mut far) = (0.0f64, reach);
            for k in 0..3 {
                let (o, d) = (eye[k], direction[k]);
                if d == 0.0 {
                    if o < min[k] || o > max[k] {
                        return false;
                    }
                    continue;
                }
                let (a, b) = ((min[k] - o) / d, (max[k] - o) / d);
                near = near.max(a.min(b));
                far = far.min(a.max(b));
            }
            near <= far
        };
        !self.tree.any(crosses, |_, corners| {
            ray_meets(eye, direction, *corners).is_some_and(|hit| hit < reach)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use penguinmesh_core::ridge::{RidgeOptions, extract_ridges};

    /// Unit cube with outward-oriented triangles; point index is `x + 2y + 4z`.
    fn cube() -> TriMesh {
        let points = (0..8u32)
            .map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64])
            .collect();
        let triangles = vec![
            [0, 2, 3],
            [0, 3, 1],
            [4, 5, 7],
            [4, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [2, 7, 3],
            [2, 6, 7],
            [0, 4, 6],
            [0, 6, 2],
            [1, 3, 7],
            [1, 7, 5],
        ];
        TriMesh { points, triangles }
    }

    const SIZE: Vec2 = Vec2::new(800.0, 600.0);

    struct Fixture {
        mesh: TriMesh,
        graph: RidgeGraph,
        scene: Scene,
        camera: Camera,
    }

    impl Fixture {
        fn new() -> Self {
            Self::seen(false)
        }

        fn seen(orthographic: bool) -> Self {
            let mesh = cube();
            let graph = extract_ridges(&mesh, &RidgeOptions::default());
            let scene = Scene::new(&mesh, &graph, Vec::new());
            let mut camera = Camera::fit(scene.radius);
            camera.orthographic = orthographic;
            Fixture {
                mesh,
                graph,
                scene,
                camera,
            }
        }

        fn pointer_at(&self, point: [f64; 3]) -> Pointer<'_> {
            let (position, _) = self
                .camera
                .project(self.scene.to_local(point), SIZE)
                .unwrap();
            Pointer {
                reach: REACH,
                camera: &self.camera,
                scene: &self.scene,
                position,
                view_size: SIZE,
                cuts: &[],
                hidden: &[],
            }
        }
    }

    #[test]
    fn ray_hits_the_near_face_of_the_cube() {
        let mesh = cube();
        let graph = extract_ridges(&mesh, &RidgeOptions::default());
        let everything = Scene::new(&mesh, &graph, Vec::new());
        let hit = nearest_hit(
            &mesh,
            &everything,
            &[],
            DVec3::new(0.3, 0.4, 5.0),
            -DVec3::Z,
        );
        assert_eq!(hit, Some(4.0));
        assert_eq!(
            nearest_hit(
                &mesh,
                &everything,
                &[],
                DVec3::new(3.0, 0.4, 5.0),
                -DVec3::Z
            ),
            None
        );
        // A hidden part hides nothing, nor does a see-through one.
        let hidden = Scene::new(&mesh, &graph, vec![0.0; 8]);
        assert_eq!(
            nearest_hit(&mesh, &hidden, &[], DVec3::new(0.3, 0.4, 5.0), -DVec3::Z),
            None
        );
        let glass = Scene::new(&mesh, &graph, vec![0.3; 8]);
        assert_eq!(
            nearest_hit(&mesh, &glass, &[], DVec3::new(0.3, 0.4, 5.0), -DVec3::Z),
            None
        );
        assert_eq!(glass.transparent.len(), 12 * 3);
        assert!(glass.surface.is_empty());
    }

    // Whether a point on the surface is seen is told by the tree of the
    // triangles that hide as by going through all of them, from eyes all
    // around the cube; the hidden and see-through parts hide nothing.
    #[test]
    fn the_tree_tells_what_is_seen_as_every_triangle_does() {
        let f = Fixture::new();
        let tree = Occluders::new(&f.mesh, &f.scene, &[]);
        let points: Vec<DVec3> = (0..f.mesh.triangles.len())
            .map(|t| {
                let [a, b, c] = f.mesh.corners(t).map(DVec3::from);
                (a + b + c) / 3.0
            })
            .collect();
        let mut seen = 0;
        for i in 0..40 {
            let w = |m: f64| (f64::from(i) * m).sin();
            let eye = DVec3::new(0.5, 0.5, 0.5) + 4.0 * DVec3::new(w(0.37), w(1.13), w(2.71));
            for &point in &points {
                let distance = eye.distance(point);
                let all = nearest_hit(&f.mesh, &f.scene, &[], eye, (point - eye) / distance)
                    .is_none_or(|hit| hit > distance * (1.0 - 2e-3));
                let sight = LineOfSight {
                    from: eye,
                    slack: 2e-3 * distance,
                };
                assert_eq!(tree.sees(sight, point), all, "{eye} {point}");
                seen += usize::from(all);
            }
        }
        // Some faces are seen and some are not.
        assert!(seen > 0 && seen < 40 * points.len());
        let from_above = LineOfSight {
            from: DVec3::new(0.5, 0.5, 9.0),
            slack: 0.02,
        };
        let glass = Scene::new(&f.mesh, &f.graph, vec![0.3; 8]);
        let tree = Occluders::new(&f.mesh, &glass, &[]);
        assert!(tree.sees(from_above, DVec3::new(0.5, 0.5, 0.0)));
        let tree = Occluders::new(&f.mesh, &f.scene, &[true; 12]);
        assert!(tree.sees(from_above, DVec3::new(0.5, 0.5, 0.0)));
    }

    // The same is seen along the lines of sight of the camera, in
    // perspective and orthographically, also where the eye of an
    // orthographic view would be inside the cube.
    #[test]
    fn the_tree_tells_what_the_camera_sees() {
        for (orthographic, distance) in [(false, 4.0), (true, 4.0), (true, 0.2)] {
            let mut f = Fixture::seen(orthographic);
            f.camera.distance = distance;
            let tree = Occluders::new(&f.mesh, &f.scene, &[]);
            let mut seen = Vec::new();
            for t in 0..f.mesh.triangles.len() {
                let [a, b, c] = f.mesh.corners(t).map(DVec3::from);
                let point = (a + b + c) / 3.0;
                let told = tree.sees(f.camera.line_of_sight(point), point);
                assert_eq!(told, f.pointer_at(point.to_array()).sees(&f.mesh, point));
                if told {
                    seen.push(f.graph.triangle_patch[t]);
                }
            }
            // Two triangles of each of the three faces that face it.
            seen.dedup();
            assert_eq!(seen.len(), 3, "{orthographic} {distance}");
        }
    }

    // The faces of a patch that is hidden in the surface mesh are not
    // under the pointer: a click there goes to what is seen through them,
    // and a rectangle does not take the patch.
    #[test]
    fn a_patch_that_is_not_drawn_is_not_picked() {
        for orthographic in [false, true] {
            let f = Fixture::seen(orthographic);
            // The face x = 1 is seen from the default view.
            let middle = [1.0, 0.5, 0.5];
            let seen = pick_triangle(&f.mesh, &f.pointer_at(middle)).expect("a triangle");
            let patch = f.graph.triangle_patch[seen];
            assert!(f.mesh.corners(seen).iter().all(|c| c[0] == 1.0));
            let hidden: Vec<bool> = f.graph.triangle_patch.iter().map(|&p| p == patch).collect();
            let pointer = Pointer {
                reach: REACH,
                hidden: &hidden,
                ..f.pointer_at(middle)
            };
            let behind = pick_triangle(&f.mesh, &pointer).expect("the face behind");
            assert_ne!(f.graph.triangle_patch[behind], patch);
            assert!(
                pick_distance(&f.mesh, &pointer) > pick_distance(&f.mesh, &f.pointer_at(middle))
            );
            let all = pick_patches_in_rect(&f.mesh, &f.graph, &pointer, Vec2::ZERO, SIZE);
            assert!(!all.contains(&(patch as usize)), "{all:?}");
            // The face behind it is seen now.
            assert!(all.contains(&(f.graph.triangle_patch[behind] as usize)));
        }
    }

    #[test]
    fn a_rectangle_picks_the_patches_seen_in_it() {
        for orthographic in [false, true] {
            let f = Fixture::seen(orthographic);
            // The faces of the cube are its six patches. The default view looks
            // from +x, -y, +z: three faces are seen, three are behind them.
            let patch_at = |middle: [f64; 3]| {
                let t = pick_triangle(&f.mesh, &f.pointer_at(middle)).unwrap();
                f.graph.triangle_patch[t] as usize
            };
            let seen: std::collections::BTreeSet<usize> = [
                patch_at([1.0, 0.5, 0.5]),
                patch_at([0.5, 0.0, 0.5]),
                patch_at([0.5, 0.5, 1.0]),
            ]
            .into_iter()
            .collect();
            assert_eq!(seen.len(), 3);
            let whole = pick_patches_in_rect(
                &f.mesh,
                &f.graph,
                &f.pointer_at([0.5, 0.5, 0.5]),
                Vec2::ZERO,
                SIZE,
            );
            assert_eq!(whole, seen);
            // A small rectangle about the middle of the top face: that one
            // only.
            let top = f.pointer_at([0.5, 0.5, 1.0]).position;
            let small = pick_patches_in_rect(
                &f.mesh,
                &f.graph,
                &f.pointer_at([0.5, 0.5, 1.0]),
                top - Vec2::splat(3.0),
                top + Vec2::splat(3.0),
            );
            assert_eq!(
                small.into_iter().collect::<Vec<_>>(),
                [patch_at([0.5, 0.5, 1.0])]
            );
            // Off the cube, nothing.
            assert!(
                pick_patches_in_rect(
                    &f.mesh,
                    &f.graph,
                    &f.pointer_at([0.5, 0.5, 0.5]),
                    Vec2::ZERO,
                    Vec2::splat(4.0),
                )
                .is_empty()
            );
        }
    }

    #[test]
    fn the_triangle_under_the_pointer_is_picked_on_the_near_face() {
        for orthographic in [false, true] {
            let f = Fixture::seen(orthographic);
            // The default view looks from +x, -y, +z, so the faces x = 1, y = 0
            // and z = 1 face the camera. Each face is picked at its middle.
            for (middle, axis, value) in [
                ([1.0, 0.5, 0.5], 0, 1.0),
                ([0.5, 0.0, 0.5], 1, 0.0),
                ([0.5, 0.5, 1.0], 2, 1.0),
            ] {
                let t = pick_triangle(&f.mesh, &f.pointer_at(middle)).expect("a triangle");
                let corners = f.mesh.corners(t);
                assert!(
                    corners.iter().all(|c| c[axis] == value),
                    "{middle:?}: {corners:?}"
                );
            }
            // Off the cube, nothing.
            let mut away = f.pointer_at([1.0, 0.0, 1.0]);
            away.position = Vec2::new(1.0, 1.0);
            assert_eq!(pick_triangle(&f.mesh, &away), None);
        }
    }

    // Where the view is cut at a plane, what lies on the side that goes is
    // not under the pointer: the face behind it is.
    #[test]
    fn what_the_view_cuts_away_is_not_picked() {
        for orthographic in [false, true] {
            let f = Fixture::seen(orthographic);
            // The face x = 1 at its middle, with a thin slice at that face cut
            // away: the ray goes on to the face through which it leaves the
            // cube.
            let cuts = [Cut {
                axis: 0,
                at: 0.999,
                keep_above: false,
                within: 0.0,
            }];
            let pointer = Pointer {
                reach: REACH,
                cuts: &cuts,
                ..f.pointer_at([1.0, 0.5, 0.5])
            };
            let t = pick_triangle(&f.mesh, &pointer).expect("a triangle");
            let corners = f.mesh.corners(t);
            assert!(corners.iter().any(|c| c[0] < 1.0), "{corners:?}");
            let whole = pick_distance(&f.mesh, &f.pointer_at([1.0, 0.5, 0.5])).unwrap();
            assert!(pick_distance(&f.mesh, &pointer).unwrap() > whole);
        }
    }

    #[test]
    fn visible_point_is_picked_and_hidden_point_is_not() {
        for orthographic in [false, true] {
            let f = Fixture::seen(orthographic);
            // The default view looks from +x, -y, +z: point 5 = (1, 0, 1) faces
            // the camera and point 2 = (0, 1, 0) is behind the cube.
            let point = |p| nearest_point(&f.mesh, &f.pointer_at(p)).map(|(_, id)| id);
            assert_eq!(point([1.0, 0.0, 1.0]), Some(5));
            assert_eq!(point([0.0, 1.0, 0.0]), None);
        }
    }

    #[test]
    fn ridge_is_picked_at_its_middle() {
        let f = Fixture::new();
        // Middle of the edge from point 1 = (1, 0, 0) to point 5 = (1, 0, 1).
        let picked = pick_ridge(&f.mesh, &f.graph, &f.pointer_at([1.0, 0.0, 0.5])).unwrap();
        assert_eq!(f.graph.ridges[picked].points, [1, 5]);
    }

    #[test]
    fn segments_and_rectangles() {
        let (min, max) = (Vec2::new(0.0, 0.0), Vec2::new(10.0, 10.0));
        let meets = |a: (f32, f32), b: (f32, f32)| segment_meets_rect(a.into(), b.into(), min, max);
        assert!(meets((2.0, 2.0), (3.0, 8.0))); // inside
        assert!(meets((-5.0, 5.0), (15.0, 5.0))); // crosses, both ends outside
        assert!(meets((-5.0, 5.0), (5.0, 5.0))); // one end inside
        assert!(!meets((-5.0, -1.0), (15.0, -1.0))); // passes below
        assert!(!meets((11.0, 0.0), (20.0, 9.0))); // beside
        assert!(!meets((-1.0, 9.5), (1.0, 12.0))); // passes outside a corner
        assert!(meets((5.0, 5.0), (5.0, 5.0))); // a point inside
    }

    #[test]
    fn rectangle_picks_the_ridges_it_covers() {
        let f = Fixture::new();
        // A small rectangle around the middle of the edge from point 1 to point 5.
        let pointer = f.pointer_at([1.0, 0.0, 0.5]);
        let around = Vec2::splat(4.0);
        let picked = pick_ridges_in_rect(
            &f.mesh,
            &f.graph,
            &pointer,
            pointer.position - around,
            pointer.position + around,
        );
        assert_eq!(picked.len(), 1);
        assert_eq!(f.graph.ridges[picked[0]].points, [1, 5]);
        // The whole view covers every ridge, hidden ones included.
        let all = pick_ridges_in_rect(&f.mesh, &f.graph, &pointer, Vec2::ZERO, SIZE);
        assert_eq!(all.len(), 12);
    }

    fn edges(mesh: &TriMesh) -> Vec<Edge> {
        penguinmesh_core::ridge::EdgeNet::new(mesh)
            .edges()
            .collect()
    }

    #[test]
    fn draw_tool_points_at_points_first_then_at_edges() {
        let f = Fixture::new();
        let edges = edges(&f.mesh);
        let target =
            |point| pick_point_or_edge(&f.mesh, edges.iter().copied(), &f.pointer_at(point));
        assert_eq!(target([1.0, 0.0, 1.0]), Some(PointOrEdge::Point(5)));
        // A quarter of the way along the edge from point 1 to point 5.
        assert_eq!(
            target([1.0, 0.0, 0.25]),
            Some(PointOrEdge::Edge { near: 1, far: 5 })
        );
        assert_eq!(
            target([1.0, 0.0, 0.75]),
            Some(PointOrEdge::Edge { near: 5, far: 1 })
        );
        // The middle of a face is on the diagonal from point 1 to point 7.
        let Some(PointOrEdge::Edge { near, far }) = target([1.0, 0.5, 0.5]) else {
            panic!("no edge");
        };
        assert_eq!((near.min(far), near.max(far)), (1, 7));
    }

    #[test]
    fn edges_behind_the_surface_or_of_hidden_parts_are_not_pointed_at() {
        let f = Fixture::new();
        let edges = edges(&f.mesh);
        // The edge from point 2 = (0, 1, 0) to point 6 = (0, 1, 1) is at
        // the back of the cube.
        let behind = pick_point_or_edge(
            &f.mesh,
            edges.iter().copied(),
            &f.pointer_at([0.0, 1.0, 0.25]),
        );
        assert!(
            !matches!(behind, Some(PointOrEdge::Edge { near, far }) if near.min(far) == 2 && near.max(far) == 6),
            "{behind:?}"
        );
        let hidden = Scene::new(&f.mesh, &f.graph, vec![0.0; 8]);
        let mut pointer = f.pointer_at([1.0, 0.0, 0.25]);
        pointer.scene = &hidden;
        assert_eq!(
            pick_point_or_edge(&f.mesh, edges.iter().copied(), &pointer),
            None
        );
    }

    #[test]
    fn nothing_is_picked_on_a_flat_face_away_from_ridges() {
        let f = Fixture::new();
        let pointer = f.pointer_at([1.0, 0.5, 0.5]);
        assert_eq!(pick_ridge(&f.mesh, &f.graph, &pointer), None);
        assert_eq!(nearest_point(&f.mesh, &pointer), None);
    }
}
