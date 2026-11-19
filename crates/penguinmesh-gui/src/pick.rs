//! Finding what is under the pointer.
//!
//! Everything here is a plain loop over the mesh. That is fast enough for
//! CAD-sized surfaces; large meshes will need a spatial index.

use glam::{DVec3, Vec2};
use penguinmesh_core::TriMesh;
use penguinmesh_core::ridge::{Edge, RidgeGraph};

use crate::camera::Camera;
use crate::scene::Scene;
use crate::stroke::PointOrEdge;

/// How close, in pixels, the pointer must be to a ridge or a point.
pub const REACH: f32 = 9.0;
/// Candidates checked for visibility before giving up.
const MAX_CANDIDATES: usize = 8;

/// The pointer and the view it is in, in the same units.
pub struct Pointer<'a> {
    pub camera: &'a Camera,
    pub scene: &'a Scene,
    pub position: Vec2,
    pub view_size: Vec2,
}

impl Pointer<'_> {
    fn project(&self, point: [f64; 3]) -> Option<Vec2> {
        self.camera
            .project(self.scene.to_local(point), self.view_size)
            .map(|(pixel, _)| pixel)
    }

    /// Whether nothing of the surface lies between the camera and `point`.
    fn sees(&self, mesh: &TriMesh, point: DVec3) -> bool {
        let eye = self.scene.origin + self.camera.eye().as_dvec3();
        let distance = eye.distance(point);
        let direction = (point - eye) / distance;
        // The point lies on the surface, so the ray reaches the surface there
        // at the latest; anything clearly nearer hides it.
        nearest_hit(mesh, self.scene, eye, direction)
            .is_none_or(|hit| hit > distance * (1.0 - 2e-3))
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
    let mut candidates = Vec::new();
    for (id, ridge) in graph.ridges.iter().enumerate() {
        if !pointer.scene.is_shown(ridge.points[0]) {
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
            if distance <= REACH {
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
        && distance <= REACH / 2.0
    {
        return Some(PointOrEdge::Point(point));
    }
    pick_edge(mesh, edges, pointer).or(point.map(|(_, point)| PointOrEdge::Point(point)))
}

/// The visible mesh edge nearest to the pointer, within reach, with its
/// end nearer to the pointer first.
fn pick_edge(
    mesh: &TriMesh,
    edges: impl IntoIterator<Item = Edge>,
    pointer: &Pointer,
) -> Option<PointOrEdge> {
    let mut candidates = Vec::new();
    let mut ends = Vec::new();
    for (a, b) in edges {
        if !pointer.scene.is_shown(a) {
            continue;
        }
        let (pa, pb) = (mesh.points[a as usize], mesh.points[b as usize]);
        let (Some(sa), Some(sb)) = (pointer.project(pa), pointer.project(pb)) else {
            continue;
        };
        let (t, distance) = nearest_on_segment(pointer.position, sa, sb);
        if distance <= REACH {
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
            if distance <= REACH {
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
        .filter(|&id| pointer.scene.is_shown(graph.ridges[id].points[0]))
        .filter(|&id| inside(&graph.ridges[id]))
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
fn nearest_hit(mesh: &TriMesh, scene: &Scene, origin: DVec3, direction: DVec3) -> Option<f64> {
    first_hit(mesh, origin, direction, |v| scene.opacity(v) >= 1.0).map(|(distance, _)| distance)
}

/// The triangle of a shown part under the pointer, the nearest to the eye.
pub fn pick_triangle(mesh: &TriMesh, pointer: &Pointer) -> Option<usize> {
    let eye = pointer.scene.origin + pointer.camera.eye().as_dvec3();
    let direction = pointer
        .camera
        .ray(pointer.position, pointer.view_size)
        .as_dvec3();
    first_hit(mesh, eye, direction, |v| pointer.scene.opacity(v) > 0.0).map(|(_, t)| t)
}

/// The nearest triangle a ray hits (Möller–Trumbore), with the distance
/// along the ray, among the triangles whose first point `counts`.
fn first_hit(
    mesh: &TriMesh,
    origin: DVec3,
    direction: DVec3,
    counts: impl Fn(u32) -> bool,
) -> Option<(f64, usize)> {
    let mut nearest: Option<(f64, usize)> = None;
    for t in 0..mesh.triangles.len() {
        if !counts(mesh.triangles[t][0]) {
            continue;
        }
        let [a, b, c] = mesh.corners(t).map(DVec3::from);
        let (edge1, edge2) = (b - a, c - a);
        let p = direction.cross(edge2);
        let determinant = edge1.dot(p);
        if determinant == 0.0 {
            continue; // the ray is parallel to the triangle, or the triangle has no area
        }
        let s = origin - a;
        let u = s.dot(p) / determinant;
        let q = s.cross(edge1);
        let v = direction.dot(q) / determinant;
        if u < 0.0 || v < 0.0 || u + v > 1.0 {
            continue;
        }
        let distance = edge2.dot(q) / determinant;
        if distance > 0.0 && nearest.is_none_or(|(n, _)| distance < n) {
            nearest = Some((distance, t));
        }
    }
    nearest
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
            let mesh = cube();
            let graph = extract_ridges(&mesh, &RidgeOptions::default());
            let scene = Scene::new(&mesh, &graph, Vec::new());
            let camera = Camera::fit(scene.radius);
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
                camera: &self.camera,
                scene: &self.scene,
                position,
                view_size: SIZE,
            }
        }
    }

    #[test]
    fn ray_hits_the_near_face_of_the_cube() {
        let mesh = cube();
        let graph = extract_ridges(&mesh, &RidgeOptions::default());
        let everything = Scene::new(&mesh, &graph, Vec::new());
        let hit = nearest_hit(&mesh, &everything, DVec3::new(0.3, 0.4, 5.0), -DVec3::Z);
        assert_eq!(hit, Some(4.0));
        assert_eq!(
            nearest_hit(&mesh, &everything, DVec3::new(3.0, 0.4, 5.0), -DVec3::Z),
            None
        );
        // A hidden part hides nothing, nor does a see-through one.
        let hidden = Scene::new(&mesh, &graph, vec![0.0; 8]);
        assert_eq!(
            nearest_hit(&mesh, &hidden, DVec3::new(0.3, 0.4, 5.0), -DVec3::Z),
            None
        );
        let glass = Scene::new(&mesh, &graph, vec![0.3; 8]);
        assert_eq!(
            nearest_hit(&mesh, &glass, DVec3::new(0.3, 0.4, 5.0), -DVec3::Z),
            None
        );
        assert_eq!(glass.transparent.len(), 12 * 3);
        assert!(glass.surface.is_empty());
    }

    #[test]
    fn the_triangle_under_the_pointer_is_picked_on_the_near_face() {
        let f = Fixture::new();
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

    #[test]
    fn visible_point_is_picked_and_hidden_point_is_not() {
        let f = Fixture::new();
        // The default view looks from +x, -y, +z: point 5 = (1, 0, 1) faces
        // the camera and point 2 = (0, 1, 0) is behind the cube.
        let point = |p| nearest_point(&f.mesh, &f.pointer_at(p)).map(|(_, id)| id);
        assert_eq!(point([1.0, 0.0, 1.0]), Some(5));
        assert_eq!(point([0.0, 1.0, 0.0]), None);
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
