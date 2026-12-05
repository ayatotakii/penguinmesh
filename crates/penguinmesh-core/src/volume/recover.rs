//! Boundary recovery: making every edge and triangle of the surface an
//! edge and a face of the tetrahedra (theory guide, volume meshing 3 and
//! 6.2 step 3).
//!
//! The stages of section 3.6 in their order: recovery by swaps alone, with
//! points added inside, and with points put on the surface, which are
//! moved inside again.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::delaunay::NONE;
use super::predicates::orient;
use super::refine::quality;
use super::work::{QuickSet, WorkMesh, face_key};
use crate::Error;
use crate::math::Vec3;

/// Edges and triangles of the surface that are not in the tetrahedra.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Missing {
    pub edges: Vec<[u32; 2]>,
    pub triangles: Vec<[u32; 3]>,
}

impl Missing {
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty() && self.triangles.is_empty()
    }
}

/// The largest number of tetrahedra around an edge that is removed
/// (`N_r` of section 6.4).
const MAX_RING: usize = 7;

/// Recover the edges and then the triangles of the surface by swaps
/// (section 6.2 step 3, stage 1). Every swap brings an edge or a triangle
/// into the mesh or lowers the number of faces and edges that cross it, so
/// the work ends. No swap removes an edge or a triangle of the surface.
pub fn recover_by_swaps(
    mesh: &mut WorkMesh,
    triangles: &[[u32; 3]],
    watch: &mut dyn FnMut() -> bool,
) -> Result<Missing, Error> {
    let surface = Surface::new(triangles);
    // An edge that cannot be recovered now may be recovered once others
    // are, so the ones left are tried again as long as that helps.
    let mut edges = surface.edge_list.clone();
    loop {
        let before = edges.len();
        let mut left = Vec::new();
        for [a, b] in edges {
            if !watch() {
                return Err(Error::Cancelled);
            }
            if !recover_edge(mesh, &surface, a, b)? {
                left.push([a, b]);
            }
        }
        edges = left;
        if edges.is_empty() || edges.len() == before {
            break;
        }
    }
    let mut left_triangles = triangles.to_vec();
    loop {
        let before = left_triangles.len();
        let mut left = Vec::new();
        for triangle in left_triangles {
            if !watch() {
                return Err(Error::Cancelled);
            }
            let has_edges = (0..3).all(|k| {
                mesh.tet_with_edge(triangle[k], triangle[(k + 1) % 3])
                    .is_some()
            });
            if !has_edges || !recover_triangle(mesh, &surface, triangle)? {
                left.push(triangle);
            }
        }
        left_triangles = left;
        if left_triangles.is_empty() || left_triangles.len() == before {
            break;
        }
    }
    let missing = Missing {
        edges,
        triangles: left_triangles,
    };
    Ok(missing)
}

/// How many points may be added inside for one edge or triangle of the
/// surface that swaps do not recover (`N_s` of section 6.4).
const MAX_ADDED: usize = 20;

/// Recover the edges and triangles of the surface (section 6.2 step 3):
/// by swaps, and where swaps do not get further, by adding points inside
/// and swapping again. No point is put on the surface. Returns what is
/// still missing and the number of points added.
pub fn recover(
    mesh: &mut WorkMesh,
    triangles: &[[u32; 3]],
    watch: &mut dyn FnMut() -> bool,
) -> Result<(Missing, usize), Error> {
    let surface = Surface::new(triangles);
    let mut missing = recover_by_swaps(mesh, triangles, watch)?;
    let mut added = 0;
    // An edge or triangle recovered with added points may free others, so
    // the ones left are tried again as long as that helps.
    loop {
        let before = missing.edges.len() + missing.triangles.len();
        if before == 0 {
            break;
        }
        // No point is put in the plane of a triangle that is not in the
        // mesh yet: on the triangle it would keep it out for good.
        let pending = missing.triangles.clone();
        let mut edges = Vec::new();
        for [a, b] in std::mem::take(&mut missing.edges) {
            if !watch() {
                return Err(Error::Cancelled);
            }
            if !edge_with_points_inside(mesh, &surface, a, b, &pending, &mut added)? {
                edges.push([a, b]);
            }
        }
        missing.edges = edges;
        let mut left = Vec::new();
        for triangle in std::mem::take(&mut missing.triangles) {
            if !watch() {
                return Err(Error::Cancelled);
            }
            let has_edges = (0..3).all(|k| {
                mesh.tet_with_edge(triangle[k], triangle[(k + 1) % 3])
                    .is_some()
            });
            if !has_edges {
                left.push(triangle);
                continue;
            }
            if !triangle_with_points_inside(mesh, &surface, triangle, &pending, &mut added)? {
                left.push(triangle);
            }
        }
        missing.triangles = left;
        if missing.edges.len() + missing.triangles.len() == before {
            break;
        }
    }
    Ok((missing, added))
}

/// Bring the edge `a`–`b` of the surface into the mesh by swaps and, where
/// they do not get further, by points added inside (section 6.2 step 3,
/// stages 1 and 2). `added` counts the points.
fn edge_with_points_inside(
    mesh: &mut WorkMesh,
    surface: &Surface,
    a: u32,
    b: u32,
    pending: &[[u32; 3]],
    added: &mut usize,
) -> Result<bool, Error> {
    let mut done = recover_edge(mesh, surface, a, b)?;
    for _ in 0..MAX_ADDED {
        if done {
            break;
        }
        let crossed = crossed_by_segment(mesh, a, b)?;
        // An edge that crosses the segment is replaced by a point off the
        // plane of the two; otherwise a crossed tetrahedron is divided.
        let mut put = false;
        for &(u, v) in &crossed.edges {
            if !surface.has_edge(u, v) && replace_edge_by_point(mesh, u, v, (a, b), pending)? {
                put = true;
                break;
            }
        }
        if !put {
            let tets: Vec<u32> = crossed
                .faces
                .iter()
                .filter_map(|&face| mesh.tet_with_face(face))
                .collect();
            put = add_point_inside(mesh, &tets, pending)?;
        }
        if !put {
            break;
        }
        *added += 1;
        done = recover_edge(mesh, surface, a, b)?;
    }
    Ok(done)
}

/// The same for a triangle of the surface whose edges are in the mesh.
fn triangle_with_points_inside(
    mesh: &mut WorkMesh,
    surface: &Surface,
    triangle: [u32; 3],
    pending: &[[u32; 3]],
    added: &mut usize,
) -> Result<bool, Error> {
    let mut done = recover_triangle(mesh, surface, triangle)?;
    for _ in 0..MAX_ADDED {
        if done {
            break;
        }
        // An edge through the triangle is divided on one side of it.
        let mut put = false;
        for (u, v) in edges_through_triangle(mesh, triangle) {
            if !surface.has_edge(u, v) && divide_edge_beside(mesh, u, v, triangle, pending)? {
                put = true;
                break;
            }
        }
        if !put {
            break;
        }
        *added += 1;
        done = recover_triangle(mesh, surface, triangle)?;
    }
    Ok(done)
}

/// Replace the tetrahedra around the edge `u`–`v` by tetrahedra around a
/// new point `at`: two for each of the old ones, without the edge. `false`,
/// and nothing changed, if one of them would not be valid.
fn star_edge_from(mesh: &mut WorkMesh, u: u32, v: u32, at: Vec3) -> Result<bool, Error> {
    let Some((_, ring)) = mesh.ring(u, v) else {
        return Ok(false);
    };
    let before: Vec<[u32; 4]> = ring.iter().map(|&t| mesh.tets[t as usize]).collect();
    // Each tetrahedron is cut in two: one with the new point in place of
    // either end of the edge. Both must stay positive as they are written.
    for tet in &before {
        for end in [u, v] {
            let [a, b, c, d] = tet.map(|w| if w == end { at } else { mesh.point(w) });
            if orient(a, b, c, d) != Ordering::Greater {
                return Ok(false);
            }
        }
    }
    let number = mesh.add_point(at);
    let mut new = Vec::with_capacity(2 * before.len());
    for tet in &before {
        new.push(tet.map(|w| if w == u { number } else { w }));
        new.push(tet.map(|w| if w == v { number } else { w }));
    }
    mesh.replace(&ring, &new)?;
    Ok(true)
}

/// Put a point near the middle of the edge `u`–`v`, which crosses the
/// segment between the points of `segment` in one plane, a little off that
/// plane, and connect it to everything around the edge. The edge is gone
/// then, and the new point does not lie on the segment (section 3.4).
fn replace_edge_by_point(
    mesh: &mut WorkMesh,
    u: u32,
    v: u32,
    segment: (u32, u32),
    pending: &[[u32; 3]],
) -> Result<bool, Error> {
    use crate::math::{cross, norm, sub};
    let (pu, pv) = (mesh.point(u), mesh.point(v));
    let (pa, pb) = (mesh.point(segment.0), mesh.point(segment.1));
    let along = sub(pv, pu);
    let across = cross(sub(pb, pa), along);
    let length = norm(across);
    if length == 0.0 {
        return Ok(false);
    }
    let across = across.map(|x| x / length);
    // Square to the plane of the two first; then aslant, in case that way
    // lies in a plane that flat tetrahedra around the edge are in.
    let beside = cross(across, along);
    let beside_length = norm(beside);
    let mut ways: Vec<Vec3> = vec![across, across.map(|x| -x)];
    if beside_length > 0.0 {
        let beside = beside.map(|x| x / beside_length);
        for (p, q) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            ways.push(std::array::from_fn(|k| {
                (p * across[k] + q * beside[k]) * std::f64::consts::FRAC_1_SQRT_2
            }));
        }
    }
    let reach = 0.25 * norm(along);
    let mut step = 1.0;
    for _ in 0..MAX_ADDED {
        for way in &ways {
            let at: Vec3 = std::array::from_fn(|k| 0.5 * (pu[k] + pv[k]) + step * reach * way[k]);
            // Off the plane of the edge and the segment, exactly.
            if orient(pa, pb, pu, at) != Ordering::Equal
                && off_planes(mesh, pending, at)
                && star_edge_from(mesh, u, v, at)?
            {
                return Ok(true);
            }
        }
        step *= 0.5;
    }
    Ok(false)
}

/// Whether the point `at` is in the plane of none of the triangles
/// `pending`, the triangles of the surface that are not in the mesh yet.
/// A point added inside must not come to lie on the surface (section
/// 3.4), and on one of these it would not be seen to: the triangle is no
/// face of a tetrahedron yet.
fn off_planes(mesh: &WorkMesh, pending: &[[u32; 3]], at: Vec3) -> bool {
    pending.iter().all(|triangle| {
        let [x, y, z] = triangle.map(|w| mesh.point(w));
        orient(x, y, z, at) != Ordering::Equal
    })
}

/// Divide the edge `u`–`v`, which passes through a triangle, at a point
/// that is in the plane neither of the triangle nor of one of `pending`.
/// An edge that lies in such a plane is replaced by a point beside it,
/// off the plane.
fn divide_edge_beside(
    mesh: &mut WorkMesh,
    u: u32,
    v: u32,
    triangle: [u32; 3],
    pending: &[[u32; 3]],
) -> Result<bool, Error> {
    use crate::math::{cross, norm, sub};
    let (pu, pv) = (mesh.point(u), mesh.point(v));
    let [a, b, c] = triangle.map(|w| mesh.point(w));
    for share in [0.5, 0.25, 0.75, 0.125, 0.875] {
        let at: Vec3 = std::array::from_fn(|k| pu[k] + share * (pv[k] - pu[k]));
        if orient(a, b, c, at) != Ordering::Equal
            && off_planes(mesh, pending, at)
            && star_edge_from(mesh, u, v, at)?
        {
            return Ok(true);
        }
    }
    // The planes the whole edge lies in: its points are all in them.
    let reach = norm(sub(pv, pu));
    for held in pending {
        let [x, y, z] = held.map(|w| mesh.point(w));
        if orient(x, y, z, pu) != Ordering::Equal || orient(x, y, z, pv) != Ordering::Equal {
            continue;
        }
        let normal = cross(sub(y, x), sub(z, x));
        let length = norm(normal);
        if length == 0.0 {
            continue;
        }
        let mut step = 0.25;
        for _ in 0..MAX_ADDED {
            for side in [1.0, -1.0] {
                let at: Vec3 = std::array::from_fn(|k| {
                    0.5 * (pu[k] + pv[k]) + side * step * reach * normal[k] / length
                });
                if orient(a, b, c, at) != Ordering::Equal
                    && off_planes(mesh, pending, at)
                    && star_edge_from(mesh, u, v, at)?
                {
                    return Ok(true);
                }
            }
            step *= 0.5;
        }
    }
    Ok(false)
}

/// Add a point at the middle of the first of `tets` that has its middle
/// strictly inside and in the plane of none of `pending`, and divide that
/// tetrahedron in four. `false` if there is none.
fn add_point_inside(
    mesh: &mut WorkMesh,
    tets: &[u32],
    pending: &[[u32; 3]],
) -> Result<bool, Error> {
    for &tet in tets {
        let corners = mesh.corners(tet);
        let middle: Vec3 = std::array::from_fn(|k| corners.iter().map(|c| c[k]).sum::<f64>() / 4.0);
        let inside = (0..4).all(|i| {
            let mut q = corners;
            q[i] = middle;
            orient(q[0], q[1], q[2], q[3]) == Ordering::Greater
        });
        if !inside || !off_planes(mesh, pending, middle) {
            continue;
        }
        let t = mesh.tets[tet as usize];
        let number = mesh.add_point(middle);
        let new: Vec<[u32; 4]> = (0..4)
            .map(|i| {
                let mut tet = t;
                tet[i] = number;
                tet
            })
            .collect();
        mesh.replace(&[tet], &new)?;
        return Ok(true);
    }
    Ok(false)
}

/// The edges and triangles that swaps must leave alone.
pub(super) struct Surface {
    edges: QuickSet<(u32, u32)>,
    faces: QuickSet<[u32; 3]>,
    /// One more than the largest number of a point of the surface: an
    /// edge or face with a point from here on is not of the surface.
    bound: u32,
    /// The edges, each once, in the order of their points.
    edge_list: Vec<[u32; 2]>,
}

impl Surface {
    pub(super) fn new(triangles: &[[u32; 3]]) -> Self {
        let mut edge_list = BTreeSet::new();
        let mut faces = QuickSet::default();
        for t in triangles {
            let mut key = *t;
            key.sort_unstable();
            faces.insert(key);
            for k in 0..3 {
                let (u, v) = (t[k], t[(k + 1) % 3]);
                edge_list.insert([u.min(v), u.max(v)]);
            }
        }
        Surface {
            edges: edge_list.iter().map(|e| (e[0], e[1])).collect(),
            faces,
            bound: triangles.iter().flatten().max().map_or(0, |&v| v + 1),
            edge_list: edge_list.into_iter().collect(),
        }
    }

    pub(super) fn has_edge(&self, u: u32, v: u32) -> bool {
        u < self.bound && v < self.bound && self.edges.contains(&(u.min(v), u.max(v)))
    }

    /// Whether a face, its points smallest first, is a triangle of the
    /// surface.
    pub(super) fn has_face(&self, face: &[u32; 3]) -> bool {
        face.iter().all(|&v| v < self.bound) && self.faces.contains(face)
    }
}

/// Whether the segment `a`–`b` passes through the inside of the triangle
/// `x`, `y`, `z`, with neither end in its plane.
pub(super) fn pierces(a: Vec3, b: Vec3, [x, y, z]: [Vec3; 3]) -> bool {
    let (side_a, side_b) = (orient(x, y, z, a), orient(x, y, z, b));
    if side_a == Ordering::Equal || side_a != side_b.reverse() {
        return false;
    }
    let turn = orient(a, b, x, y);
    turn != Ordering::Equal && turn == orient(a, b, y, z) && turn == orient(a, b, z, x)
}

/// Whether `p` lies on the line through `a` and `b`, strictly between them.
/// For three points known to lie on one line.
fn between(a: Vec3, b: Vec3, p: Vec3) -> bool {
    (0..3).any(|k| (a[k] < p[k] && p[k] < b[k]) || (b[k] < p[k] && p[k] < a[k]))
}

/// The faces and edges of the mesh that the segment `a`–`b` crosses.
#[derive(Default)]
struct Crossed {
    faces: BTreeSet<[u32; 3]>,
    edges: BTreeSet<(u32, u32)>,
}

impl Crossed {
    fn count(&self) -> usize {
        self.faces.len() + self.edges.len()
    }
}

/// The faces and edges crossed by the segment between the points `a` and
/// `b`, found by going from tetrahedron to tetrahedron along the segment.
fn crossed_by_segment(mesh: &WorkMesh, a: u32, b: u32) -> Result<Crossed, Error> {
    let (pa, pb) = (mesh.point(a), mesh.point(b));
    let mut crossed = Crossed::default();
    let mut queue = mesh.star(a);
    let mut seen: BTreeSet<u32> = queue.iter().copied().collect();
    let mut next = 0;
    while next < queue.len() {
        let t = queue[next];
        next += 1;
        let tet = mesh.tets[t as usize];
        for slot in 0..4 {
            let key = face_key(tet, slot);
            if key.contains(&a) || key.contains(&b) {
                continue;
            }
            if pierces(pa, pb, key.map(|v| mesh.point(v))) {
                crossed.faces.insert(key);
                let n = mesh.neighbors[t as usize][slot];
                if seen.insert(n) {
                    queue.push(n);
                }
            }
        }
        for i in 0..4 {
            for j in i + 1..4 {
                let (u, v) = (tet[i], tet[j]);
                if [u, v].contains(&a) || [u, v].contains(&b) {
                    continue;
                }
                let (pu, pv) = (mesh.point(u), mesh.point(v));
                if orient(pa, pb, pu, pv) != Ordering::Equal {
                    continue;
                }
                // The edge and the segment lie in one plane. A corner of
                // the tetrahedron off that plane tells the sides apart.
                let rest: Vec<u32> = tet.into_iter().filter(|&w| w != u && w != v).collect();
                let on_line = |p: Vec3| {
                    rest.iter()
                        .all(|&w| orient(pa, pb, p, mesh.point(w)) == Ordering::Equal)
                };
                for (w, p) in [(u, pu), (v, pv)] {
                    if on_line(p) && between(pa, pb, p) {
                        return Err(Error::InvalidInput(format!(
                            "point {w} lies on the edge between the points {a} and {b}"
                        )));
                    }
                }
                let Some(&off) = rest
                    .iter()
                    .find(|&&w| orient(pa, pb, pu, mesh.point(w)) != Ordering::Equal)
                else {
                    continue;
                };
                let off = mesh.point(off);
                let apart = |s: Ordering, t: Ordering| s != Ordering::Equal && s == t.reverse();
                if apart(orient(pa, pb, off, pu), orient(pa, pb, off, pv))
                    && apart(orient(pu, pv, off, pa), orient(pu, pv, off, pb))
                    && crossed.edges.insert((u.min(v), u.max(v)))
                {
                    for around in mesh.star(u) {
                        if mesh.tets[around as usize].contains(&v) && seen.insert(around) {
                            queue.push(around);
                        }
                    }
                }
            }
        }
    }
    Ok(crossed)
}

/// The edges of the mesh that pass through the inside of a triangle whose
/// three edges are in the mesh.
fn edges_through_triangle(mesh: &WorkMesh, triangle: [u32; 3]) -> BTreeSet<(u32, u32)> {
    let corners = triangle.map(|v| mesh.point(v));
    let mut through = BTreeSet::new();
    let mut queue = mesh.star(triangle[0]);
    let mut seen: BTreeSet<u32> = queue.iter().copied().collect();
    let mut next = 0;
    while next < queue.len() {
        let tet = mesh.tets[queue[next] as usize];
        next += 1;
        for i in 0..4 {
            for j in i + 1..4 {
                let (u, v) = (tet[i], tet[j]);
                if triangle.contains(&u) || triangle.contains(&v) {
                    continue;
                }
                if pierces(mesh.point(u), mesh.point(v), corners)
                    && through.insert((u.min(v), u.max(v)))
                {
                    for around in mesh.star(u) {
                        if mesh.tets[around as usize].contains(&v) && seen.insert(around) {
                            queue.push(around);
                        }
                    }
                }
            }
        }
    }
    through
}

/// Bring the edge `a`–`b` into the mesh by swaps. `false` if the swaps at
/// hand do not get further.
fn recover_edge(mesh: &mut WorkMesh, surface: &Surface, a: u32, b: u32) -> Result<bool, Error> {
    loop {
        if mesh.tet_with_edge(a, b).is_some() {
            return Ok(true);
        }
        let crossed = crossed_by_segment(mesh, a, b)?;
        if crossed.count() == 0 {
            return Err(Error::Failed(format!(
                "nothing lies between the points {a} and {b}"
            )));
        }
        let better = |mesh: &WorkMesh| -> Result<bool, Error> {
            Ok(mesh.tet_with_edge(a, b).is_some()
                || crossed_by_segment(mesh, a, b)?.count() < crossed.count())
        };
        // What to remove: the crossed faces, the crossed edges, and then
        // the edges of the crossed faces.
        let mut targets: Vec<Target> = crossed.faces.iter().map(|&f| Target::Face(f)).collect();
        targets.extend(crossed.edges.iter().map(|&(u, v)| Target::Edge(u, v)));
        for face in &crossed.faces {
            for k in 0..3 {
                let (u, v) = (face[k], face[(k + 1) % 3]);
                let edge = Target::Edge(u.min(v), u.max(v));
                if !targets.contains(&edge) {
                    targets.push(edge);
                }
            }
        }
        if !remove_one(mesh, surface, Aim::Edge(a, b), &targets, &better)? {
            return Ok(false);
        }
    }
}

/// Bring a triangle into the mesh, whose edges are in it, by removing the
/// edges that pass through it.
fn recover_triangle(
    mesh: &mut WorkMesh,
    surface: &Surface,
    triangle: [u32; 3],
) -> Result<bool, Error> {
    loop {
        if mesh.tet_with_face(triangle).is_some() {
            return Ok(true);
        }
        let through = edges_through_triangle(mesh, triangle);
        let better = |mesh: &WorkMesh| -> Result<bool, Error> {
            Ok(mesh.tet_with_face(triangle).is_some()
                || edges_through_triangle(mesh, triangle).len() < through.len())
        };
        let targets: Vec<Target> = through.iter().map(|&(u, v)| Target::Edge(u, v)).collect();
        if !remove_one(mesh, surface, Aim::Triangle(triangle), &targets, &better)? {
            return Ok(false);
        }
    }
}

/// A face or an edge to remove from the mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Target {
    Face([u32; 3]),
    Edge(u32, u32),
}

/// The edge or the triangle of the surface that is being recovered.
/// Nothing that a swap makes may cross it (section 6.2 step 3).
#[derive(Debug, Clone, Copy)]
enum Aim {
    Edge(u32, u32),
    Triangle([u32; 3]),
}

type Better<'a> = &'a dyn Fn(&WorkMesh) -> Result<bool, Error>;

/// Remove one of the targets so that the mesh is the better for it, and
/// keep that change; undo every other. The search goes deeper only when
/// the shallower one has found nothing (section 6.2 step 3).
fn remove_one(
    mesh: &mut WorkMesh,
    surface: &Surface,
    aim: Aim,
    targets: &[Target],
    better: Better,
) -> Result<bool, Error> {
    for depth in 0..=MAX_DEPTH {
        for &target in targets {
            let mut edit = Edit {
                mesh: &mut *mesh,
                surface,
                aim,
                depth,
                above: Vec::new(),
                log: Vec::new(),
            };
            let removed = match target {
                Target::Face(face) => edit.remove_face(face)?,
                Target::Edge(u, v) => edit.reduce(u, v, None, 0)?,
            };
            if removed && better(edit.mesh)? {
                return Ok(true);
            }
            edit.undo_to(0)?;
        }
    }
    Ok(false)
}

/// How deep the reduction of the tetrahedra around an edge may go on to
/// the edges beside it (`N_f` of section 6.4).
const MAX_DEPTH: usize = 3;

/// The largest number of tetrahedra around an edge that are reduced
/// (`N_k` of section 6.4).
const MAX_AROUND: usize = 32;

/// Changes to the mesh that can be undone: the reduction of the
/// tetrahedra around an edge, and its going on to the edges beside it
/// (sections 3.3 and 6.2 step 3; Chen et al. 2017).
struct Edit<'a> {
    mesh: &'a mut WorkMesh,
    surface: &'a Surface,
    aim: Aim,
    /// How deep the reduction may go.
    depth: usize,
    /// The edges whose reduction led to the one at hand.
    above: Vec<(u32, u32)>,
    /// The new tetrahedra of every change, and the ones they replaced.
    log: Vec<(Vec<u32>, Vec<[u32; 4]>)>,
}

/// Whether two signs are those of the two sides of a plane.
fn apart(s: Ordering, t: Ordering) -> bool {
    s != Ordering::Equal && s == t.reverse()
}

impl Edit<'_> {
    fn replace(&mut self, old: &[u32], new: &[[u32; 4]]) -> Result<(), Error> {
        let before = old.iter().map(|&t| self.mesh.tets[t as usize]).collect();
        let ids = self.mesh.replace(old, new)?;
        self.log.push((ids, before));
        Ok(())
    }

    fn undo_to(&mut self, mark: usize) -> Result<(), Error> {
        while self.log.len() > mark {
            let (ids, before) = self.log.pop().expect("a change to undo");
            self.mesh.replace(&ids, &before)?;
        }
        Ok(())
    }

    /// Remove a face by reducing the tetrahedra around one of its edges.
    fn remove_face(&mut self, face: [u32; 3]) -> Result<bool, Error> {
        if self.surface.has_face(&face) {
            return Ok(false);
        }
        for k in 0..3 {
            let mark = self.log.len();
            if self.reduce(face[k], face[(k + 1) % 3], Some(face[(k + 2) % 3]), 0)? {
                return Ok(true);
            }
            self.undo_to(mark)?;
        }
        Ok(false)
    }

    /// Whether the edge `u`–`v`, or with `face` the face of the two and
    /// that point, is not in the mesh.
    fn gone(&self, u: u32, v: u32, face: Option<u32>) -> bool {
        match face {
            None => self.mesh.tet_with_edge(u, v).is_none(),
            Some(w) => self.mesh.tet_with_face([u, v, w]).is_none(),
        }
    }

    /// Reduce the tetrahedra around the edge `u`–`v` until the edge is
    /// gone, or with `face` until the face of the edge and that point is
    /// (section 6.2 step 3). Where the faces left at the edge cannot be
    /// swapped away, the reduction goes on to the edge of each face at
    /// which the two tetrahedra beside the face are dented, to remove the
    /// face with that edge. What did not leave fewer tetrahedra around
    /// `u`–`v` is undone.
    fn reduce(&mut self, u: u32, v: u32, face: Option<u32>, level: usize) -> Result<bool, Error> {
        if self.surface.has_edge(u, v) {
            return Ok(false);
        }
        loop {
            if self.gone(u, v, face) {
                return Ok(true);
            }
            self.reduce_once(u, v, face)?;
            if self.gone(u, v, face) {
                return Ok(true);
            }
            if level >= self.depth {
                return Ok(false);
            }
            let Some((ring, _)) = self.mesh.ring(u, v) else {
                return Ok(false);
            };
            let m = ring.len();
            let mut fewer = false;
            for i in 0..m {
                let Some((x, y, z)) = self.dented_edge(u, v, &ring, i) else {
                    continue;
                };
                let mark = self.log.len();
                self.above.push((u, v));
                let done = self.reduce(x, y, Some(z), level + 1);
                self.above.pop();
                done?;
                if self.mesh.ring(u, v).is_none_or(|(ring, _)| ring.len() < m) {
                    fewer = true;
                    break;
                }
                self.undo_to(mark)?;
            }
            if !fewer {
                return Ok(false);
            }
        }
    }

    /// For the face of the edge `u`–`v` and the point `ring[i]` around it:
    /// the edge of the face at which the two tetrahedra beside the face
    /// are dented, so that the face cannot be swapped away, with the
    /// third point of the face. `None` if they are dented at both edges or
    /// at neither, if that edge is one of the surface, or if one of the
    /// two tetrahedra has an edge whose reduction led here.
    fn dented_edge(&self, u: u32, v: u32, ring: &[u32], i: usize) -> Option<(u32, u32, u32)> {
        let m = ring.len();
        if m < 3 {
            return None;
        }
        let (before, w, after) = (ring[(i + m - 1) % m], ring[i], ring[(i + 1) % m]);
        let (pu, pv) = (self.mesh.point(u), self.mesh.point(v));
        let around = orient(pu, pv, self.mesh.point(ring[0]), self.mesh.point(ring[1]));
        let [a, b, c] = [before, w, after].map(|x| self.mesh.point(x));
        let fits_u = orient(a, b, c, pu) == around.reverse();
        let fits_v = orient(a, b, c, pv) == around;
        let (x, z) = match (fits_u, fits_v) {
            (false, true) => (u, v),
            (true, false) => (v, u),
            _ => return None,
        };
        if self.surface.has_edge(x, w) {
            return None;
        }
        let beside = [[u, v, before, w], [u, v, w, after]];
        let led_here = self
            .above
            .iter()
            .any(|(p, q)| beside.iter().any(|tet| tet.contains(p) && tet.contains(q)));
        (!led_here).then_some((x, w, z))
    }

    /// Whether a new face may be made: it has no edge whose reduction led
    /// here, and what is being recovered does not pass through it.
    fn may_make_face(&self, face: [u32; 3]) -> bool {
        if self
            .above
            .iter()
            .any(|(p, q)| face.contains(p) && face.contains(q))
        {
            return false;
        }
        match self.aim {
            Aim::Edge(a, b) => {
                face.contains(&a)
                    || face.contains(&b)
                    || !pierces(
                        self.mesh.point(a),
                        self.mesh.point(b),
                        face.map(|x| self.mesh.point(x)),
                    )
            }
            Aim::Triangle(_) => true,
        }
    }

    /// Whether a new edge may be made: it does not cross what is being
    /// recovered. `off` are points of which one is off any plane that the
    /// edge lies in.
    fn may_make_edge(&self, x: u32, y: u32, off: &[Vec3]) -> bool {
        let (px, py) = (self.mesh.point(x), self.mesh.point(y));
        match self.aim {
            Aim::Edge(a, b) => {
                if [a, b].contains(&x) || [a, b].contains(&y) {
                    return true;
                }
                let (pa, pb) = (self.mesh.point(a), self.mesh.point(b));
                if orient(pa, pb, px, py) != Ordering::Equal {
                    return true;
                }
                // The two lie in one plane: a point off it tells the
                // sides apart.
                let Some(&off) = off
                    .iter()
                    .find(|&&p| orient(pa, pb, px, p) != Ordering::Equal)
                else {
                    return false;
                };
                !(apart(orient(pa, pb, off, px), orient(pa, pb, off, py))
                    && apart(orient(px, py, off, pa), orient(px, py, off, pb)))
            }
            Aim::Triangle(triangle) => {
                triangle.contains(&x)
                    || triangle.contains(&y)
                    || !pierces(px, py, triangle.map(|c| self.mesh.point(c)))
            }
        }
    }

    /// Reduce the tetrahedra around the edge `u`–`v` once (section 6.2
    /// step 3; Chen et al. 2017): the points around the edge are split
    /// into triangles, all of them or the parts between points that are
    /// left, and each triangle is joined to `u` and to `v`. All of them
    /// if that can be done, which removes the edge; otherwise first so
    /// that the face of the edge and the point `face` goes, and then with
    /// the fewest points left. Of the ways that are alike in this, the
    /// one whose worst tetrahedron is best. Nothing is changed if no
    /// points can go.
    fn reduce_once(&mut self, u: u32, v: u32, face: Option<u32>) -> Result<(), Error> {
        let Some((ring, tets)) = self.mesh.ring(u, v) else {
            return Ok(());
        };
        let m = ring.len();
        if !(3..=MAX_AROUND).contains(&m) {
            return Ok(());
        }
        let (pu, pv) = (self.mesh.point(u), self.mesh.point(v));
        let points: Vec<Vec3> = ring.iter().map(|&w| self.mesh.point(w)).collect();
        let around = orient(pu, pv, points[0], points[1]);
        let mut off = vec![pu, pv];
        off.extend(&points);
        let next_to = |i: usize, j: usize| (i + 1) % m == j || (j + 1) % m == i;
        // The edges between points that are not next to each other.
        let mut edges: Vec<Option<bool>> = vec![None; m * m];
        let mut edge = |i: usize, j: usize| -> bool {
            let (i, j) = (i.min(j), i.max(j));
            *edges[i * m + j].get_or_insert_with(|| {
                self.may_make_edge(ring[i], ring[j], &off)
                    && self.may_make_face([ring[i], ring[j], u])
                    && self.may_make_face([ring[i], ring[j], v])
            })
        };
        // The triangles of three points, in their order around the edge:
        // the worse of the two tetrahedra on each, if it can be used.
        let mut triangles: Vec<Option<Option<f64>>> = vec![None; m * m * m];
        let mut triangle = |i: usize, j: usize, k: usize| -> Option<f64> {
            let mut corners = [i, j, k];
            corners.sort_unstable();
            let [i, j, k] = corners;
            if let Some(known) = triangles[(i * m + j) * m + k] {
                return known;
            }
            let [a, b, c] = [points[i], points[j], points[k]];
            let fits = orient(a, b, c, pu) == around.reverse()
                && orient(a, b, c, pv) == around
                && self.may_make_face([ring[i], ring[j], ring[k]])
                && [(i, j), (j, k), (i, k)]
                    .into_iter()
                    .all(|(x, y)| next_to(x, y) || edge(x, y));
            let worth = fits.then(|| worth_of([a, b, c, pu]).min(worth_of([a, b, c, pv])));
            triangles[(i * m + j) * m + k] = Some(worth);
            worth
        };
        // For the points from `i` on over `len` steps, if they can be
        // split into triangles: the worst tetrahedron of the best way,
        // and after how many steps the triangle on the first and the
        // last has its third corner in it.
        let mut splits: Vec<Option<(f64, usize)>> = vec![None; m * m];
        for i in 0..m {
            splits[i * m + 1] = Some((f64::INFINITY, 0));
        }
        for len in 2..m {
            // All of the points are split from the first one only.
            let starts = if len == m - 1 { 1 } else { m };
            for i in 0..starts {
                let mut best: Option<(f64, usize)> = None;
                for t in 1..len {
                    let (Some((first, _)), Some((second, _))) =
                        (splits[i * m + t], splits[((i + t) % m) * m + len - t])
                    else {
                        continue;
                    };
                    let Some(third) = triangle(i, (i + t) % m, (i + len) % m) else {
                        continue;
                    };
                    let worth = first.min(second).min(third);
                    if best.is_none_or(|(b, _)| worth > b) {
                        best = Some((worth, t));
                    }
                }
                splits[i * m + len] = best;
            }
        }
        // The steps from point to point of what is left: none if all the
        // points are split.
        let steps: Vec<(usize, usize)> = if splits[m - 1].is_some() {
            vec![(0, m - 1)]
        } else {
            // A step over more than one point leaves a tetrahedron on
            // its two ends, which must be valid.
            let step = |i: usize, len: usize| -> Option<f64> {
                if len == 1 {
                    return Some(f64::INFINITY);
                }
                let (worth, _) = splits[i * m + len]?;
                let (a, b) = (points[i], points[(i + len) % m]);
                (orient(pu, pv, a, b) == around).then(|| worth.min(worth_of([pu, pv, a, b])))
            };
            let without = face.and_then(|w| ring.iter().position(|&x| x == w));
            let left = without
                .and_then(|w| fewest_left(m, &step, Some(w)))
                .or_else(|| fewest_left(m, &step, None));
            match left {
                Some(left) if left.len() < m => (0..left.len())
                    .map(|k| {
                        let (i, j) = (left[k], left[(k + 1) % left.len()]);
                        (i, (j + m - i) % m)
                    })
                    .collect(),
                _ => return Ok(()),
            }
        };
        let whole = steps.len() == 1;
        let (mut old, mut new) = (Vec::new(), Vec::new());
        for (i, len) in steps {
            if len < 2 {
                continue;
            }
            old.extend((0..len).map(|t| tets[(i + t) % m]));
            let mut parts = vec![(i, len)];
            while let Some((i, len)) = parts.pop() {
                if len < 2 {
                    continue;
                }
                let (_, t) = splits[i * m + len].expect("points that can be split");
                let corners = [ring[i], ring[(i + t) % m], ring[(i + len) % m]];
                new.push([corners[0], corners[1], corners[2], u]);
                new.push([corners[0], corners[1], corners[2], v]);
                parts.push((i, t));
                parts.push(((i + t) % m, len - t));
            }
            if !whole {
                new.push([u, v, ring[i], ring[(i + len) % m]]);
            }
        }
        if whole {
            old = tets;
        }
        self.replace(&old, &new)
    }
}

/// How good a tetrahedron of four corners is, whichever way around they
/// are given (the measure of section 6.2 step 6).
fn worth_of(p: [Vec3; 4]) -> f64 {
    match orient(p[0], p[1], p[2], p[3]) {
        Ordering::Greater => quality(&p),
        _ => quality(&[p[1], p[0], p[2], p[3]]),
    }
}

/// The fewest of `m` points around an edge that can be left, three at
/// least, in their order: `step(i, len)` tells whether the points from
/// `i` on over `len` steps can go, which leaves `i` and the one `len`
/// after it next to each other, and how good the worst tetrahedron is
/// that this makes. Of the ways with as few points, the one with the best
/// worst tetrahedron. `without` is a point that must go. `None` if no
/// three points can be left so.
fn fewest_left(
    m: usize,
    step: &dyn Fn(usize, usize) -> Option<f64>,
    without: Option<usize>,
) -> Option<Vec<usize>> {
    let kept = |i: usize| Some(i) != without;
    // Fewer steps first, then the better worst tetrahedron.
    let better = |new: (usize, f64), old: Option<(usize, f64, usize)>| {
        old.is_none_or(|(steps, worth, _)| new.0 < steps || (new.0 == steps && new.1 > worth))
    };
    let mut best: Option<(usize, f64, Vec<usize>)> = None;
    // Every choice of points has a first one.
    for first in (0..m).filter(|&i| kept(i)) {
        // The best way from the first point to each later one, as the
        // number of steps, the worst tetrahedron and the point before it:
        // in one step or more, and in two or more.
        let mut any: Vec<Option<(usize, f64, usize)>> = vec![None; m];
        let mut two: Vec<Option<(usize, f64, usize)>> = vec![None; m];
        for j in (first + 1..m).filter(|&j| kept(j)) {
            if let Some(worth) = step(first, j - first) {
                any[j] = Some((1, worth, first));
            }
            for i in (first + 1..j).filter(|&i| kept(i)) {
                let (Some((steps, so_far, _)), Some(worth)) = (any[i], step(i, j - i)) else {
                    continue;
                };
                let new = (steps + 1, so_far.min(worth));
                if better(new, any[j]) {
                    any[j] = Some((new.0, new.1, i));
                }
                if better(new, two[j]) {
                    two[j] = Some((new.0, new.1, i));
                }
            }
        }
        for last in (first + 1..m).filter(|&j| kept(j)) {
            let (Some((steps, so_far, before)), Some(worth)) =
                (two[last], step(last, first + m - last))
            else {
                continue;
            };
            let new = (steps + 1, so_far.min(worth));
            if !better(new, best.as_ref().map(|(n, w, _)| (*n, *w, 0))) {
                continue;
            }
            // Back from the last point to the first.
            let mut left = vec![last];
            let mut at = before;
            while at != first {
                left.push(at);
                at = any[at].expect("a point that was reached").2;
            }
            left.push(first);
            left.reverse();
            best = Some((new.0, new.1, left));
        }
    }
    best.map(|(_, _, left)| left)
}

/// The tetrahedra around an edge, and the sets of tetrahedra that can take
/// their place.
pub(super) type Removal = (Vec<u32>, Vec<Vec<[u32; 4]>>);

/// The ways of removing the edge `u`–`v` (section 3.3): the tetrahedra
/// around it, and for every valid triangulation of the points around it,
/// in a fixed order, the tetrahedra that take their place. `None` if the
/// edge is not inside the mesh or has too many tetrahedra around it.
pub(super) fn removal_options(mesh: &WorkMesh, u: u32, v: u32) -> Option<Removal> {
    let (ring, tets) = mesh.ring(u, v)?;
    let m = ring.len();
    if !(3..=MAX_RING).contains(&m) {
        return None;
    }
    let (pu, pv) = (mesh.point(u), mesh.point(v));
    let around = orient(pu, pv, mesh.point(ring[0]), mesh.point(ring[1]));
    // A triangle of the points around the edge can be used if its two
    // tetrahedra, towards either end of the edge, are valid.
    let mut usable = BTreeMap::new();
    for i in 0..m {
        for j in i + 1..m {
            for k in j + 1..m {
                let [a, b, c] = [ring[i], ring[j], ring[k]].map(|w| mesh.point(w));
                let valid =
                    orient(a, b, c, pu) == around.reverse() && orient(a, b, c, pv) == around;
                usable.insert((i, j, k), valid);
            }
        }
    }
    let options = triangulations(0, m - 1, &usable)
        .into_iter()
        .map(|triangulation| {
            let mut new = Vec::with_capacity(2 * triangulation.len());
            for (i, j, k) in triangulation {
                new.push([ring[i], ring[j], ring[k], u]);
                new.push([ring[i], ring[j], ring[k], v]);
            }
            new
        })
        .collect();
    Some((tets, options))
}

/// Every way of splitting the points `first..=last` of a ring into usable
/// triangles, the edge from `first` to `last` being one side.
fn triangulations(
    first: usize,
    last: usize,
    usable: &BTreeMap<(usize, usize, usize), bool>,
) -> Vec<Vec<(usize, usize, usize)>> {
    if last - first < 2 {
        return vec![Vec::new()];
    }
    let mut all = Vec::new();
    for middle in first + 1..last {
        if !usable[&(first, middle, last)] {
            continue;
        }
        let right = triangulations(middle, last, usable);
        if right.is_empty() {
            continue;
        }
        for left in triangulations(first, middle, usable) {
            for rest in &right {
                let mut one = left.clone();
                one.push((first, middle, last));
                one.extend(rest);
                all.push(one);
            }
        }
    }
    all
}

/// A point put on the surface to recover it (section 6.2 step 3, stage
/// 3), with what of the surface it divided: the surface as it was divided
/// by the points before it.
#[derive(Debug, Clone)]
enum Split {
    /// On the edge between `a` and `b`; `others` are the third corners of
    /// the triangles at the edge.
    Edge {
        s: u32,
        a: u32,
        b: u32,
        others: Vec<u32>,
    },
    /// Inside a triangle.
    Face { s: u32, corners: [u32; 3] },
}

impl Split {
    fn point(&self) -> u32 {
        match self {
            Split::Edge { s, .. } | Split::Face { s, .. } => *s,
        }
    }

    /// The triangles the point divided.
    fn whole(&self) -> Vec<[u32; 3]> {
        match self {
            Split::Edge { a, b, others, .. } => others.iter().map(|&c| [*a, *b, c]).collect(),
            Split::Face { corners, .. } => vec![*corners],
        }
    }

    /// The triangles they were divided into, which all have the point.
    fn parts(&self) -> Vec<[u32; 3]> {
        match self {
            Split::Edge { s, a, b, others } => others
                .iter()
                .flat_map(|&c| [[*a, *s, c], [*s, *b, c]])
                .collect(),
            Split::Face {
                s,
                corners: [a, b, c],
            } => vec![[*a, *b, *s], [*b, *c, *s], [*c, *a, *s]],
        }
    }
}

fn sorted(mut face: [u32; 3]) -> [u32; 3] {
    face.sort_unstable();
    face
}

impl Surface {
    /// The third corners of the triangles at the edge `a`–`b`, in order.
    fn thirds(&self, a: u32, b: u32) -> Vec<u32> {
        let mut thirds: Vec<u32> = self
            .faces
            .iter()
            .filter(|face| face.contains(&a) && face.contains(&b))
            .filter_map(|face| face.iter().copied().find(|&v| v != a && v != b))
            .collect();
        thirds.sort_unstable();
        thirds
    }

    /// Divide the surface as `split` says, or put it together again.
    fn apply(&mut self, split: &Split, undo: bool) {
        // Points put on the surface are points of it from now on.
        self.bound = u32::MAX;
        type Edges = Vec<(u32, u32)>;
        let edge = |u: u32, v: u32| (u.min(v), u.max(v));
        let (mut gone, mut come): (Edges, Edges) = match split {
            Split::Edge { s, a, b, others } => (
                vec![edge(*a, *b)],
                [edge(*a, *s), edge(*s, *b)]
                    .into_iter()
                    .chain(others.iter().map(|&c| edge(*s, c)))
                    .collect(),
            ),
            Split::Face { s, corners } => (Vec::new(), corners.map(|c| edge(*s, c)).to_vec()),
        };
        let (mut whole, mut parts) = (split.whole(), split.parts());
        if undo {
            std::mem::swap(&mut gone, &mut come);
            std::mem::swap(&mut whole, &mut parts);
        }
        for e in gone {
            self.edges.remove(&e);
        }
        for e in come {
            self.edges.insert(e);
        }
        for face in whole {
            self.faces.remove(&sorted(face));
        }
        for face in parts {
            self.faces.insert(sorted(face));
        }
    }
}

/// Divide the face `face` of the mesh, and the two tetrahedra that share
/// it, at the point `at` on it: three for each. `false`, and nothing
/// changed, if one of them would not be positive.
fn split_face_at(mesh: &mut WorkMesh, face: [u32; 3], at: Vec3) -> Result<bool, Error> {
    let Some(first) = mesh.tet_with_face(face) else {
        return Ok(false);
    };
    let key = sorted(face);
    let Some(slot) = (0..4).find(|&slot| face_key(mesh.tets[first as usize], slot) == key) else {
        return Ok(false);
    };
    let second = mesh.neighbors[first as usize][slot];
    if second == NONE {
        return Ok(false);
    }
    let old = [first, second];
    let before = old.map(|t| mesh.tets[t as usize]);
    for tet in &before {
        for corner in face {
            let [a, b, c, d] = tet.map(|w| if w == corner { at } else { mesh.point(w) });
            if orient(a, b, c, d) != Ordering::Greater {
                return Ok(false);
            }
        }
    }
    let number = mesh.add_point(at);
    let mut new = Vec::with_capacity(6);
    for tet in &before {
        for corner in face {
            new.push(tet.map(|w| if w == corner { number } else { w }));
        }
    }
    mesh.replace(&old, &new)?;
    Ok(true)
}

/// Put a point on the edge `a`–`b` of the surface, which is not in the
/// mesh, where it crosses a face or an edge of the mesh, the crossing
/// nearest to `a` first (section 6.2 step 3, stage 3). The point comes to
/// lie on the edge as nearly as its coordinates can tell. Returns its
/// number, or `None` if none could be put.
fn put_point_on_edge(
    mesh: &mut WorkMesh,
    surface: &Surface,
    a: u32,
    b: u32,
) -> Result<Option<u32>, Error> {
    use crate::math::{cross, dot, sub};
    let (pa, pb) = (mesh.point(a), mesh.point(b));
    let along = sub(pb, pa);
    let at = |share: f64| -> Vec3 { std::array::from_fn(|k| pa[k] + share * along[k]) };
    let crossed = crossed_by_segment(mesh, a, b)?;
    // Every crossing with how far along the edge it is.
    let mut places: Vec<(f64, Target)> = Vec::new();
    for &face in &crossed.faces {
        let [x, y, z] = face.map(|v| mesh.point(v));
        let normal = cross(sub(y, x), sub(z, x));
        let fall = dot(normal, along);
        if fall != 0.0 {
            places.push((dot(normal, sub(x, pa)) / fall, Target::Face(face)));
        }
    }
    for &(u, v) in &crossed.edges {
        if surface.has_edge(u, v) {
            return Err(Error::InvalidInput(format!(
                "the edges between the points {a} and {b} and between {u} and {v} of the \
                 surface cross each other"
            )));
        }
        // Where the line of the edge of the mesh is nearest to this one.
        let (pu, pv) = (mesh.point(u), mesh.point(v));
        let other = sub(pv, pu);
        let across = cross(along, other);
        let size = dot(across, across);
        if size != 0.0 {
            let share = dot(cross(sub(pu, pa), other), across) / size;
            places.push((share, Target::Edge(u, v)));
        }
    }
    places.sort_by(|x, y| x.0.total_cmp(&y.0));
    for (share, target) in places {
        if !(share > 0.0 && share < 1.0) {
            continue;
        }
        let point = at(share);
        let put = match target {
            Target::Face(face) => {
                split_face_at(mesh, face, point)? || {
                    // Too near an edge of the face to divide the face:
                    // that edge is divided.
                    let mut put = false;
                    for k in 0..3 {
                        let (u, v) = (face[k], face[(k + 1) % 3]);
                        if !surface.has_edge(u, v) && star_edge_from(mesh, u, v, point)? {
                            put = true;
                            break;
                        }
                    }
                    put
                }
            }
            Target::Edge(u, v) => star_edge_from(mesh, u, v, point)?,
        };
        if put {
            return Ok(Some(mesh.points.len() as u32 - 1));
        }
    }
    Ok(None)
}

/// Put a point inside the triangle of the surface, whose edges are in the
/// mesh and which is not, where an edge of the mesh passes through it:
/// that edge is divided there (section 6.2 step 3, stage 3).
fn put_point_in_triangle(
    mesh: &mut WorkMesh,
    surface: &Surface,
    triangle: [u32; 3],
) -> Result<Option<u32>, Error> {
    use crate::math::{cross, dot, sub};
    let [x, y, z] = triangle.map(|v| mesh.point(v));
    let normal = cross(sub(y, x), sub(z, x));
    for (u, v) in edges_through_triangle(mesh, triangle) {
        if surface.has_edge(u, v) {
            return Err(Error::InvalidInput(format!(
                "the edge between the points {u} and {v} of the surface passes through the \
                 triangle of the points {}, {} and {}",
                triangle[0], triangle[1], triangle[2]
            )));
        }
        let (pu, pv) = (mesh.point(u), mesh.point(v));
        let along = sub(pv, pu);
        let fall = dot(normal, along);
        if fall == 0.0 {
            continue;
        }
        let share = dot(normal, sub(x, pu)) / fall;
        if !(share > 0.0 && share < 1.0) {
            continue;
        }
        let point: Vec3 = std::array::from_fn(|k| pu[k] + share * along[k]);
        if star_edge_from(mesh, u, v, point)? {
            return Ok(Some(mesh.points.len() as u32 - 1));
        }
    }
    Ok(None)
}

/// Recover what swaps and points inside left missing, with points on the
/// surface (section 6.2 step 3, stage 3): on the edges that are missing,
/// where they cross the mesh, and in the triangles that are missing,
/// where edges of the mesh pass through them. Each point divides the
/// surface, and what it is divided into is recovered in its turn. Returns
/// the points in the order they were put, with the surface divided by
/// them all.
fn recover_with_points_on_surface(
    mesh: &mut WorkMesh,
    surface: &mut Surface,
    missing: Missing,
    watch: &mut dyn FnMut() -> bool,
) -> Result<Vec<Split>, Error> {
    let mut splits: Vec<Split> = Vec::new();
    let mut edges: Vec<[u32; 2]> = missing.edges;
    let mut triangles: Vec<[u32; 3]> = missing.triangles;
    // Points added inside on the way.
    let mut inside = 0;
    // Each point shortens what is missing, so this ends; the bound is
    // against coordinates that cannot tell where a point is.
    let most = 64 * (edges.len() + triangles.len()) + 1024;
    let cannot = |what: String| {
        Error::Failed(format!(
            "{what} of the surface could not be recovered, with points on the surface either"
        ))
    };
    loop {
        if !watch() {
            return Err(Error::Cancelled);
        }
        if splits.len() > most {
            return Err(cannot(crate::words::count(edges.len(), "edge")));
        }
        if let Some([a, b]) = edges.pop() {
            if !surface.has_edge(a, b)
                || edge_with_points_inside(mesh, surface, a, b, &triangles, &mut inside)?
            {
                continue;
            }
            let Some(s) = put_point_on_edge(mesh, surface, a, b)? else {
                return Err(cannot(format!("the edge between the points {a} and {b}")));
            };
            let split = Split::Edge {
                s,
                a,
                b,
                others: surface.thirds(a, b),
            };
            surface.apply(&split, false);
            // What it is divided into is looked at in its turn.
            triangles.retain(|t| !(t.contains(&a) && t.contains(&b)));
            triangles.extend(split.parts());
            edges.push([s, b]);
            edges.push([a, s]);
            if let Split::Edge { others, .. } = &split {
                edges.extend(others.iter().map(|&c| [s, c]));
            }
            splits.push(split);
            continue;
        }
        let Some(triangle) = triangles.pop() else {
            return Ok(splits);
        };
        if !surface.has_face(&sorted(triangle)) {
            continue;
        }
        // The other triangles that are still to come, whose planes points
        // inside keep off.
        let mut pending = triangles.clone();
        pending.push(triangle);
        if triangle_with_points_inside(mesh, surface, triangle, &pending, &mut inside)? {
            continue;
        }
        let Some(s) = put_point_in_triangle(mesh, surface, triangle)? else {
            return Err(cannot(format!(
                "the triangle of the points {}, {} and {}",
                triangle[0], triangle[1], triangle[2]
            )));
        };
        let split = Split::Face {
            s,
            corners: triangle,
        };
        surface.apply(&split, false);
        triangles.extend(split.parts());
        edges.extend(triangle.map(|c| [s, c]));
        splits.push(split);
    }
}

/// Take a point off the surface again (section 6.2 step 3, stage 4;
/// section 3.5): on each side of the surface, the tetrahedra at the point
/// are replaced by tetrahedra at a new point inside, which is joined to
/// the faces around them and to the triangles of the surface the point
/// divided, whole again.
fn take_point_off_surface(
    mesh: &mut WorkMesh,
    surface: &mut Surface,
    split: &Split,
) -> Result<(), Error> {
    use crate::math::{cross, dot, norm, sub};
    let s = split.point();
    let at = mesh.point(s);
    let cannot = |why: &str| {
        Error::Failed(format!(
            "the point put on the surface at {at:?} to recover it could not be moved inside \
             again: {why}"
        ))
    };
    let parts: BTreeSet<[u32; 3]> = split.parts().into_iter().map(sorted).collect();
    let whole = split.whole();
    let star = mesh.star(s);
    // The sides of the surface: the tetrahedra at the point that are
    // joined through faces at the point which are not of the surface.
    let place: BTreeMap<u32, usize> = star.iter().enumerate().map(|(k, &t)| (t, k)).collect();
    let mut side = vec![usize::MAX; star.len()];
    let mut sides = 0;
    for start in 0..star.len() {
        if side[start] != usize::MAX {
            continue;
        }
        side[start] = sides;
        let mut queue = vec![start];
        while let Some(k) = queue.pop() {
            let tet = mesh.tets[star[k] as usize];
            for slot in 0..4 {
                if tet[slot] == s || parts.contains(&face_key(tet, slot)) {
                    continue;
                }
                let Some(&other) = place.get(&mesh.neighbors[star[k] as usize][slot]) else {
                    continue;
                };
                if side[other] == usize::MAX {
                    side[other] = sides;
                    queue.push(other);
                }
            }
        }
        sides += 1;
    }
    if sides != 2 {
        return Err(cannot("the surface does not have two sides there"));
    }
    let unit = |v: Vec3| {
        let length = norm(v);
        (length > 0.0).then(|| v.map(|x| x / length))
    };
    let mut new_points: Vec<Vec3> = Vec::new();
    for this in 0..2 {
        let tets: Vec<[u32; 4]> = (0..star.len())
            .filter(|&k| side[k] == this)
            .map(|k| mesh.tets[star[k] as usize])
            .collect();
        // A tetrahedron with all the corners of a triangle that was
        // divided is as flat as the point is near the triangle: it has no
        // place once the triangle is whole.
        if tets.iter().any(|tet| {
            whole
                .iter()
                .any(|face| face.iter().all(|v| tet.contains(v)))
        }) {
            return Err(cannot("a flat tetrahedron lies on the triangle it divided"));
        }
        // Which side of each whole triangle this is: where the fourth
        // corner of a tetrahedron lies that stands on one of its parts.
        let mut towards: Vec<Ordering> = Vec::new();
        let mut inward = [0.0; 3];
        for face in &whole {
            let [x, y, z] = face.map(|v| mesh.point(v));
            let Some(sign) = tets
                .iter()
                .filter_map(|tet| {
                    let fourth: Vec<u32> = tet
                        .iter()
                        .copied()
                        .filter(|&w| w != s && !face.contains(&w))
                        .collect();
                    match fourth[..] {
                        [w] => Some(orient(x, y, z, mesh.point(w))),
                        _ => None,
                    }
                })
                .find(|&sign| sign != Ordering::Equal)
            else {
                return Err(cannot("nothing tells its sides apart"));
            };
            towards.push(sign);
            // A positive tetrahedron has its fourth corner behind the
            // other three.
            let Some(normal) = unit(cross(sub(y, x), sub(z, x))) else {
                return Err(cannot("a triangle without area"));
            };
            let turn = if sign == Ordering::Greater { -1.0 } else { 1.0 };
            for k in 0..3 {
                inward[k] += turn * normal[k];
            }
        }
        let Some(inward) = unit(inward) else {
            return Err(cannot("the triangles it divided face each other"));
        };
        // How far the point can go before a tetrahedron is flat: by the
        // faces across from it that it comes nearer to.
        let mut reach = f64::INFINITY;
        let mut span = 0.0f64;
        for tet in &tets {
            let face: Vec<Vec3> = tet
                .iter()
                .filter(|&&w| w != s)
                .map(|&w| mesh.point(w))
                .collect();
            for p in &face {
                span = span.max(norm(sub(*p, at)));
            }
            let Some(normal) = unit(cross(sub(face[1], face[0]), sub(face[2], face[0]))) else {
                continue;
            };
            let height = dot(normal, sub(at, face[0]));
            let normal = if height < 0.0 {
                normal.map(|x| -x)
            } else {
                normal
            };
            let nearer = -dot(inward, normal);
            if nearer > 0.0 {
                reach = reach.min(height.abs() / nearer);
            }
        }
        if !reach.is_finite() {
            reach = span;
        }
        let mut step = 0.5 * reach;
        let mut found = None;
        for _ in 0..MAX_ADDED {
            let to: Vec3 = std::array::from_fn(|k| at[k] + step * inward[k]);
            let moved = tets.iter().all(|tet| {
                let [a, b, c, d] = tet.map(|w| if w == s { to } else { mesh.point(w) });
                orient(a, b, c, d) == Ordering::Greater
            });
            let inside = whole.iter().zip(&towards).all(|(face, &sign)| {
                let [x, y, z] = face.map(|v| mesh.point(v));
                orient(x, y, z, to) == sign
            });
            if moved && inside {
                found = Some(to);
                break;
            }
            step *= 0.5;
        }
        let Some(to) = found else {
            return Err(cannot(
                "no place inside keeps the tetrahedra around it positive",
            ));
        };
        new_points.push(to);
    }
    let mut new: Vec<[u32; 4]> = Vec::new();
    for (this, to) in new_points.into_iter().enumerate() {
        let number = mesh.add_point(to);
        for k in (0..star.len()).filter(|&k| side[k] == this) {
            new.push(mesh.tets[star[k] as usize].map(|w| if w == s { number } else { w }));
        }
        for face in &whole {
            new.push([face[0], face[1], face[2], number]);
        }
    }
    mesh.replace(&star, &new)?;
    surface.apply(split, true);
    Ok(())
}

/// Recover the edges and triangles of the surface that [`recover`] left
/// missing (section 6.2 step 3, stages 3 and 4): with points on the
/// surface, which are moved inside again, the last first. The surface is
/// as it was then, and all of it is in the mesh. Returns the number of
/// points that were put on the surface.
pub fn recover_through_surface(
    mesh: &mut WorkMesh,
    triangles: &[[u32; 3]],
    missing: Missing,
    watch: &mut dyn FnMut() -> bool,
) -> Result<usize, Error> {
    let mut surface = Surface::new(triangles);
    let splits = recover_with_points_on_surface(mesh, &mut surface, missing, watch)?;
    for split in splits.iter().rev() {
        if !watch() {
            return Err(Error::Cancelled);
        }
        take_point_off_surface(mesh, &mut surface, split)?;
    }
    // Every edge and triangle of the surface is there now.
    for triangle in triangles {
        if mesh.tet_with_face(*triangle).is_none() {
            return Err(Error::Failed(format!(
                "the triangle of the points {}, {} and {} of the surface is not in the mesh \
                 after its recovery",
                triangle[0], triangle[1], triangle[2]
            )));
        }
    }
    Ok(splits.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TriMesh;
    use crate::primitive::{box_surface, sphere_surface};
    use crate::testutil::cube;
    use crate::volume::delaunay::delaunay;
    use crate::volume::quality::tet_volume;

    /// The state after recovery by swaps, checked for validity.
    fn recovered(surface: &TriMesh) -> (WorkMesh, Missing) {
        let start = delaunay(&surface.points).unwrap();
        let mut mesh = WorkMesh::new(&start);
        let missing = recover_by_swaps(&mut mesh, &surface.triangles, &mut || true).unwrap();
        // Still a valid mesh of the same box.
        let live: Vec<u32> = mesh.live().collect();
        for &t in &live {
            let [a, b, c, d] = mesh.corners(t);
            assert_eq!(orient(a, b, c, d), Ordering::Greater);
        }
        let tets: Vec<[u32; 4]> = live.iter().map(|&t| mesh.tets[t as usize]).collect();
        let around = crate::volume::delaunay::neighbors_of(&tets);
        for (k, &t) in live.iter().enumerate() {
            let expected = around[k].map(|n| if n == u32::MAX { n } else { live[n as usize] });
            assert_eq!(mesh.neighbors[t as usize], expected);
        }
        let before: f64 = (0..start.tets.len())
            .map(|t| tet_volume(&start.corners(t)))
            .sum();
        let after: f64 = live.iter().map(|&t| tet_volume(&mesh.corners(t))).sum();
        assert!((before - after).abs() <= 1e-9 * before);
        // What is not reported missing is there.
        for t in &surface.triangles {
            if !missing.triangles.contains(t) {
                assert!(mesh.tet_with_face(*t).is_some(), "triangle {t:?}");
            }
        }
        (mesh, missing)
    }

    #[test]
    fn the_surface_of_a_cube_is_recovered() {
        let (_, missing) = recovered(&cube());
        assert_eq!(missing, Missing::default());
    }

    #[test]
    fn the_surfaces_of_a_box_and_a_sphere_are_recovered() {
        let slab = box_surface([0.0, 0.0, 0.0], [3.0, 1.0, 0.2]).unwrap();
        assert!(recovered(&slab).1.is_empty());
        // The points of a sphere all lie on one sphere.
        let sphere = sphere_surface([0.0; 3], 1.0, crate::primitive::SPHERE_SUBDIVISIONS).unwrap();
        let (_, missing) = recovered(&sphere);
        assert!(
            missing.is_empty(),
            "{} edges, {} triangles",
            missing.edges.len(),
            missing.triangles.len()
        );
    }

    /// Every tetrahedron is positive, and together they are as large as
    /// `volume`.
    fn assert_valid(mesh: &WorkMesh, volume: f64) {
        let mut total = 0.0;
        for t in mesh.live() {
            let [a, b, c, d] = mesh.corners(t);
            assert_eq!(orient(a, b, c, d), Ordering::Greater);
            total += tet_volume(&mesh.corners(t));
        }
        assert!((total - volume).abs() <= 1e-9 * volume, "{total} {volume}");
    }

    fn volume_of(mesh: &WorkMesh) -> f64 {
        mesh.live().map(|t| tet_volume(&mesh.corners(t))).sum()
    }

    // Section 6.2 step 3, stages 3 and 4: an edge of the surface that
    // passes through a face of the mesh gets a point there, which divides
    // the edge and the two triangles at it; taken off again, the edge and
    // the triangles are whole and in the mesh, with a point inside on
    // either side of the surface.
    #[test]
    fn a_point_put_on_an_edge_of_the_surface_is_moved_inside_again() {
        // Two points far above and below a triangle: the mesh has the
        // triangle, not the edge between the two.
        let points = vec![
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -2.0],
            [1.0, 0.0, 0.0],
            [-0.5, 0.8, 0.0],
            [-0.5, -0.8, 0.0],
        ];
        let mut mesh = WorkMesh::new(&delaunay(&points).unwrap());
        assert!(mesh.tet_with_edge(0, 1).is_none());
        let volume = volume_of(&mesh);
        // The surface of the tetrahedron of the points 0, 1, 2 and 3.
        let triangles = [[0, 1, 2], [1, 0, 3], [0, 2, 3], [2, 1, 3]];
        let mut surface = Surface::new(&triangles);
        let s = put_point_on_edge(&mut mesh, &surface, 0, 1)
            .unwrap()
            .expect("a point");
        assert!(norm_of(mesh.point(s)) < 1e-12);
        assert_valid(&mesh, volume);
        let split = Split::Edge {
            s,
            a: 0,
            b: 1,
            others: surface.thirds(0, 1),
        };
        assert_eq!(split.whole(), vec![[0, 1, 2], [0, 1, 3]]);
        surface.apply(&split, false);
        assert!(!surface.has_edge(0, 1) && surface.has_edge(0, s) && surface.has_edge(s, 3));
        for part in split.parts() {
            assert!(mesh.tet_with_face(part).is_some(), "{part:?}");
        }
        take_point_off_surface(&mut mesh, &mut surface, &split).unwrap();
        assert_valid(&mesh, volume);
        assert!(mesh.tet_with_edge(0, 1).is_some());
        for triangle in triangles {
            assert!(mesh.tet_with_face(triangle).is_some(), "{triangle:?}");
            assert!(surface.has_face(&sorted(triangle)));
        }
        assert!(mesh.live().all(|t| !mesh.tets[t as usize].contains(&s)));
        assert!(surface.has_edge(0, 1) && !surface.has_edge(0, s));
    }

    // The same for a triangle of the surface that an edge of the mesh
    // passes through: the point divides the triangle in three.
    #[test]
    fn a_point_put_in_a_triangle_of_the_surface_is_moved_inside_again() {
        // Two points just above and below a triangle: the mesh has the
        // edge between the two, not the triangle.
        let points = vec![
            [0.0, 0.0, 0.3],
            [0.0, 0.0, -0.3],
            [1.0, 0.0, 0.0],
            [-0.5, 0.8, 0.0],
            [-0.5, -0.8, 0.0],
        ];
        let mut mesh = WorkMesh::new(&delaunay(&points).unwrap());
        assert!(mesh.tet_with_edge(0, 1).is_some());
        assert!(mesh.tet_with_face([2, 3, 4]).is_none());
        let volume = volume_of(&mesh);
        // The surface of the tetrahedron of the points 0, 2, 3 and 4.
        let triangles = [[2, 3, 4], [2, 3, 0], [3, 4, 0], [4, 2, 0]];
        let mut surface = Surface::new(&triangles);
        let s = put_point_in_triangle(&mut mesh, &surface, [2, 3, 4])
            .unwrap()
            .expect("a point");
        assert!(norm_of(mesh.point(s)) < 1e-12);
        assert_valid(&mesh, volume);
        let split = Split::Face {
            s,
            corners: [2, 3, 4],
        };
        surface.apply(&split, false);
        for part in split.parts() {
            assert!(mesh.tet_with_face(part).is_some(), "{part:?}");
        }
        take_point_off_surface(&mut mesh, &mut surface, &split).unwrap();
        assert_valid(&mesh, volume);
        for triangle in triangles {
            assert!(mesh.tet_with_face(triangle).is_some(), "{triangle:?}");
        }
        assert!(mesh.live().all(|t| !mesh.tets[t as usize].contains(&s)));
        // All at once, from what is missing.
        let mut mesh = WorkMesh::new(&delaunay(&points).unwrap());
        let missing = Missing {
            edges: Vec::new(),
            triangles: vec![[2, 3, 4]],
        };
        recover_through_surface(&mut mesh, &triangles, missing, &mut || true).unwrap();
        assert_valid(&mesh, volume);
        assert!(mesh.tet_with_face([2, 3, 4]).is_some());
    }

    fn norm_of(p: Vec3) -> f64 {
        crate::math::norm(p)
    }

    /// The part of a mesh kept in `tests/cases/recovery_edge_beside_point.txt`
    /// with the surface in it and the edge of the surface that is missing.
    fn part_with_an_edge_beside_a_point() -> (WorkMesh, Surface, [u32; 2]) {
        let text = include_str!("../../../../tests/cases/recovery_edge_beside_point.txt");
        let numbers =
            |words: &[&str]| -> Vec<u32> { words.iter().map(|w| w.parse().unwrap()).collect() };
        let (mut points, mut tets) = (Vec::new(), Vec::new());
        let (mut edge_list, mut faces) = (Vec::new(), QuickSet::default());
        let (mut missing, mut bound) = ([0, 0], 0);
        for line in text.lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            match words[0] {
                "edge" => missing = numbers(&words[1..]).try_into().unwrap(),
                "surface" => bound = numbers(&words[1..])[0],
                "p" => {
                    let bits = |w: &str| f64::from_bits(u64::from_str_radix(w, 16).unwrap());
                    points.push([bits(words[1]), bits(words[2]), bits(words[3])]);
                }
                "t" => tets.push(<[u32; 4]>::try_from(numbers(&words[1..])).unwrap()),
                "e" => edge_list.push(<[u32; 2]>::try_from(numbers(&words[1..])).unwrap()),
                "f" => {
                    faces.insert(<[u32; 3]>::try_from(numbers(&words[1..])).unwrap());
                }
                _ => {}
            }
        }
        let start = crate::volume::delaunay::Tetrahedralization {
            neighbors: crate::volume::delaunay::neighbors_of(&tets),
            given_points: points.len(),
            points,
            tets,
        };
        let surface = Surface {
            edges: edge_list.iter().map(|e| (e[0], e[1])).collect(),
            faces,
            bound,
            edge_list,
        };
        (WorkMesh::new(&start), surface, missing)
    }

    // Volume meshing 6.2 step 3: where tetrahedra without thickness stand
    // around the edge that crosses an edge of the surface, that edge
    // cannot be removed at once. It is removed once the tetrahedra around
    // it are reduced by way of the edges beside it, without any point.
    #[test]
    fn an_edge_is_recovered_past_tetrahedra_without_thickness() {
        let (mut mesh, surface, [a, b]) = part_with_an_edge_beside_a_point();
        let volume = volume_of(&mesh);
        let points = mesh.points.len();
        // What of the surface is in this part of the mesh.
        let faces: Vec<[u32; 3]> = surface
            .faces
            .iter()
            .copied()
            .filter(|face| mesh.tet_with_face(*face).is_some())
            .collect();
        let edges: Vec<[u32; 2]> = surface
            .edge_list
            .iter()
            .copied()
            .filter(|e| mesh.tet_with_edge(e[0], e[1]).is_some())
            .collect();
        assert!(faces.len() > 20 && edges.len() > 40);
        let crossed = crossed_by_segment(&mesh, a, b).unwrap();
        assert!(crossed.faces.is_empty());
        let [(u, v)] = crossed.edges.iter().copied().collect::<Vec<_>>()[..] else {
            panic!("one edge crosses it");
        };
        // Not at once: some of the points around the edge can go, not all.
        let mut edit = Edit {
            mesh: &mut mesh,
            surface: &surface,
            aim: Aim::Edge(a, b),
            depth: 0,
            above: Vec::new(),
            log: Vec::new(),
        };
        assert!(!edit.reduce(u, v, None, 0).unwrap());
        edit.undo_to(0).unwrap();

        assert!(recover_edge(&mut mesh, &surface, a, b).unwrap());
        assert!(mesh.tet_with_edge(a, b).is_some());
        assert_eq!(mesh.points.len(), points);
        assert_valid(&mesh, volume);
        for face in faces {
            assert!(mesh.tet_with_face(face).is_some(), "triangle {face:?}");
        }
        for e in edges {
            assert!(mesh.tet_with_edge(e[0], e[1]).is_some(), "edge {e:?}");
        }
    }

    #[test]
    fn a_point_on_an_edge_is_reported() {
        // The edge 0-1 of the triangle passes through point 3.
        let points = vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let mut mesh = WorkMesh::new(&delaunay(&points).unwrap());
        match recover_by_swaps(&mut mesh, &[[0, 1, 2]], &mut || true) {
            Err(Error::InvalidInput(message)) => assert!(message.contains("point 3"), "{message}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn every_triangulation_of_a_ring_is_listed() {
        let usable: BTreeMap<_, _> = (0..5)
            .flat_map(|i| (i + 1..5).flat_map(move |j| (j + 1..5).map(move |k| ((i, j, k), true))))
            .collect();
        // A pentagon has five triangulations, each of three triangles.
        let all = triangulations(0, 4, &usable);
        assert_eq!(all.len(), 5);
        assert!(all.iter().all(|t| t.len() == 3));
    }
}
