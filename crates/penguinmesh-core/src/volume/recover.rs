//! Boundary recovery: making every edge and triangle of the surface an
//! edge and a face of the tetrahedra (theory guide, volume meshing 3 and
//! 6.2 step 3).
//!
//! This is the first stage of section 3.6: recovery by swaps alone. What
//! it cannot recover is reported for the later stages.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use super::delaunay::NONE;
use super::predicates::orient;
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
        let mut edges = Vec::new();
        for [a, b] in std::mem::take(&mut missing.edges) {
            if !watch() {
                return Err(Error::Cancelled);
            }
            let mut done = recover_edge(mesh, &surface, a, b)?;
            for _ in 0..MAX_ADDED {
                if done {
                    break;
                }
                let crossed = crossed_by_segment(mesh, a, b)?;
                // An edge that crosses the segment is replaced by a point
                // off the plane of the two; otherwise a crossed tetrahedron
                // is divided.
                let mut put = false;
                for &(u, v) in &crossed.edges {
                    if !surface.has_edge(u, v) && replace_edge_by_point(mesh, u, v, (a, b))? {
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
                    put = add_point_inside(mesh, &tets)?;
                }
                if !put {
                    break;
                }
                added += 1;
                done = recover_edge(mesh, &surface, a, b)?;
            }
            if !done {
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
            let mut done = recover_triangle(mesh, &surface, triangle)?;
            for _ in 0..MAX_ADDED {
                if done {
                    break;
                }
                // An edge through the triangle is divided on one side of it.
                let mut put = false;
                for (u, v) in edges_through_triangle(mesh, triangle) {
                    if !surface.has_edge(u, v) && divide_edge_beside(mesh, u, v, triangle)? {
                        put = true;
                        break;
                    }
                }
                if !put {
                    break;
                }
                added += 1;
                done = recover_triangle(mesh, &surface, triangle)?;
            }
            if !done {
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
) -> Result<bool, Error> {
    use crate::math::{cross, norm, sub};
    let (pu, pv) = (mesh.point(u), mesh.point(v));
    let (pa, pb) = (mesh.point(segment.0), mesh.point(segment.1));
    let across = cross(sub(pb, pa), sub(pv, pu));
    let length = norm(across);
    if length == 0.0 {
        return Ok(false);
    }
    let reach = 0.25 * norm(sub(pv, pu));
    let mut step = 1.0;
    for _ in 0..MAX_ADDED {
        for side in [1.0, -1.0] {
            let at: Vec3 = std::array::from_fn(|k| {
                0.5 * (pu[k] + pv[k]) + side * step * reach * across[k] / length
            });
            // Off the plane of the edge and the segment, exactly.
            if orient(pa, pb, pu, at) != Ordering::Equal && star_edge_from(mesh, u, v, at)? {
                return Ok(true);
            }
        }
        step *= 0.5;
    }
    Ok(false)
}

/// Divide the edge `u`–`v`, which passes through a triangle, at a point
/// that is not in the plane of the triangle.
fn divide_edge_beside(
    mesh: &mut WorkMesh,
    u: u32,
    v: u32,
    triangle: [u32; 3],
) -> Result<bool, Error> {
    let (pu, pv) = (mesh.point(u), mesh.point(v));
    let [a, b, c] = triangle.map(|w| mesh.point(w));
    for share in [0.5, 0.25, 0.75, 0.125, 0.875] {
        let at: Vec3 = std::array::from_fn(|k| pu[k] + share * (pv[k] - pu[k]));
        if orient(a, b, c, at) != Ordering::Equal && star_edge_from(mesh, u, v, at)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Add a point at the middle of the first of `tets` that has its middle
/// strictly inside, and divide that tetrahedron in four. `false` if there
/// is none.
fn add_point_inside(mesh: &mut WorkMesh, tets: &[u32]) -> Result<bool, Error> {
    for &tet in tets {
        let corners = mesh.corners(tet);
        let middle: Vec3 = std::array::from_fn(|k| corners.iter().map(|c| c[k]).sum::<f64>() / 4.0);
        let inside = (0..4).all(|i| {
            let mut q = corners;
            q[i] = middle;
            orient(q[0], q[1], q[2], q[3]) == Ordering::Greater
        });
        if !inside {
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
        if !remove_one(mesh, surface, &targets, &better)? {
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
        if !remove_one(mesh, surface, &targets, &better)? {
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

type Better<'a> = &'a dyn Fn(&WorkMesh) -> Result<bool, Error>;

/// Remove one of the targets so that the mesh is the better for it, and
/// keep that change; undo every other. The search goes deeper only when
/// the shallower one has found nothing (section 3.3).
fn remove_one(
    mesh: &mut WorkMesh,
    surface: &Surface,
    targets: &[Target],
    better: Better,
) -> Result<bool, Error> {
    for depth in 0..=MAX_DEPTH {
        for &target in targets {
            let mut edit = Edit {
                mesh: &mut *mesh,
                surface,
                log: Vec::new(),
            };
            let removed = match target {
                Target::Face(face) => edit.remove_face(face, depth)?,
                Target::Edge(u, v) => edit.remove_edge(u, v, depth, Some(better))?,
            };
            if removed && better(edit.mesh)? {
                return Ok(true);
            }
            edit.undo_to(0)?;
        }
    }
    Ok(false)
}

/// How many times the search for a removal may first remove what stands in
/// its way (`N_f` of section 6.4).
const MAX_DEPTH: usize = 3;

/// Changes to the mesh that can be undone.
struct Edit<'a> {
    mesh: &'a mut WorkMesh,
    surface: &'a Surface,
    /// The new tetrahedra of every change, and the ones they replaced.
    log: Vec<(Vec<u32>, Vec<[u32; 4]>)>,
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

    /// The 2-3 swap: replace the two tetrahedra at a face by three around
    /// the edge between their far corners (section 3.3). If an edge of the
    /// face stands in the way, that edge is removed first, as long as
    /// `depth` allows.
    fn remove_face(&mut self, face: [u32; 3], depth: usize) -> Result<bool, Error> {
        if self.surface.has_face(&face) {
            return Ok(false);
        }
        let mark = self.log.len();
        // Each round removes an edge of the face that is in the way.
        for _ in 0..=3 {
            let Some(first) = self.mesh.tet_with_face(face) else {
                // The face went with an edge that was in the way.
                return Ok(true);
            };
            let far = |tet: u32| {
                self.mesh.tets[tet as usize]
                    .into_iter()
                    .position(|v| !face.contains(&v))
                    .expect("a corner off the face")
            };
            let slot = far(first);
            let second = self.mesh.neighbors[first as usize][slot];
            if second == NONE {
                break;
            }
            let p = self.mesh.tets[first as usize][slot];
            let q = self.mesh.tets[second as usize][far(second)];
            let (pp, pq) = (self.mesh.point(p), self.mesh.point(q));
            let corners = face.map(|v| self.mesh.point(v));
            // The three new tetrahedra are valid exactly when the edge
            // between the far corners passes through the inside of the
            // face: it turns the same way about all three edges.
            let wanted = orient(corners[0], corners[1], corners[2], pp).reverse();
            let in_the_way =
                (0..3).find(|&k| orient(pp, pq, corners[k], corners[(k + 1) % 3]) != wanted);
            match in_the_way {
                None => {
                    let [x, y, z] = face;
                    self.replace(
                        &[first, second],
                        &[[p, q, x, y], [p, q, y, z], [p, q, z, x]],
                    )?;
                    return Ok(true);
                }
                Some(k) if depth > 0 => {
                    if !self.remove_edge(face[k], face[(k + 1) % 3], depth - 1, None)? {
                        break;
                    }
                }
                Some(_) => break,
            }
        }
        self.undo_to(mark)?;
        Ok(false)
    }

    /// Remove an edge: replace the tetrahedra around it by tetrahedra on a
    /// triangulation of the points around it (section 3.3). With `better`,
    /// every valid triangulation is tried until one is for the better.
    /// If no triangulation is valid, faces at the edge are swapped away
    /// first, as long as `depth` allows.
    fn remove_edge(
        &mut self,
        u: u32,
        v: u32,
        depth: usize,
        better: Option<Better>,
    ) -> Result<bool, Error> {
        if self.surface.has_edge(u, v) {
            return Ok(false);
        }
        let mark = self.log.len();
        // Each round takes one tetrahedron from around the edge.
        for _ in 0..4 * MAX_RING {
            let Some((ring, tets)) = self.mesh.ring(u, v) else {
                break;
            };
            let m = ring.len();
            for new in removal_options(self.mesh, u, v).map_or(Vec::new(), |(_, options)| options) {
                let before = self.log.len();
                self.replace(&tets, &new)?;
                match better {
                    Some(better) if !better(self.mesh)? => self.undo_to(before)?,
                    _ => return Ok(true),
                }
            }
            if depth == 0 {
                break;
            }
            // Swap away a face at the edge, which leaves one tetrahedron
            // less around it.
            let mut shrunk = false;
            let fewer =
                |mesh: &WorkMesh| Ok(mesh.ring(u, v).is_none_or(|(ring, _)| ring.len() < m));
            for &w in &ring {
                let mut face = [u, v, w];
                face.sort_unstable();
                if self.remove_face_keeping(face, (u, v), depth - 1, &fewer)? {
                    shrunk = true;
                    break;
                }
            }
            if !shrunk {
                break;
            }
        }
        self.undo_to(mark)?;
        Ok(false)
    }

    /// Swap away a face at an edge that is to be removed afterwards, so
    /// that fewer tetrahedra are left around that edge (`fewer`). If an
    /// edge of the face stands in the way, that edge is removed, unless it
    /// is the one to keep for later; removing it takes the face along.
    fn remove_face_keeping(
        &mut self,
        face: [u32; 3],
        keep: (u32, u32),
        depth: usize,
        fewer: Better,
    ) -> Result<bool, Error> {
        if self.surface.has_face(&face) {
            return Ok(false);
        }
        let Some(first) = self.mesh.tet_with_face(face) else {
            return Ok(false);
        };
        let far = |tet: u32| {
            self.mesh.tets[tet as usize]
                .into_iter()
                .position(|v| !face.contains(&v))
                .expect("a corner off the face")
        };
        let slot = far(first);
        let second = self.mesh.neighbors[first as usize][slot];
        if second == NONE {
            return Ok(false);
        }
        let p = self.mesh.tets[first as usize][slot];
        let q = self.mesh.tets[second as usize][far(second)];
        let (pp, pq) = (self.mesh.point(p), self.mesh.point(q));
        let corners = face.map(|v| self.mesh.point(v));
        let wanted = orient(corners[0], corners[1], corners[2], pp).reverse();
        let in_the_way =
            (0..3).find(|&k| orient(pp, pq, corners[k], corners[(k + 1) % 3]) != wanted);
        match in_the_way {
            None => {
                let [x, y, z] = face;
                self.replace(
                    &[first, second],
                    &[[p, q, x, y], [p, q, y, z], [p, q, z, x]],
                )?;
                Ok(true)
            }
            Some(k) if depth > 0 => {
                let (a, b) = (face[k], face[(k + 1) % 3]);
                if (a.min(b), a.max(b)) == (keep.0.min(keep.1), keep.0.max(keep.1)) {
                    return Ok(false);
                }
                self.remove_edge(a, b, depth - 1, Some(fewer))
            }
            Some(_) => Ok(false),
        }
    }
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
