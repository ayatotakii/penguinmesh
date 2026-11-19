//! Adding points inside the region and reconnecting (theory guide, volume
//! meshing 4.3 and 6.2 step 5).

use std::cmp::Ordering;
use std::collections::HashMap;

use super::delaunay::{BOX_CORNERS, NONE};
use super::fill::{VolumeProgress, VolumeStage};
use super::predicates::{in_sphere, orient};
use super::quality::tet_volume;
use super::recover::{Surface, pierces};
use super::work::{WorkMesh, face_key};
use crate::Error;
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::surface::size_field::SizeField;

/// A tetrahedron is done when every edge is shorter than this many times
/// the target size (section 4.3, item 3).
const DONE_RATIO: f64 = 1.5;
/// The edge of the tetrahedron a new point is to make is at most this many
/// times the mean edge of the face it is made from (section 4.3, item 4).
const ADVANCE_LIMIT: f64 = 1.1;
/// Two points are too close when their distance is less than this many
/// times the larger of their target sizes (section 4.3, item 6).
const TOO_CLOSE: f64 = 0.7;
/// Most rounds of adding points (`N_v` of section 6.4).
const MAX_ROUNDS: usize = 500;

/// Points with a target size each, in a mesh of the region.
pub(super) struct Refiner<'a> {
    pub mesh: &'a mut WorkMesh,
    pub surface: &'a Surface,
    /// The target size at every point.
    pub size: Vec<f64>,
    pub field: &'a SizeField,
    /// The first point that may be moved or removed: the points before it
    /// are those of the surface and the corners of the box.
    pub first_free: u32,
    /// Threads for the work that changes nothing; 0 for every processor.
    pub threads: usize,
    /// Told how far the work has come; returns false to stop it.
    pub watch: &'a mut dyn FnMut(VolumeProgress) -> bool,
    /// The largest part of the whole work reported so far.
    pub reported: f32,
}

pub(super) fn distance(a: Vec3, b: Vec3) -> f64 {
    norm(sub(a, b))
}

/// A number for a tetrahedron that is larger the better it is.
type Measure = fn(&[Vec3; 4]) -> f64;

/// Which way a local reconnection is judged (section 4.3, item 8).
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Criterion {
    /// No point inside the sphere of a tetrahedron.
    Sphere,
    /// The smallest edge weight as large as possible.
    Weight,
    /// The worst quality as good as possible (section 4.5).
    Quality,
}

/// What the work that only looks at the mesh needs, to be shared among
/// threads.
#[derive(Clone, Copy)]
pub(super) struct Look<'b> {
    pub mesh: &'b WorkMesh,
    pub surface: &'b Surface,
    pub size: &'b [f64],
}

impl Look<'_> {
    pub(super) fn is_wall(&self, tet: u32, slot: usize) -> bool {
        self.mesh.neighbors[tet as usize][slot] == NONE
            || self
                .surface
                .has_face(&face_key(self.mesh.tets[tet as usize], slot))
    }

    /// Whether every edge of a tetrahedron is short enough for the target
    /// size (item 3).
    fn is_done(&self, tet: u32) -> bool {
        let t = self.mesh.tets[tet as usize];
        (0..4).all(|i| {
            (i + 1..4).all(|j| {
                let target = 0.5 * (self.size[t[i] as usize] + self.size[t[j] as usize]);
                distance(self.mesh.point(t[i]), self.mesh.point(t[j])) < DONE_RATIO * target
            })
        })
    }

    /// The tetrahedron that contains `p`, found by walking from `start`
    /// without leaving the region. `None` if the walk ends at the boundary
    /// or does not end.
    fn locate(&self, p: Vec3, start: u32) -> Option<u32> {
        let mut tet = start;
        let mut from = NONE;
        for _ in 0..1000 {
            let corners = self.mesh.corners(tet);
            let beyond = (0..4).find(|&i| {
                // Do not turn back through the face just crossed.
                if self.mesh.neighbors[tet as usize][i] == from && from != NONE {
                    return false;
                }
                let mut q = corners;
                q[i] = p;
                orient(q[0], q[1], q[2], q[3]) == Ordering::Less
            });
            match beyond {
                None => {
                    // Not beyond any other face: inside, unless it is beyond
                    // the face it came through.
                    let inside = (0..4).all(|i| {
                        let mut q = corners;
                        q[i] = p;
                        orient(q[0], q[1], q[2], q[3]) != Ordering::Less
                    });
                    return inside.then_some(tet);
                }
                Some(i) => {
                    if self.is_wall(tet, i) {
                        return None;
                    }
                    from = tet;
                    tet = self.mesh.neighbors[tet as usize][i];
                }
            }
        }
        None
    }

    /// The new point that advances from the finished faces of a
    /// tetrahedron that is not done (item 4), with its target size (item
    /// 5) and the tetrahedron it lies in; `None` if there is none, or if
    /// it is too close to the points around it (item 6).
    fn candidate(&self, field: &SizeField, done: &[bool], tet: u32) -> Option<(Vec3, f64, u32)> {
        if done[tet as usize] {
            return None;
        }
        let from: Vec<usize> = (0..4)
            .filter(|&slot| {
                self.is_wall(tet, slot) || done[self.mesh.neighbors[tet as usize][slot] as usize]
            })
            .collect();
        if from.is_empty() || from.len() > 2 {
            return None;
        }
        let corners = self.mesh.corners(tet);
        let t = self.mesh.tets[tet as usize];
        let mut sum = [0.0; 3];
        for &slot in &from {
            let face: Vec<usize> = (0..4).filter(|&k| k != slot).collect();
            let [a, b, c] = [corners[face[0]], corners[face[1]], corners[face[2]]];
            let mut normal = cross(sub(b, a), sub(c, a));
            if dot(normal, sub(corners[slot], a)) < 0.0 {
                normal = normal.map(|x| -x);
            }
            let length = norm(normal);
            let edges = (distance(a, b) + distance(b, c) + distance(c, a)) / 3.0;
            let target = face.iter().map(|&k| self.size[t[k] as usize]).sum::<f64>() / 3.0;
            // The height of a regular tetrahedron of this edge.
            let advance = target.min(ADVANCE_LIMIT * edges) * (2.0f64 / 3.0).sqrt();
            for k in 0..3 {
                sum[k] += (a[k] + b[k] + c[k]) / 3.0 + normal[k] / length * advance;
            }
        }
        let point = sum.map(|x| x / from.len() as f64);
        let inside = self.locate(point, tet)?;
        let size = field.at(point);
        // Too close to a point of the tetrahedron it lies in or of one
        // next to it.
        let mut near = vec![inside];
        near.extend(
            self.mesh.neighbors[inside as usize]
                .into_iter()
                .filter(|&n| n != NONE),
        );
        let crowded = near.iter().any(|&n| {
            self.mesh.tets[n as usize].iter().any(|&v| {
                distance(point, self.mesh.point(v)) < TOO_CLOSE * size.max(self.size[v as usize])
            })
        });
        (!crowded).then_some((point, size, inside))
    }
}

/// The corners of a tetrahedron in an order that depends on its points
/// alone, not on how it is written down. A quality computed from them is
/// the same number whenever the same tetrahedron is looked at, so two ways
/// of connecting points that are equally good are never each taken for
/// the better one.
pub(super) fn ordered(mesh: &WorkMesh, mut tet: [u32; 4]) -> [Vec3; 4] {
    tet.sort_unstable();
    let mut corners = tet.map(|v| mesh.point(v));
    if tet_volume(&corners) < 0.0 {
        corners.swap(0, 1);
    }
    corners
}

impl Refiner<'_> {
    pub(super) fn look(&self) -> Look<'_> {
        Look {
            mesh: self.mesh,
            surface: self.surface,
            size: &self.size,
        }
    }

    /// Add points and reconnect until no new point is accepted (section
    /// 4.3, items 3 to 9). Returns the number of points added.
    pub fn run(&mut self) -> Result<usize, Error> {
        let all: Vec<u32> = self.mesh.live().collect();
        self.reconnect(all)?;
        let mut added = 0;
        for _ in 0..MAX_ROUNDS {
            self.report(VolumeStage::AddingPoints, self.points_done())?;
            let accepted = self.candidates();
            if accepted.is_empty() {
                break;
            }
            let mut changed = Vec::new();
            let mut inserted = 0;
            for (point, size, near) in accepted {
                if self.insert(point, size, near, &mut changed)? {
                    inserted += 1;
                }
            }
            if inserted == 0 {
                break;
            }
            added += inserted;
            self.reconnect(changed)?;
        }
        Ok(added)
    }

    /// About how much of the adding of points is done: the tetrahedra that
    /// are finished, as a share of the number there will be. That number
    /// is not known; it is taken as the finished ones plus, for each
    /// unfinished one, the number of regular tetrahedra of its target size
    /// that fit into it. The estimate is rough while the unfinished ones
    /// are large, and gets better as they are divided.
    fn points_done(&self) -> f64 {
        let look = self.look();
        let live: Vec<u32> = self.mesh.live().collect();
        // For each tetrahedron: finished, or how many will come of it.
        let shares = super::parallel::map(&live, self.threads, |&tet| {
            if look.is_done(tet) {
                None
            } else {
                let h = look.mesh.tets[tet as usize]
                    .iter()
                    .map(|&v| look.size[v as usize])
                    .sum::<f64>()
                    / 4.0;
                let regular = h * h * h / (6.0 * std::f64::consts::SQRT_2);
                // At least itself.
                Some((tet_volume(&look.mesh.corners(tet)).abs() / regular).max(1.0))
            }
        });
        let (mut done, mut to_come) = (0.0, 0.0);
        for share in shares {
            match share {
                None => done += 1.0,
                Some(count) => to_come += count,
            }
        }
        if done + to_come > 0.0 {
            done / (done + to_come)
        } else {
            1.0
        }
    }

    /// Tell the watcher where the work is, and stop if it says so.
    /// `within` tells how much of the stage is done, from 0 to 1.
    pub(super) fn report(&mut self, stage: VolumeStage, within: f64) -> Result<(), Error> {
        // What was reported is not taken back.
        self.reported = self.reported.max(stage.fraction(within));
        let progress = VolumeProgress {
            stage,
            fraction: self.reported,
            points: self.mesh.points.len() - BOX_CORNERS,
            tetrahedra: self.mesh.live().count(),
        };
        if (self.watch)(progress) {
            Ok(())
        } else {
            Err(Error::Cancelled)
        }
    }

    /// The corners of a tetrahedron in an order that depends on its points
    /// alone, not on how it is written down. A quality computed from them
    /// is the same number whenever the same tetrahedron is looked at, so
    /// two ways of connecting points that are equally good are never each
    /// taken for the better one.
    pub(super) fn ordered(&self, tet: [u32; 4]) -> [Vec3; 4] {
        ordered(self.mesh, tet)
    }

    pub(super) fn is_wall(&self, tet: u32, slot: usize) -> bool {
        self.look().is_wall(tet, slot)
    }

    /// The new points of one round: made by advancing from faces (item 4),
    /// given their target size (item 5), and thinned out (item 6). Each
    /// comes with a tetrahedron near it.
    fn candidates(&self) -> Vec<(Vec3, f64, u32)> {
        let look = self.look();
        let all: Vec<u32> = (0..self.mesh.tets.len() as u32).collect();
        let done = super::parallel::map(&all, self.threads, |&t| {
            self.mesh.alive[t as usize] && look.is_done(t)
        });
        let live: Vec<u32> = self.mesh.live().collect();
        let made: Vec<(Vec3, f64, u32)> = super::parallel::map(&live, self.threads, |&tet| {
            look.candidate(self.field, &done, tet)
        })
        .into_iter()
        .flatten()
        .collect();
        // Among new points that are too close to each other, the one with
        // the smaller target size stays; of equal ones, the earlier.
        let mut order: Vec<usize> = (0..made.len()).collect();
        order.sort_by(|&i, &j| made[i].1.total_cmp(&made[j].1).then(i.cmp(&j)));
        let Some(reach) = made.iter().map(|m| m.1).reduce(f64::max) else {
            return Vec::new();
        };
        let cell = |p: Vec3| p.map(|x| (x / reach).floor() as i64);
        let mut kept: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        let mut accepted = Vec::new();
        for i in order {
            let (point, size, _) = made[i];
            let c = cell(point);
            let mut free = true;
            'cells: for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        for &j in kept
                            .get(&[c[0] + x, c[1] + y, c[2] + z])
                            .into_iter()
                            .flatten()
                        {
                            if distance(point, made[j].0) < TOO_CLOSE * size.max(made[j].1) {
                                free = false;
                                break 'cells;
                            }
                        }
                    }
                }
            }
            if free {
                kept.entry(c).or_default().push(i);
                accepted.push(i);
            }
        }
        accepted.sort_unstable();
        accepted.into_iter().map(|i| made[i]).collect()
    }

    /// Insert a point by dividing what contains it: a tetrahedron, the two
    /// tetrahedra at a face, or the tetrahedra around an edge (item 7).
    /// `false` if the point lies on the boundary or can no longer be found.
    fn insert(
        &mut self,
        p: Vec3,
        size: f64,
        near: u32,
        changed: &mut Vec<u32>,
    ) -> Result<bool, Error> {
        let start = if self.mesh.alive[near as usize] {
            near
        } else {
            // The tetrahedron is gone; one of the same number took its
            // place nearby, or none did.
            match self.mesh.live().next() {
                Some(any) => any,
                None => return Ok(false),
            }
        };
        let Some(tet) = self.look().locate(p, start) else {
            return Ok(false);
        };
        let t = self.mesh.tets[tet as usize];
        let corners = self.mesh.corners(tet);
        // The corners whose opposite face the point lies on.
        let on: Vec<usize> = (0..4)
            .filter(|&i| {
                let mut q = corners;
                q[i] = p;
                orient(q[0], q[1], q[2], q[3]) == Ordering::Equal
            })
            .collect();
        let (old, shell): (Vec<u32>, Vec<[u32; 3]>) = match on.len() {
            0 => (vec![tet], (0..4).map(|slot| face_of(t, slot)).collect()),
            1 => {
                let slot = on[0];
                if self.is_wall(tet, slot) {
                    return Ok(false);
                }
                let other = self.mesh.neighbors[tet as usize][slot];
                let shared = face_key(t, slot);
                let mut shell = Vec::new();
                for (owner, tet) in [(tet, t), (other, self.mesh.tets[other as usize])] {
                    let _ = owner;
                    for s in 0..4 {
                        if face_key(tet, s) != shared {
                            shell.push(face_of(tet, s));
                        }
                    }
                }
                (vec![tet, other], shell)
            }
            2 => {
                // On the edge of the two corners that are not in `on`.
                let ends: Vec<u32> = (0..4).filter(|i| !on.contains(i)).map(|i| t[i]).collect();
                let (u, v) = (ends[0], ends[1]);
                if self.surface.has_edge(u, v) {
                    return Ok(false);
                }
                let Some((_, ring)) = self.mesh.ring(u, v) else {
                    return Ok(false);
                };
                let mut shell = Vec::new();
                for &around in &ring {
                    let tet = self.mesh.tets[around as usize];
                    for s in 0..4 {
                        // The faces that do not have the whole edge.
                        if tet[s] == u || tet[s] == v {
                            shell.push(face_of(tet, s));
                        }
                    }
                }
                (ring, shell)
            }
            _ => return Ok(false),
        };
        let number = self.mesh.add_point(p);
        self.size.push(size);
        let new: Vec<[u32; 4]> = shell.iter().map(|f| [f[0], f[1], f[2], number]).collect();
        changed.extend(self.mesh.replace(&old, &new)?);
        Ok(true)
    }

    /// Local reconnection (item 8): first until no point lies inside the
    /// sphere of a neighbour, then until no reconnection raises the
    /// smallest edge weight.
    pub(super) fn reconnect(&mut self, start: Vec<u32>) -> Result<(), Error> {
        let touched = self.reconnect_by(Criterion::Sphere, start)?;
        self.reconnect_by(Criterion::Weight, touched)?;
        Ok(())
    }

    /// Reconnect by one criterion, starting from the given tetrahedra.
    /// Returns every tetrahedron that was looked at and is left.
    fn reconnect_by(&mut self, criterion: Criterion, start: Vec<u32>) -> Result<Vec<u32>, Error> {
        let mut stack = start;
        stack.reverse();
        let mut seen = Vec::new();
        while let Some(tet) = stack.pop() {
            if !self.mesh.alive[tet as usize] {
                continue;
            }
            let mut replaced = false;
            for slot in 0..4 {
                if let Some(new) = self.reconnect_face(criterion, tet, slot)? {
                    stack.extend(new.into_iter().rev());
                    replaced = true;
                    break;
                }
            }
            if !replaced {
                seen.push(tet);
            }
        }
        seen.retain(|&t| self.mesh.alive[t as usize]);
        seen.sort_unstable();
        seen.dedup();
        Ok(seen)
    }

    /// Look at the face of `tet` opposite `slot` and the other way of
    /// connecting the points around it; take that way if it is better.
    /// Returns the new tetrahedra if it was taken.
    pub(super) fn reconnect_face(
        &mut self,
        criterion: Criterion,
        tet: u32,
        slot: usize,
    ) -> Result<Option<Vec<u32>>, Error> {
        if self.is_wall(tet, slot) {
            return Ok(None);
        }
        let other = self.mesh.neighbors[tet as usize][slot];
        let t = self.mesh.tets[tet as usize];
        let face = face_of(t, slot);
        let p = t[slot];
        let q = self.mesh.tets[other as usize]
            .into_iter()
            .find(|v| !face.contains(v))
            .expect("a corner off the face");
        if criterion == Criterion::Sphere {
            let numbered = |v: u32| (self.mesh.point(v), v);
            let [a, b, c, d] = t.map(numbered);
            if in_sphere(a, b, c, d, numbered(q)) != Ordering::Greater {
                return Ok(None);
            }
        }
        let (pp, pq) = (self.mesh.point(p), self.mesh.point(q));
        let corners = face.map(|v| self.mesh.point(v));
        let wanted = orient(corners[0], corners[1], corners[2], pp).reverse();
        let turns: [Ordering; 3] =
            std::array::from_fn(|k| orient(pp, pq, corners[k], corners[(k + 1) % 3]));
        let off_count = turns.iter().filter(|&&turn| turn != wanted).count();
        let first_off = turns.iter().position(|&turn| turn != wanted);
        let (old, new): (Vec<u32>, Vec<[u32; 4]>) = match off_count {
            // The edge between the far corners passes through the face:
            // two tetrahedra become three (2-3).
            0 => {
                let [x, y, z] = face;
                (
                    vec![tet, other],
                    vec![[p, q, x, y], [p, q, y, z], [p, q, z, x]],
                )
            }
            1 => {
                let k = first_off.expect("one corner off");
                let (x, y, z) = (face[k], face[(k + 1) % 3], face[(k + 2) % 3]);
                if self.surface.has_edge(x, y) {
                    return Ok(None);
                }
                // Only three or four tetrahedra around the edge can be
                // reconnected; the count is cheaper than the ring itself.
                let wanted_len = if turns[k] == Ordering::Equal { 4 } else { 3 };
                if self.mesh.ring_len(tet, x, y) != Some(wanted_len) {
                    return Ok(None);
                }
                let Some((ring, tets)) = self.mesh.ring(x, y) else {
                    return Ok(None);
                };
                if turns[k] == Ordering::Equal {
                    // The far corners and the edge lie in one plane: four
                    // tetrahedra around the edge become four around the
                    // edge between the far corners (4-4).
                    if ring.len() != 4 {
                        return Ok(None);
                    }
                    let w = *ring
                        .iter()
                        .find(|&&v| v != p && v != q && v != z)
                        .expect("a fourth point");
                    let (px, py) = (self.mesh.point(x), self.mesh.point(y));
                    let (pz, pw) = (self.mesh.point(z), self.mesh.point(w));
                    // The two edges must cross each other.
                    let apart = |s: Ordering, t: Ordering| s != Ordering::Equal && s == t.reverse();
                    if !apart(orient(pp, pq, pz, px), orient(pp, pq, pz, py))
                        || !apart(orient(px, py, pz, pp), orient(px, py, pz, pq))
                        || !apart(orient(pp, pq, px, pz), orient(pp, pq, px, pw))
                    {
                        return Ok(None);
                    }
                    (
                        tets,
                        vec![[p, q, x, z], [p, q, z, y], [p, q, y, w], [p, q, w, x]],
                    )
                } else {
                    // The edge is turned inwards: three tetrahedra around it
                    // become two (3-2).
                    if ring.len() != 3 {
                        return Ok(None);
                    }
                    let (px, py) = (self.mesh.point(x), self.mesh.point(y));
                    if !pierces(px, py, [pp, pq, self.mesh.point(z)]) {
                        return Ok(None);
                    }
                    (tets, vec![[p, q, z, x], [p, q, z, y]])
                }
            }
            _ => return Ok(None),
        };
        let measure: Option<Measure> = match criterion {
            Criterion::Sphere => None,
            Criterion::Weight => Some(min_edge_weight),
            Criterion::Quality => Some(quality),
        };
        if let Some(measure) = measure {
            let worst = |tets: &mut dyn Iterator<Item = [u32; 4]>| {
                tets.map(|t| measure(&self.ordered(t)))
                    .fold(f64::INFINITY, f64::min)
            };
            let before = worst(&mut old.iter().map(|&t| self.mesh.tets[t as usize]));
            let after = worst(&mut new.iter().copied());
            if after <= before {
                return Ok(None);
            }
        }
        Ok(Some(self.mesh.replace(&old, &new)?))
    }
}

/// The corners of the face opposite a corner, in the order of the
/// tetrahedron.
pub(super) fn face_of(tet: [u32; 4], slot: usize) -> [u32; 3] {
    let mut face = [0; 3];
    let mut k = 0;
    for (i, &v) in tet.iter().enumerate() {
        if i != slot {
            face[k] = v;
            k += 1;
        }
    }
    face
}

/// The smallest of the six edge weights of a tetrahedron (section 4.3,
/// item 8): for each edge, minus the product of the area vectors of the
/// two faces opposite its ends, divided by the volume. A weight is
/// negative where the dihedral angle at the opposite edge is obtuse, and
/// all are large for a flat tetrahedron turned the wrong way.
pub(super) fn min_edge_weight(p: &[Vec3; 4]) -> f64 {
    let volume = tet_volume(p).abs();
    if volume == 0.0 {
        return f64::NEG_INFINITY;
    }
    // Area vector of the face opposite each corner, pointing outwards.
    let area: [Vec3; 4] = std::array::from_fn(|i| {
        let f = face_of([0, 1, 2, 3], i).map(|k| p[k as usize]);
        let n = cross(sub(f[1], f[0]), sub(f[2], f[0]));
        if dot(n, sub(p[i], f[0])) > 0.0 {
            n.map(|x| -x)
        } else {
            n
        }
    });
    let mut least = f64::INFINITY;
    for i in 0..4 {
        for j in i + 1..4 {
            least = least.min(-dot(area[i], area[j]) / volume);
        }
    }
    least
}

/// The quality of a tetrahedron for improvement (section 6.2 step 6): the
/// smallest sine of its six dihedral angles, which is small for angles
/// near 0 and near 180 degrees alike. Not positive for a tetrahedron that
/// is flat or turned the wrong way.
pub(super) fn quality(p: &[Vec3; 4]) -> f64 {
    if tet_volume(p) <= 0.0 {
        return 0.0;
    }
    let mut least = f64::INFINITY;
    for (i, j, k, l) in [
        (0, 1, 2, 3),
        (0, 2, 1, 3),
        (0, 3, 1, 2),
        (1, 2, 0, 3),
        (1, 3, 0, 2),
        (2, 3, 0, 1),
    ] {
        let edge = sub(p[j], p[i]);
        let n1 = cross(edge, sub(p[k], p[i]));
        let n2 = cross(edge, sub(p[l], p[i]));
        let lengths = norm(n1) * norm(n2);
        if lengths == 0.0 {
            return 0.0;
        }
        least = least.min(norm(cross(n1, n2)) / lengths);
    }
    least
}
