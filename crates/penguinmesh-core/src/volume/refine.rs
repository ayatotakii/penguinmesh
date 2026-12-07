//! Adding points inside the region and reconnecting (theory guide, volume
//! meshing 4.3 and 6.2 step 5).

use std::cmp::Ordering;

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
/// The corners of the face opposite each corner of a tetrahedron, in
/// their order.
const FACE_CORNERS: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];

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
    /// A mark for every tetrahedron, all zero between insertions.
    pub mark: Vec<u8>,
    /// Told how far the work has come; returns false to stop it.
    pub watch: &'a mut dyn FnMut(VolumeProgress) -> bool,
    /// The largest part of the whole work reported so far.
    pub reported: f32,
    /// For points of the surface that are apexes of pyramids, the bases of
    /// their pyramids, going around so that the pyramids are positive
    /// (volume meshing 7.3 step P4). Empty without pyramids.
    pub apex_bases: Vec<Vec<[u32; 4]>>,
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

    /// Look at the face of `tet` opposite `slot` and the other way of
    /// connecting the points around it. If that way is better, the
    /// tetrahedra to replace and those to put in their place.
    #[allow(clippy::type_complexity)]
    pub(super) fn plan_face(
        &self,
        criterion: Criterion,
        tet: u32,
        slot: usize,
    ) -> Option<(Vec<u32>, Vec<[u32; 4]>)> {
        if self.is_wall(tet, slot) {
            return None;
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
                return None;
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
                    return None;
                }
                // Only three or four tetrahedra around the edge can be
                // reconnected; the count is cheaper than the ring itself.
                let wanted_len = if turns[k] == Ordering::Equal { 4 } else { 3 };
                if self.mesh.ring_len(tet, x, y) != Some(wanted_len) {
                    return None;
                }
                let (ring, tets) = self.mesh.ring(x, y)?;
                if turns[k] == Ordering::Equal {
                    // The far corners and the edge lie in one plane: four
                    // tetrahedra around the edge become four around the
                    // edge between the far corners (4-4).
                    if ring.len() != 4 {
                        return None;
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
                        return None;
                    }
                    (
                        tets,
                        vec![[p, q, x, z], [p, q, z, y], [p, q, y, w], [p, q, w, x]],
                    )
                } else {
                    // The edge is turned inwards: three tetrahedra around it
                    // become two (3-2).
                    if ring.len() != 3 {
                        return None;
                    }
                    let (px, py) = (self.mesh.point(x), self.mesh.point(y));
                    if !pierces(px, py, [pp, pq, self.mesh.point(z)]) {
                        return None;
                    }
                    (tets, vec![[p, q, z, x], [p, q, z, y]])
                }
            }
            _ => return None,
        };
        let measure: Option<Measure> = match criterion {
            Criterion::Sphere => None,
            Criterion::Weight => Some(min_edge_weight),
            Criterion::Quality => Some(quality),
        };
        if let Some(measure) = measure {
            let worst = |tets: &mut dyn Iterator<Item = [u32; 4]>| {
                tets.map(|t| measure(&ordered(self.mesh, t)))
                    .fold(f64::INFINITY, f64::min)
            };
            let before = worst(&mut old.iter().map(|&t| self.mesh.tets[t as usize]));
            let after = worst(&mut new.iter().copied());
            if after <= before {
                return None;
            }
        }
        Some((old, new))
    }

    /// The new point that advances from the finished faces of a
    /// tetrahedron that is not done (item 4), with its target size (item
    /// 5) and the tetrahedron it lies in; `None` if there is none, or if
    /// it is too close to the points around it (item 6).
    fn candidate(&self, field: &SizeField, done: &[bool], tet: u32) -> Option<(Vec3, f64, u32)> {
        if done[tet as usize] {
            return None;
        }
        // Without allocating: this is done for every tetrahedron in every
        // round, on all threads.
        let (mut from, mut count) = ([0; 4], 0);
        for slot in 0..4 {
            if self.is_wall(tet, slot) || done[self.mesh.neighbors[tet as usize][slot] as usize] {
                from[count] = slot;
                count += 1;
            }
        }
        if count == 0 || count > 2 {
            return None;
        }
        let corners = self.mesh.corners(tet);
        let t = self.mesh.tets[tet as usize];
        let mut sum = [0.0; 3];
        for &slot in &from[..count] {
            let face = FACE_CORNERS[slot];
            let [a, b, c] = face.map(|k| corners[k]);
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
        let point = sum.map(|x| x / count as f64);
        let inside = self.locate(point, tet)?;
        let size = field.at(point);
        // Too close to a point of the tetrahedron it lies in or of one
        // next to it (section 6.2 step 5: the literature looks at the
        // first only).
        let near = std::iter::once(inside).chain(
            self.mesh.neighbors[inside as usize]
                .into_iter()
                .filter(|&n| n != NONE),
        );
        let crowded = near.into_iter().any(|n| {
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
            // The tetrahedra the candidates lie in, as they were.
            let serial = self.mesh.serial.clone();
            for (point, size, near) in accepted {
                if self.insert(point, size, serial[near as usize], &mut changed)? {
                    inserted += 1;
                }
            }
            if inserted == 0 {
                break;
            }
            added += inserted;
            // Step 5 of the insertion: the cavities left the spheres empty;
            // the edge weights follow.
            changed.retain(|&tet| self.mesh.alive[tet as usize]);
            changed.sort_unstable();
            changed.dedup();
            self.reconnect_by(Criterion::Weight, changed)?;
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
            // A mesh that is improved again has no corners of a box, and
            // can have fewer points than a box has corners.
            points: self.mesh.points.len().saturating_sub(BOX_CORNERS),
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
        let made: Vec<(Vec3, f64, u32)> =
            super::parallel::filter_map(&live, self.threads, |&tet| {
                look.candidate(self.field, &done, tet)
            });
        // Among new points that are too close to each other, the one with
        // the smaller target size stays; of equal ones, the earlier. All
        // the candidates of the round are compared (section 6.2 step 5).
        let mut order: Vec<usize> = (0..made.len()).collect();
        order.sort_by(|&i, &j| made[i].1.total_cmp(&made[j].1).then(i.cmp(&j)));
        // Those already kept are not larger, so a new point is too close
        // to one of them only within its own reach.
        let positions: Vec<Vec3> = made.iter().map(|m| m.0).collect();
        let mut kept = super::near::Marked::new(&positions);
        let mut accepted = Vec::new();
        for i in order {
            let (point, size, _) = made[i];
            let crowded = kept.any(point, TOO_CLOSE * size, |j| {
                distance(point, made[j].0) < TOO_CLOSE * size.max(made[j].1)
            });
            if !crowded {
                kept.mark(i);
                accepted.push(i);
            }
        }
        accepted.sort_unstable();
        accepted.into_iter().map(|i| made[i]).collect()
    }

    /// Insert a point by a cavity (section 6.2 step 5, in place of items 7
    /// and the first half of 8 of section 4.3): the tetrahedra whose
    /// sphere holds the point, reached without crossing the surface, made
    /// star-shaped as seen from the point, are replaced by the point joined
    /// to the faces around them. `false` if the point lies on the boundary
    /// or can no longer be found.
    fn insert(
        &mut self,
        p: Vec3,
        size: f64,
        near: u32,
        changed: &mut Vec<u32>,
    ) -> Result<bool, Error> {
        // The tetrahedron may have gone into an earlier cavity; then one
        // of those that filled the cavity is near.
        let Some(start) = self.mesh.now_at(near) else {
            return Ok(false);
        };
        let look = self.look();
        let Some(first) = look.locate(p, start) else {
            return Ok(false);
        };
        // The number the point will have: the largest, which decides
        // points on one sphere (section 2.4).
        let number = self.mesh.points.len() as u32;
        // Marks of the tetrahedra looked at: `IN` the cavity, `OUT` of it.
        const IN: u8 = 1;
        const OUT: u8 = 2;
        let mut mark = std::mem::take(&mut self.mark);
        mark.resize(self.mesh.tets.len(), 0);
        let look = self.look();
        let mesh = &*self.mesh;
        let numbered = |v: u32| (mesh.point(v), v);
        // Step 1: the tetrahedra whose sphere holds the point.
        let mut cavity = vec![first];
        let mut looked_at = vec![first];
        mark[first as usize] = IN;
        let mut next = 0;
        while next < cavity.len() {
            let tet = cavity[next];
            next += 1;
            for slot in 0..4 {
                if look.is_wall(tet, slot) {
                    continue;
                }
                let n = mesh.neighbors[tet as usize][slot];
                if mark[n as usize] != 0 {
                    continue;
                }
                looked_at.push(n);
                let [a, b, c, d] = mesh.tets[n as usize].map(numbered);
                if in_sphere(a, b, c, d, (p, number)) == Ordering::Greater {
                    mark[n as usize] = IN;
                    cavity.push(n);
                } else {
                    mark[n as usize] = OUT;
                }
            }
        }
        // Step 2: every face around the cavity must be seen from the point.
        let found = loop {
            let mut faces: Vec<(u32, usize)> = Vec::new();
            let mut hidden: Vec<u32> = Vec::new();
            for &tet in &cavity {
                let mut seen = true;
                for slot in 0..4 {
                    let n = mesh.neighbors[tet as usize][slot];
                    if !look.is_wall(tet, slot) && mark[n as usize] == IN {
                        continue;
                    }
                    let mut corners = mesh.corners(tet);
                    corners[slot] = p;
                    if orient(corners[0], corners[1], corners[2], corners[3]) == Ordering::Greater {
                        faces.push((tet, slot));
                    } else {
                        seen = false;
                    }
                }
                if !seen {
                    hidden.push(tet);
                }
            }
            if hidden.is_empty() {
                break Some(faces);
            }
            // Step 3.
            if hidden.contains(&first) {
                break None;
            }
            // What is left, as far as it is reached from the first.
            for &tet in &cavity {
                mark[tet as usize] = OUT;
            }
            let left: Vec<u32> = cavity;
            const LEFT: u8 = 3;
            for &tet in &left {
                mark[tet as usize] = LEFT;
            }
            for &tet in &hidden {
                mark[tet as usize] = OUT;
            }
            cavity = vec![first];
            mark[first as usize] = IN;
            let mut next = 0;
            while next < cavity.len() {
                let tet = cavity[next];
                next += 1;
                for (slot, &n) in mesh.neighbors[tet as usize].iter().enumerate() {
                    if !look.is_wall(tet, slot) && mark[n as usize] == LEFT {
                        mark[n as usize] = IN;
                        cavity.push(n);
                    }
                }
            }
            for &tet in &left {
                if mark[tet as usize] == LEFT {
                    mark[tet as usize] = OUT;
                }
            }
        };
        for &tet in &looked_at {
            mark[tet as usize] = 0;
        }
        self.mark = mark;
        let Some(faces) = found else {
            return Ok(false);
        };
        // Step 4: the point joined to the faces around the cavity.
        let added = self.mesh.add_point(p);
        debug_assert_eq!(added, number);
        self.size.push(size);
        changed.extend(self.mesh.replace_cavity(&cavity, &faces, number)?);
        Ok(true)
    }

    /// Local reconnection (item 8): first until no point lies inside the
    /// sphere of a neighbor, then until no reconnection raises the
    /// smallest edge weight.
    pub(super) fn reconnect(&mut self, start: Vec<u32>) -> Result<(), Error> {
        let touched = self.reconnect_by(Criterion::Sphere, start)?;
        self.reconnect_by(Criterion::Weight, touched)?;
        Ok(())
    }

    /// Reconnect by one criterion, starting from the given tetrahedra.
    /// Returns every tetrahedron that was looked at and is left.
    fn reconnect_by(&mut self, criterion: Criterion, start: Vec<u32>) -> Result<Vec<u32>, Error> {
        // Most tetrahedra have no face to reconnect. Which ones have is
        // found on all threads first, as the mesh is now; only those are
        // gone through in turn. A tetrahedron made by a reconnection is
        // looked at in turn as well.
        let look = self.look();
        let can = super::parallel::map(&start, self.threads, |&tet| {
            look.mesh.alive[tet as usize]
                && (0..4).any(|slot| look.plan_face(criterion, tet, slot).is_some())
        });
        let mut seen: Vec<u32> = start
            .iter()
            .zip(&can)
            .filter(|&(_, &can)| !can)
            .map(|(&tet, _)| tet)
            .collect();
        let mut stack: Vec<u32> = start
            .iter()
            .zip(&can)
            .filter(|&(_, &can)| can)
            .map(|(&tet, _)| tet)
            .collect();
        stack.reverse();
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
        match self.look().plan_face(criterion, tet, slot) {
            Some((old, new)) => Ok(Some(self.mesh.replace(&old, &new)?)),
            None => Ok(None),
        }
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
