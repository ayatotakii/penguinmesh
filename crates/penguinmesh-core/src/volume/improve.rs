//! Quality improvement of a volume mesh (theory guide, volume meshing 4.5
//! and 6.2 step 6).

use std::cmp::Ordering;

use super::fill::VolumeStage;
use super::predicates::orient;
use super::recover::removal_options;
use super::refine::{Criterion, Refiner, ordered, quality};
use super::work::WorkMesh;
use crate::Error;
use crate::math::{Vec3, cross, dot, norm, sub};

/// Passes of smoothing and reconnection (section 4.3, item 10).
const PASSES: usize = 3;
/// How often the step of a move is halved before the move is given up.
const HALVINGS: usize = 6;

impl Refiner<'_> {
    /// Whether a point may be moved or removed: the points of the surface
    /// may not.
    fn is_free(&self, v: u32) -> bool {
        v >= self.first_free
    }

    /// The bases of the pyramids the point is the apex of (section 7.3
    /// step P4); empty for any other point.
    fn bases_of(&self, v: u32) -> &[[u32; 4]] {
        self.apex_bases.get(v as usize).map_or(&[], Vec::as_slice)
    }

    /// The tetrahedra at a point. For an apex of pyramids, every one, in
    /// the order of their numbers: the pyramids may part the tetrahedra
    /// around it into pieces that [`WorkMesh::star`], which goes from
    /// tetrahedron to tetrahedron, does not all reach. The mesh keeps them
    /// for the apexes (see [`Refiner::improve`]).
    fn tets_at(&self, v: u32) -> Vec<u32> {
        if self.bases_of(v).is_empty() {
            return self.mesh.star(v);
        }
        self.mesh.followed_tets(v).unwrap_or_else(|| {
            self.mesh
                .live()
                .filter(|&t| self.mesh.tets[t as usize].contains(&v))
                .collect()
        })
    }

    /// The worst quality of the pyramids with the apex `v`, the apex put at
    /// `there`: each pyramid as the four tetrahedra of either diagonal of
    /// its base, measured as the tetrahedra are (section 7.3 step P4).
    /// Infinite for a point that is no apex.
    fn pyramid_quality(&self, v: u32, there: Vec3) -> f64 {
        let mut worst = f64::INFINITY;
        for base in self.bases_of(v) {
            for k in 0..4 {
                // In a fixed order of the corners, as `ordered` has them.
                let mut ids = [base[k], base[(k + 1) % 4], base[(k + 2) % 4], v];
                ids.sort_unstable();
                let mut corners = ids.map(|w| if w == v { there } else { self.mesh.point(w) });
                if super::quality::tet_volume(&corners) < 0.0 {
                    corners.swap(0, 1);
                }
                worst = worst.min(quality(&corners));
            }
        }
        worst
    }

    /// Improve the mesh (section 6.2 step 6): the passes of smoothing and
    /// reconnection, then up to `rounds` rounds over the tetrahedra with a
    /// dihedral angle below `angle` degrees or above 180 less it.
    pub fn improve(&mut self, angle: f64, rounds: usize) -> Result<(), Error> {
        // Smoothing and reconnection, the first pass without smoothing.
        // The passes take about the first half of the stage; after them
        // the progress is the share of the bad tetrahedra that are gone.
        for pass in 0..PASSES {
            self.report(VolumeStage::Improving, 0.5 * pass as f64 / PASSES as f64)?;
            if pass > 0 {
                self.smooth_all();
            }
            let all: Vec<u32> = self.mesh.live().collect();
            self.reconnect(all)?;
        }
        self.improve_bad(angle, rounds, 0.5)
    }

    /// The second half of section 6.2 step 6: up to `rounds` rounds over
    /// the tetrahedra with a dihedral angle below `angle` degrees or above
    /// 180 less it, the worst first, until a round improves none. It is
    /// also what is applied again to a finished mesh ("品質の改善のかけ直
    /// し"). The progress reported goes from `from` to 1.
    pub(super) fn improve_bad(
        &mut self,
        angle: f64,
        rounds: usize,
        from: f64,
    ) -> Result<(), Error> {
        // The tetrahedra at the apexes of pyramids are kept as the mesh
        // changes, for smoothing the apexes.
        let apexes: Vec<u32> = (self.apex_bases.iter().enumerate())
            .filter(|(_, bases)| !bases.is_empty())
            .map(|(v, _)| v as u32)
            .collect();
        if !apexes.is_empty() {
            self.mesh.follow(apexes);
        }
        // The bad tetrahedra, the worst first.
        let bad = angle.to_radians().sin();
        let mut at_first = None;
        for _ in 0..rounds {
            let live: Vec<u32> = self.mesh.live().collect();
            let mesh: &WorkMesh = self.mesh;
            let mut list: Vec<(f64, u32)> = super::parallel::map(&live, self.threads, |&t| {
                (quality(&ordered(mesh, mesh.tets[t as usize])), t)
            })
            .into_iter()
            .filter(|&(q, _)| q < bad)
            .collect();
            list.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let first = *at_first.get_or_insert(list.len().max(1));
            self.report(
                VolumeStage::Improving,
                from + (1.0 - from) * (1.0 - list.len() as f64 / first as f64),
            )?;
            let mut changed = false;
            for (was, tet) in list {
                // Skip what an earlier change has already replaced.
                if !self.mesh.alive[tet as usize] || self.quality_of(tet) != was {
                    continue;
                }
                if self.improve_tet(tet)? {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }

    /// Move every free point towards the mean of the centers of the
    /// tetrahedra around it (section 4.3, item 10): half the way, or a
    /// quarter for a point next to the boundary, and less if a tetrahedron
    /// would turn over.
    fn smooth_all(&mut self) {
        for v in self.first_free..self.mesh.points.len() as u32 {
            let star = self.mesh.star(v);
            if star.is_empty() {
                continue;
            }
            let mut mean = [0.0; 3];
            let mut at_boundary = false;
            for &t in &star {
                let tet = self.mesh.tets[t as usize];
                at_boundary |= tet.iter().any(|&w| !self.is_free(w));
                for c in self.mesh.corners(t) {
                    for k in 0..3 {
                        mean[k] += c[k] / (4.0 * star.len() as f64);
                    }
                }
            }
            let here = self.mesh.point(v);
            let mut step = if at_boundary { 0.25 } else { 0.5 };
            for _ in 0..HALVINGS {
                let there: Vec3 = std::array::from_fn(|k| here[k] + step * (mean[k] - here[k]));
                if self.stays_valid(v, &star, there) {
                    self.mesh.points[v as usize] = there;
                    break;
                }
                step *= 0.5;
            }
        }
    }

    /// Whether every tetrahedron at the point `v` stays positive with the
    /// point at `there`, and, for an apex, every pyramid it is the apex of,
    /// at all four corners of its base (section 7.3 step P4).
    fn stays_valid(&self, v: u32, star: &[u32], there: Vec3) -> bool {
        star.iter().all(|&t| {
            let tet = self.mesh.tets[t as usize];
            let [a, b, c, d] = tet.map(|w| if w == v { there } else { self.mesh.point(w) });
            orient(a, b, c, d) == Ordering::Greater
        }) && self.bases_of(v).iter().all(|base| {
            let q = base.map(|w| self.mesh.point(w));
            (0..4).all(|k| orient(q[k], q[(k + 1) % 4], q[(k + 2) % 4], there) == Ordering::Greater)
        })
    }

    fn quality_of(&self, tet: u32) -> f64 {
        quality(&self.ordered(self.mesh.tets[tet as usize]))
    }

    fn worst(&self, tets: &[u32]) -> f64 {
        tets.iter()
            .map(|&t| self.quality_of(t))
            .fold(f64::INFINITY, f64::min)
    }

    /// Try the operations on one bad tetrahedron, in turn, until one makes
    /// the worst tetrahedron it touches better (section 4.5).
    fn improve_tet(&mut self, tet: u32) -> Result<bool, Error> {
        let t = self.mesh.tets[tet as usize];
        for v in t {
            if self.is_free(v) && self.smooth_point(v) {
                return Ok(true);
            }
        }
        for i in 0..4 {
            for j in i + 1..4 {
                if self.remove_edge_for_quality(t[i], t[j])? {
                    return Ok(true);
                }
            }
        }
        for slot in 0..4 {
            if self
                .reconnect_face(Criterion::Quality, tet, slot)?
                .is_some()
            {
                return Ok(true);
            }
        }
        for i in 0..4 {
            for j in i + 1..4 {
                if self.collapse_edge(t[i], t[j])? || self.collapse_edge(t[j], t[i])? {
                    return Ok(true);
                }
            }
        }
        for i in 0..4 {
            for j in i + 1..4 {
                if self.split_edge(t[i], t[j])? {
                    return Ok(true);
                }
            }
        }
        // Last, apexes of pyramids: moving them first would spend the
        // shape of pyramids where the other operations suffice (section
        // 7.3 step P4).
        for v in t {
            if !self.bases_of(v).is_empty() && self.smooth_point(v) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Move a free point, or an apex of pyramids, so that the worst
    /// tetrahedron or pyramid at it gets better: away from the face
    /// opposite it in that tetrahedron, or towards the middle of the points
    /// around it, by the step that helps most.
    fn smooth_point(&mut self, v: u32) -> bool {
        let star = self.tets_at(v);
        if star.is_empty() {
            return false;
        }
        let here = self.mesh.point(v);
        // For an apex, its pyramids count too.
        let before = self.worst(&star).min(self.pyramid_quality(v, here));
        let (mut best, mut best_at) = (before, here);
        for _ in 0..4 {
            // The worst tetrahedron at the point, as things are.
            let from = best_at;
            let at = |t: u32, p: Vec3| {
                self.mesh.tets[t as usize].map(|w| if w == v { p } else { self.mesh.point(w) })
            };
            let worst = star
                .iter()
                .copied()
                .min_by(|&a, &b| {
                    quality(&at(a, from))
                        .total_cmp(&quality(&at(b, from)))
                        .then(a.cmp(&b))
                })
                .expect("a tetrahedron at the point");
            let corners = at(worst, from);
            let slot = self.mesh.tets[worst as usize]
                .iter()
                .position(|&w| w == v)
                .expect("the point");
            let face: Vec<Vec3> = (0..4).filter(|&k| k != slot).map(|k| corners[k]).collect();
            let mut away = cross(sub(face[1], face[0]), sub(face[2], face[0]));
            if dot(away, sub(from, face[0])) < 0.0 {
                away = away.map(|x| -x);
            }
            let length = norm(away);
            let reach = self.size[v as usize];
            let mut middle = [0.0; 3];
            let mut count = 0.0;
            for &t in &star {
                for w in self.mesh.tets[t as usize] {
                    if w != v {
                        let p = self.mesh.point(w);
                        for k in 0..3 {
                            middle[k] += p[k];
                        }
                        count += 1.0;
                    }
                }
            }
            let mut directions = vec![std::array::from_fn(|k| middle[k] / count - from[k])];
            if length > 0.0 {
                directions.push(away.map(|x| x / length * reach));
            }
            let mut moved = false;
            for direction in directions {
                let mut step = 1.0;
                for _ in 0..HALVINGS {
                    let there: Vec3 = std::array::from_fn(|k| from[k] + step * direction[k]);
                    if self.stays_valid(v, &star, there) {
                        let q = star
                            .iter()
                            .map(|&t| quality(&at(t, there)))
                            .fold(f64::INFINITY, f64::min)
                            .min(self.pyramid_quality(v, there));
                        if q > best {
                            best = q;
                            best_at = there;
                            moved = true;
                        }
                    }
                    step *= 0.5;
                }
            }
            if !moved {
                break;
            }
        }
        if best > before {
            self.mesh.points[v as usize] = best_at;
            true
        } else {
            false
        }
    }

    /// Remove an edge by the triangulation of the points around it that
    /// leaves the best worst tetrahedron, if that is better than now.
    fn remove_edge_for_quality(&mut self, u: u32, v: u32) -> Result<bool, Error> {
        if self.surface.has_edge(u, v) {
            return Ok(false);
        }
        let Some((old, options)) = removal_options(self.mesh, u, v) else {
            return Ok(false);
        };
        let before = self.worst(&old);
        let mut best: Option<(f64, &Vec<[u32; 4]>)> = None;
        for new in &options {
            let q = new
                .iter()
                .map(|t| quality(&self.ordered(*t)))
                .fold(f64::INFINITY, f64::min);
            if q > before && best.is_none_or(|(b, _)| q > b) {
                best = Some((q, new));
            }
        }
        match best {
            Some((_, new)) => {
                self.mesh.replace(&old, new)?;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Remove the free point `u` by moving it onto its neighbor `v`, if
    /// the tetrahedra that stay are valid and their worst is better than
    /// the worst now.
    fn collapse_edge(&mut self, u: u32, v: u32) -> Result<bool, Error> {
        if !self.is_free(u) {
            return Ok(false);
        }
        let star = self.mesh.star(u);
        let before = self.worst(&star);
        let target = self.mesh.point(v);
        let mut new = Vec::new();
        for &t in &star {
            let tet = self.mesh.tets[t as usize];
            if tet.contains(&v) {
                continue;
            }
            let moved = tet.map(|w| if w == u { v } else { w });
            let [a, b, c, d] = tet.map(|w| if w == u { target } else { self.mesh.point(w) });
            if orient(a, b, c, d) != Ordering::Greater || quality(&[a, b, c, d]) <= before {
                return Ok(false);
            }
            new.push(moved);
        }
        if new.is_empty() {
            return Ok(false);
        }
        // The tetrahedra with both points go; the others close the gap.
        self.mesh.replace(&star, &new)?;
        Ok(true)
    }

    /// Divide an edge inside the region at its middle and move the new
    /// point to where it helps; keep that if the worst tetrahedron is
    /// better than before.
    fn split_edge(&mut self, u: u32, v: u32) -> Result<bool, Error> {
        if self.surface.has_edge(u, v) {
            return Ok(false);
        }
        let Some((_, ring)) = self.mesh.ring(u, v) else {
            return Ok(false);
        };
        let before = self.worst(&ring);
        let (pu, pv) = (self.mesh.point(u), self.mesh.point(v));
        let middle: Vec3 = std::array::from_fn(|k| 0.5 * (pu[k] + pv[k]));
        let before_tets: Vec<[u32; 4]> = ring.iter().map(|&t| self.mesh.tets[t as usize]).collect();
        // Where the new point starts: at the middle of the edge. The middle,
        // as it is rounded, can lie in the plane of a face of a flat
        // tetrahedron or beyond it, so that a tetrahedron made with it
        // would not be positive: the point then starts towards the middle
        // of the points around the edge, by a step that is halved until
        // all are positive (theory guide, volume meshing 6.2 step 6).
        let positive_at = |p: Vec3| {
            before_tets.iter().all(|tet| {
                [u, v].iter().all(|&end| {
                    let [a, b, c, d] = tet.map(|w| if w == end { p } else { self.mesh.point(w) });
                    orient(a, b, c, d) == Ordering::Greater
                })
            })
        };
        let start = if positive_at(middle) {
            middle
        } else {
            let around: Vec<Vec3> = (before_tets.iter().flatten())
                .filter(|&&w| w != u && w != v)
                .map(|&w| self.mesh.point(w))
                .collect();
            let towards: Vec3 = std::array::from_fn(|k| {
                around.iter().map(|p| p[k]).sum::<f64>() / around.len() as f64 - middle[k]
            });
            let found = (0..HALVINGS)
                .map(|n| {
                    let step = 0.5f64.powi(n as i32);
                    std::array::from_fn(|k| middle[k] + step * towards[k])
                })
                .find(|&p| positive_at(p));
            let Some(found) = found else {
                return Ok(false);
            };
            found
        };
        let number = self.mesh.add_point(start);
        self.size.push(self.field.at(start));
        let mut new = Vec::new();
        for tet in &before_tets {
            new.push(tet.map(|w| if w == u { number } else { w }));
            new.push(tet.map(|w| if w == v { number } else { w }));
        }
        let ids = self.mesh.replace(&ring, &new)?;
        self.smooth_point(number);
        if self.worst(&self.mesh.star(number)) > before {
            return Ok(true);
        }
        // Not better: put the tetrahedra back. The point stays unused.
        self.mesh.points[number as usize] = start;
        self.mesh.replace(&ids, &before_tets)?;
        Ok(false)
    }
}
