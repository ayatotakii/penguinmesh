//! The mesh while it is being changed, and the operations on its
//! connectivity: splitting, collapsing and flipping edges (guide 4.4).

use std::collections::BTreeSet;

use crate::TriMesh;
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::quality::normals_sign;
use std::cmp::Ordering;

/// The cosine of `θ_f`, 60 degrees: a flip or a collapse turns no triangle
/// further than this (guide 6.2, step 1, "turns a lot", and step 2, "the
/// condition on the direction of triangles").
pub(super) const FLIP_MIN_COS: f64 = 0.5;
pub(super) type EdgeKey = (u32, u32);
pub(super) fn key(a: u32, b: u32) -> EdgeKey {
    (a.min(b), a.max(b))
}
pub(super) fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub(super) fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub(super) fn midpoint(a: Vec3, b: Vec3) -> Vec3 {
    scale(add(a, b), 0.5)
}
pub(super) fn distance(a: Vec3, b: Vec3) -> f64 {
    norm(sub(a, b))
}
/// Normal of a triangle with the length of twice its area.
pub(super) fn area_normal([a, b, c]: [Vec3; 3]) -> Vec3 {
    cross(sub(b, a), sub(c, a))
}
/// Whether a triangle has no area, its corners on one line, decided
/// exactly (guide 6.2, "geometric decisions").
pub(super) fn flat(corners: [Vec3; 3]) -> bool {
    normals_sign(corners, corners) == Ordering::Equal
}
/// Whether a triangle with corners `before` that comes to have corners
/// `after` still faces the same way and has area, decided exactly (guide
/// 6.2: "turns over", and "geometric decisions").
pub(super) fn same_side(before: [Vec3; 3], after: [Vec3; 3]) -> bool {
    !flat(after) && (flat(before) || normals_sign(before, after) == Ordering::Greater)
}
/// The mesh being changed: triangles with the list of triangles at every
/// point, so that the neighborhood of an edge or a point is found quickly.
pub(super) struct Work {
    pub(super) points: Vec<Vec3>,
    pub(super) triangles: Vec<[u32; 3]>,
    pub(super) alive: Vec<bool>,
    pub(super) patch: Vec<u32>,
    /// Triangles at each point, ascending.
    pub(super) around: Vec<Vec<u32>>,
    /// Points that must not move or disappear (guide 6.2, step 1).
    pub(super) fixed: Vec<bool>,
    /// Points on the border of the surface, where it ends.
    pub(super) open: Vec<bool>,
    /// Edges that must not be split, collapsed or flipped.
    pub(super) constrained: BTreeSet<EdgeKey>,
}
impl Work {
    pub(super) fn new(mesh: &TriMesh, triangle_patch: &[u32]) -> Self {
        let mut work = Work {
            points: mesh.points.clone(),
            triangles: Vec::new(),
            alive: Vec::new(),
            patch: Vec::new(),
            around: vec![Vec::new(); mesh.points.len()],
            fixed: vec![false; mesh.points.len()],
            open: vec![false; mesh.points.len()],
            constrained: BTreeSet::new(),
        };
        for (triangle, &patch) in mesh.triangles.iter().zip(triangle_patch) {
            work.add_triangle(*triangle, patch);
        }
        work
    }

    pub(super) fn corners(&self, t: u32) -> [Vec3; 3] {
        self.triangles[t as usize].map(|v| self.points[v as usize])
    }

    pub(super) fn with_point(&self, t: u32, v: u32, position: Vec3) -> [Vec3; 3] {
        self.triangles[t as usize].map(|w| {
            if w == v {
                position
            } else {
                self.points[w as usize]
            }
        })
    }

    pub(super) fn add_triangle(&mut self, triangle: [u32; 3], patch: u32) -> u32 {
        let t = self.triangles.len() as u32;
        self.triangles.push(triangle);
        self.alive.push(true);
        self.patch.push(patch);
        for v in triangle {
            self.around[v as usize].push(t); // `t` is the largest so far
        }
        t
    }

    pub(super) fn remove_triangle(&mut self, t: u32) {
        self.alive[t as usize] = false;
        for v in self.triangles[t as usize] {
            self.around[v as usize].retain(|&other| other != t);
        }
    }

    pub(super) fn replace_point(&mut self, t: u32, from: u32, to: u32) {
        for v in &mut self.triangles[t as usize] {
            if *v == from {
                *v = to;
            }
        }
        self.around[from as usize].retain(|&other| other != t);
        let list = &mut self.around[to as usize];
        let at = list.partition_point(|&other| other < t);
        list.insert(at, t);
    }

    pub(super) fn add_point(&mut self, position: Vec3) -> u32 {
        self.points.push(position);
        self.around.push(Vec::new());
        self.fixed.push(false);
        self.open.push(false);
        self.points.len() as u32 - 1
    }

    /// Triangles that have the edge between `a` and `b`, ascending.
    pub(super) fn edge_triangles(&self, a: u32, b: u32) -> Vec<u32> {
        self.around[a as usize]
            .iter()
            .copied()
            .filter(|&t| self.triangles[t as usize].contains(&b))
            .collect()
    }

    /// The point of triangle `t` that is neither `a` nor `b`.
    pub(super) fn third(&self, t: u32, a: u32, b: u32) -> u32 {
        *self.triangles[t as usize]
            .iter()
            .find(|&&v| v != a && v != b)
            .expect("a triangle has three different points")
    }

    /// Points joined to `v` by an edge, ascending.
    pub(super) fn neighbors(&self, v: u32) -> Vec<u32> {
        let mut points: Vec<u32> = self.around[v as usize]
            .iter()
            .flat_map(|&t| self.triangles[t as usize])
            .filter(|&w| w != v)
            .collect();
        points.sort_unstable();
        points.dedup();
        points
    }

    /// Number of edges at `v`. Around a closed point there are as many
    /// edges as triangles; at the border of the surface there is one more.
    pub(super) fn valence(&self, v: u32) -> usize {
        self.around[v as usize].len() + usize::from(self.open[v as usize])
    }

    pub(super) fn length(&self, a: u32, b: u32) -> f64 {
        distance(self.points[a as usize], self.points[b as usize])
    }

    /// Split the edge between `a` and `b` at `position` (guide 4.4,
    /// operation 1). Returns the new point.
    pub(super) fn split(&mut self, a: u32, b: u32, position: Vec3) -> u32 {
        let m = self.add_point(position);
        for t in self.edge_triangles(a, b) {
            let mut other = self.triangles[t as usize];
            for v in &mut other {
                if *v == a {
                    *v = m;
                }
            }
            self.replace_point(t, b, m); // (a, m, c)
            self.add_triangle(other, self.patch[t as usize]); // (m, b, c)
        }
        if self.constrained.remove(&key(a, b)) {
            self.constrained.insert(key(a, m));
            self.constrained.insert(key(m, b));
        }
        m
    }

    /// Whether collapsing the edge between `gone` and `kept` keeps the
    /// connectivity of the mesh (guide 4.4, operation 2): the points next to
    /// both ends are exactly the points opposite the edge.
    pub(super) fn stays_connected(&self, gone: u32, kept: u32) -> bool {
        let shared = self.edge_triangles(gone, kept);
        if shared.is_empty() {
            return false;
        }
        let mut opposite: Vec<u32> = shared.iter().map(|&t| self.third(t, gone, kept)).collect();
        opposite.sort_unstable();
        let (near_gone, near_kept) = (self.neighbors(gone), self.neighbors(kept));
        let common: Vec<u32> = near_gone
            .iter()
            .copied()
            .filter(|v| near_kept.binary_search(v).is_ok())
            .collect();
        common == opposite
    }

    /// Whether step 1 may collapse the edge by moving `gone` onto `kept`
    /// (guide 6.2, step 1, "the conditions of the collapses and the flips"):
    /// the connectivity stays, no triangle turns over, and none turns by
    /// `θ_f` or more: a turn of just under a right angle is not turning
    /// over, but later moves can fold such a triangle back onto its
    /// neighbors.
    pub(super) fn can_collapse(&self, gone: u32, kept: u32) -> bool {
        let target = self.points[kept as usize];
        self.stays_connected(gone, kept)
            && self.around[gone as usize]
                .iter()
                .filter(|&&t| !self.triangles[t as usize].contains(&kept))
                .all(|&t| {
                    let (before, after) = (self.corners(t), self.with_point(t, gone, target));
                    let (n, m) = (area_normal(before), area_normal(after));
                    same_side(before, after) && dot(n, m) > FLIP_MIN_COS * norm(n) * norm(m)
                })
    }

    /// Collapse the edge by moving `gone` onto `kept` (guide 4.4,
    /// operation 2). The caller checks first that the mesh stays valid.
    pub(super) fn collapse(&mut self, gone: u32, kept: u32) {
        for x in self.neighbors(gone) {
            if self.constrained.remove(&key(gone, x)) && x != kept {
                self.constrained.insert(key(kept, x));
            }
        }
        for t in self.edge_triangles(gone, kept) {
            self.remove_triangle(t);
        }
        for t in self.around[gone as usize].clone() {
            self.replace_point(t, gone, kept);
        }
    }

    /// The two triangles on the edge from `a` to `b` and the points
    /// opposite it, as `(t0, t1, c, d)`: `t0` is `(a, b, c)` and `t1` is
    /// `(b, a, d)` in the order of their points. `None` unless the edge has
    /// exactly two triangles that agree in orientation.
    pub(super) fn wings(&self, a: u32, b: u32) -> Option<(u32, u32, u32, u32)> {
        let &[first, second] = self.edge_triangles(a, b).as_slice() else {
            return None;
        };
        let runs_ab = |t: u32| {
            let tri = self.triangles[t as usize];
            (0..3).any(|i| tri[i] == a && tri[(i + 1) % 3] == b)
        };
        let (t0, t1) = match (runs_ab(first), runs_ab(second)) {
            (true, false) => (first, second),
            (false, true) => (second, first),
            _ => return None,
        };
        Some((t0, t1, self.third(t0, a, b), self.third(t1, a, b)))
    }

    /// Replace the edge between `a` and `b` by the edge between the two
    /// points opposite it (guide 4.4, operation 3), if the new edge does not
    /// exist yet, the triangles are of one patch, and `allows`, given the
    /// two triangles and the corners of the two that replace them, says so.
    /// Returns whether the edge was flipped.
    pub(super) fn flip_if(
        &mut self,
        a: u32,
        b: u32,
        allows: impl Fn(&Self, [u32; 2], [[u32; 3]; 2]) -> bool,
    ) -> bool {
        let Some((t0, t1, c, d)) = self.wings(a, b) else {
            return false;
        };
        if c == d
            || self.patch[t0 as usize] != self.patch[t1 as usize]
            || !self.edge_triangles(c, d).is_empty()
            || !allows(self, [t0, t1], [[a, d, c], [d, b, c]])
        {
            return false;
        }
        // (a, b, c) becomes (a, d, c); (b, a, d) becomes (d, b, c).
        self.replace_point(t0, b, d);
        self.replace_point(t1, a, c);
        true
    }

    /// Flip an edge in step 1, if the new triangles have area and are within
    /// `θ_f` of both old ones (guide 6.2, step 1, "the conditions of the
    /// collapses and the flips"). Returns whether the edge was flipped.
    pub(super) fn flip(&mut self, a: u32, b: u32) -> bool {
        self.flip_if(a, b, |work, old, new| {
            let old = old.map(|t| area_normal(work.corners(t)));
            let new = new.map(|t| t.map(|v| work.points[v as usize]));
            let faces = |n: Vec3, m: Vec3| dot(n, m) > FLIP_MIN_COS * norm(n) * norm(m);
            new.into_iter()
                .all(|c| !flat(c) && old.iter().all(|&m| faces(area_normal(c), m)))
        })
    }

    /// Edges that may be changed, each once, in the order of the
    /// triangles they are found in.
    pub(super) fn free_edges(&self) -> Vec<EdgeKey> {
        let mut edges = Vec::new();
        for t in 0..self.triangles.len() as u32 {
            if !self.alive[t as usize] {
                continue;
            }
            let [a, b, c] = self.triangles[t as usize];
            for (v, w) in [(a, b), (b, c), (c, a)] {
                // Only an edge between fixed points can be constrained. An
                // edge is listed by the first of its triangles.
                let constrained = self.fixed[v as usize]
                    && self.fixed[w as usize]
                    && self.constrained.contains(&key(v, w));
                let first = self.around[v as usize]
                    .iter()
                    .find(|&&other| self.triangles[other as usize].contains(&w));
                if !constrained && first == Some(&t) {
                    edges.push(key(v, w));
                }
            }
        }
        edges
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Guide 6.2, "geometric decisions": whether a triangle turns over or
    // loses its area is decided exactly. The triangles of p, (12, 12) and
    // (24, 24), with p a few units of the last place from (0.5, 0.5), are
    // nearly on one line: rounding gives the wrong sign for some of them
    // (Kettner et al., "Classroom examples of robustness problems in
    // geometric computations", 2008).
    #[test]
    fn turning_over_is_decided_exactly() {
        let before = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let unit = 2f64.powi(-53);
        let coord = |p: Vec3| robust::Coord { x: p[0], y: p[1] };
        let mut wrong_in_floating_point = 0;
        for i in 0..64 {
            for j in 0..64 {
                let p = [0.5 + f64::from(i) * unit, 0.5 + f64::from(j) * unit, 0.0];
                let after = [p, [12.0, 12.0, 0.0], [24.0, 24.0, 0.0]];
                let exact = robust::orient2d(coord(after[0]), coord(after[1]), coord(after[2]));
                // Positive when the corners go around counterclockwise, as
                // those of `before` do.
                let same = exact > 0.0;
                assert_eq!(same_side(before, after), same, "{i} {j}");
                assert_eq!(flat(after), exact == 0.0, "{i} {j}");
                let rounded = area_normal(after)[2];
                if (rounded > 0.0) != same || (rounded == 0.0) != (exact == 0.0) {
                    wrong_in_floating_point += 1;
                }
            }
        }
        assert!(wrong_in_floating_point > 0);
    }
}
