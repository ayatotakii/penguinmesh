//! Finding, among points that are marked one after another, a marked point
//! near a given place, without looking at every marked point.

use crate::math::Vec3;

/// Points in leaves of at most this many.
const LEAF: usize = 8;

#[derive(Clone, Copy)]
struct Node {
    lo: Vec3,
    hi: Vec3,
    /// The points are `order[start..end]`.
    start: u32,
    end: u32,
    /// The two halves; `0` for a leaf.
    left: u32,
    right: u32,
    parent: u32,
    /// How many of its points are marked.
    marked: u32,
}

/// A k-d tree of fixed points, some of which are marked.
pub(super) struct Marked<'p> {
    points: &'p [Vec3],
    nodes: Vec<Node>,
    order: Vec<u32>,
    /// The leaf of every point.
    leaf: Vec<u32>,
    is_marked: Vec<bool>,
}

/// The distance from `x` to the box `lo`..`hi`, a little less than
/// computed: no point in the box is nearer to `x`, even with the rounding
/// of computing either distance, which is below a few units of the last
/// place.
fn box_distance(x: Vec3, lo: Vec3, hi: Vec3) -> f64 {
    let mut sum = 0.0;
    for k in 0..3 {
        let d = (lo[k] - x[k]).max(x[k] - hi[k]).max(0.0);
        sum += d * d;
    }
    sum.sqrt() * (1.0 - 16.0 * f64::EPSILON)
}

impl<'p> Marked<'p> {
    /// The tree of the points, none marked.
    pub(super) fn new(points: &'p [Vec3]) -> Self {
        let mut tree = Marked {
            points,
            nodes: Vec::new(),
            order: (0..points.len() as u32).collect(),
            leaf: vec![0; points.len()],
            is_marked: vec![false; points.len()],
        };
        if !points.is_empty() {
            tree.build(0, points.len(), 0);
        }
        tree
    }

    fn build(&mut self, start: usize, end: usize, parent: u32) -> u32 {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for &i in &self.order[start..end] {
            let p = self.points[i as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let at = self.nodes.len() as u32;
        self.nodes.push(Node {
            lo,
            hi,
            start: start as u32,
            end: end as u32,
            left: 0,
            right: 0,
            parent,
            marked: 0,
        });
        if end - start > LEAF {
            let axis = (0..3)
                .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])).then(b.cmp(&a)))
                .expect("three axes");
            let middle = (start + end) / 2;
            let points = self.points;
            // Ties are broken by the number of the point, so the tree does
            // not depend on how the sort goes.
            self.order[start..end].select_nth_unstable_by(middle - start, |&i, &j| {
                points[i as usize][axis]
                    .total_cmp(&points[j as usize][axis])
                    .then(i.cmp(&j))
            });
            let left = self.build(start, middle, at);
            let right = self.build(middle, end, at);
            self.nodes[at as usize].left = left;
            self.nodes[at as usize].right = right;
        } else {
            for k in start..end {
                self.leaf[self.order[k] as usize] = at;
            }
        }
        at
    }

    /// Mark a point.
    pub(super) fn mark(&mut self, i: usize) {
        if std::mem::replace(&mut self.is_marked[i], true) {
            return;
        }
        let mut at = self.leaf[i];
        loop {
            self.nodes[at as usize].marked += 1;
            if at == 0 {
                break;
            }
            at = self.nodes[at as usize].parent;
        }
    }

    /// Whether `test` holds for a marked point nearer to `x` than `reach`.
    /// `test` decides: it is asked about every marked point that may be
    /// that near, and about no point that is surely farther.
    pub(super) fn any(&self, x: Vec3, reach: f64, test: impl Fn(usize) -> bool) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let mut stack = [0u32; 128];
        let mut len = 1;
        while len > 0 {
            len -= 1;
            let node = self.nodes[stack[len] as usize];
            if node.marked == 0 || box_distance(x, node.lo, node.hi) >= reach {
                continue;
            }
            if node.left == 0 {
                for &i in &self.order[node.start as usize..node.end as usize] {
                    if self.is_marked[i as usize] && test(i as usize) {
                        return true;
                    }
                }
            } else {
                stack[len] = node.left;
                stack[len + 1] = node.right;
                len += 2;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marked_points_near_a_place_are_found_as_by_looking_at_all() {
        let points: Vec<Vec3> = (0..3000)
            .map(|i| {
                let t = f64::from(i);
                [
                    (t * 0.37).sin() * 2.0,
                    (t * 0.73).cos(),
                    (t * 0.11).sin() * 0.5,
                ]
            })
            .collect();
        let mut tree = Marked::new(&points);
        let mut marked = Vec::new();
        for i in (0..points.len()).step_by(7) {
            tree.mark(i);
            marked.push(i);
        }
        for q in 0..500 {
            let t = f64::from(q);
            let x = [(t * 0.21).cos() * 2.0, (t * 0.5).sin(), 0.0];
            for reach in [0.01, 0.05, 0.3] {
                let near = |i: usize| crate::math::norm(crate::math::sub(points[i], x)) < reach;
                let every = marked.iter().any(|&i| near(i));
                assert_eq!(tree.any(x, reach, near), every);
            }
        }
    }
}
