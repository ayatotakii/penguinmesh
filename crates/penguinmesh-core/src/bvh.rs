//! Finding the point of a set of triangles that is nearest to a given
//! point, with a bounding volume hierarchy: a tree of boxes, each holding
//! the triangles of its two children.

use crate::math::{Vec3, dot, sub};

/// Triangles in a leaf of the tree.
const LEAF: usize = 4;

pub struct Bvh {
    nodes: Vec<Node>,
    triangles: Vec<[Vec3; 3]>,
    /// The place of every triangle in the list it was built from.
    ids: Vec<u32>,
}

struct Node {
    min: Vec3,
    max: Vec3,
    /// A leaf holds `triangles[start..start + count]`; an inner node has
    /// `count == 0` and its children at `start` and `start + 1`.
    start: usize,
    count: usize,
}

impl Bvh {
    /// Build the tree. The result depends only on the triangles and their
    /// order.
    pub fn new(triangles: Vec<[Vec3; 3]>) -> Self {
        let ids = (0..triangles.len() as u32).collect();
        let mut bvh = Bvh {
            nodes: Vec::new(),
            triangles,
            ids,
        };
        if !bvh.triangles.is_empty() {
            bvh.nodes.push(Node {
                min: [0.0; 3],
                max: [0.0; 3],
                start: 0,
                count: bvh.triangles.len(),
            });
            bvh.split(0);
        }
        bvh
    }

    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    fn split(&mut self, node: usize) {
        let (start, count) = (self.nodes[node].start, self.nodes[node].count);
        let slice = &self.triangles[start..start + count];
        let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in slice.iter().flatten() {
            for k in 0..3 {
                min[k] = min[k].min(p[k]);
                max[k] = max[k].max(p[k]);
            }
        }
        self.nodes[node].min = min;
        self.nodes[node].max = max;
        if count <= LEAF {
            return;
        }
        // Halve along the longest side of the box, by triangle centers.
        let axis = (0..3)
            .max_by(|&a, &b| {
                (max[a] - min[a])
                    .total_cmp(&(max[b] - min[b]))
                    .then(b.cmp(&a))
            })
            .unwrap();
        let center = |t: &[Vec3; 3]| t[0][axis] + t[1][axis] + t[2][axis];
        // Sorted as pairs, so that the numbers follow their triangles; the
        // sort is stable, so the order is that of the triangles alone.
        let mut pairs: Vec<([Vec3; 3], u32)> = slice
            .iter()
            .copied()
            .zip(self.ids[start..start + count].iter().copied())
            .collect();
        pairs.sort_by(|a, b| center(&a.0).total_cmp(&center(&b.0)));
        for (k, (triangle, id)) in pairs.into_iter().enumerate() {
            self.triangles[start + k] = triangle;
            self.ids[start + k] = id;
        }
        let half = count / 2;
        let children = self.nodes.len();
        for (child_start, child_count) in [(start, half), (start + half, count - half)] {
            self.nodes.push(Node {
                min: [0.0; 3],
                max: [0.0; 3],
                start: child_start,
                count: child_count,
            });
        }
        self.nodes[node].start = children;
        self.nodes[node].count = 0;
        self.split(children);
        self.split(children + 1);
    }

    /// The point of the triangles nearest to `p`, and its distance.
    /// `None` when there are no triangles.
    pub fn nearest(&self, p: Vec3) -> Option<(Vec3, f64)> {
        self.nearest_triangle(p).map(|(q, d, _)| (q, d))
    }

    /// As [`Bvh::nearest`], with the place of the triangle in the list the
    /// tree was built from. Of triangles equally near, the one met first
    /// in the tree is taken, so the answer depends only on the triangles.
    pub fn nearest_triangle(&self, p: Vec3) -> Option<(Vec3, f64, u32)> {
        (self.search(p)).map(|(q, d2, id, _)| (q, d2.sqrt(), id))
    }

    /// The nearest point and its triangle, as [`Bvh::nearest_triangle`]
    /// gives them, with the part of the triangle the point lies on.
    pub fn nearest_part(&self, p: Vec3) -> Option<(Vec3, u32, Region)> {
        self.search(p).map(|(q, _, id, region)| (q, id, region))
    }

    /// The nearest point, the square of its distance, its triangle, and the
    /// part of that it lies on.
    fn search(&self, p: Vec3) -> Option<(Vec3, f64, u32, Region)> {
        let mut best: Option<(Vec3, f64, u32, Region)> = None;
        let mut stack = vec![0usize];
        if self.nodes.is_empty() {
            return None;
        }
        while let Some(i) = stack.pop() {
            let node = &self.nodes[i];
            if best.is_some_and(|(_, d2, _, _)| box_distance2(p, node) >= d2) {
                continue;
            }
            if node.count == 0 {
                // Visit the nearer child first: it is pushed last.
                let (a, b) = (node.start, node.start + 1);
                let (da, db) = (
                    box_distance2(p, &self.nodes[a]),
                    box_distance2(p, &self.nodes[b]),
                );
                if da <= db {
                    stack.extend([b, a]);
                } else {
                    stack.extend([a, b]);
                }
                continue;
            }
            let range = node.start..node.start + node.count;
            for (triangle, &id) in self.triangles[range.clone()].iter().zip(&self.ids[range]) {
                let (q, region) = nearest_with_region(p, triangle);
                let d = sub(p, q);
                let d2 = dot(d, d);
                if best.is_none_or(|(_, best2, _, _)| d2 < best2) {
                    best = Some((q, d2, id, region));
                }
            }
        }
        best
    }
}

impl Bvh {
    /// Visit the triangles in the boxes that `enter` lets in (it is given
    /// the least and the largest corner of a box), with their places in
    /// the list the tree was built from, until `visit` returns true. The
    /// boxes are visited in the order of the tree, so the answer depends
    /// only on the triangles. Returns whether `visit` returned true.
    pub fn any(
        &self,
        enter: impl Fn(Vec3, Vec3) -> bool,
        mut visit: impl FnMut(u32, &[Vec3; 3]) -> bool,
    ) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let node = &self.nodes[i];
            if !enter(node.min, node.max) {
                continue;
            }
            if node.count == 0 {
                stack.extend([node.start + 1, node.start]);
                continue;
            }
            let range = node.start..node.start + node.count;
            for (triangle, &id) in self.triangles[range.clone()].iter().zip(&self.ids[range]) {
                if visit(id, triangle) {
                    return true;
                }
            }
        }
        false
    }
}

fn box_distance2(p: Vec3, node: &Node) -> f64 {
    (0..3)
        .map(|k| {
            let d = (node.min[k] - p[k]).max(p[k] - node.max[k]).max(0.0);
            d * d
        })
        .sum()
}

/// The point of a triangle nearest to `p` (Ericson, Real-Time Collision
/// Detection, 5.1.5): decide by the signs of projections which vertex,
/// edge or the face `p` is nearest to.
pub fn nearest_on_triangle(p: Vec3, triangle: &[Vec3; 3]) -> Vec3 {
    nearest_with_region(p, triangle).0
}

/// The part of a triangle a nearest point lies on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Region {
    /// The corner of this number.
    Corner(usize),
    /// The edge from corner `k` to corner `k + 1` (mod 3), between its ends.
    Edge(usize),
    /// Inside the triangle.
    Face,
}

/// As [`nearest_on_triangle`], with the part of the triangle the point
/// lies on. The part is decided by the same signs that choose the point.
pub fn nearest_with_region(p: Vec3, [a, b, c]: &[Vec3; 3]) -> (Vec3, Region) {
    let (a, b, c) = (*a, *b, *c);
    let along = |from: Vec3, dir: Vec3, t: f64| [0, 1, 2].map(|k| from[k] + t * dir[k]);
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, Region::Corner(0));
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, Region::Corner(1));
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return (along(a, ab, d1 / (d1 - d3)), Region::Edge(0));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, Region::Corner(2));
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return (along(a, ac, d2 / (d2 - d6)), Region::Edge(2));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return (
            along(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))),
            Region::Edge(1),
        );
    }
    let sum = va + vb + vc;
    if sum == 0.0 {
        return (a, Region::Corner(0)); // a triangle without area
    }
    let (v, w) = (vb / sum, vc / sum);
    (
        [0, 1, 2].map(|k| a[k] + v * ab[k] + w * ac[k]),
        Region::Face,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

    #[test]
    fn nearest_point_on_a_triangle() {
        let t = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        assert_eq!(nearest_on_triangle([0.5, 0.5, 3.0], &t), [0.5, 0.5, 0.0]); // face
        assert_eq!(nearest_on_triangle([1.0, -1.0, 0.0], &t), [1.0, 0.0, 0.0]); // edge
        assert_eq!(nearest_on_triangle([-1.0, -1.0, 5.0], &t), [0.0, 0.0, 0.0]); // vertex
        assert_eq!(nearest_on_triangle([2.0, 2.0, 0.0], &t), [1.0, 1.0, 0.0]); // long edge
    }

    // The triangles visited in the boxes that are let in are those of the
    // whole list that can lie in them: none is missed, and the search
    // stops at the first that is wanted.
    #[test]
    fn triangles_are_found_in_the_boxes_let_in() {
        let mesh = cube();
        let triangles: Vec<[Vec3; 3]> =
            (0..mesh.triangles.len()).map(|t| mesh.corners(t)).collect();
        let bvh = Bvh::new(triangles.clone());
        // The boxes that reach below z = 0.25 hold the bottom face.
        let low = |min: Vec3, _: Vec3| min[2] < 0.25;
        let mut seen = Vec::new();
        assert!(!bvh.any(low, |id, _| {
            seen.push(id);
            false
        }));
        let bottom: Vec<u32> = (0..triangles.len() as u32)
            .filter(|&t| triangles[t as usize].iter().all(|p| p[2] == 0.0))
            .collect();
        assert!(bottom.iter().all(|t| seen.contains(t)), "{seen:?}");
        let mut visited = 0;
        assert!(bvh.any(
            |_, _| true,
            |_, triangle| {
                visited += 1;
                triangle.iter().all(|p| p[2] == 1.0)
            }
        ));
        assert!(visited <= triangles.len());
        assert!(!Bvh::new(Vec::new()).any(|_, _| true, |_, _| true));
    }

    #[test]
    fn tree_agrees_with_checking_every_triangle() {
        let mesh = cube();
        let triangles: Vec<[Vec3; 3]> =
            (0..mesh.triangles.len()).map(|t| mesh.corners(t)).collect();
        let bvh = Bvh::new(triangles.clone());
        for i in 0..200 {
            // Points spread inside and around the cube, without randomness.
            let f = |m: f64| (f64::from(i) * m).sin() * 1.5 + 0.5;
            let p = [f(0.37), f(1.13), f(2.71)];
            let brute = triangles
                .iter()
                .map(|t| {
                    let d = sub(p, nearest_on_triangle(p, t));
                    dot(d, d).sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            let (q, distance) = bvh.nearest(p).unwrap();
            assert!((distance - brute).abs() < 1e-12);
            let d = sub(p, q);
            assert!((dot(d, d).sqrt() - distance).abs() < 1e-12);
        }
        assert!(Bvh::new(Vec::new()).nearest([0.0; 3]).is_none());
    }
}
