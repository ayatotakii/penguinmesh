//! Cutting a surface at a plane across an axis, of which one side stays.
//!
//! The plane is `x`, `y` or `z` equal to a value. A point is on a side of
//! it or in it as its coordinate compares with the value, without any
//! tolerance, and the points made where edges cross the plane have exactly
//! that value: the border the cut leaves lies in the plane, and a face that
//! closes it shares its points.

use std::collections::BTreeMap;

use crate::TriMesh;
use crate::math::Vec3;
use crate::ridge::Edge;

/// A plane across an axis, and the side of it that stays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cut {
    /// 0, 1 or 2 for x, y or z.
    pub axis: usize,
    /// The coordinate of the plane along the axis.
    pub at: f64,
    /// Whether the side with the larger coordinates stays.
    pub keep_above: bool,
}

impl Cut {
    /// 1 for a point on the side that stays, -1 on the side that goes,
    /// 0 in the plane.
    fn side(&self, p: Vec3) -> i8 {
        let above = match p[self.axis].partial_cmp(&self.at) {
            Some(std::cmp::Ordering::Greater) => 1,
            Some(std::cmp::Ordering::Less) => -1,
            _ => 0,
        };
        if self.keep_above { above } else { -above }
    }

    /// Whether a point lies on the side that goes.
    pub fn cuts_away(&self, p: Vec3) -> bool {
        self.side(p) < 0
    }

    /// Where the edge between two points on different sides crosses the
    /// plane. It is worked out from the end with the smaller coordinate
    /// along the axis, so that it is the same for both directions of the
    /// edge, and for an edge that two surfaces have with points of the same
    /// coordinates: parts that are joined along the edge stay joined at the
    /// point made on it.
    fn crossing(&self, a: Vec3, b: Vec3) -> Vec3 {
        let (a, b) = if a[self.axis] <= b[self.axis] {
            (a, b)
        } else {
            (b, a)
        };
        let t = (self.at - a[self.axis]) / (b[self.axis] - a[self.axis]);
        std::array::from_fn(|k| {
            if k == self.axis {
                self.at
            } else {
                (a[k] + t * (b[k] - a[k])).clamp(a[k].min(b[k]), a[k].max(b[k]))
            }
        })
    }
}

/// What a cut leaves of a surface.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CutSurface {
    pub mesh: TriMesh,
    /// For every point of the surface that was cut, its number in `mesh`
    /// if it is left.
    pub point: Vec<Option<u32>>,
    /// The points of `mesh` made where edges cross the plane, by the edge
    /// of the surface that was cut.
    pub crossings: BTreeMap<Edge, u32>,
    /// For every triangle of `mesh`, the triangle it is, or is a piece of.
    pub from: Vec<u32>,
    /// For every triangle of the surface that was cut, whether it is left
    /// whole.
    pub whole: Vec<bool>,
}

impl CutSurface {
    /// Whether nothing was cut off: the surface is all on the side that
    /// stays.
    pub fn is_untouched(&self) -> bool {
        self.whole.iter().all(|&whole| whole)
    }

    /// The edge of `mesh` that is left of an edge of the surface that was
    /// cut, the same way round: the edge itself, or the piece of it on the
    /// side that stays.
    pub fn edge(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = (a.min(b), a.max(b));
        let end = |v: u32| self.point[v as usize].or(self.crossings.get(&key).copied());
        let (a, b) = (end(a)?, end(b)?);
        (a != b).then_some((a, b))
    }
}

/// Cut `mesh` at the plane of `cut`. A triangle with corners on both sides
/// is cut along the plane and its piece on the side that stays is left, as
/// one triangle or two; a triangle with no corner on the side that stays is
/// left out, and one with no corner on the other side is left whole, also
/// one that lies in the plane. Triangles keep the way they go round. The
/// points left come first, in their order, then the points made in the
/// plane.
pub fn cut(mesh: &TriMesh, cut: &Cut) -> CutSurface {
    let side: Vec<i8> = mesh.points.iter().map(|&p| cut.side(p)).collect();
    let stays = |t: &[u32; 3]| t.iter().any(|&v| side[v as usize] > 0);
    let goes = |t: &[u32; 3]| t.iter().any(|&v| side[v as usize] < 0);
    // The points that are left: those of the triangles left whole or in
    // part, on the side that stays or in the plane.
    let mut used = vec![false; mesh.points.len()];
    for t in &mesh.triangles {
        if stays(t) || !goes(t) {
            for &v in t {
                used[v as usize] |= side[v as usize] >= 0;
            }
        }
    }
    let mut out = CutSurface {
        point: vec![None; mesh.points.len()],
        whole: vec![false; mesh.triangles.len()],
        ..CutSurface::default()
    };
    for (v, &p) in mesh.points.iter().enumerate() {
        if used[v] {
            out.point[v] = Some(out.mesh.points.len() as u32);
            out.mesh.points.push(p);
        }
    }
    for (t, corners) in mesh.triangles.iter().enumerate() {
        if !goes(corners) {
            out.whole[t] = true;
            out.mesh
                .triangles
                .push(corners.map(|v| out.point[v as usize].expect("the point is left")));
            out.from.push(t as u32);
            continue;
        }
        if !stays(corners) {
            continue;
        }
        // Round the triangle: the corners that stay, and a point where an
        // edge crosses the plane.
        let mut piece: Vec<u32> = Vec::with_capacity(4);
        for k in 0..3 {
            let (a, b) = (corners[k], corners[(k + 1) % 3]);
            if side[a as usize] >= 0 {
                piece.push(out.point[a as usize].expect("the point is left"));
            }
            if side[a as usize] * side[b as usize] < 0 {
                let key = (a.min(b), a.max(b));
                let made = out.mesh.points.len() as u32;
                let at = *out.crossings.entry(key).or_insert(made);
                if at == made {
                    let (low, high) = (mesh.points[key.0 as usize], mesh.points[key.1 as usize]);
                    out.mesh.points.push(cut.crossing(low, high));
                }
                piece.push(at);
            }
        }
        let p = |v: u32| out.mesh.points[v as usize];
        let length = |a: u32, b: u32| {
            let d: Vec3 = std::array::from_fn(|k| p(a)[k] - p(b)[k]);
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        };
        match piece[..] {
            [a, b, c] => out.mesh.triangles.push([a, b, c]),
            // Along the shorter diagonal.
            [a, b, c, d] if length(a, c) <= length(b, d) => {
                out.mesh.triangles.extend([[a, b, c], [a, c, d]]);
            }
            [a, b, c, d] => out.mesh.triangles.extend([[a, b, d], [b, c, d]]),
            _ => unreachable!("a triangle cut by a plane leaves three or four corners"),
        }
        out.from.resize(out.mesh.triangles.len(), t as u32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::box_surface;
    use crate::topology::analyze_topology;

    fn area(mesh: &TriMesh) -> f64 {
        (0..mesh.triangles.len())
            .map(|t| {
                let [a, b, c] = mesh.corners(t);
                let (u, v): (Vec3, Vec3) = (
                    std::array::from_fn(|k| b[k] - a[k]),
                    std::array::from_fn(|k| c[k] - a[k]),
                );
                let n = crate::math::cross(u, v);
                0.5 * crate::math::norm(n)
            })
            .sum()
    }

    // A box cut in half: the half that stays is open in the plane, with a
    // border of points exactly in it, and its triangles go round as before.
    #[test]
    fn a_box_is_cut_in_half() {
        let mesh = box_surface([-1.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();
        for keep_above in [true, false] {
            let half = cut(
                &mesh,
                &Cut {
                    axis: 0,
                    at: 0.25,
                    keep_above,
                },
            );
            let topology = analyze_topology(&half.mesh, 30.0);
            assert_eq!(topology.nonmanifold_edges, 0);
            assert_eq!(topology.misoriented_edges, 0);
            assert_eq!(topology.degenerate_triangles, 0);
            assert!(topology.boundary_edges >= 4);
            let width = if keep_above { 0.75 } else { 1.25 };
            assert!((area(&half.mesh) - (4.0 * width + 1.0)).abs() < 1e-12);
            let range = |points: &[Vec3]| {
                let x = points.iter().map(|p| p[0]);
                (
                    x.clone().fold(f64::INFINITY, f64::min),
                    x.fold(f64::NEG_INFINITY, f64::max),
                )
            };
            let expected = if keep_above {
                (0.25, 1.0)
            } else {
                (-1.0, 0.25)
            };
            assert_eq!(range(&half.mesh.points), expected);
            // The border lies in the plane.
            for sides in crate::topology::sorted_sides(&half.mesh)
                .chunk_by(|x, y| (x.0, x.1) == (y.0, y.1))
                .filter(|sides| sides.len() == 1)
            {
                for v in [sides[0].0, sides[0].1] {
                    assert_eq!(half.mesh.points[v as usize][0], 0.25);
                }
            }
            assert_eq!(half.from.len(), half.mesh.triangles.len());
            assert!(!half.is_untouched());
        }
    }

    // A plane through points of the surface cuts nothing in two there, and
    // a plane beside the surface leaves all of it or nothing.
    #[test]
    fn a_plane_through_points_or_beside_the_surface() {
        let mesh = box_surface([0.0; 3], [1.0; 3]).unwrap();
        let at = |at: f64, keep_above: bool| Cut {
            axis: 2,
            at,
            keep_above,
        };
        // In the bottom of the box: all of it stays above, with the bottom.
        let all = cut(&mesh, &at(0.0, true));
        assert!(all.is_untouched());
        assert_eq!(all.mesh, mesh);
        // Below it, the bottom alone stays, which lies in the plane.
        let bottom = cut(&mesh, &at(0.0, false));
        assert_eq!(bottom.mesh.triangles.len(), 2);
        assert!(bottom.crossings.is_empty());
        assert!(cut(&mesh, &at(-1.0, false)).mesh.triangles.is_empty());
        assert!(cut(&mesh, &at(2.0, false)).is_untouched());
    }

    // The edges of the surface that was cut are followed into what is
    // left.
    #[test]
    fn edges_are_followed_across_a_cut() {
        let mesh = TriMesh {
            points: vec![[0.0; 3], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            triangles: vec![[0, 1, 2]],
        };
        let left = cut(
            &mesh,
            &Cut {
                axis: 0,
                at: 0.5,
                keep_above: false,
            },
        );
        assert_eq!(left.mesh.triangles.len(), 2);
        let (a, b) = left.edge(0, 1).unwrap();
        assert_eq!(left.mesh.points[a as usize], [0.0; 3]);
        assert_eq!(left.mesh.points[b as usize], [0.5, 0.0, 0.0]);
        assert_eq!(left.edge(1, 0), Some((b, a)));
        assert_eq!(left.edge(0, 2), Some((0, 1)));
        // The edge from 1 to 2 crosses the plane once; its end 2 stays.
        let (c, d) = left.edge(1, 2).unwrap();
        assert_eq!(left.mesh.points[c as usize], [0.5, 1.5, 0.0]);
        assert_eq!(left.mesh.points[d as usize], [0.0, 2.0, 0.0]);
    }

    // An edge that two surfaces have, with their points in another order,
    // is cut at the same point in both, to the last bit.
    #[test]
    fn an_edge_is_cut_at_the_same_point_whichever_way_it_goes() {
        let (p, q, r) = ([0.1, 0.3, 0.7], [1.3, -0.9, 0.2], [0.4, 2.0, -0.6]);
        let plane = Cut {
            axis: 0,
            at: 0.37,
            keep_above: true,
        };
        let made = |points: Vec<Vec3>| {
            let mesh = TriMesh {
                points,
                triangles: vec![[0, 1, 2]],
            };
            let left = cut(&mesh, &plane);
            let mut made = left.mesh.points[left.point.iter().flatten().count()..].to_vec();
            made.sort_by(|x, y| x.partial_cmp(y).unwrap());
            made
        };
        let one = made(vec![p, q, r]);
        assert_eq!(one.len(), 2);
        assert_eq!(one, made(vec![q, p, r]));
        assert_eq!(one, made(vec![r, q, p]));
    }
}
