//! Cutting a surface at a plane across an axis, of which one side stays.
//!
//! The plane is `x`, `y` or `z` equal to a value. A point is on a side of
//! it or in it as its coordinate compares with the value, without any
//! tolerance, and the points made where edges cross the plane have exactly
//! that value: the border the cut leaves lies in the plane, and a face that
//! closes it shares its points.
//!
//! A point that lies beside the plane by less than the surface can tell
//! (the rounding of a file, of a turn) is on a side of it all the same,
//! and the cut leaves triangles without area or as good as without along
//! it. No such point is taken into the plane unasked: whether it belongs
//! there the shape does not tell. The cut has a distance, 0 unless it is
//! given, within which points are moved onto the plane before it is made,
//! and tells how near the nearest point beside the plane lies.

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
    /// Points this far from the plane or nearer are moved onto it before
    /// the cut is made. 0: no point is moved.
    pub within: f64,
}

/// What a cut found and did beside its plane.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Beside {
    /// The points that were moved onto the plane.
    pub moved: usize,
    /// The farthest that one of them was moved.
    pub moved_by: f64,
    /// How far from the plane the nearest point lies that is not in it,
    /// after the points were moved, if there is one.
    pub nearest: Option<f64>,
    /// Triangles left without area that the cut made, or the move.
    pub flat: usize,
    /// Points made in the plane that the coordinates cannot tell from an
    /// end of the edge they were made on: no coordinate of the two
    /// differs by more than the last place of the largest.
    pub unresolved: usize,
}

impl Beside {
    /// What two cuts found and did, taken together.
    pub fn with(self, other: Beside) -> Beside {
        Beside {
            moved: self.moved + other.moved,
            moved_by: self.moved_by.max(other.moved_by),
            nearest: match (self.nearest, other.nearest) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            },
            flat: self.flat + other.flat,
            unresolved: self.unresolved + other.unresolved,
        }
    }

    /// Whether the cut left triangles without area, or made points that
    /// cannot be told from points beside the plane: those lie too near it
    /// to be cut apart from it.
    pub fn is_degenerate(&self) -> bool {
        self.flat > 0 || self.unresolved > 0
    }

    /// What was moved and how near the nearest point beside the plane
    /// lies, in words, each on its own.
    pub fn describe(&self) -> Vec<String> {
        let mut said = Vec::new();
        match self.moved {
            0 => {}
            1 => said.push(format!(
                "moved 1 point onto the plane, by {}",
                length(self.moved_by)
            )),
            moved => said.push(format!(
                "moved {moved} points onto the plane, by {} at most",
                length(self.moved_by)
            )),
        }
        if let Some(nearest) = self.nearest {
            said.push(format!(
                "the nearest point beside the plane is {} from it",
                length(nearest)
            ));
        }
        said
    }

    /// Why the cut cannot be used, in words, if it left triangles without
    /// area or made points that cannot be told from points beside the
    /// plane.
    pub fn refusal(&self) -> Option<String> {
        if !self.is_degenerate() {
            return None;
        }
        let count = |n: usize, one: &str, many: &str| match n {
            1 => format!("1 {one}"),
            _ => format!("{n} {many}"),
        };
        let mut left = Vec::new();
        if self.flat > 0 {
            left.push(count(
                self.flat,
                "triangle without area",
                "triangles without area",
            ));
        }
        if self.unresolved > 0 {
            left.push(count(
                self.unresolved,
                "point in the plane that cannot be told from a point beside it",
                "points in the plane that cannot be told from points beside it",
            ));
        }
        let near = self.nearest.map_or(String::new(), |nearest| {
            format!(", the nearest {} from it", length(nearest))
        });
        Some(format!(
            "the cut would leave {}: points lie too near the plane to be cut apart from \
             it{near}",
            left.join(" and ")
        ))
    }
}

/// A length as it is told: small ones with their power of ten.
fn length(x: f64) -> String {
    if (1e-3..1e6).contains(&x) {
        let text = format!("{x:.4}");
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("{x:.3e}")
    }
}

/// Whether the coordinates cannot tell two points apart: none of theirs
/// differs by more than the last place of the largest of them all.
fn same_to_the_last_place(a: Vec3, b: Vec3) -> bool {
    let largest = a.iter().chain(&b).fold(0.0f64, |m, x| m.max(x.abs()));
    let last_place = f64::from_bits(largest.to_bits() + 1) - largest;
    (0..3).all(|k| (a[k] - b[k]).abs() <= last_place)
}

/// Whether a triangle has no area: its corners lie on one line. Exact.
fn is_flat(corners: [Vec3; 3]) -> bool {
    let [a, b, c] = corners;
    (0..3).all(|k| {
        let on = |p: Vec3| robust::Coord {
            x: p[k],
            y: p[(k + 1) % 3],
        };
        robust::orient2d(on(a), on(b), on(c)) == 0.0
    })
}

impl Cut {
    /// Whether the distance within which points are moved onto the plane
    /// is one: not negative, and finite.
    pub fn check(&self) -> Result<(), crate::Error> {
        if self.within.is_finite() && self.within >= 0.0 {
            Ok(())
        } else {
            Err(crate::Error::InvalidInput(format!(
                "the distance within which points are moved onto the plane must not be \
                 negative, not {}",
                self.within
            )))
        }
    }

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
    /// What the cut found and did beside the plane.
    pub beside: Beside,
}

impl CutSurface {
    /// Whether nothing was cut off and no point was moved: the surface is
    /// all on the side that stays, as it was.
    pub fn is_untouched(&self) -> bool {
        self.beside.moved == 0 && self.whole.iter().all(|&whole| whole)
    }

    /// The edge of `mesh` that is left of an edge of the surface that was
    /// cut, the same way around: the edge itself, or the piece of it on the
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
/// one that lies in the plane. Triangles keep the way they go around. The
/// points left come first, in their order, then the points made in the
/// plane.
///
/// Before that, the points within the distance of the cut from the plane
/// are moved onto it, straight across. What the cut says of the points
/// beside the plane is of all the surface, of both sides.
pub fn cut(mesh: &TriMesh, cut: &Cut) -> CutSurface {
    let mut beside = Beside::default();
    let mut points = mesh.points.clone();
    for p in &mut points {
        let off = (p[cut.axis] - cut.at).abs();
        if off > 0.0 && off <= cut.within {
            p[cut.axis] = cut.at;
            beside.moved += 1;
            beside.moved_by = beside.moved_by.max(off);
        } else if off > 0.0 {
            beside.nearest = Some(beside.nearest.map_or(off, |least: f64| least.min(off)));
        }
    }
    let moved: Vec<bool> = (0..points.len())
        .map(|v| points[v][cut.axis] != mesh.points[v][cut.axis])
        .collect();
    let mesh = &TriMesh {
        points,
        triangles: mesh.triangles.clone(),
    };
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
        beside,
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
        // Around the triangle: the corners that stay, and a point where an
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
                    let crossing = cut.crossing(low, high);
                    if same_to_the_last_place(crossing, low)
                        || same_to_the_last_place(crossing, high)
                    {
                        out.beside.unresolved += 1;
                    }
                    out.mesh.points.push(crossing);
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
    // What is left without area, of what the cut made and moved.
    for (t, corners) in out.mesh.triangles.iter().enumerate() {
        let from = out.from[t] as usize;
        let changed = !out.whole[from] || mesh.triangles[from].iter().any(|&v| moved[v as usize]);
        if changed && is_flat(corners.map(|v| out.mesh.points[v as usize])) {
            out.beside.flat += 1;
        }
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
    // border of points exactly in it, and its triangles go around as before.
    // Points that lay beside the plane by the rounding of their
    // coordinates were on a side of it, and the cut left triangles along
    // it that had no area, or as good as none. The cut tells how near the
    // nearest point beside the plane lies, moves points onto the plane
    // within a distance that is given, and tells what it leaves that
    // cannot be used.
    #[test]
    fn points_beside_the_plane_are_told_of_and_moved_onto_it() {
        // Two pyramids on one square, whose corners lie `off` from z = 0.
        let shape = |off: f64| TriMesh {
            points: vec![
                [0.0, 0.0, 1.0],
                [1.0, 0.0, off],
                [0.0, 1.0, off],
                [-1.0, 0.0, off],
                [0.0, -1.0, off],
                [0.0, 0.0, -1.0],
            ],
            triangles: vec![
                [0, 1, 2],
                [0, 2, 3],
                [0, 3, 4],
                [0, 4, 1],
                [5, 2, 1],
                [5, 3, 2],
                [5, 4, 3],
                [5, 1, 4],
            ],
        };
        let plane = |within: f64| Cut {
            axis: 2,
            at: 0.0,
            keep_above: true,
            within,
        };
        // In the plane: the pyramid above is left as it was.
        let half = cut(&shape(0.0), &plane(0.0));
        assert_eq!(half.mesh.triangles.len(), 4);
        let told = Beside {
            nearest: Some(1.0),
            ..Beside::default()
        };
        assert_eq!(half.beside, told);
        assert_eq!(told.describe().len(), 1);
        // Beside it by what the coordinates tell: thin pieces are left,
        // and the cut tells how near the points lie.
        let thin = cut(&shape(1e-9), &plane(0.0));
        assert_eq!(thin.mesh.triangles.len(), 12);
        assert_eq!(thin.beside.nearest, Some(1e-9));
        assert!(!thin.beside.is_degenerate() && thin.beside.refusal().is_none());
        // By less: the points made in the plane cannot be told from the
        // corners of the square.
        let lost = cut(&shape(3e-17), &plane(0.0));
        assert_eq!((lost.beside.unresolved, lost.beside.moved), (4, 0));
        let why = lost.beside.refusal().unwrap();
        assert!(
            why.contains("4 points in the plane") && why.contains("3.000e-17"),
            "{why}"
        );
        // Moved onto the plane first, from either side, the cut is as
        // with the corners in the plane.
        for off in [3e-17, 1e-9, -1e-9] {
            let moved = cut(&shape(off), &plane(1e-9));
            assert_eq!(moved.mesh, half.mesh, "{off}");
            let told = Beside {
                moved: 4,
                moved_by: off.abs(),
                ..told
            };
            assert_eq!(moved.beside, told);
            assert_eq!(told.describe().len(), 2);
        }
        // Farther than the distance, no point is moved.
        assert_eq!(cut(&shape(1e-9), &plane(0.5e-9)).beside, thin.beside);
        // A surface on the side that stays is left as it is, unless
        // points of it are moved: its border then lies in the plane.
        let mut above = shape(1e-9);
        above.triangles.truncate(4);
        assert!(cut(&above, &plane(0.0)).is_untouched());
        let landed = cut(&above, &plane(1e-9));
        assert!(!landed.is_untouched());
        assert_eq!(landed.mesh.triangles, above.triangles);
        assert!(landed.mesh.points[1..5].iter().all(|p| p[2] == 0.0));
        // The move can leave a triangle without area.
        let sliver = TriMesh {
            points: vec![[0.0, 0.0, 1e-9], [1.0, 0.0, 0.0], [2.0, 0.0, 0.5e-9]],
            triangles: vec![[0, 1, 2]],
        };
        assert_eq!(cut(&sliver, &plane(0.0)).beside.flat, 0);
        let flat = cut(&sliver, &plane(1e-9)).beside;
        assert_eq!((flat.moved, flat.flat), (2, 1));
        assert!(flat.refusal().unwrap().contains("1 triangle without area"));
        // The distance is not negative.
        assert!(plane(0.0).check().is_ok() && plane(1e-3).check().is_ok());
        assert!(plane(-1e-3).check().is_err() && plane(f64::NAN).check().is_err());
    }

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
                    within: 0.0,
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
            within: 0.0,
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
                within: 0.0,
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
            within: 0.0,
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
