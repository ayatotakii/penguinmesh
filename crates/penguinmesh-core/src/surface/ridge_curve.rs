//! The curves of the ridges (guide 6.4, "the curves of the ridges"): a
//! ridge is a line of edges of the surface, and a curved ridge gets a
//! cubic Bézier curve over every one of its edges, through its points,
//! with the direction of the tangent the same on both sides of a point.

use std::collections::BTreeMap;

use robust::{Coord, orient2d};

use crate::TriMesh;
use crate::math::{Vec3, dot, norm, sub};
use crate::ridge::RidgeGraph;
use crate::spacing::RidgePoints;

/// The curves of the ridges of a surface.
#[derive(Debug, Clone, Default)]
pub struct RidgeCurves {
    /// For every ridge, for every one of its edges, the two inner control
    /// points of its curve, from its first point to its second; `None` for
    /// an edge that stays straight. Empty for a ridge that is not curved.
    edges: Vec<Vec<Option<[Vec3; 2]>>>,
    /// The same by the two points of the edge, smaller number first, with
    /// the control points in that direction.
    by_points: BTreeMap<(u32, u32), [Vec3; 2]>,
    /// The tangent at the points of curved ridges that are not corners.
    tangents: BTreeMap<u32, Vec3>,
}

impl RidgeCurves {
    /// The curves of the ridges of `graph` on `mesh` for which `curved`
    /// holds, by their place in `graph.ridges`.
    pub fn new(mesh: &TriMesh, graph: &RidgeGraph, curved: impl Fn(usize) -> bool) -> Self {
        let mut curves = RidgeCurves::default();
        for (r, ridge) in graph.ridges.iter().enumerate() {
            let edges = ridge.points.len().saturating_sub(1);
            // A ridge of one edge stays straight.
            if !curved(r) || edges < 2 {
                curves.edges.push(Vec::new());
                continue;
            }
            let p: Vec<Vec3> = ridge
                .points
                .iter()
                .map(|&v| mesh.points[v as usize])
                .collect();
            // A loop that no other ridge touches has no ends.
            let cyclic = ridge.corners.is_none() && ridge.points.first() == ridge.points.last();
            let tangents = tangents(&p, cyclic);
            let mut controls = Vec::with_capacity(edges);
            for i in 0..edges {
                let control = (!stays_straight(&p, i, cyclic))
                    .then(|| control_points(p[i], p[i + 1], tangents[i]?, tangents[i + 1]?))
                    .flatten();
                if let Some([a, b]) = control {
                    let (v, w) = (ridge.points[i], ridge.points[i + 1]);
                    let ordered = if v < w { [a, b] } else { [b, a] };
                    curves.by_points.insert((v.min(w), v.max(w)), ordered);
                }
                controls.push(control);
            }
            // The points between the ends; all of them on a loop.
            let inner = if cyclic { 0..edges } else { 1..edges };
            for i in inner {
                if let Some(t) = tangents[i] {
                    curves.tangents.insert(ridge.points[i], t);
                }
            }
            curves.edges.push(controls);
        }
        curves
    }

    /// Whether any edge of a ridge is curved.
    pub fn any(&self) -> bool {
        !self.by_points.is_empty()
    }

    /// The inner control points of the curve over the edge from `a` to
    /// `b`, in that direction; `None` for an edge that stays straight, or
    /// is not an edge of a ridge.
    pub fn edge(&self, a: u32, b: u32) -> Option<[Vec3; 2]> {
        let [first, second] = *self.by_points.get(&(a.min(b), a.max(b)))?;
        Some(if a < b {
            [first, second]
        } else {
            [second, first]
        })
    }

    /// The tangent of the curved ridge at a point of it that is not a
    /// corner.
    pub fn tangent(&self, point: u32) -> Option<Vec3> {
        self.tangents.get(&point).copied()
    }

    /// Where the grid points of the ridges go (guide 6.4, "the grid
    /// points"): a grid point at the share `t` of an edge of a curved
    /// ridge goes to the point of the edge's curve at the parameter `t`;
    /// the others stay. `grid` has the grid points of every ridge of
    /// `graph`, on its edges.
    pub fn grid_points(
        &self,
        mesh: &TriMesh,
        graph: &RidgeGraph,
        grid: &[RidgePoints],
    ) -> Vec<Vec<Vec3>> {
        graph
            .ridges
            .iter()
            .zip(grid)
            .enumerate()
            .map(|(r, (ridge, grid))| {
                let controls = self.edges.get(r).map_or(&[][..], Vec::as_slice);
                grid.points
                    .iter()
                    .zip(&grid.segments)
                    .map(|(&q, &k)| {
                        let Some(Some([c1, c2])) = controls.get(k) else {
                            return q;
                        };
                        let a = mesh.points[ridge.points[k] as usize];
                        let b = mesh.points[ridge.points[k + 1] as usize];
                        // The points of the ridge are on the curve as they are.
                        if q == a || q == b {
                            return q;
                        }
                        let t = norm(sub(q, a)) / norm(sub(b, a));
                        bezier(a, *c1, *c2, b, t)
                    })
                    .collect()
            })
            .collect()
    }
}

impl RidgeCurves {
    /// For the grid points of every ridge, the curvature vector of the
    /// curve of the edge each lies on, where it is on the edge as in
    /// [`RidgeCurves::grid_points`]: `None` on an edge that stays straight.
    pub fn grid_bends(
        &self,
        mesh: &TriMesh,
        graph: &RidgeGraph,
        grid: &[RidgePoints],
    ) -> Vec<Vec<Option<Vec3>>> {
        graph
            .ridges
            .iter()
            .zip(grid)
            .enumerate()
            .map(|(r, (ridge, grid))| {
                let controls = self.edges.get(r).map_or(&[][..], Vec::as_slice);
                grid.points
                    .iter()
                    .zip(&grid.segments)
                    .map(|(&q, &k)| {
                        let Some(Some([c1, c2])) = controls.get(k) else {
                            return None;
                        };
                        let a = mesh.points[ridge.points[k] as usize];
                        let b = mesh.points[ridge.points[k + 1] as usize];
                        let t = if q == a {
                            0.0
                        } else if q == b {
                            1.0
                        } else {
                            norm(sub(q, a)) / norm(sub(b, a))
                        };
                        bend(a, *c1, *c2, b, t)
                    })
                    .collect()
            })
            .collect()
    }
}

/// The curvature vector at the parameter `t` of the cubic Bézier curve
/// with these control points: the change of its unit tangent per length
/// along it. `None` where the curve stops.
fn bend(a: Vec3, c1: Vec3, c2: Vec3, b: Vec3, t: f64) -> Option<Vec3> {
    let s = 1.0 - t;
    let first: Vec3 = [0, 1, 2].map(|k| {
        3.0 * (s * s * (c1[k] - a[k]) + 2.0 * s * t * (c2[k] - c1[k]) + t * t * (b[k] - c2[k]))
    });
    let second: Vec3 = [0, 1, 2]
        .map(|k| 6.0 * (s * (c2[k] - 2.0 * c1[k] + a[k]) + t * (b[k] - 2.0 * c2[k] + c1[k])));
    let speed = dot(first, first);
    if speed == 0.0 || !speed.is_finite() {
        return None;
    }
    let along = dot(second, first) / speed;
    Some([0, 1, 2].map(|k| (second[k] - along * first[k]) / speed))
}

/// The point at the parameter `t` of the cubic Bézier curve with these
/// control points, as its first point plus differences from it: a
/// coordinate that all control points share stays exactly as it is.
fn bezier(a: Vec3, c1: Vec3, c2: Vec3, b: Vec3, t: f64) -> Vec3 {
    let s = 1.0 - t;
    let (w1, w2, w3) = (3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
    [0, 1, 2].map(|k| a[k] + (w1 * (c1[k] - a[k]) + w2 * (c2[k] - a[k]) + w3 * (b[k] - a[k])))
}

fn unit(v: Vec3) -> Option<Vec3> {
    let length = norm(v);
    (length > 0.0 && length.is_finite()).then(|| v.map(|x| x / length))
}

/// Guide 6.4, "tangent" and "tangent at the ends": at a point between two
/// others, the direction from the one before to the one after; at an end,
/// the tangent of the next point mirrored in the line of the end edge, as
/// the chord of a circle makes the same angle with the tangents at its
/// two ends. `None` where points coincide.
fn tangents(p: &[Vec3], cyclic: bool) -> Vec<Option<Vec3>> {
    let n = p.len() - 1;
    let mut out: Vec<Option<Vec3>> = vec![None; n + 1];
    for i in 1..n {
        out[i] = unit(sub(p[i + 1], p[i - 1]));
    }
    if cyclic {
        // The first point is the last one too.
        out[0] = unit(sub(p[1], p[n - 1]));
        out[n] = out[0];
    } else {
        let mirrored = |inner: Option<Vec3>, from: Vec3, to: Vec3| {
            let (t, u) = (inner?, unit(sub(to, from))?);
            let along = 2.0 * dot(t, u);
            unit([0, 1, 2].map(|k| along * u[k] - t[k]))
        };
        out[0] = mirrored(out[1], p[0], p[1]);
        out[n] = mirrored(out[n - 1], p[n - 1], p[n]);
    }
    out
}

/// Guide 6.4, "control points": at the distance `d / (3 cos²(θ/4))` from
/// the ends along their tangents, `d` the length of the edge and `θ` the
/// angle between the tangents; on a circle, the middle of the curve is
/// then on the circle.
fn control_points(a: Vec3, b: Vec3, ta: Vec3, tb: Vec3) -> Option<[Vec3; 2]> {
    let d = norm(sub(b, a));
    if d.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let theta = dot(ta, tb).clamp(-1.0, 1.0).acos();
    let k = d / (3.0 * (theta / 4.0).cos().powi(2));
    Some([
        [0, 1, 2].map(|c| a[c] + k * ta[c]),
        [0, 1, 2].map(|c| b[c] - k * tb[c]),
    ])
}

/// Guide 6.4, "edges whose points lie in a line do not move": whether
/// every three neighbouring points of the ridge that include edge `i` lie
/// in a line, decided exactly.
fn stays_straight(p: &[Vec3], i: usize, cyclic: bool) -> bool {
    let n = p.len() - 1;
    let before = if i > 0 {
        Some(i - 1)
    } else if cyclic {
        Some(n - 1)
    } else {
        None
    };
    let after = if i + 2 <= n {
        Some(i + 2)
    } else if cyclic {
        Some(1)
    } else {
        None
    };
    before.is_none_or(|h| in_a_line(p[h], p[i], p[i + 1]))
        && after.is_none_or(|j| in_a_line(p[i], p[i + 1], p[j]))
}

/// Whether three points lie in a line, decided exactly: as seen along
/// each of the three axes.
fn in_a_line(a: Vec3, b: Vec3, c: Vec3) -> bool {
    [(0, 1), (1, 2), (2, 0)].into_iter().all(|(x, y)| {
        let at = |p: Vec3| Coord { x: p[x], y: p[y] };
        orient2d(at(a), at(b), at(c)) == 0.0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ridge::RidgeSet;
    use crate::spacing::distribute_points;

    /// A disc of `n` triangles around its middle, whose rim is a ridge:
    /// a circle of radius 1 in the plane z = 0.25.
    fn disc(n: usize) -> (TriMesh, RidgeGraph, RidgeSet) {
        let mut points = vec![[0.0, 0.0, 0.25]];
        for k in 0..n {
            let angle = std::f64::consts::TAU * k as f64 / n as f64;
            points.push([angle.cos(), angle.sin(), 0.25]);
        }
        let triangles = (0..n as u32)
            .map(|k| [0, 1 + k, 1 + (k + 1) % n as u32])
            .collect();
        let mesh = TriMesh { points, triangles };
        let mut rim: Vec<u32> = (1..=n as u32).collect();
        rim.push(1);
        let mut ridges = RidgeSet::default();
        ridges.add(&mesh, &rim);
        let graph = ridges.graph(&mesh);
        (mesh, graph, ridges)
    }

    // Guide 6.4, verification: the grid points of a curved ridge are on its
    // curve; on a circle divided evenly, that is close to the true circle,
    // far closer than the polygon; and in a plane at right angles to an
    // axis they stay in the plane exactly.
    #[test]
    fn the_grid_points_of_a_rim_go_onto_the_circle() {
        let (mesh, graph, ridges) = disc(8);
        let grid = distribute_points(&mesh, &ridges, 0.1).unwrap();
        let curves = RidgeCurves::new(&mesh, &graph, |_| true);
        assert!(curves.any());
        let moved = curves.grid_points(&mesh, &graph, &grid);
        let off = |p: &Vec3| ((p[0] * p[0] + p[1] * p[1]).sqrt() - 1.0).abs();
        let before = grid[0].points.iter().map(off).fold(0.0, f64::max);
        let after = moved[0].iter().map(off).fold(0.0, f64::max);
        // The polygon of 8 sides is 1 - cos(22.5 deg) = 0.076 inside.
        assert!(before > 0.07, "{before}");
        assert!(after < 1e-3, "{after}");
        assert!(moved[0].iter().all(|p| p[2] == 0.25));
        // The points of the ridge stay.
        for &v in &graph.ridges[0].points {
            let p = mesh.points[v as usize];
            assert!(grid[0].points.contains(&p) == moved[0].contains(&p));
        }
        // Not curved: nothing moves.
        let straight = RidgeCurves::new(&mesh, &graph, |_| false);
        assert!(!straight.any());
        assert_eq!(
            straight.grid_points(&mesh, &graph, &grid)[0],
            grid[0].points
        );
    }

    // Guide 6.4: an edge between points in a line stays straight, and the
    // edge of a straight line next to an arc bends no more than the arc
    // does off its chords.
    #[test]
    fn straight_edges_stay_and_ends_follow_the_circle() {
        // A line of three points, then a quarter circle of radius 1.
        let mut p = vec![[-2.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        for k in 1..=4 {
            let angle = std::f64::consts::FRAC_PI_2 * (1.0 - k as f64 / 4.0);
            p.push([angle.cos(), angle.sin(), 0.0]);
        }
        assert!(stays_straight(&p, 0, false));
        assert!(!stays_straight(&p, 1, false));
        assert!(!stays_straight(&p, 5, false));
        let t = tangents(&p, false);
        // The end of the arc: the tangent of the circle there, (0, -1).
        let end = t[6].unwrap();
        assert!(
            end[0].abs() < 0.02 && (end[1] + 1.0).abs() < 1e-3,
            "{end:?}"
        );
        // The edge from (-1, 1) to (0, 1) leaves the line by less than the
        // sagitta of the arc's edges, 1 - cos(11.25 deg) = 0.019.
        let [c1, c2] = control_points(p[1], p[2], t[1].unwrap(), t[2].unwrap()).unwrap();
        let most = (0..=10)
            .map(|k| (bezier(p[1], c1, c2, p[2], k as f64 / 10.0)[1] - 1.0).abs())
            .fold(0.0, f64::max);
        assert!(most < 0.019, "{most}");
    }
}
