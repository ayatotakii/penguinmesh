//! The curved surface made from the flat triangles of a surface, that the
//! points of a surface mesh are put on (guide 3.4 and 6.4): over every
//! triangle, a cubic Bézier triangle through its corners, made from their
//! positions and normals as PN triangles are [Vlachos et al. 2001].

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::TriMesh;
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::ridge::RidgeGraph;
use crate::surface::ridge_curve::RidgeCurves;
use crate::topology::{same_edge, sorted_sides};
use crate::volume::predicates::orient;

/// What the piece of the curved surface over every triangle needs.
#[derive(Debug, Clone)]
pub struct CurvedSurface {
    /// The normals at the corners of every triangle, each taken in the
    /// patch of the triangle (guide 6.4, "the normals of the points").
    normals: Vec<[Vec3; 3]>,
    /// How edge `k` of a triangle, from corner `k` to corner `k + 1`, is
    /// curved.
    edges: Vec<[Edge; 3]>,
    /// Whether the points on a triangle go onto the curved surface.
    curved: Vec<bool>,
}

/// The curve over an edge of a triangle (guide 6.4).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Edge {
    /// From the positions and normals of its ends, as PN triangles do.
    Normals,
    /// The edge itself: on the border of a patch, where no curve is shared
    /// with the other side.
    Straight,
    /// The curve of a ridge, by its two inner control points from the
    /// first corner of the edge to the second.
    Ridge([Vec3; 2]),
}

impl CurvedSurface {
    /// The curved surface over `mesh`, whose patches are those of `graph`.
    /// The triangles of patches for which `wanted` holds are curved, and
    /// those with an edge of a curved ridge, of `curves`.
    pub fn new(
        mesh: &TriMesh,
        graph: &RidgeGraph,
        curves: &RidgeCurves,
        wanted: impl Fn(usize) -> bool,
    ) -> Self {
        let patch_of = |t: usize| graph.triangle_patch[t];
        // Guide 6.4: the normal of a point in a patch is the mean of the
        // normals of the patch's triangles at it, weighted by their angles
        // there [Thürmer & Wüthrich 1998].
        let mut around: BTreeMap<(u32, u32), (Vec3, Vec<u32>)> = BTreeMap::new();
        for (t, corners) in mesh.triangles.iter().enumerate() {
            let Some(n) = mesh.unit_normal(t) else {
                continue;
            };
            let p = mesh.corners(t);
            for k in 0..3 {
                let angle = angle_between(sub(p[(k + 1) % 3], p[k]), sub(p[(k + 2) % 3], p[k]));
                let entry = around.entry((corners[k], patch_of(t))).or_default();
                for (sum, x) in entry.0.iter_mut().zip(n) {
                    *sum += angle * x;
                }
                entry.1.push(t as u32);
            }
        }
        // Per point and patch: its normal, and whether it is flat there.
        let point: BTreeMap<(u32, u32), (Option<Vec3>, bool)> = around
            .into_iter()
            .map(|(key, (sum, triangles))| {
                // Guide 6.4, "the normal at the points of a ridge": without
                // its part along the tangent of a curved ridge, so that the
                // tangent plane holds the tangent.
                let sum = match curves.tangent(key.0) {
                    Some(t) => {
                        let along = dot(sum, t);
                        [0, 1, 2].map(|k| sum[k] - along * t[k])
                    }
                    None => sum,
                };
                let length = norm(sum);
                let normal = (length > 0.0).then(|| sum.map(|x| x / length));
                (key, (normal, is_flat(mesh, &triangles)))
            })
            .collect();
        // Guide 6.4: the edges on the border of a patch stay straight: those
        // of ridges, and those without exactly two triangles of one patch.
        let mut border: BTreeSet<(u32, u32)> = BTreeSet::new();
        for ridge in &graph.ridges {
            for pair in ridge.points.windows(2) {
                border.insert((pair[0].min(pair[1]), pair[0].max(pair[1])));
            }
        }
        for edge in sorted_sides(mesh).chunk_by(same_edge) {
            let one_patch = edge.len() == 2 && patch_of(edge[0].2) == patch_of(edge[1].2);
            if !one_patch {
                border.insert((edge[0].0, edge[0].1));
            }
        }

        let mut surface = CurvedSurface {
            normals: Vec::with_capacity(mesh.triangles.len()),
            edges: Vec::with_capacity(mesh.triangles.len()),
            curved: Vec::with_capacity(mesh.triangles.len()),
        };
        for (t, corners) in mesh.triangles.iter().enumerate() {
            let patch = patch_of(t);
            let at = |k: usize| point.get(&(corners[k], patch)).copied();
            let normals = [0, 1, 2].map(|k| at(k).and_then(|(n, _)| n));
            // Guide 6.4: the points on a triangle whose corners are all flat
            // stay where they are.
            let flat = (0..3).all(|k| at(k).is_some_and(|(_, flat)| flat));
            let smooth = wanted(patch as usize) && !flat && normals.iter().all(Option::is_some);
            let mut edges = [0, 1, 2].map(|k| {
                let (a, b) = (corners[k], corners[(k + 1) % 3]);
                match curves.edge(a, b) {
                    Some(control) => Edge::Ridge(control),
                    None if border.contains(&(a.min(b), a.max(b))) => Edge::Straight,
                    None => Edge::Normals,
                }
            });
            let on_ridge = edges.iter().any(|edge| matches!(edge, Edge::Ridge(_)));
            // Guide 6.4: a triangle that is not curved itself, with an edge
            // of a curved ridge, gets its own normal at all corners: only
            // that edge is curved, and the points move in its plane.
            let own = (!smooth && on_ridge).then(|| mesh.unit_normal(t)).flatten();
            if own.is_some() {
                for edge in &mut edges {
                    if *edge == Edge::Normals {
                        *edge = Edge::Straight;
                    }
                }
            }
            surface.normals.push(match own {
                Some(n) => [n; 3],
                None => normals.map(|n| n.unwrap_or([0.0; 3])),
            });
            surface.edges.push(edges);
            surface.curved.push(smooth || own.is_some());
        }
        surface
    }

    /// Whether any triangle is curved.
    pub fn any(&self) -> bool {
        self.curved.contains(&true)
    }

    /// The point of the curved surface over `q`, a point of triangle `t`
    /// of `mesh`, the surface it was made from; `None` where the points of
    /// the triangle stay where they are (guide 6.4).
    pub fn lift(&self, mesh: &TriMesh, t: usize, q: Vec3) -> Option<Vec3> {
        if !self.curved[t] {
            return None;
        }
        let p = mesh.corners(t);
        let weights = barycentric(p, q)?;
        Some(pn_point(p, self.normals[t], self.edges[t], weights))
    }
}

/// Whether the corners of `triangles` lie in one plane, decided exactly:
/// the plane of the first of them that is not degenerate. Triangles that
/// are all degenerate count as flat: they give no direction to curve in.
fn is_flat(mesh: &TriMesh, triangles: &[u32]) -> bool {
    let Some(&first) = triangles
        .iter()
        .find(|&&t| mesh.unit_normal(t as usize).is_some())
    else {
        return true;
    };
    let [a, b, c] = mesh.corners(first as usize);
    triangles
        .iter()
        .flat_map(|&t| mesh.triangles[t as usize])
        .all(|v| orient(a, b, c, mesh.points[v as usize]) == Ordering::Equal)
}

/// The angle between two vectors, in radians.
fn angle_between(u: Vec3, v: Vec3) -> f64 {
    norm(cross(u, v)).atan2(dot(u, v))
}

/// The weights of the corners of triangle `p` at `q`, a point in its plane;
/// `None` for a degenerate triangle.
fn barycentric(p: [Vec3; 3], q: Vec3) -> Option<[f64; 3]> {
    let (e1, e2, d) = (sub(p[1], p[0]), sub(p[2], p[0]), sub(q, p[0]));
    let (d11, d12, d22) = (dot(e1, e1), dot(e1, e2), dot(e2, e2));
    let (d1, d2) = (dot(d, e1), dot(d, e2));
    let denominator = d11 * d22 - d12 * d12;
    if denominator.partial_cmp(&0.0) != Some(Ordering::Greater) {
        return None;
    }
    let u = (d22 * d1 - d12 * d2) / denominator;
    let v = (d11 * d2 - d12 * d1) / denominator;
    Some([1.0 - u - v, u, v])
}

/// The point at the weights `w` of the cubic Bézier triangle over the
/// corners `p` with the normals `n` (guide 6.4; Vlachos et al. 2001,
/// section 3.1), whose edges are curved as `edges` say. It is the first
/// corner plus differences from it, so that a coordinate all control
/// points share stays exactly as it is.
fn pn_point(p: [Vec3; 3], n: [Vec3; 3], edges: [Edge; 3], w: [f64; 3]) -> Vec3 {
    // The control point on the edge from corner i to corner j, near i.
    let near = |i: usize, j: usize| -> Vec3 {
        let forward = j == (i + 1) % 3;
        match edges[if forward { i } else { j }] {
            Edge::Ridge([first, second]) => {
                if forward {
                    first
                } else {
                    second
                }
            }
            Edge::Straight => [0, 1, 2].map(|k| p[i][k] + (p[j][k] - p[i][k]) / 3.0),
            Edge::Normals => {
                let lift = dot(sub(p[j], p[i]), n[i]);
                [0, 1, 2].map(|k| p[i][k] + ((p[j][k] - p[i][k]) - lift * n[i][k]) / 3.0)
            }
        }
    };
    let from = |q: Vec3| sub(q, p[0]);
    let edges = [
        near(0, 1),
        near(1, 0),
        near(1, 2),
        near(2, 1),
        near(2, 0),
        near(0, 2),
    ]
    .map(from);
    let (p1, p2) = (from(p[1]), from(p[2]));
    let centre: Vec3 = [0, 1, 2].map(|k| {
        let e = edges.iter().map(|c| c[k]).sum::<f64>() / 6.0;
        let v = (p1[k] + p2[k]) / 3.0;
        e + (e - v) / 2.0
    });
    let [a, b, c] = w;
    // The Bernstein polynomials of degree three, with their control points
    // as differences from the first corner.
    let terms: [(f64, Vec3); 9] = [
        (b * b * b, p1),
        (c * c * c, p2),
        (3.0 * a * a * b, edges[0]),
        (3.0 * a * b * b, edges[1]),
        (3.0 * b * b * c, edges[2]),
        (3.0 * b * c * c, edges[3]),
        (3.0 * c * c * a, edges[4]),
        (3.0 * c * a * a, edges[5]),
        (6.0 * a * b * c, centre),
    ];
    [0, 1, 2].map(|k| {
        p[0][k]
            + terms
                .iter()
                .map(|(weight, point)| weight * point[k])
                .sum::<f64>()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ridge::{RidgeOptions, RidgeSet};

    fn surface_of(mesh: &TriMesh) -> (RidgeGraph, CurvedSurface) {
        let graph = RidgeSet::detect(mesh, &RidgeOptions::default()).graph(mesh);
        let curved = CurvedSurface::new(mesh, &graph, &RidgeCurves::default(), |_| true);
        (graph, curved)
    }

    /// An octahedron's faces subdivided `n` times by midpoints pushed onto
    /// the unit sphere.
    fn sphere(n: usize) -> TriMesh {
        let mut mesh = TriMesh {
            points: vec![
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            triangles: vec![
                [0, 2, 4],
                [2, 1, 4],
                [1, 3, 4],
                [3, 0, 4],
                [2, 0, 5],
                [1, 2, 5],
                [3, 1, 5],
                [0, 3, 5],
            ],
        };
        for _ in 0..n {
            let mut middle: BTreeMap<(u32, u32), u32> = BTreeMap::new();
            let mut triangles = Vec::new();
            for t in mesh.triangles.clone() {
                let mut m = [0u32; 3];
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    m[k] = *middle.entry((a.min(b), a.max(b))).or_insert_with(|| {
                        let p = [0, 1, 2].map(|i| {
                            (mesh.points[a as usize][i] + mesh.points[b as usize][i]) / 2.0
                        });
                        let l = norm(p);
                        mesh.points.push(p.map(|x| x / l));
                        mesh.points.len() as u32 - 1
                    });
                }
                triangles.extend([
                    [t[0], m[0], m[2]],
                    [m[0], t[1], m[1]],
                    [m[2], m[1], t[2]],
                    [m[0], m[1], m[2]],
                ]);
            }
            mesh.triangles = triangles;
        }
        mesh
    }

    // The corners of a triangle stay where they are.
    #[test]
    fn the_surface_goes_through_the_points() {
        let mesh = sphere(2);
        let (_, curved) = surface_of(&mesh);
        for t in 0..mesh.triangles.len() {
            for (k, &v) in mesh.triangles[t].iter().enumerate() {
                let q = mesh.points[v as usize];
                assert_eq!(
                    curved.lift(&mesh, t, q),
                    Some(q),
                    "triangle {t}, corner {k}"
                );
            }
        }
    }

    // Over a coarse sphere of 512 triangles, the curved surface lies much
    // nearer to the sphere than the flat triangles do.
    #[test]
    fn a_coarse_sphere_comes_out_round() {
        let mesh = sphere(3);
        let (_, curved) = surface_of(&mesh);
        let (mut flat_error, mut curved_error) = (0.0f64, 0.0f64);
        for t in 0..mesh.triangles.len() {
            let p = mesh.corners(t);
            for w in [
                [1.0, 1.0, 1.0],
                [2.0, 1.0, 1.0],
                [1.0, 1.0, 0.0],
                [3.0, 1.0, 0.0],
            ] {
                let s: f64 = w.iter().sum();
                let q = [0, 1, 2].map(|k| (0..3).map(|i| w[i] * p[i][k]).sum::<f64>() / s);
                flat_error = flat_error.max((1.0 - norm(q)).abs());
                let lifted = curved.lift(&mesh, t, q).expect("a sphere is curved");
                curved_error = curved_error.max((1.0 - norm(lifted)).abs());
            }
        }
        assert!(
            curved_error < flat_error / 8.0,
            "{curved_error} {flat_error}"
        );
    }

    // Over a cylinder of 16 faces, each a rectangle of two long thin
    // triangles, the points halfway up come out on the cylinder; its rims
    // are borders and stay straight.
    #[test]
    fn a_coarse_cylinder_comes_out_round() {
        let n = 16u32;
        let mut mesh = TriMesh::default();
        for z in [0.0, 1.0] {
            for k in 0..n {
                let a = 2.0 * std::f64::consts::PI * f64::from(k) / f64::from(n);
                mesh.points.push([a.cos(), a.sin(), z]);
            }
        }
        for k in 0..n {
            let (a, b) = (k, (k + 1) % n);
            mesh.triangles.push([a, b, b + n]);
            mesh.triangles.push([a, b + n, a + n]);
        }
        let (_, curved) = surface_of(&mesh);
        let radius = |p: Vec3| p[0].hypot(p[1]);
        let (mut flat_error, mut curved_error) = (0.0f64, 0.0f64);
        for t in 0..mesh.triangles.len() {
            let p = mesh.corners(t);
            // The middle of the diagonal of the rectangle, halfway up.
            let (a, c) = if t % 2 == 0 {
                (p[0], p[2])
            } else {
                (p[0], p[1])
            };
            let q = [0, 1, 2].map(|k| (a[k] + c[k]) / 2.0);
            flat_error = flat_error.max(1.0 - radius(q));
            let lifted = curved.lift(&mesh, t, q).expect("a cylinder is curved");
            curved_error = curved_error.max((1.0 - radius(lifted)).abs());
        }
        assert!(
            curved_error < flat_error / 10.0,
            "{curved_error} {flat_error}"
        );
    }

    // A box is flat everywhere: nothing moves, ridges or not.
    #[test]
    fn flat_faces_stay_flat() {
        let mesh = crate::testutil::cube();
        let (_, curved) = surface_of(&mesh);
        assert!(!curved.any());
        // Without ridges a cube folds inside its patch: it is not flat
        // there, but the edges of its border stay straight.
        let graph = RidgeSet::default().graph(&mesh);
        let curved = CurvedSurface::new(&mesh, &graph, &RidgeCurves::default(), |_| true);
        assert!(curved.any());
        let t = 0;
        let p = mesh.corners(t);
        let middle = [0, 1, 2].map(|k| (p[0][k] + p[1][k]) / 2.0);
        assert!(curved.lift(&mesh, t, middle).is_some());
    }
}
