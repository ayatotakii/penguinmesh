//! Connectivity checks for surface meshes.

use serde::Serialize;

use crate::TriMesh;
use crate::math::{Vec3, cross, dot, norm};

/// Edge-based health report of a triangle surface.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TopologyReport {
    /// Distinct edges.
    pub edges: usize,
    /// Edges used by exactly one triangle: holes or open borders.
    pub boundary_edges: usize,
    /// Edges used by three or more triangles.
    pub nonmanifold_edges: usize,
    /// Edges whose two triangles disagree on which side is the outside.
    pub misoriented_edges: usize,
    /// Triangles with a repeated point or zero area.
    pub degenerate_triangles: usize,
    /// No boundary and no non-manifold edges.
    pub watertight: bool,
    /// Two-triangle edges whose normals differ by more than the feature angle.
    /// These are the candidates for ridges.
    pub feature_edges: usize,
    /// Threshold used for `feature_edges`, in degrees.
    pub feature_angle_deg: f64,
}

/// One side of a triangle: the edge `(a, b)` with `a < b`, the triangle, and
/// whether the triangle runs from `a` to `b`.
pub(crate) type Side = (u32, u32, usize, bool);

/// All triangle sides, sorted so that the sides of each edge are adjacent.
/// Sorting groups them without a hash map and keeps the order reproducible.
pub(crate) fn sorted_sides(mesh: &TriMesh) -> Vec<Side> {
    let mut sides = Vec::with_capacity(mesh.triangles.len() * 3);
    for (t, tri) in mesh.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            if a != b {
                sides.push((a.min(b), a.max(b), t, a < b));
            }
        }
    }
    sides.sort_unstable();
    sides
}

pub(crate) fn same_edge(x: &Side, y: &Side) -> bool {
    (x.0, x.1) == (y.0, y.1)
}

pub(crate) fn unit_normals(mesh: &TriMesh) -> Vec<Option<Vec3>> {
    (0..mesh.triangles.len())
        .map(|t| mesh.unit_normal(t))
        .collect()
}

/// Consistently oriented neighbours traverse their shared edge in opposite directions.
fn misoriented(s: &Side, t: &Side) -> bool {
    s.3 == t.3
}

/// Whether the normals of the two triangles at an edge differ by more than
/// the angle whose cosine is `cos_feature`. Degenerate triangles never do.
pub(crate) fn is_sharp(s: &Side, t: &Side, normals: &[Option<Vec3>], cos_feature: f64) -> bool {
    let (Some(n), Some(m)) = (normals[s.2], normals[t.2]) else {
        return false;
    };
    let cos = if misoriented(s, t) {
        -dot(n, m)
    } else {
        dot(n, m)
    };
    cos < cos_feature
}

/// Angle in radians between the normals of the two triangles at an edge,
/// taking their orientation into account: 0 where the surface is flat, a
/// right angle at the edge of a box. `None` when a triangle is degenerate.
pub(crate) fn fold_angle(s: &Side, t: &Side, normals: &[Option<Vec3>]) -> Option<f64> {
    let (n, m) = (normals[s.2]?, normals[t.2]?);
    let m = if misoriented(s, t) { m.map(|x| -x) } else { m };
    Some(norm(cross(n, m)).atan2(dot(n, m)))
}

/// The connected faces that hold the triangles `seeds`: every triangle
/// that can be reached from one of them across shared edges, sorted.
/// Seeds that are not triangles of the mesh are left out.
pub fn connected_faces(mesh: &TriMesh, seeds: &[u32]) -> Vec<u32> {
    // Triangles that share an edge get the same root, the smallest of them.
    let mut root: Vec<usize> = (0..mesh.triangles.len()).collect();
    fn find(root: &mut [usize], mut t: usize) -> usize {
        while root[t] != t {
            root[t] = root[root[t]];
            t = root[t];
        }
        t
    }
    for edge in sorted_sides(mesh).chunk_by(same_edge) {
        for pair in edge.windows(2) {
            let (a, b) = (find(&mut root, pair[0].2), find(&mut root, pair[1].2));
            root[a.max(b)] = a.min(b);
        }
    }
    let n = root.len();
    let wanted: Vec<usize> = seeds
        .iter()
        .filter(|&&t| (t as usize) < n)
        .map(|&t| find(&mut root, t as usize))
        .collect();
    (0..n)
        .filter(|&t| wanted.contains(&find(&mut root, t)))
        .map(|t| t as u32)
        .collect()
}

/// Analyse the edges of a surface mesh.
pub fn analyze_topology(mesh: &TriMesh, feature_angle_deg: f64) -> TopologyReport {
    let normals = unit_normals(mesh);
    let sides = sorted_sides(mesh);
    let cos_feature = feature_angle_deg.to_radians().cos();
    let mut report = TopologyReport {
        edges: 0,
        boundary_edges: 0,
        nonmanifold_edges: 0,
        misoriented_edges: 0,
        degenerate_triangles: normals.iter().filter(|n| n.is_none()).count(),
        watertight: false,
        feature_edges: 0,
        feature_angle_deg,
    };
    for edge in sides.chunk_by(same_edge) {
        report.edges += 1;
        match edge {
            [_] => report.boundary_edges += 1,
            [s, t] => {
                if misoriented(s, t) {
                    report.misoriented_edges += 1;
                }
                if is_sharp(s, t, &normals, cos_feature) {
                    report.feature_edges += 1;
                }
            }
            _ => report.nonmanifold_edges += 1,
        }
    }
    report.watertight = report.boundary_edges == 0 && report.nonmanifold_edges == 0;
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

    // Faces are connected across edges, not across points alone.
    #[test]
    fn connected_faces_go_across_edges() {
        // Two triangles on an edge, and a third that only touches a point.
        let mesh = TriMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.0, 1.0, 0.0],
                [1.0, 2.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [3, 4, 5], [1, 3, 2]],
        };
        assert_eq!(connected_faces(&mesh, &[2]), [0, 2]);
        assert_eq!(connected_faces(&mesh, &[1]), [1]);
        assert_eq!(connected_faces(&mesh, &[1, 0, 9]), [0, 1, 2]);
        assert_eq!(connected_faces(&cube(), &[5]).len(), 12);
    }

    #[test]
    fn closed_cube() {
        let r = analyze_topology(&cube(), 30.0);
        assert_eq!(r.edges, 18);
        assert_eq!(r.boundary_edges, 0);
        assert_eq!(r.nonmanifold_edges, 0);
        assert_eq!(r.misoriented_edges, 0);
        assert_eq!(r.degenerate_triangles, 0);
        assert!(r.watertight);
        // The 12 cube edges are sharp; the 6 face diagonals are flat.
        assert_eq!(r.feature_edges, 12);
    }

    #[test]
    fn feature_angle_above_ninety_finds_nothing_on_a_cube() {
        assert_eq!(analyze_topology(&cube(), 100.0).feature_edges, 0);
    }

    #[test]
    fn missing_triangle_opens_a_hole() {
        let mut mesh = cube();
        mesh.triangles.pop();
        let r = analyze_topology(&mesh, 30.0);
        assert_eq!(r.boundary_edges, 3);
        assert!(!r.watertight);
    }

    #[test]
    fn flipped_triangle_is_misoriented_but_not_a_feature() {
        let mut mesh = cube();
        mesh.triangles[0].swap(1, 2);
        let r = analyze_topology(&mesh, 30.0);
        assert_eq!(r.misoriented_edges, 3);
        assert_eq!(r.feature_edges, 12);
        assert!(r.watertight);
    }

    #[test]
    fn duplicated_triangle_is_nonmanifold() {
        let mut mesh = cube();
        mesh.triangles.push(mesh.triangles[0]);
        assert_eq!(analyze_topology(&mesh, 30.0).nonmanifold_edges, 3);
    }

    #[test]
    fn repeated_point_is_degenerate() {
        let mut mesh = cube();
        mesh.triangles.push([0, 0, 1]);
        assert_eq!(analyze_topology(&mesh, 30.0).degenerate_triangles, 1);
    }
}
