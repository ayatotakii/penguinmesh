//! Connectivity checks for surface meshes.

use serde::Serialize;

use crate::TriMesh;
use crate::math::dot;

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

/// Analyse the edges of a surface mesh.
pub fn analyze_topology(mesh: &TriMesh, feature_angle_deg: f64) -> TopologyReport {
    let normals: Vec<_> = (0..mesh.triangles.len())
        .map(|t| mesh.unit_normal(t))
        .collect();

    // One entry per triangle side: (smaller point, larger point, triangle,
    // whether the triangle runs from the smaller to the larger point).
    // Sorting brings the sides of each edge together without a hash map.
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
    for edge in sides.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
        report.edges += 1;
        match edge {
            [_] => report.boundary_edges += 1,
            [s, t] => {
                // Consistently oriented neighbours traverse the edge in opposite directions.
                let misoriented = s.3 == t.3;
                if misoriented {
                    report.misoriented_edges += 1;
                }
                if let (Some(n), Some(m)) = (normals[s.2], normals[t.2]) {
                    let cos = if misoriented { -dot(n, m) } else { dot(n, m) };
                    if cos < cos_feature {
                        report.feature_edges += 1;
                    }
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
