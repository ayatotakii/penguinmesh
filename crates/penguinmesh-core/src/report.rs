//! Inspection of a surface: the first command of the command API.

use serde::Serialize;

use crate::quality::{SurfaceQuality, surface_quality, triangle_quality};
use crate::topology::{TopologyReport, analyze_topology};
use crate::{BoundingBox, TriMesh};

/// Everything `inspect_surface` finds out about a surface mesh.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SurfaceReport {
    pub points: usize,
    pub triangles: usize,
    /// `None` for a mesh without points.
    pub bounding_box: Option<BoundingBox>,
    pub topology: TopologyReport,
    /// `None` for a mesh without triangles.
    pub quality: Option<SurfaceQuality>,
}

/// Size, connectivity defects and triangle quality of a surface mesh.
pub fn inspect_surface(mesh: &TriMesh, feature_angle_deg: f64) -> SurfaceReport {
    SurfaceReport {
        points: mesh.points.len(),
        triangles: mesh.triangles.len(),
        bounding_box: mesh.bounding_box(),
        topology: analyze_topology(mesh, feature_angle_deg),
        quality: surface_quality(&triangle_quality(mesh)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

    #[test]
    fn cube_report() {
        let r = inspect_surface(&cube(), 30.0);
        assert_eq!((r.points, r.triangles), (8, 12));
        assert!(r.topology.watertight);
        let q = r.quality.unwrap();
        assert!((q.min_angle_deg.min - 45.0).abs() < 1e-12);
        assert_eq!(q.min_angle_deg.histogram.counts, vec![0, 0, 0, 0, 12, 0]);
    }

    #[test]
    fn empty_mesh_report() {
        let r = inspect_surface(&TriMesh::default(), 30.0);
        assert_eq!((r.points, r.triangles), (0, 0));
        assert!(r.bounding_box.is_none());
        assert!(r.quality.is_none());
    }
}
