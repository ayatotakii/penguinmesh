//! Mesh data structures.

use serde::Serialize;

use crate::math::{Vec3, cross, norm, sub};

/// Triangle surface mesh with shared vertices.
///
/// Triangles index into `points` with `u32`, which halves the memory of the
/// connectivity compared to `usize` and is enough for about 4 billion points.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TriMesh {
    pub points: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
}

/// Axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BoundingBox {
    pub min: Vec3,
    pub max: Vec3,
}

impl TriMesh {
    /// Corner coordinates of triangle `t`.
    pub fn corners(&self, t: usize) -> [Vec3; 3] {
        self.triangles[t].map(|i| self.points[i as usize])
    }

    /// Unit normal of triangle `t`, or `None` if the triangle has no area.
    pub fn unit_normal(&self, t: usize) -> Option<Vec3> {
        let [a, b, c] = self.corners(t);
        let n = cross(sub(b, a), sub(c, a));
        let len = norm(n);
        (len > 0.0).then(|| n.map(|x| x / len))
    }

    /// Bounding box of all points, or `None` for a mesh without points.
    pub fn bounding_box(&self) -> Option<BoundingBox> {
        let (first, rest) = self.points.split_first()?;
        let mut bb = BoundingBox {
            min: *first,
            max: *first,
        };
        for p in rest {
            bb.include(*p);
        }
        Some(bb)
    }
}

impl BoundingBox {
    /// Grow the box so that it contains `p`.
    pub fn include(&mut self, p: Vec3) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(p[k]);
            self.max[k] = self.max[k].max(p[k]);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::cube;

    #[test]
    fn cube_bounding_box_and_normals() {
        let mesh = cube();
        let bb = mesh.bounding_box().unwrap();
        assert_eq!(bb.min, [0.0, 0.0, 0.0]);
        assert_eq!(bb.max, [1.0, 1.0, 1.0]);
        // Every face normal of the test cube must point away from the center.
        for t in 0..mesh.triangles.len() {
            let n = mesh.unit_normal(t).unwrap();
            let [a, _, _] = mesh.corners(t);
            let outward: f64 = (0..3).map(|k| n[k] * (a[k] - 0.5)).sum();
            assert!(outward > 0.0, "triangle {t} points inward");
        }
    }
}
