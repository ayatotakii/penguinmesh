//! Moving, turning, scaling and mirroring a part (ADR 0012).
//!
//! A part keeps its transform as a setting and the surface it is read from
//! stays as it is: the transform is applied whenever the surface is put
//! together with the others.

use serde::{Deserialize, Serialize};

use crate::math::Vec3;
use crate::{Error, TriMesh};

/// Scale, then rotate about the x, y and z axes in this order, then
/// translate. Scaling and rotating are about the origin of the coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Transform {
    /// Factor along x, y and z. A negative factor mirrors along that axis.
    pub scale: Vec3,
    /// Angles in degrees about the x, y and z axes, applied in this order.
    pub rotate: Vec3,
    pub translate: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    pub const IDENTITY: Transform = Transform {
        scale: [1.0; 3],
        rotate: [0.0; 3],
        translate: [0.0; 3],
    };

    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    /// Whether the numbers make a transform: all finite, no factor zero.
    pub fn check(&self) -> Result<(), Error> {
        let finite = self
            .scale
            .iter()
            .chain(&self.rotate)
            .chain(&self.translate)
            .all(|v| v.is_finite());
        if !finite {
            return Err(Error::InvalidInput(
                "the numbers of a transform must be finite".into(),
            ));
        }
        if self.scale.contains(&0.0) {
            return Err(Error::InvalidInput(
                "a scale factor must not be zero".into(),
            ));
        }
        Ok(())
    }

    /// Whether it mirrors, so that triangles turn over.
    pub fn mirrors(&self) -> bool {
        self.scale.iter().filter(|&&s| s < 0.0).count() % 2 == 1
    }

    /// Where it takes a point. The steps are applied one by one rather than
    /// as one matrix, so that turns by multiples of 90 degrees and factors
    /// of one leave coordinates exactly as they were moved.
    pub fn point(&self, p: Vec3) -> Vec3 {
        let [x, y, z] = [0, 1, 2].map(|k| self.scale[k] * p[k]);
        let (s, c) = sin_cos_deg(self.rotate[0]);
        let [x, y, z] = [x, c * y - s * z, s * y + c * z];
        let (s, c) = sin_cos_deg(self.rotate[1]);
        let [x, y, z] = [c * x + s * z, y, c * z - s * x];
        let (s, c) = sin_cos_deg(self.rotate[2]);
        let [x, y, z] = [c * x - s * y, s * x + c * y, z];
        [
            x + self.translate[0],
            y + self.translate[1],
            z + self.translate[2],
        ]
    }

    /// The surface moved by it. Triangles keep their numbers; if it
    /// mirrors, each triangle's corners are reversed so that it still
    /// faces out.
    pub fn apply(&self, mesh: &TriMesh) -> TriMesh {
        if self.is_identity() {
            return mesh.clone();
        }
        TriMesh {
            points: mesh.points.iter().map(|&p| self.point(p)).collect(),
            triangles: self.triangles(&mesh.triangles),
        }
    }

    /// The corners of `triangles`, reversed if it mirrors.
    pub fn triangles(&self, triangles: &[[u32; 3]]) -> Vec<[u32; 3]> {
        if self.mirrors() {
            triangles.iter().map(|&[a, b, c]| [a, c, b]).collect()
        } else {
            triangles.to_vec()
        }
    }
}

/// Sine and cosine of an angle in degrees, exact for multiples of 90
/// degrees (ADR 0012).
fn sin_cos_deg(deg: f64) -> (f64, f64) {
    let turn = deg.rem_euclid(360.0);
    if turn == 0.0 {
        (0.0, 1.0)
    } else if turn == 90.0 {
        (1.0, 0.0)
    } else if turn == 180.0 {
        (0.0, -1.0)
    } else if turn == 270.0 {
        (-1.0, 0.0)
    } else {
        deg.to_radians().sin_cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_applied_in_order() {
        let t = Transform {
            scale: [2.0, 1.0, 1.0],
            rotate: [0.0, 0.0, 90.0],
            translate: [10.0, 0.0, 0.0],
        };
        // (1, 0, 0) is scaled to (2, 0, 0), turned to (0, 2, 0), moved.
        assert_eq!(t.point([1.0, 0.0, 0.0]), [10.0, 2.0, 0.0]);
    }

    #[test]
    fn quarter_turns_are_exact() {
        let t = Transform {
            rotate: [90.0, -90.0, 270.0],
            ..Transform::IDENTITY
        };
        for p in [[0.1, 0.2, 0.3], [1.0, -3.0, 7.5]] {
            let q = t.point(p);
            for k in 0..3 {
                let matches = p.iter().any(|&v| v == q[k] || v == -q[k]);
                assert!(matches, "{p:?} went to {q:?}");
            }
        }
        // A whole turn changes nothing.
        let whole = Transform {
            rotate: [360.0, 0.0, -720.0],
            ..Transform::IDENTITY
        };
        assert_eq!(whole.point([0.1, 0.2, 0.3]), [0.1, 0.2, 0.3]);
    }

    #[test]
    fn mirroring_turns_triangles_over() {
        let mesh = TriMesh {
            points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]],
        };
        let mirror = Transform {
            scale: [-1.0, 1.0, 1.0],
            ..Transform::IDENTITY
        };
        let moved = mirror.apply(&mesh);
        assert_eq!(moved.triangles, vec![[0, 2, 1]]);
        assert_eq!(moved.points[1], [-1.0, 0.0, 0.0]);
        // Two mirrors are a turn: the triangle keeps its corners.
        let twice = Transform {
            scale: [-1.0, -1.0, 1.0],
            ..Transform::IDENTITY
        };
        assert_eq!(twice.apply(&mesh).triangles, vec![[0, 1, 2]]);
    }

    #[test]
    fn bad_numbers_are_refused() {
        let zero = Transform {
            scale: [1.0, 0.0, 1.0],
            ..Transform::IDENTITY
        };
        assert!(zero.check().is_err());
        let nan = Transform {
            translate: [f64::NAN, 0.0, 0.0],
            ..Transform::IDENTITY
        };
        assert!(nan.check().is_err());
        assert!(Transform::IDENTITY.check().is_ok());
    }
}
