//! Size regions: places in space where the volume mesh is to be finer,
//! given by a simple shape and a target edge length. A region is no part:
//! it has no surface in the mesh and no ridges. It lowers the target size
//! of the volume mesh (theory guide "体積メッシュ生成", 6.2 step 5; the
//! upper limit `h` of the guide of the hierarchical grid, 4.1) to its size
//! inside it, and to its size plus the gradation times the distance from
//! it outside.

use serde::{Deserialize, Serialize};

use crate::Error;
use crate::math::Vec3;

/// The shape of a size region.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegionShape {
    /// A box along the axes between two opposite corners.
    Box {
        min: Vec3,
        max: Vec3,
    },
    Sphere {
        center: Vec3,
        radius: f64,
    },
    /// A cylinder about the line from one point to another.
    Cylinder {
        from: Vec3,
        to: Vec3,
        radius: f64,
    },
}

/// A size region: its shape and the target edge length in it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SizeRegion {
    pub shape: RegionShape,
    pub size: f64,
}

fn finite(p: &Vec3) -> bool {
    p.iter().all(|x| x.is_finite())
}

impl RegionShape {
    /// The name of the kind of shape, as the command line and the log of
    /// the window have it.
    pub fn kind(&self) -> &'static str {
        match self {
            RegionShape::Box { .. } => "box",
            RegionShape::Sphere { .. } => "sphere",
            RegionShape::Cylinder { .. } => "cylinder",
        }
    }

    /// Whether the shape has an inside.
    pub fn check(&self) -> Result<(), Error> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let sound = match self {
            RegionShape::Box { min, max } => {
                finite(min) && finite(max) && (0..3).all(|k| min[k] < max[k])
            }
            RegionShape::Sphere { center, radius } => finite(center) && positive(*radius),
            RegionShape::Cylinder { from, to, radius } => {
                finite(from) && finite(to) && from != to && positive(*radius)
            }
        };
        if sound {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!(
                "the {} of a size region has no inside: {self:?}",
                self.kind()
            )))
        }
    }

    /// The distance from a point to the shape: 0 inside it and on it.
    pub fn distance(&self, p: Vec3) -> f64 {
        match *self {
            RegionShape::Box { min, max } => (0..3)
                .map(|k| (min[k] - p[k]).max(p[k] - max[k]).max(0.0).powi(2))
                .sum::<f64>()
                .sqrt(),
            RegionShape::Sphere { center, radius } => {
                let d = (0..3)
                    .map(|k| (p[k] - center[k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                (d - radius).max(0.0)
            }
            RegionShape::Cylinder { from, to, radius } => {
                let axis = [0, 1, 2].map(|k| to[k] - from[k]);
                let length = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
                let rel = [0, 1, 2].map(|k| p[k] - from[k]);
                // Along the axis, and away from it.
                let along = (0..3).map(|k| rel[k] * axis[k]).sum::<f64>() / length;
                let across = (0..3)
                    .map(|k| (rel[k] - along * axis[k] / length).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let beyond = (-along).max(along - length).max(0.0);
                let outside = (across - radius).max(0.0);
                (beyond * beyond + outside * outside).sqrt()
            }
        }
    }

    /// Lines that show the shape, each by its two ends: the edges of a
    /// box, three circles of a sphere, the two circles of a cylinder and
    /// four lines along it.
    pub fn outline(&self) -> Vec<[Vec3; 2]> {
        const STEPS: usize = 48;
        let circle = |center: Vec3, u: Vec3, v: Vec3, radius: f64| -> Vec<[Vec3; 2]> {
            let at = |n: usize| {
                let angle = std::f64::consts::TAU * n as f64 / STEPS as f64;
                [0, 1, 2].map(|k| center[k] + radius * (angle.cos() * u[k] + angle.sin() * v[k]))
            };
            (0..STEPS).map(|n| [at(n), at(n + 1)]).collect()
        };
        match *self {
            RegionShape::Box { min, max } => {
                let corner =
                    |n: usize| [0, 1, 2].map(|k| if n >> k & 1 == 0 { min[k] } else { max[k] });
                let mut lines = Vec::new();
                for n in 0..8 {
                    for k in 0..3 {
                        if n >> k & 1 == 0 {
                            lines.push([corner(n), corner(n | 1 << k)]);
                        }
                    }
                }
                lines
            }
            RegionShape::Sphere { center, radius } => {
                let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                (0..3)
                    .flat_map(|k| circle(center, axes[(k + 1) % 3], axes[(k + 2) % 3], radius))
                    .collect()
            }
            RegionShape::Cylinder { from, to, radius } => {
                let axis = [0, 1, 2].map(|k| to[k] - from[k]);
                let length = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
                let w = axis.map(|x| x / length);
                // Two directions across the axis: from the axis of the
                // frame that the cylinder is least along.
                let least = (0..3)
                    .min_by(|&a, &b| w[a].abs().total_cmp(&w[b].abs()))
                    .unwrap_or(0);
                let mut e = [0.0; 3];
                e[least] = 1.0;
                let cross = |a: Vec3, b: Vec3| {
                    [
                        a[1] * b[2] - a[2] * b[1],
                        a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0],
                    ]
                };
                let u = cross(w, e);
                let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                let u = u.map(|x| x / norm);
                let v = cross(w, u);
                let mut lines = circle(from, u, v, radius);
                lines.extend(circle(to, u, v, radius));
                for (a, b) in [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)] {
                    let off = [0, 1, 2].map(|k| radius * (a * u[k] + b * v[k]));
                    lines.push([
                        [0, 1, 2].map(|k| from[k] + off[k]),
                        [0, 1, 2].map(|k| to[k] + off[k]),
                    ]);
                }
                lines
            }
        }
    }
}

impl SizeRegion {
    pub fn check(&self) -> Result<(), Error> {
        self.shape.check()?;
        if !(self.size.is_finite() && self.size > 0.0) {
            return Err(Error::InvalidInput(format!(
                "the size of a size region must be positive, not {}",
                self.size
            )));
        }
        Ok(())
    }

    /// The most the target size can be at a point for this region: its
    /// size inside it, growing by `gradation` per unit of distance from
    /// it. Without growth it bounds the size inside it alone.
    pub fn size_at(&self, p: Vec3, gradation: f64) -> f64 {
        let distance = self.shape.distance(p);
        if distance == 0.0 {
            self.size
        } else if gradation > 0.0 {
            self.size + gradation * distance
        } else {
            f64::INFINITY
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_distance_to_a_shape_is_zero_inside_it() {
        let cube = RegionShape::Box {
            min: [0.0; 3],
            max: [2.0, 1.0, 1.0],
        };
        assert_eq!(cube.distance([1.0, 0.5, 0.5]), 0.0);
        assert_eq!(cube.distance([3.0, 0.5, 0.5]), 1.0);
        assert!((cube.distance([3.0, 2.0, 0.5]) - 2f64.sqrt()).abs() < 1e-12);
        let ball = RegionShape::Sphere {
            center: [1.0, 1.0, 1.0],
            radius: 0.5,
        };
        assert_eq!(ball.distance([1.2, 1.0, 1.0]), 0.0);
        assert!((ball.distance([3.0, 1.0, 1.0]) - 1.5).abs() < 1e-12);
        let pipe = RegionShape::Cylinder {
            from: [0.0; 3],
            to: [0.0, 0.0, 4.0],
            radius: 1.0,
        };
        assert_eq!(pipe.distance([0.5, 0.5, 2.0]), 0.0);
        assert!((pipe.distance([3.0, 0.0, 2.0]) - 2.0).abs() < 1e-12);
        assert!((pipe.distance([0.0, 0.0, -1.5]) - 1.5).abs() < 1e-12);
        assert!((pipe.distance([4.0, 0.0, 8.0]) - 5.0).abs() < 1e-12);
        // A region bounds the size by its own inside, and by more further
        // away.
        let region = SizeRegion {
            shape: cube,
            size: 0.1,
        };
        assert_eq!(region.size_at([1.0, 0.5, 0.5], 0.25), 0.1);
        assert_eq!(region.size_at([3.0, 0.5, 0.5], 0.25), 0.35);
        assert_eq!(region.size_at([3.0, 0.5, 0.5], 0.0), f64::INFINITY);
        // Shapes without an inside are refused.
        assert!(
            RegionShape::Box {
                min: [0.0; 3],
                max: [1.0, 0.0, 1.0]
            }
            .check()
            .is_err()
        );
        assert!(
            RegionShape::Cylinder {
                from: [1.0; 3],
                to: [1.0; 3],
                radius: 1.0
            }
            .check()
            .is_err()
        );
        assert!(
            SizeRegion {
                shape: ball,
                size: 0.0
            }
            .check()
            .is_err()
        );
        // The lines of the outlines lie on the shapes.
        for shape in [cube, ball, pipe] {
            for [a, b] in shape.outline() {
                assert!(shape.distance(a) < 1e-9 && shape.distance(b) < 1e-9);
            }
        }
    }
}
