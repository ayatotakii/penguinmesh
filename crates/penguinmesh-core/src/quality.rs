//! Triangle quality metrics.

use serde::Serialize;

use crate::TriMesh;
use crate::math::{Vec3, cross, dot, norm, sub};

/// Smallest interior angle in degrees. 60 for an equilateral triangle,
/// 0 for a degenerate one.
pub fn triangle_min_angle_deg(p: &[Vec3; 3]) -> f64 {
    let mut min = f64::INFINITY;
    for k in 0..3 {
        let u = sub(p[(k + 1) % 3], p[k]);
        let v = sub(p[(k + 2) % 3], p[k]);
        // atan2 stays accurate for very small and very large angles, unlike acos.
        min = min.min(norm(cross(u, v)).atan2(dot(u, v)));
    }
    min.to_degrees()
}

/// Shape quality `4√3·area / (sum of squared edge lengths)`.
/// 1 for an equilateral triangle, 0 for a degenerate one.
pub fn triangle_shape(p: &[Vec3; 3]) -> f64 {
    let (e0, e1, e2) = (sub(p[1], p[0]), sub(p[2], p[1]), sub(p[0], p[2]));
    let sum_sq = dot(e0, e0) + dot(e1, e1) + dot(e2, e2);
    if sum_sq == 0.0 {
        return 0.0;
    }
    let area = 0.5 * norm(cross(e0, sub(p[2], p[0])));
    4.0 * 3f64.sqrt() * area / sum_sq
}

/// Per-triangle quality values of a surface mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleQuality {
    pub min_angle_deg: Vec<f64>,
    pub shape: Vec<f64>,
}

pub fn triangle_quality(mesh: &TriMesh) -> TriangleQuality {
    let corners: Vec<_> = (0..mesh.triangles.len()).map(|t| mesh.corners(t)).collect();
    TriangleQuality {
        min_angle_deg: corners.iter().map(triangle_min_angle_deg).collect(),
        shape: corners.iter().map(triangle_shape).collect(),
    }
}

/// Counts of values in equal-width bins between `lower` and `upper`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Histogram {
    pub lower: f64,
    pub upper: f64,
    pub counts: Vec<usize>,
}

/// Statistics of one quality metric over a mesh.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Summary {
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub histogram: Histogram,
}

/// Summarise values that lie in `[lower, upper]`. Returns `None` when there
/// are no values.
pub fn summarize(values: &[f64], lower: f64, upper: f64, bins: usize) -> Option<Summary> {
    if values.is_empty() {
        return None;
    }
    let mut counts = vec![0; bins];
    let (mut min, mut max, mut sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
    for &v in values {
        min = min.min(v);
        max = max.max(v);
        sum += v;
        let bin = ((v - lower) / (upper - lower) * bins as f64).floor();
        counts[(bin.max(0.0) as usize).min(bins - 1)] += 1;
    }
    Some(Summary {
        min,
        max,
        mean: sum / values.len() as f64,
        histogram: Histogram {
            lower,
            upper,
            counts,
        },
    })
}

/// Quality statistics of a surface mesh.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SurfaceQuality {
    /// Smallest interior angle per triangle, 0 to 60 degrees, in 10 degree bins.
    pub min_angle_deg: Summary,
    /// Shape quality per triangle, 0 to 1, in bins of 0.1.
    pub shape: Summary,
}

/// Returns `None` for a mesh without triangles.
pub fn surface_quality(quality: &TriangleQuality) -> Option<SurfaceQuality> {
    Some(SurfaceQuality {
        min_angle_deg: summarize(&quality.min_angle_deg, 0.0, 60.0, 6)?,
        shape: summarize(&quality.shape, 0.0, 1.0, 10)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    #[test]
    fn equilateral_is_ideal() {
        let p = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 3f64.sqrt() / 2.0, 0.0],
        ];
        assert!(close(triangle_min_angle_deg(&p), 60.0));
        assert!(close(triangle_shape(&p), 1.0));
    }

    #[test]
    fn right_isosceles() {
        let p = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(close(triangle_min_angle_deg(&p), 45.0));
        assert!(close(triangle_shape(&p), 3f64.sqrt() / 2.0));
    }

    #[test]
    fn degenerate_triangles_score_zero() {
        let collinear = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert_eq!(triangle_min_angle_deg(&collinear), 0.0);
        assert_eq!(triangle_shape(&collinear), 0.0);
        let point = [[1.0, 2.0, 3.0]; 3];
        assert_eq!(triangle_min_angle_deg(&point), 0.0);
        assert_eq!(triangle_shape(&point), 0.0);
    }

    #[test]
    fn metrics_do_not_depend_on_scale() {
        let p = [[0.0, 0.0, 0.0], [3e-6, 0.0, 0.0], [1e-6, 2e-6, 1e-6]];
        let q = p.map(|v| v.map(|c| c * 1e9));
        assert!(close(
            triangle_min_angle_deg(&p),
            triangle_min_angle_deg(&q)
        ));
        assert!(close(triangle_shape(&p), triangle_shape(&q)));
    }

    #[test]
    fn summary_bins_include_the_upper_bound() {
        let s = summarize(&[0.0, 5.0, 45.0, 60.0], 0.0, 60.0, 6).unwrap();
        assert_eq!(s.min, 0.0);
        assert_eq!(s.max, 60.0);
        assert_eq!(s.mean, 27.5);
        assert_eq!(s.histogram.counts, vec![2, 0, 0, 0, 1, 1]);
        assert!(summarize(&[], 0.0, 1.0, 10).is_none());
    }
}
