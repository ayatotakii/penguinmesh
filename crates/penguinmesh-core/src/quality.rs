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

/// The quality of a quadrilateral (theory: quad-surface-meshing 1.3).
/// The corners are judged against the quadrilateral's own normal, the
/// cross product of its two diagonals, so the measures follow from the
/// four corners alone. Whether the quadrilateral as a whole faces as the
/// surface does is not told by them: the checks of the surface (oriented,
/// folds) tell that.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadQuality {
    /// `q_J`: smallest corner Jacobian divided by the lengths of its two
    /// edges. 1 for a rectangle, 0 or less for a corner that is not convex.
    pub scaled_jacobian: f64,
    /// `q_C`: smallest corner Jacobian divided by the mean of the squares
    /// of its two edges. 1 for a square only.
    pub condition: f64,
    /// `η`: 1 for right angles, falling to 0 as the angle furthest from a
    /// right angle reaches 0 or 180 degrees.
    pub angle_quality: f64,
    /// Smallest and largest interior angle in degrees. A corner that is
    /// not convex has more than 180 degrees.
    pub min_angle_deg: f64,
    pub max_angle_deg: f64,
    /// `θ_w`: the angle between the normals of the two triangles the
    /// quadrilateral splits into, the larger for the two diagonals, in
    /// degrees.
    pub warp_deg: f64,
    /// Longest edge divided by the shortest.
    pub edge_ratio: f64,
}

/// The normal of a quadrilateral, `n` of quad-surface-meshing 1.3: the
/// cross product of its diagonals, of length 1, or zero when the
/// diagonals are parallel.
pub fn quad_normal(p: &[Vec3; 4]) -> Vec3 {
    let n = cross(sub(p[2], p[0]), sub(p[3], p[1]));
    let length = norm(n);
    if length > 0.0 {
        n.map(|x| x / length)
    } else {
        [0.0; 3]
    }
}

/// theory: quad-surface-meshing 1.3, the measures of the table.
pub fn quad_quality(p: &[Vec3; 4]) -> QuadQuality {
    let normal = quad_normal(p);
    let edge = |k: usize| sub(p[(k + 1) % 4], p[k]);
    let lengths: [f64; 4] = [0, 1, 2, 3].map(|k| norm(edge(k)));
    let (mut scaled, mut condition) = (f64::INFINITY, f64::INFINITY);
    let (mut min_angle, mut max_angle, mut furthest) = (f64::INFINITY, 0.0f64, 0.0f64);
    for k in 0..4 {
        let (before, after) = (edge((k + 3) % 4), edge(k));
        let (lb, la) = (lengths[(k + 3) % 4], lengths[k]);
        let turn_vector = cross(before, after);
        let jacobian = dot(turn_vector, normal);
        scaled = scaled.min(ratio(jacobian, lb * la));
        condition = condition.min(ratio(2.0 * jacobian, lb * lb + la * la));
        // The interior angle is 180 degrees less the turn of the border,
        // which is to the left when the Jacobian is positive.
        let turn = norm(turn_vector)
            .copysign(jacobian)
            .atan2(dot(before, after));
        let angle = std::f64::consts::PI - turn;
        min_angle = min_angle.min(angle);
        max_angle = max_angle.max(angle);
        furthest = furthest.max((std::f64::consts::FRAC_PI_2 - angle).abs());
    }
    let between = |a: Vec3, b: Vec3| norm(cross(a, b)).atan2(dot(a, b));
    let normal = |a: usize, b: usize, c: usize| cross(sub(p[b], p[a]), sub(p[c], p[a]));
    let warp =
        between(normal(0, 1, 2), normal(0, 2, 3)).max(between(normal(0, 1, 3), normal(1, 2, 3)));
    let shortest = lengths.iter().copied().fold(f64::INFINITY, f64::min);
    let longest = lengths.iter().copied().fold(0.0, f64::max);
    QuadQuality {
        scaled_jacobian: scaled,
        condition,
        angle_quality: (1.0 - furthest / std::f64::consts::FRAC_PI_2).max(0.0),
        min_angle_deg: min_angle.to_degrees(),
        max_angle_deg: max_angle.to_degrees(),
        warp_deg: warp.to_degrees(),
        edge_ratio: if shortest > 0.0 {
            longest / shortest
        } else {
            f64::INFINITY
        },
    }
}

/// `x / y`, or 0 when `y` is 0: a corner without length has no shape.
fn ratio(x: f64, y: f64) -> f64 {
    if y > 0.0 { x / y } else { 0.0 }
}

/// Whether every corner Jacobian `J_k = (L_{k-1} × L_k) · n` of a
/// quadrilateral is positive, with `n` its own normal, decided exactly
/// from the four corners (theory: quad-surface-meshing 1.3; 5.2, P3; 9,
/// "geometric decisions").
///
/// With `u = p_{k+1} - p_k`, `e = p_{k+2} - p_k` (the diagonal from the
/// corner) and `f = p_{k-1} - p_{k+1}` (the other diagonal),
/// `L_{k-1} × L_k = u × f` and the cross product of the diagonals is
/// `e × f` at every corner, so the sign of `J_k` is that of
/// `(u × f) · (e × f) = (u·e)(f·f) - (u·f)(e·f)`. This is not an
/// orientation of four points, so it is computed in floating point
/// numbers where their error cannot change the sign, and without
/// rounding otherwise.
pub fn quad_corners_positive(p: &[Vec3; 4]) -> bool {
    (0..4).all(|k| {
        corner_sign(p[k], p[(k + 1) % 4], p[(k + 2) % 4], p[(k + 3) % 4])
            == std::cmp::Ordering::Greater
    })
}

/// The sign of the Jacobian at every corner of a quadrilateral, decided
/// exactly as in [`quad_corners_positive`] (quad-surface-meshing 1.3).
pub(crate) fn quad_corner_signs(p: &[Vec3; 4]) -> [std::cmp::Ordering; 4] {
    [0, 1, 2, 3].map(|k| corner_sign(p[k], p[(k + 1) % 4], p[(k + 2) % 4], p[(k + 3) % 4]))
}

/// The sign of `(u·e)(f·f) - (u·f)(e·f)` for the corner `at` of a
/// quadrilateral, with `u = next - at`, `e = opposite - at` and
/// `f = before - next`.
fn corner_sign(at: Vec3, next: Vec3, opposite: Vec3, before: Vec3) -> std::cmp::Ordering {
    // `u × f` and `e × f`, as the differences of the points they are.
    cross_dot_sign([next, at, before, next], [opposite, at, before, next])
}

/// Whether two triangles face the same way: the sign of the dot product
/// of their normals, `((b-a)×(c-a)) · ((e-d)×(f-d))`, decided exactly.
/// `Greater` when they do; `Equal` when one of them has no area.
pub(crate) fn normals_sign([a, b, c]: [Vec3; 3], [d, e, f]: [Vec3; 3]) -> std::cmp::Ordering {
    cross_dot_sign([b, a, c, a], [e, d, f, d])
}

/// Whether a quadrilateral faces the way a triangle does: the sign of the
/// dot product of the quadrilateral's normal (the cross product of its
/// diagonals, quad-surface-meshing 1.3) and the triangle's normal, decided
/// exactly (theory: layers 6.4, condition 2).
pub(crate) fn quad_faces(p: &[Vec3; 4], [a, b, c]: [Vec3; 3]) -> std::cmp::Ordering {
    cross_dot_sign([p[2], p[0], p[3], p[1]], [b, a, c, a])
}

/// The sign of the dot product of the normal of a triangle and `n`, computed
/// as in [`cross_dot_sign`]: without an error that could change it.
pub(crate) fn normal_sign_along([a, b, c]: [Vec3; 3], n: Vec3) -> std::cmp::Ordering {
    use crate::exact::Expansion;
    let (u, v) = (sub(b, a), sub(c, a));
    // The two products behind each part of the cross product.
    let terms = [0, 1, 2].map(|k| {
        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
        (n[k] * (u[i] * v[j]), n[k] * (u[j] * v[i]))
    });
    let value: f64 = terms.iter().map(|(x, y)| x - y).sum();
    let bound = terms.iter().map(|(x, y)| x.abs() + y.abs()).sum::<f64>() * 2f64.powi(-48);
    if value.abs() > bound {
        return value.partial_cmp(&0.0).expect("a number");
    }
    let vector = |p: Vec3, q: Vec3| [0, 1, 2].map(|i| Expansion::difference(p[i], q[i]));
    let (u, v) = (vector(b, a), vector(c, a));
    (0..3)
        .fold(Expansion::default(), |sum, k| {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            let part = u[i].multiply(&v[j]).add(&u[j].multiply(&v[i]).negate());
            sum.add(&part.multiply(&Expansion::difference(n[k], 0.0)))
        })
        .sign()
}

/// The sign of `(u × v) · (w × x)` for `u = p[0] - p[1]`, `v = p[2] -
/// p[3]`, `w = q[0] - q[1]` and `x = q[2] - q[3]`, which is
/// `(u·w)(v·x) - (u·x)(v·w)`. It is computed in floating point numbers
/// where their error cannot change the sign, and without rounding
/// otherwise.
fn cross_dot_sign(p: [Vec3; 4], q: [Vec3; 4]) -> std::cmp::Ordering {
    use crate::exact::Expansion;
    let (u, v, w, x) = (
        sub(p[0], p[1]),
        sub(p[2], p[3]),
        sub(q[0], q[1]),
        sub(q[2], q[3]),
    );
    let value = dot(u, w) * dot(v, x) - dot(u, x) * dot(v, w);
    // What the terms could be at most, were nothing cancelled. Each of
    // the operations behind `value` is off by at most 2^-53 of its
    // result, so the error is below 2^-48 of this by a wide margin.
    let size = |a: Vec3, b: Vec3| (0..3).map(|i| (a[i] * b[i]).abs()).sum::<f64>();
    let bound = (size(u, w) * size(v, x) + size(u, x) * size(v, w)) * 2f64.powi(-48);
    if value.abs() > bound {
        return value.partial_cmp(&0.0).expect("a number");
    }
    let vector = |a: Vec3, b: Vec3| [0, 1, 2].map(|i| Expansion::difference(a[i], b[i]));
    let (u, v, w, x) = (
        vector(p[0], p[1]),
        vector(p[2], p[3]),
        vector(q[0], q[1]),
        vector(q[2], q[3]),
    );
    let dot = |a: &[Expansion; 3], b: &[Expansion; 3]| {
        (0..3).fold(Expansion::default(), |sum, i| {
            sum.add(&a[i].multiply(&b[i]))
        })
    };
    dot(&u, &w)
        .multiply(&dot(&v, &x))
        .add(&dot(&u, &x).multiply(&dot(&v, &w)).negate())
        .sign()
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

/// Summarize values that lie in `[lower, upper]`. Returns `None` when there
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

    // Surface meshing 6.2, "geometric decisions": the side a triangle faces
    // is decided exactly. The triangles of p, (12, 12) and (24, 24), with p
    // a few units of the last place from (0.5, 0.5), are nearly on one line
    // (Kettner et al. 2008).
    #[test]
    fn the_side_a_triangle_faces_is_decided_exactly() {
        let unit = 2f64.powi(-53);
        let coord = |p: Vec3| robust::Coord { x: p[0], y: p[1] };
        let mut wrong_in_floating_point = 0;
        for i in 0..64 {
            for j in 0..64 {
                let p = [0.5 + f64::from(i) * unit, 0.5 + f64::from(j) * unit, 0.0];
                let t = [p, [12.0, 12.0, 0.0], [24.0, 24.0, 0.0]];
                let exact = robust::orient2d(coord(t[0]), coord(t[1]), coord(t[2]));
                let sign = exact.partial_cmp(&0.0).unwrap();
                assert_eq!(normal_sign_along(t, [0.3, -0.2, 0.7]), sign, "{i} {j}");
                assert_eq!(normal_sign_along(t, [0.0, 0.0, -2.0]), sign.reverse());
                assert_eq!(
                    normal_sign_along(t, [1.0, 1.0, 0.0]),
                    std::cmp::Ordering::Equal
                );
                let rounded = cross(sub(t[1], t[0]), sub(t[2], t[0]))[2];
                wrong_in_floating_point += i32::from(rounded.partial_cmp(&0.0).unwrap() != sign);
            }
        }
        assert!(wrong_in_floating_point > 0);
    }

    /// The sign of `(u·e)(f·f) - (u·f)(e·f)` from points given as
    /// integers, computed in integers, so without any error.
    fn corner_sign_of_integers(
        at: [i128; 3],
        next: [i128; 3],
        opposite: [i128; 3],
        before: [i128; 3],
    ) -> std::cmp::Ordering {
        let sub = |a: [i128; 3], b: [i128; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let dot = |a: [i128; 3], b: [i128; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (u, e, f) = (sub(next, at), sub(opposite, at), sub(before, next));
        (dot(u, e) * dot(f, f) - dot(u, f) * dot(e, f)).cmp(&0)
    }

    /// The sign of a corner of a quadrilateral is the one integer
    /// arithmetic gives, also where floating point numbers would get it
    /// wrong: corners in one line or one plane, nearly so, and far from
    /// the origin, where the differences lose most of their digits.
    #[test]
    fn corner_signs_are_exact() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = |range: i64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % (2 * range as u64 + 1)) as i64 - range
        };
        // Points on a grid of step `step` around `base`: their coordinates
        // are exact in floating point numbers, and `/ step` makes them
        // integers.
        let cases: [(f64, f64, i64); 4] = [
            (0.0, 1.0, 3),
            (0.0, 1.0, 1000),
            (1.0e7, 2f64.powi(-20), 4),
            (-3.0e5, 2f64.powi(-30), 50),
        ];
        let mut exact_path = 0;
        for (base, step, range) in cases {
            for _ in 0..20_000 {
                let ints: [[i64; 3]; 4] =
                    std::array::from_fn(|_| [next(range), next(range), next(range)]);
                let point = |q: [i64; 3]| q.map(|c| base + c as f64 * step);
                let integer = |q: [i64; 3]| q.map(|c| c as i128);
                let p = ints.map(point);
                let expected = corner_sign_of_integers(
                    integer(ints[0]),
                    integer(ints[1]),
                    integer(ints[2]),
                    integer(ints[3]),
                );
                assert_eq!(
                    corner_sign(p[0], p[1], p[2], p[3]),
                    expected,
                    "{ints:?} at {base} by {step}"
                );
                let (u, e, f) = (sub(p[1], p[0]), sub(p[2], p[0]), sub(p[3], p[1]));
                let value = dot(u, e) * dot(f, f) - dot(u, f) * dot(e, f);
                if value.partial_cmp(&0.0) != Some(expected) {
                    exact_path += 1;
                }
            }
        }
        // Corners nearly in one line, with large coordinates: the products
        // are too long for floating point numbers, and the terms cancel.
        for _ in 0..20_000 {
            let start = [next(1 << 24), next(1 << 24), next(1 << 24)];
            let along = [next(1 << 20), next(1 << 20), next(1 << 20)];
            let steps = [0, next(8), next(8), next(8)];
            let shake: [[i64; 3]; 4] = std::array::from_fn(|_| [next(1), next(1), next(1)]);
            let ints: [[i64; 3]; 4] = std::array::from_fn(|k| {
                std::array::from_fn(|i| start[i] + steps[k] * along[i] + shake[k][i])
            });
            let p = ints.map(|q| q.map(|c| c as f64));
            let integer = |q: [i64; 3]| q.map(|c| c as i128);
            let expected = corner_sign_of_integers(
                integer(ints[0]),
                integer(ints[1]),
                integer(ints[2]),
                integer(ints[3]),
            );
            assert_eq!(corner_sign(p[0], p[1], p[2], p[3]), expected, "{ints:?}");
            let (u, e, f) = (sub(p[1], p[0]), sub(p[2], p[0]), sub(p[3], p[1]));
            let value = dot(u, e) * dot(f, f) - dot(u, f) * dot(e, f);
            if value.partial_cmp(&0.0) != Some(expected) {
                exact_path += 1;
            }
        }
        // The cases do reach signs that plain floating point numbers get
        // wrong.
        assert!(exact_path > 0, "no case needed the exact sum");
    }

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
    fn a_square_is_the_ideal_quadrilateral() {
        let p = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
        ];
        let q = quad_quality(&p);
        assert!(close(q.scaled_jacobian, 1.0));
        assert!(close(q.condition, 1.0));
        assert!(close(q.angle_quality, 1.0));
        assert!(close(q.min_angle_deg, 90.0) && close(q.max_angle_deg, 90.0));
        assert!(close(q.warp_deg, 0.0));
        assert!(close(q.edge_ratio, 1.0));
        assert!(quad_corners_positive(&p));
        // Going around the other way it is as convex: its own normal turns
        // with it. Which way it faces is for the checks of the surface.
        let back = [p[3], p[2], p[1], p[0]];
        assert!(quad_corners_positive(&back));
        assert!(close(quad_quality(&back).scaled_jacobian, 1.0));
    }

    #[test]
    fn a_rectangle_and_a_rhombus() {
        let rectangle = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let q = quad_quality(&rectangle);
        assert!(close(q.scaled_jacobian, 1.0));
        assert!(close(q.condition, 2.0 * 4.0 / 17.0));
        assert!(close(q.edge_ratio, 4.0));
        // Two equilateral triangles: 60 and 120 degrees (guide 1.3).
        let h = 3f64.sqrt() / 2.0;
        let rhombus = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.5, h, 0.0],
            [0.5, h, 0.0],
        ];
        let q = quad_quality(&rhombus);
        assert!(close(q.angle_quality, 2.0 / 3.0));
        assert!(close(q.scaled_jacobian, h));
        assert!(close(q.max_angle_deg, 120.0));
    }

    #[test]
    fn a_dart_has_a_corner_that_is_not_convex() {
        let dart = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 2.0, 0.0],
        ];
        let q = quad_quality(&dart);
        assert!(q.scaled_jacobian < 0.0);
        assert!(q.max_angle_deg > 180.0);
        assert_eq!(q.angle_quality, 0.0);
        assert!(!quad_corners_positive(&dart));
        // A corner on a straight line is not convex either.
        let flat = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        assert!(!quad_corners_positive(&flat));
        // A quadrilateral that crosses itself: its diagonals are parallel.
        let crossed = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        assert!(!quad_corners_positive(&crossed));
    }

    // quad-surface-meshing 9: the sign of a corner is decided without
    // rounding errors.
    #[test]
    fn a_corner_almost_straight_is_decided_exactly() {
        // The corner at (1, 0) moved off the straight line by less than
        // rounding keeps, on a quadrilateral far from the origin and not
        // along the axes.
        let quad = |lift: f64| {
            let base = [
                [0.0, 0.0, 0.0],
                [1.0, lift, 0.0],
                [2.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
            ];
            base.map(|[x, y, z]| [3.0 * x + 0.1 * y + 7.0, 0.1 * x - 3.0 * y + 5.0, z + 0.3])
        };
        // In a plane, a quadrilateral is convex when all its corners
        // turn the same way, which the exact orientation in the plane
        // tells. Rounding moves the corner a little; both tests see the
        // same rounded points.
        let coord = |q: Vec3| robust::Coord { x: q[0], y: q[1] };
        let (mut convex, mut not) = (0, 0);
        for step in -8..=8 {
            let p = quad(f64::from(step) * 2f64.powi(-51));
            let turns: Vec<f64> = (0..4)
                .map(|k| {
                    robust::orient2d(coord(p[(k + 3) % 4]), coord(p[k]), coord(p[(k + 1) % 4]))
                })
                .collect();
            let same_way = turns.iter().all(|&t| t < 0.0) || turns.iter().all(|&t| t > 0.0);
            assert_eq!(quad_corners_positive(&p), same_way, "{step}");
            if same_way {
                convex += 1;
            } else {
                not += 1;
            }
        }
        assert!(convex > 0 && not > 0);
    }

    #[test]
    fn a_quadrilateral_out_of_its_plane_is_warped() {
        let p = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
        ];
        let q = quad_quality(&p);
        // Split along 0-2 the halves fold by 60 degrees; along 1-3 by
        // acos(1/sqrt(3)), less.
        assert!(close(q.warp_deg, 60.0), "{q:?}");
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
