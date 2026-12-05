//! Tetrahedron quality metrics (theory guide, volume meshing 1.2).

use crate::math::{Vec3, cross, dot, norm, sub};

/// Signed volume of a tetrahedron, positive for the orientation in which
/// tetrahedra are kept (see [`super::predicates::orient`]). Rounded: use
/// the exact test to decide a sign.
pub fn tet_volume(p: &[Vec3; 4]) -> f64 {
    let (a, b, c) = (sub(p[0], p[3]), sub(p[1], p[3]), sub(p[2], p[3]));
    dot(a, cross(b, c)) / 6.0
}

/// The six dihedral angles in degrees, about 70.5 each for a regular
/// tetrahedron. The order is that of the edges 01, 02, 03, 12, 13, 23.
pub fn tet_dihedral_angles_deg(p: &[Vec3; 4]) -> [f64; 6] {
    const EDGES: [[usize; 4]; 6] = [
        [0, 1, 2, 3],
        [0, 2, 1, 3],
        [0, 3, 1, 2],
        [1, 2, 0, 3],
        [1, 3, 0, 2],
        [2, 3, 0, 1],
    ];
    EDGES.map(|[i, j, k, l]| {
        // The two faces at the edge ij, each by its normal about the edge.
        let edge = sub(p[j], p[i]);
        let n1 = cross(edge, sub(p[k], p[i]));
        let n2 = cross(edge, sub(p[l], p[i]));
        // atan2 stays accurate for very small and very large angles.
        norm(cross(n1, n2)).atan2(dot(n1, n2)).to_degrees()
    })
}

/// The eight angles between the faces of a pyramid in degrees (section
/// 7.2, V5): the four between the base and a side, in the order of the
/// edges of the base, then the four between two sides, in the order of
/// the corners. `p` is the four corners of the base, going around, and the
/// apex. The base is measured as the plane at right angles to the normal
/// of the quadrilateral, the cross product of its diagonals. A pyramid
/// with sides of regular triangles has about 54.7 and 109.5.
pub fn pyramid_angles_deg(p: &[Vec3; 5]) -> [f64; 8] {
    let apex = p[4];
    let mut normal = cross(sub(p[2], p[0]), sub(p[3], p[1]));
    // Towards the apex.
    let center = [0, 1, 2].map(|k| 0.25 * (p[0][k] + p[1][k] + p[2][k] + p[3][k]));
    if dot(normal, sub(apex, center)) < 0.0 {
        normal = normal.map(|x| -x);
    }
    let mut angles = [0.0; 8];
    for k in 0..4 {
        let (a, b) = (p[k], p[(k + 1) % 4]);
        // At the edge ab of the base: the base by its normal, the side by
        // its own, both as seen going along the edge.
        let edge = sub(b, a);
        let into_base = cross(normal, edge);
        let into_base = if dot(into_base, sub(center, a)) < 0.0 {
            into_base.map(|x| -x)
        } else {
            into_base
        };
        let n1 = cross(edge, into_base);
        let n2 = cross(edge, sub(apex, a));
        angles[k] = norm(cross(n1, n2)).atan2(dot(n1, n2)).to_degrees();
        // At the edge from the corner a to the apex: the sides before and
        // after it.
        let up = sub(apex, a);
        let n1 = cross(up, sub(p[(k + 3) % 4], a));
        let n2 = cross(up, sub(b, a));
        angles[4 + k] = norm(cross(n1, n2)).atan2(dot(n1, n2)).to_degrees();
    }
    angles
}

/// Mean ratio `12·(3V)^(2/3) / (sum of squared edge lengths)`: 1 for a
/// regular tetrahedron, 0 for a flat one, negative for an inverted one.
pub fn tet_mean_ratio(p: &[Vec3; 4]) -> f64 {
    let mut sum_sq = 0.0;
    for i in 0..4 {
        for j in i + 1..4 {
            let e = sub(p[j], p[i]);
            sum_sq += dot(e, e);
        }
    }
    if sum_sq == 0.0 {
        return 0.0;
    }
    let v = 3.0 * tet_volume(p);
    12.0 * v.signum() * v.abs().powf(2.0 / 3.0) / sum_sq
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regular() -> [Vec3; 4] {
        // Positive orientation: det[a-d, b-d, c-d] > 0.
        [
            [-1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
    }

    #[test]
    fn a_regular_tetrahedron_has_the_best_values() {
        let t = regular();
        assert!(tet_volume(&t) > 0.0);
        assert!((tet_volume(&t) - 8.0 / 3.0).abs() < 1e-12);
        for angle in tet_dihedral_angles_deg(&t) {
            assert!((angle - (1.0f64 / 3.0).acos().to_degrees()).abs() < 1e-9);
        }
        assert!((tet_mean_ratio(&t) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_pyramid_with_regular_sides_has_the_angles_of_the_unit_pyramid() {
        let h = 0.5f64.sqrt();
        let corners = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, h],
        ];
        let base = 2f64.sqrt().atan().to_degrees();
        let between = (-1.0f64 / 3.0).acos().to_degrees();
        for upside_down in [false, true] {
            let mut p = corners;
            if upside_down {
                p[4][2] = -h;
            }
            let angles = pyramid_angles_deg(&p);
            assert!(
                angles[..4].iter().all(|a| (a - base).abs() < 1e-9),
                "{angles:?}"
            );
            assert!(
                angles[4..].iter().all(|a| (a - between).abs() < 1e-9),
                "{angles:?}"
            );
        }
        // A low pyramid: flat at the base, wide open between the sides.
        let mut low = corners;
        low[4][2] = 0.5 * 30f64.to_radians().tan();
        let angles = pyramid_angles_deg(&low);
        assert!(
            angles[..4].iter().all(|a| (a - 30.0).abs() < 1e-9),
            "{angles:?}"
        );
        assert!(
            angles[4..].iter().all(|a| (a - 138.59).abs() < 1e-2),
            "{angles:?}"
        );
    }

    #[test]
    fn a_sliver_has_angles_near_0_and_180() {
        // The corners of a square, moved a little up and down in turn.
        let h = 1e-3;
        let t = [[0.0, 0.0, h], [1.0, 1.0, h], [1.0, 0.0, -h], [0.0, 1.0, -h]];
        let angles = tet_dihedral_angles_deg(&t);
        let min = angles.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = angles.iter().cloned().fold(0.0, f64::max);
        assert!(min < 1.0 && max > 179.0, "{angles:?}");
        assert!(tet_mean_ratio(&t).abs() < 0.03);
    }

    #[test]
    fn an_inverted_tetrahedron_has_a_negative_ratio() {
        let mut t = regular();
        t.swap(0, 1);
        assert!(tet_volume(&t) < 0.0);
        assert!((tet_mean_ratio(&t) + 1.0).abs() < 1e-12);
    }
}
