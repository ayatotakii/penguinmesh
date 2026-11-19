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
