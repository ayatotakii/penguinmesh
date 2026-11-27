//! Exact geometric tests for tetrahedra (theory guide, volume meshing 2.3
//! and 2.4).
//!
//! Both tests return the sign of a determinant without rounding errors.

use std::cmp::Ordering;

use robust::Coord3D;

use crate::math::Vec3;

fn coord(p: Vec3) -> Coord3D<f64> {
    Coord3D {
        x: p[0],
        y: p[1],
        z: p[2],
    }
}

/// The sign of an exact determinant. Zero may come as `-0.0`, which is
/// zero all the same.
fn sign(determinant: f64) -> Ordering {
    if determinant > 0.0 {
        Ordering::Greater
    } else if determinant < 0.0 {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

/// The side of the plane through `a`, `b`, `c` on which `d` lies: the sign
/// of `det[a-d, b-d, c-d]`, which is six times the signed volume of the
/// tetrahedron. A tetrahedron `[a, b, c, d]` is positive, the way they are
/// all kept, when this is `Greater`; `Equal` means the four points lie in
/// one plane.
pub fn orient(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Ordering {
    sign(robust::orient3d(coord(a), coord(b), coord(c), coord(d)))
}

/// Whether `e` lies inside the sphere through the corners of the positive
/// tetrahedron `[a, b, c, d]`: `Greater` inside, `Less` outside.
///
/// The answer is never `Equal`. When the five points lie on one sphere the
/// test is decided as if the term `x² + y² + z²` of each point were raised
/// by an amount that grows very fast with the number of the point (symbolic
/// perturbation of the in-sphere test only, section 2.4). The points do not
/// move, so no flat tetrahedron comes of it, and the answer depends on the
/// numbers of the points alone. Each point is given with its number; the
/// numbers must differ.
pub fn in_sphere(
    a: (Vec3, u32),
    b: (Vec3, u32),
    c: (Vec3, u32),
    d: (Vec3, u32),
    e: (Vec3, u32),
) -> Ordering {
    let exact = robust::insphere(coord(a.0), coord(b.0), coord(c.0), coord(d.0), coord(e.0));
    match sign(exact) {
        Ordering::Equal => {}
        decided => return decided,
    }
    // The determinant is linear in the raised terms. Raising the term of
    // one point by δ adds δ times the factor below, and the point with the
    // largest number is raised by far the most, so the first factor that is
    // not zero decides.
    let (pa, pb, pc, pd, pe) = (a.0, b.0, c.0, d.0, e.0);
    let mut factors = [
        (a.1, orient(pb, pc, pd, pe).reverse()),
        (b.1, orient(pa, pc, pd, pe)),
        (c.1, orient(pa, pb, pd, pe).reverse()),
        (d.1, orient(pa, pb, pc, pe)),
        // Raising `e` lifts it out of the sphere of a positive tetrahedron.
        (e.1, orient(pa, pb, pc, pd).reverse()),
    ];
    factors.sort_by_key(|&(number, _)| std::cmp::Reverse(number));
    factors
        .iter()
        .map(|&(_, sign)| sign)
        .find(|&sign| sign != Ordering::Equal)
        .expect("the tetrahedron is not flat")
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Vec3 = [0.0, 0.0, 0.0];
    const B: Vec3 = [1.0, 0.0, 0.0];
    const C: Vec3 = [0.0, 1.0, 0.0];
    const D: Vec3 = [0.0, 0.0, 1.0];

    #[test]
    fn orientation_is_the_sign_of_the_volume() {
        // det[a-d, b-d, c-d] of the corner tetrahedron is -1.
        assert_eq!(orient(A, B, C, D), Ordering::Less);
        assert_eq!(orient(A, C, B, D), Ordering::Greater);
        assert_eq!(orient(A, B, C, [0.3, 0.3, 0.0]), Ordering::Equal);
        // A zero that is computed as -0.0 is zero too.
        let far = [-8.5, -8.5, 13.5];
        let on_plane = orient([0.0, 0.0, 5.0], [0.0, 0.0, 4.0], [1.0, 1.0, 4.0], far);
        assert_eq!(on_plane, Ordering::Equal);
    }

    #[test]
    fn orientation_is_exact_near_a_plane() {
        // Far from the origin the plain determinant rounds to zero or to
        // the wrong sign.
        let s = 1e15;
        let (a, b, c) = ([s, s, s], [s + 1.0, s, s], [s, s + 1.0, s]);
        assert_eq!(orient(a, c, b, [s, s, s + 1.0]), Ordering::Greater);
        assert_eq!(orient(a, c, b, [s + 0.25, s + 0.5, s]), Ordering::Equal);
        assert_eq!(orient(a, c, b, [s, s, s - 1.0]), Ordering::Less);
    }

    #[test]
    fn a_point_is_inside_or_outside_the_sphere() {
        let t = [(A, 0), (C, 1), (B, 2), (D, 3)];
        assert_eq!(orient(A, C, B, D), Ordering::Greater);
        let inside = ([0.25, 0.25, 0.25], 4);
        let outside = ([2.0, 2.0, 2.0], 4);
        assert_eq!(in_sphere(t[0], t[1], t[2], t[3], inside), Ordering::Greater);
        assert_eq!(in_sphere(t[0], t[1], t[2], t[3], outside), Ordering::Less);
    }

    #[test]
    fn points_on_one_sphere_are_decided_by_their_numbers() {
        // (1, 1, 0) lies on the sphere through the corner tetrahedron.
        let on = [1.0, 1.0, 0.0];
        let t = |n: [u32; 4]| [(A, n[0]), (C, n[1]), (B, n[2]), (D, n[3])];
        // The point with the largest number is raised the most. Raised, the
        // fifth point leaves the sphere.
        let low = t([0, 1, 2, 3]);
        assert_eq!(
            in_sphere(low[0], low[1], low[2], low[3], (on, 4)),
            Ordering::Less
        );
        // The same five points give the same answer however they are named,
        // as long as the tetrahedron stays positive.
        assert_eq!(
            in_sphere(low[1], low[2], low[0], low[3], (on, 4)),
            Ordering::Less
        );
        // With another numbering the answer may differ, but it is the
        // answer of one consistent set of raised points: of the two ways of
        // splitting the five points into tetrahedra, exactly one is free of
        // points inside spheres.
        for numbers in [
            [0, 1, 2, 3, 4],
            [4, 3, 2, 1, 0],
            [2, 4, 0, 1, 3],
            [3, 0, 4, 2, 1],
        ] {
            let p = [
                (A, numbers[0]),
                (C, numbers[1]),
                (B, numbers[2]),
                (D, numbers[3]),
                (on, numbers[4]),
            ];
            // Split 1: [A, C, B, D] and [on, B, C, D] (they share B, C, D).
            assert_eq!(orient(on, B, C, D), Ordering::Greater);
            let first = in_sphere(p[0], p[1], p[2], p[3], p[4]);
            let second = in_sphere(p[4], p[2], p[1], p[3], p[0]);
            assert_eq!(first, second, "the two tetrahedra agree for {numbers:?}");
        }
    }

    /// Points with whole coordinates, where the tests can be computed
    /// without rounding in another way.
    type Whole = [i64; 3];

    fn float(p: Whole) -> Vec3 {
        p.map(|x| x as f64)
    }

    fn det3(m: [[i128; 3]; 3]) -> i128 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    fn difference(a: Whole, b: Whole) -> [i128; 3] {
        std::array::from_fn(|k| i128::from(a[k] - b[k]))
    }

    fn whole_orient(a: Whole, b: Whole, c: Whole, d: Whole) -> Ordering {
        det3([difference(a, d), difference(b, d), difference(c, d)]).cmp(&0)
    }

    /// The sign of the in-sphere determinant, by its last column.
    fn whole_in_sphere(a: Whole, b: Whole, c: Whole, d: Whole, e: Whole) -> Ordering {
        let rows = [a, b, c, d].map(|p| difference(p, e));
        let lift = rows.map(|r| r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
        let minor = |skip: usize| {
            let kept: Vec<[i128; 3]> = (0..4).filter(|&r| r != skip).map(|r| rows[r]).collect();
            det3([kept[0], kept[1], kept[2]])
        };
        let det =
            -lift[0] * minor(0) + lift[1] * minor(1) - lift[2] * minor(2) + lift[3] * minor(3);
        det.cmp(&0)
    }

    #[test]
    fn the_tests_agree_with_whole_number_arithmetic() {
        let mut state = 12345u64;
        let mut next = move |range: i64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as i64).rem_euclid(2 * range + 1) - range
        };
        // Coordinates large enough that the products are not exact in
        // floating point.
        const SIZE: i64 = 1 << 17;
        let (mut zeros, mut signs) = (0, 0);
        for round in 0..20_000 {
            let [a, b, c] = [(); 3].map(|_| [next(SIZE), next(SIZE), next(SIZE)]);
            // A fourth point in the plane of the three, or one step off it.
            let (i, j) = (next(3), next(3));
            let mut d: Whole =
                std::array::from_fn(|k| a[k] + i * (b[k] - a[k]) + j * (c[k] - a[k]));
            if round % 2 == 1 {
                d[(round / 2) % 3] += next(1);
            }
            let expected = whole_orient(a, b, c, d);
            assert_eq!(orient(float(a), float(b), float(c), float(d)), expected);
            if expected == Ordering::Equal {
                zeros += 1;
            } else {
                signs += 1;
            }
        }
        assert!(
            zeros > 5_000 && signs > 5_000,
            "{zeros} zeros, {signs} signs"
        );

        // Five points on one sphere: corners of a box, moved as a whole,
        // and one of them one step off in half of the rounds.
        let (mut zeros, mut signs) = (0, 0);
        for round in 0..20_000 {
            let half = [
                next(SIZE / 4).abs() + 1,
                next(SIZE / 4).abs() + 1,
                next(SIZE / 4).abs() + 1,
            ];
            let center = [next(SIZE / 2), next(SIZE / 2), next(SIZE / 2)];
            let corner = |n: i64| -> Whole {
                std::array::from_fn(|k| {
                    center[k] + if (n >> k) & 1 == 1 { half[k] } else { -half[k] }
                })
            };
            let first = next(3) + 4;
            let mut p: Vec<Whole> = (0..5).map(|n| corner((first + n * 3) % 8)).collect();
            if round % 2 == 1 {
                p[4][(round / 2) % 3] += next(1);
            }
            match whole_orient(p[0], p[1], p[2], p[3]) {
                Ordering::Equal => continue,
                Ordering::Less => p.swap(0, 1),
                Ordering::Greater => {}
            }
            let expected = whole_in_sphere(p[0], p[1], p[2], p[3], p[4]);
            let exact = robust::insphere(
                coord(float(p[0])),
                coord(float(p[1])),
                coord(float(p[2])),
                coord(float(p[3])),
                coord(float(p[4])),
            );
            assert_eq!(sign(exact), expected, "{p:?}");
            if expected == Ordering::Equal {
                zeros += 1;
            } else {
                signs += 1;
            }
        }
        assert!(
            zeros > 2_000 && signs > 2_000,
            "{zeros} zeros, {signs} signs"
        );
    }
}
