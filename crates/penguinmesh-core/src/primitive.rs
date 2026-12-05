//! Basic shapes made inside the program: outer boundaries for the flow
//! around a body, such as a box or a sphere (ADR 0006).

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::math::Vec3;
use crate::{Error, TriMesh};

/// How often the triangles of the icosahedron are split into four to make
/// a sphere unless told otherwise: 20 * 4^5 = 20480 triangles, which stay
/// within 0.02 % of the radius from the true sphere.
pub const SPHERE_SUBDIVISIONS: u32 = 5;

/// The most splits a sphere may have: 20 * 4^7 = 327680 triangles.
pub const MAX_SPHERE_SUBDIVISIONS: u32 = 7;

/// The meridians and the parallels of a UV sphere unless told otherwise.
pub const UV_SPHERE_SEGMENTS: u32 = 32;
pub const UV_SPHERE_RINGS: u32 = 16;

/// The most meridians and parallels a UV sphere may have.
pub const MAX_UV_SPHERE_DIVISIONS: u32 = 1024;

/// UV sphere: `segments` meridians around the z axis and `rings` bands from
/// pole to pole, as lines of longitude and latitude at equal angles. The
/// bands at the poles are triangles, the others quadrilaterals, each as
/// two triangles: `2 * segments * (rings - 1)` triangles. Facing out.
pub fn uv_sphere_surface(
    center: Vec3,
    radius: f64,
    segments: u32,
    rings: u32,
) -> Result<TriMesh, Error> {
    if !(radius.is_finite() && radius > 0.0 && center.iter().all(|x| x.is_finite())) {
        return Err(Error::InvalidInput(format!(
            "the sphere needs a positive radius, not {radius}"
        )));
    }
    let most = MAX_UV_SPHERE_DIVISIONS;
    if !(3..=most).contains(&segments) || !(2..=most).contains(&rings) {
        return Err(Error::InvalidInput(format!(
            "a UV sphere needs 3 to {most} segments and 2 to {most} rings, not {segments} and \
             {rings}"
        )));
    }
    // The pole at the top, the parallels from there down, the other pole.
    let mut points = vec![[center[0], center[1], center[2] + radius]];
    for ring in 1..rings {
        let (down, out) = turn(ring, 2 * rings);
        for segment in 0..segments {
            let (along_x, along_y) = turn(segment, segments);
            points.push([
                center[0] + radius * out * along_x,
                center[1] + radius * out * along_y,
                center[2] + radius * down,
            ]);
        }
    }
    points.push([center[0], center[1], center[2] - radius]);
    let at = |ring: u32, segment: u32| 1 + (ring - 1) * segments + segment % segments;
    let last = (points.len() - 1) as u32;
    let mut triangles = Vec::new();
    for segment in 0..segments {
        triangles.push([0, at(1, segment), at(1, segment + 1)]);
        for ring in 1..rings - 1 {
            let (a, b) = (at(ring, segment), at(ring, segment + 1));
            let (c, d) = (at(ring + 1, segment + 1), at(ring + 1, segment));
            triangles.extend([[a, d, c], [a, c, b]]);
        }
        triangles.push([last, at(rings - 1, segment + 1), at(rings - 1, segment)]);
    }
    Ok(TriMesh { points, triangles })
}

/// The cosine and the sine of `part` of `whole` equal parts of a turn.
/// They are found from the angle as it is mirrored into the first eighth
/// of a turn: at angles that are mirror images of each other across the
/// axes or the lines halfway between them, they have the same sizes, and
/// on an axis they are 0 and 1 exactly. A point of a sphere made with
/// them that belongs in a plane through its center across an axis lies in
/// it, and the sphere can be cut there along its edges.
fn turn(part: u32, whole: u32) -> (f64, f64) {
    // Quarter turns, and what is left of a quarter turn in parts of it.
    let fourfold = 4 * u64::from(part % whole);
    let whole = u64::from(whole);
    let (quarters, rest) = (fourfold / whole, fourfold % whole);
    let eighth = |rest: u64| {
        let angle = std::f64::consts::FRAC_PI_2 * rest as f64 / whole as f64;
        (angle.cos(), angle.sin())
    };
    let (cos, sin) = match (2 * rest).cmp(&whole) {
        _ if rest == 0 => (1.0, 0.0),
        Ordering::Less => eighth(rest),
        Ordering::Equal => (
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ),
        Ordering::Greater => {
            let (cos, sin) = eighth(whole - rest);
            (sin, cos)
        }
    };
    match quarters {
        0 => (cos, sin),
        1 => (-sin, cos),
        2 => (-cos, -sin),
        _ => (sin, -cos),
    }
}

/// Box between two opposite corners, two triangles per face, facing out.
pub fn box_surface(min: Vec3, max: Vec3) -> Result<TriMesh, Error> {
    if (0..3).any(|k| !(min[k].is_finite() && max[k].is_finite() && min[k] < max[k])) {
        return Err(Error::InvalidInput(format!(
            "the box needs a smaller and a larger corner, not {min:?} and {max:?}"
        )));
    }
    // Point index is x + 2y + 4z, with 0 for the smaller and 1 for the
    // larger coordinate.
    let points = (0..8usize)
        .map(|i| [0, 1, 2].map(|k| if (i >> k) & 1 == 0 { min[k] } else { max[k] }))
        .collect();
    let triangles = vec![
        [0, 2, 3],
        [0, 3, 1],
        [4, 5, 7],
        [4, 7, 6],
        [0, 1, 5],
        [0, 5, 4],
        [2, 7, 3],
        [2, 6, 7],
        [0, 4, 6],
        [0, 6, 2],
        [1, 3, 7],
        [1, 7, 5],
    ];
    Ok(TriMesh { points, triangles })
}

/// Sphere: an icosahedron whose triangles are split into four
/// `subdivisions` times, with the new points pushed out onto the sphere:
/// 20 * 4^subdivisions triangles. Facing out.
pub fn sphere_surface(center: Vec3, radius: f64, subdivisions: u32) -> Result<TriMesh, Error> {
    if !(radius.is_finite() && radius > 0.0 && center.iter().all(|x| x.is_finite())) {
        return Err(Error::InvalidInput(format!(
            "the sphere needs a positive radius, not {radius}"
        )));
    }
    if subdivisions > MAX_SPHERE_SUBDIVISIONS {
        return Err(Error::InvalidInput(format!(
            "a sphere is split {subdivisions} times; at most {MAX_SPHERE_SUBDIVISIONS} \
             ({} triangles)",
            20 * 4usize.pow(MAX_SPHERE_SUBDIVISIONS)
        )));
    }
    let unit = |p: Vec3| {
        let length = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        p.map(|x| x / length)
    };
    let t = (1.0 + 5f64.sqrt()) / 2.0;
    let mut points: Vec<Vec3> = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ]
    .into_iter()
    .map(unit)
    .collect();
    let mut triangles: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdivisions {
        let mut middles: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut middle = |a: u32, b: u32, points: &mut Vec<Vec3>| {
            *middles.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (p, q) = (points[a as usize], points[b as usize]);
                points.push(unit([p[0] + q[0], p[1] + q[1], p[2] + q[2]]));
                points.len() as u32 - 1
            })
        };
        let mut finer = Vec::with_capacity(triangles.len() * 4);
        for [a, b, c] in triangles {
            let ab = middle(a, b, &mut points);
            let bc = middle(b, c, &mut points);
            let ca = middle(c, a, &mut points);
            finer.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        triangles = finer;
    }
    let points = points
        .into_iter()
        .map(|p| [0, 1, 2].map(|k| center[k] + radius * p[k]))
        .collect();
    Ok(TriMesh { points, triangles })
}

#[cfg(test)]
mod tests {
    use super::*;

    // A UV sphere is closed, faces out, and has its points on the sphere.
    #[test]
    fn a_uv_sphere_is_closed_and_faces_out() {
        let (center, radius) = ([0.5, -1.0, 2.0], 1.5);
        for (segments, rings) in [(3, 2), (8, 4), (32, 16)] {
            let sphere = uv_sphere_surface(center, radius, segments, rings).unwrap();
            assert_eq!(sphere.triangles.len() as u32, 2 * segments * (rings - 1));
            assert_eq!(sphere.points.len() as u32, segments * (rings - 1) + 2);
            let mut edges = std::collections::BTreeMap::new();
            let mut volume = 0.0;
            for t in &sphere.triangles {
                for k in 0..3 {
                    *edges.entry((t[k], t[(k + 1) % 3])).or_insert(0) += 1;
                }
                let [a, b, c] = t.map(|v| {
                    let p = sphere.points[v as usize];
                    [p[0] - center[0], p[1] - center[1], p[2] - center[2]]
                });
                volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0;
            }
            // Every edge once each way.
            assert!(
                edges
                    .iter()
                    .all(|(&(a, b), &n)| n == 1 && edges.contains_key(&(b, a)))
            );
            let ball = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
            assert!(volume > 0.0 && volume <= ball, "{volume}");
            if segments == 32 {
                assert!(volume > 0.97 * ball);
            }
            for p in &sphere.points {
                let d = (0..3)
                    .map(|k| (p[k] - center[k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                assert!((d - radius).abs() < 1e-12);
            }
        }
        assert!(uv_sphere_surface(center, radius, 2, 4).is_err());
        assert!(uv_sphere_surface(center, radius, 8, 1).is_err());
    }

    // The points on the equator of a UV sphere lay beside the plane
    // through its center by the rounding of the cosine of a right angle,
    // and a cut there (as at a plane of symmetry) left triangles without
    // area along it. The points that belong in a plane through the center
    // across an axis lie in it, and the others are mirror images of each
    // other across it.
    #[test]
    fn a_uv_sphere_is_the_same_on_both_sides_of_the_planes_through_its_center() {
        for (segments, rings) in [(32, 16), (12, 6), (8, 5), (5, 4), (36, 18)] {
            let sphere = uv_sphere_surface([0.0; 3], 0.5, segments, rings).unwrap();
            let at = |ring: u32, segment: u32| {
                sphere.points[(1 + (ring - 1) * segments + segment % segments) as usize]
            };
            for ring in 1..rings {
                for segment in 0..segments {
                    let [x, y, z] = at(ring, segment);
                    // Across z = 0, y = 0 and, with an even number of
                    // meridians, x = 0.
                    assert_eq!(at(rings - ring, segment), [x, y, -z]);
                    assert_eq!(at(ring, segments - segment), [x, -y, z]);
                    if segments % 2 == 0 {
                        assert_eq!(at(ring, segments / 2 + segments - segment), [-x, y, z]);
                    }
                }
            }
        }
        // Cut along its equator, half of it is left as it was.
        let sphere = uv_sphere_surface([0.25, -1.0, 2.0], 0.5, 32, 16).unwrap();
        let cut = crate::knife::Cut {
            axis: 2,
            at: 2.0,
            keep_above: true,
            within: 0.0,
        };
        let half = crate::knife::cut(&sphere, &cut).mesh;
        assert_eq!(half.triangles.len(), sphere.triangles.len() / 2);
        assert!(half.points.iter().all(|p| sphere.points.contains(p)));
    }
    use crate::topology::analyze_topology;

    /// Volume enclosed by a closed surface that faces out.
    fn volume(mesh: &TriMesh) -> f64 {
        (0..mesh.triangles.len())
            .map(|t| {
                let [a, b, c] = mesh.corners(t);
                (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum()
    }

    #[test]
    fn box_is_closed_and_faces_out() {
        let mesh = box_surface([-1.0, 0.0, 2.0], [1.0, 3.0, 2.5]).unwrap();
        let report = analyze_topology(&mesh, 30.0);
        assert_eq!(report.boundary_edges, 0);
        assert_eq!(report.misoriented_edges, 0);
        assert!((volume(&mesh) - 2.0 * 3.0 * 0.5).abs() < 1e-12);
    }

    #[test]
    fn sphere_is_closed_faces_out_and_is_round() {
        let (center, radius) = ([1.0, -2.0, 0.5], 3.0);
        let mesh = sphere_surface(center, radius, SPHERE_SUBDIVISIONS).unwrap();
        assert_eq!(mesh.triangles.len(), 20 * 4usize.pow(SPHERE_SUBDIVISIONS));
        let report = analyze_topology(&mesh, 30.0);
        assert_eq!(report.boundary_edges, 0);
        assert_eq!(report.misoriented_edges, 0);
        assert_eq!(report.feature_edges, 0);
        let exact = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
        let found = volume(&mesh);
        assert!(found > 0.0 && (found - exact).abs() < 1e-3 * exact);
    }

    #[test]
    fn shapes_without_size_are_rejected() {
        assert!(box_surface([0.0; 3], [1.0, 0.0, 1.0]).is_err());
        assert!(sphere_surface([0.0; 3], 0.0, SPHERE_SUBDIVISIONS).is_err());
    }

    // The number of splits is chosen: each one makes four triangles of one.
    #[test]
    fn a_sphere_has_as_many_triangles_as_it_is_split() {
        for subdivisions in 0..=2 {
            let mesh = sphere_surface([0.0; 3], 1.0, subdivisions).unwrap();
            assert_eq!(mesh.triangles.len(), 20 * 4usize.pow(subdivisions));
            assert_eq!(analyze_topology(&mesh, 30.0).boundary_edges, 0);
        }
        assert!(sphere_surface([0.0; 3], 1.0, MAX_SPHERE_SUBDIVISIONS + 1).is_err());
    }
}
