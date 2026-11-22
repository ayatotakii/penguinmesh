//! Basic shapes made inside the program: outer boundaries for the flow
//! around a body, such as a box or a sphere (ADR 0006).

use std::collections::BTreeMap;

use crate::math::Vec3;
use crate::{Error, TriMesh};

/// How often the triangles of the icosahedron are split into four to make
/// a sphere unless told otherwise: 20 * 4^5 = 20480 triangles, which stay
/// within 0.02 % of the radius from the true sphere.
pub const SPHERE_SUBDIVISIONS: u32 = 5;

/// The most splits a sphere may have: 20 * 4^7 = 327680 triangles.
pub const MAX_SPHERE_SUBDIVISIONS: u32 = 7;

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
