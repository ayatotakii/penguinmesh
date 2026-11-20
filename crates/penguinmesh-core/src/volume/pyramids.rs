//! Pyramids on the quadrilaterals of a surface (theory guide, volume
//! meshing 7): one on every quadrilateral, on the side that is filled, and
//! tetrahedra in the rest of the region, which the sides of the pyramids
//! bound in place of the quadrilaterals.

use std::cmp::Ordering;
use std::f64::consts::{FRAC_PI_2, PI};

use super::fill::{
    VolumeMesh, VolumeOptions, VolumeProgress, VolumeStage, check_input, check_options,
    fill_watched, regions,
};
use super::predicates::orient;
use super::work::face_key;
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::surface::{Quads, intersecting_triangles};
use crate::{Error, TriMesh};

/// `N_p` (section 7.4): how often the pyramids that cut something are
/// made half as high before giving up.
const HALVINGS: usize = 6;

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// The side of a quadrilateral that is filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    /// The side its corners go round counterclockwise as seen from.
    Front,
    Back,
}

/// A quadrilateral of the surface with what its pyramid is placed by.
struct Base {
    corners: [u32; 4],
    side: Side,
    centre: Vec3,
    /// Unit normal, towards the side that is filled.
    normal: Vec3,
    height: f64,
}

/// As [`fill_with_quads_watched`], without anyone watching.
pub fn fill_with_quads(
    surface: &TriMesh,
    quads: &Quads,
    options: &VolumeOptions,
) -> Result<VolumeMesh, Error> {
    fill_with_quads_watched(surface, quads, options, &mut |_| true)
}

/// Fill the region enclosed by `surface` with pyramids on its
/// quadrilaterals and tetrahedra everywhere else (chapter 7). The
/// quadrilaterals are in `surface` as two triangles each, as `quads` says.
/// Without quadrilaterals this is [`fill_watched`].
///
/// The points of the result are those of the surface, then the apexes of
/// the pyramids in the order of the quadrilaterals, then the points added
/// inside.
pub fn fill_with_quads_watched(
    surface: &TriMesh,
    quads: &Quads,
    options: &VolumeOptions,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    if quads.corners.is_empty() {
        return fill_watched(surface, options, watch);
    }
    check_input(surface)?;
    check_options(options)?;
    check_quads(surface, quads)?;
    // Step P1: the side of every quadrilateral that is filled.
    let sides = filled_sides(surface, quads, watch)?;
    // Step P2: where the apexes go.
    let mut bases = place(surface, quads, &sides);
    // Step P3: the surface with the sides of the pyramids in place of the
    // quadrilaterals must not cut itself.
    let mut tries = 0;
    let bounded = loop {
        let (bounded, owner) = with_sides(surface, quads, &bases);
        let cuts = intersecting_triangles(&bounded);
        if cuts.is_empty() {
            break bounded;
        }
        // The pyramids that have a side among the triangles that cut.
        let mut low: Vec<usize> = Vec::new();
        for pair in &cuts {
            let owners = pair.map(|t| owner[t as usize]);
            if owners.iter().all(|o| o.is_none()) {
                return Err(Error::Failed(format!(
                    "the surface cuts itself: {} pairs of triangles pass through each other \
                     (first: at {:?})",
                    cuts.len(),
                    bounded.points[bounded.triangles[pair[0] as usize][0] as usize]
                )));
            }
            low.extend(owners.iter().flatten());
        }
        low.sort_unstable();
        low.dedup();
        if tries == HALVINGS {
            let first = &bases[low[0]];
            return Err(Error::Failed(format!(
                "the pyramids on {} quadrilaterals cut the surface or each other even at a \
                 {}th of their height (first: the quadrilateral at {:?}); the faces there are \
                 too close for pyramids",
                low.len(),
                1usize << HALVINGS,
                first.centre
            )));
        }
        tries += 1;
        for b in low {
            bases[b].height *= 0.5;
        }
    };
    // Step P4: tetrahedra in what the sides of the pyramids bound.
    let mut mesh = fill_watched(&bounded, options, watch)?;
    let first_apex = surface.points.len() as u32;
    mesh.pyramids = bases
        .iter()
        .enumerate()
        .map(|(k, base)| {
            let [a, b, c, d] = base.corners;
            let apex = first_apex + k as u32;
            // Positive: three corners in a row and the apex are a positive
            // tetrahedron, the apex behind the corners going round.
            match base.side {
                Side::Front => [a, d, c, b, apex],
                Side::Back => [a, b, c, d, apex],
            }
        })
        .collect();
    Ok(mesh)
}

/// Every quadrilateral must be two triangles of the surface that hold its
/// corners.
fn check_quads(surface: &TriMesh, quads: &Quads) -> Result<(), Error> {
    if quads.corners.len() != quads.triangles.len() {
        return Err(Error::InvalidInput(
            "every quadrilateral needs its two triangles".into(),
        ));
    }
    let mut taken = vec![false; surface.triangles.len()];
    for (q, (corners, halves)) in quads.corners.iter().zip(&quads.triangles).enumerate() {
        for &t in halves {
            let fine = surface.triangles.get(t as usize).is_some_and(|tri| {
                tri.iter().all(|v| corners.contains(v))
                    && !std::mem::replace(&mut taken[t as usize], true)
            });
            if !fine {
                return Err(Error::InvalidInput(format!(
                    "quadrilateral {q} is not two triangles of the surface of its own"
                )));
            }
        }
    }
    Ok(())
}

/// Step P1: steps 1 to 4 on the surface with its quadrilaterals as two
/// triangles each tell on which side of every quadrilateral tetrahedra
/// were left. `None` for a quadrilateral with no filled region at it.
fn filled_sides(
    surface: &TriMesh,
    quads: &Quads,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<Vec<Option<Side>>, Error> {
    // This pass is a small part of the whole: it tells nothing of how far
    // the generation is, but it can be stopped.
    let mesh = regions(surface, &mut |progress| {
        watch(VolumeProgress {
            stage: VolumeStage::Triangulating,
            fraction: 0.0,
            ..progress
        })
    })?;
    // The first triangle of every quadrilateral, by its sorted points.
    let mut wanted: Vec<([u32; 3], usize)> = quads
        .triangles
        .iter()
        .enumerate()
        .map(|(q, halves)| {
            let mut key = surface.triangles[halves[0] as usize];
            key.sort_unstable();
            (key, q)
        })
        .collect();
    wanted.sort_unstable();
    let mut front = vec![false; quads.corners.len()];
    let mut back = vec![false; quads.corners.len()];
    for tet in mesh.live() {
        let corners = mesh.tets[tet as usize];
        for slot in 0..4 {
            let key = face_key(corners, slot);
            let Ok(at) = wanted.binary_search_by(|w| w.0.cmp(&key)) else {
                continue;
            };
            let q = wanted[at].1;
            let [a, b, c] = surface.triangles[quads.triangles[q][0] as usize]
                .map(|v| surface.points[v as usize]);
            // The fourth point lies in front of a triangle, where its
            // corners go round counterclockwise, when the four are a
            // negative tetrahedron.
            match orient(a, b, c, mesh.points[corners[slot] as usize]) {
                Ordering::Less => front[q] = true,
                Ordering::Greater => back[q] = true,
                Ordering::Equal => {}
            }
        }
    }
    front
        .iter()
        .zip(&back)
        .enumerate()
        .map(|(q, sides)| match sides {
            (true, true) => Err(Error::Failed(format!(
                "quadrilateral {q} has regions to fill on both sides: pyramids on both sides of \
                 a face are not made yet"
            ))),
            (true, false) => Ok(Some(Side::Front)),
            (false, true) => Ok(Some(Side::Back)),
            (false, false) => Ok(None),
        })
        .collect()
}

/// Step P2: the pyramids, each with the height of the unit pyramid unless
/// the faces next to its quadrilateral leave less room. Quadrilaterals
/// without a filled side get none.
fn place(surface: &TriMesh, quads: &Quads, sides: &[Option<Side>]) -> Vec<Base> {
    let point = |v: u32| surface.points[v as usize];
    // The quadrilateral every triangle is half of.
    let mut quad_of = vec![usize::MAX; surface.triangles.len()];
    for (q, halves) in quads.triangles.iter().enumerate() {
        for &t in halves {
            quad_of[t as usize] = q;
        }
    }
    // The triangles at every edge of the surface.
    let mut at_edge: Vec<((u32, u32), u32)> = Vec::with_capacity(3 * surface.triangles.len());
    for (t, tri) in surface.triangles.iter().enumerate() {
        for k in 0..3 {
            let (u, v) = (tri[k], tri[(k + 1) % 3]);
            at_edge.push(((u.min(v), u.max(v)), t as u32));
        }
    }
    at_edge.sort_unstable();
    let centre_of = |q: usize| {
        let c = quads.corners[q].map(point);
        scale(add(add(c[0], c[1]), add(c[2], c[3])), 0.25)
    };
    let mut bases = Vec::new();
    for (q, corners) in quads.corners.iter().enumerate() {
        let Some(side) = sides[q] else {
            continue;
        };
        let c = corners.map(point);
        let centre = centre_of(q);
        let across = cross(sub(c[2], c[0]), sub(c[3], c[1]));
        let area = 0.5 * norm(across);
        let inward = match side {
            Side::Front => 1.0,
            Side::Back => -1.0,
        };
        let normal = scale(across, inward / norm(across));
        let mut height = (0.5 * area).sqrt();
        for k in 0..4 {
            let (u, v) = (corners[k], corners[(k + 1) % 4]);
            let key = (u.min(v), u.max(v));
            let first = at_edge.partition_point(|e| e.0 < key);
            // The face on the other side of the edge.
            let Some(&(_, other)) = at_edge[first..]
                .iter()
                .take_while(|e| e.0 == key)
                .find(|e| quad_of[e.1 as usize] != q)
            else {
                continue;
            };
            let neighbour = quad_of[other as usize];
            let (their_centre, shares) = if neighbour == usize::MAX {
                let [a, b, c] = surface.triangles[other as usize].map(point);
                (scale(add(add(a, b), c), 1.0 / 3.0), 2.0)
            } else if sides[neighbour] == Some(side) {
                // It gets a pyramid of its own on this side.
                (centre_of(neighbour), 3.0)
            } else {
                (centre_of(neighbour), 2.0)
            };
            // Across the edge: the directions into this quadrilateral and
            // into the face next to it, both at right angles to the edge.
            let along = sub(point(v), point(u));
            let along = scale(along, 1.0 / norm(along));
            let from_edge = |x: Vec3| {
                let d = sub(x, point(u));
                sub(d, scale(along, dot(d, along)))
            };
            let mine = from_edge(centre);
            let reach = norm(mine);
            let theirs = from_edge(their_centre);
            // The angle of the region at the edge, from this quadrilateral
            // through the filled side to the face next to it.
            let mut angle = dot(theirs, normal).atan2(dot(theirs, mine) / reach);
            if angle <= 0.0 {
                angle += 2.0 * PI;
            }
            let limit = angle / shares;
            if limit < FRAC_PI_2 {
                height = height.min(reach * limit.tan());
            }
        }
        bases.push(Base {
            corners: *corners,
            side,
            centre,
            normal,
            height,
        });
    }
    bases
}

/// The surface with the four sides of every pyramid in place of its
/// quadrilateral: the points of the surface and then the apexes, the
/// triangles that are not halves of quadrilaterals with pyramids and then
/// the sides. With it, for every triangle, the pyramid it is a side of.
fn with_sides(surface: &TriMesh, quads: &Quads, bases: &[Base]) -> (TriMesh, Vec<Option<usize>>) {
    let mut replaced = vec![false; surface.triangles.len()];
    let mut base_of = vec![usize::MAX; quads.corners.len()];
    // The bases are in the order of their quadrilaterals.
    let mut next = 0;
    for (q, corners) in quads.corners.iter().enumerate() {
        if bases.get(next).is_some_and(|b| b.corners == *corners) {
            base_of[q] = next;
            next += 1;
            for &t in &quads.triangles[q] {
                replaced[t as usize] = true;
            }
        }
    }
    let mut points = surface.points.clone();
    let mut triangles: Vec<[u32; 3]> = surface
        .triangles
        .iter()
        .zip(&replaced)
        .filter(|(_, gone)| !**gone)
        .map(|(t, _)| *t)
        .collect();
    let mut owner = vec![None; triangles.len()];
    for (k, base) in bases.iter().enumerate() {
        let apex = points.len() as u32;
        points.push(add(base.centre, scale(base.normal, base.height)));
        for i in 0..4 {
            // Going round as the quadrilateral does, so that the surface
            // keeps its orientation.
            triangles.push([base.corners[i], base.corners[(i + 1) % 4], apex]);
            owner.push(Some(k));
        }
    }
    (TriMesh { points, triangles }, owner)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::volume::{check_volume_with_quads, fill};

    /// A box with a grid of quadrilaterals on every face, `n` of them
    /// along each axis, each as two triangles.
    fn quad_box(n: [usize; 3], size: Vec3) -> (TriMesh, Quads) {
        let mut number: BTreeMap<[usize; 3], u32> = BTreeMap::new();
        let mut mesh = TriMesh::default();
        let mut quads = Quads::default();
        let mut point = |mesh: &mut TriMesh, at: [usize; 3]| {
            *number.entry(at).or_insert_with(|| {
                mesh.points
                    .push([0, 1, 2].map(|k| size[k] * at[k] as f64 / n[k] as f64));
                mesh.points.len() as u32 - 1
            })
        };
        // Each face: the axis it is at right angles to, and whether it is
        // the far one.
        for (axis, far) in [
            (0, false),
            (0, true),
            (1, false),
            (1, true),
            (2, false),
            (2, true),
        ] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            for i in 0..n[u] {
                for j in 0..n[v] {
                    let at = |du: usize, dv: usize| {
                        let mut at = [0; 3];
                        at[axis] = if far { n[axis] } else { 0 };
                        at[u] = i + du;
                        at[v] = j + dv;
                        at
                    };
                    let mut corners = [at(0, 0), at(1, 0), at(1, 1), at(0, 1)];
                    if !far {
                        corners.reverse();
                    }
                    let c = corners.map(|at| point(&mut mesh, at));
                    let first = mesh.triangles.len() as u32;
                    mesh.triangles
                        .extend([[c[0], c[1], c[2]], [c[0], c[2], c[3]]]);
                    quads.corners.push(c);
                    quads.triangles.push([first, first + 1]);
                }
            }
        }
        (mesh, quads)
    }

    #[test]
    fn a_box_of_quadrilaterals_gets_a_pyramid_on_each() {
        let (surface, quads) = quad_box([4, 4, 4], [1.0, 1.0, 1.0]);
        let options = VolumeOptions::default();
        let mesh = fill_with_quads(&surface, &quads, &options).unwrap();
        assert_eq!(mesh.pyramids.len(), 96);
        let check = check_volume_with_quads(&surface, &quads, &mesh, &options);
        assert!(check.required_hold(), "{check:?}");
        assert!((check.volume - 1.0).abs() < 1e-12, "{}", check.volume);
        // At the edges of the box the region turns by a right angle, which
        // the two pyramids there and the tetrahedron between them share
        // (section 7.3 step P2); on the faces the sides are regular.
        let pyramids = check.pyramids.unwrap();
        assert!((pyramids.min_angle_deg - 30.0).abs() < 1e-9, "{pyramids:?}");
        assert!(pyramids.max_angle_deg < 139.0, "{pyramids:?}");
        let inner = mesh.pyramids[5].map(|v| mesh.points[v as usize]);
        let angles = crate::volume::quality::pyramid_angles_deg(&inner);
        assert!(
            angles[..4].iter().all(|a| (a - 54.7356).abs() < 1e-3),
            "{angles:?}"
        );
        // The apexes come right after the points of the surface.
        for (k, pyramid) in mesh.pyramids.iter().enumerate() {
            assert_eq!(pyramid[4] as usize, surface.points.len() + k);
        }
        // V7.
        assert_eq!(fill_with_quads(&surface, &quads, &options).unwrap(), mesh);
    }

    #[test]
    fn pyramids_are_made_lower_where_faces_are_close() {
        // A plate a tenth as thick as it is wide, its large faces in
        // squares twice as wide as it is thick.
        let (surface, quads) = quad_box([5, 5, 1], [1.0, 1.0, 0.1]);
        // As placed by the faces next to them, the pyramids of the two
        // large faces pass through each other.
        let sides = filled_sides(&surface, &quads, &mut |_| true).unwrap();
        let bases = place(&surface, &quads, &sides);
        assert_eq!(bases.len(), quads.corners.len());
        let (bounded, _) = with_sides(&surface, &quads, &bases);
        assert!(!intersecting_triangles(&bounded).is_empty());
        let options = VolumeOptions::default();
        let mesh = fill_with_quads(&surface, &quads, &options).unwrap();
        let check = check_volume_with_quads(&surface, &quads, &mesh, &options);
        assert!(check.required_hold(), "{check:?}");
        assert_eq!(mesh.pyramids.len(), quads.corners.len());
        for pyramid in &mesh.pyramids {
            let z = mesh.points[pyramid[4] as usize][2];
            assert!(z > 0.0 && z < 0.1, "{z}");
        }
    }

    #[test]
    fn faces_too_close_for_pyramids_are_reported() {
        let (surface, quads) = quad_box([5, 5, 1], [1.0, 1.0, 0.004]);
        let error = fill_with_quads(&surface, &quads, &VolumeOptions::default()).unwrap_err();
        assert!(
            error.to_string().contains("too close for pyramids"),
            "{error}"
        );
    }

    #[test]
    fn without_quadrilaterals_nothing_changes() {
        let (surface, _) = quad_box([3, 3, 3], [1.0, 1.0, 1.0]);
        let options = VolumeOptions::default();
        let plain = fill(&surface, &options).unwrap();
        assert!(plain.pyramids.is_empty());
        assert_eq!(
            fill_with_quads(&surface, &Quads::default(), &options).unwrap(),
            plain
        );
    }

    #[test]
    fn a_quadrilateral_that_is_not_two_triangles_of_its_own_is_refused() {
        let (surface, mut quads) = quad_box([2, 2, 2], [1.0, 1.0, 1.0]);
        quads.triangles[1] = quads.triangles[0];
        let error = fill_with_quads(&surface, &quads, &VolumeOptions::default()).unwrap_err();
        assert!(error.to_string().contains("quadrilateral 1"), "{error}");
    }

    #[test]
    fn a_missing_pyramid_is_found_by_the_check() {
        let (surface, quads) = quad_box([2, 2, 2], [1.0, 1.0, 1.0]);
        let options = VolumeOptions::default();
        let mut mesh = fill_with_quads(&surface, &quads, &options).unwrap();
        mesh.pyramids.pop();
        let check = check_volume_with_quads(&surface, &quads, &mesh, &options);
        assert!(!check.required_hold());
        assert_eq!(check.pyramids.unwrap().quads_without, 1);
        // The sides of the pyramid that is gone are faces of tetrahedra
        // with nothing behind them.
        assert_eq!(check.open_faces, 4);
    }
}
