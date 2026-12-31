//! The original surface below the points of a patch while it is remeshed:
//! where the points go on the curved surface (guide 6.4), and which way the
//! triangles have to face (guide 6.2, "the condition on the direction of
//! triangles").

use std::cmp::Ordering;

use super::curved::CurvedSurface;
use super::working_mesh::{FLIP_MIN_COS, Work, add, area_normal};
use crate::TriMesh;
use crate::bvh::{Bvh, Region};
use crate::math::{Vec3, dot, norm};
use crate::quality::normal_sign_along;
use crate::topology::{same_edge, sorted_sides, unit_normals};

/// The cosine of 45°. Two triangles that both lie within 45° of one
/// direction open by at most 90°, so they are no fold (guide 6.2 and 5.2,
/// R5).
const WITHIN_45: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// A triangle of the original surface, as far as directions go.
pub(super) struct Facet {
    normal: Option<Vec3>,
    /// Whether triangles of the patch open by more than 45° at its corners,
    /// and at its edges, from corner `k` to corner `k + 1` (guide 6.2,
    /// "points on a crease").
    creased_corners: [bool; 3],
    creased_edges: [bool; 3],
}

/// The facets of `mesh`, whose triangles are in the patches `patch`.
pub(super) fn facets(mesh: &TriMesh, patch: &[u32]) -> Vec<Facet> {
    let mut facets: Vec<Facet> = unit_normals(mesh)
        .into_iter()
        .map(|normal| Facet {
            normal,
            creased_corners: [false; 3],
            creased_edges: [false; 3],
        })
        .collect();
    // The corners of all triangles, those at one point of a patch together.
    let mut corners: Vec<(u32, u32, usize)> = mesh
        .triangles
        .iter()
        .enumerate()
        .flat_map(|(t, tri)| tri.map(|v| (v, patch[t], t)))
        .collect();
    corners.sort_unstable();
    for group in corners.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
        if opens(&facets, group.iter().map(|c| c.2)) {
            for &(v, _, t) in group {
                for (k, &w) in mesh.triangles[t].iter().enumerate() {
                    facets[t].creased_corners[k] |= w == v;
                }
            }
        }
    }
    for sides in sorted_sides(mesh).chunk_by(same_edge) {
        for side in sides {
            let beside = sides.iter().filter(|s| patch[s.2] == patch[side.2]);
            if opens(&facets, beside.map(|s| s.2)) {
                let tri = mesh.triangles[side.2];
                for k in 0..3 {
                    let (a, b) = (tri[k], tri[(k + 1) % 3]);
                    facets[side.2].creased_edges[k] |= (a.min(b), a.max(b)) == (side.0, side.1);
                }
            }
        }
    }
    facets
}

/// Whether the normals of any two of the triangles open by more than 45°.
fn opens(facets: &[Facet], triangles: impl Iterator<Item = usize>) -> bool {
    let normals: Vec<Vec3> = triangles.filter_map(|t| facets[t].normal).collect();
    // Where all are within half of that of the first, no two can.
    let within_half = (0.5 * WITHIN_45.acos()).cos();
    normals.iter().any(|&n| dot(n, normals[0]) < within_half)
        && (normals.iter().enumerate())
            .any(|(i, &n)| normals[..i].iter().any(|&m| dot(n, m) < WITHIN_45))
}

/// What the original surface says of the direction of a triangle at one of
/// its corners (guide 6.2, "the normal of S at a point").
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Below {
    /// Nothing: the point is fixed.
    Nothing,
    /// The point is on a crease, where the surface has no one direction.
    Crease,
    Normal(Vec3),
}

/// Where a point goes: its place on the original surface, the point over
/// that on the curved surface, and the direction of the surface there.
#[derive(Debug, Clone, Copy)]
pub(super) struct Place {
    pub(super) base: Vec3,
    pub(super) point: Vec3,
    pub(super) below: Below,
}

/// The original surface of one patch.
pub(super) struct Original<'a> {
    pub(super) mesh: &'a TriMesh,
    pub(super) facets: &'a [Facet],
    /// The triangles of the patch, and their numbers in `mesh`.
    pub(super) surface: &'a Bvh,
    pub(super) ids: &'a [u32],
    /// The curved surface, if the points go onto it while the patch is
    /// remeshed; without one they stay on the original surface.
    pub(super) curved: Option<&'a CurvedSurface>,
}

impl Original<'_> {
    /// The place for a point at or near `p` (guide 6.4).
    pub(super) fn place(&self, p: Vec3) -> Place {
        let Some((base, local, region)) = self.surface.nearest_part(p) else {
            return Place {
                base: p,
                point: p,
                below: Below::Nothing,
            };
        };
        let t = self.ids[local as usize] as usize;
        let facet = &self.facets[t];
        let creased = match region {
            Region::Corner(k) => facet.creased_corners[k],
            Region::Edge(k) => facet.creased_edges[k],
            Region::Face => false,
        };
        Place {
            base,
            point: (self.curved)
                .and_then(|curved| curved.lift(self.mesh, t, base))
                .unwrap_or(base),
            below: match facet.normal {
                _ if creased => Below::Crease,
                Some(normal) => Below::Normal(normal),
                None => Below::Nothing,
            },
        }
    }
}

/// A corner of a triangle: where it is, and the direction of the surface
/// below it.
type Corner = (Vec3, Below);

/// The original surface below every point of the mesh being changed.
pub(super) struct Ground<'a> {
    original: &'a Original<'a>,
    /// The place of every point on the original surface: `b` in guide 6.4.
    base: Vec<Vec3>,
    below: Vec<Below>,
}

impl<'a> Ground<'a> {
    /// The ground below the points of `work`. If the patch is remeshed on
    /// the curved surface, its points are put there (guide 6.2, step 2,
    /// before the first round): the points for which `border` gives a place
    /// go to that.
    pub(super) fn new(
        original: &'a Original<'a>,
        work: &mut Work,
        border: impl Fn(usize) -> Option<Vec3>,
    ) -> Self {
        let base = work.points.clone();
        let places: Vec<Place> = base.iter().map(|&p| original.place(p)).collect();
        if original.curved.is_some() {
            for (v, place) in places.iter().enumerate() {
                work.points[v] = border(v).unwrap_or(place.point);
            }
        }
        let below = (places.iter().zip(&work.fixed))
            .map(|(place, &fixed)| if fixed { Below::Nothing } else { place.below })
            .collect();
        Ground {
            original,
            base,
            below,
        }
    }

    /// The place for a new point in the middle of the edge from `a` to `b`
    /// (guide 6.4, "splitting").
    pub(super) fn between(&self, a: u32, b: u32) -> Place {
        let (a, b) = (self.base[a as usize], self.base[b as usize]);
        self.original.place([0, 1, 2].map(|k| 0.5 * (a[k] + b[k])))
    }

    /// The place for the point `v` moved by `step` (guide 6.4, "smoothing").
    pub(super) fn moved(&self, v: u32, step: Vec3) -> Place {
        self.original.place(add(self.base[v as usize], step))
    }

    /// Note the place of `v`, one of the points or the next new one.
    pub(super) fn put(&mut self, v: u32, place: &Place) {
        if v as usize == self.base.len() {
            self.base.push(place.base);
            self.below.push(place.below);
        } else {
            self.base[v as usize] = place.base;
            self.below[v as usize] = place.below;
        }
    }

    /// Guide 6.2, "the condition on the direction of triangles": whether
    /// the triangles `old` of `work` may be replaced by the triangles
    /// `new`, with the point `placed`, if any, at a new place.
    /// `region_min_cos` is the least cosine of the angle to the direction
    /// of the region, where the surface gives no direction.
    pub(super) fn allows(
        &self,
        work: &Work,
        old: &[u32],
        new: impl Iterator<Item = [u32; 3]> + Clone,
        placed: Option<(u32, &Place)>,
        region_min_cos: f64,
    ) -> bool {
        let here = |v: u32| (work.points[v as usize], self.below[v as usize]);
        let there = |v: u32| match placed {
            Some((moved, place)) if moved == v => (place.point, place.below),
            _ => here(v),
        };
        let before = old.iter().map(|&t| work.triangles[t as usize].map(here));
        let after = new.map(|triangle| triangle.map(there));
        // All triangles are measured in the same way.
        if before.clone().chain(after.clone()).all(told_by_surface) {
            return passes(before, after, WITHIN_45, normals);
        }
        let region = (before.clone())
            .map(|corners| area_normal(corners.map(|c| c.0)))
            .fold([0.0; 3], add);
        passes(before, after, region_min_cos, |_| {
            [Some(region), None, None]
        })
    }
}

/// The least cosines to the direction of the region (guide 6.2): a split
/// and smoothing must not turn a triangle over, a flip and a collapse must
/// keep it within `θ_f`.
pub(super) const REGION_NOT_OVER: f64 = 0.0;
pub(super) const REGION_FLIP: f64 = FLIP_MIN_COS;

/// Whether the original surface gives a triangle a direction (guide 6.2,
/// step 2): no corner is on a crease, and the normals at the corners that
/// have one, at least one of them, are within 45° of each other.
fn told_by_surface(corners: [Corner; 3]) -> bool {
    let [n, m, o] = normals(corners);
    let near = |n: Option<Vec3>, m: Option<Vec3>| match (n, m) {
        (Some(n), Some(m)) => dot(n, m) >= WITHIN_45,
        _ => true,
    };
    corners.iter().all(|c| c.1 != Below::Crease)
        && (n.is_some() || m.is_some() || o.is_some())
        && near(n, m)
        && near(m, o)
        && near(o, n)
}

/// The normals of the original surface at the corners that have one.
fn normals(corners: [Corner; 3]) -> [Option<Vec3>; 3] {
    corners.map(|(_, below)| match below {
        Below::Normal(normal) => Some(normal),
        Below::Nothing | Below::Crease => None,
    })
}

/// Guide 6.2, step 3: every triangle of `after` is within the angle whose
/// cosine is `least` of its direction, or the worst of them is better than
/// the worst of `before`. The angle of a triangle is the smallest of those
/// to its `directions`.
fn passes(
    before: impl Iterator<Item = [Corner; 3]>,
    after: impl Iterator<Item = [Corner; 3]> + Clone,
    least: f64,
    directions: impl Fn([Corner; 3]) -> [Option<Vec3>; 3],
) -> bool {
    let cosines = |corners: [Corner; 3]| {
        let points = corners.map(|c| c.0);
        let directions = directions(corners).into_iter().flatten();
        directions.map(move |n| cosine(points, n))
    };
    let best = |corners| cosines(corners).fold(f64::NEG_INFINITY, f64::max);
    let within = |corners| cosines(corners).any(|cos| cos > least);
    after.clone().all(within)
        || after.map(best).fold(f64::INFINITY, f64::min)
            > before.map(best).fold(f64::INFINITY, f64::min)
}

/// The cosine of the angle between the normal of a triangle and `n`. Its
/// sign is exact: positive only if the angle is below 90°, and 0 for a
/// triangle without area (guide 6.2, "geometric decisions").
fn cosine(corners: [Vec3; 3], n: Vec3) -> f64 {
    let normal = area_normal(corners);
    let cos = dot(normal, n) / (norm(normal) * norm(n));
    // `max` and `min` also take care of a length that is rounded to zero.
    match normal_sign_along(corners, n) {
        Ordering::Greater => cos.max(f64::MIN_POSITIVE),
        Ordering::Equal => 0.0,
        Ordering::Less => cos.min(-f64::MIN_POSITIVE),
    }
}

#[cfg(test)]
mod tests {
    use super::super::ridge_curve::RidgeCurves;
    use super::*;
    use crate::math::sub;
    use crate::ridge::RidgeSet;

    /// Two unit squares side by side along the edge from (0, 0, 0) to
    /// (1, 0, 0), the second turned up by `angle` degrees out of the plane
    /// of the first.
    fn bent(angle: f64) -> TriMesh {
        let (s, c) = angle.to_radians().sin_cos();
        TriMesh {
            points: vec![
                [0.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, c, s],
                [0.0, c, s],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5]],
        }
    }

    /// Call `check` with the original surface `mesh`, all of one patch.
    fn with_original(
        mesh: &TriMesh,
        curved: Option<&CurvedSurface>,
        check: impl FnOnce(&Original),
    ) {
        let facets = facets(mesh, &vec![0; mesh.triangles.len()]);
        let surface = Bvh::new((0..mesh.triangles.len()).map(|t| mesh.corners(t)).collect());
        let ids: Vec<u32> = (0..mesh.triangles.len() as u32).collect();
        check(&Original {
            mesh,
            facets: &facets,
            surface: &surface,
            ids: &ids,
            curved,
        });
    }

    fn one_triangle(points: [Vec3; 3]) -> Work {
        let mesh = TriMesh {
            points: points.to_vec(),
            triangles: vec![[0, 1, 2]],
        };
        Work::new(&mesh, &[0])
    }

    // Guide 6.2: where the triangles of a patch open by more than 45° the
    // points are on a crease; not where they open by less, and not where
    // the two sides are different patches.
    #[test]
    fn creases_are_found_where_a_patch_bends_sharply() {
        let creased = |angle: f64, patch: [u32; 4]| -> (Vec<[bool; 3]>, Vec<[bool; 3]>) {
            (facets(&bent(angle), &patch).iter())
                .map(|f| (f.creased_corners, f.creased_edges))
                .unzip()
        };
        let none = (vec![[false; 3]; 4], vec![[false; 3]; 4]);
        assert_eq!(creased(44.0, [0; 4]), none);
        assert_eq!(creased(60.0, [0, 0, 1, 1]), none);
        let (corners, edges) = creased(60.0, [0; 4]);
        let (f, t) = (false, true);
        assert_eq!(corners, [[f, f, t], [f, t, t], [t, t, f], [t, f, f]]);
        assert_eq!(edges, [[f, f, f], [f, t, f], [t, f, f], [f, f, f]]);
        with_original(&bent(60.0), None, |original| {
            assert_eq!(original.place([0.5, 0.0, 0.0]).below, Below::Crease);
            let up = Below::Normal([0.0, 0.0, 1.0]);
            assert_eq!(original.place([0.5, -0.5, 0.3]).below, up);
        });
    }

    // Guide 6.2, "the condition on the direction of triangles": the
    // original surface is what counts, not the triangle as it was. A
    // triangle cannot be turned over by several small turns, and one that
    // is turned over already may only get better.
    #[test]
    fn a_triangle_does_not_turn_over_step_by_step() {
        with_original(&bent(0.0), None, |original| {
            let tilted = |degrees: f64| {
                let (s, c) = f64::to_radians(degrees).sin_cos();
                [0.5, -0.8 + 0.5 * c, 0.5 * s]
            };
            let allows = |from: f64, to: f64| {
                let mut work = one_triangle([[0.2, -0.8, 0.0], [0.8, -0.8, 0.0], tilted(from)]);
                let ground = Ground::new(original, &mut work, |_| None);
                let place = Place {
                    point: tilted(to),
                    ..original.place(tilted(to))
                };
                let same = [[0, 1, 2]].into_iter();
                ground.allows(&work, &[0], same, Some((2, &place)), REGION_NOT_OVER)
            };
            assert!(allows(0.0, 40.0));
            assert!(!allows(40.0, 80.0));
            assert!(!allows(0.0, 180.0));
            assert!(allows(170.0, 100.0) && allows(100.0, 60.0));
            assert!(!allows(100.0, 170.0));
        });
    }

    // Guide 6.2: across a sharp bend without a ridge neither side gives the
    // direction, and the triangles are told by the region they fill: a flip
    // of an edge on a crease of 100° that lies half way between the sides
    // is not refused for being far from both.
    #[test]
    fn across_a_crease_the_region_gives_the_direction() {
        let n = |v: Vec3| ([0.0; 3], Below::Normal(v));
        let (up, side) = ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        let (fixed, crease) = (([0.0; 3], Below::Nothing), ([0.0; 3], Below::Crease));
        assert!(told_by_surface([n(up), n(up), n(up)]));
        assert!(told_by_surface([n(up), fixed, fixed]));
        assert!(!told_by_surface([n(up), n(side), fixed]));
        assert!(!told_by_surface([n(up), n(up), crease]));
        assert!(!told_by_surface([fixed; 3]));

        with_original(&bent(100.0), None, |original| {
            // Two triangles over the bend, from one square to the other.
            let mesh = TriMesh {
                points: vec![
                    [0.2, -0.3, 0.0],
                    [0.8, -0.3, 0.0],
                    original.mesh.points[4].map(|x| 0.3 * x),
                    original.mesh.points[5].map(|x| 0.3 * x),
                ],
                triangles: vec![[0, 1, 2], [0, 2, 3]],
            };
            let mut work = Work::new(&mesh, &[0, 0]);
            let ground = Ground::new(original, &mut work, |_| None);
            let flipped = [[0, 1, 3], [1, 2, 3]].into_iter();
            assert!(ground.allows(&work, &[0, 1], flipped, None, REGION_FLIP));
            let over = [[0, 3, 1], [1, 3, 2]].into_iter();
            assert!(!ground.allows(&work, &[0, 1], over, None, REGION_FLIP));
        });
    }

    // Guide 6.4: a point that takes no step stays where it is on the curved
    // surface. Were only the place there kept, and the point put on the
    // original surface again from it, it would drift.
    #[test]
    fn a_point_that_takes_no_step_stays_on_the_curved_surface() {
        let mesh = crate::primitive::sphere_surface([0.0; 3], 1.0, 1).unwrap();
        let graph = RidgeSet::default().graph(&mesh);
        let curved = CurvedSurface::new(&mesh, &graph, &RidgeCurves::default(), |_| true);
        with_original(&mesh, Some(&curved), |original| {
            let [a, b, c] = mesh.corners(10);
            let inside = [0, 1, 2].map(|k| 0.6 * a[k] + 0.3 * b[k] + 0.1 * c[k]);
            let mut work = one_triangle([inside, b, c]);
            let ground = Ground::new(original, &mut work, |_| None);
            let here = work.points[0];
            assert!(norm(sub(here, inside)) > 1e-3, "it is off the triangle");
            assert!(norm(sub(ground.moved(0, [0.0; 3]).point, here)) < 1e-12);
            assert!(norm(sub(original.place(here).point, here)) > 1e-6);
        });
    }
}
