//! Pyramids on the quadrilaterals of a surface (theory guide, volume
//! meshing 7): one on every quadrilateral, on the side that is filled, and
//! tetrahedra in the rest of the region, which the sides of the pyramids
//! bound in place of the quadrilaterals.

use std::cmp::Ordering;
use std::f64::consts::{FRAC_PI_2, PI};

use super::fill::{
    VolumeMesh, VolumeOptions, VolumeProgress, VolumeStage, check_input, check_options,
    fill_moving, fill_watched, regions,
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
    /// The side its corners go around counterclockwise as seen from.
    Front,
    Back,
}

/// A quadrilateral of the surface with what its pyramid is placed by.
struct Base {
    corners: [u32; 4],
    side: Side,
    center: Vec3,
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
/// the pyramids, each once, in the order of the first pyramid that has it
/// (pyramids are in the order of their quadrilaterals), then the points
/// added inside. Pyramids on either side of a sharp edge may share their
/// apex and the side through the edge (section 7.3 step P2). Where nothing
/// else mends a bad tetrahedron, the improvement moves apexes (step P4).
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
    // The pyramids on either side of an edge share their apex where that
    // makes them better.
    let mut sharing = share(surface, &bases);
    // Step P3: the surface with the sides of the pyramids in place of the
    // quadrilaterals must not cut itself.
    let mut tries = 0;
    let (bounded, apex_number) = loop {
        let (bounded, owner, apex_number) = with_sides(surface, quads, &bases, &sharing);
        let cuts = intersecting_triangles(&bounded);
        if cuts.is_empty() {
            break (bounded, apex_number);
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
                "the pyramids on {} cut the surface or each other even at a {}th of their \
                 height (first: the quadrilateral at {:?}); the faces there are too close for \
                 pyramids",
                crate::words::count(low.len(), "quadrilateral"),
                1usize << HALVINGS,
                first.center
            )));
        }
        tries += 1;
        // Pyramids that share an apex and cut something go back to apexes
        // of their own; others are made lower.
        for b in low {
            match sharing.group_of[b] {
                Some(g) => sharing.dissolve(g),
                None => bases[b].height *= 0.5,
            }
        }
    };
    fill_bounded(&bounded, &bases, &apex_number, options, watch)
}

/// Step P4: tetrahedra in what the sides of the pyramids bound, the apexes
/// free to move as a last resort, and the pyramids with them. `apex_number`
/// is, for every base, the point of `bounded` that is its apex.
fn fill_bounded(
    bounded: &TriMesh,
    bases: &[Base],
    apex_number: &[u32],
    options: &VolumeOptions,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    // Positive: three corners in a row and the apex are a positive
    // tetrahedron, the apex behind the corners going around.
    let pyramids: Vec<[u32; 5]> = bases
        .iter()
        .zip(apex_number)
        .map(|(base, &apex)| {
            let [a, b, c, d] = pyramid_order(base);
            [a, b, c, d, apex]
        })
        .collect();
    let mut apex_bases: Vec<Vec<[u32; 4]>> = vec![Vec::new(); bounded.points.len()];
    for p in &pyramids {
        apex_bases[p[4] as usize].push([p[0], p[1], p[2], p[3]]);
    }
    let mut mesh = fill_moving(bounded, options, &apex_bases, watch)?;
    mesh.pyramids = pyramids;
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

/// Steps 1 to 4 on a surface tell on which side of every one of its
/// triangles tetrahedra were left: in front, where its corners go around
/// counterclockwise, and behind.
pub(super) fn triangle_sides(
    surface: &TriMesh,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<Vec<[bool; 2]>, Error> {
    // This pass is a small part of the whole: it tells nothing of how far
    // the generation is, but it can be stopped.
    let mesh = regions(surface, &mut |progress| {
        watch(VolumeProgress {
            stage: VolumeStage::Triangulating,
            fraction: 0.0,
            ..progress
        })
    })?;
    // Every triangle by its sorted points.
    let mut wanted: Vec<([u32; 3], usize)> = surface
        .triangles
        .iter()
        .enumerate()
        .map(|(t, tri)| {
            let mut key = *tri;
            key.sort_unstable();
            (key, t)
        })
        .collect();
    wanted.sort_unstable();
    let mut sides = vec![[false; 2]; surface.triangles.len()];
    for tet in mesh.live() {
        let corners = mesh.tets[tet as usize];
        for slot in 0..4 {
            let key = face_key(corners, slot);
            let Ok(at) = wanted.binary_search_by(|w| w.0.cmp(&key)) else {
                continue;
            };
            let t = wanted[at].1;
            let [a, b, c] = surface.triangles[t].map(|v| surface.points[v as usize]);
            // The fourth point lies in front of a triangle, where its
            // corners go around counterclockwise, when the four are a
            // negative tetrahedron.
            match orient(a, b, c, mesh.points[corners[slot] as usize]) {
                Ordering::Less => sides[t][0] = true,
                Ordering::Greater => sides[t][1] = true,
                Ordering::Equal => {}
            }
        }
    }
    Ok(sides)
}

/// Step P1: steps 1 to 4 on the surface with its quadrilaterals as two
/// triangles each tell on which side of every quadrilateral tetrahedra
/// were left. `None` for a quadrilateral with no filled region at it.
fn filled_sides(
    surface: &TriMesh,
    quads: &Quads,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<Vec<Option<Side>>, Error> {
    let sides = triangle_sides(surface, watch)?;
    quads
        .triangles
        .iter()
        .enumerate()
        .map(|(q, halves)| match sides[halves[0] as usize] {
            [true, true] => Err(Error::Failed(format!(
                "quadrilateral {q} has regions to fill on both sides: pyramids on both sides of \
                 a face are not made yet"
            ))),
            [true, false] => Ok(Some(Side::Front)),
            [false, true] => Ok(Some(Side::Back)),
            [false, false] => Ok(None),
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
    let center_of = |q: usize| {
        let c = quads.corners[q].map(point);
        scale(add(add(c[0], c[1]), add(c[2], c[3])), 0.25)
    };
    let mut bases = Vec::new();
    for (q, corners) in quads.corners.iter().enumerate() {
        let Some(side) = sides[q] else {
            continue;
        };
        let c = corners.map(point);
        let center = center_of(q);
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
            let neighbor = quad_of[other as usize];
            let (their_center, shares) = if neighbor == usize::MAX {
                let [a, b, c] = surface.triangles[other as usize].map(point);
                (scale(add(add(a, b), c), 1.0 / 3.0), 2.0)
            } else if sides[neighbor] == Some(side) {
                // It gets a pyramid of its own on this side.
                (center_of(neighbor), 3.0)
            } else {
                (center_of(neighbor), 2.0)
            };
            // Across the edge: the directions into this quadrilateral and
            // into the face next to it, both at right angles to the edge.
            let along = sub(point(v), point(u));
            let along = scale(along, 1.0 / norm(along));
            let from_edge = |x: Vec3| {
                let d = sub(x, point(u));
                sub(d, scale(along, dot(d, along)))
            };
            let mine = from_edge(center);
            let reach = norm(mine);
            let theirs = from_edge(their_center);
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
            center,
            normal,
            height,
        });
    }
    bases
}

/// The surface with the four sides of every pyramid in place of its
/// quadrilateral: the points of the surface and then the apexes, the
/// triangles that are not halves of quadrilaterals with pyramids and then
/// the sides. With it, for every triangle, the pyramid it is a side of,
/// and for every pyramid the number of its apex. An apex that pyramids
/// share is one point, and a side two pyramids share is left out: it lies
/// between them.
fn with_sides(
    surface: &TriMesh,
    quads: &Quads,
    bases: &[Base],
    sharing: &Sharing,
) -> (TriMesh, Vec<Option<usize>>, Vec<u32>) {
    let mut replaced = vec![false; surface.triangles.len()];
    // The bases are in the order of their quadrilaterals.
    let mut next = 0;
    for (q, corners) in quads.corners.iter().enumerate() {
        if bases.get(next).is_some_and(|b| b.corners == *corners) {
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
    let mut apex_number = Vec::with_capacity(bases.len());
    let mut group_number = vec![u32::MAX; sharing.apex.len()];
    let mut sides: Vec<([u32; 3], [u32; 3], usize)> = Vec::with_capacity(4 * bases.len());
    for (k, base) in bases.iter().enumerate() {
        let apex = match sharing.group_of[k] {
            Some(g) if group_number[g] != u32::MAX => group_number[g],
            group => {
                let apex = points.len() as u32;
                points.push(sharing.apex_of(bases, k));
                if let Some(g) = group {
                    group_number[g] = apex;
                }
                apex
            }
        };
        apex_number.push(apex);
        for i in 0..4 {
            // Going around as the quadrilateral does, so that the surface
            // keeps its orientation.
            let side = [base.corners[i], base.corners[(i + 1) % 4], apex];
            let mut key = side;
            key.sort_unstable();
            sides.push((key, side, k));
        }
    }
    sides.sort_unstable();
    for run in sides.chunk_by(|a, b| a.0 == b.0) {
        if run.len() == 1 {
            triangles.push(run[0].1);
            owner.push(Some(run[0].2));
        }
    }
    (TriMesh { points, triangles }, owner, apex_number)
}

/// Which pyramids share their apex (section 7.3 step P2).
struct Sharing {
    /// For every pyramid, its group, if it shares its apex.
    group_of: Vec<Option<usize>>,
    /// The pyramids of every group, and their apex.
    members: Vec<Vec<usize>>,
    apex: Vec<Vec3>,
}

impl Sharing {
    fn none(pyramids: usize) -> Self {
        Sharing {
            group_of: vec![None; pyramids],
            members: Vec::new(),
            apex: Vec::new(),
        }
    }

    fn apex_of(&self, bases: &[Base], b: usize) -> Vec3 {
        match self.group_of[b] {
            Some(g) => self.apex[g],
            None => add(bases[b].center, scale(bases[b].normal, bases[b].height)),
        }
    }

    fn dissolve(&mut self, g: usize) {
        for &b in &self.members[g] {
            self.group_of[b] = None;
        }
    }
}

/// The corners of the base of a pyramid in the order in which the pyramid
/// is positive (see [`fill_with_quads_watched`]).
fn pyramid_order(base: &Base) -> [u32; 4] {
    let [a, b, c, d] = base.corners;
    match base.side {
        Side::Front => [a, d, c, b],
        Side::Back => [a, b, c, d],
    }
}

/// Whether the pyramid on `base` with its apex at `apex` is positive at all
/// four corners, decided exactly.
fn positive(surface: &TriMesh, base: &Base, apex: Vec3) -> bool {
    let c = pyramid_order(base).map(|v| surface.points[v as usize]);
    (0..4).all(|k| orient(c[k], c[(k + 1) % 4], c[(k + 2) % 4], apex) == Ordering::Greater)
}

/// The shape of a pyramid: the smallest mean ratio of the four tetrahedra
/// it is when its base is divided along either diagonal [Owen & Saigal
/// 2001, with the radius ratio]. Unlike the angles between its faces, it
/// falls for a pyramid much taller than wide.
fn shape(surface: &TriMesh, base: &Base, apex: Vec3) -> f64 {
    let c = pyramid_order(base).map(|v| surface.points[v as usize]);
    (0..4)
        .map(|k| {
            super::quality::tet_mean_ratio(&[c[k], c[(k + 1) % 4], c[(k + 2) % 4], apex]).abs()
        })
        .fold(f64::INFINITY, f64::min)
}

/// Whether the corners of two quadrilaterals all lie in one plane, decided
/// exactly. Their normals are then parallel, and no point is nearest to
/// both lines; computed in floating point numbers, such a point is
/// anywhere along them.
fn in_one_plane(surface: &TriMesh, p: &Base, q: &Base) -> bool {
    let point = |v: u32| surface.points[v as usize];
    let [a, b, c, _] = p.corners.map(point);
    p.corners
        .iter()
        .chain(&q.corners)
        .all(|&v| orient(a, b, c, point(v)) == Ordering::Equal)
}

/// The point nearest to the lines through the centers of the bases along
/// their normals, in the sense of least squares. `None` if the lines are
/// parallel.
fn nearest_to_normals(bases: &[Base], members: &[usize]) -> Option<Vec3> {
    let mut m = [[0.0; 3]; 3];
    let mut r = [0.0; 3];
    for &b in members {
        let (c, n) = (bases[b].center, bases[b].normal);
        for i in 0..3 {
            for j in 0..3 {
                let p = if i == j { 1.0 } else { 0.0 } - n[i] * n[j];
                m[i][j] += p;
                r[i] += p * c[j];
            }
        }
    }
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(&m);
    if d == 0.0 || !d.is_finite() {
        return None;
    }
    let x: Vec3 = std::array::from_fn(|k| {
        let mut mk = m;
        for row in 0..3 {
            mk[row][k] = r[row];
        }
        det(&mk) / d
    });
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// The pyramids on either side of an edge share their apex where the
/// worse shape of the two is better so than with an apex each (section 7.3
/// step P2). Pairs
/// that share make groups (three at the corner of a box); a group whose
/// common apex is not better for all its pyramids together keeps apexes of
/// their own.
fn share(surface: &TriMesh, bases: &[Base]) -> Sharing {
    let mut sharing = Sharing::none(bases.len());
    // By the shape of the four tetrahedra of a pyramid, not by the angles
    // between its faces, which look good for a pyramid much taller than
    // wide.
    let measure = |base: &Base, apex: Vec3| shape(surface, base, apex);
    // The pyramids at every edge.
    let mut at_edge: Vec<((u32, u32), usize)> = Vec::new();
    for (b, base) in bases.iter().enumerate() {
        for k in 0..4 {
            let (u, v) = (base.corners[k], base.corners[(k + 1) % 4]);
            at_edge.push(((u.min(v), u.max(v)), b));
        }
    }
    at_edge.sort_unstable();
    let separate: Vec<f64> = (0..bases.len())
        .map(|b| measure(&bases[b], sharing.apex_of(bases, b)))
        .collect();
    // Union of pairs, the smaller number as the root.
    fn root(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<usize> = (0..bases.len()).collect();
    for run in at_edge.chunk_by(|a, b| a.0 == b.0) {
        let [(_, p), (_, q)] = run else {
            continue;
        };
        let (p, q) = (*p, *q);
        if bases[p].side != bases[q].side || in_one_plane(surface, &bases[p], &bases[q]) {
            continue;
        }
        let Some(apex) = nearest_to_normals(bases, &[p, q]) else {
            continue;
        };
        if !positive(surface, &bases[p], apex) || !positive(surface, &bases[q], apex) {
            continue;
        }
        let together = measure(&bases[p], apex).min(measure(&bases[q], apex));
        if together > separate[p].min(separate[q]) {
            let (rp, rq) = (root(&mut parent, p), root(&mut parent, q));
            parent[rp.max(rq)] = rp.min(rq);
        }
    }
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); bases.len()];
    for b in 0..bases.len() {
        let r = root(&mut parent, b);
        groups[r].push(b);
    }
    for members in groups.into_iter().filter(|m| m.len() > 1) {
        let Some(apex) = nearest_to_normals(bases, &members) else {
            continue;
        };
        let fits = members.iter().all(|&b| positive(surface, &bases[b], apex));
        let together = members
            .iter()
            .map(|&b| measure(&bases[b], apex))
            .fold(f64::INFINITY, f64::min);
        let apart = members
            .iter()
            .map(|&b| separate[b])
            .fold(f64::INFINITY, f64::min);
        if !fits || together <= apart {
            continue;
        }
        let g = sharing.members.len();
        for &b in &members {
            sharing.group_of[b] = Some(g);
        }
        sharing.members.push(members);
        sharing.apex.push(apex);
    }
    sharing
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::volume::{check_volume_with_quads, fill};

    /// A box with a grid of quadrilaterals on every face, `n` of them
    /// along each axis, each as two triangles.
    pub(crate) fn quad_box(n: [usize; 3], size: Vec3) -> (TriMesh, Quads) {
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
        // A corner of the box is on no side of a pyramid that is left in
        // S' (step P3): the three pyramids there share their apex. It is
        // no point of S', gives no size, and has that of the field (step
        // P4). With a size of 0, the edges at it were measured as twice
        // as long as their target (V6), and the field around it was too
        // fine.
        assert!(
            check.max_size_ratio.is_finite() && check.max_size_ratio < 1.6,
            "{check:?}"
        );
        // At the edges of the box the region turns by a right angle; the
        // pyramids on either side share their apex there, at the middle of
        // the cube the two squares are faces of, and take 45 degrees each
        // (section 7.3 step P2). On the faces the sides are regular.
        let pyramids = check.pyramids.unwrap();
        assert!((pyramids.min_angle_deg - 45.0).abs() < 1e-9, "{pyramids:?}");
        assert!(
            (pyramids.max_angle_deg - 120.0).abs() < 1e-9,
            "{pyramids:?}"
        );
        let inner = mesh.pyramids[5].map(|v| mesh.points[v as usize]);
        let angles = crate::volume::quality::pyramid_angles_deg(&inner);
        assert!(
            angles[..4].iter().all(|a| (a - 54.7356).abs() < 1e-3),
            "{angles:?}"
        );
        // One apex at each corner of the box, one for each pair across an
        // edge between the corners, and one for each pyramid inside a
        // face: 8 + 12 * 2 + 6 * 4.
        let mut apexes: Vec<u32> = mesh.pyramids.iter().map(|p| p[4]).collect();
        apexes.sort_unstable();
        apexes.dedup();
        assert_eq!(apexes.len(), 56);
        // They come right after the points of the surface, in the order of
        // the first pyramid that has each.
        let first = surface.points.len() as u32;
        assert_eq!(apexes, (first..first + 56).collect::<Vec<_>>());
        let mut seen = first;
        for pyramid in &mesh.pyramids {
            assert!(pyramid[4] <= seen);
            seen = seen.max(pyramid[4] + 1);
        }
        // Nothing needs the apexes moved: they stay where step P2 put them.
        let (bounded, _, _, _) = with_one_apex_scaled(&surface, &quads, 1.0);
        assert_eq!(mesh.points[..bounded.points.len()], bounded.points[..]);
        let corner = mesh.points[mesh.pyramids[0][4] as usize];
        assert!(
            corner
                .iter()
                .all(|&x| (x - 0.125).abs() < 1e-12 || (x - 0.875).abs() < 1e-12),
            "{corner:?}"
        );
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
        let (bounded, _, _) = with_sides(&surface, &quads, &bases, &Sharing::none(bases.len()));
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

    /// A prism with `n` sides about the z axis, of radius 1 and height
    /// `height`, its sides in `n` by `m` quadrilaterals, its ends fans of
    /// triangles.
    fn quad_prism(n: usize, m: usize, height: f64) -> (TriMesh, Quads) {
        let mut mesh = TriMesh::default();
        let mut quads = Quads::default();
        let at = |i: usize, j: usize| (j * n + i % n) as u32;
        for j in 0..=m {
            for i in 0..n {
                let a = 2.0 * PI * i as f64 / n as f64;
                mesh.points
                    .push([a.cos(), a.sin(), height * j as f64 / m as f64]);
            }
        }
        for j in 0..m {
            for i in 0..n {
                // Counterclockwise seen from outside.
                let c = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                let first = mesh.triangles.len() as u32;
                mesh.triangles
                    .extend([[c[0], c[1], c[2]], [c[0], c[2], c[3]]]);
                quads.corners.push(c);
                quads.triangles.push([first, first + 1]);
            }
        }
        for (j, z, up) in [(0, 0.0, false), (m, height, true)] {
            let middle = mesh.points.len() as u32;
            mesh.points.push([0.0, 0.0, z]);
            for i in 0..n {
                let (u, v) = (at(i, j), at(i + 1, j));
                mesh.triangles
                    .push(if up { [u, v, middle] } else { [v, u, middle] });
            }
        }
        (mesh, quads)
    }

    #[test]
    fn pyramids_on_a_curved_face_do_not_share_an_apex_far_away() {
        // Inside a prism of 24 sides, the normals of the quadrilaterals on
        // its sides meet at the axis, far from the quadrilaterals: a
        // pyramid with its apex there would be tall and thin (section 7.3
        // step P2, the shape decides). The quadrilaterals above each other
        // lie in one plane, where no apex is shared either.
        let (surface, quads) = quad_prism(24, 4, 1.0);
        let options = VolumeOptions::default();
        let mesh = fill_with_quads(&surface, &quads, &options).unwrap();
        let check = check_volume_with_quads(&surface, &quads, &mesh, &options);
        assert!(check.required_hold(), "{check:?}");
        let mut apexes: Vec<u32> = mesh.pyramids.iter().map(|p| p[4]).collect();
        apexes.sort_unstable();
        apexes.dedup();
        assert_eq!(apexes.len(), mesh.pyramids.len());
    }

    /// The volume mesh of the surface with the sides of the pyramids, the
    /// pyramids placed as step P2 places them except that the first one
    /// not sharing its apex is `scale` times as high; and that pyramid.
    fn with_one_apex_scaled(
        surface: &TriMesh,
        quads: &Quads,
        scale: f64,
    ) -> (TriMesh, Vec<Base>, Vec<u32>, usize) {
        let sides = filled_sides(surface, quads, &mut |_| true).unwrap();
        let mut bases = place(surface, quads, &sides);
        let sharing = share(surface, &bases);
        let k = (0..bases.len())
            .find(|&b| sharing.group_of[b].is_none())
            .unwrap();
        bases[k].height *= scale;
        let (bounded, _, apex_number) = with_sides(surface, quads, &bases, &sharing);
        assert!(intersecting_triangles(&bounded).is_empty());
        (bounded, bases, apex_number, k)
    }

    #[test]
    fn an_apex_is_moved_where_nothing_else_mends_the_tetrahedra_at_it() {
        // A pyramid three times as high as it is placed: the tetrahedra
        // next to its long sides are bad, and moving its apex is what
        // mends them (section 7.3 step P4).
        let (surface, quads) = quad_box([4, 4, 4], [1.0, 1.0, 1.0]);
        let options = VolumeOptions::default();
        let (bounded, bases, apex_number, k) = with_one_apex_scaled(&surface, &quads, 3.0);
        let apex = apex_number[k];
        let worst_at = |mesh: &VolumeMesh| {
            (0..mesh.tets.len())
                .filter(|&t| mesh.tets[t].contains(&apex))
                .flat_map(|t| crate::volume::quality::tet_dihedral_angles_deg(&mesh.corners(t)))
                .fold(f64::INFINITY, f64::min)
        };
        // With the apex where it was placed.
        let fixed = crate::volume::fill(&bounded, &options).unwrap();
        let moved = fill_bounded(&bounded, &bases, &apex_number, &options, &mut |_| true).unwrap();
        assert_ne!(moved.points[apex as usize], bounded.points[apex as usize]);
        assert!(
            worst_at(&moved) > worst_at(&fixed) && worst_at(&fixed) < 30.0,
            "{} {}",
            worst_at(&fixed),
            worst_at(&moved)
        );
        // The other apexes stay where they were placed.
        for &other in &apex_number {
            if other != apex {
                assert_eq!(moved.points[other as usize], bounded.points[other as usize]);
            }
        }
        let check = check_volume_with_quads(&surface, &quads, &moved, &options);
        assert!(check.required_hold(), "{check:?}");
        // V7.
        assert_eq!(
            fill_bounded(&bounded, &bases, &apex_number, &options, &mut |_| true).unwrap(),
            moved
        );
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
        let pyramids = check.pyramids.unwrap();
        assert_eq!(pyramids.quads_without, 1);
        // In a grid of 2 by 2 every quadrilateral is at a corner of the
        // box, and its pyramid shares two sides with the pyramids across
        // the edges there. Its other two sides are faces of tetrahedra with
        // nothing behind them now, and the two it shared are sides of one
        // pyramid only, with no tetrahedron behind them either.
        assert_eq!(check.open_faces, 2);
        assert_eq!(pyramids.sides_missing, 2);
    }
}
