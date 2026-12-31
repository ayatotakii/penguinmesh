//! The four operations of a round on one patch (guide 6.2, step 2), and
//! the final flips (step 3).

use super::direction::{Ground, REGION_FLIP, REGION_NOT_OVER};
use super::size_field::SizeField;
use super::working_mesh::{Work, add, area_normal, distance, midpoint, scale};
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::quality::triangle_min_angle_deg;

/// Split edges longer than this multiple of the target length (guide 4.4).
pub(super) const SPLIT_ABOVE: f64 = 4.0 / 3.0;
/// Collapse edges shorter than this multiple of the target length (guide 4.4).
pub(super) const COLLAPSE_BELOW: f64 = 4.0 / 5.0;
/// Ideal number of edges at a fixed point of a patch (guide 6.2, "ideal
/// number of edges"): the angle the patch fills at the point, divided by
/// 60° and rounded, gives the ideal number of triangles; at the border of
/// the patch there is one edge more than triangles.
pub(super) fn fixed_valence(work: &Work, v: u32) -> usize {
    let p = work.points[v as usize];
    let angle: f64 = work.around[v as usize]
        .iter()
        .map(|&t| {
            let tri = work.triangles[t as usize];
            let at = tri
                .iter()
                .position(|&w| w == v)
                .expect("the point is a corner");
            let e1 = sub(work.points[tri[(at + 1) % 3] as usize], p);
            let e2 = sub(work.points[tri[(at + 2) % 3] as usize], p);
            norm(cross(e1, e2)).atan2(dot(e1, e2))
        })
        .sum();
    let triangles = ((angle.to_degrees() / 60.0).round() as usize).max(1);
    triangles + usize::from(work.open[v as usize])
}
/// Guide 6.2, step 2, split: an edge longer than 4/3 of the target length
/// at its middle is split there, and the new point is put on the surface.
/// Where the direction of the triangles does not allow that, the edge is
/// flipped if that makes the smallest angle of its two triangles larger
/// ("long edges that cannot be split"). Returns how many edges changed.
pub(super) fn split_long_edges(work: &mut Work, ground: &mut Ground, size: &SizeField) -> usize {
    let mut count = 0;
    for (a, b) in work.free_edges() {
        if work.edge_triangles(a, b).is_empty() {
            continue;
        }
        let middle = midpoint(work.points[a as usize], work.points[b as usize]);
        if work.length(a, b) <= SPLIT_ABOVE * size.at(middle) {
            continue;
        }
        let place = ground.between(a, b);
        let old = work.edge_triangles(a, b);
        let m = work.points.len() as u32;
        let new = (old.iter().map(|&t| work.triangles[t as usize]))
            .flat_map(|tri| [a, b].map(|end| tri.map(|v| if v == end { m } else { v })));
        if ground.allows(work, &old, new, Some((m, &place)), REGION_NOT_OVER) {
            work.split(a, b, place.point);
            ground.put(m, &place);
            count += 1;
        } else if flip_for_angle(work, ground, a, b) {
            count += 1;
        }
    }
    count
}
/// Guide 6.2, step 2, collapse: an edge shorter than 4/5 of the target
/// length at its middle is collapsed onto one of its ends: the fixed one if
/// there is one, otherwise the one with the smaller number. Not done if it
/// would move a fixed point, break the condition on the direction of the
/// triangles or the connectivity, or leave an edge that is too long by at
/// least the factor by which the collapsed edge was too short.
pub(super) fn collapse_short_edges(work: &mut Work, ground: &Ground, size: &SizeField) -> usize {
    let mut count = 0;
    for (a, b) in work.free_edges() {
        if work.edge_triangles(a, b).is_empty() {
            continue;
        }
        let middle = midpoint(work.points[a as usize], work.points[b as usize]);
        if work.length(a, b) >= COLLAPSE_BELOW * size.at(middle) {
            continue;
        }
        // The end to keep: the fixed one if there is one; otherwise the
        // one with the smaller number, or the other one if that fails.
        let choices: &[(u32, u32)] = match (work.fixed[a as usize], work.fixed[b as usize]) {
            (true, true) => continue,
            (false, true) => &[(a, b)],
            (true, false) => &[(b, a)],
            (false, false) => &[(b, a), (a, b)],
        };
        // The collapsed edge is `shortness` times too short. An edge the
        // collapse leaves must not be too long by that factor or more.
        // Edges that were to be split anyway do not count: the collapse
        // does not make them a problem.
        let shortness = size.at(middle) / work.length(a, b);
        for &(gone, kept) in choices {
            let (from, target) = (work.points[gone as usize], work.points[kept as usize]);
            let too_long = work.neighbors(gone).into_iter().any(|x| {
                let other = work.points[x as usize];
                let was_long = distance(from, other) > SPLIT_ABOVE * size.at(midpoint(from, other));
                !was_long && distance(target, other) >= shortness * size.at(midpoint(target, other))
            });
            if too_long || !work.stays_connected(gone, kept) {
                continue;
            }
            let old = &work.around[gone as usize];
            let new = (old.iter().map(|&t| work.triangles[t as usize]))
                .filter(|tri| !tri.contains(&kept))
                .map(|tri| tri.map(|v| if v == gone { kept } else { v }));
            if ground.allows(work, old, new, None, REGION_FLIP) {
                work.collapse(gone, kept);
                count += 1;
                break;
            }
        }
    }
    count
}
/// Guide 6.2, step 2, flip: an edge is flipped if that brings the numbers
/// of edges at its four points closer to their ideal numbers.
pub(super) fn flip_for_valence(work: &mut Work, ground: &Ground, ideal: &[usize]) {
    for (a, b) in work.free_edges() {
        let Some((_, _, c, d)) = work.wings(a, b) else {
            continue;
        };
        let off = |v: u32, change: isize| {
            (work.valence(v) as isize + change - ideal[v as usize] as isize).abs()
        };
        let before = off(a, 0) + off(b, 0) + off(c, 0) + off(d, 0);
        let after = off(a, -1) + off(b, -1) + off(c, 1) + off(d, 1);
        if after < before {
            flip(work, ground, a, b);
        }
    }
}
/// Flip an edge if the condition on the direction of the triangles allows it
/// (guide 6.2, step 2). Returns whether it was flipped.
fn flip(work: &mut Work, ground: &Ground, a: u32, b: u32) -> bool {
    work.flip_if(a, b, |work, old, new| {
        ground.allows(work, &old, new.into_iter(), None, REGION_FLIP)
    })
}
/// Flip an edge if that makes the smallest angle of its two triangles larger.
/// Returns whether it was flipped.
fn flip_for_angle(work: &mut Work, ground: &Ground, a: u32, b: u32) -> bool {
    let Some((t0, t1, c, d)) = work.wings(a, b) else {
        return false;
    };
    let p = |v: u32| work.points[v as usize];
    let smallest =
        |x: [Vec3; 3], y: [Vec3; 3]| triangle_min_angle_deg(&x).min(triangle_min_angle_deg(&y));
    let before = smallest(work.corners(t0), work.corners(t1));
    let after = smallest([p(a), p(d), p(c)], [p(d), p(b), p(c)]);
    after > before && flip(work, ground, a, b)
}
/// Guide 6.2, step 3: an edge is flipped if that makes the smallest angle
/// of its two triangles larger. Returns whether any edge was flipped.
pub(super) fn flip_for_angles(work: &mut Work, ground: &Ground) -> bool {
    let mut any = false;
    for (a, b) in work.free_edges() {
        any |= flip_for_angle(work, ground, a, b);
    }
    any
}
/// Guide 6.2, step 2, smoothing (guide 4.4): a point that is not fixed
/// moves, within its tangent plane, to the center of the triangles around
/// it, weighted by their area and the target length at their centers; then
/// it is put back on the surface. Points are moved one after another in the
/// order of their numbers, each seeing the moves made before it. A move
/// that breaks the condition on the direction of the triangles is not made.
pub(super) fn smooth(work: &mut Work, ground: &mut Ground, size: &SizeField) {
    let mut points: Vec<u32> = (0..work.triangles.len())
        .filter(|&t| work.alive[t])
        .flat_map(|t| work.triangles[t])
        .filter(|&v| !work.fixed[v as usize])
        .collect();
    points.sort_unstable();
    points.dedup();
    for v in points {
        let here = work.points[v as usize];
        let (mut center, mut weight, mut normal) = ([0.0; 3], 0.0, [0.0; 3]);
        for &t in &work.around[v as usize] {
            let corners = work.corners(t);
            let n = area_normal(corners);
            let middle = scale(add(add(corners[0], corners[1]), corners[2]), 1.0 / 3.0);
            let w = norm(n) * size.at(middle);
            center = add(center, scale(middle, w));
            weight += w;
            normal = add(normal, n);
        }
        let length = norm(normal);
        if weight == 0.0 || length == 0.0 {
            continue;
        }
        let normal = scale(normal, 1.0 / length);
        let step = sub(scale(center, 1.0 / weight), here);
        let in_plane = sub(step, scale(normal, dot(normal, step)));
        let place = ground.moved(v, in_plane);
        let around = &work.around[v as usize];
        let same = around.iter().map(|&t| work.triangles[t as usize]);
        if ground.allows(work, around, same, Some((v, &place)), REGION_NOT_OVER) {
            work.points[v as usize] = place.point;
            ground.put(v, &place);
        }
    }
}
