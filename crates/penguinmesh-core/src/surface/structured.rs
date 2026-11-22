//! Structured grids of quadrilaterals on patches whose border is four
//! ridges.
//!
//! This implements the theory guide `docs/theory/quad-surface-meshing.md`,
//! chapter 6, cited below as "quad-surface-meshing" with the section: the triangles of the
//! patch are laid flat on the unit square by a convex combination map, the
//! grid is made in the square, and its points are taken back onto the
//! triangles.

use robust::{Coord, orient2d};

use crate::bvh::Bvh;
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::quality::{quad_corners_positive, quad_quality};

use super::working_mesh::{EdgeKey, key};

/// Rounds of smoothing when quadrilaterals are not convex after the grid
/// was taken back onto the surface, `N_r` (quad-surface-meshing 6.5 and
/// 10). A count and not a run until nothing moves: that would spread the
/// points evenly and lose the spacing given on the ridges.
const RESCUE_ROUNDS: u32 = 10;

/// How the linear system of the map is solved is not part of the theory
/// guide, which only asks for the solution to the precision of the
/// arithmetic (quad-surface-meshing 6.3, step 4). Here: until the
/// remaining error of every equation is below `SOLVER_TOLERANCE`, in the
/// coordinates of the unit square, or `MAX_SOLVER_STEPS` steps. These are
/// details of this solver, not quantities to tune: whatever it leaves,
/// the map is accepted only if no triangle is turned over or flat, which
/// is decided exactly (6.3, step 5).
const SOLVER_TOLERANCE: f64 = 1e-13;
const MAX_SOLVER_STEPS: usize = 5000;

/// A corner of a quadrilateral: a point the patch shares with its
/// neighbours (on a ridge), or a point made inside the patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Vertex {
    Shared(u32),
    New(u32),
}

/// What an edge of the border of a grid lies on: a ridge, or the outer
/// edge of the layers along a ridge, when the grid is what is left of a
/// patch with layers (quad-surface-meshing 6.1; layers 6.6). Both carry the
/// number of the ridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Along {
    Ridge(u32),
    Layers(u32),
}

impl std::fmt::Display for Along {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Along::Ridge(id) => write!(f, "ridge {id}"),
            Along::Layers(id) => write!(f, "the outer edge of the layers along ridge {id}"),
        }
    }
}

/// The triangles of a patch that are laid flat on the square: the
/// background triangles, made as a triangle mesh of the patch
/// (quad-surface-meshing 6.3, step 1), or of what is left of it outside
/// its layers (layers 6.6). For asking whether a patch can be a grid, the
/// original triangles do as well, with the grid points of the ridges put
/// in: the conditions (6.1) are the same on both.
#[derive(Clone)]
pub(super) struct Input {
    pub points: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    /// For every point on the border that is a grid point of a ridge or a
    /// point of the outer edge of layers, its number in the surface mesh
    /// being made.
    pub shared: Vec<Option<u32>>,
    /// The edges of the triangles that lie on ridges or on the outer edge
    /// of layers, with what they lie on; sorted.
    pub border_edges: Vec<(EdgeKey, Along)>,
}

/// The structured grid of a patch.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Grid {
    /// Points made inside the patch.
    pub points: Vec<Vec3>,
    /// Quadrilaterals, their corners going round as the triangles of the
    /// patch do.
    pub quads: Vec<[Vertex; 4]>,
}

/// Make the structured grid of a patch (quad-surface-meshing 6.1 to 6.6), or say
/// why it cannot be made, as what reads after the patch's name ("cannot be
/// a structured grid: ..."). `surface` holds the original triangles of the
/// patch, for putting smoothed points back on it; `smoothing` is `N_w`.
pub(super) fn structured_grid(
    input: &Input,
    surface: &Bvh,
    smoothing: u32,
) -> Result<Grid, String> {
    let fail = |what: String| format!("cannot be a structured grid: {what}");
    let (inner, sides) = conditions(input).map_err(fail)?;
    // 6.3, step 1: the inner edges that would go into a side of the square
    // are split first.
    let dividing = dividing_edges(input, &inner, &sides);
    let split;
    let input = if dividing.is_empty() {
        input
    } else {
        split = split_edges(input, &dividing);
        &split
    };
    let flat = map_to_square(input, &sides).map_err(fail)?;
    let mut grid = grid_in_square(input, &sides, &flat).map_err(fail)?;
    // 6.5: the points taken back lie on the background triangles; put them
    // on the surface.
    for (point, shared) in grid.points.iter_mut().zip(&grid.shared) {
        if shared.is_none()
            && let Some((on_surface, _)) = surface.nearest(*point)
        {
            *point = on_surface;
        }
    }
    // quad-surface-meshing 6.5: at least `N_r` rounds where a
    // quadrilateral is not convex.
    let rounds = if all_valid(&grid) {
        smoothing
    } else {
        smoothing.max(RESCUE_ROUNDS)
    };
    smooth(&mut grid, surface, rounds);
    let invalid = grid.cells.iter().filter(|cell| !grid.valid(cell)).count();
    if invalid > 0 {
        return Err(fail(format!(
            "{invalid} of its {} quadrilaterals have a corner that is not convex, \
             even after smoothing; a ridge along the fold of the surface there may help",
            grid.cells.len()
        )));
    }
    Ok(grid.finish())
}

/// Why a patch cannot be a structured grid, by the conditions of
/// quad-surface-meshing 6.1, without making the grid.
pub(super) fn obstacle(input: &Input) -> Option<String> {
    conditions(input).err()
}

/// quad-surface-meshing 6.1: the three conditions, in their order. Gives
/// the edges inside the patch and the four sides of the grid (6.2).
fn conditions(input: &Input) -> Result<(Vec<EdgeKey>, [Side; 4]), String> {
    let border = border_loop(input)?;
    let sides = sides_of(input, &border.points)?;
    check_sides(&sides)?;
    Ok((border.inner, sides))
}

/// The border of a patch that is a disc.
struct Border {
    /// Its points, going round as the triangles do.
    points: Vec<u32>,
    /// The edges with a triangle on both sides; sorted.
    inner: Vec<EdgeKey>,
}

/// `ridge 3`, or `ridges 3, 5 and 8`.
fn ridge_names(lines: &[Along]) -> String {
    let ids: Option<Vec<String>> = lines
        .iter()
        .map(|line| match line {
            Along::Ridge(id) => Some(id.to_string()),
            Along::Layers(_) => None,
        })
        .collect();
    match ids {
        Some(words) => match words.as_slice() {
            [] => "no ridge".to_string(),
            [one] => format!("ridge {one}"),
            [first @ .., last] => format!("ridges {} and {last}", first.join(", ")),
        },
        None => {
            let words: Vec<String> = lines.iter().map(Along::to_string).collect();
            match words.as_slice() {
                [first @ .., last] if !first.is_empty() => {
                    format!("{} and {last}", first.join(", "))
                }
                _ => words.join(""),
            }
        }
    }
}

/// The border of the patch as one loop of points, going round as its
/// triangles do (quad-surface-meshing 6.1, condition 1, and the second
/// half of condition 2: no ridge runs inside the patch).
fn border_loop(input: &Input) -> Result<Border, String> {
    let mut edges: Vec<(EdgeKey, u32, u32)> = input
        .triangles
        .iter()
        .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        .map(|(a, b)| (key(a, b), a, b))
        .collect();
    edges.sort_unstable();
    let mut outgoing: Vec<(u32, u32)> = Vec::new();
    let mut inner: Vec<EdgeKey> = Vec::new();
    for group in edges.chunk_by(|x, y| x.0 == y.0) {
        match group {
            [(_, a, b)] => outgoing.push((*a, *b)),
            [(edge, _, _), _] => inner.push(*edge),
            _ => return Err("an edge of its triangles has more than two triangles".into()),
        }
    }
    outgoing.sort_unstable();
    if outgoing.is_empty() {
        return Err("it has no border".into());
    }
    if outgoing.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err("its border touches itself at a point".into());
    }
    let along = |edge: EdgeKey| {
        input
            .border_edges
            .binary_search_by_key(&edge, |e| e.0)
            .ok()
            .map(|i| input.border_edges[i].1)
    };
    if let Some(line) = inner.iter().find_map(|&edge| along(edge)) {
        return Err(format!(
            "{line} runs inside the patch, not along its border"
        ));
    }
    let mut used: Vec<u32> = input.triangles.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    let euler =
        used.len() as i64 - (inner.len() + outgoing.len()) as i64 + input.triangles.len() as i64;
    // Follow the border from its first point.
    let next = |v: u32| {
        outgoing
            .binary_search_by_key(&v, |e| e.0)
            .ok()
            .map(|i| outgoing[i].1)
    };
    let start = outgoing[0].0;
    let mut border = vec![start];
    let mut v = next(start).ok_or("its border is not closed")?;
    while v != start {
        border.push(v);
        if border.len() > outgoing.len() {
            return Err("its border is not closed".into());
        }
        v = next(v).ok_or("its border is not closed")?;
    }
    if border.len() != outgoing.len() {
        // Every point has one edge leaving it, so the border is loops.
        let mut seen = vec![false; input.points.len()];
        let mut loops = 0;
        for &(from, _) in &outgoing {
            if seen[from as usize] {
                continue;
            }
            loops += 1;
            let mut v = from;
            while !seen[v as usize] {
                seen[v as usize] = true;
                v = next(v).ok_or("its border is not closed")?;
            }
        }
        let mut ridges: Vec<Along> = outgoing
            .iter()
            .filter_map(|&(a, b)| along(key(a, b)))
            .collect();
        ridges.sort_unstable();
        ridges.dedup();
        return Err(format!(
            "its border is {loops} loops with {} in all ({}), as for a patch with a hole; \
             a structured grid needs a border of one loop of exactly four ridges",
            count_of(ridges.len()),
            ridge_names(&ridges)
        ));
    }
    if euler != 1 {
        return Err(format!(
            "it is not a disc (Euler characteristic {euler} instead of 1)"
        ));
    }
    Ok(Border {
        points: border,
        inner,
    })
}

/// `1 ridge`, `5 ridges`.
fn count_of(ridges: usize) -> String {
    if ridges == 1 {
        "1 ridge".to_string()
    } else {
        format!("{ridges} ridges")
    }
}

/// A side of the grid: one ridge of the border, or the outer edge of the
/// layers along one, from its corner to the next one, both included
/// (quad-surface-meshing 6.2; layers 6.6).
struct Side {
    along: Along,
    /// The points of the patch along the side.
    points: Vec<u32>,
    /// The places in `points` of the grid points.
    grid: Vec<usize>,
}

/// quad-surface-meshing 6.1, condition 2, and 6.2: the border is exactly
/// four ridges, each of which is a side of the grid; the corners are
/// where they meet. No angle is looked at. The sides go round as the
/// border does, from the corner with the smallest number.
fn sides_of(input: &Input, border: &[u32]) -> Result<[Side; 4], String> {
    let n = border.len();
    let mut ridges = Vec::with_capacity(n);
    for i in 0..n {
        let edge = key(border[i], border[(i + 1) % n]);
        let at = input
            .border_edges
            .binary_search_by_key(&edge, |e| e.0)
            .map_err(|_| "a part of its border is not a ridge".to_string())?;
        ridges.push(input.border_edges[at].1);
    }
    // Where a ridge starts on the border.
    let mut starts: Vec<usize> = (0..n)
        .filter(|&i| ridges[i] != ridges[(i + n - 1) % n])
        .collect();
    if starts.is_empty() {
        starts.push(0);
    }
    let ids: Vec<Along> = starts.iter().map(|&i| ridges[i]).collect();
    if ids.len() != 4 {
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        return Err(format!(
            "its border has {} ({}), and a structured grid needs a border of exactly four \
             ridges, one for each side{}",
            count_of(ids.len()),
            ridge_names(&sorted),
            if ids.len() > 4 {
                "; a side divided into several ridges, as where a ridge of a neighbouring \
                 patch ends on it, does not count as one side"
            } else {
                ""
            }
        ));
    }
    if let Some(&twice) = ids
        .iter()
        .find(|&&id| ids.iter().filter(|&&x| x == id).count() > 1)
    {
        return Err(format!(
            "{twice} is on its border in two places, so the border is not four ridges"
        ));
    }
    let mut corners = Vec::with_capacity(4);
    for &i in &starts {
        corners.push(
            input.shared[border[i] as usize]
                .ok_or("a corner of its border is not a grid point of the ridges")?,
        );
    }
    let first = (0..4).min_by_key(|&k| corners[k]).expect("four corners");
    starts.rotate_left(first);
    Ok([0, 1, 2, 3].map(|k| {
        let (from, to) = (starts[k], starts[(k + 1) % 4]);
        let length = (to + n - from) % n;
        let points: Vec<u32> = (0..=length).map(|i| border[(from + i) % n]).collect();
        let grid = (0..points.len())
            .filter(|&i| input.shared[points[i] as usize].is_some())
            .collect();
        Side {
            along: ridges[from],
            points,
            grid,
        }
    }))
}

/// quad-surface-meshing 6.1, condition 3: opposite ridges have the same
/// number of segments.
fn check_sides(sides: &[Side; 4]) -> Result<(), String> {
    let segments = |k: usize| sides[k].grid.len() - 1;
    let mut problems = Vec::new();
    for (a, b) in [(0, 2), (1, 3)] {
        let (m, n) = (segments(a), segments(b));
        if m != n {
            problems.push(format!(
                "{} has {m} segments and the opposite {} has {n}; \
                 give both the same number, for example {m} or {n}",
                sides[a].along,
                match sides[b].along {
                    Along::Ridge(id) => format!("ridge {id}"),
                    layers => layers.to_string(),
                },
            ));
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "opposite ridges must have the same number of segments: {}",
            problems.join("; ")
        ))
    }
}

/// quad-surface-meshing 6.3, step 1: the edges inside the patch that join
/// two points of the same ridge, against the assumption of the theorem of
/// 2.3. A corner is a point of both ridges that meet there. Such an edge
/// goes into a side of the square, and the triangles between it and the
/// ridge become a segment there.
fn dividing_edges(input: &Input, inner: &[EdgeKey], sides: &[Side; 4]) -> Vec<EdgeKey> {
    // For every point, the sides it is on, as bits.
    let mut on_side = vec![0u8; input.points.len()];
    for (k, side) in sides.iter().enumerate() {
        for &v in &side.points {
            on_side[v as usize] |= 1 << k;
        }
    }
    inner
        .iter()
        .copied()
        .filter(|&(a, b)| on_side[a as usize] & on_side[b as usize] != 0)
        .collect()
}

/// quad-surface-meshing 6.3, step 1: split every one of `edges` at its
/// middle, and the triangles on both its sides in two. The new points are
/// inside the patch, and every new edge ends at one of them.
fn split_edges(input: &Input, edges: &[EdgeKey]) -> Input {
    let mut out = input.clone();
    for &(a, b) in edges {
        let (pa, pb) = (out.points[a as usize], out.points[b as usize]);
        let middle = out.points.len() as u32;
        out.points.push([0, 1, 2].map(|k| 0.5 * (pa[k] + pb[k])));
        out.shared.push(None);
        for t in 0..out.triangles.len() {
            let triangle = out.triangles[t];
            if triangle.contains(&a) && triangle.contains(&b) {
                out.triangles[t] = triangle.map(|v| if v == b { middle } else { v });
                out.triangles
                    .push(triangle.map(|v| if v == a { middle } else { v }));
            }
        }
    }
    out
}

/// The point of the square `[0, 1]²` at the fraction `t` of side `k`,
/// going round from (0, 0) through (1, 0), (1, 1) and (0, 1)
/// (quad-surface-meshing 6.2 and 6.3, step 2).
fn on_square(k: usize, t: f64) -> [f64; 2] {
    match k {
        0 => [t, 0.0],
        1 => [1.0, t],
        2 => [1.0 - t, 1.0],
        _ => [0.0, 1.0 - t],
    }
}

/// quad-surface-meshing 6.3: lay the triangles of the patch flat on the unit
/// square. Returns the place of every point in the square.
fn map_to_square(input: &Input, sides: &[Side; 4]) -> Result<Vec<[f64; 2]>, String> {
    let n = input.points.len();
    let mut flat = vec![[f64::NAN; 2]; n];
    let mut on_border = vec![false; n];
    // Step 2: the corners go to the corners of the square, the other
    // border points to its sides, by their share of the length.
    for (k, side) in sides.iter().enumerate() {
        let mut lengths = vec![0.0];
        for pair in side.points.windows(2) {
            let step = norm(sub(
                input.points[pair[1] as usize],
                input.points[pair[0] as usize],
            ));
            lengths.push(lengths.last().unwrap() + step);
        }
        let total = *lengths.last().unwrap();
        for (i, &v) in side.points.iter().enumerate().take(side.points.len() - 1) {
            flat[v as usize] = on_square(k, if i == 0 { 0.0 } else { lengths[i] / total });
            on_border[v as usize] = true;
        }
    }
    // Step 3: mean value weights; step 6: equal weights at the points
    // where a mean value weight cannot be computed (a triangle of no area,
    // an edge without length), and everywhere if the result is not
    // accepted. Step 5: the result is accepted only if no triangle is
    // turned over or flat.
    let mut folded = Vec::new();
    for weights in [mean_value_weights(input), equal_weights(input)] {
        solve_inside(&weights, &on_border, &mut flat);
        folded = folded_triangles(input, &flat);
        if folded.is_empty() {
            return Ok(flat);
        }
    }
    let on_sides = folded
        .iter()
        .any(|&t| input.triangles[t].iter().all(|&v| on_border[v as usize]));
    Err(format!(
        "its triangles cannot be laid flat on a square without {} of them turning over or \
         becoming flat{}",
        folded.len(),
        if on_sides {
            " (some have all their corners on the border)"
        } else {
            ""
        }
    ))
}

/// For every point, its neighbours with their weights, sorted by
/// neighbour.
type Weights = Vec<Vec<(u32, f64)>>;

/// Mean value weights (quad-surface-meshing 2.3, 6.3 step 3): the weight of the edge
/// from `i` to `j` is `(tan(α/2) + tan(β/2)) / |x_j - x_i|`, with `α` and
/// `β` the angles at `i` of the two triangles of the edge. At a point where
/// one of them is not a finite positive number, as at a point repeated or
/// next to a triangle of no area, all its neighbours weigh the same
/// instead (6.3, step 6).
fn mean_value_weights(input: &Input) -> Weights {
    let mut weights: Weights = vec![Vec::new(); input.points.len()];
    for tri in &input.triangles {
        for at in 0..3 {
            let (i, j, k) = (tri[at], tri[(at + 1) % 3], tri[(at + 2) % 3]);
            let p = input.points[i as usize];
            let (u, v) = (
                sub(input.points[j as usize], p),
                sub(input.points[k as usize], p),
            );
            let (lu, lv) = (norm(u), norm(v));
            // tan(θ/2) = sin θ / (1 + cos θ)
            let half = norm(cross(u, v)) / (lu * lv + dot(u, v));
            weights[i as usize].push((j, half / lu));
            weights[i as usize].push((k, half / lv));
        }
    }
    for list in &mut weights {
        list.sort_by_key(|&(j, _)| j);
        let mut merged: Vec<(u32, f64)> = Vec::with_capacity(list.len() / 2);
        for &(j, w) in list.iter() {
            match merged.last_mut() {
                Some(last) if last.0 == j => last.1 += w,
                _ => merged.push((j, w)),
            }
        }
        if !merged.iter().all(|&(_, w)| w.is_finite() && w > 0.0) {
            for neighbour in &mut merged {
                neighbour.1 = 1.0;
            }
        }
        *list = merged;
    }
    weights
}

/// Equal weights: Tutte's barycentric map (quad-surface-meshing 2.3, 6.3 step 6).
fn equal_weights(input: &Input) -> Weights {
    let mut weights: Weights = vec![Vec::new(); input.points.len()];
    for tri in &input.triangles {
        for at in 0..3 {
            let (i, j) = (tri[at], tri[(at + 1) % 3]);
            weights[i as usize].push((j, 1.0));
            weights[j as usize].push((i, 1.0));
        }
    }
    for list in &mut weights {
        list.sort_by_key(|&(j, _)| j);
        list.dedup_by_key(|&mut (j, _)| j);
    }
    weights
}

/// Place every point off the border at the weighted mean of its
/// neighbours: solve `x_i - Σ_j λ_ij x_j = 0` with `λ_ij` the weights
/// divided by their sum (quad-surface-meshing 6.3, step 3), for both
/// coordinates. A patch without points inside has nothing to solve.
fn solve_inside(weights: &Weights, on_border: &[bool], flat: &mut [[f64; 2]]) {
    let inside: Vec<u32> = (0..flat.len() as u32)
        .filter(|&v| !on_border[v as usize] && !weights[v as usize].is_empty())
        .collect();
    if inside.is_empty() {
        return;
    }
    let mut unknown = vec![u32::MAX; flat.len()];
    for (row, &v) in inside.iter().enumerate() {
        unknown[v as usize] = row as u32;
    }
    // Rows of `I - Λ` over the unknowns, and the known side.
    let mut rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(inside.len());
    let mut known = vec![[0.0; 2]; inside.len()];
    for (row, &v) in inside.iter().enumerate() {
        let list = &weights[v as usize];
        let sum: f64 = list.iter().map(|&(_, w)| w).sum();
        let mut entries = Vec::with_capacity(list.len());
        for &(j, w) in list {
            let lambda = w / sum;
            match unknown[j as usize] {
                u32::MAX => {
                    for c in 0..2 {
                        known[row][c] += lambda * flat[j as usize][c];
                    }
                }
                col => entries.push((col, -lambda)),
            }
        }
        rows.push(entries);
    }
    for c in 0..2 {
        let b: Vec<f64> = known.iter().map(|k| k[c]).collect();
        // Start from the middle of the square.
        let mut x = vec![0.5; inside.len()];
        bicgstab(&rows, &b, &mut x);
        for (row, &v) in inside.iter().enumerate() {
            flat[v as usize][c] = x[row];
        }
    }
}

/// `y = A x` for `A = I + rows`.
fn multiply(rows: &[Vec<(u32, f64)>], x: &[f64], y: &mut [f64]) {
    for (i, row) in rows.iter().enumerate() {
        y[i] = x[i] + row.iter().map(|&(j, a)| a * x[j as usize]).sum::<f64>();
    }
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn largest(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Solve `(I + rows) x = b` by BiCGSTAB (van der Vorst 1992), from the
/// `x` given. The steps are always the same for the same system. Which
/// solver this is and when it stops are details of the implementation
/// (quad-surface-meshing 6.3, step 4).
fn bicgstab(rows: &[Vec<(u32, f64)>], b: &[f64], x: &mut [f64]) {
    let n = b.len();
    let mut ax = vec![0.0; n];
    multiply(rows, x, &mut ax);
    let mut r: Vec<f64> = (0..n).map(|i| b[i] - ax[i]).collect();
    let r0 = r.clone();
    let (mut rho, mut alpha, mut omega) = (1.0, 1.0, 1.0);
    let (mut v, mut p) = (vec![0.0; n], vec![0.0; n]);
    let (mut s, mut t) = (vec![0.0; n], vec![0.0; n]);
    for _ in 0..MAX_SOLVER_STEPS {
        if largest(&r) <= SOLVER_TOLERANCE {
            return;
        }
        let rho_next = inner(&r0, &r);
        if rho_next == 0.0 || omega == 0.0 {
            return;
        }
        let beta = (rho_next / rho) * (alpha / omega);
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        multiply(rows, &p, &mut v);
        let along = inner(&r0, &v);
        if along == 0.0 {
            return;
        }
        alpha = rho_next / along;
        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        if largest(&s) <= SOLVER_TOLERANCE {
            for i in 0..n {
                x[i] += alpha * p[i];
            }
            return;
        }
        multiply(rows, &s, &mut t);
        let tt = inner(&t, &t);
        omega = if tt > 0.0 { inner(&t, &s) / tt } else { 0.0 };
        for i in 0..n {
            x[i] += alpha * p[i] + omega * s[i];
            r[i] = s[i] - omega * t[i];
        }
        rho = rho_next;
    }
}

fn coord(p: [f64; 2]) -> Coord<f64> {
    Coord { x: p[0], y: p[1] }
}

/// The triangles that are turned over or flat in the square, decided
/// exactly (quad-surface-meshing 6.3, step 5).
fn folded_triangles(input: &Input, flat: &[[f64; 2]]) -> Vec<usize> {
    (0..input.triangles.len())
        .filter(|&t| {
            let [a, b, c] = input.triangles[t].map(|v| flat[v as usize]);
            orient2d(coord(a), coord(b), coord(c)).partial_cmp(&0.0)
                != Some(std::cmp::Ordering::Greater)
        })
        .collect()
}

/// A grid while it is being made: its points by `(i, j)`, row by row.
struct Work {
    columns: usize,
    rows: usize,
    points: Vec<Vec3>,
    /// The number of a point in the surface mesh, for points on the border.
    shared: Vec<Option<u32>>,
    /// The four points of every cell, by their place in `points`.
    cells: Vec<[usize; 4]>,
}

impl Work {
    fn at(&self, i: usize, j: usize) -> usize {
        j * (self.columns + 1) + i
    }

    fn corners(&self, cell: &[usize; 4]) -> [Vec3; 4] {
        cell.map(|v| self.points[v])
    }

    /// quad-surface-meshing 5.2, P3: every corner is convex against the
    /// quadrilateral's own normal (1.3), decided exactly.
    fn valid(&self, cell: &[usize; 4]) -> bool {
        quad_corners_positive(&self.corners(cell))
    }

    fn finish(self) -> Grid {
        let mut number = vec![Vertex::New(u32::MAX); self.points.len()];
        let mut points = Vec::new();
        for (v, shared) in self.shared.iter().enumerate() {
            number[v] = match shared {
                Some(g) => Vertex::Shared(*g),
                None => {
                    points.push(self.points[v]);
                    Vertex::New(points.len() as u32 - 1)
                }
            };
        }
        Grid {
            points,
            quads: self
                .cells
                .iter()
                .map(|cell| cell.map(|v| number[v]))
                .collect(),
        }
    }
}

fn all_valid(grid: &Work) -> bool {
    grid.cells.iter().all(|cell| grid.valid(cell))
}

/// quad-surface-meshing 6.4 and 6.5: make the grid in the square, and take its
/// points back onto the triangles of the patch.
fn grid_in_square(input: &Input, sides: &[Side; 4], flat: &[[f64; 2]]) -> Result<Work, String> {
    let (m, n) = (sides[0].grid.len() - 1, sides[1].grid.len() - 1);
    let grid_point = |k: usize, g: usize| sides[k].points[sides[k].grid[g]];
    // b_i, t_i, l_j and r_j of quad-surface-meshing 6.4, as points of the patch.
    let bottom = |i: usize| grid_point(0, i);
    let right = |j: usize| grid_point(1, j);
    let top = |i: usize| grid_point(2, m - i);
    let left = |j: usize| grid_point(3, n - j);
    let corners3 = |t: usize| input.triangles[t].map(|v| input.points[v as usize]);
    let locator = Locator::new(input, flat);

    let mut work = Work {
        columns: m,
        rows: n,
        points: Vec::with_capacity((m + 1) * (n + 1)),
        shared: Vec::with_capacity((m + 1) * (n + 1)),
        cells: Vec::with_capacity(m * n),
    };
    for j in 0..=n {
        for i in 0..=m {
            let on_border = match (i, j) {
                (_, 0) => Some(bottom(i)),
                (_, _) if j == n => Some(top(i)),
                (0, _) => Some(left(j)),
                (_, _) if i == m => Some(right(j)),
                _ => None,
            };
            if let Some(v) = on_border {
                // A grid point of a ridge, exactly where it is
                // (quad-surface-meshing 6.5, P1).
                work.points.push(input.points[v as usize]);
                work.shared.push(input.shared[v as usize]);
                continue;
            }
            // quad-surface-meshing 6.4: where the segment from b_i to t_i crosses the
            // one from l_j to r_j. With b = (x_b, 0), t = (x_t, 1),
            // l = (0, y_l) and r = (1, y_r) the point solves
            // x = x_b + y (x_t - x_b) and y = y_l + x (y_r - y_l).
            let (b, t) = (flat[bottom(i) as usize], flat[top(i) as usize]);
            let (l, r) = (flat[left(j) as usize], flat[right(j) as usize]);
            let (dx, dy) = (t[0] - b[0], r[1] - l[1]);
            let x = (b[0] + l[1] * dx) / (1.0 - dx * dy);
            let y = l[1] + x * dy;
            let (t, weights) = locator.find([x, y]).ok_or_else(|| {
                format!("grid point ({i}, {j}) was not found in the triangles laid flat")
            })?;
            // From the first corner along the two edges: a coordinate that
            // all three corners share stays exactly as it is.
            let [a, b, c] = corners3(t);
            let p =
                [0, 1, 2].map(|k| a[k] + weights[1] * (b[k] - a[k]) + weights[2] * (c[k] - a[k]));
            work.points.push(p);
            work.shared.push(None);
        }
    }
    for j in 0..n {
        for i in 0..m {
            work.cells.push([
                work.at(i, j),
                work.at(i + 1, j),
                work.at(i + 1, j + 1),
                work.at(i, j + 1),
            ]);
        }
    }
    Ok(work)
}

/// Finds the triangle laid flat that holds a point of the square, with a
/// grid of buckets over the square.
struct Locator<'a> {
    triangles: &'a [[u32; 3]],
    flat: &'a [[f64; 2]],
    cells: usize,
    /// For every bucket, the triangles whose box reaches it, ascending.
    buckets: Vec<Vec<u32>>,
}

impl<'a> Locator<'a> {
    fn new(input: &'a Input, flat: &'a [[f64; 2]]) -> Self {
        let cells = ((input.triangles.len() as f64).sqrt().ceil() as usize).max(1);
        let mut buckets = vec![Vec::new(); cells * cells];
        let bucket = |x: f64| ((x * cells as f64).floor().max(0.0) as usize).min(cells - 1);
        for (t, tri) in input.triangles.iter().enumerate() {
            let corners = tri.map(|v| flat[v as usize]);
            let low =
                [0, 1].map(|c| bucket(corners.iter().map(|p| p[c]).fold(f64::INFINITY, f64::min)));
            let high = [0, 1].map(|c| {
                bucket(
                    corners
                        .iter()
                        .map(|p| p[c])
                        .fold(f64::NEG_INFINITY, f64::max),
                )
            });
            for y in low[1]..=high[1] {
                for x in low[0]..=high[0] {
                    buckets[y * cells + x].push(t as u32);
                }
            }
        }
        Locator {
            triangles: &input.triangles,
            flat,
            cells,
            buckets,
        }
    }

    /// The first triangle that holds `p`, on its border included, decided
    /// exactly (quad-surface-meshing 6.5), and the barycentric coordinates of `p`
    /// in it.
    fn find(&self, p: [f64; 2]) -> Option<(usize, [f64; 3])> {
        let bucket =
            |x: f64| ((x * self.cells as f64).floor().max(0.0) as usize).min(self.cells - 1);
        let list = &self.buckets[bucket(p[1]) * self.cells + bucket(p[0])];
        list.iter().find_map(|&t| {
            let [a, b, c] = self.triangles[t as usize].map(|v| self.flat[v as usize]);
            let inside = orient2d(coord(a), coord(b), coord(p)) >= 0.0
                && orient2d(coord(b), coord(c), coord(p)) >= 0.0
                && orient2d(coord(c), coord(a), coord(p)) >= 0.0;
            if !inside {
                return None;
            }
            let area = |u: [f64; 2], v: [f64; 2], w: [f64; 2]| {
                (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
            };
            let whole = area(a, b, c);
            Some((
                t as usize,
                [
                    area(p, b, c) / whole,
                    area(a, p, c) / whole,
                    area(a, b, p) / whole,
                ],
            ))
        })
    }
}

/// quad-surface-meshing 6.6: move the points inside the grid by the difference
/// form of the equations of quad-surface-meshing 2.2 (Winslow), put them back on the
/// surface, and keep a move only if the smallest `q_J` of the four
/// quadrilaterals around the point does not fall. `rounds` is `N_w`, or
/// `N_r` at least where a quadrilateral is not convex (6.5).
fn smooth(grid: &mut Work, surface: &Bvh, rounds: u32) {
    let (m, n) = (grid.columns, grid.rows);
    if m < 2 || n < 2 {
        return;
    }
    let around = |grid: &Work, i: usize, j: usize| {
        [(i - 1, j - 1), (i, j - 1), (i - 1, j), (i, j)].map(|(ci, cj)| grid.cells[cj * m + ci])
    };
    let worst = |grid: &Work, cells: &[[usize; 4]; 4]| {
        cells
            .iter()
            .map(|cell| quad_quality(&grid.corners(cell)).scaled_jacobian)
            .fold(f64::INFINITY, f64::min)
    };
    for _ in 0..rounds {
        for j in 1..n {
            for i in 1..m {
                let x = |di: isize, dj: isize| {
                    grid.points[grid.at((i as isize + di) as usize, (j as isize + dj) as usize)]
                };
                let (east, west, north, south) = (x(1, 0), x(-1, 0), x(0, 1), x(0, -1));
                let x_xi = sub(east, west).map(|c| c / 2.0);
                let x_eta = sub(north, south).map(|c| c / 2.0);
                let alpha = dot(x_eta, x_eta);
                let gamma = dot(x_xi, x_xi);
                let beta = dot(x_xi, x_eta);
                if alpha + gamma == 0.0 {
                    continue;
                }
                let (ne, nw, se, sw) = (x(1, 1), x(-1, 1), x(1, -1), x(-1, -1));
                let moved: Vec3 = [0, 1, 2].map(|c| {
                    (alpha * (east[c] + west[c]) + gamma * (north[c] + south[c])
                        - 0.5 * beta * (ne[c] - nw[c] - se[c] + sw[c]))
                        / (2.0 * (alpha + gamma))
                });
                let Some((on_surface, _)) = surface.nearest(moved) else {
                    return;
                };
                let v = grid.at(i, j);
                let cells = around(grid, i, j);
                let before = worst(grid, &cells);
                let old_point = grid.points[v];
                grid.points[v] = on_surface;
                if worst(grid, &cells) < before {
                    grid.points[v] = old_point;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A patch made of the triangles of `points` and `triangles`, whose
    /// border points are all grid points, numbered as the points. A ridge
    /// starts at each of the places `corners` of the border; they are
    /// numbered from 0.
    fn patch(
        points: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
        border: &[u32],
        corners: &[usize],
    ) -> Input {
        let mut shared = vec![None; points.len()];
        for &v in border {
            shared[v as usize] = Some(v);
        }
        let mut border_edges: Vec<(EdgeKey, Along)> = (0..border.len())
            .map(|k| {
                let ridge = corners.iter().rposition(|&c| c <= k).unwrap_or(0);
                (
                    key(border[k], border[(k + 1) % border.len()]),
                    Along::Ridge(ridge as u32),
                )
            })
            .collect();
        border_edges.sort_unstable();
        Input {
            points,
            triangles,
            shared,
            border_edges,
        }
    }

    /// The patch of `square(k)`, with its four sides as ridges 0 to 3.
    fn square_patch((points, triangles, border): (Vec<Vec3>, Vec<[u32; 3]>, Vec<u32>)) -> Input {
        let k = border.len() / 4;
        patch(points, triangles, &border, &[0, k, 2 * k, 3 * k])
    }

    /// The unit square cut into `k` by `k` cells, each in two triangles,
    /// with the points of its border in order round it.
    fn square(k: u32) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<u32>) {
        let at = |i: u32, j: u32| j * (k + 1) + i;
        let points = (0..=k)
            .flat_map(|j| {
                (0..=k).map(move |i| {
                    [
                        f64::from(i) / f64::from(k),
                        f64::from(j) / f64::from(k),
                        0.0,
                    ]
                })
            })
            .collect();
        let mut triangles = Vec::new();
        for j in 0..k {
            for i in 0..k {
                triangles.push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                triangles.push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        let mut border = Vec::new();
        border.extend((0..k).map(|i| at(i, 0)));
        border.extend((0..k).map(|j| at(k, j)));
        border.extend((0..k).map(|i| at(k - i, k)));
        border.extend((0..k).map(|j| at(0, k - j)));
        (points, triangles, border)
    }

    fn surface_of(input: &Input) -> Bvh {
        Bvh::new(
            input
                .triangles
                .iter()
                .map(|t| t.map(|v| input.points[v as usize]))
                .collect(),
        )
    }

    fn position(input: &Input, grid: &Grid, v: Vertex) -> Vec3 {
        match v {
            Vertex::Shared(g) => input.points[g as usize],
            Vertex::New(k) => grid.points[k as usize],
        }
    }

    // quad-surface-meshing 11 (required): a flat square divided evenly on all four
    // sides gives exactly the regular grid (P4).
    #[test]
    fn a_flat_square_gives_the_regular_grid() {
        // Only the border points are given; the inside is made anew.
        let input = square_patch(square(4));
        assert_eq!(obstacle(&input), None);
        let grid = structured_grid(&input, &surface_of(&input), 0).unwrap();
        assert_eq!(grid.quads.len(), 16);
        assert_eq!(grid.points.len(), 9);
        let mut seen: Vec<[i64; 2]> = Vec::new();
        for quad in &grid.quads {
            let p = quad.map(|v| position(&input, &grid, v));
            for corner in p {
                let scaled = [corner[0] * 4.0, corner[1] * 4.0];
                // Each corner is a point of the regular grid.
                assert!((scaled[0] - scaled[0].round()).abs() < 1e-12, "{corner:?}");
                assert!((scaled[1] - scaled[1].round()).abs() < 1e-12, "{corner:?}");
                assert_eq!(corner[2], 0.0);
                seen.push([scaled[0].round() as i64, scaled[1].round() as i64]);
            }
            // Each cell is a square of side 1/4, turning as the triangles do.
            let q = quad_quality(&p);
            assert!((q.scaled_jacobian - 1.0).abs() < 1e-12);
            assert!((q.condition - 1.0).abs() < 1e-12);
        }
        seen.sort_unstable();
        seen.dedup();
        // (m + 1)(n + 1) points (P4).
        assert_eq!(seen.len(), 25);
    }

    // quad-surface-meshing 6.3: the map to the square folds over no triangle, on a
    // patch whose triangles are far from regular.
    #[test]
    fn the_map_to_the_square_does_not_fold_over() {
        let (mut points, triangles, border) = square(6);
        // Shift the points inside, so that the triangles differ a lot.
        for (v, p) in points.iter_mut().enumerate() {
            if !border.contains(&(v as u32)) {
                let s = (v as f64 * 1.7).sin();
                p[0] += 0.07 * s;
                p[1] += 0.05 * (v as f64 * 0.9).cos();
                p[2] = 0.1 * s;
            }
        }
        let input = square_patch((points, triangles, border));
        let (_, sides) = conditions(&input).unwrap();
        let flat = map_to_square(&input, &sides).unwrap();
        assert!(folded_triangles(&input, &flat).is_empty());
        for p in &flat {
            assert!((0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]));
        }
    }

    // quad-surface-meshing 6.3, step 6: where a mean value weight cannot
    // be had, only that point's neighbours weigh the same; elsewhere the
    // weights stay, and the map is made.
    #[test]
    fn equal_weights_only_where_mean_value_weights_cannot_be_had() {
        let (mut points, triangles, border) = square(4);
        // Point (1, 1) on point (2, 1): the edge between them has no
        // length, and their two triangles no area.
        points[6] = points[7];
        let input = square_patch((points, triangles, border));
        let weights = mean_value_weights(&input);
        for v in [6, 7] {
            assert!(
                weights[v].iter().all(|&(_, w)| w == 1.0),
                "{v}: {:?}",
                weights[v]
            );
        }
        let far = &weights[18];
        assert!(far.iter().any(|&(_, w)| w != far[0].1), "{far:?}");
        let (_, sides) = conditions(&input).unwrap();
        let flat = map_to_square(&input, &sides).unwrap();
        assert!(folded_triangles(&input, &flat).is_empty());
    }

    /// A quarter of a cylinder of radius 1 and height 1, `k` triangles
    /// around and `k` up, with its points of the border in order.
    fn quarter_cylinder(k: u32) -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<u32>) {
        let (mut points, triangles, border) = square(k);
        for p in &mut points {
            let angle = p[0] * std::f64::consts::FRAC_PI_2;
            *p = [angle.cos(), angle.sin(), p[1]];
        }
        (points, triangles, border)
    }

    // quad-surface-meshing 11 (required): a curved patch with four sides (a part of
    // a cylinder) gives valid quadrilaterals (P3) in a structured grid (P4).
    #[test]
    fn a_curved_patch_with_four_sides() {
        let input = square_patch(quarter_cylinder(8));
        let grid = structured_grid(&input, &surface_of(&input), 0).unwrap();
        assert_eq!(grid.quads.len(), 64);
        assert_eq!(grid.points.len(), 49);
        for quad in &grid.quads {
            let p = quad.map(|v| position(&input, &grid, v));
            assert!(quad_corners_positive(&p));
            let q = quad_quality(&p);
            assert!(q.scaled_jacobian > 0.95, "{q:?}");
            // The points lie on the triangles of the cylinder.
            for corner in p {
                let r = (corner[0] * corner[0] + corner[1] * corner[1]).sqrt();
                assert!(r <= 1.0 + 1e-12 && r > 0.99, "{corner:?}");
            }
        }
        // Every point inside has four quadrilaterals.
        let mut count = vec![0; grid.points.len()];
        for quad in &grid.quads {
            for v in quad {
                if let Vertex::New(k) = v {
                    count[*k as usize] += 1;
                }
            }
        }
        assert!(count.iter().all(|&c| c == 4));
    }

    // quad-surface-meshing 11 (required): a patch whose border is not four
    // ridges is refused, and the message says how many it has (P2).
    #[test]
    fn a_border_of_three_or_five_ridges_is_refused() {
        let points = vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.75, 0.5, 0.0],
            [0.5, 1.0, 0.0],
            [0.25, 0.5, 0.0],
            [0.5, 0.3, 0.0],
        ];
        let triangles = vec![
            [0, 1, 6],
            [1, 2, 6],
            [2, 3, 6],
            [3, 4, 6],
            [4, 5, 6],
            [5, 0, 6],
        ];
        let input = patch(points, triangles, &[0, 1, 2, 3, 4, 5], &[0, 2, 4]);
        let error = structured_grid(&input, &surface_of(&input), 0).unwrap_err();
        assert_eq!(
            error,
            "cannot be a structured grid: its border has 3 ridges (ridges 0, 1 and 2), \
             and a structured grid needs a border of exactly four ridges, one for each side"
        );
        // A square with a corner of the ridge graph in the middle of its
        // left side, as where a ridge of the next patch ends: five ridges,
        // whatever the angles are.
        let (points, triangles, border) = square(4);
        let input = patch(points, triangles, &border, &[0, 4, 8, 12, 14]);
        let reason = obstacle(&input).unwrap();
        assert!(
            reason.starts_with("its border has 5 ridges (ridges 0, 1, 2, 3 and 4)"),
            "{reason}"
        );
        assert!(reason.contains("does not count as one side"), "{reason}");
        // One ridge all round.
        let (points, triangles, border) = square(2);
        let input = patch(points, triangles, &border, &[0]);
        let reason = obstacle(&input).unwrap();
        assert!(
            reason.starts_with("its border has 1 ridge (ridge 0)"),
            "{reason}"
        );
        // A border that is not a ridge everywhere.
        let mut input = square_patch(square(2));
        input.border_edges.remove(0);
        assert_eq!(
            obstacle(&input).unwrap(),
            "a part of its border is not a ridge"
        );
    }

    // quad-surface-meshing 11 (required): opposite ridges with different
    // numbers of segments are refused, and the message gives the numbers
    // (P2).
    #[test]
    fn unequal_opposite_sides_are_refused() {
        // Take away one grid point of the bottom side: 3 segments there,
        // 4 at the top.
        let mut input = square_patch(square(4));
        input.shared[1] = None;
        let error = structured_grid(&input, &surface_of(&input), 0).unwrap_err();
        assert!(
            error.contains("ridge 0 has 3 segments and the opposite ridge 2 has 4"),
            "{error}"
        );
        assert!(error.contains("for example 3 or 4"), "{error}");
    }

    #[test]
    fn a_ring_and_a_ridge_inside_are_refused() {
        // The square with the middle cell taken away has two borders.
        let (points, mut triangles, border) = square(3);
        triangles.drain(8..10);
        let input = patch(points, triangles, &border, &[0, 3, 6, 9]);
        let error = structured_grid(&input, &surface_of(&input), 0).unwrap_err();
        assert!(
            error.contains("its border is 2 loops with 4 ridges in all (ridges 0, 1, 2 and 3)"),
            "{error}"
        );
        // A ridge that ends inside the patch.
        let mut input = square_patch(square(2));
        input.border_edges.push((key(1, 4), Along::Ridge(7)));
        input.border_edges.sort_unstable();
        assert_eq!(
            obstacle(&input).unwrap(),
            "ridge 7 runs inside the patch, not along its border"
        );
    }

    // quad-surface-meshing 6.1, condition 4, and 11 (required): a triangle
    // with all three corners on the same ridge becomes a segment in the
    // square, so the patch is refused, and the message names the ridge.
    #[test]
    fn an_edge_between_two_points_of_one_ridge_is_split() {
        // Four sides; the top one is curved, and the triangle 4-5-6 lies
        // between it and the edge from 4 to 6 (the figure of 2.3).
        let points = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.5, 1.2, 0.0],
            [1.0, 1.3, 0.0],
            [0.5, 1.2, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let triangles = vec![
            [4, 5, 6],
            [1, 2, 3],
            [1, 3, 4],
            [1, 4, 6],
            [1, 6, 7],
            [1, 7, 0],
        ];
        let mut input = patch(points, triangles, &[0, 1, 2, 3, 4, 5, 6, 7], &[0, 2, 3, 7]);
        // Two segments at the bottom and at the top: 4 and 6 are not grid
        // points.
        input.shared[4] = None;
        input.shared[6] = None;
        // It is no reason against a grid (6.1 has three conditions).
        assert_eq!(obstacle(&input), None);
        // As it is, the map would have a flat triangle.
        let (inner, sides) = conditions(&input).unwrap();
        let error = map_to_square(&input, &sides).unwrap_err();
        assert!(error.contains("turning over or becoming flat"), "{error}");
        // 6.3, step 1: the edge from 4 to 6 is split at its middle, and no
        // triangle laid flat is folded or flat.
        let dividing = dividing_edges(&input, &inner, &sides);
        assert_eq!(dividing, [(4, 6)]);
        let split = split_edges(&input, &dividing);
        assert_eq!(split.points.len(), 9);
        assert_eq!(split.points[8], [1.0, 1.2, 0.0]);
        assert_eq!(split.triangles.len(), 8);
        let (inner, sides) = conditions(&split).unwrap();
        assert!(dividing_edges(&split, &inner, &sides).is_empty());
        let flat = map_to_square(&split, &sides).unwrap();
        assert!(folded_triangles(&split, &flat).is_empty());
        let grid = structured_grid(&input, &surface_of(&input), 0).unwrap();
        assert_eq!(grid.quads.len(), 2);
        // With the triangle cut off along a straight top side, it is fine.
        input.points[4][1] = 1.0;
        input.points[5][1] = 1.0;
        input.points[6][1] = 1.0;
        input.triangles = vec![
            [1, 2, 3],
            [1, 3, 4],
            [1, 4, 5],
            [1, 5, 6],
            [1, 6, 7],
            [1, 7, 0],
        ];
        assert_eq!(obstacle(&input), None);
        let grid = structured_grid(&input, &surface_of(&input), 0).unwrap();
        assert_eq!(grid.quads.len(), 2);
    }

    // quad-surface-meshing 5.2, P6 (required): the same input gives the same grid,
    // and smoothing keeps the regular grid of a flat square.
    #[test]
    fn the_grid_is_the_same_every_time_and_smoothing_keeps_a_square() {
        let input = square_patch(quarter_cylinder(6));
        let surface = surface_of(&input);
        let once = structured_grid(&input, &surface, 3).unwrap();
        assert_eq!(once, structured_grid(&input, &surface, 3).unwrap());

        let input = square_patch(square(4));
        let plain = structured_grid(&input, &surface_of(&input), 0).unwrap();
        let smoothed = structured_grid(&input, &surface_of(&input), 5).unwrap();
        for (a, b) in plain.points.iter().zip(&smoothed.points) {
            assert!(norm(sub(*a, *b)) < 1e-12);
        }
    }

    #[test]
    fn the_solver_reproduces_a_known_solution() {
        // A chain x_i = (x_{i-1} + x_{i+1}) / 2 between 0 and 1.
        let n = 50;
        let rows: Vec<Vec<(u32, f64)>> = (0..n)
            .map(|i| {
                let mut row = Vec::new();
                if i > 0 {
                    row.push((i as u32 - 1, -0.5));
                }
                if i + 1 < n {
                    row.push((i as u32 + 1, -0.5));
                }
                row
            })
            .collect();
        let mut b = vec![0.0; n];
        b[n - 1] = 0.5;
        let mut x = vec![0.5; n];
        bicgstab(&rows, &b, &mut x);
        for (i, xi) in x.iter().enumerate() {
            assert!(
                (xi - (i + 1) as f64 / (n + 1) as f64).abs() < 1e-10,
                "{i}: {xi}"
            );
        }
    }
}
