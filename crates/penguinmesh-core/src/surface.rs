//! Surface mesh generation by local remeshing.
//!
//! This module implements the theory guide `docs/theory/surface-meshing.md`,
//! chapters 5 and 6 (referred to below as "guide"). The surface is remeshed
//! patch by patch with four local operations, while the grid points on the
//! ridges stay exactly where they were put.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use serde::Serialize;

use crate::bvh::Bvh;
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::quality::{triangle_min_angle_deg, triangle_shape};
use crate::ridge::RidgeGraph;
use crate::spacing::RidgePoints;
use crate::{Error, TriMesh};

/// Settings of the surface mesh generation (guide 6.2, 6.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceOptions {
    /// Upper limit of the size field, `h_max` (guide 6.3).
    pub max_size: f64,
    /// Upper limit of the gradient of the size field, `g` (guide 3.3, 6.3).
    pub gradation: f64,
    /// Rounds of the four operations that follow once no edge is split or
    /// collapsed any more (guide 6.2, step 2).
    pub iterations: u32,
    /// Threads that work on the patches; 0 uses every processor. The
    /// result is the same whatever the number.
    pub threads: usize,
}

impl SurfaceOptions {
    pub const DEFAULT_GRADATION: f64 = 0.25;
    pub const DEFAULT_ITERATIONS: u32 = 3;

    pub fn new(max_size: f64) -> Self {
        SurfaceOptions {
            max_size,
            gradation: Self::DEFAULT_GRADATION,
            iterations: Self::DEFAULT_ITERATIONS,
            threads: 0,
        }
    }
}

/// A generated surface mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceMesh {
    pub mesh: TriMesh,
    /// Patch of every triangle, numbered as in the ridge graph.
    pub triangle_patch: Vec<u32>,
    /// For every ridge, the mesh points that are its grid points, in order.
    pub ridge_points: Vec<Vec<u32>>,
}

/// Split edges longer than this multiple of the target length (guide 4.4).
const SPLIT_ABOVE: f64 = 4.0 / 3.0;
/// Collapse edges shorter than this multiple of the target length (guide 4.4).
const COLLAPSE_BELOW: f64 = 4.0 / 5.0;
/// An edge flip must keep the new triangles within this angle of the old
/// ones: cosine of 60 degrees (guide 6.2, "the two triangles turn a lot").
const FLIP_MIN_COS: f64 = 0.5;
/// A round counts as quiet when it splits or collapses at most one edge
/// in this many (guide 6.2, "how the rounds end").
const SETTLED_SHARE: usize = 100;
/// Most rounds of the four operations on one patch (guide 6.2, step 2).
const MAX_ROUNDS: usize = 100;
/// How often the caller is told about progress and asked whether to go on.
const WATCH_EVERY: Duration = Duration::from_millis(5);
/// Rounds of the final flips by the Delaunay criterion (guide 6.2, step 3).
const FINISH_ROUNDS: usize = 10;
/// Attempts to make a ridge point removable by splitting edges around it.
const RIDGE_ATTEMPTS: usize = 16;

type EdgeKey = (u32, u32);

fn key(a: u32, b: u32) -> EdgeKey {
    (a.min(b), a.max(b))
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn midpoint(a: Vec3, b: Vec3) -> Vec3 {
    scale(add(a, b), 0.5)
}

fn distance(a: Vec3, b: Vec3) -> f64 {
    norm(sub(a, b))
}

/// Normal of a triangle with the length of twice its area.
fn area_normal([a, b, c]: [Vec3; 3]) -> Vec3 {
    cross(sub(b, a), sub(c, a))
}

/// Whether a triangle that had normal `before` still faces the same way
/// with normal `after`, and has area (guide 6.2: "turns over").
fn same_side(before: Vec3, after: Vec3) -> bool {
    norm(after) > 0.0 && (norm(before) == 0.0 || dot(before, after) > 0.0)
}

/// The mesh being changed: triangles with the list of triangles at every
/// point, so that the neighbourhood of an edge or a point is found quickly.
struct Work {
    points: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    alive: Vec<bool>,
    patch: Vec<u32>,
    /// Triangles at each point, ascending.
    around: Vec<Vec<u32>>,
    /// Points that must not move or disappear (guide 6.2, step 1).
    fixed: Vec<bool>,
    /// Points on the border of the surface, where it ends.
    open: Vec<bool>,
    /// Edges that must not be split, collapsed or flipped.
    constrained: BTreeSet<EdgeKey>,
}

impl Work {
    fn new(mesh: &TriMesh, triangle_patch: &[u32]) -> Self {
        let mut work = Work {
            points: mesh.points.clone(),
            triangles: Vec::new(),
            alive: Vec::new(),
            patch: Vec::new(),
            around: vec![Vec::new(); mesh.points.len()],
            fixed: vec![false; mesh.points.len()],
            open: vec![false; mesh.points.len()],
            constrained: BTreeSet::new(),
        };
        for (triangle, &patch) in mesh.triangles.iter().zip(triangle_patch) {
            work.add_triangle(*triangle, patch);
        }
        work
    }

    fn corners(&self, t: u32) -> [Vec3; 3] {
        self.triangles[t as usize].map(|v| self.points[v as usize])
    }

    fn with_point(&self, t: u32, v: u32, position: Vec3) -> [Vec3; 3] {
        self.triangles[t as usize].map(|w| {
            if w == v {
                position
            } else {
                self.points[w as usize]
            }
        })
    }

    fn add_triangle(&mut self, triangle: [u32; 3], patch: u32) -> u32 {
        let t = self.triangles.len() as u32;
        self.triangles.push(triangle);
        self.alive.push(true);
        self.patch.push(patch);
        for v in triangle {
            self.around[v as usize].push(t); // `t` is the largest so far
        }
        t
    }

    fn remove_triangle(&mut self, t: u32) {
        self.alive[t as usize] = false;
        for v in self.triangles[t as usize] {
            self.around[v as usize].retain(|&other| other != t);
        }
    }

    fn replace_point(&mut self, t: u32, from: u32, to: u32) {
        for v in &mut self.triangles[t as usize] {
            if *v == from {
                *v = to;
            }
        }
        self.around[from as usize].retain(|&other| other != t);
        let list = &mut self.around[to as usize];
        let at = list.partition_point(|&other| other < t);
        list.insert(at, t);
    }

    fn add_point(&mut self, position: Vec3) -> u32 {
        self.points.push(position);
        self.around.push(Vec::new());
        self.fixed.push(false);
        self.open.push(false);
        self.points.len() as u32 - 1
    }

    /// Triangles that have the edge between `a` and `b`, ascending.
    fn edge_triangles(&self, a: u32, b: u32) -> Vec<u32> {
        self.around[a as usize]
            .iter()
            .copied()
            .filter(|&t| self.triangles[t as usize].contains(&b))
            .collect()
    }

    /// The point of triangle `t` that is neither `a` nor `b`.
    fn third(&self, t: u32, a: u32, b: u32) -> u32 {
        *self.triangles[t as usize]
            .iter()
            .find(|&&v| v != a && v != b)
            .expect("a triangle has three different points")
    }

    /// Points joined to `v` by an edge, ascending.
    fn neighbors(&self, v: u32) -> Vec<u32> {
        let mut points: Vec<u32> = self.around[v as usize]
            .iter()
            .flat_map(|&t| self.triangles[t as usize])
            .filter(|&w| w != v)
            .collect();
        points.sort_unstable();
        points.dedup();
        points
    }

    /// Number of edges at `v`. Around a closed point there are as many
    /// edges as triangles; at the border of the surface there is one more.
    fn valence(&self, v: u32) -> usize {
        self.around[v as usize].len() + usize::from(self.open[v as usize])
    }

    fn length(&self, a: u32, b: u32) -> f64 {
        distance(self.points[a as usize], self.points[b as usize])
    }

    /// Split the edge between `a` and `b` at `position` (guide 4.4,
    /// operation 1). Returns the new point.
    fn split(&mut self, a: u32, b: u32, position: Vec3) -> u32 {
        let m = self.add_point(position);
        for t in self.edge_triangles(a, b) {
            let mut other = self.triangles[t as usize];
            for v in &mut other {
                if *v == a {
                    *v = m;
                }
            }
            self.replace_point(t, b, m); // (a, m, c)
            self.add_triangle(other, self.patch[t as usize]); // (m, b, c)
        }
        if self.constrained.remove(&key(a, b)) {
            self.constrained.insert(key(a, m));
            self.constrained.insert(key(m, b));
        }
        m
    }

    /// Whether collapsing the edge by moving `gone` onto `kept` keeps the
    /// mesh valid (guide 6.2, the conditions of the collapse):
    /// the points next to both ends are exactly the points opposite the
    /// edge, and no triangle turns over.
    fn can_collapse(&self, gone: u32, kept: u32) -> bool {
        let shared = self.edge_triangles(gone, kept);
        if shared.is_empty() {
            return false;
        }
        let mut opposite: Vec<u32> = shared.iter().map(|&t| self.third(t, gone, kept)).collect();
        opposite.sort_unstable();
        let (near_gone, near_kept) = (self.neighbors(gone), self.neighbors(kept));
        let common: Vec<u32> = near_gone
            .iter()
            .copied()
            .filter(|v| near_kept.binary_search(v).is_ok())
            .collect();
        if common != opposite {
            return false;
        }
        let target = self.points[kept as usize];
        self.around[gone as usize]
            .iter()
            .filter(|t| !shared.contains(t))
            .all(|&t| {
                same_side(
                    area_normal(self.corners(t)),
                    area_normal(self.with_point(t, gone, target)),
                )
            })
    }

    /// Collapse the edge by moving `gone` onto `kept` (guide 4.4,
    /// operation 2). The caller checks `can_collapse` first.
    fn collapse(&mut self, gone: u32, kept: u32) {
        for x in self.neighbors(gone) {
            if self.constrained.remove(&key(gone, x)) && x != kept {
                self.constrained.insert(key(kept, x));
            }
        }
        for t in self.edge_triangles(gone, kept) {
            self.remove_triangle(t);
        }
        for t in self.around[gone as usize].clone() {
            self.replace_point(t, gone, kept);
        }
    }

    /// The two triangles on the edge from `a` to `b` and the points
    /// opposite it, as `(t0, t1, c, d)`: `t0` is `(a, b, c)` and `t1` is
    /// `(b, a, d)` in the order of their points. `None` unless the edge has
    /// exactly two triangles that agree in orientation.
    fn wings(&self, a: u32, b: u32) -> Option<(u32, u32, u32, u32)> {
        let &[first, second] = self.edge_triangles(a, b).as_slice() else {
            return None;
        };
        let runs_ab = |t: u32| {
            let tri = self.triangles[t as usize];
            (0..3).any(|i| tri[i] == a && tri[(i + 1) % 3] == b)
        };
        let (t0, t1) = match (runs_ab(first), runs_ab(second)) {
            (true, false) => (first, second),
            (false, true) => (second, first),
            _ => return None,
        };
        Some((t0, t1, self.third(t0, a, b), self.third(t1, a, b)))
    }

    /// Replace the edge between `a` and `b` by the edge between the two
    /// points opposite it (guide 4.4, operation 3), if that keeps the
    /// surface: the new edge does not exist yet and the new triangles face
    /// the way the old ones did. Returns whether the edge was flipped.
    fn flip(&mut self, a: u32, b: u32) -> bool {
        let Some((t0, t1, c, d)) = self.wings(a, b) else {
            return false;
        };
        if c == d || self.patch[t0 as usize] != self.patch[t1 as usize] {
            return false;
        }
        if !self.edge_triangles(c, d).is_empty() {
            return false;
        }
        let p = |v: u32| self.points[v as usize];
        let old = [area_normal(self.corners(t0)), area_normal(self.corners(t1))];
        let new = [
            area_normal([p(a), p(d), p(c)]),
            area_normal([p(d), p(b), p(c)]),
        ];
        let faces = |n: Vec3, m: Vec3| dot(n, m) > FLIP_MIN_COS * norm(n) * norm(m);
        if new.iter().any(|&n| norm(n) == 0.0)
            || !new.iter().all(|&n| old.iter().all(|&m| faces(n, m)))
        {
            return false;
        }
        // (a, b, c) becomes (a, d, c); (b, a, d) becomes (d, b, c).
        self.replace_point(t0, b, d);
        self.replace_point(t1, a, c);
        true
    }

    /// Edges of the triangles of a patch that may be changed, ascending.
    fn free_edges(&self, patch: u32) -> Vec<EdgeKey> {
        let mut edges: Vec<EdgeKey> = (0..self.triangles.len())
            .filter(|&t| self.alive[t] && self.patch[t] == patch)
            .flat_map(|t| {
                let [a, b, c] = self.triangles[t];
                [key(a, b), key(b, c), key(c, a)]
            })
            .filter(|edge| !self.constrained.contains(edge))
            .collect();
        edges.sort_unstable();
        edges.dedup();
        edges
    }
}

/// The size field of a patch (guide 6.3): the target edge length at a
/// point follows from the spacing of the fixed points on the border of the
/// patch and grows away from them at the rate `gradation`.
struct SizeField {
    /// Position and spacing of the points on the border.
    border: Vec<(Vec3, f64)>,
    gradation: f64,
    max_size: f64,
    /// Border points that can lower the size below `max_size`, by the cell
    /// of a grid they lie in. A point with spacing `h` matters only within
    /// the distance `(max_size - h) / gradation`; the cells are as wide as
    /// the largest such distance, so that only the cell of `x` and its
    /// neighbours need to be looked at.
    cells: BTreeMap<[i64; 3], Vec<u32>>,
    cell_size: f64,
}

impl SizeField {
    fn new(border: Vec<(Vec3, f64)>, gradation: f64, max_size: f64) -> Self {
        let smallest = border.iter().map(|b| b.1).fold(f64::INFINITY, f64::min);
        // With no growth, or no border point below the limit, the grid
        // stays empty and `at` falls back to looking at every point.
        let reach = (max_size - smallest) / gradation;
        let mut field = SizeField {
            border,
            gradation,
            max_size,
            cells: BTreeMap::new(),
            cell_size: if reach.is_finite() && reach > 0.0 {
                reach
            } else {
                0.0
            },
        };
        if field.cell_size > 0.0 {
            for (i, &(p, h)) in field.border.iter().enumerate() {
                if h < max_size {
                    let cell = field.cell(p);
                    field.cells.entry(cell).or_default().push(i as u32);
                }
            }
        }
        field
    }

    fn cell(&self, p: Vec3) -> [i64; 3] {
        p.map(|x| (x / self.cell_size).floor() as i64)
    }

    fn at(&self, x: Vec3) -> f64 {
        let from = |&(p, h): &(Vec3, f64)| h + self.gradation * distance(x, p);
        if self.cell_size == 0.0 {
            return self.border.iter().map(from).fold(self.max_size, f64::min);
        }
        let [cx, cy, cz] = self.cell(x);
        let mut size = self.max_size;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(points) = self.cells.get(&[cx + dx, cy + dy, cz + dz]) {
                        for &i in points {
                            size = size.min(from(&self.border[i as usize]));
                        }
                    }
                }
            }
        }
        size
    }
}

/// Edges that bound patches: edges of ridges, borders of the surface and
/// edges where the surface is not a manifold or changes patch.
fn boundary_edges(
    triangles: impl Iterator<Item = ([u32; 3], u32)>,
    ridge_points: &[Vec<u32>],
) -> BTreeSet<EdgeKey> {
    let mut sides: Vec<(EdgeKey, u32)> = triangles
        .flat_map(|([a, b, c], patch)| [(key(a, b), patch), (key(b, c), patch), (key(c, a), patch)])
        .collect();
    sides.sort_unstable();
    let mut edges: BTreeSet<EdgeKey> = sides
        .chunk_by(|x, y| x.0 == y.0)
        .filter(|group| group.len() != 2 || group[0].1 != group[1].1)
        .map(|group| group[0].0)
        .collect();
    for ridge in ridge_points {
        edges.extend(
            ridge
                .windows(2)
                .filter(|w| w[0] != w[1])
                .map(|w| key(w[0], w[1])),
        );
    }
    edges
}

/// The size fields of all patches (guide 6.3, items 1 and 2): every point
/// on a boundary edge gets the mean length of the boundary edges at it,
/// and counts for the patches it touches.
fn size_fields(
    points: &[Vec3],
    triangles: &[([u32; 3], u32)],
    boundary: &BTreeSet<EdgeKey>,
    patches: usize,
    options: &SurfaceOptions,
) -> Vec<SizeField> {
    let mut total = vec![0.0; points.len()];
    let mut count = vec![0u32; points.len()];
    for &(a, b) in boundary {
        let length = distance(points[a as usize], points[b as usize]);
        for v in [a, b] {
            total[v as usize] += length;
            count[v as usize] += 1;
        }
    }
    let mut touching: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &(triangle, patch) in triangles {
        for v in triangle {
            if count[v as usize] > 0 {
                touching.insert((patch, v));
            }
        }
    }
    let mut border: Vec<Vec<(Vec3, f64)>> = vec![Vec::new(); patches];
    for (patch, v) in touching {
        let spacing = total[v as usize] / f64::from(count[v as usize]);
        border[patch as usize].push((points[v as usize], spacing));
    }
    border
        .into_iter()
        .map(|border| SizeField::new(border, options.gradation, options.max_size))
        .collect()
}

/// Ideal number of edges at a fixed point (guide 4.4: 6 inside a face, 4
/// on a straight border). In general a point is surrounded by triangles of
/// several patches; each patch that fills the angle `theta` at the point
/// ideally does so with `theta / 60°` triangles.
fn fixed_valence(work: &Work, v: u32) -> usize {
    let mut angle_of_patch: Vec<(u32, f64)> = Vec::new();
    for &t in &work.around[v as usize] {
        let tri = work.triangles[t as usize];
        let at = tri.iter().position(|&w| w == v).unwrap();
        let p = work.points[v as usize];
        let (e1, e2) = (
            sub(work.points[tri[(at + 1) % 3] as usize], p),
            sub(work.points[tri[(at + 2) % 3] as usize], p),
        );
        let angle = norm(cross(e1, e2)).atan2(dot(e1, e2));
        match angle_of_patch
            .iter_mut()
            .find(|(patch, _)| *patch == work.patch[t as usize])
        {
            Some((_, total)) => *total += angle,
            None => angle_of_patch.push((work.patch[t as usize], angle)),
        }
    }
    let triangles: usize = angle_of_patch
        .iter()
        .map(|&(_, angle)| ((angle.to_degrees() / 60.0).round() as usize).max(1))
        .sum();
    // Around a closed point there are as many edges as triangles; at the
    // border of the surface there is one edge more.
    triangles + usize::from(work.open[v as usize])
}

/// Generate a surface mesh on `mesh` (guide 6.2).
///
/// `graph` is the ridge graph of the surface and `grid` the grid points of
/// its ridges, one entry per ridge. The grid points become points of the
/// result, unchanged and in order.
pub fn generate_surface(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
) -> Result<SurfaceMesh, Error> {
    generate_surface_watched(mesh, graph, grid, options, &mut |_| true)
}

/// How far the generation of a surface mesh has come.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Progress {
    /// Patches that are finished.
    pub patches_done: usize,
    pub patches: usize,
    /// Triangles of the mesh at this moment.
    pub triangles: usize,
}

/// As [`generate_surface`], reporting progress to `watch` many times a
/// second. When `watch` returns false the generation stops with
/// [`Error::Cancelled`].
pub fn generate_surface_watched(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
    watch: &mut dyn FnMut(Progress) -> bool,
) -> Result<SurfaceMesh, Error> {
    let positive = |x: f64| x.is_finite() && x > 0.0;
    if !positive(options.max_size) {
        return Err(Error::InvalidInput(format!(
            "the largest edge length must be positive, not {}",
            options.max_size
        )));
    }
    if !(options.gradation.is_finite() && options.gradation >= 0.0) {
        return Err(Error::InvalidInput(format!(
            "the growth of the edge length must not be negative, not {}",
            options.gradation
        )));
    }
    if grid.len() != graph.ridges.len() || graph.triangle_patch.len() != mesh.triangles.len() {
        return Err(Error::InvalidInput(
            "the ridges and their grid points do not belong to this surface".into(),
        ));
    }

    // Step 0: the original surface, per patch, for projecting points onto it.
    let mut patch_triangles: Vec<Vec<[Vec3; 3]>> = vec![Vec::new(); graph.patches.len()];
    for (t, &patch) in graph.triangle_patch.iter().enumerate() {
        patch_triangles[patch as usize].push(mesh.corners(t));
    }
    let surface: Vec<Bvh> = patch_triangles.into_iter().map(Bvh::new).collect();

    // Step 1: replace the ridges by their grid points.
    let mut work = Work::new(mesh, &graph.triangle_patch);
    let mut ridge_points = Vec::with_capacity(grid.len());
    for (ridge, points) in graph.ridges.iter().zip(grid) {
        ridge_points.push(put_grid_points_on_ridge(
            &mut work,
            ridge.id,
            &ridge.points,
            points,
        )?);
    }
    let alive_triangles = |work: &Work| -> Vec<([u32; 3], u32)> {
        (0..work.triangles.len())
            .filter(|&t| work.alive[t])
            .map(|t| (work.triangles[t], work.patch[t]))
            .collect()
    };
    let triangles = alive_triangles(&work);
    work.constrained = boundary_edges(triangles.iter().copied(), &ridge_points);
    for &(a, b) in &work.constrained.clone() {
        if work.edge_triangles(a, b).is_empty() {
            return Err(Error::InvalidInput(
                "the grid points of a ridge are not joined by edges of the surface".into(),
            ));
        }
        work.fixed[a as usize] = true;
        work.fixed[b as usize] = true;
    }
    let sizes = size_fields(
        &work.points,
        &triangles,
        &work.constrained,
        graph.patches.len(),
        options,
    );
    // Steps 2 and 3 work on every patch by itself: the borders of a patch
    // are fixed, so patches do not affect each other and can be done at the
    // same time. The result does not depend on how many threads do it.
    let jobs: Vec<Mutex<Option<PatchWork>>> = (0..graph.patches.len() as u32)
        .map(|patch| Mutex::new(Some(PatchWork::cut_out(&work, patch))))
        .collect();
    // Largest patches first, so that the threads finish close together.
    let mut order: Vec<usize> = (0..jobs.len()).collect();
    let size_of = |i: usize| {
        jobs[i]
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |j| j.work.triangles.len())
    };
    order.sort_by_key(|&i| (std::cmp::Reverse(size_of(i)), i));

    let threads = match options.threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    }
    .clamp(1, jobs.len().max(1));
    let (next, done, stop) = (
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicBool::new(false),
    );
    let counts: Vec<AtomicUsize> = jobs
        .iter()
        .enumerate()
        .map(|(i, _)| AtomicUsize::new(size_of(i)))
        .collect();
    let progress = || Progress {
        patches_done: done.load(Ordering::Relaxed),
        patches: jobs.len(),
        triangles: counts.iter().map(|c| c.load(Ordering::Relaxed)).sum(),
    };
    if !watch(progress()) {
        return Err(Error::Cancelled);
    }
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&patch) = order.get(i) else { break };
                    let mut job = jobs[patch]
                        .lock()
                        .unwrap()
                        .take()
                        .expect("each patch is taken once");
                    let finished = job.remesh(
                        &sizes[patch],
                        &surface[patch],
                        options,
                        &stop,
                        &counts[patch],
                    );
                    if finished {
                        *jobs[patch].lock().unwrap() = Some(job);
                    }
                    done.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        // Meanwhile, tell the caller how far it is and ask whether to go on.
        while done.load(Ordering::Relaxed) < jobs.len() {
            if !watch(progress()) {
                stop.store(true, Ordering::Relaxed);
            }
            std::thread::sleep(WATCH_EVERY);
        }
    });
    if stop.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    watch(progress());

    // Put the patches together. Points that were there before the patches
    // were cut out come first, in their old order; they include the points
    // shared by neighbouring patches. Then the new points of every patch.
    let patches: Vec<PatchWork> = jobs
        .into_iter()
        .map(|job| job.into_inner().unwrap().expect("every patch finished"))
        .collect();
    let mut used = vec![false; work.points.len()];
    for patch in &patches {
        for (local, &global) in patch.global.iter().enumerate() {
            used[global as usize] |= !patch.work.around[local].is_empty();
        }
    }
    let mut new_index = vec![u32::MAX; work.points.len()];
    let mut out = TriMesh::default();
    for v in 0..work.points.len() {
        if used[v] {
            new_index[v] = out.points.len() as u32;
            out.points.push(work.points[v]);
        }
    }
    let mut triangle_patch = Vec::new();
    for (patch, part) in patches.iter().enumerate() {
        let shared = part.global.len();
        let mut index: Vec<u32> = part.global.iter().map(|&g| new_index[g as usize]).collect();
        for local in shared..part.work.points.len() {
            let alive = !part.work.around[local].is_empty();
            index.push(if alive {
                out.points.len() as u32
            } else {
                u32::MAX
            });
            if alive {
                out.points.push(part.work.points[local]);
            }
        }
        for t in 0..part.work.triangles.len() {
            if part.work.alive[t] {
                out.triangles
                    .push(part.work.triangles[t].map(|v| index[v as usize]));
                triangle_patch.push(patch as u32);
            }
        }
    }
    for ridge in &mut ridge_points {
        for v in ridge {
            *v = new_index[*v as usize];
        }
    }
    Ok(SurfaceMesh {
        mesh: out,
        triangle_patch,
        ridge_points,
    })
}

/// One patch cut out of the whole mesh, to be remeshed by itself.
struct PatchWork {
    patch: u32,
    work: Work,
    /// The points the patch started with, as their numbers in the whole
    /// mesh. Points made later have no such number.
    global: Vec<u32>,
    /// Ideal number of edges at every point, counted within the patch.
    ideal: Vec<usize>,
}

impl PatchWork {
    fn cut_out(whole: &Work, patch: u32) -> Self {
        let triangles: Vec<[u32; 3]> = (0..whole.triangles.len())
            .filter(|&t| whole.alive[t] && whole.patch[t] == patch)
            .map(|t| whole.triangles[t])
            .collect();
        let mut global: Vec<u32> = triangles.iter().flatten().copied().collect();
        global.sort_unstable();
        global.dedup();
        let local = |v: u32| global.binary_search(&v).expect("the point is in the patch") as u32;
        let mut work = Work {
            points: global.iter().map(|&v| whole.points[v as usize]).collect(),
            triangles: Vec::new(),
            alive: Vec::new(),
            patch: Vec::new(),
            around: vec![Vec::new(); global.len()],
            fixed: global.iter().map(|&v| whole.fixed[v as usize]).collect(),
            open: vec![false; global.len()],
            constrained: BTreeSet::new(),
        };
        for triangle in &triangles {
            work.add_triangle(triangle.map(local), patch);
        }
        for &(a, b) in &whole.constrained {
            if let (Ok(a), Ok(b)) = (global.binary_search(&a), global.binary_search(&b))
                && !work.edge_triangles(a as u32, b as u32).is_empty()
            {
                work.constrained.insert(key(a as u32, b as u32));
            }
        }
        let mut ideal = vec![6usize; work.points.len()];
        for v in 0..work.points.len() as u32 {
            if work.fixed[v as usize] {
                // Within the patch, a point on its border has one edge more
                // than triangles.
                work.open[v as usize] = work
                    .neighbors(v)
                    .iter()
                    .any(|&w| work.edge_triangles(v, w).len() == 1);
                ideal[v as usize] = fixed_valence(&work, v);
            }
        }
        PatchWork {
            patch,
            work,
            global,
            ideal,
        }
    }

    /// Guide 6.2, steps 2 and 3, for this patch. Returns false if `stop`
    /// was set before it finished.
    fn remesh(
        &mut self,
        size: &SizeField,
        surface: &Bvh,
        options: &SurfaceOptions,
        stop: &AtomicBool,
        triangles: &AtomicUsize,
    ) -> bool {
        let (work, patch) = (&mut self.work, self.patch);
        let project = |_: u32, p: Vec3| surface.nearest(p).map_or(p, |(q, _)| q);
        let goes_on = |work: &Work| {
            let count = work.alive.iter().filter(|&&alive| alive).count();
            triangles.store(count, Ordering::Relaxed);
            !stop.load(Ordering::Relaxed)
        };
        // Rounds go on until next to no edge is split or collapsed any more,
        // and then for `iterations` further rounds.
        let mut quiet = 0;
        for _ in 0..MAX_ROUNDS {
            if !goes_on(work) {
                return false;
            }
            let mut changed = split_long_edges(work, patch, size, &project);
            if !goes_on(work) {
                return false;
            }
            changed += collapse_short_edges(work, patch, size);
            if !goes_on(work) {
                return false;
            }
            self.ideal.resize(work.points.len(), 6);
            flip_for_valence(work, patch, &self.ideal);
            if !goes_on(work) {
                return false;
            }
            smooth(work, patch, size, &project);
            // A round is quiet when it splits or collapses next to no edge:
            // a few edges keep going back and forth between the two.
            let edges = work.free_edges(patch).len();
            let settled = changed * SETTLED_SHARE <= edges;
            quiet = if settled { quiet + 1 } else { 0 };
            if quiet > options.iterations {
                break;
            }
        }
        // Step 3: finish with flips by the Delaunay criterion.
        for _ in 0..FINISH_ROUNDS {
            if !flip_for_angles(work, patch) {
                break;
            }
        }
        goes_on(work)
    }
}

/// Guide 6.2, step 1: split the edges of a ridge at its grid points, then
/// take away the ridge points that are not grid points by collapsing them
/// along the ridge. Returns the mesh points of the grid points.
fn put_grid_points_on_ridge(
    work: &mut Work,
    ridge: u32,
    chain: &[u32],
    grid: &RidgePoints,
) -> Result<Vec<u32>, Error> {
    let failed = |what: &str| Error::InvalidInput(format!("ridge {ridge}: {what}"));
    let last = grid.points.len() - 1;
    let mut inserted: Vec<Vec<u32>> = vec![Vec::new(); chain.len() - 1];
    let mut grid_points: Vec<u32> = Vec::with_capacity(grid.points.len());
    for (k, (&position, &segment)) in grid.points.iter().zip(&grid.segments).enumerate() {
        let (start, end) = (chain[segment], chain[segment + 1]);
        let v = if k == 0 {
            chain[0]
        } else if k == last {
            chain[chain.len() - 1]
        } else if position == work.points[start as usize] {
            start
        } else if position == work.points[end as usize] {
            end
        } else {
            let from = inserted[segment].last().copied().unwrap_or(start);
            let m = work.split(from, end, position);
            inserted[segment].push(m);
            m
        };
        if k > 0 && k < last && grid_points.last() == Some(&v) {
            return Err(failed("two grid points are at the same place"));
        }
        grid_points.push(v);
    }

    let mut kept = grid_points.clone();
    kept.sort_unstable();
    let mut line = Vec::new();
    for (segment, extra) in inserted.iter().enumerate() {
        line.push(chain[segment]);
        line.extend_from_slice(extra);
    }
    line.push(chain[chain.len() - 1]);

    let mut previous = line[0];
    for &v in &line[1..] {
        if kept.binary_search(&v).is_ok() {
            previous = v;
            continue;
        }
        // A point next to both ends of the edge, other than the points
        // opposite it, stands in the way of the collapse. Splitting the
        // edge that leads to it clears the way.
        let mut done = false;
        for _ in 0..RIDGE_ATTEMPTS {
            if work.can_collapse(v, previous) {
                work.collapse(v, previous);
                done = true;
                break;
            }
            let opposite: Vec<u32> = work
                .edge_triangles(v, previous)
                .iter()
                .map(|&t| work.third(t, v, previous))
                .collect();
            let near_previous = work.neighbors(previous);
            let blocking = work
                .neighbors(v)
                .into_iter()
                .find(|w| near_previous.binary_search(w).is_ok() && !opposite.contains(w));
            let Some(blocking) = blocking else { break };
            let middle = midpoint(work.points[v as usize], work.points[blocking as usize]);
            work.split(v, blocking, middle);
        }
        if !done {
            return Err(failed(
                "the surface next to the ridge cannot follow its grid points; \
                 try more grid points on this ridge",
            ));
        }
    }
    Ok(grid_points)
}

/// Guide 6.2, step 2, split: an edge longer than 4/3 of the target length
/// at its middle is split there, and the new point is put on the surface.
fn split_long_edges(
    work: &mut Work,
    patch: u32,
    size: &SizeField,
    project: &impl Fn(u32, Vec3) -> Vec3,
) -> usize {
    let mut count = 0;
    for (a, b) in work.free_edges(patch) {
        if work.edge_triangles(a, b).is_empty() {
            continue;
        }
        let middle = midpoint(work.points[a as usize], work.points[b as usize]);
        if work.length(a, b) > SPLIT_ABOVE * size.at(middle) {
            work.split(a, b, project(patch, middle));
            count += 1;
        }
    }
    count
}

/// Guide 6.2, step 2, collapse: an edge shorter than 4/5 of the target
/// length at its middle is collapsed onto one of its ends: the fixed one if
/// there is one, otherwise the one with the smaller number. Not done if it
/// would move a fixed point, turn a triangle over, break the connectivity,
/// or leave an edge that is too long by at least the factor by which the
/// collapsed edge was too short.
fn collapse_short_edges(work: &mut Work, patch: u32, size: &SizeField) -> usize {
    let mut count = 0;
    for (a, b) in work.free_edges(patch) {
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
        // The collapsed edge is `shortness` times too short. The edges it
        // leaves must not be too long by that factor or more.
        let shortness = size.at(middle) / work.length(a, b);
        for &(gone, kept) in choices {
            let target = work.points[kept as usize];
            let too_long = work.neighbors(gone).into_iter().any(|x| {
                let other = work.points[x as usize];
                distance(target, other) >= shortness * size.at(midpoint(target, other))
            });
            if !too_long && work.can_collapse(gone, kept) {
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
fn flip_for_valence(work: &mut Work, patch: u32, ideal: &[usize]) {
    for (a, b) in work.free_edges(patch) {
        let Some((_, _, c, d)) = work.wings(a, b) else {
            continue;
        };
        let off = |v: u32, change: isize| {
            (work.valence(v) as isize + change - ideal[v as usize] as isize).abs()
        };
        let before = off(a, 0) + off(b, 0) + off(c, 0) + off(d, 0);
        let after = off(a, -1) + off(b, -1) + off(c, 1) + off(d, 1);
        if after < before {
            work.flip(a, b);
        }
    }
}

/// Guide 6.2, step 3: an edge is flipped if that makes the smallest angle
/// of its two triangles larger. Returns whether any edge was flipped.
fn flip_for_angles(work: &mut Work, patch: u32) -> bool {
    let mut any = false;
    for (a, b) in work.free_edges(patch) {
        let Some((t0, t1, c, d)) = work.wings(a, b) else {
            continue;
        };
        let p = |v: u32| work.points[v as usize];
        let smallest =
            |x: [Vec3; 3], y: [Vec3; 3]| triangle_min_angle_deg(&x).min(triangle_min_angle_deg(&y));
        let before = smallest(work.corners(t0), work.corners(t1));
        let after = smallest([p(a), p(d), p(c)], [p(d), p(b), p(c)]);
        if after > before && work.flip(a, b) {
            any = true;
        }
    }
    any
}

/// Guide 6.2, step 2, smoothing (guide 4.4): a point that is not fixed
/// moves, within its tangent plane, to the centre of the triangles around
/// it, weighted by their area and the target length at their centres; then
/// it is put back on the surface. Points are moved one after another in the
/// order of their numbers, each seeing the moves made before it. A move
/// that would turn a triangle over is not made.
fn smooth(work: &mut Work, patch: u32, size: &SizeField, project: &impl Fn(u32, Vec3) -> Vec3) {
    let mut points: Vec<u32> = (0..work.triangles.len())
        .filter(|&t| work.alive[t] && work.patch[t] == patch)
        .flat_map(|t| work.triangles[t])
        .filter(|&v| !work.fixed[v as usize])
        .collect();
    points.sort_unstable();
    points.dedup();
    for v in points {
        let here = work.points[v as usize];
        let (mut centre, mut weight, mut normal) = ([0.0; 3], 0.0, [0.0; 3]);
        for &t in &work.around[v as usize] {
            let corners = work.corners(t);
            let n = area_normal(corners);
            let middle = scale(add(add(corners[0], corners[1]), corners[2]), 1.0 / 3.0);
            let w = norm(n) * size.at(middle);
            centre = add(centre, scale(middle, w));
            weight += w;
            normal = add(normal, n);
        }
        let length = norm(normal);
        if weight == 0.0 || length == 0.0 {
            continue;
        }
        let normal = scale(normal, 1.0 / length);
        let step = sub(scale(centre, 1.0 / weight), here);
        let in_plane = sub(step, scale(normal, dot(normal, step)));
        let target = project(patch, add(here, in_plane));
        let keeps = work.around[v as usize].iter().all(|&t| {
            same_side(
                area_normal(work.corners(t)),
                area_normal(work.with_point(t, v, target)),
            )
        });
        if keeps {
            work.points[v as usize] = target;
        }
    }
}

/// Measurements of a generated surface mesh against the properties it must
/// have (guide 5.2).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SurfaceCheck {
    pub points: usize,
    pub triangles: usize,
    /// R1: every grid point of every ridge is a mesh point at the same
    /// position, and consecutive grid points are joined by an edge.
    pub ridge_points_kept: bool,
    /// R2: largest distance to the original surface found among the
    /// points, edge middles and triangle centres of the mesh. This samples
    /// the mesh, so the true largest distance can be somewhat larger.
    pub deviation: f64,
    /// R3: smallest of the smallest angles of the triangles, in degrees.
    pub min_angle_deg: f64,
    pub mean_min_angle_deg: f64,
    /// R3: smallest shape measure of the triangles.
    pub min_shape: f64,
    /// R3: share of the points off the boundaries that have six edges.
    pub regular_points: f64,
    /// R4: smallest and largest edge length divided by the size field.
    pub min_size_ratio: f64,
    pub max_size_ratio: f64,
    /// R5: no edge has more than two triangles.
    pub manifold: bool,
    /// R5: neighbouring triangles agree in orientation.
    pub oriented: bool,
    /// R5: pairs of triangles without a common point that cut each other.
    pub self_intersections: usize,
}

impl SurfaceCheck {
    /// Whether the properties that are required hold (guide 5.2).
    pub fn required_hold(&self) -> bool {
        self.ridge_points_kept && self.manifold && self.oriented && self.self_intersections == 0
    }
}

/// Measure a mesh made by [`generate_surface`] from the same inputs.
pub fn check_surface(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
    result: &SurfaceMesh,
) -> SurfaceCheck {
    let out = &result.mesh;
    let triangles: Vec<([u32; 3], u32)> = out
        .triangles
        .iter()
        .copied()
        .zip(result.triangle_patch.iter().copied())
        .collect();

    // Edges with the triangles that use them, in the direction they do.
    let mut directed: Vec<(EdgeKey, bool)> = out
        .triangles
        .iter()
        .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
        .map(|(a, b)| (key(a, b), a < b))
        .collect();
    directed.sort_unstable();
    let groups: Vec<&[(EdgeKey, bool)]> = directed.chunk_by(|x, y| x.0 == y.0).collect();
    let manifold = groups.iter().all(|g| g.len() <= 2);
    let oriented = groups.iter().all(|g| g.len() != 2 || g[0].1 != g[1].1);
    let has_edge = |a: u32, b: u32| directed.binary_search_by(|e| e.0.cmp(&key(a, b))).is_ok();

    let ridge_points_kept = result.ridge_points.len() == grid.len()
        && result.ridge_points.iter().zip(grid).all(|(points, grid)| {
            points.len() == grid.points.len()
                && points
                    .iter()
                    .zip(&grid.points)
                    .all(|(&v, p)| out.points.get(v as usize) == Some(p))
                && points
                    .windows(2)
                    .all(|w| w[0] == w[1] || has_edge(w[0], w[1]))
        });

    let boundary = boundary_edges(triangles.iter().copied(), &result.ridge_points);
    let sizes = size_fields(
        &out.points,
        &triangles,
        &boundary,
        graph.patches.len(),
        options,
    );
    let mut on_boundary = vec![false; out.points.len()];
    for &(a, b) in &boundary {
        on_boundary[a as usize] = true;
        on_boundary[b as usize] = true;
    }

    let whole = Bvh::new((0..mesh.triangles.len()).map(|t| mesh.corners(t)).collect());
    let away = |p: Vec3| whole.nearest(p).map_or(0.0, |(_, d)| d);
    let mut deviation: f64 = out.points.iter().map(|&p| away(p)).fold(0.0, f64::max);
    let (mut min_ratio, mut max_ratio) = (f64::INFINITY, 0.0f64);
    let mut edges_at = vec![0usize; out.points.len()];
    let mut patch_of_edge: Vec<(EdgeKey, u32)> = triangles
        .iter()
        .flat_map(|&([a, b, c], patch)| {
            [(key(a, b), patch), (key(b, c), patch), (key(c, a), patch)]
        })
        .collect();
    patch_of_edge.sort_unstable();
    patch_of_edge.dedup_by_key(|e| e.0);
    for &((a, b), patch) in &patch_of_edge {
        edges_at[a as usize] += 1;
        edges_at[b as usize] += 1;
        let (pa, pb) = (out.points[a as usize], out.points[b as usize]);
        let middle = midpoint(pa, pb);
        deviation = deviation.max(away(middle));
        if !boundary.contains(&(a, b)) {
            let ratio = distance(pa, pb) / sizes[patch as usize].at(middle);
            min_ratio = min_ratio.min(ratio);
            max_ratio = max_ratio.max(ratio);
        }
    }
    let (mut min_angle, mut angle_sum, mut min_shape) = (f64::INFINITY, 0.0, f64::INFINITY);
    for t in 0..out.triangles.len() {
        let corners = out.corners(t);
        let angle = triangle_min_angle_deg(&corners);
        min_angle = min_angle.min(angle);
        angle_sum += angle;
        min_shape = min_shape.min(triangle_shape(&corners));
        let centre = scale(add(add(corners[0], corners[1]), corners[2]), 1.0 / 3.0);
        deviation = deviation.max(away(centre));
    }
    let inner: Vec<usize> = (0..out.points.len()).filter(|&v| !on_boundary[v]).collect();
    let regular = inner.iter().filter(|&&v| edges_at[v] == 6).count();

    SurfaceCheck {
        points: out.points.len(),
        triangles: out.triangles.len(),
        ridge_points_kept,
        deviation,
        min_angle_deg: min_angle,
        mean_min_angle_deg: angle_sum / out.triangles.len().max(1) as f64,
        min_shape,
        regular_points: if inner.is_empty() {
            1.0
        } else {
            regular as f64 / inner.len() as f64
        },
        min_size_ratio: if max_ratio == 0.0 { 1.0 } else { min_ratio },
        max_size_ratio: if max_ratio == 0.0 { 1.0 } else { max_ratio },
        manifold,
        oriented,
        self_intersections: self_intersections(out),
    }
}

/// Number of pairs of triangles that have no point in common and cut each
/// other. Pairs are found by sweeping along x over the triangles' boxes.
pub fn self_intersections(mesh: &TriMesh) -> usize {
    let boxes: Vec<(Vec3, Vec3)> = (0..mesh.triangles.len())
        .map(|t| {
            let c = mesh.corners(t);
            (
                [0, 1, 2].map(|k| c[0][k].min(c[1][k]).min(c[2][k])),
                [0, 1, 2].map(|k| c[0][k].max(c[1][k]).max(c[2][k])),
            )
        })
        .collect();
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| boxes[a].0[0].total_cmp(&boxes[b].0[0]).then(a.cmp(&b)));
    let mut count = 0;
    for (i, &s) in order.iter().enumerate() {
        for &t in &order[i + 1..] {
            if boxes[t].0[0] > boxes[s].1[0] {
                break;
            }
            let apart =
                (1..3).any(|k| boxes[t].0[k] > boxes[s].1[k] || boxes[s].0[k] > boxes[t].1[k]);
            let touching = mesh.triangles[s]
                .iter()
                .any(|v| mesh.triangles[t].contains(v));
            if !apart && !touching && triangles_cut(&mesh.corners(s), &mesh.corners(t)) {
                count += 1;
            }
        }
    }
    count
}

/// Whether an edge of one triangle passes through the other.
fn triangles_cut(x: &[Vec3; 3], y: &[Vec3; 3]) -> bool {
    let through = |tri: &[Vec3; 3], other: &[Vec3; 3]| {
        (0..3).any(|i| segment_cuts(tri[i], tri[(i + 1) % 3], other))
    };
    through(x, y) || through(y, x)
}

/// Whether the segment from `p` to `q` meets the triangle
/// (Möller–Trumbore). A segment in the plane of the triangle does not count.
fn segment_cuts(p: Vec3, q: Vec3, [a, b, c]: &[Vec3; 3]) -> bool {
    let direction = sub(q, p);
    let (edge1, edge2) = (sub(*b, *a), sub(*c, *a));
    let h = cross(direction, edge2);
    let determinant = dot(edge1, h);
    if determinant == 0.0 {
        return false;
    }
    let s = sub(p, *a);
    let u = dot(s, h) / determinant;
    let r = cross(s, edge1);
    let v = dot(direction, r) / determinant;
    let t = dot(edge2, r) / determinant;
    u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ridge::{RidgeOptions, RidgeSet};
    use crate::spacing::distribute_points;
    use crate::testutil::cube;

    struct Case {
        mesh: TriMesh,
        graph: RidgeGraph,
        grid: Vec<RidgePoints>,
        options: SurfaceOptions,
    }

    fn case(mesh: TriMesh, size: f64) -> Case {
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let grid = distribute_points(&mesh, &ridges, size).unwrap();
        Case {
            graph: ridges.graph(&mesh),
            mesh,
            grid,
            options: SurfaceOptions::new(size),
        }
    }

    impl Case {
        fn run(&self) -> (SurfaceMesh, SurfaceCheck) {
            let result =
                generate_surface(&self.mesh, &self.graph, &self.grid, &self.options).unwrap();
            let check = check_surface(&self.mesh, &self.graph, &self.grid, &self.options, &result);
            (result, check)
        }
    }

    /// Flat square of side 1 made of two triangles.
    fn square() -> TriMesh {
        TriMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        }
    }

    // Guide 5.2, R1 (required): the grid points of the ridges are kept.
    #[test]
    fn grid_points_on_ridges_are_kept() {
        for case in [case(square(), 0.1), case(cube(), 0.2)] {
            let (result, check) = case.run();
            assert!(check.ridge_points_kept);
            for (points, grid) in result.ridge_points.iter().zip(&case.grid) {
                let placed: Vec<Vec3> = points
                    .iter()
                    .map(|&v| result.mesh.points[v as usize])
                    .collect();
                assert_eq!(placed, grid.points);
            }
        }
    }

    // Guide 5.2, R5 (required): manifold, oriented, without self-intersections.
    #[test]
    fn result_is_a_valid_surface() {
        for case in [case(square(), 0.1), case(cube(), 0.2)] {
            let (_, check) = case.run();
            assert!(check.manifold && check.oriented, "{check:?}");
            assert_eq!(check.self_intersections, 0);
            assert!(check.required_hold());
        }
    }

    // Guide 5.2, R6 (required): the same input gives the same result.
    #[test]
    fn result_is_the_same_every_time() {
        let case = case(cube(), 0.2);
        assert_eq!(case.run().0, case.run().0);
    }

    // Guide 5.2, R2 to R4 (goals), on the simplest shape.
    #[test]
    fn square_is_filled_with_good_triangles() {
        let (result, check) = case(square(), 0.1).run();
        // About 2 / sqrt(3) / h^2 equilateral triangles of side h fill a unit square.
        assert!((180..=300).contains(&check.triangles), "{check:?}");
        assert!(check.deviation < 1e-12, "{check:?}");
        assert!(check.min_angle_deg >= 20.0, "{check:?}");
        assert!(check.min_shape >= 0.4, "{check:?}");
        assert!(
            check.min_size_ratio >= 0.5 && check.max_size_ratio <= 2.0,
            "{check:?}"
        );
        assert!(result.mesh.points.iter().all(|p| p[2].abs() < 1e-12));
    }

    #[test]
    fn cube_keeps_its_shape_and_patches() {
        let (result, check) = case(cube(), 0.2).run();
        assert!(check.deviation < 1e-12, "{check:?}");
        assert!(check.min_angle_deg >= 20.0, "{check:?}");
        let mut patches = result.triangle_patch.clone();
        patches.sort_unstable();
        patches.dedup();
        assert_eq!(patches, [0, 1, 2, 3, 4, 5]);
        // The area of the surface is unchanged.
        let area: f64 = (0..result.mesh.triangles.len())
            .map(|t| 0.5 * norm(area_normal(result.mesh.corners(t))))
            .sum();
        assert!((area - 6.0).abs() < 1e-9);
    }

    #[test]
    fn size_grows_away_from_a_fine_border() {
        // Fine points on the border, coarse limit inside.
        let mesh = square();
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let grid = distribute_points(&mesh, &ridges, 0.05).unwrap();
        let graph = ridges.graph(&mesh);
        let options = SurfaceOptions::new(0.3);
        let result = generate_surface(&mesh, &graph, &grid, &options).unwrap();
        let check = check_surface(&mesh, &graph, &grid, &options, &result);
        assert!(check.required_hold(), "{check:?}");
        // Far fewer triangles than a uniform mesh of the border spacing.
        let uniform = generate_surface(&mesh, &graph, &grid, &SurfaceOptions::new(0.05)).unwrap();
        assert!(result.mesh.triangles.len() * 2 < uniform.mesh.triangles.len());
        assert!(check.min_angle_deg >= 20.0, "{check:?}");
    }

    #[test]
    fn crossing_triangles_are_counted() {
        let mesh = TriMesh {
            points: vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.5, 0.5, -1.0],
                [0.5, 0.5, 1.0],
                [3.0, 3.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [3, 4, 5]],
        };
        assert_eq!(self_intersections(&mesh), 1);
        assert_eq!(self_intersections(&cube()), 0);
    }

    #[test]
    fn progress_is_reported_and_generation_can_be_cancelled() {
        let case = case(cube(), 0.2);
        let mut seen = Vec::new();
        let result = generate_surface_watched(
            &case.mesh,
            &case.graph,
            &case.grid,
            &case.options,
            &mut |progress| {
                seen.push(progress);
                true
            },
        )
        .unwrap();
        // Watching does not change the result.
        assert_eq!(result, case.run().0);
        assert_eq!((seen[0].patches_done, seen[0].patches), (0, 6));
        // The 12 triangles of the cube, split where the grid points are.
        assert!(seen[0].triangles >= 12);
        let last = seen.last().unwrap();
        assert_eq!(last.patches_done, 6);
        assert_eq!(last.triangles, result.mesh.triangles.len());

        let stopped = generate_surface_watched(
            &case.mesh,
            &case.graph,
            &case.grid,
            &case.options,
            &mut |_| false,
        );
        assert!(matches!(stopped, Err(Error::Cancelled)));
    }

    // Guide 5.2, R6: the result does not depend on the number of threads.
    #[test]
    fn result_is_the_same_with_one_thread_and_with_many() {
        let case = case(cube(), 0.1);
        let run = |threads: usize| {
            let options = SurfaceOptions {
                threads,
                ..case.options
            };
            generate_surface(&case.mesh, &case.graph, &case.grid, &options).unwrap()
        };
        let one = run(1);
        assert_eq!(one, run(4));
        assert_eq!(one, run(0));
    }

    #[test]
    fn size_field_grid_gives_the_same_values_as_checking_every_point() {
        let border: Vec<(Vec3, f64)> = (0..60)
            .map(|i| {
                let t = f64::from(i);
                (
                    [
                        (t * 0.7).sin() * 3.0,
                        (t * 1.3).cos() * 3.0,
                        (t * 0.4).sin(),
                    ],
                    0.05 + 0.01 * (t % 7.0),
                )
            })
            .collect();
        for (gradation, max_size) in [(0.25, 0.3), (0.25, 5.0), (0.0, 0.3), (0.5, 0.04)] {
            let field = SizeField::new(border.clone(), gradation, max_size);
            for i in 0..300 {
                let t = f64::from(i);
                let x = [
                    (t * 0.31).sin() * 4.0,
                    (t * 0.17).cos() * 4.0,
                    (t * 0.05).sin() * 2.0,
                ];
                let every = border
                    .iter()
                    .map(|&(p, h)| h + gradation * distance(x, p))
                    .fold(max_size, f64::min);
                assert_eq!(field.at(x), every);
            }
        }
    }

    #[test]
    fn bad_settings_are_rejected() {
        let case = case(square(), 0.1);
        for options in [
            SurfaceOptions::new(0.0),
            SurfaceOptions::new(f64::NAN),
            SurfaceOptions {
                gradation: -1.0,
                ..SurfaceOptions::new(0.1)
            },
        ] {
            assert!(generate_surface(&case.mesh, &case.graph, &case.grid, &options).is_err());
        }
    }
}
