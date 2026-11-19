//! Surface mesh generation by local remeshing.
//!
//! This module implements the theory guide `docs/theory/surface-meshing.md`,
//! chapters 5 and 6 (referred to below as "guide"). The surface is remeshed
//! patch by patch with four local operations, while the grid points on the
//! ridges stay exactly where they were put.

mod check;
mod operations;
pub(crate) mod size_field;
mod working_mesh;

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

pub use check::{SurfaceCheck, check_surface, self_intersections};

use operations::{
    collapse_short_edges, fixed_valence, flip_for_angles, flip_for_valence, smooth,
    split_long_edges,
};
use size_field::{SizeField, boundary_edges, size_fields};
use working_mesh::{Work, key, midpoint};

use crate::bvh::Bvh;
use crate::math::Vec3;
use crate::ridge::RidgeGraph;
use crate::spacing::RidgePoints;
use crate::{Error, TriMesh};

/// Settings of the surface mesh generation (guide 6.2, 6.3).
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceOptions {
    /// Upper limit of the size field, `h_max` (guide 6.3).
    pub max_size: f64,
    /// Upper limit of the size field for each patch, in the order of the
    /// patches; empty for `max_size` everywhere (guide 6.3).
    pub patch_max_size: Vec<f64>,
    /// For each patch, in the order of the patches, whether its triangles
    /// are kept as they are; empty for none. The ridges around such a
    /// patch must have their own points as grid points
    /// ([`crate::spacing::distribute_points_keeping`]).
    pub patch_kept: Vec<bool>,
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
            patch_max_size: Vec::new(),
            patch_kept: Vec::new(),
            gradation: Self::DEFAULT_GRADATION,
            iterations: Self::DEFAULT_ITERATIONS,
            threads: 0,
        }
    }

    /// Whether the triangles of a patch are kept as they are.
    pub fn is_kept(&self, patch: usize) -> bool {
        self.patch_kept.get(patch).copied().unwrap_or(false)
    }

    /// Upper limit of the size field in a patch.
    pub fn max_size_of(&self, patch: usize) -> f64 {
        self.patch_max_size
            .get(patch)
            .copied()
            .unwrap_or(self.max_size)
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
    if let Some(&size) = std::iter::once(&options.max_size)
        .chain(&options.patch_max_size)
        .find(|&&size| !positive(size))
    {
        return Err(Error::InvalidInput(format!(
            "the largest edge length must be positive, not {size}"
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
    let triangles: Vec<([u32; 3], u32)> = (0..work.triangles.len())
        .filter(|&t| work.alive[t])
        .map(|t| (work.triangles[t], work.patch[t]))
        .collect();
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
                    // A patch that is kept as it is needs no work.
                    let finished = options.is_kept(patch)
                        || job.remesh(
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
    // A point that is not fixed is in one patch only and may have moved
    // there; fixed points are the same in every patch.
    let mut used = vec![false; work.points.len()];
    for patch in &patches {
        for (local, &global) in patch.global.iter().enumerate() {
            if !patch.work.around[local].is_empty() {
                used[global as usize] = true;
                work.points[global as usize] = patch.work.points[local];
            }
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
        let work = &mut self.work;
        let project = |p: Vec3| surface.nearest(p).map_or(p, |(q, _)| q);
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
            let mut changed = split_long_edges(work, size, &project);
            if !goes_on(work) {
                return false;
            }
            changed += collapse_short_edges(work, size);
            if !goes_on(work) {
                return false;
            }
            self.ideal.resize(work.points.len(), 6);
            flip_for_valence(work, &self.ideal);
            if !goes_on(work) {
                return false;
            }
            smooth(work, size, &project);
            // A round is quiet when it splits or collapses next to no edge:
            // a few edges keep going back and forth between the two.
            let edges = work.free_edges().len();
            let settled = changed * SETTLED_SHARE <= edges;
            quiet = if settled { quiet + 1 } else { 0 };
            if quiet > options.iterations {
                break;
            }
        }
        // Step 3: finish with flips by the Delaunay criterion.
        for _ in 0..FINISH_ROUNDS {
            if !flip_for_angles(work) {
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

    // A point next to both ends of the edge, other than the points opposite
    // it, stands in the way of collapsing the edge.
    let blocking = |work: &Work, v: u32, w: u32| {
        let opposite: Vec<u32> = work
            .edge_triangles(v, w)
            .iter()
            .map(|&t| work.third(t, v, w))
            .collect();
        let near_w = work.neighbors(w);
        work.neighbors(v)
            .into_iter()
            .find(|x| near_w.binary_search(x).is_ok() && !opposite.contains(x))
    };
    let mut previous = line[0];
    for (i, &v) in line.iter().enumerate().skip(1) {
        if kept.binary_search(&v).is_ok() {
            previous = v;
            continue;
        }
        // The last point of the line is a grid point, so there is a next one.
        // Collapse onto the point before, or else onto the one after: the
        // triangles around `v` can go flat on the way to one of them.
        // Splitting the edge to a blocking point clears the way.
        let next = line[i + 1];
        let mut done = false;
        for _ in 0..RIDGE_ATTEMPTS {
            if let Some(target) = [previous, next]
                .into_iter()
                .find(|&w| work.can_collapse(v, w))
            {
                work.collapse(v, target);
                done = true;
                break;
            }
            let Some(blocking) = blocking(work, v, previous).or_else(|| blocking(work, v, next))
            else {
                break;
            };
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

#[cfg(test)]
mod tests {
    use super::working_mesh::area_normal;
    use super::*;
    use crate::math::norm;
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
                ..case.options.clone()
            };
            generate_surface(&case.mesh, &case.graph, &case.grid, &options).unwrap()
        };
        let one = run(1);
        assert_eq!(one, run(4));
        assert_eq!(one, run(0));
    }

    #[test]
    fn a_patch_that_is_kept_comes_out_as_it_went_in() {
        use crate::spacing::distribute_points_keeping;
        let mesh = cube();
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let graph = ridges.graph(&mesh);
        let sizes = vec![0.25; ridges.len()];
        // Every ridge keeps its own points, and no patch is made anew.
        let grid =
            distribute_points_keeping(&mesh, &ridges, &sizes, &vec![true; ridges.len()]).unwrap();
        let options = SurfaceOptions {
            patch_kept: vec![true; graph.patches.len()],
            ..SurfaceOptions::new(0.25)
        };
        let result = generate_surface(&mesh, &graph, &grid, &options).unwrap();
        assert_eq!(result.mesh.points, mesh.points);
        let mut made: Vec<[u32; 3]> = result.mesh.triangles.clone();
        let mut given = mesh.triangles.clone();
        for t in made.iter_mut().chain(&mut given) {
            // The same triangle may start at another corner.
            let first = (0..3).min_by_key(|&k| t[k]).unwrap();
            t.rotate_left(first);
        }
        made.sort_unstable();
        given.sort_unstable();
        assert_eq!(made, given);
        assert!(check_surface(&mesh, &graph, &grid, &options, &result).required_hold());
        // Without the setting the cube is meshed at the size asked for.
        let anew = generate_surface(
            &mesh,
            &graph,
            &distribute_points(&mesh, &ridges, 0.25).unwrap(),
            &SurfaceOptions::new(0.25),
        )
        .unwrap();
        assert!(anew.mesh.triangles.len() > 10 * mesh.triangles.len());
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
