//! Surface mesh generation by local remeshing.
//!
//! This module implements the theory guide `docs/theory/surface-meshing.md`,
//! chapters 5 and 6 (referred to below as "guide"). The surface is remeshed
//! patch by patch with four local operations, while the grid points on the
//! ridges stay exactly where they were put. A patch can instead be filled
//! with a structured grid of quadrilaterals, as the theory guide
//! `docs/theory/quad-surface-meshing.md`, chapter 6, says (cited by its name
//! and the section), or with triangles merged into quadrilaterals where
//! they make good ones (chapter 7).

mod check;
mod curved;
mod direction;
mod dominant;
mod layer_setting;
mod layers;
mod operations;
mod ridge_curve;
pub(crate) mod size_field;
mod structured;
mod working_mesh;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

pub(crate) use check::triangles_cut;
pub use check::{
    DominantCheck, FLAT_ANGLE_DEG, FaceKinds, LayerCheck, MOST_PLACES, QuadCheck, SurfaceCheck,
    SurfacePlaces, check_surface, intersecting_triangles, self_intersections,
};
use curved::CurvedSurface;
use direction::{Ground, Original, facets};
pub use layer_setting::{LayerSetting, RidgeLayers, RidgeSide};
use layers::LayerCorner;
pub use layers::{
    Climb, LayerEnd, LayerPreview, PatchCorner, SideLayers, layer_grid, layer_preview,
    meeting_layers, meeting_layers_of, patch_corners, ridge_sides,
};
use ridge_curve::RidgeCurves;

use operations::{
    collapse_short_edges, fixed_valence, flip_for_angles, flip_for_valence, smooth,
    split_long_edges,
};
use serde::{Deserialize, Serialize};
use size_field::{SizeField, boundary_edges, size_fields};
use structured::{Along, Grid, Vertex, structured_grid};
use working_mesh::{EdgeKey, Work, distance, key, midpoint};

use crate::bvh::Bvh;
use crate::math::{Vec3, norm, sub};
use crate::quality::triangle_shape;
use crate::ridge::RidgeGraph;
use crate::spacing::RidgePoints;
use crate::{Error, TriMesh};

/// How the faces of a patch are made (quad-surface-meshing 5.1, input 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatchMethod {
    /// Triangles that follow the size field (guide 6.2).
    #[default]
    Triangles,
    /// A structured grid of quadrilaterals on a patch whose border is
    /// four ridges (quad-surface-meshing 6).
    StructuredQuads,
    /// Mostly quadrilaterals, made by merging triangles two by two where
    /// they make good ones; triangles stay elsewhere
    /// (quad-surface-meshing 7).
    QuadDominant,
    /// The faces of the surface as they are; the ridges around keep their
    /// own points as grid points.
    Keep,
}

impl PatchMethod {
    pub const ALL: [PatchMethod; 4] = [
        PatchMethod::Triangles,
        PatchMethod::StructuredQuads,
        PatchMethod::QuadDominant,
        PatchMethod::Keep,
    ];

    /// The word for the method on the command line and in logs.
    pub fn word(self) -> &'static str {
        match self {
            PatchMethod::Triangles => "triangles",
            PatchMethod::StructuredQuads => "structured-quads",
            PatchMethod::QuadDominant => "quad-dominant",
            PatchMethod::Keep => "keep",
        }
    }
}

impl std::fmt::Display for PatchMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.pad(self.word())
    }
}

impl std::str::FromStr for PatchMethod {
    type Err = Error;

    fn from_str(word: &str) -> Result<Self, Error> {
        PatchMethod::ALL
            .into_iter()
            .find(|method| method.word() == word)
            .ok_or_else(|| {
                let words: Vec<&str> = PatchMethod::ALL.iter().map(|m| m.word()).collect();
                Error::InvalidInput(format!(
                    "'{word}' is not a way to mesh a patch (one of: {})",
                    words.join(", ")
                ))
            })
    }
}

/// For every ridge of `graph`, whether it keeps its own points as grid
/// points: whether a patch beside it is kept as it is. `methods` is how
/// the faces of every patch are made.
pub fn kept_ridges(graph: &RidgeGraph, methods: &[PatchMethod]) -> Vec<bool> {
    graph
        .ridges
        .iter()
        .map(|ridge| {
            ridge
                .patches
                .iter()
                .any(|&p| methods.get(p as usize) == Some(&PatchMethod::Keep))
        })
        .collect()
}

/// Settings of the surface mesh generation (guide 6.2, 6.3).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SurfaceOptions {
    /// Upper limit of the size field, `h_max` (guide 6.3).
    pub max_size: f64,
    /// Upper limit of the size field for each patch, in the order of the
    /// patches; empty for `max_size` everywhere (guide 6.3).
    pub patch_max_size: Vec<f64>,
    /// For each patch, in the order of the patches, how its faces are
    /// made; empty for triangles everywhere (quad-surface-meshing 5.1, input 5).
    /// The ridges around a patch kept as it is must have their own points
    /// as grid points ([`kept_ridges`]).
    pub patch_method: Vec<PatchMethod>,
    /// Rounds of smoothing of structured grids, `N_w` (quad-surface-meshing 6.6).
    pub quad_smoothing: u32,
    /// The least angle quality `η` of a quadrilateral in a quad-dominant
    /// patch, `η_d` (quad-surface-meshing 7.3).
    pub quad_threshold: f64,
    /// Rounds of smoothing of quad-dominant patches, `N_s`
    /// (quad-surface-meshing 7.6).
    pub dominant_smoothing: u32,
    /// The quadrilaterals of the input surface, as pairs of its triangles:
    /// a patch kept as it is keeps them.
    pub quads: Quads,
    /// For each patch, in the order of the patches, whether the points of
    /// the mesh go onto the curved surface made from the triangles of the
    /// input (guide 6.4); empty for every patch.
    pub patch_curved: Vec<bool>,
    /// For every ridge, in the order of the ridges, whether it becomes a
    /// curve through its points, on which its grid points are put (guide
    /// 6.4); empty for every ridge.
    pub ridge_curved: Vec<bool>,
    /// For every ridge, in the order of the ridges, the layers on its two
    /// sides; empty for none (theory: layers 5.1, input 5).
    pub layers: Vec<RidgeLayers>,
    /// The angle of a patch at a corner up to which the layers of a ridge
    /// end along the next ridge, `θ_c` (layers 6.2, 6.8).
    pub layer_end_angle_deg: f64,
    /// How the layers end at corners of patches where it is set rather
    /// than decided by `layer_end_angle_deg`: by the corner, a point of
    /// the mesh, and the patch, whether they end along the ridge beside
    /// them (layers 5.1, input 7; 6.2).
    pub corner_ends: BTreeMap<(u32, u32), bool>,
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
    /// `θ_c` unless set (layers 6.8). No source gives a value: it is 180
    /// degrees less the angle at which detection splits ridges by
    /// default, which was used for it before. Ito et al. (2013) use 130.
    pub const DEFAULT_LAYER_END_ANGLE: f64 = 135.0;
    /// `η_d` unless set: all four angles between 45 and 135 degrees
    /// (quad-surface-meshing 10).
    pub const DEFAULT_QUAD_THRESHOLD: f64 = 0.5;
    /// `N_s` unless set (quad-surface-meshing 10). Measured on the test
    /// shapes, the worst `q_C` stops getting better after two rounds, and
    /// the mean `η` after about five.
    pub const DEFAULT_DOMINANT_SMOOTHING: u32 = 5;

    pub fn new(max_size: f64) -> Self {
        SurfaceOptions {
            max_size,
            patch_max_size: Vec::new(),
            patch_method: Vec::new(),
            quad_smoothing: 0,
            quad_threshold: Self::DEFAULT_QUAD_THRESHOLD,
            dominant_smoothing: Self::DEFAULT_DOMINANT_SMOOTHING,
            quads: Quads::default(),
            patch_curved: Vec::new(),
            ridge_curved: Vec::new(),
            layers: Vec::new(),
            layer_end_angle_deg: Self::DEFAULT_LAYER_END_ANGLE,
            corner_ends: BTreeMap::new(),
            gradation: Self::DEFAULT_GRADATION,
            iterations: Self::DEFAULT_ITERATIONS,
            threads: 0,
        }
    }

    /// Whether the points of a patch go onto the curved surface (guide
    /// 6.4). Those of a patch kept as it is do not.
    pub fn is_curved(&self, patch: usize) -> bool {
        !self.is_kept(patch) && self.patch_curved.get(patch).copied().unwrap_or(true)
    }

    /// For every ridge of `graph`, whether it becomes a curve (guide 6.4):
    /// as it is set, and not on the border of a patch that is kept as it
    /// is, whose border is the edges of the input.
    pub fn curved_ridges(&self, graph: &RidgeGraph) -> Vec<bool> {
        kept_ridges(graph, &self.patch_method)
            .iter()
            .enumerate()
            .map(|(r, kept)| !kept && self.ridge_curved.get(r).copied().unwrap_or(true))
            .collect()
    }

    /// Whether the faces of a patch are kept as they are.
    pub fn is_kept(&self, patch: usize) -> bool {
        self.method_of(patch) == PatchMethod::Keep
    }

    /// How the faces of a patch are made.
    pub fn method_of(&self, patch: usize) -> PatchMethod {
        self.patch_method.get(patch).copied().unwrap_or_default()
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
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SurfaceMesh {
    /// Every face as triangles: a quadrilateral is in it as two triangles
    /// (see `quads`), so that whatever needs triangles, such as the volume
    /// mesh, takes this as it is.
    pub mesh: TriMesh,
    /// Patch of every triangle, numbered as in the ridge graph.
    pub triangle_patch: Vec<u32>,
    /// For every ridge, the mesh points that are its grid points, in order.
    pub ridge_points: Vec<Vec<u32>>,
    /// For every ridge, in the same order, its number.
    pub ridge_ids: Vec<u32>,
    /// The quadrilaterals, each made of two triangles of `mesh`.
    pub quads: Quads,
    /// The layers along ridges (theory: layers 6.6).
    pub layers: SurfaceLayers,
}

/// The layers of a surface mesh (theory: layers 5.2 and 6.6).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SurfaceLayers {
    /// What was made on every side of a ridge with layers.
    pub sides: Vec<SideLayers>,
    /// The quadrilaterals of the layers, as places in [`Quads`].
    pub quads: Vec<u32>,
    /// The triangles of the layers where the number of layers changes, as
    /// places in the triangles of the mesh.
    pub triangles: Vec<u32>,
    /// The most layers by which neighboring growth curves differ (L3).
    pub max_step: u32,
    /// For every growth curve with layers whose last point is on the outer
    /// edge: the height of its last layer, and the mean length of the edges
    /// of the outer edge there (L6).
    pub tops: Vec<(f64, f64)>,
}

/// The quadrilaterals of a surface mesh.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Quads {
    /// The corners, going around as the triangles of the surface do.
    pub corners: Vec<[u32; 4]>,
    /// The two triangles of the mesh each one is split into, along its
    /// shorter diagonal.
    pub triangles: Vec<[u32; 2]>,
}

/// A face of a surface mesh: a triangle, or a quadrilateral.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Face {
    /// A triangle of the mesh that is not half of a quadrilateral.
    Triangle(u32),
    /// A quadrilateral, by its place in [`Quads`].
    Quad(u32),
}

impl SurfaceMesh {
    /// For every triangle of `mesh`, the quadrilateral it is half of.
    pub fn triangle_quads(&self) -> Vec<Option<u32>> {
        let mut quad = vec![None; self.mesh.triangles.len()];
        for (q, halves) in self.quads.triangles.iter().enumerate() {
            for &t in halves {
                quad[t as usize] = Some(q as u32);
            }
        }
        quad
    }

    /// The faces, in the order of their first triangle in `mesh`.
    pub fn faces(&self) -> Vec<Face> {
        let quads = self.triangle_quads();
        let mut faces = Vec::with_capacity(self.mesh.triangles.len() - self.quads.corners.len());
        for (t, quad) in quads.iter().enumerate() {
            match quad {
                None => faces.push(Face::Triangle(t as u32)),
                Some(q) if self.quads.triangles[*q as usize][0] == t as u32 => {
                    faces.push(Face::Quad(*q))
                }
                Some(_) => {}
            }
        }
        faces
    }

    /// The patch of every face of [`SurfaceMesh::faces`].
    pub fn face_patches(&self, faces: &[Face]) -> Vec<u32> {
        faces
            .iter()
            .map(|face| match *face {
                Face::Triangle(t) => self.triangle_patch[t as usize],
                Face::Quad(q) => self.triangle_patch[self.quads.triangles[q as usize][0] as usize],
            })
            .collect()
    }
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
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
    if !(0.0..=1.0).contains(&options.quad_threshold) {
        return Err(Error::InvalidInput(format!(
            "the least angle quality of a quadrilateral must be from 0 to 1, not {}",
            options.quad_threshold
        )));
    }
    if grid.len() != graph.ridges.len() || graph.triangle_patch.len() != mesh.triangles.len() {
        return Err(Error::InvalidInput(
            "the ridges and their grid points do not belong to this surface".into(),
        ));
    }
    let quad_patches: Vec<bool> = (0..graph.patches.len())
        .map(|patch| options.method_of(patch) == PatchMethod::StructuredQuads)
        .collect();

    // Layers 6.2: the heights of the layers go into the grid points of the
    // ridges where layers end against them.
    let plan = layers::plan_ends(mesh, graph, grid, options)?;
    let grid = &plan.grid[..];

    // Step 0: the original surface, per patch, for projecting points onto
    // it, with the number of every triangle in the surface.
    let mut patch_triangles: Vec<Vec<[Vec3; 3]>> = vec![Vec::new(); graph.patches.len()];
    let mut patch_ids: Vec<Vec<u32>> = vec![Vec::new(); graph.patches.len()];
    for (t, &patch) in graph.triangle_patch.iter().enumerate() {
        patch_triangles[patch as usize].push(mesh.corners(t));
        patch_ids[patch as usize].push(t as u32);
    }
    let surface: Vec<Bvh> = patch_triangles.into_iter().map(Bvh::new).collect();
    let facets = facets(mesh, &graph.triangle_patch);
    let original = |patch: usize| Original {
        mesh,
        facets: &facets,
        surface: &surface[patch],
        ids: &patch_ids[patch],
        curved: None,
    };

    // Step 1: replace the ridges by their grid points.
    let mut work = Work::new(mesh, &graph.triangle_patch);
    let mut ridge_points = Vec::with_capacity(grid.len());
    // The points of the ridges, and of those made on them.
    let mut on_ridge = vec![false; work.points.len()];
    for ridge in &graph.ridges {
        for &v in &ridge.points {
            on_ridge[v as usize] = true;
        }
    }
    for (ridge, points) in graph.ridges.iter().zip(grid) {
        ridge_points.push(put_grid_points_on_ridge(
            &mut work,
            ridge.id,
            &ridge.points,
            points,
            &mut on_ridge,
        )?);
    }
    // Layers 6.3 to 6.6: the layers of every patch that has them. What is
    // left of the patch, outside their outer edge, is meshed below as any
    // other patch.
    let mut layered = Vec::with_capacity(plan.patches.len());
    if !plan.patches.is_empty() {
        let triangles: Vec<([u32; 3], u32)> = (0..work.triangles.len())
            .filter(|&t| work.alive[t])
            .map(|t| (work.triangles[t], work.patch[t]))
            .collect();
        work.constrained = boundary_edges(triangles.iter().copied(), &ridge_points);
        for &(a, b) in &work.constrained.clone() {
            work.fixed[a as usize] = true;
            work.fixed[b as usize] = true;
        }
        let plain = size_fields(
            &work.points,
            &triangles,
            &work.constrained,
            graph.patches.len(),
            options,
        );
        // Layers 6.5: the triangles the outer edge is cut into are made
        // first, as if the patches had no layers; patch by patch, at the
        // same time, as below.
        let parts: Vec<Mutex<Option<PatchWork>>> = plan
            .patches
            .iter()
            .map(|&patch| Mutex::new(Some(PatchWork::cut_out(&work, patch))))
            .collect();
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let threads = match options.threads {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
            n => n,
        }
        .clamp(1, parts.len());
        crate::workers::run(
            threads,
            || {
                let count = AtomicUsize::new(0);
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = parts.get(i) else { break };
                    let mut part = slot.lock().unwrap().take().expect("each patch once");
                    let patch = plan.patches[i] as usize;
                    // The outer edge is found on the original surface (guide
                    // 6.4), so the points stay on it.
                    part.remesh(&plain[patch], &original(patch), &[], options, &stop, &count);
                    *slot.lock().unwrap() = Some(part);
                }
            },
            || {},
        );
        for (slot, &patch) in parts.into_iter().zip(&plan.patches) {
            let part = slot.into_inner().unwrap().expect("every patch finished");
            part.put_back(&mut work, patch);
        }
    }
    // Layers 6.3: the layers are grown on the curved surface that the
    // points go onto (guide 6.4).
    let ridge_curved = options.curved_ridges(graph);
    let curves = RidgeCurves::new(mesh, graph, |r| ridge_curved[r]);
    let curved = CurvedSurface::new(mesh, graph, &curves, |patch| options.is_curved(patch));
    for &patch in &plan.patches {
        layered.push(layers::build_patch(
            &mut work,
            mesh,
            graph,
            &curved,
            grid,
            &ridge_points,
            (&plan.placed, &plan.tilts),
            patch,
            options,
        )?);
        if !watch(Progress::default()) {
            return Err(Error::Cancelled);
        }
    }
    // quad-surface-meshing 5.2, P2, and 6.1: a patch that cannot be a
    // structured grid gets no mesh, and is not made of triangles instead.
    // Without the patch the surface would have a hole, so nothing is made
    // (ADR 0011); every such patch is told of, before any work is done.
    if quad_patches.contains(&true) {
        let refused: Vec<(u32, String)> = quad_inputs(mesh, graph, grid, &quad_patches)?
            .iter()
            .enumerate()
            .filter_map(|(patch, input)| {
                let reason = structured::obstacle(input.as_ref()?)?;
                Some((
                    patch as u32,
                    format!("cannot be a structured grid: {reason}"),
                ))
            })
            .collect();
        if !refused.is_empty() {
            return Err(Error::Patches(refused));
        }
    }
    // The edges between the grid points of the ridges, with their ridge,
    // and which points are grid points: for the background triangles of
    // the structured grids (quad-surface-meshing 6.3, step 1). In a grid
    // with layers, the outer edge of the layers is a border of the rest,
    // and its points are grid points of it (layers 6.6).
    let mut grid_edges: Vec<(EdgeKey, Along)> = Vec::new();
    let mut grid_point = vec![false; work.points.len()];
    if quad_patches.contains(&true) {
        for (ridge, points) in graph.ridges.iter().zip(&ridge_points) {
            for pair in points.windows(2) {
                if pair[0] != pair[1] {
                    grid_edges.push((key(pair[0], pair[1]), Along::Ridge(ridge.id)));
                }
            }
            if let (true, Some(&first), Some(&last)) =
                (ridge.corners.is_none(), points.first(), points.last())
                && first != last
            {
                grid_edges.push((key(first, last), Along::Ridge(ridge.id)));
            }
            for &v in points {
                grid_point[v as usize] = true;
            }
        }
        for built in &layered {
            for &((a, b), id) in &built.outer {
                grid_edges.push(((a, b), Along::Layers(id)));
                grid_point[a as usize] = true;
                grid_point[b as usize] = true;
            }
        }
        grid_edges.sort_unstable();
        grid_edges.dedup_by_key(|e| e.0);
    }
    let grids: Vec<Mutex<Option<Result<Grid, String>>>> =
        (0..graph.patches.len()).map(|_| Mutex::new(None)).collect();
    let triangles: Vec<([u32; 3], u32)> = (0..work.triangles.len())
        .filter(|&t| work.alive[t])
        .map(|t| (work.triangles[t], work.patch[t]))
        .collect();
    work.constrained = boundary_edges(triangles.iter().copied(), &ridge_points);
    // An edge of a ridge under layers may have no triangle left: the
    // quadrilaterals of the layers go on it at the end.
    let covered: BTreeSet<EdgeKey> = layered
        .iter()
        .flat_map(|built| built.covered.iter().copied())
        .collect();
    for &(a, b) in &work.constrained.clone() {
        if work.edge_triangles(a, b).is_empty() && !covered.contains(&(a, b)) {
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
    // The points of the patches made of triangles are on the curved surface
    // from the first round on, those of the others go there in step 4
    // (guide 6.4). `border` tells for every point where it goes if it is on
    // a ridge or on the border of a patch, and for the others `None`.
    let grid_places = if curves.any() {
        curves.grid_points(mesh, graph, grid)
    } else {
        Vec::new()
    };
    let on_curved: Vec<bool> = (0..graph.patches.len())
        .map(|patch| {
            (curved.any() || curves.any())
                && !options.is_kept(patch)
                && options.method_of(patch) == PatchMethod::Triangles
        })
        .collect();
    let mut border: Vec<Option<Vec3>> = border_points(
        mesh,
        &graph.triangle_patch,
        &ridge_points,
        work.points.len(),
    )
    .into_iter()
    .zip(&work.points)
    .map(|(border, &p)| border.then_some(p))
    .collect();
    for (points, places) in ridge_points.iter().zip(&grid_places) {
        for (&v, &place) in points.iter().zip(places) {
            border[v as usize] = Some(place);
        }
    }
    // Steps 2 and 3 work on every patch by itself: the borders of a patch
    // are fixed, so patches do not affect each other and can be done at the
    // same time. The result does not depend on how many threads do it.
    let jobs: Vec<Mutex<Option<PatchWork>>> = (0..graph.patches.len() as u32)
        .map(|patch| {
            let mut job = PatchWork::cut_out(&work, patch);
            if options.is_kept(patch as usize) {
                job.merged.quads = job.kept_quads(&work, patch, &options.quads);
            }
            Mutex::new(Some(job))
        })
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
    crate::workers::run(
        threads,
        || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&patch) = order.get(i) else { break };
                let mut job = jobs[patch]
                    .lock()
                    .unwrap()
                    .take()
                    .expect("each patch is taken once");
                if quad_patches[patch] {
                    // quad-surface-meshing 6.3, step 1: the patch is
                    // made of triangles first, and those are laid flat.
                    if job.remesh(
                        &sizes[patch],
                        &original(patch),
                        &border,
                        options,
                        &stop,
                        &counts[patch],
                    ) {
                        let input = job.background(&grid_edges, &grid_point);
                        let result =
                            structured_grid(&input, &surface[patch], options.quad_smoothing);
                        if let Ok(grid) = &result {
                            counts[patch].store(2 * grid.quads.len(), Ordering::Relaxed);
                        }
                        *grids[patch].lock().unwrap() = Some(result);
                        *jobs[patch].lock().unwrap() = Some(job);
                    }
                    done.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let original = Original {
                    curved: on_curved[patch].then_some(&curved),
                    ..original(patch)
                };
                // A patch that is kept as it is needs no work.
                let finished = options.is_kept(patch)
                    || job.remesh(
                        &sizes[patch],
                        &original,
                        &border,
                        options,
                        &stop,
                        &counts[patch],
                    );
                if finished && options.method_of(patch) == PatchMethod::QuadDominant {
                    // quad-surface-meshing 7, steps 2 to 5, on the
                    // triangles made in step 1.
                    job.merged = dominant::quad_dominant(
                        &mut job.work,
                        &surface[patch],
                        options.quad_threshold,
                        options.dominant_smoothing,
                    );
                }
                if finished {
                    *jobs[patch].lock().unwrap() = Some(job);
                }
                done.fetch_add(1, Ordering::Relaxed);
            }
        },
        || {
            // Meanwhile, tell the caller how far it is and ask whether to go on.
            while done.load(Ordering::Relaxed) < jobs.len() {
                if !watch(progress()) {
                    stop.store(true, Ordering::Relaxed);
                }
                std::thread::sleep(WATCH_EVERY);
            }
        },
    );
    if stop.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    watch(progress());
    // A grid that could not be made after all (6.3, step 5, and 6.5):
    // nothing is made, as above.
    let mut made: Vec<Option<Grid>> = Vec::with_capacity(grids.len());
    let mut refused = Vec::new();
    for (patch, slot) in grids.into_iter().enumerate() {
        match slot.into_inner().unwrap() {
            Some(Ok(grid)) => made.push(Some(grid)),
            Some(Err(message)) => {
                refused.push((patch as u32, message));
                made.push(None);
            }
            None => made.push(None),
        }
    }
    if !refused.is_empty() {
        return Err(Error::Patches(refused));
    }
    let grids = made;

    // Put the patches together. Points that were there before the patches
    // were cut out come first, in their old order; they include the points
    // shared by neighboring patches. Then the new points of every patch.
    let patches: Vec<PatchWork> = jobs
        .into_iter()
        .map(|job| job.into_inner().unwrap().expect("every patch finished"))
        .collect();
    // A point that is not fixed is in one patch only and may have moved
    // there; fixed points are the same in every patch. `there` tells the
    // points that are on the curved surface already.
    let mut used = vec![false; work.points.len()];
    let mut there = vec![false; work.points.len()];
    for ((patch, grid), &on_curved) in patches.iter().zip(&grids).zip(&on_curved) {
        if let Some(grid) = grid {
            // The points of a structured grid on its border are grid
            // points of ridges; the points the patch had are gone.
            for v in grid.quads.iter().flatten() {
                if let Vertex::Shared(global) = v {
                    used[*global as usize] = true;
                }
            }
            continue;
        }
        for (local, &global) in patch.global.iter().enumerate() {
            if !patch.work.around[local].is_empty() {
                used[global as usize] = true;
                if !patch.work.fixed[local] {
                    work.points[global as usize] = patch.work.points[local];
                    there[global as usize] = on_curved;
                }
            }
        }
    }
    for built in &layered {
        for corner in built.faces.iter().flatten() {
            if let LayerCorner::Mesh(global) = corner {
                used[*global as usize] = true;
            }
        }
    }
    let mut new_index = vec![u32::MAX; work.points.len()];
    let mut out = TriMesh::default();
    let mut placed: Vec<u32> = Vec::new();
    for v in 0..work.points.len() {
        if used[v] {
            new_index[v] = out.points.len() as u32;
            if there[v] {
                placed.push(new_index[v]);
            }
            out.points.push(work.points[v]);
        }
    }
    let mut triangle_patch = Vec::new();
    let mut quads = Quads::default();
    for (patch, part) in patches.iter().enumerate() {
        if let Some(grid) = &grids[patch] {
            add_grid(
                &mut out,
                &mut triangle_patch,
                &mut quads,
                grid,
                &new_index,
                patch as u32,
            );
            continue;
        }
        let shared = part.global.len();
        let mut index: Vec<u32> = part.global.iter().map(|&g| new_index[g as usize]).collect();
        let mut in_quad = vec![false; part.work.triangles.len()];
        for (_, halves) in &part.merged.quads {
            for &t in halves {
                in_quad[t as usize] = true;
            }
        }
        for local in shared..part.work.points.len() {
            let alive = !part.work.around[local].is_empty();
            index.push(if alive {
                out.points.len() as u32
            } else {
                u32::MAX
            });
            if alive {
                if on_curved[patch] {
                    placed.push(out.points.len() as u32);
                }
                out.points.push(part.work.points[local]);
            }
        }
        for t in 0..part.work.triangles.len() {
            if part.work.alive[t] && !in_quad[t] {
                out.triangles
                    .push(part.work.triangles[t].map(|v| index[v as usize]));
                triangle_patch.push(patch as u32);
            }
        }
        for (corners, _) in &part.merged.quads {
            add_quad(
                &mut out,
                &mut triangle_patch,
                &mut quads,
                corners.map(|v| index[v as usize]),
                patch as u32,
            );
        }
    }
    // Layers 6.6: the quadrilaterals of the layers, and the triangles where
    // the number of layers changes.
    let mut layer_mesh = SurfaceLayers::default();
    for built in layered {
        let base = out.points.len() as u32;
        out.points.extend_from_slice(&built.points);
        let index = |corner: &LayerCorner| match *corner {
            LayerCorner::Mesh(global) => new_index[global as usize],
            LayerCorner::Own(k) => base + k,
        };
        for face in &built.faces {
            match *face.as_slice() {
                [a, b, c, d] => {
                    layer_mesh.quads.push(quads.corners.len() as u32);
                    let corners = [&a, &b, &c, &d].map(index);
                    add_quad(
                        &mut out,
                        &mut triangle_patch,
                        &mut quads,
                        corners,
                        built.patch,
                    );
                }
                [a, b, c] => {
                    layer_mesh.triangles.push(out.triangles.len() as u32);
                    out.triangles.push([&a, &b, &c].map(index));
                    triangle_patch.push(built.patch);
                }
                _ => unreachable!("faces of layers have three or four corners"),
            }
        }
        layer_mesh.sides.extend(built.sides);
        layer_mesh.max_step = layer_mesh.max_step.max(built.max_step);
        layer_mesh.tops.extend(built.tops);
    }
    for ridge in &mut ridge_points {
        for v in ridge {
            *v = new_index[*v as usize];
        }
    }
    // Step 4: the points that are not there yet go onto the curved surface,
    // and the grid points of the curved ridges onto their curves (guide 6.4).
    if curved.any() {
        let place = |patch: u32, p: Vec3| {
            let (q, _, local) = surface[patch as usize].nearest_triangle(p)?;
            let t = patch_ids[patch as usize][local as usize] as usize;
            curved.lift(mesh, t, q)
        };
        lift_points(&mut out, &triangle_patch, &ridge_points, &placed, place);
    }
    for (points, places) in ridge_points.iter().zip(&grid_places) {
        for (&v, &place) in points.iter().zip(places) {
            out.points[v as usize] = place;
        }
    }
    Ok(SurfaceMesh {
        mesh: out,
        triangle_patch,
        ridge_points,
        ridge_ids: graph.ridges.iter().map(|ridge| ridge.id).collect(),
        quads,
        layers: layer_mesh,
    })
}

/// Where the grid points of the ridges are in a surface mesh made with
/// `options`: on the curves of the curved ridges, and where they are in
/// `grid` on the others (guide 6.4). `grid` has the grid points of every
/// ridge of `graph`, on its edges.
pub fn grid_points_on_curves(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
) -> Vec<Vec<Vec3>> {
    let ridge_curved = options.curved_ridges(graph);
    RidgeCurves::new(mesh, graph, |r| ridge_curved[r]).grid_points(mesh, graph, grid)
}

/// Move the points of `mesh`, a surface mesh whose triangles are in the
/// patches `triangle_patch`, to where `place` puts them, given the patch of
/// the point. The points on the border of a patch, on the border of the
/// surface or on a ridge stay where they are (guide 6.4), and so do those
/// of `placed`, which have gone there before.
fn lift_points(
    mesh: &mut TriMesh,
    triangle_patch: &[u32],
    ridge_points: &[Vec<u32>],
    placed: &[u32],
    place: impl Fn(u32, Vec3) -> Option<Vec3>,
) {
    let mut stays = border_points(mesh, triangle_patch, ridge_points, mesh.points.len());
    for &v in placed {
        stays[v as usize] = true;
    }
    for (corners, &patch) in mesh.triangles.iter().zip(triangle_patch) {
        for &v in corners {
            // Each point once: one that stays is not looked at again.
            if !std::mem::replace(&mut stays[v as usize], true)
                && let Some(p) = place(patch, mesh.points[v as usize])
            {
                mesh.points[v as usize] = p;
            }
        }
    }
}

/// Which of `count` points, those of `mesh` first, are on the border of a
/// patch, on the border of the surface or on a ridge.
fn border_points(
    mesh: &TriMesh,
    triangle_patch: &[u32],
    ridge_points: &[Vec<u32>],
    count: usize,
) -> Vec<bool> {
    let mut patch_of: Vec<Option<u32>> = vec![None; count];
    let mut border = vec![false; count];
    for (corners, &patch) in mesh.triangles.iter().zip(triangle_patch) {
        for &v in corners {
            let first = *patch_of[v as usize].get_or_insert(patch);
            border[v as usize] |= first != patch;
        }
    }
    for &v in ridge_points.iter().flatten() {
        border[v as usize] = true;
    }
    for edge in crate::topology::sorted_sides(mesh).chunk_by(crate::topology::same_edge) {
        if edge.len() != 2 {
            border[edge[0].0 as usize] = true;
            border[edge[0].1 as usize] = true;
        }
    }
    border
}

/// Put the structured grid of a patch into the surface mesh: its new
/// points, and every quadrilateral as two triangles split along its
/// shorter diagonal, or along the one from its first corner when both are
/// as long (ADR 0011).
///
/// How quadrilaterals join the tetrahedra of a volume mesh is not part of
/// the theory guide yet; the split along the shorter diagonal keeps the
/// volume mesher working on triangles for now (ADR 0011).
fn add_grid(
    out: &mut TriMesh,
    triangle_patch: &mut Vec<u32>,
    quads: &mut Quads,
    grid: &Grid,
    new_index: &[u32],
    patch: u32,
) {
    let base = out.points.len() as u32;
    out.points.extend_from_slice(&grid.points);
    for quad in &grid.quads {
        let c = quad.map(|v| match v {
            Vertex::Shared(global) => new_index[global as usize],
            Vertex::New(k) => base + k,
        });
        add_quad(out, triangle_patch, quads, c, patch);
    }
}

/// Put a quadrilateral into the surface mesh as two triangles, split along
/// its shorter diagonal, or along the one from its first corner when both
/// are as long (ADR 0011).
fn add_quad(
    out: &mut TriMesh,
    triangle_patch: &mut Vec<u32>,
    quads: &mut Quads,
    c: [u32; 4],
    patch: u32,
) {
    let p = c.map(|v| out.points[v as usize]);
    let halves = if distance(p[0], p[2]) <= distance(p[1], p[3]) {
        [[c[0], c[1], c[2]], [c[0], c[2], c[3]]]
    } else {
        [[c[0], c[1], c[3]], [c[1], c[2], c[3]]]
    };
    let first = out.triangles.len() as u32;
    out.triangles.extend(halves);
    triangle_patch.extend([patch, patch]);
    quads.corners.push(c);
    quads.triangles.push([first, first + 1]);
}

/// For every patch, why it cannot be a structured grid of quadrilaterals
/// with these ridges and grid points, or `None` if it can: the conditions
/// of quad-surface-meshing 6.1, which [`generate_surface`] refuses a patch
/// by, without making anything. The reason is a clause that goes after
/// "patch N cannot be a structured grid: ".
///
/// The conditions hold or not for the ridges and their division as they
/// are; they have to be asked again when those change.
pub fn structured_grid_obstacles(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
) -> Result<Vec<Option<String>>, Error> {
    if grid.len() != graph.ridges.len() || graph.triangle_patch.len() != mesh.triangles.len() {
        return Err(Error::InvalidInput(
            "the ridges and their grid points do not belong to this surface".into(),
        ));
    }
    let all = vec![true; graph.patches.len()];
    Ok(quad_inputs(mesh, graph, grid, &all)?
        .iter()
        .map(|input| structured::obstacle(input.as_ref().expect("every patch was asked for")))
        .collect())
}

/// For asking whether patches can be structured grids
/// (quad-surface-meshing 6.1): for every one of `quad_patches`, its
/// original triangles with the grid points of its ridges put in as points,
/// by splitting the edges of the ridges where the grid points lie. The
/// grid points are numbered as points of these triangles.
fn quad_inputs(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    quad_patches: &[bool],
) -> Result<Vec<Option<structured::Input>>, Error> {
    let mut original = Work::new(mesh, &graph.triangle_patch);
    // (point of `original`, its number as a grid point)
    let mut same: Vec<(u32, u32)> = Vec::new();
    // The edges of `original` on the ridges, with their ridge.
    let mut ridge_edges: Vec<(EdgeKey, Along)> = Vec::new();
    for (ridge, points) in graph.ridges.iter().zip(grid) {
        let (placed, line) = split_at_grid_points(&mut original, ridge.id, &ridge.points, points)?;
        same.extend(placed.iter().map(|&v| (v, v)));
        for pair in line.windows(2) {
            if pair[0] != pair[1] {
                ridge_edges.push((key(pair[0], pair[1]), Along::Ridge(ridge.id)));
            }
        }
    }
    same.sort_unstable();
    same.dedup();
    ridge_edges.sort_unstable();
    ridge_edges.dedup_by_key(|e| e.0);
    let mut patch_triangles: Vec<Vec<[u32; 3]>> = vec![Vec::new(); graph.patches.len()];
    for t in 0..original.triangles.len() {
        let patch = original.patch[t] as usize;
        if original.alive[t] && quad_patches.get(patch) == Some(&true) {
            patch_triangles[patch].push(original.triangles[t]);
        }
    }
    let mut inputs = Vec::with_capacity(graph.patches.len());
    for (patch, triangles) in patch_triangles.into_iter().enumerate() {
        if quad_patches.get(patch) != Some(&true) {
            inputs.push(None);
            continue;
        }
        let mut global: Vec<u32> = triangles.iter().flatten().copied().collect();
        global.sort_unstable();
        global.dedup();
        let local = |v: u32| global.binary_search(&v).expect("the point is in the patch") as u32;
        let shared: Vec<Option<u32>> = global
            .iter()
            .map(|&v| {
                same.binary_search_by_key(&v, |pair| pair.0)
                    .ok()
                    .map(|i| same[i].1)
            })
            .collect();
        let mut on_ridges: Vec<(EdgeKey, Along)> = triangles
            .iter()
            .flat_map(|&[a, b, c]| [key(a, b), key(b, c), key(c, a)])
            .filter_map(|edge| {
                let at = ridge_edges.binary_search_by_key(&edge, |e| e.0).ok()?;
                Some((key(local(edge.0), local(edge.1)), ridge_edges[at].1))
            })
            .collect();
        on_ridges.sort_unstable();
        on_ridges.dedup();
        inputs.push(Some(structured::Input {
            points: global
                .iter()
                .map(|&v| original.points[v as usize])
                .collect(),
            triangles: triangles.iter().map(|t| t.map(local)).collect(),
            shared,
            border_edges: on_ridges,
        }));
    }
    Ok(inputs)
}
/// One patch cut out of the whole mesh, to be remeshed by itself.
struct PatchWork {
    work: Work,
    /// The points the patch started with, as their numbers in the whole
    /// mesh. Points made later have no such number.
    global: Vec<u32>,
    /// Ideal number of edges at every point, counted within the patch.
    ideal: Vec<usize>,
    /// The quadrilaterals of a quad-dominant patch (quad-surface-meshing 7).
    merged: dominant::Merged,
}
impl PatchWork {
    /// quad-surface-meshing 6.3, step 1: the triangles of the patch as
    /// they are now, as the background triangles of its structured grid.
    /// `grid_edges` are the edges between grid points of ridges, by their
    /// numbers in the whole mesh, with their ridge; `grid_point` says
    /// which points of the whole mesh are grid points.
    fn background(
        &self,
        grid_edges: &[(EdgeKey, Along)],
        grid_point: &[bool],
    ) -> structured::Input {
        let triangles: Vec<[u32; 3]> = (0..self.work.triangles.len())
            .filter(|&t| self.work.alive[t])
            .map(|t| self.work.triangles[t])
            .collect();
        let mut used: Vec<u32> = triangles.iter().flatten().copied().collect();
        used.sort_unstable();
        used.dedup();
        let local = |v: u32| used.binary_search(&v).expect("the point is used") as u32;
        let global = |v: u32| self.global.get(v as usize).copied();
        let mut border_edges: Vec<(EdgeKey, Along)> = triangles
            .iter()
            .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
            .filter_map(|(a, b)| {
                let edge = key(global(a)?, global(b)?);
                let at = grid_edges.binary_search_by_key(&edge, |e| e.0).ok()?;
                Some((key(local(a), local(b)), grid_edges[at].1))
            })
            .collect();
        border_edges.sort_unstable();
        border_edges.dedup();
        structured::Input {
            points: used.iter().map(|&v| self.work.points[v as usize]).collect(),
            shared: used
                .iter()
                .map(|&v| global(v).filter(|&g| grid_point[g as usize]))
                .collect(),
            triangles: triangles.iter().map(|t| t.map(local)).collect(),
            border_edges,
        }
    }

    /// The quadrilaterals of the input surface (`quads`, as pairs of its
    /// triangles) in this patch, which is kept as it is, as points and
    /// triangles of the patch: those with both triangles in it as they were.
    /// The triangles of a kept patch keep their numbers in `whole`, and
    /// come into the patch in their order (see [`PatchWork::cut_out`]).
    fn kept_quads(&self, whole: &Work, patch: u32, quads: &Quads) -> Vec<([u32; 4], [u32; 2])> {
        let mut local = vec![u32::MAX; whole.triangles.len()];
        let mut next = 0;
        for t in 0..whole.triangles.len() {
            if whole.alive[t] && whole.patch[t] == patch {
                local[t] = next;
                next += 1;
            }
        }
        let point = |v: u32| self.global.binary_search(&v).ok().map(|i| i as u32);
        quads
            .corners
            .iter()
            .zip(&quads.triangles)
            .filter_map(|(corners, halves)| {
                let triangles = halves.map(|t| local.get(t as usize).copied().unwrap_or(u32::MAX));
                let unchanged = halves.iter().all(|&t| {
                    whole.triangles[t as usize]
                        .iter()
                        .all(|v| corners.contains(v))
                });
                if triangles.contains(&u32::MAX) || !unchanged {
                    return None;
                }
                Some((
                    [
                        point(corners[0])?,
                        point(corners[1])?,
                        point(corners[2])?,
                        point(corners[3])?,
                    ],
                    triangles,
                ))
            })
            .collect()
    }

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
            merged: dominant::Merged::default(),
        }
    }

    /// Put the triangles of the patch back into the whole mesh, in place of
    /// those it was cut out of.
    fn put_back(&self, whole: &mut Work, patch: u32) {
        for t in 0..whole.triangles.len() {
            if whole.alive[t] && whole.patch[t] == patch {
                whole.remove_triangle(t as u32);
            }
        }
        let mut map = self.global.clone();
        for (local, &global) in self.global.iter().enumerate() {
            if !self.work.around[local].is_empty() {
                whole.points[global as usize] = self.work.points[local];
            }
        }
        for local in self.global.len()..self.work.points.len() {
            map.push(if self.work.around[local].is_empty() {
                u32::MAX
            } else {
                whole.add_point(self.work.points[local])
            });
        }
        for t in 0..self.work.triangles.len() {
            if self.work.alive[t] {
                let triangle = self.work.triangles[t].map(|v| map[v as usize]);
                whole.add_triangle(triangle, patch);
            }
        }
    }

    /// Guide 6.2, steps 2 and 3, for this patch, on the surface `original`.
    /// `border` tells by the numbers in the whole mesh where the points on
    /// the border of the patch go, if the points go onto the curved surface.
    /// Returns false if `stop` was set before it finished.
    fn remesh(
        &mut self,
        size: &SizeField,
        original: &Original,
        border: &[Option<Vec3>],
        options: &SurfaceOptions,
        stop: &AtomicBool,
        triangles: &AtomicUsize,
    ) -> bool {
        let work = &mut self.work;
        let global = &self.global;
        let ground = &mut Ground::new(original, work, |v| border[global[v] as usize]);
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
            let mut changed = split_long_edges(work, ground, size);
            if !goes_on(work) {
                return false;
            }
            changed += collapse_short_edges(work, ground, size);
            if !goes_on(work) {
                return false;
            }
            self.ideal.resize(work.points.len(), 6);
            flip_for_valence(work, ground, &self.ideal);
            if !goes_on(work) {
                return false;
            }
            smooth(work, ground, size);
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
            if !flip_for_angles(work, ground) {
                break;
            }
        }
        goes_on(work)
    }
}
/// Guide 6.2, step 1, first half: split the edges of a ridge at its grid
/// points. Returns the mesh points of the grid points, and the points
/// along the ridge: its own and the new ones, in order.
fn split_at_grid_points(
    work: &mut Work,
    ridge: u32,
    chain: &[u32],
    grid: &RidgePoints,
) -> Result<(Vec<u32>, Vec<u32>), Error> {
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
    let mut line = Vec::new();
    for (segment, extra) in inserted.iter().enumerate() {
        line.push(chain[segment]);
        line.extend_from_slice(extra);
    }
    line.push(chain[chain.len() - 1]);
    Ok((grid_points, line))
}

/// Guide 6.2, step 1: split the edges of a ridge at its grid points, then
/// take away the ridge points that are not grid points by collapsing them
/// along the ridge. Returns the mesh points of the grid points.
fn put_grid_points_on_ridge(
    work: &mut Work,
    ridge: u32,
    chain: &[u32],
    grid: &RidgePoints,
    on_ridge: &mut Vec<bool>,
) -> Result<Vec<u32>, Error> {
    let failed = |what: &str| Error::InvalidInput(format!("ridge {ridge}: {what}"));
    let (grid_points, line) = split_at_grid_points(work, ridge, chain, grid)?;
    on_ridge.resize(work.points.len(), false);
    for &v in &line {
        on_ridge[v as usize] = true;
    }
    let mut kept = grid_points.clone();
    kept.sort_unstable();
    if !collapse_along(work, &line, &kept, on_ridge) {
        return Err(failed(
            "the surface next to the ridge cannot follow its grid points; \
             try more grid points on this ridge",
        ));
    }
    Ok(grid_points)
}

/// Guide 6.2, step 1, second half: take away the points of `line` that are
/// not in `kept` (sorted), by collapsing each along the line. The first
/// and the last point of the line must be kept. `on_ridge` tells the points
/// of the ridges, for the points the surface had before the line was split.
/// Returns false if a point cannot be taken away.
fn collapse_along(work: &mut Work, line: &[u32], kept: &[u32], on_ridge: &[bool]) -> bool {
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
        // Splitting the edge to a blocking point clears the way. Where the
        // triangles around `v` would turn over or too far on the way to
        // either, an edge at `v` that is not of the ridge is flipped, which
        // leaves one triangle less around `v`: the edge whose flip makes
        // the better triangles. Failing that, a point next to `v` that lies
        // on no ridge and on no border of a patch is taken away first, by
        // collapsing it onto a point next to it: the nearest to `v` that
        // can be, onto the nearest to it that it can be.
        let next = line[i + 1];
        let mut done = false;
        // The guide repeats this until the point can be taken away, or
        // nothing more can be done: where the triangles beside the ridge
        // are much smaller than the segments of the ridge, many points
        // next to `v` go first. Splitting an edge and taking its middle
        // away again could go on for ever, so the tries are counted: each
        // of the other steps takes a point or a triangle at `v` away, and
        // there are no more of those than points.
        for _ in 0..work.points.len() {
            if let Some(target) = [previous, next]
                .into_iter()
                .find(|&w| work.can_collapse(v, w))
            {
                work.collapse(v, target);
                done = true;
                break;
            }
            if let Some(blocking) = blocking(work, v, previous).or_else(|| blocking(work, v, next))
            {
                let middle = midpoint(work.points[v as usize], work.points[blocking as usize]);
                work.split(v, blocking, middle);
                continue;
            }
            if flip_at(work, v, [previous, next]) {
                continue;
            }
            let inside = |work: &Work, x: u32| {
                let around = &work.around[x as usize];
                !on_ridge.get(x as usize).copied().unwrap_or(false)
                    && around
                        .iter()
                        .all(|&t| work.patch[t as usize] == work.patch[around[0] as usize])
                    && work
                        .neighbors(x)
                        .into_iter()
                        .all(|y| work.edge_triangles(x, y).len() == 2)
            };
            // The points next to `x`, the nearest first.
            let nearest = |work: &Work, x: u32| {
                let at = work.points[x as usize];
                let mut near: Vec<(f64, u32)> = work
                    .neighbors(x)
                    .into_iter()
                    .map(|y| (norm(sub(work.points[y as usize], at)), y))
                    .collect();
                near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                near.into_iter().map(|(_, y)| y)
            };
            let Some((free, onto)) = nearest(work, v)
                .filter(|&x| inside(work, x))
                .find_map(|x| Some((x, nearest(work, x).find(|&y| work.can_collapse(x, y))?)))
            else {
                break;
            };
            work.collapse(free, onto);
        }
        if !done {
            return false;
        }
    }
    true
}

/// Guide 6.2, step 1: flip one of the edges at `v` other than those to
/// `ends`, the points before and after it on its ridge: the one whose flip
/// leaves the better of the worse of its two triangles, by their shape.
/// Returns false if none can be flipped.
fn flip_at(work: &mut Work, v: u32, ends: [u32; 2]) -> bool {
    let p = |work: &Work, x: u32| work.points[x as usize];
    let mut flips: Vec<(f64, u32)> = work
        .neighbors(v)
        .into_iter()
        .filter(|x| !ends.contains(x))
        .filter_map(|x| {
            let (_, _, c, d) = work.wings(v, x)?;
            let made = [
                [p(work, v), p(work, d), p(work, c)],
                [p(work, d), p(work, x), p(work, c)],
            ];
            let worse = made
                .iter()
                .map(triangle_shape)
                .fold(f64::INFINITY, f64::min);
            Some((worse, x))
        })
        .collect();
    flips.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    flips.into_iter().any(|(_, x)| work.flip(v, x))
}

#[cfg(test)]
mod tests {
    use super::working_mesh::area_normal;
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

    // What a check counts, it tells the place of: the triangle with the
    // smallest angle, and the edges at which the mesh is folded back.
    #[test]
    fn a_check_tells_where_to_look() {
        use crate::quality::triangle_min_angle_deg;
        let case = case(cube(), 0.2);
        let (mut result, check) = case.run();
        assert_eq!(check.folds, 0);
        assert!(check.places.folds.is_empty());
        assert!(check.places.self_intersections.is_empty());
        assert!(check.places.not_convex.is_empty());
        let near = |p: Vec3, q: Vec3| (0..3).all(|k| (p[k] - q[k]).abs() < 1e-12);
        let middle = |mesh: &TriMesh, t: usize| {
            let c = mesh.corners(t);
            [0, 1, 2].map(|k| (c[0][k] + c[1][k] + c[2][k]) / 3.0)
        };
        let at = check.places.min_angle.unwrap();
        let worst = (0..result.mesh.triangles.len())
            .find(|&t| near(middle(&result.mesh, t), at))
            .unwrap();
        let angle = triangle_min_angle_deg(&result.mesh.corners(worst));
        assert_eq!(angle, check.min_angle_deg);

        // A point inside the face z = 1 is pushed across its neighbors:
        // the mesh is folded there, at edges of that face.
        let on_ridge: Vec<u32> = result.ridge_points.concat();
        let inside = (0..result.mesh.points.len())
            .find(|&v| result.mesh.points[v][2] == 1.0 && !on_ridge.contains(&(v as u32)))
            .unwrap();
        let moved = &mut result.mesh.points[inside];
        moved[0] += if moved[0] < 0.5 { 0.45 } else { -0.45 };
        let check = check_surface(&case.mesh, &case.graph, &case.grid, &case.options, &result);
        assert!(check.folds > 0);
        let places = &check.places.folds;
        assert_eq!(places.len(), check.folds.min(MOST_PLACES));
        let edge_middles: Vec<Vec3> = (result.mesh.triangles.iter())
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .map(|(a, b)| {
                let (p, q) = (
                    result.mesh.points[a as usize],
                    result.mesh.points[b as usize],
                );
                [0, 1, 2].map(|k| 0.5 * (p[k] + q[k]))
            })
            .collect();
        for &place in places {
            assert_eq!(place[2], 1.0);
            assert!(edge_middles.iter().any(|&middle| near(middle, place)));
        }
    }

    // Guide 6.4 (required): a shape of flat faces gives the same mesh,
    // whether its points go onto the curved surface or not.
    #[test]
    fn flat_faces_stay_where_they_are() {
        let curved = case(cube(), 0.2);
        let mut flat = case(cube(), 0.2);
        flat.options.patch_curved = vec![false; flat.graph.patches.len()];
        assert_eq!(curved.run().0, flat.run().0);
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

    // One face of a cube kept as it is, the others made anew: the ridges
    // around it keep their own points, and the face its two triangles.
    #[test]
    fn a_kept_patch_keeps_its_faces_and_its_ridges_their_points() {
        use crate::spacing::distribute_points_keeping;
        let mesh = cube();
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let graph = ridges.graph(&mesh);
        let mut methods = vec![PatchMethod::Triangles; graph.patches.len()];
        methods[0] = PatchMethod::Keep;
        let kept = kept_ridges(&graph, &methods);
        assert_eq!(kept.iter().filter(|&&k| k).count(), 4);
        let sizes = vec![0.25; ridges.len()];
        let grid = distribute_points_keeping(&mesh, &ridges, &sizes, &kept).unwrap();
        let options = SurfaceOptions {
            patch_method: methods,
            ..SurfaceOptions::new(0.25)
        };
        let result = generate_surface(&mesh, &graph, &grid, &options).unwrap();
        let check = check_surface(&mesh, &graph, &grid, &options, &result);
        assert!(check.required_hold(), "{check:#?}");
        let kept_faces: Vec<[u32; 3]> = (0..result.mesh.triangles.len())
            .filter(|&t| result.triangle_patch[t] == 0)
            .map(|t| result.mesh.triangles[t])
            .collect();
        assert_eq!(kept_faces.len(), 2);
        assert!(result.mesh.triangles.len() > 12 * 4);
        // The long edges of the kept face are not measured against the size.
        assert!(check.max_size_ratio < 2.0, "{check:#?}");
    }

    // The surface of a volume mesh of one hexahedron, kept as it is,
    // comes out as its six quadrilaterals.
    #[test]
    fn a_kept_patch_keeps_the_quadrilaterals_of_its_file() {
        use crate::spacing::distribute_points_keeping;
        let mut text = String::from(
            "# vtk DataFile Version 3.0\ncube\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 8 double\n",
        );
        for [x, y, z] in [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ] {
            text += &format!("{x} {y} {z}\n");
        }
        text += "CELLS 1 9\n8 0 1 2 3 4 5 6 7\nCELL_TYPES 1\n12\n";
        let read = crate::io::vtk::read_vtk(text.as_bytes()).unwrap();
        let mesh = read.mesh;
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let graph = ridges.graph(&mesh);
        let options = SurfaceOptions {
            patch_method: vec![PatchMethod::Keep; graph.patches.len()],
            quads: read.quads,
            ..SurfaceOptions::new(0.25)
        };
        let kept = kept_ridges(&graph, &options.patch_method);
        let grid =
            distribute_points_keeping(&mesh, &ridges, &vec![0.25; ridges.len()], &kept).unwrap();
        let result = generate_surface(&mesh, &graph, &grid, &options).unwrap();
        assert_eq!(result.quads.corners.len(), 6);
        assert_eq!(result.mesh.triangles.len(), 12);
        assert!(check_surface(&mesh, &graph, &grid, &options, &result).required_hold());
        // Made anew instead, the faces are triangles.
        let anew = SurfaceOptions {
            quads: options.quads.clone(),
            ..SurfaceOptions::new(0.25)
        };
        let grid = crate::spacing::distribute_points(&mesh, &ridges, 0.25).unwrap();
        let result = generate_surface(&mesh, &graph, &grid, &anew).unwrap();
        assert!(result.quads.corners.is_empty());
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
            patch_method: vec![PatchMethod::Keep; graph.patches.len()],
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

    /// The options of `case` with the given patches made of quadrilaterals.
    fn with_quads(case: &mut Case, patches: &[usize]) {
        let mut methods = vec![PatchMethod::Triangles; case.graph.patches.len()];
        for &patch in patches {
            methods[patch] = PatchMethod::StructuredQuads;
        }
        case.options.patch_method = methods;
    }

    // quad-surface-meshing 5.2, P1, P3 to P6 (required), on a closed shape whose
    // faces are all structured grids.
    #[test]
    fn a_cube_of_structured_grids() {
        let mut case = case(cube(), 0.2);
        with_quads(&mut case, &[0, 1, 2, 3, 4, 5]);
        let (result, check) = case.run();
        assert!(check.required_hold(), "{check:?}");
        // 5 by 5 cells on each face, no triangle but the halves.
        assert_eq!(check.triangles, 0);
        let quads = check.quads.as_ref().unwrap();
        assert_eq!(quads.quads, 6 * 25);
        assert_eq!(result.mesh.triangles.len(), 2 * 6 * 25);
        assert_eq!(quads.not_convex, 0);
        assert!((quads.min_scaled_jacobian - 1.0).abs() < 1e-9, "{quads:?}");
        assert!((quads.min_condition - 1.0).abs() < 1e-9, "{quads:?}");
        assert!(quads.max_warp_deg < 1e-6, "{quads:?}");
        assert_eq!(quads.regular_points, 1.0);
        assert_eq!((quads.min_degree, quads.max_degree), (4, 4));
        // (m + 1)(n + 1) points on every face, shared along the edges:
        // 6 * 16 inside, 12 * 4 on the edges, 8 corners.
        assert_eq!(check.points, 6 * 16 + 12 * 4 + 8);
        assert!(check.deviation < 1e-12, "{check:?}");
        let faces = result.faces();
        assert_eq!(faces.len(), 150);
        assert!(faces.iter().all(|f| matches!(f, Face::Quad(_))));
        // R6 and P6: the same again, with one thread and with many.
        let again = |threads: usize| {
            let options = SurfaceOptions {
                threads,
                ..case.options.clone()
            };
            generate_surface(&case.mesh, &case.graph, &case.grid, &options).unwrap()
        };
        assert_eq!(result, again(1));
        assert_eq!(result, again(4));
    }

    // quad-surface-meshing 11 (required): patches made in different ways meet at
    // the same grid points (P1, P5).
    #[test]
    fn quadrilaterals_and_triangles_meet_on_the_ridges() {
        let mut case = case(cube(), 0.2);
        with_quads(&mut case, &[0, 2, 4]);
        let (result, check) = case.run();
        assert!(check.required_hold(), "{check:?}");
        assert_eq!(check.quads.as_ref().unwrap().quads, 3 * 25);
        assert!(check.triangles > 0);
        assert!(check.min_angle_deg >= 20.0, "{check:?}");
        let mut patches: Vec<u32> = result.face_patches(&result.faces());
        patches.sort_unstable();
        patches.dedup();
        assert_eq!(patches, [0, 1, 2, 3, 4, 5]);
    }

    // The volume mesh of a surface with quadrilaterals takes their
    // triangles, and has the properties it must have.
    #[test]
    fn the_volume_mesh_of_a_surface_with_quadrilaterals() {
        use crate::volume::{VolumeOptions, check_volume, fill};
        let mut case = case(cube(), 0.25);
        with_quads(&mut case, &[0, 1, 2, 3, 4, 5]);
        let (result, _) = case.run();
        let options = VolumeOptions::default();
        let volume = fill(&result.mesh, &options).unwrap();
        let check = check_volume(&result.mesh, &volume, &options);
        assert!(check.required_hold(), "{check:?}");
    }

    // quad-surface-meshing 11 (required): a curved patch with four sides, here an
    // open quarter of a cylinder whose borders are its ridges.
    #[test]
    fn a_quarter_of_a_cylinder() {
        let k = 12;
        let mut mesh = TriMesh::default();
        for j in 0..=k {
            for i in 0..=k {
                let angle = f64::from(i) / f64::from(k) * std::f64::consts::FRAC_PI_2;
                mesh.points
                    .push([angle.cos(), angle.sin(), f64::from(j) / f64::from(k)]);
            }
        }
        let at = |i: u32, j: u32| j * (k + 1) + i;
        for j in 0..k {
            for i in 0..k {
                mesh.triangles
                    .push([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                mesh.triangles
                    .push([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        let mut case = case(mesh, 0.1);
        assert_eq!(case.graph.patches.len(), 1);
        with_quads(&mut case, &[0]);
        let (result, check) = case.run();
        assert!(check.required_hold(), "{check:?}");
        let quads = check.quads.unwrap();
        // The arc is π/2 long, 16 segments of about 0.1; the height 10.
        assert_eq!(quads.quads, 16 * 10);
        assert_eq!(quads.not_convex, 0);
        assert!(quads.min_scaled_jacobian > 0.99, "{quads:?}");
        assert_eq!(quads.regular_points, 1.0);
        for p in &result.mesh.points {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            // The arcs at the ends are curves through their points, which
            // follow the circle to a part in a thousand million.
            assert!(r > 0.995 && r <= 1.0 + 1e-9, "{p:?}");
        }
    }

    // quad-surface-meshing 5.2, P2 (required): a patch that does not meet the
    // conditions gets no mesh, and the message says why and what would do.
    #[test]
    fn patches_that_cannot_be_structured_grids_are_told_of() {
        let mesh = cube();
        let mut ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let rule = crate::spacing::RidgeRule {
            segments: Some(3),
            ..Default::default()
        };
        ridges.set_rule(0, rule);
        let grid = distribute_points(&mesh, &ridges, 0.2).unwrap();
        let graph = ridges.graph(&mesh);
        let quads = |patches: &[usize]| SurfaceOptions {
            patch_method: (0..graph.patches.len())
                .map(|p| {
                    if patches.contains(&p) {
                        PatchMethod::StructuredQuads
                    } else {
                        PatchMethod::Triangles
                    }
                })
                .collect(),
            ..SurfaceOptions::new(0.2)
        };
        let id = graph.ridges[0].id;
        let unequal: Vec<usize> = graph.ridges[0]
            .patches
            .iter()
            .map(|&p| p as usize)
            .collect();
        let error = generate_surface(&mesh, &graph, &grid, &quads(&unequal))
            .unwrap_err()
            .to_string();
        for patch in &unequal {
            assert!(error.contains(&format!("patch {patch} cannot")), "{error}");
        }
        // Ridge 0 has 3 segments, the ridges opposite it 5; which of the
        // two a message names first depends on where the grid starts.
        assert!(
            error.contains(&format!("ridge {id} has 3 segments")),
            "{error}"
        );
        assert!(
            error.contains("give both the same number, for example 3 or 5")
                || error.contains("give both the same number, for example 5 or 3"),
            "{error}"
        );
        // The same reasons without generating, and none for the others.
        let obstacles = structured_grid_obstacles(&mesh, &graph, &grid).unwrap();
        for (patch, obstacle) in obstacles.iter().enumerate() {
            assert_eq!(obstacle.is_some(), unequal.contains(&patch), "{patch}");
            if let Some(reason) = obstacle {
                assert!(
                    error.contains(&format!(
                        "patch {patch} cannot be a structured grid: {reason}"
                    )),
                    "{reason}"
                );
            }
        }
        // The other faces are fine.
        let others: Vec<usize> = (0..6).filter(|p| !unequal.contains(p)).collect();
        assert!(generate_surface(&mesh, &graph, &grid, &quads(&others)).is_ok());
    }
}
