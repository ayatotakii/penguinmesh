//! The model being worked on: a project of parts, their ridges and what
//! follows from them. All changes go through the core; nothing here
//! depends on egui.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use penguinmesh_core::TriMesh;
use penguinmesh_core::bvh::Bvh;
use penguinmesh_core::cap::{Border, borders};
use penguinmesh_core::io::vtk::VtkEncoding;
use penguinmesh_core::io::write_surface;
use penguinmesh_core::io::write_volume;
use penguinmesh_core::knife::{Beside, Cut};
use penguinmesh_core::link::{LinkSame, RidgeLink};
use penguinmesh_core::project::{
    Assembly, CutPart, PartSurface, Project, SavedView, Source, is_project_path,
};
use penguinmesh_core::region::{RegionShape, SizeRegion};
use penguinmesh_core::report::{SurfaceReport, inspect_surface};
use penguinmesh_core::ridge::{
    Edge, EdgeNet, PathCost, PathSearch, RidgeGraph, RidgeOptions, RidgeReport, RidgeSet,
    describe_ridges,
};
use penguinmesh_core::score::{
    Glance, Place, Scored, Sight, score_seen, score_through_within, score_within,
};
use penguinmesh_core::spacing::{
    PointsReport, RidgePoints, RidgeRule, describe_points, distribute_points,
    distribute_points_keeping,
};

use penguinmesh_core::topology::connected_faces;
use penguinmesh_core::transform::Transform;

use penguinmesh_core::surface::{
    LayerPreview, LayerSetting, PatchCorner, PatchMethod, Progress, RidgeLayers, RidgeSide,
    SurfaceCheck, SurfaceMesh, SurfaceOptions, check_surface, grid_points_on_curves, layer_preview,
    meeting_layers, meeting_layers_of, patch_corners, ridge_sides, structured_grid_obstacles,
};

use penguinmesh_core::volume::delaunay::neighbors_of;

/// Faces of layers: the patch each lies on, and its corners.
pub type LayerFaces = Vec<(u32, Vec<[f64; 3]>)>;
use penguinmesh_core::volume::{
    Joining, Layers, MissingBand, OuterBox, VolumeCheck, VolumeMesh, VolumeOptions, VolumeProgress,
};

use crate::action::{Action, Spot};
use crate::background::{Poll, Running, start};
use crate::clip::{Bounds, Clip, Plane, bounds_of};
use crate::journal::Journal;
use crate::scene::Scene;
use crate::tasks::{GenerateSurface, GenerateVolume, ImproveVolume, MakeLayers, Problem};

/// A generated surface mesh with its measurements and its picture.
pub struct Generated {
    pub surface: SurfaceMesh,
    pub check: SurfaceCheck,
    pub scene: Scene,
    /// What the mesh was made from (`Project::surface_recipe`): it is
    /// saved with the mesh, and tells on opening whether the mesh is
    /// still that of the project (ADR 0016).
    made_from: String,
    /// The sizes it was made with: other sizes leave it out of date.
    made_with: SurfaceSizes,
}

/// The settings of the surface mesh generation besides the parts and the
/// ridges.
#[derive(Clone, Copy, PartialEq)]
struct SurfaceSizes {
    max_size: f64,
    growth: f64,
    quad_threshold: f64,
}

/// The settings of the filling that a volume mesh is made with, besides
/// the surface mesh and its layers: other ones leave it out of date. The
/// quality improvement is not among them: it says how hard the filling
/// tries, not what is filled, and it can be applied again to the mesh as
/// it is.
#[derive(Clone, PartialEq)]
struct FillSizes {
    max_size: Option<f64>,
    growth: f64,
    /// With cubes inside, how those beside smaller ones are divided.
    cubes: Option<Joining>,
    /// The size regions.
    regions: Vec<SizeRegion>,
    /// The outer box, which counts with cubes inside alone.
    outer_box: Option<OuterBox>,
}

/// A generated volume mesh with its measurements and its picture.
pub struct GeneratedVolume {
    pub mesh: VolumeMesh,
    pub check: VolumeCheck,
    /// The tetrahedron across every face, for cutting the mesh open.
    neighbors: Vec<[u32; 4]>,
    pub scene: Scene,
    /// The settings it was made with; the quality improvement applied
    /// again takes its target sizes from them.
    made_with: FillSizes,
}

/// The volume layers as the settings make them from the
/// generated surface mesh, before the rest is filled (theory: layers 8.1).
pub struct GeneratedLayers {
    pub layers: Layers,
    /// The cells of every part that has some, in the order of the parts.
    pub parts: Vec<PartLayers>,
    /// The least scaled Jacobian of the cells.
    pub min_scaled_jacobian: Option<f64>,
    /// Where the layers could not be made as they are set, in words.
    pub defects: Vec<String>,
    /// The edges that show where: of the ridges that need layers along
    /// them, of the open sides, and of the faces that cut each other.
    pub defect_lines: Vec<[[f64; 3]; 2]>,
    /// The points without a growth curve.
    pub defect_points: Vec<[f64; 3]>,
}

/// Layers being made in the background. Dropping it stops the making.
type LayersJob = Running<MakeLayers>;

/// The volume layers on the patches of one part.
pub struct PartLayers {
    /// The name of the part, which tells how they are shown (see
    /// [`Document::layer_view`]).
    pub name: String,
    pub prisms: usize,
    pub hexahedra: usize,
    /// The cells alone, for their picture.
    cells: VolumeMesh,
    /// The box around them.
    bounds: Bounds,
}

/// How the layers of a part are shown in the Volume step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerView {
    pub shown: bool,
    /// Whether they are cut open at `clip`, or drawn whole.
    pub clipped: bool,
    pub clip: Clip,
}

/// What a plane cuts open for looking inside.
#[derive(Debug, Clone, PartialEq)]
pub enum ClipTarget {
    VolumeMesh,
    /// The layers of the part of this name.
    Layers(String),
}

/// The pictures of the Volume step before the rest is filled.
struct LayerPictures {
    /// The surface mesh, whole.
    surface: Scene,
    /// The faces of the surface mesh that are drawn: the cells on them
    /// leave them to it.
    on_surface: std::collections::HashSet<[u32; 4]>,
    /// For every part with layers, its cells as they are drawn on the
    /// surface mesh and as they are drawn alone, if they are shown.
    parts: Vec<Option<[Scene; 2]>>,
}

/// The message for a computation that stopped without a result.
fn stopped(what: &str, why: Option<String>) -> String {
    match why {
        Some(why) if !why.is_empty() => format!("{what} stopped: {why}"),
        _ => format!("{what} stopped"),
    }
}

/// The plane things are cut open at until it is moved: it faces the view
/// as it is when a model is opened.
fn first_clip() -> Clip {
    Clip::across(1, 0.5).flipped()
}

/// A volume mesh being generated in the background. Dropping it stops
/// the generation.
struct VolumeJob {
    running: VolumeRunning,
    made_with: FillSizes,
}

/// Whether the volume mesh is made new, or the one there is improved
/// again.
enum VolumeRunning {
    Generating(Running<GenerateVolume>),
    Improving(Running<ImproveVolume>),
}

/// Sides of ridges, and the layers that new layers on them would meet.
type MetLayers = (Vec<(usize, RidgeSide)>, Option<LayerSetting>);

/// A surface mesh being generated in the background. Dropping it stops
/// the generation.
struct Job {
    /// An error is told in words when it arrives, with the patches named
    /// by the parts as they are then.
    running: Running<GenerateSurface>,
    /// What the mesh is being made from (`Project::surface_recipe`).
    made_from: String,
    made_with: SurfaceSizes,
}

/// What the user edits, and what undo restores.
#[derive(Clone)]
struct State {
    /// The parts with their ridges. The segment size is always set.
    project: Project,
    /// The surface of every part, in the order of the parts. Surfaces are
    /// shared between states: undo does not read files again.
    surfaces: Vec<Arc<PartSurface>>,
}

impl PartialEq for State {
    fn eq(&self, other: &Self) -> bool {
        self.project == other.project && same_surfaces(&self.surfaces, &other.surfaces)
    }
}

/// Whether two states make the same surface mesh: whether they differ in
/// nothing but the volume layers on the patches.
fn same_for_surface(a: &State, b: &State) -> bool {
    let without = |state: &State| {
        let mut project = state.project.without_volume_layers();
        project.size_regions.clear();
        project.volume_outer_box = None;
        project
    };
    same_surfaces(&a.surfaces, &b.surfaces) && without(a) == without(b)
}

/// What [`Document::close_borders`] did: how many borders it closed, the
/// name of the part it added, and the names of the parts whose faces it
/// turned over, in quotes.
struct ClosedBorders {
    borders: usize,
    cap: String,
    turned: Vec<String>,
}

/// Whether two states differ in nothing but the size regions, the outer
/// box and the names of the boundary on patches: what nothing that is
/// drawn or made from the parts depends on.
fn same_but_regions(a: &State, b: &State) -> bool {
    let mut with_them = a.clone();
    with_them.project.size_regions = b.project.size_regions.clone();
    with_them.project.volume_outer_box = b.project.volume_outer_box;
    if with_them.project.parts.len() == b.project.parts.len() {
        for (part, theirs) in with_them.project.parts.iter_mut().zip(&b.project.parts) {
            part.patch_boundaries = theirs.patch_boundaries.clone();
        }
    }
    with_them == *b
}

fn same_surfaces(a: &[Arc<PartSurface>], b: &[Arc<PartSurface>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| Arc::ptr_eq(x, y))
}

/// The name of a way to make the faces of a patch, as the window names
/// it.
pub fn method_label(method: PatchMethod) -> &'static str {
    match method {
        PatchMethod::Triangles => "Triangles",
        PatchMethod::StructuredQuads => "Quad grid",
        PatchMethod::QuadDominant => "Quad dominant",
        PatchMethod::Keep => "Keep",
    }
}

/// The faintest a part can be drawn; hiding it is for less.
pub const MIN_OPACITY: f64 = 0.05;

/// Smallest and largest growth ratio along a ridge that can be set.
pub const RATIO_RANGE: std::ops::RangeInclusive<f64> = 0.02..=50.0;

pub struct Document {
    /// Where the project was opened from or last saved to.
    pub path: Option<PathBuf>,
    /// The surfaces of all parts side by side, with their ridges.
    assembly: Assembly,
    /// The surfaces `assembly` was made from, and how they were placed.
    built: Vec<Arc<PartSurface>>,
    built_transforms: Vec<Transform>,
    pub report: SurfaceReport,
    /// The borders of the surface of all parts (see
    /// [`penguinmesh_core::cap::borders`]).
    borders: Vec<Border>,
    /// Angle used by the next automatic detection.
    pub feature_angle: f64,
    /// Detection splits ridges where they turn by more than this angle, and
    /// ridges left end to end by a deletion are joined if they turn by less.
    pub corner_angle: f64,
    state: State,
    pub graph: RidgeGraph,
    pub info: RidgeReport,
    /// Grid points on the ridges, one entry per ridge.
    pub grid: Vec<RidgePoints>,
    /// For every ridge, whether its grid points are its own points because
    /// a patch beside it is kept as it is.
    pub ridge_kept: Vec<bool>,
    /// The grid points as the surface mesh will have them: with the heights
    /// of layers where layers end against ridges (theory: layers 6.2).
    pub layered_grid: Vec<RidgePoints>,
    /// Why the ridges of the project broke the rules when it was opened,
    /// if they did.
    pub ridge_problem: Option<String>,
    /// Why the layers as they are set cannot be made, if they cannot.
    pub layer_problem: Option<String>,
    /// The layers as the surface mesh will make them, before it is made
    /// (without its grid, which is `layered_grid`).
    pub layer_preview: LayerPreview,
    /// The faces of the layers that do not fit the layers they meet, each
    /// ridge's as they would be without the others: drawn in red, so that
    /// it is seen where layers are set while they are put right.
    pub layer_unfit: LayerFaces,
    /// The corners of patches where the layers along ridges end, with
    /// how they end there (layers 6.2).
    pub patch_corners: Vec<PatchCorner>,
    /// For every ridge, the patch on its left and on its right.
    pub ridge_sides: Vec<[Option<u32>; 2]>,
    pub grid_info: PointsReport,
    /// For every patch, why it cannot be a structured grid with the
    /// ridges and grid points as they are; found when first asked for.
    grid_obstacles: std::cell::OnceCell<Vec<Option<String>>>,
    /// The answer of [`Document::layers_to_meet`] for the sides it was
    /// last asked for, as long as nothing changes.
    met_layers: std::cell::RefCell<Option<MetLayers>>,
    pub scene: Scene,
    /// Increases whenever `scene` changes, so the view knows when to upload it.
    pub scene_version: u64,
    net: EdgeNet,
    /// Paths from the point the pointer's path last started at, by the
    /// cost last asked for.
    search: Option<PathSearch>,
    /// The opacity of the part of each patch, 0 for a hidden part.
    patch_opacity: Vec<f32>,
    /// Patches whose faces are not drawn in the surface mesh, each by its
    /// part and a triangle of the part's own surface, as patch settings
    /// are kept (ADR 0011). It is only how the mesh is looked at: it is not
    /// saved, written to the log or undone.
    hidden_patches: BTreeSet<(usize, u32)>,
    /// The part of each patch.
    patch_part: Vec<usize>,
    /// How many ridges lie on each part, as the outliner lists them.
    pub ridges_of_part: Vec<usize>,
    /// The segment length every ridge follows unless it has a rule of its
    /// own: the size of the project, or the mesh size of its part.
    ridge_targets: Vec<f64>,
    /// Largest edge length inside the faces of the surface mesh.
    pub surface_max_size: f64,
    /// How fast the edge length of the surface mesh may grow away from
    /// the ridges.
    pub surface_growth: f64,
    /// The least angle quality of a quadrilateral in quad-dominant patches.
    pub quad_threshold: f64,
    /// The surface mesh generated from the current ridges, if any. It is
    /// dropped when the ridges or their division change.
    pub generated: Option<Generated>,
    job: Option<Job>,
    /// Largest edge length inside the volume mesh; `None` takes the largest
    /// spacing of the surface mesh.
    pub volume_max_size: Option<f64>,
    /// How fast the edge length of the volume mesh may grow away from the
    /// surface.
    pub volume_growth: f64,
    /// Whether the inside of the volume mesh is made of cubes of several
    /// sizes.
    pub volume_cubes: bool,
    /// How the cubes beside smaller ones are divided.
    pub volume_joining: Joining,
    /// The quality improvement of the volume mesh treats the tetrahedra
    /// with a dihedral angle below this many degrees, or above 180 less it
    /// (theory: volume meshing 6.2).
    pub volume_improve_angle: f64,
    /// The most rounds of the quality improvement.
    pub volume_improve_rounds: usize,
    /// The volume mesh made from the generated surface mesh, if any. It is
    /// dropped with the surface mesh.
    pub volume: Option<GeneratedVolume>,
    volume_job: Option<VolumeJob>,
    /// The volume layers as they are set now, made whenever
    /// their settings or the surface mesh change. While new ones are being
    /// made, the ones before stay to look at.
    pub layers: Option<GeneratedLayers>,
    /// Why no layers can be made as they are set, if none can.
    pub layers_problem: Option<String>,
    layers_job: Option<LayersJob>,
    /// Whether the volume layers were made, or are being made, into what
    /// lies outside the parts: with cubes in an outer box.
    layers_outside: bool,
    /// The outer box that was taken away last: one that is asked for
    /// again starts as it.
    outer_box_before: Option<OuterBox>,
    /// The surface mesh, whole, with the volume layers on it,
    /// which are cut open as the volume mesh is: what the Volume step
    /// shows before the rest is filled.
    cut_surface: Option<Scene>,
    /// The volume layers alone, cut open.
    layer_cells: Option<Scene>,
    /// What those two are put together from.
    layer_pictures: Option<LayerPictures>,
    /// How the layers of the parts are shown, by the names of the parts.
    layer_views: BTreeMap<String, LayerView>,
    /// The surface mesh was made from ridges or sizes that have changed
    /// since. It stays to look at, but nothing is made from it.
    surface_stale: bool,
    /// The volume mesh was made from a surface mesh that is gone or out of
    /// date, or from sizes that have changed since.
    volume_stale: bool,
    /// Where the volume mesh is cut open.
    cut: Clip,
    /// How much the cells of the volume mesh and of the layers hide what
    /// lies behind them: 1 hides everything.
    cell_opacity: f64,
    /// The view the project was saved with, and the view to save it with.
    pub view: Option<SavedView>,
    /// Where what is done is written down (ADR 0010).
    pub journal: Journal,
    undo: Vec<Step>,
    redo: Vec<Step>,
    /// What the last edit changed, if it was a setting that is dragged:
    /// further changes of the same setting join it as one undo step.
    dragging: Option<Setting>,
    /// The name of what is being done, for the undo step it makes: set
    /// when the action is written to the log.
    doing: Option<String>,
    /// The project as it was opened or last saved, and the sizes of the
    /// meshes with it: what tells whether there are changes to save.
    saved: (State, MeshSizes),
}

/// A step that Undo takes back, or Redo does again: the state on the
/// other side of it, and what was done, in words.
struct Step {
    state: State,
    name: String,
}

/// The settings of the meshes that are saved with the project, besides
/// the state that undo restores.
#[derive(Clone, Copy, PartialEq)]
struct MeshSizes {
    surface_max_size: f64,
    surface_growth: f64,
    quad_threshold: f64,
    volume_max_size: Option<f64>,
    volume_growth: f64,
    volume_cubes: bool,
    volume_joining: Joining,
    volume_improve_angle: f64,
    volume_improve_rounds: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Setting {
    Size,
    Rule,
    /// The layers along ridges.
    Layers,
    /// The volume layers on patches.
    PatchLayers,
    /// The fans along ridges.
    Fans,
    /// Where a part is placed.
    Transform(usize),
    /// The dimensions of a box or sphere.
    Shape(usize),
    /// The shape and the size of a size region.
    Region(usize),
    /// The outer box.
    OuterBox,
}

impl Document {
    /// Open a project file, or a surface file as a new project of one part
    /// whose ridges are detected with the default angles.
    pub fn open(path: &Path) -> Result<Self, String> {
        let context = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        if is_project_path(path) {
            let project = Project::read(path).map_err(|e| context(&e))?;
            let surfaces = project.surfaces(path).map_err(|e| context(&e))?;
            // Ridges that break the rules are opened all the same, to be
            // put right here.
            let problem = project.check_ridges(&surfaces).err();
            let mut document = Self::from_project(project, surfaces, Some(path.to_path_buf()))?;
            document.ridge_problem = problem.map(|e| e.to_string());
            if document.ridge_problem.is_none() {
                document.take_saved_surface(path);
            }
            Ok(document)
        } else {
            let file = penguinmesh_core::files::absolute(path).map_err(|e| context(&e))?;
            // The error of a surface that cannot be read names its file.
            let surface = PartSurface::read(&file).map_err(|e| e.to_string())?;
            // The file is read once: the project keeps the surface.
            let source = Source::Imported { id: 0, from: file };
            // No ridges are made for a surface that is opened: a large
            // surface in a poor state would get a great many of no use.
            // Detect makes them.
            let mut project = Project::new();
            project
                .add(None, source, &surface.mesh, RidgeSet::default())
                .map_err(|e| context(&e))?;
            Self::from_project(project, vec![surface], None)
        }
    }

    /// A project without parts, which is in no file yet.
    pub fn empty() -> Result<Self, String> {
        Self::from_project(Project::new(), Vec::new(), None)
    }

    /// A surface file opened, with the ridges that Detect finds on it, as
    /// a document that nothing was done in yet.
    #[cfg(test)]
    pub(crate) fn open_detected(path: &Path) -> Self {
        let mut opened = Self::open(path).unwrap();
        // A surface that is opened has no ridges.
        assert!(opened.graph.ridges.is_empty());
        opened.detect();
        let surfaces = opened.state.surfaces.iter();
        let surfaces = surfaces.map(|surface| (**surface).clone()).collect();
        Self::from_project(opened.state.project.clone(), surfaces, None).unwrap()
    }

    fn from_project(
        mut project: Project,
        surfaces: Vec<PartSurface>,
        path: Option<PathBuf>,
    ) -> Result<Self, String> {
        let surfaces: Vec<Arc<PartSurface>> = surfaces.into_iter().map(Arc::new).collect();
        let assembly = project.assemble(&surfaces);
        let size = match project.segment_size {
            Some(size) => size,
            None => default_size(radius(&assembly.mesh)),
        };
        project.segment_size = Some(size);
        let document_max_size = project.surface_max_size.unwrap_or(size);
        // The view is not part of what undo restores.
        let view = project.view.take();
        let volume_max_size = project.volume_max_size;
        let volume_cubes = project.volume_cubes;
        let volume_joining = project.volume_joining;
        let volume_growth = project
            .volume_growth
            .unwrap_or(SurfaceOptions::DEFAULT_GRADATION);
        let volume_improve_angle = project
            .volume_improve_angle
            .unwrap_or(VolumeOptions::DEFAULT_IMPROVE_ANGLE);
        let volume_improve_rounds = project
            .volume_improve_rounds
            .unwrap_or(VolumeOptions::DEFAULT_IMPROVE_ROUNDS);
        let document_growth = project
            .surface_growth
            .unwrap_or(SurfaceOptions::DEFAULT_GRADATION);
        let quad_threshold = project
            .quad_threshold
            .unwrap_or(SurfaceOptions::DEFAULT_QUAD_THRESHOLD);
        let options = RidgeOptions::default();
        let mut document = Document {
            path,
            report: inspect_surface(&assembly.mesh, options.feature_angle_deg),
            borders: borders(&assembly.mesh),
            feature_angle: options.feature_angle_deg,
            corner_angle: options.corner_angle_deg,
            graph: RidgeGraph::default(),
            info: RidgeReport::default(),
            grid: Vec::new(),
            ridge_kept: Vec::new(),
            layered_grid: Vec::new(),
            ridge_problem: None,
            layer_problem: None,
            layer_preview: LayerPreview::default(),
            layer_unfit: Vec::new(),
            patch_corners: Vec::new(),
            ridge_sides: Vec::new(),
            grid_info: PointsReport::default(),
            grid_obstacles: std::cell::OnceCell::new(),
            met_layers: std::cell::RefCell::new(None),
            scene: Scene::new(&TriMesh::default(), &RidgeGraph::default(), Vec::new()),
            scene_version: 0,
            net: EdgeNet::new(&assembly.mesh),
            search: None,
            patch_opacity: Vec::new(),
            hidden_patches: BTreeSet::new(),
            patch_part: Vec::new(),
            ridges_of_part: Vec::new(),
            ridge_targets: Vec::new(),
            built: surfaces.clone(),
            built_transforms: project.parts.iter().map(|part| part.transform).collect(),
            assembly,
            state: State { project, surfaces },
            surface_max_size: document_max_size,
            surface_growth: document_growth,
            quad_threshold,
            generated: None,
            job: None,
            volume_max_size,
            volume_growth,
            volume_cubes,
            volume_joining,
            volume_improve_angle,
            volume_improve_rounds,
            volume: None,
            volume_job: None,
            layers: None,
            layers_problem: None,
            layers_job: None,
            layers_outside: false,
            outer_box_before: None,
            cut_surface: None,
            layer_cells: None,
            layer_pictures: None,
            layer_views: BTreeMap::new(),
            surface_stale: false,
            volume_stale: false,
            view,
            journal: Journal::off(),
            cut: first_clip(),
            cell_opacity: 1.0,
            undo: Vec::new(),
            redo: Vec::new(),
            dragging: None,
            doing: None,
            saved: (
                State {
                    project: Project::new(),
                    surfaces: Vec::new(),
                },
                MeshSizes {
                    surface_max_size: document_max_size,
                    surface_growth: document_growth,
                    quad_threshold,
                    volume_max_size,
                    volume_growth,
                    volume_cubes,
                    volume_joining,
                    volume_improve_angle,
                    volume_improve_rounds,
                },
            ),
        };
        document.saved.0 = document.state.clone();
        // The segment size is checked here once; later it is checked wherever it is set.
        distribute_points(&document.assembly.mesh, &document.assembly.ridges, size)
            .map_err(|e| e.to_string())?;
        document.rebuild();
        Ok(document)
    }

    /// The surfaces of all parts side by side.
    pub fn mesh(&self) -> &TriMesh {
        &self.assembly.mesh
    }

    pub fn project(&self) -> &Project {
        &self.state.project
    }

    /// The ridges of all parts, in the order of `graph.ridges`.
    fn ridges(&self) -> &RidgeSet {
        &self.assembly.ridges
    }

    /// Recompute everything that follows from the parts and the ridges.
    fn rebuild(&mut self) {
        self.assembly = self.state.project.assemble(&self.state.surfaces);
        let transforms: Vec<Transform> = self
            .state
            .project
            .parts
            .iter()
            .map(|part| part.transform)
            .collect();
        let same = same_surfaces(&self.built, &self.state.surfaces);
        if !same {
            // The triangles of the parts may be numbered again.
            self.hidden_patches.clear();
        }
        if !same || self.built_transforms != transforms {
            let mesh = &self.assembly.mesh;
            self.net = EdgeNet::new(mesh);
            self.search = None;
            self.report = inspect_surface(mesh, self.feature_angle);
            self.borders = borders(mesh);
            self.built = self.state.surfaces.clone();
            self.built_transforms = transforms;
        }
        let (mesh, ridges, size) = (
            &self.assembly.mesh,
            &self.assembly.ridges,
            self.segment_size(),
        );
        self.graph = self.assembly.graph(ridges);
        self.info = describe_ridges(mesh, &self.graph);
        self.assembly.describe_patches(&self.graph, &mut self.info);
        // The part of every patch, from one of its triangles.
        let mut patch_part = vec![usize::MAX; self.graph.patches.len()];
        for (t, &patch) in self.graph.triangle_patch.iter().enumerate() {
            if patch_part[patch as usize] == usize::MAX {
                patch_part[patch as usize] =
                    self.assembly.part_of_triangle(t).unwrap_or(usize::MAX);
            }
        }
        self.patch_part = patch_part;
        let mut ridges_of_part = vec![0; self.state.project.parts.len()];
        for ridge in &self.graph.ridges {
            if let Some(part) = self.assembly.part_of_line(&ridge.points) {
                ridges_of_part[part] += 1;
            }
        }
        self.ridges_of_part = ridges_of_part;
        let sizes = self.assembly.ridge_sizes(ridges, size);
        self.ridge_targets = sizes.clone();
        self.ridge_kept = self.assembly.ridges_kept(&self.graph);
        self.grid = distribute_points_keeping(mesh, ridges, &sizes, &self.ridge_kept)
            .expect("the sizes are checked wherever they are set");
        self.grid_info = describe_points(mesh, ridges, size, &self.grid);
        self.grid_obstacles = std::cell::OnceCell::new();
        self.met_layers = std::cell::RefCell::new(None);
        self.ridge_sides = ridge_sides(mesh, &self.graph);
        let options = self.surface_options();
        let layered = layer_preview(mesh, &self.graph, &self.grid, &options);
        self.patch_corners = patch_corners(mesh, &self.graph, &options);
        self.layer_unfit = Vec::new();
        (self.layered_grid, self.layer_preview, self.layer_problem) = match layered {
            Ok(mut preview) => (std::mem::take(&mut preview.grid), preview, None),
            Err(e) => {
                let (preview, unfit) = self.preview_apart(&options);
                self.layer_unfit = unfit;
                (self.grid.clone(), preview, Some(e.to_string()))
            }
        };
        // A surface mesh belongs to the ridges it was made from, and a
        // volume mesh to its surface mesh: from now on they are out of
        // date. What is being generated is given up.
        self.surface_stale = self.generated.is_some();
        self.volume_stale = self.volume.is_some();
        self.job = None;
        self.volume_job = None;
        // The volume layers stand on the surface mesh.
        self.layers = None;
        self.layers_problem = None;
        self.layers_job = None;
        self.rebuild_scene();
    }

    /// The layers drawn while some of them do not fit the layers they meet
    /// at the end of a ridge (layers 6.2). The sides of ridges with such
    /// layers are left out, and the others are drawn as they will be made;
    /// returns with them the faces of the layers of every side left out, as
    /// they would be without the others.
    fn preview_apart(&self, options: &SurfaceOptions) -> (LayerPreview, LayerFaces) {
        let mesh = &self.assembly.mesh;
        let count = options.layers.len();
        // The ridges with a side whose layers differ from layers they meet
        // in their first height or growth. Where that cannot be told, all.
        let differs = |ridge: usize, side: RidgeSide| -> bool {
            let Some(own) = options.layers[ridge].side(side) else {
                return false;
            };
            match meeting_layers(mesh, &self.graph, options, (ridge, side)) {
                Ok(met) => met.iter().any(|&(other, side)| {
                    options.layers[other].side(side).is_some_and(|other| {
                        other.first_height != own.first_height || other.growth != own.growth
                    })
                }),
                Err(_) => true,
            }
        };
        // By side: the layers on the other side of such a ridge may fit.
        let unfit: Vec<[bool; 2]> = (0..count)
            .map(|ridge| RidgeSide::BOTH.map(|side| differs(ridge, side)))
            .collect();
        let only = |keep: &dyn Fn(usize, RidgeSide) -> bool| {
            let mut some = options.clone();
            for (ridge, layers) in some.layers.iter_mut().enumerate() {
                for side in RidgeSide::BOTH {
                    if !keep(ridge, side) {
                        layers.set(side, None);
                    }
                }
            }
            layer_preview(mesh, &self.graph, &self.grid, &some).ok()
        };
        // The layers that fit, together; if they cannot be made either,
        // those of every side are drawn alone.
        let together = only(&|ridge, side| !unfit[ridge][side.index()]);
        // The sides left out, in lots with the same first height and
        // growth: those of a lot fit each other, and are drawn together,
        // so that layers around a closed line of ridges stay whole. A lot
        // that cannot be made so is drawn side by side.
        let mut lots: BTreeMap<(u64, u64), Vec<(usize, RidgeSide)>> = BTreeMap::new();
        for ridge in 0..count {
            for side in RidgeSide::BOTH {
                let apart = together.is_none() || unfit[ridge][side.index()];
                if let Some(setting) = options.layers[ridge].side(side).filter(|_| apart) {
                    let key = (setting.first_height.to_bits(), setting.growth.to_bits());
                    lots.entry(key).or_default().push((ridge, side));
                }
            }
        }
        let mut faces = Vec::new();
        for lot in lots.values() {
            match only(&|ridge, side| lot.contains(&(ridge, side))) {
                Some(preview) => faces.extend(preview.faces),
                None => {
                    for &one in lot {
                        if let Some(preview) = only(&|ridge, side| (ridge, side) == one) {
                            faces.extend(preview.faces);
                        }
                    }
                }
            }
        }
        let mut preview = together.unwrap_or_default();
        preview.grid = Vec::new();
        (preview, faces)
    }

    /// Make the pictures again, for instance after a part was hidden.
    fn rebuild_scene(&mut self) {
        let mesh = &self.assembly.mesh;
        let mut opacity = vec![1.0f32; mesh.points.len()];
        let mut patch_opacity = vec![1.0f32; self.graph.patches.len()];
        let parts = self.state.project.parts.iter();
        // A point at which parts are joined is drawn with the part that is
        // seen best.
        let mut done = vec![false; mesh.points.len()];
        let mut face_opacity = vec![1.0f32; mesh.triangles.len()];
        for ((part, points), triangles) in parts
            .zip(&self.assembly.points)
            .zip(&self.assembly.triangles)
        {
            let a = if part.visible {
                part.opacity as f32
            } else {
                0.0
            };
            for &point in points {
                let (point, done) = (&mut opacity[point as usize], &mut done[point as usize]);
                *point = if *done { point.max(a) } else { a };
                *done = true;
            }
            for t in triangles.clone() {
                patch_opacity[self.graph.triangle_patch[t] as usize] = a;
            }
            face_opacity[triangles.clone()].fill(a);
        }
        self.scene = Scene::with_quads(
            mesh,
            &self.assembly.quads,
            &self.graph,
            opacity,
            face_opacity,
        );
        // The grid points are drawn where the mesh will have them: those of
        // curved ridges on their curves, off the lines of the ridges.
        let places = grid_points_on_curves(
            &self.assembly.mesh,
            &self.graph,
            &self.layered_grid,
            &self.surface_options(),
        );
        self.scene.set_grid(&self.graph, &places);
        self.scene
            .set_layers(&self.layer_preview.faces, &self.layer_unfit, &patch_opacity);
        self.patch_opacity = patch_opacity;
        let scene = self
            .generated
            .as_ref()
            .map(|g| self.surface_scene(&g.surface));
        if let (Some(generated), Some(scene)) = (&mut self.generated, scene) {
            generated.scene = scene;
        }
        self.redraw_layers();
        self.scene_version += 1;
    }

    /// The picture of a surface mesh, with the patches that are shown.
    fn surface_scene(&self, surface: &SurfaceMesh) -> Scene {
        self.scene
            .of_surface(surface, &self.surface_patch_opacity())
    }

    /// The opacity of every patch in the surface mesh: that of its part, or
    /// 0 where the patch is hidden.
    fn surface_patch_opacity(&self) -> Vec<f32> {
        let mut opacity = self.patch_opacity.clone();
        for patch in self.hidden_patch_numbers() {
            opacity[patch] = 0.0;
        }
        opacity
    }

    /// The patches hidden in the surface mesh, by their numbers.
    fn hidden_patch_numbers(&self) -> BTreeSet<usize> {
        self.hidden_patches
            .iter()
            .filter_map(|&(part, t)| self.assembly.patch_of_key(&self.graph, part, t))
            .collect()
    }

    /// The patches hidden in the surface mesh, by their keys: the part and
    /// a triangle of its own surface that lies in the patch.
    pub fn hidden_surface_patches(&self) -> Vec<(usize, u32)> {
        let known = |&&(part, t): &&(usize, u32)| self.patch_of_key(part, t).is_some();
        self.hidden_patches.iter().filter(known).copied().collect()
    }

    /// For every triangle of the parts, whether it lies in a patch that is
    /// hidden in the surface mesh. Empty if no patch is hidden.
    pub fn hidden_surface_triangles(&self) -> Vec<bool> {
        let hidden = self.hidden_patch_numbers();
        if hidden.is_empty() {
            return Vec::new();
        }
        self.graph
            .triangle_patch
            .iter()
            .map(|&patch| hidden.contains(&(patch as usize)))
            .collect()
    }

    /// Whether the faces of a patch are drawn in the surface mesh.
    pub fn surface_patch_shown(&self, patch: usize) -> bool {
        !self.hidden_patch_numbers().contains(&patch)
    }

    /// Draw the faces of patches in the surface mesh, or not.
    pub fn show_surface_patches(&mut self, patches: &[usize], shown: bool) {
        if shown {
            let (assembly, graph) = (&self.assembly, &self.graph);
            self.hidden_patches.retain(|&(part, t)| {
                assembly
                    .patch_of_key(graph, part, t)
                    .is_none_or(|patch| !patches.contains(&patch))
            });
        } else {
            let keys: Vec<(usize, u32)> = patches
                .iter()
                .filter_map(|&patch| self.graph.patches.get(patch)?.triangles.first())
                .filter_map(|&t| self.part_triangle(t as usize))
                .collect();
            self.hidden_patches.extend(keys);
        }
        self.rebuild_scene();
    }

    /// Draw the faces of patches of a part in the surface mesh, or not, as
    /// the eyes of the surface mesh in the outliner set it. Showing patches
    /// of a hidden part shows the part: with these patches alone, as none
    /// of it was drawn before.
    pub fn show_surface_patches_of(&mut self, part: usize, patches: &[usize], shown: bool) {
        let hidden = self
            .state
            .project
            .parts
            .get(part)
            .is_some_and(|part| !part.visible);
        if shown && hidden {
            let others: Vec<usize> = (0..self.graph.patches.len())
                .filter(|patch| self.part_of_patch(*patch) == Some(part))
                .filter(|patch| !patches.contains(patch))
                .collect();
            self.show_surface_patches(&others, false);
            self.set_part_visible(part, true);
        }
        self.show_surface_patches(patches, shown);
    }

    /// Change the state. Returns whether anything changed; a change can be
    /// undone. Changes of the same `setting` in a row are one undo step.
    fn change(&mut self, setting: Option<Setting>, change: impl FnOnce(&mut State)) -> bool {
        let name = self.doing.take().unwrap_or_else(|| "Change".to_string());
        let before = self.state.clone();
        change(&mut self.state);
        if self.state == before {
            return false;
        }
        let same_surface = same_for_surface(&before, &self.state);
        // The size regions and the outer box are in nothing that is drawn
        // or derived from the parts: a change of them alone leaves all of
        // it as it is. Whether the volume mesh is out of date then, its
        // settings tell (`FillSizes`); the side the layers grow to is
        // looked after by `keep_layers_side`.
        let only_regions = same_but_regions(&before, &self.state);
        if setting.is_none() || setting != self.dragging {
            self.undo.push(Step {
                state: before,
                name,
            });
        } else if let Some(step) = self.undo.last_mut() {
            // A setting that is dragged is named by where it ends.
            step.name = name;
        }
        self.dragging = setting;
        self.redo.clear();
        if !only_regions {
            self.rebuild_after(same_surface);
        } else {
            self.keep_boundary_names();
        }
        true
    }

    /// Take the names of the boundary on patches from the project, where
    /// nothing else of the parts changed.
    fn keep_boundary_names(&mut self) {
        self.assembly.patch_boundary_settings = (self.state.project.parts.iter())
            .map(|part| part.patch_boundaries.clone())
            .collect();
        let names = self.assembly.patch_boundaries(&self.graph);
        for info in &mut self.info.patches {
            info.boundary = names.get(info.id).cloned().flatten();
        }
    }

    /// As [`Document::rebuild`]; a change that leaves the surface mesh
    /// what it would be (`same_surface`) neither makes it out of date nor
    /// stops it being generated.
    fn rebuild_after(&mut self, same_surface: bool) {
        let (stale, job) = (self.surface_stale, self.job.take());
        // The layers made before stay to look at until the new ones come.
        let layers = (self.layers.take(), self.layers_problem.take());
        self.rebuild();
        if same_surface {
            self.surface_stale = stale;
            self.job = job;
            (self.layers, self.layers_problem) = layers;
            self.redraw_layers();
            self.refresh_layers();
        }
    }

    /// Make the volume layers again, in the background, from
    /// the surface mesh and their settings as they are now. Without a
    /// surface mesh that is up to date, or without layers set, there are
    /// none.
    fn refresh_layers(&mut self) {
        self.layers_job = None; // dropping the job asks it to stop
        let outside = self.fills_outside();
        self.layers_outside = outside;
        let settings = self.assembly.patch_layers(&self.graph);
        let surface = match &self.generated {
            Some(generated) if !self.surface_stale && settings.iter().any(Option::is_some) => {
                generated.surface.clone()
            }
            _ => {
                // The pictures of the layers go with them.
                if self.layers.take().is_some() {
                    self.redraw_layers();
                    self.scene_version += 1;
                }
                self.layers_problem = None;
                return;
            }
        };
        let fans = penguinmesh_core::volume::ridge_fans(&surface, &self.assembly.ridges);
        self.layers_job = Some(start(MakeLayers {
            surface,
            settings,
            fans,
            outside,
        }));
    }

    /// Whether the region that is filled is what lies outside the parts:
    /// with cubes in an outer box.
    pub fn fills_outside(&self) -> bool {
        self.volume_cubes && self.outer_box().is_some()
    }

    /// Make the volume layers again if they were made on the other side
    /// of the surfaces than is filled now: Cubes inside is switched
    /// without a step of its own.
    pub fn keep_layers_side(&mut self) {
        if self.layers_outside != self.fills_outside()
            && (self.layers.is_some() || self.layers_job.is_some() || self.layers_problem.is_some())
        {
            self.refresh_layers();
        }
    }

    /// Whether the volume layers are being made.
    pub fn is_layering(&self) -> bool {
        self.layers_job.is_some()
    }

    /// Take over layers that have been made. Returns whether they
    /// arrived.
    pub fn poll_layers(&mut self) -> bool {
        let Some(job) = &self.layers_job else {
            return false;
        };
        let outcome = match job.poll() {
            Poll::Done(outcome) => {
                outcome.map_err(|e| e.describe(|patch| self.patch_name(patch as usize)))
            }
            Poll::Pending => return false,
            Poll::Lost(why) => Err(stopped("making the layers", why)),
        };
        self.layers_job = None;
        match outcome {
            Ok(layers) => {
                let defects = layers
                    .defects
                    .describe(&layers.points, &|patch| self.patch_name(patch as usize));
                let at = |v: u32| layers.points[v as usize];
                let mut lines: Vec<[[f64; 3]; 2]> = Vec::new();
                let mut around = |corners: &[u32]| {
                    for k in 0..corners.len() {
                        lines.push([at(corners[k]), at(corners[(k + 1) % corners.len()])]);
                    }
                };
                for side in &layers.defects.open_sides {
                    around(side);
                }
                for pair in &layers.defects.cuts {
                    around(&pair[0]);
                    around(&pair[1]);
                }
                if let Some(generated) = &self.generated {
                    let ridges = layers
                        .defects
                        .missing_bands
                        .iter()
                        .map(|band| band.ridge)
                        .chain(layers.defects.no_fans.iter().map(|fan| fan.ridge))
                        .chain(layers.defects.differing.iter().map(|meet| meet.ridge));
                    for ridge in ridges {
                        if let Some(grid) = generated.surface.ridge_points.get(ridge) {
                            lines.extend(grid.windows(2).map(|pair| [at(pair[0]), at(pair[1])]));
                        }
                    }
                }
                self.journal.note(&format!(
                    "layers: {} prisms, {} hexahedra{}{}{}",
                    layers.prisms.len(),
                    layers.hexahedra.len(),
                    layers
                        .min_scaled_jacobian()
                        .map_or(String::new(), |q| format!(
                            ", scaled Jacobian at least {q:.3}"
                        )),
                    match layers.left_open.len() {
                        0 => String::new(),
                        n => format!(", {} left open", crate::words::count(n, "side")),
                    },
                    if defects.is_empty() {
                        String::new()
                    } else {
                        format!("  -- DEFECTS: {}", defects.join("; "))
                    }
                ));
                self.layers_problem = None;
                self.layers = Some(GeneratedLayers {
                    parts: self.part_layers(&layers),
                    min_scaled_jacobian: layers.min_scaled_jacobian(),
                    defects,
                    defect_lines: lines,
                    defect_points: layers.defects.no_curve.iter().map(|&v| at(v)).collect(),
                    layers,
                });
                self.redraw_layers();
            }
            Err(e) => {
                self.journal.note(&format!("layers failed: {e}"));
                self.layers = None;
                self.layers_problem = Some(e);
                self.redraw_layers();
            }
        }
        self.scene_version += 1;
        true
    }

    /// The cells of the layers, part by part: a cell is of the part of
    /// the patch it stands over.
    fn part_layers(&self, layers: &Layers) -> Vec<PartLayers> {
        let all = layers.cells();
        let kinds = [
            all.prisms.len(),
            all.hexahedra.len(),
            all.layer_tets.len(),
            all.layer_pyramids.len(),
        ];
        let part_of = |cell: usize| {
            layers
                .cell_patches
                .get(cell)
                .and_then(|&patch| self.part_of_patch(patch as usize))
                .unwrap_or(0)
        };
        let mut found: BTreeSet<usize> = (0..kinds.iter().sum()).map(part_of).collect();
        // Parts are told by their names: two of one name are shown as one.
        let name_of = |part: usize| {
            let parts = &self.state.project.parts;
            parts.get(part).map_or(String::new(), |p| p.name.clone())
        };
        let mut made: Vec<PartLayers> = Vec::new();
        while let Some(part) = found.pop_first() {
            let name = name_of(part);
            let same: Vec<usize> = found
                .iter()
                .copied()
                .filter(|&other| name_of(other) == name)
                .collect();
            found.retain(|other| !same.contains(other));
            let here = |cell: usize| part_of(cell) == part || same.contains(&part_of(cell));
            fn of<const N: usize>(
                cells: &[[u32; N]],
                first: usize,
                here: impl Fn(usize) -> bool,
            ) -> Vec<[u32; N]> {
                (0..cells.len())
                    .filter(|&k| here(first + k))
                    .map(|k| cells[k])
                    .collect()
            }
            let cells = VolumeMesh {
                points: all.points.clone(),
                tets: Vec::new(),
                depth: Vec::new(),
                pyramids: Vec::new(),
                prisms: of(&all.prisms, 0, here),
                hexahedra: of(&all.hexahedra, kinds[0], here),
                layer_tets: of(&all.layer_tets, kinds[0] + kinds[1], here),
                layer_pyramids: of(&all.layer_pyramids, kinds[0] + kinds[1] + kinds[2], here),
                core: None,
            };
            let corners = (cells.prisms.iter().flatten())
                .chain(cells.hexahedra.iter().flatten())
                .chain(cells.layer_tets.iter().flatten())
                .chain(cells.layer_pyramids.iter().flatten())
                .map(|&v| cells.points[v as usize]);
            let Some(bounds) = bounds_of(corners) else {
                continue;
            };
            made.push(PartLayers {
                name,
                prisms: cells.prisms.len(),
                hexahedra: cells.hexahedra.len(),
                cells,
                bounds,
            });
        }
        made
    }

    /// Make the picture of the Volume step before the rest is filled
    /// again: the surface mesh, the layers, how they are shown or which
    /// patches are shown has changed.
    fn redraw_layers(&mut self) {
        self.cut_surface = None;
        self.layer_cells = None;
        self.layer_pictures = None;
        let Some(generated) = &self.generated else {
            return;
        };
        let surface = &generated.surface;
        let opacity = self.surface_patch_opacity();
        // The surface mesh is drawn whole, so that every patch can be
        // picked: only the layers are cut open. The faces of the cells
        // that lie on faces of the surface mesh that are drawn are left
        // to the surface mesh.
        let scene = self.scene.of_surface(surface, &opacity);
        let mut on_surface: std::collections::HashSet<[u32; 4]> = std::collections::HashSet::new();
        if self.layers.is_some() {
            let quad_of = surface.triangle_quads();
            for (t, tri) in surface.mesh.triangles.iter().enumerate() {
                let patch = surface.triangle_patch[t] as usize;
                if opacity.get(patch).copied().unwrap_or(1.0) <= 0.0 {
                    continue;
                }
                let mut key = [u32::MAX; 4];
                match quad_of[t] {
                    Some(q) => key = surface.quads.corners[q as usize],
                    None => key[..3].copy_from_slice(tri),
                }
                key.sort_unstable();
                on_surface.insert(key);
            }
        }
        let parts = self.layers.as_ref().map_or(0, |layers| layers.parts.len());
        self.layer_pictures = Some(LayerPictures {
            surface: scene,
            on_surface,
            parts: Vec::new(),
        });
        for part in 0..parts {
            let cells = self.part_cells(part);
            if let Some(pictures) = &mut self.layer_pictures {
                pictures.parts.push(cells);
            }
        }
        self.join_layers();
    }

    /// The pictures of the cells of one part with layers, cut open where
    /// its plane is: on the surface mesh and alone. None if they are not
    /// shown.
    fn part_cells(&self, part: usize) -> Option<[Scene; 2]> {
        let (layers, pictures) = (self.layers.as_ref()?, self.layer_pictures.as_ref()?);
        let part = layers.parts.get(part)?;
        let view = self.layer_view(&part.name);
        if !view.shown {
            return None;
        }
        let plane = view.clipped.then(|| view.clip.plane(&part.bounds));
        let opacity = self.cell_opacity as f32;
        let draw = |left_out| {
            self.scene
                .of_volume(&part.cells, &[], left_out, plane.as_ref(), opacity)
        };
        Some([draw(&pictures.on_surface), draw(&Default::default())])
    }

    /// Put the pictures of the surface mesh and of the cells together.
    fn join_layers(&mut self) {
        let Some(pictures) = &self.layer_pictures else {
            return;
        };
        let has_layers = self.layers.is_some();
        let on: Vec<&Scene> = pictures.parts.iter().flatten().map(|p| &p[0]).collect();
        let alone: Vec<&Scene> = pictures.parts.iter().flatten().map(|p| &p[1]).collect();
        self.cut_surface = has_layers.then(|| pictures.surface.with_faces_of_all(&on));
        self.layer_cells =
            has_layers.then(|| pictures.surface.without_faces().with_faces_of_all(&alone));
    }

    /// What the Volume step shows of the surface mesh and of the layers
    /// of the volume mesh on it, the layers cut open and the surface mesh
    /// whole, so that every patch can be picked: either of them, or the
    /// two together, as they are asked for and there. Faces of the layers
    /// that lie on faces of the surface mesh are left to the surface mesh
    /// where both are drawn.
    pub fn cut_surface(&self, surface: bool, layers: bool) -> Option<&Scene> {
        let whole = self.layer_pictures.as_ref().map(|p| &p.surface);
        match (surface, layers) {
            (true, true) => self.cut_surface.as_ref().or(whole),
            (true, false) => whole,
            (false, true) => self.layer_cells.as_ref(),
            (false, false) => None,
        }
    }

    /// The parts that have volume layers, in the order of the
    /// parts.
    pub fn layer_parts(&self) -> &[PartLayers] {
        self.layers.as_ref().map_or(&[], |layers| &layers.parts)
    }

    /// The part whose layers a ray meets first, as they are drawn, with
    /// how far along the ray: from `origin` in the direction `direction`
    /// in the local frame of the scene. With `on_surface` the faces of the
    /// cells on the surface mesh do not count, as where the surface mesh
    /// is drawn with them.
    pub fn pick_layers(
        &self,
        origin: glam::Vec3,
        direction: glam::Vec3,
        on_surface: bool,
    ) -> Option<(&str, f32)> {
        let pictures = self.layer_pictures.as_ref()?;
        let which = if on_surface { 0 } else { 1 };
        self.layer_parts()
            .iter()
            .zip(&pictures.parts)
            .filter_map(|(part, cells)| {
                let along = cells.as_ref()?[which].face_along(origin, direction)?;
                Some((part.name.as_str(), along))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// The box around the layers of the part of this name, if it has
    /// any.
    pub fn layers_bounds(&self, part: &str) -> Option<Bounds> {
        self.clip_bounds(&ClipTarget::Layers(part.to_string()))
    }

    /// How the layers of the part of this name are shown.
    pub fn layer_view(&self, part: &str) -> LayerView {
        self.layer_views.get(part).copied().unwrap_or(LayerView {
            shown: true,
            clipped: true,
            clip: first_clip(),
        })
    }

    /// Show the layers of the part of this name another way.
    pub fn set_layer_view(&mut self, part: &str, view: LayerView) {
        let view = LayerView {
            clip: view.clip.valid(),
            ..view
        };
        if view == self.layer_view(part) {
            return;
        }
        self.layer_views.insert(part.to_string(), view);
        // Only the cells of that part are drawn again.
        let at = self.layer_parts().iter().position(|p| p.name == part);
        if let Some(at) = at {
            let cells = self.part_cells(at);
            if let Some(slot) = self
                .layer_pictures
                .as_mut()
                .and_then(|pictures| pictures.parts.get_mut(at))
            {
                *slot = cells;
            }
            self.join_layers();
            self.scene_version += 1;
        }
    }

    /// The box around what a plane cuts open, if that is there.
    pub fn clip_bounds(&self, target: &ClipTarget) -> Option<Bounds> {
        match target {
            ClipTarget::VolumeMesh => bounds_of(self.volume.as_ref()?.mesh.points.iter().copied()),
            ClipTarget::Layers(part) => self
                .layer_parts()
                .iter()
                .find(|p| p.name == *part)
                .map(|p| p.bounds),
        }
    }

    /// Where the volume mesh, or the layers of a part, are cut open.
    pub fn clip(&self, target: &ClipTarget) -> Clip {
        match target {
            ClipTarget::VolumeMesh => self.cut,
            ClipTarget::Layers(part) => self.layer_view(part).clip,
        }
    }

    /// Cut the volume mesh, or the layers of a part, open somewhere else.
    pub fn set_clip(&mut self, target: &ClipTarget, clip: Clip) {
        match target {
            ClipTarget::VolumeMesh => {
                let clip = clip.valid();
                if clip == self.cut {
                    return;
                }
                self.cut = clip;
                self.redraw_volume();
            }
            ClipTarget::Layers(part) => {
                let view = self.layer_view(part);
                self.set_layer_view(part, LayerView { clip, ..view });
            }
        }
    }

    /// The plane the volume mesh, or the layers of a part, are cut open
    /// at, if they are there and cut open.
    pub fn clip_plane(&self, target: &ClipTarget) -> Option<Plane> {
        if let ClipTarget::Layers(part) = target {
            let view = self.layer_view(part);
            if !view.shown || !view.clipped {
                return None;
            }
        }
        Some(self.clip(target).plane(&self.clip_bounds(target)?))
    }

    /// How much the cells of the volume mesh and of the layers hide what
    /// lies behind them.
    pub fn cell_opacity(&self) -> f64 {
        self.cell_opacity
    }

    pub fn set_cell_opacity(&mut self, opacity: f64) {
        let opacity = opacity.clamp(MIN_OPACITY, 1.0);
        if opacity == self.cell_opacity {
            return;
        }
        self.cell_opacity = opacity;
        self.redraw_volume();
        self.redraw_layers();
        self.scene_version += 1;
    }

    /// Draw the volume mesh again, where it is cut open now.
    fn redraw_volume(&mut self) {
        if let Some(volume) = self.volume.take() {
            let scene = self.volume_scene(&volume.mesh, &volume.neighbors);
            self.volume = Some(GeneratedVolume { scene, ..volume });
            self.scene_version += 1;
        }
    }

    /// The layers on the surface that the volume layers need
    /// and do not have (theory: layers 8.2), each once.
    pub fn missing_bands(&self) -> Vec<&MissingBand> {
        let Some(layers) = &self.layers else {
            return Vec::new();
        };
        let mut seen = BTreeSet::new();
        layers
            .layers
            .defects
            .missing_bands
            .iter()
            .filter(|band| seen.insert((band.ridge, band.patch)))
            .collect()
    }

    /// Set the layers on the surface that the volume layers
    /// need and do not have, as one step that can be undone. The surface
    /// mesh is out of date after it. Returns how many sides of ridges
    /// were set.
    pub fn set_missing_bands(&mut self) -> Result<usize, String> {
        let wanted: Vec<(usize, RidgeSide, LayerSetting)> = self
            .missing_bands()
            .into_iter()
            .filter_map(|band| {
                let sides = self.ridge_sides.get(band.ridge)?;
                let side = RidgeSide::BOTH
                    .into_iter()
                    .find(|side| sides[side.index()] == Some(band.patch))?;
                Some((band.ridge, side, band.setting))
            })
            .collect();
        if wanted.is_empty() {
            return Err("no layers along ridges are missing".into());
        }
        for &(ridge, side, setting) in &wanted {
            let key = (self.ridges().lines()[ridge].id, side);
            self.log_setting(
                &format!("layers {:?}", [key]),
                &Action::RidgeLayers(vec![key], Some(setting)),
            );
        }
        self.dragging = None;
        self.doing = Some(format!(
            "Set the layers along {} that the volume layers need",
            match wanted.len() {
                1 => "1 side of a ridge".to_string(),
                n => format!("{n} sides of ridges"),
            }
        ));
        self.change_ridges(None, |all| {
            for &(ridge, side, setting) in &wanted {
                let mut layers = all.lines()[ridge].layers;
                // As many layers as there were, if there were more.
                let most = layers.side(side).map_or(0, |old| old.layers);
                layers.set(
                    side,
                    Some(LayerSetting {
                        layers: setting.layers.max(most),
                        ..setting
                    }),
                );
                all.set_layers(ridge, layers);
            }
        });
        Ok(wanted.len())
    }

    /// The ridges that could have a fan for the volume layers
    /// and have none, with numbers of parts that fit (theory: layers 8.5).
    pub fn fan_candidates(&self) -> &[penguinmesh_core::volume::FanCandidate] {
        self.layers
            .as_ref()
            .map_or(&[], |layers| &layers.layers.fan_candidates)
    }

    /// Give those ridges their fans, as one step that Undo takes back:
    /// all of them, or with `needed` only those that the fans that are
    /// set need to end. Returns how many ridges were set.
    pub fn set_offered_fans(&mut self, needed: bool) -> Result<usize, String> {
        let mut by_parts: std::collections::BTreeMap<u32, Vec<u32>> =
            std::collections::BTreeMap::new();
        for offer in self.fan_candidates() {
            if needed && !offer.needed {
                continue;
            }
            if let Some(id) = offer.ridge_id {
                by_parts.entry(offer.parts).or_default().push(id);
            }
        }
        if by_parts.is_empty() {
            return Err("no ridge is left that could have a fan".into());
        }
        let mut wanted: Vec<(usize, u32)> = Vec::new();
        for (&parts, ids) in &by_parts {
            for ridge in self.ridges_at(ids)? {
                wanted.push((ridge, parts));
            }
            self.log_setting(
                &format!("fans {ids:?}"),
                &Action::RidgeFans(ids.clone(), Some(parts)),
            );
        }
        self.dragging = None;
        self.doing = Some(format!(
            "Set fans along {}",
            crate::words::count(wanted.len(), "ridge")
        ));
        self.change_ridges(None, |all| {
            for &(ridge, parts) in &wanted {
                all.set_fan(ridge, Some(parts));
            }
        });
        Ok(wanted.len())
    }

    /// The parts of the fan along a ridge, if it has one.
    pub fn ridge_fan(&self, ridge: usize) -> Option<u32> {
        self.ridges().lines()[ridge].fan
    }

    /// Give ridges (by their place in the list) a fan of so many parts
    /// for the volume layers, or take their fans away.
    pub fn set_fans(&mut self, ridges: &[usize], parts: Option<u32>) -> Result<(), String> {
        if parts == Some(0) {
            return Err("a fan has one part or more".into());
        }
        let ids: Vec<u32> = ridges
            .iter()
            .map(|&ridge| self.ridges().lines()[ridge].id)
            .collect();
        self.log_setting(&format!("fans {ids:?}"), &Action::RidgeFans(ids, parts));
        self.change_ridges(Some(Setting::Fans), |all| {
            for &ridge in ridges {
                all.set_fan(ridge, parts);
            }
        });
        Ok(())
    }

    /// Change the ridges, as ridges of the assembled surface.
    fn change_ridges(
        &mut self,
        setting: Option<Setting>,
        edit: impl FnOnce(&mut RidgeSet),
    ) -> bool {
        let mut ridges = self.ridges().clone();
        edit(&mut ridges);
        let mut project = self.state.project.clone();
        project
            .take_ridges(&self.assembly, &ridges)
            .expect("parts are apart, so every ridge lies on one part");
        self.change(setting, |state| state.project = project)
    }

    /// Start generating a surface mesh from the current ridges, in the
    /// background: large meshes take a while.
    pub fn start_surface(&mut self) {
        self.log(&Action::GenerateSurface {
            max_size: self.surface_max_size,
            growth: self.surface_growth,
            quad_threshold: self.quad_threshold,
        });
        self.job = Some(Job {
            running: start(self.surface_task()),
            made_from: self.project_to_save().surface_recipe(),
            made_with: self.surface_sizes(),
        });
    }

    /// The generation of a surface mesh from the ridges and the settings
    /// as they are now.
    fn surface_task(&self) -> GenerateSurface {
        let options = self.surface_options();
        let (mesh, graph, grid) = (self.mesh().clone(), self.graph.clone(), self.grid.clone());
        // Ridges that break the rules cannot be meshed: say why.
        let refused = self.ridges().check(&mesh).err().map(|e| {
            Problem::from(penguinmesh_core::Error::InvalidInput(format!(
                "{e}. Drawing a ridge splits ridges where others end in their middle"
            )))
        });
        GenerateSurface {
            mesh,
            graph,
            grid,
            options,
            refused,
        }
    }

    /// Whether a patch is set to be made quad dominant: the threshold of
    /// the quality of quadrilaterals matters only then.
    pub fn has_quad_dominant(&self) -> bool {
        self.assembly
            .patch_methods(&self.graph)
            .contains(&PatchMethod::QuadDominant)
    }

    /// The settings of the surface mesh generation as they are now.
    fn surface_options(&self) -> SurfaceOptions {
        SurfaceOptions {
            max_size: self.surface_max_size,
            patch_max_size: self
                .assembly
                .patch_max_sizes(&self.graph, self.surface_max_size),
            patch_method: self.assembly.patch_methods(&self.graph),
            patch_curved: self.assembly.patch_curved(&self.graph),
            quad_smoothing: 0,
            quad_threshold: self.quad_threshold,
            dominant_smoothing: SurfaceOptions::DEFAULT_DOMINANT_SMOOTHING,
            quads: self.assembly.quads.clone(),
            layers: self
                .ridges()
                .lines()
                .iter()
                .map(|line| line.layers)
                .collect(),
            ridge_curved: self
                .ridges()
                .lines()
                .iter()
                .map(|line| line.curved)
                .collect(),
            layer_end_angle_deg: SurfaceOptions::DEFAULT_LAYER_END_ANGLE,
            corner_ends: self.assembly.corner_ends(&self.graph),
            gradation: self.surface_growth,
            iterations: SurfaceOptions::DEFAULT_ITERATIONS,
            threads: 0,
        }
    }

    /// How far the surface mesh being generated has come.
    pub fn surface_progress(&self) -> Option<Progress> {
        self.job.as_ref()?.running.progress()
    }

    /// Stop generating the surface mesh.
    pub fn cancel_surface(&mut self) {
        if self.job.is_some() {
            self.log(&Action::CancelSurface);
        }
        self.job = None; // dropping the job asks it to stop
    }

    pub fn is_generating(&self) -> bool {
        self.job.is_some()
    }

    /// Take over a surface mesh that has finished. Returns the outcome
    /// once, when it arrives.
    pub fn poll_surface(&mut self) -> Option<Result<(), String>> {
        let outcome = match self.job.as_ref()?.running.poll() {
            Poll::Done(outcome) => {
                outcome.map_err(|e| e.describe(|patch| self.patch_name(patch as usize)))
            }
            Poll::Pending => return None,
            Poll::Lost(why) => Err(stopped("the surface mesh generation", why)),
        };
        let (made_from, made_with) = match self.job.take() {
            Some(job) => (job.made_from.clone(), job.made_with),
            None => (String::new(), self.surface_sizes()),
        };
        match &outcome {
            Ok((_, c)) => self.journal.note(&format!(
                "surface mesh: {} triangles, {} points, min angle {:.2} deg, edge/size {:.3} to {:.3}, \
                 ridge points kept {}, manifold {}, oriented {}, self-intersections {}, folds {}{}{}",
                c.triangles,
                c.points,
                c.min_angle_deg,
                c.min_size_ratio,
                c.max_size_ratio,
                c.ridge_points_kept,
                c.manifold,
                c.oriented,
                c.self_intersections,
                c.folds,
                c.quads.as_ref().map_or(String::new(), |q| format!(
                    ", {} quadrilaterals, not convex {}, scaled Jacobian at least {:.3}",
                    q.quads, q.not_convex, q.min_scaled_jacobian
                )),
                if c.required_hold() {
                    ""
                } else {
                    "  -- REQUIRED PROPERTIES DO NOT HOLD"
                }
            )),
            Err(e) => self.journal.note(&format!("surface mesh failed: {e}")),
        }
        Some(outcome.map(|(surface, check)| {
            let scene = self.surface_scene(&surface);
            // The volume mesh was made from the surface mesh before this.
            self.volume_stale = self.volume.is_some();
            self.volume_job = None;
            self.surface_stale = false;
            self.generated = Some(Generated {
                surface,
                check,
                scene,
                made_from,
                made_with,
            });
            self.scene_version += 1;
            self.layers = None;
            self.redraw_layers();
            self.refresh_layers();
        }))
    }

    /// Start generating a volume mesh from the generated surface mesh, in
    /// the background.
    pub fn start_volume(&mut self) -> Result<(), String> {
        self.log(&Action::GenerateVolume {
            max_size: self.volume_max_size,
            growth: self.volume_growth,
            cubes: self.volume_cubes.then_some(self.volume_joining),
            improve_angle: self.volume_improve_angle,
            improve_rounds: self.volume_improve_rounds,
        });
        self.volume_job = Some(VolumeJob {
            running: VolumeRunning::Generating(start(self.volume_task()?)),
            made_with: self.fill_sizes(),
        });
        Ok(())
    }

    /// The generation of a volume mesh from the surface mesh and the
    /// settings as they are now.
    fn volume_task(&self) -> Result<GenerateVolume, String> {
        let generated = self
            .generated
            .as_ref()
            .ok_or("generate the surface mesh first")?;
        if self.surface_is_stale() {
            return Err("the surface mesh is out of date: generate it again first".into());
        }
        let surface = generated.surface.clone();
        // The layers on the patches, and how the patches are named when
        // some cannot have theirs.
        let layers = self.assembly.patch_layers(&self.graph);
        let fans = penguinmesh_core::volume::ridge_fans(&surface, &self.assembly.ridges);
        let names: Vec<String> = (0..self.graph.patches.len())
            .map(|patch| self.patch_name(patch))
            .collect();
        let options = self.volume_options(self.fill_sizes());
        Ok(GenerateVolume {
            surface,
            layers,
            fans,
            names,
            options,
        })
    }

    /// Why the quality improvement cannot be applied again to the volume
    /// mesh now, if it cannot.
    pub fn why_not_improve(&self) -> Option<&'static str> {
        if self.is_filling() {
            Some("The volume mesh is being generated or improved.")
        } else if self.volume.is_none() {
            Some("Generate the volume mesh first.")
        } else if self.volume_is_stale() {
            Some("The volume mesh is out of date: generate it again first.")
        } else if self.volume_improve_rounds == 0 {
            Some("Rounds is 0: nothing would change.")
        } else {
            None
        }
    }

    /// Apply the quality improvement again to the volume mesh as it is, in
    /// the background, with the angle and rounds as they are set now and
    /// the target sizes the mesh was made with (theory: volume meshing
    /// 6.2, "品質の改善のかけ直し"). Only the tetrahedra filled in and the
    /// apexes of pyramids change.
    pub fn start_improve(&mut self) -> Result<(), String> {
        self.log(&Action::ImproveVolume {
            angle: self.volume_improve_angle,
            rounds: self.volume_improve_rounds,
        });
        if let Some(why) = self.why_not_improve() {
            return Err(why.trim_end_matches('.').to_lowercase());
        }
        let (Some(generated), Some(volume)) = (&self.generated, &self.volume) else {
            return Err("there is no volume mesh".into());
        };
        let surface = generated.surface.clone();
        let mesh = volume.mesh.clone();
        let made_with = volume.made_with.clone();
        let options = self.volume_options(made_with.clone());
        self.volume_job = Some(VolumeJob {
            running: VolumeRunning::Improving(start(ImproveVolume {
                surface,
                mesh,
                options,
            })),
            made_with,
        });
        Ok(())
    }

    /// The settings of the filling as they are now.
    fn fill_sizes(&self) -> FillSizes {
        FillSizes {
            max_size: self.volume_max_size,
            growth: self.volume_growth,
            cubes: self.volume_cubes.then_some(self.volume_joining),
            regions: self.state.project.size_regions.clone(),
            outer_box: (self.state.project.volume_outer_box).filter(|_| self.volume_cubes),
        }
    }

    /// The settings of the surface mesh generation as they are now.
    fn surface_sizes(&self) -> SurfaceSizes {
        SurfaceSizes {
            max_size: self.surface_max_size,
            growth: self.surface_growth,
            quad_threshold: self.quad_threshold,
        }
    }

    /// The options of the volume mesh generation: the filling as given,
    /// the quality improvement as it is set now.
    fn volume_options(&self, fill: FillSizes) -> VolumeOptions {
        VolumeOptions {
            max_size: fill.max_size,
            gradation: fill.growth,
            cubes: fill.cubes.is_some(),
            joining: fill.cubes.unwrap_or_default(),
            regions: fill.regions,
            outer_box: fill.outer_box,
            improve_angle: self.volume_improve_angle,
            improve_rounds: self.volume_improve_rounds,
            ..VolumeOptions::default()
        }
    }

    /// Whether the surface mesh was made from ridges or sizes that have
    /// changed since.
    pub fn surface_is_stale(&self) -> bool {
        self.generated.as_ref().is_some_and(|generated| {
            self.surface_stale || generated.made_with != self.surface_sizes()
        })
    }

    /// Whether the volume mesh was made from a surface mesh that has been
    /// replaced or is out of date, or with settings of the filling that
    /// have changed since.
    pub fn volume_is_stale(&self) -> bool {
        self.volume.as_ref().is_some_and(|volume| {
            self.volume_stale || self.surface_is_stale() || volume.made_with != self.fill_sizes()
        })
    }

    /// Whether the volume mesh is being generated, or improved again.
    pub fn is_filling(&self) -> bool {
        self.volume_job.is_some()
    }

    /// Whether the volume mesh there is is being improved again.
    pub fn is_improving(&self) -> bool {
        (self.volume_job.as_ref())
            .is_some_and(|job| matches!(job.running, VolumeRunning::Improving(_)))
    }

    /// How far the volume mesh being generated has come.
    pub fn volume_progress(&self) -> Option<VolumeProgress> {
        match &self.volume_job.as_ref()?.running {
            VolumeRunning::Generating(running) => running.progress(),
            VolumeRunning::Improving(running) => running.progress(),
        }
    }

    /// Stop generating the volume mesh, or improving it again: the mesh
    /// stays as it was before.
    pub fn cancel_volume(&mut self) {
        if self.volume_job.is_some() {
            self.log(&Action::CancelVolume);
        }
        self.volume_job = None; // dropping the job asks it to stop
    }

    /// Take over a volume mesh that has finished. Returns the outcome
    /// once, when it arrives.
    pub fn poll_volume(&mut self) -> Option<Result<(), String>> {
        let job = self.volume_job.as_ref()?;
        let made_with = job.made_with.clone();
        let (improving, polled) = match &job.running {
            VolumeRunning::Generating(running) => (false, running.poll()),
            VolumeRunning::Improving(running) => (true, running.poll()),
        };
        let outcome = match polled {
            Poll::Done(outcome) => outcome,
            Poll::Pending => return None,
            Poll::Lost(why) => Err(stopped("the volume mesh generation", why)),
        };
        self.volume_job = None;
        let what = if improving {
            "volume mesh improved"
        } else {
            "volume mesh"
        };
        match &outcome {
            Ok((_, c)) => self.journal.note(&format!(
                "{what}: {} tetrahedra, {}{}{} points ({} added), dihedral angles {:.2} to {:.2} deg, \
                 edge/size {:.3} to {:.3}, surface triangles lost {}, inverted {}, open faces {}{}",
                c.tetrahedra,
                c.pyramids.as_ref().map_or(String::new(), |p| format!(
                    "{} pyramids (angles {:.2} to {:.2} deg, quadrilaterals without {}, sides lost {}, inverted {}), ",
                    p.pyramids, p.min_angle_deg, p.max_angle_deg, p.quads_without, p.sides_missing, p.inverted
                )),
                c.layers.as_ref().map_or(String::new(), |l| format!(
                    "{} prisms and {} hexahedra in layers (scaled Jacobian at least {:.3}, inverted {}, faces wrong {}), ",
                    l.prisms, l.hexahedra, l.min_scaled_jacobian, l.inverted, l.faces_wrong
                )),
                c.points,
                c.added_points,
                c.min_dihedral_deg,
                c.max_dihedral_deg,
                c.min_size_ratio,
                c.max_size_ratio,
                c.surface_triangles_missing,
                c.inverted,
                c.open_faces,
                if c.required_hold() {
                    ""
                } else {
                    "  -- REQUIRED PROPERTIES DO NOT HOLD"
                }
            )),
            Err(e) => self.journal.note(&format!("{what} failed: {e}")),
        }
        Some(outcome.map(|(mesh, check)| {
            let neighbors = neighbors_of(&mesh.tets);
            let scene = self.volume_scene(&mesh, &neighbors);
            self.volume_stale = false;
            self.volume = Some(GeneratedVolume {
                mesh,
                check,
                neighbors,
                scene,
                made_with,
            });
            self.scene_version += 1;
        }))
    }

    /// The picture of a volume mesh cut open where it is cut now.
    fn volume_scene(&self, mesh: &VolumeMesh, neighbors: &[[u32; 4]]) -> Scene {
        let plane = bounds_of(mesh.points.iter().copied()).map(|bounds| self.cut.plane(&bounds));
        self.scene.of_volume(
            mesh,
            neighbors,
            &std::collections::HashSet::new(),
            plane.as_ref(),
            self.cell_opacity as f32,
        )
    }

    /// Write the generated volume mesh; the format follows the extension:
    /// .vtk with the quality of every cell, .su2 (the native format of
    /// SU2) with the boundary as markers, or .obj, which is the boundary
    /// alone in groups. The markers and groups are named by the parts and
    /// by the faces of the outer box.
    pub fn export_volume(&self, path: &Path, encoding: VtkEncoding) -> Result<(), String> {
        self.journal
            .action(&Action::ExportVolume(path.to_path_buf()));
        let volume = self.volume.as_ref().ok_or("there is no volume mesh yet")?;
        if self.volume_is_stale() {
            return Err("the volume mesh is out of date: generate it again first".into());
        }
        let failed = |e: penguinmesh_core::Error| format!("{}: {e}", path.display());
        let extension = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if extension == "vtk" {
            return write_volume(path, &volume.mesh, encoding).map_err(failed);
        }
        // The volume mesh is that of the surface mesh, as it is not out of
        // date.
        let generated = (self.generated.as_ref()).ok_or("there is no surface mesh yet")?;
        let names = self.boundary_names();
        let outer = self.outer_box().filter(|_| self.volume_cubes);
        let groups = penguinmesh_core::io::boundary::boundary_groups(
            &volume.mesh,
            &generated.surface,
            &|patch| match names.get(patch as usize) {
                Some(name) => name.clone(),
                None => penguinmesh_core::project::SURFACE_NAME.to_string(),
            },
            outer.as_ref(),
        );
        if extension.is_empty() {
            // A folder: a case of OpenFOAM.
            penguinmesh_core::io::openfoam::write_openfoam(path, &volume.mesh, &groups)
                .map_err(failed)
        } else if extension == "obj" {
            penguinmesh_core::io::write_boundary(path, &volume.mesh, &groups).map_err(failed)
        } else {
            penguinmesh_core::io::write_volume_with_boundary(path, &volume.mesh, &groups, encoding)
                .map_err(failed)
        }
    }

    /// Write the generated surface mesh: .vtk with the quality and the
    /// patch of every triangle and quadrilateral, .obj or .stl.
    pub fn export_surface(&self, path: &Path, encoding: VtkEncoding) -> Result<(), String> {
        self.journal
            .action(&Action::ExportSurface(path.to_path_buf()));
        let generated = self
            .generated
            .as_ref()
            .ok_or("there is no surface mesh yet")?;
        if self.surface_is_stale() {
            return Err("the surface mesh is out of date: generate it again first".into());
        }
        penguinmesh_core::io::write_surface_mesh_named(
            path,
            &generated.surface,
            &self.boundary_names(),
            encoding,
        )
        .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Write the surface of a part as it is placed (ADR 0012): .vtk with
    /// the quality of every triangle, .obj or .stl.
    pub fn export_part(
        &self,
        part: usize,
        path: &Path,
        encoding: VtkEncoding,
    ) -> Result<(), String> {
        self.journal
            .action(&Action::ExportPart(part, path.to_path_buf()));
        let placed = self.state.project.parts[part]
            .transform
            .apply(&self.state.surfaces[part].mesh);
        write_surface(path, &placed, None, encoding).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Target length of a segment on ridges without a count of their own.
    pub fn segment_size(&self) -> f64 {
        self.state
            .project
            .segment_size
            .expect("a document always has a segment size")
    }

    /// Set the target size. Segment counts set by hand give way to it,
    /// except on locked ridges.
    pub fn set_segment_size(&mut self, size: f64) {
        if size.is_finite() && size > 0.0 {
            self.log_setting("segment size", &Action::SegmentSize(size));
            self.change(Some(Setting::Size), |state| {
                state.project.segment_size = Some(size);
                for part in &mut state.project.parts {
                    part.ridges.follow_size();
                }
            });
        }
    }

    /// The numbers of the ridges at these places in the list of ridges.
    fn ridge_ids(&self, ridges: &[usize]) -> Vec<u32> {
        ridges.iter().map(|&at| self.info.ridges[at].id).collect()
    }

    /// The places in the list of ridges of the ridges with these numbers.
    fn ridges_at(&self, ids: &[u32]) -> Result<Vec<usize>, String> {
        ids.iter()
            .map(|&id| {
                self.info
                    .ridges
                    .iter()
                    .position(|ridge| ridge.id == id)
                    .ok_or_else(|| format!("there is no ridge {id}"))
            })
            .collect()
    }

    fn has_part(&self, part: usize) -> Result<usize, String> {
        if part < self.state.project.parts.len() {
            Ok(part)
        } else {
            Err(format!("there is no part {part}"))
        }
    }

    /// Do what an action of a log says (ADR 0010). Opening is not done
    /// here: it makes a document. Nothing is written to files: saving and
    /// exporting are left out. Generating is started only; the caller
    /// waits for it.
    pub fn apply(&mut self, action: &Action) -> Result<(), String> {
        use Action::*;
        match action {
            New | Open(_) => return Err("a document is open already".into()),
            Import {
                feature_angle,
                corner_angle,
                files,
            } => {
                self.feature_angle = *feature_angle;
                self.corner_angle = *corner_angle;
                self.import(files)?;
            }
            AddShape(source) => {
                self.add_shape(source.clone())?;
            }
            SetShape(part, source) => self.set_shape(self.has_part(*part)?, source.clone())?,
            RemovePart(part) => {
                self.remove_part(self.has_part(*part)?);
            }
            RestorePart(part) => {
                self.restore_part(self.has_part(*part)?)?;
            }
            Knife {
                part,
                eye,
                pieces,
                through,
                snap,
            } => {
                self.score(self.has_part(*part)?, *eye, pieces, *through, *snap)?;
            }
            KnifeAlong {
                part,
                along,
                places,
                snap,
            } => {
                self.score_along(self.has_part(*part)?, *along, places, *snap)?;
            }
            RenamePart(part, name) => self.rename_part(self.has_part(*part)?, name)?,
            PartMeshSize(part, size) => self.set_part_mesh_size(self.has_part(*part)?, *size),
            AddSizeRegion(region) => {
                self.add_size_region(*region)?;
            }
            SetSizeRegion(at, region) => self.set_size_region(*at, *region)?,
            RemoveSizeRegion(at) => self.remove_size_region(*at)?,
            SetOuterBox(outer) => self.set_outer_box(*outer)?,
            PartCurved(part, curved) => self.set_part_curved(self.has_part(*part)?, *curved),
            PatchesCurved(patches, curved) => {
                let patches = patches
                    .iter()
                    .map(|&(part, triangle)| {
                        self.assembly
                            .patch_of_key(&self.graph, self.has_part(part)?, triangle)
                            .ok_or_else(|| format!("part {part} has no triangle {triangle}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                self.set_patches_curved(&patches, *curved)?;
            }
            LayerEnd {
                corner: (part, own),
                patch: (patch_part, triangle),
                along,
            } => {
                let point = self
                    .assembly
                    .points
                    .get(self.has_part(*part)?)
                    .and_then(|points| points.get(*own as usize))
                    .copied()
                    .ok_or_else(|| format!("part {part} has no point {own}"))?;
                let patch = self
                    .assembly
                    .patch_of_key(&self.graph, self.has_part(*patch_part)?, *triangle)
                    .ok_or_else(|| format!("part {patch_part} has no triangle {triangle}"))?;
                self.set_corner_end(point, patch, *along)?;
            }
            PartVisible(part, visible) => self.set_part_visible(self.has_part(*part)?, *visible),
            PartOpacity(part, opacity) => self.set_part_opacity(self.has_part(*part)?, *opacity),
            PartTransform(part, transform) => {
                self.set_part_transform(self.has_part(*part)?, *transform)?
            }
            DuplicatePart(part) => {
                self.duplicate_part(self.has_part(*part)?)?;
            }
            SetPatchMethod {
                part,
                triangle,
                method,
            } => {
                let patch = self
                    .assembly
                    .patch_of_key(&self.graph, self.has_part(*part)?, *triangle)
                    .ok_or_else(|| format!("part {part} has no triangle {triangle}"))?;
                self.set_patch_method(patch, *method)?;
            }
            SetPatchMethods { patches, method } => {
                let patches = patches
                    .iter()
                    .map(|&(part, triangle)| {
                        self.assembly
                            .patch_of_key(&self.graph, self.has_part(part)?, triangle)
                            .ok_or_else(|| format!("part {part} has no triangle {triangle}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                self.set_patch_methods(&patches, *method)?;
            }
            PatchLayers(patches, layers) => {
                let patches = patches
                    .iter()
                    .map(|&(part, triangle)| {
                        self.assembly
                            .patch_of_key(&self.graph, self.has_part(part)?, triangle)
                            .ok_or_else(|| format!("part {part} has no triangle {triangle}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                self.set_patch_layers(&patches, *layers)?;
            }
            PatchBoundary(patches, name) => {
                let patches = patches
                    .iter()
                    .map(|&(part, triangle)| {
                        self.assembly
                            .patch_of_key(&self.graph, self.has_part(part)?, triangle)
                            .ok_or_else(|| format!("part {part} has no triangle {triangle}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                self.set_patch_boundary(&patches, name.as_deref())?;
            }
            RemoveConnectedFaces(triangles) => {
                self.remove_connected_faces(triangles)?;
            }
            Cut {
                axis,
                at,
                keep_above,
                within,
            } => {
                self.cut(penguinmesh_core::knife::Cut {
                    axis: *axis,
                    at: *at,
                    keep_above: *keep_above,
                    within: *within,
                })?;
            }
            FillBorders(borders) => {
                self.fill_borders(borders)?;
            }
            SegmentSize(size) => self.set_segment_size(*size),
            RidgeSegments(ids, count) => self.set_ridge_segments(&self.ridges_at(ids)?, *count),
            RidgeSize(ids, size) => self.set_ridge_size(&self.ridges_at(ids)?, *size),
            RidgeGrowth(ids, ratio) => self.set_ridge_growth(&self.ridges_at(ids)?, *ratio),
            ResetRidges(ids) => self.reset_ridge_rules(&self.ridges_at(ids)?),
            LockRidges(ids, locked) => self.set_ridges_locked(&self.ridges_at(ids)?, *locked),
            LinkRidges(ids, same) => self.link_ridges(&self.ridges_at(ids)?, *same)?,
            UnlinkRidges(ids) => self.unlink_ridges(&self.ridges_at(ids)?),
            ReverseRidges(ids) => self.reverse_ridges(&self.ridges_at(ids)?),
            CurveRidges(ids, curved) => self.set_ridges_curved(&self.ridges_at(ids)?, *curved),
            NameRidge(id, name) => self.set_ridge_name(self.ridges_at(&[*id])?[0], name)?,
            AlignLayers(ids) => {
                self.align_layers(&self.ridges_at(ids)?)?;
            }
            RidgeFans(ids, parts) => self.set_fans(&self.ridges_at(ids)?, *parts)?,
            RidgeLayers(sides, setting) => {
                let ids: Vec<u32> = sides.iter().map(|&(id, _)| id).collect();
                let at = self.ridges_at(&ids)?;
                let sides: Vec<(usize, RidgeSide)> = at
                    .into_iter()
                    .zip(sides)
                    .map(|(ridge, &(_, side))| (ridge, side))
                    .collect();
                self.set_layers(&sides, *setting)?;
            }
            Detect {
                feature_angle,
                corner_angle,
            } => {
                self.feature_angle = *feature_angle;
                self.corner_angle = *corner_angle;
                self.detect();
            }
            ClearRidges => {
                self.clear_ridges();
            }
            DeleteRidges { ridges, join_angle } => {
                self.corner_angle = *join_angle;
                self.delete_ridges(&self.ridges_at(ridges)?);
            }
            AddRidge(points) => {
                let count = self.assembly.mesh.points.len();
                if let Some(point) = points.iter().find(|&&point| point as usize >= count) {
                    return Err(format!("there is no point {point}"));
                }
                self.add_ridge(points);
            }
            Undo => self.undo(),
            Redo => self.redo(),
            GenerateSurface {
                max_size,
                growth,
                quad_threshold,
            } => {
                self.surface_max_size = *max_size;
                self.surface_growth = *growth;
                self.quad_threshold = *quad_threshold;
                self.start_surface();
            }
            CancelSurface => self.cancel_surface(),
            GenerateVolume {
                max_size,
                growth,
                cubes,
                improve_angle,
                improve_rounds,
            } => {
                self.volume_max_size = *max_size;
                self.volume_growth = *growth;
                self.volume_cubes = cubes.is_some();
                if let Some(joining) = cubes {
                    self.volume_joining = *joining;
                }
                self.volume_improve_angle = *improve_angle;
                self.volume_improve_rounds = *improve_rounds;
                self.start_volume()?;
            }
            ImproveVolume { angle, rounds } => {
                self.volume_improve_angle = *angle;
                self.volume_improve_rounds = *rounds;
                self.start_improve()?;
            }
            CancelVolume => self.cancel_volume(),
            Save(_) | ExportSurface(_) | ExportVolume(_) | ExportPart(..) => {}
        }
        // Each line of a log is a change of its own.
        self.end_drag();
        Ok(())
    }

    /// Write an action to the log, and keep its name for the undo step
    /// that it makes.
    fn log(&mut self, action: &Action) {
        self.doing = Some(self.step_name(action));
        self.journal.action(action);
    }

    /// As [`Document::log`], for a setting that may be dragged (see
    /// [`Journal::setting`]).
    fn log_setting(&mut self, key: &str, action: &Action) {
        self.doing = Some(self.step_name(action));
        self.journal.setting(key, action);
    }

    /// What an action does, in words, as Undo and Redo name the step it
    /// makes: "Set layers along ridge 12".
    pub fn step_name(&self, action: &Action) -> String {
        use crate::words::{count, number, numbered};
        use Action::*;
        let part = |part: &usize| match self.state.project.parts.get(*part) {
            Some(part) => format!("part '{}'", part.name),
            None => format!("part {part}"),
        };
        let patches = |keys: &[(usize, u32)]| {
            let numbers: Vec<usize> = keys
                .iter()
                .filter_map(|&(part, triangle)| self.patch_of_key(part, triangle))
                .collect();
            numbered("patch", &numbers, 4)
        };
        let ridges = |ids: &[u32]| numbered("ridge", ids, 4);
        let file = |path: &PathBuf| {
            path.file_name().map_or_else(
                || path.display().to_string(),
                |n| n.to_string_lossy().into(),
            )
        };
        match action {
            New => "New project".into(),
            Open(path) => format!("Open {}", file(path)),
            Import { files, .. } => {
                let names: Vec<String> = files.iter().map(file).collect();
                format!("Import {}", names.join(", "))
            }
            AddShape(Source::Box { .. }) => "Add a box".into(),
            AddShape(Source::Sphere { .. }) => "Add a sphere".into(),
            AddShape(Source::UvSphere { .. }) => "Add a UV sphere".into(),
            AddShape(Source::Imported { from, .. }) => format!("Import {}", file(from)),
            SetShape(at, Source::Imported { .. }) => format!("Read {} from another file", part(at)),
            SetShape(at, _) => format!("Change the size of {}", part(at)),
            RemovePart(at) => format!("Remove {}", part(at)),
            RestorePart(at) => format!("Restore {} from its file", part(at)),
            RenamePart(at, name) => format!("Rename {} to '{name}'", part(at)),
            PartMeshSize(at, Some(size)) => {
                format!("Set the mesh size of {} to {}", part(at), number(*size))
            }
            PartMeshSize(at, None) => format!("Remove the mesh size of {}", part(at)),
            AddSizeRegion(region) => format!("Add a size region, a {}", region.shape.kind()),
            SetSizeRegion(at, _) => format!("Change size region {at}"),
            RemoveSizeRegion(at) => format!("Remove size region {at}"),
            SetOuterBox(Some(_)) => "Set the outer box".into(),
            SetOuterBox(None) => "Take the outer box away".into(),
            PartCurved(at, true) => format!("Fit {} to a smooth surface", part(at)),
            PartCurved(at, false) => format!("Keep {} on its flat triangles", part(at)),
            PatchesCurved(keys, true) => format!("Fit {} to a smooth surface", patches(keys)),
            PatchesCurved(keys, false) => {
                format!("Keep {} on the flat triangles", patches(keys))
            }
            LayerEnd { patch, .. } => format!(
                "Set how the layers end at a corner of {}",
                patches(std::slice::from_ref(patch))
            ),
            PartVisible(at, true) => format!("Show {}", part(at)),
            PartVisible(at, false) => format!("Hide {}", part(at)),
            PartOpacity(at, _) => format!("Set the opacity of {}", part(at)),
            PartTransform(at, _) => format!("Place {}", part(at)),
            DuplicatePart(at) => format!("Duplicate {}", part(at)),
            SetPatchMethod {
                part,
                triangle,
                method,
            } => format!(
                "Set {} to {}",
                patches(&[(*part, *triangle)]),
                method_label(*method).to_lowercase()
            ),
            SetPatchMethods {
                patches: keys,
                method,
            } => {
                format!(
                    "Set {} to {}",
                    patches(keys),
                    method_label(*method).to_lowercase()
                )
            }
            PatchLayers(keys, Some(_)) => {
                format!("Set the volume layers on {}", patches(keys))
            }
            PatchLayers(keys, None) => {
                format!("Remove the volume layers on {}", patches(keys))
            }
            PatchBoundary(keys, Some(name)) => {
                format!("Name the boundary on {} '{name}'", patches(keys))
            }
            PatchBoundary(keys, None) => {
                format!("Take the name of the boundary off {}", patches(keys))
            }
            RemoveConnectedFaces(_) => "Remove faces".into(),
            Cut { axis, at, .. } => {
                format!(
                    "Cut the parts at {} = {}",
                    ["x", "y", "z"][axis % 3],
                    number(*at)
                )
            }
            Knife { part: at, .. } | KnifeAlong { part: at, .. } => {
                format!("Cut a line into {}", part(at))
            }
            FillBorders(numbers) if numbers.is_empty() => {
                "Close all borders that lie in planes".into()
            }
            FillBorders(numbers) => format!("Close {}", numbered("border", numbers, 4)),
            SegmentSize(size) => format!("Set the size for all ridges to {}", number(*size)),
            RidgeSegments(ids, segments) => {
                format!(
                    "Give {} {}",
                    ridges(ids),
                    count(*segments as usize, "segment")
                )
            }
            RidgeSize(ids, size) => {
                format!(
                    "Set the segment size of {} to {}",
                    ridges(ids),
                    number(*size)
                )
            }
            RidgeGrowth(ids, ratio) => {
                format!("Set last / first of {} to {}", ridges(ids), number(*ratio))
            }
            ResetRidges(ids) => format!("Reset the segments of {}", ridges(ids)),
            LockRidges(ids, true) => format!("Lock {}", ridges(ids)),
            LockRidges(ids, false) => format!("Unlock {}", ridges(ids)),
            LinkRidges(ids, LinkSame::Segments) => {
                format!("Link {}: the same number of segments", ridges(ids))
            }
            LinkRidges(ids, LinkSame::Size) => {
                format!("Link {}: the same segment length", ridges(ids))
            }
            UnlinkRidges(ids) => format!("Unlink {}", ridges(ids)),
            ReverseRidges(ids) => format!("Reverse the growth of {}", ridges(ids)),
            CurveRidges(ids, true) => format!("Fit {} to a smooth curve", ridges(ids)),
            CurveRidges(ids, false) => format!("Keep {} straight", ridges(ids)),
            NameRidge(id, name) if name.is_empty() => format!("Remove the name of ridge {id}"),
            NameRidge(id, name) => format!("Name ridge {id} '{name}'"),
            RidgeLayers(sides, setting) => {
                let mut ids: Vec<u32> = sides.iter().map(|&(ridge, _)| ridge).collect();
                ids.dedup();
                match setting {
                    Some(_) => format!("Set layers along {}", ridges(&ids)),
                    None => format!("Remove the layers along {}", ridges(&ids)),
                }
            }
            RidgeFans(ids, Some(parts)) => format!(
                "Set a fan of {} along {}",
                count(*parts as usize, "part"),
                ridges(ids)
            ),
            RidgeFans(ids, None) => format!("Remove the fan along {}", ridges(ids)),
            AlignLayers(ids) => format!("Align the layers that meet those of {}", ridges(ids)),
            Detect { feature_angle, .. } => {
                format!("Detect ridges at {}°", number(*feature_angle))
            }
            ClearRidges => "Remove all ridges".into(),
            DeleteRidges { ridges: ids, .. } => format!("Delete {}", ridges(ids)),
            AddRidge(points) => format!("Add a ridge through {}", count(points.len(), "point")),
            Undo => "Undo".into(),
            Redo => "Redo".into(),
            GenerateSurface { .. } => "Generate the surface mesh".into(),
            CancelSurface => "Cancel the surface mesh".into(),
            GenerateVolume { .. } => "Generate the volume mesh".into(),
            ImproveVolume { .. } => "Improve the volume mesh again".into(),
            CancelVolume => "Cancel the volume mesh".into(),
            Save(path) => format!("Save {}", file(path)),
            ExportSurface(path) | ExportVolume(path) | ExportPart(_, path) => {
                format!("Export {}", file(path))
            }
        }
    }

    /// Say that a setting is no longer being dragged: its next change is a
    /// new undo step.
    pub fn end_drag(&mut self) {
        self.journal.settle();
        self.dragging = None;
    }

    /// Whether a ridge becomes a curve through its points (guide 6.4).
    pub fn ridge_curved(&self, ridge: usize) -> bool {
        self.ridges().lines()[ridge].curved
    }

    /// Set whether ridges become curves through their points, on which
    /// their grid points are put, or stay the lines of edges they are.
    pub fn set_ridges_curved(&mut self, ridges: &[usize], curved: bool) {
        self.log(&Action::CurveRidges(self.ridge_ids(ridges), curved));
        self.change_ridges(None, |all| {
            for &ridge in ridges {
                all.set_curved(ridge, curved);
            }
        });
    }

    /// How a ridge is divided, in the direction of its points.
    pub fn ridge_rule(&self, ridge: usize) -> RidgeRule {
        self.ridges().lines()[ridge].rule
    }

    /// Change the division of the given ridges, and of the ridges linked
    /// to them, leaving locked ones as they are.
    fn change_rules(&mut self, ridges: &[usize], change: impl Fn(&mut RidgeRule)) {
        let mut changed = self.ridges().clone();
        changed.change_rules(&self.assembly.mesh, ridges, change);
        self.change_ridges(Some(Setting::Rule), |all| *all = changed);
    }

    /// The link of a ridge, if it is in one.
    pub fn ridge_link(&self, ridge: usize) -> Option<RidgeLink> {
        self.ridges().lines()[ridge].link
    }

    /// The ridges (by place) linked to a ridge, itself among them.
    pub fn linked_ridges(&self, ridge: usize) -> Vec<usize> {
        self.ridges().linked(ridge)
    }

    /// Link ridges, so that they are divided alike: they join the link of
    /// the first and take its rule (core `link`).
    pub fn link_ridges(&mut self, ridges: &[usize], same: LinkSame) -> Result<(), String> {
        let mut linked = self.ridges().clone();
        linked
            .link(&self.assembly.mesh, ridges, same)
            .map_err(|e| e.to_string())?;
        self.log(&Action::LinkRidges(self.ridge_ids(ridges), same));
        self.change_ridges(None, |all| *all = linked);
        Ok(())
    }

    /// Take ridges out of their links.
    pub fn unlink_ridges(&mut self, ridges: &[usize]) {
        self.log(&Action::UnlinkRidges(self.ridge_ids(ridges)));
        self.change_ridges(None, |all| all.unlink(ridges));
    }

    /// Let ridges grow the other way, each alone: a linked ridge runs the
    /// other way in its link, and the ridges linked to it stay as they are.
    pub fn reverse_ridges(&mut self, ridges: &[usize]) {
        self.log(&Action::ReverseRidges(self.ridge_ids(ridges)));
        self.change_ridges(None, |all| all.reverse_growth(ridges));
    }

    /// Give each of the ridges this number of segments.
    pub fn set_ridge_segments(&mut self, ridges: &[usize], segments: u32) {
        let ids = self.ridge_ids(ridges);
        self.log_setting(
            &format!("segments {ids:?}"),
            &Action::RidgeSegments(ids, segments.max(1)),
        );
        self.change_rules(ridges, |rule| {
            rule.segments = Some(segments.max(1));
            rule.size = None;
        });
    }

    /// Give each of the ridges segments of about this length.
    pub fn set_ridge_size(&mut self, ridges: &[usize], size: f64) {
        if size.is_finite() && size > 0.0 {
            let ids = self.ridge_ids(ridges);
            self.log_setting(&format!("size {ids:?}"), &Action::RidgeSize(ids, size));
            self.change_rules(ridges, |rule| {
                rule.segments = None;
                rule.size = Some(size);
            });
        }
    }

    /// Set the growth of the segments along each of the ridges.
    pub fn set_ridge_growth(&mut self, ridges: &[usize], ratio: f64) {
        if ratio.is_finite() {
            let ratio = ratio.clamp(*RATIO_RANGE.start(), *RATIO_RANGE.end());
            let ids = self.ridge_ids(ridges);
            self.log_setting(&format!("growth {ids:?}"), &Action::RidgeGrowth(ids, ratio));
            self.change_rules(ridges, |rule| rule.ratio = ratio);
        }
    }

    /// The layers on the sides of a ridge.
    pub fn ridge_layers(&self, ridge: usize) -> RidgeLayers {
        self.ridges().lines()[ridge].layers
    }

    /// The sides of ridges (by their place in the list) that face `patch`:
    /// the whole border of the patch.
    pub fn sides_facing(&self, patch: u32) -> Vec<(usize, RidgeSide)> {
        self.ridge_sides
            .iter()
            .enumerate()
            .flat_map(|(ridge, sides)| {
                RidgeSide::BOTH
                    .into_iter()
                    .filter(move |side| sides[side.index()] == Some(patch))
                    .map(move |side| (ridge, side))
            })
            .collect()
    }

    /// The sides of ridges (by their place in the list) that have layers.
    pub fn layered_sides(&self) -> Vec<(usize, RidgeSide)> {
        (0..self.ridges().lines().len())
            .flat_map(|ridge| RidgeSide::BOTH.into_iter().map(move |side| (ridge, side)))
            .filter(|&(ridge, side)| self.ridge_layers(ridge).side(side).is_some())
            .collect()
    }

    /// Set the layers on sides of ridges (ridges by their place in the
    /// list), or take them away. A side must have a patch of its own.
    pub fn set_layers(
        &mut self,
        sides: &[(usize, RidgeSide)],
        setting: Option<LayerSetting>,
    ) -> Result<(), String> {
        if let Some(setting) = setting {
            setting.check().map_err(|e| e.to_string())?;
        }
        for &(ridge, side) in sides {
            if self
                .ridge_sides
                .get(ridge)
                .and_then(|s| s[side.index()])
                .is_none()
            {
                return Err(format!(
                    "ridge {} has no patch of its own on its {side} side",
                    self.info.ridges[ridge].id
                ));
            }
        }
        let keys: Vec<(u32, RidgeSide)> = sides
            .iter()
            .map(|&(ridge, side)| (self.ridges().lines()[ridge].id, side))
            .collect();
        self.log_setting(
            &format!("layers {keys:?}"),
            &Action::RidgeLayers(keys, setting),
        );
        self.change_ridges(Some(Setting::Layers), |all| {
            for &(ridge, side) in sides {
                let mut layers = all.lines()[ridge].layers;
                layers.set(side, setting);
                all.set_layers(ridge, layers);
            }
        });
        Ok(())
    }

    /// The layers that new layers on `sides` would have to agree with:
    /// those that would end on the same end of a ridge as theirs, whose
    /// first height and growth they must have (layers 6.2). The first that
    /// is found, in the order of `sides`; `None` if they would meet none.
    pub fn layers_to_meet(&self, sides: &[(usize, RidgeSide)]) -> Option<LayerSetting> {
        if let Some((asked, met)) = &*self.met_layers.borrow()
            && asked == sides
        {
            return *met;
        }
        let met = self.find_layers_to_meet(sides);
        *self.met_layers.borrow_mut() = Some((sides.to_vec(), met));
        met
    }

    fn find_layers_to_meet(&self, sides: &[(usize, RidgeSide)]) -> Option<LayerSetting> {
        // Where layers end depends on which sides have layers, not on
        // their values: the sides are tried with layers of any values.
        let mut options = self.surface_options();
        let tried = LayerSetting {
            first_height: 1.0,
            growth: 1.0,
            layers: 1,
        };
        for &(ridge, side) in sides {
            let layers = options.layers.get_mut(ridge)?;
            if layers.side(side).is_none() {
                layers.set(side, Some(tried));
            }
        }
        let met = meeting_layers_of(&self.assembly.mesh, &self.graph, &options, sides).ok()?;
        met.into_iter()
            .find_map(|(other, side)| self.ridge_layers(other).side(side))
    }

    /// Give the layers that end on the same end of a ridge as the layers of
    /// `ridges` do, from its other side (layers 6.2), the same first height
    /// and growth as theirs, each keeping its number of layers. This can
    /// be undone. Returns how many sides changed.
    pub fn align_layers(&mut self, ridges: &[usize]) -> Result<usize, String> {
        let ids: Vec<u32> = ridges
            .iter()
            .map(|&r| self.ridges().lines()[r].id)
            .collect();
        self.log(&Action::AlignLayers(ids));
        let options = self.surface_options();
        let mut changes: Vec<(usize, RidgeSide, LayerSetting)> = Vec::new();
        for &ridge in ridges {
            for side in RidgeSide::BOTH {
                let Some(source) = self.ridge_layers(ridge).side(side) else {
                    continue;
                };
                let meeting =
                    meeting_layers(&self.assembly.mesh, &self.graph, &options, (ridge, side))
                        .map_err(|e| e.to_string())?;
                for (other, other_side) in meeting {
                    let Some(own) = self.ridge_layers(other).side(other_side) else {
                        continue;
                    };
                    let aligned = LayerSetting {
                        first_height: source.first_height,
                        growth: source.growth,
                        layers: own.layers,
                    };
                    if aligned != own && !changes.iter().any(|c| (c.0, c.1) == (other, other_side))
                    {
                        changes.push((other, other_side, aligned));
                    }
                }
            }
        }
        self.change_ridges(None, |all| {
            for &(ridge, side, setting) in &changes {
                let mut layers = all.lines()[ridge].layers;
                layers.set(side, Some(setting));
                all.set_layers(ridge, layers);
            }
        });
        Ok(changes.len())
    }

    /// Give the ridges equal segments that follow the size of the model.
    pub fn reset_ridge_rules(&mut self, ridges: &[usize]) {
        self.log(&Action::ResetRidges(self.ridge_ids(ridges)));
        self.change_rules(ridges, |rule| *rule = RidgeRule::default());
    }

    /// Lock or unlock the division of the given ridges, and of the ridges
    /// linked to them. Locking fixes the number of segments a ridge has
    /// now; in a link of the same size, the segment length.
    pub fn set_ridges_locked(&mut self, ridges: &[usize], locked: bool) {
        self.log(&Action::LockRidges(self.ridge_ids(ridges), locked));
        let linked = self
            .ridges()
            .linked_rules(&self.assembly.mesh, &self.ridge_targets);
        let rules: Vec<RidgeRule> = ridges
            .iter()
            .map(|&ridge| match self.ridge_link(ridge) {
                Some(_) => linked[ridge],
                None => RidgeRule {
                    segments: Some(self.grid_info.ridges[ridge].segments as u32),
                    size: None,
                    ..linked[ridge]
                },
            })
            .collect();
        self.change_ridges(None, |all| {
            for (&ridge, now) in ridges.iter().zip(rules) {
                let mut rule = all.lines()[ridge].rule;
                rule.locked = locked;
                if locked {
                    (rule.segments, rule.size) = (now.segments, now.size);
                }
                all.set_rule(ridge, rule);
            }
        });
    }

    /// Name a ridge, or take its name away with an empty name.
    pub fn set_ridge_name(&mut self, ridge: usize, name: &str) -> Result<(), String> {
        self.log(&Action::NameRidge(
            self.info.ridges[ridge].id,
            name.trim().to_string(),
        ));
        let mut named = self.ridges().clone();
        let name = name.trim();
        named
            .set_name(ridge, (!name.is_empty()).then_some(name))
            .map_err(|e| e.to_string())?;
        self.change_ridges(None, |all| *all = named);
        Ok(())
    }

    /// Replace all ridges by automatic detection with the current angles.
    pub fn detect(&mut self) -> bool {
        self.log(&Action::Detect {
            feature_angle: self.feature_angle,
            corner_angle: self.corner_angle,
        });
        let options = RidgeOptions {
            feature_angle_deg: self.feature_angle,
            corner_angle_deg: self.corner_angle,
        };
        let detected = RidgeSet::detect(self.mesh(), &options);
        self.change_ridges(None, |all| *all = detected)
    }

    /// Remove every ridge. Those along the borders of parts stay
    /// (ADR 0019).
    pub fn clear_ridges(&mut self) -> bool {
        self.log(&Action::ClearRidges);
        let mut left = self.ridges().clone();
        let all: Vec<usize> = (0..left.len()).collect();
        left.remove(self.mesh(), &all, self.corner_angle, &self.assembly.bounds);
        self.change_ridges(None, |all| *all = left)
    }

    /// How many of the given ridges run along the border of a part
    /// somewhere, where they stay when they are removed (ADR 0019).
    pub fn ridges_on_borders(&self, ridges: &[usize]) -> usize {
        let bounds = &self.assembly.bounds;
        let on_border = |pair: &[u32]| {
            let edge = (pair[0].min(pair[1]), pair[0].max(pair[1]));
            bounds.binary_search(&edge).is_ok()
        };
        ridges
            .iter()
            .filter_map(|&ridge| self.graph.ridges.get(ridge))
            .filter(|ridge| ridge.points.windows(2).any(on_border))
            .count()
    }

    /// Remove ridges by index.
    pub fn delete_ridges(&mut self, ridges: &[usize]) -> bool {
        self.log(&Action::DeleteRidges {
            ridges: self.ridge_ids(ridges),
            join_angle: self.corner_angle,
        });
        let mut left = self.ridges().clone();
        left.remove(
            self.mesh(),
            ridges,
            self.corner_angle,
            &self.assembly.bounds,
        );
        self.change_ridges(None, |all| *all = left)
    }

    /// The path along mesh edges that drawing from one point to another
    /// adds, with what it costs. Asking again from the same point with the
    /// same cost is cheap: the search is kept.
    pub fn path(&mut self, from: u32, to: u32, cost: PathCost) -> Option<(Vec<u32>, f64)> {
        let search = match &mut self.search {
            Some(search) if search.from() == from && search.cost() == cost => search,
            slot => slot.insert(PathSearch::new(&self.assembly.mesh, from, cost)),
        };
        let mesh = &self.assembly.mesh;
        let path = search.path_to(&self.net, mesh, to)?;
        Some((path, search.cost_to(&self.net, mesh, to)?))
    }

    /// The points of the surface that are points of a part.
    pub fn part_points(&self, part: usize) -> &[u32] {
        self.assembly.points.get(part).map_or(&[], Vec::as_slice)
    }

    /// The point of the surface nearest to a position; with `part`, among
    /// the points of that part. Of points equally near, the one with the
    /// smallest index.
    pub fn point_near(&self, position: [f64; 3], part: Option<usize>) -> Option<u32> {
        let points = &self.assembly.mesh.points;
        let position = glam::DVec3::from(position);
        let away =
            |&point: &u32| glam::DVec3::from(points[point as usize]).distance_squared(position);
        let nearest = |among: &mut dyn Iterator<Item = u32>| {
            among.min_by(|a, b| away(a).total_cmp(&away(b)).then(a.cmp(b)))
        };
        match part {
            Some(part) => nearest(&mut self.assembly.points.get(part)?.iter().copied()),
            None => nearest(&mut (0..points.len() as u32)),
        }
    }

    /// The line a ridge through the mesh edge `a`-`b` would take, run on
    /// from both its ends until it meets a ridge or itself, or turns by more
    /// than the corner angle; with `magnet` it keeps to the creases it meets
    /// (see [`RidgeSet::line_through_edge`]). Empty if the edge is part of a
    /// ridge.
    pub fn line_through_edge(&self, a: u32, b: u32, magnet: bool) -> Vec<u32> {
        self.ridges().line_through_edge(
            &self.net,
            self.mesh(),
            (a, b),
            self.corner_angle,
            magnet.then_some(self.feature_angle),
        )
    }

    /// Every edge of the mesh once, with the smaller point first.
    pub fn edges(&self) -> impl Iterator<Item = Edge> + '_ {
        self.net.edges()
    }

    /// Make a path of mesh points a ridge.
    pub fn add_ridge(&mut self, points: &[u32]) -> bool {
        self.log(&Action::AddRidge(points.to_vec()));
        let mut ridges = self.ridges().clone();
        ridges.add(&self.assembly.mesh, points);
        self.change_ridges(None, |all| *all = ridges)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// The patch that holds a triangle of a part's own surface: the key
    /// patches are told by in the log (ADR 0011).
    pub fn patch_of_key(&self, part: usize, triangle: u32) -> Option<usize> {
        self.assembly.patch_of_key(&self.graph, part, triangle)
    }

    /// How many steps can be undone, and how many done again.
    pub fn undo_steps(&self) -> (usize, usize) {
        (self.undo.len(), self.redo.len())
    }

    /// The corners, ridges and patches in numbers, as `pmesh ridges
    /// --json` prints them for the project: the ridges with their layers,
    /// the patches with their settings and whether they can be a
    /// structured grid.
    pub fn ridges_report(&self) -> RidgeReport {
        let mut report = self.info.clone();
        report.set_layers(self.ridges());
        let obstacles: Vec<Option<String>> = (0..self.graph.patches.len())
            .map(|patch| self.grid_obstacle(patch).map(str::to_string))
            .collect();
        report.set_grid_obstacles(&obstacles);
        report
    }

    /// The grid points on the ridges in numbers, as `pmesh points --json`
    /// prints them for the project: with the heights of layers where
    /// layers end against ridges.
    pub fn points_report(&self) -> PointsReport {
        let size = self
            .state
            .project
            .segment_size
            .unwrap_or(self.grid_info.size);
        describe_points(self.mesh(), self.ridges(), size, &self.layered_grid)
    }

    /// The borders of the surface of all parts in numbers, as `pmesh
    /// project borders --json` prints them.
    pub fn borders_report(&self) -> serde_json::Value {
        self.assembly
            .borders_report(&self.state.project, &self.borders)
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self) {
        self.journal.action(&Action::Undo);
        if let Some(previous) = self.undo.pop() {
            let same_surface = same_for_surface(&previous.state, &self.state);
            let only_regions = same_but_regions(&previous.state, &self.state);
            let now = std::mem::replace(&mut self.state, previous.state);
            self.redo.push(Step {
                state: now,
                name: previous.name,
            });
            self.dragging = None;
            if !only_regions {
                self.rebuild_after(same_surface);
            } else {
                self.keep_boundary_names();
            }
        }
    }

    pub fn redo(&mut self) {
        self.journal.action(&Action::Redo);
        if let Some(next) = self.redo.pop() {
            let same_surface = same_for_surface(&next.state, &self.state);
            let only_regions = same_but_regions(&next.state, &self.state);
            let now = std::mem::replace(&mut self.state, next.state);
            self.undo.push(Step {
                state: now,
                name: next.name,
            });
            self.dragging = None;
            if !only_regions {
                self.rebuild_after(same_surface);
            } else {
                self.keep_boundary_names();
            }
        }
    }

    /// What Undo takes back, in words.
    pub fn undo_name(&self) -> Option<&str> {
        self.undo.last().map(|step| step.name.as_str())
    }

    /// What Redo does again, in words.
    pub fn redo_name(&self) -> Option<&str> {
        self.redo.last().map(|step| step.name.as_str())
    }

    /// The steps that were done, the first first, and those that can be
    /// done again, the next first: the history that Undo and Redo go
    /// through.
    pub fn history(&self) -> (Vec<&str>, Vec<&str>) {
        let done = self.undo.iter().map(|step| step.name.as_str()).collect();
        let again = self
            .redo
            .iter()
            .rev()
            .map(|step| step.name.as_str())
            .collect();
        (done, again)
    }

    /// Whether the project has changed since it was opened or last saved.
    pub fn unsaved_changes(&self) -> bool {
        self.saved.0 != self.state || self.saved.1 != self.mesh_sizes()
    }

    fn mesh_sizes(&self) -> MeshSizes {
        MeshSizes {
            surface_max_size: self.surface_max_size,
            surface_growth: self.surface_growth,
            quad_threshold: self.quad_threshold,
            volume_max_size: self.volume_max_size,
            volume_growth: self.volume_growth,
            volume_cubes: self.volume_cubes,
            volume_joining: self.volume_joining,
            volume_improve_angle: self.volume_improve_angle,
            volume_improve_rounds: self.volume_improve_rounds,
        }
    }

    /// Where to save the project if it has not been saved: next to the
    /// file of the first part, named after it.
    pub fn default_path(&self) -> PathBuf {
        if let Some(path) = &self.path {
            return path.clone();
        }
        let first = self.state.project.parts.first();
        let folder = match first.map(|part| &part.source) {
            Some(Source::Imported { from, .. }) => from.parent().map(Path::to_path_buf),
            _ => None,
        };
        let name = first.map_or("project", |part| part.name.as_str());
        folder.unwrap_or_default().join(format!(
            "{name}{}",
            penguinmesh_core::project::PROJECT_EXTENSION
        ))
    }

    /// Save the project, with the surfaces of its imported parts in the
    /// geometry file next to it.
    pub fn save(&mut self, path: &Path) -> Result<(), String> {
        self.log(&Action::Save(path.to_path_buf()));
        let context = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        if !is_project_path(path) {
            return Err(context(&"a project file ends with .pmesh.json"));
        }
        let project = self.project_to_save();
        // The surface mesh is kept with what it was made from, so that
        // it need not be generated again when the project is opened.
        let mesh = self
            .generated
            .as_ref()
            .map(|generated| penguinmesh_core::geom::StoredMesh {
                recipe: generated.made_from.clone(),
                check: Some(generated.check.clone()),
                surface: generated.surface.clone(),
            });
        // The surfaces first: the project file names them.
        project
            .write_geometry_with(path, &self.state.surfaces, mesh.as_ref())
            .map_err(|e| context(&e))?;
        project.write(path).map_err(|e| context(&e))?;
        self.path = Some(path.to_path_buf());
        self.saved = (self.state.clone(), self.mesh_sizes());
        Ok(())
    }

    /// The project as it is saved: with the sizes of the meshes and the
    /// view.
    fn project_to_save(&self) -> Project {
        let mut project = self.state.project.clone();
        project.surface_max_size = Some(self.surface_max_size);
        project.surface_growth = Some(self.surface_growth);
        project.quad_threshold = Some(self.quad_threshold);
        project.view = self.view;
        project.volume_max_size = self.volume_max_size;
        project.volume_growth = Some(self.volume_growth);
        project.volume_cubes = self.volume_cubes;
        project.volume_joining = self.volume_joining;
        project.volume_improve_angle = Some(self.volume_improve_angle);
        project.volume_improve_rounds = Some(self.volume_improve_rounds);
        project
    }

    /// Take the surface mesh that was saved with the project at `path`, if
    /// it was made from the project as it is now (ADR 0016). Returns
    /// whether there was one.
    fn take_saved_surface(&mut self, path: &Path) -> bool {
        let Some(stored) = self.project_to_save().stored_surface_mesh(path) else {
            return false;
        };
        let surface = stored.surface;
        // It is the mesh of these patches and ridges.
        let patches = self.graph.patches.len();
        if surface.ridge_points.len() != self.graph.ridges.len()
            || surface.triangle_patch.len() != surface.mesh.triangles.len()
            || surface
                .triangle_patch
                .iter()
                .any(|&p| p as usize >= patches)
        {
            return false;
        }
        // Its measurements as they were saved; taken again if they are
        // not read.
        let check = stored.check.unwrap_or_else(|| {
            check_surface(
                self.mesh(),
                &self.graph,
                &self.grid,
                &self.surface_options(),
                &surface,
            )
        });
        let scene = self.surface_scene(&surface);
        // It was made from the project as it is, sizes and all.
        self.generated = Some(Generated {
            surface,
            check,
            scene,
            made_from: stored.recipe,
            made_with: self.surface_sizes(),
        });
        self.surface_stale = false;
        self.scene_version += 1;
        self.redraw_layers();
        self.refresh_layers();
        true
    }

    /// Add surface files as parts, without ridges. This can be undone.
    /// Returns the names of the new parts.
    pub fn import(&mut self, paths: &[PathBuf]) -> Result<Vec<String>, String> {
        self.log(&Action::Import {
            feature_angle: self.feature_angle,
            corner_angle: self.corner_angle,
            files: paths.to_vec(),
        });
        let mut state = self.state.clone();
        let mut names = Vec::new();
        for path in paths {
            let context = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
            let file = penguinmesh_core::files::absolute(path).map_err(|e| context(&e))?;
            // The error of a surface that cannot be read names its file.
            let surface = PartSurface::read(&file).map_err(|e| e.to_string())?;
            // The file is read once: the project keeps the surface.
            let source = Source::Imported {
                id: state.project.next_import_id(),
                from: file,
            };
            let part = state
                .project
                .add(None, source, &surface.mesh, RidgeSet::default())
                .map_err(|e| context(&e))?;
            names.push(state.project.parts[part].name.clone());
            state.surfaces.push(Arc::new(surface));
        }
        self.change(None, |current| *current = state);
        Ok(names)
    }

    /// Add a box or a sphere as a part, with its ridges detected. This can
    /// be undone. Returns the position of the new part.
    pub fn add_shape(&mut self, source: Source) -> Result<usize, String> {
        self.log(&Action::AddShape(source.clone()));
        let mesh = source.surface().map_err(|e| e.to_string())?.mesh;
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let size = source.suggested_mesh_size();
        let mut state = self.state.clone();
        let part = state
            .project
            .add(None, source, &mesh, ridges)
            .map_err(|e| e.to_string())?;
        state
            .project
            .set_mesh_size(part, size)
            .map_err(|e| e.to_string())?;
        state.surfaces.push(Arc::new(mesh.into()));
        self.change(None, |current| *current = state);
        Ok(part)
    }

    /// Give a box or a sphere other dimensions. Its ridges are detected
    /// again. This can be undone.
    pub fn set_shape(&mut self, part: usize, source: Source) -> Result<(), String> {
        self.log_setting(
            &format!("shape {part}"),
            &Action::SetShape(part, source.clone()),
        );
        if matches!(source, Source::Imported { .. }) {
            return Err("only boxes and spheres can be changed".into());
        }
        let mesh = source.surface().map_err(|e| e.to_string())?.mesh;
        // Ridges are found on the shape as it is placed: scaling
        // differently along the axes changes the angles.
        let placed = self.state.project.parts[part].transform.apply(&mesh);
        let ridges = RidgeSet::detect(&placed, &RidgeOptions::default());
        let mut state = self.state.clone();
        let entry = &mut state.project.parts[part];
        entry.source = source;
        entry.geometry = penguinmesh_core::recipe::GeometrySize::of(&mesh);
        state
            .project
            .set_ridges(part, &mesh, ridges)
            .map_err(|e| e.to_string())?;
        state.surfaces[part] = Arc::new(mesh.into());
        // A value dragged changes the shape many times: one step to undo.
        self.change(Some(Setting::Shape(part)), |current| *current = state);
        Ok(())
    }

    /// Remove from parts the connected faces that hold these triangles,
    /// each a part and a triangle of its own surface; what refers to the
    /// faces goes with them (see [`Project::remove_faces`]). This can be
    /// undone. Returns how many faces were removed.
    pub fn remove_connected_faces(&mut self, triangles: &[(usize, u32)]) -> Result<usize, String> {
        self.log(&Action::RemoveConnectedFaces(triangles.to_vec()));
        let mut seeds: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for &(part, triangle) in triangles {
            seeds
                .entry(self.has_part(part)?)
                .or_default()
                .push(triangle);
        }
        let mut state = self.state.clone();
        let mut removed = 0;
        for (part, seeds) in seeds {
            let surface = Arc::clone(&state.surfaces[part]);
            let faces = connected_faces(&surface.mesh, &seeds);
            let left = state
                .project
                .remove_faces(part, &surface, &faces)
                .map_err(|e| e.to_string())?;
            state.surfaces[part] = Arc::new(left);
            removed += faces.len();
        }
        self.change(None, |current| *current = state);
        Ok(removed)
    }

    /// Cut all parts at a plane across an axis and leave what lies on one
    /// side of it (see [`Project::cut_part`]); a part with nothing there is
    /// removed. A cut that would leave triangles without area, or make
    /// points that cannot be told from points beside the plane, is
    /// refused: points lie too near the plane to be cut apart from it. This can be undone. Returns what was done,
    /// in words, with how near the nearest point beside the plane lies.
    pub fn cut(&mut self, plane: Cut) -> Result<String, String> {
        let (mut done, beside) = self.cut_parts(plane)?;
        for said in beside.describe() {
            done.push_str(&format!("; {said}"));
        }
        Ok(done)
    }

    /// As [`Document::cut`]: what was done, and what the cut found and did
    /// beside the plane, apart.
    fn cut_parts(&mut self, plane: Cut) -> Result<(String, Beside), String> {
        self.log(&Action::Cut {
            axis: plane.axis,
            at: plane.at,
            keep_above: plane.keep_above,
            within: plane.within,
        });
        let at = format!("{} = {}", ["x", "y", "z"][plane.axis % 3], plane.at);
        let mut state = self.state.clone();
        let (mut cut, mut removed) = (0, 0);
        let mut beside = Beside::default();
        // From the last part on, so that removing one leaves the numbers
        // of those still to cut.
        for part in (0..state.project.parts.len()).rev() {
            let surface = Arc::clone(&state.surfaces[part]);
            match state
                .project
                .cut_part(part, &surface, &plane)
                .map_err(|e| e.to_string())?
            {
                CutPart::Untouched => {}
                CutPart::Cut(left, found) => {
                    if let Some(why) = found.refusal() {
                        return Err(format!(
                            "Part '{}' is not cut at {at}: {why}. Snap moves them onto it",
                            state.project.parts[part].name
                        ));
                    }
                    beside = beside.with(found);
                    state.surfaces[part] = Arc::new(left);
                    cut += 1;
                }
                CutPart::Gone => {
                    state.project.remove(part);
                    state.surfaces.remove(part);
                    removed += 1;
                }
            }
        }
        if cut == 0 && removed == 0 {
            return Err(format!(
                "Nothing is cut at {at}: the parts lie on the side that stays"
            ));
        }
        if state.project.parts.is_empty() {
            return Err(format!(
                "Nothing would be left at {at}: the parts lie on the side that goes"
            ));
        }
        self.change(None, |current| *current = state);
        let parts = |count: usize| match count {
            1 => "1 part".to_string(),
            _ => format!("{count} parts"),
        };
        let done = match removed {
            0 => format!("Cut {} at {at}", parts(cut)),
            _ => format!(
                "Cut {} at {at}; removed {}, of which nothing is left",
                parts(cut),
                parts(removed)
            ),
        };
        Ok((done, beside))
    }

    /// Cut all parts at planes across axes, one after the other, and close
    /// the borders in each plane with faces, added as a part (see
    /// [`Document::cut`] and [`Document::fill_borders`]). All of it is one
    /// step to undo. If a plane cuts nothing, nothing is done; if a border
    /// cannot be closed, what was done until then stays, and the reason is
    /// told. Returns what was done, in words.
    pub fn cut_and_close(&mut self, planes: &[Cut]) -> Result<String, String> {
        let (before, undone) = (self.state.clone(), self.undo.len());
        let at = |plane: &Cut| format!("{} = {}", ["x", "y", "z"][plane.axis % 3], plane.at);
        let (mut caps, mut turned): (Vec<String>, Vec<String>) = Default::default();
        let mut failed = None;
        let mut beside = Beside::default();
        for plane in planes {
            match self.cut_parts(*plane) {
                Ok((_, found)) => beside = beside.with(found),
                Err(message) => {
                    // Back to where it began.
                    if self.undo.len() > undone {
                        self.undo.truncate(undone);
                        self.change(None, |state| *state = before);
                        self.undo.truncate(undone);
                    }
                    return Err(message);
                }
            }
            let numbers: Vec<usize> = (0..self.borders.len())
                .filter(|&number| self.borders[number].plane == Some((plane.axis, plane.at)))
                .collect();
            if numbers.is_empty() {
                continue;
            }
            match self.close_borders(&numbers) {
                Ok(closed) => {
                    caps.push(format!("'{}'", closed.cap));
                    turned.extend(closed.turned);
                }
                Err(message) => {
                    failed = Some(format!(
                        "the border at {} could not be closed: {message}",
                        at(plane)
                    ));
                    break;
                }
            }
        }
        // One step to undo.
        self.undo.truncate(undone + 1);
        let planes: Vec<String> = planes.iter().map(at).collect();
        if let Some(step) = self.undo.get_mut(undone) {
            step.name = format!("Cut and close at {}", planes.join(" and "));
        }
        let mut done = format!("Cut at {}", planes.join(" and "));
        match caps.len() {
            0 => {}
            1 => done.push_str(&format!(", closed with part {}", caps[0])),
            _ => done.push_str(&format!(", closed with parts {}", caps.join(" and "))),
        }
        if let Some(failed) = failed {
            done.push_str(&format!("; {failed}"));
        }
        if !turned.is_empty() {
            turned.dedup();
            done.push_str(&format!("; turned over {}", turned.join(", ")));
        }
        for said in beside.describe() {
            done.push_str(&format!("; {said}"));
        }
        Ok(done)
    }

    /// The borders of the surface of all parts: the edges with one
    /// triangle that hang together, as around a hole.
    pub fn borders(&self) -> &[Border] {
        &self.borders
    }

    /// Close borders with faces, added as a part (see
    /// [`Project::close_borders`]): those with the numbers given, or
    /// without numbers all that lie in a plane across an axis. This can be
    /// undone. Returns what was done, in words.
    pub fn fill_borders(&mut self, numbers: &[usize]) -> Result<String, String> {
        let closed = self.close_borders(numbers)?;
        let mut done = format!(
            "Closed {} with part '{}'",
            match closed.borders {
                1 => "1 border".to_string(),
                count => format!("{count} borders"),
            },
            closed.cap
        );
        if !closed.turned.is_empty() {
            done.push_str(&format!(
                "; turned over the faces of {} that faced the other way",
                closed.turned.join(", ")
            ));
        }
        Ok(done)
    }

    /// Close borders as [`Document::fill_borders`] does.
    fn close_borders(&mut self, numbers: &[usize]) -> Result<ClosedBorders, String> {
        self.log(&Action::FillBorders(numbers.to_vec()));
        let chosen: Vec<&Border> = if numbers.is_empty() {
            self.borders.iter().filter(|b| b.plane.is_some()).collect()
        } else {
            numbers
                .iter()
                .map(|&number| {
                    self.borders
                        .get(number)
                        .ok_or(format!("There is no border {number}"))
                })
                .collect::<Result<_, _>>()?
        };
        if chosen.is_empty() {
            return Err("No border lies in a plane across an axis".into());
        }
        let mut state = self.state.clone();
        let closed = state
            .project
            .close_borders(&state.surfaces, &self.assembly, &chosen, None)
            .map_err(|e| e.to_string())?;
        let done = ClosedBorders {
            borders: chosen.len(),
            cap: state.project.parts[closed.cap].name.clone(),
            turned: closed
                .turned
                .iter()
                .map(|(part, _)| format!("'{}'", state.project.parts[*part].name))
                .collect(),
        };
        for (part, surface) in closed.turned {
            state.surfaces[part] = Arc::new(surface);
        }
        state.surfaces.push(Arc::new(closed.surface));
        self.change(None, |current| *current = state);
        Ok(done)
    }

    /// Remove a part with its ridges. This can be undone.
    pub fn remove_part(&mut self, part: usize) -> bool {
        self.log(&Action::RemovePart(part));
        self.change(None, |state| {
            state.project.remove(part);
            state.surfaces.remove(part);
        })
    }

    /// The segment length that was asked for on a ridge: the size set for
    /// it, the size its own number of segments gives, or else the size it
    /// follows (that of the project or of its part).
    pub fn ridge_size_asked(&self, ridge: usize) -> f64 {
        let rule = self.ridge_rule(ridge);
        match (rule.size, rule.segments) {
            (Some(size), _) => size,
            (None, Some(segments)) => self.info.ridges[ridge].length / f64::from(segments.max(1)),
            (None, None) => self
                .ridge_targets
                .get(ridge)
                .copied()
                .unwrap_or_else(|| self.segment_size()),
        }
    }

    /// The part a triangle of the parts side by side belongs to.
    pub fn part_of_triangle(&self, triangle: usize) -> Option<usize> {
        self.assembly.part_of_triangle(triangle)
    }

    /// The triangle of the parts side by side that is `triangle` of the
    /// part's own surface.
    pub fn triangle_in_parts(&self, part: usize, triangle: u32) -> Option<usize> {
        let range = self.assembly.triangles.get(part)?;
        let t = range.start + triangle as usize;
        range.contains(&t).then_some(t)
    }

    /// The part a triangle of the parts side by side belongs to, and its
    /// number in the part's own surface.
    pub fn part_triangle(&self, triangle: usize) -> Option<(usize, u32)> {
        let part = self.assembly.part_of_triangle(triangle)?;
        Some((
            part,
            (triangle - self.assembly.triangles[part].start) as u32,
        ))
    }

    /// A place on the parts side by side, in the triangle `triangle` of
    /// them, as a place of the part the triangle belongs to: the part, and
    /// the place by the part's own points and triangles.
    pub fn own_place(&self, triangle: usize, place: Place) -> Option<(usize, Place)> {
        let (part, own_triangle) = self.part_triangle(triangle)?;
        let own = |point: u32| self.assembly.own_point(part, point);
        let place = match place {
            Place::Point(v) => Place::Point(own(v)?),
            Place::Edge(a, b, part) => Place::Edge(own(a)?, own(b)?, part),
            Place::Face(_, at) => Place::Face(own_triangle, at),
        };
        Some((part, place))
    }

    /// The patches of a part.
    pub fn patches_of_part(&self, part: usize) -> std::collections::BTreeSet<usize> {
        let none = std::collections::BTreeSet::new();
        self.assembly.triangles.get(part).map_or(none, |range| {
            range
                .clone()
                .map(|t| self.graph.triangle_patch[t] as usize)
                .collect()
        })
    }

    /// The middle of a part and the radius of a sphere around it that
    /// holds it, in the coordinates of the parts.
    pub fn part_sphere(&self, part: usize) -> Option<([f64; 3], f64)> {
        let mesh = &self.assembly.mesh;
        let mut points = self.assembly.points.get(part)?.iter();
        let first = mesh.points[*points.next()? as usize];
        let points = points.map(|&point| &mesh.points[point as usize]);
        let (min, max) = points.fold((first, first), |(min, max), p| {
            (
                std::array::from_fn(|k| min[k].min(p[k])),
                std::array::from_fn(|k| max[k].max(p[k])),
            )
        });
        let middle = std::array::from_fn(|k| 0.5 * (min[k] + max[k]));
        let radius = 0.5
            * (0..3)
                .map(|k| (max[k] - min[k]).powi(2))
                .sum::<f64>()
                .sqrt();
        Some((middle, radius))
    }

    /// Along how many edges parts are joined: the border edges of
    /// different parts that lie on each other (ADR 0018).
    pub fn joined_edges(&self) -> usize {
        self.assembly.seams.len()
    }

    /// The part a ridge lies on; `ridge` counts the ridges as `graph` has
    /// them.
    pub fn part_of_ridge(&self, ridge: usize) -> Option<usize> {
        self.assembly
            .part_of_line(&self.graph.ridges.get(ridge)?.points)
    }

    /// The part a patch belongs to.
    pub fn part_of_patch(&self, patch: usize) -> Option<usize> {
        self.patch_part
            .get(patch)
            .copied()
            .filter(|&part| part != usize::MAX)
    }

    /// How messages name a patch: its number, as the outliner lists it
    /// under its part, with the name of the part.
    pub fn patch_name(&self, patch: usize) -> String {
        self.assembly.patch_name(&self.graph, patch)
    }

    /// The name of the part a patch lies on.
    pub fn patch_part(&self, patch: usize) -> Option<String> {
        let (part, _) = self.assembly.patch_key(&self.graph, patch)?;
        self.assembly.names.get(part).cloned()
    }

    /// The volume layers on a patch (theory: layers 7.1).
    pub fn patch_layers(&self, patch: usize) -> Option<LayerSetting> {
        self.info.patches.get(patch).and_then(|info| info.layers)
    }

    /// Set the volume layers on patches, or take them away.
    /// The surface mesh does not depend on them and stays as it is. This
    /// can be undone; dragging a value is one undo step.
    pub fn set_patch_layers(
        &mut self,
        patches: &[usize],
        layers: Option<LayerSetting>,
    ) -> Result<(), String> {
        if let Some(layers) = layers {
            layers.check().map_err(|e| e.to_string())?;
        }
        let keys = patches
            .iter()
            .map(|&patch| {
                self.assembly
                    .patch_key(&self.graph, patch)
                    .ok_or_else(|| format!("there is no patch {patch}"))
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.log_setting(
            &format!("patch layers {keys:?}"),
            &Action::PatchLayers(keys, layers),
        );
        let mut project = self.state.project.clone();
        for &patch in patches {
            project
                .set_patch_layers(&self.assembly, &self.graph, patch, layers)
                .map_err(|e| e.to_string())?;
        }
        self.change(Some(Setting::PatchLayers), |state| state.project = project);
        Ok(())
    }

    /// The name of the boundary on a patch, where one is set: without
    /// one it is named by its part.
    pub fn patch_boundary(&self, patch: usize) -> Option<&str> {
        self.info.patches.get(patch)?.boundary.as_deref()
    }

    /// What the boundary is named on every patch: the name set for it, or
    /// that of its part.
    pub fn boundary_names(&self) -> Vec<String> {
        self.assembly.boundary_names(&self.graph)
    }

    /// Name the boundary on patches, or take their names away. Neither
    /// mesh depends on the names: they stay as they are. This can be
    /// undone.
    pub fn set_patch_boundary(
        &mut self,
        patches: &[usize],
        name: Option<&str>,
    ) -> Result<(), String> {
        if let Some(name) = name {
            penguinmesh_core::project::check_boundary_name(name).map_err(|e| e.to_string())?;
        }
        let keys = patches
            .iter()
            .map(|&patch| {
                self.assembly
                    .patch_key(&self.graph, patch)
                    .ok_or_else(|| format!("there is no patch {patch}"))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let action = Action::PatchBoundary(keys, name.map(str::to_string));
        self.doing = Some(self.step_name(&action));
        self.journal.action(&action);
        let mut project = self.state.project.clone();
        for &patch in patches {
            project
                .set_patch_boundary(&self.assembly, &self.graph, patch, name)
                .map_err(|e| e.to_string())?;
        }
        self.change(None, |state| state.project = project);
        Ok(())
    }

    /// How the faces of a patch are made.
    pub fn patch_method(&self, patch: usize) -> PatchMethod {
        self.info
            .patches
            .get(patch)
            .map_or(PatchMethod::default(), |info| info.method)
    }

    /// Why a patch cannot be a structured grid of quadrilaterals with the
    /// ridges and their division as they are, or `None` if it can
    /// (quad-surface-meshing 6.1).
    pub fn grid_obstacle(&self, patch: usize) -> Option<&str> {
        self.grid_obstacles
            .get_or_init(|| {
                structured_grid_obstacles(&self.assembly.mesh, &self.graph, &self.grid)
                    .unwrap_or_else(|e| vec![Some(e.to_string()); self.graph.patches.len()])
            })
            .get(patch)?
            .as_deref()
    }

    /// Set how the faces of a patch are made. The setting is kept by a
    /// triangle of the part's own surface that lies in the patch, so that
    /// it stays when the ridges change (ADR 0011). This can be undone. A
    /// patch that cannot be a structured grid as the ridges are is not
    /// set to one: the reason is given, and nothing changes.
    pub fn set_patch_method(&mut self, patch: usize, method: PatchMethod) -> Result<(), String> {
        let (part, triangle) = self
            .assembly
            .patch_key(&self.graph, patch)
            .ok_or_else(|| format!("there is no patch {patch}"))?;
        self.log(&Action::SetPatchMethod {
            part,
            triangle,
            method,
        });
        if method == PatchMethod::StructuredQuads
            && let Some(reason) = self.grid_obstacle(patch)
        {
            return Err(format!(
                "{} cannot be a structured grid: {reason}",
                self.patch_name(patch)
            ));
        }
        let mut project = self.state.project.clone();
        project
            .set_patch_method(&self.assembly, &self.graph, patch, method)
            .map_err(|e| e.to_string())?;
        self.change(None, |state| state.project = project);
        Ok(())
    }

    /// Set how the faces of several patches are made, as one step to undo.
    /// A structured grid is refused, and nothing is changed, if any of the
    /// patches cannot be one; the message names each with its reason.
    pub fn set_patch_methods(
        &mut self,
        patches: &[usize],
        method: PatchMethod,
    ) -> Result<(), String> {
        let keys = patches
            .iter()
            .map(|&patch| {
                self.assembly
                    .patch_key(&self.graph, patch)
                    .ok_or_else(|| format!("there is no patch {patch}"))
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.log(&Action::SetPatchMethods {
            patches: keys,
            method,
        });
        if method == PatchMethod::StructuredQuads {
            let refused: Vec<String> = patches
                .iter()
                .filter_map(|&patch| {
                    self.grid_obstacle(patch)
                        .map(|reason| format!("{}: {reason}", self.patch_name(patch)))
                })
                .collect();
            if !refused.is_empty() {
                // One patch a line: the reasons have semicolons of their own.
                return Err(format!(
                    "{} of the patches cannot be a structured grid:\n{}",
                    refused.len(),
                    refused.join("\n")
                ));
            }
        }
        let mut project = self.state.project.clone();
        for &patch in patches {
            project
                .set_patch_method(&self.assembly, &self.graph, patch, method)
                .map_err(|e| e.to_string())?;
        }
        self.change(None, |state| state.project = project);
        Ok(())
    }

    /// Give a part a mesh size of its own, or let it follow the sizes of
    /// the project with `None`. This can be undone; dragging the value is
    /// one undo step.
    pub fn set_part_mesh_size(&mut self, part: usize, size: Option<f64>) {
        self.log_setting(
            &format!("mesh size {part}"),
            &Action::PartMeshSize(part, size),
        );
        let mut project = self.state.project.clone();
        if project.set_mesh_size(part, size).is_ok() {
            self.change(Some(Setting::Size), |state| state.project = project);
        }
    }

    /// Whether the points of the surface mesh go onto the curved surface on
    /// a patch (guide 6.4).
    pub fn patch_curved(&self, patch: usize) -> bool {
        self.info
            .patches
            .get(patch)
            .and_then(|info| info.curved)
            .unwrap_or(false)
    }

    /// Put the points of the surface mesh of patches onto the curved
    /// surface made from the triangles of their parts, or leave them on the
    /// flat triangles (guide 6.4), as one step to undo.
    pub fn set_patches_curved(&mut self, patches: &[usize], curved: bool) -> Result<(), String> {
        let keys = patches
            .iter()
            .map(|&patch| {
                self.assembly
                    .patch_key(&self.graph, patch)
                    .ok_or_else(|| format!("there is no patch {patch}"))
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.log(&Action::PatchesCurved(keys, curved));
        let mut project = self.state.project.clone();
        for &patch in patches {
            project
                .set_patch_curved(&self.assembly, &self.graph, patch, curved)
                .map_err(|e| e.to_string())?;
        }
        self.change(None, |state| state.project = project);
        Ok(())
    }

    /// Set how the layers along ridges end at a corner of a patch (layers
    /// 5.1, input 7): along the ridge beside them, not along it, or as
    /// the angle there decides (`None`). `point` is the corner, a point of
    /// the assembled surface. This can be undone.
    pub fn set_corner_end(
        &mut self,
        point: u32,
        patch: usize,
        along: Option<bool>,
    ) -> Result<(), String> {
        let key = self
            .assembly
            .patch_key(&self.graph, patch)
            .ok_or_else(|| format!("there is no patch {patch}"))?;
        let own = self
            .assembly
            .own_point(key.0, point)
            .ok_or_else(|| format!("point {point} is not on the part of patch {patch}"))?;
        let mut project = self.state.project.clone();
        project
            .set_corner_end(&self.assembly, &self.graph, point, patch, along)
            .map_err(|e| e.to_string())?;
        self.log(&Action::LayerEnd {
            corner: (key.0, own),
            patch: key,
            along,
        });
        self.change(None, |state| state.project = project);
        Ok(())
    }

    /// Score a line into a part as it is drawn over the part seen from the
    /// position `eye` (see [`score_seen`] and [`Project::score_part`]):
    /// in straight `pieces`, each as looks along it, with places told by
    /// the points and triangles of the part. The part gets points along
    /// the line wherever it is seen under it, joined by edges, and keeps
    /// its shape, its ridges and the settings of its patches. With
    /// `through`, a point of the part closer to the line than `snap` is
    /// taken to be on it. This can be undone. Returns what was done, in
    /// words.
    pub fn score(
        &mut self,
        part: usize,
        eye: [f64; 3],
        pieces: &[Vec<Glance>],
        through: bool,
        snap: f64,
    ) -> Result<String, String> {
        let snap = if through { snap } else { 0.0 };
        self.log(&Action::Knife {
            part,
            eye,
            pieces: pieces.to_vec(),
            through,
            snap,
        });
        self.scored(part, |mesh| {
            if through {
                let corners = pieces.first().map_or(&[][..], |corners| corners);
                score_through_within(mesh, eye, corners, snap)
            } else {
                score_seen(mesh, eye, pieces)
            }
        })
    }

    /// Score a line into a part along its surface, through `places` on
    /// it: between two of them the line follows the surface in the plane
    /// through both that holds the direction `along` (see
    /// [`score_within`]). A position is put on the nearest place of the
    /// surface of the part as it is placed; one closer to a point than
    /// `snap` is that point, and a point of the part closer to the line
    /// than `snap` is taken to be on it. This can be undone. Returns what
    /// was done, in words.
    pub fn score_along(
        &mut self,
        part: usize,
        along: [f64; 3],
        places: &[Spot],
        snap: f64,
    ) -> Result<String, String> {
        self.log(&Action::KnifeAlong {
            part,
            along,
            places: places.to_vec(),
            snap,
        });
        let placed = self.state.project.parts[part]
            .transform
            .apply(&self.state.surfaces[part].mesh);
        let tree = Bvh::new(
            (placed.triangles.iter())
                .map(|t| t.map(|v| placed.points[v as usize]))
                .collect(),
        );
        let places: Vec<Place> = places
            .iter()
            .map(|&place| match place {
                Spot::Point(point) if (point as usize) < placed.points.len() => {
                    Ok(Place::Point(point))
                }
                Spot::Point(point) => Err(format!("the part has no point {point}")),
                Spot::At(at) => Place::near_within(&placed, &tree, at, snap)
                    .ok_or_else(|| "the part has no faces".to_string()),
            })
            .collect::<Result<_, _>>()?;
        self.scored(part, |mesh| {
            score_within(mesh, &places, Sight::Along(along), snap)
        })
    }

    /// Put the line that `score` cuts into the surface of a part in place
    /// of the part, as one step that can be undone, and note the numbers
    /// of the points along the line, as ridges are drawn through them.
    fn scored(
        &mut self,
        part: usize,
        score: impl FnOnce(&TriMesh) -> Result<Scored, penguinmesh_core::Error>,
    ) -> Result<String, String> {
        let mut state = self.state.clone();
        let surface = Arc::clone(&state.surfaces[part]);
        let (scored, line) = state
            .project
            .score_part(part, &surface, score)
            .map_err(|e| e.to_string())?;
        let numbers: Vec<String> = (line.lines.iter())
            .map(|line| {
                let numbers: Vec<String> = line.iter().map(u32::to_string).collect();
                format!("points {}", numbers.join(","))
            })
            .collect();
        self.journal.note(&format!("line: {}", numbers.join("; ")));
        let name = &state.project.parts[part].name;
        let Some(scored) = scored else {
            return Ok(format!(
                "The line runs along edges of '{name}' already: nothing to cut"
            ));
        };
        let points: usize = line.lines.iter().map(Vec::len).sum();
        let points = crate::words::count(points, "point");
        let mut done = match line.lines.len() {
            1 => format!("Cut a line of {points} into '{name}'"),
            lines => format!("Cut {lines} lines of {points} into '{name}'"),
        };
        done.push_str(&format!(
            ": {}",
            crate::words::count(scored.mesh.triangles.len(), "triangle")
        ));
        if line.skipped > 0 {
            done.push_str(&format!(
                "; {} stretches were left out, where the surface does not go on under the line",
                line.skipped
            ));
        }
        state.surfaces[part] = Arc::new(scored);
        self.change(None, |current| *current = state);
        Ok(done)
    }

    /// Read an imported part again from the file it came from, in place of
    /// the surface the project keeps (see [`Project::restore_part`]): it
    /// comes without ridges and settings of patches, as when it was
    /// imported. This can be undone. Returns what was done, in words.
    pub fn restore_part(&mut self, part: usize) -> Result<String, String> {
        self.log(&Action::RestorePart(part));
        let mut state = self.state.clone();
        let surface = state
            .project
            .restore_part(part)
            .map_err(|e| e.to_string())?;
        let done = format!(
            "Read '{}' again from its file: {} triangles",
            state.project.parts[part].name,
            surface.mesh.triangles.len()
        );
        state.surfaces[part] = Arc::new(surface);
        self.change(None, |current| *current = state);
        Ok(done)
    }

    /// Put the points of a part's surface mesh onto the curved surface made
    /// from its triangles, or leave them on the flat triangles (guide 6.4),
    /// on all its patches. This can be undone.
    pub fn set_part_curved(&mut self, part: usize, curved: bool) {
        self.log(&Action::PartCurved(part, curved));
        self.change(None, |state| state.project.set_curved(part, curved));
    }

    /// Move, turn, scale or mirror a part (ADR 0012). This can be undone;
    /// dragging a value is one undo step.
    pub fn set_part_transform(&mut self, part: usize, transform: Transform) -> Result<(), String> {
        self.log_setting(
            &format!("transform {part}"),
            &Action::PartTransform(part, transform),
        );
        let mut project = self.state.project.clone();
        project
            .set_transform(part, transform)
            .map_err(|e| e.to_string())?;
        self.change(Some(Setting::Transform(part)), |state| {
            state.project = project
        });
        Ok(())
    }

    /// Add a copy of a part with its ridges and settings, at the same
    /// place (ADR 0012). This can be undone. Returns the position of the
    /// copy.
    pub fn duplicate_part(&mut self, part: usize) -> Result<usize, String> {
        self.log(&Action::DuplicatePart(part));
        let mut state = self.state.clone();
        let copy = state
            .project
            .duplicate(part, None)
            .map_err(|e| e.to_string())?;
        state.surfaces.push(state.surfaces[part].clone());
        self.change(None, |current| *current = state);
        Ok(copy)
    }

    pub fn rename_part(&mut self, part: usize, name: &str) -> Result<(), String> {
        self.log(&Action::RenamePart(part, name.trim().to_string()));
        let mut project = self.state.project.clone();
        project
            .rename(part, name.trim())
            .map_err(|e| e.to_string())?;
        self.change(None, |state| state.project = project);
        Ok(())
    }

    /// Show or hide a part. Hidden parts are meshed all the same, so this
    /// keeps the generated mesh, and it is not an undo step.
    pub fn set_part_visible(&mut self, part: usize, visible: bool) {
        if self.state.project.parts[part].visible != visible {
            self.log(&Action::PartVisible(part, visible));
            self.state.project.parts[part].visible = visible;
            for step in self.undo.iter_mut().chain(&mut self.redo) {
                if let Some(entry) = step.state.project.parts.get_mut(part) {
                    entry.visible = visible;
                }
            }
            self.rebuild_scene();
        }
    }

    /// Let the parts behind a part show through it: 1 hides them, smaller
    /// values let them show. Like hiding, this is not an undo step.
    pub fn set_part_opacity(&mut self, part: usize, opacity: f64) {
        let opacity = opacity.clamp(MIN_OPACITY, 1.0);
        if self.state.project.parts[part].opacity != opacity {
            self.log_setting(
                &format!("opacity {part}"),
                &Action::PartOpacity(part, opacity),
            );
            self.state.project.parts[part].opacity = opacity;
            for step in self.undo.iter_mut().chain(&mut self.redo) {
                if let Some(entry) = step.state.project.parts.get_mut(part) {
                    entry.opacity = opacity;
                }
            }
            self.rebuild_scene();
        }
    }

    /// The size regions: where the volume mesh is to be finer.
    pub fn size_regions(&self) -> &[SizeRegion] {
        &self.state.project.size_regions
    }

    /// Add a size region. Returns its number.
    pub fn add_size_region(&mut self, region: SizeRegion) -> Result<usize, String> {
        region.check().map_err(|e| e.to_string())?;
        self.log(&Action::AddSizeRegion(region));
        self.change(None, |state| state.project.size_regions.push(region));
        Ok(self.size_regions().len() - 1)
    }

    /// Give a size region another shape or size; while a value is dragged,
    /// as one step to undo.
    pub fn set_size_region(&mut self, at: usize, region: SizeRegion) -> Result<(), String> {
        if at >= self.size_regions().len() {
            return Err(format!("there is no size region {at}"));
        }
        region.check().map_err(|e| e.to_string())?;
        self.log_setting(
            &format!("size region {at}"),
            &Action::SetSizeRegion(at, region),
        );
        self.change(Some(Setting::Region(at)), |state| {
            state.project.size_regions[at] = region;
        });
        Ok(())
    }

    pub fn remove_size_region(&mut self, at: usize) -> Result<(), String> {
        if at >= self.size_regions().len() {
            return Err(format!("there is no size region {at}"));
        }
        self.log(&Action::RemoveSizeRegion(at));
        self.change(None, |state| {
            state.project.size_regions.remove(at);
        });
        Ok(())
    }

    /// The radius about the origin of the scene that holds all that is
    /// drawn: the scene, and the outer box while cubes fill it, which
    /// reaches beyond the parts.
    pub fn view_radius(&self) -> f32 {
        let Some(outer) = self.outer_box().filter(|_| self.volume_cubes) else {
            return self.scene.radius;
        };
        let far = outer.far();
        (0..8)
            .map(|n| {
                let corner = [0, 1, 2].map(|k| {
                    if n >> k & 1 == 0 {
                        outer.min[k]
                    } else {
                        far[k]
                    }
                });
                self.scene.to_local(corner).length()
            })
            .fold(self.scene.radius, f32::max)
    }

    /// The middle and the radius of a sphere about the outer box, while
    /// cubes fill it.
    pub fn outer_box_sphere(&self) -> Option<([f64; 3], f64)> {
        let outer = self.outer_box().filter(|_| self.volume_cubes)?;
        let far = outer.far();
        let middle = [0, 1, 2].map(|k| 0.5 * (outer.min[k] + far[k]));
        let radius = 0.5
            * (0..3)
                .map(|k| (far[k] - outer.min[k]).powi(2))
                .sum::<f64>()
                .sqrt();
        Some((middle, radius))
    }

    /// The outer box of the volume mesh, if one is set.
    pub fn outer_box(&self) -> Option<OuterBox> {
        self.state.project.volume_outer_box
    }

    /// Set the outer box, or take it away; while a value is dragged, as
    /// one step to undo.
    pub fn set_outer_box(&mut self, outer: Option<OuterBox>) -> Result<(), String> {
        if let Some(outer) = &outer {
            outer.check().map_err(|e| e.to_string())?;
        }
        self.log_setting("outer box", &Action::SetOuterBox(outer));
        if let (None, Some(before)) = (outer, self.outer_box()) {
            self.outer_box_before = Some(before);
        }
        let dragged = (outer.is_some() && self.outer_box().is_some()).then_some(Setting::OuterBox);
        self.change(dragged, |state| state.project.volume_outer_box = outer);
        Ok(())
    }

    /// The outer box a new one starts as: the one that was taken away
    /// last, if there was one; else about the parts, as far from them on
    /// every side as they are large, with largest cubes of a sixth of its
    /// longest side.
    pub fn default_outer_box(&self) -> OuterBox {
        if let Some(before) = self.outer_box_before {
            return before;
        }
        let (min, max) = (self.mesh().bounding_box())
            .map_or(([-0.5; 3], [0.5; 3]), |bounds| (bounds.min, bounds.max));
        let extent = (0..3)
            .map(|k| max[k] - min[k])
            .fold(0.0, f64::max)
            .max(1.0e-9);
        let round = |x: f64| {
            if x == 0.0 {
                return x;
            }
            let unit = 10f64.powf(x.abs().log10().floor() - 1.0);
            (x / unit).round() * unit
        };
        let size = round(0.5 * extent);
        OuterBox {
            min: [0, 1, 2].map(|k| round(min[k] - extent)),
            max: [0, 1, 2].map(|k| round(max[k] + extent)),
            size,
        }
    }

    /// The size region a new one starts as: a box of side 1 about the
    /// origin, with half the size of the segments on the ridges.
    pub fn default_size_region(&self) -> SizeRegion {
        SizeRegion {
            shape: RegionShape::Box {
                min: [-0.5; 3],
                max: [0.5; 3],
            },
            size: 0.5 * self.segment_size(),
        }
    }

    /// The box a new one starts as: of side 1 about the origin.
    pub fn default_box(&self) -> Source {
        Source::Box {
            min: [-0.5; 3],
            max: [0.5; 3],
        }
    }

    /// The sphere a new one starts as: of diameter 1 about the origin.
    pub fn default_sphere(&self) -> Source {
        Source::Sphere {
            center: [0.0; 3],
            radius: 0.5,
            subdivisions: penguinmesh_core::primitive::SPHERE_SUBDIVISIONS,
        }
    }

    /// A UV sphere as large as [`Document::default_sphere`].
    pub fn default_uv_sphere(&self) -> Source {
        use penguinmesh_core::primitive::{UV_SPHERE_RINGS, UV_SPHERE_SEGMENTS};
        let Source::Sphere { center, radius, .. } = self.default_sphere() else {
            unreachable!("a sphere");
        };
        Source::UvSphere {
            center,
            radius,
            segments: UV_SPHERE_SEGMENTS,
            rings: UV_SPHERE_RINGS,
        }
    }
}

/// Half the diagonal of the box around a mesh.
fn radius(mesh: &TriMesh) -> f32 {
    mesh.bounding_box().map_or(1.0, |bb| {
        let d: f64 = (0..3).map(|k| (bb.max[k] - bb.min[k]).powi(2)).sum();
        (0.5 * d.sqrt()) as f32
    })
}

/// A round segment size that divides a model of this radius into a few
/// dozen segments across.
fn default_size(radius: f32) -> f64 {
    let size = f64::from(radius) * 2.0 / 30.0;
    let unit = 10f64.powf(size.log10().floor());
    (size / unit).round() * unit
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A surface file that cannot be read is named once in the message.
    #[test]
    fn a_file_that_cannot_be_read_is_named_once() {
        let file = std::env::temp_dir().join(format!("pmesh-gui-bad-{}.stl", std::process::id()));
        std::fs::write(
            &file,
            "solid bad\nfacet normal 0 0 1\nouter loop\nvertex 0.0 0.0 x\n",
        )
        .unwrap();
        let name = file.display().to_string();
        let Err(opened) = Document::open(&file) else {
            panic!("the file was opened");
        };
        assert_eq!(opened.matches(&name).count(), 1, "{opened}");
        let mut document = Document::empty().unwrap();
        let imported = document.import(std::slice::from_ref(&file)).unwrap_err();
        assert_eq!(imported.matches(&name).count(), 1, "{imported}");
        std::fs::remove_file(&file).unwrap();
    }
    /// A task and its result are the same after they were written as
    /// bytes and read back, as a web page sends them to its worker: the
    /// meshes of the sample with layers come out equal to the last bit.
    #[test]
    fn tasks_and_results_survive_being_sent() {
        use crate::background::{Task, from_bytes, to_bytes};
        fn sent<T: serde::Serialize + serde::de::DeserializeOwned>(what: &T) -> T {
            from_bytes(&to_bytes(what).unwrap()).unwrap()
        }
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.surface_max_size = 0.2;
        let ridge = doc.ridges().find("12").unwrap();
        let setting = LayerSetting {
            first_height: 0.005,
            growth: 1.2,
            layers: 4,
        };
        doc.set_layers(&[(ridge, RidgeSide::Left)], Some(setting))
            .unwrap();

        let made = doc.surface_task().run(&mut |_| true);
        let from_sent = sent(&doc.surface_task()).run(&mut |_| true);
        assert!(made.is_ok(), "{made:?}");
        assert!(made == from_sent, "the task changed on the way");
        assert!(sent(&made) == made, "the result changed on the way");
        let (surface, _) = made.unwrap();
        assert!(!surface.layers.sides.is_empty());
        assert!(surface.layers.sides.iter().any(|side| side.place != 0));

        // A volume mesh with layers on every patch.
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.surface_max_size = 0.2;
        let all: Vec<usize> = (0..doc.graph.patches.len()).collect();
        doc.set_patch_layers(&all, Some(setting)).unwrap();
        let (surface, check) = doc.surface_task().run(&mut |_| true).unwrap();
        doc.surface_stale = false;
        let scene = doc.surface_scene(&surface);
        doc.generated = Some(Generated {
            surface,
            check,
            scene,
            made_from: String::new(),
            made_with: doc.surface_sizes(),
        });
        doc.volume_max_size = Some(0.4);
        let made = doc.volume_task().unwrap().run(&mut |_| true);
        let from_sent = sent(&doc.volume_task().unwrap()).run(&mut |_| true);
        assert!(made.is_ok(), "{:?}", made.as_ref().err());
        assert!(made == from_sent, "the task changed on the way");
        assert!(sent(&made) == made, "the result changed on the way");
        let (mesh, _) = made.unwrap();
        assert!(!mesh.prisms.is_empty());
    }

    use penguinmesh_core::spacing::RidgeRule;

    /// The sample, with the ridges that Detect finds on it.
    fn sample() -> Document {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        );
        Document::open_detected(Path::new(path))
    }

    // The angle at which detection splits ridges is a setting of the
    // detection alone: the surface mesh and its layers do not depend on
    // it (layers 6.2, 6.8).
    #[test]
    fn the_angle_of_detection_does_not_change_the_surface_mesh() {
        let mut doc = sample();
        let before = doc.surface_options();
        doc.corner_angle = 10.0;
        assert_eq!(doc.surface_options(), before);
        assert_eq!(
            before.layer_end_angle_deg,
            SurfaceOptions::DEFAULT_LAYER_END_ANGLE
        );
    }

    // How layers end at a corner of a patch is set from the window, shown
    // with the corners, and undone (layers 5.1, input 7).
    #[test]
    fn how_layers_end_at_a_corner_is_set_and_undone() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        let sides: Vec<(usize, RidgeSide)> = (0..doc.ridges().lines().len())
            .flat_map(|ridge| RidgeSide::BOTH.map(|side| (ridge, side)))
            .filter(|&(ridge, side)| doc.ridge_sides[ridge][side.index()].is_some())
            .take(1)
            .collect();
        let setting = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 3,
        };
        doc.set_layers(&sides, Some(setting)).unwrap();
        doc.end_drag();
        let corner = doc.patch_corners[0].clone();
        assert_eq!(corner.set, None);
        doc.set_corner_end(corner.point, corner.patch as usize, Some(!corner.along))
            .unwrap();
        let now = doc
            .patch_corners
            .iter()
            .find(|c| (c.point, c.patch) == (corner.point, corner.patch))
            .unwrap();
        assert_eq!((now.set, now.along), (Some(!corner.along), !corner.along));
        doc.undo();
        let back = doc
            .patch_corners
            .iter()
            .find(|c| (c.point, c.patch) == (corner.point, corner.patch))
            .unwrap();
        assert_eq!((back.set, back.along), (None, corner.along));
    }

    #[test]
    fn sample_opens_with_detected_ridges() {
        let doc = sample();
        assert_eq!(doc.graph.ridges.len(), 14);
        assert_eq!(doc.graph.patches.len(), 8);
        assert!(!doc.can_undo());
    }

    #[test]
    fn delete_draw_undo_redo() {
        let mut doc = sample();
        let ridge = doc.graph.ridges[0].points.clone();
        assert!(doc.delete_ridges(&[0]));
        assert_eq!(doc.graph.ridges.len(), 13);
        assert_eq!(doc.graph.patches.len(), 7);

        // Drawing between the ends of the deleted ridge brings it back.
        let (path, _) = doc
            .path(ridge[0], *ridge.last().unwrap(), PathCost::Magnet)
            .unwrap();
        assert_eq!(path, ridge);
        assert!(doc.add_ridge(&path));
        assert_eq!(doc.graph.ridges.len(), 14);

        doc.undo();
        assert_eq!(doc.graph.ridges.len(), 13);
        doc.undo();
        assert_eq!(doc.graph.ridges.len(), 14);
        assert!(!doc.can_undo());
        doc.redo();
        assert_eq!(doc.graph.ridges.len(), 13);
        assert!(doc.can_redo());
    }

    #[test]
    fn a_search_is_kept_for_one_start_and_one_cost() {
        let mut doc = sample();
        // Points 0 and 2 are opposite corners of the bottom of the box,
        // joined by the diagonal of its two triangles.
        assert_eq!(doc.mesh().points[0], [0.0, 0.0, 0.0]);
        assert_eq!(doc.mesh().points[2], [2.0, 1.0, 0.0]);
        let shortest = doc.path(0, 2, PathCost::Shortest).unwrap().0;
        let magnet = doc.path(0, 2, PathCost::Magnet).unwrap().0;
        assert_eq!(shortest, [0, 2]);
        assert_eq!(magnet.len(), 3);
        // Switching back and forth gives each cost its own paths.
        for _ in 0..2 {
            assert_eq!(doc.path(0, 2, PathCost::Shortest).unwrap().0, shortest);
            assert_eq!(doc.path(0, 2, PathCost::Magnet).unwrap().0, magnet);
        }
    }

    #[test]
    fn several_ridges_are_deleted_in_one_step() {
        let mut doc = sample();
        assert!(doc.delete_ridges(&[1, 4, 12]));
        assert_eq!(doc.graph.ridges.len(), 11);
        doc.undo();
        assert_eq!(doc.graph.ridges.len(), 14);
        assert!(!doc.can_undo());
    }

    #[test]
    fn drawing_an_existing_ridge_changes_nothing() {
        let mut doc = sample();
        let ridge = doc.graph.ridges[0].points.clone();
        assert!(!doc.add_ridge(&ridge));
        assert!(!doc.can_undo());
    }

    #[test]
    fn default_size_is_round() {
        assert!((default_size(15.0) - 1.0).abs() < 1e-12);
        assert!((default_size(0.37) - 0.02).abs() < 1e-12);
    }

    #[test]
    fn grid_points_follow_size_and_rules() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        assert_eq!(doc.grid_info.segments, 98);
        // Dragging the size is one undo step.
        doc.set_segment_size(0.1);
        assert!(doc.grid_info.segments > 98);
        doc.set_ridge_segments(&[0, 2], 4);
        doc.set_ridge_growth(&[0, 2], 3.0);
        let own = doc.ridge_rule(0);
        assert_eq!((own.segments, own.ratio, own.locked), (Some(4), 3.0, false));
        assert_eq!(doc.ridge_rule(2), own);
        assert_eq!(doc.grid[0].points.len(), 5);
        assert_eq!(doc.scene.grid_points.len() + 8, doc.grid_info.points);

        // The rule stays with the ridge when another ridge is deleted.
        let shape = doc.graph.ridges[2].points.clone();
        assert!(doc.delete_ridges(&[1]));
        let moved = doc.graph.ridges.iter().position(|r| r.points == shape);
        assert_eq!(doc.ridge_rule(moved.unwrap()), own);

        doc.undo(); // the deletion
        doc.undo(); // count and growth: settings changed in a row are one step
        assert_eq!(doc.ridge_rule(0), RidgeRule::default());
        doc.undo(); // both size changes
        assert!(!doc.can_undo());
        assert_ne!(doc.segment_size(), 0.1);
    }

    #[test]
    fn a_new_size_replaces_counts_set_by_hand_unless_locked() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.set_ridge_segments(&[0, 1], 40);
        doc.set_ridges_locked(&[1], true);
        // Ridge 2 is locked at the count it has, without setting one first.
        let auto = doc.grid_info.ridges[2].segments;
        doc.set_ridges_locked(&[2], true);
        assert_eq!(doc.ridge_rule(2).segments, Some(auto as u32));

        doc.set_segment_size(0.1);
        assert_eq!(doc.ridge_rule(0).segments, None); // follows the size again
        assert_eq!(doc.grid_info.ridges[0].segments, 10);
        assert_eq!(doc.grid_info.ridges[1].segments, 40); // locked
        assert_eq!(doc.grid_info.ridges[2].segments, auto);

        // Settings applied to several ridges skip the locked ones.
        doc.set_ridge_segments(&[0, 1, 2], 7);
        assert_eq!(doc.grid_info.ridges[0].segments, 7);
        assert_eq!(doc.grid_info.ridges[1].segments, 40);
        doc.set_ridges_locked(&[1], false);
        doc.set_ridge_segments(&[1], 7);
        assert_eq!(doc.grid_info.ridges[1].segments, 7);
    }

    #[test]
    fn linked_ridges_change_together_and_keep_alike_when_the_size_changes() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        // Ridge 0 has length 1 and ridge 1 length 2: 5 and 10 segments.
        doc.link_ridges(&[0, 1], LinkSame::Segments).unwrap();
        let segments = |doc: &Document| [0, 1].map(|ridge| doc.grid_info.ridges[ridge].segments);
        assert_eq!(segments(&doc), [8, 8]); // 7.5, rounded
        doc.set_ridge_segments(&[1], 12);
        assert_eq!(segments(&doc), [12, 12]);
        // A new size for the whole model: alike still.
        doc.set_segment_size(0.1);
        assert_eq!(segments(&doc), [15, 15]);
        // Locked, the link keeps its number.
        doc.set_ridges_locked(&[0], true);
        assert_eq!(doc.ridge_rule(1).segments, Some(15));
        assert!(doc.ridge_rule(1).locked);
        doc.set_ridges_locked(&[1], false);
        // Reversed alone, a ridge runs the other way in the link and grows
        // the other way; both reversed, the whole link does.
        doc.reverse_ridges(&[1]);
        doc.set_ridge_growth(&[0], 2.0);
        assert_eq!(doc.ridge_rule(1).ratio, 0.5);
        doc.reverse_ridges(&[0, 1]);
        assert_eq!(
            [doc.ridge_rule(0).ratio, doc.ridge_rule(1).ratio],
            [0.5, 2.0]
        );
        doc.undo();
        assert_eq!(doc.ridge_rule(0).ratio, 2.0);
        doc.unlink_ridges(&[1]);
        assert_eq!(doc.ridge_link(0), None);
        doc.undo();
        assert!(doc.ridge_link(0).is_some());
        // As the log tells it.
        doc.apply(&"unlink-ridges 0".parse().unwrap()).unwrap();
        assert_eq!(doc.ridge_link(1), None);
        doc.apply(&"link-ridges 1,0 size".parse().unwrap()).unwrap();
        assert_eq!(
            doc.ridge_link(0).map(|link| link.same),
            Some(LinkSame::Size)
        );
    }

    #[test]
    fn ridges_of_different_lengths_share_a_size() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        // Ridge 0 has length 1 and ridge 1 length 2.
        doc.set_ridge_size(&[0, 1], 0.3);
        assert_eq!(doc.grid_info.ridges[0].segments, 3);
        assert_eq!(doc.grid_info.ridges[1].segments, 7);
        assert_eq!(doc.ridge_rule(0).size, Some(0.3));
        // Setting a count replaces the size, and the other way around.
        doc.set_ridge_segments(&[0], 12);
        assert_eq!(doc.ridge_rule(0).size, None);
        doc.set_ridge_size(&[0], 0.5);
        assert_eq!(doc.ridge_rule(0).segments, None);
        assert_eq!(doc.grid_info.ridges[0].segments, 2);
        // A new size for the whole model takes over again.
        doc.set_segment_size(0.1);
        assert_eq!(doc.grid_info.ridges[0].segments, 10);
        assert_eq!(doc.grid_info.ridges[1].segments, 20);
    }

    #[test]
    fn saved_project_opens_with_the_same_ridges() {
        let mut doc = sample();
        doc.delete_ridges(&[3]);
        doc.set_segment_size(0.3);
        doc.set_ridge_segments(&[5], 9);
        doc.set_ridge_growth(&[5], 0.5);
        doc.set_ridges_locked(&[5], true);
        let folder = std::env::temp_dir().join(format!("pmesh-gui-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("case.pmesh.json");
        assert!(doc.save(&folder.join("case.json")).is_err());
        doc.save(&file).unwrap();
        assert_eq!(doc.path.as_deref(), Some(file.as_path()));

        let fresh = Document::open(&file).unwrap();
        assert_eq!(fresh.graph, doc.graph);
        assert_eq!(fresh.segment_size(), 0.3);
        assert_eq!(fresh.grid, doc.grid);
        assert!(!fresh.can_undo());
        std::fs::remove_dir_all(folder).unwrap();
    }

    // The fan of a ridge is a setting of the volume layers: it
    // is set and undone as other settings of ridges are, and leaves the
    // surface mesh what it is.
    #[test]
    fn the_fan_of_a_ridge_leaves_the_surface_mesh_as_it_is() {
        let mut doc = sample();
        doc.set_segment_size(0.25);
        doc.surface_max_size = 0.25;
        doc.start_surface();
        while doc.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!doc.surface_is_stale());
        assert_eq!(doc.ridge_fan(0), None);
        doc.set_fans(&[0, 1], Some(4)).unwrap();
        doc.end_drag();
        assert_eq!(doc.ridge_fan(0), Some(4));
        assert_eq!(doc.ridge_fan(1), Some(4));
        assert!(doc.generated.is_some() && !doc.surface_is_stale());
        assert!(doc.set_fans(&[0], Some(0)).is_err());
        doc.undo();
        assert_eq!(doc.ridge_fan(0), None);
        assert!(doc.generated.is_some() && !doc.surface_is_stale());
    }

    // ADR 0016: the surface mesh is saved with the project and is there
    // when the project is opened, with the volume layers made
    // on it; a project whose settings changed since has none.
    #[test]
    fn a_saved_project_opens_with_its_surface_mesh() {
        let mut doc = sample();
        doc.set_segment_size(0.25);
        doc.surface_max_size = 0.25;
        let setting = LayerSetting {
            first_height: 0.02,
            growth: 1.5,
            layers: 3,
        };
        doc.set_patch_layers(&[0], Some(setting)).unwrap();
        doc.end_drag();
        doc.start_surface();
        while doc.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let folder = std::env::temp_dir().join(format!("pmesh-gui-mesh-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("case.pmesh.json");
        doc.save(&file).unwrap();

        let mut fresh = Document::open(&file).unwrap();
        let (saved, read) = (
            doc.generated.as_ref().unwrap(),
            fresh.generated.as_ref().unwrap(),
        );
        assert_eq!(read.surface, saved.surface);
        assert_eq!(read.check, saved.check);
        assert!(!fresh.surface_is_stale());
        // The volume layers are made on it right away.
        assert!(fresh.is_layering());
        while !fresh.poll_layers() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!fresh.layers.as_ref().unwrap().layers.prisms.is_empty());
        // What the surface mesh does not depend on can change: the mesh
        // is still that of the project.
        fresh.set_patch_layers(&[0], None).unwrap();
        fresh.volume_growth = 0.4;
        fresh.set_part_visible(0, false);
        fresh.save(&file).unwrap();
        assert!(Document::open(&file).unwrap().generated.is_some());
        // A project saved with a mesh that is out of date opens without.
        fresh.set_segment_size(0.3);
        assert!(fresh.surface_is_stale());
        fresh.save(&file).unwrap();
        assert!(Document::open(&file).unwrap().generated.is_none());
        // So does one whose settings were changed from outside.
        fresh.undo();
        fresh.start_surface();
        while fresh.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        fresh.save(&file).unwrap();
        assert!(Document::open(&file).unwrap().generated.is_some());
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains("\"segment_size\": 0.25"), "{text}");
        std::fs::write(
            &file,
            text.replace("\"segment_size\": 0.25", "\"segment_size\": 0.26"),
        )
        .unwrap();
        assert!(Document::open(&file).unwrap().generated.is_none());
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn parts_are_added_hidden_and_removed() {
        let mut doc = sample();
        let triangles = doc.mesh().triangles.len();
        let box_ = doc.default_box();
        let Source::Box { min, max } = box_ else {
            panic!("a box");
        };
        // A new box is of side 1 about the origin.
        assert_eq!((min, max), ([-0.5; 3], [0.5; 3]));
        let part = doc.add_shape(box_).unwrap();
        assert_eq!(part, 1);
        assert_eq!(doc.project().parts[1].name, "box");
        assert_eq!(doc.mesh().triangles.len(), triangles + 12);
        assert_eq!(doc.graph.ridges.len(), 14 + 12);
        // Ridge numbers stay unique.
        let mut ids: Vec<u32> = doc.info.ridges.iter().map(|r| r.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 26);

        // A hidden part is not drawn, and it is not an undo step.
        let drawn = doc.scene.surface.len();
        doc.set_part_visible(1, false);
        assert_eq!(doc.scene.surface.len(), drawn - 12 * 3);
        assert!(!doc.scene.is_shown(doc.mesh().points.len() as u32 - 1));
        doc.undo(); // adding the box
        assert_eq!(doc.project().parts.len(), 1);
        doc.redo();
        assert!(!doc.project().parts[1].visible);

        // A new box gets a mesh size of its own, a fifteenth of its side,
        // which can be changed.
        let suggested = doc.project().parts[1].mesh_size.unwrap();
        assert_eq!(suggested, 0.067);
        let box_ridge = doc.graph.ridges.len() - 1;
        let coarse = doc.grid[box_ridge].points.len();
        doc.set_part_mesh_size(1, Some(suggested / 4.0));
        assert!(doc.grid[box_ridge].points.len() > coarse);
        doc.undo();
        assert_eq!(doc.grid[box_ridge].points.len(), coarse);
        doc.set_part_mesh_size(1, None);
        assert_eq!(doc.project().parts[1].mesh_size, None);
        doc.undo();

        // A see-through part goes to the second list of triangles.
        doc.set_part_visible(1, true);
        doc.set_part_opacity(1, 0.3);
        assert_eq!(doc.scene.transparent.len(), 12 * 3);
        assert_eq!(doc.scene.surface.len(), drawn - 12 * 3);
        doc.set_part_opacity(1, 0.0);
        assert_eq!(doc.project().parts[1].opacity, MIN_OPACITY);
        doc.set_part_visible(1, false);

        doc.rename_part(1, "farfield").unwrap();
        assert!(doc.rename_part(0, "farfield").is_err());
        let Source::Box { max, .. } = doc.project().parts[1].source.clone() else {
            panic!("a box");
        };
        doc.set_shape(
            1,
            Source::Box {
                min: [-10.0; 3],
                max,
            },
        )
        .unwrap();
        assert_eq!(doc.graph.ridges.len(), 26);
        assert!(doc.remove_part(0));
        assert_eq!(doc.project().parts[0].name, "farfield");
        assert_eq!(doc.mesh().triangles.len(), 12);
    }

    // Layers that end on the same end of a ridge from its two sides must
    // have the same first height and growth; aligning gives them those of
    // the selected ridge, each keeping its number of layers (layers 6.2).
    #[test]
    fn meeting_layers_are_aligned_with_undo() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/cases/cube.stl");
        let mut doc = Document::open_detected(Path::new(path));
        doc.set_segment_size(0.05);
        let mesh = doc.mesh().clone();
        let ridge = |on: &dyn Fn([f64; 3]) -> bool| {
            doc.graph
                .ridges
                .iter()
                .position(|r| r.points.iter().all(|&v| on(mesh.points[v as usize])))
                .unwrap()
        };
        let along_x = ridge(&|p| p[1] == 0.0 && p[2] == 0.0);
        let along_y = ridge(&|p| p[0] == 0.0 && p[2] == 0.0);
        let sides = |r: usize| -> Vec<(usize, RidgeSide)> {
            RidgeSide::BOTH.into_iter().map(|side| (r, side)).collect()
        };
        let five = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 5,
        };
        let other = LayerSetting {
            first_height: 0.02,
            growth: 1.3,
            layers: 3,
        };
        doc.set_layers(&sides(along_x), Some(five)).unwrap();
        doc.set_layers(&sides(along_y), Some(other)).unwrap();
        assert!(doc.layer_problem.is_some());
        assert!(doc.align_layers(&[along_x]).unwrap() > 0);
        assert!(doc.layer_problem.is_none(), "{:?}", doc.layer_problem);
        // The side that ends on the upright edge where the layers of the
        // other edge end too is aligned; the side on the bottom meets them
        // in a block at the corner, which needs no alignment, and stays.
        let after = doc.ridge_layers(along_y);
        let mut values: Vec<(f64, f64, u32)> = RidgeSide::BOTH
            .into_iter()
            .map(|side| after.side(side).unwrap())
            .map(|s| (s.first_height, s.growth, s.layers))
            .collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(values, [(0.01, 1.2, 3), (0.02, 1.3, 3)]);
        doc.undo();
        assert!(doc.layer_problem.is_some());
    }

    // New layers on a ridge are told the layers they would meet at an end
    // of a ridge, which they must agree with (layers 6.2).
    #[test]
    fn new_layers_are_told_the_layers_they_would_meet() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/cases/cube.stl");
        let mut doc = Document::open_detected(Path::new(path));
        doc.set_segment_size(0.05);
        let mesh = doc.mesh().clone();
        let ridge = |on: &dyn Fn([f64; 3]) -> bool| {
            doc.graph
                .ridges
                .iter()
                .position(|r| r.points.iter().all(|&v| on(mesh.points[v as usize])))
                .unwrap()
        };
        let along_x = ridge(&|p| p[1] == 0.0 && p[2] == 0.0);
        let along_y = ridge(&|p| p[0] == 0.0 && p[2] == 0.0);
        let far = ridge(&|p| p[1] == 1.0 && p[2] == 1.0);
        let sides = |r: usize| -> Vec<(usize, RidgeSide)> {
            RidgeSide::BOTH.into_iter().map(|side| (r, side)).collect()
        };
        // Without layers anywhere, there are none to meet.
        assert_eq!(doc.layers_to_meet(&sides(along_y)), None);
        let five = LayerSetting {
            first_height: 0.01,
            growth: 1.3,
            layers: 5,
        };
        doc.set_layers(&sides(along_x), Some(five)).unwrap();
        // Layers along the edge beside would end where those of the first
        // edge end; along the edge across the cube they would not.
        assert_eq!(doc.layers_to_meet(&sides(along_y)), Some(five));
        assert_eq!(doc.layers_to_meet(&sides(far)), None);
        // Nothing was changed by asking, and layers set with these values
        // fit the others.
        assert!(doc.ridge_layers(along_y).is_empty());
        doc.set_layers(&sides(along_y), Some(five)).unwrap();
        assert!(doc.layer_problem.is_none(), "{:?}", doc.layer_problem);
        // The answer follows the layers as they change.
        doc.undo();
        doc.undo();
        assert_eq!(doc.layers_to_meet(&sides(along_y)), None);
    }

    // A part can leave its surface mesh on its flat triangles, with undo.
    #[test]
    fn a_part_can_be_curved_with_undo() {
        // A part starts on its flat triangles.
        let mut doc = sample();
        assert!(!doc.project().parts[0].curved);
        assert!(doc.surface_options().patch_curved.iter().all(|&c| !c));
        doc.set_part_curved(0, true);
        assert!(doc.project().parts[0].curved);
        assert!(doc.surface_options().patch_curved.iter().all(|&c| c));
        doc.undo();
        assert!(!doc.project().parts[0].curved);
    }

    // Guide 6.4 by patch: the selected patches are set at once, as one
    // step to undo, and a patch that is not set is as its part says.
    #[test]
    fn patches_can_be_curved_with_undo() {
        let mut doc = sample();
        assert!(!doc.patch_curved(1));
        doc.set_patches_curved(&[1, 3], true).unwrap();
        let curved = doc.surface_options().patch_curved;
        let on: Vec<usize> = (0..curved.len()).filter(|&p| curved[p]).collect();
        assert_eq!(on, [1, 3]);
        assert!(doc.patch_curved(1) && doc.patch_curved(3) && !doc.patch_curved(0));
        assert_eq!(doc.project().parts[0].patch_curved.len(), 2);
        assert!(doc.set_patches_curved(&[1, 99], false).is_err());
        assert!(doc.patch_curved(1));
        doc.undo();
        assert!(doc.surface_options().patch_curved.iter().all(|&c| !c));
        assert!(!doc.can_undo());
    }

    // A part that was cut is read again from its file, without its ridges,
    // and Undo brings back what it was. A part that was read from no file
    // is refused.
    #[test]
    fn a_part_is_restored_from_its_file_with_undo() {
        let mut doc = sample();
        let whole = doc.mesh().clone();
        let plane = Cut {
            axis: 0,
            at: 0.5,
            keep_above: true,
            within: 0.0,
        };
        doc.cut_and_close(&[plane]).unwrap();
        let cut = doc.mesh().clone();
        assert_ne!(cut, whole);
        let refused = doc.restore_part(1).unwrap_err();
        assert!(refused.contains("there is no file cap"), "{refused}");
        let done = doc.restore_part(0).unwrap();
        assert!(done.starts_with("Read 'box_cylinder' again"), "{done}");
        assert_eq!(doc.project().parts.len(), 2);
        assert!(doc.project().parts[0].ridges.is_empty());
        assert_eq!(doc.assembly.part_mesh(0), whole);
        doc.undo();
        assert_eq!(doc.mesh(), &cut);
    }

    // Guide 6.4: a ridge is curved unless set otherwise; the grid points
    // are drawn where the mesh will have them, off the edges of a curved
    // ridge that is not straight.
    #[test]
    fn a_ridge_can_stay_straight_with_undo() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        let rim = (0..doc.graph.ridges.len())
            .find(|&r| doc.graph.ridges[r].is_closed())
            .unwrap();
        assert!(doc.ridge_curved(rim));
        let curved = doc.scene.grid_points.clone();
        doc.set_ridges_curved(&[rim], false);
        assert!(!doc.ridge_curved(rim));
        assert!(!doc.surface_options().ridge_curved[rim]);
        let straight = doc.scene.grid_points.clone();
        assert_eq!(curved.len(), straight.len());
        let moved = curved
            .iter()
            .zip(&straight)
            .filter(|(a, b)| a.position != b.position)
            .count();
        assert!(moved > 0);
        doc.undo();
        assert!(doc.ridge_curved(rim));
    }

    // The eyes of the surface mesh show what is drawn. Under a hidden part
    // nothing is: opening the eye of one patch shows the part with that
    // patch alone, opening that of the part shows all of it.
    #[test]
    fn showing_patches_of_a_hidden_part_shows_the_part() {
        let mut doc = sample();
        let drawn = |doc: &Document| -> Vec<usize> {
            let opacity = doc.surface_patch_opacity();
            (0..opacity.len()).filter(|&p| opacity[p] > 0.0).collect()
        };
        let all: Vec<usize> = (0..doc.graph.patches.len()).collect();
        doc.set_part_visible(0, false);
        assert!(drawn(&doc).is_empty());
        doc.show_surface_patches_of(0, &[2], true);
        assert!(doc.project().parts[0].visible);
        assert_eq!(drawn(&doc), [2]);
        // Hiding does not touch the part.
        doc.show_surface_patches_of(0, &[2], false);
        assert!(doc.project().parts[0].visible);
        assert!(drawn(&doc).is_empty());
        doc.set_part_visible(0, false);
        doc.show_surface_patches_of(0, &all, true);
        assert!(doc.project().parts[0].visible);
        assert_eq!(drawn(&doc), all);
        // Of a part that is shown, the other patches stay as they are.
        doc.show_surface_patches_of(0, &[1, 3], false);
        doc.show_surface_patches_of(0, &[3], true);
        assert!(!drawn(&doc).contains(&1) && drawn(&doc).contains(&3));
    }

    // A patch hidden in the surface mesh stays hidden while the ridges
    // change elsewhere, and is shown again on asking.
    #[test]
    fn patches_of_the_surface_mesh_are_shown_or_hidden() {
        let mut doc = sample();
        assert!(doc.surface_patch_shown(2));
        assert!(doc.hidden_surface_triangles().is_empty());
        doc.show_surface_patches(&[2], false);
        assert!(!doc.surface_patch_shown(2));
        // Its triangles, and no others, are not there to be picked.
        let hidden = doc.hidden_surface_triangles();
        let patch_of = &doc.graph.triangle_patch;
        assert!((0..patch_of.len()).all(|t| hidden[t] == (patch_of[t] == 2)));
        assert_eq!(doc.surface_patch_opacity()[2], 0.0);
        assert_eq!(doc.surface_patch_opacity()[1], 1.0);
        // Not something to undo.
        assert!(!doc.can_undo());
        doc.set_segment_size(0.05);
        assert!(!doc.surface_patch_shown(2));
        doc.show_surface_patches(&[2], true);
        assert!(doc.surface_patch_shown(2));
        assert_eq!(doc.surface_patch_opacity()[2], 1.0);
        // All patches of a part at once: the surface mesh then draws
        // nothing. It never draws the lines of the ridges; it draws their
        // grid points and corners, where the parts have them.
        doc.start_surface();
        let outcome = loop {
            if let Some(outcome) = doc.poll_surface() {
                break outcome;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        outcome.unwrap();
        let drawn = |doc: &Document| {
            let scene = &doc.generated.as_ref().unwrap().scene;
            (
                scene.surface.len(),
                scene.lines.len(),
                scene.grid_points.len(),
            )
        };
        let (faces, lines, points) = drawn(&doc);
        assert!(faces > 0 && points > 0);
        assert_eq!(lines, 0);
        let places = |points: &[crate::scene::PointInstance]| {
            let mut places: Vec<[f32; 3]> = points.iter().map(|p| p.position).collect();
            places.sort_by(|a, b| a.partial_cmp(b).expect("numbers"));
            places
        };
        let made = &doc.generated.as_ref().unwrap().scene;
        assert_eq!(places(&made.grid_points), places(&doc.scene.grid_points));
        assert!(!made.corners.is_empty());
        assert_eq!(places(&made.corners), places(&doc.scene.corners));
        let all: Vec<usize> = (0..doc.graph.patches.len()).collect();
        doc.show_surface_patches(&all, false);
        assert!(doc.surface_patch_opacity().iter().all(|&a| a == 0.0));
        assert_eq!(drawn(&doc), (0, 0, 0));
        doc.show_surface_patches(&all, true);
        assert_eq!(drawn(&doc), (faces, lines, points));
    }

    // The connected faces of a triangle are removed from its part, with
    // undo; a box keeps its faces.
    #[test]
    fn connected_faces_are_removed_with_undo() {
        let folder = std::env::temp_dir().join(format!("pmesh-gui-faces-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        // Two tetrahedra apart from each other.
        let mut obj = String::new();
        for x in [0.0, 3.0] {
            for p in [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ] {
                obj += &format!("v {} {} {}\n", p[0] + x, p[1], p[2]);
            }
        }
        for first in [1, 5] {
            for [a, b, c] in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
                obj += &format!("f {} {} {}\n", first + a, first + b, first + c);
            }
        }
        let path = folder.join("two.obj");
        std::fs::write(&path, obj).unwrap();
        let mut doc = Document::open_detected(&path);
        assert_eq!(doc.graph.ridges.len(), 12);
        assert_eq!(doc.remove_connected_faces(&[(0, 5)]), Ok(4));
        assert_eq!(doc.mesh().triangles.len(), 4);
        assert_eq!(doc.graph.ridges.len(), 6);
        assert_eq!(doc.project().parts[0].geometry.triangles, 4);
        doc.undo();
        assert_eq!(doc.mesh().triangles.len(), 8);
        doc.redo();
        assert_eq!(doc.mesh().triangles.len(), 4);
        // The faces of a box stay.
        let part = doc.add_shape(doc.default_box()).unwrap();
        assert!(doc.remove_connected_faces(&[(part, 0)]).is_err());
        assert_eq!(doc.mesh().triangles.len(), 4 + 12);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn parts_are_placed_and_duplicated_with_undo() {
        let mut doc = sample();
        let points = doc.mesh().points.clone();
        let ridges = doc.graph.ridges.len();
        let moved = Transform {
            scale: [-1.0, 1.0, 1.0],
            rotate: [0.0, 0.0, 90.0],
            translate: [5.0, 0.0, 0.0],
        };
        doc.set_part_transform(0, moved).unwrap();
        assert_eq!(doc.mesh().points[3], moved.point(points[3]));
        // The ridges stay, and so do their grid points in number.
        assert_eq!(doc.graph.ridges.len(), ridges);
        // A path search follows the moved surface.
        let (path, _) = doc.path(0, 3, PathCost::Magnet).unwrap();
        assert!(!path.is_empty());
        let bad = Transform {
            scale: [1.0, 0.0, 1.0],
            ..Transform::IDENTITY
        };
        assert!(doc.set_part_transform(0, bad).is_err());
        // Values set one after another while dragging are one step.
        let further = Transform {
            translate: [6.0, 0.0, 0.0],
            ..moved
        };
        doc.set_part_transform(0, further).unwrap();
        doc.set_part_transform(0, moved).unwrap();
        doc.end_drag();
        doc.undo();
        assert_eq!(doc.mesh().points, points);
        doc.redo();

        let copy = doc.duplicate_part(0).unwrap();
        assert_eq!(copy, 1);
        assert_eq!(doc.project().parts[1].transform, moved);
        assert_eq!(doc.graph.ridges.len(), 2 * ridges);
        assert_eq!(doc.mesh().points.len(), 2 * points.len());
        // The copy is placed on its own.
        doc.set_part_transform(1, Transform::IDENTITY).unwrap();
        doc.end_drag();
        assert_eq!(doc.mesh().points[points.len() + 3], points[3]);
        assert_eq!(doc.mesh().points[3], moved.point(points[3]));
        doc.undo();
        doc.undo();
        assert_eq!(doc.project().parts.len(), 1);
    }

    #[test]
    fn a_surface_file_is_imported_as_a_part() {
        let mut doc = sample();
        let path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/cases/cube.stl"
        ));
        assert_eq!(doc.import(&[path.to_path_buf()]).unwrap(), ["cube"]);
        // No ridges are made for a surface that is imported.
        assert_eq!(doc.graph.ridges.len(), 14);
        assert!(doc.project().parts[1].ridges.is_empty());
        assert!(doc.import(&[PathBuf::from("missing.stl")]).is_err());
        // A part is written as it was read.
        let file = std::env::temp_dir().join(format!("pmesh-gui-part-{}.obj", std::process::id()));
        doc.export_part(1, &file, VtkEncoding::Binary).unwrap();
        assert_eq!(
            penguinmesh_core::io::read_surface(&file)
                .unwrap()
                .triangles
                .len(),
            12
        );
        std::fs::remove_file(file).unwrap();
        assert_eq!(doc.project().parts.len(), 2);
    }

    #[test]
    fn ridges_can_be_named() {
        let mut doc = sample();
        doc.set_ridge_name(2, " inlet ").unwrap();
        assert_eq!(doc.info.ridges[2].name.as_deref(), Some("inlet"));
        assert!(doc.set_ridge_name(3, "inlet").is_err());
        assert!(doc.set_ridge_name(3, "7").is_err());
        // Deleting an earlier ridge moves it in the list but keeps number and name.
        doc.delete_ridges(&[0]);
        assert_eq!(doc.info.ridges[1].id, 2);
        assert_eq!(doc.info.ridges[1].name.as_deref(), Some("inlet"));
        doc.set_ridge_name(1, "").unwrap();
        assert_eq!(doc.info.ridges[1].name, None);
    }

    #[test]
    fn layers_are_set_undone_and_made() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.surface_max_size = 0.2;
        // Ridge 12 is the loop where the cylinder stands on the box.
        let ridge = doc.ridges().find("12").unwrap();
        let [left, right] = doc.ridge_sides[ridge];
        assert!(left.is_some() && right.is_some());
        let setting = LayerSetting {
            first_height: 0.005,
            growth: 1.2,
            layers: 4,
        };
        doc.set_layers(&[(ridge, RidgeSide::Left)], Some(setting))
            .unwrap();
        // Values set one after another while dragging are one step.
        let thicker = LayerSetting {
            layers: 6,
            ..setting
        };
        doc.set_layers(&[(ridge, RidgeSide::Left)], Some(thicker))
            .unwrap();
        doc.end_drag();
        assert_eq!(doc.ridge_layers(ridge).left, Some(thicker));
        doc.undo();
        assert!(doc.ridge_layers(ridge).is_empty());
        doc.redo();
        assert_eq!(doc.ridge_layers(ridge).left, Some(thicker));
        assert!(doc.layer_problem.is_none());
        let bad = LayerSetting {
            layers: 0,
            ..setting
        };
        assert!(
            doc.set_layers(&[(ridge, RidgeSide::Left)], Some(bad))
                .is_err()
        );
        doc.start_surface();
        let outcome = loop {
            if let Some(outcome) = doc.poll_surface() {
                break outcome;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        outcome.unwrap();
        let check = &doc.generated.as_ref().unwrap().check;
        assert!(check.required_hold(), "{check:?}");
        let layers = check.layers.as_ref().unwrap();
        assert_eq!(layers.sides[0].most, 6);
    }

    // A project saved with a ridge along the leading edge of the wing of
    // the test shapes had the trailing edge end in the middle of the loops
    // around the end faces. It opens, and the trailing edge drawn again
    // puts it right.
    #[test]
    fn a_project_whose_ridges_break_the_rules_opens_to_be_put_right() {
        let wing = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/cases/naca_wing.stl"
        );
        let doc = Document::open_detected(Path::new(wing));
        let mut project = doc.project().clone();
        let mut lines = project.parts[0].ridges.clone().into_lines();
        // The loops start at the leading edge, as they were left.
        for line in lines.iter_mut().filter(|line| line.is_closed()) {
            let last = line.points.len() - 1;
            let k = line
                .points
                .iter()
                .position(|&p| p == 80 || p == 81)
                .unwrap();
            let mut points = line.points[k..last].to_vec();
            points.extend_from_slice(&line.points[..=k]);
            line.points = points;
        }
        let mut leading = lines[0].clone();
        leading.id = 3;
        leading.points = vec![80, 81];
        lines.push(leading);
        project.parts[0].ridges = RidgeSet::from_lines(lines);
        let folder = std::env::temp_dir().join(format!("pmesh-gui-rules-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("wing.pmesh.json");
        project.write_geometry(&file, &doc.state.surfaces).unwrap();
        project.write(&file).unwrap();
        let mut opened = Document::open(&file).unwrap();
        assert!(opened.ridge_problem.is_some());
        opened.start_surface();
        let error = loop {
            if let Some(outcome) = opened.poll_surface() {
                break outcome.unwrap_err();
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert!(
            error.contains("ridges may only meet at their ends"),
            "{error}"
        );
        // The leading edge drawn again splits the loops at the trailing edge too.
        let leading = opened.ridges().find("3").unwrap();
        opened.delete_ridges(&[leading]);
        assert!(opened.add_ridge(&[80, 81]));
        opened.ridges().check(opened.mesh()).unwrap();
        assert_eq!(opened.graph.ridges.len(), 6);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    // A triangle tells its part, and a part its patches: a click in the
    // view selects the part under the pointer.
    #[test]
    fn parts_are_found_by_their_triangles() {
        let mut doc = sample();
        let box_part = doc
            .add_shape(Source::Box {
                min: [3.0, 0.0, 0.0],
                max: [4.0, 1.0, 1.0],
            })
            .unwrap();
        let last = doc.mesh().triangles.len() - 1;
        assert_eq!(doc.part_of_triangle(0), Some(0));
        assert_eq!(doc.part_of_triangle(last), Some(box_part));
        assert_eq!(doc.part_of_triangle(last + 1), None);
        let (body, cube) = (doc.patches_of_part(0), doc.patches_of_part(box_part));
        assert_eq!(cube.len(), 6);
        assert!(body.is_disjoint(&cube));
        assert_eq!(body.len() + cube.len(), doc.graph.patches.len());
    }

    // A line run on from an edge of the side of the cylinder, between the
    // circles at its ends, stops at both; added, the circles start there.
    #[test]
    fn a_ridge_is_run_on_from_an_edge() {
        let mut doc = sample();
        let (bottom, top) = (
            doc.ridges().find("12").unwrap(),
            doc.ridges().find("13").unwrap(),
        );
        let on =
            |doc: &Document, ridge: usize, v: u32| doc.ridges().lines()[ridge].points.contains(&v);
        let (a, b) = doc
            .edges()
            .find(|&(a, b)| {
                on(&doc, bottom, a) && on(&doc, top, b) || on(&doc, top, a) && on(&doc, bottom, b)
            })
            .expect("an edge from circle to circle");
        let line = doc.line_through_edge(a, b, true);
        assert_eq!(line, [a, b]);
        let before = doc.ridges().len();
        assert!(doc.add_ridge(&line));
        assert_eq!(doc.ridges().len(), before + 1);
        doc.ridges().check(doc.mesh()).unwrap();
        assert!(doc.line_through_edge(a, b, true).is_empty());
    }

    #[test]
    fn layers_are_drawn_before_they_are_made_and_copied_round_a_patch() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.surface_max_size = 0.2;
        let ridge = doc.ridges().find("12").unwrap();
        let patch = doc.ridge_sides[ridge][RidgeSide::Left.index()].unwrap();
        let setting = LayerSetting {
            first_height: 0.005,
            growth: 1.2,
            layers: 4,
        };
        assert!(doc.scene.layer_lines.is_empty());
        doc.set_layers(&[(ridge, RidgeSide::Left)], Some(setting))
            .unwrap();
        doc.end_drag();
        assert!(!doc.layer_preview.faces.is_empty());
        assert!(!doc.scene.layer_lines.is_empty());
        assert_eq!(doc.layer_preview.sides[0].most, 4);
        assert_eq!(doc.layered_sides(), [(ridge, RidgeSide::Left)]);
        // Copied to the whole border of the patch, as one step.
        let border = doc.sides_facing(patch);
        assert!(border.len() > 1 && border.contains(&(ridge, RidgeSide::Left)));
        for &(r, side) in &border {
            assert_eq!(doc.ridge_sides[r][side.index()], Some(patch));
        }
        doc.set_layers(&border, Some(setting)).unwrap();
        doc.end_drag();
        assert_eq!(doc.layered_sides(), border);
        doc.undo();
        assert_eq!(doc.layered_sides(), [(ridge, RidgeSide::Left)]);
        let all = doc.layered_sides();
        doc.set_layers(&all, None).unwrap();
        assert!(doc.layer_preview.faces.is_empty());
        assert!(doc.scene.layer_lines.is_empty());
    }

    #[test]
    fn surface_mesh_is_generated_and_dropped_when_ridges_change() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.surface_max_size = 0.2;
        doc.start_surface();
        assert!(doc.is_generating());
        let outcome = loop {
            if let Some(outcome) = doc.poll_surface() {
                break outcome;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        outcome.unwrap();
        let generated = doc.generated.as_ref().unwrap();
        assert!(generated.check.required_hold());
        assert_eq!(
            generated.scene.surface.len(),
            generated.surface.mesh.triangles.len() * 3
        );
        assert_eq!(generated.scene.origin, doc.scene.origin);

        let file = std::env::temp_dir().join(format!("pmesh-gui-{}.vtk", std::process::id()));
        doc.export_surface(&file, VtkEncoding::Ascii).unwrap();
        assert!(
            std::fs::read_to_string(&file)
                .unwrap()
                .contains("SCALARS patch")
        );
        std::fs::remove_file(file).unwrap();
        assert!(
            doc.export_surface(Path::new("mesh.ply"), VtkEncoding::Binary)
                .is_err()
        );

        // Saving writes the project file and its geometry file, and nothing
        // else. The surface mesh is kept in the geometry file (ADR 0016);
        // a volume mesh is written only where the user exports it. The
        // settings of the meshes are saved.
        let folder = std::env::temp_dir().join(format!("pmesh-gui-save-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let project = folder.join("case.pmesh.json");
        doc.view = Some(SavedView {
            target: [0.5, 0.25, 0.0],
            distance: 3.0,
            yaw_deg: -40.0,
            pitch_deg: 15.0,
            roll_deg: 70.0,
        });
        doc.volume_max_size = Some(0.4);
        doc.volume_growth = 0.1;
        doc.volume_improve_angle = 25.0;
        doc.volume_improve_rounds = 12;
        doc.save(&project).unwrap();
        let mut written: Vec<_> = std::fs::read_dir(&folder)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        written.sort();
        // The project file, and the geometry file with the surface of the
        // part imported from a file and the surface mesh.
        assert_eq!(written, ["case.pmesh.geom", "case.pmesh.json"]);
        let opened = Document::open(&project).unwrap();
        assert_eq!(
            opened.generated.as_ref().map(|g| &g.surface),
            doc.generated.as_ref().map(|g| &g.surface)
        );
        assert!(opened.volume.is_none());
        assert_eq!(opened.view, doc.view);
        assert_eq!(opened.surface_max_size, 0.2);
        assert_eq!(
            (opened.volume_max_size, opened.volume_growth),
            (Some(0.4), 0.1)
        );
        assert_eq!(
            (opened.volume_improve_angle, opened.volume_improve_rounds),
            (25.0, 12)
        );

        // Once the ridges change, the mesh stays to look at but is out of
        // date: nothing is made from it and it is not written out.
        doc.delete_ridges(&[0]);
        assert!(doc.generated.is_some() && doc.surface_is_stale());
        assert!(doc.start_volume().is_err());
        assert!(
            doc.export_surface(&folder.join("old.vtk"), VtkEncoding::Binary)
                .is_err()
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn surface_generation_reports_progress_and_can_be_cancelled() {
        let mut doc = sample();
        doc.set_segment_size(0.02);
        doc.surface_max_size = 0.02;
        doc.start_surface();
        // A mesh this fine takes long enough to be caught in the middle.
        let started = std::time::Instant::now();
        let progress = loop {
            let progress = doc.surface_progress().unwrap();
            if progress.triangles > 0 || started.elapsed().as_secs() > 20 {
                break progress;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        assert_eq!(progress.patches, 8);
        assert!(progress.triangles >= 140);
        doc.cancel_surface();
        assert!(!doc.is_generating());
        assert!(doc.generated.is_none());
        assert!(doc.poll_surface().is_none());
    }

    // The parts are cut at a plane and the border that leaves is closed,
    // each as one step that Undo takes back.
    #[test]
    fn parts_are_cut_and_their_borders_closed_with_undo() {
        let mut doc = sample();
        let before = doc.mesh().clone();
        assert!(doc.borders().is_empty());
        assert!(doc.fill_borders(&[]).is_err());
        let plane = Cut {
            axis: 0,
            at: 0.5,
            keep_above: true,
            within: 0.0,
        };
        assert_eq!(
            doc.cut(plane).unwrap(),
            "Cut 1 part at x = 0.5; the nearest point beside the plane is 0.2 from it"
        );
        assert!(doc.mesh().points.iter().all(|p| p[0] >= 0.5));
        assert!(!doc.report.topology.watertight);
        assert!(!doc.borders().is_empty());
        assert!(doc.borders().iter().all(|b| b.plane == Some((0, 0.5))));
        let closed = doc.fill_borders(&[]).unwrap();
        assert!(closed.ends_with("with part 'cap'"), "{closed}");
        assert_eq!(doc.project().parts.len(), 2);
        assert!(doc.report.topology.watertight);
        assert_eq!(doc.report.topology.misoriented_edges, 0);
        assert!(doc.borders().is_empty());
        // Nothing lies beyond the part.
        assert!(doc.cut(Cut { at: -50.0, ..plane }).is_err());
        doc.undo();
        assert_eq!(doc.project().parts.len(), 1);
        doc.undo();
        assert_eq!(doc.mesh(), &before);
    }

    // Cut and close at two planes in one go: the faces that closed the
    // first border are cut at the second plane with the part, the surface
    // is closed again, and all of it is one step to undo. A plane that
    // cuts nothing leaves everything as it was.
    #[test]
    fn parts_are_cut_and_closed_at_planes_as_one_step() {
        let mut doc = sample();
        let before = doc.mesh().clone();
        let plane = |axis: usize, at: f64| Cut {
            axis,
            at,
            keep_above: true,
            within: 0.0,
        };
        let beside = doc.cut_and_close(&[plane(0, 0.5), plane(1, -50.0)]);
        assert!(beside.unwrap_err().starts_with("Nothing is cut at y = -50"));
        assert_eq!(doc.mesh(), &before);
        assert!(!doc.can_undo());

        let done = doc.cut_and_close(&[plane(0, 0.5), plane(1, 0.5)]).unwrap();
        assert_eq!(
            done,
            "Cut at x = 0.5 and y = 0.5, closed with parts 'cap' and 'cap_2'; the nearest \
             point beside the plane is 0.0585 from it"
        );
        assert_eq!(doc.project().parts.len(), 3);
        assert!(doc.mesh().points.iter().all(|p| p[0] >= 0.5 && p[1] >= 0.5));
        assert!(doc.report.topology.watertight);
        assert_eq!(doc.report.topology.misoriented_edges, 0);
        assert!(doc.borders().is_empty());
        doc.undo();
        assert_eq!(doc.mesh(), &before);
        assert!(!doc.can_undo());
    }

    // ADR 0019: the border of a part always has a ridge. Delete and Clear
    // leave the ridges along it.
    #[test]
    fn ridges_along_the_border_of_a_part_stay() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/cases/flat_square.stl"
        );
        let mut doc = Document::open_detected(Path::new(path));
        assert_eq!(doc.graph.ridges.len(), 4);
        assert_eq!(doc.ridges_on_borders(&[0, 1]), 2);
        let before = doc.graph.ridges.clone();
        doc.delete_ridges(&[0, 1]);
        assert_eq!(doc.graph.ridges, before);
        doc.clear_ridges();
        assert_eq!(doc.graph.ridges, before);
        // A closed part has none.
        assert_eq!(sample().ridges_on_borders(&[0, 1, 2]), 0);
    }

    #[test]
    fn clearing_and_detecting_again() {
        let mut doc = sample();
        assert!(doc.clear_ridges());
        assert!(doc.graph.ridges.is_empty());
        assert_eq!(doc.graph.patches.len(), 1);
        assert!(doc.detect());
        assert_eq!(doc.graph.ridges.len(), 14);
    }

    #[test]
    fn several_patches_are_set_at_once_as_one_step() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        let patches: Vec<usize> = (0..doc.graph.patches.len()).collect();
        // Not every patch can be a grid: nothing changes, and the reasons
        // are given patch by patch.
        let refused = doc
            .set_patch_methods(&patches, PatchMethod::StructuredQuads)
            .unwrap_err();
        assert!(refused.contains("cannot be a structured grid"), "{refused}");
        let part = &doc.project().parts[0].name;
        assert!(
            refused.contains(&format!("\npatch 5 of part '{part}': its border")),
            "{refused}"
        );
        assert!(
            patches
                .iter()
                .all(|&p| doc.patch_method(p) == PatchMethod::Triangles)
        );
        doc.set_patch_methods(&[2, 3, 6], PatchMethod::QuadDominant)
            .unwrap();
        for p in 0..patches.len() {
            let expected = if [2, 3, 6].contains(&p) {
                PatchMethod::QuadDominant
            } else {
                PatchMethod::Triangles
            };
            assert_eq!(doc.patch_method(p), expected, "patch {p}");
        }
        // One undo takes all three back, and nothing before them.
        doc.undo();
        assert!(
            patches
                .iter()
                .all(|&p| doc.patch_method(p) == PatchMethod::Triangles)
        );
        assert_eq!(doc.segment_size(), 0.2);
        // As written to the log and read back.
        let action = Action::SetPatchMethods {
            patches: vec![(0, 4), (0, 6)],
            method: PatchMethod::QuadDominant,
        };
        let line = action.to_string();
        assert_eq!(line, "patch-methods quad-dominant 0:4,0:6");
        doc.apply(&line.parse().unwrap()).unwrap();
        assert_eq!(doc.patch_method(2), PatchMethod::QuadDominant);
        assert_eq!(doc.patch_method(3), PatchMethod::QuadDominant);
    }

    #[test]
    fn layers_of_the_volume_mesh_leave_the_surface_mesh_as_it_is() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.surface_max_size = 0.2;
        doc.start_surface();
        while doc.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!doc.surface_is_stale());
        let layers = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 4,
        };
        doc.set_patch_layers(&[2, 3], Some(layers)).unwrap();
        doc.end_drag();
        assert_eq!(doc.patch_layers(2), Some(layers));
        assert_eq!(doc.patch_layers(4), None);
        // The surface mesh does not depend on them, nor does taking the
        // change back and making it again.
        assert!(!doc.surface_is_stale());
        doc.undo();
        assert_eq!(doc.patch_layers(2), None);
        assert!(!doc.surface_is_stale());
        doc.redo();
        assert_eq!(doc.patch_layers(3), Some(layers));
        assert!(!doc.surface_is_stale());
        // As written to the log and read back.
        let action = Action::PatchLayers(vec![(0, 4)], None);
        let line = action.to_string();
        assert_eq!(line, "patch-layers 0:4 none");
        doc.apply(&line.parse().unwrap()).unwrap();
        assert_eq!(doc.patch_layers(2), None);
        assert_eq!(doc.patch_layers(3), Some(layers));
        // A change of the ridges does make it out of date.
        doc.set_segment_size(0.25);
        assert!(doc.surface_is_stale());
    }

    // Taken off the last patch that had them, the layers were gone but
    // their pictures stayed, and the view went on drawing them.
    #[test]
    fn the_layers_taken_off_the_last_patch_are_not_drawn_any_more() {
        let mut doc = sample();
        doc.set_segment_size(0.25);
        doc.surface_max_size = 0.25;
        let setting = LayerSetting {
            first_height: 0.02,
            growth: 1.5,
            layers: 3,
        };
        doc.set_patch_layers(&[0], Some(setting)).unwrap();
        doc.end_drag();
        doc.start_surface();
        while doc.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        while !doc.poll_layers() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let whole = doc.cut_surface(true, false).unwrap().surface.len();
        assert!(doc.cut_surface(false, true).is_some());
        assert!(doc.cut_surface(true, true).unwrap().surface.len() > whole);
        doc.set_patch_layers(&[0], None).unwrap();
        doc.end_drag();
        assert!(doc.layers.is_none() && !doc.is_layering());
        assert!(doc.cut_surface(false, true).is_none());
        assert_eq!(doc.cut_surface(true, true).unwrap().surface.len(), whole);
        let above = glam::Vec3::Z * 100.0;
        assert!(doc.pick_layers(above, -glam::Vec3::Z, false).is_none());
    }

    // The volume layers are made whenever they are set, with
    // what is wrong told; the layers along ridges they need can be set
    // from there, and the rest is filled once nothing is wrong.
    #[test]
    fn layers_of_the_volume_mesh_are_made_as_they_are_set() {
        fn wait_for_surface(doc: &mut Document) {
            doc.start_surface();
            while doc.poll_surface().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        fn wait_for_layers(doc: &mut Document) {
            assert!(doc.is_layering());
            while !doc.poll_layers() {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        let mut doc = sample();
        doc.set_segment_size(0.25);
        doc.surface_max_size = 0.25;
        let setting = LayerSetting {
            first_height: 0.02,
            growth: 1.5,
            layers: 3,
        };
        // Without a surface mesh there is nothing to make them on.
        doc.set_patch_layers(&[0], Some(setting)).unwrap();
        doc.end_drag();
        assert!(!doc.is_layering() && doc.layers.is_none());
        wait_for_surface(&mut doc);
        assert!(doc.cut_surface(true, true).is_some());
        wait_for_layers(&mut doc);
        // The layers can be shown on the surface mesh or without it.
        assert!(doc.cut_surface(false, true).is_some());
        assert!(doc.cut_surface(true, false).is_some());
        // They are those of the one part, which are cut open at a plane
        // of their own, shown whole, or not shown.
        let [part] = doc.layer_parts() else {
            panic!("the layers of one part");
        };
        let name = part.name.clone();
        assert!(part.prisms > 0);
        let target = ClipTarget::Layers(name.clone());
        let faces = |doc: &Document| doc.cut_surface(false, true).unwrap().surface.len();
        let cut = faces(&doc);
        let view = doc.layer_view(&name);
        assert!(view.shown && view.clipped);
        assert!(doc.clip_plane(&target).is_some());
        doc.set_layer_view(
            &name,
            LayerView {
                clipped: false,
                ..view
            },
        );
        let whole = faces(&doc);
        assert!(whole > 0 && whole != cut);
        assert!(doc.clip_plane(&target).is_none());
        // With the plane at the end its normal points to, all is kept.
        let bounds = doc.clip_bounds(&target).unwrap();
        doc.set_layer_view(&name, view);
        doc.set_clip(&target, Clip::across(2, 1.0));
        assert_eq!(doc.clip(&target).axis(), Some((2, true)));
        assert_eq!(doc.clip_plane(&target).unwrap().offset, bounds.1[2]);
        assert_eq!(faces(&doc), whole);
        doc.set_clip(&target, Clip::across(2, 0.0));
        assert_eq!(faces(&doc), 0);
        doc.set_layer_view(
            &name,
            LayerView {
                shown: false,
                ..view
            },
        );
        assert_eq!(faces(&doc), 0);
        assert!(doc.clip_plane(&target).is_none());
        doc.set_layer_view(&name, view);
        assert_eq!(faces(&doc), cut);
        // A ray into them from outside finds them, and one past them does
        // not; nor does any once they are not shown.
        doc.set_layer_view(
            &name,
            LayerView {
                clipped: false,
                ..view
            },
        );
        let (low, high) = doc.layers_bounds(&name).unwrap();
        let middle = doc
            .scene
            .to_local([0, 1, 2].map(|k| 0.5 * (low[k] + high[k])));
        let reach = (0..3).map(|k| (high[k] - low[k]) as f32).sum::<f32>();
        let above = middle + glam::Vec3::Z * reach;
        let (found, along) = doc.pick_layers(above, -glam::Vec3::Z, false).unwrap();
        assert_eq!(found, name);
        assert!(along > 0.0 && along < reach);
        assert!(doc.pick_layers(above, glam::Vec3::Z, false).is_none());
        doc.set_layer_view(
            &name,
            LayerView {
                shown: false,
                ..view
            },
        );
        assert!(doc.pick_layers(above, -glam::Vec3::Z, false).is_none());
        doc.set_layer_view(&name, view);
        // Nothing bears their side: they are made, with that told.
        let layers = doc.layers.as_ref().unwrap();
        assert!(!layers.layers.prisms.is_empty());
        assert!(!layers.defects.is_empty());
        assert!(!layers.defect_lines.is_empty());
        let missing = doc.missing_bands().len();
        assert!(missing > 0);
        assert!(doc.start_volume().is_ok());
        let outcome = loop {
            if let Some(outcome) = doc.poll_volume() {
                break outcome;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert!(
            outcome
                .unwrap_err()
                .contains("must have layers on the surface")
        );
        // Set what is missing: the surface mesh is out of date, and the
        // layers go with it.
        assert_eq!(doc.set_missing_bands().unwrap(), missing);
        assert!(doc.surface_is_stale());
        assert!(doc.layers.is_none() && !doc.is_layering());
        assert_eq!(doc.layered_sides().len(), missing);
        wait_for_surface(&mut doc);
        wait_for_layers(&mut doc);
        let layers = doc.layers.as_ref().unwrap();
        assert!(layers.defects.is_empty(), "{:?}", layers.defects);
        assert!(layers.min_scaled_jacobian.unwrap() > 0.3);
        // Another number of layers makes them again, on the same surface
        // mesh; the ones before stay until the new ones come.
        let more = LayerSetting {
            layers: 2,
            ..setting
        };
        doc.set_patch_layers(&[0], Some(more)).unwrap();
        doc.end_drag();
        assert!(!doc.surface_is_stale());
        let before = doc.layers.as_ref().unwrap().layers.prisms.len();
        wait_for_layers(&mut doc);
        let after = doc.layers.as_ref().unwrap().layers.prisms.len();
        assert_eq!(3 * after, 2 * before);
        doc.start_volume().unwrap();
        let outcome = loop {
            if let Some(outcome) = doc.poll_volume() {
                break outcome;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        outcome.unwrap();
        assert!(doc.volume.as_ref().unwrap().check.required_hold());
        // Without layers there are none.
        doc.set_patch_layers(&[0], None).unwrap();
        assert!(doc.layers.is_none() && !doc.is_layering());
    }

    /// Wait for the volume mesh being generated or improved.
    fn wait_for_volume(doc: &mut Document) -> Result<(), String> {
        loop {
            if let Some(outcome) = doc.poll_volume() {
                return outcome;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    // Points that lay beside the plane of a cut by the rounding of their
    // coordinates were cut apart from it, and the surface mesh could not
    // be made on what was left. Such a cut is refused, and nothing is
    // changed; with the distance within which points are moved onto the
    // plane, the parts are cut and closed, and the cut tells what it
    // moved. The line of the cut in the log has the distance.
    #[test]
    fn points_beside_the_plane_of_a_cut_are_moved_onto_it() {
        // Two pyramids on one square, whose corners lie beside z = 0.
        let off = "3e-17";
        let text = format!(
            "v 0 0 1\nv 1 0 {off}\nv 0 1 {off}\nv -1 0 {off}\nv 0 -1 {off}\nv 0 0 -1\n\
             f 1 2 3\nf 1 3 4\nf 1 4 5\nf 1 5 2\nf 6 3 2\nf 6 4 3\nf 6 5 4\nf 6 2 5\n"
        );
        let file = std::env::temp_dir().join(format!("pmesh-gui-snap-{}.obj", std::process::id()));
        std::fs::write(&file, text).unwrap();
        let mut doc = Document::open_detected(&file);
        std::fs::remove_file(&file).unwrap();
        let whole = doc.mesh().clone();
        let plane = Cut {
            axis: 2,
            at: 0.0,
            keep_above: true,
            within: 0.0,
        };
        let refused = doc.cut_and_close(&[plane]).unwrap_err();
        assert!(
            refused.contains("cannot be told from points beside it") && refused.contains("Snap"),
            "{refused}"
        );
        assert_eq!(doc.mesh(), &whole);
        assert!(!doc.can_undo());
        let near = Cut {
            within: 1e-12,
            ..plane
        };
        let done = doc.cut_and_close(&[near]).unwrap();
        assert!(
            done.contains("closed with part 'cap'")
                && done.contains("moved 4 points onto the plane")
                && done.contains("the nearest point beside the plane is 1 from it"),
            "{done}"
        );
        assert_eq!(doc.project().parts.len(), 2);
        assert_eq!(doc.assembly.part_mesh(0).triangles.len(), 4);
        assert!(doc.borders().is_empty());
        doc.undo();
        assert_eq!(doc.mesh(), &whole);
        let done = doc.cut(near).unwrap();
        assert!(
            done.contains("moved 4 points onto the plane, by 3.000e-17 at most")
                && done.contains("the nearest point beside the plane is 1 from it"),
            "{done}"
        );
        let line = Action::Cut {
            axis: 2,
            at: 0.0,
            keep_above: true,
            within: 1e-12,
        }
        .to_string();
        assert_eq!(line, "cut z 0 above 0.000000000001");
        assert_eq!(line.parse::<Action>().unwrap().to_string(), line);
    }

    // A part that is cut at a face of the outer box and left open there
    // is filled: the box closes it (hierarchical grid 4.1).
    #[test]
    fn a_part_cut_at_a_face_of_the_outer_box_is_filled() {
        let mut doc = sample();
        let plane = Cut {
            axis: 0,
            at: 0.5,
            keep_above: true,
            within: 0.0,
        };
        doc.cut(plane).unwrap();
        doc.set_segment_size(0.25);
        doc.end_drag();
        doc.surface_max_size = 0.25;
        doc.start_surface();
        while doc.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        doc.volume_cubes = true;
        let outer = OuterBox {
            min: [0.5, -2.0, -2.0],
            max: [4.5, 3.0, 4.0],
            size: 0.5,
        };
        doc.set_outer_box(Some(outer)).unwrap();
        doc.volume_improve_rounds = 2;
        doc.start_volume().unwrap();
        wait_for_volume(&mut doc).unwrap();
        let check = &doc.volume.as_ref().unwrap().check;
        assert!(check.required_hold(), "{check:?}");
        doc.start_improve().unwrap();
        wait_for_volume(&mut doc).unwrap();
        let check = &doc.volume.as_ref().unwrap().check;
        assert!(check.required_hold(), "{check:?}");
    }

    // The warning that the layers cannot be made stayed when Cubes inside
    // or the outer box was switched off and on again on a part cut at a
    // face of the box, and the box came back as a new one, about the
    // parts, which the cut is no face of. Layers that failed are made
    // again when the side they grow to is the one before, and the box
    // comes back as it was.
    #[test]
    fn the_outer_box_of_a_cut_part_comes_back_as_it_was() {
        fn wait_for_layers(doc: &mut Document) {
            doc.keep_layers_side();
            while doc.is_layering() {
                doc.poll_layers();
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        let mut doc = sample();
        let plane = Cut {
            axis: 0,
            at: 0.5,
            keep_above: true,
            within: 0.0,
        };
        doc.cut(plane).unwrap();
        doc.set_segment_size(0.25);
        doc.end_drag();
        doc.surface_max_size = 0.25;
        doc.volume_cubes = true;
        let outer = OuterBox {
            min: [0.5, -2.0, -2.0],
            max: [4.5, 3.0, 4.0],
            size: 0.5,
        };
        doc.set_outer_box(Some(outer)).unwrap();
        let setting = LayerSetting {
            first_height: 0.02,
            growth: 1.5,
            layers: 3,
        };
        let all: Vec<usize> = (0..doc.graph.patches.len()).collect();
        doc.set_patch_layers(&all, Some(setting)).unwrap();
        doc.end_drag();
        doc.start_surface();
        while doc.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        wait_for_layers(&mut doc);
        assert!(doc.layers.is_some(), "{:?}", doc.layers_problem);
        // Without cubes the part is open, and with them again it is not.
        doc.volume_cubes = false;
        wait_for_layers(&mut doc);
        assert!(doc.layers.is_none() && doc.layers_problem.is_some());
        doc.volume_cubes = true;
        wait_for_layers(&mut doc);
        assert!(doc.layers.is_some(), "{:?}", doc.layers_problem);
        // So without the box, and with it again.
        doc.set_outer_box(None).unwrap();
        wait_for_layers(&mut doc);
        assert!(doc.layers.is_none() && doc.layers_problem.is_some());
        doc.set_outer_box(Some(doc.default_outer_box())).unwrap();
        assert_eq!(doc.outer_box(), Some(outer));
        wait_for_layers(&mut doc);
        assert!(doc.layers.is_some(), "{:?}", doc.layers_problem);
    }

    // A volume mesh stayed up to date when the settings of the filling or
    // of the surface mesh changed, though it would be made otherwise from
    // them. It is out of date while they differ from those it was made
    // with; the settings of the improvement leave it as it is. The
    // improvement applied again (theory: volume meshing 6.2) keeps the
    // required properties and makes the worst tetrahedron no worse;
    // cancelled, it leaves the mesh as it was.
    // The volume mesh is written for SU2 and as its boundary alone, the
    // boundary named by the part; the format follows the extension.
    #[test]
    fn the_volume_mesh_is_exported_with_its_boundary_named() {
        let mut doc = sample();
        doc.set_segment_size(0.25);
        doc.end_drag();
        doc.surface_max_size = 0.25;
        doc.start_surface();
        while doc.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        doc.volume_improve_rounds = 0;
        doc.start_volume().unwrap();
        wait_for_volume(&mut doc).unwrap();
        let name = penguinmesh_core::io::boundary::group_name(&doc.project().parts[0].name);
        let faces = doc.generated.as_ref().unwrap().surface.faces().len();
        let folder = std::env::temp_dir().join(format!("pmesh-gui-su2-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let su2 = folder.join("volume.su2");
        doc.export_volume(&su2, VtkEncoding::Binary).unwrap();
        let text = std::fs::read_to_string(&su2).unwrap();
        assert!(text.starts_with("NDIME= 3\n"));
        assert!(text.contains(&format!(
            "NMARK= 1\nMARKER_TAG= {name}\nMARKER_ELEMS= {faces}\n"
        )));
        let obj = folder.join("boundary.obj");
        doc.export_volume(&obj, VtkEncoding::Binary).unwrap();
        let text = std::fs::read_to_string(&obj).unwrap();
        assert_eq!(text.matches("\ng ").count(), 1);
        assert!(text.contains(&format!("\ng {name}\n")));
        assert_eq!(text.matches("\nf ").count(), faces);
        assert!(
            doc.export_volume(&folder.join("volume.ply"), VtkEncoding::Binary)
                .is_err()
        );
        // A patch is named: its faces go under that name, in the volume
        // mesh and in the .obj file of the surface mesh, and the meshes
        // stay as they are. Undo takes the name away.
        let on_patch = |doc: &Document, patch: u32| {
            let surface = &doc.generated.as_ref().unwrap().surface;
            let all = surface.faces();
            let patches = surface.face_patches(&all);
            patches.iter().filter(|&&p| p == patch).count()
        };
        let inlet = on_patch(&doc, 0);
        assert!(inlet > 0 && inlet < faces);
        doc.set_patch_boundary(&[0], Some("inlet")).unwrap();
        assert_eq!(doc.patch_boundary(0), Some("inlet"));
        assert_eq!(doc.patch_boundary(1), None);
        assert!(!doc.surface_is_stale() && !doc.volume_is_stale());
        assert!(doc.set_patch_boundary(&[1], Some("in let")).is_err());
        doc.export_volume(&su2, VtkEncoding::Binary).unwrap();
        let text = std::fs::read_to_string(&su2).unwrap();
        assert!(text.contains("NMARK= 2\n"));
        assert!(text.contains(&format!("MARKER_TAG= inlet\nMARKER_ELEMS= {inlet}\n")));
        assert!(text.contains(&format!(
            "MARKER_TAG= {name}\nMARKER_ELEMS= {}\n",
            faces - inlet
        )));
        let surface = folder.join("surface.obj");
        doc.export_surface(&surface, VtkEncoding::Binary).unwrap();
        let text = std::fs::read_to_string(&surface).unwrap();
        assert_eq!(text.matches("\ng ").count(), 2);
        assert!(text.contains("\ng inlet\n") && text.contains(&format!("\ng {name}\n")));
        assert_eq!(text.matches("\nf ").count(), faces);
        let line = Action::PatchBoundary(vec![(0, 0)], Some("inlet".into())).to_string();
        assert_eq!(line, "patch-boundary 0:0 inlet");
        doc.undo();
        assert_eq!(doc.patch_boundary(0), None);
        assert!(!doc.volume_is_stale());
        doc.redo();
        assert_eq!(doc.patch_boundary(0), Some("inlet"));
        // A folder: the mesh of a case of OpenFOAM.
        let case = folder.join("case");
        doc.export_volume(&case, VtkEncoding::Binary).unwrap();
        let text = std::fs::read_to_string(case.join("constant/polyMesh/boundary")).unwrap();
        assert!(text.contains("    inlet\n") && text.contains(&format!("    {name}\n")));
        for file in ["points", "faces", "owner", "neighbour"] {
            assert!(
                case.join("constant/polyMesh").join(file).is_file(),
                "{file}"
            );
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_volume_mesh_follows_the_settings_and_is_improved_again() {
        let mut doc = sample();
        doc.set_segment_size(0.25);
        doc.end_drag();
        doc.surface_max_size = 0.25;
        doc.start_surface();
        while doc.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        doc.volume_improve_rounds = 0;
        doc.start_volume().unwrap();
        wait_for_volume(&mut doc).unwrap();
        assert!(!doc.volume_is_stale());
        assert!(doc.why_not_improve().is_some());
        // The improvement is set: the mesh stays up to date.
        doc.volume_improve_angle = 35.0;
        doc.volume_improve_rounds = 20;
        assert!(!doc.volume_is_stale());
        assert_eq!(doc.why_not_improve(), None);
        // The filling and the surface mesh are set otherwise, and back.
        let growth = doc.volume_growth;
        doc.volume_cubes = true;
        assert!(doc.volume_is_stale());
        assert!(doc.why_not_improve().is_some());
        // How the cubes are joined matters while there are cubes alone.
        doc.volume_joining = Joining::FacePoints;
        assert!(doc.volume_is_stale());
        doc.volume_cubes = false;
        assert!(!doc.volume_is_stale());
        doc.volume_joining = Joining::default();
        // A size region leaves the volume mesh out of date, and the
        // surface mesh as it is; undo takes it away again.
        let region = doc.default_size_region();
        assert_eq!(doc.add_size_region(region), Ok(0));
        assert!(doc.volume_is_stale() && !doc.surface_is_stale());
        let finer = SizeRegion {
            size: 0.5 * region.size,
            ..region
        };
        doc.set_size_region(0, finer).unwrap();
        assert_eq!(doc.size_regions(), [finer]);
        assert!(doc.set_size_region(1, finer).is_err());
        let inside_out = RegionShape::Box {
            min: [1.0; 3],
            max: [0.0; 3],
        };
        assert!(
            doc.add_size_region(SizeRegion {
                shape: inside_out,
                ..region
            })
            .is_err()
        );
        doc.undo();
        assert_eq!(doc.size_regions(), [region]);
        doc.remove_size_region(0).unwrap();
        assert!(doc.size_regions().is_empty() && !doc.volume_is_stale());
        // An outer box counts with cubes inside alone.
        let outer = doc.default_outer_box();
        doc.set_outer_box(Some(outer)).unwrap();
        assert!(!doc.volume_is_stale() && !doc.surface_is_stale());
        doc.volume_cubes = true;
        assert!(doc.volume_is_stale());
        doc.volume_cubes = false;
        let inside_out = OuterBox {
            max: outer.min,
            ..outer
        };
        assert!(doc.set_outer_box(Some(inside_out)).is_err());
        doc.undo();
        assert_eq!(doc.outer_box(), None);
        doc.redo();
        assert_eq!(doc.outer_box(), Some(outer));
        doc.set_outer_box(None).unwrap();
        assert!(!doc.volume_is_stale());
        doc.volume_growth = growth + 0.1;
        assert!(doc.volume_is_stale());
        doc.volume_growth = growth;
        doc.surface_max_size = 0.3;
        assert!(doc.surface_is_stale() && doc.volume_is_stale());
        assert!(doc.start_volume().is_err());
        doc.surface_max_size = 0.25;
        assert!(!doc.surface_is_stale() && !doc.volume_is_stale());
        // Improved again, through its line as the window writes it.
        let before = doc.volume.as_ref().unwrap();
        let (mesh, worst) = (before.mesh.clone(), before.check.min_dihedral_deg);
        let line = Action::ImproveVolume {
            angle: 35.0,
            rounds: 20,
        }
        .to_string();
        doc.apply(&line.parse().unwrap()).unwrap();
        assert!(doc.is_improving() && doc.is_filling());
        wait_for_volume(&mut doc).unwrap();
        let after = doc.volume.as_ref().unwrap();
        assert!(after.check.required_hold());
        assert!(after.check.min_dihedral_deg >= worst);
        assert_ne!(after.mesh, mesh);
        assert!(!doc.volume_is_stale());
        // Cancelled, the mesh is as it was.
        let mesh = after.mesh.clone();
        doc.start_improve().unwrap();
        doc.cancel_volume();
        assert!(!doc.is_filling());
        assert_eq!(doc.volume.as_ref().unwrap().mesh, mesh);
        // With no rounds there is nothing to do.
        doc.volume_improve_rounds = 0;
        assert!(doc.start_improve().is_err());
    }

    #[test]
    fn a_patch_becomes_a_grid_of_quadrilaterals_and_back() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.surface_max_size = 0.2;
        // The bottom of the box, through the log as the window does it.
        let action = Action::SetPatchMethod {
            part: 0,
            triangle: 0,
            method: PatchMethod::StructuredQuads,
        };
        let line = action.to_string();
        assert_eq!(line, "patch-method 0 0 structured-quads");
        doc.apply(&line.parse().unwrap()).unwrap();
        assert_eq!(doc.patch_method(0), PatchMethod::StructuredQuads);
        assert_eq!(doc.patch_method(1), PatchMethod::Triangles);
        doc.start_surface();
        let outcome = loop {
            if let Some(outcome) = doc.poll_surface() {
                break outcome;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        outcome.unwrap();
        let generated = doc.generated.as_ref().unwrap();
        assert!(generated.check.required_hold(), "{:?}", generated.check);
        // 2 by 1 at 0.2: 10 by 5 cells.
        assert_eq!(generated.check.quads.as_ref().unwrap().quads, 50);
        // The quadrilaterals are drawn as their two triangles, without the
        // edge between them.
        let first = generated.surface.quads.triangles[0][0] as usize;
        let corners = &generated.scene.surface[3 * first..3 * first + 3];
        let hidden = (0..3).filter(|&k| corners.iter().all(|v| v.bary[k] == 1.0));
        assert_eq!(hidden.count(), 1);
        // Undo takes the setting away again.
        doc.undo();
        assert_eq!(doc.patch_method(0), PatchMethod::Triangles);
        assert!(doc.project().parts[0].patch_methods.is_empty());
        doc.redo();
        assert_eq!(doc.patch_method(0), PatchMethod::StructuredQuads);
        doc.set_patch_method(0, PatchMethod::Triangles).unwrap();
        assert!(doc.project().parts[0].patch_methods.is_empty());
        assert!(doc.set_patch_method(99, PatchMethod::Triangles).is_err());
    }

    // quad-surface-meshing 6.1: a patch that cannot be a structured grid
    // cannot be set to one; one that was set and cannot be one any more
    // stays set, and generating fails with the reason.
    #[test]
    fn a_patch_that_cannot_be_a_grid_is_not_set_to_one() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.surface_max_size = 0.2;
        // The top of the box has the hole of the cylinder.
        assert_eq!(doc.grid_obstacle(0), None);
        let reason = doc.grid_obstacle(6).unwrap().to_string();
        assert!(reason.starts_with("its border is 2 loops"), "{reason}");
        let before = doc.project().clone();
        let error = doc
            .set_patch_method(6, PatchMethod::StructuredQuads)
            .unwrap_err();
        // The message names the patch with its part, as the outliner lists it.
        let part = before.parts[0].name.clone();
        assert_eq!(
            error,
            format!("patch 6 of part '{part}' cannot be a structured grid: {reason}")
        );
        assert_eq!(doc.project(), &before);
        assert_eq!(doc.patch_method(6), PatchMethod::Triangles);
        // The bottom can; then one of its ridges gets another division.
        doc.set_patch_method(0, PatchMethod::StructuredQuads)
            .unwrap();
        let ridge = doc.graph.patches[0].ridges[0] as usize;
        doc.set_ridge_segments(&[ridge], 7);
        doc.end_drag();
        assert_eq!(doc.patch_method(0), PatchMethod::StructuredQuads);
        let reason = doc.grid_obstacle(0).unwrap().to_string();
        assert!(reason.contains("has 7 segments"), "{reason}");
        doc.start_surface();
        let outcome = loop {
            if let Some(outcome) = doc.poll_surface() {
                break outcome;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(
            outcome.unwrap_err(),
            format!("patch 0 of part '{part}' cannot be a structured grid: {reason}")
        );
        assert!(doc.generated.is_none());
        // It can be set back to triangles, and is a grid again after undo
        // of the division.
        doc.undo();
        assert_eq!(doc.grid_obstacle(0), None);
    }

    // Undo and Redo tell what they take back or do again, by the names of
    // the steps, and the history lists them all; a setting that is dragged
    // is one step, named by where it ends.
    #[test]
    fn undo_steps_are_named_and_listed() {
        let mut doc = sample();
        assert_eq!(doc.undo_name(), None);
        let ridge = (0..doc.graph.ridges.len())
            .find(|&r| doc.ridge_sides[r].iter().any(Option::is_some))
            .unwrap();
        let id = doc.info.ridges[ridge].id;
        doc.set_ridge_segments(&[ridge], 5);
        doc.set_ridge_segments(&[ridge], 7);
        doc.end_drag();
        let segments = format!("Give ridge {id} 7 segments");
        assert_eq!(doc.undo_name(), Some(segments.as_str()));
        let side = RidgeSide::BOTH
            .into_iter()
            .find(|side| doc.ridge_sides[ridge][side.index()].is_some())
            .unwrap();
        let setting = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 3,
        };
        doc.set_layers(&[(ridge, side)], Some(setting)).unwrap();
        doc.end_drag();
        let layers = format!("Set layers along ridge {id}");
        assert_eq!(doc.undo_name(), Some(layers.as_str()));
        assert_eq!(
            doc.history(),
            (vec![segments.as_str(), layers.as_str()], vec![])
        );
        doc.undo();
        assert_eq!(doc.redo_name(), Some(layers.as_str()));
        assert_eq!(doc.undo_name(), Some(segments.as_str()));
        assert_eq!(
            doc.history(),
            (vec![segments.as_str()], vec![layers.as_str()])
        );
        doc.redo();
        assert_eq!(doc.undo_name(), Some(layers.as_str()));
        assert_eq!(doc.redo_name(), None);
        // Parts and patches are named as the window shows them.
        doc.set_patch_method(0, PatchMethod::QuadDominant).unwrap();
        assert_eq!(doc.undo_name(), Some("Set patch 0 to quad dominant"));
        let name = doc.project().parts[0].name.clone();
        doc.rename_part(0, "body").unwrap();
        assert_eq!(
            doc.undo_name(),
            Some(format!("Rename part '{name}' to 'body'").as_str())
        );
    }

    // The window tells whether the project has changes that are not saved:
    // changes undone are none, and the sizes of the meshes count as well.
    #[test]
    fn changes_that_are_not_saved_are_told() {
        let mut doc = sample();
        assert!(!doc.unsaved_changes());
        doc.set_segment_size(0.2);
        doc.end_drag();
        assert!(doc.unsaved_changes());
        doc.undo();
        assert!(!doc.unsaved_changes());
        doc.surface_max_size *= 2.0;
        assert!(doc.unsaved_changes());
        let folder = std::env::temp_dir().join(format!("pmesh-gui-unsaved-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        doc.save(&folder.join("case.pmesh.json")).unwrap();
        assert!(!doc.unsaved_changes());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
