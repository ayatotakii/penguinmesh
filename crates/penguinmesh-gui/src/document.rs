//! The model being worked on: a surface, its ridges and what follows from
//! them. All changes go through the core; nothing here depends on egui.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Mutex};

use penguinmesh_core::TriMesh;
use penguinmesh_core::io::read_surface;
use penguinmesh_core::io::stl::write_stl_binary;
use penguinmesh_core::io::vtk::{CellData, write_vtk};
use penguinmesh_core::quality::triangle_quality;
use penguinmesh_core::recipe::Recipe;
use penguinmesh_core::report::{SurfaceReport, inspect_surface};
use penguinmesh_core::ridge::{
    EdgeNet, PathSearch, RidgeGraph, RidgeOptions, RidgeReport, RidgeSet, describe_ridges,
};
use penguinmesh_core::spacing::{
    PointsReport, RidgePoints, RidgeRule, describe_points, distribute_points,
};

use penguinmesh_core::surface::{
    Progress, SurfaceCheck, SurfaceMesh, SurfaceOptions, check_surface, generate_surface_watched,
};

use crate::scene::Scene;

/// A generated surface mesh with its measurements and its picture.
pub struct Generated {
    pub surface: SurfaceMesh,
    pub check: SurfaceCheck,
    pub scene: Scene,
}

type SurfaceResult = Result<(SurfaceMesh, SurfaceCheck), String>;

/// A surface mesh being generated in the background.
struct Job {
    result: Receiver<SurfaceResult>,
    progress: Arc<Mutex<Progress>>,
    /// Set to ask the generation to stop.
    cancel: Arc<AtomicBool>,
}

impl Drop for Job {
    fn drop(&mut self) {
        // Nobody waits for the result any more: do not let it run on.
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// What the user edits, and what undo restores.
#[derive(Clone, PartialEq)]
struct State {
    ridges: RidgeSet,
    /// Target length of a grid segment.
    size: f64,
}

/// Smallest and largest growth ratio along a ridge that can be set.
pub const RATIO_RANGE: std::ops::RangeInclusive<f64> = 0.02..=50.0;

pub struct Document {
    pub path: PathBuf,
    pub mesh: TriMesh,
    pub report: SurfaceReport,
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
    pub grid_info: PointsReport,
    pub scene: Scene,
    /// Increases whenever `scene` changes, so the view knows when to upload it.
    pub scene_version: u64,
    net: EdgeNet,
    /// Shortest paths from the point the pointer's path last started at.
    search: Option<PathSearch>,
    /// Largest edge length inside the faces of the surface mesh.
    pub surface_max_size: f64,
    /// How fast the edge length of the surface mesh may grow away from
    /// the ridges.
    pub surface_growth: f64,
    /// The surface mesh generated from the current ridges, if any. It is
    /// dropped when the ridges or their division change.
    pub generated: Option<Generated>,
    job: Option<Job>,
    undo: Vec<State>,
    redo: Vec<State>,
    /// What the last edit changed, if it was a setting that is dragged:
    /// further changes of the same setting join it as one undo step.
    dragging: Option<Setting>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Setting {
    Size,
    Rule,
}

impl Document {
    /// Read a surface file and detect its ridges with the default angles.
    pub fn open(path: &Path) -> Result<Self, String> {
        let mesh = read_surface(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let options = RidgeOptions::default();
        let ridges = RidgeSet::detect(&mesh, &options);
        let graph = ridges.graph(&mesh);
        let mut scene = Scene::new(&mesh, &graph);
        let size = default_size(scene.radius);
        let grid = distribute_points(&mesh, &ridges, size).map_err(|e| e.to_string())?;
        scene.set_grid(&graph, &grid);
        Ok(Document {
            path: path.to_path_buf(),
            report: inspect_surface(&mesh, options.feature_angle_deg),
            feature_angle: options.feature_angle_deg,
            corner_angle: options.corner_angle_deg,
            info: describe_ridges(&mesh, &graph),
            grid_info: describe_points(&mesh, &ridges, size, &grid),
            grid,
            scene,
            scene_version: 0,
            net: EdgeNet::new(&mesh),
            search: None,
            graph,
            state: State { ridges, size },
            mesh,
            surface_max_size: size,
            surface_growth: SurfaceOptions::DEFAULT_GRADATION,
            generated: None,
            job: None,
            undo: Vec::new(),
            redo: Vec::new(),
            dragging: None,
        })
    }

    /// Recompute everything that follows from the ridges.
    fn rebuild(&mut self) {
        let State { ridges, size } = &self.state;
        self.graph = ridges.graph(&self.mesh);
        self.info = describe_ridges(&self.mesh, &self.graph);
        self.grid = distribute_points(&self.mesh, ridges, *size)
            .expect("the segment size is checked wherever it is set");
        self.grid_info = describe_points(&self.mesh, ridges, *size, &self.grid);
        self.scene = Scene::new(&self.mesh, &self.graph);
        self.scene.set_grid(&self.graph, &self.grid);
        self.scene_version += 1;
        // A surface mesh belongs to the ridges it was made from.
        self.generated = None;
        self.job = None;
    }

    /// Change the state. Returns whether anything changed; a change can be
    /// undone. Changes of the same `setting` in a row are one undo step.
    fn change(&mut self, setting: Option<Setting>, change: impl FnOnce(&mut State)) -> bool {
        let before = self.state.clone();
        change(&mut self.state);
        if self.state == before {
            return false;
        }
        if setting.is_none() || setting != self.dragging {
            self.undo.push(before);
        }
        self.dragging = setting;
        self.redo.clear();
        self.rebuild();
        true
    }

    /// Start generating a surface mesh from the current ridges, in the
    /// background: large meshes take a while.
    pub fn start_surface(&mut self) {
        let options = SurfaceOptions {
            max_size: self.surface_max_size,
            gradation: self.surface_growth,
            iterations: SurfaceOptions::DEFAULT_ITERATIONS,
            threads: 0,
        };
        let (mesh, graph, grid) = (self.mesh.clone(), self.graph.clone(), self.grid.clone());
        let (sender, receiver) = channel();
        let progress = Arc::new(Mutex::new(Progress::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let (shown, stop) = (progress.clone(), cancel.clone());
        std::thread::spawn(move || {
            let mut watch = |now: Progress| {
                if let Ok(mut slot) = shown.lock() {
                    *slot = now;
                }
                !stop.load(Ordering::Relaxed)
            };
            let result = generate_surface_watched(&mesh, &graph, &grid, &options, &mut watch)
                .map(|surface| {
                    let check = check_surface(&mesh, &graph, &grid, &options, &surface);
                    (surface, check)
                })
                .map_err(|e| e.to_string());
            // Nobody listens any more if the ridges changed meanwhile.
            let _ = sender.send(result);
        });
        self.job = Some(Job {
            result: receiver,
            progress,
            cancel,
        });
    }

    /// How far the surface mesh being generated has come.
    pub fn surface_progress(&self) -> Option<Progress> {
        let job = self.job.as_ref()?;
        job.progress.lock().ok().map(|progress| *progress)
    }

    /// Stop generating the surface mesh.
    pub fn cancel_surface(&mut self) {
        self.job = None; // dropping the job asks it to stop
    }

    pub fn is_generating(&self) -> bool {
        self.job.is_some()
    }

    /// Take over a surface mesh that has finished. Returns the outcome
    /// once, when it arrives.
    pub fn poll_surface(&mut self) -> Option<Result<(), String>> {
        let outcome = match self.job.as_ref()?.result.try_recv() {
            Ok(outcome) => outcome,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err("the surface mesh generation stopped".into()),
        };
        self.job = None;
        Some(outcome.map(|(surface, check)| {
            let scene = self.scene.of_surface(&surface);
            self.generated = Some(Generated {
                surface,
                check,
                scene,
            });
            self.scene_version += 1;
        }))
    }

    /// Write the generated surface mesh: .stl, or .vtk with the quality
    /// and the patch of every triangle.
    pub fn export_surface(&self, path: &Path) -> Result<(), String> {
        let context = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let generated = self
            .generated
            .as_ref()
            .ok_or("there is no surface mesh yet")?;
        let mesh = &generated.surface.mesh;
        let extension = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        // Refuse an unknown format before creating the file.
        if !matches!(extension.as_str(), "stl" | "vtk") {
            return Err(format!(
                "{}: unsupported format '.{extension}' (use .stl or .vtk)",
                path.display()
            ));
        }
        let mut w = BufWriter::new(File::create(path).map_err(|e| context(&e))?);
        match extension.as_str() {
            "stl" => write_stl_binary(&mut w, mesh).map_err(|e| context(&e))?,
            "vtk" => {
                let quality = triangle_quality(mesh);
                let patch: Vec<f64> = generated
                    .surface
                    .triangle_patch
                    .iter()
                    .map(|&p| f64::from(p))
                    .collect();
                let cell_data = [
                    CellData {
                        name: "min_angle_deg",
                        values: &quality.min_angle_deg,
                    },
                    CellData {
                        name: "shape",
                        values: &quality.shape,
                    },
                    CellData {
                        name: "patch",
                        values: &patch,
                    },
                ];
                write_vtk(&mut w, mesh, &cell_data).map_err(|e| context(&e))?;
            }
            _ => unreachable!("the format was checked above"),
        }
        w.flush().map_err(|e| context(&e))
    }

    /// Target length of a segment on ridges without a count of their own.
    pub fn segment_size(&self) -> f64 {
        self.state.size
    }

    /// Set the target size. Segment counts set by hand give way to it,
    /// except on locked ridges.
    pub fn set_segment_size(&mut self, size: f64) {
        if size.is_finite() && size > 0.0 {
            self.change(Some(Setting::Size), |state| {
                state.size = size;
                state.ridges.follow_size();
            });
        }
    }

    /// Say that a setting is no longer being dragged: its next change is a
    /// new undo step.
    pub fn end_drag(&mut self) {
        self.dragging = None;
    }

    /// How a ridge is divided, in the direction of its points.
    pub fn ridge_rule(&self, ridge: usize) -> RidgeRule {
        self.state.ridges.lines()[ridge].rule
    }

    /// Change the division of the given ridges, leaving locked ones as
    /// they are.
    fn change_rules(&mut self, ridges: &[usize], change: impl Fn(&mut RidgeRule)) {
        self.change(Some(Setting::Rule), |state| {
            for &ridge in ridges {
                let mut rule = state.ridges.lines()[ridge].rule;
                if !rule.locked {
                    change(&mut rule);
                    state.ridges.set_rule(ridge, rule);
                }
            }
        });
    }

    /// Give each of the ridges this number of segments.
    pub fn set_ridge_segments(&mut self, ridges: &[usize], segments: u32) {
        self.change_rules(ridges, |rule| {
            rule.segments = Some(segments.max(1));
            rule.size = None;
        });
    }

    /// Give each of the ridges segments of about this length.
    pub fn set_ridge_size(&mut self, ridges: &[usize], size: f64) {
        if size.is_finite() && size > 0.0 {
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
            self.change_rules(ridges, |rule| rule.ratio = ratio);
        }
    }

    /// Give the ridges equal segments that follow the size of the model.
    pub fn reset_ridge_rules(&mut self, ridges: &[usize]) {
        self.change_rules(ridges, |rule| *rule = RidgeRule::default());
    }

    /// Lock or unlock the division of the given ridges. Locking fixes the
    /// number of segments a ridge has now.
    pub fn set_ridges_locked(&mut self, ridges: &[usize], locked: bool) {
        let counts: Vec<u32> = ridges
            .iter()
            .map(|&ridge| self.grid_info.ridges[ridge].segments as u32)
            .collect();
        self.change(None, |state| {
            for (&ridge, count) in ridges.iter().zip(counts) {
                let mut rule = state.ridges.lines()[ridge].rule;
                rule.locked = locked;
                if locked {
                    rule.segments = Some(count);
                    rule.size = None;
                }
                state.ridges.set_rule(ridge, rule);
            }
        });
    }

    /// Name a ridge, or take its name away with an empty name.
    pub fn set_ridge_name(&mut self, ridge: usize, name: &str) -> Result<(), String> {
        let mut ridges = self.state.ridges.clone();
        let name = name.trim();
        ridges
            .set_name(ridge, (!name.is_empty()).then_some(name))
            .map_err(|e| e.to_string())?;
        self.change(None, |state| state.ridges = ridges);
        Ok(())
    }

    /// Replace all ridges by automatic detection with the current angles.
    pub fn detect(&mut self) -> bool {
        let options = RidgeOptions {
            feature_angle_deg: self.feature_angle,
            corner_angle_deg: self.corner_angle,
        };
        let detected = RidgeSet::detect(&self.mesh, &options);
        self.change(None, |state| state.ridges = detected)
    }

    /// Remove every ridge.
    pub fn clear_ridges(&mut self) -> bool {
        self.change(None, |state| state.ridges = RidgeSet::default())
    }

    /// Remove ridges by index.
    pub fn delete_ridges(&mut self, ridges: &[usize]) -> bool {
        let mut left = self.state.ridges.clone();
        left.remove(&self.mesh, ridges, self.corner_angle);
        self.change(None, |state| state.ridges = left)
    }

    /// The path along mesh edges that drawing from one point to another adds.
    /// Asking again from the same point is cheap: the search is kept.
    pub fn path(&mut self, from: u32, to: u32) -> Option<Vec<u32>> {
        let search = match &mut self.search {
            Some(search) if search.from() == from => search,
            slot => slot.insert(PathSearch::new(&self.mesh, from)),
        };
        search.path_to(&self.net, &self.mesh, to)
    }

    /// Make a path of mesh points a ridge.
    pub fn add_ridge(&mut self, points: &[u32]) -> bool {
        self.change(None, |state| {
            state.ridges.add(points);
        })
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self) {
        if let Some(previous) = self.undo.pop() {
            self.redo.push(std::mem::replace(&mut self.state, previous));
            self.dragging = None;
            self.rebuild();
        }
    }

    pub fn redo(&mut self) {
        if let Some(next) = self.redo.pop() {
            self.undo.push(std::mem::replace(&mut self.state, next));
            self.dragging = None;
            self.rebuild();
        }
    }

    /// Where the recipe of this surface is saved: `part.stl` → `part.recipe.json`.
    pub fn recipe_path(&self) -> PathBuf {
        self.path.with_extension("recipe.json")
    }

    pub fn save_recipe(&self, path: &Path) -> Result<(), String> {
        let mut recipe = Recipe::new(&self.mesh, self.state.ridges.clone());
        recipe.segment_size = Some(self.state.size);
        recipe
            .write(path)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Replace the ridges by those of a recipe. This can be undone.
    pub fn load_recipe(&mut self, path: &Path) -> Result<(), String> {
        let context = |e| format!("{}: {e}", path.display());
        let recipe = Recipe::read(path, &self.mesh).map_err(context)?;
        recipe.check(&self.mesh).map_err(context)?;
        // A recipe without a segment size keeps the current one.
        let size = recipe.segment_size.unwrap_or(self.state.size);
        distribute_points(&self.mesh, &recipe.ridges, size).map_err(context)?;
        let state = State {
            ridges: recipe.ridges,
            size,
        };
        self.change(None, |current| *current = state);
        Ok(())
    }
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

    fn sample() -> Document {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        );
        Document::open(Path::new(path)).unwrap()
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
        let path = doc.path(ridge[0], *ridge.last().unwrap()).unwrap();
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
    fn ridges_of_different_lengths_share_a_size() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        // Ridge 0 has length 1 and ridge 1 length 2.
        doc.set_ridge_size(&[0, 1], 0.3);
        assert_eq!(doc.grid_info.ridges[0].segments, 3);
        assert_eq!(doc.grid_info.ridges[1].segments, 7);
        assert_eq!(doc.ridge_rule(0).size, Some(0.3));
        // Setting a count replaces the size, and the other way round.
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
    fn recipe_round_trip_restores_the_ridges() {
        let mut doc = sample();
        doc.delete_ridges(&[3]);
        doc.set_segment_size(0.3);
        doc.set_ridge_segments(&[5], 9);
        doc.set_ridge_growth(&[5], 0.5);
        doc.set_ridges_locked(&[5], true);
        let file =
            std::env::temp_dir().join(format!("pmesh-gui-{}.recipe.json", std::process::id()));
        doc.save_recipe(&file).unwrap();

        let mut fresh = sample();
        fresh.load_recipe(&file).unwrap();
        assert_eq!(fresh.graph, doc.graph);
        assert_eq!(fresh.segment_size(), 0.3);
        assert_eq!(fresh.grid, doc.grid);
        fresh.undo();
        assert_eq!(fresh.graph.ridges.len(), 14);
        std::fs::remove_file(file).unwrap();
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
        doc.export_surface(&file).unwrap();
        assert!(
            std::fs::read_to_string(&file)
                .unwrap()
                .contains("SCALARS patch")
        );
        std::fs::remove_file(file).unwrap();
        assert!(doc.export_surface(Path::new("mesh.obj")).is_err());

        doc.delete_ridges(&[0]);
        assert!(doc.generated.is_none());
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

    #[test]
    fn clearing_and_detecting_again() {
        let mut doc = sample();
        assert!(doc.clear_ridges());
        assert!(doc.graph.ridges.is_empty());
        assert_eq!(doc.graph.patches.len(), 1);
        assert!(doc.detect());
        assert_eq!(doc.graph.ridges.len(), 14);
    }
}
