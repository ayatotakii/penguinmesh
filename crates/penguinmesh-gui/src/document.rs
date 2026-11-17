//! The model being worked on: a surface, its ridge edges and what follows
//! from them. All changes go through the core; nothing here depends on egui.

use std::path::{Path, PathBuf};

use penguinmesh_core::TriMesh;
use penguinmesh_core::io::stl::read_stl;
use penguinmesh_core::recipe::Recipe;
use penguinmesh_core::report::{SurfaceReport, inspect_surface};
use penguinmesh_core::ridge::{
    EdgeNet, PathSearch, RidgeEdges, RidgeGraph, RidgeOptions, RidgeReport, describe_ridges,
};

use crate::scene::Scene;

pub struct Document {
    pub path: PathBuf,
    pub mesh: TriMesh,
    pub report: SurfaceReport,
    /// Angle used by the next automatic detection.
    pub feature_angle: f64,
    /// Ridges are split where they turn by more than this angle.
    pub corner_angle: f64,
    edges: RidgeEdges,
    pub graph: RidgeGraph,
    pub info: RidgeReport,
    pub scene: Scene,
    /// Increases whenever `scene` changes, so the view knows when to upload it.
    pub scene_version: u64,
    net: EdgeNet,
    /// Shortest paths from the point the pointer's path last started at.
    search: Option<PathSearch>,
    undo: Vec<RidgeEdges>,
    redo: Vec<RidgeEdges>,
}

impl Document {
    /// Read a surface file and detect its ridges with the default angles.
    pub fn open(path: &Path) -> Result<Self, String> {
        let is_stl = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("stl"));
        if !is_stl {
            return Err(format!("{}: only .stl files can be opened", path.display()));
        }
        let mesh = read_stl(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let options = RidgeOptions::default();
        let edges = RidgeEdges::detect(&mesh, options.feature_angle_deg);
        let graph = edges.graph(&mesh, options.corner_angle_deg);
        Ok(Document {
            path: path.to_path_buf(),
            report: inspect_surface(&mesh, options.feature_angle_deg),
            feature_angle: options.feature_angle_deg,
            corner_angle: options.corner_angle_deg,
            info: describe_ridges(&mesh, &graph),
            scene: Scene::new(&mesh, &graph),
            scene_version: 0,
            net: EdgeNet::new(&mesh),
            search: None,
            graph,
            edges,
            mesh,
            undo: Vec::new(),
            redo: Vec::new(),
        })
    }

    /// Recompute everything that follows from the ridge edges.
    pub fn rebuild(&mut self) {
        self.graph = self.edges.graph(&self.mesh, self.corner_angle);
        self.info = describe_ridges(&self.mesh, &self.graph);
        self.scene = Scene::new(&self.mesh, &self.graph);
        self.scene_version += 1;
    }

    /// Change the ridge edges. Returns whether anything changed; a change can
    /// be undone.
    fn edit(&mut self, change: impl FnOnce(&mut RidgeEdges, &TriMesh)) -> bool {
        let before = self.edges.clone();
        change(&mut self.edges, &self.mesh);
        if self.edges == before {
            return false;
        }
        self.undo.push(before);
        self.redo.clear();
        self.rebuild();
        true
    }

    /// Replace all ridge edges by automatic detection with `feature_angle`.
    pub fn detect(&mut self) -> bool {
        let angle = self.feature_angle;
        self.edit(|edges, mesh| *edges = RidgeEdges::detect(mesh, angle))
    }

    /// Remove every ridge edge that can be removed.
    pub fn clear_ridges(&mut self) -> bool {
        self.edit(|edges, _| *edges = RidgeEdges::default())
    }

    /// Remove a ridge. Returns false when it cannot be removed, which is the
    /// case for the border of a hole.
    pub fn delete_ridge(&mut self, ridge: usize) -> bool {
        let points = self.graph.ridges[ridge].points.clone();
        self.edit(|edges, _| edges.remove_path(&points)) && {
            // Border edges stay ridges whatever the edge set says.
            let still_there = self.graph.ridges.iter().any(|r| r.points == points);
            !still_there
        }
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
        self.edit(|edges, _| edges.add_path(points))
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn undo(&mut self) {
        if let Some(previous) = self.undo.pop() {
            self.redo.push(std::mem::replace(&mut self.edges, previous));
            self.rebuild();
        }
    }

    pub fn redo(&mut self) {
        if let Some(next) = self.redo.pop() {
            self.undo.push(std::mem::replace(&mut self.edges, next));
            self.rebuild();
        }
    }

    /// Where the recipe of this surface is saved: `part.stl` → `part.recipe.json`.
    pub fn recipe_path(&self) -> PathBuf {
        self.path.with_extension("recipe.json")
    }

    pub fn save_recipe(&self, path: &Path) -> Result<(), String> {
        Recipe::new(&self.mesh, self.corner_angle, self.edges.clone())
            .write(path)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Replace the ridges by those of a recipe. This can be undone.
    pub fn load_recipe(&mut self, path: &Path) -> Result<(), String> {
        let context = |e| format!("{}: {e}", path.display());
        let recipe = Recipe::read(path).map_err(context)?;
        recipe.check_geometry(&self.mesh).map_err(context)?;
        self.corner_angle = recipe.ridges.corner_angle_deg;
        if !self.edit(|edges, _| *edges = recipe.ridges.edges) {
            self.rebuild(); // the corner angle may still have changed
        }
        Ok(())
    }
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
        assert!(doc.delete_ridge(0));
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
    fn drawing_an_existing_ridge_changes_nothing() {
        let mut doc = sample();
        let ridge = doc.graph.ridges[0].points.clone();
        assert!(!doc.add_ridge(&ridge));
        assert!(!doc.can_undo());
    }

    #[test]
    fn recipe_round_trip_restores_the_ridges() {
        let mut doc = sample();
        doc.delete_ridge(3);
        doc.corner_angle = 60.0;
        doc.rebuild();
        let saved = doc.graph.clone();
        let file =
            std::env::temp_dir().join(format!("pmesh-gui-{}.recipe.json", std::process::id()));
        doc.save_recipe(&file).unwrap();

        let mut fresh = sample();
        fresh.load_recipe(&file).unwrap();
        assert_eq!(fresh.graph, saved);
        assert_eq!(fresh.corner_angle, 60.0);
        fresh.undo();
        assert_eq!(fresh.graph.ridges.len(), 14);
        std::fs::remove_file(file).unwrap();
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
