//! The window: panels, the 3D view and the tools that act in it.

mod serve;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eframe::egui;
use eframe::egui_wgpu;
use eframe::wgpu;
use glam::Vec2;

use penguinmesh_core::io::vtk::VtkEncoding;
use penguinmesh_core::io::{SURFACE_EXTENSIONS, VOLUME_EXTENSIONS};
use penguinmesh_core::knife::Cut;
use penguinmesh_core::link::LinkSame;
use penguinmesh_core::primitive::MAX_SPHERE_SUBDIVISIONS;
use penguinmesh_core::project::{PROJECT_EXTENSION, SavedView, Source, is_project_path};
use penguinmesh_core::region::{RegionShape, SizeRegion};
use penguinmesh_core::ridge::{PathCost, RidgeGraph};
use penguinmesh_core::surface::{LayerSetting, PatchMethod, RidgeSide, SideLayers};
use penguinmesh_core::topology::connected_faces;
use penguinmesh_core::transform::Transform;
use penguinmesh_core::volume::Joining;

use crate::action::Action;

/// The color that marks layers in the panels.
const LAYER_COLOR: egui::Color32 = egui::Color32::from_rgb(0xff, 0x8a, 0x3d);
use crate::camera::Camera;
use crate::clip::{Clip, Drag, Grip, Handle, KNOB, Plane};
use crate::document::{
    ClipTarget, Document, Generated, GeneratedLayers, MIN_OPACITY, RATIO_RANGE, method_label,
};
use crate::headless::write_png;
use crate::icons::{
    Glyph, Icon, MeshState, clip_switch, eye, glyph_button, icon, link_mark, padlock,
    primary_button, ridge_layers_mark, small_step, state_dot, step, swatch, turn_button,
    volume_layers_mark,
};
use crate::journal::Journal;
use crate::knife_tool::{Input as KnifeInput, KnifeTool, key_alone};
use crate::messages::{Asked, Entry, Fix, Messages};
use crate::pick::{
    FINGER_REACH, Occluders, Pointer, REACH, pick_distance, pick_edge, pick_patches_in_rect,
    pick_point_or_edge, pick_ridge, pick_ridge_among, pick_ridges_in_rect, pick_triangle,
};
use crate::renderer::{Renderer, Target, ViewStyle, patch_bits};
use crate::scene::{LineInstance, PointInstance};
use crate::settings::Settings;
use crate::stroke::{PointOrEdge, Stroke, addition};
use crate::touch::Fingers;
use crate::words::{count, number, numbered};

/// What a click in the 3D view does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tool {
    /// Click a ridge to select it, or drag a rectangle over several.
    Select,
    /// Click mesh points one after another to lay a line through them;
    /// finishing the line makes it a ridge.
    Add,
    /// Point at a mesh edge to see the line run on from it both ways; a
    /// click makes it a ridge.
    Extend,
}

/// The step of the work that the window is showing: the settings on the
/// right and what the pointer does in the 3D view belong to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// The parts: reading them, adding shapes, their names and sizes.
    Geometry,
    /// The ridges and their division into grid segments.
    Ridges,
    /// The surface mesh.
    Surface,
    /// The volume mesh.
    Volume,
}

impl Mode {
    const ALL: [Mode; 4] = [Mode::Geometry, Mode::Ridges, Mode::Surface, Mode::Volume];

    fn name(self) -> &'static str {
        match self {
            Mode::Geometry => "Geometry",
            Mode::Ridges => "Ridges",
            Mode::Surface => "Surface",
            Mode::Volume => "Volume",
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Mode::Geometry => {
                "The parts: read them, add an outer box or sphere, name and size them."
            }
            Mode::Ridges => {
                "The ridges: detect, draw and delete them, and divide them into grid segments."
            }
            Mode::Surface => "The surface mesh: triangles on the patches between the ridges.",
            Mode::Volume => {
                "The volume mesh: layers of prisms and hexahedra on patches, and tetrahedra \
                 in the rest of the region the surfaces enclose."
            }
        }
    }
}

/// Which of the pictures the 3D view shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Picture {
    /// The parts with their ridges and grid points.
    Parts,
    /// The surface mesh, with the ridges and grid points it kept.
    SurfaceMesh,
    /// The volume mesh, cut open.
    VolumeMesh,
}

/// GPU resources of the 3D view.
struct View {
    renderer: Renderer,
    target: Option<Target>,
    /// The target's image as an egui texture.
    texture: Option<egui::TextureId>,
    /// `Document::scene_version` of the uploaded scene, which of the
    /// pictures it is (the parts, the surface mesh or the volume mesh), and
    /// which of the meshes are drawn in it.
    scene_version: Option<(u64, Picture, u8)>,
    /// What the uploaded marks were drawn from.
    marks: Option<Marks>,
    /// The selected patches as uploaded, one bit each.
    patch_bits: Option<Vec<u32>>,
}

/// What the marks in the view are drawn from, to draw them again when
/// it changes.
#[derive(PartialEq)]
struct Marks {
    /// `App::marks_version`.
    version: u64,
    /// The selected ridges, in the Ridges step.
    selected: BTreeSet<usize>,
    /// The ridges of fans, by their numbers, and how they look.
    fans: Vec<(u32, FanLook)>,
}

/// The tags of the fans that are set, in the middle of their ridges, and
/// what hides them: found again when the scene, the patches hidden in
/// the surface mesh or the fans change. Whether each is seen is found in
/// every frame.
struct FanTags {
    /// The scene they were found in.
    scene: u64,
    /// The ridges, by their numbers, the parts of their fans, and the
    /// middles of the ridges.
    fans: Vec<(u32, u32)>,
    middles: Vec<glam::DVec3>,
}

/// What hides points of the surface from the eye in the 3D view, and what
/// it was found for: tags on ridges are left out where it hides them.
struct Sight {
    scene: u64,
    hidden: Vec<(usize, u32)>,
    parts_shown: bool,
    occluders: Occluders,
}

impl Sight {
    /// What hides points of the surface drawn now: of the parts, or of the
    /// surface mesh with the patches hidden in it left out. Found again
    /// only when that changes.
    fn of<'a>(
        sight: &'a mut Option<Sight>,
        document: &Document,
        parts_shown: bool,
    ) -> &'a Occluders {
        let hidden_patches = document.hidden_surface_patches();
        let changed = sight.as_ref().is_none_or(|sight| {
            sight.scene != document.scene_version
                || sight.hidden != hidden_patches
                || sight.parts_shown != parts_shown
        });
        if changed {
            let hidden = if parts_shown {
                Vec::new()
            } else {
                document.hidden_surface_triangles()
            };
            *sight = Some(Sight {
                scene: document.scene_version,
                hidden: hidden_patches,
                parts_shown,
                occluders: Occluders::new(document.mesh(), &document.scene, &hidden),
            });
        }
        &sight.as_ref().expect("just found").occluders
    }
}

/// A plane across an axis that the view of the parts is cut at in the
/// Geometry step, before the parts are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewCut {
    pub on: bool,
    /// The coordinate of the plane along its axis.
    pub at: f64,
    /// Whether the side with the larger coordinates stays.
    pub keep_above: bool,
}

/// The planes that are on, by their axes.
fn planes_of(cuts: &[ViewCut; 3]) -> Vec<Cut> {
    let on = cuts.iter().enumerate().filter(|(_, cut)| cut.on);
    on.map(|(axis, cut)| Cut {
        axis,
        at: cut.at,
        keep_above: cut.keep_above,
        within: 0.0,
    })
    .collect()
}

/// Planes for the renderer, in the coordinates of `scene` (see
/// [`ViewStyle::cuts`]). What lies in a plane is drawn.
fn cuts_in_scene(planes: &[Cut], scene: &crate::scene::Scene) -> [[f32; 4]; 3] {
    let mut cuts = [[0.0; 4]; 3];
    for (cut, plane) in cuts.iter_mut().zip(planes) {
        let away = if plane.keep_above { -1.0 } else { 1.0 };
        let offset = away * (plane.at - scene.origin[plane.axis]);
        plane_of(
            cut,
            plane.axis,
            away as f32,
            offset as f32 + 1e-5 * scene.radius,
        );
    }
    cuts
}

fn plane_of(cut: &mut [f32; 4], axis: usize, away: f32, offset: f32) {
    cut[axis] = away;
    cut[3] = offset;
}

pub struct App {
    document: Option<Document>,
    /// Outcome of the last action, shown in the status bar.
    message: String,
    /// The errors and warnings, in full, for the section under the
    /// outliner.
    messages: Messages,
    /// A file that could not be opened, shown over the 3D view until it is
    /// dismissed: nothing else happened, so it must not be overlooked. The
    /// title, and why.
    problem: Option<(String, String)>,
    /// The patch whose row the pointer is on, in the outliner or the panel
    /// on the right: it is drawn as if it alone were selected, to see
    /// which it is. Found again every frame.
    hover_patch: Option<usize>,
    /// The patch under the pointer in the 3D view, where patches can be
    /// picked, and where the pointer was and how the view looked when it
    /// was found.
    view_patch: Option<usize>,
    view_patch_at: Option<[f32; 9]>,
    /// The places a Show button of Messages or of a Result marks in the
    /// view, while they are marked.
    marked: Option<Vec<[f64; 3]>>,
    path_input: String,
    camera: Camera,
    style: ViewStyle,
    mode: Mode,
    tool: Tool,
    /// Show the generated surface mesh instead of the original surface.
    show_surface: bool,
    /// The eye of the surface mesh was closed by hand: the steps that
    /// show the surface mesh leave it closed until it is opened again.
    surface_hidden: bool,
    /// Show the generated volume mesh, cut open, instead of the surfaces.
    show_volume: bool,
    /// Show the volume layers in the Volume step, where the
    /// volume mesh is not shown.
    show_layers: bool,
    /// The part whose layers the plane in the view and the Clip settings
    /// are of, by its name; the first part with layers if none is chosen.
    layers_part: Option<String>,
    /// The patches that were selected when the layers of that part were
    /// chosen, in the outliner or the view: while they are the ones
    /// selected, those layers are what is selected, and Fit view turns to
    /// them. Selecting patches after that makes the patches so again.
    layers_with: Option<BTreeSet<u32>>,
    /// Whether the plane something is cut open at is shown in the view,
    /// where it can be moved and tilted (Plane in the view; see
    /// [`App::plane_in_view`]).
    clip_in_view: bool,
    /// The plane being moved or tilted in the view, and by what.
    clip_drag: Option<(ClipTarget, Grip, Drag)>,
    /// What of the handle of the plane the pointer is on.
    clip_grip: Option<Grip>,
    /// Generate the volume mesh as soon as the surface mesh is there.
    volume_wanted: bool,
    /// Whether Show and Clip are unfolded in the bar over the 3D view.
    view_show: bool,
    view_clip: bool,
    /// Ridges step: whether the layers in each patch beside the selected
    /// ridges are set by themselves, and the values that Copy keeps for
    /// Paste.
    layers_apart: bool,
    layer_kept: Option<LayerSetting>,
    /// What File › Export is asking the format of, while it asks.
    exporting: Option<ExportTarget>,
    /// Whether Help › About is open.
    about: bool,
    /// Help › Check for updates, while its dialog is open.
    update: Option<UpdateCheck>,
    /// The format chosen for an export, kept for the next one.
    export_format: ExportFormat,
    /// The selected ridges.
    selected: BTreeSet<usize>,
    /// The part selected in the outliner.
    part: Option<usize>,
    /// The patches selected in the outliner or the view, each given by its
    /// first triangle of the assembled surface: patches are numbered again
    /// when the ridges change, the triangles are not.
    patch_triangles: BTreeSet<u32>,
    /// The patch a Shift-click in the outliner selects from, given so too.
    patch_anchor: Option<u32>,
    /// Volume step: the ridges selected in the view for their fans, by
    /// their numbers. Selecting patches takes them away, and selecting
    /// them takes the patches away.
    fan_selection: BTreeSet<u32>,
    /// Volume step: the ridge of a fan the pointer is on in the view, by
    /// its number. Found again as the pointer moves.
    fan_hover: Option<u32>,
    /// Volume step: the tags of the fans that are set, as last found.
    fan_tags: Option<FanTags>,
    /// What hides points of the surface in the view, for the tags on ridges.
    sight: Option<Sight>,
    /// The ridge whose menu a right-click opened, in the view or the
    /// outliner.
    ridge_menu: Option<usize>,
    /// Ridges step: the turns of the wheel over a tag on a ridge that have
    /// not made a whole step yet, and whether a tag was in use in the last
    /// frame: a change made on it is one undo step until it is left.
    tag_wheel: f32,
    tag_busy: bool,
    /// Geometry step: a click picks connected faces instead of a part.
    pick_faces: bool,
    /// The knife of the Geometry step: a line dragged over a part in the
    /// view is cut into its surface.
    knife: KnifeTool,
    /// Geometry step: the planes across x, y and z that the view of the
    /// parts is cut at, and that Cut cuts the parts at.
    cuts: [ViewCut; 3],
    /// Geometry step: how near a plane points are moved onto it when the
    /// parts are cut.
    cut_snap: f64,
    /// Geometry step: the borders chosen to be closed, by their numbers,
    /// and whether the borders are drawn in the view (while their list is
    /// open).
    borders_chosen: BTreeSet<usize>,
    borders_open: bool,
    /// The selected connected faces, each given by its part and its first
    /// triangle of the part's own surface: the triangles of a part are
    /// numbered again only when its own surface changes.
    faces: BTreeSet<(usize, u32)>,
    /// The patches that hold the selected faces, to draw them, and the
    /// scene they were found in.
    face_patches: Option<(u64, BTreeSet<usize>)>,
    /// The name being typed for the selected part, and which part it was
    /// started for.
    part_name: Option<(usize, String)>,
    /// One scale factor for x, y and z.
    uniform_scale: bool,
    /// The layers to set when a patch is ticked for ridges that have none
    /// yet, as last edited.
    layer_setting: Option<LayerSetting>,
    /// The volume layers that the next patch gets, once they
    /// were edited with no patch having any.
    patch_layer_setting: Option<LayerSetting>,
    /// The name of the boundary being typed in the Volume step, with the
    /// patches it is typed for.
    boundary_name: Option<(Vec<usize>, String)>,
    /// The name being typed in a row of the outliner, after a
    /// double-click on it.
    renaming: Option<Renaming>,
    /// Whether the places where fewer layers were made than set are marked
    /// on the surface mesh.
    show_fewer: bool,
    /// The name being typed for the selected ridge, and which ridge
    /// (by position and number) it was started for.
    name_input: Option<((usize, u32), String)>,
    /// Select tool: where a selection rectangle was started, in the window.
    box_start: Option<egui::Pos2>,
    hovered: Option<usize>,
    /// Add tool: the line laid so far. It becomes a ridge when finished.
    stroke: Stroke,
    /// Add tool: the mesh point or edge under the pointer, and the cost the
    /// preview was found by.
    hovered_target: Option<(PointOrEdge, PathCost)>,
    /// Add tool: what a click on the hovered point or edge would add,
    /// starting at the end of the line; empty when it cannot be reached.
    preview: Vec<u32>,
    /// Increases whenever the draw tool's marks change.
    marks_version: u64,
    view: Option<View>,
    /// Where what is done in the window is written down (ADR 0010).
    journal: Journal,
    /// The connection for AI clients, while it is switched on (ADR 0020).
    ai: Option<serve::Ai>,
    /// The connection is to be switched on with the next frame.
    ai_wanted: bool,
    /// Where the 3D view lay in the window in the last frame, in points.
    view_rect: Option<egui::Rect>,
    /// Debug: write the window to this file once it has settled, then quit.
    capture: Option<Capture>,
    frames: u32,
    /// What is kept for the user, whatever project is open.
    settings: Settings,
    /// The axis in the corner of the view that was clicked last, and where
    /// the pointer was, as long as it stays there.
    axis_clicked: Option<(usize, egui::Pos2)>,
    /// The view on its way to another direction: how it looked, how it is
    /// to look, and the time it set out.
    turning: Option<(Camera, Camera, f64)>,
    /// Debug: what the pointer is made to do before the picture of the
    /// window is taken, one event for every frame, the next one first at
    /// the end.
    pointer_script: Vec<Vec<egui::Event>>,
    /// The fingers on a touch screen.
    fingers: Fingers,
    /// Whether the window is used on a touch screen: what a mouse needs
    /// keys for has buttons then, and everything is large enough for a
    /// finger.
    touch_screen: bool,
    /// Touch screen: one finger draws a selection rectangle, and does not
    /// turn the view.
    touch_box: bool,
    /// Touch screen: a tap adds to the selection, as a click with Shift.
    touch_add: bool,
    /// Whether the window has room for one panel only, and which is open.
    small: bool,
    sheet: Option<Sheet>,
    /// How high the panel under the 3D view was dragged, how wide the one
    /// beside it, and the size that a drag going on now began with.
    sheet_height: Option<f32>,
    sheet_width: Option<f32>,
    sheet_dragged: Option<f32>,
    /// The size of the window without the keyboard of the screen.
    full_size: egui::Vec2,
    /// Where a finger scrolls, as the window was drawn last.
    scrolls: Vec<egui::Rect>,
}

/// The panels, one of which is open at a time in a small window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sheet {
    Outliner,
    Step,
    Messages,
}

/// How the panels are arranged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arrangement {
    /// All at the sides of the 3D view.
    Wide,
    /// One at a time under the 3D view, as on a phone held upright.
    Tall,
    /// One at a time beside the 3D view, as on a phone held sideways.
    Flat,
}

impl Arrangement {
    /// For a window of this size, in points. Only a page has the narrow
    /// ones: the window on a computer is made as large as it is needed.
    fn of(size: egui::Vec2, page: bool) -> Self {
        if !page || (size.x >= 900.0 && size.y >= 440.0) {
            Arrangement::Wide
        } else if size.x >= 560.0 && size.x > size.y {
            Arrangement::Flat
        } else {
            // Also a phone whose keyboard leaves less height than width.
            Arrangement::Tall
        }
    }

    /// The size of the panel that is open in a small window, its height or
    /// beside the 3D view its width: as it is `wanted`, as far as the 3D
    /// view and the panel both stay in sight in the `room` they share.
    fn sheet_size(self, wanted: f32, room: f32) -> f32 {
        let (panel, view) = match self {
            Arrangement::Flat => (280.0, 160.0),
            _ => (80.0, 60.0),
        };
        wanted.min(room - view).max(panel)
    }
}

impl App {
    pub fn new(
        opened: Option<(PathBuf, Document)>,
        surface: bool,
        volume: bool,
        step: Option<Mode>,
        journal: Journal,
        capture: Option<PathBuf>,
        select: Vec<u32>,
    ) -> Self {
        let mut app = App {
            document: None,
            message: String::new(),
            messages: Messages::default(),
            problem: None,
            hover_patch: None,
            view_patch: None,
            view_patch_at: None,
            marked: None,
            path_input: String::new(),
            camera: Camera::fit(1.0),
            style: ViewStyle::default(),
            mode: Mode::Geometry,
            tool: Tool::Select,
            show_surface: false,
            surface_hidden: false,
            show_volume: false,
            show_layers: true,
            layers_part: None,
            layers_with: None,
            clip_in_view: true,
            clip_drag: None,
            clip_grip: None,
            volume_wanted: false,
            view_show: false,
            view_clip: false,
            layers_apart: false,
            layer_kept: None,
            exporting: None,
            about: false,
            update: None,
            export_format: ExportFormat::VtkBinary,
            selected: BTreeSet::new(),
            part: None,
            patch_triangles: BTreeSet::new(),
            patch_anchor: None,
            fan_selection: BTreeSet::new(),
            fan_hover: None,
            fan_tags: None,
            sight: None,
            ridge_menu: None,
            tag_wheel: 0.0,
            tag_busy: false,
            pick_faces: false,
            knife: KnifeTool::default(),
            cut_snap: 0.0,
            cuts: [ViewCut {
                on: false,
                at: 0.0,
                keep_above: true,
            }; 3],
            borders_chosen: BTreeSet::new(),
            borders_open: false,
            faces: BTreeSet::new(),
            face_patches: None,
            part_name: None,
            uniform_scale: true,
            layer_setting: None,
            patch_layer_setting: None,
            boundary_name: None,
            renaming: None,
            show_fewer: false,
            name_input: None,
            box_start: None,
            hovered: None,
            stroke: Stroke::default(),
            hovered_target: None,
            preview: Vec::new(),
            marks_version: 0,
            view: None,
            journal,
            ai: None,
            ai_wanted: false,
            view_rect: None,
            capture: capture.map(|path| Capture {
                path,
                done: Arc::default(),
            }),
            frames: 0,
            settings: Settings::default(),
            axis_clicked: None,
            turning: None,
            pointer_script: Vec::new(),
            fingers: Fingers::default(),
            touch_screen: false,
            touch_box: false,
            touch_add: false,
            small: false,
            sheet: Some(Sheet::Step),
            sheet_height: None,
            sheet_width: None,
            sheet_dragged: None,
            full_size: egui::Vec2::ZERO,
            scrolls: Vec::new(),
        };
        if opened.is_none() {
            app.new_project();
        }
        if let Some((file, document)) = opened {
            app.adopt(&file, document);
            if let (true, Some(document)) = (surface || volume, &mut app.document) {
                document.start_surface();
                app.volume_wanted = volume;
                app.mode = if volume { Mode::Volume } else { Mode::Surface };
            }
            if let Some(document) = &app.document {
                app.selected = select
                    .iter()
                    .filter_map(|id| document.info.ridges.iter().position(|r| r.id == *id))
                    .collect();
            }
            if let Some(step) = step {
                app.mode = step;
                // Something to show the settings of.
                let parts = app.document.as_ref().map_or(0, |d| d.project().parts.len());
                if step == Mode::Geometry && parts > 0 {
                    app.part = Some(parts - 1);
                }
            }
        }
        app
    }

    /// Start a project without parts, in place of what is open.
    fn new_project(&mut self) {
        self.journal.action(&Action::New);
        match Document::empty() {
            Ok(document) => {
                self.adopt(Path::new(""), document);
                self.message = "New project: add parts in the Geometry step".into();
            }
            Err(e) => self.message = self.messages.fail("Could not start a project", e),
        }
    }

    fn open(&mut self, path: &Path) {
        self.journal.action(&Action::Open(path.to_path_buf()));
        match Document::open(path) {
            Ok(document) => self.adopt(path, document),
            Err(e) => {
                self.journal.note(&format!("open failed: {e}"));
                let title = format!("Could not open {}", file_name(path));
                self.message = self.messages.fail(title.clone(), e.clone());
                self.problem = Some((title, e));
            }
        }
    }

    /// Show a document that was opened from `path`.
    fn adopt(&mut self, path: &Path, mut document: Document) {
        document.journal = self.journal.clone();
        self.turning = None;
        self.camera = document.scene.fitted_camera();
        // A project that was saved with a view opens with that view.
        if let Some(view) = document.view
            && view.distance.is_finite()
            && view.distance > 0.0
        {
            self.camera.target = glam::DVec3::from(view.target);
            self.camera.distance = view.distance as f32;
            self.camera.yaw = (view.yaw_deg as f32).to_radians();
            let top = std::f32::consts::FRAC_PI_2;
            self.camera.pitch = (view.pitch_deg as f32).to_radians().clamp(-top, top);
            // The turntable has z up.
            if self.settings.trackball {
                self.camera.roll = (view.roll_deg as f32).to_radians();
            }
        }
        self.message = format!(
            "Opened {}: {}, {}",
            file_name(path),
            count(document.project().parts.len(), "part"),
            count(document.graph.ridges.len(), "ridge")
        );
        // The surface mesh that was saved with the project (ADR 0016).
        if let Some(generated) = &document.generated {
            self.journal.note(&format!(
                "surface mesh: {} triangles, {} points, as saved with the project",
                generated.check.triangles, generated.check.points
            ));
            self.message += ", with its surface mesh as it was saved";
        }
        if let Some(problem) = &document.ridge_problem {
            self.journal
                .note(&format!("the ridges break the rules: {problem}"));
            self.message += ". The ridges break the rules (see Messages)";
            self.messages.warn(
                "Ridges",
                format!(
                    "The ridges of {} break the rules: {problem}. Drawing a ridge splits ridges \
                     where others end in their middle.",
                    file_name(path)
                ),
            );
        }
        self.problem = None;
        self.show_surface = false;
        self.surface_hidden = false;
        self.show_volume = false;
        self.show_layers = true;
        self.path_input = path.display().to_string();
        self.document = Some(document);
        // The work starts from its first step.
        self.set_mode(Mode::Geometry);
        self.part = None;
        self.clear_patches();
        self.clear_interaction();
        if let Some(view) = &mut self.view {
            view.scene_version = None;
        }
    }

    /// Files dropped on the window: a project is opened; surface files
    /// are added as parts, or opened if nothing is open yet.
    fn take_files(&mut self, paths: &[PathBuf]) {
        if let Some(project) = paths.iter().find(|path| is_project_path(path)) {
            self.open(project);
        } else if self.document.is_none() {
            if let Some((first, rest)) = paths.split_first() {
                self.open(first);
                if self.document.is_some() && !rest.is_empty() {
                    self.import(rest);
                }
            }
        } else if !paths.is_empty() {
            self.import(paths);
        }
    }

    /// Add surface files as parts.
    fn import(&mut self, paths: &[PathBuf]) {
        let Some(document) = &mut self.document else {
            return;
        };
        self.message = match document.import(paths) {
            Ok(names) => format!("Added {}", names.join(", ")),
            Err(e) => self.messages.fail("Import failed", e),
        };
        self.clear_interaction();
    }

    /// What File › Export writes: the mesh of the step, once it is made,
    /// or in the Geometry and Ridges steps the part selected in the
    /// outliner.
    fn export_target(&self) -> Option<ExportTarget> {
        let document = self.document.as_ref()?;
        match self.mode {
            Mode::Surface => document.generated.as_ref().map(|_| ExportTarget::Surface),
            Mode::Volume => document.volume.as_ref().map(|_| ExportTarget::Volume),
            Mode::Geometry | Mode::Ridges => {
                let part = self.part?;
                let name = document.project().parts.get(part)?.name.clone();
                Some(ExportTarget::Part(part, name))
            }
        }
    }

    /// Ask for the format of what File › Export writes, in a dialog of
    /// the window; then for the file, and write it.
    fn export_ui(&mut self, ui: &mut egui::Ui) {
        let Some(target) = &self.exporting else {
            return;
        };
        let formats = target.formats();
        if !formats.contains(&self.export_format) {
            self.export_format = formats[0];
        }
        let mut write = false;
        let mut close = false;
        let shown = egui::Modal::new(egui::Id::unique("export")).show(ui.ctx(), |ui| {
            ui.set_max_width((ui.ctx().content_rect().width() - 40.0).min(360.0));
            ui.label(
                egui::RichText::new(format!("Export {}", target.name()))
                    .strong()
                    .size(16.0),
            );
            ui.add_space(4.0);
            ui.label("Format");
            for &format in formats {
                ui.radio_value(&mut self.export_format, format, format.label())
                    .on_hover_text(format.hint());
            }
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                write = ui
                    .button(if self.export_format == ExportFormat::OpenFoam {
                        "Choose the folder…"
                    } else {
                        "Choose the file…"
                    })
                    .on_hover_text("Ask where to write, and write it.")
                    .clicked();
                close = ui.button("Cancel").clicked();
            });
        });
        if write {
            let target = self.exporting.take();
            if let Some(target) = target {
                self.export(target);
            }
        } else if close || shown.should_close() {
            self.exporting = None;
        }
    }

    /// The dialogs of the Help menu: About, and what a check for updates
    /// found.
    fn help_ui(&mut self, ui: &mut egui::Ui) {
        use crate::update::{DOWNLOAD_PAGE, Found, REPOSITORY, VERSION};
        let title = |ui: &mut egui::Ui, text: &str| {
            ui.label(egui::RichText::new(text).strong().size(16.0));
            ui.add_space(4.0);
        };
        if self.about {
            let mut close = false;
            let shown = egui::Modal::new(egui::Id::unique("about")).show(ui.ctx(), |ui| {
                ui.set_max_width((ui.ctx().content_rect().width() - 40.0).min(360.0));
                title(ui, "PenguinMesh");
                ui.label(format!("Version {VERSION}"));
                ui.label("A mesh generator for numerical simulation.");
                ui.add_space(4.0);
                ui.label("Copyright (c) 2026 The PenguinMesh Authors");
                ui.label("Licensed under MIT or Apache-2.0, as you choose.");
                ui.hyperlink_to("Source code on GitHub", REPOSITORY);
                ui.add_space(8.0);
                close = ui.button("Close").clicked();
            });
            if close || shown.should_close() {
                self.about = false;
            }
        }
        if let Some(UpdateCheck::Asking(found)) = &self.update
            && let Ok(found) = found.try_recv()
        {
            self.update = Some(UpdateCheck::Found(found));
        }
        let Some(update) = &self.update else {
            return;
        };
        let mut close = false;
        let shown = egui::Modal::new(egui::Id::unique("update")).show(ui.ctx(), |ui| {
            ui.set_max_width((ui.ctx().content_rect().width() - 40.0).min(360.0));
            title(ui, "Check for updates");
            match update {
                UpdateCheck::Asking(_) => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Asking GitHub for the latest release…");
                    });
                }
                UpdateCheck::Found(Found::Latest) => {
                    ui.label(format!("PenguinMesh {VERSION} is the latest release."));
                }
                UpdateCheck::Found(Found::Newer(version)) => {
                    ui.label(format!("PenguinMesh {version} is out. This is {VERSION}."));
                    ui.hyperlink_to("Open the download page", DOWNLOAD_PAGE);
                }
                UpdateCheck::Found(Found::Failed(why)) => {
                    ui.label("Could not check for updates.");
                    ui.weak(why);
                }
            }
            ui.add_space(8.0);
            close = ui.button("Close").clicked();
        });
        if close || shown.should_close() {
            self.update = None;
        }
    }

    /// Ask where to write `target` in the chosen format, and write it.
    fn export(&mut self, target: ExportTarget) {
        let format = self.export_format;
        let Some(document) = &mut self.document else {
            return;
        };
        let (title, name) = match &target {
            ExportTarget::Part(_, name) => (format!("Export {name}"), name.as_str()),
            ExportTarget::Surface => ("Export the surface mesh".to_string(), "surface"),
            ExportTarget::Volume => ("Export the volume mesh".to_string(), "volume"),
        };
        let Some(path) = export_dialog(&title, name, format) else {
            return;
        };
        let encoding = format.encoding();
        let done = match target {
            ExportTarget::Part(part, _) => document.export_part(part, &path, encoding),
            ExportTarget::Surface => document.export_surface(&path, encoding),
            ExportTarget::Volume => document.export_volume(&path, encoding),
        };
        self.message = match done {
            Ok(()) if format == ExportFormat::OpenFoam => {
                format!("Exported to {}", path.join("constant/polyMesh").display())
            }
            Ok(()) => format!("Exported {}", file_name(&path)),
            Err(e) => self.messages.fail("Export failed", e),
        };
    }

    /// Save the project, asking where if it was never saved or if `ask`.
    fn save(&mut self, ask: bool) {
        let Some(document) = &mut self.document else {
            return;
        };
        let path = match &document.path {
            Some(path) if !ask => {
                // In a browser, every save is a download.
                #[cfg(target_arch = "wasm32")]
                crate::web::download_when_written(path);
                Some(path.clone())
            }
            _ => save_dialog(&document.default_path()),
        };
        if let Some(path) = path {
            // The view goes with the project, to go on from where it was.
            document.view = Some(SavedView {
                target: self.camera.target.to_array(),
                distance: f64::from(self.camera.distance),
                yaw_deg: f64::from(self.camera.yaw.to_degrees()),
                pitch_deg: f64::from(self.camera.pitch.to_degrees()),
                roll_deg: f64::from(self.camera.roll.to_degrees()),
            });
            self.message = match document.save(&path) {
                Ok(()) => format!("Saved {}", file_name(&path)),
                Err(e) => self.messages.fail("Save failed", e),
            };
        }
    }

    /// Forget selection and tool state that refer to ridges by index:
    /// indices change whenever the ridges change.
    fn clear_interaction(&mut self) {
        self.selected.clear();
        self.part_name = None;
        if let Some(document) = &self.document {
            self.part = self
                .part
                .filter(|&part| part < document.project().parts.len());
        }
        self.box_start = None;
        self.hovered = None;
        self.knife.cancel();
        self.cancel_stroke();
        // What was marked was found in the document as it was.
        self.marked = None;
    }

    /// Drop the line being drawn.
    fn cancel_stroke(&mut self) {
        self.stroke.clear();
        self.hovered_target = None;
        self.preview.clear();
        self.marks_version += 1;
    }

    /// Take back the last click of the line being drawn.
    fn step_back_stroke(&mut self) {
        self.stroke.step_back();
        self.hovered_target = None; // the preview is recomputed from the new end
        self.preview.clear();
        self.marks_version += 1;
    }

    /// Make the line being drawn a ridge.
    fn finish_stroke(&mut self) {
        let Some(document) = &mut self.document else {
            return;
        };
        let points = self.stroke.points().to_vec();
        if points.len() < 2 {
            self.message = "Nothing drawn: click at least two points.".into();
        } else if document.add_ridge(&points) {
            self.message = format!("Added a ridge through {} points", points.len());
        } else {
            self.message = "The line follows existing ridges; nothing was added.".into();
        }
        self.clear_interaction();
    }

    /// Remove a part with its ridges. Undo brings it back.
    fn remove_part(&mut self, part: usize) {
        let Some(document) = &mut self.document else {
            return;
        };
        let Some(name) = document.project().parts.get(part).map(|p| p.name.clone()) else {
            return;
        };
        document.remove_part(part);
        self.part = None;
        // The triangles of the parts after it are numbered again.
        self.clear_patches();
        self.part_name = None;
        self.message = format!("Removed {name}");
        self.clear_interaction();
    }

    /// Whether clicks in the view and Ctrl+A pick patches: in the Surface
    /// and Volume steps. The Ridges step picks ridges.
    fn picks_patches(&self) -> bool {
        matches!(self.mode, Mode::Surface | Mode::Volume)
    }

    /// Drop the selections that are given by triangles, for when the
    /// triangles are numbered again.
    fn clear_patches(&mut self) {
        self.patch_triangles.clear();
        self.patch_anchor = None;
        self.faces.clear();
        self.face_patches = None;
    }

    /// Remove the selected connected faces from their parts. Undo brings
    /// them back.
    fn remove_faces(&mut self) {
        let Some(document) = &mut self.document else {
            return;
        };
        let triangles: Vec<(usize, u32)> = self.faces.iter().copied().collect();
        if triangles.is_empty() {
            return;
        }
        self.message = match document.remove_connected_faces(&triangles) {
            Ok(removed) => format!("Removed {}", count(removed, "face")),
            Err(e) => self.messages.fail("Could not remove the faces", e),
        };
        // The triangles of the parts are numbered again.
        self.clear_patches();
        self.clear_interaction();
    }

    fn delete_selected(&mut self) {
        let Some(document) = &mut self.document else {
            return;
        };
        if self.selected.is_empty() {
            return;
        }
        let ridges: Vec<usize> = self.selected.iter().copied().collect();
        let first = document.info.ridges[ridges[0]].id;
        let stay = document.ridges_on_borders(&ridges);
        document.delete_ridges(&ridges);
        self.message = match (ridges.as_slice(), stay) {
            ([_], 0) => format!("Deleted ridge {first}"),
            ([_], _) => format!(
                "Ridge {first} stays where it runs along the border of a part, which always has a ridge"
            ),
            (_, 0) => format!("Deleted {}", count(ridges.len(), "ridge")),
            _ => format!(
                "Deleted {}; {} where {} along the border of a part, which always has a \
                 ridge",
                count(ridges.len() - stay, "ridge"),
                if stay == 1 {
                    "1 stays".to_string()
                } else {
                    format!("{stay} stay")
                },
                if stay == 1 { "it runs" } else { "they run" }
            ),
        };
        self.clear_interaction();
    }

    fn undo(&mut self, redo: bool) {
        self.undo_steps(1, redo);
    }

    /// Undo so many steps, or do them again with `redo`: to go back to a
    /// step of the history.
    fn undo_steps(&mut self, steps: usize, redo: bool) {
        if let Some(document) = &mut self.document {
            for _ in 0..steps {
                if redo {
                    document.redo();
                } else {
                    document.undo();
                }
            }
            // Undoing may bring back or take away a part, and with it the
            // numbers of the triangles after it.
            self.clear_patches();
            self.clear_interaction();
        }
    }

    fn shortcuts(&mut self, ui: &egui::Ui) {
        // In a browser a dropped file has no path: the page reads it, and
        // it comes later, by `take_from_page`.
        #[cfg(target_arch = "wasm32")]
        ui.input(|i| crate::web::take_dropped(&i.raw.dropped_files));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let dropped: Vec<PathBuf> = ui.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .map(|f| f.path().to_path_buf())
                    .filter(|path| !path.as_os_str().is_empty())
                    .collect()
            });
            self.take_files(&dropped);
        }
        // Saving works while typing too.
        if ui.input(|i| i.key_pressed(egui::Key::S) && i.modifiers.command) {
            self.save(false);
        }
        if ui.ctx().egui_wants_keyboard_input() {
            return; // typing in a text field
        }
        let (delete, escape, undo, redo, enter, select_all) = ui.input(|i| {
            let z = i.key_pressed(egui::Key::Z) && i.modifiers.command;
            (
                i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Escape),
                z && !i.modifiers.shift,
                (z && i.modifiers.shift) || (i.key_pressed(egui::Key::Y) && i.modifiers.command),
                i.key_pressed(egui::Key::Enter),
                i.key_pressed(egui::Key::A) && i.modifiers.command,
            )
        });
        // In the Geometry step, Delete removes the selected faces, or the
        // selected part.
        if delete && self.mode == Mode::Geometry {
            if self.pick_faces {
                self.remove_faces();
            } else if let Some(part) = self.part {
                self.remove_part(part);
            }
        }
        // The keys for ridges act in their step only, and on patches where
        // they are picked.
        let patches = self.picks_patches();
        let ridges = self.mode == Mode::Ridges && !patches;
        if select_all
            && patches
            && let Some(document) = &self.document
        {
            self.patch_triangles = (0..document.graph.patches.len())
                .filter_map(|p| triangle_of(&document.graph, p))
                .collect();
            self.fan_selection.clear();
        }
        let (delete, enter, select_all) = (
            delete && ridges,
            enter && self.mode == Mode::Ridges,
            select_all && ridges,
        );
        // While a line is being drawn, the keys act on the line.
        let drawing = !self.stroke.is_empty();
        if delete || (undo && drawing) {
            if drawing {
                self.step_back_stroke();
            } else {
                self.delete_selected();
            }
        }
        if escape {
            self.cancel_stroke();
            self.selected.clear();
            self.clear_patches();
            self.fan_selection.clear();
        }
        if select_all
            && self.tool == Tool::Select
            && let Some(document) = &self.document
        {
            self.selected = (0..document.graph.ridges.len()).collect();
        }
        if enter && drawing {
            self.finish_stroke();
        }
        if undo && !drawing {
            self.undo(false);
        }
        if redo {
            self.undo(true);
        }
    }

    /// In a browser the files come later, by `take_from_page`.
    #[cfg(target_arch = "wasm32")]
    fn open_dialog(&mut self) {
        crate::web::pick(false);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn open_dialog(&mut self) {
        let mut extensions = vec!["json".to_string()];
        extensions.extend(both_cases(&SURFACE_EXTENSIONS));
        let chosen = rfd::FileDialog::new()
            .set_title("Open a project or a surface")
            .add_filter(
                format!(
                    "Project (.pmesh.json) or surface ({})",
                    names(&SURFACE_EXTENSIONS)
                ),
                &extensions,
            )
            .add_filter(
                format!("Volume mesh ({})", names(&VOLUME_EXTENSIONS)),
                &both_cases(&VOLUME_EXTENSIONS),
            )
            .pick_file();
        if let Some(path) = chosen {
            self.open(&path);
        }
    }

    /// In a browser the files come later, by `take_from_page`.
    #[cfg(target_arch = "wasm32")]
    fn import_dialog(&mut self) {
        crate::web::pick(true);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn import_dialog(&mut self) {
        let chosen = rfd::FileDialog::new()
            .set_title("Import surfaces as parts")
            .add_filter(
                format!("Surface ({})", names(&SURFACE_EXTENSIONS)),
                &both_cases(&SURFACE_EXTENSIONS),
            )
            .add_filter(
                format!("Volume mesh ({})", names(&VOLUME_EXTENSIONS)),
                &both_cases(&VOLUME_EXTENSIONS),
            )
            .pick_files();
        if let Some(paths) = chosen {
            self.take_files(&paths);
        }
    }

    /// Which picture the 3D view shows now: the eyes of the meshes in the
    /// outliner decide, as far as the meshes are there.
    fn picture(&self) -> Picture {
        match &self.document {
            Some(document) if self.show_volume && document.volume.is_some() => Picture::VolumeMesh,
            Some(document) if self.show_surface && document.generated.is_some() => {
                Picture::SurfaceMesh
            }
            // The volume layers can be shown without the
            // surface mesh they stand on.
            Some(document)
                if self.mode == Mode::Volume
                    && self.show_layers
                    && document.layers.is_some()
                    && document.generated.is_some() =>
            {
                Picture::SurfaceMesh
            }
            _ => Picture::Parts,
        }
    }

    /// The planes that the view of the parts is cut at: those that are on,
    /// in the Geometry step.
    fn view_cuts(&self) -> Vec<Cut> {
        match self.mode {
            Mode::Geometry => planes_of(&self.cuts),
            _ => Vec::new(),
        }
    }

    /// Start with the settings of the user, and keep them when they are
    /// changed.
    pub fn with_settings(mut self, settings: Settings) -> Self {
        self.settings = settings;
        self
    }

    /// For pictures of the window: start with the knife of the Geometry
    /// step in hand, for a line along the axis named, or a free one; with
    /// `-through` after it, for a line cut through the part.
    pub fn with_knife(mut self, line: Option<&str>) -> Self {
        if let Some(line) = line {
            self.knife.on = true;
            self.knife.through = line.ends_with("-through");
            let line = line.trim_end_matches("-through");
            self.knife.axis = ["x", "y", "z"].iter().position(|&axis| axis == line);
            self.style.triangle_edges = true;
        }
        self
    }

    /// For pictures of the window: cut the view of the parts at these
    /// planes from the start.
    pub fn with_view_cuts(mut self, cuts: &[Cut]) -> Self {
        for cut in cuts {
            self.cuts[cut.axis % 3] = ViewCut {
                on: true,
                at: cut.at,
                keep_above: cut.keep_above,
            };
        }
        self
    }

    /// What the plane in the view and the Clip settings of the Volume
    /// step cut open: the volume mesh where it is shown, else the layers
    /// of the part chosen in the outliner, or of the first with layers.
    fn clip_target(&self) -> Option<ClipTarget> {
        let document = self.document.as_ref()?;
        if self.mode != Mode::Volume {
            return None;
        }
        match self.picture() {
            Picture::VolumeMesh => Some(ClipTarget::VolumeMesh),
            Picture::SurfaceMesh if self.show_layers => {
                let parts = document.layer_parts();
                let chosen = self
                    .layers_part
                    .as_ref()
                    .filter(|name| parts.iter().any(|part| part.name == **name));
                let name = chosen.or(parts.first().map(|part| &part.name))?;
                Some(ClipTarget::Layers(name.clone()))
            }
            _ => None,
        }
    }

    /// Whether the plane something is cut open at is drawn in the view, to
    /// be moved and tilted there: with Plane in the view on, as it starts,
    /// whether Clip is unfolded or not. Clip only shows and sets the plane.
    fn plane_in_view(&self) -> bool {
        self.clip_in_view && self.clip_target().is_some()
    }

    /// The part whose layers are what is selected in the Volume step:
    /// they were chosen in the outliner or the view, and no patches were
    /// selected since.
    fn layers_chosen(&self) -> Option<String> {
        match self.clip_target()? {
            ClipTarget::Layers(name)
                if self.layers_part.as_ref() == Some(&name)
                    && self.layers_with.as_ref() == Some(&self.patch_triangles) =>
            {
                Some(name)
            }
            _ => None,
        }
    }

    /// Whether the patches can be picked in the 3D view: where the parts
    /// or the surface mesh are drawn. With the volume mesh they are in the
    /// Volume step, when the surface mesh is drawn with it.
    fn patches_pickable(&self) -> bool {
        let surface = self.show_surface
            && self
                .document
                .as_ref()
                .is_some_and(|d| d.generated.is_some());
        match self.picture() {
            Picture::Parts => true,
            Picture::SurfaceMesh => self.mode != Mode::Volume || surface,
            Picture::VolumeMesh => self.mode == Mode::Volume && surface,
        }
    }

    /// Whether the volume layers can be picked in the 3D view: where they
    /// are drawn, in the Volume step before the volume mesh is shown.
    fn layers_pickable(&self) -> bool {
        self.mode == Mode::Volume && self.show_layers && self.picture() == Picture::SurfaceMesh
    }

    /// Whether the ridges with a fan of the volume layers, and those that
    /// could have one, are drawn and picked in the 3D view: in the Volume
    /// step, on the surface they lie on, before the volume mesh is shown.
    fn fans_drawn(&self) -> bool {
        self.mode == Mode::Volume
            && self.picture() != Picture::VolumeMesh
            && self.patches_pickable()
    }

    /// Turn the view to what is selected: in the step shown, the ridges,
    /// patches or connected faces; else the part selected in the outliner;
    /// else what the view draws now, without what is hidden. The direction
    /// of the view stays.
    fn fit_view(&mut self) {
        let Some(document) = &self.document else {
            return;
        };
        let before = self.camera;
        // The layers of a part, if they are what is selected.
        let layers = self
            .layers_chosen()
            .and_then(|name| document.layers_bounds(&name))
            .map(|(low, high)| {
                let (low, high) = (glam::DVec3::from(low), glam::DVec3::from(high));
                ((0.5 * (low + high)).to_array(), 0.5 * (high - low).length())
            });
        let sphere = match (layers, self.selection_points(document)) {
            (Some(layers), _) => Some(layers),
            (None, Some(points)) => {
                bounding_sphere(points.iter().map(|&v| document.mesh().points[v as usize]))
            }
            // In the Volume step, the outer box holds all there is.
            (None, None) if self.mode == Mode::Volume && document.outer_box_sphere().is_some() => {
                document.outer_box_sphere()
            }
            (None, None) => self
                .part
                .and_then(|part| document.part_sphere(part))
                .or_else(|| {
                    let shown = self.shown_points(document);
                    bounding_sphere(shown.iter().map(|&v| document.mesh().points[v as usize]))
                }),
        };
        self.camera = match sphere {
            Some((middle, radius)) => {
                let scene = &document.scene;
                Camera::fit_to(
                    document.view_radius(),
                    scene.origin,
                    glam::DVec3::from(middle),
                    (radius as f32).max(1e-6 * scene.radius),
                )
            }
            None => document.scene.fitted_camera(),
        };
        self.camera.turn_as(&before);
    }

    /// The points of the assembled surface under what the 3D view draws:
    /// the parts whose eye is open, and of them, where the surface mesh is
    /// drawn, the patches whose eye is open.
    fn shown_points(&self, document: &Document) -> Vec<u32> {
        let parts = &document.project().parts;
        let meshed = self.picture() == Picture::SurfaceMesh;
        let patches = document.graph.patches.iter().enumerate();
        patches
            .filter(|&(patch, _)| {
                let part = document
                    .part_of_patch(patch)
                    .and_then(|part| parts.get(part));
                part.is_some_and(|part| part.visible)
                    && (!meshed || document.surface_patch_shown(patch))
            })
            .flat_map(|(_, patch)| patch.triangles.iter().copied())
            .flat_map(|t| document.mesh().triangles[t as usize])
            .collect()
    }

    /// The points of the assembled surface under what is selected in the
    /// step shown, the kind the step selects first: `None` when nothing of
    /// these kinds is selected. Another kind of selection is another list
    /// here.
    fn selection_points(&self, document: &Document) -> Option<Vec<u32>> {
        let graph = &document.graph;
        let corners_of = |triangles: &mut dyn Iterator<Item = u32>| -> Vec<u32> {
            triangles
                .flat_map(|t| document.mesh().triangles[t as usize])
                .collect()
        };
        let ridges = || -> Vec<u32> {
            self.selected
                .iter()
                .filter_map(|&r| graph.ridges.get(r))
                .flat_map(|ridge| ridge.points.iter().copied())
                .collect()
        };
        let patches = || -> Vec<u32> {
            let chosen: BTreeSet<u32> = self
                .patch_triangles
                .iter()
                .filter_map(|&t| graph.triangle_patch.get(t as usize).copied())
                .collect();
            corners_of(
                &mut chosen
                    .iter()
                    .filter_map(|&p| graph.patches.get(p as usize))
                    .flat_map(|patch| patch.triangles.iter().copied()),
            )
        };
        let faces = || corners_of(&mut selected_faces(document, &self.faces).into_iter());
        let kinds: Vec<&dyn Fn() -> Vec<u32>> = match self.mode {
            Mode::Geometry => vec![&faces],
            Mode::Ridges => vec![&ridges],
            Mode::Surface => vec![&patches, &ridges],
            Mode::Volume => vec![&patches],
        };
        kinds
            .into_iter()
            .map(|points| points())
            .find(|points| !points.is_empty())
    }

    /// Go to another step of the work, and show what belongs to it.
    fn set_mode(&mut self, mode: Mode) {
        if mode == self.mode {
            return;
        }
        self.mode = mode;
        self.cancel_stroke();
        self.hovered = None;
        self.hovered_target = None;
        self.box_start = None;
        if mode != Mode::Ridges {
            self.tool = Tool::Select;
        }
        // What is shown follows the step; the eyes in the outliner change
        // it from there. The surface mesh is shown in the Volume step too,
        // with the volume mesh: its patches are what is picked there. It
        // stays hidden only if its eye was closed by hand.
        let (surface, volume) = self.document.as_ref().map_or((false, false), |d| {
            (d.generated.is_some(), d.volume.is_some())
        });
        let surface = surface && !self.surface_hidden;
        (self.show_surface, self.show_volume) = match mode {
            Mode::Geometry | Mode::Ridges => (false, false),
            Mode::Surface => (surface, false),
            Mode::Volume => (surface, volume),
        };
    }

    /// The View menu: how a drag turns the view, and how it sees, kept for
    /// the user.
    fn view_menu(&mut self, ui: &mut egui::Ui) {
        let before = self.settings.clone();
        ui.menu_button("Rotation", |ui| {
            let trackball = &mut self.settings.trackball;
            ui.radio_value(trackball, false, "Turntable")
                .on_hover_text("The view turns around z, which stays up.");
            ui.radio_value(trackball, true, "Trackball").on_hover_text(
                "The view turns any way, and rolls where it is dragged near the edge.",
            );
        });
        ui.menu_button("Projection", |ui| {
            let orthographic = &mut self.settings.orthographic;
            ui.radio_value(orthographic, false, "Perspective")
                .on_hover_text("What is farther away is smaller.");
            ui.radio_value(orthographic, true, "Orthographic")
                .on_hover_text("What is farther away is as large: parallel lines stay parallel.");
        });
        if self.settings != before {
            ui.close();
            if !self.settings.trackball {
                self.camera.roll = 0.0;
            }
            if let Err(e) = self.settings.save() {
                self.message = self.messages.fail("Could not keep the settings", e);
            }
        }
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        // Everything in the bar sits on one line through its middle, the
        // small buttons too: the steps are taller than they are.
        let size = egui::vec2(ui.available_width(), 30.0);
        let middle = egui::Layout::left_to_right(egui::Align::Center);
        ui.allocate_ui_with_layout(size, middle, |ui| {
            let has_document = self.document.is_some();
            ui.menu_button("File", |ui| self.file_menu(ui));
            ui.menu_button("View", |ui| self.view_menu(ui));
            ui.menu_button("Help", |ui| self.help_menu(ui));
            ui.separator();

            ui.add_enabled_ui(has_document, |ui| {
                // The steps of the work, in their order. A step that makes
                // a mesh tells whether the mesh is there.
                let states = (self.document.as_ref())
                    .map(|document| (surface_state(document), volume_state(document)));
                for (i, mode) in Mode::ALL.into_iter().enumerate() {
                    if i > 0 {
                        ui.weak("›");
                    }
                    let state = match mode {
                        Mode::Surface => states.map(|s| s.0),
                        Mode::Volume => states.map(|s| s.1),
                        Mode::Geometry | Mode::Ridges => None,
                    };
                    let hint = match state {
                        Some(state) => format!("{}\n\n{}", mode.hint(), state.hint()),
                        None => mode.hint().to_string(),
                    };
                    if step(ui, i + 1, mode.name(), self.mode == mode, state)
                        .on_hover_text(hint)
                        .clicked()
                    {
                        self.set_mode(mode);
                    }
                }
                ui.separator();

                self.undo_buttons(ui);
                ui.separator();

                if glyph_button(ui, Glyph::Fit, "Fit view", false)
                    .on_hover_text(
                        "Show the whole of what is selected: the ridges, patches or faces \
                         selected in this step, else the part selected in the outliner, else \
                         everything that is shown. The direction of the view stays.",
                    )
                    .clicked()
                {
                    self.fit_view();
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                self.ai_button(ui);
                if let Some(document) = &self.document {
                    // The project, and whether it has changes to save.
                    let changed = document.unsaved_changes();
                    let (name, hint) = match &document.path {
                        Some(path) => (
                            file_name(path),
                            format!(
                                "{}\n{}",
                                path.display(),
                                if changed {
                                    "• Changes since it was last saved: File › Save (Ctrl+S) \
                                     saves them."
                                } else {
                                    "Saved as it is."
                                }
                            ),
                        ),
                        None => (
                            "Untitled (not saved)".to_string(),
                            "The project was not saved yet: File › Save (Ctrl+S) asks where."
                                .to_string(),
                        ),
                    };
                    let shown = if changed { format!("• {name}") } else { name };
                    ui.add(egui::Label::new(egui::RichText::new(shown).weak()).truncate())
                        .on_hover_text(hint);
                }
            });
        });
    }

    fn file_menu(&mut self, ui: &mut egui::Ui) {
        let has_document = self.document.is_some();
        if ui
            .button("New")
            .on_hover_text("Start a project without parts, in place of what is open.")
            .clicked()
        {
            ui.close();
            self.new_project();
        }
        if ui
            .button("Open…")
            .on_hover_text(format!(
                "Open a project (.pmesh.json), or a surface ({}) as a new project of \
                 one part.",
                names(&SURFACE_EXTENSIONS)
            ))
            .clicked()
        {
            ui.close();
            self.open_dialog();
        }
        if ui
            .button("Import…")
            .on_hover_text(format!(
                "Add surfaces ({}) as parts. You can also drop the files on the \
                 window.",
                names(&SURFACE_EXTENSIONS)
            ))
            .clicked()
        {
            ui.close();
            self.import_dialog();
        }
        ui.separator();
        if ui
            .add_enabled(has_document, egui::Button::new("Save"))
            .on_hover_text("Save the project: the parts, their ridges and the settings (Ctrl+S).")
            .clicked()
        {
            ui.close();
            self.save(false);
        }
        if ui
            .add_enabled(has_document, egui::Button::new("Save as…"))
            .on_hover_text("Save the project under another name.")
            .clicked()
        {
            ui.close();
            self.save(true);
        }
        ui.separator();
        // What is worked on is what is written: the mesh of the
        // step, or the part selected in the outliner.
        let target = self.export_target();
        let label = match &target {
            Some(target) => format!("Export {}…", target.name()),
            None => "Export…".to_string(),
        };
        if ui
            .add_enabled(target.is_some(), egui::Button::new(label))
            .on_hover_text(
                "Write what is worked on to a file: the surface mesh in the Surface \
                 step, the volume mesh in the Volume step, and the part selected in \
                 the outliner in the Geometry and Ridges steps. The format is asked \
                 for next.",
            )
            .on_disabled_hover_text(
                "There is nothing to write here. In the Surface and Volume steps \
                 the mesh of the step is written, once it is generated; in the \
                 Geometry and Ridges steps, the part selected in the outliner.",
            )
            .clicked()
            && let Some(target) = target
        {
            ui.close();
            self.exporting = Some(target);
        }
        if let Some(log) = self.journal.path() {
            ui.separator();
            if ui
                .button("Copy the path of the log")
                .on_hover_text(format!(
                    "What is done in this window is written to\n{}\n\
                     `pmesh-gui --replay` with that file does the same again. \
                     Start with --no-log, or set PENGUINMESH_LOG=off, to write no log.",
                    log.display()
                ))
                .clicked()
            {
                ui.ctx().copy_text(log.display().to_string());
                ui.close();
                self.message = format!("Copied {}", log.display());
            }
        }
        // A page has no paths to type.
        if cfg!(target_arch = "wasm32") {
            return;
        }
        ui.separator();
        // The path can also be typed or pasted; Enter opens it.
        ui.label("Open by path");
        let field = ui.add(
            egui::TextEdit::singleline(&mut self.path_input)
                .hint_text("path to a .pmesh.json file, or a file to import")
                .desired_width(320.0),
        );
        if field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            let path = PathBuf::from(self.path_input.trim());
            ui.close();
            self.open(&path);
        }
    }

    fn help_menu(&mut self, ui: &mut egui::Ui) {
        #[cfg(not(target_arch = "wasm32"))]
        if ui
            .button("Check for updates…")
            .on_hover_text("Ask GitHub whether a newer release is out. Nothing is downloaded.")
            .clicked()
        {
            ui.close();
            let ctx = ui.ctx().clone();
            self.update = Some(UpdateCheck::Asking(crate::update::check(move || {
                ctx.request_repaint()
            })));
        }
        if ui.button("About").clicked() {
            ui.close();
            self.about = true;
        }
    }

    fn undo_buttons(&mut self, ui: &mut egui::Ui) {
        // What Undo and Redo would do, in words.
        let (can_undo, can_redo) = self
            .document
            .as_ref()
            .map_or((false, false), |d| (d.can_undo(), d.can_redo()));
        let (undo_name, redo_name) = self.document.as_ref().map_or((None, None), |d| {
            (
                d.undo_name().map(str::to_string),
                d.redo_name().map(str::to_string),
            )
        });
        let undo_hint = match &undo_name {
            Some(name) => {
                format!("Undo: {name} (Ctrl+Z). Right-click for the steps before it.")
            }
            None => "Nothing to undo (Ctrl+Z)".to_string(),
        };
        let undo_button = turn_button(ui, false, can_undo).on_hover_text(undo_hint);
        if undo_button.clicked() {
            self.undo(false);
        }
        self.steps_menu(&undo_button, false);
        let redo_hint = match &redo_name {
            Some(name) => format!(
                "Redo: {name} (Ctrl+Shift+Z or Ctrl+Y). Right-click for the steps after it."
            ),
            None => "Nothing to redo (Ctrl+Shift+Z or Ctrl+Y)".to_string(),
        };
        let redo_button = turn_button(ui, true, can_redo).on_hover_text(redo_hint);
        if redo_button.clicked() {
            self.undo(true);
        }
        self.steps_menu(&redo_button, true);
    }

    /// The bar at the top of a small window: the menus in one, Undo, Redo
    /// and Fit view, and the steps, in a line of their own where the window
    /// is `narrow`.
    fn small_toolbar(&mut self, ui: &mut egui::Ui, narrow: bool) {
        let has_document = self.document.is_some();
        ui.horizontal(|ui| {
            ui.menu_button("Menu", |ui| {
                ui.menu_button("File", |ui| self.file_menu(ui));
                ui.menu_button("View", |ui| self.view_menu(ui));
                ui.menu_button("Help", |ui| self.help_menu(ui));
            });
            ui.add_enabled_ui(has_document, |ui| {
                self.undo_buttons(ui);
                if glyph_button(ui, Glyph::Fit, "", false)
                    .on_hover_text("Fit view: show the whole of what is selected, else everything.")
                    .clicked()
                {
                    self.fit_view();
                }
            });
            if !narrow {
                self.small_steps(ui);
            } else if let Some(document) = &self.document {
                let name = (document.path.as_deref()).map_or("Untitled".to_string(), file_name);
                let changed = if document.unsaved_changes() {
                    "• "
                } else {
                    ""
                };
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let text = egui::RichText::new(format!("{changed}{name}")).weak();
                    ui.add(egui::Label::new(text).truncate());
                });
            }
        });
        if narrow {
            ui.horizontal(|ui| self.small_steps(ui));
        }
    }

    /// The steps of the work, sharing the width that is left.
    fn small_steps(&mut self, ui: &mut egui::Ui) {
        let states = (self.document.as_ref())
            .map(|document| (surface_state(document), volume_state(document)));
        ui.spacing_mut().item_spacing.x = 4.0;
        let each = ((ui.available_width() - 3.0 * 4.0) / 4.0).floor();
        ui.add_enabled_ui(self.document.is_some(), |ui| {
            for mode in Mode::ALL {
                let state = match mode {
                    Mode::Surface => states.map(|s| s.0),
                    Mode::Volume => states.map(|s| s.1),
                    Mode::Geometry | Mode::Ridges => None,
                };
                let open = self.mode == mode;
                if small_step(ui, mode.name(), each, open, state).clicked() {
                    self.set_mode(mode);
                }
            }
        });
    }

    /// The bar at the bottom of a small window: what was done last, or
    /// that a mesh is being generated, and the panels to open.
    fn small_bottom(&mut self, ui: &mut egui::Ui, warnings: usize, narrow: bool) {
        let told = warnings + self.messages.kept().count();
        let messages = match told {
            0 => "Messages".to_string(),
            n => format!("Messages ({n})"),
        };
        let tabs = [
            (Sheet::Outliner, "Outliner"),
            (Sheet::Step, "Settings"),
            (Sheet::Messages, messages.as_str()),
        ];
        let tab = |ui: &mut egui::Ui, open: &mut Option<Sheet>, at: usize, size: egui::Vec2| {
            let (sheet, name) = tabs[at];
            let button = egui::Button::new(name).selected(*open == Some(sheet));
            if ui.add_sized(size, button).clicked() {
                *open = (*open != Some(sheet)).then_some(sheet);
            }
        };
        if narrow {
            ui.horizontal(|ui| self.done_or_doing(ui));
            ui.columns(3, |columns| {
                for (at, ui) in columns.iter_mut().enumerate() {
                    let size = egui::vec2(ui.available_width(), 40.0);
                    tab(ui, &mut self.sheet, at, size);
                }
            });
            return;
        }
        // Held sideways, a phone has no height to spare: all in one line.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for at in (0..tabs.len()).rev() {
                tab(ui, &mut self.sheet, at, egui::vec2(110.0, 34.0));
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                self.done_or_doing(ui);
            });
        });
    }

    fn done_or_doing(&self, ui: &mut egui::Ui) {
        if (self.document.as_ref()).is_some_and(|d| d.is_generating() || d.is_filling()) {
            ui.spinner();
            ui.label("Generating…");
        } else {
            ui.add(egui::Label::new(&self.message).truncate());
        }
    }

    /// The panel that is open in a small window.
    fn sheet_ui(&mut self, ui: &mut egui::Ui, sheet: Sheet, warnings: &[Entry]) -> Option<Asked> {
        let mut asked = None;
        let height = ui.available_height();
        within_width(ui, |ui| {
            if sheet == Sheet::Messages {
                asked = crate::messages::section(
                    ui,
                    &mut self.messages,
                    warnings,
                    height,
                    self.show_fewer,
                    self.marked.as_ref(),
                );
                return;
            }
            egui::ScrollArea::vertical()
                .id_salt(("sheet", sheet as u8, self.mode as u8))
                .auto_shrink([false; 2])
                .show(ui, |ui| {
                    match sheet {
                        Sheet::Outliner => self.outliner(ui),
                        _ => self.mode_panel(ui),
                    }
                    // The keyboard of the screen came: what is typed in
                    // stays in sight.
                    let shrunk = ui.ctx().content_rect().height() < self.full_size.y - 100.0;
                    let field = ui.ctx().memory(|memory| memory.focused());
                    if shrunk
                        && ui.ctx().egui_wants_keyboard_input()
                        && let Some(field) = field.and_then(|id| ui.ctx().read_response(id))
                    {
                        ui.scroll_to_rect(field.rect, None);
                    }
                });
        });
        asked
    }

    /// The panels at the sides of the 3D view, and the line at the bottom.
    fn side_panels(&mut self, ui: &mut egui::Ui, warnings: &[Entry]) -> Option<Asked> {
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        let mut asked = None;
        // The panels are as wide as the user drags them, whatever they hold:
        // the 3D view does not change its size as notes come and go.
        let left = egui::Panel::left("outliner")
            .default_size(OUTLINER_WIDTH)
            .size_range(OUTLINER_WIDTH..=3.0 * OUTLINER_WIDTH)
            .show(ui, |ui| {
                within_width(ui, |ui| {
                    // The errors and warnings in full, under the outliner, up to
                    // almost half its height.
                    let most = 0.45 * ui.available_height();
                    egui::Panel::bottom("messages")
                        .resizable(false)
                        .show(ui, |ui| {
                            asked = crate::messages::section(
                                ui,
                                &mut self.messages,
                                warnings,
                                most,
                                self.show_fewer,
                                self.marked.as_ref(),
                            );
                        });
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        if self.document.is_none() {
                            ui.label("Nothing is open.");
                            if ui.button("Open…").clicked() {
                                self.open_dialog();
                            }
                        } else {
                            self.outliner(ui);
                        }
                    });
                });
            });
        // The settings scroll when they are longer than the window.
        let right = egui::Panel::right("step")
            .default_size(STEP_WIDTH)
            .size_range(STEP_WIDTH..=3.0 * STEP_WIDTH)
            .show(ui, |ui| {
                within_width(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false; 2])
                        .show(ui, |ui| self.mode_panel(ui));
                });
            });
        self.scrolls = vec![left.response.rect, right.response.rect];
        asked
    }

    /// Make everything large enough for fingers, and give what a mouse
    /// needs keys for its buttons.
    pub fn use_touch_screen(&mut self, ctx: &egui::Context) {
        if self.touch_screen {
            return;
        }
        self.touch_screen = true;
        ctx.all_styles_mut(|style| {
            let spacing = &mut style.spacing;
            spacing.interact_size.y = 34.0;
            spacing.button_padding = egui::vec2(10.0, 8.0);
            spacing.item_spacing.y = 8.0;
            spacing.icon_width = 20.0;
            spacing.icon_width_inner = 12.0;
        });
    }

    /// The switch of the connection for AI clients, which also tells
    /// whether it is on: at the right end of the bar, where it is always
    /// in sight.
    fn ai_button(&mut self, ui: &mut egui::Ui) {
        // An AI client connects to a program of this computer, not to a
        // page.
        if cfg!(target_arch = "wasm32") {
            return;
        }
        let on = self.ai_on();
        let working = self.ai.as_ref().is_some_and(|ai| ai.working());
        let text = match (on, working) {
            (false, _) => "AI: off",
            (true, false) => "AI: on",
            (true, true) => "AI: working…",
        };
        // Room for the dot is left before the text.
        let response = ui
            .add(egui::Button::new(format!("      {text}")).selected(on))
            .on_hover_text(
                "The AI connection. Switched on, it lets an AI client work on this window \
                 through pmesh-mcp, the MCP server of PenguinMesh: it can look at the \
                 window, read the numbers of the project and change the project. What it \
                 changes can be undone and is written to the log; it cannot open, save or \
                 export files. Only programs of this computer that you run can connect. \
                 Click to switch it on or off.",
            );
        let at = egui::pos2(response.rect.left() + 12.0, response.rect.center().y);
        let painter = ui.painter();
        if on {
            let color = if working {
                egui::Color32::from_rgb(217, 151, 58)
            } else {
                egui::Color32::from_rgb(89, 179, 106)
            };
            painter.circle_filled(at, 4.0, color);
        } else {
            let stroke = egui::Stroke::new(1.1, ui.visuals().weak_text_color());
            painter.circle_stroke(at, 3.6, stroke);
        }
        if response.clicked() {
            self.switch_ai(ui.ctx(), !on);
        }
    }

    /// The steps that Undo goes through, or with `redo` those that Redo
    /// does again, nearest first, in a menu that a right-click on its
    /// button opens: a click on a step undoes it and every step after it,
    /// or does again every step up to it.
    fn steps_menu(&mut self, button: &egui::Response, redo: bool) {
        let Some(document) = &self.document else {
            return;
        };
        let (done, again) = document.history();
        let steps: Vec<String> = if redo {
            again.into_iter().map(str::to_string).collect()
        } else {
            done.into_iter().rev().map(str::to_string).collect()
        };
        if steps.is_empty() {
            return;
        }
        let mut asked = None;
        button.context_menu(|ui| {
            ui.set_min_width(260.0);
            egui::ScrollArea::vertical()
                .max_height(420.0)
                .show(ui, |ui| {
                    for (k, name) in steps.iter().enumerate() {
                        if ui.button(name).clicked() {
                            asked = Some(k + 1);
                        }
                    }
                });
            if asked.is_some() {
                ui.close();
            }
        });
        if let Some(steps) = asked {
            self.undo_steps(steps, redo);
        }
    }

    /// The list of what there is: the parts, and the meshes made from them.
    /// The eye of a row shows it in the 3D view.
    fn outliner(&mut self, ui: &mut egui::Ui) {
        let layers_chosen = self.layers_chosen();
        let add_by_touch = self.fingers.pointing() && self.touch_add;
        let Some(document) = &mut self.document else {
            return;
        };
        let mut layers_part: Option<String> = None;
        let mut volume_row = false;
        let mut go_to = None;
        let mut remove = None;
        // What a right-click on a row asked to export.
        let mut export: Option<ExportTarget> = None;
        ui.weak("GEOMETRY");
        let parts = document.project().parts.clone();
        let mut pick_ridge: Option<(usize, bool)> = None;
        let mut lock_ridge: Option<(usize, bool)> = None;
        let mut link_ask: Option<(Vec<usize>, LinkAsk)> = None;
        let mut patch_method: Option<(usize, PatchMethod)> = None;
        // A name typed in a row: of a part, or of the boundary on patches.
        let mut renamed: Option<(RenameRow, String)> = None;
        // The patches in the order they are listed, for Shift-click, and
        // the ones selected now.
        let mut order: Vec<usize> = Vec::new();
        for i in 0..parts.len() {
            for patch in &document.info.patches {
                if document.part_of_patch(patch.id) == Some(i) {
                    order.push(patch.id);
                }
            }
        }
        let chosen = patches_of(&document.graph, &self.patch_triangles);
        let mut clicked_patch: Option<usize> = None;
        // F2 names what is selected: the boundary on the selected patches,
        // or else the selected part. Not while something is typed.
        let f2 = self.renaming.is_none()
            && !ui.ctx().egui_wants_keyboard_input()
            && ui.input(|input| input.key_pressed(egui::Key::F2));
        // All patches of a part, selected by its row under the surface mesh.
        let mut clicked_part: Option<Vec<usize>> = None;
        for (i, part) in parts.iter().enumerate() {
            let id = ui.make_persistent_id(("part", i));
            egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, true)
                .show_header(ui, |ui| {
                    let mut visible = part.visible;
                    if eye(ui, &mut visible)
                        .on_hover_text("Show the part. Hidden parts are meshed all the same.")
                        .changed()
                    {
                        document.set_part_visible(i, visible);
                    }
                    let (kind, what) = match part.source {
                        Source::Imported { .. } => (
                            Icon::File,
                            "Imported from a file: the project keeps its surface.",
                        ),
                        Source::Box { .. } => (Icon::Box, "A box made here."),
                        Source::Sphere { .. } => (Icon::Sphere, "A sphere made here."),
                        Source::UvSphere { .. } => (Icon::Sphere, "A UV sphere made here."),
                    };
                    icon(ui, kind).on_hover_text(what);
                    match rename_field(ui, &mut self.renaming, RenameRow::Part(i)) {
                        Typed::Not => {}
                        Typed::Still => return,
                        Typed::Entered(typed) => {
                            if typed != part.name {
                                renamed = Some((RenameRow::Part(i), typed));
                            }
                            return;
                        }
                    }
                    let row = ui
                        .selectable_label(self.part == Some(i), &part.name)
                        .on_hover_text(
                            "Select the part; its settings are in the Geometry step. \
                         Double-click or F2 to rename it, right-click for more.",
                        );
                    if row.double_clicked() || (self.part == Some(i) && f2 && chosen.is_empty()) {
                        self.renaming = Some(Renaming::new(RenameRow::Part(i), &part.name));
                    }
                    if row.clicked() {
                        self.part = (self.part != Some(i)).then_some(i);
                        self.part_name = None;
                    }
                    row.context_menu(|ui| {
                        if ui.button("Rename").clicked() {
                            ui.close();
                            self.renaming = Some(Renaming::new(RenameRow::Part(i), &part.name));
                        }
                        if ui
                            .button("Export…")
                            .on_hover_text("Write the surface of the part to a file.")
                            .clicked()
                        {
                            ui.close();
                            export = Some(ExportTarget::Part(i, part.name.clone()));
                        }
                        if ui
                            .button("Remove")
                            .on_hover_text("Remove the part with its ridges. Undo brings it back.")
                            .clicked()
                        {
                            ui.close();
                            remove = Some(i);
                        }
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let ridges = document.ridges_of_part.get(i).copied().unwrap_or(0);
                        ui.weak(count(ridges, "ridge"));
                    });
                })
                .body(|ui| {
                    // What the part is made of: its ridges, and the patches
                    // between them.
                    let ridges: Vec<usize> = (0..document.info.ridges.len())
                        .filter(|&at| document.part_of_ridge(at) == Some(i))
                        .collect();
                    let patches: Vec<(usize, usize)> = document
                        .info
                        .patches
                        .iter()
                        .filter(|patch| document.part_of_patch(patch.id) == Some(i))
                        .map(|patch| (patch.id, patch.triangles))
                        .collect();
                    egui::CollapsingHeader::new(format!("Ridges ({})", ridges.len()))
                        .id_salt(("ridges of part", i))
                        .default_open(false)
                        .show(ui, |ui| {
                            for at in ridges {
                                let ridge = &document.info.ridges[at];
                                let name = match &ridge.name {
                                    Some(name) => name.clone(),
                                    None => format!("ridge {}", ridge.id),
                                };
                                let segments = document.grid_info.ridges[at].segments;
                                ui.horizontal(|ui| {
                                    let row = ui
                                        .selectable_label(self.selected.contains(&at), name)
                                        .on_hover_text(
                                            "Select the ridge and go to the Ridges step. \
                                             Shift or Ctrl adds it to the selection, or takes it out. \
                                             Right-click to link it.",
                                        );
                                    if row.clicked() {
                                        let add = add_by_touch
                                            || ui.input(|i| i.modifiers.shift || i.modifiers.command);
                                        pick_ridge = Some((at, add));
                                    }
                                    // A right-click on a ridge that is not
                                    // selected selects it alone.
                                    if row.secondary_clicked() && !self.selected.contains(&at) {
                                        pick_ridge = Some((at, false));
                                    }
                                    row.context_menu(|ui| {
                                        let chosen = first_then(at, &self.selected);
                                        if let Some(asked) = ridge_menu(ui, document, &chosen) {
                                            link_ask = Some((chosen, asked));
                                        }
                                    });
                                    if row.hovered() && self.mode == Mode::Ridges {
                                        self.hovered = Some(at);
                                    }
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.weak(count(segments, "segment"));
                                            let mut locked = document.ridge_rule(at).locked;
                                            if padlock(ui, &mut locked)
                                                .on_hover_text(if locked {
                                                    "Locked: the ridge keeps its segments and growth. Click to unlock."
                                                } else {
                                                    "Not locked. Click to lock: the ridge then keeps its segments and growth."
                                                })
                                                .changed()
                                            {
                                                lock_ridge = Some((at, locked));
                                            }
                                        // Layers along the ridge, and into which patches.
                                        let layers = document.ridge_layers(at);
                                        if !layers.is_empty() {
                                            let patches: Vec<u32> = RidgeSide::BOTH
                                                .into_iter()
                                                .filter(|&side| layers.side(side).is_some())
                                                .filter_map(|side| document.ridge_sides[at][side.index()])
                                                .collect();
                                            ridge_layers_mark(ui, LAYER_COLOR).on_hover_text(format!(
                                                "Layers along this ridge, on the surface in {} (set \
                                                 in the Ridges step).",
                                                numbered("patch", &patches, 2)
                                            ));
                                        }
                                        if let Some(link) = document.ridge_link(at) {
                                            let others: Vec<u32> = (document.linked_ridges(at).into_iter())
                                                .filter(|&r| r != at)
                                                .map(|r| document.info.ridges[r].id)
                                                .collect();
                                            let same = match link.same {
                                                LinkSame::Segments => "number of segments",
                                                LinkSame::Size => "segment length",
                                            };
                                            link_mark(ui).on_hover_text(format!(
                                                "Linked: the same {same} as {} (set in the Ridges step).",
                                                numbered("ridge", &others, 6)
                                            ));
                                        }
                                    });
                                });
                            }
                        });
                    // A patch set to a quad grid that cannot be one any more is
                    // marked; the mark shows on the heading too, and the list
                    // starts open, so that it is not overlooked.
                    let marked = patches.iter().any(|&(patch, _)| {
                        document.patch_method(patch) == PatchMethod::StructuredQuads
                            && document.grid_obstacle(patch).is_some()
                    });
                    let heading = if marked {
                        format!("Patches ({}, warning)", patches.len())
                    } else {
                        format!("Patches ({})", patches.len())
                    };
                    egui::CollapsingHeader::new(heading)
                        .id_salt(("patches of part", i))
                        .default_open(marked)
                        .show(ui, |ui| {
                            for (patch, triangles) in patches {
                                let row = ui.horizontal(|ui| {
                                    let selected = chosen.contains(&patch);
                                    swatch(ui, crate::scene::patch_swatch(patch as u32), egui::Sense::hover());
                                    let named = document.patch_boundary(patch).unwrap_or("");
                                    let at = RenameRow::Patch(patch);
                                    let typed = rename_field(ui, &mut self.renaming, at);
                                    if let Typed::Entered(typed) = &typed
                                        && typed != named
                                    {
                                        renamed = Some((at, typed.clone()));
                                    }
                                    if matches!(typed, Typed::Not) {
                                        let label = match named {
                                            "" => format!("patch {patch}"),
                                            name => format!("patch {patch}: {name}"),
                                        };
                                        let row = ui.selectable_label(selected, label).on_hover_text(format!(
                                            "Select the patch; pointing at it shows it alone in the \
                                             view. Shift-click selects the patches from the one \
                                             clicked before, Ctrl-click adds a patch or takes it \
                                             away. Double-click or F2 to name the boundary on it, and on \
                                             the other selected patches with it: the name its faces \
                                             are written under in .su2 and .obj files, in place of \
                                             the name of the part. The settings of the selected \
                                             patches are in the Surface and Volume steps. The square \
                                             is its color with Color by patch. {} of the part's \
                                             surface.",
                                            count(triangles, "triangle")
                                        ));
                                        let first = chosen.first() == Some(&patch);
                                        if row.double_clicked() || (first && f2) {
                                            self.renaming = Some(Renaming::new(at, named));
                                        }
                                        row.context_menu(|ui| {
                                            if ui
                                                .button("Name the boundary")
                                                .on_hover_text(
                                                    "The name the faces on the patch are written \
                                                     under in .su2 and .obj files, in place of the \
                                                     name of the part.",
                                                )
                                                .clicked()
                                            {
                                                ui.close();
                                                self.renaming = Some(Renaming::new(at, named));
                                            }
                                        });
                                        if row.clicked() {
                                            clicked_patch = Some(patch);
                                        }
                                    }
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        let before = document.patch_method(patch);
                                        // Why the patch cannot be a grid as the ridges are, if so.
                                        let obstacle = document.grid_obstacle(patch);
                                        let mut method = before;
                                        egui::ComboBox::from_id_salt(("patch method", patch))
                                            .selected_text(method_label(method))
                                            .show_ui(ui, |ui| {
                                                for choice in PatchMethod::ALL {
                                                    // A grid cannot be chosen where it cannot be made.
                                                    let refused = obstacle.filter(|_| {
                                                        choice == PatchMethod::StructuredQuads && choice != before
                                                    });
                                                    let response = ui
                                                        .add_enabled_ui(refused.is_none(), |ui| {
                                                            ui.selectable_label(method == choice, method_label(choice))
                                                        })
                                                        .inner;
                                                    match refused {
                                                        Some(reason) => {
                                                            response.on_disabled_hover_text(format!(
                                                                "This patch cannot be a quad grid: {reason}"
                                                            ));
                                                        }
                                                        None if response.clicked() => method = choice,
                                                        None => {}
                                                    }
                                                }
                                            })
                                            .response
                                            .on_hover_text(
                                                "How the faces of the patch are made: triangles; a quad grid, \
                                                 a structured grid of quadrilaterals in rows and columns; or \
                                                 mostly quadrilaterals made by merging triangles two by two \
                                                 where they make good ones (quad dominant). A quad grid needs a \
                                                 patch whose border is exactly four ridges, the opposite ones \
                                                 with the same number of segments; it cannot be chosen for \
                                                 other patches.",
                                            );
                                        // Set to a grid before, and the ridges have changed since.
                                        if before == PatchMethod::StructuredQuads
                                            && let Some(reason) = obstacle
                                        {
                                            crate::icons::warning(ui).on_hover_text(format!(
                                                "This patch is set to a quad grid and cannot be one any more: \
                                                 {reason}. Generating the surface mesh will fail until the ridges \
                                                 are changed or the patch is set to triangles."
                                            ));
                                        }
                                        // What is set for the patch in the Surface and
                                        // Volume steps, seen without selecting it.
                                        if document.patch_layers(patch).is_some() {
                                            volume_layers_mark(ui, LAYER_COLOR).on_hover_text(
                                                "Volume layers on this patch (set in the \
                                                 Volume step).",
                                            );
                                        }
                                        if document.patch_curved(patch) {
                                            crate::icons::curved(ui).on_hover_text(
                                                "Fit to a smooth surface (set in the Surface step).",
                                            );
                                        }
                                        if method != before {
                                            patch_method = Some((patch, method));
                                        }
                                    });
                                });
                                if row.response.contains_pointer() {
                                    self.hover_patch = Some(patch);
                                }
                            }
                        });
                });
        }
        ui.add_space(8.0);
        ui.weak("MESHES");
        // The surface mesh.
        let state = surface_state(document);
        let note = match (&document.generated, state) {
            (_, MeshState::Generating) => "being generated…".to_string(),
            (Some(_), MeshState::OutOfDate) => "out of date".to_string(),
            (Some(generated), MeshState::Fails) => format!(
                "{}; required properties do not hold",
                count(generated.check.faces().total(), "face")
            ),
            (Some(generated), _) => count(generated.check.faces().total(), "face"),
            (None, _) => "none yet".to_string(),
        };
        ui.horizontal(|ui| {
            ui.add_enabled_ui(document.generated.is_some(), |ui| {
                let eye = eye(ui, &mut self.show_surface).on_hover_text(
                    "Show the surface mesh instead of the parts, or with the volume mesh \
                     when that is shown.",
                );
                if eye.changed() {
                    self.surface_hidden = !self.show_surface;
                }
            });
            icon(ui, Icon::SurfaceMesh);
            let row = ui
                .selectable_label(self.mode == Mode::Surface, "Surface mesh")
                .on_hover_text("Go to the Surface step. Right-click to export the mesh.");
            if row.clicked() {
                go_to = Some(Mode::Surface);
            }
            row.context_menu(|ui| {
                if ui
                    .add_enabled(document.generated.is_some(), egui::Button::new("Export…"))
                    .on_hover_text("Write the surface mesh to a file.")
                    .on_disabled_hover_text("There is no surface mesh yet.")
                    .clicked()
                {
                    ui.close();
                    export = Some(ExportTarget::Surface);
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                state_dot(ui, state).on_hover_text(state.hint());
            });
        });
        outliner_note(ui, &note);
        // The parts of the surface mesh and their patches, each of which
        // can be shown or hidden in it.
        // The part, the patches whose eye was set, and to what. An eye is
        // open only for what is drawn: under a part that is hidden, the
        // eyes are closed, and opening one shows the part too.
        let mut patches_shown: Option<(usize, Vec<usize>, bool)> = None;
        if document.generated.is_some() {
            ui.indent("surface mesh", |ui| {
                for (i, part) in parts.iter().enumerate() {
                    let patches: Vec<usize> = order
                        .iter()
                        .copied()
                        .filter(|&patch| document.part_of_patch(patch) == Some(i))
                        .collect();
                    let id = ui.make_persistent_id(("surface mesh part", i));
                    egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        id,
                        false,
                    )
                    .show_header(ui, |ui| {
                        // Open while any of its patches is shown.
                        let mut shown = part.visible
                            && patches.iter().any(|&p| document.surface_patch_shown(p));
                        if eye(ui, &mut shown)
                            .on_hover_text(
                                "Show the faces of all patches of the part in the surface \
                                 mesh. Opening it shows the part too, if it is hidden.",
                            )
                            .changed()
                        {
                            patches_shown = Some((i, patches.clone(), shown));
                        }
                        let all = !patches.is_empty()
                            && patches.iter().all(|patch| chosen.contains(patch));
                        if ui
                            .selectable_label(all, &part.name)
                            .on_hover_text(
                                "Select all patches of the part; their settings are in the \
                                 Surface step.",
                            )
                            .clicked()
                        {
                            clicked_part = Some(patches.clone());
                        }
                    })
                    .body(|ui| {
                        for &patch in &patches {
                            let row = ui.horizontal(|ui| {
                                let mut shown = part.visible && document.surface_patch_shown(patch);
                                if eye(ui, &mut shown)
                                    .on_hover_text(
                                        "Show the faces of the patch in the surface mesh. \
                                         Opening it shows the part too, if it is hidden: \
                                         with this patch alone.",
                                    )
                                    .changed()
                                {
                                    patches_shown = Some((i, vec![patch], shown));
                                }
                                swatch(
                                    ui,
                                    crate::scene::patch_swatch(patch as u32),
                                    egui::Sense::hover(),
                                );
                                if ui
                                    .selectable_label(
                                        chosen.contains(&patch),
                                        format!("patch {patch}"),
                                    )
                                    .on_hover_text(
                                        "Select the patch, as its row under the part does. \
                                         Shift-click selects the patches from the one clicked \
                                         before, Ctrl-click adds a patch or takes it away.",
                                    )
                                    .clicked()
                                {
                                    clicked_patch = Some(patch);
                                }
                            });
                            if row.response.contains_pointer() {
                                self.hover_patch = Some(patch);
                            }
                        }
                    });
                }
            });
        }
        // The volume layers, which are made from the surface
        // mesh whenever they are set anew.
        let (state, note) = layers_state(document);
        ui.horizontal(|ui| {
            ui.add_enabled_ui(document.layers.is_some(), |ui| {
                eye(ui, &mut self.show_layers).on_hover_text(
                    "Show the volume layers in the Volume step, on the surface \
                     mesh or without it. The volume mesh has them in it when it is shown.",
                );
            });
            icon(ui, Icon::VolumeLayers);
            if ui
                .selectable_label(false, "Volume layers")
                .on_hover_text(
                    "Prisms and hexahedra stacked on patches. Click to go to the Volume step, \
                     where they are set.",
                )
                .clicked()
            {
                go_to = Some(Mode::Volume);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                state_dot(ui, state).on_hover_text(layers_hint(state));
            });
        });
        outliner_note(ui, &note);
        // The layers of every part that has some: whether they are shown,
        // whether they are cut open, and which of them the plane in the
        // view and the Clip settings are of.
        let rows: Vec<(String, usize, usize)> = document
            .layer_parts()
            .iter()
            .map(|part| (part.name.clone(), part.prisms, part.hexahedra))
            .collect();
        for (name, prisms, hexahedra) in rows {
            let before = document.layer_view(&name);
            let mut view = before;
            ui.horizontal(|ui| {
                ui.add_space(18.0);
                ui.add_enabled_ui(self.show_layers, |ui| {
                    eye(ui, &mut view.shown).on_hover_text("Show the volume layers on this part.");
                    ui.add_enabled_ui(view.shown, |ui| {
                        clip_switch(ui, &mut view.clipped).on_hover_text(
                            "Cut these layers open at their plane, or show them whole.",
                        );
                    });
                });
                let chosen = layers_chosen.as_ref() == Some(&name);
                if ui
                    .selectable_label(chosen, &name)
                    .on_hover_text(format!(
                        "{}, {}. Click to select these layers, as a click on them in the 3D \
                         view does: the plane they are cut open at is shown in the view and \
                         set under Clip in the Volume step, and Fit view turns to them.",
                        count(prisms, "prism"),
                        count(hexahedra, "hexahedron")
                    ))
                    .clicked()
                {
                    layers_part = Some(name.clone());
                    go_to = Some(Mode::Volume);
                }
            });
            if view != before {
                document.set_layer_view(&name, view);
                layers_part = Some(name);
            }
        }
        // The volume mesh.
        let state = volume_state(document);
        let note = match (&document.volume, state) {
            (_, MeshState::Generating) => "being generated…".to_string(),
            (Some(_), MeshState::OutOfDate) => "out of date".to_string(),
            (Some(volume), MeshState::Fails) => format!(
                "{}; required properties do not hold",
                count(volume.check.cells, "cell")
            ),
            (Some(volume), _) => count(volume.check.cells, "cell"),
            (None, _) => "none yet".to_string(),
        };
        ui.horizontal(|ui| {
            ui.add_enabled_ui(document.volume.is_some(), |ui| {
                eye(ui, &mut self.show_volume).on_hover_text(
                    "Show the volume mesh, cut open, instead of the parts; the surface mesh \
                     is shown with it if its eye is open.",
                );
            });
            icon(ui, Icon::VolumeMesh);
            // In the Volume step the row is the one worked on, unless
            // the layers of a part are.
            let chosen = self.mode == Mode::Volume && layers_chosen.is_none();
            let row = ui.selectable_label(chosen, "Volume mesh").on_hover_text(
                "Go to the Volume step, and show the volume mesh if it is there: the \
                 plane in the view and the Clip settings are then those of the \
                 volume mesh. Right-click to export the mesh.",
            );
            if row.clicked() {
                go_to = Some(Mode::Volume);
                volume_row = true;
            }
            row.context_menu(|ui| {
                if ui
                    .add_enabled(document.volume.is_some(), egui::Button::new("Export…"))
                    .on_hover_text(
                        "Write the volume mesh to a file: for ParaView (.vtk), for SU2 \
                         (.su2), or its boundary alone (.obj).",
                    )
                    .on_disabled_hover_text("There is no volume mesh yet.")
                    .clicked()
                {
                    ui.close();
                    export = Some(ExportTarget::Volume);
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                state_dot(ui, state).on_hover_text(state.hint());
            });
        });
        outliner_note(ui, &note);
        if let Some(patch) = clicked_patch {
            // The step stays: the patch is selected for the steps that
            // set patches, and shown in the view while it is pointed at.
            let (shift, ctrl) = ui.input(|i| (i.modifiers.shift, i.modifiers.command));
            let anchor = self
                .patch_anchor
                .and_then(|t| document.graph.triangle_patch.get(t as usize))
                .map(|&p| p as usize);
            let (picked, anchor) =
                click_select(&order, &chosen, anchor, patch, shift, ctrl || add_by_touch);
            self.patch_triangles = picked
                .iter()
                .filter_map(|&p| triangle_of(&document.graph, p))
                .collect();
            self.patch_anchor = anchor.and_then(|p| triangle_of(&document.graph, p));
            self.fan_selection.clear();
        }
        if let Some(patches) = clicked_part {
            self.patch_triangles = patches
                .iter()
                .filter_map(|&p| triangle_of(&document.graph, p))
                .collect();
            self.patch_anchor = self.patch_triangles.first().copied();
            self.fan_selection.clear();
        }
        if let Some((part, patches, shown)) = patches_shown {
            document.show_surface_patches_of(part, &patches, shown);
        }
        if let Some(part) = layers_part {
            self.layers_part = Some(part);
            self.layers_with = Some(self.patch_triangles.clone());
            // What is being worked on is shown.
            self.show_layers = true;
            self.show_volume = false;
        }
        if volume_row && document.volume.is_some() {
            self.show_volume = true;
        }
        if let Some(mode) = go_to {
            self.set_mode(mode);
        }
        if let Some(part) = remove {
            self.remove_part(part);
        }
        if export.is_some() {
            self.exporting = export;
        }
        if let Some((ridge, locked)) = lock_ridge
            && let Some(document) = &mut self.document
        {
            document.set_ridges_locked(&[ridge], locked);
        }
        if let Some((row, typed)) = renamed
            && let Some(document) = &mut self.document
        {
            match row {
                RenameRow::Part(i) => {
                    self.message = match document.rename_part(i, &typed) {
                        Ok(()) => format!("Renamed the part to {typed}"),
                        Err(e) => self.messages.fail("Could not rename the part", e),
                    };
                    self.part_name = None;
                }
                RenameRow::Patch(patch) => {
                    // The selected patches with it, if it is one of them.
                    let patches: Vec<usize> = if chosen.contains(&patch) {
                        chosen.iter().copied().collect()
                    } else {
                        vec![patch]
                    };
                    let name = (!typed.is_empty()).then_some(typed);
                    self.message = match document.set_patch_boundary(&patches, name.as_deref()) {
                        Ok(()) => match &name {
                            Some(name) => format!("Named the boundary '{name}'"),
                            None => "The boundary is named as the part".to_string(),
                        },
                        Err(e) => self.messages.fail("Could not name the boundary", e),
                    };
                    self.boundary_name = None;
                }
            }
        }
        if let Some((patch, method)) = patch_method
            && let Some(document) = &mut self.document
            && let Err(e) = document.set_patch_method(patch, method)
        {
            self.message = self.messages.fail("Could not set the patch", e);
        }
        if let Some((chosen, asked)) = link_ask {
            self.ask_links(&chosen, asked);
        }
        if let Some((ridge, add)) = pick_ridge {
            self.set_mode(Mode::Ridges);
            self.tool = Tool::Select;
            self.stroke.clear();
            self.preview.clear();
            if !add {
                self.selected.clear();
                self.selected.insert(ridge);
            } else if !self.selected.remove(&ridge) {
                self.selected.insert(ridge);
            }
        }
    }

    /// The selected part: its name, its sizes and, for a box or a sphere,
    /// its dimensions. Returns whether the parts changed.
    fn part_settings(&mut self, ui: &mut egui::Ui) -> bool {
        let Some(document) = &mut self.document else {
            return false;
        };
        let mut changed = false;
        let mut remove = None;
        let mut duplicate = None;
        let mut restore = None;
        let mut import = false;
        ui.menu_button("Add", |ui| {
            if ui
                .button("Files…")
                .on_hover_text(
                    "Add files as parts; the dialog lists the formats that can be read. \
                     You can also drop them on the window.",
                )
                .clicked()
            {
                ui.close();
                import = true;
            }
            let shapes = [
                (
                    "Box",
                    "A box of side 1 about the origin; its corners are set below.",
                ),
                (
                    "Sphere",
                    "A sphere of diameter 1 about the origin, of triangles of about one size.",
                ),
                (
                    "UV sphere",
                    "A sphere of diameter 1 about the origin, with meridians around the z axis and \
                     bands from pole to pole.",
                ),
            ];
            for (name, hint) in shapes {
                if ui.button(name).on_hover_text(hint).clicked() {
                    ui.close();
                    let shape = match name {
                        "Box" => document.default_box(),
                        "Sphere" => document.default_sphere(),
                        _ => document.default_uv_sphere(),
                    };
                    self.message = match add_shape(document, shape, &mut self.part) {
                        Ok(name) => {
                            self.part_name = None;
                            format!("Added {name}")
                        }
                        Err(e) => self.messages.fail("Could not add the shape", e),
                    };
                    changed = true;
                }
            }
        })
        .response
        .on_hover_text("Add a part: surfaces from files, or a box or a sphere made here.");
        if import {
            self.import_dialog();
            return true;
        }
        if changed {
            self.clear_interaction();
            return true;
        }
        ui.separator();
        let Some(document) = &mut self.document else {
            return false;
        };
        let parts = document.project().parts.clone();
        ui.strong("Selected");
        if self.part.is_none_or(|i| i >= parts.len()) {
            // Nothing is selected: the settings are shown all the same, to
            // keep their place.
            ui.weak("No part selected");
            ui.add_enabled_ui(false, |ui| {
                ui.group(|ui| {
                    part_rows().show(ui, |ui| {
                        ui.label("Name");
                        let mut none = String::new();
                        ui.add(egui::TextEdit::singleline(&mut none).desired_width(140.0));
                        ui.end_row();
                        let mut off = false;
                        ui.checkbox(&mut off, "Mesh size");
                        let mut size = document.segment_size();
                        ui.add(number_field(&mut size));
                        ui.end_row();
                        ui.label("Opacity");
                        let mut opacity = 1.0;
                        ui.add(
                            egui::Slider::new(&mut opacity, MIN_OPACITY..=1.0)
                                .custom_formatter(|x, _| number(x)),
                        );
                        ui.end_row();
                    });
                    ui.separator();
                    let mut none = Transform::IDENTITY;
                    transform_rows(ui, &mut none, true, 1.0);
                    ui.separator();
                    ui.horizontal(|ui| {
                        let _ = ui.button("Duplicate");
                        let _ = ui.button("Remove");
                    });
                });
            });
        }
        // The selected part: its name and, for a box or a sphere, its size.
        if let Some(i) = self.part.filter(|&i| i < parts.len() && !changed) {
            let part = &parts[i];
            ui.group(|ui| {
                part_rows().show(ui, |ui| {
                    ui.label("Name");
                    let (_, typed) = self.part_name.get_or_insert_with(|| (i, part.name.clone()));
                    let field = ui.add(egui::TextEdit::singleline(typed).desired_width(140.0));
                    if field.lost_focus() && *typed != part.name {
                        let typed = typed.clone();
                        self.message = match document.rename_part(i, &typed) {
                            Ok(()) => format!("Renamed {} to {}", part.name, typed.trim()),
                            Err(e) => self.messages.fail("Could not rename the part", e),
                        };
                        self.part_name = None;
                        changed = true;
                    }
                    ui.end_row();
                    let mut own = part.mesh_size.is_some();
                    let toggled = ui
                        .checkbox(&mut own, "Mesh size")
                        .on_hover_text(
                            "Give the part a target edge length of its own: the spacing of \
                             the grid points on its ridges and the largest edge in its patches. \
                             Otherwise it follows the sizes of the whole project.",
                        )
                        .changed();
                    let mut size = part.mesh_size.unwrap_or_else(|| document.segment_size());
                    let speed = size * 0.01;
                    let dragged = ui
                        .add_enabled(
                            own,
                            number_field(&mut size)
                                .speed(speed)
                                .range(f64::from(document.scene.radius) * 1e-4..=f64::INFINITY),
                        )
                        .changed();
                    if toggled || dragged {
                        document.set_part_mesh_size(i, own.then_some(size));
                        changed = true;
                    }
                    ui.end_row();
                    ui.label("Opacity");
                    let mut opacity = part.opacity;
                    if ui
                        .add(
                            egui::Slider::new(&mut opacity, MIN_OPACITY..=1.0)
                                .custom_formatter(|x, _| number(x)),
                        )
                        .on_hover_text(
                            "Let the parts behind show through. See-through parts \
                             do not keep you from picking what lies behind them.",
                        )
                        .changed()
                    {
                        document.set_part_opacity(i, opacity);
                    }
                    ui.end_row();
                    if let Source::Imported { from, .. } = &part.source {
                        ui.label("From");
                        // The file name first: the folder is shortened in
                        // its middle where it is long.
                        ui.add(egui::Label::new(short_path(from, 42)).truncate())
                            .on_hover_text(format!(
                                "{}\nThe project keeps the surface; the file is read again only \
                                 by Restore.",
                                from.display()
                            ));
                        ui.end_row();
                    }
                });
                // The dimensions of a box or sphere: the part follows a value
                // while it is dragged, as one step to undo.
                if !matches!(part.source, Source::Imported { .. }) {
                    ui.separator();
                    let mut shape = part.source.clone();
                    let speed = f64::from(document.scene.radius) * 0.005;
                    let mut settled = false;
                    let coordinates = |ui: &mut egui::Ui, label: &str, v: &mut [f64; 3]| {
                        let mut settled = false;
                        ui.label(label);
                        ui.horizontal(|ui| {
                            for (x, axis) in v.iter_mut().zip(["x", "y", "z"]) {
                                ui.weak(axis);
                                let field = ui.add(number_field(x).speed(speed));
                                settled |= field.drag_stopped() || field.lost_focus();
                            }
                        });
                        ui.end_row();
                        settled
                    };
                    let dimensions = egui::Grid::new("dimensions of the part")
                        .num_columns(2)
                        .min_col_width(PLACE_LABELS);
                    dimensions.show(ui, |ui| match &mut shape {
                        Source::Box { min, max } => {
                            settled |= coordinates(ui, "Min", min);
                            settled |= coordinates(ui, "Max", max);
                        }
                        Source::Sphere {
                            center,
                            radius,
                            subdivisions,
                        } => {
                            settled |= coordinates(ui, "Center", center);
                            ui.label("Radius");
                            {
                                let field = ui.add(
                                    number_field(radius)
                                        .speed(speed)
                                        .range(1.0e-9..=f64::INFINITY),
                                );
                                settled |= field.drag_stopped() || field.lost_focus();
                            }
                            ui.end_row();
                            ui.label("Triangles");
                            {
                                let count = |n: u32| 20 * 4usize.pow(n);
                                egui::ComboBox::from_id_salt(("sphere subdivisions", i))
                                    .selected_text(count(*subdivisions).to_string())
                                    .show_ui(ui, |ui| {
                                        for n in 0..=MAX_SPHERE_SUBDIVISIONS {
                                            ui.selectable_value(
                                                subdivisions,
                                                n,
                                                format!("{} (split {n} times)", count(n)),
                                            );
                                        }
                                    })
                                    .response
                                    .on_hover_text(
                                        "How many triangles the sphere is made of: the 20 \
                                         triangles of an icosahedron, each split into four \
                                         again and again, with the new points pushed out onto \
                                         the sphere.",
                                    );
                            }
                            ui.end_row();
                        }
                        Source::UvSphere {
                            center,
                            radius,
                            segments,
                            rings,
                        } => {
                            settled |= coordinates(ui, "Center", center);
                            ui.label("Radius");
                            let field = ui.add(
                                number_field(radius)
                                    .speed(speed)
                                    .range(1.0e-9..=f64::INFINITY),
                            );
                            settled |= field.drag_stopped() || field.lost_focus();
                            ui.end_row();
                            let most = penguinmesh_core::primitive::MAX_UV_SPHERE_DIVISIONS;
                            for (label, count, least, hint) in [
                                ("Segments", segments, 3, "Meridians around the z axis."),
                                ("Rings", rings, 2, "Bands from pole to pole."),
                            ] {
                                ui.label(label);
                                let field = ui
                                    .add(egui::DragValue::new(count).speed(0.1).range(least..=most))
                                    .on_hover_text(hint);
                                settled |= field.drag_stopped() || field.lost_focus();
                                ui.end_row();
                            }
                        }
                        Source::Imported { .. } => {}
                    });
                    if shape != part.source {
                        self.message = match document.set_shape(i, shape) {
                            Ok(()) => format!("Changed {}", part.name),
                            Err(e) => self.messages.fail("Could not change the shape", e),
                        };
                        changed = true;
                    }
                    if settled {
                        document.end_drag();
                    }
                }
                // Where the part is placed (ADR 0012). The part follows a
                // value while it is dragged.
                ui.separator();
                let mut t = part.transform;
                let speed = f64::from(document.scene.radius) * 0.005;
                transform_rows(ui, &mut t, self.uniform_scale, speed);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.uniform_scale, "Same factor for x, y and z")
                        .on_hover_text("Scale by one factor along x, y and z.");
                    let mut reset = false;
                    ui.add_enabled_ui(!t.is_identity(), |ui| {
                        reset = ui
                            .button("Reset")
                            .on_hover_text("Put the part back where its source has it.")
                            .clicked();
                    });
                    if reset {
                        t = Transform::IDENTITY;
                    }
                    if t != part.transform {
                        self.message = match document.set_part_transform(i, t) {
                            Ok(()) => format!("Placed {}", part.name),
                            Err(e) => self.messages.fail("Could not place the part", e),
                        };
                        changed = true;
                    }
                });
                // What can be done with the part as a whole.
                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .button("Duplicate")
                        .on_hover_text(
                            "Add a copy of the part with its ridges and settings, at the \
                             same place. Move it above.",
                        )
                        .clicked()
                    {
                        duplicate = Some(i);
                    }
                    if ui
                        .button("Remove")
                        .on_hover_text("Remove the part with its ridges.")
                        .clicked()
                    {
                        remove = Some(i);
                    }
                    // Boxes and spheres that were cut, and faces that close
                    // a border, were read from no file.
                    if let Source::Imported { from, .. } = &part.source
                        && ui
                            .add_enabled(
                                penguinmesh_core::files::is_file(from),
                                egui::Button::new("Restore"),
                            )
                            .on_hover_text(format!(
                                "Read the part again from {}, in place of the surface the \
                                 project keeps: what was cut off, removed or turned over is \
                                 back. The part comes without ridges and settings of \
                                 patches, as when it was imported; its name, sizes and \
                                 transform stay. Undo brings back what it was.",
                                from.display()
                            ))
                            .on_disabled_hover_text(format!(
                                "There is no file {} to read the part from again.",
                                from.display()
                            ))
                            .clicked()
                    {
                        restore = Some(i);
                    }
                });
            });
        }

        if let Some(part) = duplicate {
            let Some(document) = &mut self.document else {
                return false;
            };
            self.message = match document.duplicate_part(part) {
                Ok(copy) => {
                    self.part = Some(copy);
                    self.part_name = None;
                    format!("Added {}", document.project().parts[copy].name)
                }
                Err(e) => self.messages.fail("Could not duplicate the part", e),
            };
            self.clear_interaction();
            return true;
        }

        if let Some(part) = restore {
            let Some(document) = &mut self.document else {
                return false;
            };
            return match document.restore_part(part) {
                Ok(done) => {
                    self.message = done;
                    self.faces.clear();
                    self.clear_interaction();
                    true
                }
                Err(e) => {
                    self.message = self.messages.fail("Could not restore the part", e);
                    false
                }
            };
        }

        if let Some(part) = remove {
            self.remove_part(part);
            return true;
        }

        if changed {
            self.clear_interaction();
        }
        changed
    }

    /// Geometry step: what a click in the view picks, and what can be done
    /// to the selected faces.
    fn pick_ui(&mut self, ui: &mut egui::Ui) {
        if !(self.pick_faces && !self.faces.is_empty()) {
            return;
        }
        if self.pick_faces
            && !self.faces.is_empty()
            && ui
                .button("Remove faces")
                .on_hover_text(
                    "Remove the selected faces from their parts. Ridges whose edges are all \
                     left stay, with their settings; the others go. Undo brings them back.",
                )
                .clicked()
        {
            self.remove_faces();
        }
        ui.separator();
    }

    /// The settings of the knife, in the bar over the 3D view while the
    /// knife is the tool: how its line is drawn, and how deep it cuts.
    fn knife_options(&mut self, ui: &mut egui::Ui) {
        ui.label("Line");
        let free = self.knife.axis.is_none();
        if ui
            .selectable_label(free, "Free")
            .on_hover_text(
                "The line follows the pointer. Hold Shift for a straight line from \
                 where the drag began.",
            )
            .clicked()
        {
            self.knife.axis = None;
        }
        for (axis, name) in ["X", "Y", "Z"].into_iter().enumerate() {
            if ui
                .selectable_label(self.knife.axis == Some(axis), name)
                .on_hover_text(format!(
                    "A straight line along the {} axis, as the view shows it, from \
                     where the drag began. Key {name} in the view switches it on \
                     and off.",
                    name.to_lowercase()
                ))
                .clicked()
            {
                self.knife.axis = Some(axis);
            }
        }
        ui.checkbox(&mut self.knife.through, "Cut through")
            .on_hover_text(
                "Cut the line into all of the part under it: into the faces behind \
                 those that are seen as well, so that a line across a body goes all \
                 around it. Without this, only the faces that are seen are cut. Key C \
                 in the view switches it on and off.",
            );
        let extent = (self.document.as_ref()).map_or(1.0, |document| document.scene.radius as f64);
        ui.add_enabled_ui(self.knife.through, |ui| {
            ui.label("Snap");
            ui.add(
                egui::DragValue::new(&mut self.knife.snap)
                    .speed(1e-4 * extent)
                    .range(0.0..=f64::MAX)
                    .custom_formatter(|x, _| match x == 0.0 {
                        true => "0".to_string(),
                        false => format!("{x:e}"),
                    })
                    .custom_parser(|text| text.trim().parse().ok()),
            )
            .on_hover_text(
                "With Cut through: a point of the part that lies this far from the line \
                 or nearer is taken to be on it, and the line goes through the point. \
                 Without it, a line that passes a point closely leaves triangles almost \
                 without area between the two. 0 takes none.",
            );
        });
    }

    /// The tools of the step, as icons in a strip over the 3D view: what
    /// the pointer does there. In the Geometry step it picks parts, picks
    /// connected faces or cuts with the knife; in the Ridges step it has
    /// the Select, Draw or Extend tool.
    fn pick_icons(&mut self, ui: &mut egui::Ui) {
        match self.mode {
            Mode::Geometry => {
                let parts = !self.pick_faces && !self.knife.on;
                if glyph_button(ui, Glyph::Select, "", parts)
                    .on_hover_text(
                        "Select parts: a click in the view selects the part under the \
                         pointer.",
                    )
                    .clicked()
                {
                    self.pick_faces = false;
                    self.knife.on = false;
                }
                if glyph_button(ui, Glyph::Faces, "", self.pick_faces)
                    .on_hover_text(
                        "Select connected faces: a click in the view selects the face under \
                         the pointer and every face connected to it across shared edges. \
                         Shift adds to the selection, or takes faces out of it.",
                    )
                    .clicked()
                {
                    self.pick_faces = true;
                    self.knife.on = false;
                }
                if glyph_button(ui, Glyph::Knife, "", self.knife.on)
                    .on_hover_text(
                        "Knife: drag in the view to draw a line. It is cut into the surface \
                         of the part under it, which gets points along the line, joined by \
                         edges, for ridges to run through. Nothing is taken away. The line \
                         may start and end beside the part: it is cut wherever the part is \
                         seen under it. Where it starts or ends on the part, it does so at \
                         a point or an edge of the surface if the pointer is close to one. \
                         How the line is drawn is set in the bar above.",
                    )
                    .clicked()
                {
                    self.knife.on = true;
                    self.pick_faces = false;
                }
            }
            Mode::Ridges => self.tool_ui(ui),
            Mode::Surface | Mode::Volume => {}
        }
    }

    /// Ridges step: the tool that the pointer has in the 3D view.
    fn tool_ui(&mut self, ui: &mut egui::Ui) {
        ui.scope(|ui| {
            if ui
                .add(|ui: &mut egui::Ui| {
                    glyph_button(ui, Glyph::Select, "", self.tool == Tool::Select)
                })
                .on_hover_text(
                    "Select: click a ridge, or drag a rectangle to select every ridge it \
                     touches, hidden ones too. Shift or Ctrl adds to the selection; Ctrl+A \
                     selects all, Esc nothing. Delete removes the selected ridges.",
                )
                .clicked()
            {
                self.tool = Tool::Select;
                self.stroke.clear();
                self.preview.clear();
                self.marks_version += 1;
            }
            if ui
                .add(|ui: &mut egui::Ui| glyph_button(ui, Glyph::Draw, "", self.tool == Tool::Add))
                .on_hover_text(
                    "Draw: click mesh points or mesh edges one after another to lay a line \
                     along mesh edges; a clicked edge becomes part of the line. Between \
                     clicks the line keeps to the creases of the surface; hold Alt for \
                     the plain shortest path. Double-click, Enter or right-click makes \
                     it a ridge. Backspace takes back the last click, Esc drops the line.",
                )
                .clicked()
            {
                self.tool = Tool::Add;
                self.selected.clear();
            }
            if ui
                .add(|ui: &mut egui::Ui| {
                    glyph_button(ui, Glyph::Extend, "", self.tool == Tool::Extend)
                })
                .on_hover_text(
                    "Extend: point at a mesh edge. The line runs on from it both ways, along \
                     the edge that turns least, until it meets a ridge or itself, or \
                     turns by more than the corner angle at a corner. It keeps to the \
                     creases it meets; hold Alt to go straight on, whatever the \
                     creases. A click makes the line a ridge.",
                )
                .clicked()
            {
                self.tool = Tool::Extend;
                self.selected.clear();
                self.stroke.clear();
                self.hovered_target = None;
                self.preview.clear();
                self.marks_version += 1;
            }
        });
    }

    /// Geometry step: cutting the parts at a plane, and closing borders.
    /// Returns whether the parts changed.
    fn shape_ui(&mut self, ui: &mut egui::Ui) -> bool {
        use crate::words::noun;
        let Some(document) = &mut self.document else {
            return false;
        };
        let mut done: Option<Result<String, String>> = None;
        let cuts = &mut self.cuts;
        let snap = &mut self.cut_snap;
        let planes = planes_of(cuts);
        egui::CollapsingHeader::new("Cut")
            .id_salt("cut parts")
            .show(ui, |ui| {
                let extent = document.scene.radius as f64;
                for (axis, name) in ["X", "Y", "Z"].into_iter().enumerate() {
                    let cut = &mut cuts[axis];
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut cut.on, name).on_hover_text(
                            "Cut the view at a plane across this axis: what lies on one \
                             side of it is not drawn. The parts stay whole until 'Cut and \
                             close'.",
                        );
                        ui.add_enabled_ui(cut.on, |ui| {
                            ui.label("at");
                            ui.add(
                                egui::DragValue::new(&mut cut.at)
                                    .speed(0.005 * extent)
                                    .max_decimals(6),
                            )
                            .on_hover_text(
                                "The coordinate of the plane along the axis. The border a \
                                 cut leaves has exactly this coordinate.",
                            );
                            ui.label("keep");
                            ui.selectable_value(&mut cut.keep_above, true, "Above")
                                .on_hover_text("What lies where the coordinate is larger stays.");
                            ui.selectable_value(&mut cut.keep_above, false, "Below")
                                .on_hover_text("What lies where the coordinate is smaller stays.");
                        });
                    });
                }
                ui.horizontal(|ui| {
                    ui.label("Snap");
                    ui.add(
                        egui::DragValue::new(snap)
                            .speed(1e-4 * extent)
                            .range(0.0..=f64::MAX)
                            .custom_formatter(|x, _| match x == 0.0 {
                                true => "0".to_string(),
                                false => format!("{x:e}"),
                            })
                            .custom_parser(|text| text.trim().parse().ok()),
                    )
                    .on_hover_text(
                        "Points that lie this far from a plane or nearer are moved onto it \
                         before the parts are cut: points that belong on the plane and lie \
                         beside it by the rounding of a file. 0 moves none. A cut tells how \
                         near the nearest point beside the plane lies.",
                    );
                });
                if !planes.is_empty() {
                    ui.weak("The view is cut in this step; the parts are whole.");
                }
                if ui
                    .add_enabled(!planes.is_empty(), egui::Button::new("Cut and close"))
                    .on_hover_text(
                        "Cut every part at the planes that are on and leave what lies on \
                         the side that stays, then close the borders in each plane with \
                         faces, added as a part. A part that is cut is kept as it is \
                         placed, and a box or sphere as a surface: move the parts and set \
                         their sizes before. Undo brings everything back.",
                    )
                    .clicked()
                {
                    let planes: Vec<Cut> = (planes.iter())
                        .map(|plane| Cut {
                            within: *snap,
                            ..*plane
                        })
                        .collect();
                    done = Some(document.cut_and_close(&planes));
                    if matches!(done, Some(Ok(_))) {
                        for cut in cuts.iter_mut() {
                            cut.on = false;
                        }
                    }
                }
            });

        let count = document.borders().len();
        let chosen = &mut self.borders_chosen;
        chosen.retain(|&number| number < count);
        let borders = egui::CollapsingHeader::new(format!("Borders ({count})"))
            .id_salt("borders")
            .show(ui, |ui| {
                if count == 0 {
                    ui.weak("The surface of all parts has no border: it is closed.");
                    return;
                }
                let flat = document.borders().iter().filter(|b| b.plane.is_some());
                let flat = flat.count();
                egui::ScrollArea::vertical()
                    .id_salt("border list")
                    .max_height(140.0)
                    .show(ui, |ui| {
                        const MOST: usize = 200;
                        for (number, border) in document.borders().iter().enumerate().take(MOST) {
                            let plane = match border.plane {
                                Some((axis, at)) => {
                                    format!(
                                        "in the plane {} = {}",
                                        ["x", "y", "z"][axis],
                                        crate::words::number(at)
                                    )
                                }
                                None => "not in a plane".into(),
                            };
                            let row = format!(
                                "Border {number}: {}, {plane}",
                                crate::words::count(border.edges.len(), "edge")
                            );
                            let on = chosen.contains(&number);
                            if ui
                                .selectable_label(on, row)
                                .on_hover_text(
                                    "Click to choose the border, or to leave it out again: it \
                                     is drawn in the view.",
                                )
                                .clicked()
                                && !chosen.remove(&number)
                            {
                                chosen.insert(number);
                            }
                        }
                        if count > MOST {
                            ui.weak(format!("… and {} more", count - MOST));
                        }
                    });
                ui.horizontal(|ui| {
                    let some = !chosen.is_empty();
                    if ui
                        .add_enabled(some, egui::Button::new("Close chosen"))
                        .on_hover_text(
                            "Close the chosen borders with faces, added as a part. Only \
                             borders in a plane across an axis can be closed, as Cut leaves \
                             them; those in one plane are closed together, and a border \
                             inside another stays a hole in the face.",
                        )
                        .clicked()
                    {
                        let numbers: Vec<usize> = chosen.iter().copied().collect();
                        done = Some(document.fill_borders(&numbers));
                    }
                    let label = match flat {
                        1 => "Close the 1 border that lies in a plane".to_string(),
                        n => format!("Close all {n} {} that lie in planes", noun(n, "border")),
                    };
                    if ui
                        .add_enabled(flat > 0, egui::Button::new(label).wrap())
                        .on_hover_text(
                            "Close every border that lies in a plane across an axis with \
                             faces, added as a part. Faces of a part that face the other way \
                             than the outermost border asks are turned over.",
                        )
                        .on_disabled_hover_text(
                            "No border lies in a plane across an axis. Only such borders can \
                             be closed here, as Cut leaves them.",
                        )
                        .clicked()
                    {
                        done = Some(document.fill_borders(&[]));
                    }
                });
            });
        self.borders_open = borders.fully_open();
        (borders.header_response).on_hover_text(
            "The borders of the surface: edges with one triangle, as around a hole.",
        );
        ui.separator();
        match done {
            Some(Ok(message)) => {
                self.message = message;
                self.borders_chosen.clear();
                self.faces.clear();
                self.clear_interaction();
                true
            }
            Some(Err(message)) => {
                self.message = message;
                false
            }
            None => false,
        }
    }

    /// The settings of the step of the work that is open.
    fn mode_panel(&mut self, ui: &mut egui::Ui) {
        if self.document.is_none() {
            return;
        }
        let mode = self.mode;
        match mode {
            Mode::Geometry => self.pick_ui(ui),
            Mode::Ridges | Mode::Surface | Mode::Volume => {}
        }
        if mode == Mode::Geometry && self.part_settings(ui) {
            return; // the parts changed: everything below is out of date
        }
        if mode == Mode::Geometry && self.shape_ui(ui) {
            return;
        }
        let Some(document) = &mut self.document else {
            return;
        };
        let mut changed = false;
        let mut delete = false;
        let mut rename = None;
        // What is asked of the links of the selected ridges, and of which.
        let mut link_ask: Option<(Vec<usize>, LinkAsk)> = None;
        // The places a Show of a Result asks to mark, and on what.
        let mut show_places = None;

        if mode == Mode::Geometry {
            // The selected part beside all parts, as far as the numbers are
            // of a part.
            let parts = &document.project().parts;
            let part = self.part.and_then(|i| parts.get(i));
            ui.collapsing("Surface", |ui| {
                egui::Grid::new("surface")
                    .num_columns(3)
                    .striped(true)
                    .show(ui, |ui| {
                        let report = &document.report;
                        let row = |ui: &mut egui::Ui, name: &str, all: usize, of: Option<usize>| {
                            ui.label(name);
                            ui.label(all.to_string());
                            if let Some(of) = of {
                                ui.label(of.to_string());
                            }
                            ui.end_row();
                        };
                        ui.label("");
                        ui.weak("All parts");
                        if let Some(part) = part {
                            ui.add(
                                egui::Label::new(egui::RichText::new(&part.name).weak()).truncate(),
                            );
                        }
                        ui.end_row();
                        let of = part.map(|part| part.geometry.points);
                        row(ui, "Points", report.points, of);
                        let of = part.map(|part| part.geometry.triangles);
                        row(ui, "Triangles", report.triangles, of);
                        let topology = &report.topology;
                        ui.label("Watertight");
                        ui.label(if topology.watertight { "yes" } else { "no" });
                        ui.end_row();
                        for (name, edges) in [
                            ("Joined edges", document.joined_edges()),
                            ("Border edges", topology.boundary_edges),
                            ("Non-manifold edges", topology.nonmanifold_edges),
                            ("Misoriented edges", topology.misoriented_edges),
                        ] {
                            if edges > 0 {
                                row(ui, name, edges, None);
                            }
                        }
                    });
            });
        }
        if mode == Mode::Ridges {
            ui.strong("Detect ridges");
            ui.add(
                egui::Slider::new(&mut document.feature_angle, 1.0..=120.0)
                    .text("feature angle")
                    .suffix("°"),
            )
            .on_hover_text(
                "An edge becomes a ridge when the triangles on its two sides differ in direction \
             by more than this angle.",
            );
            ui.add(
                egui::Slider::new(&mut document.corner_angle, 1.0..=180.0)
                    .text("corner angle")
                    .suffix("°"),
            )
            .on_hover_text(
                "Detect ends a ridge where it turns by more than this angle. \
             After deleting a ridge, two ridges left end to end are joined \
             if they turn by less.",
            );
            let there = document.graph.ridges.len();
            ui.horizontal_wrapped(|ui| {
                let label = match there {
                    0 => "Detect".to_string(),
                    n => format!("Detect again (replaces {})", count(n, "ridge")),
                };
                if ui
                    .button(label)
                    .on_hover_text(
                        "Find the ridges of all parts from the feature angle, in place of all \
                         the ridges there are: ridges drawn by hand go too, and with them the \
                         segments, layers and fans set on them. Undo brings them back.",
                    )
                    .clicked()
                {
                    changed |= document.detect();
                    self.message = format!(
                        "Detected {} at {}°",
                        count(document.graph.ridges.len(), "ridge"),
                        number(document.feature_angle)
                    );
                }
                if ui
                    .add_enabled(there > 0, egui::Button::new("Remove all ridges"))
                    .on_hover_text(
                        "Remove all ridges, to draw them by hand. The ridges along the \
                         border of a part stay: it always has a ridge. Undo brings them back.",
                    )
                    .on_disabled_hover_text("There are no ridges.")
                    .clicked()
                {
                    changed |= document.clear_ridges();
                    self.message = match document.graph.ridges.len() {
                        0 => "Removed all ridges".into(),
                        1 => "Removed the ridges; 1 along the border of a part stays".into(),
                        left => {
                            format!("Removed the ridges; {left} along the borders of parts stay")
                        }
                    };
                }
            });
        }
        let mut settled = false;
        if mode == Mode::Ridges {
            ui.separator();
            ui.strong("Grid points");
            let mut size = document.segment_size();
            let speed = size * 0.01;
            let field = ui
                .horizontal(|ui| {
                    ui.label("Size for all ridges");
                    ui.add(
                        number_field(&mut size)
                            .speed(speed)
                            .range(f64::from(document.scene.radius) * 1e-4..=f64::INFINITY),
                    )
                })
                .inner
                .on_hover_text(
                    "Every ridge is divided into segments of about this length. \
                 Changing it replaces the segments and sizes set for single ridges, \
                 except on locked ridges.",
                );
            if field.changed() {
                document.set_segment_size(size);
            }
            settled = field.drag_stopped() || field.lost_focus();
            ui.label(format!(
                "{}, {}, max deviation {}",
                count(document.grid_info.points, "point"),
                count(document.grid_info.segments, "segment"),
                number(document.grid_info.max_deviation)
            ))
            .on_hover_text(
                "Max deviation: the largest distance of a ridge from the straight \
             segments between its grid points.",
            );
        }
        if mode == Mode::Surface {
            let smallest = f64::from(document.scene.radius) * 1e-4;
            // Generate keeps its place at the top, whatever is set below.
            ui.horizontal(|ui| {
                let generating = document.is_generating();
                let stale = document.surface_is_stale();
                if primary_button(ui, "Generate", !generating, stale)
                    .on_hover_text(
                        "Fill the patches with triangles, or quadrilaterals as they are set, \
                         that keep the grid points on the ridges.",
                    )
                    .clicked()
                {
                    // An error of an earlier try is told again if this
                    // one fails too.
                    self.messages.settle("Surface mesh failed");
                    document.start_surface();
                    self.message = "Generating the surface mesh…".into();
                }
                if generating {
                    if ui
                        .button("Cancel")
                        .on_hover_text("Stop generating. Nothing is kept.")
                        .clicked()
                    {
                        document.cancel_surface();
                        self.message = "Cancelled the surface mesh generation".into();
                    }
                    ui.spinner();
                } else if stale {
                    ui.weak("out of date").on_hover_text(
                        "The ridges or the sizes have changed since the surface mesh was \
                         generated.",
                    );
                }
            });
            // Why generating will fail, where that is known before.
            let obstacles = crate::messages::grid_obstacles(document);
            if !obstacles.is_empty() {
                let patches: Vec<usize> = obstacles.iter().map(|(patch, _)| *patch).collect();
                ui.horizontal(|ui| {
                    crate::icons::warning(ui);
                    let text = format!(
                        "Will fail: {} cannot be {}; see Messages.",
                        numbered("patch", &patches, 3),
                        if patches.len() == 1 {
                            "a quad grid"
                        } else {
                            "quad grids"
                        }
                    );
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(text).color(ui.visuals().warn_fg_color),
                        )
                        .wrap(),
                    );
                });
            }
            if let Some(progress) = document.surface_progress() {
                let done = progress.patches_done as f32 / progress.patches.max(1) as f32;
                ui.add(egui::ProgressBar::new(done).text(format!(
                    "{} of {} done",
                    progress.patches_done,
                    count(progress.patches, "patch")
                )));
                ui.label(format!("{} so far", count(progress.triangles, "triangle")));
            }
            ui.separator();
            ui.strong("Sizes");
            // What the edge length near the ridges follows (S8).
            let own: Vec<String> = (document.project().parts.iter())
                .filter_map(|part| Some(format!("'{}' {}", part.name, number(part.mesh_size?))))
                .collect();
            let own = match own.as_slice() {
                [] => String::new(),
                own => format!(": {}", own.join(", ")),
            };
            let ridge_size = number(document.segment_size());
            egui::Grid::new("surface sizes")
                .num_columns(2)
                .show(ui, |ui| {
                    ui.label("Max edge length");
                    let speed = document.surface_max_size * 0.01;
                    ui.add(
                        number_field(&mut document.surface_max_size)
                            .speed(speed)
                            .range(smallest..=f64::INFINITY),
                    )
                    .on_hover_text(format!(
                        "The largest edge length inside the patches. Near the ridges the \
                             edges follow the spacing of the grid points: Size for all ridges \
                             in the Ridges step ({ridge_size}), or the segments set for single \
                             ridges there. A part with a mesh size of its own (Geometry step) \
                             has it on its ridges and as the largest edge length in its \
                             patches, in place of this{own}."
                    ));
                    ui.end_row();
                    ui.label("Size gradient");
                    ui.add(
                        number_field(&mut document.surface_growth)
                            .speed(0.005)
                            .range(0.0..=2.0),
                    )
                    .on_hover_text(
                        "How fast the edge length may grow away from the ridges: the increase in \
                     length per unit of distance.",
                    );
                    ui.end_row();
                    // Only patches made quad dominant use it; it is shown all
                    // the same, to keep its place.
                    let used = document.has_quad_dominant();
                    ui.add_enabled(used, egui::Label::new("Quad quality"));
                    ui.add_enabled(
                        used,
                        number_field(&mut document.quad_threshold)
                            .speed(0.005)
                            .range(0.0..=1.0),
                    )
                    .on_hover_text(
                        "For patches set to quad dominant: two triangles are merged into a \
                     quadrilateral only if none of its angles is further from a right angle \
                     than (1 - this) times 90 degrees. 0.5 allows 45 to 135 degrees; higher \
                     leaves more triangles.",
                    )
                    .on_disabled_hover_text(
                        "Used by patches set to Quad dominant only, and none is: set one in the \
                     outliner, or under Selected patches.",
                    );
                    ui.end_row();
                });
            ui.separator();
            ui.strong("Selected patches");
            let patches: Vec<usize> = patches_of(&document.graph, &self.patch_triangles)
                .into_iter()
                .collect();
            let choice = patch_selection_ui(ui, document, &patches);
            let (message, messages) = (&mut self.message, &mut self.messages);
            if apply_patch_choice(document, &patches, choice, message, messages) {
                self.patch_triangles.clear();
                self.patch_anchor = None;
            }
            if let Some(generated) = &document.generated {
                let c = &generated.check;
                let p = &c.places;
                let yes = |ok: bool| if ok { "yes" } else { "NO" }.to_string();
                let degrees = |x: f64| format!("{}°", number(x));
                let percent = |x: f64| format!("{} %", number(100.0 * x));
                // What the mesh is made of, then what must hold, then the
                // quality of each kind of face, then size and shape.
                // The faces, then how many of them are triangles and how
                // many quadrilaterals, those of the layers among them.
                let faces = c.faces();
                let mut counts = vec![
                    measured("points", c.points.to_string()),
                    measured("faces", faces.total().to_string()),
                    measured("  triangles", faces.triangles.to_string()),
                ];
                if faces.quads > 0 {
                    counts.push(measured("  quadrilaterals", faces.quads.to_string()));
                }
                let mut needed = vec![
                    required(
                        "ridges kept",
                        yes(c.ridge_points_kept),
                        c.ridge_points_kept,
                        vec![],
                    ),
                    required("manifold", yes(c.manifold), c.manifold, vec![]),
                    required("oriented", yes(c.oriented), c.oriented, vec![]),
                    required(
                        "self-intersections",
                        c.self_intersections.to_string(),
                        c.self_intersections == 0,
                        p.self_intersections.clone(),
                    ),
                    required("folds", c.folds.to_string(), c.folds == 0, p.folds.clone()),
                ];
                let triangles = vec![
                    measured("min angle", degrees(c.min_angle_deg)),
                    measured("mean min angle", degrees(c.mean_min_angle_deg)),
                    measured("min shape quality", number(c.min_shape)),
                    measured("inner points with 6 edges", percent(c.regular_points)),
                ];
                let mut quads = Vec::new();
                if let Some(q) = &c.quads {
                    needed.push(required(
                        "quadrilaterals convex",
                        yes(q.not_convex == 0),
                        q.not_convex == 0,
                        p.not_convex.clone(),
                    ));
                    quads = vec![
                        measured("min scaled Jacobian", number(q.min_scaled_jacobian)),
                        measured("mean scaled Jacobian", number(q.mean_scaled_jacobian)),
                        measured("max angle", degrees(q.max_angle_deg)),
                        measured("max warp", degrees(q.max_warp_deg)),
                        measured(
                            "inner points with 4 quadrilaterals",
                            percent(q.regular_points),
                        ),
                    ];
                    // Their share where they are wanted (P11): of the faces
                    // of the patches made quad dominant.
                    if let Some(d) = &q.dominant {
                        quads.push(measured(
                            "in quad dominant patches",
                            format!("{} of the faces", percent(d.quad_share)),
                        ));
                    }
                }
                let size = vec![
                    measured(
                        "edge length / target size",
                        format!(
                            "{} - {}",
                            number(c.min_size_ratio),
                            number(c.max_size_ratio)
                        ),
                    ),
                    measured("max deviation", number(c.deviation)),
                ];
                // The layers along ridges (theory: layers 5.2).
                let mut layers = Vec::new();
                if let Some(l) = &c.layers {
                    needed.push(required(
                        "layers convex",
                        yes(l.not_convex == 0),
                        l.not_convex == 0,
                        p.not_convex.clone(),
                    ));
                    needed.push(required(
                        "rows differ by 1 layer at most",
                        yes(l.max_step <= 1),
                        l.max_step <= 1,
                        vec![],
                    ));
                    let least = l.sides.iter().map(|side| side.least).min().unwrap_or(0);
                    let most = l.sides.iter().map(|side| side.most).max().unwrap_or(0);
                    let wanted = l.sides.iter().map(|side| side.wanted).max().unwrap_or(0);
                    let fewer: usize = l.sides.iter().map(|side| side.fewer.len()).sum();
                    layers = vec![
                        measured("sides of ridges", l.sides.len().to_string()),
                        measured("layers made", format!("{least} - {most} of {wanted}")),
                        measured(
                            "fewer than set",
                            if fewer == 0 {
                                "nowhere".to_string()
                            } else {
                                format!("at {}", count(fewer, "place"))
                            },
                        ),
                        measured("min scaled Jacobian", number(l.min_scaled_jacobian)),
                        measured(
                            "last layer height / edge",
                            format!(
                                "{} - {}",
                                number(l.min_height_ratio),
                                number(l.max_height_ratio)
                            ),
                        ),
                    ];
                }
                let rows = [
                    ("Mesh", counts),
                    ("Required", needed),
                    ("Triangles", triangles),
                    ("Quadrilaterals", quads),
                    ("Layers along ridges", layers),
                    ("Size and shape", size),
                ];
                let summary = format!("min angle {}", degrees(c.min_angle_deg));
                let state = mesh_state(c.required_hold(), document.surface_is_stale());
                if let Some(places) = result_box(
                    ui,
                    "surface result",
                    &rows,
                    &ResultHead::of_mesh(summary, state),
                    self.marked.as_ref(),
                ) {
                    show_places = Some((places, crate::messages::Seen::SurfaceMesh));
                }
            } else if !document.is_generating() {
                ui.weak("Not generated yet.");
            }
        }
        if mode == Mode::Volume {
            let filling = document.is_filling();
            let ready = document.generated.is_some()
                && !document.is_generating()
                && !document.surface_is_stale();
            // Layers that cannot be made as they are set are put right
            // first.
            let layers_fit = document.layers_problem.is_none()
                && document
                    .layers
                    .as_ref()
                    .is_none_or(|layers| layers.defects.is_empty());
            let why_not = if document.is_generating() {
                Some("The surface mesh is being generated.")
            } else if document.generated.is_none() {
                Some("Generate the surface mesh first, in the Surface step.")
            } else if document.surface_is_stale() {
                Some(
                    "The surface mesh is out of date: generate it again first, in the Surface step.",
                )
            } else if !layers_fit {
                Some("The volume layers cannot be made as they are set: see Messages.")
            } else {
                None
            };
            // Generate keeps its place at the top, whatever is set below.
            ui.horizontal(|ui| {
                let stale = document.volume_is_stale();
                if primary_button(ui, "Generate", ready && layers_fit && !filling, stale)
                    .on_hover_text(
                        "Fill the region enclosed by the surface mesh with cells: the layers \
                         of the volume mesh first, then the rest, with Cubes inside a core of \
                         cubes, and tetrahedra, with a pyramid on every quadrilateral; the \
                         worst tetrahedra are improved at the end (Improvement below). The \
                         surface mesh must be closed: every edge of it has two faces.",
                    )
                    .on_disabled_hover_text(why_not.unwrap_or("It is being generated."))
                    .clicked()
                {
                    self.messages.settle("Volume mesh failed");
                    self.message = match document.start_volume() {
                        Ok(()) => "Generating the volume mesh…".into(),
                        Err(e) => self.messages.fail("Volume mesh failed", e),
                    };
                }
                if filling {
                    let improving = document.is_improving();
                    let hover = if improving {
                        "Stop improving. The volume mesh stays as it was."
                    } else {
                        "Stop generating. Nothing is kept."
                    };
                    if ui.button("Cancel").on_hover_text(hover).clicked() {
                        document.cancel_volume();
                        self.message = if improving {
                            "Cancelled improving the volume mesh: it stays as it was".into()
                        } else {
                            "Cancelled the volume mesh generation".into()
                        };
                    }
                    ui.spinner();
                } else if stale {
                    ui.weak("out of date").on_hover_text(
                        "The surface mesh or the settings have changed since the volume mesh \
                         was generated.",
                    );
                }
            });
            // Why it cannot be generated now, where it is seen at once.
            if let Some(why) = why_not.filter(|_| !filling) {
                ui.horizontal(|ui| {
                    crate::icons::warning(ui);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(why).color(ui.visuals().warn_fg_color),
                        )
                        .wrap(),
                    );
                });
            }
            if let Some(progress) = document.volume_progress() {
                use penguinmesh_core::volume::VolumeStage;
                let stage = match progress.stage {
                    VolumeStage::Triangulating => "Joining the points of the surface",
                    VolumeStage::Recovering => "Recovering the surface",
                    VolumeStage::AddingPoints => "Adding points inside",
                    VolumeStage::Improving => "Improving the worst tetrahedra",
                };
                ui.add(egui::ProgressBar::new(progress.fraction).text(format!("{stage}…")))
                    .on_hover_text(
                        "About how much is done. It is an estimate: how many points \
                         will be needed is not known beforehand.",
                    );
                ui.label(format!(
                    "{}, {} so far",
                    count(progress.tetrahedra, "tetrahedron"),
                    count(progress.points, "point")
                ));
            }
            ui.separator();
            // The layers first, as they are made first.
            let patches: Vec<usize> = patches_of(&document.graph, &self.patch_triangles)
                .into_iter()
                .collect();
            // The ridges selected for their fans that are there still.
            let fans: Vec<usize> = (document.graph.ridges.iter().enumerate())
                .filter(|(_, ridge)| self.fan_selection.contains(&ridge.id))
                .map(|(at, _)| at)
                .collect();
            let done = volume_layers_ui(
                ui,
                document,
                &patches,
                &fans,
                &mut self.patch_layer_setting,
                &mut self.layer_kept,
                &mut settled,
            );
            if done.clear {
                self.patch_triangles.clear();
                self.patch_anchor = None;
                self.fan_selection.clear();
            }
            if done.changed {
                // What is being worked on is shown: the layers, on the
                // surface mesh.
                self.show_volume = false;
                self.show_layers = true;
                self.show_surface = document.generated.is_some() && !self.surface_hidden;
            }
            match done.message {
                Some(Ok(message)) => self.message = message,
                Some(Err(e)) => self.message = self.messages.fail("Could not set the layers", e),
                None => {}
            }
            ui.separator();
            ui.strong("Boundary").on_hover_text(
                "What the boundary is named in the files that name it: the markers of a \
                 volume mesh for SU2 (.su2), and the groups of an .obj file of its boundary \
                 or of the surface mesh. The faces on a patch are named as the patch, or \
                 else as its part; those on the faces of an outer box xmin, xmax, ymin, \
                 ymax, zmin and zmax. Neither mesh depends on the names.",
            );
            if patches.is_empty() {
                self.boundary_name = None;
                ui.weak("No patch selected");
            } else {
                // What the selected patches are named now: one name, if
                // they have the same.
                let named: Vec<Option<&str>> = patches
                    .iter()
                    .map(|&p| document.patch_boundary(p))
                    .collect();
                let now = match named.first() {
                    Some(&first) if named.iter().all(|&name| name == first) => {
                        first.unwrap_or("").to_string()
                    }
                    _ => String::new(),
                };
                let of_part = match patches.first().and_then(|&p| document.patch_part(p)) {
                    Some(part) => format!("as the part: {part}"),
                    None => "as the part".to_string(),
                };
                if self
                    .boundary_name
                    .as_ref()
                    .is_none_or(|(of, _)| *of != patches)
                {
                    self.boundary_name = Some((patches.clone(), now.clone()));
                }
                let mut entered: Option<String> = None;
                ui.horizontal(|ui| {
                    ui.label("Name");
                    let (_, typed) = self.boundary_name.as_mut().expect("set above");
                    let field = ui
                        .add(
                            egui::TextEdit::singleline(typed)
                                .desired_width(160.0)
                                .hint_text(of_part),
                        )
                        .on_hover_text(
                            "The name of the boundary on the selected patches: letters, \
                             digits, _, - and . only. Patches of the same name make one \
                             boundary. Empty, they are named as their part.",
                        );
                    if field.lost_focus() && typed.trim() != now {
                        entered = Some(typed.trim().to_string());
                    }
                });
                if let Some(name) = entered {
                    let name = (!name.is_empty()).then_some(name);
                    self.message = match document.set_patch_boundary(&patches, name.as_deref()) {
                        Ok(()) => match &name {
                            Some(name) => format!("Named the boundary '{name}'"),
                            None => "The boundary is named as the part".to_string(),
                        },
                        Err(e) => self.messages.fail("Could not name the boundary", e),
                    };
                    self.boundary_name = None;
                }
            }
            ui.separator();
            ui.strong("Fill")
                .on_hover_text("How the rest of the region is filled, beyond the volume layers.");
            egui::Grid::new("fill sizes").num_columns(2).show(ui, |ui| {
                let mut limited = document.volume_max_size.is_some();
                ui.checkbox(&mut limited, "Max edge length").on_hover_text(
                    "Limit the edge length inside, as Max edge length does in the Surface \
                     step. Without a limit the inside is as coarse as the coarsest part of \
                     the surface mesh.",
                );
                match (limited, document.volume_max_size) {
                    (true, None) => document.volume_max_size = Some(document.surface_max_size),
                    (false, Some(_)) => document.volume_max_size = None,
                    _ => {}
                }
                match &mut document.volume_max_size {
                    Some(size) => {
                        let step = (*size * 0.01).max(1e-9);
                        ui.add(number_field(size).speed(step).range(1e-9..=f64::MAX));
                    }
                    None => {
                        ui.weak("no limit");
                    }
                }
                ui.end_row();
                ui.label("Size gradient");
                ui.add(
                    number_field(&mut document.volume_growth)
                        .speed(0.01)
                        .range(0.0..=2.0),
                )
                .on_hover_text(
                    "How fast the edge length may grow away from the surface: the increase \
                     in length per unit of distance.",
                );
                ui.end_row();
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut document.volume_cubes, "Cubes inside")
                    .on_hover_text(
                        "Make the inside of cubes of several sizes, along the axes, as large \
                         as the edge length allows where they are. Only what is left between \
                         the cubes and the surface (or the layers) is filled with tetrahedra. \
                         Where two sizes of cubes meet, the larger ones are divided, so that \
                         all cells fit.",
                    );
                let label = |joining: Joining| match joining {
                    Joining::FacePoints => "Points on faces",
                    Joining::TransitionPatterns => "Transition patterns",
                };
                ui.add_enabled_ui(document.volume_cubes, |ui| {
                    egui::ComboBox::from_id_salt("joining of cubes")
                        .selected_text(label(document.volume_joining))
                        .show_ui(ui, |ui| {
                            for joining in Joining::ALL {
                                let about = match joining {
                                    Joining::FacePoints => {
                                        "Pyramids and tetrahedra about a point in the middle \
                                         of the cube, with points added on its faces: the \
                                         angles between their faces are from 45° to 120°. \
                                         More cells than with transition patterns: cubes \
                                         that touch smaller ones at a corner alone are \
                                         divided too."
                                    }
                                    Joining::TransitionPatterns => {
                                        "By the transition patterns of González and Lobos: \
                                         tetrahedra, pyramids, prisms and hexahedra, with \
                                         angles between their faces from 12.6° to 157.8°."
                                    }
                                };
                                ui.selectable_value(
                                    &mut document.volume_joining,
                                    joining,
                                    label(joining),
                                )
                                .on_hover_text(about);
                            }
                        })
                        .response
                        .on_hover_text("How the cubes beside smaller ones are divided.")
                        .on_disabled_hover_text(
                            "How the cubes beside smaller ones are divided: with Cubes inside.",
                        );
                });
            });
            if let Err(e) = outer_box_ui(ui, document) {
                self.message = self.messages.fail("Could not set the outer box", e);
            }
            if let Some(Err(e)) = size_regions_ui(ui, document) {
                self.message = self.messages.fail("Could not set the size region", e);
            }
            ui.separator();
            ui.strong("Improvement").on_hover_text(
                "Of the worst tetrahedra: done at the end of Generate, and on the volume mesh \
                 as it is with Improve again. Changing these leaves the volume mesh up to date.",
            );
            egui::Grid::new("improvement")
                .num_columns(2)
                .show(ui, |ui| {
                    ui.label("Dihedral angle below").on_hover_text(
                        "The tetrahedra with a dihedral angle below this, or above 180° less it, \
                     are mended, the worst first, by moving, removing, swapping, collapsing \
                     and splitting. Those better than this are left as they are: a lower \
                     angle is faster.",
                    );
                    ui.add(
                        number_field(&mut document.volume_improve_angle)
                            .speed(0.5)
                            .range(1.0..=89.0)
                            .suffix("°"),
                    );
                    ui.end_row();
                    ui.label("Rounds").on_hover_text(
                        "The most rounds over those tetrahedra. More rounds take longer and can \
                     make the worst better; 0 leaves the tetrahedra as they are filled.",
                    );
                    ui.add(
                        egui::DragValue::new(&mut document.volume_improve_rounds)
                            .speed(0.2)
                            .range(0..=1000),
                    );
                    ui.end_row();
                });
            let why_not_improve = document.why_not_improve();
            if ui
                .add_enabled(
                    why_not_improve.is_none(),
                    egui::Button::new("Improve again"),
                )
                .on_hover_text(
                    "Apply the improvement again to the volume mesh as it is, with the angle \
                     and rounds above. Only the tetrahedra filled in and the apexes of \
                     pyramids change; the surface, the layers and the cubes stay as they are. \
                     The mesh before is not kept.",
                )
                .on_disabled_hover_text(why_not_improve.unwrap_or_default())
                .clicked()
            {
                self.messages.settle("Could not improve the volume mesh");
                self.message = match document.start_improve() {
                    Ok(()) => "Improving the volume mesh…".into(),
                    Err(e) => self.messages.fail("Could not improve the volume mesh", e),
                };
            }
            if let Some(volume) = &document.volume {
                let c = &volume.check;
                let degrees = |x: f64| format!("{}°", number(x));
                let percent = |x: f64| format!("{} %", number(100.0 * x));
                let none = |name: &'static str, n: usize, places: Vec<[f64; 3]>| {
                    required(name, n.to_string(), n == 0, places)
                };
                // The cells, then how many of them are of each kind, those
                // of the layers and of the cubes among them.
                let k = &c.kinds;
                let mut counts = vec![
                    measured("points", c.points.to_string()),
                    measured("cells", c.cells.to_string()),
                ];
                for (name, n) in [
                    ("  tetrahedra", k.tetrahedra),
                    ("  pyramids", k.pyramids),
                    ("  prisms", k.prisms),
                    ("  hexahedra", k.hexahedra),
                ] {
                    if n > 0 {
                        counts.push(measured(name, n.to_string()));
                    }
                }
                let mut needed = vec![
                    none("lost triangles", c.surface_triangles_missing, vec![]),
                    none("inverted", c.inverted, c.places.inverted.clone()),
                    none("open faces", c.open_faces, vec![]),
                    none(
                        "region not filled",
                        usize::from(!c.fills_the_region()),
                        vec![],
                    ),
                    measured("volume", number(c.volume)),
                ];
                let tetrahedra = vec![
                    measured("min dihedral angle", degrees(c.min_dihedral_deg)),
                    measured("max dihedral angle", degrees(c.max_dihedral_deg)),
                    measured("min mean ratio", number(c.min_mean_ratio)),
                ];
                let mut pyramids = Vec::new();
                if let Some(p) = &c.pyramids {
                    needed.extend([
                        none("quadrilaterals lost", p.quads_without, vec![]),
                        none("sides lost", p.sides_missing, vec![]),
                        none("pyramids inverted", p.inverted, vec![]),
                    ]);
                    pyramids.push(measured(
                        "angles",
                        format!(
                            "{} - {}",
                            degrees(p.min_angle_deg),
                            degrees(p.max_angle_deg)
                        ),
                    ));
                }
                let mut layers = Vec::new();
                if let Some(l) = &c.layers {
                    // A core of cubes alone has no prisms and no
                    // hexahedra of layers.
                    let layered = l.prisms + l.hexahedra > 0;
                    if layered {
                        needed.push(none("layers inverted", l.inverted, vec![]));
                        layers.push(measured(
                            "min scaled Jacobian",
                            number(l.min_scaled_jacobian),
                        ));
                    }
                    let faces = if layered {
                        "layer faces wrong"
                    } else {
                        "cube faces wrong"
                    };
                    needed.push(none(faces, l.faces_wrong, vec![]));
                }
                let mut cubes = Vec::new();
                if let Some(k) = &c.cubes {
                    needed.extend([
                        none("cubes inverted", k.inverted, vec![]),
                        none("cubes off the lattice", k.not_on_lattice, vec![]),
                        none("joining angles out", k.angles_outside, vec![]),
                    ]);
                    cubes.extend([
                        measured("share of cells", percent(k.share_of_cells)),
                        measured("share of volume", percent(k.share_of_volume)),
                        measured(
                            "joining angles",
                            format!(
                                "{} - {}",
                                degrees(k.min_angle_deg),
                                degrees(k.max_angle_deg)
                            ),
                        ),
                    ]);
                }
                let size = vec![measured(
                    "edge length / target size",
                    format!(
                        "{} - {}",
                        number(c.min_size_ratio),
                        number(c.max_size_ratio)
                    ),
                )];
                let rows = [
                    ("Mesh", counts),
                    ("Required", needed),
                    ("Tetrahedra", tetrahedra),
                    ("Pyramids", pyramids),
                    ("Volume layers", layers),
                    ("Cubes", cubes),
                    ("Size", size),
                ];
                let summary = format!(
                    "{} · min dihedral angle {}",
                    count(c.cells, "cell"),
                    degrees(c.min_dihedral_deg)
                );
                let state = mesh_state(c.required_hold(), document.volume_is_stale());
                if let Some(places) = result_box(
                    ui,
                    "volume result",
                    &rows,
                    &ResultHead::of_mesh(summary, state),
                    self.marked.as_ref(),
                ) {
                    show_places = Some((places, crate::messages::Seen::VolumeMesh));
                }
            } else if !document.is_filling() {
                ui.weak("Not generated yet.");
            }
        }
        if mode == Mode::Ridges {
            ui.separator();
            ui.strong("Selected");
            // The ridges may just have been replaced by a button above (Detect,
            // Remove all ridges): the selection then refers to ridges that no
            // longer exist.
            let chosen = if changed {
                Vec::new()
            } else {
                existing(&self.selected, document.info.ridges.len())
            };
            let first = chosen.first().copied();
            // What is selected, in one line whatever it is.
            match chosen.as_slice() {
                // With no ridges at all, where they come from.
                [] if document.graph.ridges.is_empty() => {
                    let parts = &document.project().parts;
                    let who = match parts.as_slice() {
                        [one] => format!("{} has", one.name),
                        _ => "The parts have".to_string(),
                    };
                    ui.add(
                        egui::Label::new(format!(
                            "{who} no ridges yet: Detect them above, or draw them with the \
                             Draw tool."
                        ))
                        .wrap(),
                    );
                }
                [] => {
                    ui.weak("No ridge selected");
                }
                [id] => {
                    let ridge = &document.info.ridges[*id];
                    let grid = &document.grid_info.ridges[*id];
                    // What the fields below do not tell: where it ends, its
                    // length, and the spacing it gets, as a size rarely
                    // divides a ridge evenly.
                    let spacing = if grid.max_spacing - grid.min_spacing > 1e-9 * grid.max_spacing {
                        format!(
                            "{} to {}",
                            number(grid.min_spacing),
                            number(grid.max_spacing)
                        )
                    } else {
                        number(grid.min_spacing)
                    };
                    let ends = match ridge.corners {
                        Some([a, b]) => format!("From corner {a} to corner {b}."),
                        None => "Closed: it has no corners.".to_string(),
                    };
                    ui.label(format!("Ridge {}", ridge.id))
                        .on_hover_text(format!(
                            "{ends} Length {}, grid points {spacing} apart.",
                            number(ridge.length)
                        ));
                }
                many => {
                    let segments: usize = many
                        .iter()
                        .map(|&id| document.grid_info.ridges[id].segments)
                        .sum();
                    ui.label(format!("{} selected", count(many.len(), "ridge")))
                        .on_hover_text(format!("{} in all.", count(segments, "grid segment")));
                }
            }
            // The name, for one ridge. The field keeps what is typed until
            // Enter or leaving it.
            if let [id] = chosen.as_slice() {
                let ridge = &document.info.ridges[*id];
                let key = (*id, ridge.id);
                let current = ridge.name.clone().unwrap_or_default();
                if self.name_input.as_ref().is_none_or(|(k, _)| *k != key) {
                    self.name_input = Some((key, current.clone()));
                }
                let typed = &mut self.name_input.as_mut().expect("just set").1;
                let field = ui
                    .horizontal(|ui| {
                        ui.label("Name");
                        ui.add(
                            egui::TextEdit::singleline(typed)
                                .hint_text("none")
                                .desired_width(150.0),
                        )
                    })
                    .inner
                    .on_hover_text(
                        "A name to refer to this ridge by, besides its number. \
                         Leave it empty for none.",
                    );
                if field.lost_focus() && typed.trim() != current {
                    rename = Some((*id, typed.clone()));
                }
            } else {
                ui.add_enabled_ui(false, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Name");
                        let mut none = String::new();
                        ui.add(
                            egui::TextEdit::singleline(&mut none)
                                .hint_text("one ridge at a time")
                                .desired_width(150.0),
                        );
                    });
                });
            }
            // The settings show the first selected ridge; a change applies
            // to all selected ridges that are not locked. With nothing
            // selected they are shown all the same, to keep their place.
            let before = first.map(|first| document.ridge_rule(first));
            let shown = first.map_or(1, |first| document.grid_info.ridges[first].segments as u32);
            // The size field shows what was asked for if a size is set, and
            // otherwise the size the count gives. The exact spacing is in
            // the hover of the line above: a size rarely divides a ridge
            // evenly.
            let shown_size = match (first, &before) {
                (Some(first), Some(before)) => before
                    .size
                    .unwrap_or(document.info.ridges[first].length / f64::from(shown)),
                _ => document.segment_size(),
            };
            let was_ratio = before.as_ref().map_or(1.0, |rule| rule.ratio);
            // Of several ridges, some may be locked and some not.
            let locks: Vec<bool> = chosen
                .iter()
                .map(|&ridge| document.ridge_rule(ridge).locked)
                .collect();
            let all_locked = !locks.is_empty() && locks.iter().all(|&locked| locked);
            // The ridges beside a kept patch have their own points as grid
            // points, whatever their division.
            let kept = chosen.iter().filter(|&&r| document.ridge_kept[r]).count();
            let all_kept = kept > 0 && kept == chosen.len();
            if kept > 0 {
                ui.weak(if all_kept {
                    "Grid points: its own points, as a patch beside it is kept"
                } else {
                    "Some keep their own points, as a patch beside them is kept"
                });
            }
            let some_locked = locks.iter().any(|&locked| locked) && !all_locked;
            let was_locked = all_locked;
            let curves = chosen.iter().filter(|&&r| document.ridge_curved(r)).count();
            let was_curved = !chosen.is_empty() && curves == chosen.len();
            let some_curved = curves > 0 && !was_curved;
            let mut curved = was_curved;
            // Whether the selected ridges differ in a setting: its field
            // then shows a dash instead of the value of the first one.
            let differ = |value: &dyn Fn(usize) -> f64| {
                chosen.iter().any(|&ridge| value(ridge) != value(chosen[0]))
            };
            let mixed_count = differ(&|ridge| document.grid_info.ridges[ridge].segments as f64);
            let mixed_size = differ(&|ridge| document.ridge_size_asked(ridge));
            let mixed_ratio = differ(&|ridge| document.ridge_rule(ridge).ratio);
            let (mut count, mut size) = (shown, shown_size);
            let (mut ratio, mut locked) = (was_ratio, was_locked);
            let (mut reset, mut reverse) = (false, false);
            let smallest = f64::from(document.scene.radius) * 1e-4;
            // A change leaves the locked ridges alone, so the settings can
            // be changed as long as one of the selected ridges is not locked.
            ui.add_enabled_ui(first.is_some() && !all_locked && !all_kept, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Segments");
                    let field = ui
                        .add(dash(
                            egui::DragValue::new(&mut count)
                                .speed(0.1)
                                .range(1..=100_000),
                            mixed_count,
                        ))
                        .on_hover_text(
                            "Number of grid segments of each selected ridge. A dash: the \
                             selected ridges differ; drag or type to give them all the same.",
                        );
                    settled |= field.drag_stopped() || field.lost_focus();
                    ui.label("Size");
                    let field = ui
                        .add(dash(
                            number_field(&mut size)
                                .speed(shown_size * 0.01)
                                .range(smallest..=f64::INFINITY),
                            mixed_size,
                        ))
                        .on_hover_text(
                            "Length of a grid segment. Each selected ridge gets the number \
                             of segments that comes closest to it, so ridges of different \
                             lengths get different numbers.",
                        );
                    settled |= field.drag_stopped() || field.lost_focus();
                });
                ui.horizontal(|ui| {
                    ui.label("Last / first");
                    let field = ui
                        .add(dash(
                            number_field(&mut ratio).speed(0.01).range(RATIO_RANGE),
                            mixed_ratio,
                        ))
                        .on_hover_text(
                            "Length of the last segment divided by the first: the segments \
                             grow from one end of the ridge to the other. 1 gives equal \
                             segments.",
                        );
                    settled |= field.drag_stopped() || field.lost_focus();
                    reverse = ui
                        .button("Reverse")
                        .on_hover_text(
                            "Grow the other way along each selected ridge: its first and last \
                             segments change places. Ridges linked to them that are not \
                             selected stay as they are; to reverse a whole link, select its \
                             ridges first.",
                        )
                        .clicked();
                    reset = ui
                        .button("Reset")
                        .on_hover_text("Equal segments of the size set under Grid points.")
                        .clicked();
                });
            });
            let link_asked = link_ui(ui, document, &chosen);
            ui.add_enabled_ui(first.is_some(), |ui| {
                // Neither ticked nor empty when only some of them are locked;
                // a click then locks them all.
                ui.add(egui::Checkbox::new(&mut locked, "Locked").indeterminate(some_locked))
                    .on_hover_text(if some_locked {
                        "Some of the selected ridges are locked and some are not. \
                         A click locks them all."
                    } else {
                        "A locked ridge keeps its segments and growth: changing the size under \
                         Grid points or the settings of several ridges at once leaves it alone."
                    });
                ui.add(
                    egui::Checkbox::new(&mut curved, "Fit to a smooth curve")
                        .indeterminate(some_curved),
                )
                .on_hover_text(
                    "The ridge becomes a smooth curve through its points, instead of \
                         the straight edges between them, and its grid points are put on \
                         the curve: a circle of few edges comes out round. The \
                         line of the ridge is drawn along its edges, the grid points where \
                         the mesh will have them. Ridges in a straight line stay as they \
                         are. Turn it off for a ridge with turns that are to stay sharp.",
                );
                let label = if chosen.len() > 1 {
                    format!("Delete {} ridges", chosen.len())
                } else {
                    "Delete ridge".to_string()
                };
                delete = ui.button(label).clicked();
            });
            ui.separator();
            let (message, hovered) = layers_ui(
                ui,
                document,
                &chosen,
                &mut self.layer_setting,
                &mut self.layers_apart,
                &mut self.layer_kept,
                &mut settled,
            );
            if hovered.is_some() {
                self.hover_patch = hovered;
            }
            if let Some(message) = message {
                self.message = match message {
                    Ok(done) => done,
                    Err(e) => self.messages.fail("Could not set the layers", e),
                };
            }
            if first.is_some() {
                if reset {
                    document.reset_ridge_rules(&chosen);
                } else if reverse {
                    document.reverse_ridges(&chosen);
                } else if count != shown {
                    document.set_ridge_segments(&chosen, count);
                } else if size != shown_size {
                    document.set_ridge_size(&chosen, size);
                } else if ratio != was_ratio {
                    document.set_ridge_growth(&chosen, ratio);
                }
                if locked != was_locked {
                    document.set_ridges_locked(&chosen, locked);
                }
                if curved != was_curved {
                    document.set_ridges_curved(&chosen, curved);
                }
                // (With only some locked, a click ticks the box: all are locked.)
                link_ask = link_asked.map(|asked| (chosen.clone(), asked));
            }
        }
        if settled {
            document.end_drag();
        }
        if let Some((ridge, name)) = rename {
            if let Err(e) = document.set_ridge_name(ridge, &name) {
                self.message = self.messages.fail("Could not rename the ridge", e);
            }
            self.name_input = None;
        }
        if changed {
            self.clear_interaction();
        }
        if delete {
            self.delete_selected();
        }
        if let Some((chosen, asked)) = link_ask {
            self.ask_links(&chosen, asked);
        }
        if let Some((places, seen)) = show_places {
            self.show_places(places, seen);
        }
    }

    /// Do what is asked of the links of the ridges `chosen`, by place, the
    /// first the one whose settings the others take.
    fn ask_links(&mut self, chosen: &[usize], asked: LinkAsk) {
        let Some(document) = &mut self.document else {
            return;
        };
        let done = match asked {
            LinkAsk::Link(same) => document.link_ridges(chosen, same),
            LinkAsk::Unlink => {
                document.unlink_ridges(chosen);
                Ok(())
            }
            LinkAsk::SelectLinked => {
                if let Some(&first) = chosen.first() {
                    self.selected = document.linked_ridges(first).into_iter().collect();
                    self.message = format!("Selected {}", count(self.selected.len(), "ridge"));
                }
                Ok(())
            }
        };
        if let Err(e) = done {
            self.message = self.messages.fail("Could not link the ridges", e);
        }
    }

    /// The bar over the top left corner of the 3D view, with what belongs
    /// to the view and not to the settings of the step: in the Geometry and
    /// Ridges steps what the pointer does in the view; Show, what the
    /// view draws, and in the Volume step Clip, the plane that the volume
    /// mesh or the layers of a part are cut open at. Each unfolds under
    /// the bar.
    fn view_bar(&mut self, ctx: &egui::Context) {
        let mode = self.mode;
        let picture = self.picture();
        let clip_of = self.clip_target();
        let Some(rect) = self.view_rect.filter(|_| self.document.is_some()) else {
            return;
        };
        let bar = egui::Area::new(egui::Id::unique("view bar"))
            .order(egui::Order::Middle)
            .fixed_pos(rect.min + egui::vec2(8.0, 8.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style())
                    .shadow(egui::Shadow::NONE)
                    .show(ui, |ui| {
                        // In a small window the bar has the tools too, and
                        // more lines where one is not enough.
                        if self.small {
                            ui.set_max_width(rect.width() - 30.0);
                        }
                        let line = match self.small {
                            true => egui::Layout::left_to_right(egui::Align::Center)
                                .with_main_wrap(true),
                            false => egui::Layout::left_to_right(egui::Align::Center),
                        };
                        let size = egui::vec2(
                            ui.available_size_before_wrap().x,
                            ui.spacing().interact_size.y,
                        );
                        ui.allocate_ui_with_layout(size, line, |ui| {
                            if self.small {
                                self.pick_icons(ui);
                                if matches!(mode, Mode::Geometry | Mode::Ridges) {
                                    ui.separator();
                                }
                            }
                            if glyph_button(ui, Glyph::Show, "", self.view_show)
                                .on_hover_text("Show: what the 3D view draws.")
                                .clicked()
                            {
                                self.view_show = !self.view_show;
                            }
                            if clip_of.is_some()
                                && glyph_button(ui, Glyph::Clip, "", self.view_clip)
                                    .on_hover_text(
                                        "Clip: the plane that the volume mesh, or the layers of a \
                                     part, are cut open at.",
                                    )
                                    .clicked()
                            {
                                self.view_clip = !self.view_clip;
                            }
                            if self.touch_screen {
                                self.touch_buttons(ui);
                            }
                            // The settings of the tool at hand.
                            if mode == Mode::Geometry && self.knife.on {
                                ui.separator();
                                self.knife_options(ui);
                            }
                        });
                        let Some(document) = &mut self.document else {
                            return;
                        };
                        if self.view_show {
                            ui.separator();
                            // Wide enough for the names, on one line each.
                            ui.set_min_width(150.0);
                            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                            // Only what the picture in the 3D view has.
                            ui.checkbox(&mut self.style.triangle_edges, "Triangle edges");
                            // The faces of patches: of the parts, or of the
                            // surface mesh, also where it is drawn with the
                            // volume mesh.
                            if picture != Picture::VolumeMesh
                                || (self.show_surface && document.generated.is_some())
                            {
                                ui.checkbox(&mut self.style.patch_colors, "Color by patch");
                            }
                            if ridges_drawn(mode) {
                                ui.checkbox(&mut self.style.ridges, "Ridges");
                            }
                            if grid_points_drawn(mode) {
                                ui.checkbox(&mut self.style.corners, "Corners");
                                ui.checkbox(&mut self.style.grid_points, "Grid points");
                            }
                            if picture == Picture::Parts
                                && mode != Mode::Geometry
                                && !document.layer_preview.faces.is_empty()
                            {
                                ui.checkbox(&mut self.style.layers, "Layers along ridges")
                                    .on_hover_text(
                                        "The layers along ridges, as the surface mesh will make \
                                         them. Where layers meet other layers, it makes fewer.",
                                    );
                            }
                        }
                        if let Some(target) = clip_of.as_ref().filter(|_| self.view_clip) {
                            ui.separator();
                            ui.set_max_width(240.0);
                            clip_ui(ui, document, target, &mut self.clip_in_view);
                        }
                    });
            });
        // Show and Clip fold again when the pointer is pressed anywhere
        // else, as a menu does.
        let elsewhere = ctx.input(|i| {
            i.pointer.any_pressed()
                && i.pointer
                    .press_origin()
                    .is_some_and(|at| !bar.response.rect.contains(at))
        });
        if elsewhere && !egui::Popup::is_any_open(ctx) {
            self.view_show = false;
            self.view_clip = false;
        }
    }

    /// Whether a drag with the left button draws a selection rectangle.
    fn box_selects(&self) -> bool {
        (self.mode == Mode::Ridges && self.tool == Tool::Select)
            || (matches!(self.mode, Mode::Surface | Mode::Volume) && self.patches_pickable())
    }

    /// Touch screen: buttons for what a mouse needs keys for, in the bar
    /// over the 3D view.
    fn touch_buttons(&mut self, ui: &mut egui::Ui) {
        if self.mode == Mode::Ridges && self.tool == Tool::Add {
            if !self.stroke.is_empty() {
                ui.separator();
                if ui.button("Done").clicked() {
                    self.finish_stroke();
                }
                if ui.button("Back").clicked() {
                    self.step_back_stroke();
                }
                if ui.button("Cancel").clicked() {
                    self.cancel_stroke();
                }
            }
            return;
        }
        let boxes = self.box_selects();
        if boxes || (self.mode == Mode::Geometry && self.pick_faces) {
            ui.separator();
            if boxes {
                ui.toggle_value(&mut self.touch_box, "Box").on_hover_text(
                    "On: one finger draws a selection rectangle. Off: it turns the view.",
                );
            }
            ui.toggle_value(&mut self.touch_add, "Add")
                .on_hover_text("A tap adds an item to the selection, or removes it.");
        }
    }

    /// The strip of the tools of the step, down the left side of the 3D
    /// view under the bar.
    fn tool_strip(&mut self, ctx: &egui::Context) {
        let Some(rect) = self.view_rect.filter(|_| self.document.is_some()) else {
            return;
        };
        if self.small || !matches!(self.mode, Mode::Geometry | Mode::Ridges) {
            return;
        }
        egui::Area::new(egui::Id::unique("tool strip"))
            .order(egui::Order::Middle)
            .fixed_pos(rect.min + egui::vec2(8.0, if self.touch_screen { 68.0 } else { 52.0 }))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style())
                    .shadow(egui::Shadow::NONE)
                    .show(ui, |ui| {
                        ui.vertical(|ui| self.pick_icons(ui));
                    });
            });
    }

    /// Do what a button under a warning in Messages asked for.
    fn fix(&mut self, fix: Fix) {
        let Some(document) = &mut self.document else {
            return;
        };
        let done = match fix {
            Fix::ShowFewer => {
                let Some(generated) = &document.generated else {
                    return;
                };
                self.show_fewer = !self.show_fewer;
                self.marks_version += 1;
                if self.show_fewer {
                    // The marks are on the surface mesh, in its step.
                    let fewer = fewer_places(generated);
                    self.camera = turned_to(&self.camera, &generated.scene, &fewer);
                    self.surface_hidden = false;
                    self.set_mode(Mode::Surface);
                    self.show_surface = true;
                }
                return;
            }
            Fix::AlignLayers => {
                let chosen = existing(&self.selected, document.graph.ridges.len());
                document.align_layers(&chosen).map(|n| match n {
                    0 => "No layers meet the layers of the selected ridges".to_string(),
                    1 => "Aligned the layers of 1 side of a ridge".to_string(),
                    n => format!("Aligned the layers of {n} sides of ridges"),
                })
            }
            Fix::SetMissingBands(_) => document.set_missing_bands().map(|sides| {
                document.start_surface();
                format!(
                    "Set layers along {}; generating the surface mesh…",
                    if sides == 1 {
                        "1 side of a ridge".to_string()
                    } else {
                        format!("{sides} sides of ridges")
                    }
                )
            }),
            Fix::SetNeededFans(_) => document
                .set_offered_fans(true)
                .map(|ridges| format!("Set fans along {}", count(ridges, "ridge"))),
            Fix::LinkRidges([a, b]) => {
                let place = |id: u32| document.graph.ridges.iter().position(|r| r.id == id);
                match (place(a), place(b)) {
                    (Some(first), Some(second)) => document
                        .link_ridges(&[first, second], LinkSame::Segments)
                        .map(|()| format!("Linked ridges {a} and {b}")),
                    _ => Err(format!("there is no ridge {a} or {b}")),
                }
            }
            Fix::RidgeSegments { ridge, segments } => {
                match document.graph.ridges.iter().position(|r| r.id == ridge) {
                    Some(at) => {
                        document.set_ridge_segments(&[at], segments);
                        document.end_drag();
                        Ok(format!(
                            "Gave ridge {ridge} {}",
                            count(segments as usize, "segment")
                        ))
                    }
                    None => Err(format!("there is no ridge {ridge}")),
                }
            }
            Fix::PatchTriangles(patch) => document
                .set_patch_method(patch, PatchMethod::Triangles)
                .map(|()| format!("Set patch {patch} to triangles")),
        };
        if matches!(fix, Fix::SetMissingBands(_) | Fix::SetNeededFans(_)) && done.is_ok() {
            // What is being worked on is shown: the layers, on the
            // surface mesh.
            self.show_volume = false;
            self.show_layers = true;
            self.show_surface = document.generated.is_some() && !self.surface_hidden;
        }
        let failed = match fix {
            Fix::RidgeSegments { .. } => "Could not set the segments",
            Fix::LinkRidges(_) => "Could not link the ridges",
            Fix::PatchTriangles(_) => "Could not set the patch",
            _ => "Could not set the layers",
        };
        self.message = match done {
            Ok(done) => done,
            Err(e) => self.messages.fail(failed, e),
        };
    }

    /// Mark places in the view and turn the view to them, showing what
    /// they are seen on: as a Show of Messages or of a Result asks. The
    /// same places again take the marks away.
    fn show_places(&mut self, places: Vec<[f64; 3]>, seen: crate::messages::Seen) {
        use crate::messages::Seen;
        self.marks_version += 1;
        if self.marked.as_ref() == Some(&places) || places.is_empty() {
            self.marked = None;
            return;
        }
        let Some(document) = &self.document else {
            return;
        };
        let camera = turned_to(&self.camera, &document.scene, &places);
        match seen {
            Seen::SurfaceMesh => self.set_mode(Mode::Surface),
            Seen::Layers | Seen::VolumeMesh => self.set_mode(Mode::Volume),
        }
        match seen {
            Seen::SurfaceMesh => {
                self.show_surface = true;
                self.surface_hidden = false;
            }
            Seen::Layers => {
                self.show_volume = false;
                self.show_layers = true;
            }
            Seen::VolumeMesh => self.show_volume = true,
        }
        self.turning = None;
        self.camera = camera;
        self.marked = Some(places);
    }

    /// Select a patch, as a click on its row in the outliner does.
    fn select_patch(&mut self, patch: usize) {
        let Some(document) = &self.document else {
            return;
        };
        let Some(triangle) = triangle_of(&document.graph, patch) else {
            return;
        };
        // The settings of patches are in the Surface step.
        if matches!(self.mode, Mode::Geometry | Mode::Ridges) {
            self.set_mode(Mode::Surface);
        }
        self.patch_triangles = BTreeSet::from([triangle]);
        self.patch_anchor = Some(triangle);
        self.fan_selection.clear();
    }

    /// The line at the bottom: the outcome of the last action, cut short
    /// where it does not fit. Errors and warnings are in full under the
    /// outliner.
    fn status_bar(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                // The two or three things done most with the tool at hand;
                // the rest, and how the view is turned, is told by the
                // question mark.
                // Ridges of fans drawn in the Volume step are selected too.
                let fans = self.fans_drawn()
                    && (self.document.as_ref()).is_some_and(|d| !ridges_for_fans(d).is_empty());
                let (hint, more) = match (self.mode, self.tool) {
                    // With nothing open, nothing can be clicked in the view.
                    _ if self.document.is_none() => ("", ""),
                    (Mode::Volume, _) if fans && self.plane_in_view() => (
                        "Click / drag: select patches · Click a ridge: set its fan · Drag the plane: move it",
                        "Shift: add to the selection\nDrag the knob of the plane: tilt it\n",
                    ),
                    (Mode::Volume, _) if fans => (
                        "Click / drag: select patches · Click a ridge: set its fan · Shift: add",
                        "",
                    ),
                    (Mode::Ridges, Tool::Select) => {
                        ("Click / drag: select · Shift: add · Delete: remove", "")
                    }
                    (Mode::Volume, _) if self.plane_in_view() => (
                        "Click / drag: select patches · Drag the plane: move it",
                        "Shift: add to the selection\nDrag the knob of the plane: tilt it\n",
                    ),
                    (Mode::Surface | Mode::Volume, _) => {
                        ("Click / drag: select patches · Shift: add", "")
                    }
                    (Mode::Geometry, _) if self.knife.on => (
                        "Drag across a part: cut a line into it · Esc: cancel",
                        "Shift: straight\nX / Y / Z: along an axis\nC: cut through\n",
                    ),
                    (Mode::Geometry, _) if self.pick_faces => (
                        "Click: select connected faces · Shift: add · Delete: remove them",
                        "",
                    ),
                    (Mode::Geometry, _) => ("Click: select a part · Delete: remove it", ""),
                    (Mode::Ridges, Tool::Add) => (
                        "Click points or edges to lay a line through them · Double-click or Enter: make it a ridge",
                        "Alt: shortest path\nBackspace: back\nEsc: cancel\n",
                    ),
                    (Mode::Ridges, Tool::Extend) => (
                        "Point at an edge to see the line that runs on from it · Click: make it a ridge",
                        "Alt: straight, whatever the creases\n",
                    ),
                };
                if self.document.is_some() {
                    ui.add(
                        egui::Label::new(egui::RichText::new(" ? ").strong())
                            .sense(egui::Sense::hover()),
                    )
                    .on_hover_text(format!(
                        "{more}Right-drag, or Ctrl and drag: turn the view\nWheel-drag: move \
                         the view\nScroll: zoom"
                    ));
                    ui.weak(hint);
                }
                // The message takes the space that is left and is cut short if needed.
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(&self.message).truncate());
                });
            });
        });
    }

    /// The 3D view: handle the pointer, then draw.
    fn viewport(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        // Parts may have changed since the view was fitted: the camera
        // works in the frame of the scene as it is now, whose clip planes
        // must enclose the whole of it. Its target stays where it is.
        if let Some(document) = &self.document {
            self.camera.scene_radius = document.view_radius();
            self.camera.origin = document.scene.origin;
        }
        self.camera.orthographic = self.settings.orthographic;
        // On the way to another direction: a quarter of a second, slow at
        // both ends.
        if let Some((from, to, since)) = self.turning {
            let part = ((ui.input(|i| i.time) - since) / 0.25).clamp(0.0, 1.0) as f32;
            self.camera
                .turn_towards(&from, &to, part * part * (3.0 - 2.0 * part));
            if part < 1.0 {
                ui.ctx().request_repaint();
            } else {
                self.turning = None;
            }
        }
        let rect = ui.available_rect_before_wrap();
        self.view_rect = Some(rect);
        let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        if self.document.is_none() {
            // As dark as the 3D view, which is not there yet, with the
            // text bright on it.
            ui.painter()
                .rect_filled(rect, 0.0, ui.visuals().extreme_bg_color);
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                format!(
                    "Nothing is open.\n\nOpen a project (.pmesh.json), or a surface ({})\nas a \
                     new project, with File › Open…, or drop it here.",
                    names(&SURFACE_EXTENSIONS)
                ),
                egui::FontId::proportional(16.0),
                ui.visuals().strong_text_color(),
            );
            return;
        }
        let Some(render_state) = frame.wgpu_render_state() else {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "The 3D view needs the wgpu renderer.",
                egui::FontId::default(),
                ui.visuals().text_color(),
            );
            return;
        };
        let view_size = Vec2::new(rect.width().max(1.0), rect.height().max(1.0));

        // Camera.
        let drag = response.drag_delta();
        let drag = Vec2::new(drag.x, drag.y);
        // Dragging with the right button turns the view, in every tool; so
        // does dragging with the left button while Ctrl is held. Dragging
        // with the wheel pressed moves the view. A plain left drag in the
        // select tool draws a selection rectangle.
        let (straight, ctrl, alt) =
            ui.input(|i| (i.modifiers.shift, i.modifiers.command, i.modifiers.alt));
        // On a touch screen a finger turns the view, unless it draws: the
        // line of the knife, or a selection rectangle where that was asked
        // for. A tap adds to the selection where that was asked for.
        let finger = self.fingers.pointing();
        let shift = straight || (finger && self.touch_add);
        // Patches can be picked where they are drawn.
        let pickable = self.patches_pickable();
        // Parts can be picked where they are drawn.
        let parts_shown = self.picture() == Picture::Parts;
        let layers_drawn = self.layers_pickable();
        let fans_drawn = self.fans_drawn();
        let on_surface = self.show_surface;
        // In the Surface and Volume steps, and with the Select tool of the
        // Ridges step, a left drag draws a selection rectangle.
        let selecting = self.box_selects() && (!finger || self.touch_box);
        // The plane something is cut open at is moved and tilted by its
        // handle; a drag that starts on it is no selection rectangle.
        let in_view = |p: egui::Pos2| Vec2::new(p.x - rect.min.x, p.y - rect.min.y);
        let clip_of = self.clip_target().filter(|_| self.plane_in_view());
        let handle = match (&clip_of, &self.document) {
            (Some(target), Some(document)) => {
                clip_handle(document, target, &self.camera, view_size, None)
            }
            _ => None,
        };
        if response.drag_started_by(egui::PointerButton::Primary)
            && !ctrl
            && let (Some(handle), Some(target)) = (&handle, &clip_of)
            && let Some(origin) = ui.input(|i| i.pointer.press_origin())
            && let Some(grip) = handle.grip_at(in_view(origin), finger)
            // The plane may lie over all of the view: a finger on it turns
            // the view, and moves the plane by its stem.
            && !(finger && grip == Grip::Sheet)
        {
            self.clip_drag = Drag::start(handle, grip, in_view(origin), &self.camera, view_size)
                .map(|drag| (target.clone(), grip, drag));
        }
        if !response.dragged_by(egui::PointerButton::Primary) {
            self.clip_drag = None;
        }
        if let (Some((target, _, drag)), Some(document)) = (&self.clip_drag, &mut self.document)
            && let Some(now) = response.interact_pointer_pos()
            && let Some(bounds) = document.clip_bounds(target)
        {
            let (normal, point) = drag.plane_at(in_view(now), &self.camera, view_size);
            document.set_clip(target, Clip::through(normal, point, &bounds));
        }
        self.clip_grip = match &self.clip_drag {
            Some((_, grip, _)) => Some(*grip),
            None => handle.as_ref().and_then(|handle| {
                let at = response.hover_pos().filter(|_| !response.dragged())?;
                handle.grip_at(in_view(at), finger)
            }),
        };
        // The knob and the stem take the clicks on them: a double click
        // on the knob keeps the other side of the plane.
        let on_handle = matches!(self.clip_grip, Some(Grip::Knob | Grip::Stem));
        if response.double_clicked()
            && self.clip_grip == Some(Grip::Knob)
            && let (Some(target), Some(document)) = (&clip_of, &mut self.document)
        {
            let clip = document.clip(target).flipped();
            document.set_clip(target, clip);
        }
        if response.drag_started_by(egui::PointerButton::Primary)
            && selecting
            && !ctrl
            && self.clip_drag.is_none()
        {
            self.box_start = response.interact_pointer_pos();
        }
        // Two fingers move the view, and zoom it by how far they are apart.
        let two = (ui.input(|i| i.multi_touch()))
            .filter(|two| rect.contains(two.start_pos) && !egui::Popup::is_any_open(ui.ctx()));
        if let Some(two) = two {
            self.turning = None;
            self.box_start = None;
            self.knife.cancel();
            let [x, y] = two.translation_delta.into();
            self.camera.pan(Vec2::new(x, y), view_size.y);
            self.camera.scale(two.zoom_delta);
        }
        let drawing = self.mode == Mode::Geometry && self.knife.on && parts_shown;
        let left_turns = response.dragged_by(egui::PointerButton::Primary)
            && (ctrl || (finger && !drawing && self.clip_drag.is_none()))
            && self.box_start.is_none();
        if response.dragged_by(egui::PointerButton::Secondary) || left_turns {
            self.turning = None;
            match response.interact_pointer_pos() {
                Some(now) if self.settings.trackball => {
                    let now = in_view(now);
                    self.camera.roll_ball(now - drag, now, view_size);
                }
                _ => self.camera.orbit(drag),
            }
        }
        if response.dragged_by(egui::PointerButton::Middle) {
            self.camera.pan(drag, view_size.y);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                self.camera.zoom(scroll);
            }
        }

        // Tools.
        let mut finish = false;
        let mut link_ask: Option<(Vec<usize>, LinkAsk)> = None;
        let view_cuts = self.view_cuts();
        // The knife of the Geometry step: a left drag draws the line.
        if self.mode == Mode::Geometry && self.knife.on && parts_shown {
            if response.hovered() && !ui.ctx().egui_wants_keyboard_input() {
                // The keys alone: with Ctrl they undo, do again and copy.
                let pressed = ui.input(|i| {
                    [egui::Key::X, egui::Key::Y, egui::Key::Z, egui::Key::C]
                        .map(|key| i.key_pressed(key))
                });
                let with_command =
                    ui.input(|i| i.modifiers.command || i.modifiers.ctrl || i.modifiers.alt);
                match key_alone(pressed, with_command) {
                    Some(3) => self.knife.through = !self.knife.through,
                    Some(axis) => {
                        self.knife.axis = (self.knife.axis != Some(axis)).then_some(axis);
                    }
                    None => {}
                }
            }
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.knife.cancel();
            }
            let dragging = response.dragged_by(egui::PointerButton::Primary) && !ctrl;
            let input = KnifeInput {
                pressed: (response.drag_started_by(egui::PointerButton::Primary) && !ctrl)
                    .then(|| ui.input(|i| i.pointer.press_origin()))
                    .flatten()
                    .map(in_view),
                held: response
                    .interact_pointer_pos()
                    .filter(|_| dragging)
                    .map(in_view),
                released: response.drag_stopped() && self.knife.is_drawing(),
                straight,
            };
            if let Some(document) = &mut self.document
                && let Some(done) =
                    (self.knife).follow(&input, document, &self.camera, view_size, &view_cuts)
            {
                self.message = match done {
                    Ok(done) => {
                        self.messages.settle("Could not cut the line");
                        done
                    }
                    Err(e) => self.messages.fail("Could not cut the line", e),
                };
            }
        } else {
            self.knife.cancel();
        }
        if let Some(document) = &mut self.document {
            // Where the surface mesh is drawn, the patches hidden in it are
            // not there to be picked.
            let hidden = if parts_shown {
                Vec::new()
            } else {
                document.hidden_surface_triangles()
            };
            // A finger that is lifted points at nothing any more, but what
            // it tapped is where it was.
            let tapped = response
                .interact_pointer_pos()
                .filter(|_| finger && response.clicked());
            let pointer = (response.hover_pos().filter(|_| !response.dragged()))
                .or(tapped)
                .map(|position| Pointer {
                    reach: if finger { FINGER_REACH } else { REACH },
                    camera: &self.camera,
                    scene: &document.scene,
                    position: Vec2::new(position.x - rect.min.x, position.y - rect.min.y),
                    view_size,
                    cuts: &view_cuts,
                    hidden: &hidden,
                });
            let tool = (self.mode == Mode::Ridges).then_some(self.tool);
            match tool {
                None => {
                    self.hovered = None;
                    self.hovered_target = None;
                    // In the Geometry step, a click selects the connected
                    // faces under the pointer: they are kept by their first
                    // triangle.
                    if self.mode == Mode::Geometry
                        && self.pick_faces
                        && parts_shown
                        && response.clicked()
                    {
                        let triangle = pointer
                            .as_ref()
                            .and_then(|pointer| pick_triangle(document.mesh(), pointer));
                        let first = triangle.and_then(|t| {
                            document.part_triangle(
                                connected_faces(document.mesh(), &[t as u32])[0] as usize,
                            )
                        });
                        match (first, shift || ctrl) {
                            (Some(first), true) => {
                                if !self.faces.remove(&first) {
                                    self.faces.insert(first);
                                }
                            }
                            (Some(first), false) => self.faces = BTreeSet::from([first]),
                            (None, true) => {}
                            (None, false) => self.faces.clear(),
                        }
                        let faces = selected_faces(document, &self.faces);
                        self.face_patches =
                            Some((document.scene_version, patches_of_faces(document, &faces)));
                        self.message = match faces.len() {
                            0 => "No faces selected".into(),
                            n => format!("Selected {}", count(n, "face")),
                        };
                    }
                    // Otherwise, a click selects the part under the pointer,
                    // as its row in the outliner does.
                    if self.mode == Mode::Geometry
                        && !self.pick_faces
                        && !self.knife.on
                        && parts_shown
                        && response.clicked()
                    {
                        self.part = pointer
                            .as_ref()
                            .and_then(|pointer| pick_triangle(document.mesh(), pointer))
                            .and_then(|t| document.part_of_triangle(t));
                        self.part_name = None;
                        self.message = match self.part {
                            Some(part) => {
                                format!("Selected part {}", document.project().parts[part].name)
                            }
                            None => "No part selected".into(),
                        };
                    }
                    // In the Volume step, a ridge drawn for its fan is
                    // pointed at and selected where it is drawn, before
                    // the layers or the patch under it.
                    let fans = if fans_drawn {
                        ridges_for_fans(document)
                    } else {
                        Vec::new()
                    };
                    let on_fan = (pointer.as_ref())
                        .filter(|_| !on_handle)
                        .and_then(|pointer| fan_ridge_under(document, pointer, &fans));
                    self.fan_hover = on_fan.map(|r| document.graph.ridges[r].id);
                    if let Some(row) = on_fan.and_then(|r| fans.iter().find(|row| row.ridge == r)) {
                        response.clone().on_hover_text_at_pointer(format!(
                            "Ridge {}: {}",
                            row.id,
                            fan_about(row)
                        ));
                    }
                    if response.clicked()
                        && let Some(ridge) = on_fan
                    {
                        let id = document.graph.ridges[ridge].id;
                        if shift || ctrl {
                            if !self.fan_selection.remove(&id) {
                                self.fan_selection.insert(id);
                            }
                        } else {
                            self.fan_selection = BTreeSet::from([id]);
                        }
                        self.patch_triangles.clear();
                        self.patch_anchor = None;
                        self.message = match self.fan_selection.len() {
                            0 => "No ridge selected".to_string(),
                            1 => format!(
                                "Selected ridge {}",
                                self.fan_selection.first().expect("one")
                            ),
                            n => format!("Selected {n} ridges"),
                        };
                    }
                    // A click on the volume layers selects the layers of
                    // that part, as its row in the outliner does, and not
                    // the patch under them.
                    let on_layers = (layers_drawn
                        && response.clicked()
                        && !on_handle
                        && on_fan.is_none())
                    .then_some(pointer.as_ref())
                    .flatten()
                    .and_then(|pointer| layers_under(document, pointer, on_surface, pickable));
                    // The patch under the pointer, found again when the
                    // pointer moves.
                    let over = (matches!(self.mode, Mode::Surface | Mode::Volume) && pickable)
                        .then_some(pointer.as_ref())
                        .flatten()
                        .map(|pointer| {
                            // Where the pointer is, and how the view looks.
                            let [x, y] = pointer.position.to_array();
                            let [a, b, c] = self.camera.target.to_array();
                            let camera = &self.camera;
                            [
                                x,
                                y,
                                a as f32,
                                b as f32,
                                c as f32,
                                camera.distance,
                                camera.yaw,
                                camera.pitch,
                                camera.roll,
                            ]
                        });
                    if over != self.view_patch_at {
                        self.view_patch_at = over;
                        self.view_patch = (over.and(pointer.as_ref()))
                            .and_then(|pointer| pick_triangle(document.mesh(), pointer))
                            .and_then(|t| document.graph.triangle_patch.get(t).copied())
                            .map(|patch| patch as usize);
                    }
                    if matches!(self.mode, Mode::Surface | Mode::Volume) && pickable {
                        if response.clicked()
                            && !on_handle
                            && on_layers.is_none()
                            && on_fan.is_none()
                        {
                            self.fan_selection.clear();
                            let triangle = pointer
                                .as_ref()
                                .and_then(|pointer| pick_triangle(document.mesh(), pointer))
                                .map(|t| t as u32);
                            let patch = view_click(
                                &document.graph,
                                &mut self.patch_triangles,
                                triangle,
                                shift || ctrl,
                            );
                            self.patch_anchor = patch.and_then(|p| triangle_of(&document.graph, p));
                            self.message = patch_message(&document.graph, &self.patch_triangles);
                        }
                        if let Some(start) = self.box_start
                            && response.drag_stopped()
                        {
                            self.box_start = None;
                            if let Some(end) = response.interact_pointer_pos() {
                                let local =
                                    |p: egui::Pos2| Vec2::new(p.x - rect.min.x, p.y - rect.min.y);
                                let view = Pointer {
                                    reach: REACH,
                                    camera: &self.camera,
                                    scene: &document.scene,
                                    position: local(end),
                                    view_size,
                                    cuts: &[],
                                    hidden: &hidden,
                                };
                                let seen = pick_patches_in_rect(
                                    document.mesh(),
                                    &document.graph,
                                    &view,
                                    local(start),
                                    local(end),
                                );
                                add_patches(
                                    &document.graph,
                                    &mut self.patch_triangles,
                                    &seen,
                                    shift || ctrl,
                                );
                                self.fan_selection.clear();
                                self.message =
                                    patch_message(&document.graph, &self.patch_triangles);
                            }
                        }
                    }
                    if let Some(name) = on_layers {
                        self.fan_selection.clear();
                        self.message = format!("Selected the layers on {name}");
                        self.layers_part = Some(name);
                        self.layers_with = Some(self.patch_triangles.clone());
                    }
                }
                Some(Tool::Select) => {
                    self.hovered_target = None;
                    self.hovered = match &pointer {
                        Some(pointer) => pick_ridge(document.mesh(), &document.graph, pointer),
                        None => self.hovered,
                    };
                    if response.clicked() {
                        // Shift or Ctrl adds the ridge or takes it away; a
                        // click off the ridges takes the selection away.
                        match (self.hovered, shift || ctrl) {
                            (Some(ridge), true) => {
                                if !self.selected.remove(&ridge) {
                                    self.selected.insert(ridge);
                                }
                            }
                            (Some(ridge), false) => {
                                self.selected.clear();
                                self.selected.insert(ridge);
                            }
                            (None, true) => {}
                            (None, false) => self.selected.clear(),
                        }
                    }
                    // A right-click on a ridge opens its menu; a ridge that
                    // is not selected is selected alone.
                    if response.secondary_clicked() {
                        self.ridge_menu = self.hovered;
                        if let Some(ridge) = self.hovered
                            && !self.selected.contains(&ridge)
                        {
                            self.selected = BTreeSet::from([ridge]);
                        }
                    }
                    let open = if response.secondary_clicked() {
                        Some(egui::SetOpenCommand::Bool(self.ridge_menu.is_some()))
                    } else if response.clicked() {
                        Some(egui::SetOpenCommand::Bool(false))
                    } else {
                        None
                    };
                    let ridge = (self.ridge_menu).filter(|&r| r < document.info.ridges.len());
                    egui::Popup::context_menu(&response)
                        .open_memory(open)
                        .show(|ui| {
                            let chosen = ridge.map(|r| first_then(r, &self.selected));
                            let chosen = chosen.unwrap_or_default();
                            if let Some(asked) = ridge_menu(ui, document, &chosen) {
                                link_ask = Some((chosen, asked));
                            }
                        });
                    if let Some(start) = self.box_start
                        && response.drag_stopped()
                    {
                        self.box_start = None;
                        if let Some(end) = response.interact_pointer_pos() {
                            let local =
                                |p: egui::Pos2| Vec2::new(p.x - rect.min.x, p.y - rect.min.y);
                            let view = Pointer {
                                reach: REACH,
                                camera: &self.camera,
                                scene: &document.scene,
                                position: local(end),
                                view_size,
                                cuts: &[],
                                hidden: &hidden,
                            };
                            let picked = pick_ridges_in_rect(
                                document.mesh(),
                                &document.graph,
                                &view,
                                local(start),
                                local(end),
                            );
                            // The rectangle replaces the selection
                            // unless Shift or Ctrl is held.
                            if !(shift || ctrl) {
                                self.selected.clear();
                            }
                            self.message = format!("Selected {}", count(picked.len(), "ridge"));
                            self.selected.extend(picked);
                        }
                    }
                }
                Some(Tool::Add) => {
                    self.hovered = None;
                    // Alt asks for the plain shortest path instead of one
                    // that keeps to the creases.
                    let cost = if alt {
                        PathCost::Shortest
                    } else {
                        PathCost::Magnet
                    };
                    // While the view is being dragged the pointer is not
                    // pointing at anything; keep what was hovered.
                    if let Some(pointer) = &pointer {
                        let target = pick_point_or_edge(document.mesh(), document.edges(), pointer)
                            .map(|target| (target, cost));
                        if target != self.hovered_target {
                            self.hovered_target = target;
                            self.preview = target
                                .map(|(target, cost)| preview(document, &self.stroke, target, cost))
                                .unwrap_or_default();
                            self.marks_version += 1;
                        }
                    }
                    if response.clicked()
                        && let Some((target, cost)) = self.hovered_target
                    {
                        if self.preview.is_empty() {
                            self.message =
                                "This is not connected to the line by mesh edges.".into();
                        } else {
                            self.stroke.add(&self.preview);
                        }
                        // The same target seen from the new end of the line.
                        self.preview = preview(document, &self.stroke, target, cost);
                        self.marks_version += 1;
                    }
                    // A double click is two clicks: the first one has added
                    // the point, the second one finishes the line there.
                    finish = response.double_clicked() || response.secondary_clicked();
                }
                Some(Tool::Extend) => {
                    self.hovered = None;
                    // Alt goes straight on instead of keeping to creases.
                    let cost = if alt {
                        PathCost::Shortest
                    } else {
                        PathCost::Magnet
                    };
                    if let Some(pointer) = &pointer {
                        let target = pick_edge(document.mesh(), document.edges(), pointer)
                            .map(|target| (target, cost));
                        if target != self.hovered_target {
                            self.hovered_target = target;
                            self.preview = match target {
                                Some((PointOrEdge::Edge { near, far }, cost)) => {
                                    document.line_through_edge(near, far, cost == PathCost::Magnet)
                                }
                                _ => Vec::new(),
                            };
                            self.marks_version += 1;
                        }
                    }
                    if response.clicked() && self.hovered_target.is_some() {
                        let line = std::mem::take(&mut self.preview);
                        self.message = if line.len() >= 2 && document.add_ridge(&line) {
                            format!("Added a ridge along {}", count(line.len() - 1, "edge"))
                        } else {
                            "That edge is part of a ridge already; nothing was added.".into()
                        };
                        // The line is found again for the new ridges.
                        self.hovered_target = None;
                        self.marks_version += 1;
                    }
                }
            }
        }
        if finish && !self.stroke.is_empty() {
            self.finish_stroke();
        }
        if let Some((chosen, asked)) = link_ask {
            self.ask_links(&chosen, asked);
        }

        // Draw into the off-screen target and show it.
        let picture = self.picture();
        let picks_patches = self.picks_patches();
        let patches_pickable = self.patches_pickable();
        // The patch pointed at, by its row or in the view, is drawn in
        // the color of what is pointed at; nothing else changes.
        let pointed =
            (self.hover_patch.or(self.view_patch)).filter(|_| picture != Picture::VolumeMesh);
        let view = self.view.get_or_insert_with(|| View {
            renderer: Renderer::new(&render_state.device),
            target: None,
            texture: None,
            scene_version: None,
            marks: None,
            patch_bits: None,
        });
        let pixels_per_point = ui.ctx().pixels_per_point();
        let width = (view_size.x * pixels_per_point).round().max(1.0) as u32;
        let height = (view_size.y * pixels_per_point).round().max(1.0) as u32;
        if view
            .target
            .as_ref()
            .is_none_or(|t| (t.width, t.height) != (width, height))
        {
            let target = Target::new(&render_state.device, width, height);
            show_target(render_state, &target, &mut view.texture);
            view.target = Some(target);
        }

        if let Some(document) = &self.document {
            // The surface mesh can be drawn with the volume mesh, where
            // their faces lie on each other too.
            let both =
                picture == Picture::VolumeMesh && self.show_surface && document.generated.is_some();
            // In the Volume step, the volume layers are drawn
            // on the surface mesh they stand on.
            let layered = layers_shown(self.mode, picture, document).filter(|_| self.show_layers);
            let cut = (self.mode == Mode::Volume && picture == Picture::SurfaceMesh)
                .then(|| document.cut_surface(self.show_surface, self.show_layers))
                .flatten();
            // With the volume mesh in the Volume step, the surface mesh is
            // drawn whole, as it is without the volume mesh.
            let beside = (self.mode == Mode::Volume && both)
                .then(|| document.cut_surface(true, false))
                .flatten();
            let drawn = u8::from(both)
                | u8::from(cut.is_some()) << 1
                | u8::from(self.show_surface) << 2
                | u8::from(self.show_layers) << 3
                | u8::from(beside.is_some()) << 4;
            let scene_key = (document.scene_version, picture, drawn);
            if view.scene_version != Some(scene_key) {
                let shown = match (picture, &document.volume, &document.generated) {
                    (Picture::VolumeMesh, Some(volume), Some(generated)) if both => &volume
                        .scene
                        .with_faces_of(beside.unwrap_or(&generated.scene)),
                    (Picture::VolumeMesh, Some(volume), _) => &volume.scene,
                    (Picture::SurfaceMesh, _, Some(generated)) => cut.unwrap_or(&generated.scene),
                    _ => &document.scene,
                };
                view.renderer.set_scene(&render_state.device, shown);
                view.scene_version = Some(scene_key);
                view.marks = None;
            }
            // The selected ridges are marked in the Ridges step only: in
            // the other steps the selection is kept but is not what is
            // being worked on, and would lie over a mesh it has no part in.
            let marked = if self.mode == Mode::Ridges && !picks_patches {
                self.selected.clone()
            } else {
                BTreeSet::new()
            };
            // The ridges of fans, as they look now.
            let fan_rows = if fans_drawn {
                ridges_for_fans(document)
            } else {
                Vec::new()
            };
            let fan_looks: Vec<(u32, FanLook)> = (fan_rows.iter())
                .map(|row| {
                    let look = FanLook::of(row, self.fan_hover, &self.fan_selection);
                    (row.id, look)
                })
                .collect();
            let now = Marks {
                version: self.marks_version,
                selected: marked,
                fans: fan_looks,
            };
            let shown = view.marks.as_ref() == Some(&now);
            if !shown {
                let mut fewer = match &document.generated {
                    Some(generated) if self.show_fewer && picture == Picture::SurfaceMesh => {
                        fewer_places(generated)
                    }
                    _ => Vec::new(),
                };
                // The places a Show of Messages or of a Result marks.
                fewer.extend(self.marked.iter().flatten());
                let (mut lines, points) = draw_marks(
                    document,
                    &now.selected,
                    &self.stroke,
                    &self.preview,
                    self.hovered_target.map(|(target, _)| target),
                    &fewer,
                    layered,
                );
                lines.extend(fan_lines(document, &fan_rows, &now.fans));
                view.renderer
                    .set_overlay(&render_state.device, &lines, &points);
                view.marks = Some(now);
            }
            // The selected faces or part in the Geometry step are drawn as
            // selected patches are. The patches of the faces are found again
            // when the scene changes.
            let chosen = if self.mode == Mode::Geometry && self.pick_faces {
                let version = document.scene_version;
                if self.face_patches.as_ref().map(|(v, _)| *v) != Some(version) {
                    let faces = selected_faces(document, &self.faces);
                    self.face_patches = Some((version, patches_of_faces(document, &faces)));
                }
                self.face_patches
                    .as_ref()
                    .map_or(BTreeSet::new(), |(_, patches)| patches.clone())
            } else if self.mode == Mode::Geometry {
                self.part
                    .map_or(BTreeSet::new(), |part| document.patches_of_part(part))
            } else {
                patches_of(&document.graph, &self.patch_triangles)
            };
            let bits = patch_bits(chosen);
            if view.patch_bits.as_ref() != Some(&bits) {
                view.renderer.set_selected_patches(
                    &render_state.device,
                    &render_state.queue,
                    &bits,
                );
                view.patch_bits = Some(bits);
            }
        }

        view.renderer
            .set_pointed_patch(&render_state.device, pointed);
        let style = ViewStyle {
            dark: ui.visuals().dark_mode,
            mesh_points: (self.mode == Mode::Ridges && self.tool == Tool::Add)
                || (self.mode == Mode::Geometry && self.knife.on),
            hovered: self.hovered,
            patch_selection: (picks_patches
                && !self.patch_triangles.is_empty()
                && patches_pickable)
                || (self.mode == Mode::Geometry
                    && if self.pick_faces {
                        !self.faces.is_empty()
                    } else {
                        self.part.is_some()
                    }
                    && picture == Picture::Parts),
            pixels_per_point,
            cuts: match (&self.document, picture) {
                (Some(document), Picture::Parts) => cuts_in_scene(&view_cuts, &document.scene),
                _ => [[0.0; 4]; 3],
            },
            patch_colors: self.style.patch_colors,
            ridges: self.style.ridges && ridges_drawn(self.mode),
            corners: self.style.corners && grid_points_drawn(self.mode),
            grid_points: self.style.grid_points && grid_points_drawn(self.mode),
            // The lines of the layers along ridges belong to the ridges:
            // the Geometry step shows the parts alone.
            layers: self.style.layers && self.mode != Mode::Geometry,
            ..self.style
        };
        let (Some(target), Some(texture)) = (&view.target, view.texture) else {
            return;
        };
        view.renderer.render(
            &render_state.device,
            &render_state.queue,
            target,
            &self.camera,
            &style,
        );
        let whole = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        ui.painter()
            .image(texture, rect, whole, egui::Color32::WHITE);

        // The fans that are set, on tags in the middle of their ridges:
        // which ridges have one, and of how many parts, at a glance. A
        // tag hidden behind the surface is left out, also while the view
        // is turned.
        if fans_drawn && let Some(document) = &self.document {
            let fans: Vec<(u32, u32, usize)> = (ridges_for_fans(document).iter())
                .filter_map(|row| Some((row.id, row.parts?, row.ridge)))
                .collect();
            let numbers: Vec<(u32, u32)> = fans.iter().map(|&(id, parts, _)| (id, parts)).collect();
            let stale = (self.fan_tags.as_ref())
                .is_none_or(|tags| tags.scene != document.scene_version || tags.fans != numbers);
            if stale {
                self.fan_tags = Some(FanTags {
                    scene: document.scene_version,
                    middles: (fans.iter())
                        .map(|&(_, _, ridge)| ridge_middle(document, ridge))
                        .collect(),
                    fans: numbers,
                });
            }
            let occluders = Sight::of(&mut self.sight, document, parts_shown);
            if let Some(tags) = &self.fan_tags {
                let painter = ui.painter_at(rect);
                for (&(id, parts), &at) in tags.fans.iter().zip(&tags.middles) {
                    if !occluders.sees(self.camera.line_of_sight(at), at) {
                        continue;
                    }
                    let local = document.scene.to_local(at.to_array());
                    let Some((pixel, _)) = self.camera.project(local, view_size) else {
                        continue;
                    };
                    let selected = self.fan_selection.contains(&id);
                    fan_tag(
                        &painter,
                        rect.min + egui::vec2(pixel.x, pixel.y),
                        parts,
                        selected,
                    );
                }
            }
        }

        // Ridges step: tags beside the selected ridges and those linked to
        // them, with how each is divided, to change there. A tag hidden
        // behind the surface is left out.
        if self.mode == Mode::Ridges
            && self.tool == Tool::Select
            && self.style.ridges
            && let Some(document) = &mut self.document
        {
            let mut shown = BTreeSet::new();
            for ridge in existing(&self.selected, document.info.ridges.len()) {
                shown.extend(document.linked_ridges(ridge));
            }
            // In a small window many tags would hide the view: the panel has
            // the same numbers.
            if self.small && shown.len() > 3 {
                shown.clear();
            }
            let occluders = Sight::of(&mut self.sight, document, parts_shown);
            let on_screen = |point: glam::DVec3| {
                let local = document.scene.to_local(point.to_array());
                let (pixel, _) = self.camera.project(local, view_size)?;
                Some(rect.min + egui::vec2(pixel.x, pixel.y))
            };
            let mut tags = Vec::new();
            for ridge in shown {
                let (middle, [a, b]) = ridge_middle_along(document, ridge);
                if !occluders.sees(self.camera.line_of_sight(middle), middle) {
                    continue;
                }
                let Some(at) = on_screen(middle).filter(|&at| rect.contains(at)) else {
                    continue;
                };
                // Off the ridge, to the side that is up on the screen.
                let along = match (on_screen(a), on_screen(b)) {
                    (Some(a), Some(b)) => (b - a).normalized(),
                    _ => egui::Vec2::ZERO,
                };
                let across = egui::vec2(along.y, -along.x);
                let off = match across {
                    across if across == egui::Vec2::ZERO => egui::vec2(0.0, -1.0),
                    across if across.y > 0.0 => -across,
                    across => across,
                };
                tags.push(TagPlace {
                    ridge,
                    at,
                    off,
                    selected: self.selected.contains(&ridge),
                });
            }
            let mut busy = false;
            let mut asked = None;
            for place in &tags {
                let (used, ask) = ridge_tag(ui.ctx(), rect, document, place, &mut self.tag_wheel);
                busy |= used;
                if let Some(ask) = ask {
                    asked = Some((place.ridge, ask));
                }
            }
            match asked {
                Some((ridge, TagAsk::Segments(count))) => {
                    document.set_ridge_segments(&[ridge], count);
                }
                Some((ridge, TagAsk::Size(size))) => document.set_ridge_size(&[ridge], size),
                None => {}
            }
            // What is done on a tag is one undo step, until it is left.
            if self.tag_busy && !busy {
                document.end_drag();
            }
            if !busy {
                self.tag_wheel = 0.0;
            }
            self.tag_busy = busy;
        } else if self.tag_busy {
            // The tags went away while in use.
            if let Some(document) = &mut self.document {
                document.end_drag();
            }
            self.tag_busy = false;
        }

        // The axes of the model, in the corner: which way x, y and z point.
        // A click on the disc of one looks from its side, another from the
        // other side.
        {
            let center = egui::pos2(rect.left() + 46.0, rect.bottom() - 46.0);
            let length = 30.0;
            let colors = [
                egui::Color32::from_rgb(224, 86, 86),
                egui::Color32::from_rgb(96, 186, 96),
                egui::Color32::from_rgb(92, 140, 236),
            ];
            let mut axes: Vec<(usize, glam::Vec3)> = self
                .camera
                .axes_on_screen()
                .into_iter()
                .enumerate()
                .collect();
            // The one pointing away is drawn first, so that the others lie over it.
            axes.sort_by(|a, b| a.1.z.total_cmp(&b.1.z));
            const DISC: f32 = 8.5;
            let tip_of =
                |on_screen: glam::Vec3| center + egui::vec2(on_screen.x, -on_screen.y) * length;
            for &(axis, on_screen) in &axes {
                let line = [center, tip_of(on_screen)];
                (ui.painter()).line_segment(line, egui::Stroke::new(2.0, colors[axis]));
            }
            // The view turns under the pointer: a click where the last one
            // was is for the axis of that one again.
            let pointer = ui.input(|i| i.pointer.latest_pos());
            self.axis_clicked = (self.axis_clicked)
                .filter(|(_, at)| pointer.is_some_and(|now| now.distance(*at) < 4.0));
            let mut clicked = None;
            for (axis, on_screen) in axes {
                let tip = tip_of(on_screen);
                let disc = ui
                    .interact(
                        egui::Rect::from_center_size(tip, egui::Vec2::splat(2.0 * DISC)),
                        egui::Id::unique(("axis", axis)),
                        egui::Sense::click(),
                    )
                    .on_hover_text("Look along the axis; again: from the other side.");
                if disc.clicked() {
                    clicked = Some(axis);
                }
                let lit = match self.axis_clicked {
                    Some((again, _)) => again == axis,
                    None => disc.hovered(),
                };
                let painter = ui.painter();
                painter.circle_filled(tip, DISC, colors[axis]);
                if lit {
                    let ring = egui::Stroke::new(1.5, egui::Color32::WHITE);
                    painter.circle_stroke(tip, DISC, ring);
                }
                painter.text(
                    tip,
                    egui::Align2::CENTER_CENTER,
                    ["x", "y", "z"][axis],
                    egui::FontId::proportional(12.0),
                    egui::Color32::from_gray(20),
                );
            }
            if let Some((axis, at)) = self.axis_clicked {
                let here = egui::Rect::from_center_size(at, egui::Vec2::splat(2.0 * DISC));
                let again = egui::Id::unique("the axis again");
                if ui.interact(here, again, egui::Sense::click()).clicked() {
                    clicked = Some(axis);
                }
            }
            if let Some(axis) = clicked {
                // A click on the way counts from where the view was going.
                let from = self.camera;
                if let Some((_, to, _)) = self.turning.take() {
                    self.camera.turn_as(&to);
                }
                self.camera.look_along(axis);
                let now = ui.input(|i| i.time);
                self.turning = Some((from, self.camera, now));
                self.camera.turn_as(&from);
                self.axis_clicked = pointer.map(|at| (axis, at));
            }
        }

        // What the colors of the cells tell, in the other corner, while
        // cells are drawn: the volume mesh, or the volume layers alone.
        let layers_drawn = self.mode == Mode::Volume
            && self.show_layers
            && picture == Picture::SurfaceMesh
            && self.document.as_ref().is_some_and(|d| d.layers.is_some());
        if picture == Picture::VolumeMesh || layers_drawn {
            angle_legend(ui, rect);
        }

        // The plane something is cut open at, where it is now, with its
        // handle. While it is tilted, the stem stays on the point it
        // turns about.
        if let (Some(target), Some(document)) = (&clip_of, &self.document) {
            let foot = match &self.clip_drag {
                Some((_, _, Drag::Tilt { pivot, .. })) => Some(*pivot),
                _ => None,
            };
            if let Some(handle) = clip_handle(document, target, &self.camera, view_size, foot) {
                let clip = document.clip(target);
                let label = self
                    .clip_drag
                    .as_ref()
                    .and_then(|_| document.clip_bounds(target))
                    .map(|bounds| plane_text(&clip, &bounds));
                paint_clip_handle(
                    &ui.painter().with_clip_rect(rect),
                    rect,
                    &handle,
                    self.clip_grip,
                    self.clip_drag.is_some(),
                    clip.axis().map(|(axis, _)| axis),
                    label,
                );
                if self.clip_drag.is_some() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                } else if self.clip_grip.is_some() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
            }
        }

        // Volume step: the size regions, as lines around them.
        if let (Mode::Volume, Some(document)) = (self.mode, &self.document) {
            let painter = ui.painter().with_clip_rect(rect);
            let stroke = egui::Stroke::new(1.5, egui::Color32::from_rgb(120, 200, 255));
            // All of a line that is in front of the eye, also where it
            // reaches outside the scene.
            let on_screen = |a: [f64; 3], b: [f64; 3]| {
                let (a, b) = (document.scene.to_local(a), document.scene.to_local(b));
                let ends = self.camera.project_line(a, b, view_size)?;
                Some(ends.map(|at| egui::pos2(rect.min.x + at.x, rect.min.y + at.y)))
            };
            for region in document.size_regions() {
                for [a, b] in region.shape.outline() {
                    if let Some(ends) = on_screen(a, b) {
                        painter.line_segment(ends, stroke);
                    }
                }
            }
            // The outer box, as far as the cubes fill it.
            if let Some(outer) = document.outer_box().filter(|_| document.volume_cubes) {
                let filled = RegionShape::Box {
                    min: outer.min,
                    max: outer.far(),
                };
                let stroke = egui::Stroke::new(1.5, egui::Color32::from_gray(220));
                for [a, b] in filled.outline() {
                    if let Some(ends) = on_screen(a, b) {
                        painter.line_segment(ends, stroke);
                    }
                }
            }
        }

        // Geometry step: the borders, those chosen to be closed brighter,
        // and the plane that Cut cuts at.
        if let (Mode::Geometry, Some(document)) = (self.mode, &self.document) {
            let painter = ui.painter().with_clip_rect(rect);
            if self.borders_open {
                // So many edges at most, so that a surface in a poor state
                // does not hold the window up.
                const MOST: usize = 30_000;
                let mesh = document.mesh();
                let planes = planes_of(&self.cuts);
                let on_screen = |v: u32| {
                    let point = mesh.points[v as usize];
                    if planes.iter().any(|cut| cut.cuts_away(point)) {
                        return None;
                    }
                    let local = document.scene.to_local(point);
                    let at = self.camera.project(local, view_size)?.0;
                    Some(egui::pos2(rect.min.x + at.x, rect.min.y + at.y))
                };
                let mut drawn = 0;
                for (number, border) in document.borders().iter().enumerate() {
                    let chosen = self.borders_chosen.contains(&number);
                    let stroke = if chosen {
                        egui::Stroke::new(3.0, egui::Color32::from_rgb(255, 196, 64))
                    } else {
                        egui::Stroke::new(1.5, egui::Color32::from_rgb(236, 110, 60))
                    };
                    for &(a, b) in border.edges.iter().take(MOST.saturating_sub(drawn)) {
                        if let (Some(a), Some(b)) = (on_screen(a), on_screen(b)) {
                            painter.line_segment([a, b], stroke);
                        }
                    }
                    drawn += border.edges.len();
                }
            }
            let planes = planes_of(&self.cuts);
            if let (false, Some(bounds)) = (planes.is_empty(), document.mesh().bounding_box()) {
                let (low, high) = (glam::DVec3::from(bounds.min), glam::DVec3::from(bounds.max));
                let margin = 0.04 * (high - low).length();
                let around = (
                    (low - glam::DVec3::splat(margin)).to_array(),
                    (high + glam::DVec3::splat(margin)).to_array(),
                );
                for cut in &planes {
                    // The normal points to the side that goes.
                    let away = if cut.keep_above { -1.0 } else { 1.0 };
                    let mut normal = [0.0; 3];
                    normal[cut.axis] = away;
                    let plane = Plane {
                        normal,
                        offset: away * cut.at,
                    };
                    let outline: Vec<glam::Vec3> = plane
                        .outline(&around)
                        .iter()
                        .map(|p| document.scene.to_local(p.to_array()))
                        .collect();
                    let normal = glam::DVec3::from(normal).as_vec3();
                    let handle = Handle::new(&self.camera, view_size, &outline, normal, None);
                    if let Some(handle) = handle {
                        let label = format!("{} = {}", ["x", "y", "z"][cut.axis], cut.at);
                        paint_clip_handle(
                            &painter,
                            rect,
                            &handle,
                            None,
                            false,
                            Some(cut.axis),
                            Some(label),
                        );
                    }
                }
            }
        }

        // The line the knife is drawing, over the view.
        if let Some(document) = &self.document {
            let _ = document;
            let seen: Vec<egui::Pos2> = (self.knife.pixels().iter())
                .map(|pixel| rect.min + egui::vec2(pixel.x, pixel.y))
                .collect();
            let painter = ui.painter().with_clip_rect(rect);
            let color = ui.visuals().selection.bg_fill;
            painter.add(egui::Shape::line(
                seen.clone(),
                egui::Stroke::new(2.0, color),
            ));
            if let (Some(&first), Some(&last)) = (seen.first(), seen.last()) {
                painter.circle_filled(first, 3.5, color);
                painter.circle_filled(last, 3.5, color);
            }
        }
        // The selection rectangle being dragged.
        if let (Some(start), Some(now)) = (self.box_start, response.interact_pointer_pos()) {
            let area = egui::Rect::from_two_pos(start, now).intersect(rect);
            let color = ui.visuals().selection.bg_fill;
            ui.painter()
                .rect_filled(area, 0.0, color.gamma_multiply(0.25));
            ui.painter().rect_stroke(
                area,
                0.0,
                egui::Stroke::new(1.0, color),
                egui::StrokeKind::Inside,
            );
        }
        if !response.dragged() && !response.drag_stopped() {
            self.box_start = None;
        }
    }

    /// Debug: before the picture of the window is taken, drag with the
    /// left button from one place of the window to another, each given as
    /// `[x0, y0, x1, y1]` in points. With a fifth number that is not 0
    /// the button stays down; with a sixth that is not 0 it is the right
    /// button.
    pub fn with_drags(mut self, drags: &[Vec<f32>]) -> Self {
        let mut events = Vec::new();
        for drag in drags {
            let &[x0, y0, x1, y1, ..] = &drag[..] else {
                continue;
            };
            let (from, to) = (egui::pos2(x0, y0), egui::pos2(x1, y1));
            let which = if drag.get(5).is_some_and(|&right| right != 0.0) {
                egui::PointerButton::Secondary
            } else {
                egui::PointerButton::Primary
            };
            let button = |pos, pressed| egui::Event::PointerButton {
                pos,
                button: which,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            events.push(vec![egui::Event::PointerMoved(from)]);
            if from == to {
                // A click: down and up in one frame, however slowly the
                // frames come.
                events.push(vec![button(from, true), button(to, false)]);
                continue;
            }
            events.push(vec![button(from, true)]);
            for step in 1..=8 {
                events.push(vec![egui::Event::PointerMoved(
                    from + (to - from) * (step as f32 / 8.0),
                )]);
            }
            if drag.get(4).is_none_or(|&hold| hold == 0.0) {
                events.push(vec![button(to, false)]);
            }
        }
        events.reverse();
        self.pointer_script = events;
        self
    }

    /// Debug: after the drags, turn the wheel with the pointer at a place
    /// of the window, each given as `[x, y, notches]`, away from the user
    /// positive.
    pub fn with_wheels(mut self, wheels: &[Vec<f32>]) -> Self {
        let mut events = Vec::new();
        for wheel in wheels {
            let &[x, y, notches, ..] = &wheel[..] else {
                continue;
            };
            events.push(vec![egui::Event::PointerMoved(egui::pos2(x, y))]);
            events.push(vec![egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Line,
                delta: egui::vec2(0.0, notches),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Wheel,
                modifiers: egui::Modifiers::NONE,
            }]);
        }
        events.reverse();
        events.append(&mut self.pointer_script);
        self.pointer_script = events;
        self
    }

    /// Debug: once the window has drawn a few frames, save it and quit.
    fn capture_window(&mut self, ui: &egui::Ui) {
        let Some(capture) = &self.capture else { return };
        // Wait for a surface mesh that is still being generated.
        let busy = |d: &Document| d.is_generating() || d.is_filling() || d.is_layering();
        if self.volume_wanted
            || self.document.as_ref().is_some_and(busy)
            || !self.pointer_script.is_empty()
        {
            ui.ctx().request_repaint();
            return;
        }
        self.frames += 1;
        if self.frames == 5 {
            let (path, done) = (capture.path.clone(), capture.done.clone());
            ui.ctx().request_screenshot(move |image| {
                let [width, height] = image.size;
                if let Err(e) = write_png(&path, width as u32, height as u32, image.as_raw()) {
                    eprintln!("error: {}: {e}", path.display());
                }
                done.store(true, Ordering::Relaxed);
            });
        }
        if capture.done.load(Ordering::Relaxed) {
            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
        }
        ui.ctx().request_repaint();
    }
}

/// Debug request to save a picture of the window.
struct Capture {
    path: PathBuf,
    /// Set once the picture has been written.
    done: Arc<AtomicBool>,
}

#[cfg(target_arch = "wasm32")]
impl App {
    /// Open or import the files that the user picked in the page, and
    /// download what was written to be saved or exported.
    fn take_from_page(&mut self) {
        let (imported, opened): (Vec<_>, Vec<_>) = crate::web::picked()
            .into_iter()
            .partition(|(import, _)| *import);
        for (_, path) in opened {
            self.open(&path);
        }
        let imported: Vec<PathBuf> = imported.into_iter().map(|(_, path)| path).collect();
        if !imported.is_empty() {
            self.take_files(&imported);
        }
        crate::web::download_written();
    }
}

impl eframe::App for App {
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        let time = raw_input.time.unwrap_or_else(|| ctx.input(|i| i.time));
        let events = std::mem::take(&mut raw_input.events);
        raw_input.events = self.fingers.follow(events, time, &self.scrolls);
        if self.fingers.pointing() {
            self.use_touch_screen(ctx);
        }
        if self.fingers.waiting() {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
        // Debug: the pointer does what it was told, once what is being
        // made is there and the window has drawn a few frames.
        let busy = |d: &Document| d.is_generating() || d.is_filling() || d.is_layering();
        if self.pointer_script.is_empty()
            || self.volume_wanted
            || self.document.as_ref().is_some_and(busy)
        {
            return;
        }
        self.frames += 1;
        if self.frames > 5 {
            raw_input
                .events
                .extend(self.pointer_script.pop().into_iter().flatten());
            if self.pointer_script.is_empty() {
                self.frames = 0;
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        #[cfg(target_arch = "wasm32")]
        self.take_from_page();
        // A surface mesh generated in the background arrives here.
        if let Some(document) = &mut self.document {
            if let Some(outcome) = document.poll_surface() {
                if let Some(ai) = &mut self.ai {
                    ai.surface_came(&outcome);
                }
                match outcome {
                    Ok(()) => {
                        self.show_surface = true;
                        self.surface_hidden = false;
                        let faces = (document.generated.as_ref()).map(|g| g.check.faces());
                        self.message = match faces {
                            Some(f) if f.quads > 0 => format!(
                                "Generated a surface mesh of {}: {} and {}",
                                count(f.total(), "face"),
                                count(f.triangles, "triangle"),
                                count(f.quads, "quadrilateral")
                            ),
                            Some(f) => format!(
                                "Generated a surface mesh of {}",
                                count(f.triangles, "triangle")
                            ),
                            None => "Generated a surface mesh".to_string(),
                        };
                        self.messages.settle("Surface mesh failed");
                    }
                    Err(e) => {
                        let known = !crate::messages::grid_obstacles(document).is_empty();
                        self.message = surface_failed(&mut self.messages, e, known);
                    }
                }
            }
            if self.volume_wanted && document.generated.is_some() && !document.is_generating() {
                self.volume_wanted = false;
                if let Err(e) = document.start_volume() {
                    self.message = self.messages.fail("Volume mesh failed", e);
                }
            }
            // What the mesh was like before it is improved, to tell the
            // difference.
            let improving = document.is_improving();
            let before = document.volume.as_ref().map(|v| v.check.min_dihedral_deg);
            if let Some(outcome) = document.poll_volume() {
                if let Some(ai) = &mut self.ai {
                    ai.volume_came(&outcome);
                }
                match outcome {
                    Ok(()) if improving => {
                        self.show_volume = true;
                        let after = document.volume.as_ref().map(|v| v.check.min_dihedral_deg);
                        self.message = match (before, after) {
                            (Some(before), Some(after)) => format!(
                                "Improved the volume mesh: min dihedral angle {}° before, {}° now",
                                number(before),
                                number(after)
                            ),
                            _ => "Improved the volume mesh".into(),
                        };
                        self.messages.settle("Could not improve the volume mesh");
                    }
                    Err(e) if improving => {
                        self.message = self.messages.fail("Could not improve the volume mesh", e)
                    }
                    Ok(()) => {
                        // The surface mesh stays as it is shown: its
                        // patches are picked with the volume mesh too.
                        self.show_volume = true;
                        let cells = document.volume.as_ref().map_or(0, |v| v.check.cells);
                        self.message =
                            format!("Generated a volume mesh of {}", count(cells, "cell"));
                        self.messages.settle("Volume mesh failed");
                    }
                    Err(e) => self.message = self.messages.fail("Volume mesh failed", e),
                }
            }
            document.keep_layers_side();
            document.poll_layers();
            if document.is_layering() {
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(30));
            }
            if document.is_generating() || document.is_filling() {
                ui.ctx()
                    .request_repaint_after(std::time::Duration::from_millis(100));
            }
            if document.generated.is_none() {
                self.show_surface = false;
            }
            if document.volume.is_none() {
                self.show_volume = false;
            }
        }
        // What AI clients asked for is done here, between two frames, as
        // what the person at the window asks for is done below.
        self.serve_ai(ui.ctx());
        self.shortcuts(ui);
        // The ridge list sets this again while the pointer is over a row.
        if self.tool == Tool::Select {
            self.hovered = None;
        }
        let size = ui.ctx().content_rect().size();
        let arrangement = Arrangement::of(size, cfg!(target_arch = "wasm32"));
        self.small = arrangement != Arrangement::Wide;
        if size.x != self.full_size.x || size.y > self.full_size.y {
            self.full_size = size;
        }
        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.add_space(2.0);
            match arrangement {
                Arrangement::Wide => self.toolbar(ui),
                Arrangement::Tall => self.small_toolbar(ui, true),
                Arrangement::Flat => self.small_toolbar(ui, false),
            }
            ui.add_space(2.0);
        });
        // The warnings are found again every frame, so that each goes when
        // what it tells of is put right.
        let meshing = matches!(self.mode, Mode::Surface | Mode::Volume);
        let warnings = self.document.as_ref().map_or_else(Vec::new, |document| {
            crate::messages::warnings(document, meshing)
        });
        let mut asked = None;
        // The rows that point at a patch say so again while they are drawn.
        self.hover_patch = None;
        self.scrolls.clear();
        if arrangement == Arrangement::Wide {
            asked = self.side_panels(ui, &warnings);
        } else {
            // While something is typed, its panel needs the room.
            let typing = ui.ctx().egui_wants_keyboard_input() && size.y < self.full_size.y - 100.0;
            if !typing {
                egui::Panel::bottom("small bottom").show(ui, |ui| {
                    ui.add_space(2.0);
                    if arrangement == Arrangement::Flat {
                        let line = egui::vec2(ui.available_width(), 34.0);
                        ui.allocate_ui(line, |ui| self.small_bottom(ui, warnings.len(), false));
                    } else {
                        self.small_bottom(ui, warnings.len(), true);
                    }
                    ui.add_space(4.0);
                });
            }
            if let Some(sheet) = self.sheet {
                // The same height with and without the keyboard of the
                // screen, as far as there is room.
                let flat = arrangement == Arrangement::Flat;
                let (wanted, room) = if flat {
                    let usual = (0.45 * size.x).clamp(280.0, 360.0);
                    (self.sheet_width.unwrap_or(usual), ui.available_width())
                } else {
                    let usual = 0.38 * self.full_size.y;
                    (self.sheet_height.unwrap_or(usual), ui.available_height())
                };
                let room = room - GRIP;
                let now = arrangement.sheet_size(wanted, room);
                let (panel, grip) = if flat {
                    (
                        egui::Panel::right("sheet beside"),
                        egui::Panel::right("sheet grip beside"),
                    )
                } else {
                    (
                        egui::Panel::bottom("sheet under"),
                        egui::Panel::bottom("sheet grip under"),
                    )
                };
                let shown = panel
                    .exact_size(now)
                    .resizable(false)
                    .show(ui, |ui| self.sheet_ui(ui, sheet, &warnings));
                // The grip is no place that scrolls: a finger on it drags
                // at once, up and down too.
                self.scrolls.push(shown.response.rect);
                asked = shown.inner;
                let pulled = grip
                    .exact_size(GRIP)
                    .resizable(false)
                    .show_separator_line(false)
                    .frame(egui::Frame::NONE.fill(ui.visuals().panel_fill))
                    .show(ui, |ui| sheet_grip(ui, flat))
                    .inner;
                if let Some(pulled) = pulled {
                    let from = *self.sheet_dragged.get_or_insert(now);
                    let size = Some(arrangement.sheet_size(from + pulled, room));
                    if flat {
                        self.sheet_width = size;
                    } else {
                        self.sheet_height = size;
                    }
                } else {
                    self.sheet_dragged = None;
                }
            }
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.viewport(ui, frame));
        match asked {
            Some(Asked::Select(patch)) => self.select_patch(patch),
            Some(Asked::Fix(fix)) => self.fix(fix),
            Some(Asked::Show(places, seen)) => self.show_places(places, seen),
            None => {}
        }
        // A file that could not be opened: said where it cannot be
        // overlooked, as nothing else happened.
        if let Some((title, problem)) = &self.problem {
            let mut dismissed = false;
            egui::Area::new(egui::Id::unique("problem"))
                .order(egui::Order::Foreground)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, -80.0])
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.set_max_width((size.x - 40.0).min(560.0));
                        ui.label(egui::RichText::new(title).strong().size(16.0));
                        ui.add_space(4.0);
                        ui.colored_label(
                            ui.visuals().error_fg_color,
                            egui::RichText::new(problem).size(14.0),
                        );
                        ui.add_space(8.0);
                        if ui.button("OK").clicked() {
                            dismissed = true;
                        }
                    });
                });
            if dismissed || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.problem = None;
            }
        }
        self.view_bar(ui.ctx());
        self.tool_strip(ui.ctx());
        self.export_ui(ui);
        self.help_ui(ui);
        self.capture_window(ui);
    }
}

/// The setting of patches that puts the points of the surface mesh on a
/// smooth surface, as the window names it.
const FIT_SURFACE: &str = "Fit to a smooth surface";

/// Help › Check for updates: asking, or what it found.
enum UpdateCheck {
    Asking(std::sync::mpsc::Receiver<crate::update::Found>),
    Found(crate::update::Found),
}

/// What File › Export writes.
enum ExportTarget {
    /// A part, by its place in the list and its name.
    Part(usize, String),
    Surface,
    Volume,
}

/// A format that File › Export writes, with the way it is written where
/// a format has more than one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportFormat {
    VtkBinary,
    VtkText,
    Obj,
    Stl,
    /// A volume mesh in the native format of SU2.
    Su2,
    /// The boundary of a volume mesh, as OBJ with groups.
    BoundaryObj,
    /// A volume mesh as the polyMesh of a case of OpenFOAM: a folder.
    OpenFoam,
}

impl ExportFormat {
    fn label(self) -> &'static str {
        match self {
            ExportFormat::VtkBinary => "VTK, binary (.vtk)",
            ExportFormat::VtkText => "VTK, text (.vtk)",
            ExportFormat::Obj => "OBJ (.obj)",
            ExportFormat::Stl => "STL (.stl)",
            ExportFormat::Su2 => "SU2 (.su2)",
            ExportFormat::BoundaryObj => "Boundary faces, OBJ (.obj)",
            ExportFormat::OpenFoam => "OpenFOAM (constant/polyMesh)",
        }
    }

    fn hint(self) -> &'static str {
        match self {
            ExportFormat::VtkBinary => "With the quality of the faces or cells. Small.",
            ExportFormat::VtkText => {
                "With the quality of the faces or cells. The numbers are written as text, \
                 which is easy to read but large."
            }
            ExportFormat::Obj => "The points and the faces.",
            ExportFormat::Stl => "Triangles only: a quadrilateral is written as two.",
            ExportFormat::Su2 => {
                "The cells, and the boundary as markers: one for every part, named as \
                 the part, and one for every face of the outer box (xmin, xmax, ymin, \
                 ymax, zmin, zmax)."
            }
            ExportFormat::BoundaryObj => {
                "The faces of the boundary without the cells, in groups: one for every \
                 part, named as the part, and one for every face of the outer box (xmin, \
                 xmax, ymin, ymax, zmin, zmax)."
            }
            ExportFormat::OpenFoam => {
                "The files points, faces, owner, neighbour and boundary, written into \
                 constant/polyMesh of the folder of a case, which is asked for. The boundary \
                 is in patches named as for SU2, each of the type patch."
            }
        }
    }

    fn extension(self) -> &'static str {
        match self {
            ExportFormat::VtkBinary | ExportFormat::VtkText => "vtk",
            ExportFormat::Obj | ExportFormat::BoundaryObj => "obj",
            ExportFormat::Stl => "stl",
            ExportFormat::Su2 => "su2",
            ExportFormat::OpenFoam => "",
        }
    }

    /// How the numbers of a .vtk file are written.
    fn encoding(self) -> VtkEncoding {
        match self {
            ExportFormat::VtkText => VtkEncoding::Ascii,
            _ => VtkEncoding::Binary,
        }
    }
}

impl ExportTarget {
    /// The formats it can be written in.
    fn formats(&self) -> &'static [ExportFormat] {
        match self {
            ExportTarget::Part(..) | ExportTarget::Surface => &[
                ExportFormat::VtkBinary,
                ExportFormat::VtkText,
                ExportFormat::Obj,
                ExportFormat::Stl,
            ],
            // A folder cannot be downloaded from a page.
            #[cfg(target_arch = "wasm32")]
            ExportTarget::Volume => &[
                ExportFormat::VtkBinary,
                ExportFormat::VtkText,
                ExportFormat::Su2,
                ExportFormat::BoundaryObj,
            ],
            #[cfg(not(target_arch = "wasm32"))]
            ExportTarget::Volume => &[
                ExportFormat::VtkBinary,
                ExportFormat::VtkText,
                ExportFormat::Su2,
                ExportFormat::OpenFoam,
                ExportFormat::BoundaryObj,
            ],
        }
    }

    /// As the menu names it.
    fn name(&self) -> &str {
        match self {
            ExportTarget::Part(_, name) => name,
            ExportTarget::Surface => "the surface mesh",
            ExportTarget::Volume => "the volume mesh",
        }
    }
}

/// A field of a length or a ratio, which shows its value as every number
/// of the window is written (see [`crate::words::number`]).
/// The outer box in the Volume step, under Cubes inside: whether there is
/// one, its corners and the size of its largest cubes. Returns what went
/// wrong, if a change was refused.
fn outer_box_ui(ui: &mut egui::Ui, document: &mut Document) -> Result<(), String> {
    let cubes = document.volume_cubes;
    let before = document.outer_box();
    let mut on = before.is_some();
    let mut settled = false;
    ui.add_enabled_ui(cubes, |ui| {
        ui.checkbox(&mut on, "Outer box")
            .on_hover_text(
                "End the mesh at a box that the cubes fill, with their faces as its \
                 boundary: no part is needed about the others, and no surface mesh is made \
                 on the box. The parts lie in it, and what is outside them is filled. A \
                 part cut at a face of the box, as at a plane of symmetry, stays open \
                 there: the box closes it. The view draws the box.",
            )
            .on_disabled_hover_text("An outer box is made of cubes: with Cubes inside.");
    });
    let mut outer = match (on, before) {
        (true, Some(outer)) => outer,
        (true, None) => return document.set_outer_box(Some(document.default_outer_box())),
        (false, Some(_)) => return document.set_outer_box(None),
        (false, None) => return Ok(()),
    };
    let speed = f64::from(document.scene.radius).max(1.0e-9) * 0.005;
    ui.add_enabled_ui(cubes, |ui| {
        ui.indent("outer box", |ui| {
            egui::Grid::new("outer box values")
                .num_columns(2)
                .min_col_width(PLACE_LABELS)
                .show(ui, |ui| {
                    for (label, corner) in [("Min", &mut outer.min), ("Max", &mut outer.max)] {
                        ui.label(label);
                        ui.horizontal(|ui| {
                            for (x, axis) in corner.iter_mut().zip(["x", "y", "z"]) {
                                ui.weak(axis);
                                let field = ui.add(number_field(x).speed(speed));
                                settled |= field.drag_stopped() || field.lost_focus();
                            }
                        });
                        ui.end_row();
                    }
                    ui.label("Size");
                    let step = (outer.size * 0.01).max(1.0e-9);
                    let cells = outer.cells();
                    let field = ui
                        .add(
                            number_field(&mut outer.size)
                                .speed(step)
                                .range(1.0e-9..=f64::INFINITY),
                        )
                        .on_hover_text(format!(
                            "The side of the largest cubes. The box is filled by {} by {} by \
                             {} of them: it ends where a whole number of them ends. Towards \
                             the parts the cubes are smaller, as Size gradient lets them.",
                            cells[0], cells[1], cells[2]
                        ));
                    settled |= field.drag_stopped() || field.lost_focus();
                    ui.end_row();
                });
        });
    });
    // A box turned inside out while its corners are dragged is not taken.
    let done = if Some(outer) != before && outer.check().is_ok() {
        document.set_outer_box(Some(outer))
    } else {
        Ok(())
    };
    if settled {
        document.end_drag();
    }
    done
}

/// The size regions in the Volume step: a list of them, each with its
/// shape and size to set, and a menu to add one. Returns what went wrong,
/// if a change was refused.
fn size_regions_ui(ui: &mut egui::Ui, document: &mut Document) -> Option<Result<String, String>> {
    let mut done = None;
    let mut settled = false;
    let speed = f64::from(document.scene.radius).max(1.0e-9) * 0.005;
    ui.horizontal(|ui| {
        ui.label("Size regions").on_hover_text(
            "Places where the volume mesh is finer: its edges are at most the size of a \
             region inside it, and that size plus Size gradient times the distance from it \
             outside. A region is no part: it has no faces in the mesh, and the surface mesh \
             is as without it. The view draws the regions as lines.",
        );
        ui.menu_button("Add", |ui| {
            let start = document.default_size_region();
            let shapes = [
                start.shape,
                RegionShape::Sphere {
                    center: [0.0; 3],
                    radius: 0.5,
                },
                RegionShape::Cylinder {
                    from: [-0.5, 0.0, 0.0],
                    to: [0.5, 0.0, 0.0],
                    radius: 0.5,
                },
            ];
            for shape in shapes {
                let name = match shape {
                    RegionShape::Box { .. } => "Box",
                    RegionShape::Sphere { .. } => "Sphere",
                    RegionShape::Cylinder { .. } => "Cylinder",
                };
                if ui.button(name).clicked() {
                    ui.close();
                    let region = SizeRegion { shape, ..start };
                    done = Some(document.add_size_region(region).map(|_| String::new()));
                }
            }
        });
    });
    let mut remove = None;
    for (at, before) in document.size_regions().to_vec().into_iter().enumerate() {
        let mut region = before;
        ui.group(|ui| {
            ui.horizontal(|ui| {
                let name = match region.shape {
                    RegionShape::Box { .. } => "Box",
                    RegionShape::Sphere { .. } => "Sphere",
                    RegionShape::Cylinder { .. } => "Cylinder",
                };
                ui.label(format!("{at} · {name}"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("Remove")
                        .on_hover_text("Remove the size region. Undo brings it back.")
                        .clicked()
                    {
                        remove = Some(at);
                    }
                });
            });
            egui::Grid::new(("size region", at))
                .num_columns(2)
                .min_col_width(PLACE_LABELS)
                .show(ui, |ui| {
                    let mut point = |ui: &mut egui::Ui, label: &str, v: &mut [f64; 3]| {
                        ui.label(label);
                        ui.horizontal(|ui| {
                            for (x, axis) in v.iter_mut().zip(["x", "y", "z"]) {
                                ui.weak(axis);
                                let field = ui.add(number_field(x).speed(speed));
                                settled |= field.drag_stopped() || field.lost_focus();
                            }
                        });
                        ui.end_row();
                    };
                    let mut radius_of = None;
                    match &mut region.shape {
                        RegionShape::Box { min, max } => {
                            point(ui, "Min", min);
                            point(ui, "Max", max);
                        }
                        RegionShape::Sphere { center, radius } => {
                            point(ui, "Center", center);
                            radius_of = Some(radius);
                        }
                        RegionShape::Cylinder { from, to, radius } => {
                            point(ui, "From", from);
                            point(ui, "To", to);
                            radius_of = Some(radius);
                        }
                    }
                    let mut length = |ui: &mut egui::Ui, label: &str, x: &mut f64, hint: &str| {
                        ui.label(label);
                        let step = (*x * 0.01).max(1.0e-9);
                        let field = ui
                            .add(number_field(x).speed(step).range(1.0e-9..=f64::INFINITY))
                            .on_hover_text(hint);
                        settled |= field.drag_stopped() || field.lost_focus();
                        ui.end_row();
                    };
                    if let Some(radius) = radius_of {
                        length(ui, "Radius", radius, "The radius of the region.");
                    }
                    length(
                        ui,
                        "Size",
                        &mut region.size,
                        "The largest edge length in the region. Cubes inside are of the largest \
                         size of cube that is not above it.",
                    );
                });
        });
        // A shape without an inside, as a box turned inside out while its
        // corners are dragged, is not taken.
        if region != before
            && region.check().is_ok()
            && let Err(e) = document.set_size_region(at, region)
        {
            done = Some(Err(e));
        }
    }
    if let Some(at) = remove {
        done = Some(document.remove_size_region(at).map(|_| String::new()));
    }
    if settled {
        document.end_drag();
    }
    done
}

fn number_field(value: &mut f64) -> egui::DragValue<'_> {
    egui::DragValue::new(value)
        .custom_formatter(|x, _| number(x))
        .max_decimals(6)
}

/// A number field that shows a dash instead of its value when `mixed`:
/// the things it stands for differ in it. Dragging or typing still sets
/// the value, for all of them.
fn dash(field: egui::DragValue<'_>, mixed: bool) -> egui::DragValue<'_> {
    if mixed {
        field.custom_formatter(|_, _| "—".to_string())
    } else {
        field
    }
}

/// Tell that generating the surface mesh failed, and return the line for
/// the status bar. Where the reason was `known` before, as a patch set to
/// a quad grid that cannot be one, the warning of Messages tells it and
/// goes once it is put right: no error is kept besides it, which would
/// stay after that.
fn surface_failed(messages: &mut Messages, error: String, known: bool) -> String {
    const FAILED: &str = "Surface mesh failed";
    if known {
        messages.settle(FAILED);
        "Surface mesh failed: a patch set to a quad grid cannot be one (see Messages)".into()
    } else {
        messages.fail(FAILED, error)
    }
}

/// The state of the surface mesh, as its dots tell it: in the bar of the
/// steps, in the outliner and beside its Result.
fn surface_state(document: &Document) -> MeshState {
    match (&document.generated, document.is_generating()) {
        (_, true) => MeshState::Generating,
        (None, false) => MeshState::None,
        (Some(generated), false) => {
            mesh_state(generated.check.required_hold(), document.surface_is_stale())
        }
    }
}

/// The state of the volume mesh, as [`surface_state`] tells it.
fn volume_state(document: &Document) -> MeshState {
    match (&document.volume, document.is_filling()) {
        (_, true) => MeshState::Generating,
        (None, false) => MeshState::None,
        (Some(volume), false) => {
            mesh_state(volume.check.required_hold(), document.volume_is_stale())
        }
    }
}

/// The state of a mesh that is there: red where the required properties
/// do not hold, even while it is out of date, as its Result tells.
fn mesh_state(required_hold: bool, stale: bool) -> MeshState {
    match (required_hold, stale) {
        (false, _) => MeshState::Fails,
        (true, true) => MeshState::OutOfDate,
        (true, false) => MeshState::UpToDate,
    }
}

/// The state of the volume layers, as the dot of their row in
/// the outliner tells it, and the note under the row.
fn layers_state(document: &Document) -> (MeshState, String) {
    let set = (0..document.graph.patches.len())
        .filter(|&patch| document.patch_layers(patch).is_some())
        .count();
    if set == 0 {
        return (MeshState::None, "none set".into());
    }
    if document.is_layering() {
        return (MeshState::Generating, "being made…".into());
    }
    let waiting = format!(
        "set on {}; made once the surface mesh is up to date",
        count(set, "patch")
    );
    if document.generated.is_none() {
        return (MeshState::None, waiting);
    }
    if document.surface_is_stale() {
        return (MeshState::OutOfDate, waiting);
    }
    match &document.layers {
        _ if document.layers_problem.is_some() => {
            (MeshState::Fails, "cannot be made: see Messages".into())
        }
        Some(layers) => {
            let made = format!(
                "{}, {}",
                count(layers.layers.prisms.len(), "prism"),
                count(layers.layers.hexahedra.len(), "hexahedron")
            );
            if layers.defects.is_empty() {
                (MeshState::UpToDate, made)
            } else {
                (MeshState::Fails, format!("{made}; cannot be made as set"))
            }
        }
        None => (MeshState::Generating, "being made…".into()),
    }
}

/// What the dot of the volume layers tells, when pointed at.
fn layers_hint(state: MeshState) -> &'static str {
    match state {
        MeshState::None => {
            "No layers yet: none are set, or the surface mesh they stand on is not \
             generated yet."
        }
        MeshState::Generating => "Being made.",
        MeshState::UpToDate => {
            "Green: made as they are set, on the surface mesh as it is now. Their quality \
             is told by the numbers in the Volume step."
        }
        MeshState::OutOfDate => {
            "The surface mesh they stand on is out of date: they are made again once it is \
             generated."
        }
        MeshState::Fails => {
            "Red: they cannot be made as they are set; Messages tells where, and what can \
             be done about it."
        }
    }
}

/// The note under a row of the outliner, past its eye and its icon: cut
/// short where it does not fit.
fn outliner_note(ui: &mut egui::Ui, note: &str) {
    ui.horizontal(|ui| {
        ui.add_space(50.0);
        let color = ui.visuals().text_color().gamma_multiply(0.7);
        ui.add(egui::Label::new(egui::RichText::new(note).size(12.0).color(color)).wrap())
            .on_hover_text(note);
    });
}

/// A row of a Result: what is measured, its value and, for a required
/// property, whether it holds and where to look where it does not.
struct ResultRow {
    name: &'static str,
    value: String,
    fails: bool,
    /// Where the property does not hold, where that is known.
    places: Vec<[f64; 3]>,
    /// What the row tells, when its name is pointed at.
    about: Option<&'static str>,
}

impl ResultRow {
    fn about(self, about: &'static str) -> Self {
        ResultRow {
            about: Some(about),
            ..self
        }
    }
}

/// The line a Result is folded to: the dot of its state, what it tells
/// when pointed at, and the summary, or `failing` in red when the state
/// is that it fails.
struct ResultHead {
    summary: String,
    state: MeshState,
    failing: &'static str,
    hint: &'static str,
}

impl ResultHead {
    /// The line of the Result of a mesh.
    fn of_mesh(summary: String, state: MeshState) -> Self {
        ResultHead {
            summary,
            state,
            failing: "required properties do not hold",
            hint: state.hint(),
        }
    }
}

/// A row of a measurement.
fn measured(name: &'static str, value: String) -> ResultRow {
    ResultRow {
        name,
        value,
        fails: false,
        places: Vec::new(),
        about: None,
    }
}

/// A row of a required property, which fails unless `holds`.
fn required(name: &'static str, value: String, holds: bool, places: Vec<[f64; 3]>) -> ResultRow {
    ResultRow {
        name,
        value,
        fails: !holds,
        places,
        about: None,
    }
}

/// The result of a generation. It is folded to one line, which tells in a
/// dot whether the mesh is as it has to be, and `summary`; unfolded, it
/// has the measurements in groups of rows under a heading each. Groups
/// without rows are left out. A required property that does not hold is
/// red, with Show where it is known where; a mesh without the required
/// properties is shown unfolded. Copy copies the whole as text. Returns
/// the places that a Show asks to mark.
fn result_box(
    ui: &mut egui::Ui,
    id: &str,
    groups: &[(&str, Vec<ResultRow>)],
    head: &ResultHead,
    marked: Option<&Vec<[f64; 3]>>,
) -> Option<Vec<[f64; 3]>> {
    let (summary, state) = (&head.summary, head.state);
    let width = groups
        .iter()
        .flat_map(|(_, rows)| rows.iter().map(|row| row.name.len()))
        .max()
        .unwrap_or(0);
    let mut text = String::new();
    for (heading, rows) in groups.iter().filter(|(_, rows)| !rows.is_empty()) {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&format!("{heading}\n"));
        for row in rows {
            text.push_str(&format!("  {:<width$}  {}\n", row.name, row.value));
        }
    }
    let text = text.trim_end().to_string();
    ui.separator();
    let folded = ui.make_persistent_id((id, "unfolded"));
    let mut fold =
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), folded, false);
    if state == MeshState::Fails {
        fold.set_open(true);
    }
    let red = ui.visuals().error_fg_color;
    ui.horizontal(|ui| {
        fold.show_toggle_button(ui, egui::collapsing_header::paint_default_icon);
        let title = ui
            .add(
                egui::Label::new(egui::RichText::new("Result").strong())
                    .sense(egui::Sense::click()),
            )
            .on_hover_text("Show the measurements, or fold them away.");
        if title.clicked() {
            fold.toggle(ui);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button("Copy")
                .on_hover_text("Copy the result as text.")
                .clicked()
            {
                ui.ctx().copy_text(text.clone());
            }
            // The summary takes the space that is left and is cut short
            // if needed.
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                state_dot(ui, state).on_hover_text(head.hint);
                let summary = match state {
                    MeshState::OutOfDate => {
                        egui::RichText::new(format!("out of date · {summary}")).weak()
                    }
                    MeshState::Fails => egui::RichText::new(head.failing).color(red),
                    _ => egui::RichText::new(summary).weak(),
                };
                ui.add(egui::Label::new(summary).truncate());
            });
        });
    });
    let mut show = None;
    fold.show_body_unindented(ui, |ui| {
        let mono = egui::TextStyle::Monospace;
        for (k, (heading, rows)) in groups
            .iter()
            .filter(|(_, rows)| !rows.is_empty())
            .enumerate()
        {
            ui.label(egui::RichText::new(*heading).strong());
            egui::Grid::new((id, "rows", k))
                .num_columns(3)
                .spacing([10.0, 2.0])
                .show(ui, |ui| {
                    for row in rows {
                        ui.add_space(4.0);
                        let name = ui.label(
                            egui::RichText::new(row.name)
                                .text_style(mono.clone())
                                .weak(),
                        );
                        if let Some(about) = row.about {
                            name.on_hover_text(about);
                        }
                        let value = egui::RichText::new(&row.value).text_style(mono.clone());
                        if row.fails {
                            ui.label(value.color(red).strong());
                        } else {
                            ui.label(value);
                        }
                        if row.fails && !row.places.is_empty() {
                            let shown = marked == Some(&row.places);
                            if ui
                                .small_button(if shown { "Hide" } else { "Show" })
                                .on_hover_text(format!(
                                    "Mark where this does not hold in the view, and turn the \
                                     view to it: {}.",
                                    places_told(&row.places)
                                ))
                                .clicked()
                            {
                                show = Some(row.places.clone());
                            }
                        }
                        ui.end_row();
                    }
                });
        }
    });
    show
}

/// Places in words: the first of them, and how many there are.
fn places_told(places: &[[f64; 3]]) -> String {
    match places {
        [] => "nowhere".into(),
        [one] => format!("at {}", crate::words::position(*one)),
        [first, ..] => format!(
            "{} places, the first at {}",
            places.len(),
            crate::words::position(*first)
        ),
    }
}

/// A checkbox of a setting that matters much, its name in strong letters.
/// With nothing to set it for (`enabled` false) it is grayed, the name with
/// the box, as other controls that cannot be used are.
fn key_checkbox(
    ui: &mut egui::Ui,
    on: &mut bool,
    mixed: bool,
    name: &str,
    enabled: bool,
) -> egui::Response {
    let name = egui::RichText::new(name).strong();
    ui.add_enabled(enabled, egui::Checkbox::new(on, name).indeterminate(mixed))
}

/// The selected ridges that exist among `count` ridges, ascending.
fn existing(selected: &BTreeSet<usize>, count: usize) -> Vec<usize> {
    selected
        .iter()
        .copied()
        .filter(|&ridge| ridge < count)
        .collect()
}

/// Extensions of files, in lower and upper case, for the file dialogs.
fn both_cases(extensions: &[&str]) -> Vec<String> {
    extensions
        .iter()
        .flat_map(|e| [e.to_string(), e.to_uppercase()])
        .collect()
}

/// These extensions as the file dialogs list them: ".stl, .obj, .vtk".
fn names(extensions: &[&str]) -> String {
    let names: Vec<String> = extensions.iter().map(|e| format!(".{e}")).collect();
    names.join(", ")
}

/// In a browser the file is downloaded under the name it is given here.
#[cfg(target_arch = "wasm32")]
fn export_dialog(_title: &str, name: &str, format: ExportFormat) -> Option<PathBuf> {
    crate::web::save_as(Path::new(&format!("{name}.{}", format.extension())))
}

/// Ask where to write a file of `format`. The file gets the extension of
/// the format, which is what tells the format when it is written.
#[cfg(not(target_arch = "wasm32"))]
fn export_dialog(title: &str, name: &str, format: ExportFormat) -> Option<PathBuf> {
    if format == ExportFormat::OpenFoam {
        // The folder of the case.
        return rfd::FileDialog::new()
            .set_title(format!("{title}: the folder of the OpenFOAM case"))
            .pick_folder();
    }
    let extension = format.extension();
    let path = rfd::FileDialog::new()
        .set_title(title)
        .add_filter(format.label(), &both_cases(&[extension]))
        .set_file_name(format!("{name}.{extension}"))
        .save_file()?;
    let fits = path
        .extension()
        .is_some_and(|given| given.eq_ignore_ascii_case(extension));
    Some(if fits {
        path
    } else {
        let mut with = path.into_os_string();
        with.push(format!(".{extension}"));
        PathBuf::from(with)
    })
}

/// Ask where to save the project; `default` is offered.
#[cfg(not(target_arch = "wasm32"))]
fn save_dialog(default: &Path) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new()
        .set_title("Save the project")
        .add_filter("PenguinMesh project (.pmesh.json)", &["json"]);
    if let Some(folder) = default.parent().filter(|f| !f.as_os_str().is_empty()) {
        dialog = dialog.set_directory(folder);
    }
    if let Some(name) = default.file_name() {
        dialog = dialog.set_file_name(name.to_string_lossy());
    }
    dialog.save_file().map(with_project_extension)
}

/// In a browser the project is downloaded under the name of `default`.
#[cfg(target_arch = "wasm32")]
fn save_dialog(default: &Path) -> Option<PathBuf> {
    crate::web::save_as(default).map(with_project_extension)
}

/// `path`, ending in .pmesh.json: a file dialog may leave the ending off.
fn with_project_extension(path: PathBuf) -> PathBuf {
    if is_project_path(&path) {
        return path;
    }
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        name = path.file_stem().unwrap_or_default().to_os_string();
    }
    name.push(PROJECT_EXTENSION);
    path.with_file_name(name)
}

/// The last part of a path, for short messages.
fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Show a render target as an egui texture, reusing the texture id if there is one.
fn show_target(
    render_state: &egui_wgpu::RenderState,
    target: &Target,
    texture: &mut Option<egui::TextureId>,
) {
    let mut renderer = render_state.renderer.write();
    let filter = wgpu::FilterMode::Linear;
    match *texture {
        Some(id) => renderer.update_egui_texture_from_wgpu_texture(
            &render_state.device,
            &target.resolved_view,
            filter,
            id,
        ),
        None => {
            *texture = Some(renderer.register_native_texture(
                &render_state.device,
                &target.resolved_view,
                filter,
            ));
        }
    }
}

/// What a click on `target` adds to the line being drawn, found by `cost`;
/// empty when it cannot be reached.
fn preview(
    document: &mut Document,
    stroke: &Stroke,
    target: PointOrEdge,
    cost: PathCost,
) -> Vec<u32> {
    let end = stroke.last();
    addition(stroke.points(), target, |to| document.path(end?, to, cost)).unwrap_or_default()
}

/// Marks drawn over the scene: the selected ridges, and for the draw tool
/// the line laid so far with its clicked points, the point or edge under
/// the pointer, and the path a click would add.
fn draw_marks(
    document: &Document,
    selected: &BTreeSet<usize>,
    stroke: &Stroke,
    preview: &[u32],
    hovered: Option<PointOrEdge>,
    fewer: &[[f64; 3]],
    layers: Option<&GeneratedLayers>,
) -> (Vec<LineInstance>, Vec<PointInstance>) {
    let local = |point: u32| {
        document
            .scene
            .to_local(document.mesh().points[point as usize])
            .to_array()
    };
    let points = stroke
        .clicked()
        .chain(hovered.into_iter().flat_map(PointOrEdge::points))
        .map(|point| PointInstance {
            position: local(point),
            kind: PointInstance::MARKER,
        })
        .chain(
            fewer
                .iter()
                .chain(layers.iter().flat_map(|layers| &layers.defect_points))
                .map(|&p| PointInstance {
                    position: document.scene.to_local(p).to_array(),
                    kind: PointInstance::MARKER,
                }),
        )
        .collect();
    let line = |segment: &[u32], ridge: f32| LineInstance {
        a: local(segment[0]),
        b: local(segment[1]),
        ridge,
    };
    // A hovered edge is drawn like the preview even when the preview is
    // empty because the edge cannot be reached from the line.
    let edge = match hovered {
        Some(PointOrEdge::Edge { near, far }) => Some([near, far]),
        _ => None,
    };
    // The ridges linked to the selected ones, which change with them.
    let linked: BTreeSet<usize> = (selected.iter())
        .filter(|&&id| id < document.graph.ridges.len())
        .flat_map(|&id| document.linked_ridges(id))
        .filter(|id| !selected.contains(id))
        .collect();
    let lines = selected
        .iter()
        .filter_map(|&id| document.graph.ridges.get(id))
        .flat_map(|ridge| ridge.points.windows(2))
        .map(|segment| line(segment, LineInstance::SELECTED))
        .chain(
            (linked.iter())
                .flat_map(|&id| document.graph.ridges[id].points.windows(2))
                .map(|segment| line(segment, LineInstance::LINKED)),
        )
        .chain(
            stroke
                .points()
                .windows(2)
                .chain(preview.windows(2))
                .chain(edge.as_ref().map(|edge| edge.as_slice()))
                .map(|segment| line(segment, LineInstance::PREVIEW)),
        )
        // Where the volume layers cannot be made as set.
        .chain(
            layers
                .iter()
                .flat_map(|layers| &layers.defect_lines)
                .map(|&[a, b]| LineInstance {
                    a: document.scene.to_local(a).to_array(),
                    b: document.scene.to_local(b).to_array(),
                    ridge: LineInstance::DEFECT,
                }),
        )
        .collect();
    (lines, points)
}

/// The volume layers, if the 3D view shows them: in the
/// Volume step, on the surface mesh.
fn layers_shown(mode: Mode, picture: Picture, document: &Document) -> Option<&GeneratedLayers> {
    (mode == Mode::Volume && picture == Picture::SurfaceMesh)
        .then_some(document.layers.as_ref())
        .flatten()
}

/// The grid points where fewer layers were made than set (theory: layers
/// 5.2, L5).
fn fewer_places(generated: &Generated) -> Vec<[f64; 3]> {
    generated
        .surface
        .layers
        .sides
        .iter()
        .flat_map(|side| side.fewer.iter().copied())
        .collect()
}

/// The camera turned to places of a scene, looking the way it looks:
/// they fill the view, but no closer than a twentieth of the scene.
fn turned_to(camera: &Camera, scene: &crate::scene::Scene, places: &[[f64; 3]]) -> Camera {
    let local: Vec<glam::Vec3> = places.iter().map(|&p| scene.to_local(p)).collect();
    let (low, high) = local.iter().fold(
        (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN)),
        |(low, high), &p| (low.min(p), high.max(p)),
    );
    let radius = (0.5 * (high - low).length()).max(0.05 * scene.radius);
    let mut turned = Camera::fit_to(
        scene.radius,
        scene.origin,
        scene.origin + (0.5 * (low + high)).as_dvec3(),
        radius,
    );
    turned.turn_as(camera);
    turned
}

/// The selected patches, in increasing order, of the triangles that stand
/// for them.
/// The width the outliner opens with, and the least it can be dragged to:
/// every row in it fits, wrapped where it is long.
const OUTLINER_WIDTH: f32 = 250.0;

/// The same for the panel of the step, on the right.
const STEP_WIDTH: f32 = 320.0;

/// How thick the grip between the 3D view and the panel of a small window
/// is: enough for a finger.
const GRIP: f32 = 24.0;

/// The grip between the 3D view and the panel of a small window, which is
/// `beside` the view or under it. While it is dragged: how much larger the
/// panel is to be than when the drag began.
fn sheet_grip(ui: &mut egui::Ui, beside: bool) -> Option<f32> {
    let (rect, response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::drag());
    let (bar, cursor) = if beside {
        (egui::vec2(5.0, 44.0), egui::CursorIcon::ResizeHorizontal)
    } else {
        (egui::vec2(44.0, 5.0), egui::CursorIcon::ResizeVertical)
    };
    let color = ui.style().interact(&response).fg_stroke.color;
    let color = color.gamma_multiply(if response.dragged() { 1.0 } else { 0.6 });
    let bar = egui::Rect::from_center_size(rect.center(), bar);
    ui.painter().rect_filled(bar, 2.5, color);
    let edge = ui.visuals().widgets.noninteractive.bg_stroke;
    if beside {
        ui.painter().vline(rect.left(), rect.y_range(), edge);
    } else {
        ui.painter().hline(rect.x_range(), rect.top(), edge);
    }
    let response = response.on_hover_and_drag_cursor(cursor);
    if !response.dragged() {
        return None;
    }
    let way = response.total_drag_delta()?;
    Some(if beside { -way.x } else { -way.y })
}

/// Lays out what a side panel holds within the width the panel has now,
/// so that nothing in it makes the panel wider: the panel is as wide as
/// the user drags it, and a row too long for it is cut at its edge.
fn within_width<R>(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let rect = ui.available_rect_before_wrap();
    let mut inner = ui.new_child(egui::UiBuilder::new().max_rect(rect).layout(*ui.layout()));
    inner.shrink_clip_rect(rect);
    let out = add_contents(&mut inner);
    let bottom = inner.min_rect().max.y.clamp(rect.min.y, rect.max.y);
    ui.advance_cursor_after_rect(egui::Rect::from_min_max(
        rect.min,
        egui::pos2(rect.max.x, bottom),
    ));
    out
}

fn patches_of(graph: &RidgeGraph, triangles: &BTreeSet<u32>) -> BTreeSet<usize> {
    triangles
        .iter()
        .filter_map(|&t| graph.triangle_patch.get(t as usize))
        .map(|&p| p as usize)
        .collect()
}

/// Whether the 3D view draws the lines of the ridges in a step: in the
/// Ridges step, which works on them. The Geometry step shows the parts
/// alone, and the steps after it the meshes.
fn ridges_drawn(mode: Mode) -> bool {
    mode == Mode::Ridges
}

/// Whether the 3D view draws the corners and the grid points of the
/// ridges in a step: in the Ridges step, and in the Surface step, where
/// the surface mesh has them as its points.
fn grid_points_drawn(mode: Mode) -> bool {
    matches!(mode, Mode::Ridges | Mode::Surface)
}

/// The selected connected faces, given as in [`App::faces`], as triangles
/// of the assembled surface.
fn selected_faces(document: &Document, faces: &BTreeSet<(usize, u32)>) -> Vec<u32> {
    let seeds: Vec<u32> = faces
        .iter()
        .filter_map(|&(part, t)| document.triangle_in_parts(part, t))
        .map(|t| t as u32)
        .collect();
    if seeds.is_empty() {
        return Vec::new();
    }
    connected_faces(document.mesh(), &seeds)
}

/// The middle of the box around `points` and the radius of a sphere
/// around it that holds them; `None` for no points.
fn bounding_sphere(mut points: impl Iterator<Item = [f64; 3]>) -> Option<([f64; 3], f64)> {
    let first = points.next()?;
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

/// The patches that hold some of `faces`, triangles of the assembled
/// surface.
fn patches_of_faces(document: &Document, faces: &[u32]) -> BTreeSet<usize> {
    faces
        .iter()
        .filter_map(|&t| document.graph.triangle_patch.get(t as usize))
        .map(|&p| p as usize)
        .collect()
}

/// The part whose volume layers are the first thing seen under the
/// pointer, where the layers can be picked: a click there selects them,
/// and not the patch under them. `on_surface`: the surface mesh is drawn
/// with them; `pickable`: its patches can be picked, and are in front of
/// the layers where they are nearer.
fn layers_under(
    document: &Document,
    pointer: &Pointer,
    on_surface: bool,
    pickable: bool,
) -> Option<String> {
    let surface = (on_surface && pickable)
        .then(|| pick_distance(document.mesh(), pointer))
        .flatten();
    let (from, ray) = pointer.camera.ray(pointer.position, pointer.view_size);
    document
        .pick_layers(from, ray, on_surface)
        .filter(|&(_, along)| surface.is_none_or(|s| f64::from(along) < s))
        .map(|(name, _)| name.to_string())
}

/// The triangle that stands for a patch: its first one.
fn triangle_of(graph: &RidgeGraph, patch: usize) -> Option<u32> {
    graph.patches.get(patch)?.triangles.first().copied()
}

/// The selection after a click on `clicked` in a list shown in `order`,
/// and the new anchor: Ctrl adds the item or takes it away, Shift selects
/// the items from the anchor to it, and a plain click selects it alone, or
/// takes the selection away if it was all that was selected.
fn click_select(
    order: &[usize],
    selected: &BTreeSet<usize>,
    anchor: Option<usize>,
    clicked: usize,
    shift: bool,
    ctrl: bool,
) -> (BTreeSet<usize>, Option<usize>) {
    let position = |item: usize| order.iter().position(|&o| o == item);
    if shift && let (Some(from), Some(to)) = (anchor.and_then(position), position(clicked)) {
        let mut chosen = if ctrl {
            selected.clone()
        } else {
            BTreeSet::new()
        };
        chosen.extend(&order[from.min(to)..=from.max(to)]);
        return (chosen, anchor);
    }
    let mut chosen = selected.clone();
    if ctrl || shift {
        if !chosen.remove(&clicked) {
            chosen.insert(clicked);
        }
    } else if chosen.len() == 1 && chosen.contains(&clicked) {
        chosen.clear();
    } else {
        chosen = BTreeSet::from([clicked]);
    }
    (chosen, Some(clicked))
}

/// The width of the labels of the dimensions and the place of a part, so
/// that their fields stand in line.
const PLACE_LABELS: f32 = 56.0;

/// The name and the settings of the selected part, a line for each.
fn part_rows() -> egui::Grid {
    egui::Grid::new("settings of the part").num_columns(2)
}

/// The rows that place a part: scale, mirror, rotate and move, in the
/// order they are applied, each value after the name of its axis.
fn transform_rows(ui: &mut egui::Ui, t: &mut Transform, uniform: bool, speed: f64) {
    fn value<'a>(v: &'a mut f64, speed: f64, suffix: &'static str) -> egui::DragValue<'a> {
        egui::DragValue::new(v)
            .speed(speed)
            .max_decimals(6)
            .custom_formatter(move |x, _| format!("{}{suffix}", number(x)))
            .update_while_editing(false)
    }
    const AXES: [&str; 3] = ["x", "y", "z"];
    egui::Grid::new("place the part")
        .num_columns(2)
        .min_col_width(PLACE_LABELS)
        .show(ui, |ui| {
            ui.label("Scale").on_hover_text(
                "Factors along x, y and z, about the origin. The part is scaled, then \
                 rotated, then moved. Mesh sizes are not scaled.",
            );
            ui.horizontal(|ui| {
                if uniform {
                    let mut factor = t.scale[0].abs();
                    if ui
                        .add(value(&mut factor, 0.005, "").range(1e-9..=f64::INFINITY))
                        .changed()
                    {
                        t.scale = t.scale.map(|s| factor.copysign(s));
                    }
                } else {
                    for (s, axis) in t.scale.iter_mut().zip(AXES) {
                        ui.weak(axis);
                        let mut factor = s.abs();
                        if ui
                            .add(value(&mut factor, 0.005, "").range(1e-9..=f64::INFINITY))
                            .changed()
                        {
                            *s = factor.copysign(*s);
                        }
                    }
                }
            });
            ui.end_row();
            ui.label("Mirror").on_hover_text(
                "Mirror the part through the origin: a ticked axis turns the coordinates \
                 along it the other way.",
            );
            ui.horizontal(|ui| {
                for (k, axis) in AXES.into_iter().enumerate() {
                    let mut on = t.scale[k] < 0.0;
                    if ui
                        .checkbox(&mut on, axis)
                        .on_hover_text(format!("Mirror the part along {axis}."))
                        .changed()
                    {
                        t.scale[k] = -t.scale[k];
                    }
                }
            });
            ui.end_row();
            ui.label("Rotate").on_hover_text(
                "Degrees about the x, y and z axes through the origin, in this order.",
            );
            ui.horizontal(|ui| {
                for (a, axis) in t.rotate.iter_mut().zip(AXES) {
                    ui.weak(axis);
                    ui.add(value(a, 0.5, "°"));
                }
            });
            ui.end_row();
            ui.label("Move").on_hover_text(
                "Distances along x, y and z by which the part is moved, after it is scaled \
                 and rotated.",
            );
            ui.horizontal(|ui| {
                for (x, axis) in t.translate.iter_mut().zip(AXES) {
                    ui.weak(axis);
                    ui.add(value(x, speed, ""));
                }
            });
            ui.end_row();
        });
}

/// Add a box or a sphere as a part. It is left unselected: selected, it
/// would leave the parts inside it faded. Returns its name.
fn add_shape(
    document: &mut Document,
    shape: Source,
    part: &mut Option<usize>,
) -> Result<String, String> {
    let added = document.add_shape(shape)?;
    *part = None;
    Ok(document.project().parts[added].name.clone())
}

/// A path as "name.stl in /media/…/samples": the name of the file first,
/// then its folder, shortened in its middle so that the whole is about
/// `most` characters.
fn short_path(path: &Path, most: usize) -> String {
    let name = file_name(path);
    let folder = path.parent().map(|folder| folder.display().to_string());
    let Some(folder) = folder.filter(|folder| !folder.is_empty()) else {
        return name;
    };
    let room = most.saturating_sub(name.chars().count() + 4).max(9);
    let chars: Vec<char> = folder.chars().collect();
    let folder = if chars.len() <= room {
        folder
    } else {
        let head = (room - 1) / 2;
        let tail = room - 1 - head;
        let start: String = chars[..head].iter().collect();
        let end: String = chars[chars.len() - tail..].iter().collect();
        format!("{start}…{end}")
    };
    format!("{name} in {folder}")
}

/// What was asked for in the panel of the selected patches.
#[derive(Default)]
struct PatchChoice {
    /// How the faces of the patches are to be made.
    method: Option<PatchMethod>,
    /// Whether their points are to go onto the curved surface.
    curved: Option<bool>,
    /// Whether the selection is to be taken away.
    clear: bool,
}

/// The selected patches in the panel on the right, under "Selected": which
/// they are, how their faces are made and whether they are curved, set for
/// all of them at once.
fn patch_selection_ui(ui: &mut egui::Ui, document: &Document, patches: &[usize]) -> PatchChoice {
    if patches.is_empty() {
        // The same lines as with a selection, as for ridges, so that the
        // panel does not jump.
        ui.weak("No patch selected");
        key_checkbox(ui, &mut false, false, FIT_SURFACE, false);
        ui.add_enabled_ui(false, |ui| {
            ui.horizontal(|ui| {
                ui.label("Faces");
                egui::ComboBox::from_id_salt("selected patches method")
                    .selected_text("")
                    .show_ui(ui, |_| {});
            });
        });
        return PatchChoice::default();
    }
    let mut clear = false;
    let mut chosen = None;
    ui.horizontal(|ui| {
        let names: Vec<String> = patches.iter().map(|p| p.to_string()).collect();
        let what = match patches.len() {
            1 => format!("Patch {}", names[0]),
            n => format!("{n} patches: {}", names.join(", ")),
        };
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button("Deselect")
                .on_hover_text("Take the selection away (Esc).")
                .clicked()
            {
                clear = true;
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(what).truncate());
            });
        });
    });
    let some = patches.iter().any(|&p| document.patch_curved(p));
    let all = patches.iter().all(|&p| document.patch_curved(p));
    let mut curved = all;
    let changed = key_checkbox(ui, &mut curved, some && !all, FIT_SURFACE, true)
        .on_hover_text(
            "When the surface mesh is generated, put its points on the selected patches \
             on a smooth surface through the points of their part, made from the normals \
             of its triangles (PN triangles), instead of on its flat triangles. Flat \
             faces and ridges stay as they are; creases that are not ridges come out \
             rounded.",
        )
        .changed();
    let mut methods: Vec<PatchMethod> = Vec::new();
    for &p in patches {
        let method = document.patch_method(p);
        if !methods.contains(&method) {
            methods.push(method);
        }
    }
    // Why patches cannot be grids as the ridges are.
    let obstacles: Vec<String> = patches
        .iter()
        .filter_map(|&p| {
            document
                .grid_obstacle(p)
                .map(|reason| format!("patch {p}: {reason}"))
        })
        .collect();
    ui.horizontal(|ui| {
        ui.label("Faces");
        let shown = match methods.as_slice() {
            [one] => method_label(*one).to_string(),
            _ => "(mixed)".to_string(),
        };
        egui::ComboBox::from_id_salt("selected patches method")
            .selected_text(shown)
            .show_ui(ui, |ui| {
                for choice in PatchMethod::ALL {
                    let refused = choice == PatchMethod::StructuredQuads && !obstacles.is_empty();
                    let current = methods == [choice];
                    let response = ui
                        .add_enabled_ui(!refused, |ui| {
                            ui.selectable_label(current, method_label(choice))
                        })
                        .inner;
                    if refused {
                        response.on_disabled_hover_text(format!(
                            "Not all of these patches can be a quad grid: {}",
                            obstacles.join("; ")
                        ));
                    } else if response.clicked() && !current {
                        chosen = Some(choice);
                    }
                }
            })
            .response
            .on_hover_text(
                "How the faces of all the selected patches are made: triangles; a quad \
                 grid, a structured grid of quadrilaterals in rows and columns; mostly \
                 quadrilaterals (quad dominant); or the faces of the surface as they are \
                 (keep), for a surface that is a mesh already. A quad grid can be chosen \
                 only if every selected patch can be one. The ridges around a kept patch \
                 have their own points as grid points.",
            );
    });
    PatchChoice {
        method: chosen,
        curved: changed.then_some(curved),
        clear,
    }
}

/// Do what was asked for in the panel of the selected patches, and say so.
/// Returns whether the selection is to be taken away.
fn apply_patch_choice(
    document: &mut Document,
    patches: &[usize],
    choice: PatchChoice,
    message: &mut String,
    messages: &mut crate::messages::Messages,
) -> bool {
    if let Some(method) = choice.method {
        *message = match set_methods(document, patches, method) {
            Ok(done) => done,
            Err(e) => messages.fail("Could not set the patches", e),
        };
    }
    if let Some(curved) = choice.curved {
        let count = match patches.len() {
            1 => "1 patch".to_string(),
            n => format!("{n} patches"),
        };
        *message = match document.set_patches_curved(patches, curved) {
            Ok(()) if curved => {
                format!("The surface mesh of {count} is fitted to a smooth surface")
            }
            Ok(()) => format!("The surface mesh of {count} stays on the flat triangles"),
            Err(e) => messages.fail("Could not set the patches", e),
        };
    }
    choice.clear
}

/// Set how the faces of the patches are made, and say so.
fn set_methods(
    document: &mut Document,
    patches: &[usize],
    method: PatchMethod,
) -> Result<String, String> {
    document.set_patch_methods(patches, method).map(|()| {
        format!(
            "Set {} {} to {}",
            patches.len(),
            if patches.len() == 1 {
                "patch"
            } else {
                "patches"
            },
            method_label(method)
        )
    })
}

/// A click in the view on `triangle` of the assembled surface, or off it:
/// with `add` the patch of the triangle is added to the selection or taken
/// away from it, and otherwise it alone is selected, or nothing off the
/// surface. Returns the patch clicked.
fn view_click(
    graph: &RidgeGraph,
    selected: &mut BTreeSet<u32>,
    triangle: Option<u32>,
    add: bool,
) -> Option<usize> {
    let patch = triangle
        .and_then(|t| graph.triangle_patch.get(t as usize))
        .map(|&p| p as usize);
    match (patch.and_then(|p| triangle_of(graph, p)), add) {
        (Some(key), true) => {
            if !selected.remove(&key) {
                selected.insert(key);
            }
        }
        (Some(key), false) => {
            selected.clear();
            selected.insert(key);
        }
        (None, true) => {}
        (None, false) => selected.clear(),
    }
    patch
}

/// The patches seen in a selection rectangle: added to the selection with
/// `add`, or in place of it.
fn add_patches(
    graph: &RidgeGraph,
    selected: &mut BTreeSet<u32>,
    seen: &BTreeSet<usize>,
    add: bool,
) {
    if !add {
        selected.clear();
    }
    selected.extend(seen.iter().filter_map(|&p| triangle_of(graph, p)));
}

/// What the status bar says about the selected patches.
fn patch_message(graph: &RidgeGraph, selected: &BTreeSet<u32>) -> String {
    let patches = patches_of(graph, selected);
    match patches.len() {
        0 => "No patch selected".to_string(),
        1 => format!("Selected patch {}", patches.first().expect("one")),
        n => format!("Selected {n} patches"),
    }
}

/// The volume layers on the selected patches (theory: layers
/// 7.1): ticked to have them, with values that apply to all the selected
/// patches that do. Returns what went wrong, if anything did.
/// A row of the outliner whose name can be typed in it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RenameRow {
    Part(usize),
    Patch(usize),
}

/// A name being typed in a row of the outliner.
struct Renaming {
    row: RenameRow,
    typed: String,
    /// The field has not been drawn yet: it takes the keyboard as it is.
    fresh: bool,
}

impl Renaming {
    fn new(row: RenameRow, name: &str) -> Self {
        Renaming {
            row,
            typed: name.to_string(),
            fresh: true,
        }
    }
}

/// What the field for a name in a row of the outliner did.
enum Typed {
    /// The name of the row is not being typed: the row is drawn as ever.
    Not,
    /// It is being typed, or was given up (Esc).
    Still,
    /// It was entered (Enter, or a click elsewhere), trimmed.
    Entered(String),
}

/// The field for the name of `row`, if its name is being typed.
fn rename_field(ui: &mut egui::Ui, renaming: &mut Option<Renaming>, row: RenameRow) -> Typed {
    let Some(state) = renaming.as_mut().filter(|state| state.row == row) else {
        return Typed::Not;
    };
    let field = ui.add(egui::TextEdit::singleline(&mut state.typed).desired_width(120.0));
    if std::mem::take(&mut state.fresh) {
        field.request_focus();
        return Typed::Still;
    }
    if !field.lost_focus() {
        return Typed::Still;
    }
    let given_up = ui.input(|input| input.key_pressed(egui::Key::Escape));
    let typed = state.typed.trim().to_string();
    *renaming = None;
    if given_up {
        Typed::Still
    } else {
        Typed::Entered(typed)
    }
}

/// What the panel of the volume layers did.
#[derive(Default)]
struct LayersDone {
    /// The selection of patches or of ridges is to be taken away.
    clear: bool,
    /// The layers were set, or what they stand on was.
    changed: bool,
    /// What to tell in the status bar: what was done, or why it was not.
    message: Option<Result<String, String>>,
}

/// The volume layers in the Volume step (theory: layers 8.1):
/// the selected patches and their settings, or the fan along the
/// selected ridges, the layers as they are made, and where they cannot be
/// made as they are set.
#[allow(clippy::too_many_arguments)]
fn volume_layers_ui(
    ui: &mut egui::Ui,
    document: &mut Document,
    patches: &[usize],
    ridges: &[usize],
    fresh: &mut Option<LayerSetting>,
    kept: &mut Option<LayerSetting>,
    settled: &mut bool,
) -> LayersDone {
    let mut done = LayersDone::default();
    ui.strong("Volume layers");
    // What is selected, in one line whatever it is.
    ui.horizontal(|ui| {
        let ids: Vec<u32> = ridges
            .iter()
            .map(|&r| document.graph.ridges[r].id)
            .collect();
        let listed = |numbers: Vec<String>| numbers.join(", ");
        let what = match (patches, ids.as_slice()) {
            ([], []) => "No patch selected".to_string(),
            ([], [one]) => format!("Ridge {one}"),
            ([], many) => format!(
                "{} ridges: {}",
                many.len(),
                listed(many.iter().map(|id| id.to_string()).collect())
            ),
            ([one], _) => document.patch_name(*one),
            (many, _) => format!(
                "{} patches: {}",
                many.len(),
                listed(many.iter().map(|p| p.to_string()).collect())
            ),
        };
        if patches.is_empty() && ridges.is_empty() {
            ui.add(egui::Label::new(egui::RichText::new(what).weak()).wrap());
            return;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button("Deselect")
                .on_hover_text("Take the selection away (Esc).")
                .clicked()
            {
                done.clear = true;
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(what).truncate());
            });
        });
    });
    // The settings of the selected patches and the fan along the selected
    // ridges stand where they are, whatever is selected: those of what is
    // not selected cannot be changed.
    let before: Vec<Option<LayerSetting>> =
        patches.iter().map(|&p| document.patch_layers(p)).collect();
    if let Some(e) = patch_layers_ui(ui, document, patches, fresh, kept, settled) {
        done.message = Some(Err(e));
    }
    let after: Vec<Option<LayerSetting>> =
        patches.iter().map(|&p| document.patch_layers(p)).collect();
    done.changed = before != after;
    if let Some(message) = fan_ui(ui, document, ridges, settled) {
        done.changed |= message.is_ok();
        done.message = Some(message);
    }
    // The layers as they are made now.
    let any = (0..document.graph.patches.len()).any(|p| document.patch_layers(p).is_some());
    if !any {
        ui.weak("No patch has layers.");
        return done;
    }
    if document.generated.is_none() || document.surface_is_stale() {
        let generating = document.is_generating();
        ui.horizontal(|ui| {
            ui.weak(if document.generated.is_none() {
                "The layers stand on the surface mesh."
            } else {
                "The surface mesh is out of date."
            });
            if generating {
                ui.spinner();
            } else if ui
                .button("Generate surface mesh")
                .on_hover_text("Generate the surface mesh, as Generate in the Surface step does.")
                .clicked()
            {
                document.start_surface();
                done.message = Some(Ok("Generating the surface mesh…".into()));
            }
        });
        return done;
    }
    // The fans offered all at once, where the layers are made.
    let offered = document.fan_candidates().len();
    let fit = document.layers_problem.is_none()
        && (document.layers.as_ref()).is_some_and(|layers| layers.defects.is_empty());
    // Where a fan that is set cannot end, the ridges it needs fans along
    // are offered alone: the others are no part of putting that right.
    let needed = document
        .fan_candidates()
        .iter()
        .filter(|offer| offer.needed)
        .count();
    if needed > 0 {
        // With layers that cannot be made, the button is under the
        // warning in Messages.
        if fit
            && ui
                .add(
                    egui::Button::new(format!(
                        "Set fans along the {} that the fans need to end",
                        count(needed, "ridge")
                    ))
                    .wrap(),
                )
                .on_hover_text(
                    "A fan ends only where it goes on into other fans. This gives a fan to \
                 the fewest ridges with which the fans that are set can end, of as many \
                 parts as fit them. Undo takes them away. Other ridges that fold \
                 outwards are offered fans once these are made.",
                )
                .clicked()
        {
            done.message = Some(
                document
                    .set_offered_fans(true)
                    .map(|ridges| format!("Set fans along {}", count(ridges, "ridge"))),
            );
            done.changed = true;
        }
    } else if offered > 0
        && ui
            .add(
                egui::Button::new(if offered == 1 {
                    "Set a fan along the 1 ridge that folds outwards".to_string()
                } else {
                    format!("Set fans along all {offered} ridges that fold outwards")
                })
                .wrap(),
            )
            .on_hover_text(
                "Where the surface folds outwards between two patches with layers, their \
                 layers share one curve at the points of the ridge, halfway between them, \
                 and the cells beside the ridge are skewed. With a fan the layers go \
                 straight out of both patches, and prisms and hexahedra fill the space \
                 between them around the ridge. This gives every such ridge a fan, of as \
                 many parts as make its outer faces about as wide as the grid points of \
                 the ridge are apart (no more than one for every 30 degrees it folds by), \
                 or of as many as the fans it meets have. Undo takes them away. The view \
                 draws these ridges on the surface: a click on one sets its fan alone.",
            )
            .clicked()
    {
        done.message = Some(
            document
                .set_offered_fans(false)
                .map(|ridges| format!("Set fans along {}", count(ridges, "ridge"))),
        );
        done.changed = true;
    }
    layers_result(ui, document);
    done
}

/// The volume layers as they are made, folded in a Result as the meshes
/// have theirs: their cells, the sides left open, and their least scaled
/// Jacobian; or that they are being made, or cannot be made as set.
fn layers_result(ui: &mut egui::Ui, document: &Document) {
    let (state, _) = layers_state(document);
    let failing = "cannot be made as they are set: see Messages";
    let head = |summary: &str| ResultHead {
        summary: summary.to_string(),
        state,
        failing,
        hint: layers_hint(state),
    };
    let made = document
        .layers
        .as_ref()
        .filter(|_| document.layers_problem.is_none());
    let Some(layers) = made else {
        let summary = if document.layers_problem.is_some() {
            failing
        } else {
            "being made…"
        };
        result_box(ui, "layers result", &[], &head(summary), None);
        return;
    };
    let (prisms, hexahedra) = (layers.layers.prisms.len(), layers.layers.hexahedra.len());
    let cells = vec![
        measured("prisms", prisms.to_string()),
        measured("hexahedra", hexahedra.to_string()),
        measured("sides left open", layers.layers.left_open.len().to_string()).about(
            "Sides of the layers beside patches without layers, on ridges that do not \
             fold into the region: the rest of the region is filled up to them. They are \
             as high as the layers, so the tetrahedra on them are smaller.",
        ),
    ];
    let quality: Vec<ResultRow> = (layers.min_scaled_jacobian.iter())
        .map(|&least| {
            measured("min scaled Jacobian", number(least)).about(
                "The least scaled Jacobian of the prisms and hexahedra: 1 for a cell with \
                 right angles, 0 or less for one that is flat or turned inside out.",
            )
        })
        .collect();
    // The numbers of cells are in the note of the outliner: the line
    // tells their quality, as that of the surface mesh does.
    let summary = match layers.min_scaled_jacobian {
        Some(least) => format!("min scaled Jacobian {}", number(least)),
        None => format!(
            "{}, {}",
            count(prisms, "prism"),
            count(hexahedra, "hexahedron")
        ),
    };
    result_box(
        ui,
        "layers result",
        &[("Cells", cells), ("Quality", quality)],
        &head(&summary),
        None,
    );
}

/// A ridge drawn for its fan in the Volume step: one with a fan of the
/// volume layers, or one without that could have one (theory: layers
/// 5.1, input 6; 8.5).
struct FanRidge {
    /// Its place among the ridges, and its number.
    ridge: usize,
    id: u32,
    /// The parts of its fan, if it has one.
    parts: Option<u32>,
    /// Without a fan: the largest angle the surface folds by along it, in
    /// degrees, and the parts of a fan that would fit it.
    offered: Option<(f64, u32)>,
}

/// How a ridge of a fan is drawn in the 3D view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FanLook {
    /// It could have a fan, and has none.
    Offered,
    /// It has a fan.
    Fan,
    Selected,
    /// The pointer is on it.
    Hovered,
}

impl FanLook {
    fn of(row: &FanRidge, hovered: Option<u32>, selected: &BTreeSet<u32>) -> FanLook {
        if selected.contains(&row.id) {
            FanLook::Selected
        } else if hovered == Some(row.id) {
            FanLook::Hovered
        } else if row.parts.is_some() {
            FanLook::Fan
        } else {
            FanLook::Offered
        }
    }

    /// The `ridge` value of its segments for the renderer.
    fn code(self) -> f32 {
        match self {
            FanLook::Offered => LineInstance::FAN_OFFERED,
            FanLook::Fan => LineInstance::FAN,
            FanLook::Selected => LineInstance::FAN_SELECTED,
            FanLook::Hovered => LineInstance::FAN_HOVERED,
        }
    }
}

/// The segments of the ridges of fans, each drawn as it looks: along the
/// edges of the surface mesh where it has the ridge, as it is drawn
/// there, else along the ridge on the parts.
fn fan_lines(
    document: &Document,
    rows: &[FanRidge],
    looks: &[(u32, FanLook)],
) -> Vec<LineInstance> {
    let local = |point: [f64; 3]| document.scene.to_local(point).to_array();
    let mut lines = Vec::new();
    for (row, &(_, look)) in rows.iter().zip(looks) {
        let on_surface = document.generated.as_ref().and_then(|generated| {
            let surface = &generated.surface;
            let k = surface.ridge_ids.iter().position(|&id| id == row.id)?;
            Some(
                surface.ridge_points[k]
                    .iter()
                    .map(|&p| local(surface.mesh.points[p as usize]))
                    .collect::<Vec<_>>(),
            )
        });
        let points = on_surface.unwrap_or_else(|| {
            document.graph.ridges[row.ridge]
                .points
                .iter()
                .map(|&p| local(document.mesh().points[p as usize]))
                .collect()
        });
        lines.extend(points.windows(2).map(|segment| LineInstance {
            a: segment[0],
            b: segment[1],
            ridge: look.code(),
        }));
    }
    lines
}

/// The point halfway along a ridge, on the surface of the parts.
fn ridge_middle(document: &Document, ridge: usize) -> glam::DVec3 {
    ridge_middle_along(document, ridge).0
}

/// The point halfway along a ridge, as [`ridge_middle`], and the ends of
/// the edge it lies on.
fn ridge_middle_along(document: &Document, ridge: usize) -> (glam::DVec3, [glam::DVec3; 2]) {
    let at = |p: u32| glam::DVec3::from(document.mesh().points[p as usize]);
    let points = &document.graph.ridges[ridge].points;
    let length: f64 = points.windows(2).map(|s| at(s[0]).distance(at(s[1]))).sum();
    let mut left = 0.5 * length;
    for s in points.windows(2) {
        let (a, b) = (at(s[0]), at(s[1]));
        let step = a.distance(b);
        if step >= left && step > 0.0 {
            return (a.lerp(b, left / step), [a, b]);
        }
        left -= step;
    }
    let first = points.first().map_or(glam::DVec3::ZERO, |&p| at(p));
    (first, [first, first])
}

/// How far the wheel was turned in this frame, in notches, away from the
/// user positive: a wheel turns whole notches, a touchpad points that add
/// up to them.
fn wheel_notches(ui: &egui::Ui) -> f32 {
    ui.input(|i| {
        (i.events.iter())
            .map(|event| match event {
                egui::Event::MouseWheel { unit, delta, .. } => {
                    // Shift turns the wheel sideways on some systems.
                    let along = if delta.y != 0.0 { delta.y } else { delta.x };
                    match unit {
                        egui::MouseWheelUnit::Point => along / 40.0,
                        egui::MouseWheelUnit::Line => along,
                        egui::MouseWheelUnit::Page => 4.0 * along,
                    }
                }
                _ => 0.0,
            })
            .sum()
    })
}

/// What a tag on a ridge asks for the ridge.
#[derive(Debug, Clone, Copy, PartialEq)]
enum TagAsk {
    Segments(u32),
    Size(f64),
}

/// Where a tag on a ridge goes in the 3D view: beside the point `at`
/// halfway along the ridge, off it on the side `off` points to; with an
/// edge in the color of selected ridges for a ridge that is selected.
struct TagPlace {
    ridge: usize,
    at: egui::Pos2,
    off: egui::Vec2,
    selected: bool,
}

/// A tag on a ridge in the 3D view, where `place` says: the number of
/// segments of the ridge and their length, to change by turning the wheel
/// over them, dragging them sideways or typing. Returns whether it is in
/// use, and what it asks.
fn ridge_tag(
    ctx: &egui::Context,
    view: egui::Rect,
    document: &Document,
    place: &TagPlace,
    wheel: &mut f32,
) -> (bool, Option<TagAsk>) {
    let TagPlace {
        ridge,
        at,
        off,
        selected,
    } = *place;
    let id = document.info.ridges[ridge].id;
    let rule = document.ridge_rule(ridge);
    let segments = document.grid_info.ridges[ridge].segments.max(1) as u32;
    let length = document.info.ridges[ridge].length;
    let size = rule.size.unwrap_or(length / f64::from(segments));
    let fixed = rule.locked || document.ridge_kept[ridge];
    // The corner of the tag nearest the ridge is put at `at` + `off`.
    let side = |d: f32| match d {
        d if d > 0.38 => egui::Align::Min,
        d if d < -0.38 => egui::Align::Max,
        _ => egui::Align::Center,
    };
    let pivot = egui::Align2([side(off.x), side(off.y)]);
    let mut asked = None;
    let mut busy = false;
    let shown = egui::Area::new(egui::Id::unique(("ridge tag", ridge)))
        .fixed_pos(at + 7.0 * off)
        .pivot(pivot)
        .constrain_to(view)
        .show(ctx, |ui| {
            let visuals = ui.visuals();
            let edge = if selected {
                egui::Color32::from_rgb(0xff, 0xb0, 0x00)
            } else {
                visuals.widgets.noninteractive.bg_stroke.color
            };
            egui::Frame::new()
                .fill(visuals.window_fill)
                .stroke(egui::Stroke::new(1.0, edge))
                .corner_radius(4)
                .inner_margin(egui::Margin::symmetric(3, 1))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    ui.horizontal(|ui| {
                        if let Some(link) = document.ridge_link(ridge) {
                            let others: Vec<u32> = (document.linked_ridges(ridge).into_iter())
                                .filter(|&r| r != ridge)
                                .map(|r| document.info.ridges[r].id)
                                .collect();
                            let same = match link.same {
                                LinkSame::Segments => "number of segments",
                                LinkSame::Size => "segment length",
                            };
                            link_mark(ui).on_hover_text(format!(
                                "Ridge {id} has the same {same} as {}.",
                                numbered("ridge", &others, 6)
                            ));
                        }
                        ui.add_enabled_ui(!fixed, |ui| {
                            let mut count = segments;
                            let field = ui
                                .add(
                                    egui::DragValue::new(&mut count)
                                        .speed(0.1)
                                        .range(1..=100_000),
                                )
                                .on_hover_text(format!(
                                    "Segments of ridge {id}. Turn the wheel over it, drag it \
                                     sideways or click to type."
                                ))
                                .on_disabled_hover_text(format!(
                                    "Ridge {id} keeps its segments: it is locked, or a patch \
                                     beside it is kept."
                                ));
                            busy |= field.dragged() || field.has_focus();
                            if field.hovered() {
                                *wheel += wheel_notches(ui);
                                let notches = wheel.trunc();
                                *wheel -= notches;
                                count =
                                    (i64::from(count) + notches as i64).clamp(1, 100_000) as u32;
                            }
                            if count != segments {
                                asked = Some(TagAsk::Segments(count));
                            }
                            ui.weak("×");
                            let mut new_size = size;
                            let smallest = f64::from(document.scene.radius) * 1e-4;
                            let field = ui
                                .add(
                                    number_field(&mut new_size)
                                        .speed(size * 0.01)
                                        .range(smallest..=f64::INFINITY),
                                )
                                .on_hover_text(format!(
                                    "Length of a segment of ridge {id}: it gets the number of \
                                     segments that comes closest. Turn the wheel over it, drag \
                                     it sideways or click to type."
                                ));
                            busy |= field.dragged() || field.has_focus();
                            if field.hovered() {
                                *wheel += wheel_notches(ui);
                                let notches = wheel.trunc();
                                *wheel -= notches;
                                new_size *= 1.05f64.powf(f64::from(notches));
                            }
                            if new_size != size {
                                asked = Some(TagAsk::Size(new_size));
                            }
                        });
                    });
                });
        });
    busy |= ctx
        .pointer_hover_pos()
        .is_some_and(|pointer| shown.response.rect.contains(pointer));
    (busy, asked)
}

/// A tag with the parts of a fan, at a point of the view: in the blue of
/// ridges, or amber for a selected ridge, as their lines are drawn.
fn fan_tag(painter: &egui::Painter, at: egui::Pos2, parts: u32, selected: bool) {
    let (fill, text) = if selected {
        (
            egui::Color32::from_rgb(0xff, 0xb0, 0x00),
            egui::Color32::from_rgb(0x1c, 0x21, 0x28),
        )
    } else {
        (
            egui::Color32::from_rgb(0x14, 0x63, 0xd8),
            egui::Color32::WHITE,
        )
    };
    let galley = painter.layout_no_wrap(parts.to_string(), egui::FontId::proportional(11.0), text);
    let high = galley.size().y + 2.0;
    let wide = (galley.size().x + 8.0).max(high);
    let tag = egui::Rect::from_center_size(at, egui::vec2(wide, high));
    painter.rect(
        tag,
        0.5 * high,
        fill,
        egui::Stroke::new(1.0, egui::Color32::from_black_alpha(110)),
        egui::StrokeKind::Outside,
    );
    painter.galley(tag.center() - 0.5 * galley.size(), galley, text);
}

/// The ridges that have a fan, and those that could have one, by their
/// numbers.
fn ridges_for_fans(document: &Document) -> Vec<FanRidge> {
    let mut rows: Vec<FanRidge> = (0..document.graph.ridges.len())
        .filter_map(|ridge| {
            let parts = document.ridge_fan(ridge)?;
            Some(FanRidge {
                ridge,
                id: document.graph.ridges[ridge].id,
                parts: Some(parts),
                offered: None,
            })
        })
        .collect();
    for offer in document.fan_candidates() {
        let Some(id) = offer.ridge_id else { continue };
        let Some(ridge) = (document.graph.ridges.iter()).position(|ridge| ridge.id == id) else {
            continue;
        };
        if rows.iter().all(|row| row.ridge != ridge) {
            rows.push(FanRidge {
                ridge,
                id,
                parts: None,
                offered: Some((offer.fold_deg, offer.parts)),
            });
        }
    }
    rows.sort_by_key(|row| row.id);
    rows
}

/// The ridge of a fan that a click in the Volume step selects: the one
/// drawn nearest to the pointer, within reach, that is not hidden.
fn fan_ridge_under(document: &Document, pointer: &Pointer, rows: &[FanRidge]) -> Option<usize> {
    if rows.is_empty() {
        return None;
    }
    pick_ridge_among(document.mesh(), &document.graph, pointer, |r| {
        rows.iter().any(|row| row.ridge == r)
    })
}

/// What a ridge of a fan is, in a few words, after its number: its fan,
/// or the fold of the surface along it and the fan that would fit.
fn fan_about(row: &FanRidge) -> String {
    match (row.parts, row.offered) {
        (Some(parts), _) => format!("a fan of {}", count(parts as usize, "part")),
        (None, Some((fold, parts))) => format!(
            "folds outwards by up to {}°, between patches with layers; a fan of {} \
             would fit",
            number(fold),
            count(parts as usize, "part")
        ),
        (None, None) => "no fan".to_string(),
    }
}

/// The fan of the volume layers along the selected ridges (theory:
/// layers 5.1, input 6): what was done, or why it was not, if anything
/// was changed.
fn fan_ui(
    ui: &mut egui::Ui,
    document: &mut Document,
    ridges: &[usize],
    settled: &mut bool,
) -> Option<Result<String, String>> {
    let rows = ridges_for_fans(document);
    let fans: Vec<Option<u32>> = ridges.iter().map(|&r| document.ridge_fan(r)).collect();
    let first = fans.iter().flatten().next().copied();
    let offered = ridges.iter().find_map(|&r| {
        let row = rows.iter().find(|row| row.ridge == r)?;
        row.offered.map(|(_, parts)| parts)
    });
    let chosen = !ridges.is_empty();
    let mut on = chosen && fans.iter().all(Option::is_some);
    let mixed = first.is_some() && !on;
    let mut parts = first.or(offered).unwrap_or(3);
    let mut change = None;
    // Why the box cannot be ticked, with no ridge selected.
    let why = if rows.is_empty() {
        "No ridge can have a fan: the surface folds outwards between two patches with \
         layers along none."
    } else {
        "Select a ridge in the view: those with a fan are drawn solid, those that could \
         have one dashed."
    };
    ui.horizontal(|ui| {
        let ticked = key_checkbox(ui, &mut on, mixed, "Fan along the selected ridges", chosen)
            .on_hover_text(
                "Where the surface folds outwards along the ridge, between two patches \
                 with volume layers: the layers go straight out of both patches, and a \
                 fan of so many parts fills the space between them around the ridge. \
                 Fans that meet at a point must fit: two must have as many parts, of \
                 three two must, and of four those across from each other. Messages \
                 tells which fans cannot be made.",
            )
            .on_disabled_hover_text(why)
            .changed();
        if ticked {
            change = Some(on.then_some(parts));
            *settled = true;
        }
        let suffix = if parts == 1 { " part" } else { " parts" };
        let field = ui.add_enabled(
            on,
            dash(
                egui::DragValue::new(&mut parts)
                    .range(1..=24)
                    .suffix(suffix),
                !chosen,
            ),
        );
        if field.changed() && on {
            change = Some(Some(parts));
        }
        // A drag of the number is one step to undo.
        *settled |= field.drag_stopped() || field.lost_focus();
    });
    if let [one] = ridges
        && let Some(row) = rows.iter().find(|row| row.ridge == *one)
        && row.parts.is_none()
    {
        let about = fan_about(row);
        let about = about[..1].to_uppercase() + &about[1..];
        ui.add(egui::Label::new(egui::RichText::new(about).weak()).wrap());
    }
    let parts = change?;
    let ids: Vec<u32> = ridges
        .iter()
        .map(|&r| document.graph.ridges[r].id)
        .collect();
    let along = match ids.as_slice() {
        [one] => format!("ridge {one}"),
        many => count(many.len(), "ridge"),
    };
    Some(document.set_fans(ridges, parts).map(|()| match parts {
        Some(parts) if ids.len() == 1 => format!(
            "Set a fan of {} along {along}",
            count(parts as usize, "part")
        ),
        Some(parts) => format!(
            "Set fans of {} along {along}",
            count(parts as usize, "part")
        ),
        None if ids.len() == 1 => format!("Took the fan off {along}"),
        None => format!("Took the fans off {along}"),
    }))
}

/// The volume layers the selected patches get when their box is ticked
/// (`on`) or unticked. `before` are the values the form shows. Unticked,
/// the form keeps them, as the values a patch gets next (`fresh`), so
/// that ticking the box again gives the patches back the layers they had.
fn tick_layers(
    on: bool,
    before: LayerSetting,
    fresh: &mut Option<LayerSetting>,
) -> Option<LayerSetting> {
    if on {
        Some(before)
    } else {
        *fresh = Some(before);
        None
    }
}

/// The settings of the volume layers on the selected patches.
fn patch_layers_ui(
    ui: &mut egui::Ui,
    document: &mut Document,
    patches: &[usize],
    fresh: &mut Option<LayerSetting>,
    kept: &mut Option<LayerSetting>,
    settled: &mut bool,
) -> Option<String> {
    let mut error = None;
    let layered: Vec<usize> = patches
        .iter()
        .copied()
        .filter(|&p| document.patch_layers(p).is_some())
        .collect();
    // The values shown: those of the first patch with layers, or those
    // that a new one gets.
    let start = fresh.unwrap_or(LayerSetting {
        first_height: two_digits(document.segment_size() / 10.0),
        growth: 1.2,
        layers: 10,
    });
    let before = layered
        .first()
        .and_then(|&p| document.patch_layers(p))
        .unwrap_or(start);
    let mut on = !patches.is_empty() && layered.len() == patches.len();
    let mixed = !layered.is_empty() && layered.len() < patches.len();
    let name = "Layers on the selected patches";
    let response = key_checkbox(ui, &mut on, mixed, name, !patches.is_empty());
    ui.add_enabled_ui(!patches.is_empty(), |ui| {
        let response = response.on_hover_text(
            "Volume layers: layers that grow from the faces of the patch into the \
                 region: prisms on triangles, hexahedra on quadrilaterals. Where \
                 they end at a ridge that folds into the region, the patch across it \
                 needs layers of its own along the ridge, with the same first height \
                 and growth and as many layers: their quadrilaterals are the side of \
                 these. At other ridges beside a patch without layers, the side is \
                 left open, and the rest of the region is filled up to it. Patches \
                 with layers that meet at a ridge have the same layers, but at a ridge \
                 that folds outwards, where layers that differ are made each on its \
                 own with their sides left open. With layers along the ridge on both \
                 of them, a block of hexahedra is made there.",
        );
        if response.changed() {
            if let Err(e) = document.set_patch_layers(patches, tick_layers(on, before, fresh)) {
                error = Some(e);
            }
            *settled = true;
        }
        let mut setting = before;
        // With no patch selected, the values are of none: dashes.
        let none = patches.is_empty();
        egui::Grid::new("patch layer values")
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("First height");
                let field = ui
                    .add(dash(
                        number_field(&mut setting.first_height)
                            .speed(before.first_height * 0.01)
                            .range(1e-12..=f64::MAX),
                        none,
                    ))
                    .on_hover_text("The height of the first layer, next to the patch.");
                *settled |= field.drag_stopped() || field.lost_focus();
                ui.end_row();
                ui.label("Growth ratio");
                let field = ui
                    .add(dash(
                        number_field(&mut setting.growth)
                            .speed(0.005)
                            .range(0.5..=3.0),
                        none,
                    ))
                    .on_hover_text("The height of a layer divided by that of the one below it.");
                *settled |= field.drag_stopped() || field.lost_focus();
                ui.end_row();
                ui.label("Layers");
                let field = ui
                    .add(dash(
                        egui::DragValue::new(&mut setting.layers)
                            .speed(0.1)
                            .range(1..=200),
                        none,
                    ))
                    .on_hover_text(
                        "The number of layers. All of them are made everywhere on the \
                         patch; where they do not fit, the view marks where, and the \
                         rest of the region is not filled.",
                    );
                *settled |= field.drag_stopped() || field.lost_focus();
                ui.end_row();
                ui.label("Thickness");
                ui.label(if none {
                    "—".to_string()
                } else {
                    number(setting.total())
                });
                ui.end_row();
            });
        // Pasted, the values are those of every selected patch, with
        // layers or not before.
        ui.horizontal(|ui| {
            if let Some(pasted) = copy_paste_ui(ui, setting, kept, !none) {
                if let Err(e) = document.set_patch_layers(patches, Some(pasted)) {
                    error = Some(e);
                }
                *settled = true;
            }
        });
        if setting != before {
            if layered.is_empty() {
                *fresh = Some(setting);
            } else if let Err(e) = document.set_patch_layers(&layered, Some(setting)) {
                error = Some(e);
            }
        }
    });
    error
}

/// The plane that the volume mesh, or the layers of a part, are cut open
/// at: its direction and place, and whether it is shown in the view.
fn clip_ui(ui: &mut egui::Ui, document: &mut Document, target: &ClipTarget, in_view: &mut bool) {
    ui.horizontal(|ui| {
        ui.strong("Clip");
        ui.weak(match target {
            ClipTarget::VolumeMesh => "the volume mesh".to_string(),
            ClipTarget::Layers(part) => format!("the layers on {part}"),
        });
    });
    let mut cut_open = true;
    if let ClipTarget::Layers(part) = target {
        let mut view = document.layer_view(part);
        if ui
            .checkbox(&mut view.clipped, "Cut open")
            .on_hover_text(
                "Cut the layers on this part open at the plane, or show them whole. The \
                 layers of every part have a plane of their own: click another part \
                 under Layers in the outliner to work on its plane.",
            )
            .changed()
        {
            document.set_layer_view(part, view);
        }
        cut_open = view.clipped;
    }
    let before = document.clip(target);
    let bounds = document.clip_bounds(target);
    let mut clip = before;
    ui.add_enabled_ui(cut_open, |ui| {
        ui.horizontal(|ui| {
            ui.label("Across");
            for (axis, name) in ["X", "Y", "Z"].into_iter().enumerate() {
                let on = before.axis().is_some_and(|(along, _)| along == axis);
                if ui
                    .selectable_label(on, name)
                    .on_hover_text(
                        "Set the plane straight across this axis, through its middle where \
                         it is now.",
                    )
                    .clicked()
                    && !on
                {
                    let mut normal = [0.0; 3];
                    normal[axis] = if before.normal[axis] < 0.0 { -1.0 } else { 1.0 };
                    clip = match &bounds {
                        Some(bounds) => {
                            let middle =
                                0.5 * (glam::DVec3::from(bounds.0) + glam::DVec3::from(bounds.1));
                            let through = before.plane(bounds).nearest(middle);
                            Clip::through(normal.into(), through, bounds)
                        }
                        None => Clip { normal, ..before },
                    };
                }
            }
            if ui
                .button("Other side")
                .on_hover_text("Keep the cells on the other side of the plane.")
                .clicked()
            {
                clip = clip.flipped();
            }
        });
        // The slider takes the whole width: the place is easier to set.
        ui.scope(|ui| {
            ui.spacing_mut().slider_width = ui.available_width();
            ui.add(egui::Slider::new(&mut clip.position, 0.0..=1.0).show_value(false))
                .on_hover_text(
                    "Where the plane is, along its normal. Cells are shown whole; their \
                     colors are told in the corner of the view.",
                );
        });
        if let Some(bounds) = &bounds {
            ui.weak(plane_text(&clip, bounds));
        }
        ui.checkbox(in_view, "Plane in the view").on_hover_text(
            "Show the plane in the 3D view, with a stem along its normal. Drag the plane \
             or the stem to move it along the normal; seen along the normal, up pushes it \
             away and down pulls it nearer. Drag the knob at the end of the stem to tilt \
             the plane about the foot of the stem: within a few degrees of an axis it \
             sets itself straight along it, and the stem takes the color of the axis. \
             Double-click the knob to keep the other side. Where the plane lies under \
             the pointer, a drag moves it instead of drawing a selection rectangle.",
        );
    });
    ui.horizontal(|ui| {
        ui.label("Opacity");
        let mut opacity = document.cell_opacity();
        ui.add(egui::Slider::new(&mut opacity, MIN_OPACITY..=1.0).show_value(false))
            .on_hover_text(
                "How much the cells hide what lies behind them: \
                 to the right they hide everything.",
            );
        document.set_cell_opacity(opacity);
    });
    if clip != before {
        document.set_clip(target, clip);
    }
}

/// The handle of the plane that `target` is cut open at, as the camera
/// sees it: the plane where it passes through a box a little larger than
/// what it cuts, so that its outline stands clear of the cells.
fn clip_handle(
    document: &Document,
    target: &ClipTarget,
    camera: &Camera,
    view_size: Vec2,
    foot: Option<glam::Vec3>,
) -> Option<Handle> {
    let plane = document.clip_plane(target)?;
    let (low, high) = document.clip_bounds(target)?;
    let (low, high) = (glam::DVec3::from(low), glam::DVec3::from(high));
    let margin = 0.04 * (high - low).length();
    let around = (
        (low - glam::DVec3::splat(margin)).to_array(),
        (high + glam::DVec3::splat(margin)).to_array(),
    );
    let outline: Vec<glam::Vec3> = plane
        .outline(&around)
        .iter()
        .map(|p| document.scene.to_local(p.to_array()))
        .collect();
    let normal = glam::DVec3::from(plane.normal).as_vec3();
    Handle::new(camera, view_size, &outline, normal, foot)
}

/// Draw the plane something is cut open at over the 3D view: its outline,
/// filled faintly, more where the pointer is on it; the stem along its
/// normal, in the color of the axis it lies along if it lies along one;
/// and the knob at the end of the stem. `label` is written beside the
/// knob.
fn paint_clip_handle(
    painter: &egui::Painter,
    rect: egui::Rect,
    handle: &Handle,
    grip: Option<Grip>,
    dragging: bool,
    axis: Option<usize>,
    label: Option<String>,
) {
    let at = |p: Vec2| egui::pos2(rect.min.x + p.x, rect.min.y + p.y);
    let plain = egui::Color32::from_rgb(38, 190, 208);
    // The colors of the axes in the corner of the view.
    let color = match axis {
        Some(0) => egui::Color32::from_rgb(224, 86, 86),
        Some(1) => egui::Color32::from_rgb(96, 186, 96),
        Some(2) => egui::Color32::from_rgb(92, 140, 236),
        _ => plain,
    };
    let shade = egui::Color32::from_black_alpha(110);
    let moving = matches!(grip, Some(Grip::Sheet | Grip::Stem));
    let fill = match (moving, dragging) {
        (true, true) => 30,
        (true, false) => 40,
        (false, _) => 12,
    };
    let outline: Vec<egui::Pos2> = handle.outline.iter().map(|&p| at(p)).collect();
    painter.add(egui::Shape::convex_polygon(
        outline.clone(),
        egui::Color32::from_rgba_unmultiplied(plain.r(), plain.g(), plain.b(), fill),
        egui::Stroke::NONE,
    ));
    painter.add(egui::Shape::closed_line(
        outline.clone(),
        egui::Stroke::new(3.0, shade),
    ));
    painter.add(egui::Shape::closed_line(
        outline,
        egui::Stroke::new(if moving { 2.0 } else { 1.3 }, plain),
    ));
    let (foot, knob) = (at(handle.anchor_at), at(handle.knob_at));
    let stem = if grip == Some(Grip::Stem) { 3.5 } else { 2.5 };
    painter.line_segment([foot, knob], egui::Stroke::new(stem + 2.0, shade));
    painter.line_segment([foot, knob], egui::Stroke::new(stem, color));
    painter.circle_filled(foot, 3.0, color);
    let radius = if grip == Some(Grip::Knob) {
        KNOB + 1.5
    } else {
        KNOB
    };
    painter.circle_filled(knob, radius + 1.5, shade);
    painter.circle(
        knob,
        radius,
        color,
        egui::Stroke::new(1.5, egui::Color32::WHITE),
    );
    if let Some(label) = label {
        let galley = painter.layout_no_wrap(
            label,
            egui::FontId::proportional(12.0),
            egui::Color32::WHITE,
        );
        let corner = knob + egui::vec2(radius + 8.0, -0.5 * galley.size().y);
        let back = egui::Rect::from_min_size(corner, galley.size()).expand2(egui::vec2(5.0, 2.0));
        painter.rect_filled(back, 3.0, egui::Color32::from_black_alpha(170));
        painter.galley(corner, galley, egui::Color32::WHITE);
    }
}

/// A plane in words: the coordinate it is at where it lies across an
/// axis, else its normal and its distance from the origin along it.
fn plane_text(clip: &Clip, bounds: &crate::clip::Bounds) -> String {
    let plane = clip.plane(bounds);
    match clip.axis() {
        Some((axis, forwards)) => {
            let at = if forwards {
                plane.offset
            } else {
                -plane.offset
            };
            format!("{} = {}", ["x", "y", "z"][axis], number(at))
        }
        None => format!(
            "normal {} · at {}",
            crate::words::position(plane.normal),
            number(plane.offset)
        ),
    }
}

/// The scale of the colors of the cells, in the lower right corner of the
/// 3D view.
fn angle_legend(ui: &mut egui::Ui, view: egui::Rect) {
    use crate::scene::{GREEN_FROM, angle_srgb};
    let (width, height, pad) = (190.0, 10.0, 8.0);
    let font = egui::FontId::proportional(11.5);
    let text = ui.visuals().text_color();
    let frame = egui::Rect::from_min_size(
        egui::pos2(
            view.right() - 16.0 - width - 2.0 * pad,
            view.bottom() - 16.0 - height - 2.0 * pad - 32.0,
        ),
        egui::vec2(width + 2.0 * pad, height + 2.0 * pad + 32.0),
    );
    let bar = egui::Rect::from_min_size(
        frame.min + egui::vec2(pad, pad + 16.0),
        egui::vec2(width, height),
    );
    let painter = ui.painter().with_clip_rect(view);
    painter.rect_filled(frame, 4.0, ui.visuals().window_fill.gamma_multiply(0.85));
    painter.text(
        frame.min + egui::vec2(pad, pad - 2.0),
        egui::Align2::LEFT_TOP,
        "Smallest angle of a cell",
        font.clone(),
        text,
    );
    // The bar, a slice for every degree.
    let slices = GREEN_FROM as usize;
    for k in 0..slices {
        let at = |k: usize| bar.left() + width * k as f32 / slices as f32;
        let [r, g, b] = angle_srgb(k as f32 + 0.5).map(|c| (255.0 * c).round() as u8);
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(at(k), bar.top()),
                egui::pos2(at(k + 1) + 0.5, bar.bottom()),
            ),
            0.0,
            egui::Color32::from_rgb(r, g, b),
        );
    }
    for (degrees, label, align) in [
        (0.0, "0°", egui::Align2::LEFT_TOP),
        (30.0, "30°", egui::Align2::CENTER_TOP),
        (GREEN_FROM, "70° and more", egui::Align2::RIGHT_TOP),
    ] {
        let x = bar.left() + width * degrees / GREEN_FROM;
        painter.text(
            egui::pos2(x, bar.bottom() + 3.0),
            align,
            label,
            font.clone(),
            text,
        );
    }
    ui.interact(
        frame,
        egui::Id::unique("angle legend"),
        egui::Sense::hover(),
    )
    .on_hover_text(
        "The color of a cell tells its smallest angle: for a tetrahedron, the smallest \
             dihedral angle; for a pyramid, the smallest angle between its faces; for a \
             prism or a hexahedron of the layers, the angle whose sine is its scaled \
             Jacobian.",
    );
}

/// What is asked of the links of the selected ridges.
#[derive(Debug, Clone, Copy, PartialEq)]
enum LinkAsk {
    Link(LinkSame),
    Unlink,
    /// Select the ridges linked to the first, itself among them.
    SelectLinked,
}

/// What linking ridges does, keeping `same` alike, with the settings of
/// ridge `id`.
fn link_hover(same: LinkSame, id: u32) -> String {
    let what = match same {
        LinkSame::Segments => {
            "from now on they have the same number of segments, and a change to one of them is \
             a change to all. Unless a number is set, they get the mean of the numbers they \
             would have each."
        }
        LinkSame::Size => {
            "from now on their segments are as long, so that longer ridges have more of them, \
             and a change to one of them is a change to all. Unless a length is set, they get \
             the least of their target lengths."
        }
    };
    format!(
        "Link the selected ridges: {what} They take the settings of ridge {id}. The links they \
         are in become one: the ridges linked to them are linked to all."
    )
}

/// The ridges `selected` with `ridge` first, or `ridge` alone if it is not
/// among them: what the menu of a right-clicked ridge works on.
fn first_then(ridge: usize, selected: &BTreeSet<usize>) -> Vec<usize> {
    if !selected.contains(&ridge) {
        return vec![ridge];
    }
    std::iter::once(ridge)
        .chain(selected.iter().copied().filter(|&r| r != ridge))
        .collect()
}

/// The menu of a ridge that was right-clicked, in the 3D view or in the
/// outliner: the links of the ridges `chosen`, by place, that ridge first,
/// whose settings the others take.
fn ridge_menu(ui: &mut egui::Ui, document: &Document, chosen: &[usize]) -> Option<LinkAsk> {
    let &[first, ..] = chosen else {
        ui.close();
        return None;
    };
    let id = document.info.ridges[first].id;
    let linked = chosen.iter().any(|&r| document.ridge_link(r).is_some());
    let mut asked = None;
    for (same, label) in [
        (LinkSame::Segments, "Link: same number of segments"),
        (LinkSame::Size, "Link: same segment length"),
    ] {
        if ui
            .add_enabled(chosen.len() >= 2, egui::Button::new(label))
            .on_hover_text(link_hover(same, id))
            .on_disabled_hover_text("Select two ridges or more to link them: Shift-click adds one.")
            .clicked()
        {
            asked = Some(LinkAsk::Link(same));
        }
    }
    if ui
        .add_enabled(linked, egui::Button::new("Unlink"))
        .on_hover_text("Take the selected ridges out of their links. They keep their settings.")
        .clicked()
    {
        asked = Some(LinkAsk::Unlink);
    }
    if ui
        .add_enabled(
            document.ridge_link(first).is_some(),
            egui::Button::new("Select the linked ridges"),
        )
        .on_hover_text(format!("Select the ridges linked to ridge {id}, and it."))
        .clicked()
    {
        asked = Some(LinkAsk::SelectLinked);
    }
    if asked.is_some() {
        ui.close();
    }
    asked
}

/// The link of the selected ridges: buttons to link them and to take them
/// out of their links; under them, what the first selected ridge is
/// linked to.
fn link_ui(ui: &mut egui::Ui, document: &Document, chosen: &[usize]) -> Option<LinkAsk> {
    let mut asked = None;
    let linked = chosen.iter().any(|&r| document.ridge_link(r).is_some());
    ui.horizontal(|ui| {
        ui.label("Link");
        let id = chosen.first().map(|&first| document.info.ridges[first].id);
        for (same, label) in [(LinkSame::Segments, "Segments"), (LinkSame::Size, "Size")] {
            let button = ui.add_enabled(chosen.len() >= 2, egui::Button::new(label));
            let button = match id {
                Some(id) => button.on_hover_text(link_hover(same, id)),
                None => button,
            };
            if button
                .on_disabled_hover_text("Select two ridges or more to link them.")
                .clicked()
            {
                asked = Some(LinkAsk::Link(same));
            }
        }
        if ui
            .add_enabled(linked, egui::Button::new("Unlink"))
            .on_hover_text("Take the selected ridges out of their links. They keep their settings.")
            .clicked()
        {
            asked = Some(LinkAsk::Unlink);
        }
    });
    if let Some(&first) = chosen.first()
        && let Some(link) = document.ridge_link(first)
    {
        let others: Vec<u32> = (document.linked_ridges(first).into_iter())
            .filter(|&r| r != first)
            .map(|r| document.info.ridges[r].id)
            .collect();
        let same = match link.same {
            LinkSame::Segments => "number of segments",
            LinkSame::Size => "segment length",
        };
        let whose = match chosen {
            [_] => String::new(),
            _ => format!("Ridge {}: ", document.info.ridges[first].id),
        };
        ui.weak(format!(
            "{whose}the same {same} as {}",
            numbered("ridge", &others, 6)
        ));
    }
    asked
}

/// The layers along the selected ridges (theory: layers 5.1): a patch
/// beside them is ticked to have layers along every selected ridge it
/// lies beside, and the values apply to all sides of the selected
/// ridges that have layers. Returns a message for the status bar, and
/// the patch whose line the pointer is on.
fn layers_ui(
    ui: &mut egui::Ui,
    document: &mut Document,
    chosen: &[usize],
    layer_setting: &mut Option<LayerSetting>,
    apart: &mut bool,
    kept: &mut Option<LayerSetting>,
    settled: &mut bool,
) -> (Option<Result<String, String>>, Option<usize>) {
    let mut message = None;
    let mut hovered = None;
    ui.strong("Layers along ridges")
        .on_hover_text("Rows of thin quadrilaterals on the surface, along the ridges.");
    // The sides of the selected ridges, by the patch they face.
    let mut by_patch: std::collections::BTreeMap<u32, Vec<(usize, RidgeSide)>> =
        std::collections::BTreeMap::new();
    for &ridge in chosen {
        for side in RidgeSide::BOTH {
            if let Some(patch) = document
                .ridge_sides
                .get(ridge)
                .and_then(|s| s[side.index()])
            {
                by_patch.entry(patch).or_default().push((ridge, side));
            }
        }
    }
    let has = |document: &Document, (ridge, side): (usize, RidgeSide)| {
        document.ridge_layers(ridge).side(side)
    };
    // The sides of the selected ridges that have layers.
    let layered: Vec<(usize, RidgeSide)> = by_patch
        .values()
        .flatten()
        .copied()
        .filter(|&key| has(document, key).is_some())
        .collect();
    // The shortest spacing of the grid points of the selected ridges: the
    // triangles beside them are about as long.
    let spacing = chosen
        .iter()
        .map(|&r| document.grid_info.ridges[r].min_spacing)
        .reduce(f64::min)
        .unwrap_or(document.segment_size());
    // The values that "Every side with layers" copies.
    let before = layered.first().and_then(|&key| has(document, key));
    // The patches beside the selected ridges have their values together,
    // in one set of fields, or each its own: the layers on the two sides
    // of a ridge can differ. They are apart whenever they differ.
    let differing = {
        let mut values = layered.iter().filter_map(|&key| has(document, key));
        let first = values.next();
        values.any(|other| Some(other) != first)
    };
    if by_patch.len() > 1 {
        let mut each = *apart || differing;
        ui.add_enabled_ui(!differing, |ui| {
            ui.checkbox(&mut each, "Separate values for each patch")
                .on_hover_text(
                    "Set the layers in every patch beside the selected ridges by \
                     themselves. Without this, one set of values is for all of them.",
                )
                .on_disabled_hover_text(
                    "The layers in these patches differ, so each has its own values. To \
                     set them together again, copy the values of one and paste them on \
                     the others.",
                );
        });
        if !differing {
            *apart = each;
        }
    }
    let each = by_patch.len() > 1 && (*apart || differing);
    for (&patch, sides) in &by_patch {
        let with: Vec<(usize, RidgeSide)> = sides
            .iter()
            .copied()
            .filter(|&key| has(document, key).is_some())
            .collect();
        let mut on = with.len() == sides.len();
        let some = !with.is_empty() && !on;
        // The whole line switches the layers, not the box alone.
        let line = ui.horizontal(|ui| {
            let checkbox = ui.add(egui::Checkbox::new(&mut on, "").indeterminate(some));
            let click = egui::Sense::click();
            let square = swatch(ui, crate::scene::patch_swatch(patch), click);
            let label = ui.add(egui::Label::new(format!("Layers in patch {patch}")).sense(click));
            let height = ui.spacing().interact_size.y;
            let (_, rest) = ui.allocate_exact_size(egui::vec2(ui.available_width(), height), click);
            let clicked = square.clicked() || label.clicked() || rest.clicked();
            if clicked {
                on = !on;
            }
            checkbox.changed() || clicked
        });
        let toggled = line.inner;
        let line = line.response.on_hover_text(
            "Layers in this patch, along every selected ridge it lies beside: click the line \
             to set them or take them away. While the pointer is on it, the view shows the \
             patch alone.",
        );
        if line.contains_pointer() {
            hovered = Some(patch as usize);
        }
        // How the layers end at the corners of the patch at the ends of
        // the selected ridges (layers 6.2; 5.1, input 7).
        if !with.is_empty()
            && let Some(change) = corner_ends_ui(ui, document, patch, chosen)
        {
            let (point, along) = change;
            message = Some(
                document
                    .set_corner_end(point, patch as usize, along)
                    .map(|()| match along {
                        Some(true) => "The layers end along the ridge beside them there".into(),
                        Some(false) => {
                            "The layers do not end along the ridge beside them there".into()
                        }
                        None => "The angle decides how the layers end there".into(),
                    }),
            );
            *settled = true;
        }
        let of_patch = with.first().and_then(|&key| has(document, key));
        if toggled {
            // New layers start with the values of the layers of the patch,
            // else, where the patches are set together, of the layers
            // here; else of those they would meet at the ends of ridges,
            // which they must agree with (layers 6.2); else with those
            // set last.
            let setting = on.then(|| {
                of_patch
                    .or(before.filter(|_| !each))
                    .or_else(|| document.layers_to_meet(sides))
                    .or(*layer_setting)
                    .unwrap_or(LayerSetting {
                        first_height: two_digits(spacing / 10.0),
                        growth: 1.2,
                        layers: 10,
                    })
            });
            if let Err(e) = document.set_layers(sides, setting) {
                message = Some(Err(e));
            }
            *settled = true;
        }
        let Some(before) = of_patch.filter(|_| each) else {
            continue;
        };
        let mixed = mixed_values(with.iter().filter_map(|&key| has(document, key)));
        let mut setting = before;
        ui.indent(("layers in patch", patch), |ui| {
            setting = layer_values_ui(ui, patch, before, mixed, spacing, settled, kept);
        });
        if setting != before {
            if let Err(e) = document.set_layers(&with, Some(setting)) {
                message = Some(Err(e));
            }
            // What new layers elsewhere start with.
            *layer_setting = Some(setting);
        }
    }
    // One set of fields for the layers in all the patches.
    if let Some(before) = before.filter(|_| !each) {
        let mixed = mixed_values(layered.iter().filter_map(|&key| has(document, key)));
        let setting = layer_values_ui(ui, u32::MAX, before, mixed, spacing, settled, kept);
        if setting != before {
            if let Err(e) = document.set_layers(&layered, Some(setting)) {
                message = Some(Err(e));
            }
            *layer_setting = Some(setting);
        }
    }
    // The layers as the surface mesh will make them, on the selected sides.
    let ids: BTreeSet<u32> = chosen
        .iter()
        .map(|&r| document.graph.ridges[r].id)
        .collect();
    let drawn: Vec<&SideLayers> = document
        .layer_preview
        .sides
        .iter()
        .filter(|side| ids.contains(&side.ridge))
        .collect();
    if !drawn.is_empty() {
        let least = drawn.iter().map(|side| side.least).min().unwrap_or(0);
        let most = drawn.iter().map(|side| side.most).max().unwrap_or(0);
        let wanted = drawn.iter().map(|side| side.wanted).max().unwrap_or(0);
        let made = if least == most {
            format!("{most} of {}", count(wanted as usize, "layer"))
        } else {
            format!("{least} - {most} of {}", count(wanted as usize, "layer"))
        };
        ui.horizontal(|ui| {
            ui.label("Drawn");
            ui.label(made);
        })
        .response
        .on_hover_text(
            "The layers drawn in the view, as the surface mesh will make them. \
             Fewer are made where they would leave the patch or make a face that is \
             not valid; where they meet other layers, the surface mesh makes fewer \
             still.",
        );
    }
    ui.horizontal(|ui| {
        ui.add_enabled_ui(!layered.is_empty(), |ui| {
            if ui
                .button("Remove layers")
                .on_hover_text("Take the layers away from every side of the selected ridges.")
                .clicked()
            {
                if let Err(e) = document.set_layers(&layered, None) {
                    message = Some(Err(e));
                }
                *settled = true;
            }
        });
        ui.add_enabled_ui(!layered.is_empty(), |ui| {
            ui.menu_button("Copy to", |ui| {
                let mut targets = None;
                for (&patch, sides) in &by_patch {
                    // The values of the layers in the patch.
                    let Some(values) = sides.iter().find_map(|&key| has(document, key)) else {
                        continue;
                    };
                    if ui
                        .button(format!("Every ridge beside patch {patch}"))
                        .on_hover_text(
                            "Layers with the values of this patch along the whole border \
                             of the patch, on the side of every ridge that faces it.",
                        )
                        .clicked()
                    {
                        targets = Some((document.sides_facing(patch), values));
                    }
                    if by_patch.len() > 1
                        && ui
                            .button(format!("The other patches here, from patch {patch}"))
                            .on_hover_text(
                                "The values of this patch for the layers in the other \
                                 patches beside the selected ridges.",
                            )
                            .clicked()
                    {
                        targets = Some((layered.clone(), values));
                    }
                }
                if let Some(values) = before
                    && ui
                        .button("Every side with layers")
                        .on_hover_text(
                            "The values of the first patch here for all the layers, on \
                             every ridge.",
                        )
                        .clicked()
                {
                    targets = Some((document.layered_sides(), values));
                }
                if let Some((targets, values)) = targets {
                    if let Err(e) = document.set_layers(&targets, Some(values)) {
                        message = Some(Err(e));
                    }
                    *settled = true;
                    ui.close();
                }
            })
            .response
            .on_hover_text("Give other sides of ridges the values of the layers here.");
        });
    });
    if document.layer_problem.is_some() {
        ui.horizontal(|ui| {
            crate::icons::warning(ui);
            ui.weak("The layers do not fit: see Messages.");
        });
    }
    (message, hovered)
}

/// The corners of `patch` at the ends of the `chosen` ridges where layers
/// end, as a table that is folded until it is opened: a row for each
/// corner, with the angle of the patch there, and a box that tells whether
/// the layers end along the ridge beside them, which a click sets for the
/// corner (layers 5.1, input 7); where it is set, Auto lets the angle
/// decide again. Returns the corner, a point of the mesh, and what is to
/// be set there.
fn corner_ends_ui(
    ui: &mut egui::Ui,
    document: &Document,
    patch: u32,
    chosen: &[usize],
) -> Option<(u32, Option<bool>)> {
    let mut change = None;
    let corners: Vec<_> = document
        .patch_corners
        .iter()
        .filter(|corner| corner.patch == patch && corner.ridges.iter().any(|r| chosen.contains(r)))
        .collect();
    if corners.is_empty() {
        return None;
    }
    let along_hint = "Ticked, the layers end along the ridge beside them at this corner: \
                      their side lies on it, and with layers on it too they meet in a \
                      block. Not ticked, they go down to none at the corner, or around it \
                      if the ridge beside has layers too. Unless it is set here, the angle \
                      of the patch at the corner decides: from 45 to 135 degrees along \
                      the ridge beside.";
    ui.indent(("corners where layers end", patch), |ui| {
        egui::CollapsingHeader::new(format!("Corners where the layers end ({})", corners.len()))
            .id_salt(("corners where layers end", patch))
            .default_open(false)
            .show(ui, |ui| {
                egui::Grid::new(("corner ends", patch))
                    .num_columns(4)
                    .striped(true)
                    .show(ui, |ui| {
                        ui.weak("Corner");
                        ui.weak("Angle");
                        ui.weak("Along the ridge beside").on_hover_text(along_hint);
                        ui.weak("");
                        ui.end_row();
                        for corner in corners {
                            let at = document
                                .graph
                                .corners
                                .iter()
                                .position(|c| c.point == corner.point)
                                .unwrap_or(0);
                            ui.label(at.to_string());
                            ui.label(format!("{}°", number(corner.angle)));
                            let mut along = corner.along;
                            if ui
                                .checkbox(&mut along, "")
                                .on_hover_text(along_hint)
                                .changed()
                            {
                                change = Some((corner.point, Some(along)));
                            }
                            match corner.set {
                                Some(_) => {
                                    if ui
                                        .small_button("Auto")
                                        .on_hover_text("Let the angle at the corner decide again.")
                                        .clicked()
                                    {
                                        change = Some((corner.point, None));
                                    }
                                }
                                None => {
                                    ui.weak("auto").on_hover_text(
                                        "Decided by the angle at the corner, as nothing is set.",
                                    );
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
    });
    change
}

/// Whether layers differ in their first height, their growth and their
/// number.
fn mixed_values(settings: impl Iterator<Item = LayerSetting>) -> [bool; 3] {
    let mut mixed = [false; 3];
    let mut first = None;
    for setting in settings {
        let first = first.get_or_insert(setting);
        mixed[0] |= setting.first_height != first.first_height;
        mixed[1] |= setting.growth != first.growth;
        mixed[2] |= setting.layers != first.layers;
    }
    mixed
}

/// The fields of the values of layers along ridges, with the figure of
/// their cells beside them and, below, the shape of the outermost cell
/// and the buttons that act on the values. `before` are the values as
/// they are, `mixed` tells in which of them the layers differ, and `kept`
/// are the values that Copy keeps for Paste. Returns the values as they
/// are set now.
fn layer_values_ui(
    ui: &mut egui::Ui,
    id: u32,
    before: LayerSetting,
    mixed: [bool; 3],
    spacing: f64,
    settled: &mut bool,
    kept: &mut Option<LayerSetting>,
) -> LayerSetting {
    let mut setting = before;
    ui.horizontal(|ui| {
        egui::Grid::new(("layer values", id))
            .num_columns(2)
            .show(ui, |ui| {
                ui.label("First height");
                let field = ui
                    .add(dash(
                        number_field(&mut setting.first_height)
                            .speed(before.first_height * 0.01)
                            .range(1e-12..=f64::MAX),
                        mixed[0],
                    ))
                    .on_hover_text("The height of the first layer, next to the ridge.");
                *settled |= field.drag_stopped() || field.lost_focus();
                ui.end_row();
                ui.label("Growth ratio");
                let field = ui
                    .add(dash(
                        number_field(&mut setting.growth)
                            .speed(0.005)
                            .range(0.5..=3.0),
                        mixed[1],
                    ))
                    .on_hover_text("The height of a layer divided by that of the one below it.");
                *settled |= field.drag_stopped() || field.lost_focus();
                ui.end_row();
                ui.label("Layers");
                let field = ui
                    .add(dash(
                        egui::DragValue::new(&mut setting.layers)
                            .speed(0.1)
                            .range(1..=200),
                        mixed[2],
                    ))
                    .on_hover_text(
                        "The number of layers. Fewer are made only where they would \
                         leave the patch, make a face that is not valid, or meet \
                         other layers; the result tells where.",
                    );
                *settled |= field.drag_stopped() || field.lost_focus();
                ui.end_row();
                ui.label("Thickness");
                ui.label(number(setting.total()));
                ui.end_row();
            });
        stack_figure(ui, &setting, spacing);
    });
    stack_numbers(ui, &setting, spacing);
    ui.horizontal(|ui| {
        // As many layers as bring the outermost cell nearest to a
        // square, with the first height and the growth as they are.
        let fitting = layers_to_fit(&setting, spacing);
        let differs = fitting.is_some_and(|layers| layers != f64::from(setting.layers));
        if ui
            .add_enabled(differs, egui::Button::new("Match spacing"))
            .on_hover_text(
                "Set the number of layers so that the last layer is as nearly as \
                 tall as the grid points of the ridge are apart: the triangles \
                 beyond the layers then follow them evenly. The first height and \
                 the growth ratio stay.",
            )
            .on_disabled_hover_text(
                "The last layer is as near to the spacing as the number of layers \
                 can bring it; with a growth ratio of 1 or less, layers do not get taller.",
            )
            .clicked()
            && let Some(layers) = fitting
        {
            setting.layers = layers as _;
            *settled = true;
        }
        // The values go from here to other layers by way of Copy and
        // Paste: to the other side of a ridge, to other ridges, or to
        // volume layers.
        if let Some(pasted) = copy_paste_ui(ui, setting, kept, true) {
            setting = pasted;
            *settled = true;
        }
    });
    setting
}

/// Copy and Paste of the values of layers, as icons: `setting` are the
/// values shown, and `kept` those copied, which layers along ridges and
/// volume layers share. Returns the values to paste, when Paste is
/// clicked; `can_paste`, whether there is something to paste them on.
fn copy_paste_ui(
    ui: &mut egui::Ui,
    setting: LayerSetting,
    kept: &mut Option<LayerSetting>,
    can_paste: bool,
) -> Option<LayerSetting> {
    let copied = |k: &LayerSetting| {
        format!(
            "first height {}, growth ratio {}, {}",
            number(k.first_height),
            number(k.growth),
            count(k.layers as usize, "layer")
        )
    };
    if glyph_button(ui, Glyph::Copy, "", false)
        .on_hover_text(format!("Copy: {}.", copied(&setting)))
        .clicked()
    {
        *kept = Some(setting);
    }
    let mut pasted = None;
    ui.add_enabled_ui(can_paste && kept.is_some(), |ui| {
        let hint = match kept {
            Some(k) => format!("Paste: {}.", copied(k)),
            None => "Paste: nothing is copied yet.".to_string(),
        };
        if glyph_button(ui, Glyph::Paste, "", false)
            .on_hover_text(hint.clone())
            .on_disabled_hover_text(hint)
            .clicked()
        {
            pasted = *kept;
        }
    });
    pasted
}

/// The cells of the layers of `setting` on one segment of the ridge, in
/// their true shape: as wide as the grid points of the ridge are apart
/// (`spacing`) and as tall as each layer. The outermost cell, framed, is
/// the one to look at: the triangles beyond it are about as long as it is
/// wide (theory: layers 5.2, L6).
fn stack_figure(ui: &mut egui::Ui, setting: &LayerSetting, spacing: f64) {
    let heights: Vec<f64> = (1..=setting.layers as usize)
        .map(|k| setting.height(k))
        .collect();
    let (wide, tall) = (84.0, 72.0);
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(wide + 12.0, tall + 8.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    // One scale both ways, so that the cells have their shape.
    let scale = (f64::from(tall) / setting.total()).min(f64::from(wide) / spacing);
    let base = rect.bottom() - 4.0;
    // In the middle of its place, however narrow the cells are.
    let width = (spacing * scale) as f32;
    let left = rect.center().x - 0.5 * width;
    let mut z = base;
    let line = ui.visuals().text_color();
    for (k, &h) in heights.iter().enumerate() {
        let dz = (h * scale) as f32;
        let cell = egui::Rect::from_min_max(egui::pos2(left, z - dz), egui::pos2(left + width, z));
        let outermost = k + 1 == heights.len();
        let alpha = if outermost { 0.95 } else { 0.4 };
        painter.rect_filled(cell, 0.0, LAYER_COLOR.gamma_multiply(alpha));
        if outermost {
            let stroke = egui::Stroke::new(1.0, line);
            painter.rect_stroke(cell, 0.0, stroke, egui::StrokeKind::Inside);
        } else if dz > 2.0 {
            painter.hline(left..=left + width, z - dz, egui::Stroke::new(0.5, line));
        }
        z -= dz;
    }
    painter.hline(
        rect.left()..=rect.right(),
        base,
        egui::Stroke::new(2.0, line),
    );
    response.on_hover_text(format!(
        "The cells of the layers on one segment of the ridge, in their shape as they are \
         set: as wide as the shortest spacing of the grid points of the ridge ({}), and \
         as tall as each layer. The outermost cell, framed, meets the triangles beyond the \
         layers, which are about as long as it is wide: with a height near its width they \
         follow it evenly. Layers taller than that are made all the same.",
        number(spacing)
    ));
}

/// The shape of the outermost cell of the figure in numbers, on a line of
/// its own: its height, and its height divided by its width, the spacing
/// of the grid points.
fn stack_numbers(ui: &mut egui::Ui, setting: &LayerSetting, spacing: f64) {
    let last = setting.height(setting.layers as usize);
    let ratio = last / spacing;
    let (taller, warn) = (ratio > 1.0, ui.visuals().warn_fg_color);
    let color = if taller {
        warn
    } else {
        ui.visuals().text_color()
    };
    ui.horizontal(|ui| {
        let (square, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
        ui.painter()
            .rect_filled(square, 0.0, LAYER_COLOR.gamma_multiply(0.95));
        ui.add(
            egui::Label::new(
                egui::RichText::new(format!(
                    "Last layer: height {}, height / spacing {}",
                    number(last),
                    number(ratio)
                ))
                .color(color),
            )
            .wrap(),
        )
        .on_hover_text(if taller {
            "The outermost cell: the height of the last layer, and that divided by the \
             spacing of the grid points of the ridge. The last layer is taller than the \
             grid points are apart."
        } else {
            "The outermost cell: the height of the last layer, and that divided by the \
             spacing of the grid points of the ridge."
        });
    });
}

/// The number of layers, from 1 to 200, with which the last layer of
/// `setting` is nearest in height to `spacing`, in proportion: `None` where
/// the layers do not get taller.
fn layers_to_fit(setting: &LayerSetting, spacing: f64) -> Option<f64> {
    let (first, growth) = (setting.first_height, setting.growth);
    if !(growth > 1.0 && first > 0.0 && spacing > 0.0) {
        return None;
    }
    let steps = ((spacing / first).ln() / growth.ln()).round();
    Some((1.0 + steps).clamp(1.0, 200.0))
}

/// `x` rounded to two significant digits.
fn two_digits(x: f64) -> f64 {
    if !(x.is_finite() && x > 0.0) {
        return x;
    }
    let scale = 10f64.powi(1 - x.log10().floor() as i32);
    (x * scale).round() / scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_page_shows_one_panel_at_a_time() {
        let of = |x, y| Arrangement::of(egui::vec2(x, y), true);
        assert_eq!(of(390.0, 664.0), Arrangement::Tall);
        assert_eq!(of(844.0, 340.0), Arrangement::Flat);
        assert_eq!(of(820.0, 1180.0), Arrangement::Tall);
        assert_eq!(of(1280.0, 800.0), Arrangement::Wide);
        // The keyboard of the screen does not turn a phone on its side.
        assert_eq!(of(390.0, 330.0), Arrangement::Tall);
        // The window on a computer keeps its panels.
        let small = egui::vec2(390.0, 664.0);
        assert_eq!(Arrangement::of(small, false), Arrangement::Wide);
    }

    #[test]
    fn the_panel_and_the_view_of_a_small_page_both_stay_in_sight() {
        let tall = |wanted| Arrangement::Tall.sheet_size(wanted, 500.0);
        assert_eq!(tall(200.0), 200.0);
        assert_eq!(tall(-50.0), 80.0);
        assert_eq!(tall(900.0), 440.0);
        let flat = |wanted| Arrangement::Flat.sheet_size(wanted, 700.0);
        assert_eq!(flat(300.0), 300.0);
        assert_eq!(flat(10.0), 280.0);
        assert_eq!(flat(900.0), 540.0);
        // With the keyboard of the screen there may be no room for both.
        assert_eq!(Arrangement::Tall.sheet_size(250.0, 100.0), 80.0);
    }

    // A finger on the grip changes the size at once, from what it was; on
    // the panel beneath, the same way scrolls.
    #[test]
    fn dragging_the_grip_tells_how_much_larger_the_panel_is_to_be() {
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(400.0, 600.0));
        let mut fingers = Fingers::default();
        let mut frame = |time: f64, phase: Option<(egui::TouchPhase, f32, f32)>, beside: bool| {
            let events = (phase.into_iter())
                .map(|(phase, x, y)| egui::Event::Touch {
                    device_id: egui::TouchDeviceId(0),
                    id: egui::TouchId(1),
                    phase,
                    pos: egui::pos2(x, y),
                    force: None,
                })
                .collect();
            let input = egui::RawInput {
                screen_rect: Some(screen),
                time: Some(time),
                events: fingers.follow(events, time, &[]),
                ..Default::default()
            };
            let mut pulled = None;
            let mut output = ctx.run_ui(input, |ui| pulled = sheet_grip(ui, beside));
            output.textures_delta.clear();
            pulled
        };
        use egui::TouchPhase::{End, Move, Start};
        for (beside, larger) in [(false, 40.0), (true, 25.0)] {
            assert_eq!(frame(0.0, None, beside), None);
            frame(0.1, Some((Start, 200.0, 300.0)), beside);
            assert_eq!(
                frame(0.2, Some((Move, 175.0, 260.0)), beside),
                Some(larger),
                "beside: {beside}"
            );
            assert_eq!(frame(0.3, Some((End, 175.0, 260.0)), beside), None);
        }
    }

    // Pressing Remove all ridges with ridges selected used to index ridges
    // that were gone.
    #[test]
    fn selection_of_ridges_that_are_gone_is_ignored() {
        let selected: BTreeSet<usize> = [2, 7, 9].into_iter().collect();
        assert_eq!(existing(&selected, 8), [2, 7]);
        assert!(existing(&selected, 0).is_empty());
    }

    // Unticked, the layers of the patches stay in the form, and ticking
    // the box again gives them back, not the values a new patch gets.
    #[test]
    fn layers_unticked_and_ticked_again_are_as_they_were() {
        let had = LayerSetting {
            first_height: 0.0045,
            growth: 1.2,
            layers: 5,
        };
        let mut fresh = Some(LayerSetting {
            first_height: 0.0021,
            growth: 1.2,
            layers: 10,
        });
        assert_eq!(tick_layers(false, had, &mut fresh), None);
        assert_eq!(fresh, Some(had));
        // The form shows the values a new patch gets: those it had.
        let shown = fresh.expect("kept");
        assert_eq!(tick_layers(true, shown, &mut fresh), Some(had));
    }

    #[test]
    fn patches_are_selected_by_clicks_with_shift_and_ctrl() {
        let set = |items: &[usize]| items.iter().copied().collect::<BTreeSet<usize>>();
        // Listed by part: 4, 2, 7 in the first, 0, 5 in the second.
        let order = [4, 2, 7, 0, 5];
        // A plain click selects the patch alone, and again takes it away.
        let (chosen, anchor) = click_select(&order, &set(&[2, 0]), None, 7, false, false);
        assert_eq!((chosen.clone(), anchor), (set(&[7]), Some(7)));
        let (chosen, anchor) = click_select(&order, &chosen, anchor, 7, false, false);
        assert_eq!((chosen, anchor), (set(&[]), Some(7)));
        // Ctrl adds a patch, and takes it away.
        let (chosen, anchor) = click_select(&order, &set(&[4]), Some(4), 0, false, true);
        assert_eq!((chosen.clone(), anchor), (set(&[4, 0]), Some(0)));
        let (chosen, _) = click_select(&order, &chosen, anchor, 4, false, true);
        assert_eq!(chosen, set(&[0]));
        // Shift selects from the anchor to the patch in the order of the
        // list, either way, in place of what was selected; the anchor stays.
        let (chosen, anchor) = click_select(&order, &set(&[5]), Some(2), 0, true, false);
        assert_eq!((chosen, anchor), (set(&[2, 7, 0]), Some(2)));
        let (chosen, _) = click_select(&order, &set(&[]), Some(0), 4, true, false);
        assert_eq!(chosen, set(&[4, 2, 7, 0]));
        // With Ctrl as well, the range is added to what was selected.
        let (chosen, _) = click_select(&order, &set(&[5]), Some(4), 2, true, true);
        assert_eq!(chosen, set(&[4, 2, 5]));
        // Without an anchor Shift adds the patch as Ctrl does.
        let (chosen, anchor) = click_select(&order, &set(&[5]), None, 2, true, false);
        assert_eq!((chosen, anchor), (set(&[2, 5]), Some(2)));
    }

    #[test]
    fn selected_patches_are_one_bit_each() {
        assert!(patch_bits([]).is_empty());
        assert_eq!(patch_bits([0, 3]), [0b1001]);
        assert_eq!(patch_bits([31, 32, 70]), [1 << 31, 1, 1 << 6]);
    }

    fn sample() -> Document {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        );
        Document::open(Path::new(path)).unwrap()
    }

    // A click on the volume layers selected the patch under them too, as
    // the patch was picked as if the layers were not there. A click where
    // the layers are the first thing seen picks the layers alone; where the
    // surface is in front of them, the patch.
    #[test]
    fn a_click_on_the_volume_layers_picks_them_and_not_the_patch_under_them() {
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
        let name = doc.layer_parts()[0].name.clone();
        let view = doc.layer_view(&name);
        doc.set_layer_view(
            &name,
            crate::document::LayerView {
                clipped: false,
                ..view
            },
        );
        // Seen along the normal of a triangle of the patch, from either
        // side: from the side the layers are on, they are in front of the
        // patch, and from the other, the patch is in front of them.
        let t = doc.graph.patches[0].triangles[0] as usize;
        let [a, b, c] = doc.mesh().corners(t).map(glam::DVec3::from);
        let at = (a + b + c) / 3.0;
        let normal = (b - a).cross(c - a).normalize().as_vec3();
        let size = Vec2::new(800.0, 600.0);
        let picked = [1.0, -1.0].map(|side| {
            let d = side * normal;
            let mut camera = Camera::fit_to(doc.scene.radius, doc.scene.origin, at, 0.3);
            camera.distance = 0.3;
            camera.yaw = d.y.atan2(d.x);
            camera.pitch = d.z.asin().clamp(-1.5, 1.5);
            let pointer = Pointer {
                reach: REACH,
                camera: &camera,
                scene: &doc.scene,
                position: 0.5 * size,
                view_size: size,
                cuts: &[],
                hidden: &[],
            };
            // The patch is under the pointer either way.
            let triangle = pick_triangle(doc.mesh(), &pointer).unwrap();
            assert_eq!(doc.graph.triangle_patch[triangle], 0);
            layers_under(&doc, &pointer, true, true)
        });
        let ours = Some(name);
        assert!(
            picked == [ours.clone(), None] || picked == [None, ours],
            "{picked:?}"
        );
    }

    // The fans along ridges were set in a table that named the ridges by
    // their numbers alone, which the view did not show. The ridges that
    // could have a fan are drawn in the view, and a click on one, there
    // where it is drawn, selects it, before the patch under it; with its
    // fan set, it is the same ridge, drawn as one that has a fan.
    #[test]
    fn a_ridge_that_could_have_a_fan_is_picked_where_it_is_drawn() {
        let mut doc = sample();
        doc.detect();
        doc.set_segment_size(0.25);
        doc.surface_max_size = 0.25;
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
        while !doc.poll_layers() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let rows = ridges_for_fans(&doc);
        let row = rows
            .iter()
            .find(|row| row.offered.is_some())
            .expect("a ridge that folds outwards between patches with layers");
        assert!(row.parts.is_none());
        let (ridge, id) = (row.ridge, row.id);
        // Seen from outside, with the pointer on a point in its middle.
        let points = &doc.graph.ridges[ridge].points;
        let at = glam::DVec3::from(doc.mesh().points[points[points.len() / 2] as usize]);
        let d = (at - doc.scene.origin).normalize().as_vec3();
        let mut camera = Camera::fit_to(doc.scene.radius, doc.scene.origin, at, 0.3);
        camera.distance = 0.3;
        camera.yaw = d.y.atan2(d.x);
        camera.pitch = d.z.asin().clamp(-1.5, 1.5);
        let size = Vec2::new(800.0, 600.0);
        let pointer = Pointer {
            reach: REACH,
            camera: &camera,
            scene: &doc.scene,
            position: 0.5 * size,
            view_size: size,
            cuts: &[],
            hidden: &[],
        };
        assert_eq!(fan_ridge_under(&doc, &pointer, &rows), Some(ridge));
        assert!(fan_about(row).contains("would fit"), "{}", fan_about(row));
        // Away from the ridges, nothing of them is picked.
        let away = Pointer {
            reach: REACH,
            position: Vec2::new(5.0, 5.0),
            ..pointer
        };
        assert_eq!(fan_ridge_under(&doc, &away, &rows), None);
        // With its fan set, it is the ridge that is picked still.
        doc.set_fans(&[ridge], Some(2)).unwrap();
        let rows = ridges_for_fans(&doc);
        let row = rows.iter().find(|row| row.id == id).expect("with its fan");
        assert_eq!(row.parts, Some(2));
        assert_eq!(FanLook::of(row, None, &BTreeSet::new()), FanLook::Fan);
        assert_eq!(
            FanLook::of(row, None, &BTreeSet::from([id])),
            FanLook::Selected
        );
        let pointer = Pointer {
            reach: REACH,
            camera: &camera,
            scene: &doc.scene,
            position: 0.5 * size,
            view_size: size,
            cuts: &[],
            hidden: &[],
        };
        assert_eq!(fan_ridge_under(&doc, &pointer, &rows), Some(ridge));
    }

    // The tag of a fan stands halfway along its ridge, on the surface:
    // along a straight ridge, in the middle of it, whatever its points.
    #[test]
    fn the_tag_of_a_fan_is_halfway_along_its_ridge() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/cases/cube.stl");
        let mut doc = Document::open(Path::new(path)).unwrap();
        doc.detect();
        let at = |p: u32| glam::DVec3::from(doc.mesh().points[p as usize]);
        for ridge in 0..doc.graph.ridges.len() {
            let points = &doc.graph.ridges[ridge].points;
            let (first, last) = (at(points[0]), at(*points.last().unwrap()));
            let middle = ridge_middle(&doc, ridge);
            assert!(middle.distance(0.5 * (first + last)) < 1e-12, "{middle}");
        }
    }

    // A box or sphere added around the parts is not selected: selected, it
    // would leave them faded (G2).
    #[test]
    fn a_box_or_sphere_that_is_added_is_not_selected() {
        let mut doc = sample();
        let mut part = Some(0);
        let shape = doc.default_box();
        let name = add_shape(&mut doc, shape, &mut part).unwrap();
        assert_eq!(part, None);
        assert_eq!(doc.project().parts.len(), 2);
        assert_eq!(doc.project().parts[1].name, name);
        let shape = doc.default_sphere();
        add_shape(&mut doc, shape, &mut part).unwrap();
        assert_eq!(part, None);
    }

    // The file a part came from is told by its name first; a long folder
    // is shortened in its middle.
    #[test]
    fn a_path_is_told_by_the_name_of_its_file_first() {
        assert_eq!(short_path(Path::new("/tmp/a.stl"), 42), "a.stl in /tmp");
        let path = Path::new("/media/someone/a/very/long/folder/of/many/parts/samples/body.stl");
        let short = short_path(path, 42);
        assert!(short.starts_with("body.stl in /media/"), "{short}");
        assert!(short.ends_with("/samples"), "{short}");
        assert!(short.contains('…'), "{short}");
        assert_eq!(short.chars().count(), 42 - 4 + 4, "{short}");
    }

    // The dots of the meshes tell what their Result tells: red where the
    // required properties do not hold, also while out of date.
    #[test]
    fn the_dot_of_a_mesh_is_red_where_it_lacks_the_required_properties() {
        assert_eq!(mesh_state(false, false), MeshState::Fails);
        assert_eq!(mesh_state(false, true), MeshState::Fails);
        assert_eq!(mesh_state(true, true), MeshState::OutOfDate);
        assert_eq!(mesh_state(true, false), MeshState::UpToDate);
    }

    // The row of the volume layers tells that they are set,
    // and when they are made.
    #[test]
    fn layers_that_are_set_are_told_before_they_are_made() {
        let mut doc = sample();
        assert_eq!(
            layers_state(&doc),
            (MeshState::None, "none set".to_string())
        );
        let setting = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 3,
        };
        doc.set_patch_layers(&[0], Some(setting)).unwrap();
        assert_eq!(
            layers_state(&doc),
            (
                MeshState::None,
                "set on 1 patch; made once the surface mesh is up to date".to_string()
            )
        );
    }

    // A failure whose reason the warnings tell already is not kept as an
    // error besides them, which would stay once the reason is gone (S4).
    #[test]
    fn a_failure_told_by_a_warning_is_not_kept_twice() {
        let mut messages = Messages::default();
        let line = surface_failed(&mut messages, "patch 0 cannot be a grid".into(), true);
        assert_eq!(messages.kept().count(), 0);
        assert!(line.contains("see Messages"), "{line}");
        surface_failed(&mut messages, "something else".into(), false);
        assert_eq!(messages.kept().count(), 1);
        // A later failure of the known kind leaves no error of the earlier.
        surface_failed(&mut messages, "patch 0 cannot be a grid".into(), true);
        assert_eq!(messages.kept().count(), 0);
    }
}
