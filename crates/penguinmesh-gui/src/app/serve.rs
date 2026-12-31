//! The window doing what AI clients ask for over their connection
//! (`docs/mcp-interface.md`, chapter 4; ADR 0020): between two frames,
//! through the functions that the person at the window reaches with the
//! pointer.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use eframe::egui;
use glam::{DVec3, Vec2};
use penguinmesh_core::score::Place;
use penguinmesh_mcp::link;
use serde_json::{Value, json};

use super::{
    App, Mode, Picture, fan_ridge_under, fewer_places, layers_under, patches_of, ridges_for_fans,
    triangle_of, turned_to,
};
use crate::act::Act;
use crate::action;
use crate::clip::Clip;
use crate::document::{ClipTarget, Document};
use crate::listen::{Listening, Request};
use crate::pick::{Pointer, pick_edge, pick_place, pick_ridge};
use crate::stroke::PointOrEdge;
use crate::tell;

/// The widest a picture is given unless another width is asked for: a
/// window on a screen of high resolution has more pixels than tell more.
const WIDEST: u32 = 1600;

/// The connection for AI clients, switched on.
pub(super) struct Ai {
    listening: Listening,
    /// What was asked for and is not begun, the oldest first.
    waiting: VecDeque<Request>,
    /// Lines being done, with who asked for them and what the ridges and
    /// parts were when they began.
    act: Option<(Request, Act, Shape)>,
    /// A picture of the window being taken.
    shot: Option<Shot>,
}

/// What selections hold on to: the numbers of the ridges, and how many
/// triangles and parts there are.
type Shape = (Vec<u32>, usize, usize);

/// The part of the window a picture shows.
#[derive(Clone, Copy, PartialEq)]
enum Area {
    Window,
    View,
}

struct Shot {
    request: Request,
    area: Area,
    widest: u32,
    /// The picture of the whole window, once the frame it was asked for
    /// in is drawn.
    taken: Arc<Mutex<Option<Arc<egui::ColorImage>>>>,
}

impl Ai {
    pub(super) fn surface_came(&mut self, outcome: &Result<(), String>) {
        if let Some((_, act, _)) = &mut self.act {
            act.surface_came(outcome);
        }
    }

    pub(super) fn volume_came(&mut self, outcome: &Result<(), String>) {
        if let Some((_, act, _)) = &mut self.act {
            act.volume_came(outcome);
        }
    }

    /// Whether a line of `act` is being done.
    pub(super) fn working(&self) -> bool {
        self.act.is_some()
    }
}

fn area_of(with: &Value) -> Area {
    match with.get("area").and_then(Value::as_str) {
        Some("view") => Area::View,
        _ => Area::Window,
    }
}

fn widest_of(with: &Value) -> u32 {
    let width = with.get("max_width").and_then(Value::as_u64);
    width.map_or(WIDEST, |width| width.clamp(64, 16_384) as u32)
}

/// The axes, as they are named.
const AXES: [&str; 3] = ["x", "y", "z"];

/// The position of the part of a name in the list of parts.
fn part_named(document: &Document, name: &str) -> Option<usize> {
    let mut parts = document.project().parts.iter();
    parts.position(|part| part.name == name)
}

/// The part and the patch of a key, PART:TRIANGLE.
fn patch_keyed(document: &Document, key: &Value) -> Result<(usize, usize), String> {
    key.as_str()
        .and_then(|key| key.split_once(':'))
        .and_then(|(part, triangle)| Some((part.parse().ok()?, triangle.parse().ok()?)))
        .and_then(|(part, triangle)| Some((part, document.patch_of_key(part, triangle)?)))
        .ok_or_else(|| format!("{key} is not a patch, as PART:TRIANGLE"))
}

fn three(value: &Value, what: &str) -> Result<DVec3, String> {
    let numbers: Option<Vec<f64>> = value
        .as_array()
        .map(|numbers| numbers.iter().filter_map(Value::as_f64).collect());
    match numbers.as_deref() {
        Some(&[x, y, z]) => Ok(DVec3::new(x, y, z)),
        _ => Err(format!("`{what}` takes three numbers")),
    }
}

impl App {
    /// Start with the connection for AI clients switched on, as the AI
    /// button of the window does.
    pub fn with_ai(mut self, on: bool) -> Self {
        self.ai_wanted = on;
        self
    }

    /// Whether the connection for AI clients is switched on.
    pub(super) fn ai_on(&self) -> bool {
        self.ai.is_some() || self.ai_wanted
    }

    /// Switch the connection for AI clients on or off (2.1).
    pub(super) fn switch_ai(&mut self, ctx: &egui::Context, on: bool) {
        self.ai_wanted = false;
        if !on {
            if self.ai.take().is_some() {
                self.journal.note("the AI connection is switched off");
                self.message = "The AI connection is switched off".into();
            }
            return;
        }
        if self.ai.is_some() {
            return;
        }
        let Some(folder) = link::folder() else {
            self.message = self.messages.fail(
                "AI connection",
                "There is no folder to tell pmesh-mcp where the window listens: neither \
                 XDG_RUNTIME_DIR nor HOME is set.",
            );
            return;
        };
        let wake = ctx.clone();
        let project = self.project_path();
        let started = crate::journal::stamp_now();
        match Listening::start(&folder, project, started, move || wake.request_repaint()) {
            Ok(listening) => {
                self.journal.note(&format!(
                    "the AI connection is switched on, at port {}",
                    listening.port()
                ));
                self.message = "The AI connection is switched on: pmesh-mcp can connect".into();
                self.messages.settle("AI connection");
                self.ai = Some(Ai {
                    listening,
                    waiting: VecDeque::new(),
                    act: None,
                    shot: None,
                });
            }
            Err(e) => {
                self.message = self.messages.fail(
                    "AI connection",
                    format!("The connection could not be switched on: {e}"),
                );
            }
        }
    }

    fn project_path(&self) -> Option<String> {
        let path = self.document.as_ref()?.path.as_ref()?;
        Some(path.display().to_string())
    }

    /// Do what was asked for over the connection, at the beginning of a
    /// frame (2.4): the lines that wait for a mesh go on, a picture that
    /// was taken is given, and what waits is done in its order.
    pub(super) fn serve_ai(&mut self, ctx: &egui::Context) {
        if self.ai_wanted {
            self.switch_ai(ctx, true);
        }
        let project = self.project_path();
        let Some(ai) = &mut self.ai else { return };
        ai.listening.set_project(project);
        while let Some(request) = ai.listening.next() {
            ai.waiting.push_back(request);
        }

        // Lines being done.
        if let Some((request, mut act, shape)) = ai.act.take() {
            let answer = match &mut self.document {
                Some(document) => act.advance(document),
                None => Some(json!({ "stopped": "the project was closed in the window" })),
            };
            match answer {
                Some(answer) => {
                    self.message = format!("AI connection: {}", act.line());
                    request.answer(Ok(answer));
                    if self.shape() != shape {
                        // The ridges or the parts are others than before.
                        self.clear_patches();
                        self.clear_interaction();
                    }
                }
                None => {
                    if let Some(ai) = &mut self.ai {
                        ai.act = Some((request, act, shape));
                    }
                }
            }
        }

        // A picture that was taken.
        if let Some(ai) = &mut self.ai
            && let Some(shot) = ai.shot.take()
        {
            let image = shot.taken.lock().ok().and_then(|taken| taken.clone());
            match image {
                Some(image) => {
                    let told = self.picture_of(ctx, &image, shot.area, shot.widest);
                    shot.request.answer(told);
                }
                None => ai.shot = Some(shot),
            }
        }

        // What waits, in its order. A picture is taken of one frame; the
        // next thing asked for waits until it is.
        loop {
            let Some(ai) = &mut self.ai else { return };
            if ai.shot.is_some() {
                break;
            }
            let Some(request) = ai.waiting.pop_front() else {
                break;
            };
            match request.tool.as_str() {
                "screenshot" => {
                    let taken: Arc<Mutex<Option<Arc<egui::ColorImage>>>> = Arc::default();
                    let (keep, wake) = (taken.clone(), ctx.clone());
                    ctx.request_screenshot(move |image| {
                        if let Ok(mut taken) = keep.lock() {
                            *taken = Some(image);
                        }
                        wake.request_repaint();
                    });
                    ai.shot = Some(Shot {
                        area: area_of(&request.with),
                        widest: widest_of(&request.with),
                        request,
                        taken,
                    });
                }
                "act" => self.begin_act(request),
                _ => {
                    let told = self.tell(ctx, &request.tool, &request.with);
                    request.answer(told);
                }
            }
        }
        // While something is under way, frames are drawn for it.
        if self
            .ai
            .as_ref()
            .is_some_and(|ai| ai.act.is_some() || ai.shot.is_some())
        {
            ctx.request_repaint_after(std::time::Duration::from_millis(30));
        }
    }

    fn shape(&self) -> Shape {
        match &self.document {
            Some(document) => (
                document.graph.ridges.iter().map(|ridge| ridge.id).collect(),
                document.mesh().triangles.len(),
                document.project().parts.len(),
            ),
            None => (Vec::new(), 0, 0),
        }
    }

    /// Begin to do lines (4.7), unless something else changes the project
    /// just now.
    fn begin_act(&mut self, request: Request) {
        let busy = match (&self.ai, &self.document) {
            (None, _) => return,
            (_, None) => Some("no project is open in the window"),
            (Some(ai), _) if ai.act.is_some() => {
                Some("other lines are being done; wait for their answer")
            }
            (_, Some(document)) if document.is_generating() || document.is_filling() => Some(
                "a mesh is being generated or improved in the window; wait until it is there \
                 (`state` tells), or ask the user to cancel it",
            ),
            _ => None,
        };
        if let Some(why) = busy {
            request.answer(Err(why.to_string()));
            return;
        }
        let lines: Vec<String> = request
            .with
            .get("lines")
            .and_then(Value::as_array)
            .map(|lines| {
                let lines = lines.iter().filter_map(Value::as_str);
                lines.map(str::to_string).collect()
            })
            .unwrap_or_default();
        match Act::read(&lines) {
            Err(why) => request.answer(Err(why)),
            Ok(act) => {
                let shape = self.shape();
                if let Some(ai) = &mut self.ai {
                    // Begun with the next frame, with what else goes on.
                    ai.act = Some((request, act, shape));
                }
            }
        }
    }

    /// 4.10: stop the meshes being generated, through the functions the
    /// Cancel buttons call. Lines that wait for them find them stopped and
    /// tell so (4.7). Nothing being generated, nothing is done.
    fn stop(&mut self) -> Result<Value, String> {
        let document = self.document.as_mut().ok_or(NOTHING_OPEN)?;
        let mut stopped = Vec::new();
        if document.is_generating() || document.is_filling() {
            document.journal.note("from the AI connection: stop");
        }
        if document.is_generating() {
            document.cancel_surface();
            stopped.push("surface-mesh");
        }
        let improving = document.is_improving();
        if document.is_filling() {
            document.cancel_volume();
            stopped.push("volume-mesh");
        }
        if improving {
            self.message = "AI connection: cancelled improving the volume mesh".into();
        } else if !stopped.is_empty() {
            let meshes = stopped.join(" and ").replace('-', " ");
            self.message = format!("AI connection: cancelled the {meshes} generation");
        }
        Ok(json!({ "stopped": stopped }))
    }

    /// What a tool that is answered at once gives (chapter 4).
    fn tell(&mut self, ctx: &egui::Context, tool: &str, with: &Value) -> Result<Value, String> {
        match tool {
            "state" => Ok(self.state()),
            "actions" => Ok(actions()),
            "show" => self.show(with),
            "pick" => self.pick(ctx, with),
            "query" => {
                let document = self.document.as_ref().ok_or(NOTHING_OPEN)?;
                let what = with.get("what").and_then(Value::as_str).unwrap_or("");
                let ids: Option<Vec<u64>> = with
                    .get("ids")
                    .and_then(Value::as_array)
                    .map(|ids| ids.iter().filter_map(Value::as_u64).collect());
                tell::query(document, what, ids.as_deref())
            }
            "line" => tell::line(self.document.as_mut().ok_or(NOTHING_OPEN)?, with),
            "geometry" => tell::geometry(self.document.as_ref().ok_or(NOTHING_OPEN)?, with),
            "stop" => self.stop(),
            other => Err(format!("the window has no tool `{other}`")),
        }
    }

    /// 4.1: the state of the project and of the window.
    fn state(&self) -> Value {
        let Some(document) = &self.document else {
            return json!({
                "project": null,
                "note": "Nothing is open in the window. Opening a file is for the user to do.",
            });
        };
        let mut told = tell::state(document);
        let key = |triangle: u32| {
            let (part, own) = document.part_triangle(triangle as usize)?;
            Some(format!("{part}:{own}"))
        };
        let ridges: Vec<u32> = (self.selected.iter())
            .filter_map(|&ridge| Some(document.graph.ridges.get(ridge)?.id))
            .collect();
        // The ridges selected for their fans in the Volume step, that are
        // there still.
        let fan_ridges: Vec<u32> = (self.fan_selection.iter().copied())
            .filter(|&id| document.graph.ridges.iter().any(|r| r.id == id))
            .collect();
        let patches: Vec<Value> = patches_of(&document.graph, &self.patch_triangles)
            .into_iter()
            .map(|patch| {
                let first = triangle_of(&document.graph, patch);
                json!({ "patch": patch, "key": first.and_then(key) })
            })
            .collect();
        let mut messages: Vec<Value> = self.messages.kept().collect();
        messages.extend(crate::messages::warnings(document, matches!(self.mode, Mode::Surface | Mode::Volume)).iter().map(
            |entry| json!({ "kind": "warning", "about": entry.title(), "text": entry.text() }),
        ));
        let eye = self.camera.origin + self.camera.eye().as_dvec3();
        told["window"] = json!({
            "step": self.mode.name().to_lowercase(),
            "shows": match self.picture() {
                Picture::Parts => "the parts",
                Picture::SurfaceMesh => "the surface mesh",
                Picture::VolumeMesh => "the volume mesh, cut open",
            },
            "selected": {
                "ridges": ridges,
                "part": self.part,
                "patches": patches,
                "fan_ridges": fan_ridges,
            },
            "display": self.display(),
            "view": {
                "eye": eye.to_array(),
                "target": self.camera.target.to_array(),
                "up": self.camera.up().to_array(),
                "projection": if self.camera.orthographic { "orthographic" } else { "perspective" },
            },
            "status": self.message,
            "messages": messages,
            "clip": self.clip_told(document),
            "cell_opacity": document.cell_opacity(),
            "layers_of_parts": self.layers_told(document),
            "hidden_in_the_surface_mesh": document
                .hidden_surface_patches()
                .iter()
                .map(|(part, triangle)| format!("{part}:{triangle}"))
                .collect::<Vec<_>>(),
            "view_cuts": (self.cuts.iter().zip(AXES))
                .filter(|(cut, _)| cut.on)
                .map(|(cut, axis)| json!({
                    "axis": axis,
                    "at": cut.at,
                    "keep": if cut.keep_above { "above" } else { "below" },
                }))
                .collect::<Vec<_>>(),
        });
        told
    }

    /// The plane that the volume mesh, or the layers of a part, are cut
    /// open at in the Volume step, if one of them is shown there.
    fn clip_told(&self, document: &Document) -> Value {
        let Some(target) = self.clip_target() else {
            return Value::Null;
        };
        let clip = document.clip(&target);
        let mut told = json!({ "normal": clip.normal, "plane_in_view": self.clip_in_view });
        if let Some(bounds) = document.clip_bounds(&target) {
            let middle = 0.5 * (DVec3::from(bounds.0) + DVec3::from(bounds.1));
            told["point"] = json!(clip.plane(&bounds).nearest(middle).to_array());
        }
        match &target {
            ClipTarget::VolumeMesh => {
                told["of"] = "the volume mesh".into();
                told["cut_open"] = true.into();
            }
            ClipTarget::Layers(name) => {
                told["of"] = "the volume layers on a part".into();
                told["part"] = json!(part_named(document, name));
                told["cut_open"] = document.layer_view(name).clipped.into();
            }
        }
        told
    }

    /// For every part with volume layers, how they are shown.
    fn layers_told(&self, document: &Document) -> Vec<Value> {
        let parts = document.layer_parts().iter();
        parts
            .map(|layers| {
                let view = document.layer_view(&layers.name);
                json!({
                    "part": part_named(document, &layers.name),
                    "name": layers.name,
                    "shown": view.shown,
                    "cut_open": view.clipped,
                })
            })
            .collect()
    }

    /// What is drawn, by the names `show` takes.
    fn display(&self) -> Value {
        json!({
            "triangle_edges": self.style.triangle_edges,
            "patch_colors": self.style.patch_colors,
            "ridges": self.style.ridges,
            "corners": self.style.corners,
            "grid_points": self.style.grid_points,
            "layers_on_ridges": self.style.layers,
            "surface_mesh": self.show_surface,
            "volume_mesh": self.show_volume,
            "layers_of_the_volume_mesh": self.show_layers,
            "fewer_layers": self.show_fewer,
        })
    }

    /// 4.5: change what is looked at. Nothing of it is a step to undo.
    fn show(&mut self, with: &Value) -> Result<Value, String> {
        if self.document.is_none() {
            return Err(NOTHING_OPEN.into());
        }
        if let Some(step) = with.get("step").and_then(Value::as_str) {
            let mode = (Mode::ALL.into_iter())
                .find(|mode| mode.name().eq_ignore_ascii_case(step))
                .ok_or_else(|| format!("'{step}' is not a step"))?;
            self.set_mode(mode);
        }
        if let Some(select) = with.get("select") {
            self.select(select)?;
        }
        if let Some(display) = with.get("display").and_then(Value::as_object) {
            for (name, on) in display {
                let on = on
                    .as_bool()
                    .ok_or_else(|| format!("`{name}` is true or false"))?;
                match name.as_str() {
                    "triangle_edges" => self.style.triangle_edges = on,
                    "patch_colors" => self.style.patch_colors = on,
                    "ridges" => self.style.ridges = on,
                    "corners" => self.style.corners = on,
                    "grid_points" => self.style.grid_points = on,
                    "layers_on_ridges" => self.style.layers = on,
                    "surface_mesh" => {
                        self.show_surface = on;
                        self.surface_hidden = !on;
                    }
                    "volume_mesh" => self.show_volume = on,
                    "layers_of_the_volume_mesh" => self.show_layers = on,
                    "fewer_layers" => self.mark_fewer(on),
                    other => {
                        let known = self.display();
                        let names: Vec<&str> = known
                            .as_object()
                            .map(|known| known.keys().map(String::as_str).collect())
                            .unwrap_or_default();
                        return Err(format!(
                            "`{other}` is nothing that is drawn; one of: {}",
                            names.join(", ")
                        ));
                    }
                }
            }
        }
        if let Some(patches) = with.get("surface_mesh_patches") {
            self.show_patches(patches)?;
        }
        if let Some(layers) = with.get("layers") {
            self.show_layers_of(layers)?;
        }
        if let Some(clip) = with.get("clip") {
            self.set_clip(clip)?;
        }
        if let Some(opacity) = with.get("cell_opacity") {
            let opacity = opacity
                .as_f64()
                .ok_or("`cell_opacity` is a number from 0.05 to 1")?;
            if let Some(document) = &mut self.document {
                document.set_cell_opacity(opacity);
            }
        }
        if let Some(cuts) = with.get("view_cuts") {
            self.set_view_cuts(cuts)?;
        }
        if let Some(view) = with.get("view") {
            if view.get("fit") == Some(&Value::Bool(true)) {
                self.fit_view();
            }
            let towards_eye = match (view.get("eye"), view.get("target"), view.get("from")) {
                (Some(eye), Some(target), _) => {
                    let (eye, target) = (three(eye, "eye")?, three(target, "target")?);
                    self.camera.target = target;
                    let scene = self.camera.scene_radius;
                    self.camera.distance =
                        ((eye - target).length() as f32).clamp(1e-3 * scene, 1e3 * scene);
                    Some(eye - target)
                }
                (Some(_), None, _) | (None, Some(_), _) => {
                    return Err("`eye` and `target` are given together".into());
                }
                (None, None, Some(from)) => Some(three(from, "from")?),
                (None, None, None) => None,
            };
            if let Some(direction) = towards_eye {
                let direction = direction.normalize_or_zero();
                if direction == DVec3::ZERO {
                    return Err("the view needs a direction to look from".into());
                }
                // Level, with the z axis up, unless something else is to be
                // up; straight above or below, it keeps the turn it has.
                let up = match view.get("up") {
                    Some(up) => three(up, "up")?,
                    None => DVec3::ZERO,
                };
                self.turning = None;
                self.camera.look_from(direction.as_vec3(), up.as_vec3());
            } else if let Some(up) = view.get("up") {
                self.turning = None;
                let direction = self.camera.eye() - self.camera.look();
                self.camera.look_from(direction, three(up, "up")?.as_vec3());
            }
        }
        Ok(self.state()["window"].clone())
    }

    /// Select what `show` names: ridges by their numbers, a part by its
    /// position, patches by their keys, or nothing.
    fn select(&mut self, select: &Value) -> Result<(), String> {
        let document = self.document.as_ref().ok_or(NOTHING_OPEN)?;
        let fields = select.as_object().ok_or("`select` is an object")?;
        if fields.is_empty() {
            self.selected.clear();
            self.part = None;
            self.clear_patches();
            self.fan_selection.clear();
            return Ok(());
        }
        let ridge_at = |id: &Value| {
            id.as_u64()
                .and_then(|id| (document.graph.ridges.iter()).position(|r| u64::from(r.id) == id))
                .ok_or_else(|| format!("there is no ridge {id}"))
        };
        if let Some(ridges) = fields.get("ridges").and_then(Value::as_array) {
            let mut selected = std::collections::BTreeSet::new();
            for id in ridges {
                selected.insert(ridge_at(id)?);
            }
            self.selected = selected;
        }
        if let Some(part) = fields.get("part") {
            let at = part
                .as_u64()
                .map(|part| part as usize)
                .filter(|&part| part < document.project().parts.len())
                .ok_or_else(|| format!("there is no part {part}"))?;
            self.part = Some(at);
            self.part_name = None;
        }
        if let Some(patches) = fields.get("patches").and_then(Value::as_array) {
            let mut triangles = std::collections::BTreeSet::new();
            for key in patches {
                let (_, patch) = patch_keyed(document, key)?;
                triangles.extend(triangle_of(&document.graph, patch));
            }
            self.patch_triangles = triangles;
            self.patch_anchor = None;
            self.fan_selection.clear();
        }
        // The ridges selected for their fans in the Volume step, as a
        // click on them there selects them, in place of the patches.
        if let Some(ridges) = fields.get("fan_ridges").and_then(Value::as_array) {
            let mut selected = std::collections::BTreeSet::new();
            for id in ridges {
                selected.insert(document.graph.ridges[ridge_at(id)?].id);
            }
            self.fan_selection = selected;
            self.clear_patches();
        }
        Ok(())
    }

    /// Mark the places where fewer layers were made along ridges than set,
    /// or not, as Show under the warning in Messages does: marking
    /// them shows the surface mesh and turns the view to them.
    fn mark_fewer(&mut self, on: bool) {
        self.show_fewer = on;
        self.marks_version += 1;
        let generated = self.document.as_ref().and_then(|d| d.generated.as_ref());
        let Some(generated) = generated.filter(|_| on) else {
            return;
        };
        let fewer = fewer_places(generated);
        if fewer.is_empty() {
            return;
        }
        self.show_surface = true;
        self.surface_hidden = false;
        self.camera = turned_to(&self.camera, &generated.scene, &fewer);
    }

    /// Open or close the eyes of patches in the surface mesh, as the
    /// outliner does.
    fn show_patches(&mut self, with: &Value) -> Result<(), String> {
        let document = self.document.as_mut().ok_or(NOTHING_OPEN)?;
        let shown = with
            .get("shown")
            .and_then(Value::as_bool)
            .ok_or("`surface_mesh_patches` takes `shown`, true or false")?;
        let keys = with
            .get("patches")
            .and_then(Value::as_array)
            .ok_or("`surface_mesh_patches` takes `patches`, their keys as PART:TRIANGLE")?;
        let mut of_parts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for key in keys {
            let (part, patch) = patch_keyed(document, key)?;
            of_parts.entry(part).or_default().push(patch);
        }
        for (part, patches) in of_parts {
            document.show_surface_patches_of(part, &patches, shown);
        }
        Ok(())
    }

    /// Show the volume layers on a part or not, cut open or
    /// whole, as their row in the outliner does: the plane in the view is
    /// theirs after it.
    fn show_layers_of(&mut self, with: &Value) -> Result<(), String> {
        let document = self.document.as_mut().ok_or(NOTHING_OPEN)?;
        let part = with.get("part").and_then(Value::as_u64);
        let name = part
            .and_then(|part| document.project().parts.get(part as usize))
            .map(|part| part.name.clone())
            .ok_or("`layers` takes `part`, the position of a part")?;
        if !document.layer_parts().iter().any(|p| p.name == name) {
            return Err(format!(
                "part {} has no volume layers; `state` lists the parts that have \
                 (layers_of_parts)",
                part.unwrap_or_default()
            ));
        }
        let mut view = document.layer_view(&name);
        for (field, value) in [("shown", &mut view.shown), ("cut_open", &mut view.clipped)] {
            match with.get(field) {
                None => {}
                Some(Value::Bool(on)) => *value = *on,
                Some(_) => return Err(format!("`{field}` is true or false")),
            }
        }
        document.set_layer_view(&name, view);
        self.layers_part = Some(name);
        self.layers_with = Some(self.patch_triangles.clone());
        // What is being worked on is shown.
        self.show_layers = true;
        self.show_volume = false;
        Ok(())
    }

    /// Put the plane that the volume mesh, or the layers of a part, are
    /// cut open at somewhere else.
    fn set_clip(&mut self, with: &Value) -> Result<(), String> {
        if !with.is_object() {
            return Err("`clip` is an object".into());
        }
        let target = self.clip_target().ok_or(
            "nothing is cut open: the plane is of the volume mesh, or of the volume layers on a \
             part, where they are shown in the Volume step",
        )?;
        let document = self.document.as_mut().ok_or(NOTHING_OPEN)?;
        let before = document.clip(&target);
        let normal = with.get("normal").map(|n| three(n, "normal")).transpose()?;
        let point = with.get("point").map(|p| three(p, "point")).transpose()?;
        if normal.is_some_and(|normal| normal.length_squared() == 0.0) {
            return Err("`normal` needs a direction".into());
        }
        if normal.is_some() || point.is_some() {
            let normal = normal.unwrap_or(DVec3::from(before.normal));
            let clip = match document.clip_bounds(&target) {
                Some(bounds) => {
                    // Without a point, the plane turns about where it is
                    // nearest to the middle, as Across does.
                    let middle = 0.5 * (DVec3::from(bounds.0) + DVec3::from(bounds.1));
                    let point = point.unwrap_or_else(|| before.plane(&bounds).nearest(middle));
                    Clip::through(normal, point, &bounds)
                }
                None => Clip {
                    normal: normal.to_array(),
                    ..before
                },
            };
            document.set_clip(&target, clip);
        }
        match with.get("plane_in_view") {
            None => {}
            Some(Value::Bool(on)) => self.clip_in_view = *on,
            Some(_) => return Err("`plane_in_view` is true or false".into()),
        }
        Ok(())
    }

    /// Cut the view of the parts in the Geometry step at planes across
    /// the axes, or no longer.
    fn set_view_cuts(&mut self, with: &Value) -> Result<(), String> {
        let cuts = with
            .as_object()
            .ok_or("`view_cuts` is an object with x, y or z")?;
        for (name, cut) in cuts {
            let axis = (AXES.iter())
                .position(|axis| axis == name)
                .ok_or_else(|| format!("`{name}` is not an axis: x, y or z"))?;
            if cut.is_null() {
                self.cuts[axis].on = false;
                continue;
            }
            let at = cut
                .get("at")
                .and_then(Value::as_f64)
                .filter(|at| at.is_finite())
                .ok_or_else(|| format!("the plane across {name} takes `at`, a coordinate"))?;
            let keep_above = match cut.get("keep").and_then(Value::as_str) {
                None => self.cuts[axis].keep_above,
                Some("above") => true,
                Some("below") => false,
                Some(other) => return Err(format!("`keep` is above or below, not {other}")),
            };
            self.cuts[axis] = super::ViewCut {
                on: true,
                at,
                keep_above,
            };
        }
        Ok(())
    }

    /// The size of the window and where the 3D view lies in it, in
    /// points, and how many pixels a point is.
    fn layout(&self, ctx: &egui::Context) -> (egui::Rect, Option<egui::Rect>, f32) {
        (ctx.viewport_rect(), self.view_rect, ctx.pixels_per_point())
    }

    /// 4.3: the picture that is given of a picture of the whole window,
    /// with what tells where things are in it.
    fn picture_of(
        &self,
        ctx: &egui::Context,
        image: &egui::ColorImage,
        area: Area,
        widest: u32,
    ) -> Result<Value, String> {
        let (_, view, per_point) = self.layout(ctx);
        let [width, height] = image.size;
        // The rectangle of the window's picture that is given, in pixels.
        let pixels = |rect: egui::Rect| {
            let low = |x: f32| (x * per_point).round().max(0.0) as usize;
            let (left, top) = (low(rect.min.x).min(width), low(rect.min.y).min(height));
            let (right, bottom) = (low(rect.max.x).min(width), low(rect.max.y).min(height));
            (left, top, right.max(left), bottom.max(top))
        };
        let (left, top, right, bottom) = match (area, view) {
            (Area::Window, _) => (0, 0, width, height),
            (Area::View, Some(view)) => pixels(view),
            (Area::View, None) => return Err("the window has no 3D view yet".into()),
        };
        let (wide, high) = (right - left, bottom - top);
        if wide == 0 || high == 0 {
            return Err("there is nothing of it in the window".into());
        }
        let raw = image.as_raw();
        let mut cut = Vec::with_capacity(4 * wide * high);
        for row in top..bottom {
            cut.extend_from_slice(&raw[4 * (row * width + left)..4 * (row * width + right)]);
        }
        let scale = (widest as f32 / wide as f32).min(1.0);
        let (out_wide, out_high) = (
            ((wide as f32 * scale).round() as usize).max(1),
            ((high as f32 * scale).round() as usize).max(1),
        );
        let shown = if scale < 1.0 {
            smaller(&cut, wide, high, out_wide, out_high)
        } else {
            cut
        };
        let mut png = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png, out_wide as u32, out_high as u32);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let written = encoder
                .write_header()
                .and_then(|mut writer| writer.write_image_data(&shown));
            written.map_err(|e| format!("the picture could not be made: {e}"))?;
        }
        let mut told = json!({
            "width": out_wide,
            "height": out_high,
            "area": if area == Area::Window { "window" } else { "view" },
            "step": self.mode.name().to_lowercase(),
            "png": base64(&png),
        });
        // Where the 3D view lies in the picture, to tell it from the
        // panels around it.
        if area == Area::Window
            && let Some(view) = view
        {
            let (left, top, right, bottom) = pixels(view);
            let at = |x: usize| (x as f32 * scale).round() as usize;
            told["view_in_picture"] = json!({
                "x": at(left), "y": at(top), "width": at(right - left), "height": at(bottom - top),
            });
        }
        if self.document.is_some() {
            let eye = self.camera.origin + self.camera.eye().as_dvec3();
            told["camera"] = json!({
                "eye": eye.to_array(),
                "target": self.camera.target.to_array(),
                "up": self.camera.up().to_array(),
            });
        }
        Ok(told)
    }

    /// 4.4: what is seen at a pixel of a picture, found as a click there
    /// finds it.
    fn pick(&mut self, ctx: &egui::Context, with: &Value) -> Result<Value, String> {
        let (window, view, per_point) = self.layout(ctx);
        let view = view.ok_or("the window has no 3D view yet")?;
        let (area, widest) = (area_of(with), widest_of(with));
        let source = match area {
            Area::Window => window,
            Area::View => view,
        };
        // One pixel, or several: each is answered as one alone is.
        let pixel = |at: &Value| match at.as_array().map(Vec::as_slice) {
            Some([x, y]) => Some(egui::vec2(x.as_f64()? as f32, y.as_f64()? as f32)),
            _ => None,
        };
        let pixels: Vec<egui::Vec2> = match (with.get("positions"), with.get("x"), with.get("y")) {
            (Some(positions), None, None) => positions
                .as_array()
                .and_then(|positions| positions.iter().map(pixel).collect())
                .ok_or("`positions` is pixels as [[x, y], ...]")?,
            (None, Some(x), Some(y)) => {
                let both = json!([x, y]);
                vec![pixel(&both).ok_or("`x` and `y` are numbers")?]
            }
            _ => return Err("give `x` and `y`, or `positions`".into()),
        };
        let pickable = self.patches_pickable();
        let parts_shown = self.picture() == Picture::Parts;
        // Where the volume layers can be picked: whether the surface mesh
        // is drawn with them.
        let layers = self.layers_pickable().then_some(self.show_surface);
        let fans_drawn = self.fans_drawn();
        let cuts = self.view_cuts();
        let document = self.document.as_ref().ok_or(NOTHING_OPEN)?;
        // The ridges drawn for their fans in the Volume step.
        let fans = if fans_drawn {
            ridges_for_fans(document)
        } else {
            Vec::new()
        };
        if !pickable {
            return Ok(json!({
                "nothing": "what is drawn there cannot be picked: the volume mesh, or the \
                            layers, without the surface mesh. `show` with display \
                            {\"surface_mesh\": true} draws the surface mesh with it.",
            }));
        }
        let hidden = if parts_shown {
            Vec::new()
        } else {
            document.hidden_surface_triangles()
        };
        let ridges = self.mode == Mode::Ridges && parts_shown;
        // From the picture back to the window: the picture may be scaled
        // down, and a point of the window may be more than one pixel.
        let scale = (widest as f32 / (source.width() * per_point)).min(1.0);
        let mut seen = pixels.iter().map(|&pixel| {
            let in_window = source.min.to_vec2() + pixel / (scale * per_point);
            if !view.contains(in_window.to_pos2()) {
                return json!({
                    "nothing": "the pixel is not in the 3D view, but in the panels around it",
                });
            }
            let pointer = Pointer {
                reach: crate::pick::REACH,
                camera: &self.camera,
                scene: &document.scene,
                position: Vec2::new(in_window.x - view.min.x, in_window.y - view.min.y),
                view_size: Vec2::new(view.width().max(1.0), view.height().max(1.0)),
                cuts: &cuts,
                hidden: &hidden,
            };
            let mut told = seen_at(document, &pointer, parts_shown, ridges);
            if let Some(ridge) = fan_ridge_under(document, &pointer, &fans) {
                told["ridge"] = document.graph.ridges[ridge].id.into();
            }
            if let Some(on_surface) = layers
                && let Some(part) = layers_under(document, &pointer, on_surface, pickable)
            {
                told["layers"] = json!({ "part": part });
            }
            told
        });
        Ok(match with.get("positions") {
            Some(_) => json!({ "at": seen.collect::<Vec<_>>() }),
            None => seen.next().unwrap_or_default(),
        })
    }
}

/// What is seen under a pointer (4.4): the part, the triangle, the patch
/// and the position, found as a click finds them; the corner of the
/// triangle within reach, as the knife takes it; with `edges`, the mesh
/// edge within reach, as the Extend tool takes it; and, with `ridges`, the
/// ridge within reach, as a click in the Ridges step selects it.
fn seen_at(document: &Document, pointer: &Pointer, edges: bool, ridges: bool) -> Value {
    let mut told = json!({});
    match pick_place(document.mesh(), pointer, true) {
        Some((triangle, place, position)) => {
            if let Some((part, own)) = document.part_triangle(triangle) {
                told["part"] = json!({
                    "number": part,
                    "name": document.project().parts[part].name,
                });
                told["triangle"] = format!("{part}:{own}").into();
            }
            let patch = document.graph.triangle_patch.get(triangle).copied();
            if let Some(patch) = patch {
                let key = triangle_of(&document.graph, patch as usize)
                    .and_then(|first| document.part_triangle(first as usize))
                    .map(|(part, own)| format!("{part}:{own}"));
                told["patch"] = json!({ "number": patch, "key": key });
            }
            told["position"] = json!(position);
            if let Place::Point(point) = place {
                told["point"] = json!({
                    "index": point,
                    "position": document.mesh().points[point as usize],
                });
            }
        }
        None => told["nothing"] = "no part is seen at the pixel".into(),
    }
    if edges
        && let Some(PointOrEdge::Edge { near, far }) =
            pick_edge(document.mesh(), document.edges(), pointer)
    {
        told["edge"] = json!([near, far]);
    }
    if ridges && let Some(ridge) = pick_ridge(document.mesh(), &document.graph, pointer) {
        told["ridge"] = document.graph.ridges[ridge].id.into();
    }
    told
}

const NOTHING_OPEN: &str = "nothing is open in the window; opening a file is for the user to do";

/// 4.6: the lines `act` takes.
fn actions() -> Value {
    let kinds: Vec<Value> = action::told()
        .into_iter()
        .map(|kind| {
            json!({
                "action": kind.name,
                "takes": kind.takes,
                "does": kind.does,
                "example": kind.example,
            })
        })
        .collect();
    json!({
        "how": "A line is the word of an action and what it takes, with blanks between. \
                RIDGES is the numbers of ridges with commas (3,4); PART the position of a part \
                in the list of parts, from 0; PATCHES is patches as PART:TRIANGLE with commas \
                (0:4,1:74), a part and a triangle of its own surface that lies in the patch, as \
                `query` patches gives them (part, part_triangle); X,Y,Z three numbers with \
                commas. A word with blanks in it goes in single quotes.",
        "actions": kinds,
    })
}

/// A picture made smaller: every pixel the mean of the pixels it covers.
fn smaller(rgba: &[u8], wide: usize, high: usize, out_wide: usize, out_high: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * out_wide * out_high);
    for row in 0..out_high {
        let (top, bottom) = (
            row * high / out_high,
            ((row + 1) * high / out_high).max(row * high / out_high + 1),
        );
        for column in 0..out_wide {
            let left = column * wide / out_wide;
            let right = ((column + 1) * wide / out_wide).max(left + 1);
            let mut sum = [0u32; 4];
            for y in top..bottom.min(high) {
                for x in left..right.min(wide) {
                    let at = 4 * (y * wide + x);
                    for (total, &value) in sum.iter_mut().zip(&rgba[at..at + 4]) {
                        *total += u32::from(value);
                    }
                }
            }
            let count = ((bottom.min(high) - top) * (right.min(wide) - left)).max(1) as u32;
            out.extend(sum.map(|total| ((total + count / 2) / count) as u8));
        }
    }
    out
}

/// Bytes as base64 (RFC 4648), as pictures are put into JSON.
fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let word = (0..3).fold(0u32, |word, k| {
            (word << 8) | u32::from(chunk.get(k).copied().unwrap_or(0))
        });
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(LETTERS[(word >> (18 - 6 * k)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_are_written_as_base64() {
        // The examples of RFC 4648.
        let examples = [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ];
        for (plain, coded) in examples {
            assert_eq!(base64(plain.as_bytes()), coded);
        }
        assert_eq!(base64(&[0xfb, 0xff, 0xfe]), "+//+");
    }

    #[test]
    fn a_picture_is_made_smaller_by_the_mean_of_its_pixels() {
        // Four pixels wide, two high: left half black, right half white.
        let pixel = |value: u8| [value, value, value, 255];
        let row: Vec<u8> = [0, 0, 255, 255].into_iter().flat_map(pixel).collect();
        let picture = [row.clone(), row].concat();
        assert_eq!(
            smaller(&picture, 4, 2, 2, 1),
            [pixel(0), pixel(255)].concat()
        );
        assert_eq!(smaller(&picture, 4, 2, 1, 1), pixel(128));
    }

    fn window_on(file: &str) -> App {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(file);
        let document = Document::open_detected(&path);
        let journal = crate::journal::Journal::off();
        App::new(
            Some((path, document)),
            false,
            false,
            None,
            journal,
            None,
            Vec::new(),
        )
    }

    // 4.5: what `show` sets for looking at things is what the person at
    // the window sets, and `state` tells it.
    #[test]
    fn what_is_cut_or_hidden_for_looking_is_set_and_told() {
        let mut app = window_on("../../tests/cases/cube.stl");
        let window = app.state()["window"].clone();
        assert_eq!(window["clip"], Value::Null);
        assert_eq!(window["cell_opacity"], 1.0);
        assert_eq!(window["view_cuts"], json!([]));
        assert_eq!(window["hidden_in_the_surface_mesh"], json!([]));
        assert_eq!(window["display"]["fewer_layers"], false);

        // Planes the view of the parts is cut at in the Geometry step.
        let cuts = json!({ "x": { "at": 0.25, "keep": "below" }, "z": { "at": 0.5 } });
        let window = app.show(&json!({ "view_cuts": cuts })).unwrap();
        assert_eq!(
            window["view_cuts"],
            json!([
                { "axis": "x", "at": 0.25, "keep": "below" },
                { "axis": "z", "at": 0.5, "keep": "above" },
            ])
        );
        assert!(app.cuts[0].on && !app.cuts[1].on && !app.cuts[0].keep_above);
        let window = app.show(&json!({ "view_cuts": { "x": null } })).unwrap();
        assert_eq!(window["view_cuts"].as_array().unwrap().len(), 1);
        assert!(app.show(&json!({ "view_cuts": { "w": null } })).is_err());
        assert!(app.show(&json!({ "view_cuts": { "y": {} } })).is_err());

        // The eye of a patch in the surface mesh: the key that is told
        // is one the patch is found by again.
        let hide = json!({ "patches": ["0:0"], "shown": false });
        let window = app.show(&json!({ "surface_mesh_patches": hide })).unwrap();
        let hidden = window["hidden_in_the_surface_mesh"].as_array().unwrap();
        assert_eq!(hidden.len(), 1);
        let document = app.document.as_ref().unwrap();
        let patch = document.patch_of_key(0, 0).unwrap();
        assert!(!document.surface_patch_shown(patch));
        assert_eq!(patch_keyed(document, &hidden[0]).unwrap(), (0, patch));
        let open = json!({ "patches": [hidden[0]], "shown": true });
        let window = app.show(&json!({ "surface_mesh_patches": open })).unwrap();
        assert_eq!(window["hidden_in_the_surface_mesh"], json!([]));
        let wrong = json!({ "patches": ["9:0"], "shown": true });
        assert!(app.show(&json!({ "surface_mesh_patches": wrong })).is_err());

        let window = app.show(&json!({ "cell_opacity": 0.4 })).unwrap();
        assert_eq!(window["cell_opacity"], 0.4);
        let window = app
            .show(&json!({ "display": { "fewer_layers": true } }))
            .unwrap();
        assert_eq!(window["display"]["fewer_layers"], true);

        // Nothing is cut open without a volume mesh or layers.
        let clip = json!({ "normal": [1, 0, 0] });
        let error = app
            .show(&json!({ "step": "volume", "clip": clip }))
            .unwrap_err();
        assert!(error.contains("nothing is cut open"), "{error}");
        let error = app.show(&json!({ "layers": { "part": 0 } })).unwrap_err();
        assert!(error.contains("has no volume layers"), "{error}");
    }

    // 4.5: ridges are selected for their fans as a click on them in the
    // Volume step selects them, in place of the patches, and `state`
    // tells them apart from the ridges selected in the Ridges step.
    #[test]
    fn ridges_are_selected_for_their_fans_in_place_of_patches() {
        let mut app = window_on("../../tests/cases/cube.stl");
        let ids: Vec<u32> = app.document.as_ref().unwrap().graph.ridges[..2]
            .iter()
            .map(|ridge| ridge.id)
            .collect();
        app.show(&json!({ "select": { "patches": ["0:0"] } }))
            .unwrap();
        let window = app
            .show(&json!({ "step": "volume", "select": { "fan_ridges": ids } }))
            .unwrap();
        assert_eq!(window["selected"]["fan_ridges"], json!(ids));
        assert_eq!(window["selected"]["patches"], json!([]));
        assert_eq!(window["selected"]["ridges"], json!([]));
        let window = app
            .show(&json!({ "select": { "patches": ["0:0"] } }))
            .unwrap();
        assert_eq!(window["selected"]["fan_ridges"], json!([]));
        assert!(
            app.show(&json!({ "select": { "fan_ridges": [9999] } }))
                .is_err()
        );
        app.show(&json!({ "select": { "fan_ridges": [ids[0]] } }))
            .unwrap();
        let window = app.show(&json!({ "select": {} })).unwrap();
        assert_eq!(window["selected"]["fan_ridges"], json!([]));
    }

    // 4.5: the plane of the volume mesh goes where `show` puts it: the
    // cells that are drawn are those on the side it keeps.
    #[test]
    fn the_plane_the_volume_mesh_is_cut_open_at_is_put_and_told() {
        let mut app = window_on("../../tests/cases/cube.stl");
        let document = app.document.as_mut().unwrap();
        document.start_surface();
        while document.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        document.start_volume().unwrap();
        while document.poll_volume().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        app.show_volume = true;
        let window = app.show(&json!({ "step": "volume" })).unwrap();
        assert_eq!(window["clip"]["of"], "the volume mesh");
        let faces = |app: &App| {
            let volume = app.document.as_ref().unwrap().volume.as_ref().unwrap();
            volume.scene.surface.len()
        };
        let before = faces(&app);

        // Across x at a fifth of the cube, which lies from 0 to 1: what
        // lies further along x is taken away.
        let clip = json!({ "normal": [2, 0, 0], "point": [0.2, 0.9, 0.9], "plane_in_view": false });
        let window = app.show(&json!({ "clip": clip })).unwrap();
        assert_eq!(window["clip"]["normal"], json!([1.0, 0.0, 0.0]));
        assert_eq!(window["clip"]["plane_in_view"], false);
        let point = three(&window["clip"]["point"], "point").unwrap();
        assert!(
            (point - DVec3::new(0.2, 0.5, 0.5)).length() < 1e-12,
            "{point}"
        );
        let document = app.document.as_ref().unwrap();
        let plane = document.clip_plane(&ClipTarget::VolumeMesh).unwrap();
        assert!(plane.keeps([0.1, 0.5, 0.5]) && !plane.keeps([0.3, 0.5, 0.5]));
        assert_ne!(faces(&app), before);

        // The normal alone turns the plane where it is; the point alone
        // moves it as it lies.
        let window = app
            .show(&json!({ "clip": { "normal": [-1, 0, 0] } }))
            .unwrap();
        let point = three(&window["clip"]["point"], "point").unwrap();
        assert!((point.x - 0.2).abs() < 1e-12, "{point}");
        let plane = (app.document.as_ref().unwrap())
            .clip_plane(&ClipTarget::VolumeMesh)
            .unwrap();
        assert!(!plane.keeps([0.1, 0.5, 0.5]) && plane.keeps([0.3, 0.5, 0.5]));
        let window = app
            .show(&json!({ "clip": { "point": [0.6, 0, 0] } }))
            .unwrap();
        assert_eq!(window["clip"]["normal"], json!([-1.0, 0.0, 0.0]));
        let point = three(&window["clip"]["point"], "point").unwrap();
        assert!((point.x - 0.6).abs() < 1e-12, "{point}");
        assert!(
            app.show(&json!({ "clip": { "normal": [0, 0, 0] } }))
                .is_err()
        );
    }

    // 4.5: the view is level unless something else is to be up, which
    // `state` tells.
    #[test]
    fn the_view_is_set_with_a_direction_up() {
        let mut app = window_on("../../tests/cases/cube.stl");
        let up = |window: &Value| three(&window["view"]["up"], "up").unwrap();
        let window = app.show(&json!({ "view": { "from": [1, 0, 0] } })).unwrap();
        assert!((up(&window) - DVec3::Z).length() < 1e-6);
        let window = app
            .show(&json!({ "view": { "from": [0, 0, 1], "up": [0, 1, 0] } }))
            .unwrap();
        assert!((up(&window) - DVec3::Y).length() < 1e-6);
        let eye = three(&window["view"]["eye"], "eye").unwrap();
        let target = three(&window["view"]["target"], "target").unwrap();
        assert!(((eye - target).normalize() - DVec3::Z).length() < 1e-6);
        // Alone, `up` leaves where it looks from.
        let window = app.show(&json!({ "view": { "up": [1, 1, 0] } })).unwrap();
        assert!((up(&window) - DVec3::new(1.0, 1.0, 0.0).normalize()).length() < 1e-6);
        let same = three(&window["view"]["eye"], "eye").unwrap();
        assert!((same - eye).length() < 1e-5);
        assert!(app.show(&json!({ "view": { "up": [1, 1] } })).is_err());
    }

    // 4.4: several pixels asked for at once are answered as each is
    // alone, in their order.
    #[test]
    fn several_pixels_are_answered_as_each_alone() {
        let mut app = window_on("../../tests/cases/cube.stl");
        let ctx = egui::Context::default();
        let size = Vec2::new(800.0, 600.0);
        app.view_rect = Some(egui::Rect::from_min_size(
            egui::pos2(240.0, 40.0),
            [800.0, 600.0].into(),
        ));
        let pixel = |app: &App, point: [f64; 3]| {
            let scene = &app.document.as_ref().unwrap().scene;
            let (at, _) = app.camera.project(scene.to_local(point), size).unwrap();
            json!([at.x, at.y])
        };
        // Beside a corner of the cube, a place in a face, and the empty
        // corner of the view.
        let pixels = [
            pixel(&app, [1.0, 0.99, 0.99]),
            pixel(&app, [1.0, 0.4, 0.3]),
            json!([2.0, 2.0]),
        ];
        let alone: Vec<Value> = (pixels.iter())
            .map(|at| {
                let with = json!({ "x": at[0], "y": at[1], "area": "view" });
                app.pick(&ctx, &with).unwrap()
            })
            .collect();
        assert_eq!(alone[0]["point"]["position"], json!([1.0, 1.0, 1.0]));
        assert!(alone[1]["position"].is_array() && alone[1]["point"].is_null());
        assert!(alone[2]["nothing"].is_string());
        let with = json!({ "positions": pixels, "area": "view" });
        let together = app.pick(&ctx, &with).unwrap();
        assert_eq!(together["at"], json!(alone));
        // One way or the other, not both and not neither.
        assert!(app.pick(&ctx, &json!({ "area": "view" })).is_err());
        let both = json!({ "x": 1, "y": 1, "positions": [[1, 1]] });
        assert!(app.pick(&ctx, &both).is_err());
        assert!(app.pick(&ctx, &json!({ "positions": [[1]] })).is_err());
    }

    // 4.4, 5: what is told of a pixel is what a click there finds.
    #[test]
    fn what_is_seen_at_a_pixel_is_what_a_click_finds() {
        use crate::camera::Camera;
        use crate::pick::pick_triangle;
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/cases/cube.stl");
        let document = Document::open_detected(std::path::Path::new(path));
        let camera = Camera::fit(document.scene.radius);
        let size = Vec2::new(800.0, 600.0);
        let at = |point: [f64; 3]| {
            let (position, _) = (camera.project(document.scene.to_local(point), size)).unwrap();
            Pointer {
                reach: crate::pick::REACH,
                camera: &camera,
                scene: &document.scene,
                position,
                view_size: size,
                cuts: &[],
                hidden: &[],
            }
        };
        // In the face x = 1, which the camera looks at.
        let pointer = at([1.0, 0.4, 0.3]);
        let told = seen_at(&document, &pointer, true, true);
        let clicked = pick_triangle(document.mesh(), &pointer).unwrap();
        let (part, own) = document.part_triangle(clicked).unwrap();
        assert_eq!(told["triangle"], format!("{part}:{own}"));
        assert_eq!(told["part"]["number"], part);
        let patch = document.graph.triangle_patch[clicked];
        assert_eq!(told["patch"]["number"], patch);
        // The key of the patch is read as the patch, as `act` reads it.
        let key = told["patch"]["key"].as_str().unwrap();
        let (key_part, key_triangle) = key.split_once(':').unwrap();
        let found = document.patch_of_key(key_part.parse().unwrap(), key_triangle.parse().unwrap());
        assert_eq!(found, Some(patch as usize));
        let position = told["position"].as_array().unwrap();
        assert!((position[0].as_f64().unwrap() - 1.0).abs() < 1e-9, "{told}");
        assert!(
            told.get("point").is_none() && told.get("ridge").is_none(),
            "{told}"
        );

        // At a corner of the cube: the point there, and a ridge that ends
        // in it; the ridge only where ridges are drawn.
        let pointer = at([1.0, 0.0, 1.0]);
        let told = seen_at(&document, &pointer, true, true);
        let point = told["point"]["index"].as_u64().unwrap() as usize;
        assert_eq!(document.mesh().points[point], [1.0, 0.0, 1.0]);
        let clicked = pick_ridge(document.mesh(), &document.graph, &pointer).unwrap();
        assert_eq!(told["ridge"], document.graph.ridges[clicked].id);
        assert!(
            seen_at(&document, &pointer, true, false)
                .get("ridge")
                .is_none()
        );

        // On an edge of the cube, between two of its corners: the edge the
        // Extend tool takes there; only where the parts are drawn.
        let pointer = at([1.0, 0.5, 1.0]);
        let told = seen_at(&document, &pointer, true, true);
        let Some(PointOrEdge::Edge { near, far }) =
            pick_edge(document.mesh(), document.edges(), &pointer)
        else {
            panic!("no edge is found there");
        };
        assert_eq!(told["edge"], json!([near, far]));
        let ends = [near, far].map(|point| document.mesh().points[point as usize]);
        assert!(ends.contains(&[1.0, 0.0, 1.0]) && ends.contains(&[1.0, 1.0, 1.0]));
        assert!(
            seen_at(&document, &pointer, false, true)
                .get("edge")
                .is_none()
        );

        // Beside the cube.
        let beside = Pointer {
            reach: crate::pick::REACH,
            position: Vec2::new(5.0, 5.0),
            ..at([1.0, 0.4, 0.3])
        };
        let told = seen_at(&document, &beside, true, true);
        assert_eq!(told, json!({ "nothing": "no part is seen at the pixel" }));
    }

    #[test]
    fn the_actions_that_are_told_are_those_of_the_log() {
        let told = actions();
        let kinds = told["actions"].as_array().unwrap();
        assert_eq!(kinds.len(), action::told().len());
        for kind in kinds {
            let example = kind["example"].as_str().unwrap();
            assert!(example.parse::<action::Action>().is_ok(), "{example}");
        }
    }

    /// Begin lines that end in generating a mesh fine enough to take its
    /// time, and tell that it is being generated.
    fn begun(app: &mut App, lines: &[&str]) -> Act {
        let lines: Vec<String> = lines.iter().map(|line| line.to_string()).collect();
        let mut act = Act::read(&lines).unwrap();
        let document = app.document.as_mut().unwrap();
        assert!(act.advance(document).is_none(), "the lines are waiting");
        act
    }

    // 4.10, 5: `stop` stops what is being generated, as the Cancel buttons
    // do; the lines that waited for it tell that it was cancelled, and the
    // meshes are as they were before.
    #[test]
    fn what_is_being_generated_is_stopped_as_cancel_stops_it() {
        let mut app = window_on("../../tests/cases/cube.stl");
        // Nothing is being generated: nothing is done, and it is no error.
        assert_eq!(app.stop().unwrap(), json!({ "stopped": [] }));

        // The surface mesh.
        let mut act = begun(
            &mut app,
            &["segment-size 0.004", "generate-surface 0.004 0.25 0.5"],
        );
        assert!(app.document.as_ref().unwrap().is_generating());
        assert_eq!(app.stop().unwrap(), json!({ "stopped": ["surface-mesh"] }));
        assert!(
            app.message
                .contains("cancelled the surface mesh generation")
        );
        let document = app.document.as_mut().unwrap();
        assert!(!document.is_generating());
        let answer = act.advance(document).unwrap();
        assert_eq!(
            (answer["done"].clone(), answer["of"].clone()),
            (1.into(), 2.into())
        );
        let error = answer["lines"][1]["error"].as_str().unwrap();
        assert!(error.contains("cancelled in the window"), "{answer}");
        assert!(document.generated.is_none());

        // The volume mesh, on a coarse surface mesh.
        document.set_segment_size(0.25);
        document.end_drag();
        document.start_surface();
        while document.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let surface = document.generated.as_ref().unwrap().surface.clone();
        let mut act = begun(&mut app, &["generate-volume 0.004 0.25"]);
        assert!(app.document.as_ref().unwrap().is_filling());
        assert_eq!(app.stop().unwrap(), json!({ "stopped": ["volume-mesh"] }));
        let document = app.document.as_mut().unwrap();
        assert!(!document.is_filling());
        let answer = act.advance(document).unwrap();
        assert_eq!(answer["done"], 0, "{answer}");
        assert!(document.volume.is_none());
        assert_eq!(document.generated.as_ref().unwrap().surface, surface);
    }
}
