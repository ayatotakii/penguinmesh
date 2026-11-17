//! The window: panels, the 3D view and the tools that act in it.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eframe::egui;
use eframe::egui_wgpu;
use eframe::wgpu;
use glam::Vec2;

use crate::camera::Camera;
use crate::document::Document;
use crate::headless::write_png;
use crate::pick::{Pointer, pick_point, pick_ridge};
use crate::renderer::{Renderer, Target, ViewStyle};
use crate::scene::{LineInstance, PointInstance};
use crate::stroke::Stroke;

/// What a click in the 3D view does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tool {
    /// Click a ridge to select it.
    Select,
    /// Click mesh points one after another to lay a line through them;
    /// finishing the line makes it a ridge.
    Draw,
}

/// GPU resources of the 3D view.
struct View {
    renderer: Renderer,
    target: Option<Target>,
    /// The target's image as an egui texture.
    texture: Option<egui::TextureId>,
    /// `Document::scene_version` of the uploaded scene.
    scene_version: Option<u64>,
    /// `App::marks_version` of the uploaded draw tool marks.
    marks_version: Option<u64>,
}

pub struct App {
    document: Option<Document>,
    /// Outcome of the last action, shown in the status bar.
    message: String,
    path_input: String,
    camera: Camera,
    style: ViewStyle,
    tool: Tool,
    selected: Option<usize>,
    hovered: Option<usize>,
    /// Draw tool: the line laid so far. It becomes a ridge when finished.
    stroke: Stroke,
    /// Draw tool: the mesh point under the pointer.
    hovered_point: Option<u32>,
    /// Draw tool: the path from the end of the line to the hovered point,
    /// which a click would add.
    preview: Vec<u32>,
    /// Increases whenever the draw tool's marks change.
    marks_version: u64,
    view: Option<View>,
    /// Debug: write the window to this file once it has settled, then quit.
    capture: Option<Capture>,
    frames: u32,
}

impl App {
    pub fn new(file: Option<PathBuf>, recipe: Option<PathBuf>, capture: Option<PathBuf>) -> Self {
        let mut app = App {
            document: None,
            message: "Open an STL file with the Open button, or drop it on the window.".into(),
            path_input: String::new(),
            camera: Camera::fit(1.0),
            style: ViewStyle::default(),
            tool: Tool::Select,
            selected: None,
            hovered: None,
            stroke: Stroke::default(),
            hovered_point: None,
            preview: Vec::new(),
            marks_version: 0,
            view: None,
            capture: capture.map(|path| Capture {
                path,
                done: Arc::default(),
            }),
            frames: 0,
        };
        if let Some(file) = file {
            app.open(&file);
            if let (Some(recipe), Some(document)) = (recipe, &mut app.document) {
                app.message = match document.load_recipe(&recipe) {
                    Ok(()) => format!("Loaded ridges from {}", file_name(&recipe)),
                    Err(e) => e,
                };
            }
        }
        app
    }

    fn open(&mut self, path: &Path) {
        match Document::open(path) {
            Ok(document) => {
                self.camera = Camera::fit(document.scene.radius);
                self.message = format!(
                    "Opened {}: {} ridges detected",
                    file_name(path),
                    document.graph.ridges.len()
                );
                self.path_input = path.display().to_string();
                self.document = Some(document);
                self.clear_interaction();
                if let Some(view) = &mut self.view {
                    view.scene_version = None;
                }
            }
            Err(e) => self.message = e,
        }
    }

    /// Forget selection and tool state that refer to ridges by index:
    /// indices change whenever the ridges change.
    fn clear_interaction(&mut self) {
        self.selected = None;
        self.hovered = None;
        self.cancel_stroke();
    }

    /// Drop the line being drawn.
    fn cancel_stroke(&mut self) {
        self.stroke.clear();
        self.hovered_point = None;
        self.preview.clear();
        self.marks_version += 1;
    }

    /// Take back the last click of the line being drawn.
    fn step_back_stroke(&mut self) {
        self.stroke.step_back();
        self.hovered_point = None; // the preview is recomputed from the new end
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

    fn delete_selected(&mut self) {
        let (Some(document), Some(ridge)) = (&mut self.document, self.selected) else {
            return;
        };
        self.message = if document.delete_ridge(ridge) {
            format!("Deleted ridge {ridge}")
        } else {
            "This ridge is the border of an open surface and cannot be deleted.".into()
        };
        self.clear_interaction();
    }

    fn undo(&mut self, redo: bool) {
        if let Some(document) = &mut self.document {
            if redo {
                document.redo();
            } else {
                document.undo();
            }
            self.clear_interaction();
        }
    }

    fn shortcuts(&mut self, ui: &egui::Ui) {
        let dropped = ui.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()));
        if let Some(path) = dropped {
            self.open(&path);
        }
        if ui.ctx().egui_wants_keyboard_input() {
            return; // typing in a text field
        }
        let (delete, escape, undo, redo, enter) = ui.input(|i| {
            let z = i.key_pressed(egui::Key::Z) && i.modifiers.command;
            (
                i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Escape),
                z && !i.modifiers.shift,
                (z && i.modifiers.shift) || (i.key_pressed(egui::Key::Y) && i.modifiers.command),
                i.key_pressed(egui::Key::Enter),
            )
        });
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
            self.selected = None;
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

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if ui
                .button("Open…")
                .on_hover_text("Choose an STL file. You can also drop one on the window.")
                .clicked()
            {
                let chosen = rfd::FileDialog::new()
                    .set_title("Open a surface")
                    .add_filter("STL surface", &["stl", "STL"])
                    .pick_file();
                if let Some(path) = chosen {
                    self.open(&path);
                }
            }
            // The path can also be typed or pasted; Enter opens it.
            let field = ui.add(
                egui::TextEdit::singleline(&mut self.path_input)
                    .hint_text("path to an .stl file")
                    .desired_width(320.0),
            );
            if field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                let path = PathBuf::from(self.path_input.trim());
                self.open(&path);
            }
            ui.separator();

            let has_document = self.document.is_some();
            ui.add_enabled_ui(has_document, |ui| {
                if ui
                    .selectable_label(self.tool == Tool::Select, "Select")
                    .on_hover_text("Click a ridge to select it. Delete removes it.")
                    .clicked()
                {
                    self.tool = Tool::Select;
                    self.cancel_stroke();
                }
                if ui
                    .selectable_label(self.tool == Tool::Draw, "Draw")
                    .on_hover_text(
                        "Click mesh points one after another to lay a line along mesh edges. \
                         Double-click, Enter or right-click makes it a ridge. \
                         Backspace takes back the last point, Esc drops the line.",
                    )
                    .clicked()
                {
                    self.tool = Tool::Draw;
                    self.selected = None;
                }
                ui.separator();

                let (can_undo, can_redo) = self
                    .document
                    .as_ref()
                    .map_or((false, false), |d| (d.can_undo(), d.can_redo()));
                if ui
                    .add_enabled(can_undo, egui::Button::new("Undo"))
                    .clicked()
                {
                    self.undo(false);
                }
                if ui
                    .add_enabled(can_redo, egui::Button::new("Redo"))
                    .clicked()
                {
                    self.undo(true);
                }
                ui.separator();

                if ui.button("Fit view").clicked()
                    && let Some(document) = &self.document
                {
                    self.camera = Camera::fit(document.scene.radius);
                }
                ui.separator();

                if ui
                    .button("Save recipe")
                    .on_hover_text("Save the ridges next to the STL file.")
                    .clicked()
                    && let Some(document) = &self.document
                {
                    let path = document.recipe_path();
                    self.message = match document.save_recipe(&path) {
                        Ok(()) => format!("Saved {}", file_name(&path)),
                        Err(e) => e,
                    };
                }
                if ui
                    .button("Load recipe")
                    .on_hover_text("Load the ridges saved next to the STL file.")
                    .clicked()
                    && let Some(document) = &mut self.document
                {
                    let path = document.recipe_path();
                    self.message = match document.load_recipe(&path) {
                        Ok(()) => format!("Loaded {}", file_name(&path)),
                        Err(e) => e,
                    };
                    self.clear_interaction();
                }
            });
        });
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        let Some(document) = &mut self.document else {
            ui.label("No surface is open.");
            return;
        };
        let mut changed = false;
        let mut delete = false;

        ui.heading("Surface");
        egui::Grid::new("surface").num_columns(2).show(ui, |ui| {
            let report = &document.report;
            let row = |ui: &mut egui::Ui, name: &str, value: String| {
                ui.label(name);
                ui.label(value);
                ui.end_row();
            };
            row(ui, "Points", report.points.to_string());
            row(ui, "Triangles", report.triangles.to_string());
            let topology = &report.topology;
            let closed = if topology.watertight { "yes" } else { "no" };
            row(ui, "Watertight", closed.to_string());
            if topology.boundary_edges > 0 {
                row(ui, "Border edges", topology.boundary_edges.to_string());
            }
            if topology.nonmanifold_edges > 0 {
                row(
                    ui,
                    "Non-manifold edges",
                    topology.nonmanifold_edges.to_string(),
                );
            }
            if topology.misoriented_edges > 0 {
                row(
                    ui,
                    "Misoriented edges",
                    topology.misoriented_edges.to_string(),
                );
            }
        });

        ui.separator();
        ui.heading("Detect ridges");
        ui.add(
            egui::Slider::new(&mut document.feature_angle, 1.0..=120.0)
                .text("feature angle")
                .suffix("°"),
        )
        .on_hover_text(
            "An edge becomes a ridge when the faces on its two sides differ in direction \
             by more than this angle.",
        );
        ui.horizontal(|ui| {
            if ui
                .button("Detect")
                .on_hover_text("Replace all ridges by automatic detection.")
                .clicked()
            {
                changed |= document.detect();
                self.message = format!(
                    "Detected {} ridges at {:.0}°",
                    document.graph.ridges.len(),
                    document.feature_angle
                );
            }
            if ui
                .button("Clear")
                .on_hover_text("Remove all ridges, to draw them by hand.")
                .clicked()
            {
                changed |= document.clear_ridges();
                self.message = "Removed all ridges".into();
            }
        });
        let corner = ui
            .add(
                egui::Slider::new(&mut document.corner_angle, 1.0..=180.0)
                    .text("corner angle")
                    .suffix("°"),
            )
            .on_hover_text("A ridge is split where its direction turns by more than this angle.");
        if corner.changed() {
            document.rebuild();
            changed = true;
        }

        ui.separator();
        ui.heading("Show");
        ui.checkbox(&mut self.style.triangle_edges, "Triangle edges");
        ui.checkbox(&mut self.style.patch_colors, "Colour by patch");
        ui.checkbox(&mut self.style.ridges, "Ridges");
        ui.checkbox(&mut self.style.corners, "Corners");

        ui.separator();
        ui.heading(format!(
            "Ridges ({})   Patches ({})",
            document.info.ridges.len(),
            document.info.patches.len()
        ));
        if let Some(ridge) = self.selected.and_then(|i| document.info.ridges.get(i)) {
            ui.label(format!(
                "Ridge {}: length {:.4}, {} segments, {}",
                ridge.id,
                ridge.length,
                ridge.segments,
                match ridge.corners {
                    Some([a, b]) => format!("corners {a} and {b}"),
                    None => "closed".to_string(),
                }
            ));
            delete = ui.button("Delete ridge").clicked();
        } else {
            ui.label("No ridge selected.");
        }
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for ridge in &document.info.ridges {
                    let kind = if ridge.closed { "closed" } else { "open" };
                    let text = format!(
                        "{:>3}   {:<6}  {:>4} seg   {:.4}",
                        ridge.id, kind, ridge.segments, ridge.length
                    );
                    let label = ui.selectable_label(
                        self.selected == Some(ridge.id),
                        egui::RichText::new(text).monospace(),
                    );
                    if label.clicked() {
                        self.selected = Some(ridge.id);
                        self.tool = Tool::Select;
                    }
                    if label.hovered() {
                        self.hovered = Some(ridge.id);
                    }
                }
            });

        if changed {
            self.clear_interaction();
        }
        if delete {
            self.delete_selected();
        }
    }

    fn status_bar(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let hint = match self.tool {
                    Tool::Select => "Click: select ridge · Delete: remove it",
                    Tool::Draw => {
                        "Click points: lay line · Double-click / Enter: add ridge · \
                         Backspace: back · Esc: cancel"
                    }
                };
                ui.weak(format!(
                    "{hint} · Drag: rotate · Right-drag: pan · Scroll: zoom"
                ));
                // The message takes the space that is left and is cut short if needed.
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add(egui::Label::new(&self.message).truncate());
                });
            });
        });
    }

    /// The 3D view: handle the pointer, then draw.
    fn viewport(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let rect = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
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
        if response.dragged_by(egui::PointerButton::Primary) {
            self.camera.orbit(drag);
        }
        if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
        {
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
        if let Some(document) = &mut self.document {
            let pointer = response
                .hover_pos()
                .filter(|_| !response.dragged())
                .map(|position| Pointer {
                    camera: &self.camera,
                    scene: &document.scene,
                    position: Vec2::new(position.x - rect.min.x, position.y - rect.min.y),
                    view_size,
                });
            match self.tool {
                Tool::Select => {
                    self.hovered_point = None;
                    if let Some(pointer) = &pointer {
                        self.hovered = pick_ridge(&document.mesh, &document.graph, pointer);
                    }
                    if response.clicked() {
                        self.selected = self.hovered;
                    }
                }
                Tool::Draw => {
                    self.hovered = None;
                    // While the view is being dragged the pointer is not
                    // pointing at anything; keep what was hovered.
                    if let Some(pointer) = &pointer {
                        let hovered = pick_point(&document.mesh, pointer);
                        if hovered != self.hovered_point {
                            self.hovered_point = hovered;
                            self.preview = match (self.stroke.last(), hovered) {
                                (Some(from), Some(to)) if from != to => {
                                    document.path(from, to).unwrap_or_default()
                                }
                                _ => Vec::new(),
                            };
                            self.marks_version += 1;
                        }
                    }
                    if response.clicked()
                        && let Some(point) = self.hovered_point
                    {
                        match self.stroke.last() {
                            None => self.stroke.start(point),
                            Some(last) if last == point => {}
                            Some(_) if self.preview.is_empty() => {
                                self.message =
                                    "These two points are not connected by mesh edges.".into();
                            }
                            Some(_) => self.stroke.extend(&self.preview),
                        }
                        self.preview.clear();
                        self.marks_version += 1;
                    }
                    // A double click is two clicks: the first one has added
                    // the point, the second one finishes the line there.
                    finish = response.double_clicked() || response.secondary_clicked();
                }
            }
        }
        if finish && !self.stroke.is_empty() {
            self.finish_stroke();
        }

        // Draw into the off-screen target and show it.
        let view = self.view.get_or_insert_with(|| View {
            renderer: Renderer::new(&render_state.device),
            target: None,
            texture: None,
            scene_version: None,
            marks_version: None,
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
            if view.scene_version != Some(document.scene_version) {
                view.renderer
                    .set_scene(&render_state.device, &document.scene);
                view.scene_version = Some(document.scene_version);
                view.marks_version = None;
            }
            if view.marks_version != Some(self.marks_version) {
                let (lines, points) =
                    draw_marks(document, &self.stroke, &self.preview, self.hovered_point);
                view.renderer
                    .set_overlay(&render_state.device, &lines, &points);
                view.marks_version = Some(self.marks_version);
            }
        }

        let style = ViewStyle {
            dark: ui.visuals().dark_mode,
            mesh_points: self.tool == Tool::Draw,
            selected: self.selected,
            hovered: self.hovered,
            pixels_per_point,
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
    }

    /// Debug: once the window has drawn a few frames, save it and quit.
    fn capture_window(&mut self, ui: &egui::Ui) {
        let Some(capture) = &self.capture else { return };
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

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.shortcuts(ui);
        // The ridge list sets this again while the pointer is over a row.
        if self.tool == Tool::Select {
            self.hovered = None;
        }
        egui::Panel::top("toolbar").show(ui, |ui| {
            ui.add_space(2.0);
            self.toolbar(ui);
            ui.add_space(2.0);
        });
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        egui::Panel::left("side")
            .default_size(300.0)
            .show(ui, |ui| self.side_panel(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.viewport(ui, frame));
        self.capture_window(ui);
    }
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

/// Marks of the draw tool: the line laid so far with its clicked points,
/// the point under the pointer, and the path a click would add.
fn draw_marks(
    document: &Document,
    stroke: &Stroke,
    preview: &[u32],
    hovered: Option<u32>,
) -> (Vec<LineInstance>, Vec<PointInstance>) {
    let local = |point: u32| {
        document
            .scene
            .to_local(document.mesh.points[point as usize])
            .to_array()
    };
    let points = stroke
        .clicked()
        .chain(hovered)
        .map(|point| PointInstance {
            position: local(point),
            kind: PointInstance::MARKER,
        })
        .collect();
    let lines = stroke
        .points()
        .windows(2)
        .chain(preview.windows(2))
        .map(|segment| LineInstance {
            a: local(segment[0]),
            b: local(segment[1]),
            ridge: LineInstance::PREVIEW,
        })
        .collect();
    (lines, points)
}
