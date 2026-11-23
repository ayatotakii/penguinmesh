//! Small pictures for the outliner, drawn as shapes: they do not depend on
//! what the font has.

use eframe::egui::{self, Color32, Pos2, Response, Sense, Shape, Stroke, Ui, Vec2};

/// What a row of the outliner is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    /// A part read from a file.
    File,
    /// A part made as a box.
    Box,
    /// A part made as a sphere.
    Sphere,
    /// The surface mesh.
    SurfaceMesh,
    /// The volume mesh.
    VolumeMesh,
}

/// Whether a mesh is there, and whether it still belongs to what it was
/// made from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshState {
    None,
    Generating,
    UpToDate,
    OutOfDate,
}

const SIZE: Vec2 = Vec2::new(18.0, 16.0);

/// Draw an icon in the next free place of the row.
pub fn icon(ui: &mut Ui, icon: Icon) -> Response {
    let (rect, response) = ui.allocate_exact_size(SIZE, Sense::hover());
    let c = rect.center();
    let at = |x: f32, y: f32| Pos2::new(c.x + x, c.y + y);
    let stroke = Stroke::new(1.2, ui.visuals().text_color());
    let thin = Stroke::new(0.9, ui.visuals().text_color());
    let painter = ui.painter();
    match icon {
        Icon::File => {
            // A surface folded along a line.
            let outline = vec![at(-7.0, 5.0), at(0.0, -6.0), at(7.0, 5.0), at(0.0, 1.5)];
            painter.add(Shape::closed_line(outline, stroke));
            painter.line_segment([at(0.0, -6.0), at(0.0, 1.5)], stroke);
        }
        Icon::Box => {
            let front = vec![at(-6.0, -2.5), at(3.0, -2.5), at(3.0, 6.0), at(-6.0, 6.0)];
            painter.add(Shape::closed_line(front, stroke));
            let top = vec![at(-6.0, -2.5), at(-2.0, -6.0), at(7.0, -6.0), at(3.0, -2.5)];
            painter.add(Shape::line(top, stroke));
            painter.add(Shape::line(
                vec![at(7.0, -6.0), at(7.0, 2.5), at(3.0, 6.0)],
                stroke,
            ));
        }
        Icon::Sphere => {
            painter.circle_stroke(c, 6.5, stroke);
            let waist: Vec<Pos2> = (0..=24)
                .map(|k| {
                    let t = k as f32 / 24.0 * std::f32::consts::TAU;
                    at(6.5 * t.cos(), 2.3 * t.sin())
                })
                .collect();
            painter.add(Shape::line(waist, thin));
        }
        Icon::SurfaceMesh => {
            // A triangle divided into four.
            let outline = vec![at(-8.0, 6.0), at(0.0, -7.0), at(8.0, 6.0)];
            painter.add(Shape::closed_line(outline, stroke));
            let inner = vec![at(-4.0, -0.5), at(4.0, -0.5), at(0.0, 6.0)];
            painter.add(Shape::closed_line(inner, thin));
        }
        Icon::VolumeMesh => {
            // A tetrahedron, one face shaded.
            let fill = ui.visuals().text_color().gamma_multiply(0.25);
            let face = vec![at(-8.0, 4.5), at(1.0, -7.0), at(1.0, 7.0)];
            painter.add(Shape::convex_polygon(face, fill, Stroke::NONE));
            let outline = vec![at(-8.0, 4.5), at(1.0, -7.0), at(8.0, 3.0), at(1.0, 7.0)];
            painter.add(Shape::closed_line(outline, stroke));
            painter.line_segment([at(1.0, -7.0), at(1.0, 7.0)], thin);
        }
    }
    response
}

/// A box with a cut through it, which switches cutting something open on
/// and off. Returns the response; `clicked` tells that `on` was changed.
pub fn clip_switch(ui: &mut Ui, on: &mut bool) -> Response {
    let (rect, mut response) = ui.allocate_exact_size(SIZE, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    let c = rect.center();
    let at = |x: f32, y: f32| Pos2::new(c.x + x, c.y + y);
    let color = if response.hovered() {
        ui.visuals().strong_text_color()
    } else if *on {
        ui.visuals().text_color()
    } else {
        ui.visuals().weak_text_color().gamma_multiply(0.6)
    };
    let stroke = Stroke::new(1.2, color);
    let painter = ui.painter();
    if *on {
        // What is kept, and the plane beyond its edge.
        let kept = vec![at(-6.0, -5.0), at(1.5, -5.0), at(-1.5, 5.0), at(-6.0, 5.0)];
        painter.add(Shape::convex_polygon(
            kept,
            color.gamma_multiply(0.3),
            Stroke::NONE,
        ));
        painter.add(Shape::line(
            vec![at(1.5, -5.0), at(-6.0, -5.0), at(-6.0, 5.0), at(-1.5, 5.0)],
            stroke,
        ));
        painter.line_segment([at(2.4, -8.0), at(-2.4, 8.0)], stroke);
    } else {
        let whole = vec![at(-6.0, -5.0), at(6.0, -5.0), at(6.0, 5.0), at(-6.0, 5.0)];
        painter.add(Shape::closed_line(whole, stroke));
    }
    response
}

/// An eye that switches something on and off in the 3D view. Returns the
/// response; `clicked` tells that `on` was changed.
pub fn eye(ui: &mut Ui, on: &mut bool) -> Response {
    let (rect, mut response) = ui.allocate_exact_size(SIZE, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    let c = rect.center();
    let color = if *on {
        ui.visuals().text_color()
    } else {
        ui.visuals().weak_text_color().gamma_multiply(0.6)
    };
    let color = if response.hovered() {
        ui.visuals().strong_text_color()
    } else {
        color
    };
    let stroke = Stroke::new(1.2, color);
    // The two lids, and the pupil.
    let lid = |sign: f32| -> Vec<Pos2> {
        (0..=12)
            .map(|k| {
                let t = k as f32 / 12.0;
                let x = -7.0 + 14.0 * t;
                Pos2::new(c.x + x, c.y + sign * 4.5 * (1.0 - (2.0 * t - 1.0).powi(2)))
            })
            .collect()
    };
    let painter = ui.painter();
    painter.add(Shape::line(lid(-1.0), stroke));
    painter.add(Shape::line(lid(1.0), stroke));
    if *on {
        painter.circle_filled(c, 2.2, color);
    } else {
        painter.line_segment(
            [
                Pos2::new(c.x - 6.0, c.y + 5.0),
                Pos2::new(c.x + 6.0, c.y - 5.0),
            ],
            stroke,
        );
    }
    response
}

/// A padlock that locks and unlocks something. Closed and plain when
/// `locked`; open and faint when not. Returns the response; `changed` tells
/// that `locked` was switched.
pub fn padlock(ui: &mut Ui, locked: &mut bool) -> Response {
    let (rect, mut response) = ui.allocate_exact_size(Vec2::new(16.0, 16.0), Sense::click());
    if response.clicked() {
        *locked = !*locked;
        response.mark_changed();
    }
    let c = rect.center();
    let at = |x: f32, y: f32| Pos2::new(c.x + x, c.y + y);
    let color = if response.hovered() {
        ui.visuals().strong_text_color()
    } else if *locked {
        ui.visuals().text_color()
    } else {
        ui.visuals().weak_text_color().gamma_multiply(0.5)
    };
    let painter = ui.painter();
    // The body.
    let body = egui::Rect::from_min_max(at(-4.5, -0.5), at(4.5, 6.0));
    if *locked {
        painter.rect_filled(body, 1.0, color);
    } else {
        painter.rect_stroke(body, 1.0, Stroke::new(1.2, color), egui::StrokeKind::Inside);
    }
    // The shackle: over the body when locked, swung open when not.
    let shift = if *locked { 0.0 } else { 3.5 };
    let lift = if *locked { 0.0 } else { -1.5 };
    let shackle: Vec<Pos2> = (0..=12)
        .map(|k| {
            let t = std::f32::consts::PI * k as f32 / 12.0;
            at(shift - 3.0 * t.cos(), -0.5 + lift - 4.5 * t.sin())
        })
        .collect();
    let mut shape = shackle;
    if *locked {
        // Both ends go into the body.
        shape.insert(0, at(-3.0, -0.5));
        shape.push(at(3.0, -0.5));
    } else {
        // Only one end does.
        shape.insert(0, at(shift - 3.0, -0.5));
    }
    painter.add(Shape::line(shape, Stroke::new(1.5, color)));
    response
}

/// A warning mark: an amber triangle with an exclamation mark. The font
/// of the window has no such sign.
pub fn warning(ui: &mut Ui) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(14.0, 16.0), Sense::hover());
    let c = rect.center();
    let at = |x: f32, y: f32| Pos2::new(c.x + x, c.y + y);
    let amber = Color32::from_rgb(217, 151, 58);
    let painter = ui.painter();
    painter.add(egui::Shape::closed_line(
        vec![at(0.0, -5.5), at(6.0, 5.0), at(-6.0, 5.0)],
        Stroke::new(1.3, amber),
    ));
    painter.line_segment([at(0.0, -2.0), at(0.0, 1.5)], Stroke::new(1.4, amber));
    painter.circle_filled(at(0.0, 3.4), 0.8, amber);
    response
}

/// An error mark: a red circle with an exclamation mark, drawn as the
/// warning mark is.
pub fn error(ui: &mut Ui) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(14.0, 16.0), Sense::hover());
    let c = rect.center();
    let at = |x: f32, y: f32| Pos2::new(c.x + x, c.y + y);
    let red = Color32::from_rgb(220, 76, 70);
    let painter = ui.painter();
    painter.circle_stroke(c, 6.0, Stroke::new(1.3, red));
    painter.line_segment([at(0.0, -3.4), at(0.0, 1.0)], Stroke::new(1.4, red));
    painter.circle_filled(at(0.0, 3.0), 0.8, red);
    response
}

/// A dot that tells the state of a mesh.
pub fn state_dot(ui: &mut Ui, state: MeshState) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(12.0, 16.0), Sense::hover());
    let c = rect.center();
    let painter = ui.painter();
    let (green, amber) = (
        Color32::from_rgb(89, 179, 106),
        Color32::from_rgb(217, 151, 58),
    );
    match state {
        MeshState::None => {
            painter.circle_stroke(c, 3.6, Stroke::new(1.1, ui.visuals().weak_text_color()));
        }
        MeshState::Generating => {
            painter.circle_stroke(c, 3.6, Stroke::new(1.4, green));
        }
        MeshState::UpToDate => {
            painter.circle_filled(c, 4.0, green);
        }
        MeshState::OutOfDate => {
            painter.circle_filled(c, 4.0, amber);
        }
    }
    response.on_hover_text(match state {
        MeshState::None => "Not generated yet.",
        MeshState::Generating => "Being generated.",
        MeshState::UpToDate => "Made from the settings as they are now.",
        MeshState::OutOfDate => {
            "Out of date: what it was made from has changed since. Generate it again."
        }
    })
}

/// A button with an arrow that turns back (undo) or forward (redo).
pub fn turn_button(ui: &mut Ui, forward: bool, enabled: bool) -> Response {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(26.0, 22.0), sense);
    let visuals = ui.style().interact(&response);
    let painter = ui.painter();
    if enabled {
        painter.rect_filled(rect, 4.0, visuals.weak_bg_fill);
    }
    let color = if enabled {
        visuals.fg_stroke.color
    } else {
        ui.visuals().weak_text_color().gamma_multiply(0.5)
    };
    let c = rect.center() + Vec2::new(0.0, 1.0);
    // Mirrored for the arrow forward.
    let side = if forward { -1.0 } else { 1.0 };
    let radius = 5.5;
    // Three quarters of a circle, from the lower right over the top to
    // the left, where the head of the arrow points down.
    let arc: Vec<Pos2> = (0..=18)
        .map(|k| {
            let t = (60.0 - 240.0 * k as f32 / 18.0).to_radians();
            Pos2::new(c.x + side * radius * t.cos(), c.y + radius * t.sin())
        })
        .collect();
    painter.add(Shape::line(arc, Stroke::new(1.6, color)));
    let tip = Pos2::new(c.x - side * radius, c.y + 4.5);
    let head = vec![
        tip,
        Pos2::new(c.x - side * (radius + 3.6), c.y - 0.5),
        Pos2::new(c.x - side * (radius - 3.6), c.y - 0.5),
    ];
    painter.add(Shape::convex_polygon(head, color, Stroke::NONE));
    response
}

/// One step of the work in the bar at the top: its number in a circle and
/// its name, filled when it is the step that is open. A mesh that belongs
/// to the step shows its state as a dot.
pub fn step(
    ui: &mut Ui,
    number: usize,
    name: &str,
    open: bool,
    state: Option<MeshState>,
) -> Response {
    let font = egui::FontId::proportional(14.0);
    let text_color = if open {
        Color32::WHITE
    } else {
        ui.visuals().text_color()
    };
    let galley = ui
        .painter()
        .layout_no_wrap(name.to_string(), font.clone(), text_color);
    let dot = if state.is_some() { 14.0 } else { 0.0 };
    let size = Vec2::new(10.0 + 18.0 + 6.0 + galley.size().x + dot + 12.0, 28.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let accent = ui.visuals().selection.bg_fill;
    let fill = if open {
        accent
    } else if response.hovered() {
        ui.visuals().widgets.hovered.weak_bg_fill
    } else {
        ui.visuals().widgets.inactive.weak_bg_fill
    };
    let painter = ui.painter();
    painter.rect_filled(rect, 14.0, fill);
    // The number.
    let centre = Pos2::new(rect.left() + 10.0 + 9.0, rect.center().y);
    let ring = if open {
        Color32::WHITE
    } else {
        ui.visuals().weak_text_color()
    };
    painter.circle_stroke(centre, 9.0, Stroke::new(1.2, ring));
    painter.text(
        centre,
        egui::Align2::CENTER_CENTER,
        number.to_string(),
        egui::FontId::proportional(12.0),
        ring,
    );
    // The name.
    painter.galley(
        Pos2::new(
            centre.x + 9.0 + 6.0,
            rect.center().y - galley.size().y / 2.0,
        ),
        galley.clone(),
        text_color,
    );
    // The state of its mesh.
    if let Some(state) = state {
        let at = Pos2::new(rect.right() - 14.0, rect.center().y);
        let (green, amber) = (
            Color32::from_rgb(120, 214, 140),
            Color32::from_rgb(236, 170, 76),
        );
        match state {
            MeshState::None => {
                painter.circle_stroke(at, 3.4, Stroke::new(1.1, ring));
            }
            MeshState::Generating => {
                painter.circle_stroke(at, 3.4, Stroke::new(1.5, green));
            }
            MeshState::UpToDate => {
                painter.circle_filled(at, 3.8, green);
            }
            MeshState::OutOfDate => {
                painter.circle_filled(at, 3.8, amber);
            }
        }
    }
    response
}

/// The button of a step that makes its result: larger than the others and
/// in the colour of what is selected, so that it is found at once.
pub fn primary_button(ui: &mut Ui, text: &str, enabled: bool) -> Response {
    let fill = ui.visuals().selection.bg_fill;
    let label = egui::RichText::new(text)
        .strong()
        .size(15.0)
        .color(Color32::WHITE);
    ui.add_enabled(
        enabled,
        egui::Button::new(label)
            .fill(fill)
            .min_size(Vec2::new(132.0, 30.0)),
    )
}
