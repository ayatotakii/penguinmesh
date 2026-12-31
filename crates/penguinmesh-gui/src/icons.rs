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
    /// The volume layers: a stack of slabs, in the color of the text.
    VolumeLayers,
}

/// Whether a mesh is there, whether it still belongs to what it was made
/// from, and whether it has the properties it must have. The dot of a mesh
/// tells it in the same colors wherever it is: in the bar of the steps, in
/// the outliner and beside its Result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshState {
    None,
    Generating,
    UpToDate,
    OutOfDate,
    /// It does not have the required properties. It can be looked at and
    /// used all the same.
    Fails,
}

/// The colors of the dots of [`MeshState`].
pub const GREEN: Color32 = Color32::from_rgb(89, 179, 106);
pub const AMBER: Color32 = Color32::from_rgb(217, 151, 58);
pub const RED: Color32 = Color32::from_rgb(220, 76, 70);

impl MeshState {
    /// What the dot tells of a mesh, when pointed at.
    pub fn hint(self) -> &'static str {
        match self {
            MeshState::None => "Not generated yet.",
            MeshState::Generating => "Being generated.",
            MeshState::UpToDate => {
                "Green: made from the settings as they are now, and it has the required \
                 properties. That says nothing of its quality: the numbers of its Result tell \
                 that."
            }
            MeshState::OutOfDate => {
                "Out of date: what it was made from has changed since. Generate it again."
            }
            MeshState::Fails => {
                "Red: it does not have the required properties; Messages tells which. It can \
                 be looked at and exported all the same."
            }
        }
    }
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
        Icon::VolumeLayers => {
            // Three slabs stacked on a face, as the prisms of the layers
            // are; the lower ones darker.
            let color = ui.visuals().text_color();
            for (k, y) in [6.0, 2.0, -2.0].into_iter().enumerate() {
                let slab = vec![at(-8.0, y), at(3.0, y), at(8.0, y - 4.0), at(-3.0, y - 4.0)];
                let fill = color.gamma_multiply(0.35 - 0.1 * k as f32);
                painter.add(Shape::convex_polygon(slab.clone(), fill, Stroke::NONE));
                painter.add(Shape::closed_line(slab, thin));
            }
        }
    }
    response
}

/// What a button with a small picture does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glyph {
    /// Select with the pointer.
    Select,
    /// Lay a line through clicked points.
    Draw,
    /// Run a line on from an edge.
    Extend,
    /// Pick connected faces.
    Faces,
    /// Cut a line into a surface.
    Knife,
    /// Show the whole of something in the view.
    Fit,
    /// What the view draws.
    Show,
    /// The plane something is cut open at.
    Clip,
    /// Copy values.
    Copy,
    /// Paste the values copied.
    Paste,
}

/// A button with a small picture before its name, drawn as selected when
/// `selected`: for the tools and the switches of the view, which are
/// found faster by their picture than by reading.
pub fn glyph_button(ui: &mut Ui, glyph: Glyph, text: &str, selected: bool) -> Response {
    let padding = ui.spacing().button_padding;
    let font = egui::TextStyle::Button.resolve(ui.style());
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), font, Color32::PLACEHOLDER);
    let gap = if text.is_empty() { 0.0 } else { 4.0 };
    let size = Vec2::new(
        2.0 * padding.x + 16.0 + gap + galley.size().x,
        (2.0 * padding.y + 16.0).max(ui.spacing().interact_size.y),
    );
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let visuals = ui.style().interact_selectable(&response, selected);
    if selected || response.hovered() || response.has_focus() {
        ui.painter().rect(
            rect.expand(visuals.expansion),
            visuals.corner_radius,
            visuals.weak_bg_fill,
            visuals.bg_stroke,
            egui::StrokeKind::Inside,
        );
    }
    let color = visuals.text_color();
    let c = Pos2::new(rect.left() + padding.x + 8.0, rect.center().y);
    paint_glyph(ui.painter(), c, glyph, color);
    let at = Pos2::new(c.x + 8.0 + gap, rect.center().y - 0.5 * galley.size().y);
    ui.painter().galley(at, galley, color);
    response
}

fn paint_glyph(painter: &egui::Painter, c: Pos2, glyph: Glyph, color: Color32) {
    let at = |x: f32, y: f32| Pos2::new(c.x + x, c.y + y);
    let stroke = Stroke::new(1.3, color);
    let thin = Stroke::new(1.0, color);
    let faint = color.gamma_multiply(0.3);
    match glyph {
        Glyph::Select => {
            // The arrow of a pointer.
            let arrow = vec![
                at(-4.0, -6.5),
                at(-4.0, 4.5),
                at(-1.2, 2.0),
                at(1.0, 6.5),
                at(2.8, 5.6),
                at(0.8, 1.4),
                at(4.5, 1.4),
            ];
            painter.add(Shape::closed_line(arrow, stroke));
        }
        Glyph::Draw => {
            // A line through the points clicked.
            let points = [at(-6.0, 4.5), at(-2.0, -3.0), at(2.0, 2.5), at(6.0, -5.0)];
            painter.add(Shape::line(points.to_vec(), thin));
            for point in points {
                painter.circle_filled(point, 1.8, color);
            }
        }
        Glyph::Extend => {
            // An edge, and the line running on from it both ways.
            painter.line_segment([at(-2.5, 2.0), at(2.5, -2.0)], Stroke::new(2.2, color));
            for sign in [-1.0, 1.0] {
                let tip = at(sign * 6.5, -sign * 5.2);
                painter.line_segment([at(sign * 3.6, -sign * 2.9), tip], thin);
                let back = Vec2::new(-sign * 0.78, sign * 0.62);
                let side = Vec2::new(back.y, -back.x);
                painter.add(Shape::line(
                    vec![
                        tip + 3.2 * back + 2.2 * side,
                        tip,
                        tip + 3.2 * back - 2.2 * side,
                    ],
                    thin,
                ));
            }
        }
        Glyph::Faces => {
            // Two pieces of a surface that are not connected: the one
            // picked whole, filled and in solid lines, the other in
            // dashed ones.
            let picked = vec![at(-8.0, 5.0), at(-8.0, -3.0), at(-1.5, -5.5), at(-1.5, 2.5)];
            let fill = color.gamma_multiply(0.45);
            painter.add(Shape::convex_polygon(picked.clone(), fill, Stroke::NONE));
            painter.add(Shape::closed_line(picked, stroke));
            let other = [at(1.5, 5.5), at(1.5, -2.5), at(8.0, -5.0), at(8.0, 3.0)];
            let dashes = Stroke::new(1.1, color);
            for k in 0..4 {
                let side = [other[k], other[(k + 1) % 4]];
                painter.extend(Shape::dashed_line(&side, dashes, 1.7, 1.7));
            }
        }
        Glyph::Knife => {
            // A blade and its handle.
            let blade = vec![at(-6.5, 6.0), at(2.0, -4.0), at(4.5, -1.5), at(-2.5, 4.5)];
            painter.add(Shape::convex_polygon(blade.clone(), faint, Stroke::NONE));
            painter.add(Shape::closed_line(blade, thin));
            painter.line_segment([at(3.2, -2.8), at(6.3, -6.0)], Stroke::new(2.6, color));
        }
        Glyph::Fit => {
            // The corners of a frame, with what is shown in its middle.
            for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let corner = vec![
                    at(6.5 * x, 3.0 * y),
                    at(6.5 * x, 6.0 * y),
                    at(3.0 * x, 6.0 * y),
                ];
                painter.add(Shape::line(corner, stroke));
            }
            painter.rect_filled(
                egui::Rect::from_center_size(c, Vec2::new(5.0, 4.0)),
                0.5,
                color,
            );
        }
        Glyph::Show => {
            // An eye.
            let lid = |sign: f32| -> Vec<Pos2> {
                (0..=12)
                    .map(|k| {
                        let t = k as f32 / 12.0;
                        let x = -7.0 + 14.0 * t;
                        at(x, sign * 4.5 * (std::f32::consts::PI * t).sin())
                    })
                    .collect()
            };
            painter.add(Shape::line(lid(-1.0), stroke));
            painter.add(Shape::line(lid(1.0), stroke));
            painter.circle_filled(c, 2.2, color);
        }
        Glyph::Clip => {
            // A box, the part before the plane taken away.
            let kept = vec![at(-6.0, -5.0), at(1.5, -5.0), at(-1.5, 5.5), at(-6.0, 5.5)];
            painter.add(Shape::convex_polygon(kept.clone(), faint, Stroke::NONE));
            painter.add(Shape::closed_line(kept, thin));
            painter.line_segment([at(3.0, -7.0), at(-2.5, 7.0)], Stroke::new(1.8, color));
            let gone = vec![at(3.2, -5.0), at(6.5, -5.0), at(6.5, 5.5), at(0.2, 5.5)];
            painter.add(Shape::line(
                gone,
                Stroke::new(0.8, color.gamma_multiply(0.5)),
            ));
        }
        Glyph::Copy => {
            // Two sheets, one over the other.
            let sheet = |x: f32, y: f32| egui::Rect::from_min_size(at(x, y), Vec2::new(8.5, 10.0));
            let back = sheet(-6.0, -6.5);
            painter.rect_stroke(back, 1.0, thin, egui::StrokeKind::Middle);
            let front = sheet(-2.5, -3.0);
            painter.rect(front, 1.0, faint, stroke, egui::StrokeKind::Middle);
        }
        Glyph::Paste => {
            // A clipboard, with a sheet on it.
            let board = egui::Rect::from_min_max(at(-5.5, -5.5), at(5.5, 7.0));
            painter.rect_stroke(board, 1.0, stroke, egui::StrokeKind::Middle);
            let clip = egui::Rect::from_min_max(at(-2.5, -7.5), at(2.5, -4.0));
            painter.rect_filled(clip, 1.0, color);
            let sheet = egui::Rect::from_min_max(at(-3.0, -2.0), at(3.0, 4.5));
            painter.rect_filled(sheet, 0.5, faint);
            for y in [0.0, 2.3] {
                painter.line_segment([at(-1.8, y), at(1.8, y)], thin);
            }
        }
    }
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
    // With nothing to show (the eye cannot be clicked), the lids alone,
    // faint: neither open nor shut.
    let there = ui.is_enabled();
    let color = if !there {
        ui.visuals().weak_text_color().gamma_multiply(0.45)
    } else if *on {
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
    if !there {
        return response;
    }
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
    let amber = AMBER;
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
    let red = RED;
    let painter = ui.painter();
    painter.circle_stroke(c, 6.0, Stroke::new(1.3, red));
    painter.line_segment([at(0.0, -3.4), at(0.0, 1.0)], Stroke::new(1.4, red));
    painter.circle_filled(at(0.0, 3.0), 0.8, red);
    response
}

/// The mark of a patch set to a curved surface: an arc over its chord.
pub fn curved(ui: &mut Ui) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(14.0, 16.0), Sense::hover());
    let c = rect.center();
    let stroke = Stroke::new(1.3, ui.visuals().text_color());
    let arc: Vec<Pos2> = (0..=12)
        .map(|k| {
            let t = std::f32::consts::PI * (1.0 + k as f32 / 12.0);
            Pos2::new(c.x + 5.5 * t.cos(), c.y + 3.5 + 6.5 * t.sin())
        })
        .collect();
    ui.painter().add(Shape::line(arc, stroke));
    response
}

/// A dot that tells the state of a mesh. The caller tells what it means
/// when pointed at (see [`MeshState::hint`]).
pub fn state_dot(ui: &mut Ui, state: MeshState) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(12.0, 16.0), Sense::hover());
    let c = rect.center();
    let painter = ui.painter();
    match state {
        MeshState::None => {
            painter.circle_stroke(c, 3.6, Stroke::new(1.1, ui.visuals().weak_text_color()));
        }
        MeshState::Generating => {
            painter.circle_stroke(c, 3.6, Stroke::new(1.4, GREEN));
        }
        MeshState::UpToDate => {
            painter.circle_filled(c, 4.0, GREEN);
        }
        MeshState::OutOfDate => {
            painter.circle_filled(c, 4.0, AMBER);
        }
        MeshState::Fails => {
            painter.circle_filled(c, 4.0, RED);
        }
    }
    response
}

/// The mark of a ridge with layers along it on the surface: the ridge,
/// thick, with two rows of thin quadrilaterals along it.
pub fn ridge_layers_mark(ui: &mut Ui, color: Color32) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(14.0, 16.0), Sense::hover());
    let c = rect.center();
    let at = |x: f32, y: f32| Pos2::new(c.x + x, c.y + y);
    let painter = ui.painter();
    painter.line_segment([at(-6.0, 5.0), at(6.0, 5.0)], Stroke::new(2.2, color));
    for y in [1.0, -2.5] {
        painter.line_segment([at(-6.0, y), at(6.0, y)], Stroke::new(1.0, color));
    }
    for x in [-6.0, -2.0, 2.0, 6.0] {
        painter.line_segment([at(x, 5.0), at(x, -2.5)], Stroke::new(0.8, color));
    }
    response
}

/// The mark of a ridge in a link: two links of a chain, one through the
/// other.
pub fn link_mark(ui: &mut Ui) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(16.0, 16.0), Sense::hover());
    let c = rect.center();
    let stroke = Stroke::new(1.3, ui.visuals().text_color());
    let painter = ui.painter();
    // Each link a rounded slot along the diagonal, the two overlapping.
    for shift in [-2.6_f32, 2.6] {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        let (u, v) = (egui::vec2(h, -h), egui::vec2(h, h));
        let center = c + u * shift;
        let ring: Vec<Pos2> = (0..=24)
            .map(|k| {
                let t = std::f32::consts::TAU * k as f32 / 24.0;
                // A stadium: half circles of radius 2.4 joined by straight
                // sides 2.4 long.
                let (s, w) = (t.sin(), t.cos());
                let along = 2.4 * w + 1.2 * w.signum();
                center + u * along + v * 2.4 * s
            })
            .collect();
        painter.add(Shape::line(ring, stroke));
    }
    response
}

/// The mark of a patch with volume layers on it: a stack of
/// slabs, as prisms stand on its faces.
pub fn volume_layers_mark(ui: &mut Ui, color: Color32) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(14.0, 16.0), Sense::hover());
    let c = rect.center();
    let at = |x: f32, y: f32| Pos2::new(c.x + x, c.y + y);
    let painter = ui.painter();
    for (k, y) in [5.0, 1.5, -2.0].into_iter().enumerate() {
        let slab = vec![at(-6.5, y), at(2.5, y), at(6.5, y - 3.0), at(-2.5, y - 3.0)];
        let fill = color.gamma_multiply(0.25 + 0.25 * k as f32);
        painter.add(Shape::convex_polygon(slab.clone(), fill, Stroke::NONE));
        painter.add(Shape::closed_line(slab, Stroke::new(1.0, color)));
    }
    response
}

/// A small square in the color of a patch, as the view draws it with
/// Color by patch.
pub fn swatch(ui: &mut Ui, color: Color32, sense: Sense) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(12.0, 12.0), sense);
    ui.painter().rect_filled(rect, 2.0, color);
    response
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

/// The button of a step in a small window: its name, `width` wide, with the
/// dot of its mesh over the corner once there is something to tell.
pub fn small_step(
    ui: &mut Ui,
    name: &str,
    width: f32,
    open: bool,
    state: Option<MeshState>,
) -> Response {
    let size = Vec2::new(width, ui.spacing().interact_size.y.max(30.0));
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());
    let accent = ui.visuals().selection.bg_fill;
    let (fill, text) = if open {
        (accent, ui.visuals().selection.stroke.color)
    } else {
        let visuals = ui.visuals();
        (visuals.widgets.inactive.weak_bg_fill, visuals.text_color())
    };
    let painter = ui.painter();
    painter.rect_filled(rect, 8.0, fill);
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        name,
        egui::FontId::proportional(14.0),
        text,
    );
    let dot = match state {
        Some(MeshState::UpToDate) => GREEN,
        Some(MeshState::OutOfDate | MeshState::Generating) => AMBER,
        Some(MeshState::Fails) => RED,
        Some(MeshState::None) | None => return response,
    };
    let at = Pos2::new(rect.right() - 7.0, rect.top() + 7.0);
    painter.circle(at, 4.5, dot, Stroke::new(1.0, Color32::WHITE));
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
    let center = Pos2::new(rect.left() + 10.0 + 9.0, rect.center().y);
    let ring = if open {
        Color32::WHITE
    } else {
        ui.visuals().weak_text_color()
    };
    painter.circle_stroke(center, 9.0, Stroke::new(1.2, ring));
    painter.text(
        center,
        egui::Align2::CENTER_CENTER,
        number.to_string(),
        egui::FontId::proportional(12.0),
        ring,
    );
    // The name.
    painter.galley(
        Pos2::new(
            center.x + 9.0 + 6.0,
            rect.center().y - galley.size().y / 2.0,
        ),
        galley.clone(),
        text_color,
    );
    // The state of its mesh.
    if let Some(state) = state {
        let at = Pos2::new(rect.right() - 14.0, rect.center().y);
        // Lighter than in the outliner, to stand out on the fill of the
        // step that is open.
        let (green, amber, red) = (
            Color32::from_rgb(120, 214, 140),
            Color32::from_rgb(236, 170, 76),
            Color32::from_rgb(244, 98, 90),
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
            MeshState::Fails => {
                // Ringed in white, so that red stands out on the blue of
                // the step that is open.
                painter.circle_filled(at, 4.6, Color32::WHITE);
                painter.circle_filled(at, 3.8, red);
            }
        }
    }
    response
}

/// The button of a step that makes its result: larger than the others and
/// in the color of what is selected, so that it is found at once. With
/// `stale`, what it made is out of date, and it is in the color of that.
pub fn primary_button(ui: &mut Ui, text: &str, enabled: bool, stale: bool) -> Response {
    let (fill, color) = if stale {
        (Color32::from_rgb(217, 151, 58), Color32::BLACK)
    } else {
        (ui.visuals().selection.bg_fill, Color32::WHITE)
    };
    let label = egui::RichText::new(text).strong().size(15.0).color(color);
    ui.add_enabled(
        enabled,
        egui::Button::new(label)
            .fill(fill)
            .min_size(Vec2::new(132.0, 30.0)),
    )
}
