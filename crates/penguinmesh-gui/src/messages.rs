//! The Messages section, under the outliner: what went wrong, and what is
//! wrong now, in full. The status bar has room for one line and cuts it
//! short. Nothing pops up: warnings come often while the work goes on,
//! and are put right from the panels while they are in sight here.

use eframe::egui;
use penguinmesh_core::surface::{PatchMethod, SurfaceCheck};
use penguinmesh_core::volume::VolumeCheck;

use crate::document::Document;

/// Something to tell in the section.
pub struct Entry {
    /// What it is about, such as "Surface mesh failed".
    title: String,
    text: String,
    /// The patch it is about, which can be selected from here.
    patch: Option<usize>,
}

/// An error, or a warning that is told once, kept until cleared.
struct Kept {
    entry: Entry,
    error: bool,
}

/// What the section shows besides the warnings of the moment.
#[derive(Default)]
pub struct Messages {
    /// Oldest first.
    kept: Vec<Kept>,
}

impl Entry {
    /// What it is about.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// What it tells, in full.
    pub fn text(&self) -> &str {
        &self.text
    }
}

impl Messages {
    /// The errors and the warnings that are kept, oldest first, as an AI
    /// client is told of them: the kind, what it is about, and the text.
    pub fn kept(&self) -> impl Iterator<Item = serde_json::Value> + '_ {
        self.kept.iter().map(|kept| {
            serde_json::json!({
                "kind": if kept.error { "error" } else { "warning" },
                "about": kept.entry.title,
                "text": kept.entry.text,
            })
        })
    }

    /// Keep a failure of something done, in place of an earlier failure of
    /// the same. Returns the line for the status bar.
    pub fn fail(&mut self, title: impl Into<String>, text: impl Into<String>) -> String {
        self.keep(title.into(), text.into(), true)
    }

    /// Keep a warning that is told once, such as one about a file as it
    /// was opened. Returns the line for the status bar.
    pub fn warn(&mut self, title: impl Into<String>, text: impl Into<String>) -> String {
        self.keep(title.into(), text.into(), false)
    }

    /// Forget the failures of something that has now been done.
    pub fn settle(&mut self, title: &str) {
        self.kept.retain(|kept| kept.entry.title != title);
    }

    fn keep(&mut self, title: String, text: String, error: bool) -> String {
        let line = format!("{title} (see Messages)");
        self.settle(&title);
        self.kept.push(Kept {
            entry: Entry {
                title,
                text,
                patch: None,
            },
            error,
        });
        line
    }
}

/// What is wrong with the document now, for the user to put right. A
/// warning goes when what it tells of is put right.
pub fn warnings(document: &Document) -> Vec<Entry> {
    let mut out = Vec::new();
    for patch in 0..document.graph.patches.len() {
        if document.patch_method(patch) == PatchMethod::StructuredQuads
            && let Some(reason) = document.grid_obstacle(patch)
        {
            out.push(Entry {
                title: "Quad grid".into(),
                text: format!(
                    "{} is set to a quad grid and cannot be one: {reason}. Generating the \
                     surface mesh fails until the ridges are changed or the patch is set to \
                     triangles.",
                    capitalized(&document.patch_name(patch))
                ),
                patch: Some(patch),
            });
        }
    }
    if let Some(problem) = &document.layer_problem {
        out.push(Entry {
            title: "Layers".into(),
            text: problem.clone(),
            patch: None,
        });
    }
    if let Some(generated) = &document.generated {
        let check = &generated.check;
        if !check.required_hold() {
            out.push(Entry {
                title: "Surface mesh".into(),
                text: format!(
                    "The surface mesh does not have the required properties: {}. The Result \
                     of the Surface step has the numbers.",
                    surface_failures(check).join(", ")
                ),
                patch: None,
            });
        }
        let fewer: usize = generated
            .surface
            .layers
            .sides
            .iter()
            .map(|side| side.fewer.len())
            .sum();
        if fewer > 0 {
            out.push(Entry {
                title: "Layers".into(),
                text: format!(
                    "Fewer layers than set were made at {fewer} places. Show, below the Result \
                     of the Surface step, marks them."
                ),
                patch: None,
            });
        }
    }
    if let Some(volume) = &document.volume
        && !volume.check.required_hold()
    {
        out.push(Entry {
            title: "Volume mesh".into(),
            text: format!(
                "The volume mesh does not have the required properties: {}. The Result of the \
                 Volume step has the numbers.",
                volume_failures(&volume.check).join(", ")
            ),
            patch: None,
        });
    }
    out
}

/// The required properties of a surface mesh that do not hold, named as
/// the Result names them.
fn surface_failures(check: &SurfaceCheck) -> Vec<&'static str> {
    let mut out = Vec::new();
    if !check.ridge_points_kept {
        out.push("ridges kept");
    }
    if !check.manifold {
        out.push("manifold");
    }
    if !check.oriented {
        out.push("oriented");
    }
    if check.self_intersections > 0 {
        out.push("self-intersections");
    }
    if check.folds > 0 {
        out.push("folds");
    }
    if check.quads.as_ref().is_some_and(|q| q.not_convex > 0) {
        out.push("quads convex");
    }
    if let Some(layers) = &check.layers {
        if layers.not_convex > 0 {
            out.push("layers convex");
        }
        if layers.max_step > 1 {
            out.push("layer steps");
        }
    }
    out
}

/// The required properties of a volume mesh that do not hold, named as
/// the Result names them.
fn volume_failures(check: &VolumeCheck) -> Vec<&'static str> {
    let mut out = Vec::new();
    if check.surface_triangles_missing > 0 {
        out.push("lost triangles");
    }
    if check.inverted > 0 {
        out.push("inverted");
    }
    if check.open_faces > 0 {
        out.push("open faces");
    }
    if let Some(pyramids) = &check.pyramids {
        if pyramids.quads_without > 0 {
            out.push("quads lost");
        }
        if pyramids.sides_missing > 0 {
            out.push("sides lost");
        }
        if pyramids.inverted > 0 {
            out.push("pyramids inverted");
        }
    }
    if let Some(layers) = &check.layers {
        if layers.inverted > 0 {
            out.push("layers inverted");
        }
        if layers.faces_wrong > 0 {
            out.push(if layers.prisms + layers.hexahedra > 0 {
                "layer faces wrong"
            } else {
                "cube faces wrong"
            });
        }
    }
    if let Some(cubes) = &check.cubes {
        if cubes.inverted > 0 {
            out.push("cubes inverted");
        }
        if cubes.not_on_lattice > 0 {
            out.push("cubes off the lattice");
        }
        if cubes.angles_outside > 0 {
            out.push("joining angles out");
        }
    }
    if out.is_empty() {
        // What is left are the volume and the regions filled, which the
        // check decides; they are not decided again here.
        out.push("volume or regions filled");
    }
    out
}

fn capitalized(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// The section, at most `most` high; more scrolls. Returns the patch to
/// select when the Select button of a message about one is clicked.
pub fn section(
    ui: &mut egui::Ui,
    messages: &mut Messages,
    warnings: &[Entry],
    most: f32,
) -> Option<usize> {
    let mut select = None;
    let mut clear = false;
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.weak("MESSAGES");
        if !messages.kept.is_empty() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                clear = ui
                    .small_button("Clear")
                    .on_hover_text(
                        "Forget the errors, and the warnings told once. The other warnings stay \
                         as long as what they tell of.",
                    )
                    .clicked();
            });
        }
    });
    if messages.kept.is_empty() && warnings.is_empty() {
        ui.weak("No errors or warnings.");
    } else {
        // The panel at the bottom gives only the height it had before, so
        // the area asks for its height itself: as high as the messages, up
        // to `most`.
        egui::ScrollArea::vertical()
            .max_height(most)
            .min_scrolled_height(most)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                // The newest error first: it is the one just met.
                for kept in messages.kept.iter().rev() {
                    if let Some(patch) = entry_ui(ui, &kept.entry, kept.error) {
                        select = Some(patch);
                    }
                }
                for entry in warnings {
                    if let Some(patch) = entry_ui(ui, entry, false) {
                        select = Some(patch);
                    }
                }
            });
    }
    ui.add_space(4.0);
    if clear {
        messages.kept.clear();
    }
    select
}

/// One message: its mark and title, with Copy (and Select for a patch),
/// and the whole text below, wrapped.
fn entry_ui(ui: &mut egui::Ui, entry: &Entry, error: bool) -> Option<usize> {
    let mut select = None;
    ui.horizontal(|ui| {
        if error {
            crate::icons::error(ui);
        } else {
            crate::icons::warning(ui);
        }
        let color = if error {
            ui.visuals().error_fg_color
        } else {
            ui.visuals().warn_fg_color
        };
        ui.label(egui::RichText::new(&entry.title).strong().color(color));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button("Copy")
                .on_hover_text("Copy the message as text.")
                .clicked()
            {
                ui.ctx().copy_text(entry.text.clone());
            }
            if let Some(patch) = entry.patch
                && ui
                    .small_button("Select")
                    .on_hover_text("Select the patch, to see it in the view and to change it.")
                    .clicked()
            {
                select = Some(patch);
            }
        });
    });
    // Messages from the library start in lower case, to be read after
    // other words; here each stands alone.
    ui.add(egui::Label::new(capitalized(&entry.text)).wrap());
    ui.add_space(6.0);
    select
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn sample() -> Document {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        );
        Document::open_detected(Path::new(path))
    }

    // A patch set to a quad grid that cannot be one any more is warned of
    // by its number and its part, until it is put right.
    #[test]
    fn a_patch_that_cannot_be_a_grid_any_more_is_warned_of_with_its_part() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        assert!(warnings(&doc).is_empty());
        doc.set_patch_method(0, PatchMethod::StructuredQuads)
            .unwrap();
        let ridge = doc.graph.patches[0].ridges[0] as usize;
        doc.set_ridge_segments(&[ridge], 7);
        doc.end_drag();
        let now = warnings(&doc);
        assert_eq!(now.len(), 1);
        assert_eq!(now[0].patch, Some(0));
        let part = &doc.project().parts[0].name;
        let start = format!("Patch 0 of part '{part}' is set to a quad grid and cannot be one: ");
        assert!(now[0].text.starts_with(&start), "{}", now[0].text);
        // Put right, the warning goes.
        doc.undo();
        assert!(warnings(&doc).is_empty());
    }

    // A failure is kept in place of an earlier failure of the same, and is
    // forgotten once the same is done; the status bar gets a short line.
    #[test]
    fn a_failure_is_kept_until_the_same_is_done() {
        let mut messages = Messages::default();
        let line = messages.fail("Surface mesh failed", "patch 0 cannot be a grid");
        assert_eq!(line, "Surface mesh failed (see Messages)");
        messages.fail("Save failed", "could not write the file");
        messages.fail("Surface mesh failed", "patch 1 cannot be a grid");
        let texts: Vec<&str> = messages
            .kept
            .iter()
            .map(|k| k.entry.text.as_str())
            .collect();
        assert_eq!(
            texts,
            ["could not write the file", "patch 1 cannot be a grid"]
        );
        messages.settle("Surface mesh failed");
        assert_eq!(messages.kept.len(), 1);
    }
}
