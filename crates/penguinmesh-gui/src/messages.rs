//! The Messages section, under the outliner: what went wrong, and what is
//! wrong now, in full. The status bar has room for one line and cuts it
//! short. Nothing pops up: warnings come often while the work goes on,
//! and are put right from the panels while they are in sight here.
//!
//! A message has its title, the buttons that put right what it tells of,
//! then its text, and under the text a line for each thing it tells of,
//! with Show where it is known where that is.

use eframe::egui;
use penguinmesh_core::surface::{FLAT_ANGLE_DEG, MOST_PLACES, PatchMethod, SurfaceCheck};
use penguinmesh_core::volume::{LayerDefects, VolumeCheck};

use crate::document::Document;
use crate::words::{count, noun, position};

/// Something to tell in the section.
pub struct Entry {
    /// What it is about, such as "Surface mesh failed".
    title: String,
    text: String,
    /// What it tells of, one line each, under the text.
    items: Vec<Item>,
    /// The patch it is about, which can be selected from here.
    patch: Option<usize>,
    /// What can be done about it from here, each as a button.
    fixes: Vec<Fix>,
}

/// A line of a message, and the places it tells of, where they are
/// known: Show marks them in the view and turns the view to them.
pub struct Item {
    text: String,
    places: Vec<[f64; 3]>,
    /// What the view shows to see them.
    seen: Seen,
}

/// What the view shows to see places of a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seen {
    /// The surface mesh, in the Surface step.
    SurfaceMesh,
    /// The volume layers on the surface mesh, in the Volume
    /// step.
    Layers,
    /// The volume mesh, in the Volume step.
    VolumeMesh,
}

/// Something that puts right what a warning tells of, or shows where it
/// is, done from the button of the warning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fix {
    /// Mark the grid points where fewer layers were made than set, and
    /// turn the view to them; or take the marks away.
    ShowFewer,
    /// Give the layers that meet those of the selected ridges their first
    /// height and growth.
    AlignLayers,
    /// Set the layers of the surface mesh along the sides of ridges where
    /// the volume layers end; there are this many.
    SetMissingBands(usize),
    /// Set fans along the ridges that the fans need to end; there are this
    /// many.
    SetNeededFans(usize),
    /// Link two ridges, by their numbers, to have the same number of
    /// segments: ridges across a patch that is to be a quad grid.
    LinkRidges([u32; 2]),
    /// Give a ridge, by its number, so many segments: the number of the
    /// ridge across a patch that is to be a quad grid.
    RidgeSegments { ridge: u32, segments: u32 },
    /// Make the faces of a patch triangles.
    PatchTriangles(usize),
}

/// What was asked for in the section.
#[derive(Debug, Clone, PartialEq)]
pub enum Asked {
    /// Select this patch.
    Select(usize),
    Fix(Fix),
    /// Mark these places in the view and turn the view to them, showing
    /// what they are seen on; or take the marks away if they are marked.
    Show(Vec<[f64; 3]>, Seen),
}

impl Fix {
    /// The button, and what it tells when pointed at. `fewer_shown`:
    /// whether the places with fewer layers are marked now.
    fn button(self, fewer_shown: bool) -> (String, String) {
        match self {
            Fix::ShowFewer => (
                if fewer_shown { "Hide" } else { "Show" }.to_string(),
                "Mark the grid points where fewer layers were made than set, and turn the \
                 view to them."
                    .into(),
            ),
            Fix::AlignLayers => (
                "Align the layers they meet".to_string(),
                "Give the layers that end on the same end of a ridge as the layers of the \
                 ridges selected in the Ridges step, from its other side, the same first \
                 height and growth ratio as theirs. Their numbers of layers stay."
                    .into(),
            ),
            Fix::SetMissingBands(sides) => (
                format!(
                    "Set the layers along {}",
                    if sides == 1 {
                        "1 side of a ridge".to_string()
                    } else {
                        format!("{sides} sides of ridges")
                    }
                ),
                "Where the layers end at a ridge, the patch across it needs layers along \
                 the ridge on the surface, with the same first height and growth ratio and \
                 as many layers: their quadrilaterals are the side of the layers. This sets \
                 them (as Layers along ridges in the Ridges step does) and generates the \
                 surface mesh again. Undo takes them away."
                    .into(),
            ),
            Fix::SetNeededFans(ridges) => (
                format!(
                    "Set fans along the {} that the fans need to end",
                    count(ridges, "ridge")
                ),
                "A fan ends only where it goes on into other fans. This gives a fan to the \
                 fewest ridges with which the fans that are set can end, of as many parts \
                 as fit them. Undo takes them away. Other ridges that fold outwards are \
                 offered fans once these are made."
                    .into(),
            ),
            Fix::LinkRidges([a, b]) => (
                format!("Link ridges {a} and {b}"),
                format!(
                    "Link the two ridges, so that they have the same number of segments from \
                     now on, as Link in the Ridges step does: a change to one of them is a \
                     change to both. They take the settings of ridge {a}, and get the mean of \
                     the numbers they would have each unless ridge {a} has one set. Undo takes \
                     it back."
                ),
            ),
            Fix::RidgeSegments { ridge, segments } => (
                format!("Give ridge {ridge} {}", count(segments as usize, "segment")),
                format!(
                    "Give ridge {ridge} as many segments as the ridge across the patch from \
                     it has. Undo takes it back."
                ),
            ),
            Fix::PatchTriangles(patch) => (
                format!("Set patch {patch} to triangles"),
                "Make the faces of the patch triangles instead of a quad grid. Undo takes it \
                 back."
                    .into(),
            ),
        }
    }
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
    fn new(title: impl Into<String>, text: impl Into<String>) -> Self {
        Entry {
            title: title.into(),
            text: text.into(),
            items: Vec::new(),
            patch: None,
            fixes: Vec::new(),
        }
    }

    /// What it is about.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// What it tells, in full: the text, and a line for each thing it
    /// tells of.
    pub fn text(&self) -> String {
        let mut text = self.text.clone();
        for item in &self.items {
            text.push_str(&format!("\n• {}", item.text));
        }
        text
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
                "text": kept.entry.text(),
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

    /// Forget the failures of something that has now been done, or that
    /// is being done again.
    pub fn settle(&mut self, title: &str) {
        self.kept.retain(|kept| kept.entry.title != title);
    }

    fn keep(&mut self, title: String, text: String, error: bool) -> String {
        let line = format!("{title} (see Messages)");
        self.settle(&title);
        self.kept.push(Kept {
            entry: Entry::new(title, text),
            error,
        });
        line
    }
}

/// The patches set to a quad grid that cannot be one as the ridges are,
/// with why: generating the surface mesh fails for each of them, and the
/// warning of each tells it.
pub fn grid_obstacles(document: &Document) -> Vec<(usize, String)> {
    (0..document.graph.patches.len())
        .filter(|&patch| document.patch_method(patch) == PatchMethod::StructuredQuads)
        .filter_map(|patch| Some((patch, document.grid_obstacle(patch)?.to_string())))
        .collect()
}

/// What puts right that opposite ridges of a patch that is to be a quad
/// grid differ in their numbers of segments (quad-surface-meshing 6.1,
/// condition 3): for every such pair, the two linked, as far as one of
/// them is not locked (an unlocked one cannot join a locked one first),
/// and either ridge given the number of the other, as far as it is not
/// locked. Read from the reason the patch cannot be a grid.
fn segment_fixes(document: &Document, reason: &str) -> Vec<Fix> {
    let mut fixes = Vec::new();
    let place = |id: u32| {
        document
            .graph
            .ridges
            .iter()
            .position(|ridge| ridge.id == id)
    };
    let locked = |id: u32| place(id).is_none_or(|at| document.ridge_rule(at).locked);
    for (at, _) in reason.match_indices("ridge ") {
        let Some([a, m, b, n]) = segment_pair(&reason[at..]) else {
            continue;
        };
        let link = match (locked(a), locked(b)) {
            (_, false) => Some(Fix::LinkRidges([a, b])),
            (false, true) => Some(Fix::LinkRidges([b, a])),
            (true, true) => None,
        };
        if let Some(fix) = link
            && place(a).is_some()
            && place(b).is_some()
            && !fixes.contains(&fix)
        {
            fixes.push(fix);
        }
        for (ridge, segments) in [(a, n), (b, m)] {
            let fix = Fix::RidgeSegments { ridge, segments };
            if !locked(ridge) && !fixes.contains(&fix) {
                fixes.push(fix);
            }
        }
    }
    fixes
}

/// The two ridges and their numbers of segments at the start of `text`,
/// as the reason a patch cannot be a quad grid tells them: "ridge 3 has
/// 10 segments and the opposite ridge 5 has 11" (or "has 1 segment").
fn segment_pair(text: &str) -> Option<[u32; 4]> {
    let rest = text.strip_prefix("ridge ")?;
    let (a, rest) = rest.split_once(" has ")?;
    let (m, rest) = rest.split_once(" segment")?;
    let rest = rest.strip_prefix('s').unwrap_or(rest);
    let rest = rest.strip_prefix(" and the opposite ridge ")?;
    let (b, rest) = rest.split_once(" has ")?;
    let n: String = rest.chars().take_while(char::is_ascii_digit).collect();
    Some([
        a.parse().ok()?,
        m.parse().ok()?,
        b.parse().ok()?,
        n.parse().ok()?,
    ])
}

/// What is wrong with the document now, for the user to put right. A
/// warning goes when what it tells of is put right. `meshing`: whether a
/// step that makes the meshes is open, where it is told that parts
/// without ridges lose their sharp edges.
pub fn warnings(document: &Document, meshing: bool) -> Vec<Entry> {
    let mut out = Vec::new();
    let part = |patch: usize| document.patch_part(patch);
    for (patch, reason) in grid_obstacles(document) {
        let mut fixes = segment_fixes(document, &reason);
        fixes.push(Fix::PatchTriangles(patch));
        out.push(Entry {
            patch: Some(patch),
            fixes,
            ..Entry::new(
                "Quad grid",
                format!(
                    "{} is set to a quad grid and cannot be one: {reason}. Generating the \
                     surface mesh fails until this is fixed.",
                    capitalized(&PatchNames::new(&part).name(patch))
                ),
            )
        });
    }
    // Parts without ridges: their sharp edges are lost in the surface
    // mesh (R1).
    let bare: Vec<String> = (document.project().parts.iter().enumerate())
        .filter(|&(part, _)| document.ridges_of_part.get(part).copied().unwrap_or(0) == 0)
        .map(|(_, part)| format!("'{}'", part.name))
        .collect();
    if meshing && !bare.is_empty() {
        let names = match bare.as_slice() {
            [one] => format!("Part {one} has"),
            [first @ .., last] => format!("Parts {} and {last} have", first.join(", ")),
            [] => unreachable!(),
        };
        out.push(Entry::new(
            "No ridges",
            format!(
                "{names} no ridges: the surface mesh does not keep {} sharp edges. Detect \
                 the ridges, or draw them, in the Ridges step.",
                if bare.len() == 1 { "its" } else { "their" }
            ),
        ));
    }
    if let Some(problem) = &document.layer_problem {
        out.push(Entry {
            fixes: vec![Fix::AlignLayers],
            ..Entry::new("Layers along ridges", problem.clone())
        });
    }
    if let Some(generated) = &document.generated {
        let check = &generated.check;
        if !check.required_hold() {
            out.push(Entry {
                items: surface_failures(check),
                ..Entry::new(
                    "Surface mesh",
                    "The surface mesh does not have these required properties. The Result \
                     of the Surface step has the numbers.",
                )
            });
        }
        if check.flat_triangles > 0 {
            out.push(Entry {
                items: vec![Item {
                    text: format!(
                        "{} with an angle below {FLAT_ANGLE_DEG}°",
                        count(check.flat_triangles, "triangle")
                    ),
                    places: check.places.flat_triangles.clone(),
                    seen: Seen::SurfaceMesh,
                }],
                ..Entry::new(
                    "Flat triangles",
                    "The surface mesh has triangles that are almost flat. They come up where \
                     ridges meet whose grid points are spaced very differently, and where a \
                     patch is very narrow. The volume mesh keeps them.",
                )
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
                fixes: vec![Fix::ShowFewer],
                ..Entry::new(
                    "Layers along ridges",
                    format!(
                        "Fewer layers than set were made at {}.",
                        count(fewer, "place")
                    ),
                )
            });
        }
        // The volume layers, which stand on a surface mesh
        // that is up to date.
        if !document.surface_is_stale() {
            let entry = match (&document.layers_problem, &document.layers) {
                (Some(problem), _) => Some(Entry::new(
                    "Volume layers",
                    format!("The layers cannot be made: {problem}"),
                )),
                (None, Some(layers)) if !layers.layers.defects.is_empty() => {
                    let defects = &layers.layers.defects;
                    let mut fixes = Vec::new();
                    let missing = document.missing_bands().len();
                    if missing > 0 {
                        fixes.push(Fix::SetMissingBands(missing));
                    }
                    let needed = document
                        .fan_candidates()
                        .iter()
                        .filter(|offer| offer.needed)
                        .count();
                    if needed > 0 {
                        fixes.push(Fix::SetNeededFans(needed));
                    }
                    Some(Entry {
                        items: layer_defects(
                            defects,
                            &layers.layers.points,
                            layer_cells_middles(&layers.layers),
                            &generated.surface.ridge_points,
                            &part,
                        ),
                        fixes,
                        ..Entry::new(
                            "Volume layers",
                            "The layers cannot be made as they are set (marked red in the \
                             view):",
                        )
                    })
                }
                _ => None,
            };
            out.extend(entry);
        }
    }
    if let Some(volume) = &document.volume
        && !volume.check.required_hold()
    {
        out.push(Entry {
            items: volume_failures(&volume.check),
            ..Entry::new(
                "Volume mesh",
                "The volume mesh does not have these required properties. The Result of the \
                 Volume step has the numbers.",
            )
        });
    }
    out
}

/// The middles of the first cells of the layers turned inside out, as
/// [`LayerDefects::turned`] counts them.
fn layer_cells_middles(layers: &penguinmesh_core::volume::Layers) -> Vec<[f64; 3]> {
    let at = |v: u32| layers.points[v as usize];
    let middle = |corners: &[u32]| side_middle(corners, &at);
    let (prisms, hexahedra, tets) = (
        layers.prisms.len(),
        layers.hexahedra.len(),
        layers.tets.len(),
    );
    let cell = |t: usize| -> Option<[f64; 3]> {
        if t < prisms {
            Some(middle(&layers.prisms[t]))
        } else if t < prisms + hexahedra {
            Some(middle(&layers.hexahedra[t - prisms]))
        } else if t < prisms + hexahedra + tets {
            Some(middle(&layers.tets[t - prisms - hexahedra]))
        } else {
            Some(middle(layers.pyramids.get(t - prisms - hexahedra - tets)?))
        }
    };
    let turned = layers.defects.turned.iter().take(MOST_PLACES);
    turned.filter_map(|&t| cell(t as usize)).collect()
}

/// What can be changed to make layers thinner, as the panels name it.
const THINNER: &str = "make them thinner where they are: fewer Layers, a smaller First \
                       height or a smaller Growth ratio (Thickness tells how thick they are)";

/// How one line of a message names patches: by number, with the part a
/// patch lies on where that part is not the one the line named last. A
/// line that lists several patches of a part names the part once, and
/// still says where each patch is.
struct PatchNames<'a> {
    part: &'a dyn Fn(usize) -> Option<String>,
    last: Option<String>,
}

impl<'a> PatchNames<'a> {
    fn new(part: &'a dyn Fn(usize) -> Option<String>) -> Self {
        PatchNames { part, last: None }
    }

    fn name(&mut self, patch: usize) -> String {
        match (self.part)(patch) {
            Some(part) if self.last.as_ref() != Some(&part) => {
                let name = format!("patch {patch} of part '{part}'");
                self.last = Some(part);
                name
            }
            _ => format!("patch {patch}"),
        }
    }
}

/// The defects of the volume layers, a line each, with the
/// places they are at (theory: layers 8.1). `turned` are the middles of
/// the first cells turned inside out, `ridge_points` the grid points of
/// the ridges of the surface mesh, as points of the layers, and `part`
/// the name of the part a patch lies on.
fn layer_defects(
    defects: &LayerDefects,
    points: &[[f64; 3]],
    turned: Vec<[f64; 3]>,
    ridge_points: &[Vec<u32>],
    part: &dyn Fn(usize) -> Option<String>,
) -> Vec<Item> {
    let at = |v: u32| points[v as usize];
    let item = |text: String, places: Vec<[f64; 3]>| Item {
        text,
        places,
        seen: Seen::Layers,
    };
    let first = |places: &[[f64; 3]]| match places.first() {
        Some(&p) => format!(" (first at {})", position(p)),
        None => String::new(),
    };
    let mut items = Vec::new();
    for (patch, why) in &defects.refused {
        let mut names = PatchNames::new(part);
        items.push(item(
            format!(
                "{} cannot have layers: {why}.",
                capitalized(&names.name(*patch as usize))
            ),
            Vec::new(),
        ));
    }
    // Layers that differ and would run into each other, ridge by ridge.
    let layers = |s: &penguinmesh_core::surface::LayerSetting| {
        format!(
            "first height {}, growth ratio {}, {}",
            crate::words::number(s.first_height),
            crate::words::number(s.growth),
            count(s.layers as usize, "layer")
        )
    };
    for meet in &defects.differing {
        let mut names = PatchNames::new(part);
        let [p, q] = meet.patches;
        let places = ridge_points
            .get(meet.ridge)
            .map(|line| line.iter().map(|&v| at(v)).collect())
            .unwrap_or_default();
        items.push(item(
            format!(
                "{} ({}) and {} ({}) meet at {} with other layers, which would run into each \
                 other there. Layers that meet at a ridge that does not fold outwards must be \
                 the same.",
                capitalized(&names.name(p as usize)),
                layers(&meet.settings[0]),
                names.name(q as usize),
                layers(&meet.settings[1]),
                meet.ridge_name()
            ),
            places,
        ));
    }
    // The bands that are missing, by the patch whose layers need them and
    // what they must be.
    let mut groups: Vec<(u32, String, Vec<&penguinmesh_core::volume::MissingBand>)> = Vec::new();
    for band in &defects.missing_bands {
        let setting = format!(
            "first height {}, growth ratio {}, {} or more",
            crate::words::number(band.setting.first_height),
            crate::words::number(band.setting.growth),
            count(band.setting.layers as usize, "layer")
        );
        match groups
            .iter_mut()
            .find(|(patch, what, _)| *patch == band.for_patch && *what == setting)
        {
            Some((_, _, bands)) => bands.push(band),
            None => groups.push((band.for_patch, setting, vec![band])),
        }
    }
    for (patch, setting, bands) in groups {
        let mut names = PatchNames::new(part);
        let needs = capitalized(&names.name(patch as usize));
        let along: Vec<String> = bands
            .iter()
            .map(|band| {
                format!(
                    "{} along {}",
                    names.name(band.patch as usize),
                    band.ridge_name()
                )
            })
            .collect();
        let mut text = format!(
            "{needs} needs layers on the surface of the {} across its ridges ({setting}): {}.",
            noun(bands.len(), "patch"),
            along.join(", ")
        );
        let other: Vec<String> = bands
            .iter()
            .filter(|band| band.why != "it has none")
            .map(|band| {
                format!(
                    "{} along {}: {}.",
                    capitalized(&names.name(band.patch as usize)),
                    band.ridge_name(),
                    band.why
                )
            })
            .collect();
        if other.is_empty() {
            text.push_str(if bands.len() == 1 {
                " It has none."
            } else {
                " They have none."
            });
        } else {
            text.push(' ');
            text.push_str(&other.join(" "));
        }
        let places = bands
            .iter()
            .filter_map(|band| ridge_points.get(band.ridge))
            .flatten()
            .map(|&v| at(v))
            .collect();
        items.push(item(text, places));
    }
    for fan in &defects.no_fans {
        let places = ridge_points
            .get(fan.ridge)
            .map(|line| line.iter().map(|&v| at(v)).collect())
            .unwrap_or_default();
        items.push(item(
            format!(
                "Ridge {} cannot have its fan: {}.",
                fan.ridge_name(),
                fan.why
            ),
            places,
        ));
    }
    if !defects.no_curve.is_empty() {
        let places: Vec<[f64; 3]> = defects.no_curve.iter().map(|&v| at(v)).collect();
        items.push(item(
            format!(
                "{} no growth curve: no direction is seen from all the faces around {}, or \
                 the patches around {} decide differently{}.",
                count_has(defects.no_curve.len(), "point"),
                noun(defects.no_curve.len(), "it"),
                noun(defects.no_curve.len(), "it"),
                first(&places)
            ),
            places,
        ));
    }
    if !defects.turned.is_empty() {
        // The places are of both kinds, as the cells are numbered.
        let (in_fans, over_faces) = (defects.turned_in_fans.len(), defects.turned_over_faces());
        let fans = "the layers turn along the ridge by more than a part of the fan is wide \
                    there: give the fan fewer parts";
        let faces = format!(
            "the curves the layers grow along cross or twist there. The layers are too thick \
             for the shape there or for the edges of the surface, or a ridge beside that \
             folds outwards has no fan; {THINNER}, or set a fan at the ridge"
        );
        let why = match (over_faces, in_fans) {
            (_, 0) => faces,
            (0, _) => format!("all in fans; {fans}"),
            _ => format!("{in_fans} of them in fans, where {fans}. Over the faces, {faces}"),
        };
        items.push(item(
            format!(
                "{} turned inside out{}: {why}.",
                count_is(defects.turned.len(), "cell"),
                first(&turned)
            ),
            turned,
        ));
    }
    if !defects.open_sides.is_empty() {
        let places: Vec<[f64; 3]> = (defects.open_sides.iter().take(MOST_PLACES))
            .map(|side| side_middle(side, &at))
            .collect();
        items.push(item(
            format!(
                "{} of the layers {} open: neither shared by another cell nor on the \
                 surface{}.",
                count(defects.open_sides.len(), "side"),
                noun(defects.open_sides.len(), "is"),
                first(&places)
            ),
            places,
        ));
    }
    if !defects.cuts.is_empty() {
        let places: Vec<[f64; 3]> = (defects.cuts.iter().take(MOST_PLACES))
            .map(|pair| side_middle(&pair[0], &at))
            .collect();
        items.push(item(
            format!(
                "The layers cut each other or the surface: {} of faces pass through each \
                 other{}. There is no room for layers this thick there: {THINNER}.",
                count(defects.cuts.len(), "pair"),
                first(&places)
            ),
            places,
        ));
    }
    if let Some(why) = &defects.not_closed {
        items.push(item(
            format!("The outer faces of the layers do not close the rest of the region: {why}."),
            Vec::new(),
        ));
    }
    items
}

/// "1 point has", "3 points have".
fn count_has(n: usize, singular: &str) -> String {
    format!("{} {}", count(n, singular), noun(n, "has"))
}

/// "1 cell is", "3 cells are".
fn count_is(n: usize, singular: &str) -> String {
    format!("{} {}", count(n, singular), noun(n, "is"))
}

/// The middle of a face or a cell, given by its corners.
fn side_middle(corners: &[u32], at: &dyn Fn(u32) -> [f64; 3]) -> [f64; 3] {
    let sum = corners.iter().fold([0.0; 3], |sum, &v| {
        let p = at(v);
        [sum[0] + p[0], sum[1] + p[1], sum[2] + p[2]]
    });
    sum.map(|x| x / corners.len().max(1) as f64)
}

/// The required properties of a surface mesh that do not hold, named as
/// the Result names them, with where they do not hold, where that is
/// known.
fn surface_failures(check: &SurfaceCheck) -> Vec<Item> {
    let item = |text: &str, places: &[[f64; 3]]| Item {
        text: text.to_string(),
        places: places.to_vec(),
        seen: Seen::SurfaceMesh,
    };
    let places = &check.places;
    let mut out = Vec::new();
    if !check.ridge_points_kept {
        out.push(item(
            "ridges kept: not every grid point of the ridges is kept",
            &[],
        ));
    }
    if !check.manifold {
        out.push(item("manifold: an edge has more than two faces", &[]));
    }
    if !check.oriented {
        out.push(item(
            "oriented: neighboring faces disagree in orientation",
            &[],
        ));
    }
    if check.self_intersections > 0 {
        out.push(item(
            &format!(
                "self-intersections: {} cut each other",
                count(check.self_intersections, "pair") + " of faces"
            ),
            &places.self_intersections,
        ));
    }
    if check.folds > 0 {
        out.push(item(
            &format!("folds: folded back at {}", count(check.folds, "edge")),
            &places.folds,
        ));
    }
    if let Some(q) = check.quads.as_ref().filter(|q| q.not_convex > 0) {
        out.push(item(
            &format!(
                "quadrilaterals convex: {} not",
                count_is(q.not_convex, "quadrilateral")
            ),
            &places.not_convex,
        ));
    }
    if let Some(layers) = &check.layers {
        if layers.not_convex > 0 {
            out.push(item(
                &format!(
                    "layers convex: {} of the layers not",
                    count_is(layers.not_convex, "quadrilateral")
                ),
                &places.not_convex,
            ));
        }
        if layers.max_step > 1 {
            out.push(item(
                &format!(
                    "rows differ by 1 layer at most: neighboring rows differ by {}",
                    layers.max_step
                ),
                &[],
            ));
        }
    }
    out
}

/// The required properties of a volume mesh that do not hold, named as
/// the Result names them, with where, where that is known.
fn volume_failures(check: &VolumeCheck) -> Vec<Item> {
    let item = |text: String, places: &[[f64; 3]]| Item {
        text,
        places: places.to_vec(),
        seen: Seen::VolumeMesh,
    };
    let mut out = Vec::new();
    let mut counted = |name: &str, n: usize, places: &[[f64; 3]]| {
        if n > 0 {
            out.push(item(format!("{name}: {n}"), places));
        }
    };
    counted("lost triangles", check.surface_triangles_missing, &[]);
    counted("inverted", check.inverted, &check.places.inverted);
    counted("open faces", check.open_faces, &[]);
    counted(
        "region not filled",
        usize::from(!check.fills_the_region()),
        &[],
    );
    if let Some(pyramids) = &check.pyramids {
        counted("quadrilaterals lost", pyramids.quads_without, &[]);
        counted("sides lost", pyramids.sides_missing, &[]);
        counted("pyramids inverted", pyramids.inverted, &[]);
    }
    if let Some(layers) = &check.layers {
        counted("layers inverted", layers.inverted, &[]);
        let name = if layers.prisms + layers.hexahedra > 0 {
            "layer faces wrong"
        } else {
            "cube faces wrong"
        };
        counted(name, layers.faces_wrong, &[]);
    }
    if let Some(cubes) = &check.cubes {
        counted("cubes inverted", cubes.inverted, &[]);
        counted("cubes off the lattice", cubes.not_on_lattice, &[]);
        counted("joining angles out", cubes.angles_outside, &[]);
    }
    if out.is_empty() {
        // What is left are the volume and the regions filled, which the
        // check decides; they are not decided again here.
        out.push(item("the volume or the regions filled".into(), &[]));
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

/// The section, at most `most` high; more scrolls. Returns what a button
/// of a message asked for: to select the patch it is about, to put right
/// what it tells of, or to show where. `fewer_shown`: whether the places
/// with fewer layers than set are marked in the view now; `marked`, the
/// places a Show marks now.
pub fn section(
    ui: &mut egui::Ui,
    messages: &mut Messages,
    warnings: &[Entry],
    most: f32,
    fewer_shown: bool,
    marked: Option<&Vec<[f64; 3]>>,
) -> Option<Asked> {
    let mut select = None;
    let mut clear = false;
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.weak("MESSAGES");
        if !messages.kept.is_empty() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                clear = ui
                    .small_button("Clear messages")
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
                    if let Some(asked) = entry_ui(ui, &kept.entry, kept.error, fewer_shown, marked)
                    {
                        select = Some(asked);
                    }
                }
                for entry in warnings {
                    if let Some(asked) = entry_ui(ui, entry, false, fewer_shown, marked) {
                        select = Some(asked);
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

/// One message: its mark and title, with Copy (and Select for a patch);
/// under it the buttons that put right what it tells of; then the text,
/// wrapped, and its lines, each with Show where it is known where.
fn entry_ui(
    ui: &mut egui::Ui,
    entry: &Entry,
    error: bool,
    fewer_shown: bool,
    marked: Option<&Vec<[f64; 3]>>,
) -> Option<Asked> {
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
        let title = egui::RichText::new(&entry.title).strong().color(color);
        // The buttons at the right end; the title takes the room that is
        // left, and is cut short where it does not fit.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button("Copy")
                .on_hover_text("Copy the message as text.")
                .clicked()
            {
                ui.ctx().copy_text(entry.text());
            }
            if let Some(patch) = entry.patch
                && ui
                    .small_button("Select")
                    .on_hover_text(format!(
                        "Select patch {patch}, to see it in the view and to change it in the \
                         Surface step."
                    ))
                    .clicked()
            {
                select = Some(Asked::Select(patch));
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(title).wrap());
            });
        });
    });
    // What can be done about it comes first, where it is seen at once.
    for &fix in &entry.fixes {
        let (label, hint) = fix.button(fewer_shown);
        if ui
            .add(egui::Button::new(label).wrap())
            .on_hover_text(hint)
            .clicked()
        {
            select = Some(Asked::Fix(fix));
        }
    }
    // Messages from the library start in lower case, to be read after
    // other words; here each stands alone.
    ui.add(egui::Label::new(capitalized(&entry.text)).wrap());
    for item in &entry.items {
        ui.horizontal_top(|ui| {
            if item.places.is_empty() {
                ui.label("•");
            } else {
                let shown = marked == Some(&item.places);
                if ui
                    .small_button(if shown { "Hide" } else { "Show" })
                    .on_hover_text(
                        "Mark the places in the view, and turn the view to them; Hide takes \
                         the marks away.",
                    )
                    .clicked()
                {
                    select = Some(Asked::Show(item.places.clone(), item.seen));
                }
            }
            ui.add(egui::Label::new(capitalized(&item.text)).wrap());
        });
    }
    ui.add_space(6.0);
    select
}

#[cfg(test)]
mod tests {
    use super::*;
    use penguinmesh_core::link::LinkSame;
    use std::path::Path;

    fn sample() -> Document {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        );
        Document::open_detected(Path::new(path))
    }

    // A patch set to a quad grid that cannot be one any more is warned of
    // by its number, with buttons that put it right, until it is put
    // right.
    #[test]
    fn a_patch_that_cannot_be_a_grid_any_more_is_warned_of_with_fixes() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        assert!(warnings(&doc, true).is_empty());
        doc.set_patch_method(0, PatchMethod::StructuredQuads)
            .unwrap();
        let ridge = doc.graph.patches[0].ridges[0] as usize;
        let before = doc.grid_info.ridges[ridge].segments as u32;
        doc.set_ridge_segments(&[ridge], 7);
        doc.end_drag();
        let now = warnings(&doc, true);
        assert_eq!(now.len(), 1);
        assert_eq!(now[0].patch, Some(0));
        let start = "Patch 0 of part 'box_cylinder' is set to a quad grid and cannot be one: ";
        assert!(now[0].text.starts_with(start), "{}", now[0].text);
        // The part is named once.
        assert_eq!(now[0].text.matches("of part").count(), 1, "{}", now[0].text);
        // The two ridges can be linked, either can be given the number of
        // the other, or the patch made of triangles.
        let id = doc.graph.ridges[ridge].id;
        assert!(
            now[0].fixes.contains(&Fix::RidgeSegments {
                ridge: id,
                segments: before
            }),
            "{:?}",
            now[0].fixes
        );
        assert!(
            matches!(now[0].fixes[0], Fix::LinkRidges(pair) if pair.contains(&id)),
            "{:?}",
            now[0].fixes
        );
        assert_eq!(now[0].fixes.len(), 4, "{:?}", now[0].fixes);
        assert_eq!(now[0].fixes.last(), Some(&Fix::PatchTriangles(0)));
        // Linked, the two have the same number, and the warning goes.
        let Fix::LinkRidges(pair) = now[0].fixes[0] else {
            unreachable!()
        };
        let at = |id: u32| doc.graph.ridges.iter().position(|r| r.id == id).unwrap();
        let pair = pair.map(at);
        doc.link_ridges(&pair, LinkSame::Segments).unwrap();
        assert_eq!(
            doc.grid_info.ridges[pair[0]].segments,
            doc.grid_info.ridges[pair[1]].segments
        );
        assert!(warnings(&doc, true).is_empty());
        doc.undo();
        assert_eq!(warnings(&doc, true).len(), 1);
        // Put right, the warning goes.
        doc.undo();
        assert!(warnings(&doc, true).is_empty());
    }

    // A line names the part of the patches it lists once, and again only
    // where a patch lies on another part.
    #[test]
    fn a_line_names_the_part_of_its_patches_once() {
        let part = |patch: usize| match patch {
            0..=4 => Some("body".to_string()),
            5 => Some("wing".to_string()),
            _ => None,
        };
        let mut names = PatchNames::new(&part);
        let line: Vec<String> = [1, 2, 5, 3, 9].map(|p| names.name(p)).into();
        assert_eq!(
            line,
            [
                "patch 1 of part 'body'",
                "patch 2",
                "patch 5 of part 'wing'",
                "patch 3 of part 'body'",
                "patch 9"
            ]
        );
    }

    // Layers that differ where they meet are told with the layers of both
    // patches, and the place to show is the ridge; a patch that cannot
    // have layers is told why.
    #[test]
    fn layers_that_differ_and_patches_without_a_side_are_told() {
        use penguinmesh_core::surface::LayerSetting;
        use penguinmesh_core::volume::{DifferingLayers, LayerDefects};
        let thin = LayerSetting {
            first_height: 0.002,
            growth: 1.2,
            layers: 10,
        };
        let thick = LayerSetting {
            first_height: 0.0045,
            growth: 1.2,
            layers: 5,
        };
        let defects = LayerDefects {
            refused: vec![(3, "no region beside it is filled".into())],
            differing: vec![DifferingLayers {
                ridge: 0,
                ridge_id: Some(24),
                patches: [5, 9],
                settings: [thick, thin],
            }],
            ..LayerDefects::default()
        };
        let points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let part = |_: usize| Some("box".to_string());
        let items = layer_defects(&defects, &points, Vec::new(), &[vec![0, 1]], &part);
        assert_eq!(items.len(), 2);
        assert_eq!(
            items[0].text,
            "Patch 3 of part 'box' cannot have layers: no region beside it is filled."
        );
        assert!(items[1].text.starts_with(
            "Patch 5 of part 'box' (first height 0.0045, growth ratio 1.2, 5 layers) and \
             patch 9 (first height 0.002, growth ratio 1.2, 10 layers) meet at ridge 24"
        ));

        // Cells turned inside out in fans are told apart from those over
        // faces: what helps is not the same.
        let told = |turned: Vec<u32>, turned_in_fans: Vec<u32>| {
            let defects = LayerDefects {
                turned,
                turned_in_fans,
                ..LayerDefects::default()
            };
            layer_defects(&defects, &points, Vec::new(), &[], &part)[0]
                .text
                .clone()
        };
        let over_faces = told(vec![3, 4], Vec::new());
        assert!(over_faces.starts_with("2 cells are turned inside out: the curves"));
        assert!(over_faces.contains("has no fan") && !over_faces.contains("fewer parts"));
        let in_fans = told(vec![3, 4], vec![3, 4]);
        assert!(in_fans.starts_with("2 cells are turned inside out: all in fans; "));
        assert!(in_fans.contains("fewer parts") && !in_fans.contains("too thick"));
        let both = told(vec![3, 4, 9], vec![9]);
        assert!(both.starts_with("3 cells are turned inside out: 1 of them in fans, where "));
        assert!(both.contains("fewer parts") && both.contains("too thick"));
        assert_eq!(items[1].places, points);
    }

    // The ridges and their segments are read from the reason, whether a
    // ridge has one segment or more.
    #[test]
    fn the_segments_of_opposite_ridges_are_read_from_the_reason() {
        assert_eq!(
            segment_pair("ridge 3 has 10 segments and the opposite ridge 5 has 11; give"),
            Some([3, 10, 5, 11])
        );
        assert_eq!(
            segment_pair("ridge 3 has 1 segment and the opposite ridge 5 has 2"),
            Some([3, 1, 5, 2])
        );
        assert_eq!(segment_pair("ridge 3 has no grid"), None);
    }

    // A locked ridge is not offered to be changed.
    #[test]
    fn a_locked_ridge_is_not_offered_other_segments() {
        let mut doc = sample();
        doc.set_segment_size(0.2);
        doc.set_patch_method(0, PatchMethod::StructuredQuads)
            .unwrap();
        let ridge = doc.graph.patches[0].ridges[0] as usize;
        doc.set_ridge_segments(&[ridge], 7);
        doc.set_ridges_locked(&[ridge], true);
        doc.end_drag();
        let now = warnings(&doc, true);
        let id = doc.graph.ridges[ridge].id;
        assert!(now[0].fixes.iter().all(|fix| !matches!(
            fix,
            Fix::RidgeSegments { ridge, .. } if *ridge == id
        )));
        // It can be linked, as the first: the other takes its number.
        assert!(
            matches!(now[0].fixes[0], Fix::LinkRidges([first, _]) if first == id),
            "{:?}",
            now[0].fixes
        );
        assert_eq!(now[0].fixes.len(), 3, "{:?}", now[0].fixes);
    }

    // A part without ridges is warned of where the meshes are made: its
    // sharp edges are lost.
    #[test]
    fn a_part_without_ridges_is_warned_of_where_meshes_are_made() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        );
        let mut doc = Document::open(Path::new(path)).unwrap();
        assert!(warnings(&doc, false).is_empty());
        let now = warnings(&doc, true);
        assert_eq!(now.len(), 1);
        assert_eq!(now[0].title, "No ridges");
        assert!(now[0].text.contains("sharp edges"), "{}", now[0].text);
        doc.detect();
        assert!(warnings(&doc, true).is_empty());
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
