//! Project: the saved state of work, as a text file (ADR 0006).
//!
//! A project is a list of parts. A part is a surface with a name, taken
//! from a file or made from a basic shape, together with its ridges. The
//! project stores where each part comes from, not its triangles, so the
//! file stays small and readable; the triangles are made again when the
//! project is opened.
//!
//! Meshing works on all parts at once: [`Project::assemble`] puts their
//! surfaces side by side into one surface, and [`Project::take_ridges`]
//! hands ridges edited on that surface back to the parts. Ridge numbers
//! are unique in the whole project, so they mean the same in both.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::cap::{Border, Filled, fill};
use crate::knife::{Beside, Cut, cut};
use crate::link::RidgeLink;
use crate::math::Vec3;
use crate::primitive::{SPHERE_SUBDIVISIONS, box_surface, sphere_surface, uv_sphere_surface};
use crate::recipe::{GeometrySize, lists_on_one_line};
use crate::region::SizeRegion;
use crate::ridge::{Edge, RidgeGraph, RidgeLine, RidgeOptions, RidgeReport, RidgeSet};
use crate::score::Scored;
use crate::surface::{LayerSetting, PatchMethod, Quads, kept_ridges};
use crate::topology::{connected_faces, sorted_sides};
use crate::transform::Transform;
use crate::volume::{Joining, OuterBox};
use crate::{Error, TriMesh};

/// Version of the project file format written by this build. Versions 1
/// and 2 were recipes of a single surface (see [`crate::recipe`]).
pub const PROJECT_VERSION: u32 = 3;

/// The end of the name of a project file.
pub const PROJECT_EXTENSION: &str = ".pmesh.json";

/// Whether a path names a project file rather than a surface file.
pub fn is_project_path(path: &Path) -> bool {
    path.to_string_lossy()
        .to_ascii_lowercase()
        .ends_with(PROJECT_EXTENSION)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub version: u32,
    /// Target length of a grid segment on ridges without a rule of their
    /// own, once it has been set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment_size: Option<f64>,
    /// Largest edge length in the patches of parts without a mesh size of
    /// their own, once it has been set. Without it, the segment size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_max_size: Option<f64>,
    /// How fast the edge length may grow away from the ridges, once it has
    /// been set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_growth: Option<f64>,
    /// The least angle quality of a quadrilateral in quad-dominant patches
    /// (quad-surface-meshing 7.3, `η_d`), once it has been set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quad_threshold: Option<f64>,
    /// Largest edge length inside the volume mesh, once it has been set.
    /// Without it, the largest spacing of the surface mesh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_max_size: Option<f64>,
    /// How fast the edge length of the volume mesh may grow away from the
    /// surface, once it has been set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_growth: Option<f64>,
    /// Whether the inside of the volume mesh is made of cubes of several
    /// sizes, with tetrahedra between them and the surface.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub volume_cubes: bool,
    /// How the leaves between cubes of two sizes are divided.
    #[serde(default, skip_serializing_if = "is_default_joining")]
    pub volume_joining: Joining,
    /// Places where the volume mesh is to be finer.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub size_regions: Vec<SizeRegion>,
    /// With cubes inside, the outer boundary of the volume mesh as a box
    /// that the cubes fill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_outer_box: Option<OuterBox>,
    /// The quality improvement of the volume mesh treats the tetrahedra
    /// with a dihedral angle below this many degrees, or above 180 less it
    /// (volume meshing 6.2 step 6, `θ_v`), once it has been set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_improve_angle: Option<f64>,
    /// The most rounds of the quality improvement (`N_q`), once set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_improve_rounds: Option<usize>,
    /// From where the parts were last looked at in the window, so that the
    /// work goes on with the same view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<SavedView>,
    #[serde(default)]
    pub parts: Vec<Part>,
}

/// A view of the parts: the point looked at, and from where.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SavedView {
    /// The point in the middle of the view, in the coordinates of the parts.
    pub target: [f64; 3],
    /// How far the eye is from that point.
    pub distance: f64,
    /// The direction from the point to the eye: the angle around the z
    /// axis, from the x axis, and the angle above the xy plane, in degrees.
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    /// How far the picture is turned about the direction of view, in
    /// degrees: at 0 the z axis is up.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub roll_deg: f64,
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Part {
    /// Unique in the project.
    pub name: String,
    pub source: Source,
    /// Whether the part is drawn. Hidden parts are meshed all the same.
    #[serde(default = "shown", skip_serializing_if = "is_shown")]
    pub visible: bool,
    /// How much the part hides what lies behind it when drawn: 1 hides
    /// everything, smaller values let the parts behind show through.
    #[serde(default = "opaque", skip_serializing_if = "is_opaque")]
    pub opacity: f64,
    /// Target edge length on this part: the segment length of its ridges
    /// that have no division of their own, and the largest edge length in
    /// its patches. Without it, the part follows the sizes of the project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh_size: Option<f64>,
    /// How the surface is moved, turned, scaled or mirrored from where its
    /// source puts it (ADR 0012).
    #[serde(default, skip_serializing_if = "Transform::is_identity")]
    pub transform: Transform,
    /// Whether the points of the surface mesh go onto the curved surface
    /// made from the part's triangles, rather than onto its flat triangles
    /// (guide 6.4), on the patches that do not say themselves (see
    /// `patch_curved`). A new part starts without; a file that does not
    /// say is of the time when parts started with it.
    #[serde(default = "shown", skip_serializing_if = "is_shown")]
    pub curved: bool,
    /// Size of the surface when the part was made: ridges refer to its
    /// points by number, so a file that changed since is detected.
    pub geometry: GeometrySize,
    /// Ridges, as points of this part's surface.
    #[serde(default, skip_serializing_if = "RidgeSet::is_empty")]
    pub ridges: RidgeSet,
    /// How the faces of patches are made, where it is not with triangles
    /// (ADR 0011). Sorted by triangle.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patch_methods: Vec<PatchSetting>,
    /// The layers of the volume mesh on patches (theory: layers 7.1),
    /// kept as the ways of meshing are. Sorted by triangle.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patch_layers: Vec<PatchLayers>,
    /// The names of the boundary on patches, where it is not named by
    /// the part, kept as the ways of meshing are. Sorted by triangle.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patch_boundaries: Vec<PatchBoundary>,
    /// The patches whose points go onto the curved surface, or not, other
    /// than `curved` says for the part. Sorted by triangle.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub patch_curved: Vec<PatchCurved>,
    /// How the layers along ridges end at corners of patches, where it is
    /// set. Sorted by corner and triangle.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub corner_ends: Vec<CornerEnd>,
}

/// Whether the points of the surface mesh go onto the curved surface on a
/// patch (guide 6.4). Kept by a triangle of the part's own surface, as
/// [`PatchSetting`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchCurved {
    /// A triangle of the part's surface, numbered as in its file.
    pub triangle: u32,
    pub curved: bool,
}

/// How the layers along ridges end at a corner of a patch, where it is
/// set rather than decided by the angle of the patch there (theory: layers
/// 5.1, input 7; 6.2). Kept by the corner, a point of the part's own
/// surface, and a triangle of the patch, as [`PatchSetting`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CornerEnd {
    /// The corner, a point of the part's surface, numbered as in its file.
    pub corner: u32,
    /// A triangle of the patch, numbered as in the file.
    pub triangle: u32,
    /// Whether the layers end along the ridge beside them there, or not.
    pub along: bool,
}

/// The layers of the volume mesh on a patch: prisms and hexahedra that
/// grow from its faces into the region (theory: layers 7.1). Kept by a
/// triangle of the part's own surface, as [`PatchSetting`] is.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PatchLayers {
    /// A triangle of the part's surface, numbered as in its file.
    pub triangle: u32,
    #[serde(flatten)]
    pub layers: LayerSetting,
}

/// The name of the boundary on a patch: the faces of the boundary of a
/// volume mesh on the patch are written in a group of this name, rather
/// than in that of the part (see [`crate::io::boundary`]). Patches of the
/// same name are one group. Kept by a triangle of the part's own surface,
/// as [`PatchSetting`] is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchBoundary {
    /// A triangle of the part's surface, numbered as in its file.
    pub triangle: u32,
    pub name: String,
}

/// Give the pieces of split patches the settings of the patches they
/// were. `before` and `after` have the patch of every triangle of a part
/// with its old and its new ridges; `settings` are kept by triangles of
/// the part, sorted by triangle, the first in a patch being the one that
/// counts. A patch of `after` with no setting in it gets that of the
/// patch of `before` its first triangle lay in, by that triangle.
fn keep_in_pieces<T: Clone>(
    settings: &mut Vec<T>,
    before: &[u32],
    after: &[u32],
    triangle: impl Fn(&mut T) -> &mut u32,
) {
    if settings.is_empty() || before.len() != after.len() {
        return;
    }
    let patches = |of: &[u32]| of.iter().max().map_or(0, |&most| most as usize + 1);
    // For every old patch, the setting that counts; whether a new patch
    // has a setting in it.
    let mut was: Vec<Option<usize>> = vec![None; patches(before)];
    let mut has = vec![false; patches(after)];
    for (at, setting) in settings.iter_mut().enumerate() {
        let t = *triangle(setting) as usize;
        if t < before.len() {
            was[before[t] as usize].get_or_insert(at);
            has[after[t] as usize] = true;
        }
    }
    let mut added = Vec::new();
    for (t, &patch) in after.iter().enumerate() {
        // The first triangle of a patch without a setting.
        if !std::mem::replace(&mut has[patch as usize], true)
            && let Some(at) = was[before[t] as usize]
        {
            let mut setting = settings[at].clone();
            *triangle(&mut setting) = t as u32;
            added.push(setting);
        }
    }
    settings.extend(added);
    settings.sort_by_key(|setting| {
        let mut setting = setting.clone();
        *triangle(&mut setting)
    });
}

/// What the boundary is named on a surface that has no parts.
pub const SURFACE_NAME: &str = "surface";

/// Whether a boundary can have this name: letters, digits, `_`, `-` and
/// `.` only, and at least one, so that the formats take it as it is.
pub fn check_boundary_name(name: &str) -> Result<(), Error> {
    if !name.is_empty() && crate::io::boundary::group_name(name) == name {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "'{name}' cannot name a boundary: a name is of letters, digits, '_', '-' and '.'"
        )))
    }
}

/// How the faces of a patch are made. Patches are found anew from the
/// ridges whenever they change, so the setting is kept by a triangle of
/// the part's own surface, which does not change: it belongs to the patch
/// that holds the triangle (ADR 0011).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchSetting {
    /// A triangle of the part's surface, numbered as in its file.
    pub triangle: u32,
    pub method: PatchMethod,
}

fn shown() -> bool {
    true
}
fn is_shown(visible: &bool) -> bool {
    *visible
}

fn opaque() -> f64 {
    1.0
}
fn is_opaque(opacity: &f64) -> bool {
    *opacity == 1.0
}

/// Where the surface of a part comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// A surface file read once, when it was imported: the surface is kept
    /// in the geometry file of the project (see [`crate::geom`]) by its
    /// number `id`, which parts may share. `from` only tells where it came
    /// from; the file is not read again.
    Imported { id: u32, from: PathBuf },
    /// A box between two opposite corners.
    Box { min: Vec3, max: Vec3 },
    /// A sphere, made of 20 * 4^subdivisions triangles (see
    /// [`sphere_surface`]).
    Sphere {
        center: Vec3,
        radius: f64,
        #[serde(
            default = "sphere_subdivisions",
            skip_serializing_if = "is_sphere_subdivisions"
        )]
        subdivisions: u32,
    },
    /// A UV sphere: `segments` meridians around the z axis and `rings`
    /// bands from pole to pole (see [`uv_sphere_surface`]).
    UvSphere {
        center: Vec3,
        radius: f64,
        segments: u32,
        rings: u32,
    },
}

fn sphere_subdivisions() -> u32 {
    SPHERE_SUBDIVISIONS
}

fn is_sphere_subdivisions(n: &u32) -> bool {
    *n == SPHERE_SUBDIVISIONS
}

/// The surface of a part: its triangles, some of which may pair up into
/// the quadrilaterals of the file (each as two of the triangles, as a
/// surface mesh has them, ADR 0011).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PartSurface {
    pub mesh: TriMesh,
    pub quads: Quads,
}

impl From<TriMesh> for PartSurface {
    fn from(mesh: TriMesh) -> Self {
        PartSurface {
            mesh,
            quads: Quads::default(),
        }
    }
}

impl PartSurface {
    /// Read the surface of a file to be imported (see
    /// [`crate::io::SURFACE_EXTENSIONS`] and
    /// [`crate::io::VOLUME_EXTENSIONS`]).
    pub fn read(path: &Path) -> Result<Self, Error> {
        let (mesh, quads) = crate::io::read_surface_with_quads(path)
            .map_err(|e| Error::InvalidInput(format!("{}: {e}", path.display())))?;
        Ok(PartSurface { mesh, quads })
    }
}

impl Source {
    /// The surface of a box or a sphere. That of an imported part is in the
    /// geometry file of its project (see [`Project::surfaces`]).
    pub fn surface(&self) -> Result<PartSurface, Error> {
        match self {
            Source::Box { min, max } => Ok(box_surface(*min, *max)?.into()),
            Source::Sphere {
                center,
                radius,
                subdivisions,
            } => Ok(sphere_surface(*center, *radius, *subdivisions)?.into()),
            Source::UvSphere {
                center,
                radius,
                segments,
                rings,
            } => Ok(uv_sphere_surface(*center, *radius, *segments, *rings)?.into()),
            Source::Imported { .. } => Err(Error::InvalidInput(
                "the surface of an imported part is in the geometry file of its project".into(),
            )),
        }
    }

    /// A mesh size for a new box or sphere: a fifteenth of its largest
    /// extent, rounded to two digits. An imported surface gets none and
    /// follows the sizes of the project.
    pub fn suggested_mesh_size(&self) -> Option<f64> {
        let extent = match self {
            Source::Imported { .. } => return None,
            Source::Box { min, max } => (0..3).map(|k| max[k] - min[k]).fold(0.0, f64::max),
            Source::Sphere { radius, .. } | Source::UvSphere { radius, .. } => 2.0 * radius,
        };
        (extent > 0.0 && extent.is_finite()).then(|| round_to_two_digits(extent / 15.0))
    }

    /// The name a new part gets from it unless one is given.
    fn default_name(&self) -> String {
        match self {
            Source::Imported { from: path, .. } => path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "part".into()),
            Source::Box { .. } => "box".into(),
            Source::Sphere { .. } => "sphere".into(),
            Source::UvSphere { .. } => "uv_sphere".into(),
        }
    }
}

/// What a cut leaves of a part (see [`Project::cut_part`]).
#[derive(Debug, Clone, PartialEq)]
pub enum CutPart {
    /// All of the part lies on the side that stays: nothing is changed.
    Untouched,
    /// The surface that is left of it, and what the cut found and did
    /// beside the plane.
    Cut(PartSurface, Beside),
    /// Nothing is left of it: it is to be removed.
    Gone,
}

/// What closing borders did (see [`Project::close_borders`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Closed {
    /// The position of the part that closes the borders, and its surface.
    pub cap: usize,
    pub surface: PartSurface,
    /// The parts of which faces were turned over, each with its surface
    /// as it is now.
    pub turned: Vec<(usize, PartSurface)>,
}

/// The surfaces of all parts side by side in one surface, joined where
/// the borders of different parts lie on each other (ADR 0018).
#[derive(Debug, Clone, PartialEq)]
pub struct Assembly {
    pub mesh: TriMesh,
    /// Ridges of all parts, as points of `mesh`.
    pub ridges: RidgeSet,
    /// For every part, the point of `mesh` that every point of its own
    /// surface is. A point on a joined edge is a point of several parts.
    pub points: Vec<Vec<u32>>,
    /// For every part, its triangles in `mesh`.
    pub triangles: Vec<Range<usize>>,
    /// The edges of `mesh` along which parts were joined, sorted. Patches
    /// do not continue across them.
    pub seams: Vec<Edge>,
    /// The edges of `mesh` that always have a ridge (ADR 0019), sorted: the
    /// edges of a part with one triangle of it (its border, joined to
    /// another part or not) or with more than two, of the parts that have
    /// ridges at all.
    pub bounds: Vec<Edge>,
    /// For every point of `mesh`, the first part it is a point of, and
    /// which point of that part's own surface it is.
    origin: Vec<(u32, u32)>,
    /// For every point of `mesh` that parts were joined at, all the parts
    /// it is a point of, each with the point of its own surface.
    joined: BTreeMap<u32, Vec<(u32, u32)>>,
    /// The edges of `mesh` between two such points, each with every part
    /// that has it, sorted.
    between_joined: Vec<(Edge, u32)>,
    /// For every part, its name.
    pub names: Vec<String>,
    /// For every part, its own mesh size if it has one.
    pub mesh_sizes: Vec<Option<f64>>,
    /// For every part, whether its points go onto the curved surface.
    pub curved: Vec<bool>,
    /// For every part, the patches that say themselves whether theirs do.
    pub patch_curved_settings: Vec<Vec<PatchCurved>>,
    /// For every part, how the faces of its patches are made.
    pub patch_settings: Vec<Vec<PatchSetting>>,
    /// For every part, the layers of the volume mesh on its patches.
    pub patch_layer_settings: Vec<Vec<PatchLayers>>,
    /// For every part, the names of the boundary on its patches.
    pub patch_boundary_settings: Vec<Vec<PatchBoundary>>,
    /// For every part, how the layers end at corners of its patches,
    /// where it is set.
    pub corner_end_settings: Vec<Vec<CornerEnd>>,
    /// The quadrilaterals of the parts' files, as pairs of triangles of
    /// `mesh`.
    pub quads: Quads,
}

impl Assembly {
    /// The part a point of the assembled surface belongs to: the first, if
    /// parts were joined at the point.
    pub fn part_of_point(&self, point: u32) -> Option<usize> {
        self.origin
            .get(point as usize)
            .map(|&(part, _)| part as usize)
    }

    /// Which point of the own surface of `part` a point of the assembled
    /// surface is, if it is one.
    pub fn own_point(&self, part: usize, point: u32) -> Option<u32> {
        let &(first, own) = self.origin.get(point as usize)?;
        if first as usize == part {
            return Some(own);
        }
        self.joined
            .get(&point)?
            .iter()
            .find(|&&(other, _)| other as usize == part)
            .map(|&(_, own)| own)
    }

    /// The borders of the assembled surface in numbers, as `pmesh project
    /// borders --json` prints them: for each its number, how many edges
    /// it has, the plane across an axis it lies in, the box around it,
    /// and the names of the parts it runs along.
    pub fn borders_report(&self, project: &Project, borders: &[Border]) -> serde_json::Value {
        let list: Vec<_> = borders
            .iter()
            .enumerate()
            .map(|(number, border)| {
                let mut parts: Vec<usize> = border
                    .edges
                    .iter()
                    .flat_map(|&(a, b)| self.parts_of_edge(a, b))
                    .collect();
                parts.sort_unstable();
                parts.dedup();
                let names: Vec<&str> = parts
                    .iter()
                    .map(|&part| project.parts[part].name.as_str())
                    .collect();
                let (min, max) = border.bounds(&self.mesh);
                const AXES: [&str; 3] = ["x", "y", "z"];
                serde_json::json!({
                    "border": number,
                    "edges": border.edges.len(),
                    "plane": border.plane.map(|(axis, at)| serde_json::json!({
                        "axis": AXES[axis],
                        "at": at,
                    })),
                    "bounds": { "min": min, "max": max },
                    "parts": names,
                })
            })
            .collect();
        serde_json::Value::Array(list)
    }

    /// The parts that have the edge between two points of the assembled
    /// surface, in ascending order: more than one along a joined edge.
    pub fn parts_of_edge(&self, a: u32, b: u32) -> Vec<usize> {
        // An end at which no parts were joined tells the part.
        for (end, other) in [(a, b), (b, a)] {
            if !self.joined.contains_key(&end) {
                return self
                    .part_of_point(end)
                    .filter(|&part| self.own_point(part, other).is_some())
                    .into_iter()
                    .collect();
            }
        }
        let edge = (a.min(b), a.max(b));
        let start = self.between_joined.partition_point(|&(e, _)| e < edge);
        self.between_joined[start..]
            .iter()
            .take_while(|&&(e, _)| e == edge)
            .map(|&(_, part)| part as usize)
            .collect()
    }

    /// The part that a line along edges of the assembled surface lies on:
    /// the first part that has all its edges (ADR 0018, 3).
    pub fn part_of_line(&self, points: &[u32]) -> Option<usize> {
        if self.joined.is_empty() {
            return self.part_of_point(*points.first()?);
        }
        let mut parts: Option<Vec<usize>> = None;
        for w in points.windows(2) {
            let here = self.parts_of_edge(w[0], w[1]);
            parts = Some(match parts {
                Some(parts) => parts.into_iter().filter(|p| here.contains(p)).collect(),
                None => here,
            });
        }
        parts?.first().copied()
    }

    /// The ridge graph of `ridges`, ridges of the assembled surface: the
    /// edges along which parts were joined bound its patches too, so that
    /// every patch lies on one part.
    pub fn graph(&self, ridges: &RidgeSet) -> RidgeGraph {
        ridges.graph_bounded(&self.mesh, &self.seams)
    }

    /// The surface of one part as it is placed, with its own points.
    pub fn part_mesh(&self, part: usize) -> TriMesh {
        let mut own = vec![u32::MAX; self.mesh.points.len()];
        for (i, &point) in self.points[part].iter().enumerate() {
            own[point as usize] = i as u32;
        }
        TriMesh {
            points: self.points[part]
                .iter()
                .map(|&point| self.mesh.points[point as usize])
                .collect(),
            triangles: self.mesh.triangles[self.triangles[part].clone()]
                .iter()
                .map(|t| t.map(|v| own[v as usize]))
                .collect(),
        }
    }

    /// The target segment length of every one of `ridges`, ridges of the
    /// assembled surface: the mesh size of its part, or `size`.
    pub fn ridge_sizes(&self, ridges: &RidgeSet, size: f64) -> Vec<f64> {
        ridges
            .lines()
            .iter()
            .map(|line| {
                self.part_of_line(&line.points)
                    .and_then(|part| self.mesh_sizes[part])
                    .unwrap_or(size)
            })
            .collect()
    }

    /// The largest edge length in every patch of `graph`, a ridge graph of
    /// the assembled surface: the mesh size of its part, or `max_size`.
    pub fn patch_max_sizes(&self, graph: &RidgeGraph, max_size: f64) -> Vec<f64> {
        let mut sizes = vec![max_size; graph.patches.len()];
        for (range, size) in self.triangles.iter().zip(&self.mesh_sizes) {
            let Some(size) = *size else { continue };
            for t in range.clone() {
                if let Some(&patch) = graph.triangle_patch.get(t) {
                    sizes[patch as usize] = size;
                }
            }
        }
        sizes
    }

    /// For every patch of `graph`, the ridge graph of the assembled surface,
    /// whether its points go onto the curved surface (guide 6.4): as set
    /// for the patch, or else for its part. When the triangles of several
    /// settings fall in one patch, the setting of the first triangle
    /// counts.
    pub fn patch_curved(&self, graph: &RidgeGraph) -> Vec<bool> {
        let mut curved = vec![true; graph.patches.len()];
        for (range, _) in self
            .triangles
            .iter()
            .zip(&self.curved)
            .filter(|(_, c)| !**c)
        {
            for t in range.clone() {
                if let Some(&patch) = graph.triangle_patch.get(t) {
                    curved[patch as usize] = false;
                }
            }
        }
        let mut set: Vec<Option<bool>> = vec![None; graph.patches.len()];
        for (part, settings) in self.patch_curved_settings.iter().enumerate() {
            for setting in settings {
                let t = self.triangles[part].start + setting.triangle as usize;
                if let Some(&patch) = graph.triangle_patch.get(t)
                    && self.triangles[part].contains(&t)
                {
                    set[patch as usize].get_or_insert(setting.curved);
                }
            }
        }
        for (curved, set) in curved.iter_mut().zip(set) {
            *curved = set.unwrap_or(*curved);
        }
        curved
    }

    /// For every ridge of `graph`, a ridge graph of the assembled surface,
    /// whether it keeps its own points as grid points: whether a patch
    /// beside it is kept as it is.
    pub fn ridges_kept(&self, graph: &RidgeGraph) -> Vec<bool> {
        kept_ridges(graph, &self.patch_methods(graph))
    }

    /// How the faces of every patch of `graph`, a ridge graph of the
    /// assembled surface, are made. When the triangles of several settings
    /// fall in one patch, the setting of the first triangle counts.
    pub fn patch_methods(&self, graph: &RidgeGraph) -> Vec<PatchMethod> {
        let mut methods: Vec<Option<PatchMethod>> = vec![None; graph.patches.len()];
        for (part, settings) in self.patch_settings.iter().enumerate() {
            for setting in settings {
                let t = self.triangles[part].start + setting.triangle as usize;
                if let Some(&patch) = graph.triangle_patch.get(t)
                    && self.triangles[part].contains(&t)
                {
                    methods[patch as usize].get_or_insert(setting.method);
                }
            }
        }
        methods.into_iter().map(Option::unwrap_or_default).collect()
    }

    /// The layers of the volume mesh on every patch of `graph`, a ridge
    /// graph of the assembled surface (theory: layers 7.1). When the
    /// triangles of several settings fall in one patch, the setting of the
    /// first triangle counts.
    pub fn patch_layers(&self, graph: &RidgeGraph) -> Vec<Option<LayerSetting>> {
        let mut layers: Vec<Option<LayerSetting>> = vec![None; graph.patches.len()];
        for (part, settings) in self.patch_layer_settings.iter().enumerate() {
            for setting in settings {
                let t = self.triangles[part].start + setting.triangle as usize;
                if let Some(&patch) = graph.triangle_patch.get(t)
                    && self.triangles[part].contains(&t)
                {
                    layers[patch as usize].get_or_insert(setting.layers);
                }
            }
        }
        layers
    }

    /// The name of the boundary on every patch of `graph`, where one is
    /// set. When the triangles of several settings fall in one patch, the
    /// setting of the first triangle counts.
    pub fn patch_boundaries(&self, graph: &RidgeGraph) -> Vec<Option<String>> {
        let mut names: Vec<Option<String>> = vec![None; graph.patches.len()];
        for (part, settings) in self.patch_boundary_settings.iter().enumerate() {
            for setting in settings {
                let t = self.triangles[part].start + setting.triangle as usize;
                if let Some(&patch) = graph.triangle_patch.get(t)
                    && self.triangles[part].contains(&t)
                {
                    names[patch as usize].get_or_insert_with(|| setting.name.clone());
                }
            }
        }
        names
    }

    /// What the boundary is named on every patch of `graph`: the name set
    /// for the patch, or else that of its part.
    pub fn boundary_names(&self, graph: &RidgeGraph) -> Vec<String> {
        (self.patch_boundaries(graph).into_iter().enumerate())
            .map(|(patch, name)| {
                name.or_else(|| {
                    let (part, _) = self.patch_key(graph, patch)?;
                    self.names.get(part).cloned()
                })
                .unwrap_or_else(|| SURFACE_NAME.to_string())
            })
            .collect()
    }

    /// How the layers along ridges end at corners of the patches of
    /// `graph`, where it is set (layers 5.1, input 7): by the corner, a
    /// point of `mesh`, and the patch, whether they end along the ridge
    /// beside them.
    pub fn corner_ends(&self, graph: &RidgeGraph) -> BTreeMap<(u32, u32), bool> {
        let mut ends = BTreeMap::new();
        for (part, settings) in self.corner_end_settings.iter().enumerate() {
            for setting in settings {
                let point = self.points[part].get(setting.corner as usize);
                let patch = self.patch_of_key(graph, part, setting.triangle);
                if let (Some(&point), Some(patch)) = (point, patch) {
                    ends.entry((point, patch as u32)).or_insert(setting.along);
                }
            }
        }
        ends
    }

    /// The part of a patch of `graph`, and the patch's first triangle as a
    /// triangle of the part's own surface: the key of its setting.
    pub fn patch_key(&self, graph: &RidgeGraph, patch: usize) -> Option<(usize, u32)> {
        let first = *graph.patches.get(patch)?.triangles.first()? as usize;
        let part = self.part_of_triangle(first)?;
        Some((part, (first - self.triangles[part].start) as u32))
    }

    /// How messages name a patch of `graph`: its number, with the part it
    /// lies on, as in `patch 2 of part 'body'`.
    pub fn patch_name(&self, graph: &RidgeGraph, patch: usize) -> String {
        match self
            .patch_key(graph, patch)
            .and_then(|(part, _)| self.names.get(part))
        {
            Some(name) => format!("patch {patch} of part '{name}'"),
            None => format!("patch {patch}"),
        }
    }

    /// The patch of `graph` that holds a triangle of a part's own surface.
    pub fn patch_of_key(&self, graph: &RidgeGraph, part: usize, triangle: u32) -> Option<usize> {
        let range = self.triangles.get(part)?;
        let t = range.start + triangle as usize;
        if !range.contains(&t) {
            return None;
        }
        graph.triangle_patch.get(t).map(|&patch| patch as usize)
    }

    /// Add to a description of `graph` the part, the key, the way of
    /// meshing and whether it is curved of every patch.
    pub fn describe_patches(&self, graph: &RidgeGraph, report: &mut RidgeReport) {
        let methods = self.patch_methods(graph);
        let layers = self.patch_layers(graph);
        let curved = self.patch_curved(graph);
        let boundaries = self.patch_boundaries(graph);
        for info in &mut report.patches {
            info.method = methods[info.id];
            info.layers = layers[info.id];
            info.boundary = boundaries[info.id].clone();
            info.curved = Some(curved[info.id]);
            if let Some((part, triangle)) = self.patch_key(graph, info.id) {
                info.part = Some(part);
                info.part_triangle = Some(triangle);
            }
        }
    }

    /// The part a triangle of the assembled surface belongs to.
    pub fn part_of_triangle(&self, triangle: usize) -> Option<usize> {
        self.triangles
            .iter()
            .position(|range| range.contains(&triangle))
    }
}

impl Default for Project {
    fn default() -> Self {
        Project::new()
    }
}

impl Project {
    /// The parts in numbers, as `pmesh project list --json` prints them:
    /// for each its position in the list, its name, where it comes from,
    /// whether it is shown, its mesh size, how it is placed, and how many
    /// points, triangles and ridges it has.
    pub fn parts_report(&self) -> serde_json::Value {
        let parts: Vec<_> = self
            .parts
            .iter()
            .enumerate()
            .map(|(number, part)| {
                serde_json::json!({
                    "number": number,
                    "name": part.name,
                    "source": part.source,
                    "visible": part.visible,
                    "mesh_size": part.mesh_size,
                    "transform": part.transform,
                    "points": part.geometry.points,
                    "triangles": part.geometry.triangles,
                    "ridges": part.ridges.len(),
                })
            })
            .collect();
        serde_json::Value::Array(parts)
    }

    pub fn new() -> Self {
        Project {
            version: PROJECT_VERSION,
            segment_size: None,
            surface_max_size: None,
            surface_growth: None,
            quad_threshold: None,
            volume_max_size: None,
            volume_growth: None,
            volume_cubes: false,
            volume_joining: Joining::default(),
            size_regions: Vec::new(),
            volume_outer_box: None,
            volume_improve_angle: None,
            volume_improve_rounds: None,
            view: None,
            parts: Vec::new(),
        }
    }

    pub fn to_json(&self) -> String {
        let text = serde_json::to_string_pretty(self).expect("a project is always valid JSON");
        lists_on_one_line(&text)
    }

    pub fn from_json(text: &str) -> Result<Self, Error> {
        #[derive(Deserialize)]
        struct Version {
            version: u32,
        }
        let invalid = |e: serde_json::Error| Error::Format(format!("invalid project: {e}"));
        let Version { version } = serde_json::from_str(text).map_err(invalid)?;
        match version {
            PROJECT_VERSION => {
                let project: Project = serde_json::from_str(text).map_err(invalid)?;
                project.check_names()?;
                Ok(project)
            }
            1 | 2 => Err(Error::Format(format!(
                "this is a recipe of version {version}, which belongs to one surface file; \
                 import that file into a project together with the recipe"
            ))),
            other => Err(Error::Format(format!(
                "project version {other} is not supported \
                 (this build reads version {PROJECT_VERSION})"
            ))),
        }
    }

    pub fn read(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::from_json(&crate::files::read_to_string(path)?)
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        Ok(crate::files::write(path, self.to_json())?)
    }

    /// The position of the part that `key` names: its name, or its number
    /// in the list counted from 0.
    pub fn find(&self, key: &str) -> Option<usize> {
        self.parts
            .iter()
            .position(|part| part.name == key)
            .or_else(|| key.parse::<usize>().ok().filter(|&i| i < self.parts.len()))
    }

    /// Add a part made from `source`, whose surface is `mesh`, with the
    /// given ridges (as points of `mesh`). Without a name, the part is named
    /// after its source, with a number added if that name is taken. Returns
    /// the position of the new part.
    pub fn add(
        &mut self,
        name: Option<&str>,
        source: Source,
        mesh: &TriMesh,
        ridges: RidgeSet,
    ) -> Result<usize, Error> {
        let name = match name {
            Some(name) => {
                self.check_new_name(name, None)?;
                name.to_string()
            }
            None => self.free_name(&source.default_name()),
        };
        ridges.check(mesh)?;
        self.parts.push(Part {
            name,
            source,
            visible: true,
            opacity: 1.0,
            mesh_size: None,
            transform: Transform::IDENTITY,
            curved: false,
            geometry: GeometrySize::of(mesh),
            ridges: RidgeSet::default(),
            patch_methods: Vec::new(),
            patch_curved: Vec::new(),
            corner_ends: Vec::new(),
            patch_layers: Vec::new(),
            patch_boundaries: Vec::new(),
        });
        let part = self.parts.len() - 1;
        self.set_ridges(part, mesh, ridges)?;
        Ok(part)
    }

    /// Replace the ridges of a part, whose surface is `mesh`. The ridges
    /// get numbers that no other ridge in the project has, in their order.
    ///
    /// Where the new ridges split a patch, every piece keeps what was set
    /// for the patch (how its faces are made, its layers, whether it is
    /// curved, the name of its boundary): which piece the setting was
    /// meant for cannot be known, and a piece that lost it would not be
    /// noticed.
    pub fn set_ridges(
        &mut self,
        part: usize,
        mesh: &TriMesh,
        ridges: RidgeSet,
    ) -> Result<(), Error> {
        ridges.check(mesh)?;
        let entry = &mut self.parts[part];
        if !(entry.patch_methods.is_empty()
            && entry.patch_layers.is_empty()
            && entry.patch_curved.is_empty()
            && entry.patch_boundaries.is_empty())
        {
            let before = entry.ridges.graph(mesh).triangle_patch;
            let after = ridges.graph(mesh).triangle_patch;
            keep_in_pieces(&mut entry.patch_methods, &before, &after, |s| {
                &mut s.triangle
            });
            keep_in_pieces(&mut entry.patch_layers, &before, &after, |s| {
                &mut s.triangle
            });
            keep_in_pieces(&mut entry.patch_curved, &before, &after, |s| {
                &mut s.triangle
            });
            keep_in_pieces(&mut entry.patch_boundaries, &before, &after, |s| {
                &mut s.triangle
            });
        }
        self.parts[part].ridges = RidgeSet::default();
        let first = self.next_ridge_id();
        let lines = ridges
            .into_lines()
            .into_iter()
            .zip(first..)
            .map(|(line, id)| RidgeLine { id, ..line })
            .collect();
        self.parts[part].ridges = RidgeSet::from_lines(lines);
        Ok(())
    }

    /// Put the points of a part's surface mesh onto the curved surface made
    /// from its triangles, or leave them on the flat triangles (guide 6.4),
    /// on all its patches: what was set for single patches is given up.
    pub fn set_curved(&mut self, part: usize, curved: bool) {
        self.parts[part].curved = curved;
        self.parts[part].patch_curved.clear();
    }

    /// Put the points of the surface mesh of a patch onto the curved
    /// surface made from the triangles of its part, or leave them on the
    /// flat triangles (guide 6.4). `assembly` and `graph` are the assembled
    /// surface of this project and its ridge graph. The settings of the
    /// triangles in the patch are replaced by one of its first triangle; a
    /// patch that is as its part says needs none.
    pub fn set_patch_curved(
        &mut self,
        assembly: &Assembly,
        graph: &RidgeGraph,
        patch: usize,
        curved: bool,
    ) -> Result<(), Error> {
        let (part, triangle) = assembly
            .patch_key(graph, patch)
            .ok_or_else(|| Error::InvalidInput(format!("there is no patch {patch}")))?;
        let start = assembly.triangles[part].start;
        let entry = &mut self.parts[part];
        entry.patch_curved.retain(|s| {
            graph.triangle_patch.get(start + s.triangle as usize) != Some(&(patch as u32))
        });
        if curved != entry.curved {
            let at = entry
                .patch_curved
                .partition_point(|s| s.triangle < triangle);
            entry
                .patch_curved
                .insert(at, PatchCurved { triangle, curved });
        }
        Ok(())
    }

    /// Set how the layers along ridges end at a corner of a patch (layers
    /// 5.1, input 7; 6.2): along the ridge beside them (`Some(true)`), not
    /// along it (`Some(false)`), or as the angle there decides (`None`).
    /// `point` is the corner, a point of the assembled surface; `assembly`
    /// and `graph` are the assembled surface of this project and its ridge
    /// graph. Whether the corner can have the layers end so is told when
    /// they are made.
    pub fn set_corner_end(
        &mut self,
        assembly: &Assembly,
        graph: &RidgeGraph,
        point: u32,
        patch: usize,
        along: Option<bool>,
    ) -> Result<(), Error> {
        let (part, triangle) = assembly
            .patch_key(graph, patch)
            .ok_or_else(|| Error::InvalidInput(format!("there is no patch {patch}")))?;
        let is_corner = graph.corners.iter().any(|corner| corner.point == point)
            && graph.patches[patch].ridges.iter().any(|&ridge| {
                let points = &graph.ridges[ridge as usize].points;
                points.first() == Some(&point) || points.last() == Some(&point)
            });
        let corner = assembly
            .own_point(part, point)
            .filter(|_| is_corner)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "point {point} is not a corner of {}",
                    assembly.patch_name(graph, patch)
                ))
            })?;
        let start = assembly.triangles[part].start;
        let entry = &mut self.parts[part];
        entry.corner_ends.retain(|s| {
            s.corner != corner
                || graph.triangle_patch.get(start + s.triangle as usize) != Some(&(patch as u32))
        });
        if let Some(along) = along {
            let at = entry
                .corner_ends
                .partition_point(|s| (s.corner, s.triangle) < (corner, triangle));
            entry.corner_ends.insert(
                at,
                CornerEnd {
                    corner,
                    triangle,
                    along,
                },
            );
        }
        Ok(())
    }

    /// Read the surface of an imported part again from the file it came
    /// from, as it is there now, in place of the surface the project keeps:
    /// what was cut off, removed or turned over is back. The part is as
    /// when it was imported, without ridges and without settings of
    /// patches; its name, sizes and transform stay. Fails if the part was
    /// not read from a file, or if the file is not there. Returns the
    /// surface; the part gets a surface of its own in the geometry file
    /// (ADR 0014).
    pub fn restore_part(&mut self, part: usize) -> Result<PartSurface, Error> {
        let name = &self.parts[part].name;
        let Source::Imported { from, .. } = &self.parts[part].source else {
            return Err(Error::InvalidInput(format!(
                "part '{name}' is made from its dimensions, not read from a file"
            )));
        };
        if !crate::files::is_file(from) {
            return Err(Error::InvalidInput(format!(
                "part '{name}': there is no file {} to read it from again",
                from.display()
            )));
        }
        let from = from.clone();
        let surface = PartSurface::read(&from)?;
        let id = self.next_import_id();
        let entry = &mut self.parts[part];
        entry.source = Source::Imported { id, from };
        entry.geometry = GeometrySize::of(&surface.mesh);
        entry.ridges = RidgeSet::default();
        entry.patch_methods.clear();
        entry.patch_layers.clear();
        entry.patch_boundaries.clear();
        entry.patch_curved.clear();
        entry.corner_ends.clear();
        Ok(surface)
    }

    /// Give a part a mesh size of its own, or take it away with `None`.
    pub fn set_mesh_size(&mut self, part: usize, size: Option<f64>) -> Result<(), Error> {
        if let Some(size) = size
            && !(size.is_finite() && size > 0.0)
        {
            return Err(Error::InvalidInput(format!(
                "the mesh size must be positive, not {size}"
            )));
        }
        self.parts[part].mesh_size = size;
        Ok(())
    }

    /// Set how the faces of a patch are made. `assembly` and `graph` are
    /// the assembled surface of this project and its ridge graph. The
    /// settings of the triangles in the patch are replaced by one of its
    /// first triangle; triangles, the default, need none.
    pub fn set_patch_method(
        &mut self,
        assembly: &Assembly,
        graph: &RidgeGraph,
        patch: usize,
        method: PatchMethod,
    ) -> Result<(), Error> {
        let (part, triangle) = assembly
            .patch_key(graph, patch)
            .ok_or_else(|| Error::InvalidInput(format!("there is no patch {patch}")))?;
        let start = assembly.triangles[part].start;
        let settings = &mut self.parts[part].patch_methods;
        settings.retain(|s| {
            graph.triangle_patch.get(start + s.triangle as usize) != Some(&(patch as u32))
        });
        if method != PatchMethod::default() {
            let at = settings.partition_point(|s| s.triangle < triangle);
            settings.insert(at, PatchSetting { triangle, method });
        }
        Ok(())
    }

    /// Set the layers of the volume mesh on a patch, or take them away
    /// (theory: layers 7.1). `assembly` and `graph` are the assembled
    /// surface of this project and its ridge graph. The settings of the
    /// triangles in the patch are replaced by one of its first triangle.
    pub fn set_patch_layers(
        &mut self,
        assembly: &Assembly,
        graph: &RidgeGraph,
        patch: usize,
        layers: Option<LayerSetting>,
    ) -> Result<(), Error> {
        if let Some(layers) = &layers {
            layers.check()?;
        }
        let (part, triangle) = assembly
            .patch_key(graph, patch)
            .ok_or_else(|| Error::InvalidInput(format!("there is no patch {patch}")))?;
        let start = assembly.triangles[part].start;
        let settings = &mut self.parts[part].patch_layers;
        settings.retain(|s| {
            graph.triangle_patch.get(start + s.triangle as usize) != Some(&(patch as u32))
        });
        if let Some(layers) = layers {
            let at = settings.partition_point(|s| s.triangle < triangle);
            settings.insert(at, PatchLayers { triangle, layers });
        }
        Ok(())
    }

    /// Name the boundary on a patch, or take its name away, which leaves
    /// it named by its part. `assembly` and `graph` are the assembled
    /// surface of this project and its ridge graph. The settings of the
    /// triangles in the patch are replaced by one of its first triangle.
    pub fn set_patch_boundary(
        &mut self,
        assembly: &Assembly,
        graph: &RidgeGraph,
        patch: usize,
        name: Option<&str>,
    ) -> Result<(), Error> {
        if let Some(name) = name {
            check_boundary_name(name)?;
        }
        let (part, triangle) = assembly
            .patch_key(graph, patch)
            .ok_or_else(|| Error::InvalidInput(format!("there is no patch {patch}")))?;
        let start = assembly.triangles[part].start;
        let settings = &mut self.parts[part].patch_boundaries;
        settings.retain(|s| {
            graph.triangle_patch.get(start + s.triangle as usize) != Some(&(patch as u32))
        });
        if let Some(name) = name {
            let at = settings.partition_point(|s| s.triangle < triangle);
            settings.insert(
                at,
                PatchBoundary {
                    triangle,
                    name: name.to_string(),
                },
            );
        }
        Ok(())
    }

    /// Move, turn, scale or mirror a part (ADR 0012). Its ridges and patch
    /// settings stay, as they are kept by numbers of points and triangles.
    pub fn set_transform(&mut self, part: usize, transform: Transform) -> Result<(), Error> {
        transform.check()?;
        self.parts[part].transform = transform;
        Ok(())
    }

    /// Add a copy of a part after the last one, with all its settings and
    /// ridges (ADR 0012). Without a name, it is named after the part with
    /// the first free number. The ridges get numbers, and their names
    /// numbers too, that no other ridge has. Returns the position of the
    /// copy.
    pub fn duplicate(&mut self, part: usize, name: Option<&str>) -> Result<usize, Error> {
        let name = match name {
            Some(name) => {
                self.check_new_name(name, None)?;
                name.to_string()
            }
            None => self.free_name(numbered_from(&self.parts[part].name)),
        };
        let mut copy = self.parts[part].clone();
        copy.name = name;
        let mut taken: Vec<String> = self
            .parts
            .iter()
            .flat_map(|part| part.ridges.lines())
            .filter_map(|line| line.name.clone())
            .collect();
        // The ridges of the copy are linked among themselves as those of
        // the part are, in links of their own.
        let free_link = (self.parts.iter())
            .flat_map(|part| part.ridges.lines())
            .filter_map(|line| line.link.map(|link| link.id + 1))
            .max()
            .unwrap_or(0);
        let links: Vec<u32> = copy.ridges.links().into_keys().collect();
        let lines = copy
            .ridges
            .lines()
            .iter()
            .zip(self.next_ridge_id()..)
            .map(|(line, id)| {
                let name = line.name.as_deref().map(|name| {
                    let base = numbered_from(name);
                    let free = (2..)
                        .map(|i| format!("{base}_{i}"))
                        .find(|candidate| !taken.contains(candidate))
                        .expect("some number is free");
                    taken.push(free.clone());
                    free
                });
                let link = line.link.map(|link| RidgeLink {
                    id: free_link + links.binary_search(&link.id).expect("a link") as u32,
                    ..link
                });
                RidgeLine {
                    id,
                    name,
                    link,
                    ..line.clone()
                }
            })
            .collect();
        copy.ridges = RidgeSet::from_lines(lines);
        copy.ridges.tidy_links();
        self.parts.push(copy);
        Ok(self.parts.len() - 1)
    }

    pub fn rename(&mut self, part: usize, name: &str) -> Result<(), Error> {
        self.check_new_name(name, Some(part))?;
        self.parts[part].name = name.to_string();
        Ok(())
    }

    pub fn remove(&mut self, part: usize) -> Part {
        self.parts.remove(part)
    }

    /// Remove the triangles `triangles` from `surface`, the surface of the
    /// imported part at `part`, and return what is left. The points and
    /// triangles left are numbered again in their order, and what refers
    /// to them follows. A ridge whose edges are all left stays, with its
    /// number and settings, but without layers on a side that has no face
    /// any more; the other ridges go. Patch settings on removed triangles
    /// go, and a quadrilateral with a removed triangle leaves the other as
    /// a triangle. The part gets a surface of its own in the geometry file,
    /// as a copy of it may share the old one (ADR 0014).
    pub fn remove_faces(
        &mut self,
        part: usize,
        surface: &PartSurface,
        triangles: &[u32],
    ) -> Result<PartSurface, Error> {
        let name = &self.parts[part].name;
        let Source::Imported { from, .. } = &self.parts[part].source else {
            return Err(Error::InvalidInput(format!(
                "part '{name}' is made from its dimensions: faces can be removed from imported parts only"
            )));
        };
        let from = from.clone();
        let mesh = &surface.mesh;
        let mut removed = vec![false; mesh.triangles.len()];
        for &t in triangles {
            if let Some(r) = removed.get_mut(t as usize) {
                *r = true;
            }
        }
        if !removed.contains(&true) {
            return Err(Error::InvalidInput(format!(
                "no faces of part '{name}' are given to remove"
            )));
        }
        if !removed.contains(&false) {
            return Err(Error::InvalidInput(format!(
                "that would remove every face of part '{name}': remove the part instead"
            )));
        }
        let kept: Vec<&[u32; 3]> = (mesh.triangles.iter().zip(&removed))
            .filter(|(_, r)| !**r)
            .map(|(t, _)| t)
            .collect();
        // New numbers of the points and triangles that are left.
        let mut used = vec![false; mesh.points.len()];
        for &v in kept.iter().copied().flatten() {
            used[v as usize] = true;
        }
        let mut left = PartSurface::default();
        let mut point = vec![u32::MAX; mesh.points.len()];
        for (v, &p) in mesh.points.iter().enumerate() {
            if used[v] {
                point[v] = left.mesh.points.len() as u32;
                left.mesh.points.push(p);
            }
        }
        let mut triangle = vec![None; mesh.triangles.len()];
        for (t, corners) in mesh.triangles.iter().enumerate() {
            if !removed[t] {
                triangle[t] = Some(left.mesh.triangles.len() as u32);
                left.mesh.triangles.push(corners.map(|v| point[v as usize]));
            }
        }
        for (corners, pair) in surface.quads.corners.iter().zip(&surface.quads.triangles) {
            if let [Some(a), Some(b)] = pair.map(|t| triangle[t as usize]) {
                left.quads.corners.push(corners.map(|v| point[v as usize]));
                left.quads.triangles.push([a, b]);
            }
        }
        // The edges left, each the way a triangle goes around it: the face on
        // the left of a ridge goes around its edges in the ridge's direction
        // (ADR 0013).
        let sides: BTreeSet<(u32, u32)> = kept
            .iter()
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .collect();
        let lines = self.parts[part]
            .ridges
            .lines()
            .iter()
            .filter(|line| {
                line.points
                    .windows(2)
                    .all(|e| sides.contains(&(e[0], e[1])) || sides.contains(&(e[1], e[0])))
            })
            .map(|line| {
                let mut line = line.clone();
                if let [a, b, ..] = line.points[..] {
                    if !sides.contains(&(a, b)) {
                        line.layers.left = None;
                    }
                    if !sides.contains(&(b, a)) {
                        line.layers.right = None;
                    }
                }
                line.points = line.points.iter().map(|&v| point[v as usize]).collect();
                line
            })
            .collect();
        let id = self.next_import_id();
        let entry = &mut self.parts[part];
        entry.source = Source::Imported { id, from };
        entry.geometry = GeometrySize::of(&left.mesh);
        entry.ridges = RidgeSet::from_lines(lines);
        entry.patch_methods.retain_mut(|setting| {
            match triangle.get(setting.triangle as usize).copied().flatten() {
                Some(t) => {
                    setting.triangle = t;
                    true
                }
                None => false,
            }
        });
        entry.patch_layers.retain_mut(|setting| {
            match triangle.get(setting.triangle as usize).copied().flatten() {
                Some(t) => {
                    setting.triangle = t;
                    true
                }
                None => false,
            }
        });
        entry.patch_boundaries.retain_mut(|setting| {
            match triangle.get(setting.triangle as usize).copied().flatten() {
                Some(t) => {
                    setting.triangle = t;
                    true
                }
                None => false,
            }
        });
        entry.patch_curved.retain_mut(|setting| {
            match triangle.get(setting.triangle as usize).copied().flatten() {
                Some(t) => {
                    setting.triangle = t;
                    true
                }
                None => false,
            }
        });
        entry.corner_ends.retain_mut(|setting| {
            let corner = point.get(setting.corner as usize).copied();
            match (
                corner,
                triangle.get(setting.triangle as usize).copied().flatten(),
            ) {
                (Some(v), Some(t)) if v != u32::MAX => {
                    (setting.corner, setting.triangle) = (v, t);
                    true
                }
                _ => false,
            }
        });
        Ok(left)
    }

    /// Cut the part at `part`, whose surface is `surface`, at the plane of
    /// `cut`, and leave the side of it that stays. The plane is where the
    /// part is placed: what is left is kept as it is placed, and the part
    /// has no transform any more. A box or a sphere becomes a surface as an
    /// imported part has it. Points and triangles are numbered again, and
    /// what refers to them follows: a ridge is left as far as its edges
    /// are, the first stretch of it with its number and settings; patch
    /// settings stay with a triangle that is left of theirs; a
    /// quadrilateral that is cut leaves triangles. The part gets a surface
    /// of its own in the geometry file (ADR 0014).
    pub fn cut_part(
        &mut self,
        part: usize,
        surface: &PartSurface,
        plane: &Cut,
    ) -> Result<CutPart, Error> {
        plane.check()?;
        let entry = &self.parts[part];
        let transform = entry.transform;
        let placed = transform.apply(&surface.mesh);
        let left = cut(&placed, plane);
        if left.is_untouched() {
            return Ok(CutPart::Untouched);
        }
        if left.mesh.triangles.is_empty() {
            return Ok(CutPart::Gone);
        }
        // The first triangle left of every triangle, and the one it is if
        // it is left whole.
        let mut first: Vec<Option<u32>> = vec![None; placed.triangles.len()];
        for (t, &from) in left.from.iter().enumerate() {
            first[from as usize].get_or_insert(t as u32);
        }
        let whole = |t: u32| first[t as usize].filter(|_| left.whole[t as usize]);
        let mirrors = transform.mirrors();
        let mut quads = Quads::default();
        for (corners, pair) in surface.quads.corners.iter().zip(&surface.quads.triangles) {
            let corners = corners.map(|v| left.point[v as usize]);
            if let ([Some(a), Some(b)], [Some(p), Some(q), Some(r), Some(s)]) =
                (pair.map(whole), corners)
            {
                // A mirror turns the triangles over, and the
                // quadrilaterals with them.
                quads
                    .corners
                    .push(if mirrors { [s, r, q, p] } else { [p, q, r, s] });
                quads.triangles.push([a, b]);
            }
        }
        // The edges left, each the way a triangle goes around it.
        let sides: BTreeSet<(u32, u32)> = left
            .mesh
            .triangles
            .iter()
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .collect();
        let is_left = |&(a, b): &(u32, u32)| sides.contains(&(a, b)) || sides.contains(&(b, a));
        let mut next_id = self.next_ridge_id();
        let mut lines = Vec::new();
        for line in entry.ridges.lines() {
            let runs = line.stretches_left(|a, b| left.edge(a, b).filter(is_left));
            for (i, run) in runs.iter().enumerate() {
                let mut piece = if i == 0 {
                    RidgeLine {
                        points: run.clone(),
                        ..line.clone()
                    }
                } else {
                    line.piece(false, run, &mut next_id, None)
                };
                if mirrors {
                    piece.layers = piece.layers.swapped();
                }
                // No layers on a side that has no face (ADR 0013).
                if !sides.contains(&(run[0], run[1])) {
                    piece.layers.left = None;
                }
                if !sides.contains(&(run[1], run[0])) {
                    piece.layers.right = None;
                }
                lines.push(piece);
            }
        }
        let from = match &entry.source {
            Source::Imported { from, .. } => from.clone(),
            other => PathBuf::from(other.default_name()),
        };
        let id = self.next_import_id();
        let entry = &mut self.parts[part];
        entry.source = Source::Imported { id, from };
        entry.transform = Transform::IDENTITY;
        entry.geometry = GeometrySize::of(&left.mesh);
        entry.ridges = RidgeSet::from_lines(lines);
        let follow = |triangle: &mut u32| match first.get(*triangle as usize).copied().flatten() {
            Some(t) => {
                *triangle = t;
                true
            }
            None => false,
        };
        entry
            .patch_methods
            .retain_mut(|setting| follow(&mut setting.triangle));
        entry
            .patch_layers
            .retain_mut(|setting| follow(&mut setting.triangle));
        entry
            .patch_boundaries
            .retain_mut(|setting| follow(&mut setting.triangle));
        entry
            .patch_curved
            .retain_mut(|setting| follow(&mut setting.triangle));
        entry.corner_ends.retain_mut(|setting| {
            match left.point.get(setting.corner as usize).copied().flatten() {
                Some(v) if follow(&mut setting.triangle) => {
                    setting.corner = v;
                    true
                }
                _ => false,
            }
        });
        Ok(CutPart::Cut(
            PartSurface {
                mesh: left.mesh,
                quads,
            },
            left.beside,
        ))
    }

    /// Score a line into `surface`, the surface of the part at `part`, as
    /// the part is placed: `line` scores it into that surface (see
    /// [`score`] and [`score_seen`]), with places told by the points and
    /// triangles of the part and positions where the part is placed.
    /// Returns the surface with the line and what was scored, or no
    /// surface if the line runs along edges that are there already, which
    /// changes nothing.
    ///
    /// A part that is scored is kept as it is placed, without its
    /// transform, and a box or sphere as a surface. Its points keep their
    /// numbers and its triangles theirs, each for one of its pieces, so
    /// that ridges and the settings of patches stay; a ridge along an edge
    /// that is split passes the point made on it. A quadrilateral that is
    /// kept as it is (a patch set to keep its faces) is two triangles if
    /// one of them is split.
    pub fn score_part(
        &mut self,
        part: usize,
        surface: &PartSurface,
        line: impl FnOnce(&TriMesh) -> Result<Scored, Error>,
    ) -> Result<(Option<PartSurface>, Scored), Error> {
        let entry = &self.parts[part];
        let transform = entry.transform;
        let placed = transform.apply(&surface.mesh);
        let scored = line(&placed)?;
        if scored.mesh.points.len() == placed.points.len() {
            return Ok((None, scored));
        }
        let mirrors = transform.mirrors();
        let mut quads = Quads::default();
        for (corners, pair) in surface.quads.corners.iter().zip(&surface.quads.triangles) {
            if pair.iter().all(|&t| scored.is_whole(t)) {
                let [p, q, r, s] = *corners;
                // A mirror turns the triangles over, and the
                // quadrilaterals with them.
                quads
                    .corners
                    .push(if mirrors { [s, r, q, p] } else { [p, q, r, s] });
                quads.triangles.push(*pair);
            }
        }
        let lines = (entry.ridges.lines().iter())
            .map(|line| RidgeLine {
                points: scored.follow(&line.points),
                layers: if mirrors {
                    line.layers.swapped()
                } else {
                    line.layers
                },
                ..line.clone()
            })
            .collect();
        let from = match &entry.source {
            Source::Imported { from, .. } => from.clone(),
            other => PathBuf::from(other.default_name()),
        };
        let id = self.next_import_id();
        let entry = &mut self.parts[part];
        entry.source = Source::Imported { id, from };
        entry.transform = Transform::IDENTITY;
        entry.geometry = GeometrySize::of(&scored.mesh);
        entry.ridges = RidgeSet::from_lines(lines);
        let surface = PartSurface {
            mesh: scored.mesh.clone(),
            quads,
        };
        Ok((Some(surface), scored))
    }

    /// Close `borders`, borders of `assembly` (see [`crate::cap::borders`])
    /// that each lie in a plane across an axis, with faces that are added
    /// as a part, named `name` or `cap`. The faces go around the outermost
    /// borders as the surface there asks. Where the surface at a border
    /// faces the other way, as a body inside an outer boundary does that
    /// is turned to its own outside, the connected faces there are turned
    /// over, so that the parts and the faces that close them face one way
    /// all around the region they enclose.
    pub fn close_borders<M: Borrow<PartSurface>>(
        &mut self,
        surfaces: &[M],
        assembly: &Assembly,
        borders: &[&Border],
        name: Option<&str>,
    ) -> Result<Closed, Error> {
        let filled = fill(&assembly.mesh, borders)?;
        // The triangles at the edges where the surface faces the other
        // way, by their parts.
        let sides = sorted_sides(&assembly.mesh);
        let mut seeds: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for &(a, b) in &filled.against {
            let edge = (a.min(b), a.max(b));
            let at = sides.partition_point(|side| (side.0, side.1) < edge);
            let triangle = sides[at].2;
            if let Some(part) = assembly.part_of_triangle(triangle) {
                let own = triangle - assembly.triangles[part].start;
                seeds.entry(part).or_default().push(own as u32);
            }
        }
        let mut turned = Vec::new();
        for (part, seeds) in seeds {
            let surface = surfaces[part].borrow();
            let faces = connected_faces(&surface.mesh, &seeds);
            turned.push((part, self.turn_over(part, surface, &faces)?));
        }
        let (cap, surface) = self.add_cap(name, &filled)?;
        Ok(Closed {
            cap,
            surface,
            turned,
        })
    }

    /// Turn the triangles `triangles` of `surface`, the surface of the
    /// imported part at `part`, over, so that they face the other way, and
    /// return the surface. Points and triangles keep their numbers. The
    /// quadrilaterals among them turn with them, and the ridges along them
    /// have their left and right the other way around (ADR 0013). The part
    /// gets a surface of its own in the geometry file (ADR 0014).
    pub fn turn_over(
        &mut self,
        part: usize,
        surface: &PartSurface,
        triangles: &[u32],
    ) -> Result<PartSurface, Error> {
        let name = &self.parts[part].name;
        let Source::Imported { from, .. } = &self.parts[part].source else {
            return Err(Error::InvalidInput(format!(
                "part '{name}' is made from its dimensions: faces can be turned over on imported parts only"
            )));
        };
        let from = from.clone();
        let mut over = vec![false; surface.mesh.triangles.len()];
        for &t in triangles {
            if let Some(over) = over.get_mut(t as usize) {
                *over = true;
            }
        }
        let mut turned = surface.clone();
        let mut edges: BTreeSet<(u32, u32)> = BTreeSet::new();
        for (triangle, _) in turned
            .mesh
            .triangles
            .iter_mut()
            .zip(&over)
            .filter(|(_, o)| **o)
        {
            let [a, b, c] = *triangle;
            edges.extend([(a, b), (b, c), (c, a)].map(|(a, b)| (a.min(b), a.max(b))));
            triangle.swap(1, 2);
        }
        for (corners, pair) in turned.quads.corners.iter_mut().zip(&turned.quads.triangles) {
            if pair.iter().all(|&t| over[t as usize]) {
                corners.reverse();
            }
        }
        let id = self.next_import_id();
        let entry = &mut self.parts[part];
        let lines = entry.ridges.clone().into_lines().into_iter().map(|line| {
            let (a, b) = (line.points[0], line.points[1]);
            RidgeLine {
                layers: if edges.contains(&(a.min(b), a.max(b))) {
                    line.layers.swapped()
                } else {
                    line.layers
                },
                ..line
            }
        });
        entry.ridges = RidgeSet::from_lines(lines.collect());
        entry.source = Source::Imported { id, from };
        Ok(turned)
    }

    /// Add faces that close borders (see [`crate::cap::fill`]) as a part,
    /// named `name` or `cap`. It has the points of the borders, at which
    /// it is joined to the parts it closes (ADR 0018). Returns its
    /// position and its surface.
    pub fn add_cap(
        &mut self,
        name: Option<&str>,
        filled: &Filled,
    ) -> Result<(usize, PartSurface), Error> {
        let source = Source::Imported {
            id: self.next_import_id(),
            from: PathBuf::from("cap"),
        };
        let part = self.add(name, source, &filled.mesh, RidgeSet::default())?;
        Ok((part, PartSurface::from(filled.mesh.clone())))
    }

    /// The surfaces of all parts, in order, for the project file at
    /// `project`: imported surfaces are in its geometry file. Fails if a
    /// surface does not have the size its part recorded. The ridges are not
    /// checked (see [`Project::check_ridges`]).
    pub fn surfaces(&self, project: &Path) -> Result<Vec<PartSurface>, Error> {
        let imported = self
            .parts
            .iter()
            .any(|part| matches!(part.source, Source::Imported { .. }));
        let stored = if imported {
            crate::geom::read(&crate::geom::path_of(project))?
        } else {
            BTreeMap::new()
        };
        self.parts
            .iter()
            .map(|part| {
                let surface = match &part.source {
                    Source::Imported { id, .. } => stored.get(id).cloned().ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "part '{}': the geometry file has no surface {id}",
                            part.name
                        ))
                    })?,
                    source => source.surface()?,
                };
                let size = GeometrySize::of(&surface.mesh);
                if size != part.geometry {
                    return Err(Error::InvalidInput(format!(
                        "part '{}' was made from a surface with {} and {}, but it now has {} \
                         and {}",
                        part.name,
                        crate::words::count(part.geometry.points, "point"),
                        crate::words::count(part.geometry.triangles, "triangle"),
                        crate::words::count(size.points, "point"),
                        crate::words::count(size.triangles, "triangle")
                    )));
                }
                Ok(surface)
            })
            .collect()
    }

    /// Write the surfaces of the imported parts (`surfaces`, one for every
    /// part, as [`Project::surfaces`] gives them) to the geometry file of
    /// the project file at `project`. Surfaces no part uses any more are
    /// left out; without imported parts, nothing is written. A surface
    /// mesh the file had is not kept: see [`Project::write_geometry_with`].
    pub fn write_geometry<M: Borrow<PartSurface>>(
        &self,
        project: &Path,
        surfaces: &[M],
    ) -> Result<(), Error> {
        self.write_geometry_with(project, surfaces, None)
    }

    /// As [`Project::write_geometry`], with a generated surface mesh to
    /// keep in the file (ADR 0016). With a mesh the file is written
    /// without imported parts too.
    pub fn write_geometry_with<M: Borrow<PartSurface>>(
        &self,
        project: &Path,
        surfaces: &[M],
        mesh: Option<&crate::geom::StoredMesh>,
    ) -> Result<(), Error> {
        let mut stored = BTreeMap::new();
        for (part, surface) in self.parts.iter().zip(surfaces) {
            if let Source::Imported { id, .. } = part.source {
                stored.entry(id).or_insert(surface.borrow());
            }
        }
        if stored.is_empty() && mesh.is_none() {
            return Ok(());
        }
        crate::geom::write(&crate::geom::path_of(project), &stored, mesh)
    }

    /// This project without the layers of the volume mesh, those on its
    /// patches and the fans along its ridges, and without the names of
    /// the boundary: what the surface mesh does not depend on.
    pub fn without_volume_layers(&self) -> Project {
        let mut project = self.clone();
        for part in &mut project.parts {
            part.patch_layers.clear();
            part.patch_boundaries.clear();
            for ridge in 0..part.ridges.len() {
                part.ridges.set_fan(ridge, None);
            }
        }
        project
    }

    /// What the surface mesh of this project is made from, as text: the
    /// project without what the surface mesh does not depend on (the view,
    /// the settings of the volume mesh and of its layers, and how the
    /// parts are drawn), and the version of the program. A surface mesh
    /// kept in the geometry file is that of the project only while this
    /// is what it was made from (ADR 0016).
    pub fn surface_recipe(&self) -> String {
        let mut project = self.without_volume_layers();
        project.view = None;
        project.volume_max_size = None;
        project.volume_growth = None;
        project.volume_cubes = false;
        project.volume_joining = Joining::default();
        project.size_regions.clear();
        project.volume_outer_box = None;
        project.volume_improve_angle = None;
        project.volume_improve_rounds = None;
        for part in &mut project.parts {
            part.visible = true;
            part.opacity = 1.0;
        }
        format!(
            "{} {}",
            env!("CARGO_PKG_VERSION"),
            serde_json::to_string(&project).expect("a project is written as JSON")
        )
    }

    /// The surface mesh kept in the geometry file of the project file at
    /// `project`, if there is one and it was made from this project as it
    /// is now ([`Project::surface_recipe`]). A file that cannot be read
    /// has none.
    pub fn stored_surface_mesh(&self, project: &Path) -> Option<crate::geom::StoredMesh> {
        let stored = crate::geom::read_mesh(&crate::geom::path_of(project)).ok()??;
        (stored.recipe == self.surface_recipe()).then_some(stored)
    }

    /// A number for the surface of a part imported next.
    pub fn next_import_id(&self) -> u32 {
        self.parts
            .iter()
            .filter_map(|part| match part.source {
                Source::Imported { id, .. } => Some(id + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// Fail unless the ridges of every part are valid for its surface, one
    /// of `surfaces` as [`Project::surfaces`] gives them.
    pub fn check_ridges(&self, surfaces: &[PartSurface]) -> Result<(), Error> {
        for (part, surface) in self.parts.iter().zip(surfaces) {
            part.ridges
                .check(&surface.mesh)
                .map_err(|e| Error::InvalidInput(format!("part '{}': {e}", part.name)))?;
        }
        Ok(())
    }

    /// Put the surfaces of the parts (as given by [`Project::surfaces`])
    /// side by side into one surface, each moved by the transform of its
    /// part. Where border edges of different parts lie on each other, the
    /// parts are joined: the ends of such an edge are one point of the
    /// surface (ADR 0018). Parts that only touch stay apart. The border
    /// edges that no ridge runs along get one, of the parts that have
    /// ridges at all (ADR 0019).
    pub fn assemble<M: Borrow<PartSurface>>(&self, surfaces: &[M]) -> Assembly {
        assert_eq!(surfaces.len(), self.parts.len(), "one surface per part");
        let placed: Vec<TriMesh> = self
            .parts
            .iter()
            .zip(surfaces)
            .map(|(part, surface)| part.transform.apply(&surface.borrow().mesh))
            .collect();
        // The edges of every part with one triangle of it, its border, or
        // with more than two; with whether it is of the border.
        let part_bounds: Vec<Vec<(Edge, bool)>> = placed
            .iter()
            .map(|mesh| {
                sorted_sides(mesh)
                    .chunk_by(|x, y| (x.0, x.1) == (y.0, y.1))
                    .filter(|sides| sides.len() != 2)
                    .map(|sides| ((sides[0].0, sides[0].1), sides.len() == 1))
                    .collect()
            })
            .collect();
        let at_seam = points_to_join(&placed, &part_bounds);

        let mut mesh = TriMesh::default();
        let mut quads = Quads::default();
        let (mut points, mut triangles, mut lines) = (Vec::new(), Vec::new(), Vec::new());
        let mut origin: Vec<(u32, u32)> = Vec::new();
        let mut joined: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        let mut joined_at: BTreeMap<Place, u32> = BTreeMap::new();
        let mut bounds: Vec<Edge> = Vec::new();
        for (index, ((part, surface), placed)) in
            self.parts.iter().zip(surfaces).zip(&placed).enumerate()
        {
            let own = &surface.borrow().quads;
            let mut numbers = Vec::with_capacity(placed.points.len());
            for (i, &p) in placed.points.iter().enumerate() {
                let fresh = mesh.points.len() as u32;
                let number = if at_seam[index][i] {
                    let number = *joined_at.entry(place(p)).or_insert(fresh);
                    joined
                        .entry(number)
                        .or_default()
                        .push((index as u32, i as u32));
                    number
                } else {
                    fresh
                };
                if number == fresh {
                    mesh.points.push(p);
                    origin.push((index as u32, i as u32));
                }
                numbers.push(number);
            }
            let first = mesh.triangles.len();
            mesh.triangles.extend(
                placed
                    .triangles
                    .iter()
                    .map(|t| t.map(|v| numbers[v as usize])),
            );
            // A part without any ridge is left as it is: ridges are not
            // made for a surface that was only opened.
            if !part.ridges.is_empty() {
                bounds.extend(part_bounds[index].iter().map(|&((a, b), _)| {
                    let (a, b) = (numbers[a as usize], numbers[b as usize]);
                    (a.min(b), a.max(b))
                }));
            }
            triangles.push(first..mesh.triangles.len());
            // A mirror turns the triangles over, so that the patch left of a
            // ridge in the part's own surface is right of it here; and the
            // quadrilaterals with them.
            let mirrors = part.transform.mirrors();
            for (corners, halves) in own.corners.iter().zip(&own.triangles) {
                let mut corners = corners.map(|v| numbers[v as usize]);
                if mirrors {
                    corners.reverse();
                }
                quads.corners.push(corners);
                quads.triangles.push(halves.map(|t| t + first as u32));
            }
            lines.extend(part.ridges.lines().iter().map(|line| RidgeLine {
                points: line.points.iter().map(|&v| numbers[v as usize]).collect(),
                layers: if mirrors {
                    line.layers.swapped()
                } else {
                    line.layers
                },
                ..line.clone()
            }));
            points.push(numbers);
        }

        // The edges between two points that parts were joined at, with
        // their parts: along the joined edges, and across a corner of one
        // part between them.
        let mut between_joined: Vec<(Edge, u32)> = Vec::new();
        if !joined.is_empty() {
            for (part, range) in triangles.iter().enumerate() {
                for t in &mesh.triangles[range.clone()] {
                    for k in 0..3 {
                        let (a, b) = (t[k], t[(k + 1) % 3]);
                        if joined.contains_key(&a) && joined.contains_key(&b) {
                            between_joined.push(((a.min(b), a.max(b)), part as u32));
                        }
                    }
                }
            }
            between_joined.sort_unstable();
            between_joined.dedup();
        }
        let seams: Vec<Edge> = between_joined
            .chunk_by(|x, y| x.0 == y.0)
            .filter(|parts| parts.len() > 1)
            .map(|parts| parts[0].0)
            .collect();
        bounds.sort_unstable();
        bounds.dedup();
        // Along a joined edge the parts on both sides may have a ridge.
        let mut ridges = if seams.is_empty() {
            RidgeSet::from_lines(lines)
        } else {
            RidgeSet::settled(lines, &mesh)
        };
        // The angle is that of detection as it is unless set otherwise: it
        // is not kept with the project (ADR 0004).
        let added = ridges.cover(&mesh, &bounds, RidgeOptions::default().corner_angle_deg);
        let regroup = !seams.is_empty() || added > 0;
        let mut assembly = Assembly {
            mesh,
            ridges,
            points,
            triangles,
            seams,
            bounds,
            origin,
            joined,
            between_joined,
            names: self.parts.iter().map(|part| part.name.clone()).collect(),
            mesh_sizes: self.parts.iter().map(|part| part.mesh_size).collect(),
            curved: self.parts.iter().map(|part| part.curved).collect(),
            patch_curved_settings: self
                .parts
                .iter()
                .map(|part| part.patch_curved.clone())
                .collect(),
            patch_settings: self
                .parts
                .iter()
                .map(|part| part.patch_methods.clone())
                .collect(),
            patch_layer_settings: self
                .parts
                .iter()
                .map(|part| part.patch_layers.clone())
                .collect(),
            patch_boundary_settings: self
                .parts
                .iter()
                .map(|part| part.patch_boundaries.clone())
                .collect(),
            corner_end_settings: self
                .parts
                .iter()
                .map(|part| part.corner_ends.clone())
                .collect(),
            quads,
        };
        // The ridges come in the order in which the parts keep them, each
        // with the part that has all its edges: handing them back to the
        // parts and putting the parts together again leaves the order.
        if regroup {
            let mut lines = std::mem::take(&mut assembly.ridges).into_lines();
            lines.sort_by_cached_key(|line| {
                let part = assembly.part_of_line(&line.points);
                part.unwrap_or(usize::MAX)
            });
            assembly.ridges = RidgeSet::from_lines(lines);
        }
        assembly
    }

    /// Hand ridges edited on the assembled surface back to the parts. A
    /// ridge belongs to the first part that has all its edges. A ridge
    /// that runs on from one part into another across an edge at which
    /// they are joined is cut where it leaves the part (ADR 0018, 3); its
    /// pieces are as [`RidgeLine::piece`] makes them.
    pub fn take_ridges(&mut self, assembly: &Assembly, ridges: &RidgeSet) -> Result<(), Error> {
        let mut next_id = ridges
            .lines()
            .iter()
            .map(|line| line.id + 1)
            .max()
            .unwrap_or(0);
        let mut parts: Vec<Vec<RidgeLine>> = vec![Vec::new(); self.parts.len()];
        for line in ridges.lines() {
            let off =
                || Error::InvalidInput(format!("ridge {} does not lie on the parts", line.id));
            let whole = assembly.part_of_line(&line.points);
            let pieces = match whole {
                Some(part) => vec![(part, line.clone())],
                None => {
                    let runs = runs_by_part(assembly, &line.points).ok_or_else(off)?;
                    runs.into_iter()
                        .enumerate()
                        .map(|(i, (part, run))| {
                            (part, line.piece(i == 0, &run, &mut next_id, None))
                        })
                        .collect()
                }
            };
            for (part, piece) in pieces {
                let own: Option<Vec<u32>> = piece
                    .points
                    .iter()
                    .map(|&v| assembly.own_point(part, v))
                    .collect();
                let mirrors = self.parts[part].transform.mirrors();
                parts[part].push(RidgeLine {
                    points: own.ok_or_else(off)?,
                    layers: if mirrors {
                        piece.layers.swapped()
                    } else {
                        piece.layers
                    },
                    ..piece
                });
            }
        }
        // A ridge cut where it leaves a part is in no link any more; nor
        // is a ridge left alone in its link.
        let counts: Vec<usize> = parts.iter().map(Vec::len).collect();
        let mut all = RidgeSet::from_lines(parts.into_iter().flatten().collect());
        all.tidy_links();
        let mut lines = all.into_lines().into_iter();
        for (part, count) in self.parts.iter_mut().zip(counts) {
            part.ridges = RidgeSet::from_lines(lines.by_ref().take(count).collect());
        }
        Ok(())
    }

    /// A number no ridge in the project has.
    fn next_ridge_id(&self) -> u32 {
        self.parts
            .iter()
            .flat_map(|part| part.ridges.lines())
            .map(|line| line.id + 1)
            .max()
            .unwrap_or(0)
    }

    /// `base`, or `base_2`, `base_3`... whichever is free first.
    fn free_name(&self, base: &str) -> String {
        let taken = |name: &str| self.parts.iter().any(|part| part.name == name);
        if !taken(base) && check_part_name(base).is_ok() {
            return base.to_string();
        }
        (2..)
            .map(|i| format!("{base}_{i}"))
            .find(|name| !taken(name))
            .expect("some number is free")
    }

    /// Fail unless `name` can be given to the part at `part` (or to a new
    /// part, for `None`).
    fn check_new_name(&self, name: &str, part: Option<usize>) -> Result<(), Error> {
        check_part_name(name)?;
        if let Some(other) = self.parts.iter().position(|p| p.name == name)
            && Some(other) != part
        {
            return Err(Error::InvalidInput(format!(
                "another part is already named '{name}'"
            )));
        }
        Ok(())
    }

    fn check_names(&self) -> Result<(), Error> {
        for (i, part) in self.parts.iter().enumerate() {
            check_part_name(&part.name)?;
            if self.parts[..i].iter().any(|p| p.name == part.name) {
                return Err(Error::Format(format!(
                    "two parts are named '{}'",
                    part.name
                )));
            }
        }
        let mut ids: Vec<u32> = self
            .parts
            .iter()
            .flat_map(|part| part.ridges.lines().iter().map(|line| line.id))
            .collect();
        ids.sort_unstable();
        if let Some(pair) = ids.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(Error::Format(format!(
                "two ridges have the number {}",
                pair[0]
            )));
        }
        Ok(())
    }
}

/// Where a point lies, to tell whether two points lie at the same place:
/// its coordinates, a zero without its sign.
type Place = [u64; 3];

/// A border edge of a part: the part, and the two ends as its own points.
type BorderEdge = (u32, [u32; 2]);

fn place(p: Vec3) -> Place {
    p.map(|x| (x + 0.0).to_bits())
}

/// For every point of every placed part, whether parts are joined at it
/// (ADR 0018, 1): whether it is an end of a border edge of its part, an
/// edge with one triangle of the part, whose two ends lie at the same
/// places as those of a border edge of another part. `bounds` has the
/// border edges of every part, marked so. No tolerance is used. Where two points of one part at one place are ends of such
/// edges, joining would make them one point and so change the part:
/// nothing is joined at that place.
fn points_to_join(placed: &[TriMesh], bounds: &[Vec<(Edge, bool)>]) -> Vec<Vec<bool>> {
    let mut join: Vec<Vec<bool>> = placed
        .iter()
        .map(|mesh| vec![false; mesh.points.len()])
        .collect();
    if placed.len() < 2 {
        return join;
    }
    // The border edges at every pair of places, with their parts.
    let mut borders: BTreeMap<(Place, Place), Vec<BorderEdge>> = BTreeMap::new();
    for (part, mesh) in placed.iter().enumerate() {
        for &((a, b), border) in &bounds[part] {
            if !border {
                continue;
            }
            let ends = [a, b].map(|v| (place(mesh.points[v as usize]), v));
            let [low, high] = if ends[0].0 <= ends[1].0 {
                ends
            } else {
                [ends[1], ends[0]]
            };
            if low.0 != high.0 {
                borders
                    .entry((low.0, high.0))
                    .or_default()
                    .push((part as u32, [low.1, high.1]));
            }
        }
    }
    let of_two_parts = |edges: &[BorderEdge]| edges.iter().any(|edge| edge.0 != edges[0].0);
    borders.retain(|_, edges| of_two_parts(edges));
    // The places at which a part has two points on such edges.
    let mut at_place: BTreeMap<Place, BTreeSet<(u32, u32)>> = BTreeMap::new();
    for (places, edges) in &borders {
        for &(part, ends) in edges {
            at_place
                .entry(places.0)
                .or_default()
                .insert((part, ends[0]));
            at_place
                .entry(places.1)
                .or_default()
                .insert((part, ends[1]));
        }
    }
    let twice = |place: &Place| {
        let points: Vec<&(u32, u32)> = at_place[place].iter().collect();
        points.windows(2).any(|pair| pair[0].0 == pair[1].0)
    };
    for (places, edges) in &borders {
        if twice(&places.0) || twice(&places.1) {
            continue;
        }
        for &(part, ends) in edges {
            for end in ends {
                join[part as usize][end as usize] = true;
            }
        }
    }
    join
}

/// A line along edges of the assembled surface that no single part has,
/// as the fewest pieces of which a part has each, from its start on: every
/// piece with the first part that has all its edges. `None` if no part has
/// an edge between two points that follow each other.
fn runs_by_part(assembly: &Assembly, points: &[u32]) -> Option<Vec<(usize, Vec<u32>)>> {
    let mut runs: Vec<(Vec<usize>, Vec<u32>)> = Vec::new();
    for w in points.windows(2) {
        let here = assembly.parts_of_edge(w[0], w[1]);
        if here.is_empty() {
            return None;
        }
        if let Some((parts, run)) = runs.last_mut() {
            let both: Vec<usize> = parts.iter().copied().filter(|p| here.contains(p)).collect();
            if !both.is_empty() {
                *parts = both;
                run.push(w[1]);
                continue;
            }
        }
        runs.push((here, vec![w[0], w[1]]));
    }
    // A loop cut elsewhere still passes its start in one piece.
    if runs.len() > 2 && points.first() == points.last() {
        let (last, first) = (runs.len() - 1, &runs[0]);
        let both: Vec<usize> = runs[last]
            .0
            .iter()
            .copied()
            .filter(|p| first.0.contains(p))
            .collect();
        if !both.is_empty() {
            let (_, mut run) = runs.pop().unwrap();
            run.extend_from_slice(&runs[0].1[1..]);
            runs[0] = (both, run);
        }
    }
    Some(
        runs.into_iter()
            .map(|(parts, run)| (parts[0], run))
            .collect(),
    )
}

/// The name that `name` is a numbered copy of: `fin` for `fin_3`, and
/// `name` itself if it ends in no number.
fn numbered_from(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((base, number))
            if !base.is_empty()
                && !number.is_empty()
                && number.bytes().all(|b| b.is_ascii_digit()) =>
        {
            base
        }
        _ => name,
    }
}

/// `x` rounded to two significant digits.
fn round_to_two_digits(x: f64) -> f64 {
    let unit = 10f64.powf(x.abs().log10().floor() - 1.0);
    (x / unit).round() * unit
}

/// A part name is not empty, not a number (numbers refer to parts by
/// position) and has no comma, quote or space at either end.
fn check_part_name(name: &str) -> Result<(), Error> {
    if name.is_empty() || name.parse::<usize>().is_ok() || name.contains([',', '"']) {
        return Err(Error::InvalidInput(format!(
            "'{name}' cannot be a part name: a name is not empty, not a number, \
             and has no comma or quote"
        )));
    }
    if name.trim() != name {
        return Err(Error::InvalidInput(format!(
            "the part name '{name}' starts or ends with a space"
        )));
    }
    Ok(())
}

fn is_default_joining(joining: &Joining) -> bool {
    *joining == Joining::default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ridge::RidgeOptions;
    use crate::testutil::cube;

    fn two_boxes() -> (Project, Vec<PartSurface>) {
        let mut project = Project::new();
        let mut surfaces = Vec::new();
        for (min, max) in [([0.0; 3], [1.0; 3]), ([-5.0; 3], [5.0; 3])] {
            let source = Source::Box { min, max };
            let surface = source.surface().unwrap();
            let ridges = RidgeSet::detect(&surface.mesh, &RidgeOptions::default());
            project.add(None, source, &surface.mesh, ridges).unwrap();
            surfaces.push(surface);
        }
        (project, surfaces)
    }

    /// The triangles of `mesh` that `keep` chooses, as a surface of its
    /// own with its own points.
    fn cut_out(mesh: &TriMesh, keep: impl Fn([Vec3; 3]) -> bool) -> TriMesh {
        let mut out = TriMesh::default();
        let mut number: BTreeMap<u32, u32> = BTreeMap::new();
        for (t, triangle) in mesh.triangles.iter().enumerate() {
            if keep(mesh.corners(t)) {
                out.triangles.push(triangle.map(|v| {
                    *number.entry(v).or_insert_with(|| {
                        out.points.push(mesh.points[v as usize]);
                        out.points.len() as u32 - 1
                    })
                }));
            }
        }
        out
    }

    /// A project of the given surfaces as parts, each with the ridges
    /// found on it.
    fn project_of(meshes: Vec<TriMesh>) -> (Project, Vec<PartSurface>) {
        let mut project = Project::new();
        let mut surfaces = Vec::new();
        for (id, mesh) in meshes.into_iter().enumerate() {
            let source = Source::Imported {
                id: id as u32,
                from: format!("part{id}.stl").into(),
            };
            let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
            project.add(None, source, &mesh, ridges).unwrap();
            surfaces.push(PartSurface::from(mesh));
        }
        (project, surfaces)
    }

    /// A unit cube as two parts: all but its top, and its top.
    fn pot_and_lid() -> (Project, Vec<PartSurface>) {
        let cube = box_surface([0.0; 3], [1.0; 3]).unwrap();
        let on_top = |corners: [Vec3; 3]| corners.iter().all(|p| p[2] == 1.0);
        project_of(vec![
            cut_out(&cube, |corners| !on_top(corners)),
            cut_out(&cube, on_top),
        ])
    }

    // ADR 0018, 1 and 2: parts whose border edges lie on each other are
    // joined there, and stay parts: the surface closes, the joined edges
    // bound the patches, and every patch lies on one part.
    #[test]
    fn parts_are_joined_where_their_border_edges_lie_on_each_other() {
        let (project, surfaces) = pot_and_lid();
        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.mesh.points.len(), 8);
        assert_eq!(assembly.mesh.triangles.len(), 12);
        assert_eq!(assembly.seams.len(), 4);
        let report = crate::report::inspect_surface(&assembly.mesh, 30.0);
        assert!(report.topology.watertight, "{:?}", report.topology);
        // The points of the lid are points of the pot too: the pot is the
        // first part they belong to.
        for (own, &point) in assembly.points[1].iter().enumerate() {
            assert_eq!(assembly.part_of_point(point), Some(0));
            assert_eq!(assembly.own_point(1, point), Some(own as u32));
            let p = assembly.mesh.points[point as usize];
            assert_eq!(p, surfaces[1].mesh.points[own]);
            let in_pot = assembly.own_point(0, point).unwrap();
            assert_eq!(p, surfaces[0].mesh.points[in_pot as usize]);
        }
        assert_eq!(assembly.part_mesh(1), surfaces[1].mesh);
        assert_eq!(assembly.part_mesh(0), surfaces[0].mesh);
        for &(a, b) in &assembly.seams {
            assert_eq!(assembly.parts_of_edge(a, b), [0, 1]);
        }
        // Both parts have ridges along the joined edges: those of the
        // first stay.
        assert_eq!(project.parts[0].ridges.len(), 12);
        assert_eq!(project.parts[1].ridges.len(), 4);
        assembly.ridges.check(&assembly.mesh).unwrap();
        assert_eq!(assembly.ridges.len(), 12);
        let graph = assembly.graph(&assembly.ridges);
        assert_eq!(graph.patches.len(), 6);
        assert!(graph.ridges.iter().all(|ridge| ridge.patches.len() == 2));
        let lid = assembly.patch_of_key(&graph, 1, 0).unwrap();
        assert_eq!(assembly.patch_key(&graph, lid), Some((1, 0)));
        assert_eq!(graph.patches[lid].triangles.len(), 2);
    }

    // ADR 0019: the border edges of a part that has ridges always have
    // one. Where the parts have none there, as along edges that were
    // joined in a flat face and that detection on the whole shape does not
    // find, they are added, and removing leaves them. A part without any
    // ridge is left as it is.
    #[test]
    fn the_borders_of_parts_get_the_ridges_they_lack() {
        let (mut project, surfaces) = pot_and_lid();
        // The pot keeps its ridges but for those along its border.
        let lines = project.parts[0].ridges.clone().into_lines();
        let rim = |line: &RidgeLine| {
            let points = &surfaces[0].mesh.points;
            line.points.iter().all(|&v| points[v as usize][2] == 1.0)
        };
        let kept: Vec<RidgeLine> = lines.into_iter().filter(|line| !rim(line)).collect();
        assert_eq!(kept.len(), 8);
        project.parts[0].ridges = RidgeSet::from_lines(kept);
        project.parts[1].ridges = RidgeSet::default();
        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.bounds, assembly.seams);
        // The four sides of the lid, split at its corners, are added.
        assert_eq!(assembly.ridges.len(), 12);
        assembly.ridges.check(&assembly.mesh).unwrap();
        let graph = assembly.graph(&assembly.ridges);
        assert_eq!(graph.patches.len(), 6);
        assert!(graph.ridges.iter().all(|ridge| ridge.patches.len() == 2));
        // They are kept with the first part, and stay when removed.
        let mut ridges = assembly.ridges.clone();
        let all: Vec<usize> = (0..ridges.len()).collect();
        assert_eq!(
            ridges.remove(&assembly.mesh, &all, 0.0, &assembly.bounds),
            4
        );
        assert_eq!(ridges.len(), 4);
        project.take_ridges(&assembly, &ridges).unwrap();
        assert_eq!(project.parts[0].ridges.len(), 4);
        assert!(project.parts[1].ridges.is_empty());
        let again = project.assemble(&surfaces);
        assert_eq!(again.ridges, ridges);
        assert_eq!(again.bounds, assembly.bounds);

        // Parts without any ridge get none: ridges are not made for a
        // surface that was only opened. The joined edges bound the patches
        // all the same.
        for part in &mut project.parts {
            part.ridges = RidgeSet::default();
        }
        let bare = project.assemble(&surfaces);
        assert!(bare.bounds.is_empty() && bare.ridges.is_empty());
        assert_eq!(bare.seams.len(), 4);
        assert_eq!(bare.graph(&bare.ridges).patches.len(), 2);
        assert_eq!(bare.ridges.graph(&bare.mesh).patches.len(), 1);
        // A closed part has no such edges.
        let (project, surfaces) = two_boxes();
        assert!(project.assemble(&surfaces).bounds.is_empty());
    }

    // ADR 0018, 3: a ridge is kept by the first part that has all its
    // edges, and what is handed back is what is assembled again.
    #[test]
    fn ridges_along_joined_edges_go_to_the_first_part() {
        let (mut project, surfaces) = pot_and_lid();
        let assembly = project.assemble(&surfaces);
        let ridges = assembly.ridges.clone();
        project.take_ridges(&assembly, &ridges).unwrap();
        assert_eq!(project.parts[0].ridges.len(), 12);
        assert!(project.parts[1].ridges.is_empty());
        project.check_ridges(&surfaces).unwrap();
        let again = project.assemble(&surfaces);
        assert_eq!(again, assembly);
        // With the lid first in the list, it keeps them.
        project.parts.swap(0, 1);
        let surfaces = [surfaces[1].clone(), surfaces[0].clone()];
        let assembly = project.assemble(&surfaces);
        let ridges = assembly.ridges.clone();
        project.take_ridges(&assembly, &ridges).unwrap();
        assert_eq!(project.parts[0].ridges.len(), 4);
        assert_eq!(project.parts[1].ridges.len(), 8);
        project.check_ridges(&surfaces).unwrap();
    }

    // ADR 0018, 3: a ridge that runs from one part into another is cut
    // where it leaves the part. (The joined edges have ridges, at which a
    // line that is drawn ends; this is for ridges that come otherwise.)
    #[test]
    fn a_ridge_across_a_joined_edge_is_cut_there() {
        // A strip of three squares along x, the middle one a part of its
        // own; their diagonals make one line from end to end.
        let square = |x: f64, turned: bool| TriMesh {
            points: vec![
                [x, 0.0, 0.0],
                [x + 1.0, 0.0, 0.0],
                [x + 1.0, 1.0, 0.0],
                [x, 1.0, 0.0],
            ],
            triangles: if turned {
                vec![[0, 1, 3], [1, 2, 3]]
            } else {
                vec![[0, 1, 2], [0, 2, 3]]
            },
        };
        let mut ends = square(0.0, false);
        let far = square(2.0, false);
        ends.points.extend(&far.points);
        ends.triangles
            .extend(far.triangles.iter().map(|t| t.map(|v| v + 4)));
        let (mut project, surfaces) = project_of(vec![ends, square(1.0, true)]);
        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.mesh.points.len(), 8);
        assert_eq!(assembly.seams.len(), 2);
        // The outline of the strip, cut where the joined edges meet it, and
        // the two joined edges.
        assert_eq!(assembly.ridges.len(), 10);
        let at = |x: f64, y: f64| {
            let point = assembly.mesh.points.iter().position(|&p| p == [x, y, 0.0]);
            point.unwrap() as u32
        };
        let mut lines = assembly.ridges.clone().into_lines();
        let id = lines.iter().map(|line| line.id).max().unwrap() + 1;
        let across = RidgeLine {
            id,
            points: vec![at(0.0, 0.0), at(1.0, 1.0), at(2.0, 0.0), at(3.0, 1.0)],
            ..lines[0].clone()
        };
        lines.push(across);
        project
            .take_ridges(&assembly, &RidgeSet::from_lines(lines))
            .unwrap();
        project.check_ridges(&surfaces).unwrap();
        // Three ridges: two on the first part, one on the middle one. The
        // first piece keeps the number.
        let on = |part: usize, id: u32| -> usize {
            let lines = project.parts[part].ridges.lines();
            lines
                .iter()
                .find(|line| line.id == id)
                .unwrap()
                .points
                .len()
        };
        assert_eq!((on(0, id), on(1, id + 1), on(0, id + 2)), (2, 2, 2));
        let again = project.assemble(&surfaces);
        again.ridges.check(&again.mesh).unwrap();
        assert_eq!(again.ridges.len(), 13);
        let mut handed = project.clone();
        handed.take_ridges(&again, &again.ridges).unwrap();
        assert_eq!(handed, project);
    }

    // ADR 0018, 1: a part mirrored onto itself is joined along the plane,
    // where the coordinate is a zero of either sign.
    #[test]
    fn a_part_and_its_mirror_image_are_joined() {
        let cube = box_surface([0.0; 3], [1.0; 3]).unwrap();
        let (mut project, mut surfaces) =
            project_of(vec![cut_out(&cube, |c| !c.iter().all(|p| p[0] == 0.0))]);
        let copy = project.duplicate(0, None).unwrap();
        surfaces.push(surfaces[0].clone());
        project
            .set_transform(
                copy,
                Transform {
                    scale: [-1.0, 1.0, 1.0],
                    ..Transform::IDENTITY
                },
            )
            .unwrap();
        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.seams.len(), 4);
        assert_eq!(assembly.mesh.points.len(), 12);
        let report = crate::report::inspect_surface(&assembly.mesh, 30.0);
        assert!(report.topology.watertight, "{:?}", report.topology);
        assert_eq!(report.topology.misoriented_edges, 0);
        assembly.ridges.check(&assembly.mesh).unwrap();
    }

    // ADR 0018, 1 and 4: parts that touch in points only, or whose border
    // edges do not lie on each other exactly, stay apart.
    #[test]
    fn parts_that_only_touch_stay_apart() {
        let (mut project, surfaces) = pot_and_lid();
        let lift = |z: f64| Transform {
            translate: [0.0, 0.0, z],
            ..Transform::IDENTITY
        };
        project.set_transform(1, lift(1e-9)).unwrap();
        let assembly = project.assemble(&surfaces);
        assert!(assembly.seams.is_empty());
        assert_eq!(assembly.mesh.points.len(), 12);
        assert_eq!(assembly.ridges.len(), 16);
        // Turned by a right angle about a corner, the lid touches the pot
        // along one edge only.
        project
            .set_transform(
                1,
                Transform {
                    rotate: [0.0, 0.0, 90.0],
                    ..Transform::IDENTITY
                },
            )
            .unwrap();
        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.seams.len(), 1);
        assert_eq!(assembly.mesh.points.len(), 10);
    }

    // ADR 0018, 1: where a part has two points at one place on such
    // edges, joining would make them one point of the part: nothing is
    // joined there.
    #[test]
    fn nothing_is_joined_where_a_part_has_two_points_at_one_place() {
        let square = |x: f64| TriMesh {
            points: vec![
                [x, 0.0, 0.0],
                [x + 1.0, 0.0, 0.0],
                [x + 1.0, 1.0, 0.0],
                [x, 1.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        };
        // Two sheets on each other, with points of their own.
        let mut twice = square(0.0);
        twice.points.extend(square(0.0).points);
        twice.triangles.extend([[4, 6, 5], [4, 7, 6]]);
        let (project, surfaces) = project_of(vec![twice, square(1.0)]);
        let assembly = project.assemble(&surfaces);
        assert!(assembly.seams.is_empty());
        assert_eq!(assembly.mesh.points.len(), 12);
        // One sheet alone is joined.
        let (project, surfaces) = project_of(vec![square(0.0), square(1.0)]);
        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.seams.len(), 1);
        assert_eq!(assembly.mesh.points.len(), 6);
    }

    // A line scored into a face of a box: the box keeps its points, its
    // ridges and its settings, a ridge the line crosses passes the point
    // made on it, and the points of the line are joined by edges.
    #[test]
    fn a_line_is_scored_into_a_part() {
        use crate::score::{self, Sight, score};
        let whole = box_surface([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();
        let (mut project, mut surfaces) = project_of(vec![whole]);
        let before = surfaces[0].mesh.clone();
        let top = |mesh: &TriMesh, t: usize| mesh.corners(t).iter().all(|p| p[2] == 1.0);
        let face = (0..before.triangles.len())
            .find(|&t| top(&before, t))
            .unwrap() as u32;
        project.parts[0].patch_methods = vec![PatchSetting {
            triangle: face,
            method: PatchMethod::StructuredQuads,
        }];
        // From a point of the top face to the middle of an edge of the
        // box, seen from above.
        let edge = (project.parts[0].ridges.lines().iter())
            .map(|line| (line.points[0], line.points[1]))
            .find(|&(a, b)| {
                let (p, q) = (before.points[a as usize], before.points[b as usize]);
                p[2] == 1.0 && q[2] == 1.0 && p[1] == 1.0 && q[1] == 1.0
            })
            .unwrap();
        let places = [
            score::Place::Face(face, {
                let [a, b, c] = before.corners(face as usize);
                [0, 1, 2].map(|k| (a[k] + b[k] + c[k]) / 3.0)
            }),
            score::Place::Edge(edge.0, edge.1, 0.5),
        ];
        let sight = Sight::Along([0.0, 0.0, -1.0]);
        let (scored, line) = project
            .score_part(0, &surfaces[0], |mesh| score(mesh, &places, sight))
            .unwrap();
        let line = line.lines[0].clone();
        surfaces[0] = scored.expect("the line splits triangles");
        project.check_ridges(&surfaces).unwrap();
        let mesh = &surfaces[0].mesh;
        assert_eq!(mesh.points[..before.points.len()], before.points[..]);
        assert_eq!(project.parts[0].geometry, GeometrySize::of(mesh));
        assert!(matches!(project.parts[0].source, Source::Imported { .. }));
        assert_eq!(project.parts[0].ridges.len(), 12);
        let end = *line.last().unwrap();
        assert_eq!(mesh.points[end as usize], [0.5, 1.0, 1.0]);
        let split = (project.parts[0].ridges.lines().iter())
            .find(|ridge| ridge.points.contains(&end))
            .expect("a ridge passes the point made on it");
        assert_eq!(split.points.len(), 3);
        assert!(top(
            mesh,
            project.parts[0].patch_methods[0].triangle as usize
        ));
        // The same line again runs along the edges that are there now.
        let again = [score::Place::Point(line[0]), score::Place::Point(end)];
        let (same, along) = project
            .score_part(0, &surfaces[0], |mesh| score(mesh, &again, sight))
            .unwrap();
        assert!(same.is_none());
        assert_eq!(along.lines[0], line);
        // The patch is one still, with its setting.
        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.graph(&assembly.ridges).patches.len(), 6);
    }

    // A part cut at a plane and closed there: the ridges are left as far
    // as their edges are, with their numbers, the border the cut leaves
    // gets ridges, and the face that closes it is a part joined to it.
    #[test]
    fn a_part_is_cut_at_a_plane_and_closed() {
        let whole = box_surface([-1.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();
        let (mut project, mut surfaces) = project_of(vec![whole]);
        assert_eq!(project.parts[0].ridges.len(), 12);
        // A setting on a face that stays (x = 1) and on one that goes.
        let face = |x: f64| {
            let mesh = &surfaces[0].mesh;
            let on = |t: usize| mesh.corners(t).iter().all(|p| p[0] == x);
            (0..mesh.triangles.len()).find(|&t| on(t)).unwrap() as u32
        };
        project.parts[0].patch_methods = [face(1.0), face(-1.0)]
            .map(|triangle| PatchSetting {
                triangle,
                method: PatchMethod::Keep,
            })
            .to_vec();
        let plane = Cut {
            axis: 0,
            at: 0.0,
            keep_above: true,
            within: 0.0,
        };
        let CutPart::Cut(left, _) = project.cut_part(0, &surfaces[0], &plane).unwrap() else {
            panic!("the box is cut");
        };
        surfaces[0] = left;
        project.check_ridges(&surfaces).unwrap();
        // The four edges at x = 1, and the four along x, now shorter.
        let lines = project.parts[0].ridges.lines();
        assert_eq!(lines.len(), 8);
        assert!(lines.iter().all(|line| line.id < 12));
        let mesh = &surfaces[0].mesh;
        assert!(mesh.points.iter().all(|p| p[0] >= 0.0));
        assert_eq!(project.parts[0].patch_methods.len(), 1);
        let kept = project.parts[0].patch_methods[0].triangle as usize;
        assert!(mesh.corners(kept).iter().all(|p| p[0] == 1.0));

        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.ridges.len(), 12);
        let found = crate::cap::borders(&assembly.mesh);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].plane, Some((0, 0.0)));
        let closed = project
            .close_borders(&surfaces, &assembly, &[&found[0]], Some("symmetry"))
            .unwrap();
        assert!(closed.turned.is_empty());
        assert_eq!(project.parts[closed.cap].name, "symmetry");
        surfaces.push(closed.surface);
        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.seams.len(), 8);
        let report = crate::report::inspect_surface(&assembly.mesh, 30.0);
        assert!(report.topology.watertight, "{:?}", report.topology);
        assert_eq!(report.topology.misoriented_edges, 0);
        let graph = assembly.graph(&assembly.ridges);
        assert_eq!(graph.patches.len(), 6);
        assert_eq!(assembly.ridges.len(), 12);
        assert!(graph.ridges.iter().all(|ridge| ridge.patches.len() == 2));

        // A plane beside the part leaves all of it, or nothing.
        let beside = |at: f64| Cut { at, ..plane };
        let all = project.cut_part(0, &surfaces[0], &beside(-3.0)).unwrap();
        assert_eq!(all, CutPart::Untouched);
        let none = project.cut_part(0, &surfaces[0], &beside(3.0)).unwrap();
        assert_eq!(none, CutPart::Gone);
    }

    // Cut and closed at a plane, and then at another across it: the faces
    // that closed the first border are cut with the parts they are joined
    // to, and stay joined to them; the second border runs over the parts
    // and those faces, and is closed like the first.
    #[test]
    fn parts_are_cut_and_closed_at_two_planes() {
        let mut project = Project::new();
        let mut surfaces: Vec<PartSurface> = Vec::new();
        for source in [
            Source::Box {
                min: [-3.0; 3],
                max: [3.0; 3],
            },
            Source::Sphere {
                center: [0.1, 0.2, 0.0],
                radius: 1.0,
                subdivisions: 2,
            },
        ] {
            let surface = source.surface().unwrap();
            project
                .add(None, source, &surface.mesh, RidgeSet::default())
                .unwrap();
            surfaces.push(surface);
        }
        for (axis, at) in [(0, 0.25), (1, 0.125)] {
            let plane = Cut {
                axis,
                at,
                keep_above: true,
                within: 0.0,
            };
            for part in (0..project.parts.len()).rev() {
                match project.cut_part(part, &surfaces[part], &plane).unwrap() {
                    CutPart::Cut(left, _) => surfaces[part] = left,
                    other => panic!("every part is cut: {other:?}"),
                }
            }
            let assembly = project.assemble(&surfaces);
            let found = crate::cap::borders(&assembly.mesh);
            assert!(found.iter().all(|b| b.plane == Some((axis, at))));
            let found: Vec<&Border> = found.iter().collect();
            let closed = project
                .close_borders(&surfaces, &assembly, &found, None)
                .unwrap();
            for (part, surface) in closed.turned {
                surfaces[part] = surface;
            }
            surfaces.push(closed.surface);
            let assembly = project.assemble(&surfaces);
            let report = crate::report::inspect_surface(&assembly.mesh, 30.0);
            assert!(report.topology.watertight, "{:?}", report.topology);
            assert_eq!(report.topology.misoriented_edges, 0);
        }
        assert_eq!(project.parts.len(), 4);
        // A quarter of the box, less a quarter of the sphere about.
        let assembly = project.assemble(&surfaces);
        let volume: f64 = (0..assembly.mesh.triangles.len())
            .map(|t| {
                let [a, b, c] = assembly.mesh.corners(t);
                crate::math::dot(a, crate::math::cross(b, c)) / 6.0
            })
            .sum();
        let quarter = 2.75 * 2.875 * 6.0;
        assert!(
            volume.abs() < quarter && volume.abs() > quarter - 2.0,
            "{volume}"
        );
    }

    // A body inside an outer boundary, both turned to their own outside,
    // and the body moved by its transform: cut and closed, the body is
    // kept where it is placed and turned over, so that all faces one way.
    #[test]
    fn a_body_inside_a_boundary_is_turned_over_when_closed() {
        let outer = Source::Box {
            min: [-2.0; 3],
            max: [2.0; 3],
        };
        let body = box_surface([9.0, -0.5, -0.5], [11.0, 0.5, 0.5]).unwrap();
        let mut project = Project::new();
        let mut surfaces = vec![outer.surface().unwrap()];
        let ridges = RidgeSet::detect(&surfaces[0].mesh, &RidgeOptions::default());
        project.add(None, outer, &surfaces[0].mesh, ridges).unwrap();
        let source = Source::Imported {
            id: 0,
            from: "body.stl".into(),
        };
        let ridges = RidgeSet::detect(&body, &RidgeOptions::default());
        let at = project.add(Some("body"), source, &body, ridges).unwrap();
        surfaces.push(PartSurface::from(body));
        let back = Transform {
            translate: [-10.0, 0.0, 0.0],
            ..Transform::IDENTITY
        };
        project.set_transform(at, back).unwrap();
        let plane = Cut {
            axis: 0,
            at: 0.0,
            keep_above: false,
            within: 0.0,
        };
        for (part, surface) in surfaces.iter_mut().enumerate() {
            let CutPart::Cut(left, _) = project.cut_part(part, surface, &plane).unwrap() else {
                panic!("both parts are cut");
            };
            *surface = left;
        }
        // The box is a surface now, and the body lies where it was placed.
        assert!(matches!(project.parts[0].source, Source::Imported { .. }));
        assert!(project.parts[1].transform.is_identity());
        assert!(
            surfaces[1]
                .mesh
                .points
                .iter()
                .all(|p| (-1.0..=0.0).contains(&p[0]))
        );
        let assembly = project.assemble(&surfaces);
        let found = crate::cap::borders(&assembly.mesh);
        let all: Vec<&Border> = found.iter().collect();
        assert_eq!(all.len(), 2);
        let closed = project
            .close_borders(&surfaces, &assembly, &all, None)
            .unwrap();
        assert_eq!(project.parts[closed.cap].name, "cap");
        let turned: Vec<usize> = closed.turned.iter().map(|(part, _)| *part).collect();
        assert_eq!(turned, [1]);
        for (part, surface) in closed.turned {
            surfaces[part] = surface;
        }
        surfaces.push(closed.surface);
        project.check_ridges(&surfaces).unwrap();
        let assembly = project.assemble(&surfaces);
        let report = crate::report::inspect_surface(&assembly.mesh, 30.0);
        assert!(report.topology.watertight, "{:?}", report.topology);
        assert_eq!(report.topology.misoriented_edges, 0);
    }

    #[test]
    fn json_round_trip_reproduces_the_project() {
        let (mut project, _) = two_boxes();
        project.segment_size = Some(0.25);
        project.parts[1].visible = false;
        project.parts[1].opacity = 0.25;
        let text = project.to_json();
        assert_eq!(Project::from_json(&text).unwrap(), project);
        assert!(text.contains("\"name\": \"box_2\""), "{text}");
        assert!(text.contains("\"visible\": false"));
        assert!(text.contains("\"opacity\": 0.25"));
        assert_eq!(text.matches("opacity").count(), 1);
        assert!(text.contains("\"min\": [-5.0, -5.0, -5.0]"), "{text}");
    }

    #[test]
    fn ridge_numbers_are_unique_in_the_project() {
        let (project, _) = two_boxes();
        let ids: Vec<u32> = project
            .parts
            .iter()
            .flat_map(|part| part.ridges.lines().iter().map(|line| line.id))
            .collect();
        assert_eq!(ids, (0..24).collect::<Vec<u32>>());
    }

    #[test]
    fn assembling_and_taking_back_ridges_changes_nothing() {
        let (mut project, surfaces) = two_boxes();
        let before = project.clone();
        let assembly = project.assemble(&surfaces);
        assert_eq!(assembly.mesh.points.len(), 16);
        assert_eq!(assembly.mesh.triangles.len(), 24);
        assert_eq!(assembly.part_of_point(9), Some(1));
        assert_eq!(assembly.part_of_triangle(11), Some(0));
        assembly.ridges.check(&assembly.mesh).unwrap();
        let ridges = assembly.ridges.clone();
        project.take_ridges(&assembly, &ridges).unwrap();
        assert_eq!(project, before);
    }

    #[test]
    fn a_part_with_a_mesh_size_of_its_own_sizes_its_ridges_and_faces() {
        let (mut project, surfaces) = two_boxes();
        assert_eq!(project.parts[1].source.suggested_mesh_size(), Some(0.67));
        project.set_mesh_size(1, Some(2.0)).unwrap();
        assert!(project.set_mesh_size(1, Some(-1.0)).is_err());
        let assembly = project.assemble(&surfaces);
        let sizes = assembly.ridge_sizes(&assembly.ridges, 0.1);
        assert_eq!(&sizes[..12], &[0.1; 12]);
        assert_eq!(&sizes[12..], &[2.0; 12]);
        let graph = assembly.ridges.graph(&assembly.mesh);
        let max = assembly.patch_max_sizes(&graph, 0.3);
        assert_eq!(max.iter().filter(|&&size| size == 2.0).count(), 6);
        assert_eq!(max.iter().filter(|&&size| size == 0.3).count(), 6);
        let text = project.to_json();
        assert!(text.contains("\"mesh_size\": 2.0"), "{text}");
        assert_eq!(Project::from_json(&text).unwrap(), project);
    }

    // The quadrilaterals of a part's file come into the assembly with its
    // points and triangles, and turn over with them in a mirror.
    #[test]
    fn quadrilaterals_of_a_part_are_assembled_with_it() {
        let (mut project, mut surfaces) = two_boxes();
        // Two triangles of the first box make a quadrilateral.
        let [a, b, c] = surfaces[1].mesh.triangles[0];
        let [_, _, d] = surfaces[1].mesh.triangles[1];
        surfaces[1].quads = Quads {
            corners: vec![[a, b, c, d]],
            triangles: vec![[0, 1]],
        };
        let assembly = project.assemble(&surfaces);
        let (points, triangles) = (assembly.points[1][0], assembly.triangles[1].start as u32);
        assert_eq!(assembly.quads.corners, [[a, b, c, d].map(|v| v + points)]);
        assert_eq!(assembly.quads.triangles, [[triangles, triangles + 1]]);
        project
            .set_transform(
                1,
                Transform {
                    scale: [-1.0, 1.0, 1.0],
                    ..Transform::IDENTITY
                },
            )
            .unwrap();
        let mirrored = project.assemble(&surfaces);
        assert_eq!(mirrored.quads.corners, [[d, c, b, a].map(|v| v + points)]);
    }

    #[test]
    fn messages_name_a_patch_with_its_part() {
        let (project, surfaces) = two_boxes();
        let assembly = project.assemble(&surfaces);
        let graph = assembly.ridges.graph(&assembly.mesh);
        // The first patch of each box.
        let first = format!("patch 0 of part '{}'", project.parts[0].name);
        let second = format!("patch 6 of part '{}'", project.parts[1].name);
        assert_eq!(assembly.patch_name(&graph, 0), first);
        assert_eq!(assembly.patch_name(&graph, 6), second);
        assert_eq!(assembly.patch_name(&graph, 99), "patch 99");
        // An error about patches says which, named as the caller names them.
        let error = Error::Patches(vec![
            (0, "cannot be a structured grid: why".into()),
            (6, "cannot have layers: why".into()),
        ]);
        assert_eq!(
            error.to_string(),
            "patch 0 cannot be a structured grid: why\npatch 6 cannot have layers: why"
        );
        assert_eq!(
            error.describe(|patch| assembly.patch_name(&graph, patch as usize)),
            format!("{first} cannot be a structured grid: why\n{second} cannot have layers: why")
        );
    }

    #[test]
    fn the_method_of_a_patch_is_kept_by_a_triangle_of_its_part() {
        let (mut project, surfaces) = two_boxes();
        let assembly = project.assemble(&surfaces);
        let graph = assembly.ridges.graph(&assembly.mesh);
        assert_eq!(graph.patches.len(), 12);
        // The first patch of the second box.
        let patch = 6;
        let (part, triangle) = assembly.patch_key(&graph, patch).unwrap();
        assert_eq!(part, 1);
        assert_eq!(assembly.patch_of_key(&graph, part, triangle), Some(patch));
        project
            .set_patch_method(&assembly, &graph, patch, PatchMethod::StructuredQuads)
            .unwrap();
        assert_eq!(
            project.parts[1].patch_methods,
            [PatchSetting {
                triangle,
                method: PatchMethod::StructuredQuads
            }]
        );
        let text = project.to_json();
        assert!(text.contains("\"method\": \"structured_quads\""), "{text}");
        let read = Project::from_json(&text).unwrap();
        assert_eq!(read, project);
        let assembly = read.assemble(&surfaces);
        let methods = assembly.patch_methods(&graph);
        assert_eq!(methods[patch], PatchMethod::StructuredQuads);
        assert_eq!(
            methods
                .iter()
                .filter(|&&m| m == PatchMethod::Triangles)
                .count(),
            11
        );
        // The ridges change: the setting stays with the patch of its
        // triangle. Without ridges the second box is one patch.
        let mut ridges = assembly.ridges.clone();
        let theirs: Vec<usize> = (12..24).collect();
        ridges.remove(&assembly.mesh, &theirs, 0.0, &assembly.bounds);
        let graph = ridges.graph(&assembly.mesh);
        assert_eq!(graph.patches.len(), 7);
        assert_eq!(
            assembly.patch_methods(&graph)[6],
            PatchMethod::StructuredQuads
        );
        // Back to triangles: no setting is left.
        project
            .set_patch_method(&assembly, &graph, 6, PatchMethod::Triangles)
            .unwrap();
        assert!(project.parts[1].patch_methods.is_empty());
        assert!(!project.to_json().contains("patch_methods"));
        assert!(
            project
                .set_patch_method(&assembly, &graph, 7, PatchMethod::Triangles)
                .is_err()
        );
    }

    // The boundary on a patch is named by its part, or by the name set
    // for the patch, which is kept by a triangle of its part and in the
    // file. Patches of one name are told the same name.
    #[test]
    fn the_boundary_on_a_patch_is_named_by_its_part_or_by_itself() {
        let (mut project, surfaces) = two_boxes();
        let assembly = project.assemble(&surfaces);
        let graph = assembly.ridges.graph(&assembly.mesh);
        let parts: Vec<String> = project.parts.iter().map(|part| part.name.clone()).collect();
        let names = assembly.boundary_names(&graph);
        assert!(names[..6].iter().all(|name| *name == parts[0]));
        assert!(names[6..].iter().all(|name| *name == parts[1]));
        for patch in [6, 8] {
            project
                .set_patch_boundary(&assembly, &graph, patch, Some("inlet"))
                .unwrap();
        }
        project
            .set_patch_boundary(&assembly, &graph, 7, Some("outlet-1.a"))
            .unwrap();
        assert_eq!(project.parts[1].patch_boundaries.len(), 3);
        assert!(project.parts[0].patch_boundaries.is_empty());
        let text = project.to_json();
        assert!(text.contains("\"name\": \"inlet\""), "{text}");
        let read = Project::from_json(&text).unwrap();
        assert_eq!(read, project);
        let assembly = read.assemble(&surfaces);
        let names = assembly.boundary_names(&graph);
        assert_eq!(
            names[6..],
            [
                "inlet",
                "outlet-1.a",
                "inlet",
                &parts[1],
                &parts[1],
                &parts[1]
            ]
        );
        assert!(names[..6].iter().all(|name| *name == parts[0]));
        assert_eq!(
            assembly.patch_boundaries(&graph)[5..8],
            [
                None,
                Some("inlet".to_string()),
                Some("outlet-1.a".to_string())
            ]
        );
        // The surface mesh does not depend on the names.
        assert_eq!(read.surface_recipe(), two_boxes().0.surface_recipe());
        // A name that a file would not take as it is, is refused.
        for bad in ["", "in let", "壁", "a/b"] {
            assert!(
                project
                    .set_patch_boundary(&assembly, &graph, 9, Some(bad))
                    .is_err(),
                "{bad}"
            );
        }
        // The ridges change: without them the second box is one patch,
        // named by the first of the names of its triangles.
        let mut ridges = assembly.ridges.clone();
        let theirs: Vec<usize> = (12..24).collect();
        ridges.remove(&assembly.mesh, &theirs, 0.0, &assembly.bounds);
        let merged = ridges.graph(&assembly.mesh);
        assert_eq!(merged.patches.len(), 7);
        assert!(assembly.patch_boundaries(&merged)[6].is_some());
        // Taken away: no setting is left.
        for patch in [6, 7, 8] {
            project
                .set_patch_boundary(&assembly, &graph, patch, None)
                .unwrap();
        }
        assert!(!project.to_json().contains("patch_boundaries"));
    }

    // A new ridge splits a patch: both pieces keep what was set for it.
    // Taken away again, the patch is as it was.
    #[test]
    fn the_pieces_of_a_split_patch_keep_its_settings() {
        let (mut project, surfaces) = two_boxes();
        let assembly = project.assemble(&surfaces);
        let graph = assembly.ridges.graph(&assembly.mesh);
        let layers = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 3,
        };
        project
            .set_patch_boundary(&assembly, &graph, 6, Some("inlet"))
            .unwrap();
        project
            .set_patch_layers(&assembly, &graph, 6, Some(layers))
            .unwrap();
        project
            .set_patch_method(&assembly, &graph, 6, PatchMethod::QuadDominant)
            .unwrap();
        project
            .set_patch_curved(&assembly, &graph, 6, false)
            .unwrap();
        project
            .set_patch_boundary(&assembly, &graph, 7, Some("outlet"))
            .unwrap();
        // The diagonal of the face that is patch 6: the edge its two
        // triangles share.
        let mesh = &surfaces[1].mesh;
        let (_, first) = assembly.patch_key(&graph, 6).unwrap();
        let own = project.parts[1].ridges.graph(mesh);
        let face: Vec<usize> = (0..mesh.triangles.len())
            .filter(|&t| own.triangle_patch[t] == own.triangle_patch[first as usize])
            .collect();
        assert_eq!(face.len(), 2);
        let shared: Vec<u32> = (mesh.triangles[face[0]].iter().copied())
            .filter(|v| mesh.triangles[face[1]].contains(v))
            .collect();
        assert_eq!(shared.len(), 2);
        let old = project.parts[1].ridges.clone();
        let mut ridges = old.clone();
        assert!(ridges.add(mesh, &shared));
        project.set_ridges(1, mesh, ridges).unwrap();
        let assembly = project.assemble(&surfaces);
        let graph = assembly.ridges.graph(&assembly.mesh);
        assert_eq!(graph.patches.len(), 13);
        let start = assembly.triangles[1].start;
        let pieces: Vec<usize> = (face.iter())
            .map(|&t| graph.triangle_patch[start + t] as usize)
            .collect();
        assert_ne!(pieces[0], pieces[1]);
        let names = assembly.patch_boundaries(&graph);
        let made = assembly.patch_layers(&graph);
        let methods = assembly.patch_methods(&graph);
        let curved = assembly.patch_curved(&graph);
        for &piece in &pieces {
            assert_eq!(names[piece].as_deref(), Some("inlet"));
            assert_eq!(made[piece], Some(layers));
            assert_eq!(methods[piece], PatchMethod::QuadDominant);
            assert!(!curved[piece]);
        }
        // The other patches are as they were.
        assert_eq!(names.iter().flatten().filter(|n| *n == "outlet").count(), 1);
        assert_eq!(names.iter().flatten().count(), 3);
        assert_eq!(made.iter().flatten().count(), 2);
        // The ridge is taken away: one patch again, with the setting.
        project.set_ridges(1, mesh, old).unwrap();
        let assembly = project.assemble(&surfaces);
        let graph = assembly.ridges.graph(&assembly.mesh);
        assert_eq!(graph.patches.len(), 12);
        assert_eq!(
            assembly.patch_boundaries(&graph)[6].as_deref(),
            Some("inlet")
        );
        assert_eq!(assembly.patch_layers(&graph)[6], Some(layers));
        // Set anew, the patch has one setting, as before.
        project
            .set_patch_boundary(&assembly, &graph, 6, Some("wall"))
            .unwrap();
        assert_eq!(project.parts[1].patch_boundaries.len(), 2);
    }

    #[test]
    fn a_transformed_part_is_assembled_moved_and_kept_in_the_file() {
        let (mut project, surfaces) = two_boxes();
        let before = project.assemble(&surfaces);
        let transform = Transform {
            scale: [-2.0, 1.0, 1.0],
            rotate: [0.0, 0.0, 90.0],
            translate: [0.0, 0.0, 3.0],
        };
        project.set_transform(0, transform).unwrap();
        let after = project.assemble(&surfaces);
        // The points of the part move; the other part stays.
        let range = after.points[0].clone();
        for v in range.clone() {
            let p = before.mesh.points[v as usize];
            assert_eq!(after.mesh.points[v as usize], transform.point(p));
        }
        for v in after.points[1].clone() {
            assert_eq!(
                after.mesh.points[v as usize],
                before.mesh.points[v as usize]
            );
        }
        // It mirrors, so its triangles turn over and still face out.
        let t = after.triangles[0].start;
        let [a, b, c] = before.mesh.triangles[t];
        assert_eq!(after.mesh.triangles[t], [a, c, b]);
        let volume: f64 = after.triangles[0]
            .clone()
            .map(|t| {
                let [a, b, c] = after.mesh.triangles[t].map(|v| after.mesh.points[v as usize]);
                a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                    + a[2] * (b[0] * c[1] - b[1] * c[0])
            })
            .sum();
        assert!(volume > 0.0, "the mirrored box encloses {volume}");
        // Ridges and the file keep everything.
        assert_eq!(after.ridges, before.ridges);
        let read = Project::from_json(&project.to_json()).unwrap();
        assert_eq!(read, project);
        assert!(project.to_json().contains("\"transform\""));
        let bad = Transform {
            scale: [0.0, 1.0, 1.0],
            ..Transform::IDENTITY
        };
        assert!(project.set_transform(0, bad).is_err());
        assert_eq!(project.parts[0].transform, transform);
    }

    // A mirror turns the triangles of a part over, so the patch that is on
    // the left of a ridge in the part's own surface is on its right in the
    // assembled one: the layers stay with their patch.
    #[test]
    fn layers_stay_with_their_patch_when_a_part_is_mirrored() {
        use crate::surface::{LayerSetting, RidgeLayers, RidgeSide, ridge_sides};
        let (mut project, surfaces) = two_boxes();
        let setting = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 4,
        };
        let mut layers = RidgeLayers::default();
        layers.set(RidgeSide::Left, Some(setting));
        project.parts[0].ridges.set_layers(0, layers);
        let patch_of_layers = |project: &Project| {
            let assembly = project.assemble(&surfaces);
            let graph = assembly.ridges.graph(&assembly.mesh);
            let sides = ridge_sides(&assembly.mesh, &graph);
            let line = &assembly.ridges.lines()[0];
            let side = RidgeSide::BOTH
                .into_iter()
                .find(|&side| line.layers.side(side).is_some())
                .unwrap();
            // The patch, by a triangle of the part's own surface.
            let patch = sides[0][side.index()].unwrap();
            let first = graph.patches[patch as usize].triangles[0];
            (assembly, first)
        };
        let (_, before) = patch_of_layers(&project);
        let mirror = Transform {
            scale: [-1.0, 1.0, 1.0],
            ..Transform::IDENTITY
        };
        project.set_transform(0, mirror).unwrap();
        let (assembly, after) = patch_of_layers(&project);
        assert_eq!(after, before);
        assert_eq!(
            assembly.ridges.lines()[0].layers.right,
            Some(setting),
            "the side changes in the assembled surface"
        );
        // Handed back, the part keeps them on its own side.
        let ridges = assembly.ridges.clone();
        project.take_ridges(&assembly, &ridges).unwrap();
        assert_eq!(project.parts[0].ridges.lines()[0].layers, layers);
    }

    #[test]
    fn a_duplicate_has_everything_but_new_numbers_and_names() {
        let (mut project, _) = two_boxes();
        project.parts[0].ridges.set_name(0, Some("rim")).unwrap();
        project.parts[0].mesh_size = Some(0.25);
        let copy = project.duplicate(0, None).unwrap();
        let again = project.duplicate(copy, None).unwrap();
        assert_eq!(project.parts[copy].name, "box_3");
        assert_eq!(project.parts[again].name, "box_4");
        let (original, duplicate) = (&project.parts[0], &project.parts[copy]);
        assert_eq!(duplicate.source, original.source);
        assert_eq!(duplicate.mesh_size, Some(0.25));
        assert_eq!(duplicate.ridges.len(), original.ridges.len());
        for (a, b) in original.ridges.lines().iter().zip(duplicate.ridges.lines()) {
            assert_eq!(a.points, b.points);
            assert_eq!(a.rule, b.rule);
        }
        assert_eq!(duplicate.ridges.lines()[0].name.as_deref(), Some("rim_2"));
        assert_eq!(
            project.parts[again].ridges.lines()[0].name.as_deref(),
            Some("rim_3")
        );
        // The file is still valid: names and ridge numbers are unique.
        assert!(Project::from_json(&project.to_json()).is_ok());
        assert!(project.duplicate(0, Some("box")).is_err());
        assert_eq!(project.duplicate(0, Some("fin")).unwrap(), 4);
    }

    #[test]
    fn links_are_kept_by_the_parts_and_a_duplicate_has_links_of_its_own() {
        use crate::link::LinkSame;
        let (mut project, surfaces) = two_boxes();
        let assembly = project.assemble(&surfaces);
        let mut ridges = assembly.ridges.clone();
        let of =
            |part: usize, k: usize| assembly.part_of_line(&ridges.lines()[k].points) == Some(part);
        let small: Vec<usize> = (0..ridges.len()).filter(|&k| of(0, k)).collect();
        let large = (0..ridges.len()).find(|&k| of(1, k)).unwrap();
        let mesh = &assembly.mesh;
        let inside = ridges.link(mesh, &small[..2], LinkSame::Segments).unwrap();
        let across = ridges
            .link(mesh, &[small[2], large], LinkSame::Size)
            .unwrap();
        project.take_ridges(&assembly, &ridges).unwrap();
        let again = Project::from_json(&project.to_json()).unwrap();
        let ids = |project: &Project, part: usize| -> Vec<Option<u32>> {
            let lines = project.parts[part].ridges.lines();
            lines
                .iter()
                .map(|line| line.link.map(|link| link.id))
                .collect()
        };
        assert_eq!(
            &ids(&again, 0)[..3],
            [Some(inside), Some(inside), Some(across)]
        );
        assert!(ids(&again, 1).contains(&Some(across)));
        let copy = project.duplicate(0, None).unwrap();
        // The two linked in the part are linked in the copy, by another
        // link; the one linked to the other part is in none.
        let copied = ids(&project, copy);
        assert!(copied[0].is_some_and(|id| id != inside && id != across));
        assert_eq!(copied[1], copied[0]);
        assert!(copied[2..].iter().all(Option::is_none));
    }

    #[test]
    fn parts_are_found_by_name_or_number_and_names_stay_unique() {
        let (mut project, _) = two_boxes();
        assert_eq!(project.find("box_2"), Some(1));
        assert_eq!(project.find("0"), Some(0));
        assert_eq!(project.find("2"), None);
        assert!(project.rename(0, "box_2").is_err());
        assert!(project.rename(0, "7").is_err());
        project.rename(0, "body").unwrap();
        assert_eq!(project.find("body"), Some(0));
    }

    // Layers 5.1, input 7: how the layers end is kept for a corner of a
    // patch, read back for the patch and the point of the assembled
    // surface, saved with the project, and taken away again; a point that
    // is no corner of the patch is refused.
    #[test]
    fn how_layers_end_is_kept_for_a_corner_of_a_patch() {
        let (mut project, surfaces) = two_boxes();
        let assembly = project.assemble(&surfaces);
        let graph = assembly.graph(&assembly.ridges);
        let patch = 2;
        let corner = graph
            .corners
            .iter()
            .map(|corner| corner.point)
            .find(|&point| {
                graph.patches[patch].ridges.iter().any(|&r| {
                    let points = &graph.ridges[r as usize].points;
                    points.first() == Some(&point)
                })
            })
            .unwrap();
        project
            .set_corner_end(&assembly, &graph, corner, patch, Some(true))
            .unwrap();
        let ends = project.assemble(&surfaces).corner_ends(&graph);
        assert_eq!(
            ends.into_iter().collect::<Vec<_>>(),
            [((corner, patch as u32), true)]
        );
        let text = project.to_json();
        assert!(text.contains("corner_ends"), "{text}");
        assert_eq!(Project::from_json(&text).unwrap(), project);
        // Set again, it replaces what was set.
        project
            .set_corner_end(&assembly, &graph, corner, patch, Some(false))
            .unwrap();
        let ends = project.assemble(&surfaces).corner_ends(&graph);
        assert_eq!(ends.get(&(corner, patch as u32)), Some(&false));
        project
            .set_corner_end(&assembly, &graph, corner, patch, None)
            .unwrap();
        assert!(project.parts.iter().all(|part| part.corner_ends.is_empty()));
        assert!(!project.to_json().contains("corner_ends"));
        // A point inside no corner of the patch.
        let inside = graph.patches[patch].triangles[0] as usize;
        let point = assembly.mesh.triangles[inside]
            .into_iter()
            .find(|&v| graph.corners.iter().all(|c| c.point != v));
        if let Some(point) = point {
            assert!(
                project
                    .set_corner_end(&assembly, &graph, point, patch, Some(true))
                    .is_err()
            );
        }
    }

    // Guide 6.4 is set by patch: a patch says itself whether its points go
    // onto the curved surface, or is as its part says. Setting it for the
    // part sets all its patches.
    #[test]
    fn patches_say_themselves_whether_they_are_curved() {
        let (mut project, surfaces) = two_boxes();
        let assembly = project.assemble(&surfaces);
        let graph = assembly.graph(&assembly.ridges);
        assert!(assembly.patch_curved(&graph).iter().all(|&c| !c));
        project
            .set_patch_curved(&assembly, &graph, 2, true)
            .unwrap();
        let (part, triangle) = assembly.patch_key(&graph, 2).unwrap();
        let setting = |curved| PatchCurved { triangle, curved };
        assert_eq!(project.parts[part].patch_curved, [setting(true)]);
        let curved = project.assemble(&surfaces).patch_curved(&graph);
        assert_eq!(curved.iter().filter(|&&c| c).count(), 1);
        assert!(curved[2]);
        let text = project.to_json();
        assert!(text.contains("patch_curved"), "{text}");
        assert_eq!(Project::from_json(&text).unwrap(), project);
        // As the part says: nothing is kept for the patch.
        project
            .set_patch_curved(&assembly, &graph, 2, false)
            .unwrap();
        assert!(project.parts[part].patch_curved.is_empty());
        assert!(!project.to_json().contains("patch_curved"));
        // For the part: all its patches, whatever they said.
        project
            .set_patch_curved(&assembly, &graph, 2, true)
            .unwrap();
        project.set_curved(part, true);
        assert!(project.parts[part].patch_curved.is_empty());
        project
            .set_patch_curved(&assembly, &graph, 2, false)
            .unwrap();
        assert_eq!(project.parts[part].patch_curved, [setting(false)]);
        let curved = project.assemble(&surfaces).patch_curved(&graph);
        let of_part = |patch: usize| assembly.patch_key(&graph, patch).unwrap().0 == part;
        for (patch, &curved) in curved.iter().enumerate() {
            assert_eq!(curved, of_part(patch) && patch != 2, "patch {patch}");
        }
        assert!(
            project
                .set_patch_curved(&assembly, &graph, 99, true)
                .is_err()
        );
    }

    // A part that was cut is read again from the file it came from: it is
    // whole again, as when it was imported, and keeps its name and sizes.
    // Without the file, and for a part made from its dimensions, that is
    // refused.
    #[test]
    fn a_part_is_read_again_from_its_file() {
        let path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/cases/cube.stl"
        ));
        let whole = PartSurface::read(path).unwrap();
        let mut project = Project::new();
        let source = Source::Imported {
            id: 0,
            from: path.into(),
        };
        let ridges = RidgeSet::detect(&whole.mesh, &RidgeOptions::default());
        project.add(None, source, &whole.mesh, ridges).unwrap();
        project.set_mesh_size(0, Some(0.3)).unwrap();
        let plane = Cut {
            axis: 0,
            at: 0.5,
            keep_above: true,
            within: 0.0,
        };
        let CutPart::Cut(left, _) = project.cut_part(0, &whole, &plane).unwrap() else {
            panic!("the cube is cut");
        };
        assert_ne!(left, whole);
        assert!(!project.parts[0].ridges.is_empty());
        let before = project.parts[0].source.clone();
        let back = project.restore_part(0).unwrap();
        assert_eq!(back, whole);
        let part = &project.parts[0];
        assert_ne!(part.source, before);
        assert!(matches!(&part.source, Source::Imported { from, .. } if from == path));
        assert_eq!(part.geometry, GeometrySize::of(&whole.mesh));
        assert!(part.ridges.is_empty());
        assert_eq!((part.name.as_str(), part.mesh_size), ("cube", Some(0.3)));
        project.check_ridges(&[back]).unwrap();

        project.parts[0].source = Source::Imported {
            id: 9,
            from: "nowhere/cube.stl".into(),
        };
        let before = project.clone();
        let error = project.restore_part(0).unwrap_err().to_string();
        assert!(
            error.contains("there is no file nowhere/cube.stl"),
            "{error}"
        );
        assert_eq!(project, before);
        let (mut boxes, _) = two_boxes();
        let error = boxes.restore_part(0).unwrap_err().to_string();
        assert!(error.contains("made from its dimensions"), "{error}");
    }

    // An imported surface is kept in the geometry file of the project, and
    // one that does not have the size its part recorded is reported.
    #[test]
    fn imported_surfaces_are_kept_and_checked() {
        let folder = std::env::temp_dir().join(format!("pmesh-project-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut project = Project::new();
        let surface = PartSurface::from(cube());
        let source = Source::Imported {
            id: project.next_import_id(),
            from: "cube.stl".into(),
        };
        project
            .add(None, source, &surface.mesh, RidgeSet::default())
            .unwrap();
        assert_eq!(project.parts[0].name, "cube");
        assert_eq!(project.next_import_id(), 1);
        let path = folder.join("p.pmesh.json");
        project.write_geometry(&path, &[&surface]).unwrap();
        assert_eq!(project.surfaces(&path).unwrap(), [surface]);
        project.parts[0].geometry.triangles = 10;
        let error = project.surfaces(&path).unwrap_err().to_string();
        assert!(
            error.contains("now has 8 points and 12 triangles"),
            "{error}"
        );
        std::fs::remove_dir_all(&folder).unwrap();
    }

    // Removing faces numbers the rest again, and the ridges and settings
    // that refer to them follow.
    #[test]
    fn removed_faces_take_what_refers_to_them_away() {
        let layer = Some(crate::surface::LayerSetting {
            first_height: 0.1,
            growth: 1.2,
            layers: 3,
        });
        let mut project = Project::new();
        let surface = PartSurface::from(cube());
        let source = Source::Imported {
            id: 0,
            from: "cube.stl".into(),
        };
        let ridges = RidgeSet::detect(&surface.mesh, &RidgeOptions::default());
        project.add(None, source, &surface.mesh, ridges).unwrap();
        let mut lines = project.parts[0].ridges.clone().into_lines();
        for line in &mut lines {
            line.layers.left = layer;
            line.layers.right = layer;
        }
        project.parts[0].ridges = RidgeSet::from_lines(lines);
        project.parts[0].patch_methods = [0, 5]
            .map(|triangle| PatchSetting {
                triangle,
                method: PatchMethod::Keep,
            })
            .to_vec();
        // The bottom of the cube, triangles 0 and 1.
        let left = project.remove_faces(0, &surface, &[0, 1]).unwrap();
        assert_eq!(left.mesh.points, surface.mesh.points);
        assert_eq!(left.mesh.triangles, surface.mesh.triangles[2..]);
        let part = &project.parts[0];
        assert_eq!(part.geometry, GeometrySize::of(&left.mesh));
        assert!(matches!(part.source, Source::Imported { id: 1, .. }));
        part.ridges.check(&left.mesh).unwrap();
        // The four ridges around the bottom keep the layers on the side
        // that has a face; the others keep both.
        assert_eq!(part.ridges.len(), 12);
        let one_sided = part
            .ridges
            .lines()
            .iter()
            .filter(|line| line.layers.left.is_none() != line.layers.right.is_none())
            .count();
        assert_eq!(one_sided, 4);
        assert_eq!(part.patch_methods.len(), 1);
        assert_eq!(part.patch_methods[0].triangle, 3);

        // Of two cubes, the faces connected to the first go, with its ridges.
        let mut two = cube();
        let second = cube();
        two.points
            .extend(second.points.iter().map(|p| [p[0] + 2.0, p[1], p[2]]));
        two.triangles
            .extend(second.triangles.iter().map(|t| t.map(|v| v + 8)));
        let mut project = Project::new();
        let surface = PartSurface::from(two);
        let ridges = RidgeSet::detect(&surface.mesh, &RidgeOptions::default());
        let source = Source::Imported {
            id: 0,
            from: "two.stl".into(),
        };
        project.add(None, source, &surface.mesh, ridges).unwrap();
        let ids: Vec<u32> = project.parts[0].ridges.lines()[12..]
            .iter()
            .map(|line| line.id)
            .collect();
        let first = crate::topology::connected_faces(&surface.mesh, &[0]);
        assert_eq!(first, (0..12).collect::<Vec<u32>>());
        let left = project.remove_faces(0, &surface, &first).unwrap();
        assert_eq!(left.mesh.triangles, cube().triangles);
        let part = &project.parts[0];
        assert_eq!(
            part.ridges.lines().iter().map(|l| l.id).collect::<Vec<_>>(),
            ids
        );
        part.ridges.check(&left.mesh).unwrap();
        // Every face, or a box, cannot be removed from.
        let all: Vec<u32> = (0..12).collect();
        assert!(project.remove_faces(0, &left, &all).is_err());
        let (mut boxes, surfaces) = two_boxes();
        assert!(boxes.remove_faces(0, &surfaces[0], &[0]).is_err());
    }

    #[test]
    fn old_recipes_and_bad_files_are_rejected() {
        let recipe = r#"{"version": 2, "geometry": {"points": 8, "triangles": 12}, "ridges": []}"#;
        let error = Project::from_json(recipe).unwrap_err().to_string();
        assert!(error.contains("recipe of version 2"), "{error}");
        let twice = r#"{"version": 3, "parts": [
            {"name": "a", "source": {"sphere": {"center": [0, 0, 0], "radius": 1}},
             "geometry": {"points": 1, "triangles": 1}},
            {"name": "a", "source": {"sphere": {"center": [0, 0, 0], "radius": 2}},
             "geometry": {"points": 1, "triangles": 1}}]}"#;
        assert!(Project::from_json(twice).is_err());
    }
}
