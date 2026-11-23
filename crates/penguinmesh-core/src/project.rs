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

use crate::math::Vec3;
use crate::primitive::{SPHERE_SUBDIVISIONS, box_surface, sphere_surface};
use crate::recipe::{GeometrySize, lists_on_one_line};
use crate::ridge::{RidgeGraph, RidgeLine, RidgeReport, RidgeSet};
use crate::surface::{LayerSetting, PatchMethod, Quads, kept_ridges};
use crate::transform::Transform;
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
    /// (guide 6.4). A new part starts without; a file that does not say
    /// is of the time when parts started with it.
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
            Source::Sphere { radius, .. } => 2.0 * radius,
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
        }
    }
}

/// The surfaces of all parts side by side in one surface.
#[derive(Debug, Clone, PartialEq)]
pub struct Assembly {
    pub mesh: TriMesh,
    /// Ridges of all parts, as points of `mesh`.
    pub ridges: RidgeSet,
    /// For every part, its points and triangles in `mesh`.
    pub points: Vec<Range<u32>>,
    pub triangles: Vec<Range<usize>>,
    /// For every part, its name.
    pub names: Vec<String>,
    /// For every part, its own mesh size if it has one.
    pub mesh_sizes: Vec<Option<f64>>,
    /// For every part, whether its points go onto the curved surface.
    pub curved: Vec<bool>,
    /// For every part, how the faces of its patches are made.
    pub patch_settings: Vec<Vec<PatchSetting>>,
    /// For every part, the layers of the volume mesh on its patches.
    pub patch_layer_settings: Vec<Vec<PatchLayers>>,
    /// The quadrilaterals of the parts' files, as pairs of triangles of
    /// `mesh`.
    pub quads: Quads,
}

impl Assembly {
    /// The part a point of the assembled surface belongs to.
    pub fn part_of_point(&self, point: u32) -> Option<usize> {
        self.points.iter().position(|range| range.contains(&point))
    }

    /// The target segment length of every one of `ridges`, ridges of the
    /// assembled surface: the mesh size of its part, or `size`.
    pub fn ridge_sizes(&self, ridges: &RidgeSet, size: f64) -> Vec<f64> {
        ridges
            .lines()
            .iter()
            .map(|line| self.size_of_point(line.points[0]).unwrap_or(size))
            .collect()
    }

    /// The largest edge length in every patch of `graph`, a ridge graph of
    /// the assembled surface: the mesh size of its part, or `max_size`.
    pub fn patch_max_sizes(&self, graph: &RidgeGraph, max_size: f64) -> Vec<f64> {
        let mut sizes = vec![max_size; graph.patches.len()];
        for (t, &patch) in graph.triangle_patch.iter().enumerate() {
            if let Some(size) = self.size_of_point(self.mesh.triangles[t][0]) {
                sizes[patch as usize] = size;
            }
        }
        sizes
    }

    /// For every patch of `graph`, the ridge graph of the assembled surface,
    /// whether its points go onto the curved surface: whether its part's
    /// do (guide 6.4).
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

    /// Add to a description of `graph` the part, the key and the way of
    /// meshing of every patch.
    pub fn describe_patches(&self, graph: &RidgeGraph, report: &mut RidgeReport) {
        let methods = self.patch_methods(graph);
        let layers = self.patch_layers(graph);
        for info in &mut report.patches {
            info.method = methods[info.id];
            info.layers = layers[info.id];
            if let Some((part, triangle)) = self.patch_key(graph, info.id) {
                info.part = Some(part);
                info.part_triangle = Some(triangle);
            }
        }
    }

    fn size_of_point(&self, point: u32) -> Option<f64> {
        self.part_of_point(point)
            .and_then(|part| self.mesh_sizes[part])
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
    pub fn new() -> Self {
        Project {
            version: PROJECT_VERSION,
            segment_size: None,
            surface_max_size: None,
            surface_growth: None,
            quad_threshold: None,
            volume_max_size: None,
            volume_growth: None,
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
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        Ok(std::fs::write(path, self.to_json())?)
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
            patch_layers: Vec::new(),
        });
        let part = self.parts.len() - 1;
        self.set_ridges(part, mesh, ridges)?;
        Ok(part)
    }

    /// Replace the ridges of a part, whose surface is `mesh`. The ridges
    /// get numbers that no other ridge in the project has, in their order.
    pub fn set_ridges(
        &mut self,
        part: usize,
        mesh: &TriMesh,
        ridges: RidgeSet,
    ) -> Result<(), Error> {
        ridges.check(mesh)?;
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
    /// from its triangles, or leave them on the flat triangles (guide 6.4).
    pub fn set_curved(&mut self, part: usize, curved: bool) {
        self.parts[part].curved = curved;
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
                RidgeLine {
                    id,
                    name,
                    ..line.clone()
                }
            })
            .collect();
        copy.ridges = RidgeSet::from_lines(lines);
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
        // The edges left, each the way a triangle goes round it: the face on
        // the left of a ridge goes round its edges in the ridge's direction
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
        Ok(left)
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
                        "part '{}' was made from a surface with {} points and {} triangles, \
                         but it now has {} points and {} triangles",
                        part.name,
                        part.geometry.points,
                        part.geometry.triangles,
                        size.points,
                        size.triangles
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

    /// This project without the layers of the volume mesh: those on its
    /// patches and the fans along its ridges, which the surface mesh does
    /// not depend on.
    pub fn without_volume_layers(&self) -> Project {
        let mut project = self.clone();
        for part in &mut project.parts {
            part.patch_layers.clear();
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
    /// part. Points are not joined, so the parts stay apart even where they
    /// touch.
    pub fn assemble<M: Borrow<PartSurface>>(&self, surfaces: &[M]) -> Assembly {
        assert_eq!(surfaces.len(), self.parts.len(), "one surface per part");
        let mut mesh = TriMesh::default();
        let mut quads = Quads::default();
        let (mut points, mut triangles, mut lines) = (Vec::new(), Vec::new(), Vec::new());
        for (part, surface) in self.parts.iter().zip(surfaces) {
            let PartSurface {
                mesh: surface,
                quads: own,
            } = surface.borrow();
            let offset = mesh.points.len() as u32;
            let transform = &part.transform;
            mesh.points
                .extend(surface.points.iter().map(|&p| transform.point(p)));
            let first = mesh.triangles.len();
            mesh.triangles.extend(
                transform
                    .triangles(&surface.triangles)
                    .into_iter()
                    .map(|t| t.map(|v| v + offset)),
            );
            points.push(offset..mesh.points.len() as u32);
            triangles.push(first..mesh.triangles.len());
            // A mirror turns the triangles over, so that the patch left of a
            // ridge in the part's own surface is right of it here; and the
            // quadrilaterals with them.
            let mirrors = transform.mirrors();
            for (corners, halves) in own.corners.iter().zip(&own.triangles) {
                let mut corners = corners.map(|v| v + offset);
                if mirrors {
                    corners.reverse();
                }
                quads.corners.push(corners);
                quads.triangles.push(halves.map(|t| t + first as u32));
            }
            lines.extend(part.ridges.lines().iter().map(|line| RidgeLine {
                points: line.points.iter().map(|&v| v + offset).collect(),
                layers: if mirrors {
                    line.layers.swapped()
                } else {
                    line.layers
                },
                ..line.clone()
            }));
        }
        Assembly {
            mesh,
            ridges: RidgeSet::from_lines(lines),
            points,
            triangles,
            names: self.parts.iter().map(|part| part.name.clone()).collect(),
            mesh_sizes: self.parts.iter().map(|part| part.mesh_size).collect(),
            curved: self.parts.iter().map(|part| part.curved).collect(),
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
            quads,
        }
    }

    /// Hand ridges edited on the assembled surface back to the parts. A
    /// ridge belongs to the part of its points; parts are apart, so a ridge
    /// never runs through two.
    pub fn take_ridges(&mut self, assembly: &Assembly, ridges: &RidgeSet) -> Result<(), Error> {
        let mut parts: Vec<Vec<RidgeLine>> = vec![Vec::new(); self.parts.len()];
        for line in ridges.lines() {
            let part = assembly
                .part_of_point(line.points[0])
                .filter(|&part| {
                    let range = &assembly.points[part];
                    line.points.iter().all(|v| range.contains(v))
                })
                .ok_or_else(|| {
                    Error::InvalidInput(format!("ridge {} does not lie on one part", line.id))
                })?;
            let offset = assembly.points[part].start;
            let mirrors = self.parts[part].transform.mirrors();
            parts[part].push(RidgeLine {
                points: line.points.iter().map(|&v| v - offset).collect(),
                layers: if mirrors {
                    line.layers.swapped()
                } else {
                    line.layers
                },
                ..line.clone()
            });
        }
        for (part, lines) in self.parts.iter_mut().zip(parts) {
            part.ridges = RidgeSet::from_lines(lines);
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
        let (points, triangles) = (assembly.points[1].start, assembly.triangles[1].start as u32);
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
        ridges.remove(&assembly.mesh, &theirs, 0.0);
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
        let rest = after.points[1].clone();
        assert_eq!(
            after.mesh.points[rest.start as usize..],
            before.mesh.points[rest.start as usize..]
        );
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
        // The four ridges round the bottom keep the layers on the side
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
