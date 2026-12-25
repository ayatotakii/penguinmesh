//! Layers of prisms and hexahedra on the faces of a surface mesh (theory:
//! layers 7 and 8). The layers are made first; the rest of the region,
//! which their outer faces bound, is filled as volume meshing 6 and 7 say.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use super::fill::{
    CubeCheck, LayerCheck, VolumeCheck, VolumeMesh, VolumeOptions, VolumeProgress, check_input,
    check_options, check_volume_with_quads,
};
use super::grid::{fill_with_grid_watched, measure_core};
use super::predicates::orient;
use super::pyramids::{fill_with_quads_watched, triangle_sides};
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::surface::{Face, LayerSetting, MOST_PLACES, Quads, SurfaceMesh, intersecting_triangles};
use crate::words::{count, noun};
use crate::{Error, TriMesh};

/// `ε_t` (layers 8.9): the tilts are found when no residual of their
/// equations, divided by its diagonal term, is larger than this. A tilt is
/// a length as a share of the base direction, which is 1 long.
const TILT_RESIDUAL: f64 = 1e-10;

/// `λ` (layers 8.9): how far the tilts reach from the points that decide
/// them, as a share of the thickness of the layers.
const TILT_REACH: f64 = 2.0;

/// Layers 8.3, a point of a border in the face of the outer box across
/// `axis`: the tilt that brings its base direction `d0` into the face, the
/// shortest there is. `None` where that tilt is as long as `λ` or longer:
/// the surface lies too flat against the face there for the curves beside
/// the point to follow it without crossing.
fn tilt_into_face(d0: Vec3, axis: usize) -> Option<Vec3> {
    let mut flat = d0;
    flat[axis] = 0.0;
    // The square of the length of `flat`; that of the tilt is its inverse
    // less 1.
    let along = dot(flat, d0);
    (along * (1.0 + TILT_REACH * TILT_REACH) > 1.0).then(|| sub(scale(flat, 1.0 / along), d0))
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn unit(a: Vec3) -> Option<Vec3> {
    let length = norm(a);
    (length > 0.0 && length.is_finite()).then(|| scale(a, 1.0 / length))
}

/// A growth curve: its points from the surface outwards, `n + 1` of them.
type Curve = Rc<Vec<u32>>;

/// Where a point is in a band: the ridge of the band, the place of the
/// point's root among the grid points of the ridge, and its layer.
type InBand = (usize, usize, usize);

/// A face of the surface: a triangle that is not half of a quadrilateral,
/// or a quadrilateral.
struct SurfaceFace {
    /// Three or four corners, going around as the surface has them.
    corners: Vec<u32>,
    patch: u32,
    /// Its triangle, or the first of its two.
    triangle: u32,
}

fn surface_faces(surface: &SurfaceMesh) -> Vec<SurfaceFace> {
    let faces = surface.faces();
    let patches = surface.face_patches(&faces);
    faces
        .iter()
        .zip(patches)
        .map(|(face, patch)| match *face {
            Face::Triangle(t) => SurfaceFace {
                corners: surface.mesh.triangles[t as usize].to_vec(),
                patch,
                triangle: t,
            },
            Face::Quad(q) => SurfaceFace {
                corners: surface.quads.corners[q as usize].to_vec(),
                patch,
                triangle: surface.quads.triangles[q as usize][0],
            },
        })
        .collect()
}

/// The corners of a face, sorted: what tells whether two faces are one.
/// A triangle has `u32::MAX` in the last place.
fn face_key(corners: &[u32]) -> [u32; 4] {
    let mut key = [u32::MAX; 4];
    key[..corners.len()].copy_from_slice(corners);
    key.sort_unstable();
    key
}

/// Layers 7.2: whether a face of four corners that is no quadrilateral of
/// the surface is split by the diagonal through its first corner. It is
/// split by the shorter diagonal, and where the two are of one length, by
/// the one through the corner of the least number. This is the same from
/// whichever cell the face is taken, and wherever its corners start.
fn splits_through_first(at: impl Fn(u32) -> Vec3, [a, b, c, d]: [u32; 4]) -> bool {
    let squared = |u: u32, v: u32| {
        let w = sub(at(u), at(v));
        dot(w, w)
    };
    match squared(a, c).partial_cmp(&squared(b, d)) {
        Some(Ordering::Less) => true,
        Some(Ordering::Greater) => false,
        _ => {
            let least = a.min(b).min(c).min(d);
            least == a || least == c
        }
    }
}

/// The faces of a prism and of a hexahedron, by the places of their
/// corners, each going around so that it faces out of a positive cell. The
/// first is the lower face and the second the upper.
pub const PRISM_FACES: [&[usize]; 5] = [
    &[0, 1, 2],
    &[3, 5, 4],
    &[0, 3, 4, 1],
    &[1, 4, 5, 2],
    &[2, 5, 3, 0],
];
pub const HEXAHEDRON_FACES: [&[usize]; 6] = [
    &[0, 1, 2, 3],
    &[4, 7, 6, 5],
    &[0, 4, 5, 1],
    &[1, 5, 6, 2],
    &[2, 6, 7, 3],
    &[3, 7, 4, 0],
];

/// The faces of a tetrahedron and of a pyramid, as [`PRISM_FACES`]. The
/// first face of a pyramid is its base.
pub const TET_FACES: [&[usize]; 4] = [&[0, 1, 2], &[0, 3, 1], &[1, 3, 2], &[2, 3, 0]];
pub const PYRAMID_FACES: [&[usize]; 5] = [
    &[0, 1, 2, 3],
    &[0, 4, 1],
    &[1, 4, 2],
    &[2, 4, 3],
    &[3, 4, 0],
];

/// For every corner of a prism and of a hexahedron, the three corners it
/// shares an edge with, in the order that makes a positive tetrahedron
/// with it in a positive cell (layers 7.2, V5).
const PRISM_CORNERS: [[usize; 4]; 6] = [
    [0, 1, 2, 3],
    [1, 2, 0, 4],
    [2, 0, 1, 5],
    [3, 5, 4, 0],
    [4, 3, 5, 1],
    [5, 4, 3, 2],
];
const HEXAHEDRON_CORNERS: [[usize; 4]; 8] = [
    [0, 1, 3, 4],
    [1, 2, 0, 5],
    [2, 3, 1, 6],
    [3, 0, 2, 7],
    [4, 7, 5, 0],
    [5, 4, 6, 1],
    [6, 5, 7, 2],
    [7, 6, 4, 3],
];

/// The tetrahedra a prism can be split into, whichever way each of its
/// three sides is split, by the places of their corners: all twelve are
/// positive in a positive prism (layers 7.2, V2).
const PRISM_TETRAHEDRA: [[usize; 4]; 12] = [
    [0, 1, 2, 3],
    [0, 1, 2, 4],
    [0, 1, 2, 5],
    [3, 5, 4, 0],
    [3, 5, 4, 1],
    [3, 5, 4, 2],
    [1, 2, 3, 4],
    [2, 0, 4, 5],
    [0, 1, 5, 3],
    [1, 2, 3, 5],
    [2, 0, 4, 3],
    [0, 1, 5, 4],
];

/// The two prisms a hexahedron is split into along either diagonal of its
/// lower and upper face, by the places of their corners.
const HEXAHEDRON_PRISMS: [[usize; 6]; 4] = [
    [0, 1, 2, 4, 5, 6],
    [0, 2, 3, 4, 6, 7],
    [0, 1, 3, 4, 5, 7],
    [1, 2, 3, 5, 6, 7],
];

/// Whether a prism is positive (layers 7.2, V2), decided exactly.
fn prism_positive(points: &[Vec3], prism: &[u32; 6]) -> bool {
    PRISM_TETRAHEDRA.iter().all(|t| {
        let [a, b, c, d] = t.map(|k| points[prism[k] as usize]);
        orient(a, b, c, d) == Ordering::Greater
    })
}

/// Whether a hexahedron is positive (layers 7.2, V2): whether the prisms
/// it is split into are, along either diagonal.
fn hexahedron_positive(points: &[Vec3], hexahedron: &[u32; 8]) -> bool {
    HEXAHEDRON_PRISMS
        .iter()
        .all(|p| prism_positive(points, &p.map(|k| hexahedron[k])))
}

/// Whether a tetrahedron of the layers is positive (layers 7.2, V2).
fn tet_positive(points: &[Vec3], tet: &[u32; 4]) -> bool {
    let [a, b, c, d] = tet.map(|v| points[v as usize]);
    orient(a, b, c, d) == Ordering::Greater
}

/// Whether a pyramid of the layers is positive (layers 7.2, V2): each
/// three corners of its base in a row and its apex are a positive
/// tetrahedron.
fn pyramid_positive(points: &[Vec3], pyramid: &[u32; 5]) -> bool {
    (0..4).all(|k| {
        tet_positive(
            points,
            &[
                pyramid[k],
                pyramid[(k + 1) % 4],
                pyramid[(k + 2) % 4],
                pyramid[4],
            ],
        )
    })
}

/// The scaled Jacobian of a cell (layers 7.2): the least, over its corners,
/// of the triple product of the directions of the three edges at the
/// corner.
fn scaled_jacobian(points: &[Vec3], cell: &[u32], corners: &[[usize; 4]]) -> f64 {
    corners
        .iter()
        .map(|c| {
            let [a, b, c, d] = c.map(|k| points[cell[k] as usize]);
            let (u, v, w) = (sub(b, a), sub(c, a), sub(d, a));
            // A positive tetrahedron has its fourth corner behind the
            // other three, where this product is negative.
            -dot(u, cross(v, w)) / (norm(u) * norm(v) * norm(w))
        })
        .fold(f64::INFINITY, f64::min)
}

/// The scaled Jacobian of a prism as Verdict defines it (layers 7.2), 1 for
/// one with regular triangles and sides square to them.
pub fn prism_scaled_jacobian(points: &[Vec3], prism: &[u32; 6]) -> f64 {
    scaled_jacobian(points, prism, &PRISM_CORNERS) * 2.0 / 3f64.sqrt()
}

/// The scaled Jacobian of a hexahedron as Verdict defines it (layers 7.2):
/// the least of the values at its corners and of the same product of the
/// directions of its three axes, each the sum of the four edges that run
/// along it.
pub fn hexahedron_scaled_jacobian(points: &[Vec3], hexahedron: &[u32; 8]) -> f64 {
    let p = hexahedron.map(|v| points[v as usize]);
    let axis = |edges: [[usize; 2]; 4]| {
        edges
            .iter()
            .fold([0.0; 3], |sum, &[from, to]| add(sum, sub(p[to], p[from])))
    };
    let u = axis([[0, 1], [3, 2], [4, 5], [7, 6]]);
    let v = axis([[0, 3], [1, 2], [4, 7], [5, 6]]);
    let w = axis([[0, 4], [1, 5], [2, 6], [3, 7]]);
    // The sign is that of the corners (see `scaled_jacobian`).
    let middle = -dot(u, cross(v, w)) / (norm(u) * norm(v) * norm(w));
    scaled_jacobian(points, hexahedron, &HEXAHEDRON_CORNERS).min(middle)
}

/// The direction that makes the least largest angle with `normals`, unit
/// vectors, and the least cosine `μ` of these angles (layers 8.3; Aubry &
/// Löhner 2008). Two or three of the normals decide it: every pair gives
/// the direction halfway between them, every three the direction at the
/// same angle to all of them, and the best of these is taken.
fn most_normal(normals: &[Vec3]) -> (Vec3, f64) {
    let least = |d: Vec3| {
        normals
            .iter()
            .map(|&n| dot(d, n))
            .fold(f64::INFINITY, f64::min)
    };
    let mut best = (normals[0], least(normals[0]));
    let mut offer = |candidate: Option<Vec3>| {
        if let Some(d) = candidate {
            let value = least(d);
            if value > best.1 {
                best = (d, value);
            }
        }
    };
    for (i, &a) in normals.iter().enumerate() {
        for (j, &b) in normals.iter().enumerate().skip(i + 1) {
            offer(unit(add(a, b)));
            for &c in &normals[j + 1..] {
                // At the same angle to all three: square to their
                // differences, on their side.
                offer(
                    unit(cross(sub(a, b), sub(a, c)))
                        .map(|d| if dot(d, a) < 0.0 { scale(d, -1.0) } else { d }),
                );
            }
        }
    }
    best
}

/// The layers of a surface before the rest of the region is filled
/// (layers 8.1, steps 1 to 5): the cells, and where they could not be made
/// as they are set.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Layers {
    /// The points of the surface, then those of the layers.
    pub points: Vec<Vec3>,
    pub prisms: Vec<[u32; 6]>,
    pub hexahedra: Vec<[u32; 8]>,
    /// The first cells on the faces added where fans meet (layers 8.6).
    pub tets: Vec<[u32; 4]>,
    pub pyramids: Vec<[u32; 5]>,
    /// For every prism, then every hexahedron, tetrahedron and pyramid,
    /// the patch it stands over; for a cell of a fan, a patch with layers
    /// at the point of the ridge it starts from.
    pub cell_patches: Vec<u32>,
    /// The outer faces of the layers: the upper faces of their cells that
    /// no other cell shares, by their corners.
    pub tops: Vec<Vec<u32>>,
    /// The sides of the layers left open beside patches without layers
    /// (layers 8.2 (b)), by their corners: they bound the rest of the
    /// region as the outer faces do. No defect.
    pub left_open: Vec<Vec<u32>>,
    pub defects: LayerDefects,
    /// The ridges that could have a fan and have none, with numbers of
    /// parts that fit: a help to set fans, no defect.
    pub fan_candidates: Vec<FanCandidate>,
    /// What bounds the rest of the region.
    outer: Outer,
}

/// A ridge and a patch beside it that must have a band from the ridge
/// (layers 8.2) and has none.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MissingBand {
    /// The place of the ridge among the ridges of the surface mesh.
    pub ridge: usize,
    /// The number of the ridge, if the surface mesh tells it.
    pub ridge_id: Option<u32>,
    /// The patch that must have the layers on the surface.
    pub patch: u32,
    /// The patch whose layers of the volume mesh need them.
    pub for_patch: u32,
    /// What the layers on the surface must be: the first height and the
    /// growth, and at least as many layers.
    pub setting: LayerSetting,
    /// What the patch has instead.
    pub why: String,
}

impl MissingBand {
    pub fn ridge_name(&self) -> String {
        match self.ridge_id {
            Some(id) => format!("ridge {id}"),
            None => "a ridge".to_string(),
        }
    }
}

/// Where the layers could not be made as they are set (layers 8.1). The
/// rest of the region is filled only when there is none.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerDefects {
    /// Patches that get no layers: a face of theirs has no side to fill,
    /// or no area (layers 8.1), with why.
    pub refused: Vec<(u32, String)>,
    /// Ridges where layers that differ meet and would run into each other
    /// (layers 8.2).
    pub differing: Vec<DifferingLayers>,
    pub missing_bands: Vec<MissingBand>,
    /// Ridges that are set to have a fan and cannot have it.
    pub no_fans: Vec<NoFan>,
    /// Points of the surface without a growth curve; the faces around
    /// them have no cells.
    pub no_curve: Vec<u32>,
    /// Cells turned inside out: prisms by their place, then hexahedra,
    /// tetrahedra and pyramids, each by its place after the numbers of
    /// those before.
    pub turned: Vec<u32>,
    /// Those of them that are cells of fans (layers 8.5), by the same
    /// numbers: the others stand over faces of the surface.
    pub turned_in_fans: Vec<u32>,
    /// The middle of the first of them, for looking at it.
    pub first_turned: Option<Vec3>,
    /// The middle of the first of them in a fan.
    pub first_turned_in_fan: Option<Vec3>,
    /// Sides of cells that neither another cell shares nor the surface
    /// has, by their corners.
    pub open_sides: Vec<Vec<u32>>,
    /// Pairs of triangles of the outer faces and the surface that pass
    /// through each other, by their corners.
    pub cuts: Vec<[[u32; 3]; 2]>,
    /// Why the outer faces and the rest of the surface do not close the
    /// rest of the region, if they do not.
    pub not_closed: Option<String>,
}

impl LayerDefects {
    /// How many of the cells turned inside out stand over faces of the
    /// surface, not in fans.
    pub fn turned_over_faces(&self) -> usize {
        self.turned.len() - self.turned_in_fans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.refused.is_empty()
            && self.differing.is_empty()
            && self.missing_bands.is_empty()
            && self.no_fans.is_empty()
            && self.no_curve.is_empty()
            && self.turned.is_empty()
            && self.open_sides.is_empty()
            && self.cuts.is_empty()
            && self.not_closed.is_none()
    }

    /// The defects in words: a line for every band that is missing, and
    /// one for each other kind. `patch` names a patch, and `points` are
    /// the points of the layers.
    pub fn describe(&self, points: &[Vec3], patch: &dyn Fn(u32) -> String) -> Vec<String> {
        let mut lines = Vec::new();
        for (refused, why) in &self.refused {
            lines.push(format!("{} cannot have layers: {why}", patch(*refused)));
        }
        let layers = |s: &LayerSetting| {
            format!(
                "first height {}, growth {}, {}",
                s.first_height,
                s.growth,
                count(s.layers as usize, "layer")
            )
        };
        for meet in &self.differing {
            lines.push(format!(
                "{} ({}) and {} ({}) meet at {} with other layers, and would run into each \
                 other: layers that meet at a ridge that does not fold outwards must be the same",
                patch(meet.patches[0]),
                layers(&meet.settings[0]),
                patch(meet.patches[1]),
                layers(&meet.settings[1]),
                meet.ridge_name()
            ));
        }
        for band in &self.missing_bands {
            lines.push(format!(
                "{} must have layers on the surface along {} (first height {}, growth {}, \
                 {} or more) for the layers of {}: {}",
                patch(band.patch),
                band.ridge_name(),
                band.setting.first_height,
                band.setting.growth,
                count(band.setting.layers as usize, "layer"),
                patch(band.for_patch),
                band.why
            ));
        }
        for fan in &self.no_fans {
            lines.push(format!(
                "ridge {} cannot have its fan: {}",
                fan.ridge_name(),
                fan.why
            ));
        }
        let at = |v: u32| points[v as usize];
        if let Some(&v) = self.no_curve.first() {
            let n = self.no_curve.len();
            let (them, theirs) = if n == 1 {
                ("it", "its curve")
            } else {
                ("them", "theirs")
            };
            lines.push(format!(
                "{} {} no growth curve: no direction is seen from all the faces around {them}, \
                 or the patches around {them} decide {theirs} differently (first: at {:?})",
                count(n, "point"),
                noun(n, "has"),
                at(v)
            ));
        }
        let first = |place: Option<Vec3>| match place {
            Some(at) => format!(" (first: at {at:?})"),
            None => String::new(),
        };
        let (in_fans, over_faces) = (self.turned_in_fans.len(), self.turned_over_faces());
        if over_faces > 0 {
            // The first of all is over a face unless all are in fans:
            // the cells are numbered by their kind, not by where they are.
            let place = match in_fans {
                0 => self.first_turned,
                _ => None,
            };
            lines.push(format!(
                "{} over faces of the surface {} turned inside out: the curves the layers \
                 grow along cross or twist there. The layers are too thick for the shape \
                 there or for the edges of the surface, or a ridge beside that folds outwards \
                 has no fan{}",
                count(over_faces, "element"),
                noun(over_faces, "is"),
                first(place)
            ));
        }
        if in_fans > 0 {
            lines.push(format!(
                "{} of fans {} turned inside out: the layers turn along the ridge by more \
                 than a part of the fan is wide there; a fan of fewer parts may do{}",
                count(in_fans, "element"),
                noun(in_fans, "is"),
                first(self.first_turned_in_fan)
            ));
        }
        if let Some(side) = self.open_sides.first() {
            lines.push(format!(
                "{} of the layers {} open: neither shared nor on the surface (first: at {:?})",
                count(self.open_sides.len(), "side"),
                noun(self.open_sides.len(), "is"),
                at(side[0])
            ));
        }
        if let Some(pair) = self.cuts.first() {
            lines.push(format!(
                "the layers cut each other or the surface: {} of faces {} through each other \
                 (first: at {:?}); there is no room for layers this thick there",
                count(self.cuts.len(), "pair"),
                if self.cuts.len() == 1 {
                    "passes"
                } else {
                    "pass"
                },
                at(pair[0][0])
            ));
        }
        if let Some(why) = &self.not_closed {
            lines.push(format!(
                "the outer faces of the layers do not close the rest of the region: {why}"
            ));
        }
        lines
    }
}

/// A ridge that is set to have a fan and cannot have it (layers 8.5).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NoFan {
    /// The place of the ridge among the ridges of the surface mesh.
    pub ridge: usize,
    /// The number of the ridge, if the surface mesh tells it.
    pub ridge_id: Option<u32>,
    pub why: String,
}

impl NoFan {
    /// The ridge as it is told to the user: by its number if it has one.
    pub fn ridge_name(&self) -> String {
        match self.ridge_id {
            Some(id) => id.to_string(),
            None => format!("at place {}", self.ridge),
        }
    }
}

/// The vector a share `t` of the way around from `u` to `v` (layers 8.5):
/// turned from `u` towards `v` in their plane by that share of the angle
/// between them, as long as the share between their lengths. `None` where
/// they go opposite ways, or one of them has no length.
fn rot(u: Vec3, v: Vec3, t: f64) -> Option<Vec3> {
    let (long_u, long_v) = (norm(u), norm(v));
    if long_u.partial_cmp(&0.0) != Some(Ordering::Greater)
        || long_v.partial_cmp(&0.0) != Some(Ordering::Greater)
    {
        return None;
    }
    let (a, b) = (scale(u, 1.0 / long_u), scale(v, 1.0 / long_v));
    let (cos, sin) = (dot(a, b), norm(cross(a, b)));
    if sin == 0.0 {
        return (cos > 0.0).then(|| add(scale(u, 1.0 - t), scale(v, t)));
    }
    let angle = sin.atan2(cos);
    let way = add(
        scale(a, ((1.0 - t) * angle).sin() / sin),
        scale(b, (t * angle).sin() / sin),
    );
    Some(scale(way, (1.0 - t) * long_u + t * long_v))
}

/// The groups of patches around a point where fans end, and the fans
/// between them (layers 8.5).
struct Corner {
    /// The groups, each by the least of its patches, going around
    /// counterclockwise as seen from the side that is filled.
    keys: Vec<u32>,
    /// The parts of the fan between each group and the next.
    parts: Vec<u32>,
    /// The ridges of those fans, by their place.
    ridges: Vec<usize>,
}

impl Corner {
    /// Why the fans cannot meet with the parts they have, if they cannot
    /// (layers 8.5, the ends (1) and (2)).
    fn misfit(&self) -> Option<String> {
        let parts = &self.parts;
        let fits = match parts.len() {
            // A fan that ends alone (the ends (4) and (5)).
            1 => true,
            2 => parts[0] == parts[1],
            3 => parts[0] == parts[1] || parts[1] == parts[2] || parts[2] == parts[0],
            4 => parts[0] == parts[2] && parts[1] == parts[3],
            _ => return Some("more than four fans meet there".into()),
        };
        (!fits).then(|| {
            format!(
                "the fans that meet there have {parts:?} parts: two that meet must have as \
                 many, of three two must, and of four those across from each other"
            )
        })
    }
}

/// For every point of a ridge, the ridges through it.
fn ridges_at_points(surface: &SurfaceMesh) -> HashMap<u32, Vec<usize>> {
    let mut at: HashMap<u32, Vec<usize>> = HashMap::new();
    for (ridge, points) in surface.ridge_points.iter().enumerate() {
        for &v in points {
            let list = at.entry(v).or_default();
            if list.last() != Some(&ridge) {
                list.push(ridge);
            }
        }
    }
    at
}

/// The groups of patches with layers at the points of the ridges with
/// fans, and of those between layers that differ (layers 8.3): patches
/// across a ridge without a fan, with the same layers, are of one group.
/// Each group is sorted, and so are the groups.
fn fan_groups(
    b: &Builder,
    parts: &[Option<u32>],
    ridges_at: &HashMap<u32, Vec<usize>>,
) -> HashMap<u32, Vec<Vec<u32>>> {
    let apart = |ridge: usize| parts[ridge].is_some() || differ(b, ridge);
    let mut groups: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
    for (ridge, points) in b.surface.ridge_points.iter().enumerate() {
        if !apart(ridge) {
            continue;
        }
        for &v in points {
            if groups.contains_key(&v) {
                continue;
            }
            let mut patches: Vec<u32> = b.point_faces[v as usize]
                .iter()
                .map(|&f| b.faces[f as usize].patch)
                .collect();
            patches.sort_unstable();
            patches.dedup();
            // Which group each patch is of, by the place of its first.
            let mut group: Vec<usize> = (0..patches.len()).collect();
            for &other in &ridges_at[&v] {
                if apart(other) {
                    continue;
                }
                let Some([p, q]) = b.ridge_patches[other] else {
                    continue;
                };
                let (Ok(i), Ok(j)) = (patches.binary_search(&p), patches.binary_search(&q)) else {
                    continue;
                };
                let (from, to) = (group[i].max(group[j]), group[i].min(group[j]));
                for g in &mut group {
                    if *g == from {
                        *g = to;
                    }
                }
            }
            let mut at: Vec<Vec<u32>> = Vec::new();
            for first in 0..patches.len() {
                let members: Vec<u32> = (0..patches.len())
                    .filter(|&k| group[k] == first)
                    .map(|k| patches[k])
                    .collect();
                if !members.is_empty() {
                    at.push(members);
                }
            }
            groups.insert(v, at);
        }
    }
    groups
}

/// The groups around the end `c` of ridges with fans and the fans between
/// them, or why fans cannot end there (layers 8.5, the ends (1), (2), (4)
/// and (5)).
/// With `any_parts` the numbers of parts are not looked at.
fn fan_corner(
    b: &Builder,
    parts: &[Option<u32>],
    groups: &HashMap<u32, Vec<Vec<u32>>>,
    ground: &FanGround,
    is_fixed: &dyn Fn(&Builder, u32) -> bool,
    c: u32,
    any_parts: bool,
) -> Result<Corner, String> {
    let (ridges_at, all_layered) = (&ground.ridges_at, &ground.all_layered);
    if is_fixed(b, c) {
        return Err("layers on the surface decide the curves there".into());
    }
    if !all_layered[c as usize] || ridges_at[&c].iter().any(|r| b.open_ridges.contains(r)) {
        return open_end(b, parts, groups, ridges_at, c);
    }
    if ground.on_border[c as usize] {
        return border_end(b, parts, groups, ridges_at, c);
    }
    let at = groups.get(&c).ok_or("no fan is there")?;
    let key_of = |patch: u32| {
        at.iter()
            .find(|group| group.contains(&patch))
            .map(|group| group[0])
    };
    // The faces around the point, counterclockwise as seen from the side that
    // is filled: each from the edge to its first corner after the point
    // to the edge to its last.
    let faces = &b.point_faces[c as usize];
    let spans: Vec<(u32, u32)> = faces
        .iter()
        .map(|&f| {
            let corners = &b.faces[f as usize].corners;
            let n = corners.len();
            let i = corners.iter().position(|&v| v == c).expect("a corner");
            let (next, last) = (corners[(i + 1) % n], corners[(i + n - 1) % n]);
            match b.normals[f as usize] {
                Some((_, true)) => (next, last),
                _ => (last, next),
            }
        })
        .collect();
    let mut order = vec![0usize];
    loop {
        let (_, last) = spans[*order.last().expect("a face")];
        let Some(next) = spans.iter().position(|&(first, _)| first == last) else {
            return Err("the faces round it are not closed".into());
        };
        if next == 0 {
            break;
        }
        if order.len() > faces.len() {
            return Err("the faces round it are not closed".into());
        }
        order.push(next);
    }
    if order.len() != faces.len() {
        return Err("the faces round it are not closed".into());
    }
    let mut keys: Vec<u32> = Vec::new();
    for &k in &order {
        let key =
            key_of(b.faces[faces[k] as usize].patch).ok_or("a patch without layers is there")?;
        if keys.last() != Some(&key) {
            keys.push(key);
        }
    }
    if keys.len() > 1 && keys.first() == keys.last() {
        keys.pop();
    }
    if keys.len() != at.len() {
        return Err("patches that share a curve there are apart".into());
    }
    if keys.len() < 2 {
        return Err(
            "the patches on its two sides share one curve there: the ridge ends inside a \
             patch, or at ridges without fans"
                .into(),
        );
    }
    // The fans between the groups.
    let mut between: Vec<(u32, u32, u32, usize)> = Vec::new();
    for &ridge in &ridges_at[&c] {
        let (Some(m), Some([p, q])) = (parts[ridge], b.ridge_patches[ridge]) else {
            continue;
        };
        let (Some(kp), Some(kq)) = (key_of(p), key_of(q)) else {
            return Err("a patch without layers is there".into());
        };
        between.push((kp.min(kq), kp.max(kq), m, ridge));
    }
    let n = keys.len();
    let mut found = Vec::with_capacity(n);
    let mut ridges = Vec::with_capacity(n);
    if n == 2 {
        if between.len() != 2 {
            return Err("its fan has no fan to go on into".into());
        }
        found.extend(between.iter().map(|f| f.2));
        ridges.extend(between.iter().map(|f| f.3));
    } else {
        if between.len() != n {
            return Err("a ridge without a fan is between the fans there".into());
        }
        for i in 0..n {
            let (x, y) = (keys[i], keys[(i + 1) % n]);
            let fans: Vec<(u32, usize)> = between
                .iter()
                .filter(|f| (f.0, f.1) == (x.min(y), x.max(y)))
                .map(|f| (f.2, f.3))
                .collect();
            let [(m, ridge)] = fans[..] else {
                return Err("a ridge without a fan is between the fans there".into());
            };
            found.push(m);
            ridges.push(ridge);
        }
    }
    let corner = Corner {
        keys,
        parts: found,
        ridges,
    };
    if !any_parts && let Some(why) = corner.misfit() {
        return Err(why);
    }
    Ok(corner)
}

/// The end of a fan at a point where the sides of layers are left open
/// (layers 8.5, the end (4)), if the fan can end there with its end left
/// open: the one fan there, between two groups of patches, and the sides
/// of the layers left open on every other ridge through the point that
/// is between a patch with layers and one without, or between layers
/// that differ.
fn open_end(
    b: &Builder,
    parts: &[Option<u32>],
    groups: &HashMap<u32, Vec<Vec<u32>>>,
    ridges_at: &HashMap<u32, Vec<usize>>,
    c: u32,
) -> Result<Corner, String> {
    let open = "the sides of layers are left open there";
    let at = groups.get(&c).ok_or(open)?;
    let key_of = |patch: u32| {
        at.iter()
            .find(|group| group.contains(&patch))
            .map(|group| group[0])
    };
    let mut fans = Vec::new();
    for &ridge in &ridges_at[&c] {
        let Some([p, q]) = b.ridge_patches[ridge] else {
            continue;
        };
        let (with_p, with_q) = (b.setting(p).is_some(), b.setting(q).is_some());
        if let Some(m) = parts[ridge]
            && with_p
            && with_q
            && !differ(b, ridge)
        {
            fans.push((m, ridge, p, q));
        } else if differ(b, ridge) && !b.open_ridges.contains(&ridge) {
            return Err(format!(
                "{open}, and layers that differ meet along {}",
                b.ridge_name(ridge)
            ));
        } else if with_p != with_q && !b.open_ridges.contains(&ridge) {
            return Err(format!(
                "{open}, and the sides of the layers along {} need layers on the surface",
                b.ridge_name(ridge)
            ));
        }
    }
    match fans[..] {
        [(m, ridge, p, q)] => Ok(Corner {
            keys: vec![key_of(p).ok_or(open)?, key_of(q).ok_or(open)?],
            parts: vec![m],
            ridges: vec![ridge],
        }),
        _ => Err(format!("{open}, where only one fan can end")),
    }
}

/// The end of a fan at a point of a border in a face of the outer box
/// (layers 8.5, the end (5)), if the fan can end there: the one fan there,
/// between the two groups of patches at the point. The curves between
/// those of the groups lie in the face as they do, and so do the faces at
/// the end of the fan.
fn border_end(
    b: &Builder,
    parts: &[Option<u32>],
    groups: &HashMap<u32, Vec<Vec<u32>>>,
    ridges_at: &HashMap<u32, Vec<usize>>,
    c: u32,
) -> Result<Corner, String> {
    let on_box = "it is on a face of the outer box";
    let at = groups.get(&c).ok_or("no fan is there")?;
    let key_of = |patch: u32| {
        at.iter()
            .find(|group| group.contains(&patch))
            .map(|group| group[0])
    };
    let fans: Vec<(u32, usize, [u32; 2])> = ridges_at[&c]
        .iter()
        .filter_map(|&ridge| Some((parts[ridge]?, ridge, b.ridge_patches[ridge]?)))
        .collect();
    let [(m, ridge, [p, q])] = fans[..] else {
        return Err(format!("{on_box}, where only one fan can end"));
    };
    let (Some(kp), Some(kq)) = (key_of(p), key_of(q)) else {
        return Err("a patch without layers is there".into());
    };
    if at.len() != 2 || kp == kq {
        return Err(format!(
            "{on_box}, where a fan ends only between the two patches there"
        ));
    }
    Ok(Corner {
        keys: vec![kp, kq],
        parts: vec![m],
        ridges: vec![ridge],
    })
}

/// What the fans need of the surface, found once.
struct FanGround {
    ridges_at: HashMap<u32, Vec<usize>>,
    /// For every edge of the surface, by its ends in order, its triangles.
    at_edge: HashMap<(u32, u32), Vec<u32>>,
    /// Whether every triangle at a point is of a patch with layers.
    all_layered: Vec<bool>,
    /// Whether a point is of a border of the surface, which lies in a face
    /// of an outer box (layers 7.1).
    on_border: Vec<bool>,
}

impl FanGround {
    fn new(b: &Builder) -> Self {
        let mesh = &b.surface.mesh;
        let mut at_edge: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut all_layered = vec![true; mesh.points.len()];
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let layered = b.setting(b.surface.triangle_patch[t]).is_some();
            for k in 0..3 {
                let (x, y) = (tri[k], tri[(k + 1) % 3]);
                at_edge
                    .entry((x.min(y), x.max(y)))
                    .or_default()
                    .push(t as u32);
                if !layered {
                    all_layered[tri[k] as usize] = false;
                }
            }
        }
        let mut on_border = vec![false; mesh.points.len()];
        for (&(x, y), triangles) in &at_edge {
            if triangles.len() == 1 {
                on_border[x as usize] = true;
                on_border[y as usize] = true;
            }
        }
        FanGround {
            ridges_at: ridges_at_points(b.surface),
            at_edge,
            all_layered,
            on_border,
        }
    }

    /// The triangle of `patch` at the edge between two points.
    fn triangle(&self, b: &Builder, g: u32, h: u32, patch: u32) -> Option<u32> {
        self.at_edge
            .get(&(g.min(h), g.max(h)))?
            .iter()
            .copied()
            .find(|&t| b.surface.triangle_patch[t as usize] == patch)
    }
}

/// Whether the patches on the two sides of a ridge both have layers, and
/// the layers differ (layers 8.2): their curves are their own, and they
/// are not of one group (8.3).
fn differ(b: &Builder, ridge: usize) -> bool {
    let Some([p, q]) = b.ridge_patches[ridge] else {
        return false;
    };
    matches!((b.setting(p), b.setting(q)), (Some(x), Some(y)) if x != y)
}

/// Layers of two patches that differ and meet at a ridge that does not
/// fold outwards (layers 8.2): they would run into each other there.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DifferingLayers {
    /// The ridge, by its place among the ridges of the surface mesh.
    pub ridge: usize,
    /// Its number in the project, if it has one.
    pub ridge_id: Option<u32>,
    pub patches: [u32; 2],
    /// Their layers, in the order of the patches.
    pub settings: [LayerSetting; 2],
}

impl DifferingLayers {
    pub fn ridge_name(&self) -> String {
        match self.ridge_id {
            Some(id) => format!("ridge {id}"),
            None => "a ridge".to_string(),
        }
    }
}

/// How the surface folds at an edge of a ridge (layers 8.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fold {
    Outwards,
    Inwards,
    Flat,
}

/// How the surface folds at every edge of a ridge, seen from the patch
/// `p` on one side of it (layers 8.2): where the third corner of the
/// triangle across the edge lies against the plane of the triangle of `p`,
/// with the side of it that is filled. `None` where the ridge is not
/// between `p` and another patch at every edge.
fn ridge_folds(
    b: &Builder,
    ground: &FanGround,
    sides: &[[bool; 2]],
    ridge: usize,
    p: u32,
) -> Option<Vec<Fold>> {
    let mesh = &b.surface.mesh;
    let [x, y] = b.ridge_patches[ridge]?;
    let q = if x == p { y } else { x };
    if p == q || (x != p && y != p) {
        return None;
    }
    b.surface.ridge_points[ridge]
        .windows(2)
        .map(|pair| {
            let (g, h) = (pair[0], pair[1]);
            let (tp, tq) = (ground.triangle(b, g, h, p)?, ground.triangle(b, g, h, q)?);
            let apex = mesh.triangles[tq as usize]
                .into_iter()
                .find(|&v| v != g && v != h)?;
            let [x, y, z] = mesh.triangles[tp as usize].map(|v| mesh.points[v as usize]);
            // Behind the triangle where the region in front of it is
            // filled, in front of it where the one behind is.
            let outwards = match sides[tp as usize] {
                [true, false] => Ordering::Greater,
                _ => Ordering::Less,
            };
            Some(match orient(x, y, z, mesh.points[apex as usize]) {
                Ordering::Equal => Fold::Flat,
                side if side == outwards => Fold::Outwards,
                _ => Fold::Inwards,
            })
        })
        .collect()
}

/// Whether a ridge can have a fan as far as the ridge alone tells (layers
/// 8.5, conditions 1 to 3): it is between two patches with layers, the
/// surface folds outwards all along it, and no layers on the surface
/// decide the curves of its points. If so, the largest angle the surface
/// folds by along it, in radians; else why not.
fn fan_fold(
    b: &Builder,
    ground: &FanGround,
    sides: &[[bool; 2]],
    is_fixed: &dyn Fn(&Builder, u32) -> bool,
    ridge: usize,
) -> Result<f64, String> {
    let mesh = &b.surface.mesh;
    let between = "it is not between two patches with layers";
    let Some([p, q]) = b.ridge_patches[ridge] else {
        return Err(between.into());
    };
    if p == q || b.setting(p).is_none() || b.setting(q).is_none() {
        return Err(between.into());
    }
    let points = &b.surface.ridge_points[ridge];
    let closed = points.first() == points.last();
    for (k, &g) in points.iter().enumerate() {
        let end = !closed && (k == 0 || k + 1 == points.len());
        if !end && is_fixed(b, g) {
            return Err("layers on the surface along it decide the curves of its points".into());
        }
    }
    let mut largest = 0.0f64;
    for pair in points.windows(2) {
        let (g, h) = (pair[0], pair[1]);
        let (Some(tp), Some(tq)) = (ground.triangle(b, g, h, p), ground.triangle(b, g, h, q))
        else {
            return Err(between.into());
        };
        let apex = mesh.triangles[tq as usize]
            .into_iter()
            .find(|&v| v != g && v != h)
            .expect("a third corner");
        let [x, y, z] = mesh.triangles[tp as usize].map(|v| mesh.points[v as usize]);
        // Behind the triangle where the region in front of it is filled,
        // in front of it where the one behind is.
        let outwards = match sides[tp as usize] {
            [true, false] => Ordering::Greater,
            _ => Ordering::Less,
        };
        if orient(x, y, z, mesh.points[apex as usize]) != outwards {
            return Err(format!(
                "the surface does not fold outwards all along it (not at {:?})",
                b.at(g)
            ));
        }
        // The angle between the two triangles, each seen from the side
        // that is filled.
        let towards = |t: u32| {
            let [x, y, z] = mesh.triangles[t as usize].map(|v| mesh.points[v as usize]);
            let normal = unit(cross(sub(y, x), sub(z, x)))?;
            Some(if sides[t as usize][0] {
                normal
            } else {
                scale(normal, -1.0)
            })
        };
        if let (Some(a), Some(c)) = (towards(tp), towards(tq)) {
            largest = largest.max(norm(cross(a, c)).atan2(dot(a, c)));
        }
    }
    Ok(largest)
}

/// A ridge that could have a fan and has none (layers 8.5): the surface
/// folds outwards along it by more than [`FAN_FOLD`], between two patches
/// with layers.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FanCandidate {
    /// The place of the ridge among the ridges of the surface mesh.
    pub ridge: usize,
    /// The number of the ridge, if the surface mesh tells it.
    pub ridge_id: Option<u32>,
    /// The largest angle the surface folds by along it, in degrees.
    pub fold_deg: f64,
    /// A number of parts for its fan: as many as make the outer faces of
    /// the fan as wide as the grid points of the ridge are apart, but no
    /// more than one for every [`FAN_PART`] of the fold, and no fewer
    /// than one; then as the fans it meets need it to be.
    pub parts: u32,
    /// The fans that are set cannot end without a fan along it: a fan
    /// ends only where it meets other fans, and so do those in turn.
    pub needed: bool,
}

/// The fold of the surface from which a ridge is offered a fan, in
/// degrees.
const FAN_FOLD: f64 = 30.0;
/// The least angle a part of an offered fan takes, in degrees.
const FAN_PART: f64 = 30.0;

/// The ridges without a fan that could have one, with numbers of parts
/// that fit each other and the fans that are set (`fans`, whether they
/// can be made as they are or not): no rule of the layers, but a help to
/// set them.
fn offer_fans(
    b: &Builder,
    sides: &[[bool; 2]],
    is_fixed: &dyn Fn(&Builder, u32) -> bool,
    fans: &[Option<u32>],
) -> Vec<FanCandidate> {
    let surface = b.surface;
    let ground = FanGround::new(b);
    // The fans that are set along ridges that can have one.
    let parts: Vec<Option<u32>> = (0..surface.ridge_points.len())
        .map(|ridge| {
            fans.get(ridge)
                .copied()
                .flatten()
                .filter(|&m| m >= 1 && fan_fold(b, &ground, sides, is_fixed, ridge).is_ok())
        })
        .collect();
    let parts = &parts[..];
    let mut all = parts.to_vec();
    let mut folds = vec![0.0; all.len()];
    for ridge in 0..all.len() {
        if all[ridge].is_some() {
            continue;
        }
        if let Ok(fold) = fan_fold(b, &ground, sides, is_fixed, ridge) {
            let degrees = fold.to_degrees();
            if degrees > FAN_FOLD {
                folds[ridge] = degrees;
                // The outer faces of a fan are as long as the grid points
                // of the ridge are apart, and as wide as the arc of the
                // fold at the thickness of the layers, divided by its
                // parts. Narrow faces there are stretched faces for the
                // rest of the region to be filled from.
                let points = &surface.ridge_points[ridge];
                let length: f64 = points
                    .windows(2)
                    .map(|pair| norm(sub(b.at(pair[1]), b.at(pair[0]))))
                    .sum();
                let apart = length / (points.len().max(2) - 1) as f64;
                let thick = b.ridge_patches[ridge]
                    .and_then(|[p, _]| b.setting(p))
                    .map_or(0.0, |setting| setting.total());
                let by_size = if apart > 0.0 {
                    (thick * fold / apart).round()
                } else {
                    f64::INFINITY
                };
                let by_fold = (degrees / FAN_PART).round();
                all[ridge] = Some((by_fold.min(by_size) as u32).max(1));
            }
        }
    }
    let offered = |ridge: usize| parts[ridge].is_none() && all[ridge].is_some();
    if !(0..all.len()).any(offered) {
        return Vec::new();
    }
    fit_fans(b, parts, &mut all, &ground, is_fixed);
    // The needed ones get numbers that fit with them alone set.
    let needed = fans_needed(b, parts, &all, &ground, is_fixed);
    let mut few: Vec<Option<u32>> = (0..all.len())
        .map(|ridge| all[ridge].filter(|_| parts[ridge].is_some() || needed[ridge]))
        .collect();
    fit_fans(b, parts, &mut few, &ground, is_fixed);
    (0..all.len())
        .filter(|&ridge| parts[ridge].is_none())
        .filter_map(|ridge| {
            Some(FanCandidate {
                ridge,
                ridge_id: surface.ridge_ids.get(ridge).copied(),
                fold_deg: folds[ridge],
                parts: few[ridge].or(all[ridge])?,
                needed: needed[ridge],
            })
        })
        .collect()
}

/// Give the offered fans in `all` numbers of parts that fit each other
/// and the fans that are set (`parts`, which are in `all` too), and take
/// away those that cannot end.
fn fit_fans(
    b: &Builder,
    parts: &[Option<u32>],
    all: &mut [Option<u32>],
    ground: &FanGround,
    is_fixed: &dyn Fn(&Builder, u32) -> bool,
) {
    let surface = b.surface;
    // Fans that could not end are not offered; those that meet get
    // numbers of parts that fit each other and the fans that are there.
    // A ridge may be asked for other numbers at its two ends, so this is
    // tried a number of times only.
    for _ in 0..64 {
        let groups = fan_groups(b, all, &ground.ridges_at);
        let mut changed = false;
        'ridges: for (ridge, points) in surface.ridge_points.iter().enumerate() {
            if all[ridge].is_none() || points.first() == points.last() {
                continue;
            }
            for &c in [points.first(), points.last()].into_iter().flatten() {
                let corner = fan_corner(b, all, &groups, ground, is_fixed, c, true);
                let Ok(corner) = corner else {
                    if parts[ridge].is_none() {
                        all[ridge] = None;
                        changed = true;
                        break 'ridges;
                    }
                    continue;
                };
                // The pairs of fans that are to have as many parts: of
                // three, the two nearest in their numbers of which one
                // at least is offered.
                let set = |k: usize| parts[corner.ridges[k]].is_some();
                let pairs: Vec<(usize, usize)> = match corner.parts.len() {
                    2 => vec![(0, 1)],
                    3 if corner.misfit().is_some() => [(0, 1), (1, 2), (2, 0)]
                        .into_iter()
                        .filter(|&(i, j)| !set(i) || !set(j))
                        .min_by_key(|&(i, j)| {
                            (
                                corner.parts[i].abs_diff(corner.parts[j]),
                                corner.ridges[i].min(corner.ridges[j]),
                            )
                        })
                        .into_iter()
                        .collect(),
                    4 => vec![(0, 2), (1, 3)],
                    _ => Vec::new(),
                };
                for (i, j) in pairs {
                    let wanted = match (set(i), set(j)) {
                        (true, _) => corner.parts[i],
                        (_, true) => corner.parts[j],
                        _ => corner.parts[i].max(corner.parts[j]),
                    };
                    for k in [i, j] {
                        if corner.parts[k] != wanted && !set(k) {
                            all[corner.ridges[k]] = Some(wanted);
                            changed = true;
                        }
                    }
                }
                if changed {
                    // The groups and the numbers are found again.
                    break 'ridges;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// The offered fans that the fans that are set need (`set`, and `all`
/// with those offered): a fan ends only where it meets other fans (layers
/// 8.5, the ends), so where one of them cannot end, the fewest offered
/// ridges through that point with which it can are given fans, and where
/// those cannot end in turn. A help to set fans, as [`offer_fans`] is.
fn fans_needed(
    b: &Builder,
    set: &[Option<u32>],
    all: &[Option<u32>],
    ground: &FanGround,
    is_fixed: &dyn Fn(&Builder, u32) -> bool,
) -> Vec<bool> {
    let surface = b.surface;
    let mut needed = vec![false; all.len()];
    if set.iter().all(Option::is_none) {
        return needed;
    }
    let mut now = set.to_vec();
    // The ends where no offered fans help.
    let mut hopeless: BTreeSet<u32> = BTreeSet::new();
    loop {
        let groups = fan_groups(b, &now, &ground.ridges_at);
        let ends = |ridge: usize| {
            let points = &surface.ridge_points[ridge];
            let open = now[ridge].is_some() && points.first() != points.last();
            [points.first(), points.last()]
                .into_iter()
                .flatten()
                .copied()
                .filter(move |_| open)
        };
        let stuck = (0..now.len()).flat_map(ends).find(|&c| {
            !hopeless.contains(&c)
                && fan_corner(b, &now, &groups, ground, is_fixed, c, true).is_err()
        });
        let Some(c) = stuck else {
            return needed;
        };
        let offered: Vec<usize> = ground.ridges_at[&c]
            .iter()
            .copied()
            .filter(|&ridge| now[ridge].is_none() && all[ridge].is_some())
            .collect();
        // The fewest of them with which the fans can end there; of as
        // many, those that come first.
        let mut best: Option<Vec<usize>> = None;
        for subset in 1u32..1 << offered.len().min(16) {
            if best
                .as_ref()
                .is_some_and(|best| best.len() <= subset.count_ones() as usize)
            {
                continue;
            }
            let chosen: Vec<usize> = (0..offered.len())
                .filter(|&k| subset >> k & 1 == 1)
                .map(|k| offered[k])
                .collect();
            let mut trial = now.clone();
            for &ridge in &chosen {
                trial[ridge] = all[ridge];
            }
            let groups = fan_groups(b, &trial, &ground.ridges_at);
            if fan_corner(b, &trial, &groups, ground, is_fixed, c, true).is_ok() {
                best = Some(chosen);
            }
        }
        match best {
            Some(chosen) => {
                for ridge in chosen {
                    now[ridge] = all[ridge];
                    needed[ridge] = true;
                }
            }
            None => {
                hopeless.insert(c);
            }
        }
    }
}

/// Which ridges have a fan that can be made (layers 8.5): for every ridge
/// the parts of its fan, the groups of patches at the points of those
/// ridges, and the ridges that are set to have a fan and cannot.
#[allow(clippy::type_complexity)]
fn plan_fans(
    b: &Builder,
    fans: &[Option<u32>],
    sides: &[[bool; 2]],
    is_fixed: &dyn Fn(&Builder, u32) -> bool,
) -> (Vec<Option<u32>>, HashMap<u32, Vec<Vec<u32>>>, Vec<NoFan>) {
    let surface = b.surface;
    let mut parts: Vec<Option<u32>> = (0..surface.ridge_points.len())
        .map(|ridge| fans.get(ridge).copied().flatten().filter(|&m| m >= 1))
        .collect();
    let mut failed: Vec<NoFan> = Vec::new();
    if parts.iter().all(Option::is_none) {
        // Groups all the same, where layers that differ meet.
        let groups = fan_groups(b, &parts, &ridges_at_points(surface));
        return (parts, groups, failed);
    }
    let no_fan = |ridge: usize, why: String| NoFan {
        ridge,
        ridge_id: surface.ridge_ids.get(ridge).copied(),
        why,
    };
    let ground = FanGround::new(b);
    // Conditions 1 to 3, of the ridge alone.
    for (ridge, part) in parts.iter_mut().enumerate() {
        if part.is_none() {
            continue;
        }
        // Beside a patch without layers, or between layers that differ,
        // the setting is not used, and is no defect (8.5).
        if let Some([p, q]) = b.ridge_patches[ridge]
            && p != q
            && (b.setting(p).is_none() || b.setting(q).is_none() || differ(b, ridge))
        {
            *part = None;
            continue;
        }
        if let Err(why) = fan_fold(b, &ground, sides, is_fixed, ridge) {
            *part = None;
            failed.push(no_fan(ridge, why));
        }
    }
    // Condition 3, the ends. A fan that cannot be made changes the groups
    // at its ends, so the others are looked at again.
    loop {
        let groups = fan_groups(b, &parts, &ground.ridges_at);
        let mut bad: BTreeMap<usize, String> = BTreeMap::new();
        for (ridge, points) in surface.ridge_points.iter().enumerate() {
            if parts[ridge].is_none() || points.first() == points.last() {
                continue;
            }
            for &c in [points.first(), points.last()].into_iter().flatten() {
                if let Err(why) = fan_corner(b, &parts, &groups, &ground, is_fixed, c, false) {
                    bad.entry(ridge)
                        .or_insert(format!("its fan cannot end at {:?}: {why}", b.at(c)));
                }
            }
        }
        if bad.is_empty() {
            failed.sort_by_key(|fan| fan.ridge);
            return (parts, groups, failed);
        }
        for (ridge, why) in bad {
            parts[ridge] = None;
            failed.push(no_fan(ridge, why));
        }
    }
}

/// A face of no area added for a fan (layers 8.5), by the curves of its
/// corners: going around as the corners of the lower face of a cell do.
/// The curves of a face along a ridge start at its two points, the first
/// and the last at one and the two between at the other; those of a face
/// at a point where fans meet all start there.
struct AddedFace {
    curves: Vec<Curve>,
    /// As of the cells on the faces beside it.
    front: bool,
}

/// The curves between those of two groups at a point of a ridge with a
/// fan of `m` parts, from the group `from` to the group `to`, both ends
/// with them (layers 8.5). They are made once for a point and two groups.
#[allow(clippy::too_many_arguments)]
fn fan_curves(
    b: &mut Builder,
    made: &mut HashMap<(u32, u32, u32), Option<Vec<Curve>>>,
    own: &HashMap<(u32, u32), Curve>,
    no_curve: &mut std::collections::BTreeSet<u32>,
    v: u32,
    from: u32,
    to: u32,
    m: u32,
) -> Option<Vec<Curve>> {
    let (low, high) = (from.min(to), from.max(to));
    if let std::collections::hash_map::Entry::Vacant(entry) = made.entry((v, low, high)) {
        let curves = (|| {
            let (first, last) = (own.get(&(v, low))?.clone(), own.get(&(v, high))?.clone());
            let at = b.at(v);
            let mut curves = vec![first.clone()];
            for j in 1..m {
                let mut curve = vec![v];
                let mut points = Vec::new();
                for k in 1..first.len() {
                    let Some(way) = rot(
                        sub(b.at(first[k]), at),
                        sub(b.at(last[k]), at),
                        f64::from(j) / f64::from(m),
                    ) else {
                        no_curve.insert(v);
                        return None;
                    };
                    points.push(add(at, way));
                }
                for point in points {
                    curve.push(b.points.len() as u32);
                    b.points.push(point);
                }
                curves.push(Rc::new(curve));
            }
            curves.push(last);
            Some(curves)
        })();
        entry.insert(curves);
    }
    let mut curves = made[&(v, low, high)].clone()?;
    if curves.len() != m as usize + 1 {
        return None;
    }
    if from > to {
        curves.reverse();
    }
    Some(curves)
}

/// Add the faces of the fans (layers 8.5): along the ridges that have
/// one, and around the points where three or four of them meet. The
/// curves between those of the patches are made on the way.
fn add_fans(
    b: &mut Builder,
    parts: &[Option<u32>],
    groups: &HashMap<u32, Vec<Vec<u32>>>,
    own: &HashMap<(u32, u32), Curve>,
    sides: &[[bool; 2]],
    is_fixed: &dyn Fn(&Builder, u32) -> bool,
    no_curve: &mut std::collections::BTreeSet<u32>,
) -> Vec<AddedFace> {
    let mut added = Vec::new();
    if parts.iter().all(Option::is_none) {
        return added;
    }
    let surface = b.surface;
    let ground = FanGround::new(b);
    let key_of = |patch: u32, v: u32| -> Option<u32> {
        groups
            .get(&v)?
            .iter()
            .find(|group| group.contains(&patch))
            .map(|group| group[0])
    };
    let mut made: HashMap<(u32, u32, u32), Option<Vec<Curve>>> = HashMap::new();
    // Along the ridges.
    for (ridge, points) in surface.ridge_points.iter().enumerate() {
        let (Some(m), Some([p, q])) = (parts[ridge], b.ridge_patches[ridge]) else {
            continue;
        };
        // The curves of every grid point, from the side of `p` to that
        // of `q`.
        let along: Vec<Option<Vec<Curve>>> = points
            .iter()
            .map(|&g| {
                let (from, to) = (key_of(p, g)?, key_of(q, g)?);
                fan_curves(b, &mut made, own, no_curve, g, from, to, m)
            })
            .collect();
        for (k, pair) in points.windows(2).enumerate() {
            let (g, h) = (pair[0], pair[1]);
            let (Some(at_g), Some(at_h)) = (&along[k], &along[k + 1]) else {
                continue;
            };
            let Some(tp) = ground.triangle(b, g, h, p) else {
                continue;
            };
            // The way the edge goes in the face of `p`, seen from the
            // side that is filled.
            let tri = surface.mesh.triangles[tp as usize];
            let i = tri.iter().position(|&v| v == g).expect("a corner");
            let forward = tri[(i + 1) % 3] == h;
            let front = sides[tp as usize][0];
            let (first, second) = if forward == front {
                (at_g, at_h)
            } else {
                (at_h, at_g)
            };
            for j in 0..m as usize {
                added.push(AddedFace {
                    curves: vec![
                        second[j + 1].clone(),
                        first[j + 1].clone(),
                        first[j].clone(),
                        second[j].clone(),
                    ],
                    front,
                });
            }
        }
    }
    // Around the points where three or four fans meet.
    let mut corners: Vec<u32> = surface
        .ridge_points
        .iter()
        .enumerate()
        .filter(|(ridge, points)| parts[*ridge].is_some() && points.first() != points.last())
        .flat_map(|(_, points)| [points.first(), points.last()])
        .flatten()
        .copied()
        .filter(|c| groups.get(c).is_some_and(|at| at.len() >= 3))
        .collect();
    corners.sort_unstable();
    corners.dedup();
    for c in corners {
        let Ok(corner) = fan_corner(b, parts, groups, &ground, is_fixed, c, false) else {
            continue;
        };
        let n = corner.keys.len();
        // The end of one fan alone (8.5, the ends (4) and (5)): nothing to
        // add.
        if n < 3 {
            continue;
        }
        // Turn the groups so that the fans between the first two and
        // between the last two (of four: and those across) are those
        // that may differ from the rest.
        let turn = if n == 3 {
            let fits: Vec<usize> = (0..3)
                .filter(|&t| corner.parts[(t + 1) % 3] == corner.parts[(t + 2) % 3])
                .collect();
            // With three alike, the pole is the group of the patch with
            // the least number.
            match fits.iter().min_by_key(|&&t| corner.keys[(t + 2) % 3]) {
                Some(&t) => t,
                None => continue,
            }
        } else {
            0
        };
        let key = |k: usize| corner.keys[(turn + k) % n];
        let part = |k: usize| corner.parts[(turn + k) % n];
        let (q, r) = (part(0), part(1));
        let front = b.point_faces[c as usize]
            .first()
            .and_then(|&f| b.normals[f as usize])
            .is_none_or(|(_, front)| front);
        // The curves on the sides of the patch of curves.
        let low = fan_curves(b, &mut made, own, no_curve, c, key(0), key(1), q);
        let (left, right, high) = if n == 3 {
            (
                fan_curves(b, &mut made, own, no_curve, c, key(0), key(2), r),
                fan_curves(b, &mut made, own, no_curve, c, key(1), key(2), r),
                None,
            )
        } else {
            (
                fan_curves(b, &mut made, own, no_curve, c, key(0), key(3), r),
                fan_curves(b, &mut made, own, no_curve, c, key(1), key(2), r),
                fan_curves(b, &mut made, own, no_curve, c, key(3), key(2), q),
            )
        };
        let (Some(low), Some(left), Some(right)) = (low, left, right) else {
            continue;
        };
        if n == 4 && high.is_none() {
            continue;
        }
        let at = b.at(c);
        let (q, r) = (q as usize, r as usize);
        // Row `i` of the curves, from the fan between the first two
        // groups (`i = 0`) to the group or the fan across from it.
        let mut rows: Vec<Vec<Curve>> = vec![low.clone()];
        let mut whole = true;
        for i in 1..=r {
            if i == r {
                rows.push(match &high {
                    Some(high) => high.clone(),
                    None => vec![left[r].clone(); q + 1],
                });
                break;
            }
            let mut row = vec![left[i].clone()];
            for j in 1..q {
                let mut points = Vec::new();
                for k in 1..low[0].len() {
                    let way = |curve: &Curve| sub(b.at(curve[k]), at);
                    let across = match &high {
                        Some(high) => Some(way(&high[j])),
                        None => Some(way(&left[r])),
                    };
                    let found =
                        across.and_then(|across| rot(way(&low[j]), across, i as f64 / r as f64));
                    match found {
                        Some(way) => points.push(add(at, way)),
                        None => whole = false,
                    }
                }
                let mut curve = vec![c];
                for point in points {
                    curve.push(b.points.len() as u32);
                    b.points.push(point);
                }
                row.push(Rc::new(curve));
            }
            row.push(right[i].clone());
            rows.push(row);
        }
        if !whole {
            no_curve.insert(c);
            continue;
        }
        for i in 0..r {
            for j in 0..q {
                let curves = if n == 3 && i + 1 == r {
                    vec![
                        rows[r][0].clone(),
                        rows[i][j + 1].clone(),
                        rows[i][j].clone(),
                    ]
                } else {
                    vec![
                        rows[i + 1][j].clone(),
                        rows[i + 1][j + 1].clone(),
                        rows[i][j + 1].clone(),
                        rows[i][j].clone(),
                    ]
                };
                added.push(AddedFace { curves, front });
            }
        }
    }
    added
}

/// What [`build`] makes: the cells before their outer faces are found.
struct Built {
    points: Vec<Vec3>,
    prisms: Vec<[u32; 6]>,
    hexahedra: Vec<[u32; 8]>,
    tets: Vec<[u32; 4]>,
    pyramids: Vec<[u32; 5]>,
    /// For every prism, then every hexahedron, tetrahedron and pyramid,
    /// whether the region that is filled lies in front of the face of the
    /// surface it stands over.
    front: Vec<bool>,
    /// For each of them, the patch it stands over.
    patches: Vec<u32>,
    /// The upper faces of the cells, by their keys.
    top_faces: std::collections::HashSet<[u32; 4]>,
    /// The sides left open (8.2 (b)), by their keys.
    left_open: std::collections::HashSet<[u32; 4]>,
    refused: Vec<(u32, String)>,
    differing: Vec<DifferingLayers>,
    missing_bands: Vec<MissingBand>,
    no_fans: Vec<NoFan>,
    fan_candidates: Vec<FanCandidate>,
    no_curve: Vec<u32>,
    turned: Vec<u32>,
    turned_in_fans: Vec<u32>,
}

/// A band (layers 8.2): the first `n` layers along a ridge on the patch
/// beside it, as growth curves of the grid points of the ridge.
struct Band {
    /// For every grid point of the ridge, its points from the ridge up.
    curves: Vec<Curve>,
    /// The quadrilaterals of the band, as faces of the surface.
    faces: Vec<u32>,
}

struct Builder<'a> {
    surface: &'a SurfaceMesh,
    settings: &'a [Option<LayerSetting>],
    faces: Vec<SurfaceFace>,
    /// For every face of a patch with layers: its unit normal towards the
    /// side that is filled, and whether that side is its front.
    normals: Vec<Option<(Vec3, bool)>>,
    /// The faces with layers at every point of the surface.
    point_faces: Vec<Vec<u32>>,
    points: Vec<Vec3>,
    bands: BTreeMap<(usize, u32), Band>,
    /// Rule (a) of 8.2: the curve a grid point of a ridge has for the faces
    /// of a patch, which is on the band of the patch across the ridge.
    on_ridge: HashMap<(u32, u32), Curve>,
    /// The bands a point of a patch is a point of, where the patch across
    /// the ridge has a band too (8.4): the ridge, the place of the point's
    /// root among the grid points, and its layer.
    in_band: HashMap<(u32, u32), Vec<InBand>>,
    /// For every ridge, the two patches beside it.
    ridge_patches: Vec<Option<[u32; 2]>>,
    /// The curves that 8.2 and 8.4 decide, by patch and point.
    fixed: HashMap<(u32, u32), Option<Curve>>,
    /// Points where the bands along two ridges give the faces of a patch
    /// two curves: they have none (8.5).
    broken: std::collections::BTreeSet<(u32, u32)>,
    /// The ridges between a patch with layers and one without on which
    /// the sides of the layers are left open (8.2 (b)).
    open_ridges: BTreeSet<usize>,
}

impl<'a> Builder<'a> {
    fn setting(&self, patch: u32) -> Option<LayerSetting> {
        self.settings.get(patch as usize).copied().flatten()
    }

    fn at(&self, v: u32) -> Vec3 {
        self.points[v as usize]
    }

    fn ridge_name(&self, ridge: usize) -> String {
        match self.surface.ridge_ids.get(ridge) {
            Some(id) => format!("ridge {id}"),
            None => "a ridge".to_string(),
        }
    }

    /// The other patch beside a ridge.
    fn across(&self, ridge: usize, patch: u32) -> Option<u32> {
        let [a, b] = self.ridge_patches[ridge]?;
        if a == patch {
            Some(b)
        } else if b == patch {
            Some(a)
        } else {
            None
        }
    }

    /// The band along `ridge` on `patch`, of `n` layers: from every edge
    /// of the ridge up through the quadrilaterals of the layers the
    /// surface has there (layers 8.2). `None` where a quadrilateral is
    /// missing.
    fn walk(
        &self,
        ridge: usize,
        patch: u32,
        n: usize,
        edge_faces: &HashMap<(u32, u32), Vec<u32>>,
        layer_face: &[bool],
    ) -> Option<Band> {
        let grid = &self.surface.ridge_points[ridge];
        let segments = grid.len().checked_sub(1)?;
        let mut curves: Vec<Option<Vec<u32>>> = vec![None; grid.len()];
        let mut faces = Vec::with_capacity(segments * n);
        let mut put = |i: usize, curve: Vec<u32>| match &curves[i] {
            Some(old) => *old == curve,
            None => {
                curves[i] = Some(curve);
                true
            }
        };
        for s in 0..segments {
            let (mut a, mut b) = (grid[s], grid[s + 1]);
            let (mut left, mut right) = (vec![a], vec![b]);
            let mut before = u32::MAX;
            for _ in 0..n {
                let entered = before;
                let mut next = edge_faces
                    .get(&(a.min(b), a.max(b)))?
                    .iter()
                    .copied()
                    .filter(|&f| {
                        f != entered
                            && layer_face[f as usize]
                            && self.faces[f as usize].patch == patch
                    });
                let f = next.next()?;
                if next.next().is_some() {
                    return None;
                }
                let corners = &self.faces[f as usize].corners;
                let i = corners.iter().position(|&v| v == a)?;
                // The edge across the quadrilateral from the one it was
                // entered by.
                (a, b) = if corners[(i + 1) % 4] == b {
                    (corners[(i + 3) % 4], corners[(i + 2) % 4])
                } else if corners[(i + 3) % 4] == b {
                    (corners[(i + 1) % 4], corners[(i + 2) % 4])
                } else {
                    return None;
                };
                left.push(a);
                right.push(b);
                faces.push(f);
                before = f;
            }
            if !put(s, left) || !put(s + 1, right) {
                return None;
            }
        }
        // A ridge that is a loop has its first grid point again at its end.
        if grid.first() == grid.last() && curves.first() != curves.last() {
            return None;
        }
        Some(Band {
            curves: curves
                .into_iter()
                .map(|c| c.map(Rc::new))
                .collect::<Option<_>>()?,
            faces,
        })
    }

    /// The curve that 8.2 (a) or 8.4 gives a point for the faces of a
    /// patch, if they give one.
    fn fixed_curve(&mut self, patch: u32, point: u32) -> Option<Curve> {
        if let Some(known) = self.fixed.get(&(patch, point)) {
            return known.clone();
        }
        let curve = self.find_fixed(patch, point);
        self.fixed.insert((patch, point), curve.clone());
        curve
    }

    fn find_fixed(&mut self, patch: u32, point: u32) -> Option<Curve> {
        if let Some(curve) = self.on_ridge.get(&(patch, point)) {
            return Some(curve.clone());
        }
        let candidates = self.in_band.get(&(patch, point))?.clone();
        let other = |b: &Self, ridge: usize| b.across(ridge, patch).expect("a patch across");
        // A patch with layers and a smaller number makes the points of
        // the block (8.4); this patch takes them from it.
        let lower = candidates
            .iter()
            .map(|&(ridge, i, j)| (other(self, ridge), ridge, i, j))
            .filter(|&(across, ..)| across < patch && self.setting(across).is_some())
            .min();
        if let Some((across, ridge, i, j)) = lower {
            let theirs = self.bands[&(ridge, across)].curves[i].clone();
            let mut curve = Vec::with_capacity(theirs.len());
            for &q in theirs.iter() {
                curve.push(self.fixed_curve(across, q)?[j]);
            }
            return Some(Rc::new(curve));
        }
        // Its own points: beside the band across the ridge, moved as that
        // band's curve of the same root goes.
        let (across, ridge, i, _) = candidates
            .iter()
            .map(|&(ridge, i, j)| (other(self, ridge), ridge, i, j))
            .min()?;
        let theirs = self.bands[&(ridge, across)].curves[i].clone();
        let root = self.at(theirs[0]);
        let from = self.at(point);
        let mut curve = vec![point];
        for &q in &theirs[1..] {
            curve.push(self.points.len() as u32);
            self.points.push(add(from, sub(self.at(q), root)));
        }
        Some(Rc::new(curve))
    }

    /// The base direction and `μ` at a point (layers 8.3), from the faces
    /// with layers around it.
    fn base(&self, point: u32) -> (Vec3, f64) {
        let normals: Vec<Vec3> = self.point_faces[point as usize]
            .iter()
            .map(|&f| self.normals[f as usize].expect("a face with layers").0)
            .collect();
        most_normal(&normals)
    }

    /// The base direction of a point from the faces of one patch alone
    /// (layers 8.3, `d_0^P`), if the patch has faces with layers there.
    fn base_in(&self, patch: u32, point: u32) -> Option<(Vec3, f64)> {
        self.base_of(&[patch], point)
    }

    /// The base direction of a point from the faces of some patches alone
    /// (layers 8.3), if they have faces with layers there.
    fn base_of(&self, patches: &[u32], point: u32) -> Option<(Vec3, f64)> {
        let normals: Vec<Vec3> = self.point_faces[point as usize]
            .iter()
            .filter(|&&f| patches.contains(&self.faces[f as usize].patch))
            .map(|&f| self.normals[f as usize].expect("a face with layers").0)
            .collect();
        (!normals.is_empty()).then(|| most_normal(&normals))
    }

    /// Whether the faces with layers at a point are of more than one
    /// patch.
    fn between_patches(&self, point: u32) -> bool {
        let faces = &self.point_faces[point as usize];
        faces
            .iter()
            .any(|&f| self.faces[f as usize].patch != self.faces[faces[0] as usize].patch)
    }
}

/// Make the layers on the patches of `surface` that have a setting in
/// `settings` (layers 8.1, steps 1 to 4). `sides` tells, for every triangle
/// of the surface, whether the region in front of it and the one behind it
/// are filled.
fn build(
    surface: &SurfaceMesh,
    settings: &[Option<LayerSetting>],
    fans: &[Option<u32>],
    sides: &[[bool; 2]],
    in_plane: &HashMap<u32, usize>,
) -> Result<Built, Error> {
    let mesh = &surface.mesh;
    let faces = surface_faces(surface);
    // Step 1: the side of every face with layers that is filled. A patch
    // with a face that has no side to fill, or no area, gets no layers: it
    // is a defect, and the others are made without it (8.1).
    let mut facing: Vec<Option<(Vec3, bool)>> = vec![None; faces.len()];
    let mut refused: BTreeMap<u32, String> = BTreeMap::new();
    for (f, face) in faces.iter().enumerate() {
        let set = settings.get(face.patch as usize).copied().flatten();
        if set.is_none() || refused.contains_key(&face.patch) {
            continue;
        }
        let front = match sides[face.triangle as usize] {
            [true, false] => true,
            [false, true] => false,
            [true, true] => {
                refused.insert(
                    face.patch,
                    "the regions on both sides of it are filled".into(),
                );
                continue;
            }
            [false, false] => {
                refused.insert(face.patch, "no region beside it is filled".into());
                continue;
            }
        };
        let c: Vec<Vec3> = face
            .corners
            .iter()
            .map(|&v| mesh.points[v as usize])
            .collect();
        let normal = if c.len() == 3 {
            cross(sub(c[1], c[0]), sub(c[2], c[0]))
        } else {
            cross(sub(c[2], c[0]), sub(c[3], c[1]))
        };
        let Some(normal) = unit(normal) else {
            refused.insert(
                face.patch,
                format!("a face of it at {:?} has no area", c[0]),
            );
            continue;
        };
        facing[f] = Some((if front { normal } else { scale(normal, -1.0) }, front));
    }
    let settings: Vec<Option<LayerSetting>> = settings
        .iter()
        .enumerate()
        .map(|(p, set)| set.filter(|_| !refused.contains_key(&(p as u32))))
        .collect();
    let mut b = Builder {
        surface,
        settings: &settings,
        normals: vec![None; faces.len()],
        point_faces: vec![Vec::new(); mesh.points.len()],
        faces,
        points: mesh.points.clone(),
        bands: BTreeMap::new(),
        on_ridge: HashMap::new(),
        in_band: HashMap::new(),
        ridge_patches: Vec::new(),
        fixed: HashMap::new(),
        broken: std::collections::BTreeSet::new(),
        open_ridges: BTreeSet::new(),
    };
    for f in 0..b.faces.len() {
        if b.setting(b.faces[f].patch).is_none() {
            continue;
        }
        for &v in &b.faces[f].corners {
            b.point_faces[v as usize].push(f as u32);
        }
        b.normals[f] = Some(facing[f].expect("a face of a patch that is not refused"));
    }
    let refused: Vec<(u32, String)> = refused.into_iter().collect();
    // The faces at every edge.
    let mut edge_faces: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (f, face) in b.faces.iter().enumerate() {
        let m = face.corners.len();
        for k in 0..m {
            let (u, v) = (face.corners[k], face.corners[(k + 1) % m]);
            edge_faces
                .entry((u.min(v), u.max(v)))
                .or_default()
                .push(f as u32);
        }
    }
    // The faces of the layers the surface has along its ridges.
    let mut quad_face = vec![u32::MAX; surface.quads.corners.len()];
    for (f, face) in surface.faces().iter().enumerate() {
        if let Face::Quad(q) = face {
            quad_face[*q as usize] = f as u32;
        }
    }
    let mut layer_face = vec![false; b.faces.len()];
    for &q in &surface.layers.quads {
        layer_face[quad_face[q as usize] as usize] = true;
    }
    // Step 2: the two patches beside every ridge, and the bands.
    b.ridge_patches = surface
        .ridge_points
        .iter()
        .map(|grid| {
            let (u, v) = (*grid.first()?, *grid.get(1)?);
            match edge_faces.get(&(u.min(v), u.max(v)))?[..] {
                [f, g] => Some([b.faces[f as usize].patch, b.faces[g as usize].patch]),
                _ => None,
            }
        })
        .collect();
    // Why a patch has no band along a ridge, for the messages.
    let mut no_band: BTreeMap<(usize, u32), String> = BTreeMap::new();
    let ground = FanGround::new(&b);
    // The ridges that fold inwards (8.2), as seen from a patch with layers
    // beside them; those whose folds cannot be told are taken as such.
    let mut inward: BTreeSet<usize> = BTreeSet::new();
    let mut differing: Vec<DifferingLayers> = Vec::new();
    for ridge in 0..surface.ridge_points.len() {
        let Some([p, q]) = b.ridge_patches[ridge] else {
            continue;
        };
        if p == q {
            continue;
        }
        let folds = [p, q]
            .into_iter()
            .find(|&patch| b.setting(patch).is_some())
            .and_then(|patch| ridge_folds(&b, &ground, sides, ridge, patch));
        let outwards = folds
            .as_ref()
            .is_some_and(|folds| !folds.is_empty() && folds.iter().all(|&f| f == Fold::Outwards));
        if folds.is_none_or(|folds| folds.contains(&Fold::Inwards)) {
            inward.insert(ridge);
        }
        // Layers that differ meet here (8.2): each side has its own curves,
        // with no band and no curve shared. Where the ridge folds outwards
        // their sides are left open; elsewhere they would run into each
        // other, which is a defect.
        if let (Some(mine), Some(theirs)) = (b.setting(p), b.setting(q))
            && mine != theirs
        {
            if outwards {
                b.open_ridges.insert(ridge);
            } else {
                differing.push(DifferingLayers {
                    ridge,
                    ridge_id: surface.ridge_ids.get(ridge).copied(),
                    patches: [p, q],
                    settings: [mine, theirs],
                });
            }
            continue;
        }
        for (on, wanted) in [(p, b.setting(q)), (q, b.setting(p))] {
            let Some(wanted) = wanted else {
                continue;
            };
            // Layers on the surface along a ridge that folds outwards are
            // no band: the layers on it would turn inside out (8.2).
            if outwards {
                continue;
            }
            let made: Vec<_> = surface
                .layers
                .sides
                .iter()
                .filter(|side| side.place == ridge && side.patch == on)
                .collect();
            let why = match made[..] {
                [] => "it has none",
                [side]
                    if side.first_height != wanted.first_height || side.growth != wanted.growth =>
                {
                    "they have another first height or growth"
                }
                [_] => match b.walk(ridge, on, wanted.layers as usize, &edge_faces, &layer_face) {
                    Some(band) => {
                        b.bands.insert((ridge, on), band);
                        continue;
                    }
                    None => "they do not have as many layers at every grid point of the ridge",
                },
                _ => "the patch is on both sides of the ridge",
            };
            no_band.insert((ridge, on), why.to_string());
        }
    }
    let mut layered: Vec<u32> = (0..settings.len() as u32)
        .filter(|&p| b.setting(p).is_some())
        .collect();
    layered.sort_unstable();
    let mut missing_bands: Vec<MissingBand> = Vec::new();
    let missing =
        |b: &Builder, ridge: usize, patch: u32, for_patch: u32, why: Option<&String>| MissingBand {
            ridge,
            ridge_id: b.surface.ridge_ids.get(ridge).copied(),
            patch,
            for_patch,
            setting: b.setting(for_patch).expect("a patch with layers"),
            why: why.map_or_else(|| "it has none".to_string(), String::clone),
        };
    // The ridges beside patches with layers: which of (a) and (b) of 8.2.
    // Between layers that differ, neither: their curves are their own.
    let mut shared: Vec<usize> = Vec::new();
    for ridge in 0..surface.ridge_points.len() {
        let Some([p, q]) = b.ridge_patches[ridge] else {
            continue;
        };
        if p == q || differ(&b, ridge) {
            continue;
        }
        for (patch, across) in [(p, q), (q, p)] {
            if b.setting(patch).is_none() {
                continue;
            }
            let theirs = b.bands.contains_key(&(ridge, across));
            let mine = b.bands.contains_key(&(ridge, patch));
            if !theirs {
                if b.setting(across).is_none() {
                    // Nothing bears the side of the layers here: the grid
                    // points of the ridge get curves as other points do.
                    // Where the ridge folds inwards the side would come
                    // near the patch across, which needs a band; elsewhere
                    // the side is left open (8.2 (b)).
                    if inward.contains(&ridge) {
                        missing_bands.push(missing(
                            &b,
                            ridge,
                            across,
                            patch,
                            no_band.get(&(ridge, across)),
                        ));
                    } else {
                        b.open_ridges.insert(ridge);
                    }
                    continue;
                }
                if mine {
                    // A band on one side alone makes no block: the ridge
                    // is as one without bands.
                    missing_bands.push(missing(
                        &b,
                        ridge,
                        across,
                        patch,
                        no_band.get(&(ridge, across)),
                    ));
                    shared.push(ridge);
                } else if patch < across {
                    shared.push(ridge);
                }
                continue;
            }
            if b.setting(across).is_some() && !mine {
                // The other way around of the case above; it is told there.
                continue;
            }
            let band = &b.bands[&(ridge, across)];
            for (&g, curve) in surface.ridge_points[ridge].iter().zip(&band.curves) {
                if let Some(old) = b.on_ridge.insert((patch, g), curve.clone())
                    && old != *curve
                {
                    // The layers on the surface along two ridges give the
                    // point two curves.
                    b.broken.insert((patch, g));
                }
            }
            if mine {
                for (i, curve) in b.bands[&(ridge, patch)].curves.iter().enumerate() {
                    for (j, &v) in curve.iter().enumerate().skip(1) {
                        let places = b.in_band.entry((patch, v)).or_default();
                        if !places.iter().any(|&(r, _, l)| r == ridge && l == j) {
                            places.push((ridge, i, j));
                        }
                    }
                }
            }
        }
    }
    // Step 3: the curves that 8.2 and 8.4 decide, patch by patch and face
    // by face.
    let corners_of: Vec<(u32, u32)> = layered
        .iter()
        .flat_map(|&patch| {
            b.faces
                .iter()
                .filter(move |face| face.patch == patch)
                .flat_map(move |face| face.corners.iter().map(move |&v| (patch, v)))
        })
        .collect();
    for &(patch, v) in &corners_of {
        b.fixed_curve(patch, v);
    }
    // A ridge between two patches with layers that has no bands: its grid
    // points have one curve for both patches (8.2 (b)).
    for &ridge in &shared {
        let [p, q] = b.ridge_patches[ridge].expect("two patches");
        let mut differ = false;
        for &g in &surface.ridge_points[ridge] {
            let (mine, theirs) = (b.fixed_curve(p, g), b.fixed_curve(q, g));
            if mine == theirs {
                continue;
            }
            differ = true;
            // Each patch keeps its own; one without takes the other's.
            match (mine, theirs) {
                (Some(curve), None) => b.fixed.insert((q, g), Some(curve)),
                (None, Some(curve)) => b.fixed.insert((p, g), Some(curve)),
                _ => None,
            };
        }
        // The ridge ends in layers on the surface, and needs them along
        // it on both of its sides.
        if differ {
            for (on, other) in [(p, q), (q, p)] {
                if !missing_bands
                    .iter()
                    .any(|band| band.ridge == ridge && band.patch == on)
                {
                    missing_bands.push(missing(&b, ridge, on, other, no_band.get(&(ridge, on))));
                }
            }
        }
    }
    missing_bands.sort_by_key(|band| (band.ridge, band.patch));
    let mut no_curve: std::collections::BTreeSet<u32> = b.broken.iter().map(|&(_, v)| v).collect();
    // The points with layers, and the setting at each.
    let with_layers: Vec<u32> = (0..mesh.points.len() as u32)
        .filter(|&v| !b.point_faces[v as usize].is_empty())
        .collect();
    // The setting of the layers of a group at a point: the patches of a
    // group have the same (8.3), and so do all at a point without groups.
    let setting_at = |b: &Builder, (v, key): (u32, u32)| {
        let patch = if key == u32::MAX {
            b.faces[b.point_faces[v as usize][0] as usize].patch
        } else {
            key
        };
        b.setting(patch).expect("a patch with layers")
    };
    // The fans (8.5): which ridges have one that can be made, and the
    // groups of patches at their points.
    let is_fixed = |b: &Builder, v: u32| {
        b.point_faces[v as usize]
            .iter()
            .any(|&f| matches!(b.fixed.get(&(b.faces[f as usize].patch, v)), Some(Some(_))))
    };
    let (fan_parts, groups, no_fans) = plan_fans(&b, fans, sides, &is_fixed);
    // The ridges that could have a fan and are not set to have one.
    let fan_candidates: Vec<FanCandidate> = offer_fans(&b, sides, &is_fixed, fans)
        .into_iter()
        .filter(|offer| fans.get(offer.ridge).copied().flatten().is_none())
        .collect();
    // The group of a patch at a point is told by the least of its
    // patches; a point without fans has one group.
    let key_of = |patch: u32, v: u32| -> u32 {
        groups
            .get(&v)
            .and_then(|at| at.iter().find(|group| group.contains(&patch)))
            .map_or(u32::MAX, |group| group[0])
    };
    // The base directions (8.3), by point and group.
    let mut bases: BTreeMap<(u32, u32), (Vec3, f64)> = BTreeMap::new();
    for &v in &with_layers {
        match groups.get(&v) {
            Some(at) => {
                for group in at {
                    if let Some(base) = b.base_of(group, v) {
                        bases.insert((v, group[0]), base);
                    }
                }
            }
            None => {
                bases.insert((v, u32::MAX), b.base(v));
            }
        }
    }
    // The tilts are decided where ridges end first, then along the
    // ridges, then inside the patches (8.3).
    let free: Vec<(u32, u32)> = bases
        .keys()
        .copied()
        .filter(|&(v, _)| !is_fixed(&b, v))
        .collect();
    let mut ends = vec![false; mesh.points.len()];
    for points in &surface.ridge_points {
        if let (Some(&first), Some(&last)) = (points.first(), points.last())
            && first != last
        {
            ends[first as usize] = true;
            ends[last as usize] = true;
        }
    }
    // Whether the group of a point is of one patch alone.
    let alone = |b: &Builder, (v, key): (u32, u32)| match groups.get(&v) {
        Some(at) => at
            .iter()
            .find(|group| group[0] == key)
            .is_some_and(|group| group.len() == 1),
        None => !b.between_patches(v),
    };
    // The tilts found so far, of points whose curves are not decided by
    // 8.2 and 8.4.
    let mut tilt_of: HashMap<(u32, u32), Vec3> = HashMap::new();
    // The way the curve of a point goes for the faces of a patch, as far
    // as it is decided.
    let going =
        |b: &Builder, tilt_of: &HashMap<(u32, u32), Vec3>, patch: u32, v: u32| -> Option<Vec3> {
            match b.fixed.get(&(patch, v)) {
                Some(Some(curve)) => Some(sub(b.at(*curve.last().expect("a curve")), b.at(v))),
                _ if is_fixed(b, v) => None,
                _ => {
                    let slot = (v, key_of(patch, v));
                    match bases.get(&slot) {
                        Some(&(d0, mu)) if mu > 0.0 => {
                            Some(add(d0, tilt_of.get(&slot).copied().unwrap_or([0.0; 3])))
                        }
                        _ => None,
                    }
                }
            }
        };
    // A point of a border in a face of an outer box (layers 8.3): its
    // curve lies in the face. Its tilt is what brings its base direction
    // into the face; the tilts along the ridges that end there and inside
    // the patches follow it as they follow those where ridges end.
    for (&slot, &(d0, mu)) in &bases {
        let (v, _) = slot;
        let Some(&axis) = in_plane.get(&v) else {
            continue;
        };
        if is_fixed(&b, v) || mu.partial_cmp(&0.0) != Some(Ordering::Greater) {
            continue;
        }
        if let Some(tilt) = tilt_into_face(d0, axis) {
            tilt_of.insert(slot, tilt);
        }
    }
    // Along the ridges whose two patches share one curve: between the
    // tilts at their ends.
    for (ridge, points) in surface.ridge_points.iter().enumerate() {
        let Some([p, q]) = b.ridge_patches[ridge] else {
            continue;
        };
        let (Some(setting), Some(_)) = (b.setting(p), b.setting(q)) else {
            continue;
        };
        if fan_parts[ridge].is_some() {
            continue;
        }
        let reach = TILT_REACH * setting.total();
        let mut inner: Vec<u32> = points
            .iter()
            .copied()
            .filter(|&v| {
                !is_fixed(&b, v)
                    && !ends[v as usize]
                    && !groups.contains_key(&v)
                    && b.between_patches(v)
            })
            .collect();
        inner.sort_unstable();
        inner.dedup();
        if inner.is_empty() || reach.partial_cmp(&0.0) != Some(Ordering::Greater) {
            continue;
        }
        let unknown: HashMap<u32, usize> = inner.iter().enumerate().map(|(k, &v)| (v, k)).collect();
        let mut system = TiltSystem::new(inner.len());
        for pair in points.windows(2) {
            let length = norm(sub(b.at(pair[1]), b.at(pair[0])));
            if length.partial_cmp(&0.0) != Some(Ordering::Greater) {
                continue;
            }
            for (x, y) in [(pair[0], pair[1]), (pair[1], pair[0])] {
                let Some(&row) = unknown.get(&x) else {
                    continue;
                };
                system.diagonal[row] += 0.5 * length / (reach * reach);
                let value = match unknown.get(&y) {
                    Some(&column) => Err(column),
                    // As the two patches of the ridge see the curve of
                    // its end.
                    None => Ok(tilt_towards(
                        b.base_of(&[p, q], y).map(|base| base.0),
                        going(&b, &tilt_of, p, y).or_else(|| going(&b, &tilt_of, q, y)),
                    )),
                };
                system.join(row, 1.0 / length, value);
            }
        }
        for (&v, tilt) in inner.iter().zip(system.solve()) {
            let (d0, _) = bases[&(v, u32::MAX)];
            tilt_of.insert((v, u32::MAX), sub(tilt, scale(d0, dot(tilt, d0))));
        }
    }
    // Inside the patches: between the tilts on their ridges.
    let inside: Vec<(u32, u32)> = free
        .iter()
        .copied()
        .filter(|&slot| alone(&b, slot) && !in_plane.contains_key(&slot.0))
        .collect();
    let place: HashMap<(u32, u32), usize> = inside
        .iter()
        .enumerate()
        .map(|(k, &slot)| (slot, k))
        .collect();
    let on_faces = face_tilts(
        &b,
        inside.len(),
        &|patch, v| place.get(&(v, key_of(patch, v))).copied(),
        &|b, patch, y| {
            tilt_towards(
                b.base_in(patch, y).map(|base| base.0),
                going(b, &tilt_of, patch, y),
            )
        },
    );
    for (&slot, tilt) in inside.iter().zip(on_faces) {
        tilt_of.insert(slot, tilt);
    }
    // The curves of the other points, straight (8.3): one for every
    // group of patches at a point.
    let mut own: HashMap<(u32, u32), Curve> = HashMap::new();
    for &slot in &free {
        let (v, _) = slot;
        let (d0, mu) = bases[&slot];
        if mu.partial_cmp(&0.0) != Some(Ordering::Greater) {
            // No direction is seen from all the faces around the point.
            no_curve.insert(v);
            continue;
        }
        let tilt = tilt_of.get(&slot).copied().unwrap_or([0.0; 3]);
        let tilt = sub(tilt, scale(d0, dot(tilt, d0)));
        let mut step = scale(add(d0, tilt), 1.0 / mu);
        // A point of a border in a face of an outer box: its curve lies in
        // the face, exactly.
        if let Some(&axis) = in_plane.get(&v) {
            let Some(tilt) = tilt_into_face(d0, axis) else {
                // The surface lies too flat against the face there.
                no_curve.insert(v);
                continue;
            };
            step = scale(add(d0, tilt), 1.0 / mu);
            step[axis] = 0.0;
        }
        let from = b.at(v);
        let mut curve = vec![v];
        for s in &setting_at(&b, slot).distances()[1..] {
            curve.push(b.points.len() as u32);
            b.points.push(add(from, scale(step, *s)));
        }
        own.insert(slot, Rc::new(curve));
    }
    // The faces added along the ridges with fans and around the points
    // where they meet, with the curves of their corners (8.5).
    let added = add_fans(
        &mut b,
        &fan_parts,
        &groups,
        &own,
        sides,
        &is_fixed,
        &mut no_curve,
    );
    // Step 4: the cells (8.5). A block of hexahedra along a ridge stands
    // on the bands of both patches; the one with the smaller number makes
    // it.
    let mut skipped = vec![false; b.faces.len()];
    for (&(ridge, patch), band) in &b.bands {
        let Some(across) = b.across(ridge, patch) else {
            continue;
        };
        if b.setting(patch).is_some()
            && b.setting(across).is_some()
            && across < patch
            && b.bands.contains_key(&(ridge, across))
        {
            for &f in &band.faces {
                skipped[f as usize] = true;
            }
        }
    }
    // The sides that are left open (8.2 (b)): over the edges of the ridges
    // beside patches without layers, and at the ends of fans there (8.5,
    // the end (4)). By their keys, as the outer faces are found.
    let open_edges: std::collections::HashSet<(u32, u32)> = b
        .open_ridges
        .iter()
        .flat_map(|&ridge| surface.ridge_points[ridge].windows(2))
        .map(|pair| (pair[0].min(pair[1]), pair[0].max(pair[1])))
        .collect();
    let open_ends: BTreeSet<u32> = surface
        .ridge_points
        .iter()
        .enumerate()
        .filter(|(ridge, points)| fan_parts[*ridge].is_some() && points.first() != points.last())
        .flat_map(|(_, points)| [points.first(), points.last()])
        .flatten()
        .copied()
        .filter(|&c| {
            !ground.all_layered[c as usize]
                || ground.ridges_at[&c]
                    .iter()
                    .any(|r| b.open_ridges.contains(r))
        })
        .collect();
    let mut left_open: std::collections::HashSet<[u32; 4]> = std::collections::HashSet::new();
    // The sides over the edges of a face between curves `curves` whose
    // starts `open` tells.
    let mut leave_open = |curves: &[Curve], open: &dyn Fn(u32, u32) -> bool| {
        let n = curves.len();
        for i in 0..n {
            let (a, c) = (&curves[i], &curves[(i + 1) % n]);
            if !open(a[0], c[0]) {
                continue;
            }
            for k in 1..a.len() {
                let mut corners = vec![a[k - 1], c[k - 1], c[k], a[k]];
                corners.dedup();
                left_open.insert(face_key(&corners));
            }
        }
    };
    let mut cells = CellsMade::default();
    for &patch in &layered {
        for f in 0..b.faces.len() {
            if b.faces[f].patch != patch || skipped[f] {
                continue;
            }
            let (_, front) = b.normals[f].expect("a face with layers");
            // A positive cell has its upper face behind its lower one.
            let mut corners = b.faces[f].corners.clone();
            if front {
                corners.reverse();
            }
            let curve_at = |v: u32| {
                if b.broken.contains(&(patch, v)) {
                    return None;
                }
                match b.fixed.get(&(patch, v)) {
                    Some(Some(curve)) => Some(curve.clone()),
                    _ => own.get(&(v, key_of(patch, v))).cloned(),
                }
            };
            let curves: Vec<Option<Curve>> = corners.iter().map(|&v| curve_at(v)).collect();
            // A face with a corner that has no curve gets no cells (8.6).
            if curves.iter().any(Option::is_none) {
                for (&v, curve) in corners.iter().zip(&curves) {
                    if curve.is_none() {
                        no_curve.insert(v);
                    }
                }
                continue;
            }
            let curves: Vec<Curve> = curves.into_iter().flatten().collect();
            leave_open(&curves, &|g, h| open_edges.contains(&(g.min(h), g.max(h))));
            cells.stand_on(&b.points, &curves, front, patch);
        }
    }
    // On the faces added for the fans, after those of the surface.
    let over_faces = cells.turned.len();
    for face in &added {
        let start = face.curves[0][0];
        let patch = b.faces[b.point_faces[start as usize][0] as usize].patch;
        leave_open(&face.curves, &|g, h| g == h && open_ends.contains(&g));
        cells.stand_on(&b.points, &face.curves, face.front, patch);
    }
    let (prisms, hexahedra) = (cells.prisms.len() as u32, cells.hexahedra.len() as u32);
    let tets = cells.tets.len() as u32;
    let number = |&(kind, k): &(CellKind, u32)| match kind {
        CellKind::Prism => k,
        CellKind::Hexahedron => prisms + k,
        CellKind::Tet => prisms + hexahedra + k,
        CellKind::Pyramid => prisms + hexahedra + tets + k,
    };
    let mut turned: Vec<u32> = cells.turned.iter().map(number).collect();
    turned.sort_unstable();
    let mut turned_in_fans: Vec<u32> = cells.turned[over_faces..].iter().map(number).collect();
    turned_in_fans.sort_unstable();
    let front = [
        cells.prism_front,
        cells.hexahedron_front,
        cells.tet_front,
        cells.pyramid_front,
    ]
    .concat();
    let patches = [
        cells.prism_patch,
        cells.hexahedron_patch,
        cells.tet_patch,
        cells.pyramid_patch,
    ]
    .concat();
    Ok(Built {
        points: b.points,
        prisms: cells.prisms,
        hexahedra: cells.hexahedra,
        tets: cells.tets,
        pyramids: cells.pyramids,
        front,
        patches,
        top_faces: cells.top_faces,
        left_open,
        refused,
        differing,
        missing_bands,
        no_fans,
        fan_candidates,
        no_curve: no_curve.into_iter().collect(),
        turned,
        turned_in_fans,
    })
}

#[derive(Clone, Copy)]
enum CellKind {
    Prism,
    Hexahedron,
    Tet,
    Pyramid,
}

/// The cells of the layers as they are made (layers 8.6).
#[derive(Default)]
struct CellsMade {
    prisms: Vec<[u32; 6]>,
    hexahedra: Vec<[u32; 8]>,
    tets: Vec<[u32; 4]>,
    pyramids: Vec<[u32; 5]>,
    prism_front: Vec<bool>,
    hexahedron_front: Vec<bool>,
    tet_front: Vec<bool>,
    pyramid_front: Vec<bool>,
    /// For every cell, the patch of the face it stands over.
    prism_patch: Vec<u32>,
    hexahedron_patch: Vec<u32>,
    tet_patch: Vec<u32>,
    pyramid_patch: Vec<u32>,
    top_faces: std::collections::HashSet<[u32; 4]>,
    /// The cells turned inside out, by their kind and place.
    turned: Vec<(CellKind, u32)>,
}

impl CellsMade {
    /// Make the cells over a face, one for every layer, from the curves
    /// of its corners, which go around as the corners of the lower face of
    /// a cell do. On a face added for a fan the first cell has corners
    /// that are one point: along a ridge it is a prism with its triangles
    /// at the two points of the ridge, around a point a pyramid or a
    /// tetrahedron with the point as its apex. `patch` is the patch the
    /// cells are told to stand over.
    fn stand_on(&mut self, points: &[Vec3], curves: &[Curve], front: bool, patch: u32) {
        let layers = curves[0].len() - 1;
        for k in 1..=layers {
            let lower: Vec<u32> = curves.iter().map(|c| c[k - 1]).collect();
            let upper: Vec<u32> = curves.iter().map(|c| c[k]).collect();
            let one_point = lower.iter().all(|&v| v == lower[0]);
            match (&lower[..], &upper[..]) {
                (&[apex, ..], &[u0, u1, u2]) if one_point => {
                    let tet = [u0, u2, u1, apex];
                    if !tet_positive(points, &tet) {
                        self.turned.push((CellKind::Tet, self.tets.len() as u32));
                    }
                    self.top_faces.insert(face_key(&upper));
                    self.tets.push(tet);
                    self.tet_front.push(front);
                    self.tet_patch.push(patch);
                }
                (&[apex, ..], &[u0, u1, u2, u3]) if one_point => {
                    let pyramid = [u0, u3, u2, u1, apex];
                    if !pyramid_positive(points, &pyramid) {
                        self.turned
                            .push((CellKind::Pyramid, self.pyramids.len() as u32));
                    }
                    self.top_faces.insert(face_key(&upper));
                    self.pyramids.push(pyramid);
                    self.pyramid_front.push(front);
                    self.pyramid_patch.push(patch);
                }
                (&[l0, l1, l2, l3], &[u0, u1, u2, u3]) if l0 == l3 && l1 == l2 => {
                    let prism = [l0, u3, u0, l1, u2, u1];
                    if !prism_positive(points, &prism) {
                        self.turned
                            .push((CellKind::Prism, self.prisms.len() as u32));
                    }
                    self.top_faces.insert(face_key(&upper));
                    self.prisms.push(prism);
                    self.prism_front.push(front);
                    self.prism_patch.push(patch);
                }
                (&[a, b, c], &[d, e, f]) => {
                    let prism = [a, b, c, d, e, f];
                    if !prism_positive(points, &prism) {
                        self.turned
                            .push((CellKind::Prism, self.prisms.len() as u32));
                    }
                    self.top_faces.insert(face_key(&upper));
                    self.prisms.push(prism);
                    self.prism_front.push(front);
                    self.prism_patch.push(patch);
                }
                (&[a, b, c, d], &[e, f, g, h]) => {
                    let hexahedron = [a, b, c, d, e, f, g, h];
                    if !hexahedron_positive(points, &hexahedron) {
                        self.turned
                            .push((CellKind::Hexahedron, self.hexahedra.len() as u32));
                    }
                    self.top_faces.insert(face_key(&upper));
                    self.hexahedra.push(hexahedron);
                    self.hexahedron_front.push(front);
                    self.hexahedron_patch.push(patch);
                }
                _ => unreachable!("a face has three or four corners"),
            }
        }
    }
}

/// The tilt that leans the base direction `d0` the way `chord` goes
/// (layers 8.3): none where either is missing or they do not go the same
/// way.
fn tilt_towards(d0: Option<Vec3>, chord: Option<Vec3>) -> Vec3 {
    let (Some(d0), Some(chord)) = (d0, chord) else {
        return [0.0; 3];
    };
    let along = dot(chord, d0);
    if along > 0.0 {
        sub(scale(chord, 1.0 / along), d0)
    } else {
        [0.0; 3]
    }
}

/// The equations of the tilts of some points (layers 8.3): those of
/// `t - l² Δt = 0` in linear finite elements, with the term of `t` lumped
/// at the points.
struct TiltSystem {
    diagonal: Vec<f64>,
    rows: Vec<Vec<(usize, f64)>>,
    right: Vec<Vec3>,
}

impl TiltSystem {
    fn new(unknowns: usize) -> Self {
        Self {
            diagonal: vec![0.0; unknowns],
            rows: vec![Vec::new(); unknowns],
            right: vec![[0.0; 3]; unknowns],
        }
    }

    /// Join the unknown `row` with the weight of an edge to another
    /// unknown (`Err`) or to a point whose tilt is known (`Ok`).
    fn join(&mut self, row: usize, weight: f64, other: Result<Vec3, usize>) {
        self.diagonal[row] += weight;
        match other {
            Ok(value) => {
                for c in 0..3 {
                    self.right[row][c] += weight * value[c];
                }
            }
            Err(column) => self.rows[row].push((column, -weight)),
        }
    }

    /// Solve by conjugate gradients, the unknowns in their order.
    fn solve(&self) -> Vec<Vec3> {
        let n = self.diagonal.len();
        let (diagonal, rows) = (&self.diagonal, &self.rows);
        // A point whose equation has no positive diagonal term has
        // nothing to follow, and stays upright.
        let live: Vec<bool> = diagonal.iter().map(|&d| d > 0.0).collect();
        let apply = |x: &[f64], out: &mut [f64]| {
            for k in 0..n {
                out[k] = if live[k] {
                    diagonal[k] * x[k]
                        + rows[k]
                            .iter()
                            .filter(|&&(c, _)| live[c])
                            .map(|&(c, w)| w * x[c])
                            .sum::<f64>()
                } else {
                    x[k]
                };
            }
        };
        let scale_of = |k: usize| if live[k] { 1.0 / diagonal[k] } else { 1.0 };
        let mut result = vec![[0.0; 3]; n];
        for c in 0..3 {
            let rhs: Vec<f64> = (0..n)
                .map(|k| if live[k] { self.right[k][c] } else { 0.0 })
                .collect();
            let mut x = vec![0.0; n];
            let mut r = rhs;
            let mut z: Vec<f64> = (0..n).map(|k| r[k] * scale_of(k)).collect();
            let mut p = z.clone();
            let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            let mut ap = vec![0.0; n];
            for _ in 0..4 * n + 100 {
                if z.iter().all(|v| v.abs() <= TILT_RESIDUAL) {
                    break;
                }
                apply(&p, &mut ap);
                let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
                if pap.partial_cmp(&0.0) != Some(Ordering::Greater) {
                    break;
                }
                let alpha = rz / pap;
                for k in 0..n {
                    x[k] += alpha * p[k];
                    r[k] -= alpha * ap[k];
                    z[k] = r[k] * scale_of(k);
                }
                let next: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
                let beta = next / rz;
                rz = next;
                for k in 0..n {
                    p[k] = z[k] + beta * p[k];
                }
            }
            for k in 0..n {
                result[k][c] = x[k];
            }
        }
        result
    }
}

/// The tilts of the `unknowns` points inside the patches, each found by
/// its patch and point with `unknown`, in their order (layers 8.3): the
/// solution of `t - l² Δt = 0` on the triangles of the
/// patches with layers, with the tilts of the other points, which
/// `fixed_tilt` gives by patch and point, as its values on the boundary.
/// `l` is `TILT_REACH` times the thickness of the layers.
fn face_tilts(
    b: &Builder,
    unknowns: usize,
    unknown: &dyn Fn(u32, u32) -> Option<usize>,
    fixed_tilt: &dyn Fn(&Builder, u32, u32) -> Vec3,
) -> Vec<Vec3> {
    let mesh = &b.surface.mesh;
    let mut system = TiltSystem::new(unknowns);
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let patch = b.surface.triangle_patch[t];
        let Some(setting) = b.setting(patch) else {
            continue;
        };
        let reach = TILT_REACH * setting.total();
        let p = tri.map(|v| mesh.points[v as usize]);
        let twice_area = norm(cross(sub(p[1], p[0]), sub(p[2], p[0])));
        if twice_area.partial_cmp(&0.0) != Some(Ordering::Greater) {
            continue;
        }
        for k in 0..3 {
            let (i, j, o) = (tri[k], tri[(k + 1) % 3], (k + 2) % 3);
            // The term of the tilt itself: a third of the area of the
            // triangle at each of its points.
            if let Some(row) = unknown(patch, i)
                && reach > 0.0
            {
                system.diagonal[row] += twice_area / 6.0 / (reach * reach);
            }
            // Half the cotangent of the angle across the edge.
            let (u, v) = (sub(p[k], p[o]), sub(p[(k + 1) % 3], p[o]));
            let weight = 0.5 * dot(u, v) / twice_area;
            for (x, y) in [(i, j), (j, i)] {
                let Some(row) = unknown(patch, x) else {
                    continue;
                };
                let other = match unknown(patch, y) {
                    None => Ok(fixed_tilt(b, patch, y)),
                    Some(column) => Err(column),
                };
                system.join(row, weight, other);
            }
        }
    }
    system.solve()
}

/// What bounds the rest of the region once the layers are made (layers
/// 8.6): the faces of the surface that are no face of a cell of the
/// layers, and the faces of those cells that are neither shared by two of
/// them nor faces of the surface.
#[derive(serde::Serialize, serde::Deserialize)]
struct Outer {
    /// On the points it uses, in their order.
    mesh: TriMesh,
    quads: Quads,
    /// For every point of `mesh`, its number among all the points.
    number: Vec<u32>,
    /// Faces that more cells have than can: three cells at one face, or
    /// two at a face of the surface.
    wrong: usize,
    /// The faces of cells in it that are not the upper face of their
    /// cell, by their corners.
    sides: Vec<Vec<u32>>,
    /// The faces of cells in it that are the upper face of their cell.
    tops: Vec<Vec<u32>>,
    /// The open faces of cells that are left out of it: those on an outer
    /// box, which bound the mesh there.
    on_box: Vec<Vec<u32>>,
}

/// The cells of layers, by their kinds. They are counted in this order.
#[derive(Clone, Copy)]
struct Cells<'a> {
    prisms: &'a [[u32; 6]],
    hexahedra: &'a [[u32; 8]],
    tets: &'a [[u32; 4]],
    pyramids: &'a [[u32; 5]],
}

impl<'a> Cells<'a> {
    fn of(mesh: &'a VolumeMesh) -> Self {
        Cells {
            prisms: &mesh.prisms,
            hexahedra: &mesh.hexahedra,
            tets: &mesh.layer_tets,
            pyramids: &mesh.layer_pyramids,
        }
    }

    /// Every cell: its corners, and its faces by the places of their
    /// corners.
    fn all(self) -> impl Iterator<Item = (&'a [u32], &'static [&'static [usize]])> {
        let prisms = self.prisms.iter().map(|c| (&c[..], &PRISM_FACES[..]));
        let hexahedra = self
            .hexahedra
            .iter()
            .map(|c| (&c[..], &HEXAHEDRON_FACES[..]));
        let tets = self.tets.iter().map(|c| (&c[..], &TET_FACES[..]));
        let pyramids = self.pyramids.iter().map(|c| (&c[..], &PYRAMID_FACES[..]));
        prisms.chain(hexahedra).chain(tets).chain(pyramids)
    }
}

/// `tops` tells the upper faces of the cells by their keys: the other
/// faces of cells that are left open are sides. Without it they are all
/// taken as upper faces.
fn outer_surface(
    surface: &SurfaceMesh,
    points: &[Vec3],
    cells: Cells,
    front: &[bool],
    tops: Option<&std::collections::HashSet<[u32; 4]>>,
    on_box: &dyn Fn(&[u32]) -> bool,
) -> Outer {
    // Every face of every cell: its key, the cell, which face of it, and
    // its corners going around so that it faces out of the cell.
    let mut cell_faces: Vec<([u32; 4], usize, usize, Vec<u32>)> = Vec::new();
    for (cell, (corners_of, faces)) in cells.all().enumerate() {
        for (slot, face) in faces.iter().enumerate() {
            let corners: Vec<u32> = face.iter().map(|&k| corners_of[k]).collect();
            cell_faces.push((face_key(&corners), cell, slot, corners));
        }
    }
    cell_faces.sort_unstable();
    let faces = surface_faces(surface);
    let of_surface: HashMap<[u32; 4], usize> = faces
        .iter()
        .enumerate()
        .map(|(f, face)| (face_key(&face.corners), f))
        .collect();
    let mut covered = vec![false; faces.len()];
    let mut wrong = 0;
    let mut open: Vec<(usize, usize, Vec<u32>)> = Vec::new();
    let mut left_out: Vec<Vec<u32>> = Vec::new();
    for run in cell_faces.chunk_by(|a, b| a.0 == b.0) {
        match (of_surface.get(&run[0].0), run.len()) {
            (Some(&f), 1) => covered[f] = true,
            (Some(_), _) => wrong += 1,
            (None, 1) if on_box(&run[0].3) => left_out.push(run[0].3.clone()),
            (None, 1) => open.push((run[0].1, run[0].2, run[0].3.clone())),
            (None, 2) => {}
            (None, _) => wrong += 1,
        }
    }
    open.sort_unstable();
    // The triangles, numbered by all the points first.
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut quads = Quads::default();
    let quad_of = surface.triangle_quads();
    let mut new_triangle = vec![u32::MAX; surface.mesh.triangles.len()];
    let mut face_covered = vec![false; surface.mesh.triangles.len()];
    for (f, face) in faces.iter().enumerate() {
        if covered[f] {
            face_covered[face.triangle as usize] = true;
            if let Some(q) = quad_of[face.triangle as usize] {
                for &t in &surface.quads.triangles[q as usize] {
                    face_covered[t as usize] = true;
                }
            }
        }
    }
    for (t, tri) in surface.mesh.triangles.iter().enumerate() {
        if !face_covered[t] {
            new_triangle[t] = triangles.len() as u32;
            triangles.push(*tri);
        }
    }
    for (corners, halves) in surface.quads.corners.iter().zip(&surface.quads.triangles) {
        if !face_covered[halves[0] as usize] {
            quads.corners.push(*corners);
            quads
                .triangles
                .push(halves.map(|t| new_triangle[t as usize]));
        }
    }
    let mut sides = Vec::new();
    let upper = tops;
    let mut tops = Vec::new();
    for (cell, _, mut corners) in open {
        if upper.is_some_and(|upper| !upper.contains(&face_key(&corners))) {
            sides.push(corners.clone());
        } else {
            tops.push(corners.clone());
        }
        // As the faces of the surface go around: with the filled region in
        // front of them where it is in front of the face the cell stands
        // over.
        if !front.get(cell).copied().unwrap_or(true) {
            corners.reverse();
        }
        if let [a, b, c] = corners[..] {
            triangles.push([a, b, c]);
            continue;
        }
        let [a, b, c, d] = corners[..] else {
            unreachable!("a face has three or four corners");
        };
        let first = triangles.len() as u32;
        // Layers 8.7: split by the diagonal that the volumes of the cells
        // are measured with (layers 7.2).
        if splits_through_first(|v| points[v as usize], [a, b, c, d]) {
            triangles.extend([[a, b, c], [a, c, d]]);
        } else {
            triangles.extend([[a, b, d], [b, c, d]]);
        }
        quads.corners.push([a, b, c, d]);
        quads.triangles.push([first, first + 1]);
    }
    // On the points that are used alone.
    let mut used = vec![false; points.len()];
    for &v in triangles.iter().flatten() {
        used[v as usize] = true;
    }
    let mut local = vec![u32::MAX; points.len()];
    let mut number = Vec::new();
    for (v, _) in used.iter().enumerate().filter(|(_, used)| **used) {
        local[v] = number.len() as u32;
        number.push(v as u32);
    }
    for tri in &mut triangles {
        *tri = tri.map(|v| local[v as usize]);
    }
    for corners in &mut quads.corners {
        *corners = corners.map(|v| local[v as usize]);
    }
    Outer {
        mesh: TriMesh {
            points: number.iter().map(|&v| points[v as usize]).collect(),
            triangles,
        },
        quads,
        number,
        wrong,
        sides,
        tops,
        on_box: left_out,
    }
}

/// The parts of the fans of the ridges of `surface`, in their order, as
/// [`make_layers`] takes them: from the ridges the surface mesh was made
/// of, each found by its number.
pub fn ridge_fans(surface: &SurfaceMesh, ridges: &crate::ridge::RidgeSet) -> Vec<Option<u32>> {
    surface
        .ridge_ids
        .iter()
        .map(|id| {
            ridges
                .lines()
                .iter()
                .find(|line| line.id == *id)
                .and_then(|line| line.fan)
        })
        .collect()
}

/// As [`make_layers_watched`], without anyone watching.
pub fn make_layers(
    surface: &SurfaceMesh,
    patch_layers: &[Option<LayerSetting>],
    fans: &[Option<u32>],
) -> Result<Layers, Error> {
    make_layers_watched(surface, patch_layers, fans, &mut |_| true)
}

/// Make the layers of prisms and hexahedra on the patches of `surface`
/// that have a setting in `patch_layers`, one entry for every patch
/// (theory: layers 8.1, the step that makes the layers). `fans` gives the
/// ridges that have a fan the number of its parts (layers 8.5), one entry
/// for every ridge of the surface mesh in their order, or fewer: a ridge
/// without an entry has no fan.
///
/// Where the layers cannot be made as they are set, the cells that can be
/// made are made all the same, and [`Layers::defects`] tells where: the
/// rest is filled only when there are none ([`fill_layers_watched`]). A
/// patch that cannot have layers at all gets none, and layers that differ
/// meet only where they can: those are defects too.
pub fn make_layers_watched(
    surface: &SurfaceMesh,
    patch_layers: &[Option<LayerSetting>],
    fans: &[Option<u32>],
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<Layers, Error> {
    make_layers_in_watched(surface, patch_layers, fans, false, watch)
}

/// As [`make_layers_in_watched`], without anyone watching.
pub fn make_layers_in(
    surface: &SurfaceMesh,
    patch_layers: &[Option<LayerSetting>],
    fans: &[Option<u32>],
    outside: bool,
) -> Result<Layers, Error> {
    make_layers_in_watched(surface, patch_layers, fans, outside, &mut |_| true)
}

/// As [`make_layers_watched`]. With `outside`, the region that is filled
/// is what lies outside the surfaces, as in an outer box
/// ([`VolumeOptions::fills_outside`]; theory: hierarchical grid 4.1): the
/// layers grow into it, away from the bodies.
pub fn make_layers_in_watched(
    surface: &SurfaceMesh,
    patch_layers: &[Option<LayerSetting>],
    fans: &[Option<u32>],
    outside: bool,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<Layers, Error> {
    for setting in patch_layers.iter().flatten() {
        setting.check()?;
    }
    // In an outer box, the surface may reach the faces of the box and be
    // open there (layers 7.1; hierarchical grid 4.1): the box closes it.
    let closed = if outside {
        super::grid::closed_in_planes(&surface.mesh)?
    } else {
        None
    };
    let (bounding, planes) = match &closed {
        Some(closed) => (&closed.mesh, &closed.planes[..]),
        None => (&surface.mesh, &[][..]),
    };
    check_input(bounding)?;
    // Step 1: the side of every face that is filled. Counted from an
    // outer box, every region is the other kind: filled where it was
    // not.
    let sides = if patch_layers.iter().all(Option::is_none) {
        Vec::new()
    } else {
        let mut sides = triangle_sides(bounding, watch)?;
        sides.truncate(surface.mesh.triangles.len());
        if outside {
            for side in &mut sides {
                *side = [!side[0], !side[1]];
            }
        }
        sides
    };
    // The points of the borders, by the axis across the plane they lie in.
    let mut in_plane: HashMap<u32, usize> = HashMap::new();
    if !planes.is_empty() {
        for border in crate::cap::borders(&surface.mesh) {
            if let Some((axis, _)) = border.plane {
                in_plane.extend(border.edges.iter().map(|&(a, _)| (a, axis)));
            }
        }
    }
    let built = build(surface, patch_layers, fans, &sides, &in_plane)?;
    // The faces of the layers in the planes the surface is open in bound
    // the mesh there.
    let on_planes = |corners: &[u32]| {
        (planes.iter())
            .any(|&(axis, at)| (corners.iter()).all(|&v| built.points[v as usize][axis] == at))
    };
    // Step 5: what bounds the rest.
    let outer = outer_surface(
        surface,
        &built.points,
        Cells {
            prisms: &built.prisms,
            hexahedra: &built.hexahedra,
            tets: &built.tets,
            pyramids: &built.pyramids,
        },
        &built.front,
        Some(&built.top_faces),
        &on_planes,
    );
    let not_closed = if outer.wrong > 0 {
        Some(match outer.wrong {
            1 => "1 face belongs to more elements than it can".to_string(),
            n => format!("{n} faces belong to more elements than they can"),
        })
    } else if planes.is_empty() {
        check_input(&outer.mesh).err().map(|e| e.to_string())
    } else {
        // Open in the same planes, and closed with them.
        match super::grid::closed_in_planes(&outer.mesh) {
            Ok(Some(closed)) => check_input(&closed.mesh).err().map(|e| e.to_string()),
            Ok(None) => None,
            Err(e) => Some(e.to_string()),
        }
    };
    let cuts = intersecting_triangles(&outer.mesh)
        .into_iter()
        .map(|pair| {
            pair.map(|t| outer.mesh.triangles[t as usize].map(|v| outer.number[v as usize]))
        })
        .collect();
    // The sides left open on purpose, and the others (8.7).
    let (left_open, open_sides): (Vec<Vec<u32>>, Vec<Vec<u32>>) = outer
        .sides
        .iter()
        .cloned()
        .partition(|corners| built.left_open.contains(&face_key(corners)));
    let middle = |cell: &u32| {
        cell_center(
            &built.points,
            &built.prisms,
            &built.hexahedra,
            &built.tets,
            &built.pyramids,
            *cell,
        )
    };
    let first_turned = built.turned.first().map(middle);
    let first_turned_in_fan = built.turned_in_fans.first().map(middle);
    Ok(Layers {
        points: built.points,
        prisms: built.prisms,
        hexahedra: built.hexahedra,
        tets: built.tets,
        pyramids: built.pyramids,
        cell_patches: built.patches,
        tops: outer.tops.clone(),
        left_open,
        fan_candidates: built.fan_candidates,
        defects: LayerDefects {
            refused: built.refused,
            differing: built.differing,
            missing_bands: built.missing_bands,
            no_fans: built.no_fans,
            no_curve: built.no_curve,
            turned: built.turned,
            turned_in_fans: built.turned_in_fans,
            first_turned,
            first_turned_in_fan,
            open_sides,
            cuts,
            not_closed,
        },
        outer,
    })
}

/// The mean of the corners of a cell of the layers, by its number: prisms
/// first, then hexahedra, tetrahedra and pyramids.
fn cell_center(
    points: &[Vec3],
    prisms: &[[u32; 6]],
    hexahedra: &[[u32; 8]],
    tets: &[[u32; 4]],
    pyramids: &[[u32; 5]],
    cell: u32,
) -> Vec3 {
    let mean = |corners: &[u32]| {
        let mut sum = [0.0; 3];
        for &v in corners {
            for (sum, x) in sum.iter_mut().zip(points[v as usize]) {
                *sum += x;
            }
        }
        sum.map(|x| x / corners.len() as f64)
    };
    let cell = cell as usize;
    let (after_prisms, after_hexahedra) = (prisms.len(), prisms.len() + hexahedra.len());
    if cell < after_prisms {
        mean(&prisms[cell])
    } else if cell < after_hexahedra {
        mean(&hexahedra[cell - after_prisms])
    } else if cell < after_hexahedra + tets.len() {
        mean(&tets[cell - after_hexahedra])
    } else {
        mean(&pyramids[cell - after_hexahedra - tets.len()])
    }
}

impl Layers {
    /// The layers in numbers, as `pmesh layers --json` prints them: how
    /// many points and cells of each kind, the least scaled Jacobian, why
    /// they cannot be made as set with places to look at (at most
    /// [`MOST_PLACES`] of a kind), and the ridges that could have a fan.
    /// `patch` names a patch.
    pub fn report(&self, patch: &dyn Fn(u32) -> String) -> serde_json::Value {
        use serde_json::json;
        let defects = &self.defects;
        let at = |v: u32| self.points[v as usize];
        let center = |cell: u32| {
            let (prisms, hexahedra) = (&self.prisms, &self.hexahedra);
            cell_center(
                &self.points,
                prisms,
                hexahedra,
                &self.tets,
                &self.pyramids,
                cell,
            )
        };
        let first = MOST_PLACES;
        let places = json!({
            "points_without_curve":
                defects.no_curve.iter().take(first).map(|&v| at(v)).collect::<Vec<_>>(),
            "turned": defects.turned.iter().take(first).map(|&c| center(c)).collect::<Vec<_>>(),
            "open_sides":
                defects.open_sides.iter().take(first).map(|side| at(side[0])).collect::<Vec<_>>(),
            "cuts": defects.cuts.iter().take(first).map(|pair| at(pair[0][0])).collect::<Vec<_>>(),
        });
        let bands: Vec<_> = defects
            .missing_bands
            .iter()
            .map(|band| {
                json!({
                    "ridge": band.ridge_id,
                    "patch": band.patch,
                    "for_patch": band.for_patch,
                    "first_height": band.setting.first_height,
                    "growth": band.setting.growth,
                    "layers": band.setting.layers,
                    "why": band.why,
                })
            })
            .collect();
        let no_fans: Vec<_> = defects
            .no_fans
            .iter()
            .map(|fan| json!({ "ridge": fan.ridge_id, "why": fan.why }))
            .collect();
        let candidates: Vec<_> = self
            .fan_candidates
            .iter()
            .map(|offer| {
                json!({
                    "ridge": offer.ridge_id,
                    "fold_deg": offer.fold_deg,
                    "parts": offer.parts,
                    "needed": offer.needed,
                })
            })
            .collect();
        json!({
            "points": self.points.len(),
            "prisms": self.prisms.len(),
            "hexahedra": self.hexahedra.len(),
            "tetrahedra": self.tets.len(),
            "pyramids": self.pyramids.len(),
            "min_scaled_jacobian": self.min_scaled_jacobian(),
            "sides_left_open": self.left_open.len(),
            "defects": {
                "missing_bands": bands,
                "no_fans": no_fans,
                "refused": defects
                    .refused
                    .iter()
                    .map(|(patch, why)| json!({ "patch": patch, "why": why }))
                    .collect::<Vec<_>>(),
                "differing": defects
                    .differing
                    .iter()
                    .map(|meet| json!({
                        "ridge": meet.ridge_id,
                        "patches": meet.patches,
                        "layers": meet.settings.map(|s| json!({
                            "first_height": s.first_height,
                            "growth": s.growth,
                            "layers": s.layers,
                        })),
                    }))
                    .collect::<Vec<_>>(),
                "points_without_curve": defects.no_curve.len(),
                "turned": defects.turned.len(),
                "turned_in_fans": defects.turned_in_fans.len(),
                "open_sides": defects.open_sides.len(),
                "cuts": defects.cuts.len(),
                "not_closed": defects.not_closed,
                "places": places,
            },
            "fan_candidates": candidates,
            "messages": defects.describe(&self.points, patch),
        })
    }

    /// The least scaled Jacobian of the cells (layers 7.2), if there are
    /// any.
    pub fn min_scaled_jacobian(&self) -> Option<f64> {
        self.prisms
            .iter()
            .map(|p| prism_scaled_jacobian(&self.points, p))
            .chain(
                self.hexahedra
                    .iter()
                    .map(|h| hexahedron_scaled_jacobian(&self.points, h)),
            )
            .min_by(f64::total_cmp)
    }

    /// The cells alone as a volume mesh, for writing them out and looking
    /// at them: the rest of the region is not filled.
    pub fn cells(&self) -> VolumeMesh {
        VolumeMesh {
            points: self.points.clone(),
            tets: Vec::new(),
            depth: Vec::new(),
            pyramids: Vec::new(),
            prisms: self.prisms.clone(),
            hexahedra: self.hexahedra.clone(),
            layer_tets: self.tets.clone(),
            layer_pyramids: self.pyramids.clone(),
            core: None,
        }
    }
}

/// As [`fill_layers_watched`], without anyone watching.
pub fn fill_layers(layers: &Layers, options: &VolumeOptions) -> Result<VolumeMesh, Error> {
    fill_layers_watched(layers, options, &mut |_| true)
}

/// Fill the rest of the region that `layers` leave, with pyramids and
/// tetrahedra (theory: layers 8.1, the step that fills; 8.6). Layers with
/// defects are refused.
///
/// The points of the result are those of the surface, then the points of
/// the layers, then the apexes of the pyramids and the points added
/// inside.
pub fn fill_layers_watched(
    layers: &Layers,
    options: &VolumeOptions,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    check_options(options)?;
    if !layers.defects.is_empty() {
        let lines = layers
            .defects
            .describe(&layers.points, &|patch| format!("patch {patch}"));
        return Err(Error::Failed(format!(
            "the layers cannot be made as they are set, and the rest is not filled: {}",
            lines.join("; ")
        )));
    }
    let outer = &layers.outer;
    // With cubes, the rest holds a core of them, whose cells come with
    // the result (the guide of the hierarchical grid, 5.2 step 6).
    let inner = if options.cubes {
        fill_with_grid_watched(&outer.mesh, &outer.quads, options, watch)?
    } else {
        fill_with_quads_watched(&outer.mesh, &outer.quads, options, watch)?
    };
    // All the points: those of the surface and of the layers, then what
    // the rest added.
    let first_new = layers.points.len() as u32;
    let global = |v: u32| match outer.number.get(v as usize) {
        Some(&number) => number,
        None => first_new + (v - outer.number.len() as u32),
    };
    let mut points = layers.points.clone();
    points.extend_from_slice(&inner.points[outer.number.len()..]);
    Ok(VolumeMesh {
        points,
        tets: inner.tets.iter().map(|t| t.map(global)).collect(),
        depth: inner.depth,
        pyramids: inner.pyramids.iter().map(|p| p.map(global)).collect(),
        prisms: (layers.prisms.iter().copied())
            .chain(inner.prisms.iter().map(|c| c.map(global)))
            .collect(),
        hexahedra: (layers.hexahedra.iter().copied())
            .chain(inner.hexahedra.iter().map(|c| c.map(global)))
            .collect(),
        layer_tets: (layers.tets.iter().copied())
            .chain(inner.layer_tets.iter().map(|c| c.map(global)))
            .collect(),
        layer_pyramids: (layers.pyramids.iter().copied())
            .chain(inner.layer_pyramids.iter().map(|c| c.map(global)))
            .collect(),
        // The cells of a core follow those of the layers, and keep their
        // places.
        core: inner.core,
    })
}

/// As [`fill_with_layers_watched`], without anyone watching.
pub fn fill_with_layers(
    surface: &SurfaceMesh,
    patch_layers: &[Option<LayerSetting>],
    fans: &[Option<u32>],
    options: &VolumeOptions,
) -> Result<VolumeMesh, Error> {
    fill_with_layers_watched(surface, patch_layers, fans, options, &mut |_| true)
}

/// Fill the region enclosed by `surface` with layers of prisms and
/// hexahedra on the patches that have a setting in `patch_layers`, one
/// entry for every patch, and with pyramids and tetrahedra in the rest
/// (theory: layers 8): [`make_layers_watched`] and then
/// [`fill_layers_watched`]. Without a setting this is
/// [`fill_with_quads_watched`].
pub fn fill_with_layers_watched(
    surface: &SurfaceMesh,
    patch_layers: &[Option<LayerSetting>],
    fans: &[Option<u32>],
    options: &VolumeOptions,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    if patch_layers.iter().all(Option::is_none) {
        return if options.cubes {
            fill_with_grid_watched(&surface.mesh, &surface.quads, options, watch)
        } else {
            fill_with_quads_watched(&surface.mesh, &surface.quads, options, watch)
        };
    }
    check_options(options)?;
    let layers =
        make_layers_in_watched(surface, patch_layers, fans, options.fills_outside(), watch)?;
    fill_layers_watched(&layers, options, watch)
}

/// Measure a volume mesh with layers against the surface and the options
/// it was made from (theory: layers 7.2), and against a core of cubes
/// (theory: hierarchical grid 4.2). Without layers and a core this is
/// [`check_volume_with_quads`].
pub fn check_volume_with_layers(
    surface: &SurfaceMesh,
    mesh: &VolumeMesh,
    options: &VolumeOptions,
) -> VolumeCheck {
    let made_before = !(mesh.prisms.is_empty()
        && mesh.hexahedra.is_empty()
        && mesh.layer_tets.is_empty()
        && mesh.layer_pyramids.is_empty());
    // V3 against the surface itself: the region it tells to fill, in an
    // outer box what lies outside it.
    // A surface that reaches an outer box and is open there bounds the
    // region with the faces that close it (hierarchical grid 4.1).
    let box_of_core = options.outer_box.as_ref().filter(|_| mesh.core.is_some());
    let closed = super::grid::closed_by_box(&surface.mesh, box_of_core)
        .ok()
        .flatten();
    let region = super::fill::region_volume(
        closed.as_ref().map_or(&surface.mesh, |closed| &closed.mesh),
        box_of_core,
    );
    if !made_before {
        let mut check = check_volume_with_quads(&surface.mesh, &surface.quads, mesh, options);
        check.region_volume = region;
        return check;
    }
    // The rest of the region is measured as a mesh of its own, bounded by
    // the outer faces of the layers.
    // The faces of cubes on an outer box bound the mesh there: the rest
    // does not meet them (hierarchical grid 5.2 step 5).
    let outer_box = options.outer_box.filter(|_| mesh.core.is_some());
    let on_box = |corners: &[u32]| {
        outer_box.is_some_and(|outer| {
            let far = outer.far();
            (0..3).any(|k| {
                let along =
                    |plane: f64| corners.iter().all(|&v| mesh.points[v as usize][k] == plane);
                along(outer.min[k]) || along(far[k])
            })
        })
    };
    let outer = outer_surface(surface, &mesh.points, Cells::of(mesh), &[], None, &on_box);
    let mut of_layers = vec![false; mesh.points.len()];
    for (cell, _) in Cells::of(mesh).all() {
        for &v in cell {
            of_layers[v as usize] = true;
        }
    }
    let mut local = vec![u32::MAX; mesh.points.len()];
    let mut points = outer.mesh.points.clone();
    for (k, &v) in outer.number.iter().enumerate() {
        local[v as usize] = k as u32;
    }
    // Where the surface reaches the box, the rest comes out on the box:
    // its faces there bound it as the outer faces of the layers do, and
    // their points come with those of the outer faces.
    let mut box_faces: Vec<[u32; 3]> = Vec::new();
    let mut rest_on_box = 0.0;
    if outer_box.is_some() {
        let mut faces: Vec<([u32; 3], [u32; 3])> = (mesh.tets.iter())
            .flat_map(|t| {
                TET_FACES.map(|face| {
                    let corners = [t[face[0]], t[face[1]], t[face[2]]];
                    let mut key = corners;
                    key.sort_unstable();
                    (key, corners)
                })
            })
            .collect();
        faces.sort_unstable();
        for run in faces.chunk_by(|a, b| a.0 == b.0) {
            let corners = run[0].1;
            if run.len() == 1 && on_box(&corners) {
                let [a, b, c] = corners.map(|v| mesh.points[v as usize]);
                rest_on_box += 0.5 * norm(cross(sub(b, a), sub(c, a)));
                for v in corners {
                    if local[v as usize] == u32::MAX {
                        local[v as usize] = points.len() as u32;
                        points.push(mesh.points[v as usize]);
                    }
                }
                box_faces.push(corners.map(|v| local[v as usize]));
            }
        }
    }
    let bounding = TriMesh {
        points: points.clone(),
        triangles: (outer.mesh.triangles.iter().copied())
            .chain(box_faces)
            .collect(),
    };
    for v in surface.mesh.points.len()..mesh.points.len() {
        if !of_layers[v] && local[v] == u32::MAX {
            local[v] = points.len() as u32;
            points.push(mesh.points[v]);
        }
    }
    // A point the rest uses though it is not on the outer faces would be
    // a fault.
    let stray = mesh
        .tets
        .iter()
        .flatten()
        .chain(mesh.pyramids.iter().flatten())
        .filter(|&&v| local[v as usize] == u32::MAX)
        .count();
    let place = |v: u32| match local[v as usize] {
        u32::MAX => 0,
        k => k,
    };
    let rest = VolumeMesh {
        points,
        tets: mesh.tets.iter().map(|t| t.map(place)).collect(),
        depth: mesh.depth.clone(),
        pyramids: mesh.pyramids.iter().map(|p| p.map(place)).collect(),
        prisms: Vec::new(),
        hexahedra: Vec::new(),
        layer_tets: Vec::new(),
        layer_pyramids: Vec::new(),
        core: None,
    };
    let mut check = check_volume_with_quads(&bounding, &outer.quads, &rest, options);
    // The cells of the layers come first; those of a core of cubes follow
    // them.
    let (core_hexahedra, core_prisms, core_tets, core_pyramids) =
        mesh.core.map_or((0, 0, 0, 0), |core| {
            (
                core.cubes + core.hexahedra,
                core.prisms,
                core.tets,
                core.pyramids,
            )
        });
    let (hexahedra, core_hexahedra) =
        (mesh.hexahedra).split_at(mesh.hexahedra.len() - core_hexahedra);
    let (prisms, core_prisms) = mesh.prisms.split_at(mesh.prisms.len() - core_prisms);
    let (tets, core_tets) = mesh.layer_tets.split_at(mesh.layer_tets.len() - core_tets);
    let (pyramids, core_pyramids) =
        (mesh.layer_pyramids).split_at(mesh.layer_pyramids.len() - core_pyramids);
    let inverted =
        |prisms: &[[u32; 6]], hexahedra: &[[u32; 8]], tets: &[[u32; 4]], pyramids: &[[u32; 5]]| {
            (prisms.iter())
                .filter(|p| !prism_positive(&mesh.points, p))
                .count()
                + (hexahedra.iter())
                    .filter(|h| !hexahedron_positive(&mesh.points, h))
                    .count()
                + tets
                    .iter()
                    .filter(|t| !tet_positive(&mesh.points, t))
                    .count()
                + (pyramids.iter())
                    .filter(|p| !pyramid_positive(&mesh.points, p))
                    .count()
        };
    let layers_inverted = inverted(prisms, hexahedra, tets, pyramids);
    let min_scaled_jacobian = prisms
        .iter()
        .map(|p| prism_scaled_jacobian(&mesh.points, p))
        .chain(
            hexahedra
                .iter()
                .map(|h| hexahedron_scaled_jacobian(&mesh.points, h)),
        )
        .fold(f64::INFINITY, f64::min);
    // Layers 7.2: the volume of the layers, each cell as what its faces
    // bound, with every face of four corners split by one diagonal: that
    // of the surface where it is a quadrilateral of the surface.
    let at = |v: u32| mesh.points[v as usize];
    let of_surface: HashMap<[u32; 4], [u32; 2]> = (surface.quads.corners.iter())
        .zip(&surface.quads.triangles)
        .map(|(corners, halves)| {
            let [s, t] = halves.map(|t| surface.mesh.triangles[t as usize]);
            let mut ends = s.into_iter().filter(|v| t.contains(v));
            let diagonal = [ends.next(), ends.next()].map(|v| v.expect("two shared corners"));
            (face_key(corners), diagonal)
        })
        .collect();
    let layer_volume: f64 = Cells::of(mesh)
        .all()
        .map(|(cell, faces)| {
            let origin = at(cell[0]);
            let from = |v: u32| sub(at(v), origin);
            let part = |a: u32, b: u32, c: u32| dot(from(a), cross(from(b), from(c))) / 6.0;
            let volume: f64 = faces
                .iter()
                .map(
                    |face| match face.iter().map(|&k| cell[k]).collect::<Vec<_>>()[..] {
                        [a, b, c] => part(a, b, c),
                        [a, b, c, d] => {
                            let through_first = match of_surface.get(&face_key(&[a, b, c, d])) {
                                Some(diagonal) => diagonal.contains(&a),
                                None => splits_through_first(at, [a, b, c, d]),
                            };
                            if through_first {
                                part(a, b, c) + part(a, c, d)
                            } else {
                                part(a, b, d) + part(b, c, d)
                            }
                        }
                        _ => unreachable!("a face has three or four corners"),
                    },
                )
                .sum();
            volume.abs()
        })
        .sum();
    check.points = mesh.points.len();
    check.cells = mesh.cells();
    check.kinds = mesh.kinds();
    check.volume += layer_volume;
    check.boundary_volume += layer_volume;
    check.region_volume = region;
    check.layers = Some(LayerCheck {
        prisms: prisms.len(),
        hexahedra: hexahedra.len(),
        inverted: layers_inverted,
        faces_wrong: outer.wrong + stray,
        min_scaled_jacobian,
    });
    if let Some(measured) = measure_core(mesh) {
        let cells = mesh.tets.len()
            + mesh.pyramids.len()
            + mesh.prisms.len()
            + mesh.hexahedra.len()
            + mesh.layer_tets.len()
            + mesh.layer_pyramids.len();
        check.cubes = Some(CubeCheck {
            cubes: measured.cubes,
            share_of_cells: measured.cubes as f64 / cells as f64,
            share_of_volume: measured.cube_volume / check.volume,
            inverted: inverted(core_prisms, core_hexahedra, core_tets, core_pyramids),
            not_on_lattice: measured.not_on_lattice.len(),
            joining: measured.joining,
            angles_outside: measured.angles_outside.len(),
            min_angle_deg: measured.min_angle_deg,
            max_angle_deg: measured.max_angle_deg,
            box_uncovered: outer_box.map(|the_box| {
                // G13: the faces on the box against its whole surface.
                let covered: f64 = (outer.on_box.iter())
                    .map(|corners| {
                        let at = |k: usize| mesh.points[corners[k] as usize];
                        (1..corners.len() - 1)
                            .map(|k| {
                                let (u, v) = (sub(at(k), at(0)), sub(at(k + 1), at(0)));
                                0.5 * norm(cross(u, v))
                            })
                            .sum::<f64>()
                    })
                    .sum();
                let far = the_box.far();
                let side = [0, 1, 2].map(|k| far[k] - the_box.min[k]);
                let whole = 2.0 * (side[0] * side[1] + side[1] * side[2] + side[2] * side[0]);
                // What closes a surface that reaches the box is no part
                // of the boundary; the faces of the rest on the box are.
                let closing: f64 = closed.as_ref().map_or(0.0, |closed| {
                    (closed.mesh.triangles[surface.mesh.triangles.len()..].iter())
                        .map(|t| {
                            let [a, b, c] = t.map(|v| closed.mesh.points[v as usize]);
                            0.5 * norm(cross(sub(b, a), sub(c, a)))
                        })
                        .sum()
                });
                (whole - closing - covered - rest_on_box) / whole
            }),
        });
    }
    check
}

#[cfg(test)]
mod tests {
    use super::super::quality::tet_volume;
    use super::*;
    use crate::ridge::{RidgeGraph, RidgeOptions, RidgeSet};
    use crate::spacing::distribute_points;
    use crate::surface::{PatchMethod, RidgeSide, SurfaceOptions, generate_surface, ridge_sides};
    use crate::testutil::cube;

    fn setting(first_height: f64, growth: f64, layers: u32) -> LayerSetting {
        LayerSetting {
            first_height,
            growth,
            layers,
        }
    }

    /// A surface with its ridges, the layers along them, and the layers on
    /// its patches.
    struct Case {
        mesh: TriMesh,
        ridges: RidgeSet,
        size: f64,
        grids: bool,
        layers: Vec<Option<LayerSetting>>,
        /// The parts of the fans of the ridges, by their place.
        fans: Vec<Option<u32>>,
    }

    impl Case {
        fn new(mesh: TriMesh, size: f64) -> Self {
            let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
            let patches = ridges.graph(&mesh).patches.len();
            Case {
                mesh,
                ridges,
                size,
                grids: false,
                layers: vec![None; patches],
                fans: Vec::new(),
            }
        }

        fn graph(&self) -> RidgeGraph {
            self.ridges.graph(&self.mesh)
        }

        /// The patch whose points all satisfy `on`.
        fn patch(&self, on: impl Fn(Vec3) -> bool) -> u32 {
            let graph = self.graph();
            graph
                .patches
                .iter()
                .position(|patch| {
                    patch.triangles.iter().all(|&t| {
                        self.mesh.triangles[t as usize]
                            .iter()
                            .all(|&v| on(self.mesh.points[v as usize]))
                    })
                })
                .expect("a patch there") as u32
        }

        /// Layers on the surface along every ridge of `patch`, on the
        /// other side of the ridge.
        fn bands_around(&mut self, patch: u32, setting: LayerSetting) {
            let graph = self.graph();
            let sides = ridge_sides(&self.mesh, &graph);
            for (r, patches) in sides.iter().enumerate() {
                for side in RidgeSide::BOTH {
                    let other = patches[side.other().index()];
                    if patches[side.index()].is_some_and(|p| p != patch) && other == Some(patch) {
                        let mut layers = self.ridges.lines()[r].layers;
                        layers.set(side, Some(setting));
                        self.ridges.set_layers(r, layers);
                    }
                }
            }
        }

        fn surface(&self) -> SurfaceMesh {
            let graph = self.graph();
            let grid = distribute_points(&self.mesh, &self.ridges, self.size).unwrap();
            let mut options = SurfaceOptions::new(self.size);
            options.layers = self.ridges.lines().iter().map(|l| l.layers).collect();
            options.patch_curved = vec![false; graph.patches.len()];
            options.ridge_curved = vec![false; self.ridges.len()];
            if self.grids {
                options.patch_method = vec![PatchMethod::StructuredQuads; graph.patches.len()];
            }
            generate_surface(&self.mesh, &graph, &grid, &options).unwrap()
        }

        fn fill(&self) -> Result<(SurfaceMesh, VolumeMesh, VolumeCheck), Error> {
            let surface = self.surface();
            let options = VolumeOptions::default();
            let mesh = fill_with_layers(&surface, &self.layers, &self.fans, &options)?;
            let check = check_volume_with_layers(&surface, &mesh, &options);
            Ok((surface, mesh, check))
        }
    }

    /// A box from the origin to `size`, facing outwards.
    fn block(size: Vec3) -> TriMesh {
        let mut mesh = cube();
        for p in &mut mesh.points {
            *p = [p[0] * size[0], p[1] * size[1], p[2] * size[2]];
        }
        mesh
    }

    /// Two surfaces side by side as one.
    fn both(mut a: TriMesh, b: TriMesh) -> TriMesh {
        let offset = a.points.len() as u32;
        a.points.extend(b.points);
        a.triangles
            .extend(b.triangles.iter().map(|t| t.map(|v| v + offset)));
        a
    }

    fn moved(mut mesh: TriMesh, by: Vec3) -> TriMesh {
        for p in &mut mesh.points {
            *p = add(*p, by);
        }
        mesh
    }

    fn has_point(mesh: &VolumeMesh, p: Vec3) -> bool {
        mesh.points.iter().any(|q| norm(sub(*q, p)) < 1e-9)
    }

    fn assert_sound(check: &VolumeCheck) {
        let layers = check.layers.as_ref().expect("layers");
        assert_eq!(layers.inverted, 0);
        assert_eq!(layers.faces_wrong, 0);
        assert!(check.required_hold(), "{check:?}");
    }

    // Layers 8.9 (required): without a setting, the result is that of
    // the volume mesh alone.
    #[test]
    fn without_layers_nothing_changes() {
        let case = Case::new(cube(), 0.25);
        let surface = case.surface();
        let options = VolumeOptions::default();
        let plain = fill_with_quads_watched(&surface.mesh, &surface.quads, &options, &mut |_| true)
            .unwrap();
        assert_eq!(
            fill_with_layers(&surface, &case.layers, &case.fans, &options).unwrap(),
            plain
        );
    }

    // Layers 8.9 (required): layers on one face of a box, with their
    // sides on the layers of the four faces around.
    #[test]
    fn layers_on_one_face_of_a_box() {
        let mut case = Case::new(cube(), 0.25);
        let bottom = case.patch(|p| p[2] == 0.0);
        let layers = setting(0.02, 1.5, 3);
        case.layers[bottom as usize] = Some(layers);
        case.bands_around(bottom, layers);
        let (surface, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        // A prism in every layer on every triangle of the face.
        let on_face = surface
            .triangle_patch
            .iter()
            .filter(|&&p| p == bottom)
            .count();
        assert_eq!(mesh.prisms.len(), 3 * on_face);
        assert!(mesh.hexahedra.is_empty());
        // The points of the layers are at the heights of the layers above
        // the face, straight above its points.
        let heights = layers.distances();
        for (v, p) in surface.mesh.points.iter().enumerate() {
            if p[2] != 0.0 {
                continue;
            }
            for &s in &heights[1..] {
                assert!(has_point(&mesh, [p[0], p[1], s]), "above point {v} at {s}");
            }
        }
        // The sides are the quadrilaterals the surface has there: no
        // point is new on the faces around.
        for p in &mesh.points[surface.mesh.points.len()..] {
            let inside = (0..2).all(|k| p[k] > 1e-9 && p[k] < 1.0 - 1e-9);
            assert!(inside || p[2] > heights[3] + 1e-9, "{p:?}");
        }
    }

    // Hierarchical grid 4.1: in an outer box, what lies outside the
    // surfaces is filled, and the layers grow into it, away from the body.
    // Layers made on the other side are told by the check: the cells then
    // do not fill the region that the surface tells (V3).
    #[test]
    fn layers_in_an_outer_box_grow_out_of_the_body() {
        use super::super::fill::OuterBox;
        let ball = crate::primitive::sphere_surface([0.0; 3], 0.5, 2).unwrap();
        let mut case = Case::new(ball, 0.2);
        for entry in &mut case.layers {
            *entry = Some(setting(0.02, 1.2, 3));
        }
        let surface = case.surface();
        let outer = OuterBox {
            min: [-2.0; 3],
            max: [2.0; 3],
            size: 0.5,
        };
        let options = VolumeOptions {
            cubes: true,
            outer_box: Some(outer),
            ..VolumeOptions::default()
        };
        assert!(options.fills_outside());
        let mesh = fill_with_layers(&surface, &case.layers, &case.fans, &options).unwrap();
        let check = check_volume_with_layers(&surface, &mesh, &options);
        assert!(check.required_hold(), "{check:?}");
        assert!(!mesh.prisms.is_empty());
        // Every point of the layers is on the ball or outside it.
        let far = |p: &Vec3| p.iter().map(|x| x * x).sum::<f64>().sqrt();
        let on_ball = (surface.mesh.points.iter())
            .map(far)
            .fold(f64::INFINITY, f64::min);
        for prism in &mesh.prisms {
            assert!(
                prism
                    .iter()
                    .all(|&v| far(&mesh.points[v as usize]) >= on_ball - 1e-12)
            );
        }
        let (region, enclosed) = check.region_volume.unwrap();
        assert!((region - (64.0 - enclosed)).abs() < 1e-9);
        assert!((check.volume - region).abs() < 1e-9 * region);
        // The layers on the inside of the ball, and the box filled about
        // them: the cells overlap, and their volume is not the region's.
        let inside = make_layers(&surface, &case.layers, &case.fans).unwrap();
        let wrong = fill_layers(&inside, &options).unwrap();
        let check = check_volume_with_layers(&surface, &wrong, &options);
        assert!(!check.fills_the_region() && !check.required_hold());
    }

    // Layers 8.10 (required): a body cut at a face of the outer box, open
    // there. The curves of the points of its border lie in the face, the
    // sides of the layers there are part of the boundary, and the gap
    // comes out on the face between them and the cubes. A ball that meets
    // the face at a right angle, one that meets it at a slant, and a box
    // whose ridges end on the face; the face is a far one of the box whose
    // coordinate the sum of the cubes gives only with rounding.
    #[test]
    fn layers_reach_a_face_of_the_outer_box() {
        use super::super::fill::OuterBox;
        use crate::knife::{Cut, cut};
        let ball = |center: Vec3| crate::primitive::sphere_surface(center, 0.5, 2).unwrap();
        let block = moved(block([1.0, 0.6, 0.5]), [-0.5, -0.3, -0.25]);
        let cases = [
            (ball([0.0; 3]), 0.0, [-2.0, -2.0, -2.0], 0.5),
            (ball([0.0, -0.2, 0.0]), 0.0, [-2.0, -2.0, -2.0], 0.5),
            (block, 0.1, [-2.0, -2.3, -2.0], 0.3),
        ];
        for (body, at, min, size) in cases {
            let half = cut(
                &body,
                &Cut {
                    axis: 1,
                    at,
                    keep_above: false,
                    within: 0.0,
                },
            )
            .mesh;
            let mut case = Case::new(half, 0.2);
            for entry in &mut case.layers {
                *entry = Some(setting(0.02, 1.2, 3));
            }
            let surface = case.surface();
            let outer = OuterBox {
                min,
                max: [2.0, at, 2.0],
                size,
            };
            assert_eq!(outer.far()[1], at);
            let options = VolumeOptions {
                cubes: true,
                outer_box: Some(outer),
                ..VolumeOptions::default()
            };
            let layers = make_layers_in(&surface, &case.layers, &case.fans, true).unwrap();
            assert!(layers.defects.is_empty(), "{:?}", layers.defects);
            let mesh = fill_layers(&layers, &options).unwrap();
            let check = check_volume_with_layers(&surface, &mesh, &options);
            assert!(check.required_hold(), "{check:?}");
            assert_eq!(check.layers.as_ref().unwrap().inverted, 0);
            assert!(!mesh.prisms.is_empty() && mesh.core.unwrap().cubes > 0);
            // Nothing lies beyond the face, and the layers have faces on
            // it.
            assert!(mesh.points.iter().all(|p| p[1] <= at));
            let on_face = |cell: &[u32]| {
                cell.iter()
                    .filter(|&&v| mesh.points[v as usize][1] == at)
                    .count()
            };
            assert!(mesh.prisms.iter().any(|prism| on_face(prism) == 4));
            // Without the box the surface is open.
            assert!(make_layers(&surface, &case.layers, &case.fans).is_err());
        }
        // A ball that lies flat against the face: the tilt that would
        // bring the curves of its border into the face is longer than the
        // tilts reach, and the points have no curve.
        let flat = cut(
            &ball([0.0, -0.49, 0.0]),
            &Cut {
                axis: 1,
                at: 0.0,
                keep_above: false,
                within: 0.0,
            },
        )
        .mesh;
        let mut case = Case::new(flat, 0.2);
        for entry in &mut case.layers {
            *entry = Some(setting(0.02, 1.2, 3));
        }
        let surface = case.surface();
        let layers = make_layers_in(&surface, &case.layers, &case.fans, true).unwrap();
        let border: Vec<u32> = (0..surface.mesh.points.len() as u32)
            .filter(|&v| surface.mesh.points[v as usize][1] == 0.0)
            .collect();
        assert!(!border.is_empty());
        for v in border {
            assert!(layers.defects.no_curve.contains(&v), "{v}");
        }
    }

    // Layers 8.10 (required): fans along the ridges of a box cut at a face
    // of the outer box, four of which end on the face. Their curves there
    // lie in the face, and the cells of the fans have faces on it.
    #[test]
    fn fans_end_on_a_face_of_the_outer_box() {
        use super::super::fill::OuterBox;
        use crate::knife::{Cut, cut};
        let (at, parts, n) = (0.1, 3, 3);
        let block = moved(block([1.0, 0.6, 0.5]), [-0.5, -0.3, -0.25]);
        let half = cut(
            &block,
            &Cut {
                axis: 1,
                at,
                keep_above: false,
                within: 0.0,
            },
        )
        .mesh;
        let mut case = Case::new(half, 0.2);
        for entry in &mut case.layers {
            *entry = Some(setting(0.02, 1.2, n));
        }
        let surface = case.surface();
        let options = VolumeOptions {
            cubes: true,
            outer_box: Some(OuterBox {
                min: [-2.0, -2.3, -2.0],
                max: [2.0, at, 2.0],
                size: 0.3,
            }),
            ..VolumeOptions::default()
        };
        let on_face = |points: &[Vec3]| points.iter().filter(|p| p[1] == at).count();
        let without = make_layers_in(&surface, &case.layers, &case.fans, true).unwrap();
        // On every ridge but those of the border.
        let graph = case.graph();
        case.fans = graph
            .ridges
            .iter()
            .map(|ridge| {
                let in_face = |&v: &u32| case.mesh.points[v as usize][1] == at;
                (!ridge.points.iter().all(in_face)).then_some(parts)
            })
            .collect();
        assert_eq!(case.fans.iter().flatten().count(), 8);
        let layers = make_layers_in(&surface, &case.layers, &case.fans, true).unwrap();
        assert_no_defects(&layers);
        // At each of the four ends on the face, a curve for each of the two
        // patches in place of the one they shared, and those between them.
        assert_eq!(
            on_face(&layers.points),
            on_face(&without.points) + 4 * parts as usize * n as usize
        );
        // The first cells of a fan are prisms along its ridge: at its end
        // one has a triangle on the face, with the point of the ridge.
        let end_on_face = layers.prisms.iter().any(|prism| {
            let there: Vec<u32> = (prism.iter().copied())
                .filter(|&v| layers.points[v as usize][1] == at)
                .collect();
            there.len() == 3
                && there
                    .iter()
                    .filter(|&&v| (v as usize) < surface.mesh.points.len())
                    .count()
                    == 1
        });
        assert!(end_on_face);
        let mesh = fill_layers(&layers, &options).unwrap();
        let check = check_volume_with_layers(&surface, &mesh, &options);
        assert!(check.required_hold(), "{check:?}");
        assert_eq!(check.layers.as_ref().unwrap().inverted, 0);
        assert!(mesh.points.iter().all(|p| p[1] <= at));
        // Two fans cannot end at one point of the border: there the fan of
        // a ridge that ends on the face is not made.
        let two = graph
            .ridges
            .iter()
            .position(|ridge| {
                ridge
                    .points
                    .iter()
                    .all(|&v| case.mesh.points[v as usize][1] == at)
            })
            .unwrap();
        case.fans[two] = Some(parts);
        let layers = make_layers_in(&surface, &case.layers, &case.fans, true).unwrap();
        assert!(!layers.defects.no_fans.is_empty());
    }

    // The boundary of a volume mesh in named groups, for the formats that
    // name it: the faces of the surface by what their patches are named,
    // the rest by the faces of the outer box. Together they close the
    // region, facing out of it, and the files hold all of them.
    #[test]
    fn the_boundary_of_a_volume_mesh_is_in_named_groups() {
        use super::super::fill::OuterBox;
        use crate::io::boundary::{boundary_groups, write_boundary_obj, write_su2};
        use crate::knife::{Cut, cut};
        let at = 0.1;
        let block = moved(block([1.0, 0.6, 0.5]), [-0.5, -0.3, -0.25]);
        let half = cut(
            &block,
            &Cut {
                axis: 1,
                at,
                keep_above: false,
                within: 0.0,
            },
        )
        .mesh;
        let mut case = Case::new(half, 0.2);
        for entry in &mut case.layers {
            *entry = Some(setting(0.02, 1.2, 3));
        }
        let surface = case.surface();
        let outer = OuterBox {
            min: [-2.0, -2.3, -2.0],
            max: [2.0, at, 2.0],
            size: 0.3,
        };
        let options = VolumeOptions {
            cubes: true,
            outer_box: Some(outer),
            ..VolumeOptions::default()
        };
        let layers = make_layers_in(&surface, &case.layers, &case.fans, true).unwrap();
        let mesh = fill_layers(&layers, &options).unwrap();
        let groups = boundary_groups(&mesh, &surface, &|_| "the body".to_string(), Some(&outer));
        let names: Vec<&str> = groups.iter().map(|group| group.name.as_str()).collect();
        assert_eq!(
            names,
            ["the_body", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax"]
        );
        // Every face of the surface mesh, and no other, is of the body.
        assert_eq!(groups[0].faces.len(), surface.faces().len());
        // On the face the body reaches: the faces of cubes, the sides of
        // the layers, and the triangles of the gap between them.
        let reached = &groups[4];
        assert!(reached.faces.iter().any(|face| face.len() == 3));
        assert!(reached.faces.iter().any(|face| face.len() == 4));
        assert!(
            (reached.faces.iter().flatten()).all(|&v| mesh.points[v as usize][1] == at),
            "ymax"
        );
        // Closed, and facing out: every edge goes once each way, and the
        // faces enclose the volume of the region as a positive one.
        let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
        let mut volume = 0.0;
        for face in groups.iter().flat_map(|group| &group.faces) {
            let n = face.len();
            for k in 0..n {
                let (a, b) = (face[k], face[(k + 1) % n]);
                *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
            let p = |k: usize| mesh.points[face[k] as usize];
            for k in 1..n - 1 {
                volume += dot(p(0), cross(p(k), p(k + 1))) / 6.0;
            }
        }
        assert!(edges.values().all(|&count| count == 0));
        // The box is of whole cubes, the body 0.4 thick below the cut.
        let far = outer.far();
        let region = (0..3).map(|k| far[k] - outer.min[k]).product::<f64>() - 1.0 * 0.4 * 0.5;
        assert!((volume - region).abs() < 1e-9, "{volume} {region}");
        // SU2: every cell, every point, a marker for every group.
        let mut su2 = Vec::new();
        write_su2(&mut su2, &mesh, &groups).unwrap();
        let su2 = String::from_utf8(su2).unwrap();
        let value = |key: &str| -> Vec<usize> {
            su2.lines()
                .filter_map(|line| line.strip_prefix(key))
                .map(|rest| rest.trim().parse().unwrap())
                .collect()
        };
        let cells = mesh.tets.len()
            + mesh.layer_tets.len()
            + mesh.pyramids.len()
            + mesh.layer_pyramids.len()
            + mesh.prisms.len()
            + mesh.hexahedra.len();
        assert_eq!(value("NDIME="), [3]);
        assert_eq!(value("NELEM="), [cells]);
        assert_eq!(value("NPOIN="), [mesh.points.len()]);
        assert_eq!(value("NMARK="), [groups.len()]);
        let sizes: Vec<usize> = groups.iter().map(|group| group.faces.len()).collect();
        assert_eq!(value("MARKER_ELEMS="), sizes);
        assert!(su2.contains("MARKER_TAG= the_body\n"));
        let lines = su2.lines().count();
        assert_eq!(
            lines,
            4 + cells + mesh.points.len() + 2 * groups.len() + sizes.iter().sum::<usize>()
        );
        // OpenFOAM: every face once, the faces between two cells first,
        // in the order of their owners and neighbors, then the patches.
        let poly = crate::io::openfoam::poly_mesh(&mesh, &groups).unwrap();
        let boundary: usize = sizes.iter().sum();
        let sides = 4 * (mesh.tets.len() + mesh.layer_tets.len())
            + 5 * (mesh.pyramids.len() + mesh.layer_pyramids.len() + mesh.prisms.len())
            + 6 * mesh.hexahedra.len();
        let inner = poly.neighbour.len();
        assert_eq!(poly.cells, cells);
        assert_eq!(2 * inner + boundary, sides);
        assert_eq!(poly.faces.len(), inner + boundary);
        assert_eq!(poly.owner.len(), poly.faces.len());
        assert!((0..inner).all(|f| poly.owner[f] < poly.neighbour[f]));
        assert!((1..inner).all(
            |f| (poly.owner[f - 1], poly.neighbour[f - 1]) < (poly.owner[f], poly.neighbour[f])
        ));
        let starts: Vec<usize> = poly.patches.iter().map(|patch| patch.start).collect();
        let counts: Vec<usize> = poly.patches.iter().map(|patch| patch.faces).collect();
        assert_eq!(counts, sizes);
        assert_eq!(starts[0], inner);
        assert!((1..starts.len()).all(|k| starts[k] == starts[k - 1] + counts[k - 1]));
        // Every face faces out of its owner: the volume of every cell,
        // from the faces it owns and those it is the neighbor of, is
        // positive, and they add up to the region.
        let mut of_cell = vec![0.0; cells];
        for (f, face) in poly.faces.iter().enumerate() {
            let p = |k: usize| mesh.points[face[k] as usize];
            let part: f64 = (1..face.len() - 1)
                .map(|k| dot(p(0), cross(p(k), p(k + 1))) / 6.0)
                .sum();
            of_cell[poly.owner[f] as usize] += part;
            if f < inner {
                of_cell[poly.neighbour[f] as usize] -= part;
            }
        }
        assert!(of_cell.iter().all(|&v| v > 0.0));
        assert!((of_cell.iter().sum::<f64>() - region).abs() < 1e-9);
        let mut text = Vec::new();
        poly.write_boundary(&mut text).unwrap();
        let text = String::from_utf8(text).unwrap();
        assert!(text.contains("    the_body\n    {\n        type            patch;\n"));
        assert!(text.contains(&format!("startFace       {inner};")));
        let mut text = Vec::new();
        poly.write_faces(&mut text).unwrap();
        let text = String::from_utf8(text).unwrap();
        assert_eq!(
            text.lines()
                .filter(|line| line.ends_with(')') && line.len() > 1)
                .count(),
            poly.faces.len()
        );
        // OBJ: the points of the boundary alone, and a group for each.
        let mut obj = Vec::new();
        write_boundary_obj(&mut obj, &mesh.points, &groups).unwrap();
        let obj = String::from_utf8(obj).unwrap();
        let starting = |start: &str| obj.lines().filter(|line| line.starts_with(start)).count();
        let mut used: Vec<u32> = (groups.iter().flat_map(|group| group.faces.iter().flatten()))
            .copied()
            .collect();
        used.sort_unstable();
        used.dedup();
        assert!(used.len() < mesh.points.len());
        assert_eq!(starting("v "), used.len());
        assert_eq!(starting("g "), groups.len());
        assert_eq!(starting("f "), sizes.iter().sum::<usize>());
        let read = crate::io::obj::parse_obj(&obj).unwrap();
        assert_eq!(read.points.len(), used.len());
        // Without the box the names of its faces are not known.
        let unnamed = boundary_groups(&mesh, &surface, &|_| "body".to_string(), None);
        assert_eq!(unnamed.len(), 2);
        assert_eq!(unnamed[1].name, crate::io::boundary::OTHER_FACES);
    }

    // Layers 8.9 (required): layers all over a cube, on its outside. The
    // curves of the points of its ridges are as high above both faces, and
    // those of its corners above all three.
    #[test]
    fn layers_around_a_cube() {
        let inner = moved(block([1.0, 1.0, 1.0]), [1.0, 1.0, 1.0]);
        let mut case = Case::new(both(block([3.0, 3.0, 3.0]), inner), 0.5);
        let layers = setting(0.05, 1.2, 3);
        let graph = case.graph();
        for (patch, entry) in graph.patches.iter().enumerate() {
            let p = case.mesh.points[case.mesh.triangles[entry.triangles[0] as usize][0] as usize];
            if p.iter().all(|x| (1.0..=2.0).contains(x)) {
                case.layers[patch] = Some(layers);
            }
        }
        let (surface, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        let total = layers.total();
        for p in &surface.mesh.points {
            if !p.iter().all(|x| (1.0..=2.0).contains(x)) {
                continue;
            }
            // As far out of every face the point lies on as the layers
            // are thick.
            let top = [0, 1, 2].map(|k| {
                if p[k] == 1.0 {
                    1.0 - total
                } else if p[k] == 2.0 {
                    2.0 + total
                } else {
                    p[k]
                }
            });
            let on = (0..3).filter(|&k| p[k] == 1.0 || p[k] == 2.0).count();
            if on >= 2 {
                // A point of a ridge or a corner: at this height from
                // every face it is on.
                assert!(has_point(&mesh, top), "{p:?} -> {top:?}");
                continue;
            }
            // A point inside a face is as high above it, and leans away
            // from the middle of the face, less than the points of the
            // ridges do.
            let leans = mesh.points.iter().any(|q| {
                let k = (0..3)
                    .find(|&k| p[k] == 1.0 || p[k] == 2.0)
                    .expect("a face");
                let aside = sub(*q, top);
                let outwards: f64 = (0..3)
                    .filter(|&o| o != k)
                    .map(|o| aside[o] * (p[o] - 1.5))
                    .sum();
                aside[k].abs() < 1e-12 && norm(aside) < total && outwards >= -1e-9
            });
            assert!(leans, "{p:?} -> {top:?}");
        }
    }

    // Layers 8.9 (required): layers on four faces inside a box, with the
    // layers of the two other faces at their sides, and blocks of
    // hexahedra along the four ridges between them.
    #[test]
    fn blocks_along_the_ridges_between_walls() {
        let mut case = Case::new(cube(), 0.25);
        let layers = setting(0.02, 1.5, 3);
        let walls: Vec<u32> = [
            case.patch(|p| p[0] == 0.0),
            case.patch(|p| p[0] == 1.0),
            case.patch(|p| p[1] == 0.0),
            case.patch(|p| p[1] == 1.0),
        ]
        .to_vec();
        for &wall in &walls {
            case.layers[wall as usize] = Some(layers);
            case.bands_around(wall, layers);
        }
        let (surface, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        // Along each of the four ridges, a block of 3 by 3 hexahedra
        // between every two grid points.
        let along = surface
            .mesh
            .points
            .iter()
            .filter(|p| p[0] == 0.0 && p[1] == 0.0)
            .count()
            - 1;
        assert_eq!(mesh.hexahedra.len(), 4 * 9 * along);
        // The points of the blocks are at the heights of the layers above
        // both walls.
        let s = layers.distances();
        for z in surface
            .mesh
            .points
            .iter()
            .filter(|p| p[0] == 0.0 && p[1] == 0.0)
            .map(|p| p[2])
        {
            for j in 0..=3 {
                for k in 0..=3 {
                    assert!(has_point(&mesh, [s[j], s[k], z]), "{j} {k} at {z}");
                    assert!(has_point(&mesh, [1.0 - s[j], 1.0 - s[k], z]));
                }
            }
        }
    }

    // Layers 8.9 (required): layers on all six faces inside a box, with
    // blocks along all its ridges and at its corners.
    #[test]
    fn blocks_at_the_corners_of_a_box() {
        let mut case = Case::new(cube(), 0.25);
        let layers = setting(0.02, 1.5, 2);
        for patch in 0..case.layers.len() as u32 {
            case.layers[patch as usize] = Some(layers);
            case.bands_around(patch, layers);
        }
        let (_, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        let s = layers.distances();
        for i in 0..=2 {
            for j in 0..=2 {
                for k in 0..=2 {
                    assert!(has_point(&mesh, [s[i], s[j], s[k]]));
                    assert!(has_point(&mesh, [1.0 - s[i], s[j], 1.0 - s[k]]));
                }
            }
        }
        // Every element once: the layers fill what lies within their
        // thickness of the faces.
        let core = (1.0 - 2.0 * layers.total()).powi(3);
        let at = |v: u32| mesh.points[v as usize];
        let tet = |a: u32, b: u32, c: u32, d: u32| tet_volume(&[at(a), at(b), at(c), at(d)]);
        let cells: f64 = mesh
            .prisms
            .iter()
            .map(|&[a, b, c, d, e, f]| tet(a, b, c, d) + tet(b, c, d, e) + tet(c, d, e, f))
            .chain(mesh.hexahedra.iter().map(|&[a, b, c, d, e, f, g, h]| {
                tet(a, b, d, e)
                    + tet(b, c, d, g)
                    + tet(b, d, e, g)
                    + tet(e, g, f, b)
                    + tet(e, h, g, d)
            }))
            .sum();
        assert!((cells - (1.0 - core)).abs() < 1e-9, "{cells}");
    }

    // Layers 8.9 (required): layers on a patch made as a structured grid
    // are hexahedra, with pyramids on their outer faces.
    #[test]
    fn layers_on_a_structured_grid_are_hexahedra() {
        let mut case = Case::new(cube(), 0.25);
        case.grids = true;
        let bottom = case.patch(|p| p[2] == 0.0);
        let layers = setting(0.02, 1.5, 3);
        case.layers[bottom as usize] = Some(layers);
        case.bands_around(bottom, layers);
        let (surface, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        assert!(mesh.prisms.is_empty());
        let on_face = surface
            .quads
            .triangles
            .iter()
            .filter(|halves| surface.triangle_patch[halves[0] as usize] == bottom)
            .count();
        assert_eq!(mesh.hexahedra.len(), 3 * on_face);
        // A pyramid on the outer face of every stack and on every
        // quadrilateral that is left: those at the sides of the layers
        // have none.
        assert_eq!(
            mesh.pyramids.len(),
            surface.quads.corners.len() - surface.layers.quads.len()
        );
    }

    /// A square prism of side 1, `height` high along z, whose square turns
    /// by `twist` (radians) about the z axis from the bottom to the top.
    /// Its four sides are not flat; each is `across` by `up` cells of two
    /// triangles. The top and the bottom are fans of triangles from their
    /// centers.
    fn twisted_prism(across: usize, up: usize, twist: f64, height: f64) -> TriMesh {
        let corners = [[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]];
        let ring = 4 * across;
        let mut mesh = TriMesh::default();
        for j in 0..=up {
            let (sin, cos) = (twist * j as f64 / up as f64).sin_cos();
            for k in 0..ring {
                let (from, to) = (corners[k / across], corners[(k / across + 1) % 4]);
                let u = (k % across) as f64 / across as f64;
                let (x, y) = (
                    from[0] + u * (to[0] - from[0]),
                    from[1] + u * (to[1] - from[1]),
                );
                mesh.points.push([
                    x * cos - y * sin,
                    x * sin + y * cos,
                    height * j as f64 / up as f64,
                ]);
            }
        }
        let at = |k: usize, j: usize| (j * ring + k % ring) as u32;
        for j in 0..up {
            for k in 0..ring {
                mesh.triangles
                    .push([at(k, j), at(k + 1, j), at(k + 1, j + 1)]);
                mesh.triangles
                    .push([at(k, j), at(k + 1, j + 1), at(k, j + 1)]);
            }
        }
        for (j, upward) in [(0, false), (up, true)] {
            let center = mesh.points.len() as u32;
            mesh.points.push([0.0, 0.0, height * j as f64 / up as f64]);
            for k in 0..ring {
                let (a, b) = (at(k, j), at(k + 1, j));
                mesh.triangles.push(if upward {
                    [center, a, b]
                } else {
                    [center, b, a]
                });
            }
        }
        mesh
    }

    // Layers 8.10 (required): layers on the sides of a twisted prism, made
    // as structured grids. The faces of the hexahedra are not flat, and
    // the volumes of the cells, each face split by its one diagonal
    // (layers 7.2), are together the volume that the surface mesh
    // encloses (V3). As five tetrahedra each, they are not.
    #[test]
    fn the_cells_of_layers_on_a_curved_grid_fill_the_region() {
        let mut case = Case::new(twisted_prism(4, 8, 60f64.to_radians(), 2.0), 0.2);
        case.grids = true;
        let layers = setting(0.02, 1.5, 3);
        let flat = [case.patch(|p| p[2] == 0.0), case.patch(|p| p[2] == 2.0)];
        for patch in 0..case.layers.len() as u32 {
            if !flat.contains(&patch) {
                case.layers[patch as usize] = Some(layers);
                case.bands_around(patch, layers);
            }
        }
        let (_, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        assert!(mesh.prisms.is_empty() && !mesh.hexahedra.is_empty());
        let (region, _) = check.region_volume.unwrap();
        assert!(
            (check.volume - region).abs() <= 1e-12 * region,
            "{} {region}",
            check.volume
        );
        let at = |v: u32| mesh.points[v as usize];
        let tet = |a: u32, b: u32, c: u32, d: u32| tet_volume(&[at(a), at(b), at(c), at(d)]);
        let rest: f64 = (mesh.tets.iter())
            .map(|&[a, b, c, d]| tet(a, b, c, d).abs())
            .chain(
                mesh.pyramids
                    .iter()
                    .map(|&[a, b, c, d, e]| (tet(a, b, c, e) + tet(a, c, d, e)).abs()),
            )
            .sum();
        let as_five: f64 = (mesh.hexahedra.iter())
            .map(|&[a, b, c, d, e, f, g, h]| {
                tet(a, b, d, e)
                    + tet(b, c, d, g)
                    + tet(b, d, e, g)
                    + tet(e, g, f, b)
                    + tet(e, h, g, d)
            })
            .sum();
        assert!(
            (rest + as_five - region).abs() > 1e-6 * region,
            "{} {region}",
            rest + as_five
        );
    }

    // Layers 8.9 (required): where nothing bears the side of layers, the
    // layers are made with the bands that are missing and their open
    // sides told, and the rest is not filled.
    #[test]
    fn layers_without_a_side_to_end_on_are_defects() {
        let mut case = Case::new(cube(), 0.25);
        let bottom = case.patch(|p| p[2] == 0.0);
        let layers = setting(0.02, 1.5, 3);
        case.layers[bottom as usize] = Some(layers);
        let surface = case.surface();
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        // The cells are made all the same: three on every triangle.
        let triangles = surface
            .triangle_patch
            .iter()
            .filter(|&&patch| patch == bottom)
            .count();
        assert_eq!(made.prisms.len(), 3 * triangles);
        // A band is missing on each of the four patches around, and the
        // sides of the layers are open there.
        let bands = &made.defects.missing_bands;
        assert_eq!(bands.len(), 4);
        assert!(bands.iter().all(|band| band.for_patch == bottom
            && band.patch != bottom
            && band.setting == layers
            && band.why == "it has none"));
        assert!(!made.defects.open_sides.is_empty());
        assert!(made.defects.turned.is_empty());
        // The rest is not filled.
        let error = fill_layers(&made, &VolumeOptions::default())
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(error.contains("must have layers on the surface"), "{error}");
        assert!(case.fill().is_err());
    }

    // Layers 8.9 (required): layers from two faces that meet in the
    // middle are a defect, and the rest is not filled. Here they are
    // those around two cubes that stand closer than the layers are thick.
    #[test]
    fn layers_that_run_into_each_other_are_defects() {
        let first = moved(block([1.0, 1.0, 1.0]), [1.0, 1.0, 1.0]);
        let second = moved(block([1.0, 1.0, 1.0]), [2.2, 1.0, 1.0]);
        let mut case = Case::new(both(both(block([4.2, 3.0, 3.0]), first), second), 0.5);
        let layers = setting(0.05, 1.2, 3);
        let graph = case.graph();
        for (patch, entry) in graph.patches.iter().enumerate() {
            let p = case.mesh.points[case.mesh.triangles[entry.triangles[0] as usize][0] as usize];
            if p[1..].iter().all(|x| (1.0..=2.0).contains(x)) {
                case.layers[patch] = Some(layers);
            }
        }
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        assert!(!made.prisms.is_empty());
        assert!(!made.defects.cuts.is_empty());
        assert!(made.defects.turned.is_empty() && made.defects.open_sides.is_empty());
        let error = case.fill().map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("cut each other"), "{error}");
    }

    // Layers 8.2: the layers along a ridge on the surface must be as many
    // at every grid point. Where layers from two ridges of a narrow face
    // meet and are fewer, they do not bear the side.
    #[test]
    fn layers_on_the_surface_that_are_fewer_do_not_bear_a_side() {
        let mut case = Case::new(block([1.0, 1.0, 0.2]), 0.25);
        let layers = setting(0.04, 1.5, 3);
        for patch in [case.patch(|p| p[2] == 0.0), case.patch(|p| p[2] == 0.2)] {
            case.layers[patch as usize] = Some(layers);
            case.bands_around(patch, layers);
        }
        let error = case.fill().map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("do not have as many layers"), "{error}");
    }

    // Layers 8.9 (required): layers all over a sphere, on its outside.
    #[test]
    fn layers_around_a_sphere() {
        use crate::primitive::{box_surface, sphere_surface};
        let ball = sphere_surface([0.0; 3], 0.5, 3).unwrap();
        let around = box_surface([-1.5; 3], [1.5; 3]).unwrap();
        let first = around.points.len();
        let mut case = Case::new(both(around, ball), 0.2);
        let layers = setting(0.02, 1.3, 4);
        let ball_patch = case.patch(|p| norm(p) < 0.6);
        case.layers[ball_patch as usize] = Some(layers);
        let (surface, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        assert!(first > 0 && mesh.hexahedra.is_empty());
        // Every point of the layers is about as far from the sphere as
        // its layer is high: the faces are flat, so a little further.
        let n = surface.mesh.points.len();
        let made = mesh
            .prisms
            .iter()
            .flatten()
            .filter(|&&v| v as usize >= n)
            .map(|&v| norm(mesh.points[v as usize]) - 0.5);
        let s = layers.distances();
        for height in made {
            let nearest = s[1..]
                .iter()
                .map(|x| (height - x).abs())
                .fold(f64::INFINITY, f64::min);
            assert!(nearest < 0.02 * 0.5, "{height}");
        }
        assert!(check.layers.as_ref().unwrap().min_scaled_jacobian > 0.5);
    }

    // Layers 8.9 (required): on a box that leans, the curves at the edge
    // of the layers lie on the leaning faces, and the curves between
    // lean as they do.
    #[test]
    fn layers_lean_as_the_faces_at_their_sides() {
        let mut mesh = cube();
        for p in &mut mesh.points {
            p[0] += 0.5 * p[2];
        }
        let mut case = Case::new(mesh, 0.25);
        let bottom = case.patch(|p| p[2] == 0.0);
        let layers = setting(0.02, 1.5, 3);
        case.layers[bottom as usize] = Some(layers);
        case.bands_around(bottom, layers);
        let (surface, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        // Inside the face the layers are as high as they are set, and
        // every curve is straight and leans the way the faces do, by no
        // more than they do: half its height.
        let s = layers.distances();
        for p in &surface.mesh.points {
            let inside = p[2] == 0.0 && (0..2).all(|k| p[k] > 1e-9 && p[k] < 1.0 - 1e-9);
            if inside {
                let lean = mesh
                    .points
                    .iter()
                    .find(|q| {
                        (q[2] - s[1]).abs() < 1e-12 && (q[1] - p[1]).abs() < 1e-9 && {
                            let dx = q[0] - p[0];
                            dx > 0.0 && dx <= 0.5 * s[1] + 1e-12
                        }
                    })
                    .map(|q| (q[0] - p[0]) / s[1])
                    .unwrap_or_else(|| panic!("{p:?}"));
                for &h in &s[1..] {
                    let at = [p[0] + lean * h, p[1], h];
                    assert!(
                        mesh.points
                            .iter()
                            .any(|q| (0..3).all(|k| (q[k] - at[k]).abs() < 1e-9)),
                        "{p:?} {h}"
                    );
                }
            }
        }
    }

    // Layers 8.10 (required): layers on walls that meet at ridges folded
    // inwards, without layers on the surface along them, where the edges
    // of the surface are shorter than the layers are thick. The curves
    // beside the ridges lean with those of the ridges, less the farther
    // from them.
    #[test]
    fn layers_lean_away_from_ridges_folded_inwards() {
        let mut case = Case::new(cube(), 0.25);
        let layers = setting(0.1, 1.0, 3);
        for patch in 0..case.layers.len() {
            case.layers[patch] = Some(layers);
        }
        let surface = case.surface();
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert!(made.defects.is_empty());
        let (_, _, check) = case.fill().unwrap();
        assert_sound(&check);
        let total = layers.total();
        // The last point of the curve of every point of the surface.
        let mut above: HashMap<u32, u32> = HashMap::new();
        for prism in &made.prisms {
            for k in 0..3 {
                above.insert(prism[k], prism[k + 3]);
            }
        }
        for hexahedron in &made.hexahedra {
            for k in 0..4 {
                above.insert(hexahedron[k], hexahedron[k + 4]);
            }
        }
        let top = |v: usize| {
            let mut v = v as u32;
            for _ in 0..3 {
                v = above[&v];
            }
            made.points[v as usize]
        };
        let (mut near, mut far) = (0.0f64, 0.0f64);
        for (v, p) in surface.mesh.points.iter().enumerate() {
            let q = top(v);
            let walls = (0..3).filter(|&k| p[k] == 0.0 || p[k] == 1.0).count();
            if walls == 2 {
                // A point of a ridge: as high above both of its walls,
                // leaning along the ridge towards its middle.
                for k in 0..3 {
                    if p[k] == 0.0 {
                        assert!((q[k] - total).abs() < 1e-12, "{p:?} -> {q:?}");
                    } else if p[k] == 1.0 {
                        assert!((q[k] - (1.0 - total)).abs() < 1e-12, "{p:?} -> {q:?}");
                    } else {
                        assert!((q[k] - p[k]) * (0.5 - p[k]) >= -1e-9, "{p:?} -> {q:?}");
                    }
                }
            }
            if walls == 1 && p[2] == 0.0 {
                // A point inside the bottom: as high above it, leaning
                // towards its middle.
                assert!((q[2] - total).abs() < 1e-12, "{p:?} -> {q:?}");
                let lean = [q[0] - p[0], q[1] - p[1]];
                assert!(lean[0] * (0.5 - p[0]) + lean[1] * (0.5 - p[1]) >= -1e-9);
                let size = lean[0].hypot(lean[1]);
                let from_walls = p[0].min(1.0 - p[0]).min(p[1]).min(1.0 - p[1]);
                if from_walls <= 0.26 {
                    near = near.max(size);
                } else if from_walls >= 0.4 {
                    far = far.max(size);
                }
            }
        }
        assert!(near > 0.0 && near < total, "{near}");
        assert!(far < near, "{far} {near}");
    }

    /// The inner of two boxes, with layers on its faces, which grow
    /// outwards, and fans of `parts` along its ridges.
    fn cube_with_fans(parts: u32) -> (Case, LayerSetting) {
        let inner = moved(block([1.0, 1.0, 1.0]), [1.0, 1.0, 1.0]);
        let mut case = Case::new(both(block([3.0, 3.0, 3.0]), inner), 0.5);
        let layers = setting(0.05, 1.2, 3);
        let graph = case.graph();
        let within = |v: u32| {
            case.mesh.points[v as usize]
                .iter()
                .all(|x| (1.0..=2.0).contains(x))
        };
        let on: Vec<bool> = graph
            .patches
            .iter()
            .map(|entry| within(case.mesh.triangles[entry.triangles[0] as usize][0]))
            .collect();
        let fans: Vec<Option<u32>> = graph
            .ridges
            .iter()
            .map(|ridge| ridge.points.iter().all(|&v| within(v)).then_some(parts))
            .collect();
        for (patch, on) in on.into_iter().enumerate() {
            if on {
                case.layers[patch] = Some(layers);
            }
        }
        case.fans = fans;
        (case, layers)
    }

    // Layers 8.10 (required): fans along the twelve ridges of a cube with
    // layers on all its faces. The curves of the faces go straight out,
    // those added along the ridges and around the corners keep the
    // distance of their layer from the cube, and the first cells are
    // prisms along the ridges, pyramids and tetrahedra around the corners.
    #[test]
    fn fans_round_a_cube() {
        let (case, layers) = cube_with_fans(3);
        let surface = case.surface();
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        // Every cell is told the patch it stands over, one with layers.
        assert_eq!(
            made.cell_patches.len(),
            made.prisms.len() + made.hexahedra.len() + made.tets.len() + made.pyramids.len()
        );
        assert!(
            made.cell_patches
                .iter()
                .all(|&patch| case.layers[patch as usize].is_some())
        );
        assert!(
            made.defects.is_empty(),
            "{:?}",
            made.defects.describe(&made.points, &|p| p.to_string())
        );
        // Around each corner, three rings of three: two of quadrilaterals
        // and one of triangles.
        assert_eq!(made.pyramids.len(), 8 * 6);
        assert_eq!(made.tets.len(), 8 * 3);
        let s = layers.distances();
        let from_cube = |p: Vec3| {
            let out = [0, 1, 2].map(|k| (1.0 - p[k]).max(p[k] - 2.0).max(0.0));
            norm(out)
        };
        for p in &made.points[surface.mesh.points.len()..] {
            let d = from_cube(*p);
            assert!(s[1..].iter().any(|h| (d - h).abs() < 1e-12), "{p:?} {d}");
        }
        // Every point of a face has a curve straight out of it.
        let total = layers.total();
        for p in &surface.mesh.points {
            if !p.iter().all(|x| (1.0..=2.0).contains(x)) {
                continue;
            }
            for k in 0..3 {
                let mut top = *p;
                if p[k] == 1.0 {
                    top[k] = 1.0 - total;
                } else if p[k] == 2.0 {
                    top[k] = 2.0 + total;
                } else {
                    continue;
                }
                assert!(
                    made.points.iter().any(|q| norm(sub(*q, top)) < 1e-12),
                    "{p:?} -> {top:?}"
                );
            }
        }
        let (_, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        assert_eq!(mesh.layer_tets.len(), 24);
        assert_eq!(mesh.layer_pyramids.len(), 48);
    }

    /// The way a ridge of the inner cube of [`cube_with_fans`] goes: the
    /// axis along which its points differ.
    fn ridge_axis(case: &Case, ridge: usize) -> usize {
        let graph = case.graph();
        let points = &graph.ridges[ridge].points;
        let (a, b) = (
            case.mesh.points[points[0] as usize],
            case.mesh.points[*points.last().unwrap() as usize],
        );
        (0..3).find(|&k| a[k] != b[k]).unwrap()
    }

    fn assert_no_defects(made: &Layers) {
        assert!(
            made.defects.is_empty(),
            "{:?}",
            made.defects.describe(&made.points, &|p| p.to_string())
        );
    }

    // Layers 8.10 (required): fans of other numbers of parts meet at the
    // corners of a cube, two of each three with as many. The faces added
    // around the corners share their edges with those along the ridges.
    #[test]
    fn fans_of_other_numbers_of_parts_meet() {
        let (mut case, layers) = cube_with_fans(2);
        for ridge in 0..case.fans.len() {
            if case.fans[ridge].is_some() && ridge_axis(&case, ridge) == 2 {
                case.fans[ridge] = Some(4);
            }
        }
        let surface = case.surface();
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
        // Around each corner, two rings of four: one of quadrilaterals and
        // one of triangles.
        assert_eq!(made.pyramids.len(), 8 * 4);
        assert_eq!(made.tets.len(), 8 * 4);
        let s = layers.distances();
        for p in &made.points[surface.mesh.points.len()..] {
            let out = [0, 1, 2].map(|k| (1.0 - p[k]).max(p[k] - 2.0).max(0.0));
            let d = norm(out);
            assert!(s[1..].iter().any(|h| (d - h).abs() < 1e-12), "{p:?} {d}");
        }
        let (_, _, check) = case.fill().unwrap();
        assert_sound(&check);
    }

    // Layers 8.10 (required): fans along the four ridges around one face of
    // a cube alone. At each of its corners the two fans are between the
    // same two groups of patches, the face and the two sides that share a
    // curve there, and go on into each other.
    #[test]
    fn a_fan_goes_on_round_a_corner() {
        let (mut case, _) = cube_with_fans(3);
        let graph = case.graph();
        for ridge in 0..case.fans.len() {
            let on_top = graph.ridges[ridge]
                .points
                .iter()
                .all(|&v| case.mesh.points[v as usize][2] == 2.0);
            if !on_top {
                case.fans[ridge] = None;
            }
        }
        assert_eq!(case.fans.iter().flatten().count(), 4);
        let surface = case.surface();
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
        // No faces are added around the corners.
        assert!(made.tets.is_empty() && made.pyramids.is_empty());
        let (_, mesh, check) = case.fill().unwrap();
        assert_sound(&check);
        assert!(mesh.layer_tets.is_empty());
    }

    // Layers 8.10 (required): ridges that are set to have a fan and cannot
    // have it are told, and the rest is not filled.
    #[test]
    fn fans_that_cannot_be_made_are_defects() {
        // The ridges of a hollow fold inwards.
        let mut case = Case::new(cube(), 0.25);
        let layers = setting(0.01, 1.2, 3);
        for patch in 0..case.layers.len() {
            case.layers[patch] = Some(layers);
        }
        case.fans = vec![Some(3); case.graph().ridges.len()];
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        assert_eq!(made.defects.no_fans.len(), 12);
        assert!(made.defects.no_fans[0].why.contains("fold outwards"));
        // The layers are made as without the fans.
        assert!(made.tets.is_empty() && !made.prisms.is_empty());
        let error = case.fill().map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("cannot have its fan"), "{error}");

        // Three fans of three numbers of parts meet at every corner.
        let (mut case, _) = cube_with_fans(2);
        for ridge in 0..case.fans.len() {
            if case.fans[ridge].is_some() {
                case.fans[ridge] = Some(2 + ridge_axis(&case, ridge) as u32);
            }
        }
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        assert_eq!(made.defects.no_fans.len(), 12);
        assert!(made.defects.no_fans[0].why.contains("parts"));

        // A fan beside a patch without layers is not used, and is no
        // defect (8.5): here only the top of the cube has layers, and the
        // sides of its layers are left open on the four ridges around it,
        // which fold outwards (8.2 (b)).
        let (mut case, _) = cube_with_fans(3);
        let top = case.patch(|p| p[2] == 2.0 && p.iter().all(|x| (1.0..=2.0).contains(x)));
        for patch in 0..case.layers.len() {
            if patch as u32 != top {
                case.layers[patch] = None;
            }
        }
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
        assert!(made.tets.is_empty() && made.pyramids.is_empty());
        assert!(!made.left_open.is_empty());
        assert_sound(&case.fill().unwrap().2);
    }

    // Layers 8.10 (required): a cube with layers on all its faces but the
    // bottom, fans along the eight ridges between them and fans set along
    // the four around the bottom too. The sides of the layers on the ridges
    // around the bottom, and the ends of the fans at its corners, are left
    // open in the plane of the bottom; nothing is a defect, and the rest is
    // filled.
    #[test]
    fn a_patch_without_layers_leaves_the_sides_of_the_layers_open() {
        let (mut case, _) = cube_with_fans(2);
        let bottom = case.patch(|p| p[2] == 1.0 && p.iter().all(|x| (1.0..=2.0).contains(x)));
        case.layers[bottom as usize] = None;
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
        // The fans meet at the top corners and end at the bottom ones.
        assert!(!made.tets.is_empty());
        assert!(!made.left_open.is_empty());
        for side in &made.left_open {
            for &v in side {
                let p = made.points[v as usize];
                assert!((p[2] - 1.0).abs() < 1e-9, "{p:?}");
                assert!(
                    !(1.0..=2.0).contains(&p[0]) || !(1.0..=2.0).contains(&p[1]) || {
                        // A point of the bottom ridges themselves.
                        [p[0], p[1]].iter().any(|&x| x == 1.0 || x == 2.0)
                    }
                );
            }
        }
        // Sides of the fans at the corners too: faces of three corners.
        assert!(made.left_open.iter().any(|side| side.len() == 3));
        assert_sound(&case.fill().unwrap().2);
    }

    // Layers 8.10 (required): a cube whose bottom has other layers than its
    // other faces, with fans along all its ridges. The ridges around the
    // bottom fold outwards: the sides of the layers on both sides of them
    // are left open, the fans there are not used, those along the walls
    // end at the corners of the bottom left open, nothing is a defect, and
    // the rest is filled.
    #[test]
    fn layers_that_differ_meet_at_ridges_that_fold_outwards() {
        let (mut case, _) = cube_with_fans(2);
        let bottom = case.patch(|p| p[2] == 1.0 && p.iter().all(|x| (1.0..=2.0).contains(x)));
        case.layers[bottom as usize] = Some(setting(0.03, 1.3, 4));
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
        assert!(!made.left_open.is_empty());
        // The layers of the bottom are its own: four of them.
        let below = made
            .points
            .iter()
            .filter(|p| p[2] < 1.0 - 1e-9 && p.iter().take(2).all(|x| (1.0..=2.0).contains(x)));
        assert!(below.count() > 0);
        assert_sound(&case.fill().unwrap().2);
    }

    // Layers 8.10 (required): inside a cube, the bottom has other layers
    // than the walls. The ridges around it fold inwards, where the layers
    // would run into each other: they are defects, the layers are made all
    // the same, and the rest is not filled.
    #[test]
    fn layers_that_differ_at_ridges_that_fold_inwards_are_defects() {
        let mut case = Case::new(cube(), 0.25);
        let bottom = case.patch(|p| p[2] == 0.0);
        for patch in 0..case.layers.len() {
            case.layers[patch] = Some(setting(0.02, 1.5, 3));
        }
        case.layers[bottom as usize] = Some(setting(0.01, 1.5, 4));
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        assert_eq!(made.defects.differing.len(), 4);
        assert!(
            made.defects
                .differing
                .iter()
                .all(|meet| meet.patches.contains(&bottom))
        );
        assert!(!made.prisms.is_empty());
        let error = case.fill().map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("with other layers"), "{error}");
    }

    // Layers 8.10 (required): layers on the surface along ridges that fold
    // outwards, with the setting of the layers, are no band: the fans along
    // them are made.
    #[test]
    fn layers_on_the_surface_along_ridges_that_fold_outwards_are_no_band() {
        let (mut case, layers) = cube_with_fans(2);
        let top = case.patch(|p| p[2] == 2.0 && p.iter().all(|x| (1.0..=2.0).contains(x)));
        case.bands_around(top, layers);
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
        assert!(made.left_open.is_empty());
        assert_sound(&case.fill().unwrap().2);
    }

    // Fans are offered along the ridges that fold outwards between
    // patches with layers, with numbers of parts that fit each other and
    // the fans that are there.
    #[test]
    fn fans_are_offered_with_parts_that_fit() {
        let (mut case, _) = cube_with_fans(3);
        let all = case.fans.clone();
        // None is set: all twelve are offered. Their grid points are
        // further apart than the layers are thick, so one part is
        // enough.
        case.fans = Vec::new();
        let surface = case.surface();
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert_eq!(made.fan_candidates.len(), 12);
        for offer in &made.fan_candidates {
            assert!(all[offer.ridge].is_some());
            assert!((offer.fold_deg - 90.0).abs() < 1e-9);
            assert_eq!(offer.parts, 1);
        }
        // Set as they are offered, they are made, and none is left to
        // offer.
        case.fans = vec![None; all.len()];
        for offer in &made.fan_candidates {
            case.fans[offer.ridge] = Some(offer.parts);
        }
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
        assert!(made.fan_candidates.is_empty());
        // With fans of two and of four parts there, the others are
        // offered one of these numbers at every corner, and can be made.
        case.fans = vec![None; all.len()];
        for ridge in 0..all.len() {
            if all[ridge].is_some() {
                case.fans[ridge] = match ridge_axis(&case, ridge) {
                    0 => Some(2),
                    2 => Some(4),
                    _ => None,
                };
            }
        }
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert_eq!(made.fan_candidates.len(), 4);
        for offer in &made.fan_candidates {
            assert!(offer.parts == 2 || offer.parts == 4);
            case.fans[offer.ridge] = Some(offer.parts);
        }
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
    }

    // Of the offered fans, those that the fans that are set need to end
    // are told apart: here those of the cube with the one fan, and none
    // of the other cube.
    #[test]
    fn the_fans_that_set_fans_need_are_told_apart() {
        let cube_at = |x: f64| moved(block([1.0, 1.0, 1.0]), [x, 1.0, 1.0]);
        let inner = both(cube_at(1.0), cube_at(4.0));
        let mut case = Case::new(both(block([6.0, 3.0, 3.0]), inner), 0.5);
        let graph = case.graph();
        let inside = |v: u32| {
            let p = case.mesh.points[v as usize];
            (1.0..=2.0).contains(&p[1]) && (1.0..=2.0).contains(&p[2])
        };
        let first = |v: u32| inside(v) && case.mesh.points[v as usize][0] <= 2.0;
        let layers = setting(0.05, 1.2, 3);
        for (patch, entry) in graph.patches.iter().enumerate() {
            if inside(case.mesh.triangles[entry.triangles[0] as usize][0]) {
                case.layers[patch] = Some(layers);
            }
        }
        let surface = case.surface();
        // No fan is set: 24 are offered, and none is needed.
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert_eq!(made.fan_candidates.len(), 24);
        assert!(made.fan_candidates.iter().all(|offer| !offer.needed));
        // One fan along a ridge of the first cube cannot end. It can go
        // on into one fan at each end, and those into one more: three
        // ridges of that cube are needed, which make a ring with it.
        let one = graph
            .ridges
            .iter()
            .position(|ridge| ridge.points.iter().all(|&v| first(v)))
            .unwrap();
        case.fans = vec![None; graph.ridges.len()];
        case.fans[one] = Some(1);
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert_eq!(made.defects.no_fans.len(), 1);
        assert_eq!(made.fan_candidates.len(), 23);
        let needed: Vec<&FanCandidate> = made
            .fan_candidates
            .iter()
            .filter(|offer| offer.needed)
            .collect();
        assert_eq!(needed.len(), 3);
        for offer in &needed {
            assert!(graph.ridges[offer.ridge].points.iter().all(|&v| first(v)));
            case.fans[offer.ridge] = Some(offer.parts);
        }
        // With them it is made, and nothing more is needed.
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
        assert_eq!(made.fan_candidates.len(), 20);
        assert!(made.fan_candidates.iter().all(|offer| !offer.needed));
    }

    // Fans of many parts on thin layers have outer faces much narrower
    // than they are long. The rest is filled from them all the same.
    #[test]
    fn the_rest_is_filled_beside_fans_with_narrow_outer_faces() {
        let (mut case, _) = cube_with_fans(3);
        let thin = setting(0.01, 1.2, 3);
        for layers in case.layers.iter_mut().flatten() {
            *layers = thin;
        }
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        assert_no_defects(&made);
        let (_, _, check) = case.fill().unwrap();
        assert_sound(&check);
    }

    // Layers 8.9 (required): layers thicker than a hollow is wide have
    // cells turned inside out, which are told, and the rest is not filled.
    #[test]
    fn layers_too_thick_for_a_hollow_are_defects() {
        use crate::primitive::sphere_surface;
        let mut case = Case::new(sphere_surface([0.0; 3], 0.5, 3).unwrap(), 0.2);
        case.layers[0] = Some(setting(0.2, 1.0, 3));
        let made = make_layers(&case.surface(), &case.layers, &case.fans).unwrap();
        // Every cell is made, and those turned inside out are told.
        assert!(!made.defects.turned.is_empty());
        assert!(
            made.defects
                .turned
                .iter()
                .all(|&cell| (cell as usize) < made.prisms.len())
        );
        // Where the first of them is, is told: it is the middle of that
        // cell, and the report gives it first among the places.
        let first = made.prisms[made.defects.turned[0] as usize];
        let mut middle = [0.0; 3];
        for v in first {
            for (sum, x) in middle.iter_mut().zip(made.points[v as usize]) {
                *sum += x / 6.0;
            }
        }
        let told = made.defects.first_turned.unwrap();
        assert!(norm(sub(told, middle)) < 1e-12, "{told:?} {middle:?}");
        let report = made.report(&|patch| format!("patch {patch}"));
        let places = report["defects"]["places"]["turned"].as_array().unwrap();
        assert_eq!(places.len(), made.defects.turned.len().min(MOST_PLACES));
        assert_eq!(places[0], serde_json::json!(told));
        let error = case.fill().map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("turned inside out"), "{error}");
        assert!(error.contains("(first: at "), "{error}");
    }

    // Layers 8.1: layers without defects are filled in two steps as in
    // one.
    #[test]
    fn the_two_steps_make_what_one_makes() {
        let mut case = Case::new(cube(), 0.25);
        let bottom = case.patch(|p| p[2] == 0.0);
        let layers = setting(0.02, 1.5, 3);
        case.layers[bottom as usize] = Some(layers);
        case.bands_around(bottom, layers);
        let surface = case.surface();
        let options = VolumeOptions::default();
        let made = make_layers(&surface, &case.layers, &case.fans).unwrap();
        assert!(made.defects.is_empty());
        assert!(made.min_scaled_jacobian().unwrap() > 0.5);
        // The outer faces are as many as the faces the layers stand on.
        let below = surface
            .faces()
            .iter()
            .filter(|face| {
                let t = match face {
                    Face::Triangle(t) => *t,
                    Face::Quad(q) => surface.quads.triangles[*q as usize][0],
                };
                surface.triangle_patch[t as usize] == bottom
            })
            .count();
        assert_eq!(made.tops.len(), below);
        let filled = fill_layers(&made, &options).unwrap();
        let at_once = fill_with_layers(&surface, &case.layers, &case.fans, &options).unwrap();
        assert_eq!(filled.points, at_once.points);
        assert_eq!(filled.tets, at_once.tets);
        assert_eq!(filled.prisms, at_once.prisms);
    }

    // Layers 8.9 (required): the same twice.
    #[test]
    fn layers_are_the_same_every_time() {
        let mut case = Case::new(cube(), 0.25);
        let layers = setting(0.02, 1.5, 2);
        for patch in 0..case.layers.len() as u32 {
            case.layers[patch as usize] = Some(layers);
            case.bands_around(patch, layers);
        }
        assert_eq!(case.fill().unwrap().1, case.fill().unwrap().1);
    }

    // A prism and a hexahedron that stand straight are positive, and
    // with their upper face turned halfway around they are not, though they
    // are positive at every corner.
    #[test]
    fn a_cell_turned_round_is_not_positive() {
        let points = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [0.0, 1.0, -1.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, -1.0],
        ];
        assert!(prism_positive(&points, &[0, 1, 2, 3, 4, 5]));
        assert!(hexahedron_positive(&points, &[0, 1, 6, 2, 3, 4, 7, 5]));
        // The sine of the least angle of the triangle, over that of a
        // regular one.
        let least = 0.5f64.sqrt() * 2.0 / 3f64.sqrt();
        assert!((prism_scaled_jacobian(&points, &[0, 1, 2, 3, 4, 5]) - least).abs() < 1e-15);
        assert_eq!(
            hexahedron_scaled_jacobian(&points, &[0, 1, 6, 2, 3, 4, 7, 5]),
            1.0
        );
        // The values are those of Verdict: what the Mesh Quality filter of
        // ParaView (VTK 9.4.2) gives for these cells. For the prism it
        // gives the value with the two triangles going around the other
        // way: it counts a prism positive that VTK describes as turned.
        let prism = [
            [0.0; 3],
            [0.4, 0.9, 0.0],
            [1.0, 0.0, 0.0],
            [0.1, 0.0, 1.0],
            [0.4, 0.9, 0.8],
            [1.0, 0.2, 1.1],
        ];
        let value = prism_scaled_jacobian(&prism, &[0, 1, 2, 3, 4, 5]);
        assert!((value - 0.9213036210472753).abs() < 1e-12, "{value}");
        let hexahedron = [
            [0.0; 3],
            [0.0, 1.0, 0.1],
            [1.0, 1.2, 0.0],
            [1.1, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.1, 1.0, 1.0],
            [1.0, 1.0, 1.3],
            [1.2, 0.1, 1.0],
        ];
        let value = hexahedron_scaled_jacobian(&hexahedron, &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert!((value - 0.9034533547781205).abs() < 1e-12, "{value}");
        // The upper face through the axis of the lower one.
        let turned: Vec<Vec3> = points
            .iter()
            .map(|p| {
                if p[2] < 0.0 {
                    [0.6 - p[0], 0.6 - p[1], p[2]]
                } else {
                    *p
                }
            })
            .collect();
        assert!(scaled_jacobian(&turned, &[0, 1, 2, 3, 4, 5], &PRISM_CORNERS) > 0.0);
        assert!(!prism_positive(&turned, &[0, 1, 2, 3, 4, 5]));
    }

    // The direction at the least largest angle from two and from three
    // normals (layers 8.3).
    #[test]
    fn the_most_normal_direction() {
        let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        let (d, mu) = most_normal(&[x, y]);
        assert!(norm(sub(d, scale([1.0, 1.0, 0.0], 0.5f64.sqrt()))) < 1e-15);
        assert!((mu - 0.5f64.sqrt()).abs() < 1e-15);
        let (d, mu) = most_normal(&[x, y, z, x]);
        assert!(norm(sub(d, scale([1.0, 1.0, 1.0], (1.0f64 / 3.0).sqrt()))) < 1e-15);
        assert!((mu - (1.0f64 / 3.0).sqrt()).abs() < 1e-15);
        // A normal between two others does not move it.
        let between = scale([1.0, 1.0, 0.0], 0.5f64.sqrt());
        assert_eq!(most_normal(&[x, between, y]), most_normal(&[x, y]));
        assert_eq!(most_normal(&[z]), (z, 1.0));
    }
}
