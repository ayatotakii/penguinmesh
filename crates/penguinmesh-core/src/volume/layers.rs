//! Layers of prisms and hexahedra on the faces of a surface mesh (theory:
//! layers 7 and 8). The layers are made first; the rest of the region,
//! which their outer faces bound, is filled as volume meshing 6 and 7 say.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use super::fill::{
    LayerCheck, VolumeCheck, VolumeMesh, VolumeOptions, VolumeProgress, check_input, check_options,
    check_volume_with_quads,
};
use super::predicates::orient;
use super::pyramids::{fill_with_quads_watched, triangle_sides};
use super::quality::tet_volume;
use crate::math::{Vec3, cross, dot, norm, sub};
use crate::surface::{Face, LayerSetting, Quads, SurfaceMesh, intersecting_triangles};
use crate::{Error, TriMesh};

/// `ε_t` (layers 8.8): the tilts are found when no residual of their
/// equations, divided by its diagonal term, is larger than this. A tilt is
/// a length as a share of the base direction, which is 1 long.
const TILT_RESIDUAL: f64 = 1e-10;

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
    /// Three or four corners, going round as the surface has them.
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

/// The faces of a prism and of a hexahedron, by the places of their
/// corners, each going round so that it faces out of a positive cell. The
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

/// The scaled Jacobian of a prism, 1 for one with regular triangles and
/// sides square to them.
pub fn prism_scaled_jacobian(points: &[Vec3], prism: &[u32; 6]) -> f64 {
    scaled_jacobian(points, prism, &PRISM_CORNERS) * 2.0 / 3f64.sqrt()
}

/// The scaled Jacobian of a hexahedron at its corners.
pub fn hexahedron_scaled_jacobian(points: &[Vec3], hexahedron: &[u32; 8]) -> f64 {
    scaled_jacobian(points, hexahedron, &HEXAHEDRON_CORNERS)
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
pub struct Layers {
    /// The points of the surface, then those of the layers.
    pub points: Vec<Vec3>,
    pub prisms: Vec<[u32; 6]>,
    pub hexahedra: Vec<[u32; 8]>,
    /// The outer faces of the layers: the upper faces of their cells that
    /// no other cell shares, by their corners.
    pub tops: Vec<Vec<u32>>,
    pub defects: LayerDefects,
    /// What bounds the rest of the region.
    outer: Outer,
}

/// A ridge and a patch beside it that must have a band from the ridge
/// (layers 8.2) and has none.
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LayerDefects {
    pub missing_bands: Vec<MissingBand>,
    /// Points of the surface without a growth curve; the faces around
    /// them have no cells.
    pub no_curve: Vec<u32>,
    /// Cells turned inside out: prisms by their place, hexahedra by
    /// theirs after the number of prisms.
    pub turned: Vec<u32>,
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
    pub fn is_empty(&self) -> bool {
        self.missing_bands.is_empty()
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
        for band in &self.missing_bands {
            lines.push(format!(
                "{} must have layers on the surface along {} (first height {}, growth {}, \
                 {} layers or more) for the layers of {}: {}",
                patch(band.patch),
                band.ridge_name(),
                band.setting.first_height,
                band.setting.growth,
                band.setting.layers,
                patch(band.for_patch),
                band.why
            ));
        }
        let at = |v: u32| points[v as usize];
        if let Some(&v) = self.no_curve.first() {
            lines.push(format!(
                "{} points have no growth curve: no direction is seen from all the faces \
                 around them, or the patches around them decide theirs differently (first: \
                 at {:?})",
                self.no_curve.len(),
                at(v)
            ));
        }
        if !self.turned.is_empty() {
            lines.push(format!(
                "{} elements are turned inside out: the layers are too thick for the shape \
                 there, or for the edges of the surface",
                self.turned.len()
            ));
        }
        if let Some(side) = self.open_sides.first() {
            lines.push(format!(
                "{} sides of the layers are open: neither shared nor on the surface (first: \
                 at {:?})",
                self.open_sides.len(),
                at(side[0])
            ));
        }
        if let Some(pair) = self.cuts.first() {
            lines.push(format!(
                "the layers cut each other or the surface: {} pairs of faces pass through \
                 each other (first: at {:?}); there is no room for layers this thick there",
                self.cuts.len(),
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

/// What [`build`] makes: the cells before their outer faces are found.
struct Built {
    points: Vec<Vec3>,
    prisms: Vec<[u32; 6]>,
    hexahedra: Vec<[u32; 8]>,
    /// For every prism and then every hexahedron, whether the region
    /// that is filled lies in front of the face of the surface it stands
    /// over.
    front: Vec<bool>,
    missing_bands: Vec<MissingBand>,
    no_curve: Vec<u32>,
    turned: Vec<u32>,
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
}

impl<'a> Builder<'a> {
    fn setting(&self, patch: u32) -> Option<LayerSetting> {
        self.settings.get(patch as usize).copied().flatten()
    }

    fn at(&self, v: u32) -> Vec3 {
        self.points[v as usize]
    }

    fn refuse(patch: u32, why: String) -> Error {
        Error::Patches(vec![(
            patch,
            format!("cannot have its layers in the volume mesh: {why}"),
        )])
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
}

/// Make the layers on the patches of `surface` that have a setting in
/// `settings` (layers 8.1, steps 1 to 4). `sides` tells, for every triangle
/// of the surface, whether the region in front of it and the one behind it
/// are filled.
fn build(
    surface: &SurfaceMesh,
    settings: &[Option<LayerSetting>],
    sides: &[[bool; 2]],
) -> Result<Built, Error> {
    let mesh = &surface.mesh;
    let faces = surface_faces(surface);
    let mut b = Builder {
        surface,
        settings,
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
    };
    // Step 1: the side of every face with layers that is filled.
    for f in 0..b.faces.len() {
        let face = &b.faces[f];
        if b.setting(face.patch).is_none() {
            continue;
        }
        let front = match sides[face.triangle as usize] {
            [true, false] => true,
            [false, true] => false,
            [true, true] => {
                return Err(Builder::refuse(
                    face.patch,
                    "the regions on both sides of it are filled".into(),
                ));
            }
            [false, false] => {
                return Err(Builder::refuse(
                    face.patch,
                    "no region beside it is filled".into(),
                ));
            }
        };
        let c: Vec<Vec3> = face.corners.iter().map(|&v| b.at(v)).collect();
        let normal = if c.len() == 3 {
            cross(sub(c[1], c[0]), sub(c[2], c[0]))
        } else {
            cross(sub(c[2], c[0]), sub(c[3], c[1]))
        };
        let Some(normal) = unit(normal) else {
            return Err(Builder::refuse(
                face.patch,
                format!("a face of it at {:?} has no area", c[0]),
            ));
        };
        let normal = if front { normal } else { scale(normal, -1.0) };
        for &v in &b.faces[f].corners {
            b.point_faces[v as usize].push(f as u32);
        }
        b.normals[f] = Some((normal, front));
    }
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
    for ridge in 0..surface.ridge_points.len() {
        let Some([p, q]) = b.ridge_patches[ridge] else {
            continue;
        };
        if p == q {
            continue;
        }
        if let (Some(mine), Some(theirs)) = (b.setting(p), b.setting(q))
            && mine != theirs
        {
            return Err(Builder::refuse(
                p.min(q),
                format!(
                    "patch {} beside it at {} has other layers; layers that meet must be the same",
                    p.max(q),
                    b.ridge_name(ridge)
                ),
            ));
        }
        for (on, wanted) in [(p, b.setting(q)), (q, b.setting(p))] {
            let Some(wanted) = wanted else {
                continue;
            };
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
    let mut shared: Vec<usize> = Vec::new();
    for ridge in 0..surface.ridge_points.len() {
        let Some([p, q]) = b.ridge_patches[ridge] else {
            continue;
        };
        if p == q {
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
                    missing_bands.push(missing(
                        &b,
                        ridge,
                        across,
                        patch,
                        no_band.get(&(ridge, across)),
                    ));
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
                // The other way round of the case above; it is told there.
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
    let setting_at = |b: &Builder, v: u32| {
        let patch = b.faces[b.point_faces[v as usize][0] as usize].patch;
        b.setting(patch).expect("a patch with layers")
    };
    for &v in &with_layers {
        let first = setting_at(&b, v);
        for &f in &b.point_faces[v as usize] {
            let patch = b.faces[f as usize].patch;
            if b.setting(patch) != Some(first) {
                return Err(Builder::refuse(
                    patch,
                    format!(
                        "at {:?} it meets a patch with other layers; layers that meet must \
                         be the same",
                        b.at(v)
                    ),
                ));
            }
        }
    }
    // The base directions, and the tilts (8.3).
    let mut bases: Vec<Option<(Vec3, f64)>> = vec![None; mesh.points.len()];
    for &v in &with_layers {
        bases[v as usize] = Some(b.base(v));
    }
    let is_fixed = |b: &Builder, v: u32| {
        b.point_faces[v as usize]
            .iter()
            .any(|&f| matches!(b.fixed.get(&(b.faces[f as usize].patch, v)), Some(Some(_))))
    };
    let fixed_tilt = |b: &Builder, patch: u32, v: u32| -> Vec3 {
        let Some(Some(curve)) = b.fixed.get(&(patch, v)) else {
            return [0.0; 3];
        };
        let (d0, _) = bases[v as usize].expect("a point with layers");
        let chord = sub(b.at(*curve.last().expect("a curve")), b.at(v));
        let along = dot(chord, d0);
        if along > 0.0 {
            sub(scale(chord, 1.0 / along), d0)
        } else {
            [0.0; 3]
        }
    };
    let free: Vec<u32> = with_layers
        .iter()
        .copied()
        .filter(|&v| !is_fixed(&b, v))
        .collect();
    let tilts = tilts(&b, &free, &fixed_tilt);
    // The curves of the other points, straight (8.3).
    let mut own: HashMap<u32, Curve> = HashMap::new();
    for (&v, &tilt) in free.iter().zip(&tilts) {
        let (d0, mu) = bases[v as usize].expect("a point with layers");
        if mu.partial_cmp(&0.0) != Some(Ordering::Greater) {
            // No direction is seen from all the faces around the point.
            no_curve.insert(v);
            continue;
        }
        let tilt = sub(tilt, scale(d0, dot(tilt, d0)));
        let step = scale(add(d0, tilt), 1.0 / mu);
        let from = b.at(v);
        let mut curve = vec![v];
        for s in &setting_at(&b, v).distances()[1..] {
            curve.push(b.points.len() as u32);
            b.points.push(add(from, scale(step, *s)));
        }
        own.insert(v, Rc::new(curve));
    }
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
    let mut prisms: Vec<[u32; 6]> = Vec::new();
    let mut hexahedra: Vec<[u32; 8]> = Vec::new();
    let mut prism_front = Vec::new();
    let mut hexahedron_front = Vec::new();
    // The cells turned inside out: whether a hexahedron, and its place.
    let mut turned: Vec<(bool, u32)> = Vec::new();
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
                    _ => own.get(&v).cloned(),
                }
            };
            let curves: Vec<Option<Curve>> = corners.iter().map(|&v| curve_at(v)).collect();
            // A face with a corner that has no curve gets no cells (8.5).
            if curves.iter().any(Option::is_none) {
                for (&v, curve) in corners.iter().zip(&curves) {
                    if curve.is_none() {
                        no_curve.insert(v);
                    }
                }
                continue;
            }
            let curves: Vec<Curve> = curves.into_iter().flatten().collect();
            let n = b.setting(patch).expect("a patch with layers").layers as usize;
            for k in 1..=n {
                let cell: Vec<u32> = curves
                    .iter()
                    .map(|c| c[k - 1])
                    .chain(curves.iter().map(|c| c[k]))
                    .collect();
                if let Ok(prism) = <[u32; 6]>::try_from(&cell[..]) {
                    if !prism_positive(&b.points, &prism) {
                        turned.push((false, prisms.len() as u32));
                    }
                    prisms.push(prism);
                    prism_front.push(front);
                } else {
                    let hexahedron = <[u32; 8]>::try_from(&cell[..]).expect("eight corners");
                    if !hexahedron_positive(&b.points, &hexahedron) {
                        turned.push((true, hexahedra.len() as u32));
                    }
                    hexahedra.push(hexahedron);
                    hexahedron_front.push(front);
                }
            }
        }
    }
    let mut turned: Vec<u32> = turned
        .into_iter()
        .map(|(hexahedron, k)| {
            if hexahedron {
                prisms.len() as u32 + k
            } else {
                k
            }
        })
        .collect();
    turned.sort_unstable();
    prism_front.extend(hexahedron_front);
    Ok(Built {
        points: b.points,
        prisms,
        hexahedra,
        front: prism_front,
        missing_bands,
        no_curve: no_curve.into_iter().collect(),
        turned,
    })
}

/// The tilts of the points `free`, in their order (layers 8.3): harmonic
/// between the tilts of the points whose curves are decided, which
/// `fixed_tilt` gives by patch and point. The equations are those of
/// linear finite elements on the triangles of the patches with layers,
/// solved by conjugate gradients.
fn tilts(b: &Builder, free: &[u32], fixed_tilt: &dyn Fn(&Builder, u32, u32) -> Vec3) -> Vec<Vec3> {
    let mesh = &b.surface.mesh;
    let mut unknown = vec![usize::MAX; mesh.points.len()];
    for (k, &v) in free.iter().enumerate() {
        unknown[v as usize] = k;
    }
    let n = free.len();
    let mut diagonal = vec![0.0; n];
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut right = vec![[0.0; 3]; n];
    // Which unknowns are joined, through triangles, to a point with a
    // decided curve: the others have nothing to follow and stay upright.
    let mut joined = vec![false; n];
    let mut links: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let patch = b.surface.triangle_patch[t];
        if b.setting(patch).is_none() {
            continue;
        }
        let p = tri.map(|v| mesh.points[v as usize]);
        for k in 0..3 {
            let (i, j, o) = (tri[k], tri[(k + 1) % 3], (k + 2) % 3);
            // Half the cotangent of the angle across the edge.
            let (u, v) = (sub(p[k], p[o]), sub(p[(k + 1) % 3], p[o]));
            let area = norm(cross(u, v));
            if area.partial_cmp(&0.0) != Some(Ordering::Greater) {
                continue;
            }
            let weight = 0.5 * dot(u, v) / area;
            for (x, y) in [(i, j), (j, i)] {
                let row = unknown[x as usize];
                if row == usize::MAX {
                    continue;
                }
                diagonal[row] += weight;
                match unknown[y as usize] {
                    usize::MAX => {
                        let value = fixed_tilt(b, patch, y);
                        for c in 0..3 {
                            right[row][c] += weight * value[c];
                        }
                        joined[row] = true;
                    }
                    column => {
                        rows[row].push((column, -weight));
                        links[row].push(column);
                    }
                }
            }
        }
    }
    let mut reached: Vec<usize> = (0..n).filter(|&k| joined[k]).collect();
    while let Some(k) = reached.pop() {
        for &other in &links[k] {
            if !joined[other] {
                joined[other] = true;
                reached.push(other);
            }
        }
    }
    let apply = |x: &[f64], out: &mut [f64]| {
        for k in 0..n {
            out[k] = if joined[k] {
                diagonal[k] * x[k] + rows[k].iter().map(|&(c, w)| w * x[c]).sum::<f64>()
            } else {
                x[k]
            };
        }
    };
    let scale_of = |k: usize| {
        if joined[k] && diagonal[k] > 0.0 {
            1.0 / diagonal[k]
        } else {
            1.0
        }
    };
    let mut result = vec![[0.0; 3]; n];
    for c in 0..3 {
        let rhs: Vec<f64> = (0..n)
            .map(|k| if joined[k] { right[k][c] } else { 0.0 })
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

/// What bounds the rest of the region once the layers are made (layers
/// 8.6): the faces of the surface that are no face of a cell of the
/// layers, and the faces of those cells that are neither shared by two of
/// them nor faces of the surface.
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
}

fn outer_surface(
    surface: &SurfaceMesh,
    points: &[Vec3],
    prisms: &[[u32; 6]],
    hexahedra: &[[u32; 8]],
    front: &[bool],
) -> Outer {
    // Every face of every cell: its key, the cell, which face of it, and
    // its corners going round so that it faces out of the cell.
    let mut cell_faces: Vec<([u32; 4], usize, usize, Vec<u32>)> = Vec::new();
    for (cell, prism) in prisms.iter().enumerate() {
        for (slot, face) in PRISM_FACES.iter().enumerate() {
            let corners: Vec<u32> = face.iter().map(|&k| prism[k]).collect();
            cell_faces.push((face_key(&corners), cell, slot, corners));
        }
    }
    for (h, hexahedron) in hexahedra.iter().enumerate() {
        for (slot, face) in HEXAHEDRON_FACES.iter().enumerate() {
            let corners: Vec<u32> = face.iter().map(|&k| hexahedron[k]).collect();
            cell_faces.push((face_key(&corners), prisms.len() + h, slot, corners));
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
    for run in cell_faces.chunk_by(|a, b| a.0 == b.0) {
        match (of_surface.get(&run[0].0), run.len()) {
            (Some(&f), 1) => covered[f] = true,
            (Some(_), _) => wrong += 1,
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
    let mut tops = Vec::new();
    for (cell, slot, mut corners) in open {
        if slot != 1 {
            sides.push(corners.clone());
        } else {
            tops.push(corners.clone());
        }
        // As the faces of the surface go round: with the filled region in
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
        let at = |v: u32| points[v as usize];
        let first = triangles.len() as u32;
        // Along the shorter diagonal, as the quadrilaterals of a surface
        // are split.
        if norm(sub(at(a), at(c))) <= norm(sub(at(b), at(d))) {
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
    }
}

/// As [`make_layers_watched`], without anyone watching.
pub fn make_layers(
    surface: &SurfaceMesh,
    patch_layers: &[Option<LayerSetting>],
) -> Result<Layers, Error> {
    make_layers_watched(surface, patch_layers, &mut |_| true)
}

/// Make the layers of prisms and hexahedra on the patches of `surface`
/// that have a setting in `patch_layers`, one entry for every patch
/// (theory: layers 8.1, the step that makes the layers).
///
/// Where the layers cannot be made as they are set, the cells that can be
/// made are made all the same, and [`Layers::defects`] tells where: the
/// rest is filled only when there are none ([`fill_layers_watched`]). A
/// patch that cannot have layers at all, or whose layers differ from
/// those of a patch beside it, is refused with [`Error::Patches`].
pub fn make_layers_watched(
    surface: &SurfaceMesh,
    patch_layers: &[Option<LayerSetting>],
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<Layers, Error> {
    for setting in patch_layers.iter().flatten() {
        setting.check()?;
    }
    check_input(&surface.mesh)?;
    // Step 1: the side of every face that is filled.
    let sides = if patch_layers.iter().all(Option::is_none) {
        Vec::new()
    } else {
        triangle_sides(&surface.mesh, watch)?
    };
    let built = build(surface, patch_layers, &sides)?;
    // Step 5: what bounds the rest.
    let outer = outer_surface(
        surface,
        &built.points,
        &built.prisms,
        &built.hexahedra,
        &built.front,
    );
    let not_closed = if outer.wrong > 0 {
        Some(format!(
            "{} faces belong to more elements than they can",
            outer.wrong
        ))
    } else {
        check_input(&outer.mesh).err().map(|e| e.to_string())
    };
    let cuts = intersecting_triangles(&outer.mesh)
        .into_iter()
        .map(|pair| {
            pair.map(|t| outer.mesh.triangles[t as usize].map(|v| outer.number[v as usize]))
        })
        .collect();
    Ok(Layers {
        points: built.points,
        prisms: built.prisms,
        hexahedra: built.hexahedra,
        tops: outer.tops.clone(),
        defects: LayerDefects {
            missing_bands: built.missing_bands,
            no_curve: built.no_curve,
            turned: built.turned,
            open_sides: outer.sides.clone(),
            cuts,
            not_closed,
        },
        outer,
    })
}

impl Layers {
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
    let inner = fill_with_quads_watched(&outer.mesh, &outer.quads, options, watch)?;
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
        prisms: layers.prisms.clone(),
        hexahedra: layers.hexahedra.clone(),
    })
}

/// As [`fill_with_layers_watched`], without anyone watching.
pub fn fill_with_layers(
    surface: &SurfaceMesh,
    patch_layers: &[Option<LayerSetting>],
    options: &VolumeOptions,
) -> Result<VolumeMesh, Error> {
    fill_with_layers_watched(surface, patch_layers, options, &mut |_| true)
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
    options: &VolumeOptions,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    if patch_layers.iter().all(Option::is_none) {
        return fill_with_quads_watched(&surface.mesh, &surface.quads, options, watch);
    }
    check_options(options)?;
    let layers = make_layers_watched(surface, patch_layers, watch)?;
    fill_layers_watched(&layers, options, watch)
}

/// Measure a volume mesh with layers against the surface and the options
/// it was made from (theory: layers 7.2). Without layers this is
/// [`check_volume_with_quads`].
pub fn check_volume_with_layers(
    surface: &SurfaceMesh,
    mesh: &VolumeMesh,
    options: &VolumeOptions,
) -> VolumeCheck {
    if mesh.prisms.is_empty() && mesh.hexahedra.is_empty() {
        return check_volume_with_quads(&surface.mesh, &surface.quads, mesh, options);
    }
    // The rest of the region is measured as a mesh of its own, bounded by
    // the outer faces of the layers.
    let outer = outer_surface(surface, &mesh.points, &mesh.prisms, &mesh.hexahedra, &[]);
    let mut of_layers = vec![false; mesh.points.len()];
    for &v in mesh
        .prisms
        .iter()
        .flatten()
        .chain(mesh.hexahedra.iter().flatten())
    {
        of_layers[v as usize] = true;
    }
    let mut local = vec![u32::MAX; mesh.points.len()];
    let mut points = outer.mesh.points.clone();
    for (k, &v) in outer.number.iter().enumerate() {
        local[v as usize] = k as u32;
    }
    for v in surface.mesh.points.len()..mesh.points.len() {
        if !of_layers[v] {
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
    };
    let mut check = check_volume_with_quads(&outer.mesh, &outer.quads, &rest, options);
    // The cells of the layers.
    let inverted = mesh
        .prisms
        .iter()
        .filter(|p| !prism_positive(&mesh.points, p))
        .count()
        + mesh
            .hexahedra
            .iter()
            .filter(|h| !hexahedron_positive(&mesh.points, h))
            .count();
    let min_scaled_jacobian = mesh
        .prisms
        .iter()
        .map(|p| prism_scaled_jacobian(&mesh.points, p))
        .chain(
            mesh.hexahedra
                .iter()
                .map(|h| hexahedron_scaled_jacobian(&mesh.points, h)),
        )
        .fold(f64::INFINITY, f64::min);
    // The volume of the layers, each cell as tetrahedra.
    let at = |v: u32| mesh.points[v as usize];
    let tet = |a: u32, b: u32, c: u32, d: u32| tet_volume(&[at(a), at(b), at(c), at(d)]);
    let layer_volume: f64 = mesh
        .prisms
        .iter()
        .map(|&[a, b, c, d, e, f]| tet(a, b, c, d) + tet(b, c, d, e) + tet(c, d, e, f))
        .chain(mesh.hexahedra.iter().map(|&[a, b, c, d, e, f, g, h]| {
            tet(a, b, d, e) + tet(b, c, d, g) + tet(b, d, e, g) + tet(e, g, f, b) + tet(e, h, g, d)
        }))
        .map(f64::abs)
        .sum();
    check.points = mesh.points.len();
    check.volume += layer_volume;
    check.boundary_volume += layer_volume;
    check.layers = Some(LayerCheck {
        prisms: mesh.prisms.len(),
        hexahedra: mesh.hexahedra.len(),
        inverted,
        faces_wrong: outer.wrong + outer.sides.len() + stray,
        min_scaled_jacobian,
    });
    check
}

#[cfg(test)]
mod tests {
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
            let mesh = fill_with_layers(&surface, &self.layers, &options)?;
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
            fill_with_layers(&surface, &case.layers, &options).unwrap(),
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
            assert!(has_point(&mesh, top), "{p:?} -> {top:?}");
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
        let made = make_layers(&surface, &case.layers).unwrap();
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
        let made = make_layers(&case.surface(), &case.layers).unwrap();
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
        // every curve leans by half its height, as the faces do.
        let s = layers.distances();
        for p in &surface.mesh.points {
            let inside = p[2] == 0.0 && (0..2).all(|k| p[k] > 1e-9 && p[k] < 1.0 - 1e-9);
            if inside {
                for &h in &s[1..] {
                    assert!(has_point(&mesh, [p[0] + 0.5 * h, p[1], h]), "{p:?} {h}");
                }
            }
        }
    }

    // Layers 8.9 (required): layers thicker than a hollow is wide have
    // cells turned inside out, which are told, and the rest is not filled.
    #[test]
    fn layers_too_thick_for_a_hollow_are_defects() {
        use crate::primitive::sphere_surface;
        let mut case = Case::new(sphere_surface([0.0; 3], 0.5, 3).unwrap(), 0.2);
        case.layers[0] = Some(setting(0.2, 1.0, 3));
        let made = make_layers(&case.surface(), &case.layers).unwrap();
        // Every cell is made, and those turned inside out are told.
        assert!(!made.defects.turned.is_empty());
        assert!(
            made.defects
                .turned
                .iter()
                .all(|&cell| (cell as usize) < made.prisms.len())
        );
        let error = case.fill().map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("turned inside out"), "{error}");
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
        let made = make_layers(&surface, &case.layers).unwrap();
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
        let at_once = fill_with_layers(&surface, &case.layers, &options).unwrap();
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
    // with their upper face turned half round they are not, though they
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
