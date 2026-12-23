//! Filling the region enclosed by a surface mesh with tetrahedra (theory
//! guide, volume meshing 6).
//!
//! Done so far: steps 1 to 5 and 7 of section 6.1, with the first stage of
//! boundary recovery only.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use super::delaunay::{NONE, delaunay_watched};
use super::predicates::orient;
use super::quality::{pyramid_angles_deg, tet_dihedral_angles_deg, tet_mean_ratio, tet_volume};
use super::recover::{Surface, recover};
use super::refine::Refiner;
use super::work::{WorkMesh, face_key};
use crate::math::{Vec3, norm, sub};
use crate::region::SizeRegion;
use crate::surface::size_field::SizeField;
use crate::surface::{MOST_PLACES, Quads};
use crate::{Error, TriMesh};

/// Tetrahedra that fill a region. Every tetrahedron is positive (see
/// [`orient`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VolumeMesh {
    /// The points of the surface, in their order, followed by any added.
    pub points: Vec<Vec3>,
    pub tets: Vec<[u32; 4]>,
    /// How many surfaces lie between each tetrahedron and the outside
    /// (section 6.2 step 4).
    pub depth: Vec<u32>,
    /// The pyramids on the quadrilaterals of the surface (chapter 7): the
    /// four corners of the base, going around, and the apex. A pyramid is
    /// positive when each three corners in a row and the apex are a
    /// positive tetrahedron (see [`orient`]). Empty when the surface has
    /// no quadrilaterals.
    pub pyramids: Vec<[u32; 5]>,
    /// The prisms of the layers on the triangles of the surface (theory:
    /// layers 8.6): the three corners of the lower face, going around, and
    /// the corners of the upper face above them. A prism is positive when
    /// each corner and the three it shares an edge with are a positive
    /// tetrahedron, as the first is with `[a, b, c, d]` of `[a, b, c, d,
    /// e, f]`. Empty without layers.
    pub prisms: Vec<[u32; 6]>,
    /// The hexahedra of the layers on the quadrilaterals of the surface:
    /// the four corners of the lower face, going around, and the corners of
    /// the upper face above them; positive as a prism is.
    pub hexahedra: Vec<[u32; 8]>,
    /// The tetrahedra of the layers (theory: layers 8.6): the first cells
    /// on the triangles added at points where fans meet. They are not
    /// among `tets`, and positive as those are.
    pub layer_tets: Vec<[u32; 4]>,
    /// The pyramids of the layers: the first cells on the quadrilaterals
    /// added at points where fans meet, with the point as their apex.
    /// They are not among `pyramids`, and positive as those are.
    pub layer_pyramids: Vec<[u32; 5]>,
    /// Which cells are those of a core of cubes, when the inside was made
    /// with one (theory: hierarchical grid, chapter 5).
    pub core: Option<CoreCells>,
}

/// How the leaves between cubes of two sizes are divided, so that all
/// cells fit (theory: hierarchical grid 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Joining {
    /// With points added on their faces and in their middles: pyramids and
    /// tetrahedra with angles between their faces from 45 to 120 degrees
    /// (theory: hierarchical grid 2.5).
    FacePoints,
    /// By the transition patterns of González & Lobos [2014], one for
    /// every arrangement of hanging nodes: fewer cells, tetrahedra,
    /// pyramids, prisms and hexahedra, with angles from 12.6 to 157.8
    /// degrees, and fewer leaves divided (theory: hierarchical grid 2.4).
    #[default]
    TransitionPatterns,
}

impl Joining {
    pub const ALL: [Joining; 2] = [Joining::TransitionPatterns, Joining::FacePoints];

    /// The name on the command line and in the log of the window.
    pub fn name(self) -> &'static str {
        match self {
            Joining::FacePoints => "face-points",
            Joining::TransitionPatterns => "transition-patterns",
        }
    }
}

impl std::fmt::Display for Joining {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for Joining {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        (Joining::ALL.into_iter())
            .find(|joining| joining.name() == text)
            .ok_or_else(|| format!("'{text}' is not transition-patterns or face-points"))
    }
}

/// An outer box: with cubes inside, the outer boundary of the mesh, made
/// of the faces of the cubes themselves, with no surface mesh on it and
/// no gap along it (theory: hierarchical grid 3.3). The cubes of the
/// largest size, `size`, fill it: its far corner is moved so that every
/// side is a whole number of them. The surfaces lie inside it, away from
/// its faces, and what lies outside them is filled.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OuterBox {
    pub min: Vec3,
    pub max: Vec3,
    /// The side of the largest cubes.
    pub size: f64,
}

impl OuterBox {
    /// The most cubes of the largest size along a side.
    pub const MOST_CELLS: u32 = 4096;
    /// A side counts as a whole number of the largest cubes when it
    /// differs from one by no more than this part of their size: what the
    /// rounding of the numbers given leaves.
    const WHOLE: f64 = 1e-9;

    pub fn check(&self) -> Result<(), Error> {
        let finite = |p: &Vec3| p.iter().all(|x| x.is_finite());
        if !(finite(&self.min) && finite(&self.max) && (0..3).all(|k| self.min[k] < self.max[k])) {
            return Err(Error::InvalidInput(format!(
                "the outer box needs a smaller and a larger corner, not {:?} and {:?}",
                self.min, self.max
            )));
        }
        if !(self.size.is_finite() && self.size > 0.0) {
            return Err(Error::InvalidInput(format!(
                "the largest cubes of the outer box need a positive size, not {}",
                self.size
            )));
        }
        if (0..3).any(|k| (self.max[k] - self.min[k]) / self.size > f64::from(Self::MOST_CELLS)) {
            return Err(Error::InvalidInput(format!(
                "the outer box has more than {} of its largest cubes along a side",
                Self::MOST_CELLS
            )));
        }
        Ok(())
    }

    /// How many of the largest cubes there are along x, y and z: the
    /// whole number nearest to the side divided by their size, one at
    /// least.
    pub fn cells(&self) -> [u32; 3] {
        [0, 1, 2].map(|k| (((self.max[k] - self.min[k]) / self.size).round() as u32).max(1))
    }

    /// The far corner of the box as it is filled: `min` and so many of
    /// the largest cubes. Along a side that is a whole number of them as
    /// it is given, but for the rounding of the numbers, it is `max`
    /// itself: a surface that is cut at that coordinate reaches the face
    /// there.
    pub fn far(&self) -> Vec3 {
        let cells = self.cells();
        [0, 1, 2].map(|k| {
            let far = self.min[k] + f64::from(cells[k]) * self.size;
            if (far - self.max[k]).abs() <= Self::WHOLE * self.size {
                self.max[k]
            } else {
                far
            }
        })
    }
}

/// The volume of the region that is filled, reckoned from the surface
/// alone, and the sum of the volumes that its closed parts enclose. Every
/// closed part of the surface that hangs together counts by how many of
/// the others it lies in: the regions are filled in turn from the
/// outside, the first one unless an outer box is the outermost surface
/// (theory: volume meshing 5.1; hierarchical grid 4.1). `None` for a
/// surface with an edge that does not have two triangles: its parts do
/// not each enclose a volume.
pub(super) fn region_volume(surface: &TriMesh, outer: Option<&OuterBox>) -> Option<(f64, f64)> {
    let mut edges: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (t, triangle) in surface.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (triangle[k], triangle[(k + 1) % 3]);
            edges.entry((a.min(b), a.max(b))).or_default().push(t);
        }
    }
    if edges.values().any(|triangles| triangles.len() != 2) {
        return None;
    }
    // The triangles that hang together across edges.
    let mut group: Vec<usize> = (0..surface.triangles.len()).collect();
    fn root(group: &mut [usize], mut k: usize) -> usize {
        while group[k] != k {
            group[k] = group[group[k]];
            k = group[k];
        }
        k
    }
    for triangles in edges.values() {
        let (a, b) = (
            root(&mut group, triangles[0]),
            root(&mut group, triangles[1]),
        );
        group[a.max(b)] = a.min(b);
    }
    let of: Vec<usize> = (0..group.len()).map(|t| root(&mut group, t)).collect();
    let mut firsts: Vec<usize> = of.clone();
    firsts.sort_unstable();
    firsts.dedup();
    let (mut filled, mut enclosed) = (0.0, 0.0);
    for first in firsts {
        let volume: f64 = (surface.triangles.iter().zip(&of))
            .filter(|&(_, &part)| part == first)
            .map(|(t, _)| {
                let [a, b, c] = t.map(|v| surface.points[v as usize]);
                tet_volume(&[a, b, c, [0.0; 3]])
            })
            .sum::<f64>()
            .abs();
        // In how many of the others it lies, odd or even: from one of its
        // points, which is on none of them.
        let others = TriMesh {
            points: surface.points.clone(),
            triangles: (surface.triangles.iter().zip(&of))
                .filter(|&(_, &part)| part != first)
                .map(|(t, _)| *t)
                .collect(),
        };
        let point = surface.points[surface.triangles[first][0] as usize];
        let inner = super::grid::crossings(point, &others) % 2 == 1;
        enclosed += volume;
        // Without a box, the outermost parts enclose what is filled, and
        // those in them hollows; in a box it is the other way around.
        filled += if inner == outer.is_some() {
            volume
        } else {
            -volume
        };
    }
    if let Some(outer) = outer {
        let far = outer.far();
        filled += (0..3).map(|k| far[k] - outer.min[k]).product::<f64>();
    }
    Some((filled, enclosed))
}

/// Where the cells of a core of cubes are in a [`VolumeMesh`]: the last of
/// its `hexahedra` (the cubes, and before them the hexahedra of the leaves
/// between two levels), of its `prisms`, of its `layer_tets` and of its
/// `layer_pyramids` (those of the leaves between two levels, then those on
/// the outer squares), after the cells of the layers.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CoreCells {
    pub cubes: usize,
    /// The hexahedra of the leaves between two levels, which are not
    /// cubes, and their prisms: with [`Joining::TransitionPatterns`] alone.
    pub hexahedra: usize,
    pub prisms: usize,
    pub tets: usize,
    pub pyramids: usize,
    /// How the leaves between two levels were divided.
    pub joining: Joining,
    /// The lattice of the octree: its points are at `origin + unit * (i,
    /// j, k)` for whole numbers `i`, `j`, `k`, reckoned so.
    pub origin: Vec3,
    pub unit: f64,
    /// With an outer box, its far corner ([`OuterBox::far`]): the points
    /// of the lattice on the far faces of the box have its coordinates,
    /// which the sum above gives but for its rounding.
    pub far: Option<Vec3>,
}

/// How many cells of each kind a volume mesh has, those of the layers and
/// of a core of cubes among them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, serde::Deserialize)]
pub struct CellKinds {
    pub tetrahedra: usize,
    pub pyramids: usize,
    pub prisms: usize,
    /// The hexahedra of the layers and the cubes of a core.
    pub hexahedra: usize,
}

impl CellKinds {
    /// All of them.
    pub fn total(&self) -> usize {
        self.tetrahedra + self.pyramids + self.prisms + self.hexahedra
    }
}

impl VolumeMesh {
    /// How many cells there are, of every kind.
    pub fn cells(&self) -> usize {
        self.kinds().total()
    }

    /// How many cells there are of each kind.
    pub fn kinds(&self) -> CellKinds {
        CellKinds {
            tetrahedra: self.tets.len() + self.layer_tets.len(),
            pyramids: self.pyramids.len() + self.layer_pyramids.len(),
            prisms: self.prisms.len(),
            hexahedra: self.hexahedra.len(),
        }
    }

    pub fn corners(&self, tet: usize) -> [Vec3; 4] {
        self.tets[tet].map(|v| self.points[v as usize])
    }
}

/// How a volume mesh is made.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VolumeOptions {
    /// Largest target edge length (`h_max`). `None`: the largest spacing
    /// of the points of the surface, so that the inside is no coarser than
    /// the surface.
    pub max_size: Option<f64>,
    /// How fast the target edge length may grow away from the surface: the
    /// increase in length per unit of distance (`g`).
    pub gradation: f64,
    /// Whether points are added inside. Without them the tetrahedra join
    /// the points of the surface alone.
    pub add_points: bool,
    /// Whether the mesh is improved after the points are added.
    pub improve: bool,
    /// Threads to use; 0 for one on every processor. The result is the
    /// same whatever the number.
    pub threads: usize,
    /// Whether the inside is made of cubes of several sizes first, and
    /// only what is left between them and the surface is filled with
    /// tetrahedra (theory guide "階層直交格子による体積メッシュ生成").
    pub cubes: bool,
    /// How the leaves between cubes of two sizes are divided.
    pub joining: Joining,
    /// Places where the mesh is to be finer: the target size is nowhere
    /// above what they allow (see [`crate::region`]).
    pub regions: Vec<SizeRegion>,
    /// With `cubes`, the outer boundary as a box of cubes.
    pub outer_box: Option<OuterBox>,
    /// The quality improvement (section 6.2 step 6) treats the tetrahedra
    /// with a dihedral angle below this many degrees, or above 180 less
    /// it (`θ_v`).
    pub improve_angle: f64,
    /// The most rounds of treating the bad tetrahedra (`N_q`).
    pub improve_rounds: usize,
}

impl VolumeOptions {
    /// Whether the region that is filled is what lies outside the
    /// surfaces: with cubes in an outer box.
    pub fn fills_outside(&self) -> bool {
        self.cubes && self.outer_box.is_some()
    }

    /// `θ_v` unless set.
    pub const DEFAULT_IMPROVE_ANGLE: f64 = 30.0;
    /// `N_q` unless set.
    pub const DEFAULT_IMPROVE_ROUNDS: usize = 30;
}

impl Default for VolumeOptions {
    fn default() -> Self {
        VolumeOptions {
            max_size: None,
            gradation: crate::surface::SurfaceOptions::DEFAULT_GRADATION,
            add_points: true,
            improve: true,
            threads: 0,
            cubes: false,
            joining: Joining::default(),
            regions: Vec::new(),
            outer_box: None,
            improve_angle: Self::DEFAULT_IMPROVE_ANGLE,
            improve_rounds: Self::DEFAULT_IMPROVE_ROUNDS,
        }
    }
}

/// The spacing of the surface at each of its points: the mean length of
/// the edges of the surface at the point (section 6.2 step 5). None for a
/// point on no edge, which is no point of the surface: one under pyramids
/// that share their apex all around it (section 7.3 step P3).
fn spacing(surface: &TriMesh) -> Vec<Option<f64>> {
    let mut edges: Vec<(u32, u32)> = surface
        .triangles
        .iter()
        .flat_map(|t| (0..3).map(move |k| (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]))))
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let mut total = vec![0.0; surface.points.len()];
    let mut count = vec![0u32; surface.points.len()];
    for (u, v) in edges {
        let length = norm(sub(surface.points[u as usize], surface.points[v as usize]));
        for w in [u, v] {
            total[w as usize] += length;
            count[w as usize] += 1;
        }
    }
    total
        .iter()
        .zip(&count)
        .map(|(&t, &c)| (c > 0).then(|| t / f64::from(c)))
        .collect()
}

/// The target size everywhere (section 6.2 step 5): the size field of the
/// surface, and the target size at each of its points, its spacing there.
/// A point on no edge of the surface gives the field no size, and has the
/// size of the field where it is (section 7.3 step P4).
pub(super) fn target_sizes(surface: &TriMesh, options: &VolumeOptions) -> (SizeField, Vec<f64>) {
    let spacing = spacing(surface);
    let max_size = options
        .max_size
        .unwrap_or_else(|| spacing.iter().flatten().copied().fold(0.0, f64::max));
    let border: Vec<(Vec3, f64)> = (surface.points.iter().zip(&spacing))
        .filter_map(|(&p, h)| Some((p, (*h)?)))
        .collect();
    let field = SizeField::new(border, options.gradation, max_size).with_regions(&options.regions);
    let given = (surface.points.iter().zip(&spacing))
        .map(|(&p, h)| h.unwrap_or_else(|| field.at(p)))
        .collect();
    (field, given)
}

/// What the generation of a volume mesh is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum VolumeStage {
    /// Joining the points of the surface by tetrahedra (step 2).
    #[default]
    Triangulating,
    /// Bringing the edges and triangles of the surface into them (step 3).
    Recovering,
    /// Adding points inside and reconnecting (step 5).
    AddingPoints,
    /// Improving the worst tetrahedra (step 6).
    Improving,
}

impl VolumeStage {
    /// The share of the whole time that is over when this stage begins,
    /// and the share the stage takes. Measured on the test shapes; the
    /// shares differ somewhat from mesh to mesh.
    fn share(self) -> (f32, f32) {
        match self {
            VolumeStage::Triangulating => (0.0, 0.02),
            VolumeStage::Recovering => (0.02, 0.03),
            VolumeStage::AddingPoints => (0.05, 0.60),
            VolumeStage::Improving => (0.65, 0.35),
        }
    }

    /// The part of the whole work that is done when `within` of this stage
    /// is, both from 0 to 1.
    pub(super) fn fraction(self, within: f64) -> f32 {
        let (before, share) = self.share();
        before + share * within.clamp(0.0, 1.0) as f32
    }
}

/// How far the generation of a volume mesh has come.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct VolumeProgress {
    pub stage: VolumeStage,
    /// About how much of the whole work is done, from 0 to 1. It is an
    /// estimate: how many points will be needed and how long the worst
    /// tetrahedra take to improve is not known beforehand. It never goes
    /// back.
    pub fraction: f32,
    /// Points and tetrahedra at this moment. Until the regions are told
    /// apart, the tetrahedra outside the region are counted too.
    pub points: usize,
    pub tetrahedra: usize,
}

/// Fill the region enclosed by `surface` with tetrahedra: the regions an
/// odd number of surfaces away from the outside (section 6.2).
pub fn fill(surface: &TriMesh, options: &VolumeOptions) -> Result<VolumeMesh, Error> {
    fill_watched(surface, options, &mut |_| true)
}

/// As [`fill`], reporting progress to `watch` now and then. When `watch`
/// returns false the generation stops with [`Error::Cancelled`].
pub fn fill_watched(
    surface: &TriMesh,
    options: &VolumeOptions,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    fill_moving(surface, options, &[], watch)
}

/// As [`fill_watched`], for a surface some of whose points are apexes of
/// pyramids that stand on it (section 7.3 step P4): `apex_bases` gives,
/// for every point of the surface, the bases of the pyramids it is the
/// apex of, going around so that the pyramids are positive. The quality
/// improvement may move these points, as a last resort; the result has
/// them where they ended.
pub(super) fn fill_moving(
    surface: &TriMesh,
    options: &VolumeOptions,
    apex_bases: &[Vec<[u32; 4]>],
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    check_input(surface)?;
    check_options(options)?;
    let mut mesh = regions(surface, watch)?;
    // Step 5: points inside.
    if options.add_points {
        let (field, given) = target_sizes(surface, options);
        let max_size = field.max_size;
        // The corners of the box are points of no tetrahedron any more; the
        // points after them were added for the recovery.
        let first_free = surface.points.len() + super::delaunay::BOX_CORNERS;
        let mut size = given;
        size.resize(first_free, max_size);
        size.extend(mesh.points[first_free..].iter().map(|&p| field.at(p)));
        let constraints = Surface::new(&surface.triangles);
        let mut refiner = Refiner {
            first_free: first_free as u32,
            threads: options.threads,
            mark: Vec::new(),
            watch,
            reported: 0.0,
            mesh: &mut mesh,
            surface: &constraints,
            size,
            field: &field,
            apex_bases: apex_bases.to_vec(),
        };
        refiner.run()?;
        // Step 6: quality.
        if options.improve {
            refiner.improve(options.improve_angle, options.improve_rounds)?;
        }
    }
    // The corners of the box go, and the points that were added and taken
    // away again; the points that stay move up.
    let first_corner = surface.points.len();
    let after_corners = first_corner + super::delaunay::BOX_CORNERS;
    let mut used = vec![false; mesh.points.len()];
    for tet in mesh.live() {
        for v in mesh.tets[tet as usize] {
            used[v as usize] = true;
        }
    }
    // The points of the surface where they are now: apexes of pyramids
    // may have moved.
    let mut points = mesh.points[..first_corner].to_vec();
    let mut number = vec![u32::MAX; mesh.points.len()];
    for (v, number) in number.iter_mut().enumerate().take(first_corner) {
        *number = v as u32;
    }
    for v in after_corners..mesh.points.len() {
        if used[v] {
            number[v] = points.len() as u32;
            points.push(mesh.points[v]);
        }
    }
    let mut result = VolumeMesh {
        points,
        tets: Vec::new(),
        depth: Vec::new(),
        pyramids: Vec::new(),
        prisms: Vec::new(),
        hexahedra: Vec::new(),
        layer_tets: Vec::new(),
        layer_pyramids: Vec::new(),
        core: None,
    };
    for tet in mesh.live() {
        result
            .tets
            .push(mesh.tets[tet as usize].map(|v| number[v as usize]));
        result.depth.push(mesh.label[tet as usize]);
    }
    Ok(result)
}

/// The sizes asked for must be positive.
pub(super) fn check_options(options: &VolumeOptions) -> Result<(), Error> {
    let positive = |x: f64| x > 0.0 && x.is_finite();
    if options.gradation < 0.0
        || options.gradation.is_nan()
        || options.max_size.is_some_and(|h| !positive(h))
    {
        return Err(Error::InvalidInput(
            "the sizes of the volume mesh must be positive".into(),
        ));
    }
    if !(options.improve_angle > 0.0 && options.improve_angle < 90.0) {
        return Err(Error::InvalidInput(
            "the angle below which tetrahedra are improved must be between 0 and 90 degrees".into(),
        ));
    }
    Ok(())
}

/// Steps 2 to 4 of section 6.2: the tetrahedra of the points of the
/// surface, with its edges and triangles brought into them, and of these
/// only the tetrahedra of the regions to fill, labelled with their depth.
pub(super) fn regions(
    surface: &TriMesh,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<WorkMesh, Error> {
    // Step 2: the tetrahedra of the points of the surface.
    let all = surface.points.len().max(1);
    let start = delaunay_watched(&surface.points, &mut |points, tetrahedra| {
        watch(VolumeProgress {
            stage: VolumeStage::Triangulating,
            fraction: VolumeStage::Triangulating.fraction(points as f64 / all as f64),
            points,
            tetrahedra,
        })
    })?;
    let mut mesh = WorkMesh::new(&start);
    // Step 3: the edges and triangles of the surface.
    // Every edge and every triangle of the surface is looked at once, and
    // the few that swaps do not recover again.
    let to_recover = (5 * surface.triangles.len() / 2).max(1);
    let mut looked_at = 0usize;
    let (missing, _) = recover(&mut mesh, &surface.triangles, &mut || {
        looked_at += 1;
        watch(VolumeProgress {
            stage: VolumeStage::Recovering,
            fraction: VolumeStage::Recovering.fraction(looked_at as f64 / to_recover as f64),
            points: surface.points.len(),
            tetrahedra: start.tets.len(),
        })
    })?;
    if !missing.is_empty() {
        // What swaps and points inside do not recover is recovered with
        // points on the surface, which are moved inside again.
        super::recover::recover_through_surface(
            &mut mesh,
            &surface.triangles,
            missing,
            &mut || {
                watch(VolumeProgress {
                    stage: VolumeStage::Recovering,
                    fraction: VolumeStage::Recovering.fraction(1.0),
                    points: surface.points.len(),
                    tetrahedra: start.tets.len(),
                })
            },
        )?;
    }
    // Step 4: the regions. Only the ones to fill stay.
    let depth = depths(&mesh, surface);
    let outside: Vec<u32> = mesh
        .live()
        .filter(|&t| depth[t as usize].is_multiple_of(2))
        .collect();
    for tet in mesh.live().collect::<Vec<_>>() {
        mesh.label[tet as usize] = depth[tet as usize];
    }
    mesh.remove(&outside);
    Ok(mesh)
}

/// Step 1: every edge of the surface belongs to exactly two triangles, and
/// no triangle has a point twice.
pub(super) fn check_input(surface: &TriMesh) -> Result<(), Error> {
    if surface.triangles.is_empty() {
        return Err(Error::InvalidInput("the surface has no triangles".into()));
    }
    let mut edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for (t, tri) in surface.triangles.iter().enumerate() {
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
            return Err(Error::InvalidInput(format!(
                "triangle {t} has a point twice"
            )));
        }
        for k in 0..3 {
            let (u, v) = (tri[k], tri[(k + 1) % 3]);
            *edges.entry((u.min(v), u.max(v))).or_default() += 1;
        }
    }
    let open = edges.values().filter(|&&n| n == 1).count();
    let branching = edges.values().filter(|&&n| n > 2).count();
    if open > 0 || branching > 0 {
        let ((u, v), _) = edges
            .iter()
            .find(|&(_, &n)| n != 2)
            .expect("an edge that is wrong");
        return Err(Error::InvalidInput(format!(
            "the surface is not closed: {} to one triangle only and {branching} to more than \
             two (first: the edge between the points {u} and {v})",
            match open {
                1 => "1 edge belongs".to_string(),
                n => format!("{n} edges belong"),
            }
        )));
    }
    Ok(())
}

/// For every tetrahedron, the number of surfaces between it and the outside
/// of the box (section 6.2 step 4).
fn depths(mesh: &WorkMesh, surface: &TriMesh) -> Vec<u32> {
    let on_surface: HashMap<[u32; 3], ()> = surface
        .triangles
        .iter()
        .map(|t| {
            let mut key = *t;
            key.sort_unstable();
            (key, ())
        })
        .collect();
    // The points after the corners of the box were added for the recovery.
    let first_corner = surface.points.len() as u32;
    let corners = first_corner..first_corner + super::delaunay::BOX_CORNERS as u32;
    let mut depth = vec![u32::MAX; mesh.tets.len()];
    // Depth 0: the tetrahedra at the corners of the box.
    let mut level: Vec<u32> = mesh
        .live()
        .filter(|&t| mesh.tets[t as usize].iter().any(|v| corners.contains(v)))
        .collect();
    let mut d = 0;
    while !level.is_empty() {
        for &t in &level {
            depth[t as usize] = d;
        }
        let mut deeper = Vec::new();
        let mut next = 0;
        while next < level.len() {
            let t = level[next];
            next += 1;
            for slot in 0..4 {
                let n = mesh.neighbors[t as usize][slot];
                if n == NONE || depth[n as usize] != u32::MAX {
                    continue;
                }
                if on_surface.contains_key(&face_key(mesh.tets[t as usize], slot)) {
                    deeper.push(n);
                } else {
                    depth[n as usize] = d;
                    level.push(n);
                }
            }
        }
        // What was reached at this depth after all is not deeper.
        deeper.retain(|&t| depth[t as usize] == u32::MAX);
        deeper.sort_unstable();
        deeper.dedup();
        level = deeper;
        d += 1;
    }
    depth
}

/// What was measured on a volume mesh (section 5.2). The first four must
/// hold; the rest is quality.
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
pub struct VolumeCheck {
    pub points: usize,
    /// Every cell of the mesh, of whatever kind.
    pub cells: usize,
    /// Every cell of the mesh, by kind: these add up to `cells`.
    pub kinds: CellKinds,
    /// The tetrahedra of the rest of the mesh, which are measured below:
    /// without those of the layers and of a core of cubes.
    pub tetrahedra: usize,
    /// V1: triangles of the surface that are not a face of the mesh, or
    /// not of the right number of tetrahedra.
    pub surface_triangles_missing: usize,
    /// V1: points that are not points of the surface.
    pub added_points: usize,
    /// V2: tetrahedra that are not positive.
    pub inverted: usize,
    /// V3: faces that neither join two tetrahedra nor lie on the surface.
    pub open_faces: usize,
    /// V3: the volume of the tetrahedra and the volume inside their
    /// boundary, which must agree.
    pub volume: f64,
    pub boundary_volume: f64,
    /// V3, against the surface the mesh was made from: the volume of the
    /// region that is filled, reckoned from that surface alone, and the
    /// sum of the volumes that its closed parts enclose
    /// ([`region_volume`]). The volume of the cells must be that of the
    /// region: the cells of layers are measured with one diagonal for
    /// every face of four corners (layers 7.2). It tells of layers made
    /// on the wrong side of the surface, which `boundary_volume` does
    /// not, as that is reckoned from the outer faces of the layers.
    /// `None` where the surface has an edge without two triangles.
    pub region_volume: Option<(f64, f64)>,
    /// V4: the depths of the regions that were filled.
    pub depths: Vec<u32>,
    /// V6: the shortest and the longest edge, as multiples of the target
    /// size at the edge (the mean of the target sizes at its ends).
    pub min_size_ratio: f64,
    pub max_size_ratio: f64,
    /// V5.
    pub min_dihedral_deg: f64,
    pub max_dihedral_deg: f64,
    pub min_mean_ratio: f64,
    /// The pyramids, when the surface has quadrilaterals (section 7.2).
    pub pyramids: Option<PyramidCheck>,
    /// The layers, when the mesh has them (theory: layers 7.2), or a core
    /// of cubes: the cells made before the rest is filled.
    pub layers: Option<LayerCheck>,
    /// The core of cubes, when the mesh has one (theory: hierarchical grid
    /// 4.2).
    pub cubes: Option<CubeCheck>,
    /// Where to look for what is counted above.
    pub places: VolumePlaces,
}

/// Where in a volume mesh to look for what its check counts: positions
/// for turning a view to, at most [`MOST_PLACES`] of a kind.
#[derive(Debug, Clone, Default, PartialEq, Serialize, serde::Deserialize)]
pub struct VolumePlaces {
    /// The middle of the tetrahedron with the smallest dihedral angle.
    pub min_dihedral: Option<Vec3>,
    /// The middles of the tetrahedra that are not positive (V2).
    pub inverted: Vec<Vec3>,
}

/// What was measured on the layers of a volume mesh (theory: layers 7.2),
/// and on the cells of a core of cubes, which are made before the rest as
/// the layers are. With these cells, the other numbers of a
/// [`VolumeCheck`] are those of the rest of the mesh against their outer
/// faces, but for the points and the volumes, which are of all of it.
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
pub struct LayerCheck {
    /// The prisms and the hexahedra of the layers; the cubes of a core are
    /// told in [`CubeCheck`].
    pub prisms: usize,
    pub hexahedra: usize,
    /// V2: cells of the layers with a corner at which they are not
    /// positive.
    pub inverted: usize,
    /// V1 and V3: faces of the cells of the layers and of the core that
    /// are neither shared by two cells, nor a face of the surface, nor an
    /// outer face of those cells that the rest of the mesh meets.
    pub faces_wrong: usize,
    /// V5: the least scaled Jacobian of a prism or a hexahedron of the
    /// layers; infinite without them.
    pub min_scaled_jacobian: f64,
}

/// What was measured on a core of cubes (theory: hierarchical grid 4.2).
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
pub struct CubeCheck {
    /// G11: how many cubes, and their share of the cells and of the volume
    /// of the mesh.
    pub cubes: usize,
    pub share_of_cells: f64,
    pub share_of_volume: f64,
    /// G4: cells of the core, cubes or not, that are not positive.
    pub inverted: usize,
    /// G2: cubes whose corners are not those of a cell of the lattice.
    pub not_on_lattice: usize,
    /// How the leaves between two levels were divided.
    pub joining: Joining,
    /// G9: cells of the core that are not cubes (those of the leaves between
    /// two levels and the pyramids on the outer squares) with an angle
    /// between two faces outside the bounds of the way they were divided,
    /// decided exactly: 45 to 120 degrees with points on the faces, 12.6
    /// to 157.8 with the patterns.
    pub angles_outside: usize,
    /// G9: the least and the greatest of those angles.
    pub min_angle_deg: f64,
    pub max_angle_deg: f64,
    /// G13, with an outer box: the share of its surface that no face of a
    /// cell of the core lies on. 0 when the cubes reach all of it.
    pub box_uncovered: Option<f64>,
}

/// What was measured on the pyramids of a volume mesh (section 7.2).
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize)]
pub struct PyramidCheck {
    pub pyramids: usize,
    /// V1: quadrilaterals of the surface that are not the base of exactly
    /// one pyramid.
    pub quads_without: usize,
    /// V1: sides of pyramids that are not a face of a tetrahedron.
    pub sides_missing: usize,
    /// V2: pyramids with a corner at which they are not positive.
    pub inverted: usize,
    /// V5: the angles between the base and the sides, and between the
    /// sides.
    pub min_angle_deg: f64,
    pub max_angle_deg: f64,
}

impl VolumeCheck {
    /// Whether the cells fill the region that the surface tells
    /// ([`VolumeCheck::region_volume`]).
    pub fn fills_the_region(&self) -> bool {
        self.region_volume.is_none_or(|(region, _)| {
            (self.volume - region).abs() <= 1e-9 * self.volume.abs().max(region.abs())
        })
    }

    /// Whether the properties that must hold do (V1 to V4).
    pub fn required_hold(&self) -> bool {
        let scale = self.volume.abs().max(self.boundary_volume.abs());
        self.surface_triangles_missing == 0
            && self.fills_the_region()
            && self.inverted == 0
            && self.open_faces == 0
            && (self.volume - self.boundary_volume).abs() <= 1e-9 * scale
            && self.depths.iter().all(|d| d % 2 == 1)
            && self
                .pyramids
                .as_ref()
                .is_none_or(|p| p.quads_without == 0 && p.sides_missing == 0 && p.inverted == 0)
            && self
                .layers
                .as_ref()
                .is_none_or(|l| l.inverted == 0 && l.faces_wrong == 0)
            && self.cubes.as_ref().is_none_or(|c| {
                c.inverted == 0
                    && c.not_on_lattice == 0
                    && c.angles_outside == 0
                    && c.box_uncovered.is_none_or(|open| open.abs() <= 1e-9)
            })
    }
}

/// Measure a volume mesh against the surface and the options it was made
/// from (section 6.2 step 7).
pub fn check_volume(surface: &TriMesh, mesh: &VolumeMesh, options: &VolumeOptions) -> VolumeCheck {
    check_volume_with_quads(surface, &Quads::default(), mesh, options)
}

/// As [`check_volume`], for a surface with quadrilaterals, each of which
/// is to be the base of a pyramid (section 7.3 step P5).
pub fn check_volume_with_quads(
    surface: &TriMesh,
    quads: &Quads,
    mesh: &VolumeMesh,
    options: &VolumeOptions,
) -> VolumeCheck {
    let sorted = |mut key: [u32; 3]| {
        key.sort_unstable();
        key
    };
    // Every face of every tetrahedron, sorted by its points: the faces
    // that two tetrahedra share come next to each other. Going through
    // them in this order also makes the sums below the same every time.
    let mut faces: Vec<([u32; 3], usize, usize)> = Vec::with_capacity(4 * mesh.tets.len());
    for (t, tet) in mesh.tets.iter().enumerate() {
        for slot in 0..4 {
            faces.push((face_key(*tet, slot), t, slot));
        }
    }
    faces.sort_unstable();
    // The triangles of the surface that are faces of tetrahedra: those
    // that are not halves of quadrilaterals.
    let mut half = vec![false; surface.triangles.len()];
    for &t in quads.triangles.iter().flatten() {
        if let Some(half) = half.get_mut(t as usize) {
            *half = true;
        }
    }
    let mut on_surface: Vec<[u32; 3]> = surface
        .triangles
        .iter()
        .zip(&half)
        .filter(|(_, half)| !**half)
        .map(|(tri, _)| sorted(*tri))
        .collect();
    on_surface.sort_unstable();
    // The sides of the pyramids, which tetrahedra meet as well.
    let mut sides: Vec<[u32; 3]> = mesh
        .pyramids
        .iter()
        .flat_map(|p| (0..4).map(move |k| sorted([p[k], p[(k + 1) % 4], p[4]])))
        .collect();
    sides.sort_unstable();
    // A side two pyramids share (their apex in common) is between them,
    // and no tetrahedron has it (section 7.2, V1).
    let shared_sides: Vec<[u32; 3]> = sides
        .chunk_by(|a, b| a == b)
        .filter(|run| run.len() == 2)
        .map(|run| run[0])
        .collect();
    let is_face = |key: &[u32; 3]| faces.binary_search_by(|f| f.0.cmp(key)).is_ok();
    let surface_triangles_missing = on_surface.iter().filter(|key| !is_face(key)).count();
    let mut open_faces = 0;
    let mut boundary_volume = 0.0;
    for owners in faces.chunk_by(|a, b| a.0 == b.0) {
        match owners.len() {
            1 => {
                let (key, t, slot) = owners[0];
                if sides.binary_search(&key).is_ok() {
                    // A pyramid is on the other side.
                    continue;
                }
                if on_surface.binary_search(&key).is_err() {
                    open_faces += 1;
                }
                // The face as seen from outside its tetrahedron: the volume
                // inside a closed surface is the sum over its triangles of
                // the volumes they span with the origin.
                let mut q = mesh.corners(t);
                q[slot] = [0.0; 3];
                boundary_volume += tet_volume(&q);
            }
            2 => {}
            _ => open_faces += 1,
        }
    }
    let center = |t: usize| {
        let [a, b, c, d] = mesh.corners(t);
        [0, 1, 2].map(|k| 0.25 * (a[k] + b[k] + c[k] + d[k]))
    };
    let inverted: Vec<usize> = (0..mesh.tets.len())
        .filter(|&t| {
            let [a, b, c, d] = mesh.corners(t);
            orient(a, b, c, d) != Ordering::Greater
        })
        .collect();
    let mut places = VolumePlaces {
        min_dihedral: None,
        inverted: (inverted.iter().take(MOST_PLACES))
            .map(|&t| center(t))
            .collect(),
    };
    let inverted = inverted.len();
    let mut depths = mesh.depth.clone();
    depths.sort_unstable();
    depths.dedup();
    let (mut min_angle, mut max_angle, mut min_ratio) = (f64::INFINITY, 0.0f64, f64::INFINITY);
    for t in 0..mesh.tets.len() {
        let corners = mesh.corners(t);
        for angle in tet_dihedral_angles_deg(&corners) {
            if angle < min_angle {
                places.min_dihedral = Some(center(t));
            }
            min_angle = min_angle.min(angle);
            max_angle = max_angle.max(angle);
        }
        min_ratio = min_ratio.min(tet_mean_ratio(&corners));
    }
    let mut volume: f64 = (0..mesh.tets.len())
        .map(|t| tet_volume(&mesh.corners(t)))
        .sum();
    // The pyramids (section 7.2).
    let point = |v: u32| mesh.points[v as usize];
    let pyramids = (!quads.corners.is_empty() || !mesh.pyramids.is_empty()).then(|| {
        let base = |corners: &[u32]| {
            let mut key = [corners[0], corners[1], corners[2], corners[3]];
            key.sort_unstable();
            key
        };
        let mut bases: Vec<([u32; 4], usize)> = mesh
            .pyramids
            .iter()
            .enumerate()
            .map(|(k, p)| (base(&p[..4]), k))
            .collect();
        bases.sort_unstable();
        let mut quads_without = 0;
        for (corners, halves) in quads.corners.iter().zip(&quads.triangles) {
            let key = base(corners);
            let first = bases.partition_point(|b| b.0 < key);
            let owners = bases[first..].iter().take_while(|b| b.0 == key).count();
            if owners != 1 {
                quads_without += 1;
                continue;
            }
            // V3: the pyramid as the two tetrahedra over the triangles the
            // surface has the quadrilateral as, and these triangles as
            // part of the boundary.
            let apex = point(mesh.pyramids[bases[first].1][4]);
            for &t in halves {
                let [a, b, c] = surface.triangles[t as usize].map(point);
                let positive = if orient(a, b, c, apex) == Ordering::Greater {
                    [a, b, c, apex]
                } else {
                    [b, a, c, apex]
                };
                volume += tet_volume(&positive);
                boundary_volume += tet_volume(&[positive[0], positive[1], positive[2], [0.0; 3]]);
            }
        }
        let (mut low, mut high) = (f64::INFINITY, 0.0f64);
        let mut turned = 0;
        for p in &mesh.pyramids {
            let c = p.map(point);
            // V2: three corners in a row and the apex, at every corner.
            if (0..4)
                .any(|k| orient(c[k], c[(k + 1) % 4], c[(k + 2) % 4], c[4]) != Ordering::Greater)
            {
                turned += 1;
            }
            for angle in pyramid_angles_deg(&c) {
                low = low.min(angle);
                high = high.max(angle);
            }
        }
        PyramidCheck {
            pyramids: mesh.pyramids.len(),
            quads_without,
            sides_missing: sides
                .iter()
                .filter(|key| !is_face(key) && shared_sides.binary_search(key).is_err())
                .count(),
            inverted: turned,
            min_angle_deg: low,
            max_angle_deg: high,
        }
    });
    // V6: every edge once, against the target size at its ends. The sizes
    // are those the mesh was made with: of the surface with the sides of
    // the pyramids in place of the quadrilaterals (section 7.3 step P4).
    let bounding = bounding_surface(surface, &half, mesh);
    let (field, given) = target_sizes(&bounding, options);
    let mut size: Vec<f64> = mesh.points.iter().map(|&p| field.at(p)).collect();
    let apexes = distinct_apexes(mesh);
    for (v, &h) in given.iter().enumerate() {
        let at = match v.checked_sub(surface.points.len()) {
            None => v,
            Some(k) => apexes[k] as usize,
        };
        size[at] = h;
    }
    let mut edges: Vec<(u32, u32)> = Vec::with_capacity(6 * mesh.tets.len());
    for tet in &mesh.tets {
        for i in 0..4 {
            for j in i + 1..4 {
                edges.push((tet[i].min(tet[j]), tet[i].max(tet[j])));
            }
        }
    }
    for p in &mesh.pyramids {
        for k in 0..4 {
            edges.push((p[k].min(p[4]), p[k].max(p[4])));
            let next = p[(k + 1) % 4];
            edges.push((p[k].min(next), p[k].max(next)));
        }
    }
    edges.sort_unstable();
    edges.dedup();
    let (mut min_ratio_size, mut max_ratio_size) = (f64::INFINITY, 0.0f64);
    for (u, v) in edges {
        let length = norm(sub(mesh.points[u as usize], mesh.points[v as usize]));
        let ratio = length / (0.5 * (size[u as usize] + size[v as usize]));
        min_ratio_size = min_ratio_size.min(ratio);
        max_ratio_size = max_ratio_size.max(ratio);
    }
    VolumeCheck {
        min_size_ratio: min_ratio_size,
        max_size_ratio: max_ratio_size,
        points: mesh.points.len(),
        cells: mesh.cells(),
        kinds: mesh.kinds(),
        tetrahedra: mesh.tets.len(),
        surface_triangles_missing,
        added_points: mesh
            .points
            .len()
            .saturating_sub(surface.points.len() + mesh.pyramids.len()),
        inverted,
        open_faces,
        volume,
        boundary_volume,
        region_volume: None,
        depths,
        min_dihedral_deg: min_angle,
        max_dihedral_deg: max_angle,
        min_mean_ratio: min_ratio,
        pyramids,
        layers: None,
        cubes: None,
        places,
    }
}

/// The surface that bounds the tetrahedra of a mesh: the triangles of the
/// surface that are not halves of quadrilaterals, and the sides of the
/// pyramids. Its points are those of the surface and then the apexes, in
/// the order of the pyramids.
fn bounding_surface(surface: &TriMesh, half: &[bool], mesh: &VolumeMesh) -> TriMesh {
    if mesh.pyramids.is_empty() {
        return surface.clone();
    }
    let mut points = surface.points.clone();
    let mut triangles: Vec<[u32; 3]> = surface
        .triangles
        .iter()
        .zip(half)
        .filter(|(_, half)| !**half)
        .map(|(t, _)| *t)
        .collect();
    // Each apex once, and the sides two pyramids share left out.
    let apexes = distinct_apexes(mesh);
    for &apex in &apexes {
        points.push(mesh.points[apex as usize]);
    }
    let number =
        |apex: u32| (surface.points.len() + apexes.binary_search(&apex).expect("an apex")) as u32;
    let mut sides: Vec<([u32; 3], [u32; 3])> = Vec::new();
    for p in &mesh.pyramids {
        for k in 0..4 {
            let side = [p[k], p[(k + 1) % 4], p[4]];
            let mut key = side;
            key.sort_unstable();
            sides.push((key, side));
        }
    }
    sides.sort_unstable();
    for run in sides.chunk_by(|a, b| a.0 == b.0) {
        if run.len() == 1 {
            let [a, b, apex] = run[0].1;
            triangles.push([a, b, number(apex)]);
        }
    }
    TriMesh { points, triangles }
}

/// The apexes of the pyramids, each once, in increasing order.
fn distinct_apexes(mesh: &VolumeMesh) -> Vec<u32> {
    let mut apexes: Vec<u32> = mesh.pyramids.iter().map(|p| p[4]).collect();
    apexes.sort_unstable();
    apexes.dedup();
    apexes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::{box_surface, sphere_surface};
    use crate::testutil::cube;

    /// Two surfaces as one, the points of the second numbered after the
    /// first.
    fn together(a: &TriMesh, b: &TriMesh) -> TriMesh {
        let shift = a.points.len() as u32;
        let mut points = a.points.clone();
        points.extend(&b.points);
        let mut triangles = a.triangles.clone();
        triangles.extend(b.triangles.iter().map(|t| t.map(|v| v + shift)));
        TriMesh { points, triangles }
    }

    /// Without points inside.
    fn plain() -> VolumeOptions {
        VolumeOptions {
            add_points: false,
            ..VolumeOptions::default()
        }
    }

    #[test]
    fn a_cube_is_filled() {
        let surface = cube();
        let mesh = fill(&surface, &plain()).unwrap();
        let check = check_volume(&surface, &mesh, &VolumeOptions::default());
        assert!(check.required_hold(), "{check:?}");
        assert_eq!(check.tetrahedra, 6);
        assert!((check.volume - 1.0).abs() < 1e-12);
        assert_eq!(check.depths, [1]);
        assert_eq!(check.added_points, 0);
        // Where to look: the tetrahedron with the smallest dihedral angle
        // is one of the mesh, and none is turned inside out.
        let at = check.places.min_dihedral.unwrap();
        let middle = |t: usize| {
            let [a, b, c, d] = mesh.corners(t);
            [0, 1, 2].map(|k| 0.25 * (a[k] + b[k] + c[k] + d[k]))
        };
        let worst = (0..mesh.tets.len()).find(|&t| middle(t) == at).unwrap();
        let angles = tet_dihedral_angles_deg(&mesh.corners(worst));
        let least = angles.into_iter().fold(f64::INFINITY, f64::min);
        assert_eq!(least, check.min_dihedral_deg);
        assert!(check.places.inverted.is_empty());

        // A tetrahedron with two corners exchanged is turned inside out,
        // and is told where it is.
        let mut wrong = mesh.clone();
        wrong.tets[3].swap(0, 1);
        let check = check_volume(&surface, &wrong, &VolumeOptions::default());
        assert_eq!(check.inverted, 1);
        assert_eq!(check.places.inverted, [middle(3)]);
    }

    #[test]
    fn the_space_between_a_box_and_a_sphere_is_filled() {
        let outer = box_surface([-3.0, -3.0, -3.0], [3.0, 3.0, 3.0]).unwrap();
        let inner = sphere_surface([0.0; 3], 1.0, crate::primitive::SPHERE_SUBDIVISIONS).unwrap();
        let surface = together(&outer, &inner);
        let mesh = fill(&surface, &plain()).unwrap();
        let check = check_volume(&surface, &mesh, &VolumeOptions::default());
        assert!(check.required_hold(), "{check:?}");
        // The sphere itself is two surfaces away from the outside and stays
        // empty: the volume is that of the box less that of the sphere.
        assert_eq!(check.depths, [1]);
        let sphere = 4.0 / 3.0 * std::f64::consts::PI;
        assert!(check.volume < 216.0 - 0.99 * sphere && check.volume > 216.0 - sphere);
    }

    /// The surface of the unit box as a grid of `n` squares a side, each
    /// cut in two the same way.
    fn grid_box(n: usize) -> TriMesh {
        let mut surface = TriMesh {
            points: Vec::new(),
            triangles: Vec::new(),
        };
        let mut number = std::collections::BTreeMap::new();
        for axis in 0..3 {
            for side in [0, n] {
                for i in 0..n {
                    for j in 0..n {
                        let at = |di: usize, dj: usize| {
                            let mut c = [0; 3];
                            c[axis] = side;
                            c[(axis + 1) % 3] = i + di;
                            c[(axis + 2) % 3] = j + dj;
                            c
                        };
                        let q = [at(0, 0), at(1, 0), at(1, 1), at(0, 1)].map(|c: [usize; 3]| {
                            *number.entry(c).or_insert_with(|| {
                                surface.points.push(c.map(|x| x as f64 / n as f64));
                                (surface.points.len() - 1) as u32
                            })
                        });
                        surface.triangles.push([q[0], q[1], q[2]]);
                        surface.triangles.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }
        surface
    }

    /// The surface mesh of a cube, of edge length about 0.25.
    fn cube_mesh() -> TriMesh {
        use crate::ridge::{RidgeOptions, RidgeSet};
        use crate::spacing::distribute_points;
        use crate::surface::{SurfaceOptions, generate_surface};
        let shape = cube();
        let ridges = RidgeSet::detect(&shape, &RidgeOptions::default());
        let grid = distribute_points(&shape, &ridges, 0.25).unwrap();
        let made = generate_surface(
            &shape,
            &ridges.graph(&shape),
            &grid,
            &SurfaceOptions::new(0.25),
        )
        .unwrap();
        made.mesh
    }

    #[test]
    fn points_are_added_inside_at_the_spacing_of_the_surface() {
        let surface = cube_mesh();

        let mesh = fill(&surface, &VolumeOptions::default()).unwrap();
        let check = check_volume(&surface, &mesh, &VolumeOptions::default());
        assert!(check.required_hold(), "{check:?}");
        assert!((check.volume - 1.0).abs() < 1e-9);
        // About 3 x 3 x 3 points fit inside at this spacing.
        assert!(
            (10..=80).contains(&check.added_points),
            "{} points added",
            check.added_points
        );
        // The points of the surface are the first points, unchanged.
        assert_eq!(mesh.points[..surface.points.len()], surface.points[..]);
        // The same again.
        assert_eq!(fill(&surface, &VolumeOptions::default()).unwrap(), mesh);
    }

    #[test]
    fn a_regular_grid_on_a_box_is_filled() {
        // The exact grid has very many points on common planes and spheres.
        // From 4 squares a side on, swaps alone do not recover all of it,
        // and points are added inside for the recovery.
        for n in [2, 3, 4, 6] {
            let surface = grid_box(n);
            let mesh = fill(&surface, &VolumeOptions::default()).unwrap();
            let check = check_volume(&surface, &mesh, &VolumeOptions::default());
            assert!(check.required_hold(), "{n}: {check:?}");
            assert!((check.volume - 1.0).abs() < 1e-12);
            // The points of the surface are the first points, unchanged.
            assert_eq!(mesh.points[..surface.points.len()], surface.points[..]);
        }
    }

    #[test]
    fn the_same_surface_gives_the_same_mesh() {
        let surface = sphere_surface([0.0; 3], 1.0, crate::primitive::SPHERE_SUBDIVISIONS).unwrap();
        assert_eq!(
            fill(&surface, &plain()).unwrap(),
            fill(&surface, &plain()).unwrap()
        );
    }

    #[test]
    fn progress_is_reported_and_the_generation_can_be_stopped() {
        let surface = cube_mesh();
        let options = VolumeOptions::default();
        let mut stages = Vec::new();
        let mesh = fill_watched(&surface, &options, &mut |progress| {
            if stages.last() != Some(&progress.stage) {
                stages.push(progress.stage);
            }
            true
        })
        .unwrap();
        assert_eq!(
            stages,
            [
                VolumeStage::Triangulating,
                VolumeStage::Recovering,
                VolumeStage::AddingPoints,
                VolumeStage::Improving
            ]
        );
        // The part that is done never goes back and stays within 0 and 1.
        let mut fractions = Vec::new();
        fill_watched(&surface, &options, &mut |progress| {
            fractions.push(progress.fraction);
            true
        })
        .unwrap();
        assert!(fractions.windows(2).all(|w| w[0] <= w[1]), "{fractions:?}");
        assert!(fractions.iter().all(|f| (0.0..=1.0).contains(f)));
        assert!(
            *fractions.last().unwrap() > 0.65,
            "the last stage was reached"
        );
        // Watching changes nothing.
        assert_eq!(mesh, fill(&surface, &options).unwrap());
        // Stopped at any stage, nothing comes back.
        for stop_at in [
            VolumeStage::Triangulating,
            VolumeStage::Recovering,
            VolumeStage::AddingPoints,
            VolumeStage::Improving,
        ] {
            let stopped = fill_watched(&surface, &options, &mut |progress| {
                progress.stage != stop_at
            });
            assert!(matches!(stopped, Err(Error::Cancelled)), "{stop_at:?}");
        }
    }

    #[test]
    fn an_open_surface_is_reported() {
        let mut surface = cube();
        surface.triangles.pop();
        match fill(&surface, &plain()) {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains("not closed"), "{message}")
            }
            other => panic!("{other:?}"),
        }
    }
}
