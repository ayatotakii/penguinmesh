//! What can be done to a document in the window, as values that are
//! written to the log of a session and read back to do the same again
//! (ADR 0010).
//!
//! An action is one line of text: a word for what is done, and what it is
//! done to. Ridges are given by their numbers, parts by their position in
//! the list of parts, points by their index in the surface of all parts,
//! patches by a part and a triangle of its own surface that lies in the
//! patch (ADR 0011).

use std::fmt;
use std::path::PathBuf;

use penguinmesh_core::link::LinkSame;
use penguinmesh_core::primitive::SPHERE_SUBDIVISIONS;
use penguinmesh_core::project::Source;
use penguinmesh_core::region::{RegionShape, SizeRegion};
use penguinmesh_core::score::{Glance, Place};
use penguinmesh_core::surface::{LayerSetting, PatchMethod, RidgeSide};
use penguinmesh_core::transform::Transform;
use penguinmesh_core::volume::{Joining, OuterBox};

use crate::journal::{quoted, quoted_path};

#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    /// Start a project without parts.
    New,
    /// Open a project or a surface file.
    Open(PathBuf),
    /// Add surface files as parts, without ridges; the angles are those of
    /// the next detection.
    Import {
        feature_angle: f64,
        corner_angle: f64,
        files: Vec<PathBuf>,
    },
    /// Add a box or a sphere as a part.
    AddShape(Source),
    /// Give a box or a sphere other dimensions.
    SetShape(usize, Source),
    RemovePart(usize),
    /// Add a size region, give one another shape or size, or remove one
    /// (core `region`).
    AddSizeRegion(SizeRegion),
    SetSizeRegion(usize, SizeRegion),
    RemoveSizeRegion(usize),
    /// Set the outer box of the volume mesh, or take it away.
    SetOuterBox(Option<OuterBox>),
    /// Read an imported part again from the file it came from.
    RestorePart(usize),
    RenamePart(usize, String),
    PartMeshSize(usize, Option<f64>),
    /// Whether the surface mesh of a part goes onto its curved surface, on
    /// all its patches.
    PartCurved(usize, bool),
    /// Whether the surface mesh goes onto the curved surface on patches,
    /// each given by its part and a triangle of the part's own surface.
    PatchesCurved(Vec<(usize, u32)>, bool),
    /// How the layers along ridges end at a corner of a patch: the corner
    /// as a part and a point of its own surface, the patch as a part and
    /// a triangle, and whether along the ridge beside them (`None`: as the
    /// angle there decides).
    LayerEnd {
        corner: (usize, u32),
        patch: (usize, u32),
        along: Option<bool>,
    },
    PartVisible(usize, bool),
    PartOpacity(usize, f64),
    /// Move, turn, scale or mirror a part (ADR 0012).
    PartTransform(usize, Transform),
    /// Add a copy of a part at the same place.
    DuplicatePart(usize),
    /// How the faces of the patch that holds a triangle of a part are made.
    SetPatchMethod {
        part: usize,
        triangle: u32,
        method: PatchMethod,
    },
    /// The same for several patches at once, each by a part and a triangle
    /// of it: one step to undo.
    SetPatchMethods {
        patches: Vec<(usize, u32)>,
        method: PatchMethod,
    },
    /// The volume layers on patches, each by a part and a
    /// triangle of it, or none.
    PatchLayers(Vec<(usize, u32)>, Option<LayerSetting>),
    /// The name of the boundary on patches, each by a part and a triangle
    /// of it, or none: they are named by their part then.
    PatchBoundary(Vec<(usize, u32)>, Option<String>),
    /// Remove from parts the connected faces that hold these triangles,
    /// each a part and a triangle of its own surface.
    RemoveConnectedFaces(Vec<(usize, u32)>),
    /// Cut all parts at the plane across an axis (0, 1 or 2 for x, y or
    /// z) at a coordinate, and leave the side above it or below. Points
    /// `within` this distance of the plane are moved onto it first.
    Cut {
        axis: usize,
        at: f64,
        keep_above: bool,
        within: f64,
    },
    /// Score a line into a part as it is drawn over the part seen from a
    /// position: in straight pieces, each as looks along it, with places
    /// told by the points and triangles of the part. With `through`, the
    /// line is cut through all of the part under it, and there is one
    /// piece, which holds the corners of the line; a point of the part
    /// closer to the line than `snap` is then taken to be on it.
    Knife {
        part: usize,
        eye: [f64; 3],
        pieces: Vec<Vec<Glance>>,
        through: bool,
        snap: f64,
    },
    /// Score a line into a part along its surface, through places on it:
    /// between two of them the line follows the surface in the plane
    /// through both that holds the direction `along` (`pmesh project
    /// knife --along`). A point of the part closer to the line than
    /// `snap` is taken to be on it, and a place closer to a point than
    /// that is the point.
    KnifeAlong {
        part: usize,
        along: [f64; 3],
        places: Vec<Spot>,
        snap: f64,
    },
    /// Close borders of the surface of all parts with faces, by their
    /// numbers; without numbers, all that lie in a plane across an axis.
    FillBorders(Vec<usize>),
    SegmentSize(f64),
    RidgeSegments(Vec<u32>, u32),
    RidgeSize(Vec<u32>, f64),
    RidgeGrowth(Vec<u32>, f64),
    ResetRidges(Vec<u32>),
    LockRidges(Vec<u32>, bool),
    /// Link ridges, so that they are divided alike (core `link`).
    LinkRidges(Vec<u32>, LinkSame),
    UnlinkRidges(Vec<u32>),
    /// Let ridges grow the other way, each alone: linked ones run the
    /// other way in their links.
    ReverseRidges(Vec<u32>),
    /// Whether ridges become curves through their points.
    CurveRidges(Vec<u32>, bool),
    /// Name a ridge; an empty name takes the name away.
    NameRidge(u32, String),
    /// Set the layers on sides of ridges, by the ridge's number and the
    /// side, or take them away.
    RidgeLayers(Vec<(u32, RidgeSide)>, Option<LayerSetting>),
    /// Give ridges, by their numbers, a fan of so many parts for the
    /// volume layers, or take their fans away.
    RidgeFans(Vec<u32>, Option<u32>),
    /// Give the layers that end on the same end of a ridge as the layers of
    /// these ridges do the same first height and growth as theirs.
    AlignLayers(Vec<u32>),
    Detect {
        feature_angle: f64,
        corner_angle: f64,
    },
    ClearRidges,
    DeleteRidges {
        ridges: Vec<u32>,
        join_angle: f64,
    },
    /// Make a path of points a ridge.
    AddRidge(Vec<u32>),
    Undo,
    Redo,
    GenerateSurface {
        max_size: f64,
        growth: f64,
        /// `η_d` of quad-dominant patches.
        quad_threshold: f64,
    },
    CancelSurface,
    GenerateVolume {
        max_size: Option<f64>,
        growth: f64,
        /// With cubes of several sizes inside, and how those beside
        /// smaller ones are divided.
        cubes: Option<Joining>,
        /// The quality improvement: the tetrahedra with a dihedral angle
        /// below this many degrees, or above 180 less it, are treated.
        improve_angle: f64,
        /// The most rounds of the quality improvement.
        improve_rounds: usize,
    },
    /// Apply the quality improvement again to the volume mesh as it is
    /// (theory: volume meshing 6.2, "品質の改善のかけ直し").
    ImproveVolume {
        angle: f64,
        rounds: usize,
    },
    /// Stop generating the volume mesh, or improving it again.
    CancelVolume,
    Save(PathBuf),
    ExportSurface(PathBuf),
    ExportVolume(PathBuf),
    ExportPart(usize, PathBuf),
}

/// Three numbers, as a position has.
/// A place a line along the surface of a part goes through: a point of
/// the part, or a position, which is put on the nearest place of the
/// surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spot {
    Point(u32),
    At([f64; 3]),
}

fn three(numbers: &[f64]) -> Result<[f64; 3], String> {
    <[f64; 3]>::try_from(numbers).map_err(|_| "a position has three numbers".to_string())
}

fn list<T: fmt::Display>(items: &[T]) -> String {
    let items: Vec<String> = items.iter().map(T::to_string).collect();
    items.join(",")
}

/// Triangles of parts as `PART:TRIANGLE,PART:TRIANGLE...`.
fn part_triangles(triangles: &[(usize, u32)]) -> String {
    let keys: Vec<String> = triangles
        .iter()
        .map(|(part, triangle)| format!("{part}:{triangle}"))
        .collect();
    keys.join(",")
}

/// A size region as words: the kind of its shape, what the shape is given
/// by, and its size.
fn region_words(region: &SizeRegion) -> String {
    let shape = match region.shape {
        RegionShape::Box { min, max } => format!("box {} {}", list(&min), list(&max)),
        RegionShape::Sphere { center, radius } => format!("sphere {} {radius}", list(&center)),
        RegionShape::Cylinder { from, to, radius } => {
            format!("cylinder {} {} {radius}", list(&from), list(&to))
        }
    };
    format!("{shape} {}", region.size)
}

fn optional(size: &Option<f64>) -> String {
    size.map_or("none".to_string(), |size| size.to_string())
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        use Action::*;
        match self {
            New => write!(f, "new"),
            Open(path) => write!(f, "open {}", quoted_path(path)),
            Import {
                feature_angle,
                corner_angle,
                files,
            } => {
                write!(f, "import {feature_angle} {corner_angle}")?;
                files
                    .iter()
                    .try_for_each(|file| write!(f, " {}", quoted_path(file)))
            }
            AddShape(Source::Box { min, max }) => {
                write!(f, "add-box {} {}", list(min), list(max))
            }
            AddShape(Source::Sphere {
                center,
                radius,
                subdivisions,
            }) => {
                write!(f, "add-sphere {} {radius} {subdivisions}", list(center))
            }
            AddShape(Source::UvSphere {
                center,
                radius,
                segments,
                rings,
            }) => {
                write!(
                    f,
                    "add-uv-sphere {} {radius} {segments} {rings}",
                    list(center)
                )
            }
            // Files are added by `import`.
            AddShape(Source::Imported { from: file, .. }) => {
                write!(f, "import 30 45 {}", quoted_path(file))
            }
            SetShape(part, Source::Box { min, max }) => {
                write!(f, "set-box {part} {} {}", list(min), list(max))
            }
            SetShape(
                part,
                Source::Sphere {
                    center,
                    radius,
                    subdivisions,
                },
            ) => {
                write!(
                    f,
                    "set-sphere {part} {} {radius} {subdivisions}",
                    list(center)
                )
            }
            SetShape(
                part,
                Source::UvSphere {
                    center,
                    radius,
                    segments,
                    rings,
                },
            ) => {
                write!(
                    f,
                    "set-uv-sphere {part} {} {radius} {segments} {rings}",
                    list(center)
                )
            }
            SetShape(part, Source::Imported { from: file, .. }) => {
                write!(f, "set-file {part} {}", quoted_path(file))
            }
            RemovePart(part) => write!(f, "remove-part {part}"),
            AddSizeRegion(region) => write!(f, "add-size-region {}", region_words(region)),
            SetSizeRegion(at, region) => {
                write!(f, "set-size-region {at} {}", region_words(region))
            }
            RemoveSizeRegion(at) => write!(f, "remove-size-region {at}"),
            SetOuterBox(Some(outer)) => write!(
                f,
                "outer-box {} {} {}",
                list(&outer.min),
                list(&outer.max),
                outer.size
            ),
            SetOuterBox(None) => write!(f, "outer-box none"),
            RestorePart(part) => write!(f, "restore-part {part}"),
            RenamePart(part, name) => write!(f, "rename-part {part} {}", quoted(name)),
            PartMeshSize(part, size) => write!(f, "part-mesh-size {part} {}", optional(size)),
            PartCurved(part, curved) => write!(f, "part-curved {part} {curved}"),
            PatchesCurved(patches, curved) => {
                write!(f, "patches-curved {curved} {}", part_triangles(patches))
            }
            LayerEnd {
                corner,
                patch,
                along,
            } => write!(
                f,
                "layer-end {} {} {}",
                part_triangles(&[*corner]),
                part_triangles(&[*patch]),
                match along {
                    Some(true) => "along",
                    Some(false) => "not-along",
                    None => "auto",
                }
            ),
            PartVisible(part, visible) => write!(f, "part-visible {part} {visible}"),
            PartOpacity(part, opacity) => write!(f, "part-opacity {part} {opacity}"),
            PartTransform(part, t) => write!(
                f,
                "part-transform {part} {} {} {}",
                list(&t.scale),
                list(&t.rotate),
                list(&t.translate)
            ),
            DuplicatePart(part) => write!(f, "duplicate-part {part}"),
            SetPatchMethod {
                part,
                triangle,
                method,
            } => write!(f, "patch-method {part} {triangle} {method}"),
            SetPatchMethods { patches, method } => {
                write!(f, "patch-methods {method} {}", part_triangles(patches))
            }
            PatchLayers(patches, setting) => {
                write!(f, "patch-layers {}", part_triangles(patches))?;
                match setting {
                    Some(x) => write!(f, " {} {} {}", x.first_height, x.growth, x.layers),
                    None => write!(f, " none"),
                }
            }
            PatchBoundary(patches, name) => write!(
                f,
                "patch-boundary {} {}",
                part_triangles(patches),
                name.as_deref().unwrap_or("none")
            ),
            RemoveConnectedFaces(triangles) => {
                write!(f, "remove-connected-faces {}", part_triangles(triangles))
            }
            Cut {
                axis,
                at,
                keep_above,
                within,
            } => {
                let side = if *keep_above { "above" } else { "below" };
                write!(f, "cut {} {at} {side}", ["x", "y", "z"][*axis % 3])?;
                if *within != 0.0 {
                    write!(f, " {within}")?;
                }
                Ok(())
            }
            Knife {
                part,
                eye,
                pieces,
                through,
                snap,
            } => {
                let word = if *through { "knife-through" } else { "knife" };
                write!(f, "{word} {part} {}", list(eye))?;
                if *snap != 0.0 {
                    write!(f, " s{snap}")?;
                }
                for piece in pieces {
                    write!(f, " /")?;
                    for glance in piece {
                        write!(f, " d{}", list(&glance.direction))?;
                        match glance.place {
                            Some(Place::Point(v)) => write!(f, " p{v}")?,
                            Some(Place::Edge(a, b, part)) => write!(f, " e{a},{b},{part}")?,
                            Some(Place::Face(t, at)) => write!(f, " f{t},{}", list(&at))?,
                            None => {}
                        }
                    }
                }
                Ok(())
            }
            KnifeAlong {
                part,
                along,
                places,
                snap,
            } => {
                write!(f, "knife-along {part} {}", list(along))?;
                if *snap != 0.0 {
                    write!(f, " s{snap}")?;
                }
                for place in places {
                    match place {
                        Spot::Point(v) => write!(f, " p{v}")?,
                        Spot::At(at) => write!(f, " {}", list(at))?,
                    }
                }
                Ok(())
            }
            FillBorders(borders) if borders.is_empty() => write!(f, "fill-borders all"),
            FillBorders(borders) => write!(f, "fill-borders {}", list(borders)),
            SegmentSize(size) => write!(f, "segment-size {size}"),
            RidgeSegments(ridges, count) => write!(f, "ridge-segments {} {count}", list(ridges)),
            RidgeSize(ridges, size) => write!(f, "ridge-size {} {size}", list(ridges)),
            RidgeGrowth(ridges, ratio) => write!(f, "ridge-growth {} {ratio}", list(ridges)),
            ResetRidges(ridges) => write!(f, "reset-ridges {}", list(ridges)),
            LockRidges(ridges, true) => write!(f, "lock-ridges {}", list(ridges)),
            LockRidges(ridges, false) => write!(f, "unlock-ridges {}", list(ridges)),
            LinkRidges(ridges, same) => write!(f, "link-ridges {} {same}", list(ridges)),
            UnlinkRidges(ridges) => write!(f, "unlink-ridges {}", list(ridges)),
            ReverseRidges(ridges) => write!(f, "reverse-ridges {}", list(ridges)),
            CurveRidges(ridges, true) => write!(f, "curve-ridges {}", list(ridges)),
            CurveRidges(ridges, false) => write!(f, "straighten-ridges {}", list(ridges)),
            NameRidge(ridge, name) => write!(f, "name-ridge {ridge} {}", quoted(name)),
            AlignLayers(ridges) => write!(f, "align-layers {}", list(ridges)),
            RidgeFans(ridges, Some(parts)) => write!(f, "ridge-fans {} {parts}", list(ridges)),
            RidgeFans(ridges, None) => write!(f, "ridge-fans {} none", list(ridges)),
            RidgeLayers(sides, setting) => {
                let sides: Vec<String> = sides
                    .iter()
                    .map(|(ridge, side)| format!("{ridge}:{side}"))
                    .collect();
                write!(f, "ridge-layers {}", sides.join(","))?;
                match setting {
                    Some(x) => write!(f, " {} {} {}", x.first_height, x.growth, x.layers),
                    None => write!(f, " none"),
                }
            }
            Detect {
                feature_angle,
                corner_angle,
            } => write!(f, "detect {feature_angle} {corner_angle}"),
            ClearRidges => write!(f, "clear-ridges"),
            DeleteRidges { ridges, join_angle } => {
                write!(f, "delete-ridges {} {join_angle}", list(ridges))
            }
            AddRidge(points) => write!(f, "add-ridge {}", list(points)),
            Undo => write!(f, "undo"),
            Redo => write!(f, "redo"),
            GenerateSurface {
                max_size,
                growth,
                quad_threshold,
            } => {
                write!(f, "generate-surface {max_size} {growth} {quad_threshold}")
            }
            CancelSurface => write!(f, "cancel-surface"),
            GenerateVolume {
                max_size,
                growth,
                cubes,
                improve_angle,
                improve_rounds,
            } => {
                write!(f, "generate-volume {} {growth}", optional(max_size))?;
                match cubes {
                    Some(Joining::TransitionPatterns) => write!(f, " cubes-transition-patterns")?,
                    Some(Joining::FacePoints) => write!(f, " cubes-face-points")?,
                    None => {}
                }
                write!(f, " {improve_angle} {improve_rounds}")
            }
            ImproveVolume { angle, rounds } => write!(f, "improve-volume {angle} {rounds}"),
            CancelVolume => write!(f, "cancel-volume"),
            Save(path) => write!(f, "save {}", quoted_path(path)),
            ExportSurface(path) => write!(f, "export-surface {}", quoted_path(path)),
            ExportVolume(path) => write!(f, "export-volume {}", quoted_path(path)),
            ExportPart(part, path) => write!(f, "export-part {part} {}", quoted_path(path)),
        }
    }
}

/// A kind of action as it is told to who writes lines by hand, or to an
/// AI client (`docs/mcp-interface.md`, 4.6).
pub struct Told {
    /// The word a line begins with.
    pub name: &'static str,
    /// What follows the word.
    pub takes: &'static str,
    pub does: &'static str,
    /// A line that is read.
    pub example: &'static str,
}

/// The kinds of action, in the order of the steps of the work. Those that
/// read or write a project or export a mesh are left out: they are not
/// taken over the connection for AI clients (`docs/mcp-interface.md`,
/// 4.7).
///
/// In what follows a word: RIDGES is the numbers of ridges with commas
/// between them (`3,4`); PART the position of a part in the list of
/// parts, from 0; PATCHES is patches as PART:TRIANGLE with commas between
/// them (`0:4,1:74`), each a part and a triangle of its own surface that
/// lies in the patch; X,Y,Z three numbers with commas.
pub fn told() -> Vec<Told> {
    let told = |name, takes, does, example| Told {
        name,
        takes,
        does,
        example,
    };
    vec![
        told(
            "new",
            "",
            "Start a project without parts, in place of what is open: parts are added to it \
             with `import`, `add-box`, `add-sphere` and `add-uv-sphere`.",
            "new",
        ),
        told(
            "import",
            "FEATURE_ANGLE CORNER_ANGLE FILE...",
            "Add surface files (.stl, .obj, .vtk, .vtp) as parts, without ridges. The angles, \
             in degrees, are those the window offers for the next `detect`, which finds the \
             ridges of all parts anew.",
            "import 30 45 /work/wing.stl",
        ),
        told(
            "add-box",
            "X,Y,Z X,Y,Z",
            "Add a box as a part, by its corners with the smallest and the largest coordinates.",
            "add-box -1,-1,-1 2,1,1",
        ),
        told(
            "add-sphere",
            "X,Y,Z RADIUS [SUBDIVISIONS]",
            "Add a sphere as a part, by its center and radius; SUBDIVISIONS tells how finely \
             its surface is divided.",
            "add-sphere 0,0,0 5 3",
        ),
        told(
            "add-uv-sphere",
            "X,Y,Z RADIUS SEGMENTS RINGS",
            "Add a UV sphere as a part, by its center and radius: SEGMENTS meridians around \
             the z axis and RINGS bands from pole to pole.",
            "add-uv-sphere 0,0,0 5 32 16",
        ),
        told(
            "set-box",
            "PART X,Y,Z X,Y,Z",
            "Give a box other corners.",
            "set-box 1 -2,-1,-1 4,1,1",
        ),
        told(
            "set-sphere",
            "PART X,Y,Z RADIUS [SUBDIVISIONS]",
            "Give a sphere another center, radius or division.",
            "set-sphere 1 0,0,0 8 3",
        ),
        told(
            "set-uv-sphere",
            "PART X,Y,Z RADIUS SEGMENTS RINGS",
            "Give a UV sphere another center, radius or division.",
            "set-uv-sphere 1 0,0,0 8 48 24",
        ),
        told(
            "set-file",
            "PART FILE",
            "Read the surface of an imported part from another file.",
            "set-file 0 /work/wing-v2.stl",
        ),
        told(
            "remove-part",
            "PART",
            "Remove a part with its ridges.",
            "remove-part 2",
        ),
        told(
            "restore-part",
            "PART",
            "Read an imported part again from the file it came from: what was cut off or \
             removed is back, its ridges and the settings of its patches are gone.",
            "restore-part 0",
        ),
        told(
            "duplicate-part",
            "PART",
            "Add a copy of a part at the same place.",
            "duplicate-part 0",
        ),
        told(
            "rename-part",
            "PART NAME",
            "Name a part.",
            "rename-part 1 'far field'",
        ),
        told(
            "part-transform",
            "PART X,Y,Z X,Y,Z X,Y,Z",
            "Place a part: scale factors along x, y and z (a negative one mirrors), then \
             rotations about x, y and z in degrees, then a translation.",
            "part-transform 0 1,1,1 0,0,90 0.5,0,0",
        ),
        told(
            "add-size-region",
            "box X,Y,Z X,Y,Z SIZE | sphere X,Y,Z RADIUS SIZE | cylinder X,Y,Z X,Y,Z RADIUS SIZE",
            "Add a size region: a box along the axes by two opposite corners, a sphere by \
             its center and radius, or a cylinder by the two ends of its axis and its \
             radius. The volume mesh is made with edges of at most SIZE in it, and of SIZE \
             plus the growth of the volume mesh times the distance from it outside. It is no \
             part: it has no faces in the mesh, and the surface mesh is as without it.",
            "add-size-region box 1,-1,-1 6,1,1 0.05",
        ),
        told(
            "set-size-region",
            "REGION box|sphere|cylinder ...",
            "Give a size region another shape or size, given as for add-size-region. The \
             regions are numbered from 0 in the order they were added.",
            "set-size-region 0 cylinder 0,0,0 6,0,0 1.5 0.05",
        ),
        told(
            "remove-size-region",
            "REGION",
            "Remove a size region; those after it are numbered again.",
            "remove-size-region 0",
        ),
        told(
            "outer-box",
            "X,Y,Z X,Y,Z SIZE | none",
            "Set the outer box of the volume mesh, by its corners with the smallest and the \
             largest coordinates and the side of its largest cubes; none takes it away. With \
             cubes inside, the mesh then ends at the box, which the cubes fill, with their \
             faces as its boundary: no part is needed about the others, and no surface mesh \
             is made on the box. The parts lie in it, and what is outside them is filled. \
             A part that was cut at a face of the box (cut), as at a plane of symmetry, \
             reaches the box there and stays open: the box closes it. Elsewhere the parts \
             stay away from its faces. Its far corner is where a whole number of the \
             largest cubes ends: where it is given, if that is one.",
            "outer-box -4,-4,-4 12,4,4 1",
        ),
        told(
            "part-mesh-size",
            "PART SIZE|none",
            "The target edge length on the ridges and in the faces of a part; none for the \
             size of the project (segment-size).",
            "part-mesh-size 1 0.5",
        ),
        told(
            "part-curved",
            "PART true|false",
            "Whether the surface mesh goes onto the curved surface through the points of the \
             part, on all its patches, or stays on its triangles.",
            "part-curved 0 true",
        ),
        told(
            "patches-curved",
            "true|false PATCHES",
            "The same for single patches.",
            "patches-curved true 0:4,0:77",
        ),
        told(
            "layer-end",
            "PART:POINT PART:TRIANGLE along|not-along|auto",
            "How the layers along ridges end at a corner of a patch: the corner as a point \
             of a part, the patch by a triangle of the part. Along the ridge beside them, \
             not along it (they go down to none, or around the corner), or as the angle \
             there decides.",
            "layer-end 0:8 0:110 along",
        ),
        told(
            "part-visible",
            "PART true|false",
            "Show or hide a part. A hidden part is meshed all the same. Not a step to undo.",
            "part-visible 1 false",
        ),
        told(
            "part-opacity",
            "PART OPACITY",
            "Let what is behind a part show through it: 1 hides it, less lets it show. Not a \
             step to undo.",
            "part-opacity 1 0.3",
        ),
        told(
            "remove-connected-faces",
            "PATCHES",
            "Remove from parts the faces connected across shared edges to the triangles given \
             (as PART:TRIANGLE).",
            "remove-connected-faces 0:12",
        ),
        told(
            "cut",
            "x|y|z AT above|below [SNAP]",
            "Cut all parts at the plane across an axis at a coordinate, and keep the side \
             above it or below. A point is on a side of the plane or in it as its \
             coordinate compares with AT, without a tolerance; with SNAP, the points that \
             lie this far from the plane or nearer are moved onto it first. The answer \
             tells how near the nearest point beside the plane lies. A cut that would \
             leave triangles without area, or make points that the coordinates cannot \
             tell from points beside the plane, is refused: points lie too near the \
             plane, and SNAP moves them onto it.",
            "cut x 0 above 1e-6",
        ),
        told(
            "fill-borders",
            "all|BORDERS",
            "Close borders of the surface with faces, as a new part: those of the numbers given \
             (`query` borders lists them), or all that lie in a plane across an axis.",
            "fill-borders all",
        ),
        told(
            "knife",
            "PART X,Y,Z / dX,Y,Z dX,Y,Z ...",
            "Cut a line into the faces of a part that are seen under it from the position \
             X,Y,Z, without taking anything away: the part gets points along the line, joined \
             by edges, for ridges to run through. After every `/` comes a straight piece of \
             the line, as directions of sight from that position, each `d` followed by three \
             numbers; two or more a piece. The window writes more after a direction: the place \
             it was taken to. The numbers of the points along the line are noted (`line: \
             points 5,9,12`), as `add-ridge` takes them; a line cut in several is noted as \
             several, with `;` between.",
            "knife 0 0.5,0.5,9 / d-0.4,-0.2,-8 d0.4,0.1,-8",
        ),
        told(
            "knife-through",
            "PART X,Y,Z [sDISTANCE] / dX,Y,Z dX,Y,Z ...",
            "The same, cut into all of the part under the line, behind what is seen as well: a \
             line across a body goes all around it. One piece, which holds the corners of the \
             line. With `s` and a distance before the `/`, a point of the part closer to the \
             line than the distance is taken to be on it, and the line goes through the point: \
             without it, a line that passes a point closely leaves triangles almost without \
             area between the two.",
            "knife-through 0 0.5,0.5,9 s0.001 / d-2,-0.2,-8 d2,0.1,-8",
        ),
        told(
            "knife-along",
            "PART DX,DY,DZ [sDISTANCE] PLACE PLACE ...",
            "Cut a line into the faces of a part along its surface, through two or more \
             places: a place is `p` and the number of a point of the part, or a position \
             X,Y,Z, which is put on the nearest place of the surface. Between two places the \
             line follows the surface in the plane through both that holds the direction \
             DX,DY,DZ. With `s` and a distance, a point of the part closer to the line than \
             the distance is taken to be on it, and a place closer to a point than that is \
             the point. The points along the line are noted as for `knife`.",
            "knife-along 0 0,0,-1 s0.001 0.2,0.3,1 0.9,0.6,1",
        ),
        told(
            "detect",
            "FEATURE_ANGLE CORNER_ANGLE",
            "Find the ridges of all parts anew, in place of those there are: edges where the \
             surface folds by more than FEATURE_ANGLE degrees, split where they turn by more \
             than CORNER_ANGLE.",
            "detect 30 45",
        ),
        told("clear-ridges", "", "Remove all ridges.", "clear-ridges"),
        told(
            "add-ridge",
            "POINTS",
            "Make a path of points of the surface a ridge: the indices of the points, with \
             commas, each joined to the next by an edge.",
            "add-ridge 12,40,41,97",
        ),
        told(
            "delete-ridges",
            "RIDGES JOIN_ANGLE",
            "Remove ridges. Ridges left end to end are joined if they turn by less than \
             JOIN_ANGLE degrees.",
            "delete-ridges 5 45",
        ),
        told(
            "name-ridge",
            "RIDGE NAME",
            "Name a ridge; '' takes the name away.",
            "name-ridge 2 'inlet rim'",
        ),
        told(
            "segment-size",
            "SIZE",
            "The target length of the segments of ridges, for all that have no rule of their own.",
            "segment-size 0.04",
        ),
        told(
            "ridge-segments",
            "RIDGES COUNT",
            "Divide ridges into this many segments.",
            "ridge-segments 3,4 12",
        ),
        told(
            "ridge-size",
            "RIDGES SIZE",
            "Divide ridges into segments of this length.",
            "ridge-size 3,4 0.01",
        ),
        told(
            "ridge-growth",
            "RIDGES RATIO",
            "Let the segments of ridges grow along them: the length of the last divided by \
             that of the first, in the direction of the ridge.",
            "ridge-growth 3 2",
        ),
        told(
            "reverse-ridges",
            "RIDGES",
            "Let ridges grow the other way: the length of the last segment divided by the \
             first becomes its inverse, for each of them alone. A linked ridge runs the other \
             way in its link from now on; the ridges linked to it stay as they are.",
            "reverse-ridges 5",
        ),
        told(
            "reset-ridges",
            "RIDGES",
            "Take the rules of ridges away: they follow the size of the project or of their \
             part again.",
            "reset-ridges 3,4",
        ),
        told(
            "lock-ridges",
            "RIDGES",
            "Keep the division of ridges as it is when sizes change.",
            "lock-ridges 3",
        ),
        told(
            "unlock-ridges",
            "RIDGES",
            "Let it follow again.",
            "unlock-ridges 3",
        ),
        told(
            "link-ridges",
            "RIDGES segments|size",
            "Link ridges, so that they have the same number of segments, or segments of the \
             same length. The links they are in become one with that of the first, and take \
             its rule; a change to one of them is a change to all. With the same number, \
             ridges without one set get the mean of the numbers they would have each. With \
             the same length, they get the least of their target lengths unless one is set. \
             A ridge whose line from start to end makes an obtuse angle with that of the \
             first runs the other way, and grows the other way; the other ridges of its link \
             keep the way they run with respect to it. A locked ridge can only be the first, \
             or in the link of the first.",
            "link-ridges 3,5,9 segments",
        ),
        told(
            "unlink-ridges",
            "RIDGES",
            "Take ridges out of their links; they keep their rules.",
            "unlink-ridges 5",
        ),
        told(
            "curve-ridges",
            "RIDGES",
            "Make ridges curves through their points, on which their grid points are put.",
            "curve-ridges 3,4",
        ),
        told(
            "straighten-ridges",
            "RIDGES",
            "Leave ridges the lines of edges they are.",
            "straighten-ridges 3,4",
        ),
        told(
            "ridge-layers",
            "RIDGE:SIDE,... FIRST_HEIGHT GROWTH LAYERS | RIDGE:SIDE,... none",
            "Set layers on the surface along ridges: rows of thin quadrilaterals on the patch \
             on the left or right of a ridge (`query` ridges tells which patch that is), the \
             first of this height, each higher than the one below by the factor GROWTH. `none` \
             takes them away.",
            "ridge-layers 13:left,13:right 0.0001 1.2 8",
        ),
        told(
            "align-layers",
            "RIDGES",
            "Give the layers that end on the same end of a ridge as the layers of these ridges \
             the same first height and growth as theirs.",
            "align-layers 18",
        ),
        told(
            "ridge-fans",
            "RIDGES PARTS|none",
            "Give ridges that fold outwards between two patches with volume layers \
             a fan of so many parts, or take their fans away.",
            "ridge-fans 13,16 3",
        ),
        told(
            "patch-method",
            "PART TRIANGLE triangles|structured-quads|quad-dominant",
            "How the faces of the patch that holds a triangle of a part are made.",
            "patch-method 0 3804 structured-quads",
        ),
        told(
            "patch-methods",
            "triangles|structured-quads|quad-dominant PATCHES",
            "The same for several patches, as one step.",
            "patch-methods quad-dominant 0:4,1:74",
        ),
        told(
            "patch-layers",
            "PATCHES FIRST_HEIGHT GROWTH LAYERS | PATCHES none",
            "Set volume layers on patches: prisms and hexahedra that grow in \
             height away from them. Where they end at a ridge, the patch across it needs \
             layers along the ridge with the same first height and growth and as many layers \
             or more (ridge-layers). `none` takes them away. The layers are made at once: what \
             is noted tells whether they can be made as set.",
            "patch-layers 0:0,0:77 0.0001 1.2 5",
        ),
        told(
            "patch-boundary",
            "PATCHES NAME | PATCHES none",
            "Name the boundary on patches: the faces of the boundary of the volume mesh on \
             them are written in a marker (.su2) or group (.obj) of this name, rather than in \
             that of their part. Patches of the same name make one. A name is of letters, \
             digits, `_`, `-` and `.`; `none` takes the names away. Neither mesh depends on \
             the names.",
            "patch-boundary 0:0,0:77 inlet",
        ),
        told(
            "generate-surface",
            "MAX_SIZE GROWTH [QUAD_QUALITY]",
            "Generate the surface mesh: MAX_SIZE is the largest edge length inside the patches, \
             GROWTH how fast the edge length may grow away from the ridges (the increase in \
             length per unit of distance), QUAD_QUALITY the least angle quality of a \
             quadrilateral in quad-dominant patches. It is waited for, and so are the \
             volume layers, which are made again on the new surface mesh. Not a \
             step to undo: `undo` after it takes back the step before it.",
            "generate-surface 0.2 0.25 0.5",
        ),
        told(
            "cancel-surface",
            "",
            "Stop generating the surface mesh.",
            "cancel-surface",
        ),
        told(
            "generate-volume",
            "MAX_SIZE|none GROWTH [cubes-transition-patterns|cubes-face-points] [ANGLE ROUNDS]",
            "Generate the volume mesh in the region enclosed by the surface mesh, which must be \
             there: MAX_SIZE is the largest edge length inside (none: as coarse as the \
             coarsest part of the surface mesh), GROWTH how fast the edge length may grow away \
             from the surface. With `cubes-transition-patterns` or `cubes-face-points`, the \
             inside is made of cubes of several sizes first, and only what is left between \
             them and the surface is filled with tetrahedra; the cubes beside smaller ones \
             are divided by transition patterns, or with points on their faces. The quality \
             improvement at the end treats the tetrahedra with a \
             dihedral angle below ANGLE degrees, or above 180 less it, in up to ROUNDS rounds \
             (30 and 30 if not given; 0 rounds leaves the tetrahedra as they are filled). It \
             is waited for. Not a step to undo: `undo` after it takes back the step before it.",
            "generate-volume none 0.25 30 30",
        ),
        told(
            "improve-volume",
            "ANGLE ROUNDS",
            "Apply the quality improvement again to the volume mesh as it is, which must be \
             there and up to date: up to ROUNDS rounds over the tetrahedra with a dihedral \
             angle below ANGLE degrees, or above 180 less it, worst first. Only the \
             tetrahedra filled in and the apexes of pyramids change; the surface, the layers \
             and the cubes stay as they are. It is waited for. Not a step to undo: the mesh \
             before is not kept.",
            "improve-volume 30 20",
        ),
        told(
            "cancel-volume",
            "",
            "Stop generating the volume mesh, or improving it again; the mesh stays as it was \
             before.",
            "cancel-volume",
        ),
        told("undo", "", "Take back the last step.", "undo"),
        told("redo", "", "Do again the step that was taken back.", "redo"),
    ]
}

/// The words of a line; a word in single quotes may hold blanks, and
/// `'\''` in it is a quote.
fn words(line: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                let word = word.get_or_insert_with(String::new);
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(c) => word.push(c),
                        None => return Err("a quote is not closed".into()),
                    }
                }
            }
            '\\' => match chars.next() {
                Some(c) => word.get_or_insert_with(String::new).push(c),
                None => return Err("nothing follows the backslash".into()),
            },
            c if c.is_whitespace() => words.extend(word.take()),
            c => word.get_or_insert_with(String::new).push(c),
        }
    }
    words.extend(word);
    Ok(words)
}

/// The arguments of an action, taken one by one.
struct Args<'a> {
    words: std::slice::Iter<'a, String>,
}

impl Args<'_> {
    fn text(&mut self) -> Result<String, String> {
        self.words
            .next()
            .cloned()
            .ok_or_else(|| "something is missing at the end".to_string())
    }

    /// A value at the end that older logs do not have: `default` there.
    fn or<T: std::str::FromStr>(&mut self, default: T) -> Result<T, String> {
        match self.words.next() {
            None => Ok(default),
            Some(word) => word
                .parse()
                .map_err(|_| format!("'{word}' is not understood")),
        }
    }

    fn value<T: std::str::FromStr>(&mut self) -> Result<T, String> {
        let word = self.text()?;
        word.parse()
            .map_err(|_| format!("'{word}' is not understood"))
    }

    fn optional(&mut self) -> Result<Option<f64>, String> {
        let word = self.text()?;
        match word.as_str() {
            "none" => Ok(None),
            _ => word
                .parse()
                .map(Some)
                .map_err(|_| format!("'{word}' is neither a size nor 'none'")),
        }
    }

    fn list<T: std::str::FromStr>(&mut self) -> Result<Vec<T>, String> {
        let word = self.text()?;
        word.split(',')
            .map(|item| {
                item.parse()
                    .map_err(|_| format!("'{item}' in '{word}' is not understood"))
            })
            .collect()
    }

    /// Triangles of parts, as `PART:TRIANGLE,PART:TRIANGLE...`.
    fn part_triangles(&mut self) -> Result<Vec<(usize, u32)>, String> {
        let word = self.text()?;
        word.split(',')
            .map(|key| {
                let (part, triangle) = key
                    .split_once(':')
                    .ok_or_else(|| format!("'{key}' is not PART:TRIANGLE"))?;
                let bad = |_| format!("'{key}' is not understood");
                Ok((part.parse().map_err(bad)?, triangle.parse().map_err(bad)?))
            })
            .collect()
    }

    fn triple(&mut self) -> Result<[f64; 3], String> {
        let values: Vec<f64> = self.list()?;
        <[f64; 3]>::try_from(values).map_err(|_| "three coordinates are needed".to_string())
    }

    fn path(&mut self) -> Result<PathBuf, String> {
        self.text().map(PathBuf::from)
    }

    /// A size region, as [`region_words`] writes it.
    fn region(&mut self) -> Result<SizeRegion, String> {
        let kind = self.text()?;
        let shape = match kind.as_str() {
            "box" => RegionShape::Box {
                min: self.triple()?,
                max: self.triple()?,
            },
            "sphere" => RegionShape::Sphere {
                center: self.triple()?,
                radius: self.value()?,
            },
            "cylinder" => RegionShape::Cylinder {
                from: self.triple()?,
                to: self.triple()?,
                radius: self.value()?,
            },
            _ => return Err(format!("'{kind}' is not box, sphere or cylinder")),
        };
        Ok(SizeRegion {
            shape,
            size: self.value()?,
        })
    }
}

impl std::str::FromStr for Action {
    type Err = String;

    fn from_str(line: &str) -> Result<Self, String> {
        use Action::*;
        let words = words(line)?;
        let (name, rest) = words.split_first().ok_or("the line is empty")?;
        let mut a = Args { words: rest.iter() };
        let action = match name.as_str() {
            "new" => New,
            "open" => Open(a.path()?),
            "import" => Import {
                feature_angle: a.value()?,
                corner_angle: a.value()?,
                files: std::iter::from_fn(|| a.words.next().map(PathBuf::from)).collect(),
            },
            "add-box" => AddShape(Source::Box {
                min: a.triple()?,
                max: a.triple()?,
            }),
            "add-sphere" => AddShape(Source::Sphere {
                center: a.triple()?,
                radius: a.value()?,
                subdivisions: a.or(SPHERE_SUBDIVISIONS)?,
            }),
            "add-uv-sphere" => AddShape(Source::UvSphere {
                center: a.triple()?,
                radius: a.value()?,
                segments: a.value()?,
                rings: a.value()?,
            }),
            "set-uv-sphere" => SetShape(
                a.value()?,
                Source::UvSphere {
                    center: a.triple()?,
                    radius: a.value()?,
                    segments: a.value()?,
                    rings: a.value()?,
                },
            ),
            "set-box" => SetShape(
                a.value()?,
                Source::Box {
                    min: a.triple()?,
                    max: a.triple()?,
                },
            ),
            "set-sphere" => SetShape(
                a.value()?,
                Source::Sphere {
                    center: a.triple()?,
                    radius: a.value()?,
                    subdivisions: a.or(SPHERE_SUBDIVISIONS)?,
                },
            ),
            "set-file" => SetShape(
                a.value()?,
                Source::Imported {
                    id: 0,
                    from: a.path()?,
                },
            ),
            "remove-part" => RemovePart(a.value()?),
            "add-size-region" => AddSizeRegion(a.region()?),
            "set-size-region" => SetSizeRegion(a.value()?, a.region()?),
            "remove-size-region" => RemoveSizeRegion(a.value()?),
            "outer-box" => {
                if a.words
                    .as_slice()
                    .first()
                    .is_some_and(|word| word == "none")
                {
                    a.words.next();
                    SetOuterBox(None)
                } else {
                    SetOuterBox(Some(OuterBox {
                        min: a.triple()?,
                        max: a.triple()?,
                        size: a.value()?,
                    }))
                }
            }
            "restore-part" => RestorePart(a.value()?),
            "rename-part" => RenamePart(a.value()?, a.text()?),
            "part-mesh-size" => PartMeshSize(a.value()?, a.optional()?),
            "part-curved" => PartCurved(a.value()?, a.value()?),
            "patches-curved" => {
                let curved = a.value()?;
                PatchesCurved(a.part_triangles()?, curved)
            }
            "layer-end" => {
                let one = |keys: Vec<(usize, u32)>| match keys[..] {
                    [key] => Ok(key),
                    _ => Err("one PART:NUMBER is wanted".to_string()),
                };
                let corner = one(a.part_triangles()?)?;
                let patch = one(a.part_triangles()?)?;
                let along = match a.text()?.as_str() {
                    "along" => Some(true),
                    "not-along" => Some(false),
                    "auto" => None,
                    other => {
                        return Err(format!(
                            "'{other}' is not how layers end: along, not-along or auto"
                        ));
                    }
                };
                LayerEnd {
                    corner,
                    patch,
                    along,
                }
            }
            "part-visible" => PartVisible(a.value()?, a.value()?),
            "part-opacity" => PartOpacity(a.value()?, a.value()?),
            "part-transform" => PartTransform(
                a.value()?,
                Transform {
                    scale: a.triple()?,
                    rotate: a.triple()?,
                    translate: a.triple()?,
                },
            ),
            "duplicate-part" => DuplicatePart(a.value()?),
            "patch-method" => SetPatchMethod {
                part: a.value()?,
                triangle: a.value()?,
                method: a.value()?,
            },
            "patch-methods" => SetPatchMethods {
                method: a.value()?,
                patches: a.part_triangles()?,
            },
            "patch-layers" => {
                let patches = a.part_triangles()?;
                let first = a.text()?;
                let setting = match first.as_str() {
                    "none" => None,
                    _ => Some(LayerSetting {
                        first_height: first
                            .parse()
                            .map_err(|_| format!("'{first}' is not understood"))?,
                        growth: a.value()?,
                        layers: a.value()?,
                    }),
                };
                PatchLayers(patches, setting)
            }
            "patch-boundary" => {
                let patches = a.part_triangles()?;
                let name = a.text()?;
                PatchBoundary(patches, (name != "none").then_some(name))
            }
            "remove-connected-faces" => RemoveConnectedFaces(a.part_triangles()?),
            "cut" => {
                let axis = a.text()?;
                let axis = ["x", "y", "z"].iter().position(|name| *name == axis);
                let at = a.value()?;
                let keep_above = match a.text()?.as_str() {
                    "above" => true,
                    "below" => false,
                    side => return Err(format!("'{side}' is not above or below")),
                };
                Cut {
                    axis: axis.ok_or("the axis is not x, y or z")?,
                    at,
                    keep_above,
                    within: a.or(0.0)?,
                }
            }
            "knife" | "knife-through" => {
                let through = name == "knife-through";
                let part = a.value()?;
                let eye = three(&a.list::<f64>()?)?;
                let mut pieces: Vec<Vec<Glance>> = Vec::new();
                let mut snap = 0.0;
                while let Ok(word) = a.text() {
                    let unknown = || format!("'{word}' is not understood");
                    if word == "/" {
                        pieces.push(Vec::new());
                        continue;
                    }
                    let numbers = |from: usize| -> Result<Vec<f64>, String> {
                        (word[1..].split(',').skip(from))
                            .map(|x| x.parse().map_err(|_| unknown()))
                            .collect()
                    };
                    let index = |at: usize| -> Result<u32, String> {
                        (word[1..].split(',').nth(at))
                            .and_then(|x| x.parse().ok())
                            .ok_or_else(unknown)
                    };
                    if pieces.is_empty() && word.starts_with('s') {
                        if !through {
                            return Err(format!(
                                "'{word}': a distance to snap within is for knife-through"
                            ));
                        }
                        snap = word[1..].parse().map_err(|_| unknown())?;
                        continue;
                    }
                    let piece = pieces.last_mut().ok_or_else(unknown)?;
                    let place = match word.chars().next() {
                        Some('d') => {
                            piece.push(Glance {
                                direction: three(&numbers(0)?)?,
                                place: None,
                            });
                            continue;
                        }
                        Some('p') => Place::Point(index(0)?),
                        Some('e') => match numbers(2)?[..] {
                            [part] => Place::Edge(index(0)?, index(1)?, part),
                            _ => return Err(unknown()),
                        },
                        Some('f') => Place::Face(index(0)?, three(&numbers(1)?)?),
                        _ => return Err(unknown()),
                    };
                    piece.last_mut().ok_or_else(unknown)?.place = Some(place);
                }
                Knife {
                    part,
                    eye,
                    pieces,
                    through,
                    snap,
                }
            }
            "knife-along" => {
                let part = a.value()?;
                let along = three(&a.list::<f64>()?)?;
                let (mut places, mut snap) = (Vec::new(), 0.0);
                while let Ok(word) = a.text() {
                    let unknown = || format!("'{word}' is not understood");
                    if let Some(distance) = word.strip_prefix('s') {
                        snap = distance.parse().map_err(|_| unknown())?;
                    } else if let Some(point) = word.strip_prefix('p') {
                        places.push(Spot::Point(point.parse().map_err(|_| unknown())?));
                    } else {
                        let numbers: Result<Vec<f64>, _> =
                            word.split(',').map(str::parse).collect();
                        places.push(Spot::At(three(&numbers.map_err(|_| unknown())?)?));
                    }
                }
                KnifeAlong {
                    part,
                    along,
                    places,
                    snap,
                }
            }
            "fill-borders" => {
                let borders = a.text()?;
                if borders == "all" {
                    FillBorders(Vec::new())
                } else {
                    let numbers = borders.split(',').map(str::parse);
                    let numbers: Result<Vec<usize>, _> = numbers.collect();
                    FillBorders(numbers.map_err(|_| format!("'{borders}' is not understood"))?)
                }
            }
            "segment-size" => SegmentSize(a.value()?),
            "ridge-segments" => RidgeSegments(a.list()?, a.value()?),
            "ridge-size" => RidgeSize(a.list()?, a.value()?),
            "ridge-growth" => RidgeGrowth(a.list()?, a.value()?),
            "reset-ridges" => ResetRidges(a.list()?),
            "align-layers" => AlignLayers(a.list()?),
            "lock-ridges" => LockRidges(a.list()?, true),
            "unlock-ridges" => LockRidges(a.list()?, false),
            "link-ridges" => LinkRidges(a.list()?, a.value()?),
            "unlink-ridges" => UnlinkRidges(a.list()?),
            "reverse-ridges" => ReverseRidges(a.list()?),
            "curve-ridges" => CurveRidges(a.list()?, true),
            "straighten-ridges" => CurveRidges(a.list()?, false),
            "name-ridge" => NameRidge(a.value()?, a.text()?),
            "ridge-layers" => {
                let word = a.text()?;
                let sides = word
                    .split(',')
                    .map(|key| {
                        let (ridge, side) = key
                            .split_once(':')
                            .ok_or_else(|| format!("'{key}' is not RIDGE:SIDE"))?;
                        Ok((
                            ridge
                                .parse()
                                .map_err(|_| format!("'{key}' is not understood"))?,
                            side.parse::<RidgeSide>().map_err(|e| e.to_string())?,
                        ))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let first = a.text()?;
                let setting = match first.as_str() {
                    "none" => None,
                    _ => Some(LayerSetting {
                        first_height: first
                            .parse()
                            .map_err(|_| format!("'{first}' is not understood"))?,
                        growth: a.value()?,
                        layers: a.value()?,
                    }),
                };
                RidgeLayers(sides, setting)
            }
            "ridge-fans" => {
                let ridges = a.list()?;
                let parts = a.text()?;
                RidgeFans(
                    ridges,
                    match parts.as_str() {
                        "none" => None,
                        _ => Some(
                            parts
                                .parse()
                                .map_err(|_| format!("'{parts}' is not understood"))?,
                        ),
                    },
                )
            }
            "detect" => Detect {
                feature_angle: a.value()?,
                corner_angle: a.value()?,
            },
            "clear-ridges" => ClearRidges,
            "delete-ridges" => DeleteRidges {
                ridges: a.list()?,
                join_angle: a.value()?,
            },
            "add-ridge" => AddRidge(a.list()?),
            "undo" => Undo,
            "redo" => Redo,
            "generate-surface" => GenerateSurface {
                max_size: a.value()?,
                growth: a.value()?,
                // Logs written before quad-dominant patches have no
                // threshold; the default is what was there then.
                quad_threshold: match a.words.next() {
                    Some(word) => word
                        .parse()
                        .map_err(|_| format!("'{word}' is not understood"))?,
                    None => penguinmesh_core::surface::SurfaceOptions::DEFAULT_QUAD_THRESHOLD,
                },
            },
            "cancel-surface" => CancelSurface,
            "generate-volume" => {
                let max_size = a.optional()?;
                let growth = a.value()?;
                let cubes = match a.words.as_slice().first().map(String::as_str) {
                    Some("cubes-transition-patterns") => Some(Joining::TransitionPatterns),
                    // `cubes` alone: a log from before the way of joining was named.
                    Some("cubes-face-points" | "cubes") => Some(Joining::FacePoints),
                    _ => None,
                };
                if cubes.is_some() {
                    a.words.next();
                }
                // Logs written before the improvement could be set have
                // neither value; the defaults are what was done then.
                use penguinmesh_core::volume::VolumeOptions;
                let (improve_angle, improve_rounds) = match a.words.next() {
                    None => (
                        VolumeOptions::DEFAULT_IMPROVE_ANGLE,
                        VolumeOptions::DEFAULT_IMPROVE_ROUNDS,
                    ),
                    Some(word) => (
                        word.parse()
                            .map_err(|_| format!("'{word}' is not understood"))?,
                        a.value()?,
                    ),
                };
                GenerateVolume {
                    max_size,
                    growth,
                    cubes,
                    improve_angle,
                    improve_rounds,
                }
            }
            "improve-volume" => ImproveVolume {
                angle: a.value()?,
                rounds: a.value()?,
            },
            "cancel-volume" => CancelVolume,
            "save" => Save(a.path()?),
            "export-surface" => ExportSurface(a.path()?),
            "export-volume" => ExportVolume(a.path()?),
            "export-part" => ExportPart(a.value()?, a.path()?),
            other => return Err(format!("'{other}' is not an action")),
        };
        match a.words.next() {
            Some(extra) => Err(format!("'{extra}' is too much")),
            None => Ok(action),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // `docs/mcp-interface.md`, 4.6: every example that is told is read,
    // and begins with the word it is told under.
    #[test]
    fn every_example_that_is_told_is_read() {
        let told = told();
        for kind in &told {
            let action: Action = kind
                .example
                .parse()
                .unwrap_or_else(|e| panic!("{}: {e}", kind.example));
            let word = kind.example.split_whitespace().next().unwrap();
            assert_eq!(word, kind.name);
            // Written again, it begins with the same word.
            assert!(action.to_string().starts_with(kind.name), "{action}");
        }
        let mut names: Vec<&str> = told.iter().map(|kind| kind.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), told.len(), "a word is told twice");
    }

    #[test]
    fn every_action_reads_back_as_it_was_written() {
        use Action::*;
        // Paths are written in full: these are, on every system (on
        // Windows a path is full only with its drive).
        let full = |path: &str| std::path::absolute(path).unwrap();
        let file = || full("/tmp/it's a case/wing.stl");
        let shapes = [
            Source::Box {
                min: [-1.0, 0.1, 1e-9],
                max: [2.0, 2.5, 1.0 / 3.0],
            },
            Source::Sphere {
                center: [0.0, -0.0, 3.5],
                radius: 0.7,
                subdivisions: 3,
            },
            Source::UvSphere {
                center: [1.0, 2.0, -3.5],
                radius: 0.25,
                segments: 12,
                rings: 6,
            },
        ];
        let mut actions = vec![
            New,
            Open(file()),
            Import {
                feature_angle: 30.0,
                corner_angle: 45.5,
                files: vec![file(), full("/tmp/b.obj")],
            },
            RemovePart(2),
            RestorePart(0),
            RenamePart(1, "far field".into()),
            RenamePart(1, "#1".into()),
            PartMeshSize(0, Some(0.1 + 0.2)),
            AddSizeRegion(SizeRegion {
                shape: RegionShape::Box {
                    min: [1.0, -1.0, -0.5],
                    max: [6.0, 1.0, 1.0 / 3.0],
                },
                size: 0.05,
            }),
            SetSizeRegion(
                0,
                SizeRegion {
                    shape: RegionShape::Cylinder {
                        from: [0.0; 3],
                        to: [6.0, 0.0, 0.5],
                        radius: 1.5,
                    },
                    size: 0.1,
                },
            ),
            SetSizeRegion(
                1,
                SizeRegion {
                    shape: RegionShape::Sphere {
                        center: [0.0, 1.0, 2.0],
                        radius: 0.75,
                    },
                    size: 0.02,
                },
            ),
            RemoveSizeRegion(2),
            SetOuterBox(Some(OuterBox {
                min: [-4.0, -4.0, -0.5],
                max: [12.0, 4.0, 1.0 / 3.0],
                size: 0.25,
            })),
            SetOuterBox(None),
            PartMeshSize(0, None),
            PartCurved(1, false),
            PatchesCurved(vec![(0, 4), (1, 74)], true),
            LayerEnd {
                corner: (0, 8),
                patch: (0, 110),
                along: Some(true),
            },
            LayerEnd {
                corner: (1, 3),
                patch: (1, 0),
                along: None,
            },
            PartVisible(0, false),
            PartOpacity(1, 0.35),
            PartTransform(
                1,
                Transform {
                    scale: [-0.001, 0.001, 0.001],
                    rotate: [0.0, 12.5, -90.0],
                    translate: [1.0, 0.0, -2.25],
                },
            ),
            DuplicatePart(2),
            SetPatchMethod {
                part: 1,
                triangle: 74,
                method: penguinmesh_core::surface::PatchMethod::StructuredQuads,
            },
            SetPatchMethod {
                part: 0,
                triangle: 0,
                method: penguinmesh_core::surface::PatchMethod::Triangles,
            },
            SetPatchMethods {
                patches: vec![(0, 4), (1, 74), (1, 110)],
                method: penguinmesh_core::surface::PatchMethod::QuadDominant,
            },
            PatchLayers(
                vec![(0, 4), (1, 74)],
                Some(LayerSetting {
                    first_height: 0.002,
                    growth: 1.2,
                    layers: 8,
                }),
            ),
            PatchLayers(vec![(2, 0)], None),
            PatchBoundary(vec![(0, 4), (1, 74)], Some("inlet".to_string())),
            PatchBoundary(vec![(2, 0)], None),
            RemoveConnectedFaces(vec![(0, 12), (2, 400)]),
            Cut {
                axis: 1,
                at: -0.25,
                keep_above: false,
                within: 0.0,
            },
            Cut {
                axis: 2,
                at: 0.0,
                keep_above: true,
                within: 1e-9,
            },
            Knife {
                part: 1,
                eye: [0.5, -2.0, 3.25],
                pieces: vec![
                    vec![
                        Glance {
                            direction: [0.5, -1.0, 0.25],
                            place: None,
                        },
                        Glance {
                            direction: [0.5, -1.0, 0.125],
                            place: Some(Place::Point(7)),
                        },
                    ],
                    vec![
                        Glance {
                            direction: [0.5, -1.0, 0.125],
                            place: Some(Place::Edge(3, 9, 0.375)),
                        },
                        Glance {
                            direction: [0.25, -1.0, 0.0],
                            place: Some(Place::Face(12, [0.1, -0.2, 1e-3])),
                        },
                    ],
                ],
                through: false,
                snap: 0.0,
            },
            KnifeAlong {
                part: 1,
                along: [0.0, 0.5, -1.0],
                places: vec![Spot::Point(7), Spot::At([0.25, -0.5, 1e-3])],
                snap: 0.0,
            },
            KnifeAlong {
                part: 0,
                along: [0.0, 0.0, 1.0],
                places: vec![
                    Spot::At([0.25, -0.5, 1e-3]),
                    Spot::Point(12),
                    Spot::Point(3),
                ],
                snap: 2e-6,
            },
            Knife {
                part: 0,
                eye: [0.5, -2.0, 3.25],
                pieces: vec![vec![
                    Glance {
                        direction: [0.5, -1.0, 0.25],
                        place: None,
                    },
                    Glance {
                        direction: [0.5, -1.0, 0.125],
                        place: Some(Place::Point(7)),
                    },
                ]],
                through: true,
                snap: 2e-6,
            },
            FillBorders(vec![0, 3]),
            FillBorders(Vec::new()),
            SegmentSize(0.09),
            RidgeSegments(vec![3, 14], 12),
            RidgeSize(vec![7], 0.065),
            RidgeGrowth(vec![7, 8, 9], 2.07),
            ResetRidges(vec![1]),
            LockRidges(vec![0, 2], true),
            LockRidges(vec![0], false),
            CurveRidges(vec![4, 6], false),
            CurveRidges(vec![4], true),
            LinkRidges(vec![3, 5, 9], LinkSame::Segments),
            LinkRidges(vec![3, 5], LinkSame::Size),
            UnlinkRidges(vec![5]),
            ReverseRidges(vec![5, 9]),
            NameRidge(5, "inlet rim".into()),
            NameRidge(5, String::new()),
            RidgeLayers(
                vec![(3, RidgeSide::Left), (12, RidgeSide::Right)],
                Some(LayerSetting {
                    first_height: 0.002,
                    growth: 1.2,
                    layers: 8,
                }),
            ),
            RidgeLayers(vec![(3, RidgeSide::Left)], None),
            RidgeFans(vec![3, 12], Some(6)),
            RidgeFans(vec![3], None),
            AlignLayers(vec![7, 9]),
            Detect {
                feature_angle: 30.0,
                corner_angle: 45.0,
            },
            ClearRidges,
            DeleteRidges {
                ridges: vec![4, 5],
                join_angle: 45.0,
            },
            AddRidge(vec![10, 11, 25]),
            Undo,
            Redo,
            GenerateSurface {
                max_size: 0.01,
                growth: 0.25,
                quad_threshold: 0.6,
            },
            CancelSurface,
            GenerateVolume {
                max_size: None,
                growth: 0.3,
                cubes: None,
                improve_angle: 30.0,
                improve_rounds: 30,
            },
            GenerateVolume {
                max_size: Some(0.5),
                growth: 0.3,
                cubes: Some(Joining::FacePoints),
                improve_angle: 25.5,
                improve_rounds: 0,
            },
            GenerateVolume {
                max_size: None,
                growth: 0.25,
                cubes: Some(Joining::TransitionPatterns),
                improve_angle: 30.0,
                improve_rounds: 30,
            },
            ImproveVolume {
                angle: 20.0,
                rounds: 10,
            },
            CancelVolume,
            Save(file()),
            ExportSurface(file()),
            ExportVolume(file()),
            ExportPart(1, file()),
        ];
        for shape in shapes {
            actions.push(AddShape(shape.clone()));
            actions.push(SetShape(4, shape));
        }
        // Every kind of action is told to who writes lines, but for those
        // that are not taken over the connection for AI clients.
        let told: Vec<&str> = told().iter().map(|kind| kind.name).collect();
        for action in actions {
            let line = action.to_string();
            let word = line.split_whitespace().next().unwrap();
            let refused = penguinmesh_mcp::tools::REFUSED.contains(&word);
            assert!(told.contains(&word) != refused, "{word}");
            assert_eq!(line.parse::<Action>(), Ok(action), "{line}");
        }
    }

    #[test]
    fn logs_from_before_quad_dominant_patches_still_read() {
        assert_eq!(
            "generate-surface 0.01 0.25".parse::<Action>(),
            Ok(Action::GenerateSurface {
                max_size: 0.01,
                growth: 0.25,
                quad_threshold: penguinmesh_core::surface::SurfaceOptions::DEFAULT_QUAD_THRESHOLD,
            })
        );
    }

    #[test]
    fn logs_from_before_the_improvement_was_set_still_read() {
        use penguinmesh_core::volume::VolumeOptions;
        for (line, cubes) in [
            ("generate-volume none 0.25", None),
            ("generate-volume 0.5 0.25 cubes", Some(Joining::FacePoints)),
        ] {
            assert_eq!(
                line.parse::<Action>(),
                Ok(Action::GenerateVolume {
                    max_size: line.contains("0.5").then_some(0.5),
                    growth: 0.25,
                    cubes,
                    improve_angle: VolumeOptions::DEFAULT_IMPROVE_ANGLE,
                    improve_rounds: VolumeOptions::DEFAULT_IMPROVE_ROUNDS,
                })
            );
        }
    }

    #[test]
    fn lines_that_are_not_actions_are_refused() {
        for line in [
            "",
            "fly",
            "undo 3",
            "segment-size",
            "segment-size big",
            "name-ridge 2 'rim",
            "patch-method 0 3 hexagons",
            "generate-volume none 0.25 cubes 30",
            "generate-volume none 0.25 30 30 cubes",
            "improve-volume 30",
        ] {
            assert!(line.parse::<Action>().is_err(), "{line}");
        }
    }
}
