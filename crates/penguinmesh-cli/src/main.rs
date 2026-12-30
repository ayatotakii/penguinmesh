//! `pmesh`: command-line entry to the PenguinMesh core.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use penguinmesh_core::TriMesh;
use penguinmesh_core::bvh::Bvh;
use penguinmesh_core::cap;
use penguinmesh_core::io::vtk::{CellData, VtkEncoding, write_vtk_lines};
use penguinmesh_core::knife::{Beside, Cut};
use penguinmesh_core::link::LinkSame;
use penguinmesh_core::primitive::{SPHERE_SUBDIVISIONS, UV_SPHERE_RINGS, UV_SPHERE_SEGMENTS};
use penguinmesh_core::project::{
    Assembly, CutPart, PartSurface, Project, SURFACE_NAME, Source, is_project_path,
};
use penguinmesh_core::quality::Summary;
use penguinmesh_core::recipe::Recipe;
use penguinmesh_core::region::{RegionShape, SizeRegion};
use penguinmesh_core::report::{SurfaceReport, inspect_surface};
use penguinmesh_core::ridge::{
    EdgeNet, LayerEndInfo, PathCost, RidgeGraph, RidgeOptions, RidgeReport, RidgeSet,
    describe_ridges,
};
use penguinmesh_core::score::{
    Glance, Place, Sight, score_seen, score_through_within, score_within,
};
use penguinmesh_core::spacing::{
    PointsReport, RidgePoints, RidgeRule, describe_points, distribute_points_by,
    distribute_points_keeping,
};
use penguinmesh_core::surface::{
    FLAT_ANGLE_DEG, LayerSetting, PatchMethod, Quads, RidgeSide, SurfaceCheck, SurfaceMesh,
    SurfaceOptions, check_surface, generate_surface, layer_grid, patch_corners, ridge_sides,
    structured_grid_obstacles,
};
use penguinmesh_core::topology::connected_faces;
use penguinmesh_core::transform::Transform;
use penguinmesh_core::volume::{
    Joining, OuterBox, VolumeCheck, VolumeOptions, check_volume_with_layers, fill_layers,
    improve_volume, make_layers_in,
};
use penguinmesh_core::words::{self, count, numbered};

#[derive(Parser)]
#[command(name = "pmesh", version, about = "PenguinMesh command-line interface")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a surface: size, connectivity defects and triangle quality.
    Info {
        /// Surface file (.stl, .obj, .vtk or .vtp), or project file
        /// (.pmesh.json) for all its parts together.
        file: PathBuf,
        /// Edges whose neighboring normals differ by more than this many
        /// degrees are counted as feature edges.
        #[arg(long, default_value_t = 30.0, value_name = "DEGREES")]
        feature_angle: f64,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Extract ridges: the feature lines of a surface, the corners where they
    /// end and the patches they enclose.
    Ridges {
        /// Surface file, whose ridges are detected, or project file
        /// (.pmesh.json), whose parts and ridges are used.
        file: PathBuf,
        /// An edge is a feature edge when the normals of its two triangles
        /// differ by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().feature_angle_deg, value_name = "DEGREES")]
        feature_angle: f64,
        /// A ridge is split where its direction turns by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        corner_angle: f64,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
        /// Also write the ridges as lines to this .vtk file, for ParaView.
        #[arg(long, value_name = "FILE")]
        vtk: Option<PathBuf>,
    },
    /// Place grid points on the ridges: divide every ridge into segments of
    /// a target size, or as the project says for single ridges.
    Points {
        /// Surface file, whose ridges are detected, or project file
        /// (.pmesh.json), whose parts and ridges are used.
        file: PathBuf,
        /// Target length of a segment. Needed unless the project has one;
        /// replaces the project's if both are given.
        #[arg(long, value_name = "LENGTH")]
        size: Option<f64>,
        /// An edge is a feature edge when the normals of its two triangles
        /// differ by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().feature_angle_deg, value_name = "DEGREES")]
        feature_angle: f64,
        /// A ridge is split where its direction turns by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        corner_angle: f64,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
        /// Also write the grid points, joined by lines, to this .vtk file, for ParaView.
        #[arg(long, value_name = "FILE")]
        vtk: Option<PathBuf>,
    },
    /// Generate a surface mesh: triangles of the target size that keep the
    /// grid points on the ridges, or structured grids of quadrilaterals or
    /// mostly quadrilaterals (quad-dominant) on the patches of a project
    /// set so, and a report of its quality.
    Surface {
        /// Surface file, whose ridges are detected, or project file
        /// (.pmesh.json), whose parts and ridges are used.
        file: PathBuf,
        /// Target length of a grid segment on the ridges. Needed unless
        /// the project has one; replaces the project's if both are given.
        #[arg(long, value_name = "LENGTH")]
        size: Option<f64>,
        /// Largest edge length inside the patches of parts without a mesh
        /// size of their own. Default: the project's, or the segment size.
        #[arg(long, value_name = "LENGTH")]
        max_size: Option<f64>,
        /// How fast the edge length may grow away from the ridges: the
        /// increase in length per unit of distance. Default: the project's,
        /// or 0.25.
        #[arg(long, value_name = "RATE")]
        growth: Option<f64>,
        /// Rounds of improvement that follow once the edge lengths have
        /// settled.
        #[arg(long, default_value_t = SurfaceOptions::DEFAULT_ITERATIONS, value_name = "COUNT")]
        iterations: u32,
        /// Rounds of smoothing of the structured grids of quadrilaterals.
        #[arg(long, default_value_t = 0, value_name = "COUNT")]
        quad_smoothing: u32,
        /// The least angle quality of a quadrilateral in quad-dominant
        /// patches, from 0 to 1: a pair of triangles is merged only if
        /// none of the angles of the quadrilateral is further from a right
        /// angle than (1 - this) times 90 degrees; 0.5 allows 45 to 135
        /// degrees. Default: the project's, or 0.5.
        #[arg(long, value_name = "QUALITY")]
        quad_threshold: Option<f64>,
        /// Rounds of smoothing of quad-dominant patches.
        #[arg(long, default_value_t = SurfaceOptions::DEFAULT_DOMINANT_SMOOTHING, value_name = "COUNT")]
        dominant_smoothing: u32,
        /// Threads to use; 0 uses every processor. The result is the same
        /// whatever the number.
        #[arg(long, default_value_t = 0, value_name = "COUNT")]
        threads: usize,
        /// An edge is a feature edge when the normals of its two triangles
        /// differ by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().feature_angle_deg, value_name = "DEGREES")]
        feature_angle: f64,
        /// A ridge is split where its direction turns by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        corner_angle: f64,
        /// Write the mesh to this file (.vtk with quality and patch as
        /// cell data, .obj with the quadrilaterals as faces of four
        /// points, or .stl, where they are two triangles each).
        #[arg(long, short, value_name = "FILE")]
        output: Option<PathBuf>,
        /// Write .vtk as text instead of binary.
        #[arg(long)]
        ascii: bool,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Generate a volume mesh: tetrahedra that fill the region enclosed by
    /// a surface mesh, with a pyramid on every quadrilateral of it, and a
    /// report of its properties. The faces of the surface mesh stay as
    /// they are. On the patches of a project that have layers (`pmesh
    /// project patch-layers`), layers of prisms and hexahedra are made
    /// first, and the rest is filled from their outer faces.
    Volume {
        /// Closed surface mesh (such as a .vtk written by `pmesh surface`),
        /// or project file (.pmesh.json), whose surface mesh is made first,
        /// from its settings.
        file: PathBuf,
        /// Largest edge length inside. Default: the project's, or the
        /// largest spacing of the surface mesh.
        #[arg(long, value_name = "LENGTH")]
        max_size: Option<f64>,
        /// How fast the edge length may grow away from the surface: the
        /// increase in length per unit of distance. Default: the project's,
        /// or 0.25.
        #[arg(long, value_name = "RATE")]
        growth: Option<f64>,
        /// Make the inside of cubes of several sizes, along the axes, and
        /// fill only what is left between them and the surface with
        /// tetrahedra. The sides of the cubes differ by factors of two: a
        /// cube has the longest side that is nowhere in it above 1.41
        /// times the target edge length. Where two sizes meet, the larger
        /// cubes are divided, so that all cells fit (see `--joining`).
        /// A project can have this set (`pmesh project set
        /// --volume-cubes`).
        #[arg(long)]
        cubes: bool,
        /// With `--cubes`, how the cubes beside smaller ones are divided
        /// so that all cells fit. `transition-patterns`: by those of
        /// González and Lobos, into tetrahedra, pyramids, prisms and
        /// hexahedra with angles between their faces from 12.6 to 157.8
        /// degrees. `face-points`: with points on their faces, into
        /// pyramids and tetrahedra with angles from 45 to 120 degrees;
        /// these are more cells, and cubes that touch smaller ones at a
        /// corner alone are divided too. Default: the project's, or
        /// transition-patterns.
        #[arg(long, value_name = "transition-patterns|face-points")]
        joining: Option<Joining>,
        /// Add no points inside: join the points of the surface alone.
        #[arg(long)]
        no_points: bool,
        /// Leave out the improvement of quality that follows the points.
        #[arg(long)]
        no_improve: bool,
        /// The quality improvement treats the tetrahedra with a dihedral
        /// angle below this many degrees, or above 180 less it; those
        /// better than this are left as they are. Lower is faster.
        /// Default: the project's, or 30.
        #[arg(long, value_name = "DEGREES")]
        improve_angle: Option<f64>,
        /// The most rounds of the quality improvement over those
        /// tetrahedra. More rounds take longer and can make the worst
        /// better. Default: the project's, or 30.
        #[arg(long, value_name = "COUNT")]
        improve_rounds: Option<usize>,
        /// Threads to use; 0 uses every processor. The result is the same
        /// whatever the number.
        #[arg(long, default_value_t = 0, value_name = "COUNT")]
        threads: usize,
        /// Write the mesh to this file; the format follows the extension.
        /// .vtk: with the role and the scaled Jacobian of every cell, the
        /// least and greatest angle between faces (not with prisms or
        /// hexahedra of layers) and, in a mesh of tetrahedra and pyramids
        /// alone, the mean ratio and the depth of the region, as cell
        /// data. .su2: the native format of SU2, with a marker for every
        /// part of the boundary, named as --boundary names its groups.
        #[arg(long, short, value_name = "FILE")]
        output: Option<PathBuf>,
        /// Write the boundary of the mesh to this .obj file, with a group
        /// for every part of it: the faces on a patch are named as the
        /// patch is (`pmesh project patch-boundary`), or else by its part
        /// ("surface" for a surface file), those on the faces of the
        /// outer box xmin, xmax, ymin, ymax, zmin and zmax.
        /// A character of a name that is not a letter, a digit, "_", "-"
        /// or "." is written as "_". The faces go around counterclockwise
        /// as seen from outside the mesh.
        #[arg(long, value_name = "FILE")]
        boundary: Option<PathBuf>,
        /// Write the mesh into this folder of a case of OpenFOAM: the
        /// files points, faces, owner, neighbour and boundary in
        /// constant/polyMesh of it, which is made if it is not there. The
        /// boundary is in patches named as `--boundary` names its groups,
        /// each of the type `patch`. Can be given together with `-o`.
        #[arg(long, value_name = "CASE")]
        openfoam: Option<PathBuf>,
        /// Write .vtk as text instead of binary.
        #[arg(long)]
        ascii: bool,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Apply the quality improvement again to a volume mesh written by
    /// `pmesh volume` or the window (.vtk): up to so many rounds over the
    /// tetrahedra with a dihedral angle below the angle, or above 180 less
    /// it. Only the tetrahedra filled in and the apexes of pyramids change;
    /// the surface, the layers and a core of cubes stay as they are. The
    /// target sizes are those the mesh was made with: give the project it
    /// was made from, or the same --max-size and --growth as to `pmesh
    /// volume`. A file written before the roles of cells were written is
    /// refused: make the volume mesh again.
    Improve {
        /// Volume mesh (.vtk).
        file: PathBuf,
        /// Project file the mesh was made from, for its sizes and its
        /// settings of the improvement.
        #[arg(long, value_name = "PROJECT")]
        project: Option<PathBuf>,
        /// Largest edge length inside, as given to `pmesh volume`.
        /// Default: the project's, or the largest spacing of the border of
        /// the tetrahedra.
        #[arg(long, value_name = "LENGTH")]
        max_size: Option<f64>,
        /// How fast the edge length may grow away from the surface, as
        /// given to `pmesh volume`. Default: the project's, or 0.25.
        #[arg(long, value_name = "RATE")]
        growth: Option<f64>,
        /// The quality improvement treats the tetrahedra with a dihedral
        /// angle below this many degrees, or above 180 less it; those
        /// better than this are left as they are. Lower is faster.
        /// Default: the project's, or 30.
        #[arg(long, value_name = "DEGREES")]
        improve_angle: Option<f64>,
        /// The most rounds of the quality improvement over those
        /// tetrahedra. More rounds take longer and can make the worst
        /// better. Default: the project's, or 30.
        #[arg(long, value_name = "COUNT")]
        improve_rounds: Option<usize>,
        /// Threads to use; 0 uses every processor. The result is the same
        /// whatever the number.
        #[arg(long, default_value_t = 0, value_name = "COUNT")]
        threads: usize,
        /// Write the improved mesh to this .vtk file.
        #[arg(long, short, value_name = "FILE")]
        output: Option<PathBuf>,
        /// Write .vtk as text instead of binary.
        #[arg(long)]
        ascii: bool,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Make the layers of the volume mesh alone: the prisms and hexahedra
    /// on the patches of a project that have layers (`pmesh project
    /// patch-layers`), without filling the rest of the region, and a
    /// report of them. Where the layers cannot be made as they are set,
    /// the report tells why, and `pmesh volume` does not fill the rest.
    Layers {
        /// Project file (.pmesh.json). Its surface mesh is made first,
        /// from its settings.
        file: PathBuf,
        /// Write the prisms and hexahedra to this .vtk file, with their
        /// scaled Jacobian as cell data.
        #[arg(long, short, value_name = "FILE")]
        output: Option<PathBuf>,
        /// Write .vtk as text instead of binary.
        #[arg(long)]
        ascii: bool,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Change a project file (.pmesh.json): its parts, their ridges and
    /// how the ridges are divided. The window reads and writes the same file.
    Project {
        #[command(subcommand)]
        action: ProjectAction,
    },
    /// Convert a surface. The output format follows the extension:
    /// .vtk (with triangle quality as cell data), .obj or .stl (binary).
    Convert {
        /// Surface file (.stl, .obj, .vtk or .vtp).
        input: PathBuf,
        /// Output file (.vtk, .obj or .stl).
        output: PathBuf,
        /// Write .vtk as text instead of binary.
        #[arg(long)]
        ascii: bool,
    },
}

#[derive(Subcommand)]
enum ProjectAction {
    /// Write a project without parts.
    New {
        /// Project file to write (.pmesh.json); it must not exist yet.
        project: PathBuf,
    },
    /// Add surface files as parts, without ridges: `pmesh project detect`
    /// finds them. The project is created if it does not exist.
    Import {
        /// Project file to change (.pmesh.json).
        project: PathBuf,
        /// Files to import (.stl, .obj, .vtk or .vtp); a volume mesh
        /// (.vtk) gives its surface. They are read once: the project
        /// keeps the surfaces in its geometry file (.pmesh.geom next to
        /// it).
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Name of the part, when one file is given. Default: the file name.
        #[arg(long)]
        name: Option<String>,
        /// Take the ridges from this recipe, as saved for the surface by
        /// earlier versions. One file only.
        #[arg(long, value_name = "FILE")]
        recipe: Option<PathBuf>,
    },
    /// Add a box between two opposite corners, for example as the outer
    /// boundary of the region to mesh. Its edges become ridges.
    AddBox {
        /// Project file to change; it is created if it does not exist.
        project: PathBuf,
        /// Corner with the smallest coordinates.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            required = true,
            allow_hyphen_values = true
        )]
        min: Vec<f64>,
        /// Corner with the largest coordinates.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            required = true,
            allow_hyphen_values = true
        )]
        max: Vec<f64>,
        /// Name of the part. Default: box.
        #[arg(long)]
        name: Option<String>,
        /// Target edge length on the part, instead of the sizes of the
        /// project: an outer boundary is usually much coarser than the body.
        /// Default: a fifteenth of its largest side.
        #[arg(long, value_name = "LENGTH")]
        mesh_size: Option<f64>,
    },
    /// Add a UV sphere: meridians around the z axis and bands from pole to
    /// pole, as lines of longitude and latitude at equal angles. The bands
    /// at the poles are triangles, the others quadrilaterals as two
    /// triangles each. It has no ridges.
    AddUvSphere {
        /// Project file to change; it is created if it does not exist.
        project: PathBuf,
        /// Center of the sphere.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            required = true,
            allow_hyphen_values = true
        )]
        center: Vec<f64>,
        #[arg(long, value_name = "LENGTH")]
        radius: f64,
        /// Meridians around the z axis, 3 at least.
        #[arg(long, value_name = "COUNT", default_value_t = UV_SPHERE_SEGMENTS)]
        segments: u32,
        /// Bands from pole to pole, 2 at least.
        #[arg(long, value_name = "COUNT", default_value_t = UV_SPHERE_RINGS)]
        rings: u32,
        /// Name of the part. Default: uv_sphere.
        #[arg(long)]
        name: Option<String>,
        /// Target edge length on the part, instead of the sizes of the
        /// project. Default: a fifteenth of its diameter.
        #[arg(long, value_name = "LENGTH")]
        mesh_size: Option<f64>,
    },
    /// Add a sphere, for example as the outer boundary of the region to
    /// mesh. It has no ridges.
    AddSphere {
        /// Project file to change; it is created if it does not exist.
        project: PathBuf,
        /// Center of the sphere.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            required = true,
            allow_hyphen_values = true
        )]
        center: Vec<f64>,
        #[arg(long, value_name = "LENGTH")]
        radius: f64,
        /// How often the triangles of the icosahedron it starts from are
        /// split into four: the sphere has 20 * 4^N triangles (5: 20480,
        /// 7 at most).
        #[arg(long, value_name = "N", default_value_t = SPHERE_SUBDIVISIONS)]
        subdivisions: u32,
        /// Name of the part. Default: sphere.
        #[arg(long)]
        name: Option<String>,
        /// Target edge length on the part, instead of the sizes of the
        /// project: an outer boundary is usually much coarser than the body.
        /// Default: a fifteenth of its diameter.
        #[arg(long, value_name = "LENGTH")]
        mesh_size: Option<f64>,
    },
    /// List the parts.
    List {
        /// Project file (.pmesh.json).
        project: PathBuf,
        /// Print the list as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Give a part another name.
    Rename {
        /// Project file to change.
        project: PathBuf,
        /// Name or number of the part, as listed by `pmesh project list`.
        part: String,
        /// The new name.
        name: String,
    },
    /// Draw parts again in the window.
    Show {
        /// Project file to change.
        project: PathBuf,
        /// Names or numbers of the parts.
        #[arg(required = true)]
        parts: Vec<String>,
        /// Draw them see-through: 1 hides what lies behind, smaller values
        /// let it show through.
        #[arg(long, value_name = "0-1")]
        opacity: Option<f64>,
    },
    /// Stop drawing parts in the window. Hidden parts are meshed all the same.
    Hide {
        /// Project file to change.
        project: PathBuf,
        /// Names or numbers of the parts.
        #[arg(required = true)]
        parts: Vec<String>,
    },
    /// Move, turn, scale or mirror parts. The surface files stay as they
    /// are: the project keeps the transform and applies it whenever the
    /// parts are read. It scales, then turns about the x, y and z axes in
    /// this order, then moves; scaling and turning are about the origin.
    /// Only what is given changes. Ridges and patch settings stay; mesh
    /// sizes are not scaled.
    Transform {
        /// Project file to change.
        project: PathBuf,
        /// Names or numbers of the parts.
        #[arg(required = true)]
        parts: Vec<String>,
        /// Factor along x, y and z, or one factor for all three. A
        /// negative factor mirrors along that axis.
        #[arg(
            long,
            value_name = "S|SX,SY,SZ",
            value_delimiter = ',',
            allow_hyphen_values = true,
            conflicts_with = "reset"
        )]
        scale: Vec<f64>,
        /// Angles in degrees about the x, y and z axes.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            allow_hyphen_values = true,
            conflicts_with = "reset"
        )]
        rotate: Vec<f64>,
        /// How far to move along x, y and z.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            allow_hyphen_values = true,
            conflicts_with = "reset"
        )]
        translate: Vec<f64>,
        /// Put the parts back where their sources have them.
        #[arg(long)]
        reset: bool,
    },
    /// Add a copy of a part, with its ridges, patch settings, sizes and
    /// transform, at the same place. Move it with `pmesh project transform`.
    Duplicate {
        /// Project file to change.
        project: PathBuf,
        /// Name or number of the part to copy.
        part: String,
        /// Name of the copy. Default: the name with the first free number.
        #[arg(long)]
        name: Option<String>,
    },
    /// Add a size region that is a box along the axes: the volume mesh is
    /// made with edges of at most the size in it, and of the size plus the
    /// growth of the volume mesh times the distance from it outside. A
    /// size region is no part: it has no faces in the mesh and no ridges,
    /// and the surface mesh is as without it.
    AddSizeBox {
        /// Project file to change.
        project: PathBuf,
        /// Corner with the smallest coordinates.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            required = true,
            allow_hyphen_values = true
        )]
        min: Vec<f64>,
        /// Corner with the largest coordinates.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            required = true,
            allow_hyphen_values = true
        )]
        max: Vec<f64>,
        /// Target edge length in the region.
        #[arg(long, value_name = "LENGTH")]
        size: f64,
    },
    /// Add a size region that is a sphere (see `add-size-box`).
    AddSizeSphere {
        /// Project file to change.
        project: PathBuf,
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            required = true,
            allow_hyphen_values = true
        )]
        center: Vec<f64>,
        #[arg(long, value_name = "LENGTH")]
        radius: f64,
        /// Target edge length in the region.
        #[arg(long, value_name = "LENGTH")]
        size: f64,
    },
    /// Add a size region that is a cylinder about the line from one point
    /// to another (see `add-size-box`).
    AddSizeCylinder {
        /// Project file to change.
        project: PathBuf,
        /// One end of its axis.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            required = true,
            allow_hyphen_values = true
        )]
        from: Vec<f64>,
        /// The other end of its axis.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            required = true,
            allow_hyphen_values = true
        )]
        to: Vec<f64>,
        #[arg(long, value_name = "LENGTH")]
        radius: f64,
        /// Target edge length in the region.
        #[arg(long, value_name = "LENGTH")]
        size: f64,
    },
    /// Set the outer box of the volume mesh: with cubes inside, the mesh
    /// ends at a box that the cubes themselves fill, with their faces as
    /// its boundary, in place of a part about the others. The parts lie in
    /// it, and what is outside them is filled. A part that was cut at a
    /// face of the box (`pmesh project cut`), as at a plane of symmetry,
    /// reaches the box there and stays open: the box closes it, the
    /// layers of the volume mesh end on the face, and the cubes lie on it
    /// beside the part. Elsewhere the parts stay away from the faces of
    /// the box, and a part cut at two faces that meet is not filled yet.
    /// No surface mesh is made on the box. Its largest cubes have the size
    /// given, and its far corner is where a whole number of them ends:
    /// where it is given, if that is one. The cubes are smaller towards
    /// the parts, as the growth of the volume mesh lets them.
    OuterBox {
        /// Project file to change.
        project: PathBuf,
        /// Corner with the smallest coordinates.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            allow_hyphen_values = true,
            required_unless_present = "none"
        )]
        min: Vec<f64>,
        /// Corner with the largest coordinates.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            allow_hyphen_values = true,
            required_unless_present = "none"
        )]
        max: Vec<f64>,
        /// The side of the largest cubes.
        #[arg(long, value_name = "LENGTH", required_unless_present = "none")]
        size: Option<f64>,
        /// Take the outer box away.
        #[arg(long, conflicts_with_all = ["min", "max", "size"])]
        none: bool,
    },
    /// Remove a size region, by its number as `pmesh project list` gives
    /// it. Those after it are numbered again.
    RemoveSizeRegion {
        /// Project file to change.
        project: PathBuf,
        #[arg(long, value_name = "NUMBER")]
        region: usize,
    },
    /// Remove parts, with their ridges.
    Remove {
        /// Project file to change.
        project: PathBuf,
        /// Names or numbers of the parts.
        #[arg(required = true)]
        parts: Vec<String>,
    },
    /// Read imported parts again from the files they came from, in place
    /// of the surfaces the project keeps: what was cut off, removed or
    /// turned over is back. The parts are as when they were imported,
    /// without ridges and without settings of patches; names, sizes and
    /// transforms stay. A part whose file is not there any more, or that
    /// was not read from a file, is refused, and nothing is changed.
    Restore {
        /// Project file to change.
        project: PathBuf,
        /// Names or numbers of the parts.
        #[arg(required = true)]
        parts: Vec<String>,
    },
    /// Remove faces from imported parts. The points and triangles left are
    /// numbered again; ridges whose edges are all left stay, with their
    /// settings, and the others go.
    RemoveFaces {
        /// Project file to change.
        project: PathBuf,
        /// Remove the connected faces that hold these triangles, each as
        /// PART:TRIANGLE, a triangle of the part's own surface: every face
        /// that can be reached from it across shared edges.
        #[arg(
            long,
            value_name = "PART:TRIANGLE",
            value_delimiter = ',',
            required = true
        )]
        connected: Vec<String>,
    },
    /// Cut parts at a plane across an axis and leave what lies on one side
    /// of it, for example to mesh half of a shape that is the same on both
    /// sides. The border the cut leaves lies in the plane exactly;
    /// `pmesh project fill` closes it. A part that is cut is kept as it is
    /// placed, without its transform, and a box or sphere as a surface;
    /// ridges are left as far as their edges are. A part with nothing on
    /// the side that stays is removed. A point is on a side of the plane
    /// or in it as its coordinate compares with that of the plane, without
    /// a tolerance: points that lie beside the plane by the rounding of a
    /// file belong on it and are moved onto it with `--snap`. How near the
    /// nearest point beside the plane lies is printed. A cut that would
    /// leave triangles without area, or make points that the coordinates
    /// cannot tell from points beside the plane, is refused.
    Cut {
        /// Project file to change.
        project: PathBuf,
        /// The axis the plane lies across: x, y or z.
        #[arg(long, value_parser = parse_axis)]
        axis: usize,
        /// The coordinate of the plane along the axis.
        #[arg(
            long,
            value_name = "COORDINATE",
            default_value_t = 0.0,
            allow_negative_numbers = true
        )]
        at: f64,
        /// The side that stays: `above` the plane, where the coordinate is
        /// larger, or `below` it.
        #[arg(long, value_enum)]
        keep: Side,
        /// Move the points that lie this far from the plane or nearer onto
        /// it, straight across, before the cut is made: on both sides of
        /// it. Default: no point is moved.
        #[arg(long, value_name = "DISTANCE", default_value_t = 0.0)]
        snap: f64,
        /// Parts to cut, by name or number. Default: all.
        #[arg(long, value_name = "PARTS", value_delimiter = ',')]
        part: Vec<String>,
    },
    /// Score a line into the surface of a part: the triangles along it are
    /// split, so that the part gets points on the line, joined by edges,
    /// for ridges to run through where the surface had no points. Nothing
    /// is taken away and the shape stays as it is. With `--from`, the
    /// line is drawn over the part as it is seen from that position,
    /// straight from each place to the next: the places may lie beside
    /// the part, and the line is scored wherever the part is seen under
    /// it, out to its border or to where it turns away. With
    /// `--cut-through` as well, the line is scored into all of the part
    /// under it: into the faces behind those that are seen too, so that a
    /// line across a body goes all around it. With `--along`,
    /// the places are on the part, and between two of them the line
    /// follows the surface in the plane through both that holds the
    /// direction. The numbers of the points along the line are printed,
    /// as `pmesh project add-ridge --shortest --through` takes them; a
    /// line that is scored in several, where it leaves the part and comes
    /// back or goes around it, is printed as several, and one that is
    /// closed ends at the point it starts at. A part that is
    /// scored is kept as it is placed, without its transform, and a box or
    /// sphere as a surface; its points keep their numbers, and its ridges
    /// and the settings of its patches stay.
    Knife {
        /// Project file to change.
        project: PathBuf,
        /// Name or number of the part.
        #[arg(long)]
        part: String,
        /// A place the line goes through; given once for every place, in
        /// order, twice at least. The number of a point of the part, or a
        /// position X,Y,Z where the part is placed. With `--along`, a
        /// position is put on the nearest place of the surface (a point
        /// or an edge of it, if that is nearest).
        #[arg(
            long,
            value_name = "PLACE",
            required = true,
            allow_hyphen_values = true
        )]
        through: Vec<String>,
        /// The position the line is seen from.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            allow_hyphen_values = true,
            conflicts_with = "along",
            required_unless_present = "along"
        )]
        from: Vec<f64>,
        /// The direction the line is seen along, instead of `--from`.
        #[arg(
            long,
            value_name = "X,Y,Z",
            value_delimiter = ',',
            allow_hyphen_values = true
        )]
        along: Vec<f64>,
        /// With `--from`: how many looks are taken along each straight
        /// piece of the line to tell where the part is seen under it.
        #[arg(long, value_name = "COUNT", default_value_t = 200)]
        steps: usize,
        /// With `--from`: score the line into all of the part under it,
        /// behind what is seen as well.
        #[arg(long)]
        cut_through: bool,
        /// A point of the part closer to the line than this is taken to be
        /// on it: the line goes through the point, and a place closer to a
        /// point than this is that point. Without it, a line that passes a
        /// point closely leaves triangles almost without area between the
        /// two. With `--along`, or with `--from` and `--cut-through`.
        #[arg(long, value_name = "DISTANCE", default_value_t = 0.0)]
        snap: f64,
    },
    /// List the borders of the surface of all parts: the edges with one
    /// triangle that hang together, as around a hole. Parts whose borders
    /// lie on each other are joined there, which leaves no border.
    Borders {
        /// Project file to read.
        project: PathBuf,
        /// Print the list as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Close borders with faces, added as a part that is joined to the
    /// parts it closes. Only borders that lie in a plane across an axis can
    /// be closed, as `pmesh project cut` leaves them. The borders in one
    /// plane are closed together: a border inside another stays a hole in
    /// the face. No points are added.
    Fill {
        /// Project file to change.
        project: PathBuf,
        /// Borders to close, by their numbers as `pmesh project borders`
        /// lists them. Default: all that lie in a plane across an axis.
        #[arg(long, value_name = "BORDERS", value_delimiter = ',')]
        border: Vec<usize>,
        /// Name of the new part. Default: cap.
        #[arg(long)]
        name: Option<String>,
    },
    /// Write a part to a file: .vtk (with triangle quality as cell data),
    /// .obj or .stl. (A generated mesh is written with `-o` when it is made.)
    Export {
        /// Project file (.pmesh.json).
        project: PathBuf,
        /// Output file (.vtk, .obj or .stl).
        output: PathBuf,
        /// Name or number of the part to write.
        #[arg(long)]
        part: String,
        /// Write .vtk as text instead of binary.
        #[arg(long)]
        ascii: bool,
    },
    /// Replace the ridges of parts with those found by automatic detection.
    Detect {
        /// Project file to change.
        project: PathBuf,
        /// Names or numbers of the parts. Default: every part.
        #[arg(long, value_name = "PARTS", value_delimiter = ',')]
        part: Vec<String>,
        /// An edge is a feature edge when the normals of its two triangles
        /// differ by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().feature_angle_deg, value_name = "DEGREES")]
        feature_angle: f64,
        /// A ridge is split where its direction turns by more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        corner_angle: f64,
    },
    /// Add a ridge through points of a part. Points that are not neighbors
    /// are joined by a path along mesh edges that keeps to the creases of
    /// the surface, as the draw tool of the window does. A ridge that the
    /// new one splits keeps its segments: its pieces are divided as those
    /// stretches of it were. Where the new ridge ends at ridges with a
    /// division of their own, it gets segments as long as theirs there.
    AddRidge {
        /// Project file to change.
        project: PathBuf,
        /// Name or number of the part.
        #[arg(long)]
        part: String,
        /// Indices of the points of the part to pass, in order.
        #[arg(
            long,
            value_name = "POINTS",
            value_delimiter = ',',
            required_unless_present = "along",
            conflicts_with = "along"
        )]
        through: Vec<u32>,
        /// Join the points by the shortest path along mesh edges instead,
        /// whatever the creases.
        #[arg(long, conflicts_with = "along")]
        shortest: bool,
        /// Instead of --through: the two points of a mesh edge of the part.
        /// The line runs on from the edge both ways, along the edge that
        /// turns least, until it meets a ridge or itself, or every edge on
        /// turns by more than the corner angle (45 degrees); it keeps to
        /// the creases it meets (edges folded by 30 degrees or more, and
        /// the border).
        #[arg(long, value_name = "A,B", value_delimiter = ',', num_args = 1)]
        along: Vec<u32>,
        /// With --along, go as straight as the edges allow, whatever the
        /// creases.
        #[arg(long, requires = "along")]
        straight: bool,
    },
    /// Remove ridges, given by number or name as listed by `pmesh ridges`.
    RemoveRidge {
        /// Project file to change.
        project: PathBuf,
        /// Numbers or names of the ridges to remove.
        #[arg(long, value_name = "RIDGES", value_delimiter = ',', required = true)]
        ridge: Vec<String>,
        /// Ridges left meeting end to end are joined if the line through
        /// the point turns by no more than this many degrees.
        #[arg(long, default_value_t = RidgeOptions::default().corner_angle_deg, value_name = "DEGREES")]
        join_angle: f64,
    },
    /// Link ridges, so that they are divided alike: from now on they have
    /// the same number of segments (`--same segments`), or segments of
    /// the same length, so that longer ridges have more of them (`--same
    /// size`). A change to the division of one of them is a change to all,
    /// and `pmesh project set --ridge` takes any of them. The links they
    /// are in become one with the link of the first ridge given, and take
    /// its division. With the same number, ridges without one set get
    /// the mean of the numbers they would have each; with the same size,
    /// the least of their target lengths unless one is set. A ridge whose
    /// line from start to end makes an obtuse angle with that of the first
    /// runs the other way, and its segments grow the other way (see
    /// `pmesh project reverse`); the other ridges of its link keep the way
    /// they run with respect to it. A locked ridge can only be the first,
    /// or in the link of the first.
    Link {
        /// Project file to change.
        project: PathBuf,
        /// Numbers or names of the ridges, two or more.
        #[arg(long, value_name = "RIDGES", value_delimiter = ',', required = true)]
        ridge: Vec<String>,
        /// What they have the same: segments or size.
        #[arg(long, value_name = "segments|size")]
        same: LinkSame,
    },
    /// Take ridges out of their links. They keep their division as it is.
    Unlink {
        /// Project file to change.
        project: PathBuf,
        /// Numbers or names of the ridges.
        #[arg(long, value_name = "RIDGES", value_delimiter = ',', required = true)]
        ridge: Vec<String>,
    },
    /// Let ridges grow the other way, each alone: the length of the last
    /// segment divided by the first becomes its inverse. A linked ridge
    /// runs the other way in its link from now on, and the ridges linked to
    /// it stay as they are; to reverse a whole link, give all its ridges.
    /// Locked ridges stay as they are.
    Reverse {
        /// Project file to change.
        project: PathBuf,
        /// Numbers or names of the ridges.
        #[arg(long, value_name = "RIDGES", value_delimiter = ',', required = true)]
        ridge: Vec<String>,
    },
    /// Give a ridge a name to refer to it by, or take the name away.
    /// A ridge keeps its number either way.
    NameRidge {
        /// Project file to change.
        project: PathBuf,
        /// Number or current name of the ridge.
        #[arg(long, value_name = "RIDGE")]
        ridge: String,
        /// The new name.
        #[arg(long, value_name = "NAME", required_unless_present = "clear")]
        name: Option<String>,
        /// Take the name away.
        #[arg(long, conflicts_with = "name")]
        clear: bool,
    },
    /// Set layers along ridges: rows of thin quadrilaterals on the patch
    /// beside a ridge, which grow in height away from it. The rest of the
    /// patch is meshed as before, outside the layers. Where layers do not
    /// fit, fewer are made, and `pmesh surface` tells where. On a patch made
    /// as a structured grid, the rest of the patch outside the layers is
    /// made as a structured grid; a grid cannot have fewer layers in
    /// places, so layers that do not fit there are refused.
    Layers {
        /// Project file to change.
        project: PathBuf,
        /// Numbers or names of the ridges.
        #[arg(value_delimiter = ',', required = true)]
        ridges: Vec<String>,
        /// The side of the ridges: left or right, as seen walking along a
        /// ridge from its start on the outside of the surface (`pmesh
        /// ridges` lists the patch on each side), or both.
        #[arg(long, value_name = "SIDE", default_value = "both")]
        side: String,
        /// Height of the first layer, next to the ridge.
        #[arg(long, value_name = "HEIGHT", required_unless_present = "remove")]
        first_height: Option<f64>,
        /// Height of a layer divided by the height of the one below it.
        #[arg(long, value_name = "RATIO", default_value_t = 1.2)]
        growth: f64,
        /// The number of layers. Fewer are made only where they would
        /// leave the patch, make a quadrilateral that is not valid, or meet
        /// other layers.
        #[arg(long, value_name = "COUNT", required_unless_present = "remove")]
        layers: Option<u32>,
        /// Take the layers on the side away.
        #[arg(long, conflicts_with_all = ["first_height", "layers"])]
        remove: bool,
    },
    /// Set how the layers along ridges end at a corner of a patch: along
    /// the ridge beside them, where their side lies on it and two that
    /// meet make a block of quadrilaterals; not along it, where they go
    /// down to none at the corner, or around it if the ridge beside has
    /// layers too; or as the angle of the patch at the corner decides (from
    /// 45 to 135 degrees along the ridge beside), which is so where nothing
    /// is set. `pmesh ridges` lists the corners where layers end, with
    /// their angles. Ending along the ridge beside where the patch has an
    /// angle of 180 degrees or more, and not along it on a structured
    /// grid, are refused when the surface mesh is made.
    LayerEnd {
        /// Project file to change.
        project: PathBuf,
        /// The corner: its number as `pmesh ridges` lists it.
        corner: usize,
        /// The patch: its number as `pmesh ridges` lists it, or
        /// PART:TRIANGLE for the patch that holds a triangle of a part.
        patch: String,
        /// How the layers end there: along, not-along or auto.
        end: String,
    },
    /// Set layers of the volume mesh on patches: prisms on the triangles
    /// and hexahedra on the quadrilaterals of a patch, which grow in
    /// height away from it into the region that is filled. Every patch
    /// gets all its layers, or `pmesh volume` tells why it cannot. Where
    /// the layers end at a ridge that folds into the region, the patch
    /// across it must have layers of its own along the ridge, with the
    /// same first height and growth and as many layers (`pmesh project
    /// layers`): their quadrilaterals are the side of these layers. At
    /// other ridges beside a patch without layers, the side is left open,
    /// and the rest of the region is filled up to it. Patches with layers
    /// that meet at a ridge have the same layers, but at a ridge that folds
    /// outwards: layers that differ are made each on its own there, with
    /// their sides left open. With layers along the ridge on both of them,
    /// a block of hexahedra is made there.
    PatchLayers {
        /// Project file to change.
        project: PathBuf,
        /// The patches: their numbers as `pmesh ridges` lists them, or
        /// PART:TRIANGLE for the patch that holds a triangle of a part.
        #[arg(value_delimiter = ',', required = true)]
        patches: Vec<String>,
        /// Height of the first layer, next to the patch.
        #[arg(long, value_name = "HEIGHT", required_unless_present = "remove")]
        first_height: Option<f64>,
        /// Height of a layer divided by the height of the one below it.
        #[arg(long, value_name = "RATIO", default_value_t = 1.2)]
        growth: f64,
        /// The number of layers.
        #[arg(long, value_name = "COUNT", required_unless_present = "remove")]
        layers: Option<u32>,
        /// Take the layers of the patches away.
        #[arg(long, conflicts_with_all = ["first_height", "layers"])]
        remove: bool,
    },
    /// Name the boundary on patches: the faces of the boundary of the
    /// volume mesh on them are written in a marker or group of this name
    /// (`pmesh volume -o FILE.su2`, `--boundary FILE.obj`), rather than in
    /// that of their part. Patches of the same name make one group. A name
    /// is of letters, digits, "_", "-" and ".". Neither mesh depends on
    /// the names.
    PatchBoundary {
        /// Project file to change.
        project: PathBuf,
        /// The patches: their numbers as `pmesh ridges` lists them, or
        /// PART:TRIANGLE for the patch that holds a triangle of a part.
        #[arg(value_delimiter = ',', required = true)]
        patches: Vec<String>,
        /// The name of the boundary on the patches.
        #[arg(long, value_name = "NAME", required_unless_present = "remove")]
        name: Option<String>,
        /// Take the names of the patches away: their boundary is named by
        /// their part again.
        #[arg(long, conflicts_with = "name")]
        remove: bool,
    },
    /// Set a fan along ridges that fold outwards between two patches with
    /// layers of the volume mesh (`pmesh project patch-layers`): the
    /// layers on the two patches go straight out of them, and the space
    /// between them around the ridge is filled by a fan of so many parts.
    /// Without a fan the layers of the two patches share one curve at the
    /// points of the ridge, halfway between them. Where fans end, two
    /// that meet must have as many parts; of three, two must; of four,
    /// those across from each other. `pmesh layers` tells which fans
    /// cannot be made, and why.
    Fan {
        /// Project file to change.
        project: PathBuf,
        /// Numbers or names of the ridges.
        #[arg(value_delimiter = ',', required = true)]
        ridges: Vec<String>,
        /// The number of parts of the fan.
        #[arg(long, value_name = "COUNT", required_unless_present = "remove")]
        parts: Option<u32>,
        /// Take the fans of the ridges away.
        #[arg(long, conflicts_with = "parts")]
        remove: bool,
    },
    /// Set the sizes: of the whole project, of parts, and how ridges are
    /// divided into grid segments.
    Set {
        /// Project file to change.
        project: PathBuf,
        /// Target segment length. Segment counts set for single ridges give
        /// way to it, except on locked ridges.
        #[arg(long, value_name = "LENGTH")]
        size: Option<f64>,
        /// Names or numbers of the parts that --mesh-size, --no-mesh-size
        /// and --curved apply to. --curved sets all patches of the parts.
        #[arg(long, value_name = "PARTS", value_delimiter = ',')]
        part: Vec<String>,
        /// Target edge length on the parts: the segment length of their
        /// ridges without a division of their own, and the largest edge
        /// length in their patches.
        #[arg(
            long,
            value_name = "LENGTH",
            requires = "part",
            conflicts_with = "no_mesh_size"
        )]
        mesh_size: Option<f64>,
        /// Patches that --patch-method and --curved apply to: their numbers
        /// as `pmesh ridges` lists them, or PART:TRIANGLE for the patch
        /// that holds a triangle of a part's own surface, which stays the
        /// same when the ridges change.
        #[arg(long, value_name = "PATCHES", value_delimiter = ',')]
        patch: Vec<String>,
        /// How the faces of the patches are made: triangles,
        /// structured-quads for a structured grid of quadrilaterals,
        /// quad-dominant for mostly quadrilaterals, made by merging
        /// triangles two by two where they make good ones, or keep for the
        /// faces of the surface as they are, for a surface that is a mesh
        /// already; the ridges around a kept patch then have their own
        /// points as grid points. A grid needs a
        /// patch whose border is exactly four ridges, the opposite ones
        /// with the same number of segments; a patch that cannot be a grid
        /// as the ridges are is refused with the reason, and nothing is
        /// changed. `pmesh ridges` tells which patches can. Quad-dominant
        /// patches have no conditions.
        #[arg(long, value_name = "METHOD", requires = "patch")]
        patch_method: Option<PatchMethod>,
        /// Let the parts follow the sizes of the project again.
        #[arg(long, requires = "part")]
        no_mesh_size: bool,
        /// Whether the points of the surface mesh go onto the curved
        /// surface made from the triangles of the part (true), or stay on
        /// its flat triangles (false, as parts start): on the patches of
        /// --patch, or on all patches of the parts of --part. Flat faces
        /// stay as they are either way; whether ridges are curved is set
        /// by --ridge-curved. `pmesh ridges` lists it for every patch.
        #[arg(long, value_name = "true|false")]
        curved: Option<bool>,
        /// Largest edge length in the patches of parts without a mesh size
        /// of their own, for `pmesh surface` and the window.
        #[arg(long, value_name = "LENGTH")]
        surface_max_size: Option<f64>,
        /// How fast the edge length of the surface mesh may grow away from
        /// the ridges.
        #[arg(long, value_name = "RATE")]
        surface_growth: Option<f64>,
        /// The least angle quality of a quadrilateral in quad-dominant
        /// patches, from 0 to 1, for `pmesh surface` and the window.
        #[arg(long, value_name = "QUALITY")]
        quad_threshold: Option<f64>,
        /// Largest edge length inside the volume mesh, for `pmesh volume`
        /// and the window.
        #[arg(long, value_name = "LENGTH", conflicts_with = "no_volume_max_size")]
        volume_max_size: Option<f64>,
        /// Let the inside of the volume mesh be as coarse as the coarsest
        /// part of the surface mesh again.
        #[arg(long)]
        no_volume_max_size: bool,
        /// How fast the edge length of the volume mesh may grow away from
        /// the surface.
        #[arg(long, value_name = "RATE")]
        volume_growth: Option<f64>,
        /// Whether the inside of the volume mesh is made of cubes of
        /// several sizes (see `pmesh volume --cubes`), for `pmesh volume`
        /// and the window.
        #[arg(long, value_name = "true|false")]
        volume_cubes: Option<bool>,
        /// How the cubes beside smaller ones are divided (see `pmesh
        /// volume --joining`).
        #[arg(long, value_name = "transition-patterns|face-points")]
        volume_joining: Option<Joining>,
        /// The angle below which the quality improvement of the volume
        /// mesh treats tetrahedra (see `pmesh volume --improve-angle`).
        #[arg(long, value_name = "DEGREES")]
        volume_improve_angle: Option<f64>,
        /// The most rounds of the quality improvement of the volume mesh
        /// (see `pmesh volume --improve-rounds`).
        #[arg(long, value_name = "COUNT")]
        volume_improve_rounds: Option<usize>,
        /// Numbers or names of the ridges that --segments, --auto and
        /// --growth apply to.
        #[arg(long, value_name = "RIDGES", value_delimiter = ',')]
        ridge: Vec<String>,
        /// Number of segments of the ridges.
        #[arg(
            long,
            value_name = "COUNT",
            requires = "ridge",
            conflicts_with_all = ["auto", "ridge_size"]
        )]
        segments: Option<u32>,
        /// Segment length for the ridges: each gets the number of segments
        /// that comes closest to it.
        #[arg(
            long,
            value_name = "LENGTH",
            requires = "ridge",
            conflicts_with = "auto"
        )]
        ridge_size: Option<f64>,
        /// Let the number of segments follow the target length of the
        /// whole model again.
        #[arg(long, requires = "ridge")]
        auto: bool,
        /// Length of the last segment divided by the first.
        #[arg(long, value_name = "RATIO", requires = "ridge")]
        growth: Option<f64>,
        /// Lock the ridges: later --size changes leave their segments alone,
        /// and their settings cannot be changed until unlocked.
        #[arg(long, requires = "ridge", conflicts_with = "unlock")]
        lock: bool,
        /// Unlock the ridges.
        #[arg(long, requires = "ridge")]
        unlock: bool,
        /// Whether the ridges become curves through their points, on which
        /// their grid points are put (true, as ridges start), or stay the
        /// lines of edges they are (false). Ridges in a straight line stay
        /// as they are either way.
        #[arg(long, value_name = "true|false", requires = "ridge")]
        ridge_curved: Option<bool>,
    },
}

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Print a line, in place of the macro of the standard library, which
/// panics when the program reading the output has ended, as `head` does
/// after its first lines.
macro_rules! println {
    () => { print_line(format_args!("")) };
    ($($arg:tt)*) => { print_line(format_args!($($arg)*)) };
}

/// Write a line to the output. If nobody reads it any more, the line is
/// dropped and the work goes on, so that the files asked for are written.
fn print_line(line: std::fmt::Arguments) {
    if let Err(e) = writeln!(std::io::stdout(), "{line}")
        && e.kind() != std::io::ErrorKind::BrokenPipe
    {
        eprintln!("error: the output cannot be written: {e}");
        std::process::exit(1);
    }
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Info {
            file,
            feature_angle,
            json,
        } => {
            // The parts of a project are joined where their borders lie on
            // each other (ADR 0018): the report tells along how many edges.
            let (mesh, joined) = if is_project_path(&file) {
                let assembly = open_project(&file)?.1;
                let joined = assembly.seams.len();
                (assembly.mesh, Some(joined))
            } else {
                (read_surface(&file)?, None)
            };
            let report = inspect_surface(&mesh, feature_angle);
            if json {
                let mut report = serde_json::to_value(&report)?;
                if let Some(joined) = joined {
                    report["joined_edges"] = joined.into();
                }
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_report(&file, &report, joined);
            }
        }
        Command::Ridges {
            file,
            feature_angle,
            corner_angle,
            json,
            vtk,
        } => {
            let options = RidgeOptions {
                feature_angle_deg: feature_angle,
                corner_angle_deg: corner_angle,
            };
            let input = read_input(&file, &options)?;
            let graph = input.graph();
            if let Some(path) = &vtk {
                write_ridge_lines(path, &input.mesh, &graph)?;
            }
            let mut report = describe_ridges(&input.mesh, &graph);
            report.set_layers(&input.ridges);
            if let Some(parts) = &input.parts {
                parts.describe_patches(&graph, &mut report);
            }
            // Whether a patch can be a structured grid depends on the
            // numbers of segments, which a project with a size has.
            if let Some(size) = input.size {
                let grid = input.grid(size)?;
                report.set_grid_obstacles(&structured_grid_obstacles(&input.mesh, &graph, &grid)?);
            }
            report.layer_ends = layer_ends(&input, &graph);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_ridges(&file, &report);
            }
        }
        Command::Points {
            file,
            size,
            feature_angle,
            corner_angle,
            json,
            vtk,
        } => {
            let options = RidgeOptions {
                feature_angle_deg: feature_angle,
                corner_angle_deg: corner_angle,
            };
            let input = read_input(&file, &options)?;
            let size = size
                .or(input.size)
                .ok_or("give the target segment length with --size")?;
            let mut points = input.grid(size)?;
            // Where layers end against ridges, these have the heights of
            // the layers as grid points (theory: layers 6.2).
            if input
                .ridges
                .lines()
                .iter()
                .any(|line| !line.layers.is_empty())
            {
                let settings = SurfaceSettings {
                    size: Some(size),
                    ..SurfaceSettings::default()
                };
                let (graph, _, surface) = surface_inputs(&input, &settings)?;
                points = layer_grid(&input.mesh, &graph, &points, &surface)?;
            }
            let (mesh, ridges) = (&input.mesh, &input.ridges);
            if let Some(path) = &vtk {
                write_point_lines(path, &points)?;
            }
            let report = describe_points(mesh, ridges, size, &points);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_points(&file, &report);
            }
        }
        Command::Surface {
            file,
            size,
            max_size,
            growth,
            iterations,
            threads,
            feature_angle,
            corner_angle,
            output,
            ascii,
            json,
            quad_smoothing,
            quad_threshold,
            dominant_smoothing,
        } => {
            let options = RidgeOptions {
                feature_angle_deg: feature_angle,
                corner_angle_deg: corner_angle,
            };
            let input = read_input(&file, &options)?;
            let settings = SurfaceSettings {
                size,
                max_size,
                growth,
                iterations,
                quad_smoothing,
                quad_threshold,
                dominant_smoothing,
                threads,
            };
            let (graph, grid, options) = surface_inputs(&input, &settings)?;
            let mesh = &input.mesh;
            let result = generate_surface(mesh, &graph, &grid, &options)
                .map_err(|e| input.describe(&graph, &e))?;
            let check = check_surface(mesh, &graph, &grid, &options, &result);
            if let Some(path) = &output {
                // An .obj file has its faces in groups, named as the
                // boundary is on their patches.
                let names: Vec<String> = match &input.parts {
                    Some(parts) => parts.boundary_names(&graph),
                    None => Vec::new(),
                };
                penguinmesh_core::io::write_surface_mesh_named(
                    path,
                    &result,
                    &names,
                    encoding(ascii),
                )
                .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&check)?);
            } else {
                print_surface_check(&file, &check);
            }
            if !check.required_hold() {
                return Err("the generated mesh does not have the required properties".into());
            }
        }
        Command::Volume {
            file,
            max_size,
            growth,
            cubes,
            joining,
            no_points,
            no_improve,
            improve_angle,
            improve_rounds,
            threads,
            output,
            boundary,
            openfoam,
            ascii,
            json,
        } => {
            let Meshed {
                surface,
                layers,
                fans,
                name,
                boundary_names,
            } = read_surface_mesh(&file)?;
            // What is not given comes from the project, if there is one.
            let saved = if is_project_path(&file) {
                Some(read_project(&file)?)
            } else {
                None
            };
            let options = VolumeOptions {
                max_size: max_size.or(saved.as_ref().and_then(|p| p.volume_max_size)),
                gradation: growth
                    .or(saved.as_ref().and_then(|p| p.volume_growth))
                    .unwrap_or(SurfaceOptions::DEFAULT_GRADATION),
                add_points: !no_points,
                improve: !no_improve,
                threads,
                cubes: cubes || saved.as_ref().is_some_and(|p| p.volume_cubes),
                joining: joining
                    .or(saved.as_ref().map(|p| p.volume_joining))
                    .unwrap_or_default(),
                regions: saved
                    .as_ref()
                    .map_or(Vec::new(), |p| p.size_regions.clone()),
                outer_box: saved.as_ref().and_then(|p| p.volume_outer_box),
                improve_angle: improve_angle
                    .or(saved.as_ref().and_then(|p| p.volume_improve_angle))
                    .unwrap_or(VolumeOptions::DEFAULT_IMPROVE_ANGLE),
                improve_rounds: improve_rounds
                    .or(saved.as_ref().and_then(|p| p.volume_improve_rounds))
                    .unwrap_or(VolumeOptions::DEFAULT_IMPROVE_ROUNDS),
            };
            if options.outer_box.is_some() && !options.cubes {
                return Err(
                    "the project has an outer box, which is made of cubes: give \
                            --cubes, or take the box away (pmesh project outer-box --none)"
                        .into(),
                );
            }
            // The layers first; the rest is filled when they are made as
            // they are set.
            let layers = make_layers_in(&surface, &layers, &fans, options.fills_outside())
                .map_err(|e| format!("{}: {}", file.display(), e.describe(&name)))?;
            let defects = layers.defects.describe(&layers.points, &name);
            if !defects.is_empty() {
                return Err(format!(
                    "{}: the layers cannot be made as they are set, and the rest is not \
                     filled (see `pmesh layers`):\n{}",
                    file.display(),
                    defects.join("\n")
                )
                .into());
            }
            let mesh = fill_layers(&layers, &options)
                .map_err(|e| format!("{}: {}", file.display(), e.describe(&name)))?;
            let check = check_volume_with_layers(&surface, &mesh, &options);
            // The boundary in groups, for the formats that name it.
            let named = boundary.is_some()
                || openfoam.is_some()
                || (output.as_ref()).is_some_and(|path| {
                    path.extension()
                        .is_some_and(|e| !e.eq_ignore_ascii_case("vtk"))
                });
            let groups = if named {
                penguinmesh_core::io::boundary::boundary_groups(
                    &mesh,
                    &surface,
                    &|patch| match boundary_names.get(patch as usize) {
                        Some(name) => name.clone(),
                        None => SURFACE_NAME.to_string(),
                    },
                    options.outer_box.as_ref(),
                )
            } else {
                Vec::new()
            };
            if let Some(path) = &output {
                penguinmesh_core::io::write_volume_with_boundary(
                    path,
                    &mesh,
                    &groups,
                    encoding(ascii),
                )
                .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            if let Some(path) = &boundary {
                penguinmesh_core::io::write_boundary(path, &mesh, &groups)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            if let Some(case) = &openfoam {
                penguinmesh_core::io::openfoam::write_openfoam(case, &mesh, &groups)
                    .map_err(|e| format!("{}: {e}", case.display()))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&check)?);
            } else {
                print_volume_check(&file, &check);
                if !groups.is_empty() {
                    println!();
                    println!("Boundary");
                    for group in &groups {
                        println!("  {:<12}  {} faces", group.name, group.faces.len());
                    }
                }
            }
            if !check.required_hold() {
                return Err("the generated mesh does not have the required properties".into());
            }
        }
        Command::Improve {
            file,
            project,
            max_size,
            growth,
            improve_angle,
            improve_rounds,
            threads,
            output,
            ascii,
            json,
        } => {
            let saved = project.as_deref().map(read_project).transpose()?;
            let options = VolumeOptions {
                max_size: max_size.or(saved.as_ref().and_then(|p| p.volume_max_size)),
                gradation: growth
                    .or(saved.as_ref().and_then(|p| p.volume_growth))
                    .unwrap_or(SurfaceOptions::DEFAULT_GRADATION),
                threads,
                regions: saved
                    .as_ref()
                    .map_or(Vec::new(), |p| p.size_regions.clone()),
                outer_box: saved.as_ref().and_then(|p| p.volume_outer_box),
                improve_angle: improve_angle
                    .or(saved.as_ref().and_then(|p| p.volume_improve_angle))
                    .unwrap_or(VolumeOptions::DEFAULT_IMPROVE_ANGLE),
                improve_rounds: improve_rounds
                    .or(saved.as_ref().and_then(|p| p.volume_improve_rounds))
                    .unwrap_or(VolumeOptions::DEFAULT_IMPROVE_ROUNDS),
                ..VolumeOptions::default()
            };
            let mesh = penguinmesh_core::io::read_volume(&file)
                .map_err(|e| format!("{}: {e}", file.display()))?;
            // The surface is the border of the mesh, which stays as it is.
            let surface = read_surface_mesh(&file)?.surface;
            let improved = improve_volume(&mesh, &options, &mut |_| true)
                .map_err(|e| format!("{}: {e}", file.display()))?;
            let check = check_volume_with_layers(&surface, &improved, &options);
            if let Some(path) = &output {
                penguinmesh_core::io::write_volume(path, &improved, encoding(ascii))
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&check)?);
            } else {
                print_volume_check(&file, &check);
            }
            if !check.required_hold() {
                return Err("the improved mesh does not have the required properties".into());
            }
        }
        Command::Layers {
            file,
            output,
            ascii,
            json,
        } => {
            if !is_project_path(&file) {
                return Err(format!(
                    "{}: the layers are set on the patches of a project; give a project file",
                    file.display()
                )
                .into());
            }
            let Meshed {
                surface,
                layers: settings,
                fans,
                name,
                ..
            } = read_surface_mesh(&file)?;
            // In an outer box, the layers grow into what is outside the
            // parts. The box is made of cubes: a project that is not set
            // to cubes is refused, as `pmesh volume` refuses it, and the
            // layers are not made on the other side of the parts.
            let project = read_project(&file)?;
            let outside = project.volume_outer_box.is_some();
            if outside && !project.volume_cubes {
                return Err(
                    "the project has an outer box, which is made of cubes: set the \
                     project to cubes (pmesh project set --volume-cubes true), or \
                     take the box away (pmesh project outer-box --none)"
                        .into(),
                );
            }
            let layers = make_layers_in(&surface, &settings, &fans, outside)
                .map_err(|e| format!("{}: {}", file.display(), e.describe(&name)))?;
            if let Some(path) = &output {
                penguinmesh_core::io::write_volume(path, &layers.cells(), encoding(ascii))
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            let defects = &layers.defects;
            let lines = defects.describe(&layers.points, &name);
            if json {
                let report = layers.report(&name);
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", file.display());
                println!("  points       {}", layers.points.len());
                println!("  prisms       {}", layers.prisms.len());
                println!("  hexahedra    {}", layers.hexahedra.len());
                if !layers.tets.is_empty() || !layers.pyramids.is_empty() {
                    // The first cells around the points where fans meet.
                    println!("  tetrahedra   {}", layers.tets.len());
                    println!("  pyramids     {}", layers.pyramids.len());
                }
                if let Some(least) = layers.min_scaled_jacobian() {
                    println!("  scaled Jacobian at least {least:.4}");
                }
                if !layers.left_open.is_empty() {
                    // No defect: sides beside patches without layers.
                    println!("  sides left open {}", layers.left_open.len());
                }
                println!();
                if lines.is_empty() {
                    println!("The layers are made as they are set.");
                } else {
                    println!("Defects");
                    for line in &lines {
                        println!("  {line}");
                    }
                }
                if !layers.fan_candidates.is_empty() {
                    // No defect: ridges whose layers could be made with a
                    // fan (`pmesh project fan`).
                    println!();
                    println!("Ridges that could have a fan");
                    println!("  ridge  folds by  parts");
                    for offer in &layers.fan_candidates {
                        println!(
                            "  {:>5}  {:>7.1}°  {:>5}{}",
                            offer.ridge_id.map_or("-".to_string(), |id| id.to_string()),
                            offer.fold_deg,
                            offer.parts,
                            if offer.needed { "  needed" } else { "" }
                        );
                    }
                    if layers.fan_candidates.iter().any(|offer| offer.needed) {
                        println!("  needed: the fans that are set cannot end without it");
                    }
                }
            }
            if !defects.is_empty() {
                return Err("the layers cannot be made as they are set".into());
            }
        }
        Command::Project { action } => edit_project(action)?,
        Command::Convert {
            input,
            output,
            ascii,
        } => {
            let mesh = read_surface(&input)?;
            write_surface_with(&output, &mesh, None, encoding(ascii))?;
            println!(
                "wrote {} ({}, {})",
                output.display(),
                count(mesh.points.len(), "point"),
                count(mesh.triangles.len(), "triangle")
            );
        }
    }
    Ok(())
}

fn read_surface(path: &Path) -> Result<TriMesh> {
    penguinmesh_core::io::read_surface(path).map_err(|e| format!("{}: {e}", path.display()).into())
}

/// How a patch is named in what is told about it.
type PatchName = Box<dyn Fn(u32) -> String>;

/// The surface mesh a volume mesh is made from, and the layers of the
/// volume mesh on its patches: a file with the mesh, which has no layers,
/// or the surface mesh of a project, which is made here from its settings.
/// With them, how the patches are named.
/// The surface mesh of a file, with the layers of the volume mesh on its
/// patches and the fans along its ridges, if it is a project.
struct Meshed {
    surface: SurfaceMesh,
    layers: Vec<Option<LayerSetting>>,
    fans: Vec<Option<u32>>,
    name: PatchName,
    /// For every patch, what the faces of the boundary of the volume
    /// mesh on it are named by: the name set for it, or that of its part.
    boundary_names: Vec<String>,
}

fn read_surface_mesh(file: &Path) -> Result<Meshed> {
    if is_project_path(file) {
        let input = read_input(file, &RidgeOptions::default())?;
        let settings = SurfaceSettings::default();
        let (graph, grid, options) = surface_inputs(&input, &settings)?;
        let surface = generate_surface(&input.mesh, &graph, &grid, &options)
            .map_err(|e| input.describe(&graph, &e))?;
        let check = check_surface(&input.mesh, &graph, &grid, &options, &surface);
        if !check.required_hold() {
            return Err(format!(
                "{}: the surface mesh of the project does not have the required properties; see `pmesh surface`",
                file.display()
            )
            .into());
        }
        let layers = input
            .parts
            .as_ref()
            .map_or(Vec::new(), |parts| parts.patch_layers(&graph));
        let fans = penguinmesh_core::volume::ridge_fans(&surface, &input.ridges);
        let boundary_names: Vec<String> = match &input.parts {
            Some(parts) => parts.boundary_names(&graph),
            None => vec![SURFACE_NAME.to_string(); graph.patches.len()],
        };
        let name: PatchName = Box::new(move |patch| match &input.parts {
            Some(parts) => parts.patch_name(&graph, patch as usize),
            None => format!("patch {patch}"),
        });
        return Ok(Meshed {
            surface,
            layers,
            fans,
            name,
            boundary_names,
        });
    }
    let (mesh, quads) = penguinmesh_core::io::read_surface_with_quads(file)
        .map_err(|e| format!("{}: {e}", file.display()))?;
    let surface = SurfaceMesh {
        triangle_patch: vec![0; mesh.triangles.len()],
        mesh,
        ridge_points: Vec::new(),
        ridge_ids: Vec::new(),
        quads,
        layers: Default::default(),
    };
    Ok(Meshed {
        surface,
        layers: Vec::new(),
        fans: Vec::new(),
        name: Box::new(|patch| format!("patch {patch}")),
        boundary_names: Vec::new(),
    })
}

fn print_volume_check(file: &Path, c: &VolumeCheck) {
    let mark = |ok: bool| if ok { "ok" } else { "FAILED" };
    println!("{}", file.display());
    println!("  points         {}", c.points);
    // The cells, then how many of them are of each kind, those of the
    // layers and of the cubes among them.
    println!("  cells          {}", c.cells);
    let k = &c.kinds;
    for (name, count) in [
        ("tetrahedra", k.tetrahedra),
        ("pyramids", k.pyramids),
        ("prisms", k.prisms),
        ("hexahedra", k.hexahedra),
    ] {
        if count > 0 {
            println!("    {name:<11}  {count}");
        }
    }
    // The layers, if there are any: a core of cubes alone has no prisms
    // and no hexahedra of layers.
    let layered = c.layers.as_ref().filter(|l| l.prisms + l.hexahedra > 0);
    println!();
    println!("Required");
    println!(
        "  V1 surface kept          {} ({} missing, {} added)",
        mark(c.surface_triangles_missing == 0),
        count(c.surface_triangles_missing, "triangle"),
        count(c.added_points, "point")
    );
    if let Some(p) = &c.pyramids {
        println!(
            "     quadrilaterals kept   {} ({} without a pyramid, {} of pyramids missing)",
            mark(p.quads_without == 0 && p.sides_missing == 0),
            p.quads_without,
            count(p.sides_missing, "side")
        );
    }
    if let Some(l) = &c.layers {
        let fit = match (layered.is_some(), c.cubes.is_some()) {
            (true, true) => "layers and cubes fit",
            (false, true) => "cubes fit",
            _ => "layers fit",
        };
        println!(
            "     {fit:<22}{} ({} of their elements neither shared nor kept)",
            mark(l.faces_wrong == 0),
            count(l.faces_wrong, "face")
        );
    }
    let turned = c.pyramids.as_ref().map_or(0, |p| p.inverted)
        + c.layers.as_ref().map_or(0, |l| l.inverted)
        + c.cubes.as_ref().map_or(0, |cubes| cubes.inverted);
    println!(
        "  V2 none inverted         {} ({})",
        mark(c.inverted + turned == 0),
        c.inverted + turned
    );
    let scale = c.volume.abs().max(c.boundary_volume.abs());
    let filled = c.open_faces == 0 && (c.volume - c.boundary_volume).abs() <= 1e-9 * scale;
    println!(
        "  V3 no gap, no overlap    {} ({}, volume {:.6e}, inside the boundary {:.6e})",
        mark(filled),
        count(c.open_faces, "open face"),
        c.volume,
        c.boundary_volume
    );
    if let Some((region, _)) = c.region_volume {
        println!(
            "  {:<25}{} (volume {:.6e}, of the region the surface tells {:.6e})",
            "V3 fills the region",
            mark(c.fills_the_region()),
            c.volume,
            region
        );
    }
    println!(
        "  V4 regions               {} (depths {:?})",
        mark(c.depths.iter().all(|d| d % 2 == 1)),
        c.depths
    );
    if let Some(cubes) = &c.cubes {
        println!(
            "  {:<25}{} ({} not)",
            "G2 cubes on the lattice",
            mark(cubes.not_on_lattice == 0),
            cubes.not_on_lattice
        );
        let bounds = match cubes.joining {
            Joining::FacePoints => "45 to 120",
            Joining::TransitionPatterns => "12.6 to 157.8",
        };
        println!(
            "  {:<25}{} ({} with an angle outside {bounds} degrees)",
            "G9 joining cells",
            mark(cubes.angles_outside == 0),
            cubes.angles_outside
        );
        if let Some(open) = cubes.box_uncovered {
            println!(
                "  {:<25}{} ({:.3e} of its surface without a face of a cube)",
                "G13 outer box covered",
                mark(open.abs() <= 1e-9),
                open
            );
        }
    }
    println!();
    println!("Quality");
    println!(
        "  dihedral angles   {:.2} to {:.2} degrees",
        c.min_dihedral_deg, c.max_dihedral_deg
    );
    println!("  mean ratio        at least {:.4}", c.min_mean_ratio);
    if let Some(p) = &c.pyramids {
        println!(
            "  pyramid angles    {:.2} to {:.2} degrees",
            p.min_angle_deg, p.max_angle_deg
        );
    }
    if let Some(l) = layered {
        println!(
            "  layers            scaled Jacobian at least {:.4}",
            l.min_scaled_jacobian
        );
    }
    if let Some(cubes) = &c.cubes {
        println!(
            "  cubes             {:.1} % of the cells, {:.1} % of the volume",
            100.0 * cubes.share_of_cells,
            100.0 * cubes.share_of_volume
        );
        println!(
            "  joining cells     angles {:.2} to {:.2} degrees",
            cubes.min_angle_deg, cubes.max_angle_deg
        );
    }
    println!(
        "  edge / target     {:.3} to {:.3}",
        c.min_size_ratio, c.max_size_ratio
    );
}

fn encoding(ascii: bool) -> VtkEncoding {
    if ascii {
        VtkEncoding::Ascii
    } else {
        VtkEncoding::Binary
    }
}

fn print_surface_check(file: &Path, c: &SurfaceCheck) {
    let yes = |ok: bool| if ok { "yes" } else { "NO" };
    println!("file                {}", file.display());
    println!("points              {}", c.points);
    // The faces, then how many of them are of each kind, those of the
    // layers among them.
    let faces = c.faces();
    println!("faces               {}", faces.total());
    println!("  triangles         {}", faces.triangles);
    if faces.quads > 0 {
        println!("  quadrilaterals    {}", faces.quads);
    }
    println!();
    println!("required");
    println!("  ridge points kept   {}", yes(c.ridge_points_kept));
    println!("  manifold            {}", yes(c.manifold));
    println!("  oriented            {}", yes(c.oriented));
    // With what is counted, the first place to look at.
    let first = |places: &[[f64; 3]]| match places.first() {
        Some([x, y, z]) => format!("  (first at {x} {y} {z})"),
        None => String::new(),
    };
    println!(
        "  self-intersections  {}{}",
        c.self_intersections,
        first(&c.places.self_intersections)
    );
    println!(
        "  folds               {}{}",
        c.folds,
        first(&c.places.folds)
    );
    println!();
    println!("quality");
    println!(
        "  min angle [deg]     {:.2}  (mean {:.2})",
        c.min_angle_deg, c.mean_min_angle_deg
    );
    println!("  min shape [0-1]     {:.3}", c.min_shape);
    println!("  six-edge points     {:.1}%", 100.0 * c.regular_points);
    println!(
        "  edge / target size  {:.2} to {:.2}",
        c.min_size_ratio, c.max_size_ratio
    );
    println!("  deviation           {:.3e}", c.deviation);
    if let Some(q) = &c.quads {
        println!();
        println!("quadrilaterals");
        println!("  required");
        println!(
            "    all corners convex  {} ({} not){}",
            yes(q.not_convex == 0),
            q.not_convex,
            first(&c.places.not_convex)
        );
        println!("  quality              min      mean");
        println!(
            "    scaled Jacobian  {:>7.3}  {:>8.3}",
            q.min_scaled_jacobian, q.mean_scaled_jacobian
        );
        println!(
            "    condition q_C    {:>7.3}  {:>8.3}",
            q.min_condition, q.mean_condition
        );
        println!(
            "    angle quality    {:>7.3}  {:>8.3}",
            q.min_angle_quality, q.mean_angle_quality
        );
        println!("    max angle [deg]  {:>7.2}", q.max_angle_deg);
        println!("    max warp [deg]   {:>7.2}", q.max_warp_deg);
        println!("    max edge ratio   {:>7.2}", q.max_edge_ratio);
        println!(
            "    four-quad points {:>6.1}%  (degree {} to {}; {} with triangles too)",
            100.0 * q.regular_points,
            q.min_degree,
            q.max_degree,
            count(q.mixed_points, "point")
        );
        println!(
            "    edge / target    {:.2} to {:.2}  (measured only)",
            q.min_size_ratio, q.max_size_ratio
        );
        if let Some(d) = &q.dominant {
            println!(
                "  quad-dominant patches: {}, {}",
                count(d.quads, "quadrilateral"),
                count(d.triangles, "triangle")
            );
            println!("    quadrilaterals   {:>6.1}%", 100.0 * d.quad_share);
            println!(
                "    triangle angle   {:>7.2}  (smallest, degrees)",
                d.min_triangle_angle_deg
            );
        }
    }
    if let Some(l) = &c.layers {
        println!();
        println!(
            "layers              {}, {} where the number changes",
            count(l.quads, "quadrilateral"),
            count(l.triangles, "triangle")
        );
        println!("  required");
        println!(
            "    all corners convex  {} ({} not)",
            yes(l.not_convex == 0),
            l.not_convex
        );
        println!(
            "    steps of one layer  {} (largest {})",
            yes(l.max_step <= 1),
            l.max_step
        );
        println!(
            "  scaled Jacobian      {:.3}  (mean {:.3})",
            l.min_scaled_jacobian, l.mean_scaled_jacobian
        );
        println!(
            "  last height / outer edge  {:.2} to {:.2}",
            l.min_height_ratio, l.max_height_ratio
        );
        println!("  ridge  side   patch  wanted  made");
        for side in &l.sides {
            let made = if side.least == side.most {
                side.least.to_string()
            } else {
                format!("{} to {}", side.least, side.most)
            };
            let fewer = if side.fewer.is_empty() {
                String::new()
            } else {
                format!("  fewer at {}", count(side.fewer.len(), "place"))
            };
            println!(
                "  {:>5}  {:<5}  {:>5}  {:>6}  {}{}",
                side.ridge, side.side, side.patch, side.wanted, made, fewer
            );
            for p in side.fewer.iter().take(5) {
                println!("           at ({:.4}, {:.4}, {:.4})", p[0], p[1], p[2]);
            }
            if side.fewer.len() > 5 {
                println!(
                    "           and {} more (--json lists them all)",
                    side.fewer.len() - 5
                );
            }
        }
    }
    if c.flat_triangles > 0 {
        println!();
        println!(
            "warning: {} almost flat, with an angle below {FLAT_ANGLE_DEG} degree {}. They come up \
             where ridges meet whose grid points are spaced very differently, and where a patch is \
             very narrow",
            if c.flat_triangles == 1 {
                "1 triangle is".to_string()
            } else {
                format!("{} triangles are", c.flat_triangles)
            },
            first(&c.places.flat_triangles).trim_start()
        );
    }
}

/// Write a surface; `patch` adds the patch of every triangle to a .vtk file.
fn write_surface_with(
    path: &Path,
    mesh: &TriMesh,
    patch: Option<&[u32]>,
    encoding: VtkEncoding,
) -> Result<()> {
    penguinmesh_core::io::write_surface(path, mesh, patch, encoding)
        .map_err(|e| format!("{}: {e}", path.display()).into())
}

/// The surface to work on, with its ridges and the saved segment size.
struct Input {
    mesh: TriMesh,
    ridges: RidgeSet,
    size: Option<f64>,
    /// The saved surface mesh settings of a project.
    max_size: Option<f64>,
    growth: Option<f64>,
    quad_threshold: Option<f64>,
    /// The parts of a project, for their own mesh sizes.
    parts: Option<Assembly>,
}

impl Input {
    /// The ridge graph: of a project, with its patches bounded where its
    /// parts are joined too.
    fn graph(&self) -> RidgeGraph {
        match &self.parts {
            Some(parts) => parts.graph(&self.ridges),
            None => self.ridges.graph(&self.mesh),
        }
    }

    /// Grid points on the ridges: `size` apart, or as far as the mesh size
    /// of their part.
    fn grid(&self, size: f64) -> Result<Vec<RidgePoints>> {
        let sizes = match &self.parts {
            Some(parts) => parts.ridge_sizes(&self.ridges, size),
            None => vec![size; self.ridges.len()],
        };
        let kept = match &self.parts {
            Some(parts) => parts.ridges_kept(&self.graph()),
            None => Vec::new(),
        };
        Ok(distribute_points_keeping(
            &self.mesh,
            &self.ridges,
            &sizes,
            &kept,
        )?)
    }

    /// The largest edge length in every patch: `max_size`, or the mesh
    /// size of its part.
    fn patch_max_sizes(&self, graph: &RidgeGraph, max_size: f64) -> Vec<f64> {
        match &self.parts {
            Some(parts) => parts.patch_max_sizes(graph, max_size),
            None => Vec::new(),
        }
    }

    /// How the faces of every patch are made, as the project says.
    fn patch_methods(&self, graph: &RidgeGraph) -> Vec<PatchMethod> {
        match &self.parts {
            Some(parts) => parts.patch_methods(graph),
            None => Vec::new(),
        }
    }

    /// Whether the points of every patch go onto the curved surface, as
    /// the project says; everywhere for a surface file.
    fn patch_curved(&self, graph: &RidgeGraph) -> Vec<bool> {
        match &self.parts {
            Some(parts) => parts.patch_curved(graph),
            None => Vec::new(),
        }
    }

    /// The message of `error`, with the patches it is about named with
    /// their parts where the input is a project.
    fn describe(&self, graph: &RidgeGraph, error: &penguinmesh_core::Error) -> String {
        match &self.parts {
            Some(parts) => error.describe(|patch| parts.patch_name(graph, patch as usize)),
            None => error.to_string(),
        }
    }
}

/// A project file gives all its parts side by side with their ridges; a
/// surface file gives the surface with the ridges found by detection.
fn read_input(file: &Path, options: &RidgeOptions) -> Result<Input> {
    if is_project_path(file) {
        let (project, assembly) = open_project(file)?;
        Ok(Input {
            mesh: assembly.mesh.clone(),
            ridges: assembly.ridges.clone(),
            size: project.segment_size,
            max_size: project.surface_max_size,
            growth: project.surface_growth,
            quad_threshold: project.quad_threshold,
            parts: Some(assembly),
        })
    } else {
        let mesh = read_surface(file)?;
        let ridges = RidgeSet::detect(&mesh, options);
        Ok(Input {
            mesh,
            ridges,
            size: None,
            max_size: None,
            growth: None,
            quad_threshold: None,
            parts: None,
        })
    }
}

/// Settings of the surface mesh given on the command line; those not given
/// come from the project, or have their defaults.
struct SurfaceSettings {
    size: Option<f64>,
    max_size: Option<f64>,
    growth: Option<f64>,
    iterations: u32,
    quad_smoothing: u32,
    quad_threshold: Option<f64>,
    dominant_smoothing: u32,
    threads: usize,
}

impl Default for SurfaceSettings {
    fn default() -> Self {
        SurfaceSettings {
            size: None,
            max_size: None,
            growth: None,
            iterations: SurfaceOptions::DEFAULT_ITERATIONS,
            quad_smoothing: 0,
            quad_threshold: None,
            dominant_smoothing: SurfaceOptions::DEFAULT_DOMINANT_SMOOTHING,
            threads: 0,
        }
    }
}

/// The corners of patches where the layers along ridges end, and how
/// (theory: layers 6.2; 5.1, input 7).
fn layer_ends(input: &Input, graph: &RidgeGraph) -> Vec<LayerEndInfo> {
    let mut options = SurfaceOptions::new(1.0);
    options.layers = input
        .ridges
        .lines()
        .iter()
        .map(|line| line.layers)
        .collect();
    options.patch_method = input.patch_methods(graph);
    if let Some(parts) = &input.parts {
        options.corner_ends = parts.corner_ends(graph);
    }
    patch_corners(&input.mesh, graph, &options)
        .into_iter()
        .map(|end| LayerEndInfo {
            corner: graph
                .corners
                .iter()
                .position(|corner| corner.point == end.point)
                .expect("a corner of the graph"),
            patch: end.patch,
            angle: end.angle,
            ridges: end.ridges.map(|r| graph.ridges[r].id),
            set: end.set,
            along: end.along,
        })
        .collect()
}

/// What a surface mesh of `input` is made from: the ridge graph, the grid
/// points and the options.
fn surface_inputs(
    input: &Input,
    settings: &SurfaceSettings,
) -> Result<(RidgeGraph, Vec<RidgePoints>, SurfaceOptions)> {
    let size = settings
        .size
        .or(input.size)
        .ok_or("give the target segment length with --size")?;
    let grid = input.grid(size)?;
    let graph = input.graph();
    let max_size = settings.max_size.or(input.max_size).unwrap_or(size);
    let options = SurfaceOptions {
        max_size,
        patch_max_size: input.patch_max_sizes(&graph, max_size),
        patch_method: input.patch_methods(&graph),
        patch_curved: input.patch_curved(&graph),
        quad_smoothing: settings.quad_smoothing,
        quad_threshold: settings
            .quad_threshold
            .or(input.quad_threshold)
            .unwrap_or(SurfaceOptions::DEFAULT_QUAD_THRESHOLD),
        dominant_smoothing: settings.dominant_smoothing,
        quads: input
            .parts
            .as_ref()
            .map_or(Quads::default(), |parts| parts.quads.clone()),
        layers: input
            .ridges
            .lines()
            .iter()
            .map(|line| line.layers)
            .collect(),
        ridge_curved: input
            .ridges
            .lines()
            .iter()
            .map(|line| line.curved)
            .collect(),
        layer_end_angle_deg: SurfaceOptions::DEFAULT_LAYER_END_ANGLE,
        corner_ends: input
            .parts
            .as_ref()
            .map_or_else(Default::default, |parts| parts.corner_ends(&graph)),
        gradation: settings
            .growth
            .or(input.growth)
            .unwrap_or(SurfaceOptions::DEFAULT_GRADATION),
        iterations: settings.iterations,
        threads: settings.threads,
    };
    Ok((graph, grid, options))
}

fn read_project(path: &Path) -> Result<Project> {
    if !is_project_path(path) {
        return Err(format!("{}: a project file ends with .pmesh.json", path.display()).into());
    }
    Project::read(path).map_err(|e| format!("{}: {e}", path.display()).into())
}

/// A project with the surfaces of its parts put side by side.
fn open_project(path: &Path) -> Result<(Project, Assembly)> {
    let project = read_project(path)?;
    let surfaces = project
        .surfaces(path)
        .and_then(|surfaces| project.check_ridges(&surfaces).map(|()| surfaces))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let assembly = project.assemble(&surfaces);
    Ok((project, assembly))
}

/// The project at `path`, or a new one if there is no such file yet.
fn read_or_new_project(path: &Path) -> Result<Project> {
    if path.exists() {
        read_project(path)
    } else if is_project_path(path) {
        Ok(Project::new())
    } else {
        Err(format!("{}: a project file ends with .pmesh.json", path.display()).into())
    }
}

/// Positions of the parts given by name or number.
fn parse_axis(text: &str) -> std::result::Result<usize, String> {
    match text.to_ascii_lowercase().as_str() {
        "x" => Ok(0),
        "y" => Ok(1),
        "z" => Ok(2),
        _ => Err("expected x, y or z".into()),
    }
}

/// A side of a plane across an axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum Side {
    /// Where the coordinate is larger.
    Above,
    /// Where the coordinate is smaller.
    Below,
}

const AXES: [&str; 3] = ["x", "y", "z"];

/// How a plane across an axis is written: `x = 0.5`.
fn plane_text(axis: usize, at: f64) -> String {
    format!("{} = {at}", AXES[axis])
}

fn find_parts(keys: &[String], project: &Project) -> Result<Vec<usize>> {
    let mut parts: Vec<usize> = keys
        .iter()
        .map(|key| {
            project.find(key).ok_or_else(|| {
                format!("there is no part '{key}'; `pmesh project list` lists them").into()
            })
        })
        .collect::<Result<_>>()?;
    parts.sort_unstable();
    parts.dedup();
    Ok(parts)
}

/// Patches given by their number in the ridge graph of the assembled
/// surface, or as `PART:TRIANGLE`: the patch that holds that triangle of
/// the part's own surface.
fn find_patches(
    keys: &[String],
    project: &Project,
    assembly: &Assembly,
    graph: &RidgeGraph,
) -> Result<Vec<usize>> {
    let mut patches: Vec<usize> = keys
        .iter()
        .map(|key| -> Result<usize> {
            if key.contains(':') {
                let (part, triangle) = part_triangle(key, project)?;
                return Ok(assembly
                    .patch_of_key(graph, part, triangle)
                    .expect("the part has the triangle"));
            }
            key.parse::<usize>()
                .ok()
                .filter(|&patch| patch < graph.patches.len())
                .ok_or_else(|| {
                    format!("there is no patch '{key}'; `pmesh ridges` lists them").into()
                })
        })
        .collect::<Result<_>>()?;
    patches.sort_unstable();
    patches.dedup();
    Ok(patches)
}

/// A triangle of a part's own surface, given as `PART:TRIANGLE`.
fn part_triangle(key: &str, project: &Project) -> Result<(usize, u32)> {
    let (part, triangle) = key
        .rsplit_once(':')
        .ok_or_else(|| format!("give a triangle as PART:TRIANGLE, not '{key}'"))?;
    let part = find_parts(&[part.to_string()], project)?[0];
    let triangle: u32 = triangle
        .parse()
        .map_err(|_| format!("'{triangle}' in '{key}' is not a triangle number"))?;
    if triangle as usize >= project.parts[part].geometry.triangles {
        return Err(format!(
            "part '{}' has no triangle {triangle}",
            project.parts[part].name
        )
        .into());
    }
    Ok((part, triangle))
}

/// Three coordinates given as `X,Y,Z`.
/// Add a size region to the project at `path`.
fn add_size_region(
    path: PathBuf,
    shape: RegionShape,
    size: f64,
) -> Result<(PathBuf, Project, String)> {
    let mut project = read_project(&path)?;
    let region = SizeRegion { shape, size };
    region.check()?;
    project.size_regions.push(region);
    let done = format!(
        "added size region {}, a {} with size {size}",
        project.size_regions.len() - 1,
        shape.kind()
    );
    Ok((path, project, done))
}

fn vec3(values: &[f64]) -> Result<[f64; 3]> {
    match values {
        &[x, y, z] => Ok([x, y, z]),
        _ => Err(format!(
            "give three coordinates as X,Y,Z, not {}",
            count(values.len(), "number")
        )
        .into()),
    }
}

/// One line of `pmesh project list`.
struct PartListing<'a> {
    number: usize,
    name: &'a str,
    source: &'a Source,
    visible: bool,
    mesh_size: Option<f64>,
    transform: &'a Transform,
    triangles: usize,
    ridges: usize,
}

fn edit_project(action: ProjectAction) -> Result<()> {
    let (path, project, done) = match action {
        ProjectAction::New { project: path } => {
            if path.exists() {
                return Err(format!("{}: the file exists already", path.display()).into());
            }
            let project = read_or_new_project(&path)?;
            (path, project, "a project without parts".to_string())
        }
        ProjectAction::Import {
            project: path,
            files,
            name,
            recipe,
        } => {
            if files.len() > 1 && (name.is_some() || recipe.is_some()) {
                return Err("--name and --recipe go with one file only".into());
            }
            let mut project = read_or_new_project(&path)?;
            // The project keeps the surfaces of the files it imports.
            let mut surfaces = project
                .surfaces(&path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let mut added = Vec::new();
            for file in &files {
                let PartSurface { mesh, quads } = PartSurface::read(file)?;
                let ridges = match &recipe {
                    Some(recipe_path) => {
                        let recipe = read_recipe(recipe_path, &mesh)?;
                        if project.segment_size.is_none() {
                            project.segment_size = recipe.segment_size;
                        }
                        recipe.ridges
                    }
                    // No ridges are made for a surface that is imported:
                    // a large surface in a poor state would get a great
                    // many of no use.
                    None => RidgeSet::default(),
                };
                let source = Source::Imported {
                    id: project.next_import_id(),
                    from: std::path::absolute(file)
                        .map_err(|e| format!("{}: {e}", file.display()))?,
                };
                let part = project.add(name.as_deref(), source, &mesh, ridges)?;
                added.push(format!(
                    "'{}' ({}, {})",
                    project.parts[part].name,
                    count(mesh.triangles.len(), "triangle"),
                    count(project.parts[part].ridges.len(), "ridge")
                ));
                surfaces.push(PartSurface { mesh, quads });
            }
            project
                .write_geometry(&path, &surfaces)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            (path, project, format!("added {}", added.join(", ")))
        }
        ProjectAction::AddBox {
            project: path,
            min,
            max,
            name,
            mesh_size,
        } => {
            let mut project = read_or_new_project(&path)?;
            let source = Source::Box {
                min: vec3(&min)?,
                max: vec3(&max)?,
            };
            let part = add_shape(&mut project, name.as_deref(), source, mesh_size)?;
            let done = format!("added the box '{}'", project.parts[part].name);
            (path, project, done)
        }
        ProjectAction::AddUvSphere {
            project: path,
            center,
            radius,
            segments,
            rings,
            name,
            mesh_size,
        } => {
            let mut project = read_or_new_project(&path)?;
            let source = Source::UvSphere {
                center: vec3(&center)?,
                radius,
                segments,
                rings,
            };
            let part = add_shape(&mut project, name.as_deref(), source, mesh_size)?;
            let done = format!("added the UV sphere '{}'", project.parts[part].name);
            (path, project, done)
        }
        ProjectAction::AddSphere {
            project: path,
            center,
            radius,
            subdivisions,
            name,
            mesh_size,
        } => {
            let mut project = read_or_new_project(&path)?;
            let source = Source::Sphere {
                center: vec3(&center)?,
                radius,
                subdivisions,
            };
            let part = add_shape(&mut project, name.as_deref(), source, mesh_size)?;
            let done = format!("added the sphere '{}'", project.parts[part].name);
            (path, project, done)
        }
        ProjectAction::List {
            project: path,
            json,
        } => {
            let project = read_project(&path)?;
            let listing: Vec<PartListing> = project
                .parts
                .iter()
                .enumerate()
                .map(|(number, part)| PartListing {
                    number,
                    name: &part.name,
                    source: &part.source,
                    visible: part.visible,
                    mesh_size: part.mesh_size,
                    transform: &part.transform,
                    triangles: part.geometry.triangles,
                    ridges: part.ridges.len(),
                })
                .collect();
            if json {
                let parts = project.parts_report();
                println!("{}", serde_json::to_string_pretty(&parts)?);
            } else {
                print_parts(&path, &project, &listing);
            }
            return Ok(());
        }
        ProjectAction::Rename {
            project: path,
            part,
            name,
        } => {
            let mut project = read_project(&path)?;
            let at = find_parts(std::slice::from_ref(&part), &project)?[0];
            let old = project.parts[at].name.clone();
            project.rename(at, &name)?;
            (path, project, format!("part '{old}' is now named '{name}'"))
        }
        ProjectAction::Transform {
            project: path,
            parts,
            scale,
            rotate,
            translate,
            reset,
        } => {
            let mut project = read_project(&path)?;
            let at = find_parts(&parts, &project)?;
            if !reset && scale.is_empty() && rotate.is_empty() && translate.is_empty() {
                return Err("give --scale, --rotate, --translate or --reset".into());
            }
            let scale = match scale.as_slice() {
                [] => None,
                &[s] => Some([s; 3]),
                &[x, y, z] => Some([x, y, z]),
                _ => return Err("--scale takes one factor or three".into()),
            };
            let rotate = three("--rotate", &rotate)?;
            let translate = three("--translate", &translate)?;
            for &part in &at {
                let mut transform = if reset {
                    Transform::IDENTITY
                } else {
                    project.parts[part].transform
                };
                transform.scale = scale.unwrap_or(transform.scale);
                transform.rotate = rotate.unwrap_or(transform.rotate);
                transform.translate = translate.unwrap_or(transform.translate);
                project.set_transform(part, transform)?;
            }
            let names = part_names(&project, &at);
            let done = if reset {
                format!("put back {names}")
            } else {
                format!("transformed {names}")
            };
            (path, project, done)
        }
        ProjectAction::Duplicate {
            project: path,
            part,
            name,
        } => {
            let mut project = read_project(&path)?;
            let at = find_parts(std::slice::from_ref(&part), &project)?[0];
            let copy = project.duplicate(at, name.as_deref())?;
            let done = format!(
                "added part {copy} '{}', a copy of '{}'",
                project.parts[copy].name, project.parts[at].name
            );
            (path, project, done)
        }
        ProjectAction::Show {
            project: path,
            parts,
            opacity,
        } => {
            if let Some(opacity) = opacity
                && !(opacity > 0.0 && opacity <= 1.0)
            {
                return Err(format!("the opacity is above 0 and at most 1, not {opacity}").into());
            }
            let mut project = read_project(&path)?;
            let parts = find_parts(&parts, &project)?;
            for &part in &parts {
                project.parts[part].visible = true;
                if let Some(opacity) = opacity {
                    project.parts[part].opacity = opacity;
                }
            }
            (
                path,
                project,
                format!("{} shown", count(parts.len(), "part")),
            )
        }
        ProjectAction::Hide {
            project: path,
            parts,
        } => {
            let mut project = read_project(&path)?;
            let parts = find_parts(&parts, &project)?;
            for &part in &parts {
                project.parts[part].visible = false;
            }
            (
                path,
                project,
                format!("{} hidden", count(parts.len(), "part")),
            )
        }
        ProjectAction::AddSizeBox {
            project: path,
            min,
            max,
            size,
        } => {
            let shape = RegionShape::Box {
                min: vec3(&min)?,
                max: vec3(&max)?,
            };
            add_size_region(path, shape, size)?
        }
        ProjectAction::AddSizeSphere {
            project: path,
            center,
            radius,
            size,
        } => {
            let shape = RegionShape::Sphere {
                center: vec3(&center)?,
                radius,
            };
            add_size_region(path, shape, size)?
        }
        ProjectAction::AddSizeCylinder {
            project: path,
            from,
            to,
            radius,
            size,
        } => {
            let shape = RegionShape::Cylinder {
                from: vec3(&from)?,
                to: vec3(&to)?,
                radius,
            };
            add_size_region(path, shape, size)?
        }
        ProjectAction::OuterBox {
            project: path,
            min,
            max,
            size,
            none,
        } => {
            let mut project = read_project(&path)?;
            let done = match size.filter(|_| !none) {
                Some(size) => {
                    let outer = OuterBox {
                        min: vec3(&min)?,
                        max: vec3(&max)?,
                        size,
                    };
                    outer.check()?;
                    project.volume_outer_box = Some(outer);
                    let cells = outer.cells();
                    format!(
                        "outer box from {:?} to {:?}: {} by {} by {} cubes of {size}",
                        outer.min,
                        outer.far(),
                        cells[0],
                        cells[1],
                        cells[2]
                    )
                }
                None => {
                    project.volume_outer_box = None;
                    "no outer box".to_string()
                }
            };
            (path, project, done)
        }
        ProjectAction::RemoveSizeRegion {
            project: path,
            region,
        } => {
            let mut project = read_project(&path)?;
            if region >= project.size_regions.len() {
                return Err(format!(
                    "there is no size region {region}: the project has {}",
                    project.size_regions.len()
                )
                .into());
            }
            let removed = project.size_regions.remove(region);
            let done = format!("removed size region {region}, a {}", removed.shape.kind());
            (path, project, done)
        }
        ProjectAction::Remove {
            project: path,
            parts,
        } => {
            let mut project = read_project(&path)?;
            let parts = find_parts(&parts, &project)?;
            let names: Vec<String> = parts
                .iter()
                .rev()
                .map(|&part| format!("'{}'", project.remove(part).name))
                .collect();
            (path, project, format!("removed {}", names.join(", ")))
        }
        ProjectAction::Restore {
            project: path,
            parts,
        } => {
            let mut project = read_project(&path)?;
            let context = |e: penguinmesh_core::Error| format!("{}: {e}", path.display());
            let mut surfaces = project.surfaces(&path).map_err(context)?;
            let mut restored = Vec::new();
            for part in find_parts(&parts, &project)? {
                surfaces[part] = project.restore_part(part)?;
                restored.push(format!(
                    "'{}' ({})",
                    project.parts[part].name,
                    count(surfaces[part].mesh.triangles.len(), "triangle")
                ));
            }
            project.write_geometry(&path, &surfaces).map_err(context)?;
            (
                path,
                project,
                format!("read again from their files: {}", restored.join(", ")),
            )
        }
        ProjectAction::RemoveFaces {
            project: path,
            connected,
        } => {
            let mut project = read_project(&path)?;
            let context = |e: penguinmesh_core::Error| format!("{}: {e}", path.display());
            let mut surfaces = project.surfaces(&path).map_err(context)?;
            let mut seeds: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
            for key in &connected {
                let (part, triangle) = part_triangle(key, &project)?;
                seeds.entry(part).or_default().push(triangle);
            }
            let mut removed = Vec::new();
            for (part, seeds) in seeds {
                let faces = connected_faces(&surfaces[part].mesh, &seeds);
                surfaces[part] = project
                    .remove_faces(part, &surfaces[part], &faces)
                    .map_err(context)?;
                removed.push(format!(
                    "{} of '{}'",
                    count(faces.len(), "face"),
                    project.parts[part].name
                ));
            }
            project.write_geometry(&path, &surfaces).map_err(context)?;
            (path, project, format!("removed {}", removed.join(", ")))
        }
        ProjectAction::Cut {
            project: path,
            axis,
            at,
            keep,
            snap,
            part,
        } => {
            let mut project = read_project(&path)?;
            let context = |e: penguinmesh_core::Error| format!("{}: {e}", path.display());
            let mut surfaces = project.surfaces(&path).map_err(context)?;
            let parts = if part.is_empty() {
                (0..project.parts.len()).collect()
            } else {
                find_parts(&part, &project)?
            };
            let plane = Cut {
                axis,
                at,
                keep_above: keep == Side::Above,
                within: snap,
            };
            let (mut cut, mut removed) = (Vec::new(), Vec::new());
            let mut beside = Beside::default();
            // From the last part on, so that removing one leaves the
            // numbers of those still to cut.
            for &part in parts.iter().rev() {
                let name = project.parts[part].name.clone();
                match project
                    .cut_part(part, &surfaces[part], &plane)
                    .map_err(context)?
                {
                    CutPart::Untouched => {}
                    CutPart::Cut(left, found) => {
                        if let Some(why) = found.refusal() {
                            return Err(format!(
                                "'{name}': {why}; move them onto it with --snap and a \
                                 distance, or cut elsewhere"
                            )
                            .into());
                        }
                        beside = beside.with(found);
                        cut.push(format!(
                            "'{name}' ({} left)",
                            count(left.mesh.triangles.len(), "triangle")
                        ));
                        surfaces[part] = left;
                    }
                    CutPart::Gone => {
                        project.remove(part);
                        surfaces.remove(part);
                        removed.push(format!("'{name}'"));
                    }
                }
            }
            if cut.is_empty() && removed.is_empty() {
                return Err(format!(
                    "nothing is cut at {}: the parts lie on the side that stays",
                    plane_text(axis, at)
                )
                .into());
            }
            if project.parts.is_empty() {
                return Err(format!(
                    "nothing would be left at {}: the parts lie on the side that goes",
                    plane_text(axis, at)
                )
                .into());
            }
            cut.reverse();
            removed.reverse();
            let mut done = format!("cut at {}", plane_text(axis, at));
            if !cut.is_empty() {
                done.push_str(&format!(": {}", cut.join(", ")));
            }
            if !removed.is_empty() {
                done.push_str(&format!(
                    "; removed {}, of which nothing is left",
                    removed.join(", ")
                ));
            }
            for said in beside.describe() {
                done.push_str(&format!("; {said}"));
            }
            project.write_geometry(&path, &surfaces).map_err(context)?;
            (path, project, done)
        }
        ProjectAction::Knife {
            project: path,
            part,
            through,
            from,
            along,
            steps,
            cut_through,
            snap,
        } => {
            let mut project = read_project(&path)?;
            let context = |e: penguinmesh_core::Error| format!("{}: {e}", path.display());
            let mut surfaces = project.surfaces(&path).map_err(context)?;
            let part = find_parts(std::slice::from_ref(&part), &project)?[0];
            let three = |values: &[f64], what: &str| {
                <[f64; 3]>::try_from(values).map_err(|_| format!("{what} takes X,Y,Z"))
            };
            let placed = project.parts[part].transform.apply(&surfaces[part].mesh);
            // A place: a point of the part, or a position.
            let mut given = Vec::with_capacity(through.len());
            for text in &through {
                given.push(if text.contains(',') {
                    let position: std::result::Result<Vec<f64>, _> =
                        text.split(',').map(|x| x.trim().parse::<f64>()).collect();
                    let position = position
                        .map_err(|_| format!("'{text}' is not a position X,Y,Z"))
                        .and_then(|p| three(&p, &format!("the position '{text}'")))?;
                    (None, position)
                } else {
                    let point: u32 = text
                        .parse()
                        .map_err(|_| format!("'{text}' is not the number of a point"))?;
                    let position = placed
                        .points
                        .get(point as usize)
                        .ok_or(format!("the part has no point {point}"))?;
                    (Some(point), *position)
                });
            }
            let name = project.parts[part].name.clone();
            if cut_through && !along.is_empty() {
                return Err("--cut-through takes the position the line is seen from, \
                            --from, not --along"
                    .into());
            }
            let (scored, line) = if along.is_empty() {
                // As the part is seen from a position: the places tell
                // where the line is drawn, on the part or beside it.
                let eye = three(&from, "--from")?;
                let look = |at: [f64; 3]| [0, 1, 2].map(|k| at[k] - eye[k]);
                if cut_through {
                    // The corners of the line: a point of the part is one
                    // the line goes through.
                    let corners: Vec<Glance> = given
                        .iter()
                        .map(|&(point, position)| Glance {
                            direction: look(position),
                            place: point.map(Place::Point),
                        })
                        .collect();
                    project.score_part(part, &surfaces[part], |mesh| {
                        score_through_within(mesh, eye, &corners, snap)
                    })
                } else {
                    let pieces: Vec<Vec<Glance>> = given
                        .windows(2)
                        .map(|w| Glance::along(&placed, eye, look(w[0].1), look(w[1].1), steps))
                        .collect();
                    project.score_part(part, &surfaces[part], |mesh| score_seen(mesh, eye, &pieces))
                }
            } else {
                let sight = Sight::Along(three(&along, "--along")?);
                let tree = Bvh::new(
                    (placed.triangles.iter())
                        .map(|t| t.map(|v| placed.points[v as usize]))
                        .collect(),
                );
                let places: Vec<Place> = given
                    .iter()
                    .map(|&(point, position)| match point {
                        Some(point) => Some(Place::Point(point)),
                        None => Place::near_within(&placed, &tree, position, snap),
                    })
                    .collect::<Option<_>>()
                    .ok_or("the part has no faces")?;
                project.score_part(part, &surfaces[part], |mesh| {
                    score_within(mesh, &places, sight, snap)
                })
            }
            .map_err(context)?;
            let skipped = match line.skipped {
                0 => String::new(),
                n => format!(
                    "; {} of it {} left out, where the surface does not go on under the line",
                    count(n, "stretch"),
                    words::noun(n, "was")
                ),
            };
            // Every line as its points, the lines apart.
            let numbers: Vec<String> = (line.lines.iter())
                .map(|line| {
                    let numbers: Vec<String> = line.iter().map(u32::to_string).collect();
                    format!("points {}", numbers.join(","))
                })
                .collect();
            let numbers = numbers.join("; ");
            let done = match scored {
                Some(surface) => {
                    let lines = match line.lines.len() {
                        1 => "a line".to_string(),
                        n => format!("{n} lines"),
                    };
                    let done = format!(
                        "scored {lines} into '{name}' ({}): {numbers}{skipped}",
                        count(surface.mesh.triangles.len(), "triangle"),
                    );
                    surfaces[part] = surface;
                    done
                }
                None => format!("the line runs along edges of '{name}' already: {numbers}"),
            };
            project.write_geometry(&path, &surfaces).map_err(context)?;
            (path, project, done)
        }
        ProjectAction::Borders {
            project: path,
            json,
        } => {
            let (project, assembly) = open_project(&path)?;
            let borders = cap::borders(&assembly.mesh);
            let parts = |border: &cap::Border| -> Vec<String> {
                let mut parts: Vec<usize> = border
                    .edges
                    .iter()
                    .flat_map(|&(a, b)| assembly.parts_of_edge(a, b))
                    .collect();
                parts.sort_unstable();
                parts.dedup();
                let names = parts.iter().map(|&part| project.parts[part].name.clone());
                names.collect()
            };
            if json {
                let list = assembly.borders_report(&project, &borders);
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                println!("file     {}", path.display());
                println!("borders  {}", borders.len());
                if !borders.is_empty() {
                    println!();
                    println!("border   edges  plane            parts");
                }
                for (number, border) in borders.iter().enumerate() {
                    let plane = border
                        .plane
                        .map_or("-".to_string(), |(axis, at)| plane_text(axis, at));
                    println!(
                        "{number:>6}  {:>6}  {plane:<15}  {}",
                        border.edges.len(),
                        parts(border).join(", ")
                    );
                }
            }
            return Ok(());
        }
        ProjectAction::Fill {
            project: path,
            border,
            name,
        } => {
            let mut project = read_project(&path)?;
            let context = |e: penguinmesh_core::Error| format!("{}: {e}", path.display());
            let mut surfaces = project.surfaces(&path).map_err(context)?;
            let assembly = project.assemble(&surfaces);
            let borders = cap::borders(&assembly.mesh);
            let chosen: Vec<&cap::Border> = if border.is_empty() {
                borders.iter().filter(|b| b.plane.is_some()).collect()
            } else {
                border
                    .iter()
                    .map(|&number| {
                        borders.get(number).ok_or_else(|| {
                            format!(
                                "there is no border {number}; `pmesh project borders` lists them"
                            )
                        })
                    })
                    .collect::<std::result::Result<_, _>>()?
            };
            if chosen.is_empty() {
                return Err(
                    "no border lies in a plane across an axis; `pmesh project borders` lists them"
                        .into(),
                );
            }
            let closed = project
                .close_borders(&surfaces, &assembly, &chosen, name.as_deref())
                .map_err(context)?;
            let mut done = format!(
                "closed {} with part '{}' ({})",
                count(chosen.len(), "border"),
                project.parts[closed.cap].name,
                count(closed.surface.mesh.triangles.len(), "triangle")
            );
            if !closed.turned.is_empty() {
                let names: Vec<String> = closed
                    .turned
                    .iter()
                    .map(|(part, _)| format!("'{}'", project.parts[*part].name))
                    .collect();
                done.push_str(&format!(
                    "; turned over the faces of {} that faced the other way than the \
                     outermost border asks",
                    names.join(", ")
                ));
            }
            for (part, surface) in closed.turned {
                surfaces[part] = surface;
            }
            surfaces.push(closed.surface);
            project.write_geometry(&path, &surfaces).map_err(context)?;
            (path, project, done)
        }
        ProjectAction::Export {
            project: path,
            output,
            part,
            ascii,
        } => {
            let (project, assembly) = open_project(&path)?;
            let at = find_parts(std::slice::from_ref(&part), &project)?[0];
            let mesh = assembly.part_mesh(at);
            write_surface_with(&output, &mesh, None, encoding(ascii))?;
            let written = format!(
                "part '{}' ({})",
                project.parts[at].name,
                count(mesh.triangles.len(), "triangle")
            );
            println!("wrote {}: {written}", output.display());
            return Ok(());
        }
        ProjectAction::Detect {
            project: path,
            part,
            feature_angle,
            corner_angle,
        } => {
            let mut project = read_project(&path)?;
            let surfaces = project
                .surfaces(&path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let parts = if part.is_empty() {
                (0..project.parts.len()).collect()
            } else {
                find_parts(&part, &project)?
            };
            let options = RidgeOptions {
                feature_angle_deg: feature_angle,
                corner_angle_deg: corner_angle,
            };
            let mut count = 0;
            for &part in &parts {
                // Ridges are found on the part as it is placed: scaling
                // differently along the axes changes the angles.
                let placed = project.parts[part].transform.apply(&surfaces[part].mesh);
                let ridges = RidgeSet::detect(&placed, &options);
                count += ridges.len();
                project.set_ridges(part, &surfaces[part].mesh, ridges)?;
            }
            let done = format!(
                "detected {} on {}",
                words::count(count, "ridge"),
                words::count(parts.len(), "part")
            );
            (path, project, done)
        }
        ProjectAction::AddRidge {
            project: path,
            part,
            through,
            shortest,
            along,
            straight,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let part = find_parts(std::slice::from_ref(&part), &project)?[0];
            let own = &assembly.points[part];
            let given = if along.is_empty() { &through } else { &along };
            if given.len() < 2 || (!along.is_empty() && along.len() != 2) {
                return Err("a line needs at least two points, an edge two".into());
            }
            if let Some(p) = given.iter().find(|&&p| p as usize >= own.len()) {
                return Err(format!("part '{}' has no point {p}", project.parts[part].name).into());
            }
            let asked = given;
            let given: Vec<u32> = asked.iter().map(|&p| own[p as usize]).collect();
            let mesh = &assembly.mesh;
            let net = EdgeNet::new(mesh);
            let line = if along.is_empty() {
                let cost = if shortest {
                    PathCost::Shortest
                } else {
                    PathCost::Magnet
                };
                let mut line = vec![given[0]];
                for (pair, asked) in given.windows(2).zip(asked.windows(2)) {
                    let piece = net.path(mesh, pair[0], pair[1], cost).ok_or_else(|| {
                        format!(
                            "points {} and {} are not connected by mesh edges",
                            asked[0], asked[1]
                        )
                    })?;
                    line.extend_from_slice(&piece[1..]);
                }
                line
            } else {
                let (a, b) = (given[0], given[1]);
                if net.path(mesh, a, b, PathCost::Shortest).map(|p| p.len()) != Some(2) {
                    return Err(format!(
                        "points {} and {} are not the ends of a mesh edge",
                        along[0], along[1]
                    )
                    .into());
                }
                let options = RidgeOptions::default();
                let crease = (!straight).then_some(options.feature_angle_deg);
                assembly.ridges.line_through_edge(
                    &net,
                    mesh,
                    (a, b),
                    options.corner_angle_deg,
                    crease,
                )
            };
            let mut ridges = assembly.ridges.clone();
            let before = ridges.len();
            if !ridges.add(mesh, &line) {
                return Err("the line follows existing ridges; nothing to add".into());
            }
            project.take_ridges(&assembly, &ridges)?;
            let done = format!(
                "added a line through {}; {}, was {before}",
                count(line.len(), "point"),
                count(ridges.len(), "ridge")
            );
            (path, project, done)
        }
        ProjectAction::RemoveRidge {
            project: path,
            ridge,
            join_angle,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let mut ridges = assembly.ridges.clone();
            let ridge = find_ridges(&ridge, &ridges)?;
            let before = ridges.len();
            let stay = ridges.remove(&assembly.mesh, &ridge, join_angle, &assembly.bounds);
            project.take_ridges(&assembly, &ridges)?;
            let mut done = format!("{}, was {before}", count(ridges.len(), "ridge"));
            if stay > 0 {
                // ADR 0019.
                done.push_str(&format!(
                    "; {stay} of those to remove {} where {} along the border of a part, \
                     which always has a ridge",
                    if stay == 1 { "stays" } else { "stay" },
                    if stay == 1 { "it runs" } else { "they run" }
                ));
            }
            (path, project, done)
        }
        ProjectAction::Link {
            project: path,
            ridge,
            same,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let mut ridges = assembly.ridges.clone();
            let at = find_ridges(&ridge, &ridges)?;
            let id = ridges.link(&assembly.mesh, &at, same)?;
            project.take_ridges(&assembly, &ridges)?;
            let linked: Vec<u32> = (ridges.linked(at[0]).into_iter())
                .map(|r| ridges.lines()[r].id)
                .collect();
            let same = match same {
                LinkSame::Segments => "number of segments",
                LinkSame::Size => "segment length",
            };
            let done = format!(
                "link {id}: {} have the same {same}",
                numbered("ridge", &linked, usize::MAX)
            );
            (path, project, done)
        }
        ProjectAction::Unlink {
            project: path,
            ridge,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let mut ridges = assembly.ridges.clone();
            let at = find_ridges(&ridge, &ridges)?;
            let ids: Vec<u32> = at.iter().map(|&r| ridges.lines()[r].id).collect();
            ridges.unlink(&at);
            project.take_ridges(&assembly, &ridges)?;
            let done = format!(
                "{} {} in no link",
                numbered("ridge", &ids, usize::MAX),
                if ids.len() == 1 { "is" } else { "are" }
            );
            (path, project, done)
        }
        ProjectAction::Reverse {
            project: path,
            ridge,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let mut ridges = assembly.ridges.clone();
            let at = find_ridges(&ridge, &ridges)?;
            ridges.reverse_growth(&at);
            project.take_ridges(&assembly, &ridges)?;
            let ids: Vec<u32> = (at.iter())
                .filter(|&&r| !ridges.lines()[r].rule.locked)
                .map(|&r| ridges.lines()[r].id)
                .collect();
            let done = format!(
                "{} {} the other way",
                numbered("ridge", &ids, usize::MAX),
                if ids.len() == 1 { "grows" } else { "grow" }
            );
            (path, project, done)
        }
        ProjectAction::NameRidge {
            project: path,
            ridge,
            name,
            clear: _,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let mut ridges = assembly.ridges.clone();
            let at = find_ridges(std::slice::from_ref(&ridge), &ridges)?[0];
            ridges.set_name(at, name.as_deref())?;
            let id = ridges.lines()[at].id;
            project.take_ridges(&assembly, &ridges)?;
            let done = match &name {
                Some(name) => format!("ridge {id} is now named '{name}'"),
                None => format!("ridge {id} has no name now"),
            };
            (path, project, done)
        }
        ProjectAction::Layers {
            project: path,
            ridges: keys,
            side,
            first_height,
            growth,
            layers,
            remove,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let mut ridges = assembly.ridges.clone();
            let at = find_ridges(&keys, &ridges)?;
            let wanted: Vec<RidgeSide> = match side.as_str() {
                "both" => RidgeSide::BOTH.to_vec(),
                word => vec![word.parse::<RidgeSide>()?],
            };
            let setting = match (first_height, layers) {
                (Some(first_height), Some(layers)) if !remove => {
                    let setting = LayerSetting {
                        first_height,
                        growth,
                        layers,
                    };
                    setting.check()?;
                    Some(setting)
                }
                _ => None,
            };
            let graph = assembly.graph(&ridges);
            let sides = ridge_sides(&assembly.mesh, &graph);
            let mut done = Vec::new();
            for &r in &at {
                let line = &ridges.lines()[r];
                let mut layers_of = line.layers;
                let mut any = false;
                for &side in &wanted {
                    let Some(patch) = sides[r][side.index()] else {
                        if wanted.len() == 1 {
                            return Err(format!(
                                "ridge {} has no patch of its own on its {side} side",
                                line.id
                            )
                            .into());
                        }
                        continue;
                    };
                    layers_of.set(side, setting);
                    any = true;
                    done.push(match setting {
                        Some(x) => format!(
                            "ridge {} {side} (patch {patch}): first height {}, growth {}, \
                             at most {}, {} thick",
                            line.id,
                            x.first_height,
                            x.growth,
                            count(x.layers as usize, "layer"),
                            x.total()
                        ),
                        None => format!("ridge {} {side} (patch {patch}): no layers", line.id),
                    });
                }
                if !any {
                    return Err(
                        format!("ridge {} has no side with a patch of its own", line.id).into(),
                    );
                }
                ridges.set_layers(r, layers_of);
            }
            project.take_ridges(&assembly, &ridges)?;
            (path, project, done.join("\n"))
        }
        ProjectAction::Fan {
            project: path,
            ridges: keys,
            parts,
            remove,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let mut ridges = assembly.ridges.clone();
            let at = find_ridges(&keys, &ridges)?;
            let fan = if remove { None } else { parts };
            if fan == Some(0) {
                return Err("a fan has one part or more".into());
            }
            let mut done = Vec::new();
            for &r in &at {
                ridges.set_fan(r, fan);
                let id = ridges.lines()[r].id;
                done.push(match fan {
                    Some(parts) => {
                        format!("ridge {id}: a fan of {}", count(parts as usize, "part"))
                    }
                    None => format!("ridge {id}: no fan"),
                });
            }
            project.take_ridges(&assembly, &ridges)?;
            (path, project, done.join("\n"))
        }
        ProjectAction::LayerEnd {
            project: path,
            corner,
            patch,
            end,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let graph = assembly.graph(&assembly.ridges);
            let point =
                graph.corners.get(corner).map(|c| c.point).ok_or_else(|| {
                    format!("there is no corner {corner}; `pmesh ridges` lists them")
                })?;
            let at = find_patches(std::slice::from_ref(&patch), &project, &assembly, &graph)?[0];
            let (along, how) = match end.as_str() {
                "along" => (Some(true), "along the ridge beside them"),
                "not-along" => (Some(false), "not along the ridge beside them"),
                "auto" => (None, "as the angle there decides"),
                other => {
                    return Err(format!(
                        "'{other}' is not how layers end: along, not-along or auto"
                    )
                    .into());
                }
            };
            project.set_corner_end(&assembly, &graph, point, at, along)?;
            let done = format!("corner {corner}, patch {at}: the layers end {how}");
            (path, project, done)
        }
        ProjectAction::PatchLayers {
            project: path,
            patches: keys,
            first_height,
            growth,
            layers,
            remove,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let graph = assembly.graph(&assembly.ridges);
            let setting = match (first_height, layers) {
                (Some(first_height), Some(layers)) if !remove => Some(LayerSetting {
                    first_height,
                    growth,
                    layers,
                }),
                _ => None,
            };
            let mut done = Vec::new();
            for at in find_patches(&keys, &project, &assembly, &graph)? {
                project.set_patch_layers(&assembly, &graph, at, setting)?;
                let (part, triangle) = assembly
                    .patch_key(&graph, at)
                    .expect("a patch found has a key");
                let name = &project.parts[part].name;
                done.push(match setting {
                    Some(s) => format!(
                        "patch {at} ({name}:{triangle}): {} from {}, growing by {}",
                        count(s.layers as usize, "layer"),
                        s.first_height,
                        s.growth
                    ),
                    None => format!("patch {at} ({name}:{triangle}): no layers"),
                });
            }
            (path, project, done.join("\n"))
        }
        ProjectAction::PatchBoundary {
            project: path,
            patches: keys,
            name,
            remove,
        } => {
            let (mut project, assembly) = open_project(&path)?;
            let graph = assembly.graph(&assembly.ridges);
            let name = name.filter(|_| !remove);
            let mut done = Vec::new();
            for at in find_patches(&keys, &project, &assembly, &graph)? {
                project.set_patch_boundary(&assembly, &graph, at, name.as_deref())?;
                let (part, triangle) = assembly
                    .patch_key(&graph, at)
                    .expect("a patch found has a key");
                let of = &project.parts[part].name;
                done.push(match &name {
                    Some(name) => format!("patch {at} ({of}:{triangle}): boundary '{name}'"),
                    None => format!("patch {at} ({of}:{triangle}): boundary named by its part"),
                });
            }
            (path, project, done.join("\n"))
        }
        ProjectAction::Set {
            project: path,
            size,
            part,
            mesh_size,
            no_mesh_size,
            curved,
            patch,
            patch_method,
            surface_max_size,
            surface_growth,
            quad_threshold,
            volume_max_size,
            no_volume_max_size,
            volume_growth,
            volume_cubes,
            volume_joining,
            volume_improve_angle,
            volume_improve_rounds,
            ridge,
            segments,
            ridge_size,
            auto,
            growth,
            lock,
            unlock,
            ridge_curved,
        } => {
            let (mut project, mut assembly) = open_project(&path)?;
            let sized = mesh_size.is_some() || no_mesh_size;
            if !part.is_empty() && !sized && curved.is_none() {
                return Err("give --mesh-size, --no-mesh-size or --curved for the parts".into());
            }
            if !patch.is_empty() && patch_method.is_none() && curved.is_none() {
                return Err("give --patch-method or --curved for the patches".into());
            }
            if curved.is_some() && part.is_empty() && patch.is_empty() {
                return Err("give the parts (--part) or the patches (--patch) for --curved".into());
            }
            for part in find_parts(&part, &project)? {
                if sized {
                    project.set_mesh_size(part, mesh_size)?;
                    assembly.mesh_sizes[part] = mesh_size;
                }
                if let Some(curved) = curved {
                    project.set_curved(part, curved);
                }
            }
            if let Some(size) = surface_max_size {
                if !(size.is_finite() && size > 0.0) {
                    return Err(
                        format!("the largest edge length must be positive, not {size}").into(),
                    );
                }
                project.surface_max_size = Some(size);
            }
            if let Some(growth) = surface_growth {
                if !(growth.is_finite() && growth >= 0.0) {
                    return Err(format!("the growth must not be negative, not {growth}").into());
                }
                project.surface_growth = Some(growth);
            }
            if let Some(quality) = quad_threshold {
                if !(0.0..=1.0).contains(&quality) {
                    return Err(format!(
                        "the least angle quality of a quadrilateral must be from 0 to 1, not {quality}"
                    )
                    .into());
                }
                project.quad_threshold = Some(quality);
            }
            if let Some(size) = volume_max_size {
                if !(size > 0.0 && size.is_finite()) {
                    return Err(
                        "the largest edge length of the volume mesh must be positive".into(),
                    );
                }
                project.volume_max_size = Some(size);
            }
            if no_volume_max_size {
                project.volume_max_size = None;
            }
            if let Some(growth) = volume_growth {
                if !(growth >= 0.0 && growth.is_finite()) {
                    return Err("the growth of the volume mesh must not be negative".into());
                }
                project.volume_growth = Some(growth);
            }
            if let Some(cubes) = volume_cubes {
                project.volume_cubes = cubes;
            }
            if let Some(joining) = volume_joining {
                project.volume_joining = joining;
            }
            if let Some(angle) = volume_improve_angle {
                if !(angle > 0.0 && angle < 90.0) {
                    return Err(
                        "the angle of the quality improvement must be between 0 and 90 degrees"
                            .into(),
                    );
                }
                project.volume_improve_angle = Some(angle);
            }
            if let Some(rounds) = volume_improve_rounds {
                project.volume_improve_rounds = Some(rounds);
            }
            let mesh = &assembly.mesh;
            let mut ridges = assembly.ridges.clone();
            let ridge = find_ridges(&ridge, &ridges)?;
            if let Some(size) = size {
                if !(size.is_finite() && size > 0.0) {
                    return Err(format!("the segment size must be positive, not {size}").into());
                }
                project.segment_size = Some(size);
                ridges.follow_size();
            }
            let changes = auto || segments.is_some() || ridge_size.is_some() || growth.is_some();
            // A change to a ridge is a change to the ridges linked to it,
            // which set_rule and change_rules make (core link).
            for &i in &ridge {
                let line = &ridges.lines()[i];
                if line.rule.locked && changes && !unlock {
                    return Err(format!("ridge {} is locked; unlock it first", line.id).into());
                }
                if unlock {
                    let rule = RidgeRule {
                        locked: false,
                        ..line.rule
                    };
                    ridges.set_rule(i, rule);
                }
                if let Some(curved) = ridge_curved {
                    ridges.set_curved(i, curved);
                }
            }
            if changes {
                ridges.change_rules(mesh, &ridge, |rule| {
                    if auto || ridge_size.is_some() {
                        rule.segments = None;
                        rule.size = ridge_size;
                    }
                    if segments.is_some() {
                        rule.segments = segments;
                        rule.size = None;
                    }
                    if let Some(growth) = growth {
                        rule.ratio = growth;
                    }
                });
            }
            if lock {
                for &i in &ridge {
                    let rule = RidgeRule {
                        locked: true,
                        ..ridges.lines()[i].rule
                    };
                    ridges.set_rule(i, rule);
                }
            }
            // Report mistakes such as a negative size before writing.
            ridges.check(mesh)?;
            if let Some(size) = project.segment_size {
                let sizes = assembly.ridge_sizes(&ridges, size);
                let points = distribute_points_by(mesh, &ridges, &sizes)?;
                let linked = ridges.linked_rules(mesh, &sizes);
                // A ridge locked while following the size keeps the count it
                // has; a linked one, the count or the segment length of its
                // link.
                for &i in &ridge {
                    let mut rule = ridges.lines()[i].rule;
                    if !rule.locked {
                        continue;
                    }
                    if ridges.lines()[i].link.is_some() {
                        (rule.segments, rule.size) = (linked[i].segments, linked[i].size);
                    } else if rule.segments.is_none() {
                        rule.segments = Some(points[i].points.len() as u32 - 1);
                        rule.size = None;
                    }
                    ridges.set_rule(i, rule);
                }
            } else if lock {
                return Err("set a segment size with --size before locking ridges".into());
            }
            // The patches, after the ridges: whether a patch can be a
            // structured grid depends on their division as it is now
            // (quad-surface-meshing 6.1).
            let graph = assembly.graph(&ridges);
            let mut patches_set = Vec::new();
            let to_set = find_patches(&patch, &project, &assembly, &graph)?;
            let grids_before = assembly.patch_methods(&graph);
            let any_grid = patch_method == Some(PatchMethod::StructuredQuads)
                || grids_before.contains(&PatchMethod::StructuredQuads);
            let obstacles = match project.segment_size {
                Some(size) if any_grid => {
                    let sizes = assembly.ridge_sizes(&ridges, size);
                    let kept = assembly.ridges_kept(&graph);
                    let grid = distribute_points_keeping(mesh, &ridges, &sizes, &kept)?;
                    Some(structured_grid_obstacles(mesh, &graph, &grid)?)
                }
                _ => None,
            };
            if let Some(method) = patch_method {
                if method == PatchMethod::StructuredQuads {
                    let Some(obstacles) = &obstacles else {
                        return Err("set a segment size with --size before making patches \
                                    structured grids: whether a patch can be one depends on \
                                    the numbers of segments of its ridges"
                            .into());
                    };
                    let refused: Vec<String> = to_set
                        .iter()
                        .filter_map(|&at| {
                            let reason = obstacles[at].as_ref()?;
                            Some(format!(
                                "{} cannot be a structured grid: {reason}",
                                assembly.patch_name(&graph, at)
                            ))
                        })
                        .collect();
                    if !refused.is_empty() {
                        return Err(format!("{}\nnothing was changed", refused.join("\n")).into());
                    }
                }
                for &at in &to_set {
                    project.set_patch_method(&assembly, &graph, at, method)?;
                    let (part, triangle) = assembly
                        .patch_key(&graph, at)
                        .expect("a patch found has a key");
                    patches_set.push(format!(
                        "patch {at} ({}:{triangle}) {method}",
                        project.parts[part].name
                    ));
                }
            }
            if let Some(curved) = curved {
                for &at in &to_set {
                    project.set_patch_curved(&assembly, &graph, at, curved)?;
                    let (part, triangle) = assembly
                        .patch_key(&graph, at)
                        .expect("a patch found has a key");
                    patches_set.push(format!(
                        "patch {at} ({}:{triangle}) {}",
                        project.parts[part].name,
                        if curved { "curved" } else { "not curved" }
                    ));
                }
            }
            // Patches set before that this change leaves unable to be
            // grids stay set: generating will fail with the same reason.
            let mut broken = Vec::new();
            if let Some(obstacles) = &obstacles {
                for (at, method) in grids_before.iter().enumerate() {
                    let stays = !(to_set.contains(&at) && patch_method.is_some());
                    if *method == PatchMethod::StructuredQuads
                        && stays
                        && let Some(reason) = &obstacles[at]
                    {
                        broken.push(format!(
                            "warning: {} is set to structured-quads and cannot be a \
                             structured grid: {reason}",
                            assembly.patch_name(&graph, at)
                        ));
                    }
                }
            }
            project.take_ridges(&assembly, &ridges)?;
            let mut done = format!("set the sizes; {} changed", count(ridge.len(), "ridge"));
            match curved.filter(|_| !part.is_empty()) {
                Some(true) => done += "; the parts' surface mesh goes onto their curved surface",
                Some(false) => done += "; the parts' surface mesh stays on their flat triangles",
                None => {}
            }
            if !patches_set.is_empty() {
                done = format!("{done}; {}", patches_set.join(", "));
            }
            for warning in &broken {
                done = format!("{done}\n{warning}");
            }
            (path, project, done)
        }
    };
    project
        .write(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    println!("wrote {}: {done}", path.display());
    Ok(())
}

/// Add a basic shape as a part, with the ridges found by detection and
/// the given mesh size or the suggested one.
fn add_shape(
    project: &mut Project,
    name: Option<&str>,
    source: Source,
    mesh_size: Option<f64>,
) -> Result<usize> {
    let mesh = source.surface()?.mesh;
    let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
    let size = mesh_size.or(source.suggested_mesh_size());
    let part = project.add(name, source, &mesh, ridges)?;
    project.set_mesh_size(part, size)?;
    Ok(part)
}

fn read_recipe(path: &Path, mesh: &TriMesh) -> Result<Recipe> {
    let context = |e| format!("{}: {e}", path.display());
    let recipe = Recipe::read(path, mesh).map_err(context)?;
    recipe.check(mesh).map_err(context)?;
    Ok(recipe)
}

fn print_parts(file: &Path, project: &Project, parts: &[PartListing]) {
    println!("file          {}", file.display());
    if let Some(size) = project.segment_size {
        println!("segment size  {size}");
    }
    println!("parts         {}", parts.len());
    if let Some(outer) = &project.volume_outer_box {
        let cells = outer.cells();
        println!(
            "outer box     {:?} to {:?}: {} by {} by {} cubes of {}",
            outer.min,
            outer.far(),
            cells[0],
            cells[1],
            cells[2],
            outer.size
        );
    }
    if !project.size_regions.is_empty() {
        println!();
        println!("size region  size       shape");
        for (number, region) in project.size_regions.iter().enumerate() {
            let shape = match region.shape {
                RegionShape::Box { min, max } => format!("box {min:?} to {max:?}"),
                RegionShape::Sphere { center, radius } => {
                    format!("sphere at {center:?}, radius {radius}")
                }
                RegionShape::Cylinder { from, to, radius } => {
                    format!("cylinder from {from:?} to {to:?}, radius {radius}")
                }
            };
            println!("{number:>11}  {:<9}  {shape}", region.size);
        }
    }
    if parts.is_empty() {
        return;
    }
    println!();
    println!("part  name              triangles  ridges  shown  mesh size  source");
    for part in parts {
        let source = match part.source {
            Source::Imported { from, .. } => format!("imported from {}", from.display()),
            Source::Box { min, max } => format!("box {min:?} to {max:?}"),
            Source::Sphere {
                center,
                radius,
                subdivisions,
            } => format!("sphere at {center:?}, radius {radius}, split {subdivisions} times"),
            Source::UvSphere {
                center,
                radius,
                segments,
                rings,
            } => format!(
                "UV sphere at {center:?}, radius {radius}, {segments} segments, {rings} rings"
            ),
        };
        let size = part
            .mesh_size
            .map_or_else(|| "project".to_string(), |size| size.to_string());
        let t = part.transform;
        let source = if t.is_identity() {
            source
        } else {
            format!(
                "{source}, scaled {:?}, turned {:?} degrees, moved {:?}",
                t.scale, t.rotate, t.translate
            )
        };
        println!(
            "{:>4}  {:<16}  {:>9}  {:>6}  {:<5}  {size:<9}  {source}",
            part.number,
            part.name,
            part.triangles,
            part.ridges,
            if part.visible { "yes" } else { "no" }
        );
    }
}

/// Three numbers given as X,Y,Z, if any.
fn three(option: &str, values: &[f64]) -> Result<Option<[f64; 3]>> {
    match values {
        [] => Ok(None),
        &[x, y, z] => Ok(Some([x, y, z])),
        _ => Err(format!("{option} takes three numbers, X,Y,Z").into()),
    }
}

/// The names of parts, quoted, for a message.
fn part_names(project: &Project, parts: &[usize]) -> String {
    let names: Vec<String> = parts
        .iter()
        .map(|&part| format!("'{}'", project.parts[part].name))
        .collect();
    names.join(", ")
}

/// Positions in the ridge list of the ridges given by number or name.
fn find_ridges(keys: &[String], ridges: &RidgeSet) -> Result<Vec<usize>> {
    keys.iter()
        .map(|key| {
            ridges.find(key).ok_or_else(|| {
                format!("there is no ridge '{key}'; `pmesh ridges` lists numbers and names").into()
            })
        })
        .collect()
}

fn write_point_lines(path: &Path, ridges: &[RidgePoints]) -> Result<()> {
    let context = |e: &dyn Error| format!("{}: {e}", path.display());
    let mut points = Vec::new();
    let mut lines: Vec<Vec<u32>> = Vec::new();
    for ridge in ridges {
        let start = points.len() as u32;
        points.extend_from_slice(&ridge.points);
        lines.push((start..points.len() as u32).collect());
    }
    let lines: Vec<&[u32]> = lines.iter().map(Vec::as_slice).collect();
    let ids: Vec<f64> = (0..lines.len()).map(|i| i as f64).collect();
    let cell_data = [CellData {
        name: "ridge",
        values: &ids,
    }];
    let mut w = BufWriter::new(File::create(path).map_err(|e| context(&e))?);
    write_vtk_lines(&mut w, &points, &lines, &cell_data).map_err(|e| context(&e))?;
    w.flush().map_err(|e| context(&e))?;
    Ok(())
}

fn print_points(file: &Path, r: &PointsReport) {
    println!("file           {}", file.display());
    println!("segment size   {}", r.size);
    println!("grid points    {}", r.points);
    println!("segments       {}", r.segments);
    println!("max deviation  {:.4}", r.max_deviation);
    if r.ridges.is_empty() {
        return;
    }
    println!();
    println!("ridge  segments  min spacing  max spacing   deviation  rule");
    for ridge in &r.ridges {
        println!(
            "{:>5}  {:>8}  {:>11.4}  {:>11.4}  {:>10.4}  {}",
            ridge.id,
            ridge.segments,
            ridge.min_spacing,
            ridge.max_spacing,
            ridge.deviation,
            if ridge.own_rule { "own" } else { "" }
        );
    }
}

fn write_ridge_lines(path: &Path, mesh: &TriMesh, graph: &RidgeGraph) -> Result<()> {
    let context = |e: &dyn Error| format!("{}: {e}", path.display());
    let lines: Vec<&[u32]> = graph.ridges.iter().map(|r| r.points.as_slice()).collect();
    let ids: Vec<f64> = (0..lines.len()).map(|i| i as f64).collect();
    let cell_data = [CellData {
        name: "ridge",
        values: &ids,
    }];
    let mut w = BufWriter::new(File::create(path).map_err(|e| context(&e))?);
    write_vtk_lines(&mut w, &mesh.points, &lines, &cell_data).map_err(|e| context(&e))?;
    w.flush().map_err(|e| context(&e))?;
    Ok(())
}

fn join(ids: &[u32]) -> String {
    let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
    ids.join(" ")
}

fn print_ridges(file: &Path, r: &RidgeReport) {
    let closed = r.ridges.iter().filter(|ridge| ridge.closed).count();
    println!("file     {}", file.display());
    println!("corners  {}", r.corners.len());
    println!("ridges   {}  ({closed} closed)", r.ridges.len());
    println!("patches  {}", r.patches.len());

    if !r.ridges.is_empty() {
        println!();
        println!("ridge  segments      length  corners    left  right  name");
        let patch = |p: Option<u32>| p.map_or("-".to_string(), |p| p.to_string());
        for ridge in &r.ridges {
            let corners = match ridge.corners {
                Some([start, end]) => format!("{start} - {end}"),
                None => "closed".to_string(),
            };
            println!(
                "{:>5}  {:>8}  {:>10.4}  {:<9}  {:>4}  {:>5}  {}",
                ridge.id,
                ridge.segments,
                ridge.length,
                corners,
                patch(ridge.left),
                patch(ridge.right),
                ridge.name.as_deref().unwrap_or("")
            );
        }
        // The links, with the ridges in each, and those of them that run
        // the other way.
        let mut links: BTreeMap<u32, (LinkSame, Vec<u32>, Vec<u32>)> = BTreeMap::new();
        for ridge in &r.ridges {
            if let Some(link) = ridge.link {
                let entry = links
                    .entry(link.id)
                    .or_insert((link.same, Vec::new(), Vec::new()));
                entry.1.push(ridge.id);
                if link.reversed {
                    entry.2.push(ridge.id);
                }
            }
        }
        if !links.is_empty() {
            let words = |ids: &[u32]| -> String {
                let words: Vec<String> = ids.iter().map(u32::to_string).collect();
                if words.is_empty() {
                    "-".to_string()
                } else {
                    words.join(" ")
                }
            };
            println!();
            println!("link  same      ridges / running the other way");
            for (id, (same, ridges, other_way)) in &links {
                println!(
                    "{id:>4}  {:<8}  {} / {}",
                    same.word(),
                    words(ridges),
                    words(other_way)
                );
            }
        }
        let layered: Vec<_> = r
            .ridges
            .iter()
            .filter(|ridge| !ridge.layers.is_empty())
            .collect();
        if !layered.is_empty() {
            println!();
            println!("ridge  side   patch  first height  growth  layers   thickness");
            for ridge in layered {
                for side in RidgeSide::BOTH {
                    let Some(x) = ridge.layers.side(side) else {
                        continue;
                    };
                    let patch = match side {
                        RidgeSide::Left => ridge.left,
                        RidgeSide::Right => ridge.right,
                    };
                    println!(
                        "{:>5}  {:<5}  {:>5}  {:>12}  {:>6}  {:>6}  {:>10.4}",
                        ridge.id,
                        side,
                        patch.map_or("-".to_string(), |p| p.to_string()),
                        x.first_height,
                        x.growth,
                        x.layers,
                        x.total()
                    );
                }
            }
        }
        if !r.layer_ends.is_empty() {
            println!();
            println!("corner  patch    angle  ridges     layers end");
            for end in &r.layer_ends {
                let how = if end.along {
                    "along the ridge beside"
                } else {
                    "not along it"
                };
                let by = match end.set {
                    Some(_) => "set",
                    None => "by the angle",
                };
                println!(
                    "{:>6}  {:>5}  {:>7.2}  {:>4} {:>4}  {how} ({by})",
                    end.corner, end.patch, end.angle, end.ridges[0], end.ridges[1]
                );
            }
        }
    }

    println!();
    let keyed = r.patches.iter().any(|patch| patch.part.is_some());
    // Whether the patch can be a structured grid, where it is known.
    let grids = r.patches.iter().any(|patch| patch.can_be_grid.is_some());
    let grid_title = if grids { "grid  " } else { "" };
    if keyed {
        println!(
            "patch  triangles        area  method            {grid_title}key        curved  ridges"
        );
    } else {
        println!("patch  triangles        area  method            {grid_title}ridges");
    }
    for patch in &r.patches {
        let method = match (grids, patch.can_be_grid) {
            (false, _) => patch.method.to_string(),
            (true, Some(true)) => format!("{:<16}  yes ", patch.method),
            (true, Some(false)) => format!("{:<16}  no  ", patch.method),
            (true, None) => format!("{:<16}  -   ", patch.method),
        };
        let key = match (patch.part, patch.part_triangle) {
            (Some(part), Some(triangle)) => format!("{part}:{triangle}"),
            _ => String::new(),
        };
        if keyed {
            println!(
                "{:>5}  {:>9}  {:>10.4}  {:<16}  {:<9}  {:<6}  {}",
                patch.id,
                patch.triangles,
                patch.area,
                method,
                key,
                match patch.curved {
                    Some(true) => "yes",
                    Some(false) => "no",
                    None => "-",
                },
                join(&patch.ridges)
            );
        } else {
            println!(
                "{:>5}  {:>9}  {:>10.4}  {:<16}  {}",
                patch.id,
                patch.triangles,
                patch.area,
                method,
                join(&patch.ridges)
            );
        }
    }
    // The layers of the volume mesh.
    for patch in &r.patches {
        if let Some(l) = &patch.layers {
            println!(
                "patch {} has {} of the volume mesh, from {}, growing by {}",
                patch.id,
                count(l.layers as usize, "layer"),
                l.first_height,
                l.growth
            );
        }
    }
    // Why, for the patches that are set to be grids and cannot be.
    for patch in &r.patches {
        if patch.method == PatchMethod::StructuredQuads
            && let Some(reason) = &patch.grid_obstacle
        {
            println!("patch {} cannot be a structured grid: {reason}", patch.id);
        }
    }
}

fn print_report(file: &Path, r: &SurfaceReport, joined: Option<usize>) {
    println!("file       {}", file.display());
    println!("points     {}", r.points);
    println!("triangles  {}", r.triangles);
    if let Some(bb) = &r.bounding_box {
        for (axis, k) in ["x", "y", "z"].into_iter().zip(0..) {
            let label = if k == 0 { "bounds   " } else { "         " };
            println!("{label}  {axis} [{}, {}]", bb.min[k], bb.max[k]);
        }
    }

    let t = &r.topology;
    println!();
    println!("topology");
    println!("  edges               {}", t.edges);
    if let Some(joined) = joined {
        println!("  joined edges        {joined}  (of different parts, made one)");
    }
    println!("  boundary edges      {}", t.boundary_edges);
    println!("  non-manifold edges  {}", t.nonmanifold_edges);
    println!("  misoriented edges   {}", t.misoriented_edges);
    println!("  degenerate tris     {}", t.degenerate_triangles);
    println!(
        "  watertight          {}",
        if t.watertight { "yes" } else { "no" }
    );
    println!(
        "  feature edges       {}  (normals differ by more than {} deg)",
        t.feature_edges, t.feature_angle_deg
    );

    let Some(q) = &r.quality else { return };
    println!();
    println!("triangle quality        min       mean        max");
    let row = |name: &str, s: &Summary| {
        println!(
            "  {name:<16} {:>9.4}  {:>9.4}  {:>9.4}",
            s.min, s.mean, s.max
        )
    };
    row("min angle [deg]", &q.min_angle_deg);
    row("shape [0-1]", &q.shape);

    println!();
    println!("min angle distribution");
    let h = &q.min_angle_deg.histogram;
    let width = (h.upper - h.lower) / h.counts.len() as f64;
    for (i, &count) in h.counts.iter().enumerate() {
        let lo = h.lower + width * i as f64;
        println!(
            "  {:>2}-{:<2} deg  {:>10}  {:>5.1}%",
            lo,
            lo + width,
            count,
            100.0 * count as f64 / r.triangles as f64
        );
    }
}
