//! File formats.

use std::io::{BufWriter, Write};
use std::path::Path;

use crate::math::{cross, norm, sub};
use crate::quality::{quad_quality, triangle_min_angle_deg, triangle_quality, triangle_shape};
use crate::surface::{Face, Quads, SurfaceMesh};
use crate::{Error, TriMesh};
use vtk::{CellData, VtkEncoding};

pub mod boundary;
pub mod cells;
pub mod obj;
pub mod openfoam;
pub mod stl;
pub mod vtk;
pub mod vtp;

/// Extensions of the surface files that can be read, lower case.
pub const SURFACE_EXTENSIONS: [&str; 4] = ["stl", "obj", "vtk", "vtp"];

/// Extensions of the volume mesh files whose surface can be read, lower
/// case (see [`read_surface_with_quads`]). A .vtk file is either.
pub const VOLUME_EXTENSIONS: [&str; 1] = ["vtk"];

/// Extensions of the volume mesh files that can be written, lower case
/// (see [`write_volume_with_boundary`]).
pub const VOLUME_OUTPUTS: [&str; 2] = ["vtk", "su2"];

/// Extensions of the surface files that can be written, lower case.
pub const SURFACE_OUTPUTS: [&str; 3] = ["vtk", "obj", "stl"];

/// Write a surface; the format follows the extension: .vtk with the
/// quality of every triangle (and its patch, if given) as cell data,
/// written as `encoding` says; .obj; or binary .stl. An unknown extension
/// is refused before the file is made.
pub fn write_surface(
    path: impl AsRef<Path>,
    mesh: &TriMesh,
    patch: Option<&[u32]>,
    encoding: VtkEncoding,
) -> Result<(), Error> {
    let path = path.as_ref();
    let extension = output_extension(path)?;
    let mut w = BufWriter::new(crate::files::create(path)?);
    match extension.as_str() {
        "vtk" => {
            let quality = triangle_quality(mesh);
            let patch: Option<Vec<f64>> =
                patch.map(|patch| patch.iter().map(|&p| f64::from(p)).collect());
            let mut cell_data = vec![
                CellData {
                    name: "min_angle_deg",
                    values: &quality.min_angle_deg,
                },
                CellData {
                    name: "shape",
                    values: &quality.shape,
                },
            ];
            if let Some(values) = &patch {
                cell_data.push(CellData {
                    name: "patch",
                    values,
                });
            }
            vtk::write_vtk(&mut w, mesh, &cell_data, encoding)?;
        }
        "obj" => obj::write_obj(&mut w, mesh)?,
        _ => stl::write_stl_binary(&mut w, mesh)?,
    }
    w.flush()?;
    Ok(())
}

/// Write a generated surface mesh, with its quadrilaterals; the format
/// follows the extension, as for [`write_surface`]. A .vtk file has a cell
/// for every triangle and quadrilateral, with its patch and its quality:
/// `min_angle_deg` (the smallest interior angle) and `shape` (for a
/// triangle its shape, for a quadrilateral `q_C`), and when there are
/// quadrilaterals also `scaled_jacobian` and `warp_deg` (theory:
/// quad-surface-meshing 1.3). An .obj file has faces of four points for
/// the quadrilaterals. An .stl file has triangles only, so a quadrilateral
/// is written as its two triangles.
pub fn write_surface_mesh(
    path: impl AsRef<Path>,
    surface: &SurfaceMesh,
    encoding: VtkEncoding,
) -> Result<(), Error> {
    write_surface_mesh_named(path, surface, &[], encoding)
}

/// As [`write_surface_mesh`]; an .obj file has its faces in groups (`g`),
/// one for every name in `names`, which has for every patch what the
/// boundary is named on it (see [`boundary::group_name`] for how a name
/// is written). The groups are in the order of the least patch of each,
/// and the faces of a group in their order in the mesh. Without names the
/// file has no groups.
pub fn write_surface_mesh_named(
    path: impl AsRef<Path>,
    surface: &SurfaceMesh,
    names: &[String],
    encoding: VtkEncoding,
) -> Result<(), Error> {
    let path = path.as_ref();
    let extension = output_extension(path)?;
    if surface.quads.corners.is_empty() && extension != "obj" {
        return write_surface(path, &surface.mesh, Some(&surface.triangle_patch), encoding);
    }
    let mesh = &surface.mesh;
    let faces = surface.faces();
    let lists: Vec<&[u32]> = faces
        .iter()
        .map(|face| match *face {
            Face::Triangle(t) => mesh.triangles[t as usize].as_slice(),
            Face::Quad(q) => surface.quads.corners[q as usize].as_slice(),
        })
        .collect();
    let mut w = BufWriter::new(crate::files::create(path)?);
    match extension.as_str() {
        "vtk" => {
            let (mut min_angle, mut shape, mut jacobian, mut warp) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for face in &faces {
                match *face {
                    Face::Triangle(t) => {
                        let p = mesh.corners(t as usize);
                        min_angle.push(triangle_min_angle_deg(&p));
                        shape.push(triangle_shape(&p));
                        jacobian.push(triangle_scaled_jacobian(&p));
                        warp.push(0.0);
                    }
                    Face::Quad(q) => {
                        let corners = surface.quads.corners[q as usize];
                        let p = corners.map(|v| mesh.points[v as usize]);
                        let quality = quad_quality(&p);
                        min_angle.push(quality.min_angle_deg);
                        shape.push(quality.condition);
                        jacobian.push(quality.scaled_jacobian);
                        warp.push(quality.warp_deg);
                    }
                }
            }
            let patch: Vec<f64> = surface
                .face_patches(&faces)
                .iter()
                .map(|&p| f64::from(p))
                .collect();
            let cell_data = [
                CellData {
                    name: "min_angle_deg",
                    values: &min_angle,
                },
                CellData {
                    name: "shape",
                    values: &shape,
                },
                CellData {
                    name: "scaled_jacobian",
                    values: &jacobian,
                },
                CellData {
                    name: "warp_deg",
                    values: &warp,
                },
                CellData {
                    name: "patch",
                    values: &patch,
                },
            ];
            vtk::write_vtk_faces(&mut w, &mesh.points, &lists, &cell_data, encoding)?;
        }
        "obj" if names.is_empty() => obj::write_obj_faces(&mut w, &mesh.points, &lists)?,
        "obj" => {
            // The faces by the names of their patches.
            let patches = surface.face_patches(&faces);
            let mut groups: Vec<boundary::BoundaryGroup> = Vec::new();
            let mut of_patch: std::collections::BTreeMap<u32, usize> =
                std::collections::BTreeMap::new();
            let mut sorted: Vec<u32> = patches.clone();
            sorted.sort_unstable();
            sorted.dedup();
            for patch in sorted {
                let name = boundary::group_name(match names.get(patch as usize) {
                    Some(name) => name,
                    None => crate::project::SURFACE_NAME,
                });
                let at = match groups.iter().position(|group| group.name == name) {
                    Some(at) => at,
                    None => {
                        groups.push(boundary::BoundaryGroup {
                            name,
                            faces: Vec::new(),
                        });
                        groups.len() - 1
                    }
                };
                of_patch.insert(patch, at);
            }
            for (face, patch) in lists.iter().zip(&patches) {
                groups[of_patch[patch]].faces.push(face.to_vec());
            }
            boundary::write_boundary_obj(&mut w, &mesh.points, &groups)?;
        }
        _ => stl::write_stl_binary(&mut w, mesh)?,
    }
    w.flush()?;
    Ok(())
}

/// The scaled Jacobian of a triangle, as Verdict defines it: the smallest
/// sine of its angles, times `2 / √3` so that an equilateral triangle has 1.
fn triangle_scaled_jacobian(p: &[crate::math::Vec3; 3]) -> f64 {
    let mut smallest = f64::INFINITY;
    for k in 0..3 {
        let (u, v) = (sub(p[(k + 1) % 3], p[k]), sub(p[(k + 2) % 3], p[k]));
        let lengths = norm(u) * norm(v);
        let sine = if lengths > 0.0 {
            norm(cross(u, v)) / lengths
        } else {
            0.0
        };
        smallest = smallest.min(sine);
    }
    (smallest * 2.0 / 3f64.sqrt()).min(1.0)
}

/// The extension of a surface file to write, lower case, if it is one
/// that can be written.
fn output_extension(path: &Path) -> Result<String, Error> {
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if !SURFACE_OUTPUTS.contains(&extension.as_str()) {
        return Err(Error::InvalidInput(format!(
            "unsupported output format '.{extension}' (supported: .vtk, .obj, .stl)"
        )));
    }
    Ok(extension)
}

/// Read a surface file; the format follows the extension (.stl, .obj,
/// .vtk or .vtp). A quadrilateral of a .vtk or .vtp file is two of the
/// triangles (see [`read_surface_with_quads`]).
pub fn read_surface(path: impl AsRef<Path>) -> Result<TriMesh, Error> {
    Ok(read_surface_with_quads(path)?.0)
}

/// Read a surface file with its quadrilaterals, each as two of the
/// triangles. A file of a mesh of cells may also be a volume mesh: its
/// surface is read (see [`cells::surface`]). A .stl or .obj file has no
/// quadrilaterals. A reader of another format of cells makes them
/// [`cells::CellKind`]s and adds its extension here and to
/// [`SURFACE_EXTENSIONS`] or [`VOLUME_EXTENSIONS`].
pub fn read_surface_with_quads(path: impl AsRef<Path>) -> Result<(TriMesh, Quads), Error> {
    let path = path.as_ref();
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "stl" => Ok((stl::read_stl(path)?, Quads::default())),
        "obj" => Ok((obj::read_obj(path)?, Quads::default())),
        "vtk" => {
            let read = vtk::read_vtk(&crate::files::read(path)?)?;
            Ok((read.mesh, read.quads))
        }
        "vtp" => vtp::read_vtp(&crate::files::read(path)?),
        other => {
            let mut known: Vec<&str> = SURFACE_EXTENSIONS.to_vec();
            for extension in VOLUME_EXTENSIONS {
                if !known.contains(&extension) {
                    known.push(extension);
                }
            }
            Err(Error::InvalidInput(format!(
                "unsupported surface format '.{other}' (supported: .{})",
                known.join(", .")
            )))
        }
    }
}

/// What a cell of a volume mesh is part of, as the cell data `role` of a
/// `.vtk` file tells it: the part filled with tetrahedra (and pyramids),
/// which the quality improvement may change again (theory: volume meshing
/// 6.2, "品質の改善のかけ直し"); the layers; a core of cubes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolumeRole {
    Filled = 0,
    Layers = 1,
    Core = 2,
}

/// Write a volume mesh to a `.vtk` file, with the role of every cell
/// ([`VolumeRole`]) and what is measured on its cells as cell data.
///
/// - `scaled_jacobian`: of every cell, as Verdict defines it for each kind
///   of cell (theory guides: volume meshing 1.2 and 7.2, layers 7.2). The
///   Mesh Quality filter of ParaView computes the same; for prisms it
///   shows other values, because it counts their points the other way
///   around than VTK describes them.
/// - `min_dihedral_deg`, `max_dihedral_deg`: the least and greatest angle
///   between two faces of the cell that share an edge, for tetrahedra,
///   pyramids and the cells of a core of cubes, whose faces are flat. The
///   sides of prisms and hexahedra of layers need not be flat: a mesh with
///   these has no such cell data.
/// - `mean_ratio`: of tetrahedra, and of a pyramid the least of its four
///   tetrahedra; in a mesh of these alone.
/// - `depth`: the depth of the region, for the tetrahedra filled in and
///   the pyramids beside them; in a mesh of these alone. Otherwise the
///   depths of the tetrahedra filled in are the field data
///   [`FILLED_DEPTH`], for reading the mesh back.
///
/// A measure is cell data only if it has a value for every cell of the
/// mesh: a file holds no value that is not a number.
pub fn write_volume(
    path: impl AsRef<Path>,
    mesh: &crate::volume::VolumeMesh,
    encoding: vtk::VtkEncoding,
) -> Result<(), Error> {
    use crate::volume::quality::{
        pyramid_angles_deg, pyramid_mean_ratio, pyramid_scaled_jacobian, tet_dihedral_angles_deg,
        tet_mean_ratio, tet_scaled_jacobian,
    };
    let path = path.as_ref();
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if extension != "vtk" {
        return Err(Error::InvalidInput(format!(
            "unsupported volume format '.{extension}' (supported: .vtk)"
        )));
    }
    // The tetrahedra and the pyramids of the layers are written after the
    // others of their kind; the prisms and hexahedra come last.
    let tets: Vec<[u32; 4]> = mesh.tets.iter().chain(&mesh.layer_tets).copied().collect();
    let pyramids: Vec<[u32; 5]> = mesh
        .pyramids
        .iter()
        .chain(&mesh.layer_pyramids)
        .copied()
        .collect();
    let count = tets.len() + pyramids.len() + mesh.prisms.len() + mesh.hexahedra.len();
    // The cells of a core of cubes are the last of their kinds among those
    // of the layers.
    let (core_hexahedra, core_prisms, core_tets, core_pyramids) =
        mesh.core.map_or((0, 0, 0, 0), |core| {
            (
                core.cubes + core.hexahedra,
                core.prisms,
                core.tets,
                core.pyramids,
            )
        });

    // The angles between faces: every cell has them unless there are
    // prisms or hexahedra of layers, whose faces need not be flat.
    let (mut min_angle, mut max_angle) = (Vec::new(), Vec::new());
    if mesh.prisms.len() == core_prisms && mesh.hexahedra.len() == core_hexahedra {
        let mut bounds = |angles: &[f64]| {
            min_angle.push(angles.iter().copied().fold(f64::INFINITY, f64::min));
            max_angle.push(angles.iter().copied().fold(0.0, f64::max));
        };
        for tet in &tets {
            bounds(&tet_dihedral_angles_deg(
                &tet.map(|v| mesh.points[v as usize]),
            ));
        }
        for pyramid in &pyramids {
            bounds(&pyramid_angles_deg(
                &pyramid.map(|v| mesh.points[v as usize]),
            ));
        }
        for prism in &mesh.prisms {
            bounds(&crate::volume::core_cell_angles_deg(&mesh.points, prism));
        }
        for hexahedron in &mesh.hexahedra {
            bounds(&crate::volume::core_cell_angles_deg(
                &mesh.points,
                hexahedron,
            ));
        }
    }
    // The mean ratio: of tetrahedra, and of a pyramid the least of its
    // four tetrahedra.
    let mut ratio = Vec::new();
    if tets.len() + pyramids.len() == count {
        ratio
            .extend((tets.iter()).map(|tet| tet_mean_ratio(&tet.map(|v| mesh.points[v as usize]))));
        ratio.extend(
            (pyramids.iter())
                .map(|pyramid| pyramid_mean_ratio(&pyramid.map(|v| mesh.points[v as usize]))),
        );
    }
    // The scaled Jacobian: of every cell.
    let mut jacobian: Vec<f64> = Vec::with_capacity(count);
    jacobian.extend(
        (tets.iter()).map(|tet| tet_scaled_jacobian(&tet.map(|v| mesh.points[v as usize]))),
    );
    jacobian.extend(
        (pyramids.iter())
            .map(|pyramid| pyramid_scaled_jacobian(&pyramid.map(|v| mesh.points[v as usize]))),
    );
    jacobian.extend(
        (mesh.prisms.iter()).map(|prism| crate::volume::prism_scaled_jacobian(&mesh.points, prism)),
    );
    jacobian.extend(
        (mesh.hexahedra.iter())
            .map(|hexahedron| crate::volume::hexahedron_scaled_jacobian(&mesh.points, hexahedron)),
    );
    // The depth of the region: of the tetrahedra filled in, and of a
    // pyramid that of the tetrahedra at its sides.
    let mut depth: Vec<f64> = Vec::new();
    if mesh.tets.len() + pyramids.len() == count {
        depth.extend(mesh.depth.iter().map(|&d| f64::from(d)));
        let mut faces: Vec<([u32; 3], u32)> = Vec::new();
        if !pyramids.is_empty() {
            for (tet, &d) in mesh.tets.iter().zip(&mesh.depth) {
                for slot in 0..4 {
                    faces.push((crate::volume::work::face_key(*tet, slot), d));
                }
            }
            faces.sort_unstable();
        }
        // A side another pyramid shares is no face of a tetrahedron.
        let beside = |pyramid: &[u32; 5]| {
            (0..4).find_map(|k| {
                let mut side = [pyramid[k], pyramid[(k + 1) % 4], pyramid[4]];
                side.sort_unstable();
                let at = faces.partition_point(|f| f.0 < side);
                faces
                    .get(at)
                    .filter(|f| f.0 == side)
                    .map(|f| f64::from(f.1))
            })
        };
        depth.extend(pyramids.iter().map_while(beside));
    }
    let filled_depth: Vec<f64> = if depth.len() == count {
        Vec::new()
    } else {
        mesh.depth.iter().map(|&d| f64::from(d)).collect()
    };
    // What every cell is part of, in the order the cells are written (see
    // [`VolumeRole`]).
    let mut role: Vec<f64> = Vec::with_capacity(count);
    let mut part = |filled: usize, others: usize, of_core: usize| {
        role.extend(std::iter::repeat_n(VolumeRole::Filled as u8 as f64, filled));
        role.extend(std::iter::repeat_n(
            VolumeRole::Layers as u8 as f64,
            others - of_core,
        ));
        role.extend(std::iter::repeat_n(VolumeRole::Core as u8 as f64, of_core));
    };
    part(mesh.tets.len(), mesh.layer_tets.len(), core_tets);
    part(
        mesh.pyramids.len(),
        mesh.layer_pyramids.len(),
        core_pyramids,
    );
    part(0, mesh.prisms.len(), core_prisms);
    part(0, mesh.hexahedra.len(), core_hexahedra);
    let cell_data: Vec<vtk::CellData> = [
        ("scaled_jacobian", &jacobian),
        ("min_dihedral_deg", &min_angle),
        ("max_dihedral_deg", &max_angle),
        ("mean_ratio", &ratio),
        ("depth", &depth),
        ("role", &role),
    ]
    .into_iter()
    .filter(|(_, values)| values.len() == count)
    .map(|(name, values)| vtk::CellData { name, values })
    .collect();
    let mut w = std::io::BufWriter::new(crate::files::create(path)?);
    let cells = vtk::VolumeCells {
        tets: &tets,
        pyramids: &pyramids,
        prisms: &mesh.prisms,
        hexahedra: &mesh.hexahedra,
    };
    // The lattice of a core of cubes, for checking it when read back; with
    // the patterns, the way the leaves are joined and how many of the
    // hexahedra of the core are no cubes follow.
    let lattice: Vec<f64> = mesh.core.map_or(Vec::new(), |core| {
        let mut values = vec![core.origin[0], core.origin[1], core.origin[2], core.unit];
        if core.joining == crate::volume::Joining::TransitionPatterns {
            values.extend([1.0, core.hexahedra as f64]);
        }
        values
    });
    let far = mesh.core.and_then(|core| core.far);
    let mut field = Vec::new();
    if !lattice.is_empty() {
        field.push(vtk::CellData {
            name: CORE_LATTICE,
            values: &lattice,
        });
    }
    if let Some(far) = &far {
        field.push(vtk::CellData {
            name: CORE_FAR,
            values: far,
        });
    }
    if !filled_depth.is_empty() {
        field.push(vtk::CellData {
            name: FILLED_DEPTH,
            values: &filled_depth,
        });
    }
    vtk::write_vtk_cells_with_field(&mut w, &mesh.points, cells, &cell_data, &field, encoding)?;
    std::io::Write::flush(&mut w)?;
    Ok(())
}

/// Write a volume mesh; the format follows the extension: `.vtk` as
/// [`write_volume`] writes it, or `.su2`, the native format of SU2, with a
/// marker for every group of the boundary (see
/// [`boundary::boundary_groups`]). An unknown extension is refused before
/// the file is made.
pub fn write_volume_with_boundary(
    path: impl AsRef<Path>,
    mesh: &crate::volume::VolumeMesh,
    groups: &[boundary::BoundaryGroup],
    encoding: vtk::VtkEncoding,
) -> Result<(), Error> {
    let path = path.as_ref();
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "vtk" => write_volume(path, mesh, encoding),
        "su2" => {
            let mut w = BufWriter::new(crate::files::create(path)?);
            boundary::write_su2(&mut w, mesh, groups)?;
            w.flush()?;
            Ok(())
        }
        _ => Err(Error::InvalidInput(format!(
            "unsupported volume format '.{extension}' (supported: .vtk, .su2)"
        ))),
    }
}

/// Write the boundary of a volume mesh as an `.obj` file with a group for
/// every group of the boundary (see [`boundary::write_boundary_obj`]).
pub fn write_boundary(
    path: impl AsRef<Path>,
    mesh: &crate::volume::VolumeMesh,
    groups: &[boundary::BoundaryGroup],
) -> Result<(), Error> {
    let path = path.as_ref();
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if extension != "obj" {
        return Err(Error::InvalidInput(format!(
            "unsupported format '.{extension}' for the boundary of a volume mesh (supported: .obj)"
        )));
    }
    let mut w = BufWriter::new(crate::files::create(path)?);
    boundary::write_boundary_obj(&mut w, &mesh.points, groups)?;
    w.flush()?;
    Ok(())
}

/// The name of the field data with the lattice of a core of cubes (and,
/// after it, 1 and the number of hexahedra of the core that are no cubes,
/// when the leaves are joined by the patterns): the
/// origin and the unit length.
const CORE_LATTICE: &str = "core_lattice";

/// The name of the field data with the far corner of the outer box of a
/// core of cubes (see [`crate::volume::CoreCells::far`]).
const CORE_FAR: &str = "core_far";

/// The name of the field data with the depths of the regions of the
/// tetrahedra filled in, in their order, where they are no cell data (see
/// [`write_volume`]).
pub const FILLED_DEPTH: &str = "filled_depth";

/// Read a volume mesh from a `.vtk` file that [`write_volume`] wrote: its
/// cells by their roles (cell data `role`, see [`VolumeRole`]), the depths
/// of the regions of the tetrahedra filled in (cell data `depth`, or field
/// data [`FILLED_DEPTH`]), and the lattice of a core of cubes. A file without roles is refused: which
/// cells the quality improvement may change could not be told.
pub fn read_volume(path: impl AsRef<Path>) -> Result<crate::volume::VolumeMesh, Error> {
    use crate::volume::{CoreCells, Joining, VolumeMesh};
    let path = path.as_ref();
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if extension != "vtk" {
        return Err(Error::InvalidInput(format!(
            "unsupported volume format '.{extension}' (supported: .vtk)"
        )));
    }
    let read = vtk::read_vtk_cells(&crate::files::read(path)?)?;
    let named = |name: &str| {
        read.cell_data
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, values)| values)
    };
    let Some(role) = named("role") else {
        return Err(Error::InvalidInput(format!(
            "{} does not tell the role of its cells (cell data 'role'): it was not written \
             by this version of pmesh; make the volume mesh again",
            path.display()
        )));
    };
    if read.left_out {
        return Err(Error::InvalidInput(format!(
            "{} has vertices or lines among its cells",
            path.display()
        )));
    }
    let depth = named("depth");
    let filled_depth = (read.field_data.iter())
        .find(|(n, _)| n == FILLED_DEPTH)
        .map(|(_, values)| values);
    let mut mesh = VolumeMesh {
        points: read.points,
        tets: Vec::new(),
        depth: Vec::new(),
        pyramids: Vec::new(),
        prisms: Vec::new(),
        hexahedra: Vec::new(),
        layer_tets: Vec::new(),
        layer_pyramids: Vec::new(),
        core: None,
    };
    let (mut cubes, mut core_prisms, mut core_tets, mut core_pyramids) = (0, 0, 0, 0);
    let bad = |what: &str| Error::Format(format!("{}: {what}", path.display()));
    for (i, (kind, c)) in read.cells.iter().enumerate() {
        let role = match role[i] {
            r if r == VolumeRole::Filled as u8 as f64 => VolumeRole::Filled,
            r if r == VolumeRole::Layers as u8 as f64 => VolumeRole::Layers,
            r if r == VolumeRole::Core as u8 as f64 => VolumeRole::Core,
            _ => return Err(bad("a cell has a role that is not 0, 1 or 2")),
        };
        // The corners as the volume mesh counts them (see
        // `vtk::write_vtk_cells`).
        match (kind, role) {
            (cells::CellKind::Tetra, VolumeRole::Filled) => {
                mesh.tets.push([c[1], c[0], c[2], c[3]]);
                let d = match (depth, filled_depth) {
                    (Some(depth), _) => depth[i],
                    (None, Some(depth)) => depth.get(mesh.depth.len()).copied().unwrap_or(1.0),
                    (None, None) => 1.0,
                };
                mesh.depth.push(if d.is_finite() && d >= 0.0 {
                    d as u32
                } else {
                    1
                });
            }
            (cells::CellKind::Tetra, other) => {
                if other == VolumeRole::Layers && core_tets > 0 {
                    return Err(bad("tetrahedra of the layers follow those of the core"));
                }
                core_tets += usize::from(other == VolumeRole::Core);
                mesh.layer_tets.push([c[1], c[0], c[2], c[3]]);
            }
            (cells::CellKind::Pyramid, role) => {
                let pyramid = [c[0], c[3], c[2], c[1], c[4]];
                if role == VolumeRole::Filled {
                    mesh.pyramids.push(pyramid);
                } else {
                    if role == VolumeRole::Layers && core_pyramids > 0 {
                        return Err(bad("pyramids of the layers follow those of the core"));
                    }
                    core_pyramids += usize::from(role == VolumeRole::Core);
                    mesh.layer_pyramids.push(pyramid);
                }
            }
            (cells::CellKind::Wedge, VolumeRole::Layers | VolumeRole::Core) => {
                if role == VolumeRole::Layers && core_prisms > 0 {
                    return Err(bad("prisms of the layers follow those of the core"));
                }
                core_prisms += usize::from(role == VolumeRole::Core);
                mesh.prisms.push([c[0], c[1], c[2], c[3], c[4], c[5]]);
            }
            (cells::CellKind::Hexahedron, VolumeRole::Layers | VolumeRole::Core) => {
                if role == VolumeRole::Layers && cubes > 0 {
                    return Err(bad("hexahedra of the layers follow the cubes"));
                }
                cubes += usize::from(role == VolumeRole::Core);
                mesh.hexahedra
                    .push([c[0], c[3], c[2], c[1], c[4], c[7], c[6], c[5]]);
            }
            _ => return Err(bad("a cell has a kind that its role does not have")),
        }
    }
    if cubes + core_prisms + core_tets + core_pyramids > 0 {
        let lattice = read
            .field_data
            .iter()
            .find(|(n, _)| n == CORE_LATTICE)
            .map(|(_, values)| values)
            .filter(|values| values.len() == 4 || values.len() == 6)
            .ok_or_else(|| bad("a core of cubes without its lattice"))?;
        // The hexahedra of the core were counted as cubes: those of the
        // leaves joined by patterns come before the cubes.
        let (joining, hexahedra) = match lattice[4..] {
            [] if core_prisms > 0 => return Err(bad("prisms in a core without patterns")),
            [] => (Joining::FacePoints, 0),
            [way, hexahedra] if way == 1.0 && hexahedra >= 0.0 && hexahedra <= cubes as f64 => {
                (Joining::TransitionPatterns, hexahedra as usize)
            }
            _ => return Err(bad("a core of cubes joined in a way that is not known")),
        };
        mesh.core = Some(CoreCells {
            cubes: cubes - hexahedra,
            hexahedra,
            prisms: core_prisms,
            joining,
            tets: core_tets,
            pyramids: core_pyramids,
            origin: [lattice[0], lattice[1], lattice[2]],
            unit: lattice[3],
            far: (read.field_data.iter())
                .find(|(n, _)| n == CORE_FAR)
                .and_then(|(_, values)| match values[..] {
                    [x, y, z] => Some([x, y, z]),
                    _ => None,
                }),
        });
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

    // A volume mesh written to a .vtk file reads back as it was, its cells
    // with their roles: filled in, of the layers, of a core of cubes. A
    // file without roles is refused.
    #[test]
    fn a_volume_mesh_reads_back_with_the_roles_of_its_cells() {
        use crate::volume::{CoreCells, Joining, VolumeMesh};
        let points: Vec<crate::math::Vec3> = (0..24)
            .map(|i| {
                let t = f64::from(i);
                [(t * 0.37).sin(), (t * 0.71).cos(), (t * 0.13).sin() * 0.5]
            })
            .collect();
        let mesh = VolumeMesh {
            points,
            tets: vec![[0, 1, 2, 3], [4, 5, 6, 7]],
            depth: vec![1, 3],
            pyramids: vec![[0, 1, 2, 3, 4]],
            prisms: vec![[1, 2, 3, 4, 5, 6]],
            hexahedra: vec![[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]],
            layer_tets: vec![[9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]],
            layer_pyramids: vec![[16, 17, 18, 19, 20], [19, 20, 21, 22, 23]],
            core: Some(CoreCells {
                cubes: 1,
                hexahedra: 0,
                prisms: 0,
                joining: Joining::FacePoints,
                tets: 2,
                pyramids: 1,
                origin: [0.25, -1.5, 3.0],
                unit: 0.125,
                far: None,
            }),
        };
        let folder = std::env::temp_dir().join(format!("pmesh-io-volume-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for encoding in [VtkEncoding::Ascii, VtkEncoding::Binary] {
            let path = folder.join("v.vtk");
            write_volume(&path, &mesh, encoding).unwrap();
            assert_eq!(read_volume(&path).unwrap(), mesh, "{encoding:?}");
        }
        // A core joined by patterns: its prisms, and its hexahedra that
        // are no cubes before the cubes.
        let patterns = VolumeMesh {
            prisms: vec![[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]],
            core: Some(CoreCells {
                cubes: 1,
                hexahedra: 1,
                prisms: 1,
                joining: Joining::TransitionPatterns,
                tets: 2,
                pyramids: 1,
                origin: [0.25, -1.5, 3.0],
                unit: 0.125,
                far: Some([4.25, 0.5, 5.0]),
            }),
            ..mesh.clone()
        };
        for encoding in [VtkEncoding::Ascii, VtkEncoding::Binary] {
            let path = folder.join("p.vtk");
            write_volume(&path, &patterns, encoding).unwrap();
            assert_eq!(read_volume(&path).unwrap(), patterns, "{encoding:?}");
        }
        // Without a core and its lattice.
        let plain = VolumeMesh {
            core: None,
            layer_tets: Vec::new(),
            layer_pyramids: Vec::new(),
            hexahedra: Vec::new(),
            ..mesh.clone()
        };
        let path = folder.join("p.vtk");
        write_volume(&path, &plain, VtkEncoding::Binary).unwrap();
        assert_eq!(read_volume(&path).unwrap(), plain);
        // A surface file has no roles.
        let path = folder.join("s.vtk");
        write_surface(&path, &cube(), None, VtkEncoding::Ascii).unwrap();
        assert!(read_volume(&path).is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }

    // A volume file has a measure as cell data only if every cell of the
    // mesh has a value of it, and holds no value that is not a number.
    #[test]
    fn a_volume_file_has_only_measures_that_every_cell_has() {
        use crate::volume::{CoreCells, Joining, VolumeMesh};
        let mut points: Vec<crate::math::Vec3> = (0..8)
            .map(|n| [0, 1, 2].map(|k| f64::from(n >> k & 1)))
            .collect();
        points.extend([[0.5, 0.5, 2.0], [0.5, -1.0, 1.5]]);
        // The unit cube, its lower face going around, then the upper one.
        let cube = [0, 1, 3, 2, 4, 5, 7, 6];
        let tets = VolumeMesh {
            points,
            tets: vec![[0, 1, 2, 4], [1, 3, 2, 7]],
            depth: vec![1, 3],
            pyramids: Vec::new(),
            prisms: Vec::new(),
            hexahedra: Vec::new(),
            layer_tets: Vec::new(),
            layer_pyramids: Vec::new(),
            core: None,
        };
        let with_prism = VolumeMesh {
            prisms: vec![[0, 1, 2, 4, 5, 6]],
            ..tets.clone()
        };
        let layers = VolumeMesh {
            tets: Vec::new(),
            depth: Vec::new(),
            hexahedra: vec![cube],
            ..with_prism.clone()
        };
        // A pyramid on the upper face of a cube of a core, and a
        // tetrahedron on a side of the pyramid.
        let with_cube = VolumeMesh {
            tets: vec![[4, 5, 8, 9]],
            depth: vec![3],
            pyramids: vec![[4, 5, 7, 6, 8]],
            hexahedra: vec![cube],
            core: Some(CoreCells {
                cubes: 1,
                hexahedra: 0,
                prisms: 0,
                joining: Joining::FacePoints,
                tets: 0,
                pyramids: 0,
                origin: [0.0; 3],
                unit: 0.5,
                far: None,
            }),
            ..tets.clone()
        };
        let pyramid = VolumeMesh {
            hexahedra: Vec::new(),
            core: None,
            ..with_cube.clone()
        };
        let folder = std::env::temp_dir().join(format!("pmesh-io-measures-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let all = [
            "scaled_jacobian",
            "min_dihedral_deg",
            "max_dihedral_deg",
            "mean_ratio",
            "depth",
            "role",
        ];
        let angles = ["min_dihedral_deg", "max_dihedral_deg"];
        let jacobian = "scaled_jacobian";
        for (mesh, expected, field) in [
            (&tets, &all[..], false),
            (&with_prism, &[jacobian, "role"][..], true),
            (&layers, &[jacobian, "role"][..], false),
            (
                &with_cube,
                &[jacobian, angles[0], angles[1], "role"][..],
                true,
            ),
            (&pyramid, &all[..], false),
        ] {
            let path = folder.join("m.vtk");
            write_volume(&path, mesh, VtkEncoding::Ascii).unwrap();
            let written = std::fs::read_to_string(&path).unwrap();
            for name in all {
                assert_eq!(
                    written.contains(&format!("SCALARS {name} ")),
                    expected.contains(&name),
                    "{name}"
                );
            }
            assert_eq!(written.contains(FILLED_DEPTH), field);
            assert!(!written.to_lowercase().contains("nan"));
            // The depths of the regions come back either way.
            assert_eq!(&read_volume(&path).unwrap(), mesh);
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn surfaces_are_written_in_every_format_and_read_back() {
        let folder = std::env::temp_dir().join(format!("pmesh-io-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mesh = cube();
        for name in ["c.obj", "c.stl", "c.vtk"] {
            let path = folder.join(name);
            write_surface(&path, &mesh, Some(&[0; 12]), VtkEncoding::Binary).unwrap();
            if name == "c.vtk" {
                let read = vtk::read_vtk(&std::fs::read(&path).unwrap()).unwrap();
                assert_eq!(read.mesh, mesh);
                assert_eq!(read.cell_data.len(), 3);
            } else {
                assert_eq!(read_surface(&path).unwrap().triangles.len(), 12, "{name}");
            }
        }
        // An unknown format is refused before a file is made.
        let ply = folder.join("c.ply");
        assert!(write_surface(&ply, &mesh, None, VtkEncoding::Binary).is_err());
        assert!(!ply.exists());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
