//! File formats.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::math::{cross, norm, sub};
use crate::quality::{quad_quality, triangle_min_angle_deg, triangle_quality, triangle_shape};
use crate::surface::{Face, Quads, SurfaceMesh};
use crate::{Error, TriMesh};
use vtk::{CellData, VtkEncoding};

pub mod cells;
pub mod obj;
pub mod stl;
pub mod vtk;
pub mod vtp;

/// Extensions of the surface files that can be read, lower case.
pub const SURFACE_EXTENSIONS: [&str; 4] = ["stl", "obj", "vtk", "vtp"];

/// Extensions of the volume mesh files whose surface can be read, lower
/// case (see [`read_surface_with_quads`]). A .vtk file is either.
pub const VOLUME_EXTENSIONS: [&str; 1] = ["vtk"];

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
    let mut w = BufWriter::new(File::create(path)?);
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
    let mut w = BufWriter::new(File::create(path)?);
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
        "obj" => obj::write_obj_faces(&mut w, &mesh.points, &lists)?,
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
            let read = vtk::read_vtk(&std::fs::read(path)?)?;
            Ok((read.mesh, read.quads))
        }
        "vtp" => vtp::read_vtp(&std::fs::read(path)?),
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

/// Write a volume mesh to a `.vtk` file, with the quality of every cell
/// and the depth of its region as cell data. For a pyramid the angles are
/// those between its faces, and there is no mean ratio. A prism or a
/// hexahedron of the layers has its scaled Jacobian alone.
pub fn write_volume(
    path: impl AsRef<Path>,
    mesh: &crate::volume::VolumeMesh,
    encoding: vtk::VtkEncoding,
) -> Result<(), Error> {
    use crate::volume::quality::{pyramid_angles_deg, tet_dihedral_angles_deg, tet_mean_ratio};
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
    let smallest = |angles: &[f64]| angles.iter().copied().fold(f64::INFINITY, f64::min);
    let largest = |angles: &[f64]| angles.iter().copied().fold(0.0, f64::max);
    let (mut min_angle, mut max_angle, mut ratio) = (Vec::new(), Vec::new(), Vec::new());
    // The tetrahedra and the pyramids of the layers are written after the
    // others of their kind, without a depth.
    let tets: Vec<[u32; 4]> = mesh.tets.iter().chain(&mesh.layer_tets).copied().collect();
    let pyramids: Vec<[u32; 5]> = mesh
        .pyramids
        .iter()
        .chain(&mesh.layer_pyramids)
        .copied()
        .collect();
    for tet in &tets {
        let corners = tet.map(|v| mesh.points[v as usize]);
        let angles = tet_dihedral_angles_deg(&corners);
        min_angle.push(smallest(&angles));
        max_angle.push(largest(&angles));
        ratio.push(tet_mean_ratio(&corners));
    }
    let mut depth: Vec<f64> = mesh.depth.iter().map(|&d| f64::from(d)).collect();
    depth.resize(tets.len(), f64::NAN);
    // A pyramid is in the region of the tetrahedra at its sides.
    let mut faces: Vec<([u32; 3], u32)> = Vec::new();
    if !mesh.pyramids.is_empty() {
        for (tet, &d) in mesh.tets.iter().zip(&mesh.depth) {
            for slot in 0..4 {
                faces.push((crate::volume::work::face_key(*tet, slot), d));
            }
        }
        faces.sort_unstable();
    }
    for pyramid in &pyramids {
        let angles = pyramid_angles_deg(&pyramid.map(|v| mesh.points[v as usize]));
        min_angle.push(smallest(&angles));
        max_angle.push(largest(&angles));
        ratio.push(f64::NAN);
        // A side another pyramid shares is no face of a tetrahedron.
        let found = (0..4).find_map(|k| {
            let mut side = [pyramid[k], pyramid[(k + 1) % 4], pyramid[4]];
            side.sort_unstable();
            let at = faces.partition_point(|f| f.0 < side);
            faces
                .get(at)
                .filter(|f| f.0 == side)
                .map(|f| f64::from(f.1))
        });
        depth.push(found.unwrap_or(f64::NAN));
    }
    // The cells of the layers come last.
    let mut jacobian = vec![f64::NAN; depth.len()];
    for prism in &mesh.prisms {
        jacobian.push(crate::volume::prism_scaled_jacobian(&mesh.points, prism));
    }
    for hexahedron in &mesh.hexahedra {
        jacobian.push(crate::volume::hexahedron_scaled_jacobian(
            &mesh.points,
            hexahedron,
        ));
    }
    for values in [&mut min_angle, &mut max_angle, &mut ratio, &mut depth] {
        values.resize(jacobian.len(), f64::NAN);
    }
    let cell_data = [
        vtk::CellData {
            name: "scaled_jacobian",
            values: &jacobian,
        },
        vtk::CellData {
            name: "min_dihedral_deg",
            values: &min_angle,
        },
        vtk::CellData {
            name: "max_dihedral_deg",
            values: &max_angle,
        },
        vtk::CellData {
            name: "mean_ratio",
            values: &ratio,
        },
        vtk::CellData {
            name: "depth",
            values: &depth,
        },
    ];
    let mut w = std::io::BufWriter::new(std::fs::File::create(path)?);
    let cells = vtk::VolumeCells {
        tets: &tets,
        pyramids: &pyramids,
        prisms: &mesh.prisms,
        hexahedra: &mesh.hexahedra,
    };
    vtk::write_vtk_cells(&mut w, &mesh.points, cells, &cell_data, encoding)?;
    std::io::Write::flush(&mut w)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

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
