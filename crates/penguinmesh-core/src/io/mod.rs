//! File formats.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::quality::triangle_quality;
use crate::{Error, TriMesh};
use vtk::{CellData, VtkEncoding};

pub mod obj;
pub mod stl;
pub mod vtk;

/// Extensions of the surface files that can be read, lower case.
pub const SURFACE_EXTENSIONS: [&str; 2] = ["stl", "obj"];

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
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if !SURFACE_OUTPUTS.contains(&extension.as_str()) {
        return Err(Error::InvalidInput(format!(
            "unsupported output format '.{extension}' (supported: .vtk, .obj, .stl)"
        )));
    }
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

/// Read a surface file; the format follows the extension (.stl or .obj).
pub fn read_surface(path: impl AsRef<Path>) -> Result<TriMesh, Error> {
    let path = path.as_ref();
    let extension = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "stl" => stl::read_stl(path),
        "obj" => obj::read_obj(path),
        other => Err(Error::InvalidInput(format!(
            "unsupported surface format '.{other}' (supported: .stl, .obj)"
        ))),
    }
}

/// Write a volume mesh to a `.vtk` file, with the quality of every
/// tetrahedron and the depth of its region as cell data.
pub fn write_volume(
    path: impl AsRef<Path>,
    mesh: &crate::volume::VolumeMesh,
    encoding: vtk::VtkEncoding,
) -> Result<(), Error> {
    use crate::volume::quality::{tet_dihedral_angles_deg, tet_mean_ratio};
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
    let (mut min_angle, mut max_angle, mut ratio) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..mesh.tets.len() {
        let corners = mesh.corners(t);
        let angles = tet_dihedral_angles_deg(&corners);
        min_angle.push(angles.iter().copied().fold(f64::INFINITY, f64::min));
        max_angle.push(angles.iter().copied().fold(0.0, f64::max));
        ratio.push(tet_mean_ratio(&corners));
    }
    let depth: Vec<f64> = mesh.depth.iter().map(|&d| f64::from(d)).collect();
    let cell_data = [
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
    vtk::write_vtk_tets(&mut w, &mesh.points, &mesh.tets, &cell_data, encoding)?;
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
