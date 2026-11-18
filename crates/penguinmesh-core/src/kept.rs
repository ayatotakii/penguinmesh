//! Generated meshes kept next to a project, so that work goes on where it
//! stopped (ADR 0006).
//!
//! The meshes of `case.pmesh.json` are kept in the folder `case.meshes`.
//! Each mesh is kept with a fingerprint of everything it was made from:
//! the surfaces, the ridges, their grid points and the settings. A kept
//! mesh is used only if the fingerprint of the current inputs is the same,
//! so a mesh that no longer belongs to the project is never shown as if it
//! did. The meshes can be made again from the project at any time.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::io::vtk::{CellData, VtkEncoding, read_vtk, write_vtk};
use crate::project::PROJECT_EXTENSION;
use crate::quality::triangle_quality;
use crate::ridge::RidgeGraph;
use crate::spacing::RidgePoints;
use crate::surface::{SurfaceMesh, SurfaceOptions};
use crate::{Error, TriMesh};

/// Version of the way meshes are kept. A change makes kept meshes out of
/// date instead of misread.
const KEPT_VERSION: u64 = 1;

const SURFACE_FILE: &str = "surface.vtk";
const SURFACE_INFO: &str = "surface.json";

/// The folder of the meshes of a project: `case.pmesh.json` → `case.meshes`.
pub fn meshes_folder(project: &Path) -> PathBuf {
    let name = project
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = name
        .strip_suffix(PROJECT_EXTENSION)
        .unwrap_or(&name)
        .to_string();
    project.with_file_name(format!("{stem}.meshes"))
}

/// A fingerprint of the inputs of a surface mesh: the same inputs give the
/// same fingerprint. The number of threads is left out: it does not change
/// the result.
pub fn surface_fingerprint(
    mesh: &TriMesh,
    graph: &RidgeGraph,
    grid: &[RidgePoints],
    options: &SurfaceOptions,
) -> String {
    let mut hash = Fnv::new();
    hash.u64(KEPT_VERSION);
    hash.u64(mesh.points.len() as u64);
    for point in &mesh.points {
        for x in point {
            hash.f64(*x);
        }
    }
    hash.u64(mesh.triangles.len() as u64);
    for triangle in &mesh.triangles {
        for v in triangle {
            hash.u64(u64::from(*v));
        }
    }
    for patch in &graph.triangle_patch {
        hash.u64(u64::from(*patch));
    }
    hash.u64(grid.len() as u64);
    for ridge in grid {
        hash.u64(ridge.points.len() as u64);
        for point in &ridge.points {
            for x in point {
                hash.f64(*x);
            }
        }
    }
    hash.f64(options.max_size);
    hash.u64(options.patch_max_size.len() as u64);
    for size in &options.patch_max_size {
        hash.f64(*size);
    }
    hash.f64(options.gradation);
    hash.u64(u64::from(options.iterations));
    format!("{:016x}", hash.0)
}

/// Keep a surface mesh in `folder`, replacing the one kept before.
pub fn keep_surface(folder: &Path, surface: &SurfaceMesh, fingerprint: &str) -> Result<(), Error> {
    std::fs::create_dir_all(folder)?;
    let mesh = &surface.mesh;
    let quality = triangle_quality(mesh);
    let patch: Vec<f64> = surface
        .triangle_patch
        .iter()
        .map(|&p| f64::from(p))
        .collect();
    let cell_data = [
        CellData {
            name: "patch",
            values: &patch,
        },
        CellData {
            name: "min_angle_deg",
            values: &quality.min_angle_deg,
        },
        CellData {
            name: "shape",
            values: &quality.shape,
        },
    ];
    let mut w = BufWriter::new(File::create(folder.join(SURFACE_FILE))?);
    write_vtk(&mut w, mesh, &cell_data, VtkEncoding::Binary)?;
    w.flush()?;
    let info = serde_json::json!({
        "fingerprint": fingerprint,
        "triangles": mesh.triangles.len(),
        "ridge_points": surface.ridge_points,
    });
    std::fs::write(folder.join(SURFACE_INFO), info.to_string())?;
    Ok(())
}

/// The surface mesh kept in `folder`, if there is one made from inputs
/// with this fingerprint.
pub fn kept_surface(folder: &Path, fingerprint: &str) -> Result<Option<SurfaceMesh>, Error> {
    let Ok(text) = std::fs::read_to_string(folder.join(SURFACE_INFO)) else {
        return Ok(None);
    };
    let bad = |what: &str| Error::Format(format!("{}: {what}", folder.display()));
    let info: serde_json::Value =
        serde_json::from_str(&text).map_err(|_| bad("unreadable mesh information"))?;
    if info["fingerprint"].as_str() != Some(fingerprint) {
        return Ok(None);
    }
    let ridge_points: Vec<Vec<u32>> = serde_json::from_value(info["ridge_points"].clone())
        .map_err(|_| bad("unreadable ridge points"))?;
    let read = read_vtk(&std::fs::read(folder.join(SURFACE_FILE))?)?;
    let patch = read
        .cell_data
        .iter()
        .find(|(name, _)| name == "patch")
        .ok_or_else(|| bad("the kept mesh has no patches"))?;
    let triangle_patch = patch.1.iter().map(|&p| p as u32).collect();
    let points = read.mesh.points.len();
    if ridge_points.iter().flatten().any(|&v| v as usize >= points) {
        return Err(bad("the ridge points do not belong to the kept mesh"));
    }
    Ok(Some(SurfaceMesh {
        mesh: read.mesh,
        triangle_patch,
        ridge_points,
    }))
}

/// Forget the surface mesh kept in `folder`, if any.
pub fn forget_surface(folder: &Path) -> Result<(), Error> {
    for name in [SURFACE_FILE, SURFACE_INFO] {
        match std::fs::remove_file(folder.join(name)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
    }
    // The folder goes too once it is empty.
    let _ = std::fs::remove_dir(folder);
    Ok(())
}

/// 64-bit FNV-1a hash: simple, and the same on every machine and run.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn u64(&mut self, x: u64) {
        self.bytes(&x.to_le_bytes());
    }

    fn f64(&mut self, x: f64) {
        self.u64(x.to_bits());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ridge::{RidgeOptions, RidgeSet};
    use crate::spacing::distribute_points;
    use crate::surface::generate_surface;
    use crate::testutil::cube;

    #[test]
    fn the_folder_is_named_after_the_project() {
        assert_eq!(
            meshes_folder(Path::new("work/case.pmesh.json")),
            Path::new("work/case.meshes")
        );
    }

    #[test]
    fn a_kept_mesh_comes_back_only_for_the_same_inputs() {
        let mesh = cube();
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let graph = ridges.graph(&mesh);
        let grid = distribute_points(&mesh, &ridges, 0.25).unwrap();
        let options = SurfaceOptions::new(0.25);
        let surface = generate_surface(&mesh, &graph, &grid, &options).unwrap();
        let fingerprint = surface_fingerprint(&mesh, &graph, &grid, &options);
        assert_eq!(
            fingerprint,
            surface_fingerprint(&mesh, &graph, &grid, &options)
        );

        let folder = std::env::temp_dir().join(format!("pmesh-kept-{}", std::process::id()));
        keep_surface(&folder, &surface, &fingerprint).unwrap();
        assert_eq!(kept_surface(&folder, &fingerprint).unwrap(), Some(surface));

        // Any change of the inputs makes the kept mesh out of date.
        let finer = SurfaceOptions::new(0.2);
        let other = surface_fingerprint(&mesh, &graph, &grid, &finer);
        assert_ne!(other, fingerprint);
        assert_eq!(kept_surface(&folder, &other).unwrap(), None);
        let grid = distribute_points(&mesh, &ridges, 0.2).unwrap();
        assert_ne!(
            surface_fingerprint(&mesh, &graph, &grid, &options),
            fingerprint
        );

        forget_surface(&folder).unwrap();
        assert!(!folder.exists());
        assert_eq!(kept_surface(&folder, &fingerprint).unwrap(), None);
        forget_surface(&folder).unwrap();
    }
}
