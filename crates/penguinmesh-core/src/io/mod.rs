//! File formats.

use std::path::Path;

use crate::{Error, TriMesh};

pub mod obj;
pub mod stl;
pub mod vtk;

/// Extensions of the surface files that can be read, lower case.
pub const SURFACE_EXTENSIONS: [&str; 2] = ["stl", "obj"];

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
