//! PenguinMesh core library.
//!
//! Everything the mesher can do lives here and is independent of any user
//! interface. The CLI and the window are thin callers.

pub mod bvh;
pub mod cap;
mod exact;
pub mod files;
pub mod geom;
pub mod io;
pub mod knife;
pub mod link;
pub mod math;
pub mod mesh;
pub mod primitive;
pub mod project;
pub mod quality;
pub mod recipe;
pub mod region;
pub mod report;
pub mod ridge;
pub mod score;
pub mod spacing;
pub mod surface;
pub mod topology;
pub mod transform;
pub mod volume;
pub mod words;
mod workers;

pub use mesh::{BoundingBox, TriMesh};

use std::fmt;

/// Errors reported by the core library.
#[derive(Debug)]
pub enum Error {
    /// Reading or writing a file failed.
    Io(std::io::Error),
    /// A file's contents could not be interpreted.
    Format(String),
    /// Arguments passed to a core function are inconsistent.
    InvalidInput(String),
    /// The caller asked a long computation to stop.
    Cancelled,
    /// A computation could not reach a correct result and stopped.
    Failed(String),
    /// Patches of the surface could not be made as they are set: for each
    /// one, its number as the ridge graph counts patches, and what is wrong
    /// with it, which reads after the patch's name ("cannot be a
    /// structured grid: ..."). [`Error::describe`] names the patches as
    /// the caller knows them, with their part.
    Patches(Vec<(u32, String)>),
}

impl Error {
    /// The message, with every patch it is about named by `name` instead
    /// of by its number alone.
    pub fn describe(&self, name: impl Fn(u32) -> String) -> String {
        match self {
            Error::Patches(patches) => patches
                .iter()
                .map(|(patch, what)| format!("{} {what}", name(*patch)))
                .collect::<Vec<_>>()
                .join("\n"),
            other => other.to_string(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Format(msg) | Error::InvalidInput(msg) | Error::Failed(msg) => f.write_str(msg),
            Error::Cancelled => f.write_str("cancelled"),
            Error::Patches(_) => f.write_str(&self.describe(|patch| format!("patch {patch}"))),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Format(_)
            | Error::InvalidInput(_)
            | Error::Cancelled
            | Error::Failed(_)
            | Error::Patches(_) => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    use crate::TriMesh;

    /// Unit cube, 8 points and 12 outward-oriented triangles.
    /// Point index is `x + 2y + 4z`.
    pub fn cube() -> TriMesh {
        let points = (0..8u32)
            .map(|i| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64])
            .collect();
        let triangles = vec![
            [0, 2, 3],
            [0, 3, 1],
            [4, 5, 7],
            [4, 7, 6],
            [0, 1, 5],
            [0, 5, 4],
            [2, 7, 3],
            [2, 6, 7],
            [0, 4, 6],
            [0, 6, 2],
            [1, 3, 7],
            [1, 7, 5],
        ];
        TriMesh { points, triangles }
    }
}
