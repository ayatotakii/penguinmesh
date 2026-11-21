//! The geometry file of a project (`case.pmesh.geom` next to
//! `case.pmesh.json`): the surfaces of the parts imported into the
//! project, so that the files they came from need not be read again. The
//! settings stay in the project file, as text.
//!
//! The file is binary, little-endian: `PMGEOM` and two zero bytes, the
//! version (u32) and the number of surfaces (u32); then every surface: its
//! number (u32), the numbers of points, triangles and quadrilaterals (u32
//! each), the points (3 f64 each), the triangles (3 u32 each), and the
//! quadrilaterals (4 corners and 2 triangles, u32 each). A surface reads
//! back exactly as it was written.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::project::PartSurface;
use crate::surface::Quads;
use crate::{Error, TriMesh};

const MAGIC: &[u8; 8] = b"PMGEOM\0\0";
const VERSION: u32 = 1;

/// The geometry file of the project file at `project`: `case.pmesh.json`
/// has `case.pmesh.geom`.
pub fn path_of(project: &Path) -> PathBuf {
    let name = project
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = name.strip_suffix(".json").unwrap_or(&name);
    project.with_file_name(format!("{stem}.geom"))
}

/// Write surfaces by their numbers. The file is written under another name
/// first and then put in place, so that a failed write leaves the old one.
pub fn write(path: &Path, surfaces: &BTreeMap<u32, &PartSurface>) -> Result<(), Error> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    let count = |n: usize| u32::try_from(n).expect("fewer than 2^32 of anything");
    bytes.extend_from_slice(&count(surfaces.len()).to_le_bytes());
    for (&id, surface) in surfaces {
        let (mesh, quads) = (&surface.mesh, &surface.quads);
        for n in [
            id,
            count(mesh.points.len()),
            count(mesh.triangles.len()),
            count(quads.corners.len()),
        ] {
            bytes.extend_from_slice(&n.to_le_bytes());
        }
        for x in mesh.points.iter().flatten() {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let indices = mesh
            .triangles
            .iter()
            .flatten()
            .chain(quads.corners.iter().flatten())
            .chain(quads.triangles.iter().flatten());
        for v in indices {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".part");
    std::fs::write(&temporary, &bytes)?;
    std::fs::rename(&temporary, path)?;
    Ok(())
}

/// Read the surfaces of a geometry file, by their numbers.
pub fn read(path: &Path) -> Result<BTreeMap<u32, PartSurface>, Error> {
    let bytes = std::fs::read(path)?;
    let bad = |what: &str| Error::Format(format!("{}: {what}", path.display()));
    let mut r = Reader {
        bytes: &bytes,
        at: 0,
    };
    if r.take(8).ok_or_else(|| bad("not a geometry file"))? != MAGIC {
        return Err(bad("not a geometry file"));
    }
    let short = || bad("the file ends early");
    let version = r.u32().ok_or_else(short)?;
    if version != VERSION {
        return Err(bad(&format!("version {version} is not read")));
    }
    let mut surfaces = BTreeMap::new();
    for _ in 0..r.u32().ok_or_else(short)? {
        let [id, points, triangles, quads] =
            [(); 4].map(|_| r.u32().map(|n| n as usize).unwrap_or(usize::MAX));
        if quads == usize::MAX {
            return Err(short());
        }
        let mut mesh = TriMesh::default();
        for _ in 0..points {
            let mut p = [0.0; 3];
            for x in &mut p {
                *x = r.f64().ok_or_else(short)?;
            }
            mesh.points.push(p);
        }
        let mut index = |limit: usize| {
            r.u32().ok_or_else(short).and_then(|v| {
                ((v as usize) < limit)
                    .then_some(v)
                    .ok_or_else(|| bad("a number is out of range"))
            })
        };
        for _ in 0..triangles {
            mesh.triangles
                .push([index(points)?, index(points)?, index(points)?]);
        }
        let mut quad = Quads::default();
        for _ in 0..quads {
            quad.corners.push([
                index(points)?,
                index(points)?,
                index(points)?,
                index(points)?,
            ]);
        }
        for _ in 0..quads {
            quad.triangles.push([index(triangles)?, index(triangles)?]);
        }
        surfaces.insert(id as u32, PartSurface { mesh, quads: quad });
    }
    Ok(surfaces)
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let block = self.bytes.get(self.at..self.at + n)?;
        self.at += n;
        Some(block)
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
    }

    fn f64(&mut self) -> Option<f64> {
        self.take(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

    // Surfaces read back exactly as they were written, quadrilaterals too.
    #[test]
    fn surfaces_read_back_exactly() {
        let folder = std::env::temp_dir().join(format!("pmesh-geom-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let project = folder.join("case.pmesh.json");
        let path = path_of(&project);
        assert_eq!(path, folder.join("case.pmesh.geom"));
        let mut odd = cube();
        odd.points[3] = [0.1 + 0.2, 1.0 / 3.0, -0.0];
        let quads = Quads {
            corners: vec![[0, 2, 3, 1]],
            triangles: vec![[0, 1]],
        };
        let a = PartSurface { mesh: odd, quads };
        let b = PartSurface::from(cube());
        write(&path, &BTreeMap::from([(4, &a), (9, &b)])).unwrap();
        let read = read(&path).unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!(read[&4], a);
        assert_eq!(read[&9], b);
        assert_eq!(read[&4].mesh.points[3][2].to_bits(), (-0.0f64).to_bits());
        // A file cut short is refused.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
        assert!(super::read(&path).is_err());
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
