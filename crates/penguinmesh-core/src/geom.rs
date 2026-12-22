//! The geometry file of a project (`case.pmesh.geom` next to
//! `case.pmesh.json`): the surfaces of the parts imported into the
//! project, so that the files they came from need not be read again, and
//! the surface mesh last generated, so that it need not be generated
//! again (ADR 0014, ADR 0016). The settings stay in the project file, as
//! text.
//!
//! The file is binary, little-endian: `PMGEOM` and two zero bytes, the
//! version (u32) and the number of surfaces (u32); then every surface: its
//! number (u32), the numbers of points, triangles and quadrilaterals (u32
//! each), the points (3 f64 each), the triangles (3 u32 each), and the
//! quadrilaterals (4 corners and 2 triangles, u32 each). A surface reads
//! back exactly as it was written.
//!
//! From version 2 on, a u32 follows that is 1 if a surface mesh follows
//! and 0 if not. A surface mesh is: what it was made from and its
//! measurements (two texts, each its length in bytes as u32 and then
//! UTF-8); its points, triangles and quadrilaterals as those of a surface
//! above, without the number; the patch of every triangle (u32); the
//! ridges (their number; for each its number, the number of its grid
//! points and the grid points, u32 each); and its layers: the sides (their
//! number; for each the ridge, its place, the side (0 left, 1 right), the
//! patch, the first height and the growth (f64), the layers wanted, the
//! fewest and the most, and the places with fewer (their number, 3 f64
//! each)), the quadrilaterals and the triangles of the layers (each
//! their number and then u32), the largest step (u32), and the tops
//! (their number, 2 f64 each).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::project::PartSurface;
use crate::surface::{Quads, RidgeSide, SideLayers, SurfaceCheck, SurfaceLayers, SurfaceMesh};
use crate::{Error, TriMesh};

const MAGIC: &[u8; 8] = b"PMGEOM\0\0";
const VERSION: u32 = 2;

/// A surface mesh kept in a geometry file.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredMesh {
    /// What the mesh was made from: it is the mesh of a project only if
    /// the project still makes this of itself
    /// ([`crate::project::Project::surface_recipe`]).
    pub recipe: String,
    /// The measurements of the mesh, which are kept as JSON. `None` when
    /// those of a file are not read, as after a change of what is
    /// measured: they are then taken again.
    pub check: Option<SurfaceCheck>,
    pub surface: SurfaceMesh,
}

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

fn count(n: usize) -> u32 {
    u32::try_from(n).expect("fewer than 2^32 of anything")
}

fn put_u32(bytes: &mut Vec<u8>, values: impl IntoIterator<Item = u32>) {
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
}

fn put_f64(bytes: &mut Vec<u8>, values: impl IntoIterator<Item = f64>) {
    for x in values {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
}

fn put_text(bytes: &mut Vec<u8>, text: &str) {
    put_u32(bytes, [count(text.len())]);
    bytes.extend_from_slice(text.as_bytes());
}

/// The points, triangles and quadrilaterals of a surface.
fn put_faces(bytes: &mut Vec<u8>, mesh: &TriMesh, quads: &Quads) {
    put_u32(
        bytes,
        [
            count(mesh.points.len()),
            count(mesh.triangles.len()),
            count(quads.corners.len()),
        ],
    );
    put_f64(bytes, mesh.points.iter().flatten().copied());
    put_u32(
        bytes,
        mesh.triangles
            .iter()
            .flatten()
            .chain(quads.corners.iter().flatten())
            .chain(quads.triangles.iter().flatten())
            .copied(),
    );
}

/// Write surfaces by their numbers, and a surface mesh if there is one.
/// The file is written under another name first and then put in place, so
/// that a failed write leaves the old one.
pub fn write(
    path: &Path,
    surfaces: &BTreeMap<u32, &PartSurface>,
    stored: Option<&StoredMesh>,
) -> Result<(), Error> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    put_u32(&mut bytes, [VERSION, count(surfaces.len())]);
    for (&id, surface) in surfaces {
        put_u32(&mut bytes, [id]);
        put_faces(&mut bytes, &surface.mesh, &surface.quads);
    }
    put_u32(&mut bytes, [u32::from(stored.is_some())]);
    if let Some(stored) = stored {
        let surface = &stored.surface;
        put_text(&mut bytes, &stored.recipe);
        let check = stored
            .check
            .as_ref()
            .and_then(|c| serde_json::to_string(c).ok());
        put_text(&mut bytes, &check.unwrap_or_default());
        put_faces(&mut bytes, &surface.mesh, &surface.quads);
        put_u32(&mut bytes, surface.triangle_patch.iter().copied());
        put_u32(&mut bytes, [count(surface.ridge_points.len())]);
        for (ridge, grid) in surface.ridge_points.iter().enumerate() {
            let id = surface.ridge_ids.get(ridge).copied().unwrap_or(u32::MAX);
            put_u32(&mut bytes, [id, count(grid.len())]);
            put_u32(&mut bytes, grid.iter().copied());
        }
        let layers = &surface.layers;
        put_u32(&mut bytes, [count(layers.sides.len())]);
        for side in &layers.sides {
            put_u32(
                &mut bytes,
                [
                    side.ridge,
                    count(side.place),
                    side.side.index() as u32,
                    side.patch,
                ],
            );
            put_f64(&mut bytes, [side.first_height, side.growth]);
            put_u32(
                &mut bytes,
                [side.wanted, side.least, side.most, count(side.fewer.len())],
            );
            put_f64(&mut bytes, side.fewer.iter().flatten().copied());
        }
        for list in [&layers.quads, &layers.triangles] {
            put_u32(&mut bytes, [count(list.len())]);
            put_u32(&mut bytes, list.iter().copied());
        }
        put_u32(&mut bytes, [layers.max_step, count(layers.tops.len())]);
        put_f64(&mut bytes, layers.tops.iter().flat_map(|&(a, b)| [a, b]));
    }
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".part");
    crate::files::write(&temporary, &bytes)?;
    crate::files::rename(&temporary, path)?;
    Ok(())
}

/// Read the surfaces of a geometry file, by their numbers.
pub fn read(path: &Path) -> Result<BTreeMap<u32, PartSurface>, Error> {
    Ok(read_all(path, false)?.0)
}

/// Read the surface mesh of a geometry file, if it has one.
pub fn read_mesh(path: &Path) -> Result<Option<StoredMesh>, Error> {
    Ok(read_all(path, true)?.1)
}

fn read_all(
    path: &Path,
    with_mesh: bool,
) -> Result<(BTreeMap<u32, PartSurface>, Option<StoredMesh>), Error> {
    let bytes = crate::files::read(path)?;
    let bad = |what: &str| Error::Format(format!("{}: {what}", path.display()));
    let mut r = Reader {
        bytes: &bytes,
        at: 0,
    };
    if r.take(8).ok_or_else(|| bad("not a geometry file"))? != MAGIC {
        return Err(bad("not a geometry file"));
    }
    let short = || bad("the file ends early");
    let range = || bad("a number is out of range");
    let version = r.u32().ok_or_else(short)?;
    if !(1..=VERSION).contains(&version) {
        return Err(bad(&format!("version {version} is not read")));
    }
    let mut surfaces = BTreeMap::new();
    for _ in 0..r.u32().ok_or_else(short)? {
        let id = r.u32().ok_or_else(short)?;
        let (mesh, quads) = r.faces().ok_or_else(short)?.ok_or_else(range)?;
        surfaces.insert(id, PartSurface { mesh, quads });
    }
    let has_mesh = version >= 2 && r.u32().ok_or_else(short)? != 0;
    if !with_mesh || !has_mesh {
        return Ok((surfaces, None));
    }
    let recipe = r.text().ok_or_else(short)?;
    let check = r.text().ok_or_else(short)?;
    let (mesh, quads) = r.faces().ok_or_else(short)?.ok_or_else(range)?;
    let (points, triangles) = (mesh.points.len(), mesh.triangles.len());
    let triangle_patch = r.u32s(triangles).ok_or_else(short)?;
    let mut ridge_points = Vec::new();
    let mut ridge_ids = Vec::new();
    for _ in 0..r.u32().ok_or_else(short)? {
        ridge_ids.push(r.u32().ok_or_else(short)?);
        let n = r.u32().ok_or_else(short)? as usize;
        let grid = r.u32s(n).ok_or_else(short)?;
        if grid.iter().any(|&v| v as usize >= points) {
            return Err(range());
        }
        ridge_points.push(grid);
    }
    let mut layers = SurfaceLayers::default();
    for _ in 0..r.u32().ok_or_else(short)? {
        let [ridge, place, side, patch] = r.array().ok_or_else(short)?;
        let [first_height, growth] = [(); 2].map(|_| r.f64());
        let [wanted, least, most, fewer] = r.array().ok_or_else(short)?;
        let mut places = Vec::new();
        for _ in 0..fewer {
            places.push([
                r.f64().ok_or_else(short)?,
                r.f64().ok_or_else(short)?,
                r.f64().ok_or_else(short)?,
            ]);
        }
        if place as usize >= ridge_points.len() || side > 1 {
            return Err(range());
        }
        layers.sides.push(SideLayers {
            ridge,
            place: place as usize,
            side: RidgeSide::BOTH[side as usize],
            patch,
            first_height: first_height.ok_or_else(short)?,
            growth: growth.ok_or_else(short)?,
            wanted,
            least,
            most,
            fewer: places,
        });
    }
    let n = r.u32().ok_or_else(short)? as usize;
    layers.quads = r.u32s(n).ok_or_else(short)?;
    let n = r.u32().ok_or_else(short)? as usize;
    layers.triangles = r.u32s(n).ok_or_else(short)?;
    if layers
        .quads
        .iter()
        .any(|&q| q as usize >= quads.corners.len())
        || layers.triangles.iter().any(|&t| t as usize >= triangles)
    {
        return Err(range());
    }
    layers.max_step = r.u32().ok_or_else(short)?;
    for _ in 0..r.u32().ok_or_else(short)? {
        layers
            .tops
            .push((r.f64().ok_or_else(short)?, r.f64().ok_or_else(short)?));
    }
    let surface = SurfaceMesh {
        mesh,
        triangle_patch,
        ridge_points,
        ridge_ids,
        quads,
        layers,
    };
    Ok((
        surfaces,
        Some(StoredMesh {
            recipe,
            check: serde_json::from_str(&check).ok(),
            surface,
        }),
    ))
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let block = self.bytes.get(self.at..self.at.checked_add(n)?)?;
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

    fn array<const N: usize>(&mut self) -> Option<[u32; N]> {
        let mut values = [0; N];
        for v in &mut values {
            *v = self.u32()?;
        }
        Some(values)
    }

    fn u32s(&mut self, n: usize) -> Option<Vec<u32>> {
        // Not more than the file can hold, whatever the number says.
        if n > (self.bytes.len() - self.at) / 4 {
            return None;
        }
        (0..n).map(|_| self.u32()).collect()
    }

    fn text(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).ok()
    }

    /// The points, triangles and quadrilaterals of a surface: `None` if
    /// the file ends early, and `Some(None)` if a number is out of range.
    fn faces(&mut self) -> Option<Option<(TriMesh, Quads)>> {
        let [points, triangles, quads] = self.array()?.map(|n| n as usize);
        if points > (self.bytes.len() - self.at) / 24 {
            return None;
        }
        let mut mesh = TriMesh::default();
        for _ in 0..points {
            mesh.points.push([self.f64()?, self.f64()?, self.f64()?]);
        }
        let mut fine = true;
        let corners = self.u32s(triangles.checked_mul(3)?)?;
        fine &= corners.iter().all(|&v| (v as usize) < points);
        mesh.triangles = corners.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        let mut quad = Quads::default();
        let corners = self.u32s(quads.checked_mul(4)?)?;
        fine &= corners.iter().all(|&v| (v as usize) < points);
        quad.corners = corners
            .chunks(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();
        let halves = self.u32s(quads.checked_mul(2)?)?;
        fine &= halves.iter().all(|&t| (t as usize) < triangles);
        quad.triangles = halves.chunks(2).map(|c| [c[0], c[1]]).collect();
        Some(fine.then_some((mesh, quad)))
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
        write(&path, &BTreeMap::from([(4, &a), (9, &b)]), None).unwrap();
        assert_eq!(read_mesh(&path).unwrap(), None);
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

    // A surface mesh reads back exactly as it was written, next to the
    // surfaces; a file of the version before has none.
    #[test]
    fn a_surface_mesh_reads_back_exactly() {
        let folder = std::env::temp_dir().join(format!("pmesh-geom-mesh-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("case.pmesh.geom");
        let part = PartSurface::from(cube());
        let mut mesh = cube();
        mesh.points[5] = [0.1 + 0.2, 1.0 / 3.0, -0.0];
        let triangles = mesh.triangles.len();
        let surface = SurfaceMesh {
            triangle_patch: (0..triangles as u32).map(|t| t / 2).collect(),
            ridge_points: vec![vec![0, 1], vec![1, 3, 2]],
            ridge_ids: vec![7, 2],
            quads: Quads {
                corners: vec![[0, 2, 3, 1]],
                triangles: vec![[0, 1]],
            },
            layers: SurfaceLayers {
                sides: vec![SideLayers {
                    ridge: 2,
                    place: 1,
                    side: RidgeSide::Right,
                    patch: 3,
                    first_height: 0.1 + 0.2,
                    growth: 1.2,
                    wanted: 5,
                    least: 3,
                    most: 5,
                    fewer: vec![[1.0 / 3.0, 0.0, 2.0]],
                }],
                quads: vec![0],
                triangles: vec![4],
                max_step: 1,
                tops: vec![(0.5, 1.0 / 7.0)],
            },
            mesh,
        };
        let stored = StoredMesh {
            recipe: "{\"size\": 0.25}".to_string(),
            check: None,
            surface,
        };
        write(&path, &BTreeMap::from([(4, &part)]), Some(&stored)).unwrap();
        assert_eq!(read(&path).unwrap()[&4], part);
        assert_eq!(read_mesh(&path).unwrap().as_ref(), Some(&stored));
        // Without surfaces of parts.
        write(&path, &BTreeMap::new(), Some(&stored)).unwrap();
        assert!(read(&path).unwrap().is_empty());
        assert_eq!(read_mesh(&path).unwrap().as_ref(), Some(&stored));
        // A file cut short is refused, wherever it is cut.
        let bytes = std::fs::read(&path).unwrap();
        for cut in [3, 40, bytes.len() / 2] {
            std::fs::write(&path, &bytes[..bytes.len() - cut]).unwrap();
            assert!(read_mesh(&path).is_err(), "cut by {cut}");
        }
        // A file of version 1 ends after its surfaces.
        let mut old = Vec::new();
        old.extend_from_slice(MAGIC);
        put_u32(&mut old, [1, 1, 4]);
        put_faces(&mut old, &part.mesh, &part.quads);
        std::fs::write(&path, &old).unwrap();
        assert_eq!(read(&path).unwrap()[&4], part);
        assert_eq!(read_mesh(&path).unwrap(), None);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
