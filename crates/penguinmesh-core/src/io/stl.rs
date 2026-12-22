//! STL reading and writing.
//!
//! STL stores every triangle with its own three corner coordinates. Reading
//! merges corners with bit-identical coordinates into shared points, which
//! recovers the connectivity. Corners that differ by rounding are not merged;
//! they show up as boundary edges in the topology report.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::io::Write;
use std::path::Path;

use crate::math::Vec3;
use crate::{Error, TriMesh};

const HEADER_LEN: usize = 80;
const FACET_LEN: usize = 50;

/// Read an STL file, ASCII or binary.
pub fn read_stl(path: impl AsRef<Path>) -> Result<TriMesh, Error> {
    parse_stl(&crate::files::read(path)?)
}

/// Parse the contents of an STL file, ASCII or binary.
pub fn parse_stl(bytes: &[u8]) -> Result<TriMesh, Error> {
    let corners = match binary_facet_count(bytes) {
        Some(n) => parse_binary(bytes, n),
        None => parse_ascii(bytes)?,
    };
    if corners.is_empty() {
        return Err(Error::Format("STL contains no triangles".into()));
    }
    weld(&corners)
}

/// A file is binary exactly when its size matches the facet count stored
/// after the header. Checking for a leading "solid" is unreliable because
/// many binary files start with that word too.
fn binary_facet_count(bytes: &[u8]) -> Option<usize> {
    let field = bytes.get(HEADER_LEN..HEADER_LEN + 4)?;
    let n = u32::from_le_bytes(field.try_into().ok()?) as usize;
    let expected = n.checked_mul(FACET_LEN)?.checked_add(HEADER_LEN + 4)?;
    (bytes.len() == expected).then_some(n)
}

fn parse_binary(bytes: &[u8], facets: usize) -> Vec<Vec3> {
    let mut corners = Vec::with_capacity(facets * 3);
    for facet in bytes[HEADER_LEN + 4..].as_chunks::<FACET_LEN>().0 {
        // Layout: normal (12 bytes), three corners (36 bytes), attribute (2 bytes).
        for corner in facet[12..48].as_chunks::<12>().0 {
            let mut p = [0.0; 3];
            for (c, raw) in p.iter_mut().zip(corner.as_chunks::<4>().0) {
                *c = f64::from(f32::from_le_bytes(*raw));
            }
            corners.push(p);
        }
    }
    corners
}

fn parse_ascii(bytes: &[u8]) -> Result<Vec<Vec3>, Error> {
    // Solid names may be in a legacy encoding; only the numbers matter here.
    let text = String::from_utf8_lossy(bytes);
    let mut tokens = text.split_ascii_whitespace();
    let mut corners = Vec::new();
    while let Some(token) = tokens.next() {
        if !token.eq_ignore_ascii_case("vertex") {
            continue;
        }
        let mut p = [0.0; 3];
        for c in &mut p {
            let word = tokens
                .next()
                .ok_or_else(|| Error::Format("ASCII STL ends in the middle of a vertex".into()))?;
            *c = word.parse().map_err(|_| {
                Error::Format(format!("ASCII STL has an invalid coordinate '{word}'"))
            })?;
        }
        corners.push(p);
    }
    if corners.is_empty() {
        return Err(Error::Format(
            "not an STL file: the size does not match a binary STL and no ASCII vertices were found"
                .into(),
        ));
    }
    if corners.len() % 3 != 0 {
        return Err(Error::Format(format!(
            "ASCII STL has {} vertices, which is not a multiple of 3",
            corners.len()
        )));
    }
    Ok(corners)
}

/// Merge corners with identical coordinates. Points are numbered in order of
/// first appearance, so the result does not depend on hash iteration order.
///
/// A triangle with two corners at one point is left out: it is a line, not
/// a face. Files have such triangles where two of their points coincide,
/// on both sides of the edge between the two.
pub(crate) fn weld(corners: &[Vec3]) -> Result<TriMesh, Error> {
    let mut index: HashMap<[u64; 3], u32> = HashMap::new();
    let mut points = Vec::new();
    let mut triangles = Vec::with_capacity(corners.len() / 3);
    for tri in corners.as_chunks::<3>().0 {
        if !tri.iter().flatten().all(|c| c.is_finite()) {
            return Err(Error::Format("STL has a non-finite coordinate".into()));
        }
        // Adding 0.0 turns -0.0 into +0.0 so both map to the same point.
        let tri = tri.map(|p| p.map(|c| c + 0.0));
        if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
            continue;
        }
        let mut ids = [0u32; 3];
        for (id, p) in ids.iter_mut().zip(tri) {
            *id = match index.entry(p.map(f64::to_bits)) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => {
                    let new = u32::try_from(points.len())
                        .map_err(|_| Error::Format("STL has more than 2^32 points".into()))?;
                    points.push(p);
                    *e.insert(new)
                }
            };
        }
        triangles.push(ids);
    }
    Ok(TriMesh { points, triangles })
}

/// Write a binary STL. Coordinates are rounded to `f32` as the format requires.
pub fn write_stl_binary(mut w: impl Write, mesh: &TriMesh) -> Result<(), Error> {
    let count = u32::try_from(mesh.triangles.len()).map_err(|_| {
        Error::InvalidInput("binary STL cannot hold more than 2^32 triangles".into())
    })?;
    let mut header = [0u8; HEADER_LEN];
    let label = b"PenguinMesh binary STL";
    header[..label.len()].copy_from_slice(label);
    w.write_all(&header)?;
    w.write_all(&count.to_le_bytes())?;
    for t in 0..mesh.triangles.len() {
        let normal = mesh.unit_normal(t).unwrap_or([0.0; 3]);
        for v in std::iter::once(normal).chain(mesh.corners(t)) {
            for c in v {
                w.write_all(&(c as f32).to_le_bytes())?;
            }
        }
        w.write_all(&[0, 0])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

    const ASCII_TRIANGLES: &str = "solid demo
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex 1 0 0
      vertex 1.0 1e0 -0.0
      vertex 0 1 0
    endloop
  endfacet
endsolid demo
";

    #[test]
    fn ascii_is_parsed_and_welded() {
        let mesh = parse_stl(ASCII_TRIANGLES.as_bytes()).unwrap();
        assert_eq!(mesh.points.len(), 4);
        assert_eq!(mesh.triangles, vec![[0, 1, 2], [1, 3, 2]]);
        assert_eq!(mesh.points[3], [1.0, 1.0, 0.0]);
    }

    #[test]
    fn a_triangle_with_two_corners_at_one_point_is_left_out() {
        // Two points of a file coincide: the two triangles at the edge
        // between them are lines. Without them the square is as it is
        // without the doubled point.
        let (a, b, c, d) = (
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        );
        let doubled = [-0.0, 1.0, 0.0];
        let corners = [a, b, c, d, doubled, c, a, c, d, doubled, d, a];
        let mesh = weld(&corners).unwrap();
        assert_eq!(mesh.points, vec![a, b, c, d]);
        assert_eq!(mesh.triangles, vec![[0, 1, 2], [0, 2, 3]]);
    }

    #[test]
    fn binary_round_trip_keeps_connectivity() {
        let cube = cube();
        let mut bytes = Vec::new();
        write_stl_binary(&mut bytes, &cube).unwrap();
        assert_eq!(bytes.len(), 84 + 50 * 12);
        let read = parse_stl(&bytes).unwrap();
        assert_eq!(read.points.len(), 8);
        assert_eq!(read.triangles.len(), 12);
        // Same geometry, triangle by triangle (point numbering may differ).
        for t in 0..12 {
            assert_eq!(read.corners(t), cube.corners(t));
        }
    }

    #[test]
    fn binary_starting_with_solid_is_still_binary() {
        let mut bytes = Vec::new();
        write_stl_binary(&mut bytes, &cube()).unwrap();
        bytes[..5].copy_from_slice(b"solid");
        assert_eq!(parse_stl(&bytes).unwrap().triangles.len(), 12);
    }

    #[test]
    fn bad_input_is_rejected() {
        assert!(matches!(parse_stl(b"hello"), Err(Error::Format(_))));
        assert!(matches!(
            parse_stl(b"solid x\nvertex 0 0\n"),
            Err(Error::Format(_))
        ));
        assert!(matches!(
            parse_stl(b"vertex 0 0 0 vertex 1 0 0"),
            Err(Error::Format(_))
        ));
        assert!(matches!(
            parse_stl(b"vertex 0 0 0 vertex 1 0 0 vertex 0 nan 0"),
            Err(Error::Format(_))
        ));
    }
}
