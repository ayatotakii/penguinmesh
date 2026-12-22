//! Wavefront OBJ: reading and writing surfaces.
//!
//! Only the geometry is read: `v` lines (points) and `f` lines (faces).
//! Texture coordinates, normals, groups and materials are ignored. Faces
//! with more than three corners are split into triangles.

use std::io::Write;
use std::path::Path;

use crate::io::stl::weld;
use crate::math::Vec3;
use crate::{Error, TriMesh};

/// Read an OBJ file. Points at exactly the same position are merged, as
/// for STL: exporters often repeat points along texture seams.
pub fn read_obj(path: impl AsRef<Path>) -> Result<TriMesh, Error> {
    parse_obj(&crate::files::read_to_string(path)?)
}

/// Write a surface as OBJ: its points and triangles, nothing else. The
/// numbers are written so that reading them gives the same values.
pub fn write_obj(w: impl Write, mesh: &TriMesh) -> Result<(), Error> {
    let faces: Vec<&[u32]> = mesh.triangles.iter().map(|t| t.as_slice()).collect();
    write_obj_faces(w, &mesh.points, &faces)
}

/// Write points and faces of any number of points as OBJ.
pub fn write_obj_faces(mut w: impl Write, points: &[Vec3], faces: &[&[u32]]) -> Result<(), Error> {
    writeln!(w, "# PenguinMesh surface")?;
    for [x, y, z] in points {
        writeln!(w, "v {x} {y} {z}")?;
    }
    for face in faces {
        let ids: Vec<String> = face.iter().map(|v| (v + 1).to_string()).collect();
        writeln!(w, "f {}", ids.join(" "))?;
    }
    Ok(())
}

pub fn parse_obj(text: &str) -> Result<TriMesh, Error> {
    let mut points: Vec<Vec3> = Vec::new();
    let mut corners: Vec<Vec3> = Vec::new();
    // A backslash at the end of a line continues it on the next one.
    let joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
    for (number, line) in joined.lines().enumerate() {
        let invalid = |what: &str| Error::Format(format!("OBJ line {}: {what}", number + 1));
        let mut words = line.split('#').next().unwrap_or("").split_whitespace();
        match words.next() {
            Some("v") => {
                let mut point = [0.0; 3];
                for value in &mut point {
                    *value = words
                        .next()
                        .and_then(|w| w.parse::<f64>().ok())
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| invalid("a point needs three numbers"))?;
                }
                points.push(point);
            }
            Some("f") => {
                let mut face = Vec::new();
                for word in words {
                    // A corner is `v`, `v/vt`, `v//vn` or `v/vt/vn`; only `v` matters.
                    let index: i64 = word
                        .split('/')
                        .next()
                        .and_then(|w| w.parse().ok())
                        .ok_or_else(|| invalid("a face corner is not a point number"))?;
                    // Numbers count from 1; negative ones count back from
                    // the last point read so far.
                    let at = if index > 0 {
                        index - 1
                    } else {
                        points.len() as i64 + index
                    };
                    let point = usize::try_from(at)
                        .ok()
                        .filter(|_| index != 0)
                        .and_then(|at| points.get(at))
                        .ok_or_else(|| invalid("a face refers to a point that does not exist"))?;
                    face.push(*point);
                }
                if face.len() < 3 {
                    return Err(invalid("a face needs at least three corners"));
                }
                // Split a polygon into a fan of triangles from its first corner.
                for i in 1..face.len() - 1 {
                    corners.extend([face[0], face[i], face[i + 1]]);
                }
            }
            _ => {}
        }
    }
    if corners.is_empty() {
        return Err(Error::Format("the OBJ file has no faces".into()));
    }
    weld(&corners)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_and_faces_are_read() {
        let text = "# a square and a triangle\n\
                    v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0.5 2 0\n\
                    vn 0 0 1\nvt 0 0\n\
                    f 1/1/1 2/1/1 3/1/1 4/1/1\n\
                    f -2 -3 -1 # counted from the end\n";
        let mesh = parse_obj(text).unwrap();
        assert_eq!(mesh.points.len(), 5);
        assert_eq!(mesh.triangles.len(), 3);
        assert_eq!(
            mesh.corners(0),
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
        );
        assert_eq!(
            mesh.corners(1),
            [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(
            mesh.corners(2),
            [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.5, 2.0, 0.0]]
        );
    }

    #[test]
    fn repeated_points_are_merged() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3\nf 4 6 5\n";
        let mesh = parse_obj(text).unwrap();
        assert_eq!(mesh.points.len(), 4);
        assert_eq!(mesh.triangles.len(), 2);
    }

    #[test]
    fn mistakes_are_reported_with_their_line() {
        let error = |text| parse_obj(text).unwrap_err().to_string();
        assert!(error("v 0 0\n").contains("line 1"));
        assert!(error("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n").contains("line 4"));
        assert!(error("v 0 0 0\nv 1 0 0\nf 1 2\n").contains("three corners"));
        assert!(error("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n").contains("does not exist"));
        assert!(error("v 0 0 0\n").contains("no faces"));
    }

    #[test]
    fn written_surface_reads_back() {
        let mut mesh = crate::testutil::cube();
        mesh.points[2] = [0.1, -2.5e-7, 3.0e12];
        let mut out = Vec::new();
        write_obj(&mut out, &mesh).unwrap();
        let read = parse_obj(&String::from_utf8(out).unwrap()).unwrap();
        // Reading numbers the points in the order the faces use them.
        let corners = |m: &TriMesh| {
            (0..m.triangles.len())
                .map(|t| m.corners(t))
                .collect::<Vec<_>>()
        };
        assert_eq!(corners(&read), corners(&mesh));
    }
}
