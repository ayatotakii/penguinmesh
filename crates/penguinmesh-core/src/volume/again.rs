//! Applying the quality improvement again to a finished volume mesh
//! (theory guide, volume meshing 6.2, "品質の改善のかけ直し").

use std::collections::HashMap;

use super::delaunay::{NONE, Tetrahedralization};
use super::fill::{VolumeMesh, VolumeOptions, VolumeProgress, check_options, target_sizes};
use super::recover::Surface;
use super::refine::Refiner;
use super::work::{WorkMesh, face_key};
use crate::{Error, TriMesh};

/// `mesh` with the second half of the quality improvement applied again
/// to the part filled with tetrahedra (`tets` and `pyramids` of the mesh):
/// up to `options.improve_rounds` rounds over the tetrahedra with a
/// dihedral angle below `options.improve_angle` degrees or above 180 less
/// it. The border of that part, the points on it but for the apexes of
/// pyramids, the cells of the layers and of a core of cubes and the bases
/// of the pyramids stay as they are. The target sizes come from that
/// border with the sizes of `options`, as when the mesh was made.
pub fn improve_volume(
    mesh: &VolumeMesh,
    options: &VolumeOptions,
    watch: &mut dyn FnMut(VolumeProgress) -> bool,
) -> Result<VolumeMesh, Error> {
    check_options(options)?;
    if mesh.tets.is_empty() {
        return Ok(mesh.clone());
    }
    // The border of the part: the faces of its tetrahedra that only one of
    // them has, going around as seen from outside.
    let mut faces: HashMap<[u32; 3], Vec<(u32, usize)>> = HashMap::new();
    for (t, &tet) in mesh.tets.iter().enumerate() {
        for slot in 0..4 {
            faces
                .entry(face_key(tet, slot))
                .or_default()
                .push((t as u32, slot));
        }
    }
    let mut border: Vec<[u32; 3]> = Vec::new();
    for &tet in &mesh.tets {
        for slot in 0..4 {
            if faces[&face_key(tet, slot)].len() == 1 {
                border.push(outer_face(tet, slot));
            }
        }
    }
    // The points of the border come first, in the order of their numbers,
    // then the other points of the part: those that may move.
    let mut on_border = vec![false; mesh.points.len()];
    for face in &border {
        for &v in face {
            on_border[v as usize] = true;
        }
    }
    let mut in_part = vec![false; mesh.points.len()];
    for tet in &mesh.tets {
        for &v in tet {
            in_part[v as usize] = true;
        }
    }
    // The corners of the pyramids are on the border too, even where no
    // tetrahedron has them: the apexes move with their pyramids, which
    // need where the bases are.
    for pyramid in &mesh.pyramids {
        for &v in pyramid {
            in_part[v as usize] = true;
            on_border[v as usize] = true;
        }
    }
    let mut local = vec![u32::MAX; mesh.points.len()];
    let mut global: Vec<u32> = Vec::new();
    for pass in [true, false] {
        for v in 0..mesh.points.len() {
            if in_part[v] && on_border[v] == pass {
                local[v] = global.len() as u32;
                global.push(v as u32);
            }
        }
    }
    let fixed = (0..mesh.points.len())
        .filter(|&v| in_part[v] && on_border[v])
        .count();
    let at = |v: u32| local[v as usize];
    let points: Vec<_> = global.iter().map(|&v| mesh.points[v as usize]).collect();
    let tets: Vec<[u32; 4]> = mesh.tets.iter().map(|tet| tet.map(at)).collect();
    let mut neighbors = vec![[NONE; 4]; tets.len()];
    for list in faces.values() {
        if let [(a, i), (b, j)] = list.as_slice() {
            neighbors[*a as usize][*i] = *b;
            neighbors[*b as usize][*j] = *a;
        }
    }
    let start = Tetrahedralization {
        points,
        tets,
        neighbors,
        given_points: fixed,
    };
    let mut work = WorkMesh::new(&start);
    work.label = mesh.depth.clone();
    // The target sizes, from the border as when the mesh was made.
    let border_local: Vec<[u32; 3]> = border.iter().map(|f| f.map(at)).collect();
    let border_surface = TriMesh {
        points: start.points[..fixed].to_vec(),
        triangles: border_local.clone(),
    };
    let (field, given) = target_sizes(&border_surface, options);
    let mut size = given;
    size.extend(start.points[fixed..].iter().map(|&p| field.at(p)));
    let constraints = Surface::new(&border_local);
    // The apexes of the pyramids, with their bases going around as they are
    // (volume meshing 7.3 step P4).
    let mut apex_bases: Vec<Vec<[u32; 4]>> = vec![Vec::new(); fixed];
    for pyramid in &mesh.pyramids {
        let apex = at(pyramid[4]);
        if apex != u32::MAX && (apex as usize) < fixed {
            apex_bases[apex as usize].push([0, 1, 2, 3].map(|k| at(pyramid[k])));
        }
    }
    {
        let mut refiner = Refiner {
            first_free: fixed as u32,
            threads: options.threads,
            mark: Vec::new(),
            watch,
            reported: 0.0,
            mesh: &mut work,
            surface: &constraints,
            size,
            field: &field,
            apex_bases,
        };
        refiner.improve_bad(options.improve_angle, options.improve_rounds, 0.0)?;
    }
    // Back to the numbers of the mesh: the points that are used keep their
    // order, the points added follow them.
    let mut used = vec![false; mesh.points.len()];
    let mut used_new = vec![false; work.points.len()];
    for t in work.live() {
        for v in work.tets[t as usize] {
            match global.get(v as usize) {
                Some(&g) => used[g as usize] = true,
                None => used_new[v as usize] = true,
            }
        }
    }
    let others = mesh
        .prisms
        .iter()
        .flatten()
        .chain(mesh.hexahedra.iter().flatten())
        .chain(mesh.layer_tets.iter().flatten())
        .chain(mesh.layer_pyramids.iter().flatten())
        .chain(mesh.pyramids.iter().flatten());
    for &v in others {
        used[v as usize] = true;
    }
    let mut number = vec![u32::MAX; mesh.points.len()];
    let mut out_points = Vec::new();
    for v in 0..mesh.points.len() {
        if used[v] {
            number[v] = out_points.len() as u32;
            out_points.push(match local[v] {
                u32::MAX => mesh.points[v],
                l => work.points[l as usize],
            });
        }
    }
    let mut number_new = vec![u32::MAX; work.points.len()];
    for v in global.len()..work.points.len() {
        if used_new[v] {
            number_new[v] = out_points.len() as u32;
            out_points.push(work.points[v]);
        }
    }
    let from_work = |v: u32| match global.get(v as usize) {
        Some(&g) => number[g as usize],
        None => number_new[v as usize],
    };
    let renumber = |v: u32| number[v as usize];
    let live: Vec<u32> = work.live().collect();
    Ok(VolumeMesh {
        points: out_points,
        tets: live
            .iter()
            .map(|&t| work.tets[t as usize].map(from_work))
            .collect(),
        depth: live.iter().map(|&t| work.label[t as usize]).collect(),
        pyramids: mesh.pyramids.iter().map(|p| p.map(renumber)).collect(),
        prisms: mesh.prisms.iter().map(|p| p.map(renumber)).collect(),
        hexahedra: mesh.hexahedra.iter().map(|h| h.map(renumber)).collect(),
        layer_tets: mesh.layer_tets.iter().map(|t| t.map(renumber)).collect(),
        layer_pyramids: mesh
            .layer_pyramids
            .iter()
            .map(|p| p.map(renumber))
            .collect(),
        core: mesh.core,
    })
}

/// The face of a tetrahedron opposite a corner, going around as seen from
/// outside the tetrahedron.
fn outer_face(tet: [u32; 4], slot: usize) -> [u32; 3] {
    // The faces opposite each corner of a positive tetrahedron, going
    // around outwards.
    const OUT: [[usize; 3]; 4] = [[1, 3, 2], [0, 2, 3], [0, 3, 1], [0, 1, 2]];
    OUT[slot].map(|k| tet[k])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::fill::{check_volume, check_volume_with_quads, fill};
    use crate::volume::pyramids::{fill_with_quads, tests::quad_box};
    use crate::volume::quality::tet_dihedral_angles_deg;

    /// The smallest dihedral angle of the tetrahedra filled in.
    fn smallest(mesh: &VolumeMesh) -> f64 {
        (mesh.tets.iter())
            .map(|t| {
                let angles = tet_dihedral_angles_deg(&t.map(|v| mesh.points[v as usize]));
                angles.into_iter().fold(180.0, f64::min)
            })
            .fold(180.0, f64::min)
    }

    // Volume meshing 6.2, "品質の改善のかけ直し" (required): applied again
    // to a mesh made without the rounds, the improvement keeps the required
    // properties and the surface, makes the worst tetrahedron no worse, and
    // comes to the same result each time. With no rounds it changes nothing.
    #[test]
    fn the_improvement_applied_again_keeps_the_surface() {
        let outer = crate::primitive::box_surface([-1.0; 3], [1.0; 3]).unwrap();
        let inner = crate::primitive::sphere_surface([0.1, 0.0, 0.0], 0.4, 3).unwrap();
        let mut surface = outer.clone();
        let shift = surface.points.len() as u32;
        surface.points.extend(&inner.points);
        surface
            .triangles
            .extend(inner.triangles.iter().map(|t| t.map(|v| v + shift)));
        let without = VolumeOptions {
            max_size: Some(0.3),
            improve_rounds: 0,
            ..VolumeOptions::default()
        };
        let made = fill(&surface, &without).unwrap();
        let options = VolumeOptions {
            improve_rounds: 0,
            ..without.clone()
        };
        assert_eq!(
            improve_volume(&made, &options, &mut |_| true).unwrap(),
            made
        );
        let options = VolumeOptions {
            improve_rounds: 30,
            ..without
        };
        let again = improve_volume(&made, &options, &mut |_| true).unwrap();
        assert!(check_volume(&surface, &again, &options).required_hold());
        let n = surface.points.len();
        assert_eq!(again.points[..n], made.points[..n]);
        assert!(smallest(&again) >= smallest(&made));
        assert_ne!(again, made);
        assert_eq!(
            improve_volume(&made, &options, &mut |_| true).unwrap(),
            again
        );
    }

    // The same with pyramids on quadrilaterals (required): their bases stay,
    // their apexes may move.
    #[test]
    fn the_improvement_applied_again_keeps_the_bases_of_pyramids() {
        let (surface, quads) = quad_box([3, 3, 3], [1.0, 1.0, 1.0]);
        let without = VolumeOptions {
            max_size: Some(0.2),
            improve_rounds: 0,
            ..VolumeOptions::default()
        };
        let made = fill_with_quads(&surface, &quads, &without).unwrap();
        assert!(!made.pyramids.is_empty());
        let options = VolumeOptions {
            improve_rounds: 30,
            ..without
        };
        let again = improve_volume(&made, &options, &mut |_| true).unwrap();
        assert!(check_volume_with_quads(&surface, &quads, &again, &options).required_hold());
        let n = surface.points.len();
        assert_eq!(again.points[..n], made.points[..n]);
        let bases = |mesh: &VolumeMesh| -> Vec<[crate::math::Vec3; 4]> {
            (mesh.pyramids.iter())
                .map(|p| [0, 1, 2, 3].map(|k| mesh.points[p[k] as usize]))
                .collect()
        };
        assert_eq!(bases(&again), bases(&made));
        assert!(smallest(&again) >= smallest(&made));
    }
    // Volume meshing 6.2 step 6 (required): four points of the lattice of
    // a core of cubes that would lie in one plane make a tetrahedron with
    // next to no volume. Two of its edges that do not meet cross, as far
    // as the numbers can tell, so the middle of one lies on the other, and
    // neither that edge nor the tetrahedron can be taken out by other
    // tetrahedra on the same points: these are flat too. The edge is
    // divided all the same, at a point off its middle, and the tetrahedron
    // is gone. The points are those of a mesh of a ship's hull.
    #[test]
    fn an_edge_whose_middle_lies_on_another_edge_is_divided_beside_it() {
        let points = vec![
            [1.3175030302734376, -0.4014393487809671, 0.3014822739381673],
            [1.3236315400390626, -0.4014393487809671, 0.29535376417254255],
            [1.3205672851562502, -0.39224658413252955, 0.2984180190553549],
            [1.3205672851562502, -0.40450360366377947, 0.2984180190553549],
            [1.3144387753906253, -0.40450360366377947, 0.2984180190553549],
            [1.3144387753906253, -0.39837509389815473, 0.2922895092897302],
        ];
        // Around the edge from point 0 to point 1; the third is the flat one.
        let made = VolumeMesh {
            points,
            tets: vec![[4, 1, 0, 5], [1, 0, 5, 2], [1, 0, 2, 3], [4, 1, 3, 0]],
            depth: vec![1; 4],
            pyramids: Vec::new(),
            prisms: Vec::new(),
            hexahedra: Vec::new(),
            layer_tets: Vec::new(),
            layer_pyramids: Vec::new(),
            core: None,
        };
        assert!(smallest(&made) < 1e-9);
        let volume = |mesh: &VolumeMesh| {
            (mesh.tets.iter())
                .map(|t| {
                    crate::volume::quality::tet_volume(&t.map(|v| mesh.points[v as usize])).abs()
                })
                .sum::<f64>()
        };
        let improved = improve_volume(&made, &VolumeOptions::default(), &mut |_| true).unwrap();
        assert!(smallest(&improved) > 10.0, "{}", smallest(&improved));
        assert_eq!(improved.points[..6], made.points[..]);
        assert_eq!(improved.points.len(), 7);
        assert!((volume(&improved) - volume(&made)).abs() < 1e-12 * volume(&made));
    }
}
