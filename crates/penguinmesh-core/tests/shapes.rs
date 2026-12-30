//! The test shapes: every shape in `tests/cases/cases.json` is meshed from
//! end to end and checked against the properties the theory guide requires
//! (guide 5.2; for the patches listed under `quads`, which are made of
//! structured grids of quadrilaterals, quad-surface-meshing 5.2). The volume
//! mesh has a pyramid on every quadrilateral (volume meshing 7). Run with
//! `--nocapture` to see the measured quality.
//!
//! A case may give patches their way to be made: `"quads"` lists patches
//! made as structured grids, `"methods"` maps patch numbers, or `"all"`,
//! to a method by its name in project files (`"quad_dominant"`).
//!
//! The points go onto the curved surface made from the input (guide 6.4)
//! unless the case says `"curved": false`. A shape that is a unit sphere
//! says `"exact": "unit_sphere"`, and the distance of the mesh from the
//! sphere is measured.
//!
//! A case may draw ridges after the detection, as the draw tool does:
//! `"add_ridges"` lists them, each by the points of the mesh it passes.
//!
//! A case may divide ridges in a way of their own: `"divisions"` maps ridge
//! numbers to the number of segments, and the length of the last segment
//! over that of the first (`"ratio"`).
//!
//! A case may set layers along ridges (theory: layers 6): `"layers"` gives
//! the first height, the growth and the number of layers, for both sides
//! of every ridge, or of the ridges it lists by number under `"ridges"`,
//! on the patches it lists under `"patches"` if it does. Its pass line is
//! under `"layer_limits"` (layers 5.2, L5 and L6).
//!
//! A case may set layers of the volume mesh on its patches (layers 7):
//! `"volume_layers"` gives their setting, for all patches or for those
//! listed under `"patches"`, the least scaled Jacobian that passes, and,
//! under `"fans"`, the ridges that have a fan, by their place, and the
//! parts of the fans (layers 8.5).
//!
//! A case may be made of several parts, as a project is (ADR 0018):
//! `"parts"` lists them in place of `"file"`, each with its file and, if
//! it has them, the factors `"scale"` and the shift `"translate"` of its
//! transform. The parts are joined where their borders lie on each other.
//! Every part gets the ridges found on it; with `"ridges": "whole"` the
//! ridges are found on the parts put together, as Detect in the window
//! finds them, which does not find the joined edges in a flat face. The
//! borders of the parts get the ridges they lack (ADR 0019). With `"cut"`,
//! an axis, a coordinate and the side that stays, the parts are cut at
//! that plane and the borders the cut leaves are closed with a part; a
//! list of such planes is cut at one after the other.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use penguinmesh_core::TriMesh;
use penguinmesh_core::cap;
use penguinmesh_core::io::read_surface;
use penguinmesh_core::knife::Cut;
use penguinmesh_core::project::{CutPart, PartSurface, Project, Source};
use penguinmesh_core::ridge::{Edge, RidgeGraph, RidgeOptions, RidgeSet};
use penguinmesh_core::spacing::{RidgeRule, distribute_points_keeping};
use penguinmesh_core::surface::{
    LayerSetting, PatchMethod, RidgeLayers, RidgeSide, SurfaceOptions, check_surface,
    generate_surface, kept_ridges, ridge_sides, structured_grid_obstacles,
};
use penguinmesh_core::transform::Transform;
use penguinmesh_core::volume::{VolumeOptions, check_volume_with_layers, fill_with_layers};
use serde_json::Value;

fn cases_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/cases")
}

/// The surface of a case made of parts, its ridges and the edges along
/// which the parts are joined: the parts as a project assembles them.
fn joined_parts(name: &str, case: &Value, parts: &[Value]) -> (TriMesh, RidgeSet, Vec<Edge>) {
    let whole = case["ridges"].as_str() == Some("whole");
    let vector = |value: &Value, or: f64| -> [f64; 3] {
        std::array::from_fn(|k| value[k].as_f64().unwrap_or(or))
    };
    let mut project = Project::new();
    let mut surfaces = Vec::new();
    for (id, part) in parts.iter().enumerate() {
        let file = part["file"].as_str().unwrap();
        let mesh = read_surface(cases_dir().join(file)).unwrap();
        let transform = Transform {
            scale: vector(&part["scale"], 1.0),
            translate: vector(&part["translate"], 0.0),
            ..Transform::IDENTITY
        };
        // Ridges are found on the part as it is placed.
        let ridges = if whole {
            RidgeSet::default()
        } else {
            RidgeSet::detect(&transform.apply(&mesh), &RidgeOptions::default())
        };
        let source = Source::Imported {
            id: id as u32,
            from: file.into(),
        };
        let at = project.add(None, source, &mesh, ridges).unwrap();
        project.set_transform(at, transform).unwrap();
        surfaces.push(PartSurface::from(mesh));
    }
    // One plane, or several that are cut at one after the other.
    let planes = match case.get("cut") {
        Some(serde_json::Value::Array(planes)) => planes.clone(),
        Some(plane) => vec![plane.clone()],
        None => Vec::new(),
    };
    for plane in planes {
        let plane = Cut {
            axis: plane["axis"].as_u64().unwrap() as usize,
            at: plane["at"].as_f64().unwrap(),
            keep_above: plane["keep_above"].as_bool().unwrap(),
            within: 0.0,
        };
        for (part, surface) in surfaces.iter_mut().enumerate() {
            match project.cut_part(part, surface, &plane).unwrap() {
                CutPart::Cut(left, _) => *surface = left,
                other => panic!("{name}: part {part} is not cut: {other:?}"),
            }
        }
        let open = project.assemble(&surfaces);
        let borders = cap::borders(&open.mesh);
        let all: Vec<&cap::Border> = borders.iter().collect();
        assert!(!all.is_empty(), "{name}: the cut leaves no border");
        let closed = project.close_borders(&surfaces, &open, &all, None).unwrap();
        for (part, surface) in closed.turned {
            surfaces[part] = surface;
        }
        surfaces.push(closed.surface);
        project.check_ridges(&surfaces).unwrap();
    }
    let mut assembly = project.assemble(&surfaces);
    assert!(!assembly.seams.is_empty(), "{name}: no parts are joined");
    if whole {
        // Parts that were only opened have no ridges.
        assert!(assembly.ridges.is_empty(), "{name}");
        let found = RidgeSet::detect(&assembly.mesh, &RidgeOptions::default());
        project.take_ridges(&assembly, &found).unwrap();
        assembly = project.assemble(&surfaces);
    }
    let ridges = assembly.ridges.clone();
    // What is handed back to the parts is what is assembled again.
    project.take_ridges(&assembly, &ridges).unwrap();
    project.check_ridges(&surfaces).unwrap();
    assert_eq!(project.assemble(&surfaces), assembly, "{name}");
    // Every border edge of a part has a ridge.
    let mut on_ridge: Vec<Edge> = ridges
        .lines()
        .iter()
        .flat_map(|line| line.points.windows(2))
        .map(|pair| (pair[0].min(pair[1]), pair[0].max(pair[1])))
        .collect();
    on_ridge.sort_unstable();
    let bare = |edge: &&Edge| on_ridge.binary_search(edge).is_err();
    assert_eq!(
        assembly.bounds.iter().filter(bare).count(),
        0,
        "{name}: border edges of parts without a ridge"
    );
    (assembly.mesh, ridges, assembly.seams)
}

/// What one test shape gives: its lines of the tables, and what fails.
#[derive(Default)]
struct Report {
    surface: Option<String>,
    failures: Vec<String>,
    volumes: Vec<String>,
    quads: Vec<String>,
    pyramids: Vec<String>,
    volume_layers: Vec<String>,
    cubes: Vec<String>,
    dominant: Vec<String>,
    layers: Vec<String>,
    exact: Vec<String>,
}

/// Mesh one test shape from end to end and check it.
fn run_case(case: &Value) -> Report {
    let mut report = Report::default();
    let Report {
        surface,
        failures,
        volumes,
        quads,
        pyramids,
        volume_layers,
        cubes,
        dominant,
        layers,
        exact,
    } = &mut report;
    {
        let name = case["name"].as_str().unwrap();
        let size = case["size"].as_f64().unwrap();
        let (mesh, mut ridges, seams) = match case["parts"].as_array() {
            Some(parts) => joined_parts(name, case, parts),
            None => {
                let file = cases_dir().join(case["file"].as_str().unwrap());
                let mesh = read_surface(file).unwrap();
                // A shape may be meshed without any ridge, its corners and
                // creases left to the faces.
                let ridges = if case["ridges"].as_str() == Some("none") {
                    RidgeSet::default()
                } else {
                    RidgeSet::detect(&mesh, &RidgeOptions::default())
                };
                (mesh, ridges, Vec::new())
            }
        };
        // The patches end at the joined edges too.
        let graph_of = |ridges: &RidgeSet| -> RidgeGraph { ridges.graph_bounded(&mesh, &seams) };
        if let Some(lines) = case["add_ridges"].as_array() {
            for line in lines {
                let path: Vec<u32> = line
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| p.as_u64().unwrap() as u32)
                    .collect();
                assert!(
                    ridges.add(&mesh, &path),
                    "{name}: nothing added for {path:?}"
                );
            }
            ridges
                .check(&mesh)
                .unwrap_or_else(|e| panic!("{name}: the drawn ridges are not valid: {e}"));
        }
        if let Some(divisions) = case["divisions"].as_object() {
            for (id, division) in divisions {
                let rule = RidgeRule {
                    segments: Some(division["segments"].as_u64().unwrap() as u32),
                    ratio: division["ratio"].as_f64().unwrap(),
                    ..RidgeRule::default()
                };
                ridges.set_rule(ridges.find(id).unwrap(), rule);
            }
        }
        if let Some(layers) = case.get("layers") {
            let setting = LayerSetting {
                first_height: layers["first_height"].as_f64().unwrap(),
                growth: layers["growth"].as_f64().unwrap(),
                layers: layers["layers"].as_u64().unwrap() as u32,
            };
            let sides = ridge_sides(&mesh, &graph_of(&ridges));
            let which: Vec<usize> = match layers["ridges"].as_array() {
                Some(list) => list
                    .iter()
                    .map(|id| ridges.find(&id.to_string()).unwrap())
                    .collect(),
                None => (0..ridges.len()).collect(),
            };
            let patches: Option<Vec<u64>> = layers["patches"]
                .as_array()
                .map(|list| list.iter().map(|p| p.as_u64().unwrap()).collect());
            for r in which {
                let mut both = RidgeLayers::default();
                for side in RidgeSide::BOTH {
                    let Some(patch) = sides[r][side.index()] else {
                        continue;
                    };
                    if patches
                        .as_ref()
                        .is_none_or(|list| list.contains(&u64::from(patch)))
                    {
                        both.set(side, Some(setting));
                    }
                }
                ridges.set_layers(r, both);
            }
        }
        let graph = graph_of(&ridges);
        // The faces may have a limit of their own, apart from the ridges.
        let max_size = case["max_size"].as_f64().unwrap_or(size);
        let mut options = SurfaceOptions::new(max_size);
        options.layers = ridges.lines().iter().map(|line| line.layers).collect();
        if case["curved"].as_bool() == Some(false) {
            options.patch_curved = vec![false; graph.patches.len()];
        }
        if let Some(patches) = case["quads"].as_array() {
            options.patch_method = vec![PatchMethod::Triangles; graph.patches.len()];
            for patch in patches {
                options.patch_method[patch.as_u64().unwrap() as usize] =
                    PatchMethod::StructuredQuads;
            }
        }
        if let Some(methods) = case["methods"].as_object() {
            options
                .patch_method
                .resize(graph.patches.len(), PatchMethod::Triangles);
            for (patch, method) in methods {
                let method: PatchMethod = serde_json::from_value(method.clone()).unwrap();
                if patch == "all" {
                    options.patch_method.fill(method);
                } else {
                    options.patch_method[patch.parse::<usize>().unwrap()] = method;
                }
            }
        }
        // The ridges around patches kept as they are keep their own points.
        let kept = kept_ridges(&graph, &options.patch_method);
        let grid =
            distribute_points_keeping(&mesh, &ridges, &vec![size; ridges.len()], &kept).unwrap();
        // A patch that cannot be a structured grid is refused with the
        // reason, by the generation and when asked beforehand
        // (quad-surface-meshing 5.2, P2, and 6.1).
        if let Some(refused) = case.get("refused") {
            let patch = refused["patch"].as_u64().unwrap() as usize;
            let reason = refused["reason"].as_str().unwrap();
            let expected = format!("patch {patch} cannot be a structured grid: {reason}");
            let mut with_it = options.clone();
            with_it.patch_method[patch] = PatchMethod::StructuredQuads;
            match generate_surface(&mesh, &graph, &grid, &with_it) {
                Ok(_) => failures.push(format!("{name}: patch {patch} was not refused")),
                Err(error) if !error.to_string().contains(&expected) => {
                    failures.push(format!("{name}: refused, but with: {error}"))
                }
                Err(_) => {}
            }
            let obstacles = structured_grid_obstacles(&mesh, &graph, &grid).unwrap();
            for (at, obstacle) in obstacles.iter().enumerate() {
                let fine = if at == patch {
                    obstacle
                        .as_ref()
                        .is_some_and(|text| text.starts_with(reason))
                } else {
                    // The patches made of grids here have nothing against it.
                    options.patch_method[at] == PatchMethod::Triangles || obstacle.is_none()
                };
                if !fine {
                    failures.push(format!("{name}: patch {at} is said to be {obstacle:?}"));
                }
            }
        }
        let result = match generate_surface(&mesh, &graph, &grid, &options) {
            Ok(result) => result,
            Err(error) => {
                failures.push(format!("{name}: {error}"));
                return report;
            }
        };
        let check = check_surface(&mesh, &graph, &grid, &options, &result);
        // Guide 6.4 (measured): the distance from the true shape, at the
        // points, the middles of the edges and the centers of the
        // triangles.
        if case["exact"].as_str() == Some("unit_sphere") {
            let out = &result.mesh;
            let off = |p: [f64; 3]| (1.0 - p.iter().map(|x| x * x).sum::<f64>().sqrt()).abs();
            let mut worst = out.points.iter().map(|&p| off(p)).fold(0.0, f64::max);
            for t in 0..out.triangles.len() {
                let c = out.corners(t);
                let at = |w: [f64; 3]| [0, 1, 2].map(|k| (0..3).map(|i| w[i] * c[i][k]).sum());
                for w in [
                    [0.5, 0.5, 0.0],
                    [0.0, 0.5, 0.5],
                    [0.5, 0.0, 0.5],
                    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
                ] {
                    worst = worst.max(off(at(w)));
                }
            }
            exact.push(format!("{name:<14} {worst:>9.2e}"));
        }
        *surface = Some(format!(
            "{name:<14} {:>7} {:>9.2} {:>9.2} {:>9.3} {:>9.3} {:>9.2e}",
            check.triangles,
            check.min_angle_deg,
            check.mean_min_angle_deg,
            check.min_size_ratio,
            check.max_size_ratio,
            check.deviation
        ));
        // R1 and R5 (required).
        if !check.required_hold() {
            failures.push(format!(
                "{name}: required properties do not hold: {check:?}"
            ));
        }
        // R3 and R4 (measured): the pass line for this shape.
        let limits = &case["limits"];
        let min_angle = limits["min_angle_deg"].as_f64().unwrap();
        let ratio = &limits["size_ratio"];
        let (low, high) = (ratio[0].as_f64().unwrap(), ratio[1].as_f64().unwrap());
        if check.min_angle_deg < min_angle {
            failures.push(format!(
                "{name}: smallest angle {:.2} is below {min_angle}",
                check.min_angle_deg
            ));
        }
        if check.min_size_ratio < low || check.max_size_ratio > high {
            failures.push(format!(
                "{name}: edge lengths {:.3} to {:.3} times the target, not within {low} to {high}",
                check.min_size_ratio, check.max_size_ratio
            ));
        }
        // P3 (required), P4 and P8 (measured) of the structured grids.
        if let Some(limits) = case.get("quad_limits") {
            match &check.quads {
                Some(q) => {
                    quads.push(format!(
                        "{name:<14} {:>7} {:>9.4} {:>9.4} {:>9.4} {:>9.2} {:>9.2} {:>9.2}",
                        q.quads,
                        q.min_scaled_jacobian,
                        q.min_condition,
                        q.min_angle_quality,
                        q.max_angle_deg,
                        q.max_warp_deg,
                        q.max_edge_ratio
                    ));
                    let jacobian = limits["min_scaled_jacobian"].as_f64().unwrap();
                    if q.min_scaled_jacobian < jacobian {
                        failures.push(format!(
                            "{name}: smallest scaled Jacobian {:.4} is below {jacobian}",
                            q.min_scaled_jacobian
                        ));
                    }
                    let warp = limits["max_warp_deg"].as_f64().unwrap();
                    if q.max_warp_deg > warp {
                        failures.push(format!(
                            "{name}: largest warp {:.2} degrees is above {warp}",
                            q.max_warp_deg
                        ));
                    }
                    if q.regular_points != 1.0 {
                        failures.push(format!(
                            "{name}: a point inside a structured grid has {} to {} quadrilaterals",
                            q.min_degree, q.max_degree
                        ));
                    }
                }
                None => failures.push(format!("{name}: no quadrilaterals were made")),
            }
        }
        // L5 and L6 (measured) of the layers (layers 5.2).
        if let Some(limits) = case.get("layer_limits") {
            match &check.layers {
                Some(l) => {
                    let least = l.sides.iter().map(|side| side.least).min().unwrap_or(0);
                    let fewer: usize = l.sides.iter().map(|side| side.fewer.len()).sum();
                    layers.push(format!(
                        "{name:<14} {:>7} {:>7} {:>7} {:>7} {:>9.4} {:>9.3} {:>9.3} {:>9.2}",
                        l.quads,
                        l.triangles,
                        least,
                        fewer,
                        l.min_scaled_jacobian,
                        l.min_height_ratio,
                        l.max_height_ratio,
                        l.min_triangle_angle_deg
                    ));
                    let jacobian = limits["min_scaled_jacobian"].as_f64().unwrap();
                    if l.min_scaled_jacobian < jacobian {
                        failures.push(format!(
                            "{name}: smallest scaled Jacobian of the layers {:.4} is below {jacobian}",
                            l.min_scaled_jacobian
                        ));
                    }
                    let most = limits["max_fewer"].as_u64().unwrap() as usize;
                    if fewer > most {
                        failures.push(format!(
                            "{name}: {fewer} growth curves have fewer layers, more than {most}"
                        ));
                    }
                }
                None => failures.push(format!("{name}: no layers were made")),
            }
        }
        // P8 and P11 (measured) of the quad-dominant patches
        // (quad-surface-meshing 7.8).
        if let Some(limits) = case.get("dominant_limits") {
            match check
                .quads
                .as_ref()
                .and_then(|q| q.dominant.as_ref().map(|d| (q, d)))
            {
                Some((q, d)) => {
                    dominant.push(format!(
                        "{name:<14} {:>7} {:>7} {:>9.3} {:>9.4} {:>9.4} {:>9.4} {:>9.2} {:>9.3}",
                        d.quads,
                        d.triangles,
                        d.quad_share,
                        q.min_angle_quality,
                        q.mean_angle_quality,
                        q.min_condition,
                        d.min_triangle_angle_deg,
                        q.regular_points
                    ));
                    let share = limits["min_quad_share"].as_f64().unwrap();
                    if d.quad_share < share {
                        failures.push(format!(
                            "{name}: quadrilaterals are {:.3} of the faces, below {share}",
                            d.quad_share
                        ));
                    }
                    let eta = limits["min_angle_quality"].as_f64().unwrap();
                    if q.min_angle_quality < eta {
                        failures.push(format!(
                            "{name}: smallest angle quality {:.4} is below {eta}",
                            q.min_angle_quality
                        ));
                    }
                    let condition = limits["min_condition"].as_f64().unwrap();
                    if q.min_condition < condition {
                        failures.push(format!(
                            "{name}: smallest q_C {:.4} is below {condition}",
                            q.min_condition
                        ));
                    }
                    // A patch with an odd number of edges on its border
                    // keeps a triangle (quad-surface-meshing 1.4, 7.1).
                    if let Some(least) = limits["min_triangles"].as_u64()
                        && (d.triangles as u64) < least
                    {
                        failures.push(format!(
                            "{name}: {} triangles are left, fewer than {least}",
                            d.triangles
                        ));
                    }
                }
                None => failures.push(format!("{name}: no quad-dominant patch was made")),
            }
        }
        // The volume mesh inside the surface mesh, for closed shapes
        // (volume meshing 5.2).
        let volume_limits = &case["volume"];
        if !volume_limits.is_null() {
            let volume_options = VolumeOptions::default();
            // Layers of the volume mesh on patches (layers 7.1): on all of
            // them, or on those listed.
            let mut patch_layers = vec![None; graph.patches.len()];
            if let Some(layers) = case.get("volume_layers") {
                let setting = LayerSetting {
                    first_height: layers["first_height"].as_f64().unwrap(),
                    growth: layers["growth"].as_f64().unwrap(),
                    layers: layers["layers"].as_u64().unwrap() as u32,
                };
                match layers["patches"].as_array() {
                    Some(list) => {
                        for patch in list {
                            patch_layers[patch.as_u64().unwrap() as usize] = Some(setting);
                        }
                    }
                    None => patch_layers.fill(Some(setting)),
                }
            }
            // Fans along ridges (layers 8.5): the ridges by their place,
            // and the parts of their fans.
            let mut fans: Vec<Option<u32>> = vec![None; result.ridge_points.len()];
            if let Some(set) = case.get("volume_layers").and_then(|l| l.get("fans")) {
                let parts = set["parts"].as_u64().unwrap() as u32;
                for ridge in set["ridges"].as_array().unwrap() {
                    fans[ridge.as_u64().unwrap() as usize] = Some(parts);
                }
            }
            match fill_with_layers(&result, &patch_layers, &fans, &volume_options) {
                Ok(volume) => {
                    let check = check_volume_with_layers(&result, &volume, &volume_options);
                    // The cells of the layers (layers 7.2): V5 for them,
                    // measured against the pass line.
                    match (&check.layers, case.get("volume_layers")) {
                        (Some(l), Some(limits)) => {
                            volume_layers.push(format!(
                                "{name:<14} {:>7} {:>9} {:>9.4}",
                                l.prisms, l.hexahedra, l.min_scaled_jacobian
                            ));
                            let least = limits["min_scaled_jacobian"].as_f64().unwrap();
                            if l.min_scaled_jacobian < least {
                                failures.push(format!(
                                    "{name}: smallest scaled Jacobian of the layers {:.4} is below {least}",
                                    l.min_scaled_jacobian
                                ));
                            }
                        }
                        (None, Some(_)) => {
                            failures.push(format!("{name}: no layers in the volume mesh"))
                        }
                        _ => {}
                    }
                    // The pyramids on the quadrilaterals (volume meshing
                    // 7.2): V5 for them, measured against the pass line.
                    if let Some(p) = &check.pyramids {
                        pyramids.push(format!(
                            "{name:<14} {:>7} {:>9.2} {:>9.2}",
                            p.pyramids, p.min_angle_deg, p.max_angle_deg
                        ));
                        let angles = &volume_limits["pyramid_deg"];
                        let (low, high) =
                            (angles[0].as_f64().unwrap(), angles[1].as_f64().unwrap());
                        if p.min_angle_deg < low || p.max_angle_deg > high {
                            failures.push(format!(
                                "{name}: angles of the pyramids {:.2} to {:.2}, not within {low} to {high}",
                                p.min_angle_deg, p.max_angle_deg
                            ));
                        }
                    }
                    volumes.push(format!(
                        "{name:<14} {:>7} {:>9.2} {:>9.2} {:>9.3} {:>9.3} {:>9.3}",
                        check.tetrahedra,
                        check.min_dihedral_deg,
                        check.max_dihedral_deg,
                        check.min_mean_ratio,
                        check.min_size_ratio,
                        check.max_size_ratio
                    ));
                    // V1 to V4 (required).
                    if !check.required_hold() {
                        failures.push(format!(
                            "{name}: required properties of the volume mesh do not hold: {check:?}"
                        ));
                    }
                    // V5 and V6 (measured): the pass line for this shape.
                    let angles = &volume_limits["dihedral_deg"];
                    let (low, high) = (angles[0].as_f64().unwrap(), angles[1].as_f64().unwrap());
                    if check.min_dihedral_deg < low || check.max_dihedral_deg > high {
                        failures.push(format!(
                            "{name}: dihedral angles {:.2} to {:.2}, not within {low} to {high}",
                            check.min_dihedral_deg, check.max_dihedral_deg
                        ));
                    }
                    let ratio = &volume_limits["size_ratio"];
                    let (low, high) = (ratio[0].as_f64().unwrap(), ratio[1].as_f64().unwrap());
                    if check.min_size_ratio < low || check.max_size_ratio > high {
                        failures.push(format!(
                            "{name}: edges of the volume mesh {:.3} to {:.3} times the target, not within {low} to {high}",
                            check.min_size_ratio, check.max_size_ratio
                        ));
                    }
                    // V7 (required): the same result again.
                    if fill_with_layers(&result, &patch_layers, &fans, &volume_options)
                        .ok()
                        .as_ref()
                        != Some(&volume)
                    {
                        failures.push(format!("{name}: a second run gave a different volume mesh"));
                    }
                }
                Err(error) => failures.push(format!("{name}: volume mesh: {error}")),
            }
            // The same region with cubes inside, joined either way
            // (hierarchical grid 4.2): the required properties, and the
            // same result again (G12).
            for joining in penguinmesh_core::volume::Joining::ALL {
                let with_cubes = VolumeOptions {
                    cubes: true,
                    joining,
                    ..VolumeOptions::default()
                };
                match fill_with_layers(&result, &patch_layers, &fans, &with_cubes) {
                    Ok(volume) => {
                        let check = check_volume_with_layers(&result, &volume, &with_cubes);
                        if !check.required_hold() {
                            failures.push(format!(
                                "{name}: with cubes ({joining}), required properties of the volume mesh do not hold: {check:?}"
                            ));
                        }
                        let of_layers = check.layers.as_ref().map_or(0, |l| l.hexahedra);
                        cubes.push(format!(
                            "{name:<24} {:<11} {:>9} {:>9} {:>9} {:>8.2} {:>8.2}",
                            joining.name(),
                            of_layers,
                            volume.tets.len(),
                            volume.layer_pyramids.len() + volume.pyramids.len(),
                            check.min_dihedral_deg,
                            check.max_dihedral_deg,
                        ));
                        if fill_with_layers(&result, &patch_layers, &fans, &with_cubes)
                            .ok()
                            .as_ref()
                            != Some(&volume)
                        {
                            failures.push(format!(
                                "{name}: with cubes ({joining}), a second run gave a different volume mesh"
                            ));
                        }
                    }
                    Err(error) => failures.push(format!(
                        "{name}: volume mesh with cubes ({joining}): {error}"
                    )),
                }
            }
        }
        // R6 (required): the same result again, also with one thread.
        options.threads = 1;
        if generate_surface(&mesh, &graph, &grid, &options)
            .ok()
            .as_ref()
            != Some(&result)
        {
            failures.push(format!("{name}: a second run gave a different mesh"));
        }
    }
    report
}

#[test]
fn every_test_shape_is_meshed_with_the_required_properties() {
    let text = std::fs::read_to_string(cases_dir().join("cases.json")).unwrap();
    let cases: Vec<Value> = serde_json::from_str(&text).unwrap();
    // The shapes do not depend on each other: they are meshed side by
    // side, each worker taking the next one that is left, and reported in
    // the order of the file.
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(cases.len());
    let next = AtomicUsize::new(0);
    let mut reports: Vec<(usize, Report)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        let Some(case) = cases.get(at) else {
                            break;
                        };
                        done.push((at, run_case(case)));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| match handle.join() {
                Ok(done) => done,
                // What a shape panicked with is what the test fails with.
                Err(panic) => std::panic::resume_unwind(panic),
            })
            .collect()
    });
    reports.sort_by_key(|(at, _)| *at);
    let table = |lines: fn(&Report) -> &Vec<String>| {
        for (_, report) in &reports {
            for line in lines(report) {
                println!("{line}");
            }
        }
    };
    println!(
        "{:<14} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "case", "tris", "min ang", "mean ang", "min L", "max L", "deviation"
    );
    for line in reports
        .iter()
        .filter_map(|(_, report)| report.surface.as_ref())
    {
        println!("{line}");
    }
    println!("\n{:<14} {:>9}", "true shape", "distance");
    table(|report| &report.exact);
    println!(
        "\n{:<14} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "volume", "tets", "min dih", "max dih", "ratio", "min L", "max L"
    );
    table(|report| &report.volumes);
    println!(
        "\n{:<14} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "quads", "quads", "min q_J", "min q_C", "min eta", "max ang", "max warp", "max L/l"
    );
    table(|report| &report.quads);
    println!(
        "\n{:<14} {:>7} {:>7} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9}",
        "layers", "quads", "tris", "least", "fewer", "min q_J", "min h/l", "max h/l", "tri ang"
    );
    table(|report| &report.layers);
    println!(
        "\n{:<14} {:>7} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "dominant", "quads", "tris", "share", "min eta", "mean eta", "min q_C", "tri ang", "deg 4"
    );
    table(|report| &report.dominant);
    println!(
        "\n{:<14} {:>7} {:>9} {:>9}",
        "pyramids", "number", "min ang", "max ang"
    );
    table(|report| &report.pyramids);
    println!(
        "\n{:<14} {:>7} {:>9} {:>9}",
        "vol. layers", "prisms", "hexahedra", "min q_J"
    );
    table(|report| &report.volume_layers);
    println!(
        "\n{:<24} {:<11} {:>9} {:>9} {:>9} {:>8} {:>8}",
        "with cubes", "joined by", "hexahedra", "tets", "pyramids", "min dih", "max dih"
    );
    table(|report| &report.cubes);
    let failures: Vec<&str> = reports
        .iter()
        .flat_map(|(_, report)| &report.failures)
        .map(String::as_str)
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
