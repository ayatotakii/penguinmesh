//! What an AI client is told of the document
//! (`docs/mcp-interface.md`, 4.1 and 4.2): its state in brief, and the
//! values of its parts, ridges, patches, layers, meshes and borders, as
//! `pmesh ... --json` prints them for the project.

use glam::DVec3;
use penguinmesh_core::ridge::PathCost;
use serde_json::{Value, json};

use crate::action::Action;
use crate::document::Document;

/// What can be asked for with `query`.
pub const KINDS: [&str; 8] = [
    "parts",
    "ridges",
    "points",
    "patches",
    "layers",
    "surface-mesh",
    "volume-mesh",
    "borders",
];

/// The most points `geometry` gives unless more are asked for: what an
/// AI client can take in as the answer of a tool.
pub const MOST_POINTS: u64 = 2000;

/// 4.9: the surface of all parts in numbers: its points, as `[index, x,
/// y, z]`, and its triangles, as `[point, point, point, part, patch]`.
/// With `box`, those inside a box; with `part`, those of a part. The
/// points are numbered as `line` and `add-ridge` take them.
pub fn geometry(document: &Document, with: &Value) -> Result<Value, String> {
    let mesh = document.mesh();
    let part_of = |t: usize| document.part_triangle(t).map(|(part, _)| part);
    let patch_of = |t: usize| document.graph.triangle_patch.get(t).copied();
    let within = match with.get("box") {
        None => None,
        Some(within) => {
            let corner = |name: &str| {
                let numbers: Option<Vec<f64>> = within
                    .get(name)
                    .and_then(Value::as_array)
                    .map(|numbers| numbers.iter().filter_map(Value::as_f64).collect());
                match numbers.as_deref() {
                    Some(&[x, y, z]) => Ok([x, y, z]),
                    _ => Err(format!("`box` takes `{name}`, three numbers")),
                }
            };
            Some((corner("min")?, corner("max")?))
        }
    };
    let part = match with.get("part") {
        None => None,
        Some(part) => Some(
            part.as_u64()
                .map(|part| part as usize)
                .filter(|&part| part < document.project().parts.len())
                .ok_or_else(|| format!("there is no part {part}"))?,
        ),
    };
    let most = match with.get("max_points") {
        None => MOST_POINTS,
        Some(most) => most.as_u64().ok_or("`max_points` is a whole number")?,
    };
    let inside = |v: u32| {
        let p = mesh.points[v as usize];
        within.is_none_or(|(low, high)| (0..3).all(|k| low[k] <= p[k] && p[k] <= high[k]))
    };
    // The points of the part alone, if one is named.
    let of_part: Option<Vec<bool>> = part.map(|part| {
        let mut of_part = vec![false; mesh.points.len()];
        for &v in document.part_points(part) {
            of_part[v as usize] = true;
        }
        of_part
    });
    let wanted = |v: u32| inside(v) && of_part.as_ref().is_none_or(|of| of[v as usize]);
    let points: Vec<u32> = (0..mesh.points.len() as u32)
        .filter(|&v| wanted(v))
        .collect();
    if points.len() as u64 > most {
        return Err(format!(
            "{} points are asked for, more than `max_points` ({most}). An answer that long \
             is for a program to read, not for you: give a `box` that holds fewer, or let a \
             program of yours call this tool with `max_points` raised (it runs `pmesh-mcp` \
             and writes one `tools/call` line to it, as a client does) and compute on what \
             it gets.",
            points.len()
        ));
    }
    let triangles: Vec<Value> = (mesh.triangles.iter().enumerate())
        .filter(|(t, corners)| {
            corners.iter().all(|&v| inside(v)) && part.is_none_or(|p| part_of(*t) == Some(p))
        })
        .map(|(t, &[a, b, c])| json!([a, b, c, part_of(t), patch_of(t)]))
        .collect();
    let points: Vec<Value> = (points.iter())
        .map(|&v| {
            let [x, y, z] = mesh.points[v as usize];
            json!([v, x, y, z])
        })
        .collect();
    Ok(json!({ "points": points, "triangles": triangles }))
}

/// The state of the meshes and of what they are made from, in brief.
pub fn state(document: &Document) -> Value {
    let project = document.project();
    let surface = match (&document.generated, document.is_generating()) {
        (_, true) => json!({ "state": "being generated" }),
        (None, false) => json!({ "state": "none" }),
        (Some(generated), false) => {
            let check = &generated.check;
            let stale = document.surface_is_stale();
            json!({
                "state": if stale { "out of date" } else { "up to date" },
                "points": check.points,
                "triangles": check.triangles,
                "quadrilaterals": check.quads.as_ref().map(|quads| quads.quads),
                "required_properties_hold": check.required_hold(),
            })
        }
    };
    let layers = match (&document.layers, &document.layers_problem) {
        _ if document.is_layering() => json!({ "state": "being made" }),
        (Some(layers), _) => json!({
            "state": if layers.defects.is_empty() { "made" } else { "cannot be made as set" },
            "prisms": layers.layers.prisms.len(),
            "hexahedra": layers.layers.hexahedra.len(),
            "min_scaled_jacobian": layers.min_scaled_jacobian,
            "defects": layers.defects,
        }),
        (None, Some(problem)) => json!({ "state": "failed", "problem": problem }),
        (None, None) => json!({ "state": "none" }),
    };
    let volume = match (&document.volume, document.is_filling()) {
        (_, true) if document.is_improving() => json!({ "state": "being improved" }),
        (_, true) => json!({ "state": "being generated" }),
        (None, false) => json!({ "state": "none" }),
        (Some(volume), false) => {
            let check = &volume.check;
            let stale = document.volume_is_stale();
            json!({
                "state": if stale { "out of date" } else { "up to date" },
                "points": check.points,
                "tetrahedra": check.tetrahedra,
                "pyramids": check.pyramids.as_ref().map(|pyramids| pyramids.pyramids),
                "required_properties_hold": check.required_hold(),
            })
        }
    };
    let (undo, redo) = document.undo_steps();
    let parts: Vec<Value> = (project.parts.iter().enumerate())
        .map(|(number, part)| {
            json!({ "number": number, "name": part.name, "visible": part.visible })
        })
        .collect();
    json!({
        "project": document.path.as_ref().map(|path| path.display().to_string()),
        "parts": parts,
        "corners": document.info.corners.len(),
        "ridges": document.info.ridges.len(),
        "patches": document.info.patches.len(),
        "segment_size": project.segment_size,
        "surface_mesh": surface,
        "layers_of_the_volume_mesh": layers,
        "volume_mesh": volume,
        "undo_steps": undo,
        "redo_steps": redo,
    })
}

/// The values of one kind of thing (4.2). `ids` leaves the others out:
/// ridges by their numbers, parts by their positions, patches by their
/// numbers.
pub fn query(document: &Document, what: &str, ids: Option<&[u64]>) -> Result<Value, String> {
    let wanted = |id: u64| ids.is_none_or(|ids| ids.contains(&id));
    let value = |value: Result<Value, serde_json::Error>| value.map_err(|e| e.to_string());
    match what {
        "parts" => {
            let Value::Array(parts) = document.project().parts_report() else {
                return Err("the parts are not a list".into());
            };
            let parts = parts.into_iter().enumerate();
            Ok(parts
                .filter(|&(number, _)| wanted(number as u64))
                .map(|(_, part)| part)
                .collect())
        }
        "ridges" => {
            let mut report = document.ridges_report();
            report.ridges.retain(|ridge| wanted(u64::from(ridge.id)));
            let (corners, ridges) = (
                value(serde_json::to_value(&report.corners))?,
                value(serde_json::to_value(&report.ridges))?,
            );
            Ok(json!({ "corners": corners, "ridges": ridges }))
        }
        "points" => {
            let mut report = document.points_report();
            report.ridges.retain(|ridge| wanted(u64::from(ridge.id)));
            value(serde_json::to_value(&report))
        }
        "patches" => {
            let mut report = document.ridges_report();
            report.patches.retain(|patch| wanted(patch.id as u64));
            Ok(json!({ "patches": value(serde_json::to_value(&report.patches))? }))
        }
        "layers" => match (&document.layers, &document.layers_problem) {
            _ if document.is_layering() => Err("the layers are being made; ask again".into()),
            (Some(made), _) => Ok(made
                .layers
                .report(&|patch| document.patch_name(patch as usize))),
            (None, Some(problem)) => Err(format!("the layers could not be made: {problem}")),
            (None, None) => Err(
                "there are no volume layers: none are set on a patch, or there is \
                 no surface mesh that is up to date to make them on"
                    .into(),
            ),
        },
        "surface-mesh" => match &document.generated {
            Some(generated) => {
                let mut check = value(serde_json::to_value(&generated.check))?;
                check["out_of_date"] = document.surface_is_stale().into();
                Ok(check)
            }
            None => Err("there is no surface mesh; `generate-surface` makes one".into()),
        },
        "volume-mesh" => match &document.volume {
            Some(volume) => {
                let mut check = value(serde_json::to_value(&volume.check))?;
                check["out_of_date"] = document.volume_is_stale().into();
                Ok(check)
            }
            None => Err("there is no volume mesh; `generate-volume` makes one".into()),
        },
        "borders" => Ok(document.borders_report()),
        other => Err(format!(
            "'{other}' cannot be asked for; one of: {}",
            KINDS.join(", ")
        )),
    }
}

/// The points a new ridge would run through (4.8), found as the Draw
/// tool (`through`) and the Extend tool (`along`) of the window find them,
/// with the line that makes them a ridge.
pub fn line(document: &mut Document, with: &Value) -> Result<Value, String> {
    let points = document.mesh().points.len() as u64;
    let point = |value: &Value| match value.as_u64() {
        Some(point) if point < points => Ok(point as u32),
        _ => Err(format!("the surface has no point {value}")),
    };
    let (through, along) = (with.get("through"), with.get("along"));
    let mut placed = Vec::new();
    let line = match (
        through.and_then(Value::as_array),
        along.and_then(Value::as_array),
    ) {
        (Some(places), None) => {
            let part = match with.get("part").and_then(Value::as_u64) {
                Some(part) if part as usize >= document.project().parts.len() => {
                    return Err(format!("there is no part {part}"));
                }
                part => part.map(|part| part as usize),
            };
            for place in places {
                let at = match place.as_array() {
                    None => point(place)?,
                    Some(position) => {
                        let position: Vec<f64> =
                            position.iter().filter_map(Value::as_f64).collect();
                        let position: [f64; 3] = (position.try_into())
                            .map_err(|_| format!("{place} is not a position [x, y, z]"))?;
                        (document.point_near(position, part))
                            .ok_or("there is no point to take the position to")?
                    }
                };
                placed.push(at);
            }
            let cost = match with.get("shortest").and_then(Value::as_bool) {
                Some(true) => PathCost::Shortest,
                _ => PathCost::Magnet,
            };
            let mut line = vec![placed[0]];
            for (k, pair) in placed.windows(2).enumerate() {
                let (piece, _) = document.path(pair[0], pair[1], cost).ok_or_else(|| {
                    format!(
                        "places {k} and {} of `through` (points {} and {}) are not connected \
                         by mesh edges",
                        k + 1,
                        pair[0],
                        pair[1]
                    )
                })?;
                line.extend_from_slice(&piece[1..]);
            }
            if line.len() < 2 {
                return Err("the places of `through` are all the same point".into());
            }
            line
        }
        (None, Some(ends)) => {
            let [a, b] = ends.as_slice() else {
                return Err("`along` takes the two points of one mesh edge".into());
            };
            let (a, b) = (point(a)?, point(b)?);
            let joined = document.path(a, b, PathCost::Shortest);
            if joined.is_none_or(|(path, _)| path.len() != 2) {
                return Err(format!(
                    "points {a} and {b} are not the ends of a mesh edge"
                ));
            }
            let magnet = with.get("straight").and_then(Value::as_bool) != Some(true);
            let line = document.line_through_edge(a, b, magnet);
            if line.len() < 2 {
                return Err(format!(
                    "the edge between points {a} and {b} is part of a ridge already"
                ));
            }
            line
        }
        _ => return Err("give either `through` or `along`".into()),
    };
    let mesh = document.mesh();
    let position = |point: u32| DVec3::from(mesh.points[point as usize]);
    let length: f64 = (line.windows(2))
        .map(|pair| position(pair[0]).distance(position(pair[1])))
        .sum();
    let mut told = json!({
        "points": line,
        "act": Action::AddRidge(line.clone()).to_string(),
        "length": length,
        "closed": line.first() == line.last(),
    });
    if through.is_some() {
        told["placed"] = (placed.iter())
            .map(|&point| json!({ "index": point, "position": mesh.points[point as usize] }))
            .collect();
    }
    Ok(told)
}

#[cfg(test)]
mod tests {
    use super::*;
    use penguinmesh_core::cap::borders;
    use penguinmesh_core::project::{Project, Source};
    use penguinmesh_core::ridge::describe_ridges;
    use penguinmesh_core::spacing::{describe_points, distribute_points_keeping};
    use penguinmesh_core::surface::{
        LayerSetting, RidgeSide, SurfaceOptions, layer_grid, structured_grid_obstacles,
    };
    use std::path::Path;

    fn sample() -> Document {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../samples/box_cylinder.stl"
        );
        let mut document = Document::open(Path::new(path)).unwrap();
        document.detect();
        document
    }

    // 5: what `query` gives is what `pmesh ... --json` prints for the
    // project as it is saved: the same values, made here the way `pmesh`
    // makes them from the file.
    #[test]
    fn what_is_asked_for_is_what_the_project_file_gives() {
        let mut document = sample();
        document.set_segment_size(0.2);
        document.end_drag();
        document.set_ridge_segments(&[0, 1], 12);
        document.end_drag();
        document.set_ridge_name(2, "inlet rim").unwrap();
        let setting = LayerSetting {
            first_height: 0.01,
            growth: 1.2,
            layers: 3,
        };
        document
            .set_layers(&[(4, RidgeSide::Left)], Some(setting))
            .unwrap();
        document
            .add_shape(Source::Box {
                min: [-3.0, -3.0, -3.0],
                max: [5.0, 5.0, 5.0],
            })
            .unwrap();

        let folder = std::env::temp_dir().join(format!("pmesh-tell-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("case.pmesh.json");
        document.save(&path).unwrap();

        // As `pmesh` opens a project.
        let project = Project::read(&path).unwrap();
        let surfaces = project.surfaces(&path).unwrap();
        let assembly = project.assemble(&surfaces);
        let graph = assembly.graph(&assembly.ridges);

        // pmesh project list --json
        assert_eq!(
            query(&document, "parts", None).unwrap(),
            project.parts_report()
        );
        let one = query(&document, "parts", Some(&[1])).unwrap();
        assert_eq!(one, json!([project.parts_report()[1]]));

        // pmesh ridges --json
        let mut report = describe_ridges(&assembly.mesh, &graph);
        report.set_layers(&assembly.ridges);
        assembly.describe_patches(&graph, &mut report);
        let size = project.segment_size.unwrap();
        let grid = distribute_points_keeping(
            &assembly.mesh,
            &assembly.ridges,
            &assembly.ridge_sizes(&assembly.ridges, size),
            &assembly.ridges_kept(&graph),
        )
        .unwrap();
        report
            .set_grid_obstacles(&structured_grid_obstacles(&assembly.mesh, &graph, &grid).unwrap());
        let printed = serde_json::to_value(&report).unwrap();
        let ridges = query(&document, "ridges", None).unwrap();
        assert_eq!(ridges["corners"], printed["corners"]);
        assert_eq!(ridges["ridges"], printed["ridges"]);
        assert!(ridges["ridges"].as_array().unwrap().len() > 14);
        let patches = query(&document, "patches", None).unwrap();
        assert_eq!(patches["patches"], printed["patches"]);
        // pmesh points --json
        let lines = assembly.ridges.lines();
        let options = SurfaceOptions {
            max_size: size,
            patch_max_size: assembly.patch_max_sizes(&graph, size),
            patch_method: assembly.patch_methods(&graph),
            patch_curved: assembly.patch_curved(&graph),
            quad_smoothing: 0,
            quad_threshold: SurfaceOptions::DEFAULT_QUAD_THRESHOLD,
            dominant_smoothing: SurfaceOptions::DEFAULT_DOMINANT_SMOOTHING,
            quads: assembly.quads.clone(),
            layers: lines.iter().map(|line| line.layers).collect(),
            ridge_curved: lines.iter().map(|line| line.curved).collect(),
            layer_end_angle_deg: SurfaceOptions::DEFAULT_LAYER_END_ANGLE,
            corner_ends: Default::default(),
            gradation: SurfaceOptions::DEFAULT_GRADATION,
            iterations: SurfaceOptions::DEFAULT_ITERATIONS,
            threads: 0,
        };
        let layered = layer_grid(&assembly.mesh, &graph, &grid, &options).unwrap();
        let printed_points = describe_points(&assembly.mesh, &assembly.ridges, size, &layered);
        let printed_points = serde_json::to_value(&printed_points).unwrap();
        let points = query(&document, "points", None).unwrap();
        assert_eq!(points, printed_points);
        assert_eq!(points["ridges"][0]["segments"], 12);
        assert_eq!(points["ridges"][0]["own_rule"], true);
        let one = query(&document, "points", Some(&[1])).unwrap();
        assert_eq!(one["ridges"], json!([printed_points["ridges"][1]]));
        // Some of them only, by their numbers.
        let id = report.ridges[4].id;
        let some = query(&document, "ridges", Some(&[u64::from(id)])).unwrap();
        assert_eq!(some["ridges"], json!([printed["ridges"][4]]));
        assert_eq!(some["ridges"][0]["layers"]["left"]["layers"], 3);

        // pmesh project borders --json
        let printed = assembly.borders_report(&project, &borders(&assembly.mesh));
        assert_eq!(query(&document, "borders", None).unwrap(), printed);

        // What is not there is told so.
        assert!(query(&document, "surface-mesh", None).is_err());
        assert!(query(&document, "volume-mesh", None).is_err());
        assert!(query(&document, "layers", None).is_err());
        assert!(
            query(&document, "rivers", None)
                .unwrap_err()
                .contains("one of: parts")
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn the_state_tells_of_the_meshes() {
        let mut document = sample();
        document.set_segment_size(0.2);
        document.end_drag();
        let told = state(&document);
        assert_eq!(told["ridges"], document.graph.ridges.len());
        assert_eq!(told["parts"][0]["name"], "box_cylinder");
        assert_eq!(told["surface_mesh"]["state"], "none");
        assert_eq!(told["volume_mesh"]["state"], "none");
        assert_eq!(told["undo_steps"], 2);

        document.start_surface();
        assert_eq!(state(&document)["surface_mesh"]["state"], "being generated");
        while document.poll_surface().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let told = state(&document);
        assert_eq!(told["surface_mesh"]["state"], "up to date");
        assert_eq!(told["surface_mesh"]["required_properties_hold"], true);
        let check = query(&document, "surface-mesh", None).unwrap();
        assert_eq!(check["triangles"], told["surface_mesh"]["triangles"]);
        assert_eq!(check["out_of_date"], false);
        document.set_segment_size(0.25);
        assert_eq!(state(&document)["surface_mesh"]["state"], "out of date");
    }

    // 4.9, 5: the surface is told with the numbers `line` and `add-ridge`
    // take: all of it, or what lies in a box or belongs to a part.
    #[test]
    fn the_surface_is_told_in_numbers_with_the_indices_of_its_points() {
        let mut document = sample();
        let mesh = document.mesh().clone();

        // All of it: every point at its index, every triangle with its
        // part and patch.
        let told = geometry(&document, &json!({})).unwrap();
        let points = told["points"].as_array().unwrap();
        assert_eq!(points.len(), mesh.points.len());
        for (index, point) in points.iter().enumerate() {
            let [x, y, z] = mesh.points[index];
            assert_eq!(*point, json!([index, x, y, z]));
        }
        let triangles = told["triangles"].as_array().unwrap();
        assert_eq!(triangles.len(), mesh.triangles.len());
        for (t, triangle) in triangles.iter().enumerate() {
            let [a, b, c] = mesh.triangles[t];
            assert_eq!(
                *triangle,
                json!([a, b, c, 0, document.graph.triangle_patch[t]])
            );
        }
        assert_eq!(geometry(&document, &json!({ "part": 0 })).unwrap(), told);

        // In a box: the points in it, and the triangles whose corners are
        // all in it.
        let within = json!({ "box": { "min": [-0.1, -0.1, -0.1], "max": [0.6, 5.0, 0.1] } });
        let told = geometry(&document, &within).unwrap();
        let points = told["points"].as_array().unwrap();
        let inside = |p: &[f64; 3]| p[0] <= 0.6 && p[2] <= 0.1 && p[2] >= -0.1;
        assert!(!points.is_empty() && points.len() < mesh.points.len());
        assert_eq!(
            points.len(),
            mesh.points.iter().filter(|p| inside(p)).count()
        );
        for point in points {
            let index = point[0].as_u64().unwrap() as usize;
            assert_eq!(
                json!(mesh.points[index]),
                json!([point[1], point[2], point[3]])
            );
            assert!(inside(&mesh.points[index]));
        }
        for triangle in told["triangles"].as_array().unwrap() {
            let corners = [0, 1, 2].map(|k| triangle[k].as_u64().unwrap() as u32);
            assert!(mesh.triangles.contains(&corners));
            assert!(corners.iter().all(|&v| inside(&mesh.points[v as usize])));
        }
        // What is told goes to `line` and becomes a ridge.
        document.clear_ridges();
        let (first, second) = (points[0][0].clone(), points[1][0].clone());
        let told = line(&mut document, &json!({ "through": [first, second] })).unwrap();
        assert_eq!(told["placed"][0]["index"], first);

        // No more points than are asked for at most: the answer of a
        // tool is not to be longer than its reader can take.
        let few = json!({ "max_points": mesh.points.len() - 1 });
        let error = geometry(&document, &few).unwrap_err();
        assert!(
            error.contains(&format!("{} points", mesh.points.len())),
            "{error}"
        );
        let enough = json!({ "max_points": mesh.points.len() });
        assert!(geometry(&document, &enough).is_ok());
        assert!(geometry(&document, &json!({ "part": 3 })).is_err());
        assert!(geometry(&document, &json!({ "box": { "min": [0, 0] } })).is_err());
        assert!(geometry(&document, &json!({ "max_points": "all" })).is_err());
    }

    // 4.8, 5: the points `line` gives are those the Draw and Extend tools
    // lay, and the line it gives with them makes them a ridge.
    #[test]
    fn a_line_is_found_as_the_draw_and_extend_tools_find_it() {
        let mut document = sample();
        document.clear_ridges();
        let drawn = document.path(0, 2, PathCost::Magnet).unwrap().0;
        let told = line(&mut document, &json!({ "through": [0, 2] })).unwrap();
        assert_eq!(told["points"], json!(drawn));
        assert_eq!(told["closed"], false);
        assert_eq!(told["placed"][1]["index"], 2);
        // Along the two sides of the bottom of the box, 2 and 1 long.
        assert!((told["length"].as_f64().unwrap() - 3.0).abs() < 1e-12);
        // Positions are taken to the nearest points, here of the only part.
        let by_position = json!({ "through": [[0.1, 0.0, 0.0], [1.9, 1.0, 0.1]], "part": 0 });
        let same = line(&mut document, &by_position).unwrap();
        assert_eq!(same["points"], told["points"]);
        assert_eq!(same["placed"][0]["position"], json!([0.0, 0.0, 0.0]));
        // Alt in the window: the plain shortest path.
        let short = json!({ "through": [0, 2], "shortest": true });
        let short = line(&mut document, &short).unwrap();
        assert_eq!(short["points"], json!([0, 2]));
        // More places are joined one after the other.
        let there_and_back = line(&mut document, &json!({ "through": [0, 2, 0] })).unwrap();
        assert_eq!(there_and_back["points"].as_array().unwrap().len(), 5);
        assert_eq!(there_and_back["closed"], true);

        // The Extend tool: the line through an edge, here one on a crease.
        let (a, b) = (drawn[0], drawn[1]);
        let extended = document.line_through_edge(a, b, true);
        let told = line(&mut document, &json!({ "along": [a, b] })).unwrap();
        assert_eq!(told["points"], json!(extended));
        assert!(told.get("placed").is_none());
        let straight = document.line_through_edge(a, b, false);
        let told_straight = json!({ "along": [a, b], "straight": true });
        let told_straight = line(&mut document, &told_straight).unwrap();
        assert_eq!(told_straight["points"], json!(straight));

        // The line it gives is read as the action that adds the ridge.
        let action: Action = told["act"].as_str().unwrap().parse().unwrap();
        assert_eq!(action, Action::AddRidge(extended.clone()));
        assert!(document.add_ridge(&extended));
        assert_eq!(document.graph.ridges.len(), 1);

        let wrong = [
            (json!({ "along": [a, b] }), "part of a ridge already"),
            (json!({ "along": [a, 999_999] }), "no point 999999"),
            (json!({ "along": [a, a] }), "not the ends of a mesh edge"),
            (json!({ "along": [a] }), "the two points of one mesh edge"),
            (json!({}), "either `through` or `along`"),
            (json!({ "through": [0, 2], "along": [a, b] }), "either"),
            (json!({ "through": [0, [1.0, 2.0]] }), "not a position"),
            (json!({ "through": [0, 2], "part": 7 }), "no part 7"),
            (json!({ "through": [0, 0] }), "all the same point"),
        ];
        for (with, why) in wrong {
            let error = line(&mut document, &with).unwrap_err();
            assert!(error.contains(why), "{with}: {error}");
        }
    }
}
