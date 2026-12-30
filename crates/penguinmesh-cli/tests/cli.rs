//! End-to-end tests of the `pmesh` binary.

use std::path::PathBuf;
use std::process::{Command, Output};

const TETRAHEDRON: &str = "solid tetra
facet normal 0 0 -1
 outer loop
  vertex 0 0 0
  vertex 0 1 0
  vertex 1 0 0
 endloop
endfacet
facet normal 0 -1 0
 outer loop
  vertex 0 0 0
  vertex 1 0 0
  vertex 0 0 1
 endloop
endfacet
facet normal -1 0 0
 outer loop
  vertex 0 0 0
  vertex 0 0 1
  vertex 0 1 0
 endloop
endfacet
facet normal 1 1 1
 outer loop
  vertex 1 0 0
  vertex 0 1 0
  vertex 0 0 1
 endloop
endfacet
endsolid tetra
";

/// A fresh directory per test, so tests can run in parallel.
fn workdir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pmesh-{}-{test}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tetra.stl"), TETRAHEDRON).unwrap();
    dir
}

fn pmesh(args: &[&str], dir: &PathBuf) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pmesh"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}

#[test]
fn info_json_reports_a_watertight_tetrahedron() {
    let dir = workdir("info-json");
    let out = pmesh(&["info", "tetra.stl", "--json"], &dir);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["points"], 4);
    assert_eq!(report["triangles"], 4);
    assert_eq!(report["topology"]["edges"], 6);
    assert_eq!(report["topology"]["watertight"], true);
    assert_eq!(report["topology"]["misoriented_edges"], 0);
    assert_eq!(report["topology"]["feature_edges"], 6);
    assert_eq!(
        report["bounding_box"]["max"],
        serde_json::json!([1.0, 1.0, 1.0])
    );
    let max_angle = report["quality"]["min_angle_deg"]["max"].as_f64().unwrap();
    assert!((max_angle - 60.0).abs() < 1e-9);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn info_text_is_readable() {
    let dir = workdir("info-text");
    let out = pmesh(&["info", "tetra.stl"], &dir);
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("triangles  4"));
    assert!(text.contains("watertight          yes"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn info_reads_a_vtk_xml_surface() {
    let dir = workdir("info-vtp");
    // The tetrahedron as VTK XML PolyData, its numbers as text.
    let vtp = r#"<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">
  <PolyData>
    <Piece NumberOfPoints="4" NumberOfVerts="0" NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="4">
      <Points>
        <DataArray type="Float32" Name="Points" NumberOfComponents="3" format="ascii">
          0 0 0 1 0 0 0 1 0 0 0 1
        </DataArray>
      </Points>
      <Polys>
        <DataArray type="Int64" Name="connectivity" format="ascii">
          0 2 1 0 1 3 0 3 2 1 2 3
        </DataArray>
        <DataArray type="Int64" Name="offsets" format="ascii">
          3 6 9 12
        </DataArray>
      </Polys>
    </Piece>
  </PolyData>
</VTKFile>
"#;
    std::fs::write(dir.join("tetra.vtp"), vtp).unwrap();
    let out = pmesh(&["info", "tetra.vtp", "--json"], &dir);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["points"], 4);
    assert_eq!(report["triangles"], 4);
    assert_eq!(report["topology"]["watertight"], true);
    assert_eq!(report["topology"]["misoriented_edges"], 0);
    // The same report as for the same surface from an .stl file.
    let stl = pmesh(&["info", "tetra.stl", "--json"], &dir);
    let from_stl: serde_json::Value = serde_json::from_slice(&stl.stdout).unwrap();
    assert_eq!(report["quality"], from_stl["quality"]);
    assert_eq!(report["bounding_box"], from_stl["bounding_box"]);

    // What is wrong with a file is told with its name.
    std::fs::write(dir.join("cut.vtp"), &vtp[..vtp.len() / 2]).unwrap();
    let cut = pmesh(&["info", "cut.vtp"], &dir);
    assert!(!cut.status.success());
    assert_eq!(
        String::from_utf8_lossy(&cut.stderr).trim(),
        "error: cut.vtp: VTP: the file ends early"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn convert_writes_vtk_and_stl_that_reads_back() {
    let dir = workdir("convert");
    assert!(
        pmesh(&["convert", "tetra.stl", "out.vtk", "--ascii"], &dir)
            .status
            .success()
    );
    let vtk = std::fs::read_to_string(dir.join("out.vtk")).unwrap();
    assert!(vtk.contains("POINTS 4 double"));
    assert!(vtk.contains("SCALARS min_angle_deg double 1"));
    assert!(vtk.contains("SCALARS shape double 1"));
    // Binary by default: the same header, smaller numbers.
    assert!(
        pmesh(&["convert", "tetra.stl", "bin.vtk"], &dir)
            .status
            .success()
    );
    let binary = std::fs::read(dir.join("bin.vtk")).unwrap();
    assert!(binary.starts_with(b"# vtk DataFile Version 3.0\nPenguinMesh surface\nBINARY\n"));

    assert!(
        pmesh(&["convert", "tetra.stl", "copy.stl"], &dir)
            .status
            .success()
    );
    let out = pmesh(&["info", "copy.stl", "--json"], &dir);
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["points"], 4);
    assert_eq!(report["topology"]["watertight"], true);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn errors_go_to_stderr_with_a_failing_exit_code() {
    let dir = workdir("errors");
    let missing = pmesh(&["info", "missing.stl"], &dir);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).starts_with("error: missing.stl:"));

    let format = pmesh(&["convert", "tetra.stl", "out.ply"], &dir);
    assert!(!format.status.success());
    assert!(String::from_utf8_lossy(&format.stderr).contains("unsupported output format"));
    assert!(!dir.join("out.ply").exists());
    std::fs::remove_dir_all(dir).unwrap();
}

fn sample() -> String {
    concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../samples/box_cylinder.stl"
    )
    .to_string()
}

#[test]
fn ridges_of_the_sample_are_box_edges_and_two_circles() {
    let dir = workdir("ridges");
    let out = pmesh(
        &["ridges", &sample(), "--json", "--vtk", "ridges.vtk"],
        &dir,
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let ridges = report["ridges"].as_array().unwrap();
    assert_eq!(report["corners"].as_array().unwrap().len(), 8);
    assert_eq!(ridges.len(), 14);
    // Box faces: bottom, four sides, top around the cylinder. Cylinder: side and cap.
    assert_eq!(report["patches"].as_array().unwrap().len(), 8);

    let closed: Vec<_> = ridges.iter().filter(|r| r["closed"] == true).collect();
    assert_eq!(closed.len(), 2);
    for circle in closed {
        assert_eq!(circle["segments"], 32);
        assert_eq!(circle["patches"].as_array().unwrap().len(), 2);
        // A 32-gon inscribed in a circle of radius 0.3.
        let expected = 64.0 * 0.3 * (std::f64::consts::PI / 32.0).sin();
        assert!((circle["length"].as_f64().unwrap() - expected).abs() < 1e-6);
    }

    let vtk = std::fs::read_to_string(dir.join("ridges.vtk")).unwrap();
    assert!(vtk.contains("DATASET POLYDATA"));
    assert!(vtk.contains("LINES 14 "));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ridges_text_lists_every_ridge_and_patch() {
    let dir = workdir("ridges-text");
    let out = pmesh(&["ridges", "tetra.stl"], &dir);
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("corners  4"));
    assert!(text.contains("ridges   6  (0 closed)"));
    assert!(text.contains("patches  4"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn points_divide_the_ridges_of_the_sample() {
    let dir = workdir("points");
    let out = pmesh(
        &[
            "points",
            &sample(),
            "--size",
            "0.2",
            "--json",
            "--vtk",
            "points.vtk",
        ],
        &dir,
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let ridges = report["ridges"].as_array().unwrap();
    assert_eq!(ridges.len(), 14);
    let segments: u64 = ridges.iter().map(|r| r["segments"].as_u64().unwrap()).sum();
    assert_eq!(report["segments"].as_u64().unwrap(), segments);
    // 8 corners, 12 open ridges, 2 closed ones.
    assert_eq!(report["points"].as_u64().unwrap(), segments - 12 + 8);
    for ridge in ridges {
        assert!(ridge["max_spacing"].as_f64().unwrap() <= 0.2 * 1.5);
    }
    let vtk = std::fs::read_to_string(dir.join("points.vtk")).unwrap();
    assert!(vtk.contains("LINES 14 "));

    let missing = pmesh(&["points", &sample()], &dir);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("--size"));
    std::fs::remove_dir_all(dir).unwrap();
}

/// Run `pmesh` in `dir` and return its output, failing the test if it fails.
fn ok(args: &[&str], dir: &PathBuf) -> String {
    let out = pmesh(args, dir);
    assert!(
        out.status.success(),
        "{:?}: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Run `pmesh` in `dir`, expecting it to fail, and return its error text.
fn fails(args: &[&str], dir: &PathBuf) -> String {
    let out = pmesh(args, dir);
    assert!(!out.status.success(), "{args:?} should fail");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn ridges_of_an_old_recipe_come_into_a_project() {
    let dir = workdir("recipe");
    // All tetrahedron edges except the one between points 0 and 1: two faces merge.
    let recipe = r#"{"version": 1, "geometry": {"points": 4, "triangles": 4},
        "ridges": {"corner_angle_deg": 45.0,
                   "edges": [[0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]}}"#;
    std::fs::write(dir.join("tetra.recipe.json"), recipe).unwrap();
    ok(
        &[
            "project",
            "import",
            "t.pmesh.json",
            "tetra.stl",
            "--recipe",
            "tetra.recipe.json",
        ],
        &dir,
    );
    let report = ok(&["ridges", "t.pmesh.json", "--json"], &dir);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["patches"].as_array().unwrap().len(), 3);

    let error = fails(
        &[
            "project",
            "import",
            "s.pmesh.json",
            &sample(),
            "--recipe",
            "tetra.recipe.json",
        ],
        &dir,
    );
    assert!(error.contains("was made for a geometry"), "{error}");
    // An old recipe is not a project.
    let error = fails(&["ridges", "tetra.recipe.json"], &dir);
    assert!(error.contains("unsupported surface format"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn points_follow_the_rules_saved_in_a_project() {
    let dir = workdir("points-recipe");
    let recipe = r#"{"version": 2, "geometry": {"points": 4, "triangles": 4},
        "segment_size": 100.0,
        "ridges": [{"points": [0, 1], "segments": 5, "ratio": 2.0},
                   {"points": [1, 2, 0]}]}"#;
    std::fs::write(dir.join("tetra.recipe.json"), recipe).unwrap();
    ok(
        &[
            "project",
            "import",
            "t.pmesh.json",
            "tetra.stl",
            "--recipe",
            "tetra.recipe.json",
        ],
        &dir,
    );
    let report = ok(&["points", "t.pmesh.json", "--json"], &dir);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    let ridges = report["ridges"].as_array().unwrap();
    assert!(ridges[0]["own_rule"].as_bool().unwrap());
    assert_eq!(ridges[0]["segments"].as_u64().unwrap(), 5);
    let ratio =
        ridges[0]["max_spacing"].as_f64().unwrap() / ridges[0]["min_spacing"].as_f64().unwrap();
    assert!((ratio - 2.0).abs() < 1e-9);
    // The other ridge is far shorter than the target size: one segment.
    assert_eq!(report["segments"].as_u64().unwrap(), 5 + 1);
    assert_eq!(report["points"].as_u64().unwrap(), 5 + 1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ridge_commands_edit_the_project_step_by_step() {
    let dir = workdir("recipe-edit");
    let run = |args: &[&str]| ok(args, &dir);
    let sample = sample();
    let text = run(&["project", "import", "r.pmesh.json", &sample]);
    run(&["project", "detect", "r.pmesh.json"]);
    assert!(
        text.contains("added 'box_cylinder' (140 triangles, 0 ridges)"),
        "{text}"
    );
    let text = run(&["project", "remove-ridge", "r.pmesh.json", "--ridge", "0,3"]);
    assert!(text.contains("12 ridges, was 14"));
    run(&[
        "project",
        "set",
        "r.pmesh.json",
        "--size",
        "0.2",
        "--ridge",
        "1",
        "--segments",
        "7",
        "--growth",
        "3",
    ]);
    let report = run(&["points", "r.pmesh.json", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["size"].as_f64().unwrap(), 0.2);
    assert_eq!(report["ridges"].as_array().unwrap().len(), 12);
    assert_eq!(report["ridges"][0]["segments"].as_u64().unwrap(), 7);

    // A line drawn on a tetrahedron that has no ridges left.
    run(&["project", "import", "t.pmesh.json", "tetra.stl"]);
    run(&["project", "detect", "t.pmesh.json"]);
    run(&[
        "project",
        "remove-ridge",
        "t.pmesh.json",
        "--ridge",
        "0,1,2,3,4,5",
    ]);
    let text = run(&[
        "project",
        "add-ridge",
        "t.pmesh.json",
        "--part",
        "tetra",
        "--through",
        "0,1,2",
    ]);
    // One ridge is named in the singular.
    assert!(text.contains("; 1 ridge, was 0"), "{text}");

    // Ridges keep their numbers: 0 and 3 are gone, 5 is still 5, and it
    // can be named and then referred to by name.
    let text = run(&[
        "project",
        "name-ridge",
        "r.pmesh.json",
        "--ridge",
        "5",
        "--name",
        "front",
    ]);
    assert!(text.contains("ridge 5 is now named 'front'"));
    run(&[
        "project",
        "set",
        "r.pmesh.json",
        "--ridge",
        "front",
        "--segments",
        "3",
    ]);
    let listed = run(&["ridges", "r.pmesh.json", "--json"]);
    let listed: serde_json::Value = serde_json::from_str(&listed).unwrap();
    let ids: Vec<u64> = listed["ridges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
    assert_eq!(listed["ridges"][3]["name"].as_str(), Some("front"));
    let report = run(&["points", "r.pmesh.json", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["ridges"][3]["segments"].as_u64().unwrap(), 3);
    // Two ridges of length 2 and 1 share a size: 7 and 3 segments.
    run(&[
        "project",
        "set",
        "r.pmesh.json",
        "--ridge",
        "1,2",
        "--ridge-size",
        "0.3",
    ]);
    let report = run(&["points", "r.pmesh.json", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["ridges"][0]["segments"].as_u64().unwrap(), 7);
    assert_eq!(report["ridges"][1]["segments"].as_u64().unwrap(), 3);

    // A new size replaces counts set by hand, except on locked ridges.
    run(&[
        "project",
        "set",
        "r.pmesh.json",
        "--ridge",
        "front",
        "--lock",
    ]);
    run(&["project", "set", "r.pmesh.json", "--size", "0.1"]);
    let report = run(&["points", "r.pmesh.json", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["ridges"][3]["segments"].as_u64().unwrap(), 3);
    assert_eq!(report["ridges"][0]["segments"].as_u64().unwrap(), 20);
    let error = fails(
        &[
            "project",
            "set",
            "r.pmesh.json",
            "--ridge",
            "front",
            "--segments",
            "5",
        ],
        &dir,
    );
    assert!(error.contains("is locked"));

    fails(
        &["project", "remove-ridge", "r.pmesh.json", "--ridge", "0"],
        &dir,
    );
    let error = fails(
        &["project", "remove-ridge", "r.pmesh.json", "--ridge", "99"],
        &dir,
    );
    assert!(error.contains("no ridge '99'"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn added_ridges_keep_to_creases_unless_the_shortest_path_is_asked_for() {
    let dir = workdir("add-ridge-cost");
    let run = |args: &[&str]| ok(args, &dir);
    run(&["project", "import", "r.pmesh.json", &sample()]);
    run(&["project", "detect", "r.pmesh.json"]);
    let listed = run(&["ridges", "r.pmesh.json", "--json"]);
    let listed: serde_json::Value = serde_json::from_str(&listed).unwrap();
    let ids: Vec<String> = listed["ridges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].to_string())
        .collect();
    run(&[
        "project",
        "remove-ridge",
        "r.pmesh.json",
        "--ridge",
        &ids.join(","),
    ]);
    // Points 0 = (0, 0, 0) and 2 = (2, 1, 0) are opposite corners of the
    // bottom of the box, joined by the diagonal of its two triangles.
    let add = |extra: &[&str]| {
        let mut args = vec![
            "project",
            "add-ridge",
            "r.pmesh.json",
            "--part",
            "box_cylinder",
            "--through",
            "0,2",
        ];
        args.extend_from_slice(extra);
        run(&args)
    };
    // By default the line goes along two edges of the box ...
    let text = add(&[]);
    assert!(text.contains("through 3 points"), "{text}");
    // ... and across the diagonal when the shortest path is asked for.
    let text = add(&["--shortest"]);
    assert!(text.contains("through 2 points"), "{text}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// The points of an .obj file.
fn obj_points(path: &PathBuf) -> Vec<[f64; 3]> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("v "))
        .map(|rest| {
            let v: Vec<f64> = rest
                .split_whitespace()
                .map(|w| w.parse().unwrap())
                .collect();
            [v[0], v[1], v[2]]
        })
        .collect()
}

#[test]
fn parts_are_transformed_and_duplicated() {
    let dir = workdir("transform");
    let run = |args: &[&str]| ok(args, &dir);
    run(&[
        "project",
        "import",
        "p.pmesh.json",
        "tetra.stl",
        "--name",
        "body",
    ]);
    run(&["project", "detect", "p.pmesh.json"]);
    fails(&["project", "transform", "p.pmesh.json", "body"], &dir);
    fails(
        &[
            "project",
            "transform",
            "p.pmesh.json",
            "body",
            "--scale",
            "1,2",
        ],
        &dir,
    );
    fails(
        &[
            "project",
            "transform",
            "p.pmesh.json",
            "body",
            "--scale",
            "0",
        ],
        &dir,
    );
    let text = run(&[
        "project",
        "transform",
        "p.pmesh.json",
        "body",
        "--scale",
        "2",
        "--rotate",
        "0,0,90",
        "--translate",
        "10,0,0",
    ]);
    assert!(text.contains("transformed 'body'"), "{text}");
    // Only what is given changes.
    run(&[
        "project",
        "transform",
        "p.pmesh.json",
        "body",
        "--translate",
        "10,0,-1",
    ]);
    run(&[
        "project",
        "export",
        "p.pmesh.json",
        "body.obj",
        "--part",
        "body",
    ]);
    let points = obj_points(&dir.join("body.obj"));
    // (1, 0, 0) is scaled to (2, 0, 0), turned to (0, 2, 0), moved.
    assert!(points.contains(&[10.0, 2.0, -1.0]), "{points:?}");
    assert!(points.contains(&[10.0, 0.0, -1.0]), "{points:?}");
    assert!(std::fs::read_to_string(dir.join("tetra.stl")).unwrap() == TETRAHEDRON);

    let text = run(&["project", "duplicate", "p.pmesh.json", "body"]);
    assert!(text.contains("'body_2', a copy of 'body'"), "{text}");
    run(&["project", "transform", "p.pmesh.json", "body_2", "--reset"]);
    let list = run(&["project", "list", "p.pmesh.json", "--json"]);
    let parts: serde_json::Value = serde_json::from_str(&list).unwrap();
    assert_eq!(
        parts[0]["transform"]["scale"],
        serde_json::json!([2.0, 2.0, 2.0])
    );
    assert_eq!(
        parts[1]["transform"]["scale"],
        serde_json::json!([1.0, 1.0, 1.0])
    );
    assert_eq!(parts[0]["ridges"], parts[1]["ridges"]);
    let saved = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert_eq!(saved.matches("\"transform\"").count(), 1, "{saved}");
    // Both parts are meshed, each where it is.
    run(&["surface", "p.pmesh.json", "--size", "0.5", "-o", "s.obj"]);
    let points = obj_points(&dir.join("s.obj"));
    assert!(points.contains(&[10.0, 2.0, -1.0]) && points.contains(&[1.0, 0.0, 0.0]));
}

#[test]
fn parts_are_added_listed_renamed_hidden_and_removed() {
    let dir = workdir("parts");
    let run = |args: &[&str]| ok(args, &dir);
    run(&["project", "new", "p.pmesh.json"]);
    let error = fails(&["project", "new", "p.pmesh.json"], &dir);
    assert!(error.contains("exists already"));
    run(&[
        "project",
        "import",
        "p.pmesh.json",
        "tetra.stl",
        "--name",
        "body",
    ]);
    run(&["project", "detect", "p.pmesh.json"]);
    let text = run(&[
        "project",
        "add-box",
        "p.pmesh.json",
        "--min",
        "-2,-2,-2",
        "--max",
        "3,3,3",
        "--name",
        "farfield",
    ]);
    assert!(text.contains("added the box 'farfield'"));
    run(&[
        "project",
        "add-sphere",
        "p.pmesh.json",
        "--center",
        "0.5,0.5,0.5",
        "--radius",
        "10",
        "--subdivisions",
        "2",
    ]);
    // 20 * 4^2 triangles.
    let listed = run(&["project", "list", "p.pmesh.json"]);
    assert!(listed.contains("split 2 times"), "{listed}");
    assert!(
        listed
            .lines()
            .any(|line| line.contains("sphere") && line.contains(" 320 ")),
        "{listed}"
    );
    run(&["project", "rename", "p.pmesh.json", "sphere", "outer"]);
    run(&["project", "hide", "p.pmesh.json", "outer"]);
    run(&[
        "project",
        "show",
        "p.pmesh.json",
        "farfield",
        "--opacity",
        "0.3",
    ]);
    fails(
        &[
            "project",
            "show",
            "p.pmesh.json",
            "farfield",
            "--opacity",
            "0",
        ],
        &dir,
    );

    let listed = run(&["project", "list", "p.pmesh.json", "--json"]);
    let listed: serde_json::Value = serde_json::from_str(&listed).unwrap();
    let names: Vec<&str> = listed
        .as_array()
        .unwrap()
        .iter()
        .map(|part| part["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["body", "farfield", "outer"]);
    let from = listed[0]["source"]["imported"]["from"].as_str().unwrap();
    assert!(from.ends_with("tetra.stl"), "{from}");
    assert_eq!(
        listed[1]["source"]["box"]["max"],
        serde_json::json!([3.0, 3.0, 3.0])
    );
    assert_eq!(listed[1]["ridges"], 12);
    assert_eq!(listed[2]["visible"], false);
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(text.contains("\"opacity\": 0.3"), "{text}");
    assert_eq!(listed[2]["ridges"], 0);
    let text = run(&["project", "list", "p.pmesh.json"]);
    assert!(text.contains("parts         3"), "{text}");

    // The parts are meshed together; ridge numbers are unique in the project.
    let ridges = run(&["ridges", "p.pmesh.json", "--json"]);
    let ridges: serde_json::Value = serde_json::from_str(&ridges).unwrap();
    let ids: Vec<u64> = ridges["ridges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, (0..18).collect::<Vec<u64>>());
    run(&["project", "remove", "p.pmesh.json", "outer"]);

    // The outer box is meshed coarser than the body.
    run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--part",
        "farfield",
        "--mesh-size",
        "1",
    ]);
    let points = run(&["points", "p.pmesh.json", "--size", "0.25", "--json"]);
    let points: serde_json::Value = serde_json::from_str(&points).unwrap();
    let segments: Vec<u64> = points["ridges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["segments"].as_u64().unwrap())
        .collect();
    // Tetrahedron edges of length 1 and 1.41, box edges of length 5.
    assert_eq!(&segments[..6], &[4, 4, 4, 6, 6, 6]);
    assert_eq!(&segments[6..], &[5; 12]);
    fails(
        &["project", "set", "p.pmesh.json", "--part", "farfield"],
        &dir,
    );
    run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--surface-max-size",
        "0.6",
        "--surface-growth",
        "0.3",
    ]);
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(text.contains("\"surface_max_size\": 0.6"), "{text}");
    // The sizes of the volume mesh are saved too, and the limit can be
    // taken away again.
    run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--volume-max-size",
        "0.8",
        "--volume-growth",
        "0.2",
    ]);
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(text.contains("\"volume_max_size\": 0.8"), "{text}");
    assert!(text.contains("\"volume_growth\": 0.2"), "{text}");
    // A patch can keep its faces as they are, and be made anew again.
    run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--patch",
        "0",
        "--patch-method",
        "keep",
    ]);
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(text.contains("\"method\": \"keep\""), "{text}");
    run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--patch",
        "0",
        "--patch-method",
        "triangles",
    ]);
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(!text.contains("keep"), "{text}");
    run(&["project", "set", "p.pmesh.json", "--no-volume-max-size"]);
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(!text.contains("volume_max_size"), "{text}");
    run(&["project", "set", "p.pmesh.json", "--size", "0.5"]);
    let report = run(&["surface", "p.pmesh.json", "--json", "-o", "mesh.obj"]);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["manifold"], true);
    assert_eq!(report["self_intersections"], 0);
    // The mesh is written where it was asked for, and nowhere else.
    assert!(
        std::fs::read_to_string(dir.join("mesh.obj"))
            .unwrap()
            .contains("\nf ")
    );
    assert!(!dir.join("p.meshes").exists());
    let text = run(&[
        "project",
        "export",
        "p.pmesh.json",
        "far.stl",
        "--part",
        "farfield",
    ]);
    assert!(text.contains("part 'farfield' (12 triangles)"), "{text}");
    let back = run(&["info", "far.stl", "--json"]);
    let back: serde_json::Value = serde_json::from_str(&back).unwrap();
    assert_eq!(back["triangles"], 12);
    let error = fails(
        &["project", "rename", "p.pmesh.json", "body", "farfield"],
        &dir,
    );
    assert!(error.contains("already named 'farfield'"), "{error}");
    let error = fails(&["project", "hide", "p.pmesh.json", "wing"], &dir);
    assert!(error.contains("no part 'wing'"), "{error}");
    let error = fails(&["project", "list", "p.json"], &dir);
    assert!(error.contains("ends with .pmesh.json"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn patches_of_a_project_can_be_structured_grids_of_quadrilaterals() {
    let dir = workdir("quads");
    let sample = sample();
    let run = |args: &[&str]| ok(args, &dir);
    run(&["project", "import", "p.pmesh.json", &sample]);
    run(&["project", "detect", "p.pmesh.json"]);
    run(&["project", "set", "p.pmesh.json", "--size", "0.1"]);
    // The bottom of the box by its number, a side by a triangle of the part.
    let text = run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--patch",
        "0,box_cylinder:4",
        "--patch-method",
        "structured-quads",
    ]);
    assert!(
        text.contains("patch 2 (box_cylinder:4) structured-quads"),
        "{text}"
    );
    let saved = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(
        saved.contains("\"method\": \"structured_quads\""),
        "{saved}"
    );
    let listed = run(&["ridges", "p.pmesh.json", "--json"]);
    let listed: serde_json::Value = serde_json::from_str(&listed).unwrap();
    let patches = listed["patches"].as_array().unwrap();
    assert_eq!(patches[0]["method"], "structured_quads");
    assert_eq!(patches[2]["part_triangle"], 4);
    assert_eq!(patches[1]["method"], "triangles");
    let report = run(&["surface", "p.pmesh.json", "--json", "-o", "mesh.vtk"]);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    // The bottom is 2 by 1 (20 by 10 cells), the side 1 by 1 (10 by 10).
    assert_eq!(report["quads"]["quads"], 300);
    assert_eq!(report["quads"]["not_convex"], 0);
    assert_eq!(report["self_intersections"], 0);
    let vtk = std::fs::read(dir.join("mesh.vtk")).unwrap();
    assert!(String::from_utf8_lossy(&vtk).contains("scaled_jacobian"));
    // The volume mesh takes the quadrilaterals as two triangles each.
    let volume = run(&["volume", "mesh.vtk", "--json"]);
    let volume: serde_json::Value = serde_json::from_str(&volume).unwrap();
    assert_eq!(volume["surface_triangles_missing"], 0);
    assert_eq!(patches[0]["can_be_grid"], true);
    assert_eq!(patches[6]["can_be_grid"], false);
    // The top of the box has a hole: it cannot be set to a grid, the
    // reason is given, and the project stays as it is (quad-surface-meshing
    // 6.1). Patch 1 could be one, but is not set either.
    let before = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    let error = fails(
        &[
            "project",
            "set",
            "p.pmesh.json",
            "--patch",
            "1,6",
            "--patch-method",
            "structured-quads",
        ],
        &dir,
    );
    // The patch is named with its part.
    assert!(
        error.contains(
            "patch 6 of part 'box_cylinder' cannot be a structured grid: its border is 2 loops \
             with 5 ridges in all"
        ),
        "{error}"
    );
    assert!(error.contains("nothing was changed"), "{error}");
    assert_eq!(
        std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap(),
        before
    );
    // The conditions can break after a patch was set: a ridge of the
    // bottom gets another number of segments. The patch stays set, the
    // change is warned of, the list of ridges says so, and generating
    // fails with the reason instead of making triangles.
    let ridge = patches[0]["ridges"][0].as_u64().unwrap().to_string();
    let text = run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--ridge",
        &ridge,
        "--segments",
        "7",
    ]);
    let reason = format!("ridge {ridge} has 7 segments and the opposite ridge");
    assert!(
        text.contains(
            "warning: patch 0 of part 'box_cylinder' is set to structured-quads and cannot be"
        ) && text.contains(&reason),
        "{text}"
    );
    let listed = run(&["ridges", "p.pmesh.json"]);
    assert!(
        listed.contains("patch 0 cannot be a structured grid: opposite ridges"),
        "{listed}"
    );
    let error = fails(&["surface", "p.pmesh.json"], &dir);
    assert!(
        error.contains("patch 0 of part 'box_cylinder' cannot be a structured grid")
            && error.contains(&reason),
        "{error}"
    );
    run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--ridge",
        &ridge,
        "--auto",
    ]);
    run(&["surface", "p.pmesh.json"]);
    // Back to triangles.
    run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--patch",
        "0,2",
        "--patch-method",
        "triangles",
    ]);
    let saved = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(!saved.contains("patch_methods"), "{saved}");
    let error = fails(
        &[
            "project",
            "set",
            "p.pmesh.json",
            "--patch",
            "0",
            "--patch-method",
            "hexagons",
        ],
        &dir,
    );
    assert!(error.contains("not a way to mesh a patch"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn patches_of_a_project_can_be_mostly_quadrilaterals() {
    let dir = workdir("dominant");
    let sample = sample();
    let run = |args: &[&str]| ok(args, &dir);
    run(&["project", "import", "p.pmesh.json", &sample]);
    run(&["project", "detect", "p.pmesh.json"]);
    run(&["project", "set", "p.pmesh.json", "--size", "0.05"]);
    // The top of the box has a hole and cannot be a grid; quad-dominant
    // has no conditions (quad-surface-meshing 7.1).
    let text = run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--patch",
        "6",
        "--patch-method",
        "quad-dominant",
    ]);
    assert!(
        text.contains("patch 6 (box_cylinder:74) quad-dominant"),
        "{text}"
    );
    let saved = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(saved.contains("\"method\": \"quad_dominant\""), "{saved}");
    let report = run(&["surface", "p.pmesh.json", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    let dominant = &report["quads"]["dominant"];
    assert_eq!(report["quads"]["not_convex"], 0);
    assert!(dominant["quad_share"].as_f64().unwrap() > 0.7, "{dominant}");
    // A higher threshold kept in the project leaves more triangles.
    run(&["project", "set", "p.pmesh.json", "--quad-threshold", "0.8"]);
    let saved = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(saved.contains("\"quad_threshold\": 0.8"), "{saved}");
    let strict = run(&["surface", "p.pmesh.json", "--json"]);
    let strict: serde_json::Value = serde_json::from_str(&strict).unwrap();
    let share = |r: &serde_json::Value| r["quads"]["dominant"]["quad_share"].as_f64().unwrap();
    assert!(share(&strict) < share(&report), "{strict}");
    assert!(strict["quads"]["min_angle_quality"].as_f64().unwrap() >= 0.8);
    // Given on the command line, it is taken over the project's.
    let given = run(&[
        "surface",
        "p.pmesh.json",
        "--json",
        "--quad-threshold",
        "0.5",
    ]);
    let given: serde_json::Value = serde_json::from_str(&given).unwrap();
    assert_eq!(share(&given), share(&report));
    let error = fails(
        &["project", "set", "p.pmesh.json", "--quad-threshold", "1.5"],
        &dir,
    );
    assert!(error.contains("from 0 to 1"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn layers_are_set_on_sides_of_ridges_and_made() {
    let dir = workdir("layers");
    let run = |args: &[&str]| ok(args, &dir);
    run(&[
        "project",
        "add-box",
        "p.pmesh.json",
        "--min",
        "0,0,0",
        "--max",
        "1,1,1",
    ]);
    run(&["project", "set", "p.pmesh.json", "--size", "0.2"]);
    // A box edge has a face on each side.
    let listing = run(&["ridges", "p.pmesh.json", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&listing).unwrap();
    let first = &report["ridges"][0];
    assert!(first["left"].is_u64() && first["right"].is_u64(), "{first}");
    let text = run(&[
        "project",
        "layers",
        "p.pmesh.json",
        "0",
        "--side",
        "left",
        "--first-height",
        "0.01",
        "--growth",
        "1.3",
        "--layers",
        "4",
    ]);
    assert!(text.contains("ridge 0 left"), "{text}");
    fails(
        &[
            "project",
            "layers",
            "p.pmesh.json",
            "0",
            "--first-height",
            "-1",
            "--layers",
            "4",
        ],
        &dir,
    );
    fails(
        &[
            "project",
            "layers",
            "p.pmesh.json",
            "0",
            "--side",
            "up",
            "--remove",
        ],
        &dir,
    );
    let listing = run(&["ridges", "p.pmesh.json"]);
    assert!(listing.contains("first height"), "{listing}");
    // The surface mesh has the layers, and says what it made.
    let report = run(&["surface", "p.pmesh.json", "--json"]);
    let check: serde_json::Value = serde_json::from_str(&report).unwrap();
    let layers = &check["layers"];
    assert_eq!(layers["not_convex"], 0, "{layers}");
    assert_eq!(layers["sides"][0]["wanted"], 4);
    assert_eq!(layers["sides"][0]["most"], 4);
    // The ridges next to it get grid points at the heights of the layers.
    let points = run(&["points", "p.pmesh.json", "--json"]);
    let points: serde_json::Value = serde_json::from_str(&points).unwrap();
    let most = points["ridges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["segments"].as_u64().unwrap())
        .max()
        .unwrap();
    assert!(most > 5, "{points}");
    // The corners where the layers end are listed, by the angle at first.
    let listing = run(&["ridges", "p.pmesh.json", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&listing).unwrap();
    let end = report["layer_ends"][0].clone();
    assert_eq!(end["angle"].as_f64().map(f64::round), Some(90.0), "{end}");
    assert_eq!(
        (&end["set"], &end["along"]),
        (&serde_json::Value::Null, &true.into())
    );
    // Set there not to end along the ridge beside, the layers go down to
    // none at that corner; auto lets the angle decide again.
    let (corner, patch) = (end["corner"].to_string(), end["patch"].to_string());
    let text = run(&[
        "project",
        "layer-end",
        "p.pmesh.json",
        &corner,
        &patch,
        "not-along",
    ]);
    assert!(text.contains("not along"), "{text}");
    let listing = run(&["ridges", "p.pmesh.json", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&listing).unwrap();
    let end = &report["layer_ends"][0];
    assert_eq!((&end["set"], &end["along"]), (&false.into(), &false.into()));
    let check: serde_json::Value =
        serde_json::from_str(&run(&["surface", "p.pmesh.json", "--json"])).unwrap();
    // One layer at the grid point next to the corner, none at the corner.
    assert_eq!(check["layers"]["sides"][0]["least"], 1, "{check}");
    run(&[
        "project",
        "layer-end",
        "p.pmesh.json",
        &corner,
        &patch,
        "auto",
    ]);
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(!text.contains("corner_ends"), "{text}");
    fails(
        &[
            "project",
            "layer-end",
            "p.pmesh.json",
            &corner,
            &patch,
            "maybe",
        ],
        &dir,
    );
    run(&["project", "layers", "p.pmesh.json", "0", "--remove"]);
    let report = run(&["surface", "p.pmesh.json", "--json"]);
    assert!(!report.contains("\"layers\""));
}

// A volume mesh comes in as a part by its surface; kept as it is, its
// quadrilateral faces stay quadrilaterals.
#[test]
fn the_surface_of_a_volume_mesh_comes_in_as_a_part() {
    let dir = workdir("volume_part");
    let mut text = String::from(
        "# vtk DataFile Version 3.0\ncube\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 8 double\n",
    );
    for p in [
        "0 0 0", "1 0 0", "1 1 0", "0 1 0", "0 0 1", "1 0 1", "1 1 1", "0 1 1",
    ] {
        text += p;
        text += "\n";
    }
    text += "CELLS 1 9\n8 0 1 2 3 4 5 6 7\nCELL_TYPES 1\n12\n";
    std::fs::write(dir.join("cube.vtk"), text).unwrap();
    let info: serde_json::Value =
        serde_json::from_str(&ok(&["info", "cube.vtk", "--json"], &dir)).unwrap();
    assert_eq!(info["triangles"], 12);
    ok(&["project", "import", "p.pmesh.json", "cube.vtk"], &dir);
    ok(&["project", "detect", "p.pmesh.json"], &dir);
    ok(&["project", "set", "p.pmesh.json", "--size", "0.5"], &dir);
    ok(
        &[
            "project",
            "set",
            "p.pmesh.json",
            "--patch",
            "0,1,2,3,4,5",
            "--patch-method",
            "keep",
        ],
        &dir,
    );
    let report: serde_json::Value =
        serde_json::from_str(&ok(&["surface", "p.pmesh.json", "--json"], &dir)).unwrap();
    assert_eq!(report["quads"]["quads"], 6, "{report}");
    assert_eq!(report["triangles"], 0, "{report}");
    std::fs::remove_dir_all(dir).unwrap();
}

// The guide of the hierarchical grid, 5.5: a ball with cubes inside, asked
// for at the command or set in the project; the report is that of the
// same mesh either way, and without them there are tetrahedra only.
#[test]
fn a_volume_mesh_can_have_cubes_inside() {
    let dir = workdir("cubes");
    ok(&["project", "new", "p.pmesh.json"], &dir);
    ok(
        &[
            "project",
            "add-sphere",
            "p.pmesh.json",
            "--center",
            "0,0,0",
            "--radius",
            "1",
        ],
        &dir,
    );
    ok(&["project", "set", "p.pmesh.json", "--size", "0.2"], &dir);
    let report =
        |args: &[&str]| -> serde_json::Value { serde_json::from_str(&ok(args, &dir)).unwrap() };
    let plain = report(&["volume", "p.pmesh.json", "--json"]);
    assert!(plain["layers"].is_null(), "{plain}");
    let asked = report(&[
        "volume",
        "p.pmesh.json",
        "--cubes",
        "--json",
        "-o",
        "cubes.vtk",
    ]);
    // The cubes are told apart from the layers, of which there are none
    // (G11), with what must hold of them (G2, G4, G9).
    let cubes = &asked["cubes"];
    assert!(cubes["cubes"].as_u64().unwrap() > 20, "{asked}");
    // The report counts every cell: without layers and cubes, the
    // tetrahedra and the pyramids; with cubes, these as well.
    let count = |v: &serde_json::Value| v.as_u64().unwrap_or(0);
    assert_eq!(
        count(&plain["cells"]),
        count(&plain["tetrahedra"]) + count(&plain["pyramids"]["pyramids"]),
        "{plain}"
    );
    assert!(
        count(&asked["cells"]) > count(&asked["tetrahedra"]) + count(&cubes["cubes"]),
        "{asked}"
    );
    // Every cell has its kind, the cubes among the hexahedra.
    for report in [&plain, &asked] {
        let kinds = &report["kinds"];
        let all: u64 = ["tetrahedra", "pyramids", "prisms", "hexahedra"]
            .iter()
            .map(|kind| count(&kinds[kind]))
            .sum();
        assert_eq!(all, count(&report["cells"]), "{report}");
    }
    assert!(count(&asked["kinds"]["hexahedra"]) >= count(&cubes["cubes"]));
    assert_eq!(asked["layers"]["hexahedra"], 0);
    assert_eq!(asked["layers"]["prisms"], 0);
    assert_eq!(asked["layers"]["faces_wrong"], 0);
    assert_eq!(cubes["inverted"], 0);
    assert_eq!(cubes["not_on_lattice"], 0);
    assert_eq!(cubes["angles_outside"], 0);
    let share = cubes["share_of_volume"].as_f64().unwrap();
    assert!(share > 0.0 && share < 1.0, "{share}");
    // The cubes are joined by transition patterns unless asked otherwise:
    // the angles of the cells that join them have the bounds of the
    // patterns.
    assert_eq!(cubes["joining"], "transition-patterns");
    assert!(cubes["min_angle_deg"].as_f64().unwrap() >= 12.6);
    assert!(cubes["max_angle_deg"].as_f64().unwrap() <= 157.8);
    assert!(plain["cubes"].is_null(), "{plain}");
    assert!(asked["tetrahedra"].as_u64().unwrap() < plain["tetrahedra"].as_u64().unwrap());
    // The file has the cubes as hexahedra.
    let info = report(&["info", "cubes.vtk", "--json"]);
    assert_eq!(info["triangles"], plain_surface_triangles(&dir), "{info}");
    ok(
        &["project", "set", "p.pmesh.json", "--volume-cubes", "true"],
        &dir,
    );
    assert_eq!(report(&["volume", "p.pmesh.json", "--json"]), asked);
    ok(
        &["project", "set", "p.pmesh.json", "--volume-cubes", "false"],
        &dir,
    );
    assert_eq!(report(&["volume", "p.pmesh.json", "--json"]), plain);
    // Joined with points on faces, asked for at the command or set in the
    // project: the cubes are the only hexahedra, and the angles of the
    // cells that join them have the bounds of that way.
    let points = report(&[
        "volume",
        "p.pmesh.json",
        "--cubes",
        "--joining",
        "face-points",
        "--json",
    ]);
    let cubes = &points["cubes"];
    assert_eq!(cubes["joining"], "face-points");
    assert!(count(&cubes["cubes"]) > 20, "{points}");
    assert_eq!(points["kinds"]["hexahedra"], cubes["cubes"]);
    for wrong in ["inverted", "not_on_lattice", "angles_outside"] {
        assert_eq!(cubes[wrong], 0, "{points}");
    }
    assert!(cubes["min_angle_deg"].as_f64().unwrap() >= 45.0 - 1e-9);
    assert!(cubes["max_angle_deg"].as_f64().unwrap() <= 120.0 + 1e-9);
    ok(
        &[
            "project",
            "set",
            "p.pmesh.json",
            "--volume-cubes",
            "true",
            "--volume-joining",
            "face-points",
        ],
        &dir,
    );
    assert_eq!(report(&["volume", "p.pmesh.json", "--json"]), points);
    // A size region: the volume mesh is finer in it, with and without
    // cubes; the surface mesh is as it was. Removed, the meshes are as
    // before.
    ok(
        &["project", "set", "p.pmesh.json", "--volume-cubes", "false"],
        &dir,
    );
    let surface = plain_surface_triangles(&dir);
    let added = ok(
        &[
            "project",
            "add-size-sphere",
            "p.pmesh.json",
            "--center",
            "0.2,0,0",
            "--radius",
            "0.3",
            "--size",
            "0.05",
        ],
        &dir,
    );
    assert!(added.contains("added size region 0, a sphere"), "{added}");
    assert!(ok(&["project", "list", "p.pmesh.json"], &dir).contains("sphere at [0.2, 0.0, 0.0]"));
    assert_eq!(plain_surface_triangles(&dir), surface);
    let finer = report(&["volume", "p.pmesh.json", "--json"]);
    assert!(
        count(&finer["cells"]) > 2 * count(&plain["cells"]),
        "{finer}"
    );
    let finer_cubes = report(&["volume", "p.pmesh.json", "--cubes", "--json"]);
    assert!(
        count(&finer_cubes["cubes"]["cubes"]) > 2 * count(&asked["cubes"]["cubes"]),
        "{finer_cubes}"
    );
    assert_eq!(finer_cubes["cubes"]["angles_outside"], 0);
    // A shape without an inside is refused.
    fails(
        &[
            "project",
            "add-size-box",
            "p.pmesh.json",
            "--min",
            "0,0,0",
            "--max",
            "1,0,1",
            "--size",
            "0.1",
        ],
        &dir,
    );
    ok(
        &[
            "project",
            "remove-size-region",
            "p.pmesh.json",
            "--region",
            "0",
        ],
        &dir,
    );
    assert_eq!(report(&["volume", "p.pmesh.json", "--json"]), plain);
    // An outer box: with cubes, the mesh fills the box outside the ball,
    // and the cubes cover all of the box (G13). Without cubes it is
    // refused. Taken away, the mesh is as before.
    let set = ok(
        &[
            "project",
            "outer-box",
            "p.pmesh.json",
            "--min",
            "-3,-3,-3",
            "--max",
            "3.1,3,3",
            "--size",
            "0.5",
        ],
        &dir,
    );
    assert!(set.contains("12 by 12 by 12 cubes of 0.5"), "{set}");
    assert!(ok(&["project", "list", "p.pmesh.json"], &dir).contains("outer box"));
    let boxed = report(&["volume", "p.pmesh.json", "--cubes", "--json"]);
    assert_eq!(boxed["cubes"]["box_uncovered"], 0.0, "{boxed}");
    assert_eq!(boxed["cubes"]["angles_outside"], 0);
    let inside = plain["volume"].as_f64().unwrap();
    let outside = boxed["volume"].as_f64().unwrap();
    assert!(
        (inside + outside - 216.0).abs() < 1e-6,
        "{inside} {outside}"
    );
    assert!(asked["cubes"]["box_uncovered"].is_null());
    let refused = fails(&["volume", "p.pmesh.json"], &dir);
    assert!(refused.contains("outer box"), "{refused}");
    // Layers of the volume mesh on the ball grow into what is filled:
    // outwards, in the box. The cells fill the same volume as without.
    ok(
        &[
            "project",
            "patch-layers",
            "p.pmesh.json",
            "sphere:0",
            "--first-height",
            "0.01",
            "--growth",
            "1.2",
            "--layers",
            "3",
        ],
        &dir,
    );
    let layered = report(&["volume", "p.pmesh.json", "--cubes", "--json"]);
    assert!(count(&layered["layers"]["prisms"]) > 0, "{layered}");
    assert_eq!(layered["layers"]["inverted"], 0);
    let with_layers = layered["volume"].as_f64().unwrap();
    assert!(
        (with_layers - outside).abs() < 1e-6,
        "{with_layers} {outside}"
    );
    assert_eq!(layered["cubes"]["box_uncovered"], 0.0, "{layered}");
    // `pmesh layers` has no `--cubes`: while the project is not set to
    // cubes, it refuses the outer box as `pmesh volume` does, and does
    // not make the layers inside the ball.
    let refused = fails(&["layers", "p.pmesh.json"], &dir);
    assert!(refused.contains("outer box"), "{refused}");
    ok(
        &["project", "set", "p.pmesh.json", "--volume-cubes", "true"],
        &dir,
    );
    let alone = report(&["layers", "p.pmesh.json", "--json"]);
    assert_eq!(alone["prisms"], layered["layers"]["prisms"], "{alone}");
    ok(
        &["project", "set", "p.pmesh.json", "--volume-cubes", "false"],
        &dir,
    );
    ok(
        &[
            "project",
            "patch-layers",
            "p.pmesh.json",
            "sphere:0",
            "--remove",
        ],
        &dir,
    );
    // A box that the ball is too close to.
    ok(
        &[
            "project",
            "outer-box",
            "p.pmesh.json",
            "--min=-1.1,-1.1,-1.1",
            "--max",
            "1.1,1.1,1.1",
            "--size",
            "0.2",
        ],
        &dir,
    );
    let refused = fails(&["volume", "p.pmesh.json", "--cubes"], &dir);
    assert!(refused.contains("do not reach the outer box"), "{refused}");
    ok(&["project", "outer-box", "p.pmesh.json", "--none"], &dir);
    assert_eq!(report(&["volume", "p.pmesh.json", "--json"]), plain);
    // Half of the ball, cut at a face of the outer box and left open
    // there: the box closes it, and what is outside the half ball is
    // filled up to the face.
    ok(
        &[
            "project",
            "cut",
            "p.pmesh.json",
            "--axis",
            "y",
            "--at",
            "0",
            "--keep",
            "above",
        ],
        &dir,
    );
    ok(
        &[
            "project",
            "outer-box",
            "p.pmesh.json",
            "--min=-3,0,-3",
            "--max",
            "3,3,3",
            "--size",
            "0.5",
        ],
        &dir,
    );
    let half = report(&["volume", "p.pmesh.json", "--cubes", "--json"]);
    let uncovered = half["cubes"]["box_uncovered"].as_f64().unwrap();
    assert!(uncovered.abs() < 1e-12, "{half}");
    assert_eq!(half["cubes"]["angles_outside"], 0);
    let volume = half["volume"].as_f64().unwrap();
    assert!((volume - outside / 2.0).abs() < 0.01, "{volume} {outside}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// The number of triangles of the surface mesh of the project `p` there.
fn plain_surface_triangles(dir: &PathBuf) -> u64 {
    let report: serde_json::Value =
        serde_json::from_str(&ok(&["surface", "p.pmesh.json", "--json"], dir)).unwrap();
    report["triangles"].as_u64().unwrap()
}

// A ridge run on from a mesh edge: across a flat grid of 3 by 3 points,
// from border to border; an edge of a ridge adds nothing.
#[test]
fn a_ridge_runs_on_from_an_edge() {
    let dir = workdir("along");
    let mut text = String::new();
    for i in 0..9 {
        text += &format!("v {} {} 0\n", i % 3, i / 3);
    }
    for i in [0, 1, 3, 4] {
        // 1-based: the triangles i, i+1, i+4 and i, i+4, i+3.
        text += &format!("f {} {} {}\n", i + 1, i + 2, i + 5);
        text += &format!("f {} {} {}\n", i + 1, i + 5, i + 4);
    }
    std::fs::write(dir.join("grid.obj"), text).unwrap();
    ok(&["project", "import", "p.pmesh.json", "grid.obj"], &dir);
    ok(&["project", "detect", "p.pmesh.json"], &dir);
    // The points are numbered as the faces first use them: the middle row
    // is 3, 2, 5.
    let done = ok(
        &[
            "project",
            "add-ridge",
            "p.pmesh.json",
            "--part",
            "grid",
            "--along",
            "3,2",
        ],
        &dir,
    );
    // The new ridge, and the two sides it ends on split in two.
    assert!(done.contains("7 ridges, was 4"), "{done}");
    let error = fails(
        &[
            "project",
            "add-ridge",
            "p.pmesh.json",
            "--part",
            "grid",
            "--along",
            "0,1",
        ],
        &dir,
    );
    assert!(error.contains("nothing to add"), "{error}");
    let error = fails(
        &[
            "project",
            "add-ridge",
            "p.pmesh.json",
            "--part",
            "grid",
            "--along",
            "0,8",
        ],
        &dir,
    );
    assert!(error.contains("not the ends of a mesh edge"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

// An imported file is read once: the project keeps its surface in its
// geometry file, and opens without the file.
#[test]
fn an_imported_surface_is_kept_by_the_project() {
    let dir = workdir("kept_surface");
    ok(&["project", "import", "p.pmesh.json", "tetra.stl"], &dir);
    ok(&["project", "detect", "p.pmesh.json"], &dir);
    assert!(dir.join("p.pmesh.geom").exists());
    std::fs::remove_file(dir.join("tetra.stl")).unwrap();
    let ridges = ok(&["ridges", "p.pmesh.json"], &dir);
    assert!(ridges.contains("ridges   6"), "{ridges}");
    // Another file imported later keeps the first surface.
    std::fs::write(dir.join("again.stl"), TETRAHEDRON).unwrap();
    ok(&["project", "import", "p.pmesh.json", "again.stl"], &dir);
    ok(&["project", "detect", "p.pmesh.json"], &dir);
    let listed = ok(&["project", "list", "p.pmesh.json"], &dir);
    assert!(listed.contains("parts         2"), "{listed}");
    ok(&["ridges", "p.pmesh.json"], &dir);
    std::fs::remove_dir_all(dir).unwrap();
}

// The connected faces that hold a triangle are removed from a part, with
// their ridges; the rest of the part is kept.
#[test]
fn connected_faces_are_removed_from_a_part() {
    let dir = workdir("remove_faces");
    // Two tetrahedra apart from each other.
    let mut obj = String::new();
    for x in [0.0, 3.0] {
        for p in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ] {
            obj += &format!("v {} {} {}\n", p[0] + x, p[1], p[2]);
        }
    }
    for first in [1, 5] {
        for [a, b, c] in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
            obj += &format!("f {} {} {}\n", first + a, first + b, first + c);
        }
    }
    std::fs::write(dir.join("two.obj"), obj).unwrap();
    ok(&["project", "import", "p.pmesh.json", "two.obj"], &dir);
    ok(&["project", "detect", "p.pmesh.json"], &dir);
    ok(
        &[
            "project",
            "add-box",
            "p.pmesh.json",
            "--min",
            "-1,-1,-1",
            "--max",
            "5,2,2",
        ],
        &dir,
    );
    let listed = ok(&["project", "list", "p.pmesh.json", "--json"], &dir);
    let listed: serde_json::Value = serde_json::from_str(&listed).unwrap();
    assert_eq!(listed[0]["ridges"], 12);

    let done = ok(
        &[
            "project",
            "remove-faces",
            "p.pmesh.json",
            "--connected",
            "two:0",
        ],
        &dir,
    );
    assert!(done.contains("removed 4 faces of 'two'"), "{done}");
    let listed = ok(&["project", "list", "p.pmesh.json", "--json"], &dir);
    let listed: serde_json::Value = serde_json::from_str(&listed).unwrap();
    assert_eq!(listed[0]["triangles"], 4);
    assert_eq!(listed[0]["ridges"], 6);
    ok(&["ridges", "p.pmesh.json"], &dir);

    // A triangle the part does not have, and a box, are refused.
    let error = fails(
        &[
            "project",
            "remove-faces",
            "p.pmesh.json",
            "--connected",
            "two:4",
        ],
        &dir,
    );
    assert!(error.contains("has no triangle 4"), "{error}");
    let error = fails(
        &[
            "project",
            "remove-faces",
            "p.pmesh.json",
            "--connected",
            "box:0",
        ],
        &dir,
    );
    assert!(error.contains("imported parts only"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

// The surface mesh of a part goes onto its curved surface unless that is
// turned off; the project file says so only when it is off.
#[test]
fn a_part_can_stay_on_its_flat_triangles() {
    let dir = workdir("flat_triangles");
    ok(&["project", "import", "p.pmesh.json", "tetra.stl"], &dir);
    ok(&["project", "detect", "p.pmesh.json"], &dir);
    // A part starts on its flat triangles; the file says so, as a file
    // that does not is of the time when parts started curved.
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(text.contains("\"curved\": false"), "{text}");
    let done = ok(
        &[
            "project",
            "set",
            "p.pmesh.json",
            "--part",
            "tetra",
            "--curved",
            "false",
        ],
        &dir,
    );
    assert!(done.contains("stays on their flat triangles"), "{done}");
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(text.contains("\"curved\": false"), "{text}");
    ok(
        &[
            "project",
            "set",
            "p.pmesh.json",
            "--part",
            "tetra",
            "--curved",
            "true",
        ],
        &dir,
    );
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(!text.contains("\"curved\""), "{text}");
    let error = fails(&["project", "set", "p.pmesh.json", "--part", "tetra"], &dir);
    assert!(error.contains("--curved"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

// Guide 6.4: a ridge becomes a curve through its points unless it is set
// to stay as it is; the grid points of a rim then lie on the polygon.
#[test]
fn a_ridge_can_stay_the_line_of_edges_it_is() {
    let dir = workdir("ridge_curved");
    let sample = sample();
    let run = |args: &[&str]| ok(args, &dir);
    run(&["project", "import", "p.pmesh.json", &sample]);
    run(&["project", "detect", "p.pmesh.json"]);
    run(&["project", "set", "p.pmesh.json", "--size", "0.1"]);
    let listed: serde_json::Value =
        serde_json::from_str(&run(&["ridges", "p.pmesh.json", "--json"])).unwrap();
    let rim = listed["ridges"]
        .as_array()
        .unwrap()
        .iter()
        .find(|ridge| ridge["closed"] == true)
        .unwrap()["id"]
        .to_string();
    // How far the points of the surface mesh at the rims are from the
    // cylinder of radius 0.3 about (1, 0.5).
    let off = |name: &str| -> f64 {
        run(&["surface", "p.pmesh.json", "--ascii", "-o", name]);
        let text = std::fs::read_to_string(dir.join(name)).unwrap();
        let mut lines = text.lines().skip_while(|line| !line.starts_with("POINTS"));
        let count: usize = lines
            .next()
            .unwrap()
            .split(' ')
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let values: Vec<f64> = lines
            .flat_map(|line| line.split_whitespace())
            .take(3 * count)
            .map(|word| word.parse().unwrap())
            .collect();
        values
            .chunks(3)
            .filter(|p| p[2] == 1.0 || p[2] == 1.7)
            .map(|p| (((p[0] - 1.0).powi(2) + (p[1] - 0.5).powi(2)).sqrt() - 0.3).abs())
            .filter(|d| *d < 0.01)
            .fold(0.0, f64::max)
    };
    let curved = off("curved.vtk");
    assert!(curved < 1e-6, "{curved}");
    let all = listed["ridges"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|ridge| ridge["closed"] == true)
        .map(|ridge| ridge["id"].to_string())
        .collect::<Vec<_>>()
        .join(",");
    run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--ridge",
        &all,
        "--ridge-curved",
        "false",
    ]);
    let text = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(text.contains("\"curved\": false"), "{text}");
    // The polygon of 32 sides is 0.3 (1 - cos(5.625 deg)) = 1.4e-3 inside.
    let straight = off("straight.vtk");
    assert!(straight > 1e-3, "{straight}");
    run(&[
        "project",
        "set",
        "p.pmesh.json",
        "--ridge",
        &rim,
        "--ridge-curved",
        "true",
    ]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn patches_of_a_project_can_have_layers_of_the_volume_mesh() {
    let dir = workdir("patch-layers");
    let run = |args: &[&str]| ok(args, &dir);
    run(&[
        "project",
        "add-box",
        "p.pmesh.json",
        "--min",
        "0,0,0",
        "--max",
        "1,1,1",
    ]);
    run(&["project", "set", "p.pmesh.json", "--size", "0.25"]);
    // The patch of the box that holds its first triangle: its bottom.
    let layers = ["--first-height", "0.02", "--growth", "1.5", "--layers", "3"];
    let text = run(&[
        &["project", "patch-layers", "p.pmesh.json", "box:0"],
        &layers[..],
    ]
    .concat());
    assert!(
        text.contains("3 layers from 0.02, growing by 1.5"),
        "{text}"
    );
    let saved = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(saved.contains("\"patch_layers\""), "{saved}");
    let listed = run(&["ridges", "p.pmesh.json", "--json"]);
    let listed: serde_json::Value = serde_json::from_str(&listed).unwrap();
    let patch = listed["patches"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["part_triangle"] == 0)
        .unwrap();
    assert_eq!(patch["layers"]["layers"], 3);
    let patch_id = patch["id"].as_u64().unwrap();
    // Without layers on the surface for their side, the rest is not
    // filled, and the patch is named with its part.
    let error = fails(&["volume", "p.pmesh.json"], &dir);
    assert!(
        error.contains(&format!("for the layers of patch {patch_id} of part 'box'"))
            && error.contains("must have layers on the surface"),
        "{error}"
    );
    // The layers alone are made all the same, and their defects told.
    let error = fails(&["layers", "p.pmesh.json", "-o", "l.vtk", "--ascii"], &dir);
    assert!(error.contains("cannot be made as they are set"), "{error}");
    let cells = std::fs::read_to_string(dir.join("l.vtk")).unwrap();
    assert!(cells.contains("CELL_TYPES"), "{cells}");
    // With them along the four ridges of the patch, on the patches across.
    for id in patch["ridges"].as_array().unwrap() {
        let ridge = &id.to_string();
        let info = listed["ridges"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == *id)
            .unwrap();
        let side = if info["left"] == patch_id {
            "right"
        } else {
            "left"
        };
        run(&[
            &[
                "project",
                "layers",
                "p.pmesh.json",
                ridge.as_str(),
                "--side",
                side,
            ],
            &layers[..],
        ]
        .concat());
    }
    let made = run(&["layers", "p.pmesh.json", "--json"]);
    let made: serde_json::Value = serde_json::from_str(&made).unwrap();
    assert!(made["prisms"].as_u64().unwrap() > 0);
    assert!(
        made["defects"]["missing_bands"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(made["defects"]["turned"], 0);
    let report = run(&["volume", "p.pmesh.json", "-o", "v.vtk", "--ascii", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["layers"]["prisms"], made["prisms"]);
    assert_eq!(report["layers"]["inverted"], 0);
    assert_eq!(report["layers"]["faces_wrong"], 0);
    // The file has the prisms as cells of their own kind.
    let written = std::fs::read_to_string(dir.join("v.vtk")).unwrap();
    assert!(written.lines().any(|line| line == "13"), "no prism cells");
    // Every cell has a scaled Jacobian. The prisms have no angles between
    // flat faces, so the file has none, and no value that is not a number.
    assert!(written.contains("SCALARS role"));
    assert!(written.contains("SCALARS scaled_jacobian"));
    assert!(!written.contains("SCALARS min_dihedral_deg"));
    assert!(!written.to_lowercase().contains("nan"));
    // Taken away again, nothing is left of them in the file.
    run(&[
        "project",
        "patch-layers",
        "p.pmesh.json",
        "box:0",
        "--remove",
    ]);
    let saved = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(!saved.contains("patch_layers"), "{saved}");
    std::fs::remove_dir_all(dir).unwrap();
}

// A fan along ridges that fold outwards between patches with layers of
// the volume mesh: set with `pmesh project fan`, made by `pmesh layers`
// and `pmesh volume`, and told where it cannot be made.
#[test]
fn ridges_of_a_project_can_have_fans() {
    let dir = workdir("fans");
    let run = |args: &[&str]| ok(args, &dir);
    // A box in a box: the region between them is filled.
    for (name, low, high) in [("outer", "0,0,0", "3,3,3"), ("inner", "1,1,1", "2,2,2")] {
        run(&[
            "project",
            "add-box",
            "p.pmesh.json",
            "--min",
            low,
            "--max",
            high,
            "--name",
            name,
        ]);
    }
    run(&["project", "set", "p.pmesh.json", "--size", "0.5"]);
    let listed = run(&["ridges", "p.pmesh.json", "--json"]);
    let listed: serde_json::Value = serde_json::from_str(&listed).unwrap();
    // The patches and the ridges of the inner box, by where they are.
    let within = |entry: &serde_json::Value| {
        let bounds = &entry["bounds"];
        (0..3).all(|k| {
            bounds["min"][k].as_f64().unwrap() >= 1.0 && bounds["max"][k].as_f64().unwrap() <= 2.0
        })
    };
    let ridges: Vec<String> = listed["ridges"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|ridge| within(ridge))
        .map(|ridge| ridge["id"].to_string())
        .collect();
    assert_eq!(ridges.len(), 12);
    let patches: Vec<String> = (0..12)
        .step_by(2)
        .map(|triangle| format!("inner:{triangle}"))
        .collect();
    run(&[
        "project",
        "patch-layers",
        "p.pmesh.json",
        &patches.join(","),
        "--first-height",
        "0.05",
        "--growth",
        "1.2",
        "--layers",
        "3",
    ]);
    let text = run(&[
        "project",
        "fan",
        "p.pmesh.json",
        &ridges.join(","),
        "--parts",
        "3",
    ]);
    assert!(text.contains("a fan of 3 parts"), "{text}");
    let saved = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(saved.contains("\"fan\": 3"), "{saved}");
    let made = run(&["layers", "p.pmesh.json", "--json"]);
    let made: serde_json::Value = serde_json::from_str(&made).unwrap();
    assert!(made["defects"]["no_fans"].as_array().unwrap().is_empty());
    assert_eq!(made["tetrahedra"], 24);
    assert_eq!(made["pyramids"], 48);
    let report = run(&["volume", "p.pmesh.json", "-o", "v.vtk", "--json"]);
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["layers"]["inverted"], 0);
    assert_eq!(report["layers"]["faces_wrong"], 0);
    // A fan along a ridge of the outer box, which has no layers, is not
    // used, and is no defect: the rest is filled all the same.
    let other = listed["ridges"]
        .as_array()
        .unwrap()
        .iter()
        .find(|ridge| !within(ridge))
        .unwrap()["id"]
        .to_string();
    run(&["project", "fan", "p.pmesh.json", &other, "--parts", "2"]);
    let made = run(&["layers", "p.pmesh.json", "--json"]);
    let made: serde_json::Value = serde_json::from_str(&made).unwrap();
    assert!(made["defects"]["no_fans"].as_array().unwrap().is_empty());
    run(&["volume", "p.pmesh.json"]);
    // Taken away again, nothing is left of the fans in the file.
    run(&[
        "project",
        "fan",
        "p.pmesh.json",
        &format!("{},{other}", ridges.join(",")),
        "--remove",
    ]);
    let saved = std::fs::read_to_string(dir.join("p.pmesh.json")).unwrap();
    assert!(!saved.contains("\"fan\""), "{saved}");
    std::fs::remove_dir_all(dir).unwrap();
}

// Parts are cut at a plane across an axis, the border the cut leaves is
// listed, and closed with a part.
// A line is scored into a face of a box: the box gets points along the
// line, which a ridge can be drawn through, and stays the shape it was.
#[test]
fn a_line_is_scored_into_a_part_for_a_ridge() {
    let dir = workdir("knife");
    let run = |args: &[&str]| ok(args, &dir);
    let json = |args: &[&str]| -> serde_json::Value { serde_json::from_str(&run(args)).unwrap() };
    let project = "p.pmesh.json";
    run(&["project", "add-box", project, "--min=0,0,0", "--max=1,1,1"]);
    let before = json(&["info", project, "--json"]);
    // Across the top face, from above: between two positions inside it.
    let knife = [
        "project",
        "knife",
        project,
        "--part",
        "0",
        "--through",
        "0.2,0.3,1",
        "--through",
        "0.9,0.6,1",
    ];
    let seen = |how: &'static str| [&knife[..], &[how]].concat();
    let text = run(&seen("--along=0,0,-1"));
    assert!(text.contains("scored a line into 'box'"), "{text}");
    let points = text.split("points ").nth(1).unwrap().trim().to_string();
    assert!(points.split(',').count() >= 3, "{text}");
    let after = json(&["info", project, "--json"]);
    assert!(after["points"].as_u64() > before["points"].as_u64());
    assert_eq!(after["bounding_box"], before["bounding_box"]);
    assert_eq!(after["watertight"], before["watertight"]);
    // The points of the line are joined by edges: a ridge goes through.
    let text = run(&[
        "project",
        "add-ridge",
        project,
        "--part",
        "0",
        "--through",
        &points,
    ]);
    assert!(text.contains("13 ridges, was 12"), "{text}");
    // The same line again changes nothing.
    let text = run(&seen("--from=0.5,0.5,9"));
    assert!(text.contains("runs along edges"), "{text}");
    // Seen from above, a line from beside the box to beside it is scored
    // across its top, from edge to edge.
    let across = [
        "project",
        "knife",
        project,
        "--part=0",
        "--through=-0.5,0.8,1",
        "--through=1.5,0.7,1",
        "--from=0.5,0.5,9",
    ];
    let text = run(&across);
    assert!(text.contains("scored a line into 'box'"), "{text}");
    let after = json(&["info", project, "--json"]);
    assert_eq!(after["bounding_box"], before["bounding_box"]);
    assert_eq!(after["watertight"], before["watertight"]);
    // Cut through, the same line goes all around the box: over the top,
    // down the sides and under it, back to where it starts.
    let text = run(&[&across[..], &["--cut-through"]].concat());
    assert!(text.contains("scored a line into 'box'"), "{text}");
    let round: Vec<&str> = (text.split("points ").nth(1).unwrap().trim())
        .split(',')
        .collect();
    assert_eq!(round.first(), round.last(), "{text}");
    let after = json(&["info", project, "--json"]);
    assert_eq!(after["bounding_box"], before["bounding_box"]);
    assert_eq!(after["watertight"], before["watertight"]);
    let text = fails(
        &[&seen("--along=0,0,-1")[..], &["--cut-through"]].concat(),
        &dir,
    );
    assert!(text.contains("--from"), "{text}");
    let beside = [
        "project",
        "knife",
        project,
        "--part=0",
        "--through=-3,0,1",
        "--through=-2,1,1",
        "--from=0.5,0.5,9",
    ];
    let text = fails(&beside, &dir);
    assert!(text.contains("does not lie over the surface"), "{text}");
    // What cannot be done is told, and nothing is changed.
    let unknown = [
        "project",
        "knife",
        project,
        "--part=0",
        "--through=0",
        "--through=999",
        "--along=0,0,-1",
    ];
    let text = fails(&unknown, &dir);
    assert!(text.contains("no point 999"), "{text}");
    assert!(fails(&knife, &dir).contains("--from"));
    assert_eq!(json(&["info", project, "--json"]), after);
    // A place close to a corner of the box: on its own a point is made
    // beside the corner; with a distance to snap within, the line starts
    // at the corner, one of the eight points of the box.
    let first = |project: &str, snap: &[&str]| -> u32 {
        run(&["project", "add-box", project, "--min=0,0,0", "--max=1,1,1"]);
        let close = [
            "project",
            "knife",
            project,
            "--part=0",
            "--through=0.00001,0.00002,1",
            "--through=0.6,0.9,1",
            "--along=0,0,-1",
        ];
        let text = run(&[&close[..], snap].concat());
        let points = text.split("points ").nth(1).unwrap().trim();
        points.split(',').next().unwrap().parse().unwrap()
    };
    assert!(first("beside.pmesh.json", &[]) >= 8);
    assert!(first("snapped.pmesh.json", &["--snap=0.001"]) < 8);
}

#[test]
fn parts_are_cut_at_a_plane_and_closed() {
    let dir = workdir("cut");
    let run = |args: &[&str]| ok(args, &dir);
    let json = |args: &[&str]| -> serde_json::Value { serde_json::from_str(&run(args)).unwrap() };
    run(&["project", "import", "p.pmesh.json", &sample()]);
    let whole = json(&["info", "p.pmesh.json", "--json"]);
    let (min, max) = (
        whole["bounding_box"]["min"][0].as_f64().unwrap(),
        whole["bounding_box"]["max"][0].as_f64().unwrap(),
    );
    let middle = (0.5 * (min + max)).to_string();
    let cut = |at: &str, keep: &str| {
        let at = format!("--at={at}");
        vec![
            "project".to_string(),
            "cut".into(),
            "p.pmesh.json".into(),
            "--axis".into(),
            "x".into(),
            at,
            "--keep".into(),
            keep.into(),
        ]
    };
    let args = |list: &[String]| -> Vec<String> { list.to_vec() };
    let beyond = args(&cut("-1000", "above"));
    let beyond: Vec<&str> = beyond.iter().map(String::as_str).collect();
    assert!(fails(&beyond, &dir).contains("nothing is cut"));
    let here = args(&cut(&middle, "above"));
    let here: Vec<&str> = here.iter().map(String::as_str).collect();
    let text = run(&here);
    assert!(text.contains("'box_cylinder'"), "{text}");
    let half = json(&["info", "p.pmesh.json", "--json"]);
    assert_eq!(
        half["bounding_box"]["min"][0].as_f64().unwrap(),
        0.5 * (min + max)
    );
    assert_eq!(half["topology"]["watertight"], false);
    let borders = json(&["project", "borders", "p.pmesh.json", "--json"]);
    let borders = borders.as_array().unwrap();
    assert!(!borders.is_empty());
    for border in borders {
        assert_eq!(border["plane"]["axis"], "x");
        assert_eq!(border["plane"]["at"].as_f64().unwrap(), 0.5 * (min + max));
        assert_eq!(border["parts"][0], "box_cylinder");
    }
    assert!(
        fails(&["project", "fill", "p.pmesh.json", "--border", "99"], &dir)
            .contains("no border 99")
    );
    let text = run(&["project", "fill", "p.pmesh.json", "--name", "symmetry"]);
    assert!(text.contains("with part 'symmetry'"), "{text}");
    let closed = json(&["info", "p.pmesh.json", "--json"]);
    assert_eq!(closed["topology"]["watertight"], true);
    assert_eq!(closed["topology"]["misoriented_edges"], 0);
    assert!(closed["joined_edges"].as_u64().unwrap() > 0);
    assert!(run(&["project", "borders", "p.pmesh.json"]).contains("borders  0"));
    assert!(
        fails(&["project", "fill", "p.pmesh.json"], &dir).contains("no border lies in a plane")
    );
    std::fs::remove_dir_all(dir).unwrap();
}

// A part that was cut is read again from the file it came from; without
// the file, that is refused, and so it is for a part made from its
// dimensions.
#[test]
fn a_part_is_read_again_from_its_file() {
    let dir = workdir("restore");
    let run = |args: &[&str]| ok(args, &dir);
    let json = |args: &[&str]| -> serde_json::Value { serde_json::from_str(&run(args)).unwrap() };
    let copy = dir.join("body.stl");
    std::fs::copy(sample(), &copy).unwrap();
    run(&["project", "import", "p.pmesh.json", "body.stl"]);
    run(&[
        "project",
        "add-box",
        "p.pmesh.json",
        "--min=-9,-9,-9",
        "--max=9,9,9",
    ]);
    let whole = json(&["info", "p.pmesh.json", "--json"]);
    let middle = 0.5
        * (whole["bounding_box"]["min"][0].as_f64().unwrap()
            + whole["bounding_box"]["max"][0].as_f64().unwrap());
    let at = format!("--at={middle}");
    let cut = [
        "project",
        "cut",
        "p.pmesh.json",
        "--axis",
        "x",
        &at,
        "--keep",
        "above",
    ];
    run(&cut);
    assert_ne!(json(&["info", "p.pmesh.json", "--json"]), whole);
    // The box, cut, is a surface that was read from no file.
    let refused = fails(&["project", "restore", "p.pmesh.json", "box"], &dir);
    assert!(refused.contains("there is no file box"), "{refused}");
    let text = run(&["project", "restore", "p.pmesh.json", "body"]);
    assert!(
        text.contains("read again from their files: 'body'"),
        "{text}"
    );
    let list = run(&["project", "list", "p.pmesh.json"]);
    assert!(list.contains("body.stl"), "{list}");
    run(&["project", "remove", "p.pmesh.json", "box"]);
    run(&[
        "project",
        "add-box",
        "p.pmesh.json",
        "--min=-9,-9,-9",
        "--max=9,9,9",
    ]);
    assert_eq!(json(&["info", "p.pmesh.json", "--json"]), whole);
    // A box as it is made has no file either.
    let refused = fails(&["project", "restore", "p.pmesh.json", "box"], &dir);
    assert!(refused.contains("made from its dimensions"), "{refused}");
    std::fs::remove_file(&copy).unwrap();
    let refused = fails(&["project", "restore", "p.pmesh.json", "body"], &dir);
    assert!(
        refused.contains("body.stl to read it from again"),
        "{refused}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

// Points that lay beside the plane of a cut by the rounding of their
// coordinates were cut apart from it, and triangles without area, or as
// good as without, were left along the border. The cut tells how near the
// nearest point beside the plane lies, refuses to leave what cannot be
// used, and moves points onto the plane within a distance that is given.
#[test]
fn points_beside_the_plane_of_a_cut_are_moved_onto_it() {
    let dir = workdir("cut-snap");
    // Two pyramids on one square, whose corners lie `off` above z = 0.
    let shape = |off: &str| {
        format!(
            "v 0 0 1\nv 1 0 {off}\nv 0 1 {off}\nv -1 0 {off}\nv 0 -1 {off}\nv 0 0 -1\n\
             f 1 2 3\nf 1 3 4\nf 1 4 5\nf 1 5 2\nf 6 3 2\nf 6 4 3\nf 6 5 4\nf 6 2 5\n"
        )
    };
    let cut = |project: &'static str, snap: &'static str| {
        let mut args = vec![
            "project", "cut", project, "--axis", "z", "--at", "0", "--keep", "above",
        ];
        if !snap.is_empty() {
            args.extend(["--snap", snap]);
        }
        args
    };
    // By less than the coordinates tell: refused, and nothing is changed.
    std::fs::write(dir.join("near.obj"), shape("3e-17")).unwrap();
    ok(&["project", "import", "near.pmesh.json", "near.obj"], &dir);
    let before = ok(&["info", "near.pmesh.json", "--json"], &dir);
    let refused = fails(&cut("near.pmesh.json", ""), &dir);
    assert!(
        refused.contains("cannot be told from points beside it")
            && refused.contains("3.000e-17")
            && refused.contains("--snap"),
        "{refused}"
    );
    assert_eq!(ok(&["info", "near.pmesh.json", "--json"], &dir), before);
    let done = ok(&cut("near.pmesh.json", "1e-12"), &dir);
    assert!(
        done.contains("(4 triangles left)")
            && done.contains("moved 4 points onto the plane, by 3.000e-17 at most")
            && done.contains("the nearest point beside the plane is 1 from it"),
        "{done}"
    );
    let closed = ok(&["project", "fill", "near.pmesh.json"], &dir);
    assert!(closed.contains("closed 1 border"), "{closed}");
    // By more: the cut is made, and tells how near the points lie.
    std::fs::write(dir.join("thin.obj"), shape("1e-9")).unwrap();
    ok(&["project", "import", "thin.pmesh.json", "thin.obj"], &dir);
    let done = ok(&cut("thin.pmesh.json", ""), &dir);
    assert!(
        done.contains("(12 triangles left)")
            && done.contains("the nearest point beside the plane is 1.000e-9 from it")
            && !done.contains("moved"),
        "{done}"
    );
    // A distance that is none.
    let refused = fails(&cut("thin.pmesh.json", "nan"), &dir);
    assert!(refused.contains("must not be negative"), "{refused}");
    std::fs::remove_dir_all(dir).unwrap();
}

// Whether the points of the surface mesh go onto the curved surface is set
// for patches, or for all patches of a part, and listed with the patches.
#[test]
fn patches_are_curved_one_by_one_or_by_part() {
    let dir = workdir("patch-curved");
    let run = |args: &[&str]| ok(args, &dir);
    let json = |args: &[&str]| -> serde_json::Value { serde_json::from_str(&run(args)).unwrap() };
    run(&["project", "import", "p.pmesh.json", &sample()]);
    run(&["project", "detect", "p.pmesh.json"]);
    let curved = |report: &serde_json::Value| -> Vec<bool> {
        let patches = report["patches"].as_array().unwrap();
        patches
            .iter()
            .map(|p| p["curved"].as_bool().unwrap())
            .collect()
    };
    let before = curved(&json(&["ridges", "p.pmesh.json", "--json"]));
    assert!(before.len() > 2 && before.iter().all(|&c| !c));
    let set = [
        "project",
        "set",
        "p.pmesh.json",
        "--patch",
        "1",
        "--curved",
        "true",
    ];
    let text = run(&set);
    assert!(text.contains("patch 1 (box_cylinder:"), "{text}");
    assert!(text.contains("curved"), "{text}");
    let after = curved(&json(&["ridges", "p.pmesh.json", "--json"]));
    assert_eq!(after.iter().filter(|&&c| c).count(), 1);
    assert!(after[1]);
    assert!(run(&["ridges", "p.pmesh.json"]).contains("curved"));
    // The part: all its patches.
    let part = [
        "project",
        "set",
        "p.pmesh.json",
        "--part",
        "0",
        "--curved",
        "true",
    ];
    run(&part);
    assert!(
        curved(&json(&["ridges", "p.pmesh.json", "--json"]))
            .iter()
            .all(|&c| c)
    );
    let alone = ["project", "set", "p.pmesh.json", "--curved", "true"];
    assert!(fails(&alone, &dir).contains("--part"));
    let nothing = ["project", "set", "p.pmesh.json", "--patch", "1"];
    assert!(fails(&nothing, &dir).contains("--patch-method or --curved"));
    std::fs::remove_dir_all(dir).unwrap();
}

// Volume meshing 6.2, "品質の改善のかけ直し": a volume mesh written by
// `pmesh volume` can be improved again; the result keeps the required
// properties, and with no rounds it is the mesh as it was. The rounds and
// the angle can be set in the project. A surface file is refused.
#[test]
fn a_volume_mesh_is_improved_again() {
    let dir = workdir("improve");
    ok(&["project", "new", "p.pmesh.json"], &dir);
    ok(
        &[
            "project",
            "add-sphere",
            "p.pmesh.json",
            "--center",
            "0,0,0",
            "--radius",
            "1",
        ],
        &dir,
    );
    ok(&["project", "set", "p.pmesh.json", "--size", "0.2"], &dir);
    ok(
        &[
            "project",
            "set",
            "p.pmesh.json",
            "--volume-improve-angle",
            "25",
            "--volume-improve-rounds",
            "0",
        ],
        &dir,
    );
    let report =
        |args: &[&str]| -> serde_json::Value { serde_json::from_str(&ok(args, &dir)).unwrap() };
    let made = report(&["volume", "p.pmesh.json", "--cubes", "--json", "-o", "a.vtk"]);
    let same = report(&[
        "improve",
        "a.vtk",
        "--project",
        "p.pmesh.json",
        "--json",
        "-o",
        "b.vtk",
    ]);
    assert_eq!(made["cells"], same["cells"], "{same}");
    assert_eq!(
        std::fs::read(dir.join("a.vtk")).unwrap(),
        std::fs::read(dir.join("b.vtk")).unwrap()
    );
    let better = report(&[
        "improve",
        "a.vtk",
        "--project",
        "p.pmesh.json",
        "--improve-rounds",
        "10",
        "--improve-angle",
        "35",
        "--json",
        "-o",
        "c.vtk",
    ]);
    let angle = |r: &serde_json::Value| r["min_dihedral_deg"].as_f64().unwrap();
    assert!(angle(&better) >= angle(&made), "{better}");
    assert_eq!(better["surface_triangles_missing"], 0);
    assert_eq!(better["inverted"], 0);
    assert!(better["cubes"]["cubes"].as_u64().unwrap() > 0);
    // A surface mesh has no roles of cells.
    ok(&["surface", "p.pmesh.json", "-o", "s.vtk"], &dir);
    let out = pmesh(&["improve", "s.vtk", "-o", "d.vtk"], &dir);
    assert!(!out.status.success());
    assert!(String::from_utf8(out.stderr).unwrap().contains("role"));
    std::fs::remove_dir_all(dir).unwrap();
}

/// A box of side 1 with thin layers along one side of one edge, which meet
/// segments of full length across the corners.
fn box_with_thin_layers(dir: &PathBuf) {
    let box_ = ["--min", "0,0,0", "--max", "1,1,1"];
    ok(
        &[&["project", "add-box", "p.pmesh.json"], &box_[..]].concat(),
        dir,
    );
    ok(&["project", "set", "p.pmesh.json", "--size", "0.2"], dir);
    let side = ["project", "layers", "p.pmesh.json", "0", "--side", "left"];
    let setting = ["--first-height", "0.0005", "--layers", "3"];
    ok(&[&side[..], &setting[..]].concat(), dir);
}

#[test]
fn triangles_that_are_almost_flat_are_warned_of() {
    let dir = workdir("flat-triangles");
    box_with_thin_layers(&dir);
    let json = ok(&["surface", "p.pmesh.json", "--json"], &dir);
    let report: serde_json::Value = serde_json::from_str(&json).unwrap();
    let flat = report["flat_triangles"].as_u64().unwrap();
    assert!(flat > 0, "{report}");
    assert!(report["min_angle_deg"].as_f64().unwrap() < 1.0);
    let places = report["places"]["flat_triangles"].as_array().unwrap();
    assert_eq!(places[0], report["places"]["min_angle"], "{report}");
    let text = ok(&["surface", "p.pmesh.json"], &dir);
    assert!(text.contains("warning: ") && text.contains("almost flat"));
    // Without the layers there is nothing to warn of.
    let remove = ["project", "layers", "p.pmesh.json", "0", "--remove"];
    ok(&remove, &dir);
    let text = ok(&["surface", "p.pmesh.json"], &dir);
    assert!(!text.contains("warning"), "{text}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// `pmesh ... | head -1`: the program reading the output ends first. The
/// work goes on to its end, without an error, and the file is written.
#[test]
fn an_output_that_nobody_reads_any_more_is_no_error() {
    let dir = workdir("closed-output");
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let out = Command::new(env!("CARGO_BIN_EXE_pmesh"))
        .args(["surface", "tetra.stl", "--size", "0.3", "-o", "out.vtk"])
        .current_dir(&dir)
        .stdout(writer)
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && error.is_empty(), "{error}");
    assert!(dir.join("out.vtk").is_file());
    std::fs::remove_dir_all(dir).unwrap();
}
