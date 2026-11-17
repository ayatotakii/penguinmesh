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
fn convert_writes_vtk_and_stl_that_reads_back() {
    let dir = workdir("convert");
    assert!(
        pmesh(&["convert", "tetra.stl", "out.vtk"], &dir)
            .status
            .success()
    );
    let vtk = std::fs::read_to_string(dir.join("out.vtk")).unwrap();
    assert!(vtk.contains("POINTS 4 double"));
    assert!(vtk.contains("SCALARS min_angle_deg double 1"));
    assert!(vtk.contains("SCALARS shape double 1"));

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

    let format = pmesh(&["convert", "tetra.stl", "out.obj"], &dir);
    assert!(!format.status.success());
    assert!(String::from_utf8_lossy(&format.stderr).contains("unsupported output format"));
    assert!(!dir.join("out.obj").exists());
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
fn ridges_follow_the_edits_of_a_recipe() {
    let dir = workdir("recipe");
    // All tetrahedron edges except the one between points 0 and 1: two faces merge.
    let recipe = r#"{"version": 1, "geometry": {"points": 4, "triangles": 4},
        "ridges": {"corner_angle_deg": 45.0,
                   "edges": [[0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]}}"#;
    std::fs::write(dir.join("tetra.recipe.json"), recipe).unwrap();
    let out = pmesh(
        &[
            "ridges",
            "tetra.stl",
            "--recipe",
            "tetra.recipe.json",
            "--json",
        ],
        &dir,
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["patches"].as_array().unwrap().len(), 3);

    let wrong = pmesh(
        &["ridges", &sample(), "--recipe", "tetra.recipe.json"],
        &dir,
    );
    assert!(!wrong.status.success());
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("was made for a geometry"));
    std::fs::remove_dir_all(dir).unwrap();
}
