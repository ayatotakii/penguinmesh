//! The shape corpus: every shape in `tests/cases/cases.json` is meshed from
//! end to end and checked against the properties the theory guide requires
//! (guide 5.2). Run with `--nocapture` to see the measured quality.

use std::path::{Path, PathBuf};

use penguinmesh_core::io::read_surface;
use penguinmesh_core::ridge::{RidgeOptions, RidgeSet};
use penguinmesh_core::spacing::distribute_points;
use penguinmesh_core::surface::{SurfaceOptions, check_surface, generate_surface};
use serde_json::Value;

fn cases_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/cases")
}

#[test]
fn every_shape_of_the_corpus_is_meshed_with_the_required_properties() {
    let text = std::fs::read_to_string(cases_dir().join("cases.json")).unwrap();
    let cases: Vec<Value> = serde_json::from_str(&text).unwrap();
    let mut failures = Vec::new();
    println!(
        "{:<14} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "case", "tris", "min ang", "mean ang", "min L", "max L", "deviation"
    );
    for case in &cases {
        let name = case["name"].as_str().unwrap();
        let size = case["size"].as_f64().unwrap();
        let mesh = read_surface(cases_dir().join(case["file"].as_str().unwrap())).unwrap();
        let ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        let grid = distribute_points(&mesh, &ridges, size).unwrap();
        let graph = ridges.graph(&mesh);
        let mut options = SurfaceOptions::new(size);
        let result = match generate_surface(&mesh, &graph, &grid, &options) {
            Ok(result) => result,
            Err(error) => {
                failures.push(format!("{name}: {error}"));
                continue;
            }
        };
        let check = check_surface(&mesh, &graph, &grid, &options, &result);
        println!(
            "{name:<14} {:>7} {:>9.2} {:>9.2} {:>9.3} {:>9.3} {:>9.2e}",
            check.triangles,
            check.min_angle_deg,
            check.mean_min_angle_deg,
            check.min_size_ratio,
            check.max_size_ratio,
            check.deviation
        );
        // R1 and R5 (required).
        if !check.required_hold() {
            failures.push(format!(
                "{name}: required properties do not hold: {check:?}"
            ));
        }
        // R3 and R4 (measured): the pass line of the corpus for this shape.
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
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
