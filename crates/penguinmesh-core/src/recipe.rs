//! Recipe: the saved state of work on a geometry, as a text file.
//!
//! A recipe stores results, not how they were made: ridges are saved as
//! lines of mesh points, whether they came from detection or were drawn by
//! hand. The same geometry and recipe always give the same ridge graph, so
//! work saved by the GUI can be used from the command line and back.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::ridge::{Edge, RidgeGraph, RidgeSet};
use crate::words::count;
use crate::{Error, TriMesh};

/// Version of the recipe file format written by this build.
pub const RECIPE_VERSION: u32 = 2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    pub version: u32,
    /// Size of the geometry the recipe was made for. Ridges refer to
    /// points by index, so they only make sense for that geometry.
    pub geometry: GeometrySize,
    /// Target length of a grid segment on ridges without a segment count
    /// of their own, once it has been set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment_size: Option<f64>,
    /// The ridges, each as the mesh points it runs through and, if set,
    /// its name and how it is divided into grid segments.
    pub ridges: RidgeSet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometrySize {
    pub points: usize,
    pub triangles: usize,
}

/// Recipe of version 1, which stored ridges as a set of edges.
#[derive(Deserialize)]
struct RecipeV1 {
    geometry: GeometrySize,
    ridges: RidgesV1,
}

#[derive(Deserialize)]
struct RidgesV1 {
    corner_angle_deg: f64,
    edges: Vec<Edge>,
}

#[derive(Deserialize)]
struct Version {
    version: u32,
}

impl Recipe {
    pub fn new(mesh: &TriMesh, ridges: RidgeSet) -> Self {
        Recipe {
            version: RECIPE_VERSION,
            geometry: GeometrySize::of(mesh),
            segment_size: None,
            ridges,
        }
    }

    /// Fail unless the recipe was made for a geometry of the size of `mesh`.
    pub fn check_geometry(&self, mesh: &TriMesh) -> Result<(), Error> {
        check_size(self.geometry, mesh)
    }

    /// Fail unless the recipe can be used with `mesh`.
    pub fn check(&self, mesh: &TriMesh) -> Result<(), Error> {
        self.check_geometry(mesh)?;
        self.ridges.check(mesh)
    }

    /// The ridge graph this recipe describes for `mesh`.
    pub fn ridge_graph(&self, mesh: &TriMesh) -> Result<RidgeGraph, Error> {
        self.check(mesh)?;
        Ok(self.ridges.graph(mesh))
    }

    pub fn to_json(&self) -> String {
        let text = serde_json::to_string_pretty(self).expect("a recipe is always valid JSON");
        lists_on_one_line(&text)
    }

    /// Read a recipe. Version 1 stored ridge edges, which only become
    /// ridges together with the geometry, so `mesh` is needed.
    pub fn from_json(text: &str, mesh: &TriMesh) -> Result<Self, Error> {
        let invalid = |e: serde_json::Error| Error::Format(format!("invalid recipe: {e}"));
        let Version { version } = serde_json::from_str(text).map_err(invalid)?;
        match version {
            RECIPE_VERSION => {
                let mut recipe: Recipe = serde_json::from_str(text).map_err(invalid)?;
                recipe.ridges.number_if_unnumbered();
                Ok(recipe)
            }
            1 => {
                let old: RecipeV1 = serde_json::from_str(text).map_err(invalid)?;
                check_size(old.geometry, mesh)?;
                let ridges =
                    RidgeSet::from_edges(mesh, &old.ridges.edges, old.ridges.corner_angle_deg);
                Ok(Recipe::new(mesh, ridges))
            }
            other => Err(Error::Format(format!(
                "recipe version {other} is not supported \
                 (this build reads versions 1 and {RECIPE_VERSION})"
            ))),
        }
    }

    pub fn read(path: impl AsRef<Path>, mesh: &TriMesh) -> Result<Self, Error> {
        Self::from_json(&crate::files::read_to_string(path)?, mesh)
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        Ok(crate::files::write(path, self.to_json())?)
    }
}

/// Put every list of numbers on one line: a ridge of a thousand points
/// should not be a thousand lines.
pub(crate) fn lists_on_one_line(pretty: &str) -> String {
    let is_number = |line: &str| {
        let item = line.trim().trim_end_matches(',');
        !item.is_empty() && item.parse::<f64>().is_ok()
    };
    let mut text = String::with_capacity(pretty.len());
    let mut in_list = false;
    let mut lines = pretty.lines().peekable();
    while let Some(line) = lines.next() {
        let next_is_number = lines.peek().is_some_and(|next| is_number(next));
        if in_list {
            text.push_str(line.trim());
            if is_number(line) && next_is_number {
                text.push(' ');
            } else if !is_number(line) {
                in_list = false; // the closing bracket
                text.push('\n');
            }
        } else {
            text.push_str(line);
            if line.ends_with('[') && next_is_number {
                in_list = true;
            } else {
                text.push('\n');
            }
        }
    }
    text
}

fn check_size(expected: GeometrySize, mesh: &TriMesh) -> Result<(), Error> {
    let actual = GeometrySize::of(mesh);
    if actual != expected {
        return Err(Error::InvalidInput(format!(
            "the recipe was made for a geometry with {} and {}, but this one has {} and {}",
            count(expected.points, "point"),
            count(expected.triangles, "triangle"),
            count(actual.points, "point"),
            count(actual.triangles, "triangle")
        )));
    }
    Ok(())
}

impl GeometrySize {
    pub fn of(mesh: &TriMesh) -> Self {
        GeometrySize {
            points: mesh.points.len(),
            triangles: mesh.triangles.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ridge::{RidgeOptions, bounding_edges};
    use crate::spacing::RidgeRule;
    use crate::testutil::cube;

    fn edited_cube_recipe() -> Recipe {
        let mesh = cube();
        let mut ridges = RidgeSet::detect(&mesh, &RidgeOptions::default());
        ridges.remove(&mesh, &[0], 45.0, &bounding_edges(&mesh));
        ridges.add(&mesh, &[0, 3]); // a face diagonal
        ridges.set_rule(
            1,
            RidgeRule {
                segments: Some(6),
                size: None,
                ratio: 1.5,
                locked: true,
            },
        );
        ridges.set_name(2, Some("front")).unwrap();
        let mut recipe = Recipe::new(&mesh, ridges);
        recipe.segment_size = Some(0.25);
        recipe
    }

    #[test]
    fn json_round_trip_reproduces_the_recipe() {
        let recipe = edited_cube_recipe();
        let text = recipe.to_json();
        let mesh = cube();
        assert_eq!(Recipe::from_json(&text, &mesh).unwrap(), recipe);
        recipe.check(&mesh).unwrap();
        assert!(text.contains("\"segment_size\": 0.25"));
        assert!(text.contains("\"segments\": 6"));
        assert!(text.contains("\"locked\": true"));
        assert!(text.contains("\"name\": \"front\""));
    }

    #[test]
    fn point_lists_take_one_line() {
        let mesh = cube();
        let mut ridges = RidgeSet::default();
        ridges.add(&mesh, &[0, 1, 3, 2, 0]);
        let text = Recipe::new(&mesh, ridges).to_json();
        assert!(
            text.contains("      \"points\": [0, 1, 3, 2, 0]\n"),
            "{text}"
        );
        assert!(text.ends_with("}\n"));
    }

    #[test]
    fn recipe_for_another_geometry_is_rejected() {
        let mut mesh = cube();
        mesh.triangles.pop();
        let error = edited_cube_recipe().ridge_graph(&mesh).unwrap_err();
        assert!(error.to_string().contains("12 triangles"));
    }

    #[test]
    fn bad_recipes_are_rejected() {
        let mesh = cube();
        assert!(matches!(
            Recipe::from_json("{", &mesh),
            Err(Error::Format(_))
        ));
        let future = edited_cube_recipe()
            .to_json()
            .replace("\"version\": 2", "\"version\": 99");
        let error = Recipe::from_json(&future, &mesh).unwrap_err();
        assert!(error.to_string().contains("version 99"));
        // Points 0 and 7 are opposite corners: no mesh edge joins them.
        let text = r#"{"version": 2, "geometry": {"points": 8, "triangles": 12},
            "ridges": [{"points": [0, 7]}]}"#;
        let recipe = Recipe::from_json(text, &mesh).unwrap();
        assert!(recipe.ridge_graph(&mesh).is_err());
    }

    #[test]
    fn ridges_are_stored_as_lines_of_points() {
        let text = r#"{"version": 2, "geometry": {"points": 8, "triangles": 12},
            "ridges": [{"id": 4, "points": [0, 1, 3, 2, 0], "segments": 8}]}"#;
        let recipe = Recipe::from_json(text, &cube()).unwrap();
        assert_eq!(recipe.ridges.lines()[0].rule.segments, Some(8));
        assert_eq!(recipe.ridges.lines()[0].id, 4);
        let graph = recipe.ridge_graph(&cube()).unwrap();
        assert_eq!(graph.patches.len(), 2);
        assert_eq!(graph.ridges.len(), 1);
    }

    #[test]
    fn ridges_without_numbers_are_numbered() {
        let text = r#"{"version": 2, "geometry": {"points": 8, "triangles": 12},
            "ridges": [{"points": [0, 1]}, {"points": [2, 3]}, {"points": [4, 5]}]}"#;
        let recipe = Recipe::from_json(text, &cube()).unwrap();
        let ids: Vec<u32> = recipe.ridges.lines().iter().map(|l| l.id).collect();
        assert_eq!(ids, [0, 1, 2]);
        recipe.check(&cube()).unwrap();
    }

    #[test]
    fn version_1_recipes_are_converted() {
        let text = r#"{"version": 1, "geometry": {"points": 8, "triangles": 12},
            "ridges": {"corner_angle_deg": 45.0, "edges": [[0, 1], [1, 3], [2, 3], [0, 2]]}}"#;
        let recipe = Recipe::from_json(text, &cube()).unwrap();
        assert_eq!(recipe.version, RECIPE_VERSION);
        let graph = recipe.ridge_graph(&cube()).unwrap();
        assert_eq!(graph.patches.len(), 2);
        assert_eq!(graph.ridges.len(), 4);
    }
}
