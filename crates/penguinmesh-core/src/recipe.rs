//! Recipe: the saved state of work on a geometry, as a text file.
//!
//! A recipe stores results, not how they were made: ridges are saved as the
//! set of ridge edges, whether they came from detection or were drawn by
//! hand. The same geometry and recipe always give the same ridge graph, so
//! work saved by the GUI can be used from the command line and back.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::ridge::{RidgeEdges, RidgeGraph};
use crate::{Error, TriMesh};

/// Version of the recipe file format written by this build.
pub const RECIPE_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    pub version: u32,
    /// Size of the geometry the recipe was made for. Ridge edges refer to
    /// points by index, so they only make sense for that geometry.
    pub geometry: GeometrySize,
    pub ridges: RidgeRecipe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeometrySize {
    pub points: usize,
    pub triangles: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgeRecipe {
    /// A ridge is split where its direction turns by more than this angle.
    pub corner_angle_deg: f64,
    /// The ridge edges, each as a pair of point indices.
    pub edges: RidgeEdges,
}

impl Recipe {
    pub fn new(mesh: &TriMesh, corner_angle_deg: f64, edges: RidgeEdges) -> Self {
        Recipe {
            version: RECIPE_VERSION,
            geometry: GeometrySize::of(mesh),
            ridges: RidgeRecipe {
                corner_angle_deg,
                edges,
            },
        }
    }

    /// Fail unless the recipe was made for a geometry of the size of `mesh`.
    pub fn check_geometry(&self, mesh: &TriMesh) -> Result<(), Error> {
        let actual = GeometrySize::of(mesh);
        if actual != self.geometry {
            return Err(Error::InvalidInput(format!(
                "the recipe was made for a geometry with {} points and {} triangles, \
                 but this one has {} points and {} triangles",
                self.geometry.points, self.geometry.triangles, actual.points, actual.triangles
            )));
        }
        Ok(())
    }

    /// The ridge graph this recipe describes for `mesh`.
    pub fn ridge_graph(&self, mesh: &TriMesh) -> Result<RidgeGraph, Error> {
        self.check_geometry(mesh)?;
        Ok(self.ridges.edges.graph(mesh, self.ridges.corner_angle_deg))
    }

    pub fn to_json(&self) -> String {
        let mut text = serde_json::to_string_pretty(self).expect("a recipe is always valid JSON");
        text.push('\n');
        text
    }

    pub fn from_json(text: &str) -> Result<Self, Error> {
        let recipe: Recipe = serde_json::from_str(text)
            .map_err(|e| Error::Format(format!("invalid recipe: {e}")))?;
        if recipe.version != RECIPE_VERSION {
            return Err(Error::Format(format!(
                "recipe version {} is not supported (this build reads version {RECIPE_VERSION})",
                recipe.version
            )));
        }
        Ok(recipe)
    }

    pub fn read(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        Ok(std::fs::write(path, self.to_json())?)
    }
}

impl GeometrySize {
    fn of(mesh: &TriMesh) -> Self {
        GeometrySize {
            points: mesh.points.len(),
            triangles: mesh.triangles.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::cube;

    fn edited_cube_recipe() -> Recipe {
        let mesh = cube();
        let mut edges = RidgeEdges::detect(&mesh, 30.0);
        edges.remove_path(&[0, 1]);
        edges.add_path(&[0, 3]); // a face diagonal
        Recipe::new(&mesh, 45.0, edges)
    }

    #[test]
    fn json_round_trip_reproduces_the_ridges() {
        let recipe = edited_cube_recipe();
        let text = recipe.to_json();
        let read = Recipe::from_json(&text).unwrap();
        assert_eq!(read, recipe);
        let mesh = cube();
        assert_eq!(
            read.ridge_graph(&mesh).unwrap(),
            recipe.ridge_graph(&mesh).unwrap()
        );
        assert!(text.contains("\"corner_angle_deg\": 45.0"));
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
        assert!(matches!(Recipe::from_json("{"), Err(Error::Format(_))));
        let future = edited_cube_recipe()
            .to_json()
            .replace("\"version\": 1", "\"version\": 99");
        let error = Recipe::from_json(&future).unwrap_err();
        assert!(error.to_string().contains("version 99"));
    }

    #[test]
    fn ridges_are_stored_as_plain_edges() {
        let text = r#"{"version": 1, "geometry": {"points": 8, "triangles": 12},
            "ridges": {"corner_angle_deg": 45.0, "edges": [[0, 1], [1, 3], [2, 3], [0, 2]]}}"#;
        let recipe = Recipe::from_json(text).unwrap();
        let graph = recipe.ridge_graph(&cube()).unwrap();
        assert_eq!(graph.patches.len(), 2);
        assert_eq!(graph.ridges.len(), 4);
    }
}
