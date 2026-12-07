//! Volume meshing: filling the region enclosed by surfaces with tetrahedra
//! (theory guide "体積メッシュ生成").

mod again;
pub mod delaunay;
pub mod fill;
mod grid;
mod improve;
mod layers;
mod near;
mod parallel;
mod patterns;
pub mod predicates;
mod pyramids;
pub mod quality;
pub mod recover;
mod refine;
pub mod work;

pub use again::improve_volume;
pub use delaunay::{Tetrahedralization, delaunay};
pub use fill::{
    CellKinds, CoreCells, CubeCheck, Joining, LayerCheck, OuterBox, PyramidCheck, VolumeCheck,
    VolumeMesh, VolumeOptions, VolumeProgress, VolumeStage, check_volume, check_volume_with_quads,
    fill, fill_watched,
};
pub use grid::{GridCore, core_cell_angles_deg, fill_with_grid_watched, grid_core};
pub use layers::{
    DifferingLayers, FanCandidate, HEXAHEDRON_FACES, LayerDefects, Layers, MissingBand, NoFan,
    PRISM_FACES, PYRAMID_FACES, TET_FACES, check_volume_with_layers, fill_layers,
    fill_layers_watched, fill_with_layers, fill_with_layers_watched, hexahedron_scaled_jacobian,
    make_layers, make_layers_in, make_layers_in_watched, make_layers_watched,
    prism_scaled_jacobian, ridge_fans,
};
pub use pyramids::{fill_with_quads, fill_with_quads_watched};
