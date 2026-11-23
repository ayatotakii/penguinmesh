//! Volume meshing: filling the region enclosed by surfaces with tetrahedra
//! (theory guide "体積メッシュ生成").

pub mod delaunay;
pub mod fill;
mod improve;
mod layers;
mod near;
mod parallel;
pub mod predicates;
mod pyramids;
pub mod quality;
pub mod recover;
mod refine;
pub mod work;

pub use delaunay::{Tetrahedralization, delaunay};
pub use fill::{
    LayerCheck, PyramidCheck, VolumeCheck, VolumeMesh, VolumeOptions, VolumeProgress, VolumeStage,
    check_volume, check_volume_with_quads, fill, fill_watched,
};
pub use layers::{
    FanCandidate, HEXAHEDRON_FACES, LayerDefects, Layers, MissingBand, NoFan, PRISM_FACES,
    PYRAMID_FACES, TET_FACES, check_volume_with_layers, fill_layers, fill_layers_watched,
    fill_with_layers, fill_with_layers_watched, hexahedron_scaled_jacobian, make_layers,
    make_layers_watched, prism_scaled_jacobian, ridge_fans,
};
pub use pyramids::{fill_with_quads, fill_with_quads_watched};
