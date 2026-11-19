//! Volume meshing: filling the region enclosed by surfaces with tetrahedra
//! (theory guide "体積メッシュ生成").

pub mod delaunay;
pub mod fill;
mod improve;
mod near;
mod parallel;
pub mod predicates;
pub mod quality;
pub mod recover;
mod refine;
pub mod work;

pub use delaunay::{Tetrahedralization, delaunay};
pub use fill::{
    VolumeCheck, VolumeMesh, VolumeOptions, VolumeProgress, VolumeStage, check_volume, fill,
    fill_watched,
};
