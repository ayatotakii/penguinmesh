//! The long computations of the window, each as a value that says what to
//! compute from what ([`crate::background::Task`]). The window makes one
//! and hands it to [`crate::background::start`]; what it computes is
//! written here once, for the desktop and for a web page alike.

use penguinmesh_core::TriMesh;
use penguinmesh_core::ridge::RidgeGraph;
use penguinmesh_core::spacing::RidgePoints;
use penguinmesh_core::surface::{
    LayerSetting, Progress, SurfaceCheck, SurfaceMesh, SurfaceOptions, check_surface,
    generate_surface_watched,
};
use penguinmesh_core::volume::{
    Layers, VolumeCheck, VolumeMesh, VolumeOptions, VolumeProgress, check_volume_with_layers,
    fill_layers_watched, improve_volume, make_layers_in_watched,
};
use serde::{Deserialize, Serialize};

use crate::background::Task;

/// Why a computation gave no result: an error of the core in a form that
/// can be sent from where it was computed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Problem {
    /// As `penguinmesh_core::Error::Patches`.
    Patches(Vec<(u32, String)>),
    /// Any other error, as its message.
    Other(String),
}

impl From<penguinmesh_core::Error> for Problem {
    fn from(error: penguinmesh_core::Error) -> Self {
        match error {
            penguinmesh_core::Error::Patches(patches) => Problem::Patches(patches),
            other => Problem::Other(other.to_string()),
        }
    }
}

impl Problem {
    /// The message, with every patch it is about named by `name`: what
    /// `penguinmesh_core::Error::describe` gives for the error it was.
    pub fn describe(&self, name: impl Fn(u32) -> String) -> String {
        match self {
            Problem::Patches(patches) => patches
                .iter()
                .map(|(patch, what)| format!("{} {what}", name(*patch)))
                .collect::<Vec<_>>()
                .join("\n"),
            Problem::Other(message) => message.clone(),
        }
    }
}

/// Make the volume layers on a surface mesh.
#[derive(Serialize, Deserialize)]
pub struct MakeLayers {
    pub surface: SurfaceMesh,
    /// The layers set on every patch.
    pub settings: Vec<Option<LayerSetting>>,
    pub fans: Vec<Option<u32>>,
    /// Whether the region that is filled lies outside the surfaces.
    pub outside: bool,
}

impl Task for MakeLayers {
    type Progress = VolumeProgress;
    type Output = Result<Layers, Problem>;
    const NAME: &'static str = "layers";

    fn run(self, watch: &mut dyn FnMut(VolumeProgress) -> bool) -> Self::Output {
        make_layers_in_watched(
            &self.surface,
            &self.settings,
            &self.fans,
            self.outside,
            watch,
        )
        .map_err(Problem::from)
    }
}

/// Generate a surface mesh and check it.
#[derive(Serialize, Deserialize)]
pub struct GenerateSurface {
    pub mesh: TriMesh,
    pub graph: RidgeGraph,
    pub grid: Vec<RidgePoints>,
    pub options: SurfaceOptions,
    /// Why the ridges cannot be meshed, if they cannot: the answer then.
    pub refused: Option<Problem>,
}

impl Task for GenerateSurface {
    type Progress = Progress;
    type Output = Result<(SurfaceMesh, SurfaceCheck), Problem>;
    const NAME: &'static str = "surface";

    fn run(self, watch: &mut dyn FnMut(Progress) -> bool) -> Self::Output {
        if let Some(why) = self.refused {
            return Err(why);
        }
        let (mesh, graph, grid, options) = (&self.mesh, &self.graph, &self.grid, &self.options);
        let surface = generate_surface_watched(mesh, graph, grid, options, watch)?;
        let check = check_surface(mesh, graph, grid, options, &surface);
        Ok((surface, check))
    }
}

/// Generate a volume mesh from a surface mesh and check it: the layers
/// first, then the rest.
#[derive(Serialize, Deserialize)]
pub struct GenerateVolume {
    pub surface: SurfaceMesh,
    /// The layers set on every patch.
    pub layers: Vec<Option<LayerSetting>>,
    pub fans: Vec<Option<u32>>,
    /// The name of every patch, for telling which cannot have its layers.
    pub names: Vec<String>,
    pub options: VolumeOptions,
}

impl Task for GenerateVolume {
    type Progress = VolumeProgress;
    type Output = Result<(VolumeMesh, VolumeCheck), String>;
    const NAME: &'static str = "volume";

    fn run(self, watch: &mut dyn FnMut(VolumeProgress) -> bool) -> Self::Output {
        let name = |patch: u32| match self.names.get(patch as usize) {
            Some(name) => name.clone(),
            None => format!("patch {patch}"),
        };
        // The layers first; the rest is filled when they are made as
        // they are set.
        let outside = self.options.fills_outside();
        let layers =
            make_layers_in_watched(&self.surface, &self.layers, &self.fans, outside, watch)
                .map_err(|e| e.describe(name))?;
        let defects = layers.defects.describe(&layers.points, &name);
        if !defects.is_empty() {
            return Err(format!(
                "the layers cannot be made as they are set: {}",
                defects.join("; ")
            ));
        }
        let mesh =
            fill_layers_watched(&layers, &self.options, watch).map_err(|e| e.describe(name))?;
        let check = check_volume_with_layers(&self.surface, &mesh, &self.options);
        Ok((mesh, check))
    }
}

/// Apply the quality improvement again to a volume mesh and check it.
#[derive(Serialize, Deserialize)]
pub struct ImproveVolume {
    /// The surface mesh the volume mesh was made from.
    pub surface: SurfaceMesh,
    pub mesh: VolumeMesh,
    pub options: VolumeOptions,
}

impl Task for ImproveVolume {
    type Progress = VolumeProgress;
    type Output = Result<(VolumeMesh, VolumeCheck), String>;
    const NAME: &'static str = "improve";

    fn run(self, watch: &mut dyn FnMut(VolumeProgress) -> bool) -> Self::Output {
        let mesh = improve_volume(&self.mesh, &self.options, watch).map_err(|e| e.to_string())?;
        let check = check_volume_with_layers(&self.surface, &mesh, &self.options);
        Ok((mesh, check))
    }
}

/// Do the task of this name that `bytes` hold, as a web page sent it, and
/// give its result to send back. `tell` takes how far it has come.
#[cfg(target_arch = "wasm32")]
pub fn serve(name: &str, bytes: &[u8], tell: &mut dyn FnMut(Vec<u8>)) -> Result<Vec<u8>, String> {
    use crate::background::serve;
    match name {
        MakeLayers::NAME => serve::<MakeLayers>(bytes, tell),
        GenerateSurface::NAME => serve::<GenerateSurface>(bytes, tell),
        GenerateVolume::NAME => serve::<GenerateVolume>(bytes, tell),
        ImproveVolume::NAME => serve::<ImproveVolume>(bytes, tell),
        other => Err(format!("no task is called {other}")),
    }
}
