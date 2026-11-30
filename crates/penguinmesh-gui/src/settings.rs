//! What the window keeps for the user, whatever project is open: in a
//! file of the user's, written when a setting is changed.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Settings {
    /// Whether a drag turns the view as a trackball, any way, rather than
    /// as a turntable, with z up.
    pub trackball: bool,
    /// Whether the view sees orthographically rather than in perspective.
    pub orthographic: bool,
    /// The file they are kept in; without one they last as long as the
    /// window.
    file: Option<PathBuf>,
}

impl Settings {
    /// The settings of the user, as they were left.
    pub fn load() -> Self {
        folder().map_or_else(Settings::default, |folder| {
            Settings::of(&folder.join("settings.json"))
        })
    }

    /// The settings in a file. What is not there, or cannot be read, is
    /// as it is from the start.
    fn of(file: &Path) -> Self {
        let told: Value = std::fs::read_to_string(file)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or(Value::Null);
        Settings {
            trackball: told["rotation"] == "trackball",
            orthographic: told["projection"] == "orthographic",
            file: Some(file.to_path_buf()),
        }
    }

    /// Write them to their file. Where that cannot be done they last as
    /// long as the window, which is told.
    pub fn save(&self) -> Result<(), String> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        let one_of = |other: bool, names: [&'static str; 2]| names[usize::from(other)];
        let told = json!({
            "rotation": one_of(self.trackball, ["turntable", "trackball"]),
            "projection": one_of(self.orthographic, ["perspective", "orthographic"]),
        });
        let text = format!("{told:#}\n");
        let context = |e: std::io::Error| format!("{}: {e}", file.display());
        if let Some(folder) = file.parent() {
            std::fs::create_dir_all(folder).map_err(context)?;
        }
        std::fs::write(file, text).map_err(context)
    }
}

/// The folder for settings of the user.
fn folder() -> Option<PathBuf> {
    let var = |name| {
        std::env::var_os(name)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    };
    if cfg!(target_os = "windows") {
        Some(var("APPDATA")?.join("PenguinMesh"))
    } else if cfg!(target_os = "macos") {
        Some(var("HOME")?.join("Library/Application Support/PenguinMesh"))
    } else {
        let config = var("XDG_CONFIG_HOME").or_else(|| Some(var("HOME")?.join(".config")))?;
        Some(config.join("penguinmesh"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_are_kept_in_their_file() {
        let folder =
            std::env::temp_dir().join(format!("pmesh-gui-settings-{}", std::process::id()));
        let file = folder.join("made/settings.json");
        let mut settings = Settings::of(&file);
        assert!(!settings.trackball);
        settings.trackball = true;
        settings.save().unwrap();
        assert_eq!(Settings::of(&file), settings);
        (settings.trackball, settings.orthographic) = (false, true);
        settings.save().unwrap();
        assert_eq!(Settings::of(&file), settings);
        // A file that is not understood is as none.
        std::fs::write(&file, "not settings").unwrap();
        assert!(!Settings::of(&file).trackball);
        // Without a file, nothing is written.
        Settings::default().save().unwrap();
        std::fs::remove_dir_all(folder).unwrap();
    }
}
