//! The connection between `pmesh-mcp` and the window
//! (`docs/mcp-interface.md`, chapter 2): the file that tells where a
//! window listens, and the lines that are exchanged.

use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};

/// The version of the lines exchanged with the window.
pub const INTERFACE: u64 = 1;

/// How long the window may take to answer the first line.
const GREETING: Duration = Duration::from_secs(5);

/// The folder of the files that tell where windows listen (2.2): the
/// folder of the user for running programs where there is one, else a
/// folder of the user for the data of programs.
pub fn folder() -> Option<PathBuf> {
    let var = |name: &str| {
        std::env::var_os(name)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    };
    if let Some(runtime) = var("XDG_RUNTIME_DIR") {
        Some(runtime.join("penguinmesh"))
    } else if cfg!(target_os = "windows") {
        Some(var("LOCALAPPDATA")?.join("PenguinMesh").join("mcp"))
    } else if cfg!(target_os = "macos") {
        Some(var("HOME")?.join("Library/Application Support/PenguinMesh/mcp"))
    } else {
        let state = var("XDG_STATE_HOME").or_else(|| Some(var("HOME")?.join(".local/state")))?;
        Some(state.join("penguinmesh").join("mcp"))
    }
}

/// Where a window listens, as its file tells (2.2).
#[derive(Debug, Clone, PartialEq)]
pub struct Info {
    pub port: u16,
    /// The word a connection must begin with.
    pub token: String,
    /// The process of the window.
    pub pid: u32,
    /// The project file that is open in it, if one is.
    pub project: Option<String>,
    /// When the connection was switched on (UTC).
    pub started: String,
}

impl Info {
    /// The file of the window of a process in `folder`.
    pub fn path(folder: &Path, pid: u32) -> PathBuf {
        folder.join(format!("mcp-{pid}.json"))
    }

    /// Write the file into `folder`, for its user alone to read. Returns
    /// where it is.
    pub fn write(&self, folder: &Path) -> std::io::Result<PathBuf> {
        make_private_folder(folder)?;
        let path = Info::path(folder, self.pid);
        let text = json!({
            "port": self.port,
            "token": self.token,
            "pid": self.pid,
            "project": self.project,
            "started": self.started,
        });
        // Made anew, so that the permissions are those given here.
        let _ = std::fs::remove_file(&path);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&path)?;
        writeln!(file, "{text}")?;
        Ok(path)
    }

    /// Read a file; `None` if it is not one of these.
    pub fn read(path: &Path) -> Option<Info> {
        let value: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
        Some(Info {
            port: u16::try_from(value.get("port")?.as_u64()?).ok()?,
            token: value.get("token")?.as_str()?.to_string(),
            pid: u32::try_from(value.get("pid")?.as_u64()?).ok()?,
            project: value
                .get("project")
                .and_then(Value::as_str)
                .map(str::to_string),
            started: value
                .get("started")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        })
    }
}

fn make_private_folder(folder: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(folder)
}

/// The files in `folder`, by the process of their window.
pub fn listed(folder: &Path) -> Vec<Info> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut found: Vec<Info> = entries
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| {
            let name = path.file_name().map(|name| name.to_string_lossy());
            name.is_some_and(|name| name.starts_with("mcp-") && name.ends_with(".json"))
        })
        .filter_map(|path| Info::read(&path))
        .collect();
    found.sort_by_key(|info| info.pid);
    found
}

/// A connection to a window that took the token.
pub struct Window {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    /// The name and version the window gave.
    pub app: String,
    next: u64,
}

impl Window {
    /// Connect to the window of `info` and give the token (2.3). Fails if
    /// nothing listens there, or what listens does not take the token.
    pub fn connect(info: &Info, client: &str) -> Result<Window, String> {
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, info.port));
        let stream = TcpStream::connect_timeout(&address, GREETING)
            .map_err(|e| format!("no window listens at port {}: {e}", info.port))?;
        let _ = stream.set_nodelay(true);
        let mut writer = stream.try_clone().map_err(|e| e.to_string())?;
        let hello = json!({ "token": info.token, "client": client });
        writeln!(writer, "{hello}").map_err(|e| e.to_string())?;
        let mut reader = BufReader::new(stream);
        reader
            .get_ref()
            .set_read_timeout(Some(GREETING))
            .map_err(|e| e.to_string())?;
        let mut line = String::new();
        let read = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        let answer: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
        if read == 0 || answer.get("ok") != Some(&Value::Bool(true)) {
            return Err("the window did not take the token".into());
        }
        let interface = answer.get("interface").and_then(Value::as_u64);
        if interface != Some(INTERFACE) {
            return Err(format!(
                "the window speaks version {} of the connection, this program version \
                 {INTERFACE}: use the pmesh-mcp that came with the window",
                interface.map_or("?".to_string(), |v| v.to_string())
            ));
        }
        // What is asked for may take as long as generating a mesh takes.
        reader
            .get_ref()
            .set_read_timeout(None)
            .map_err(|e| e.to_string())?;
        Ok(Window {
            reader,
            writer,
            app: answer
                .get("app")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            next: 1,
        })
    }

    /// Ask the window to do something, and wait for the answer: its
    /// result, or why it could not be done.
    pub fn ask(&mut self, tool: &str, with: &Value) -> Result<Value, String> {
        let id = self.next;
        self.next += 1;
        let request = json!({ "id": id, "do": tool, "with": with });
        let gone = |_| "the window closed the connection".to_string();
        writeln!(self.writer, "{request}").map_err(gone)?;
        loop {
            let mut line = String::new();
            if self.reader.read_line(&mut line).map_err(gone)? == 0 {
                return Err("the window closed the connection".into());
            }
            let Ok(mut answer) = serde_json::from_str::<Value>(&line) else {
                return Err("the window gave an answer that is not understood".into());
            };
            if answer.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            return match answer.get("ok") {
                Some(Value::Bool(true)) => {
                    Ok(answer.get_mut("result").map_or(Value::Null, Value::take))
                }
                _ => Err(answer
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("the window could not do it")
                    .to_string()),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder_for(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("pmesh-link-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        folder
    }

    // 2.2: the file is for its user alone, and reads back as written.
    #[test]
    fn the_file_of_a_window_is_private_and_reads_back() {
        let folder = folder_for("info");
        let info = Info {
            port: 41234,
            token: "ab".repeat(32),
            pid: 4242,
            project: Some("/work/it's a case.pmesh.json".into()),
            started: "2026-11-24T09:50:22Z".into(),
        };
        let path = info.write(&folder).unwrap();
        assert_eq!(path, Info::path(&folder, 4242));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&path), 0o600);
            assert_eq!(mode(&folder), 0o700);
        }
        assert_eq!(Info::read(&path), Some(info.clone()));
        // Written again, it is the new one, as private as before.
        let again = Info {
            project: None,
            ..info
        };
        again.write(&folder).unwrap();
        assert_eq!(listed(&folder), vec![again]);
        // Other files in the folder are not windows.
        std::fs::write(folder.join("notes.txt"), "x").unwrap();
        std::fs::write(folder.join("mcp-7.json"), "not json").unwrap();
        assert_eq!(listed(&folder).len(), 1);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
