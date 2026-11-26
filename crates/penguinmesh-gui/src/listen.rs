//! The connection for AI clients, on the side of the window
//! (`docs/mcp-interface.md`, chapter 2; ADR 0020): while it is switched
//! on, the window waits for `pmesh-mcp` to connect from this computer,
//! and takes what it asks for.
//!
//! Waiting and reading are done by threads of their own. What is asked
//! for is handed to the thread that draws the window, which does it
//! between two frames, as it does what the person at the window asks for.

use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use penguinmesh_mcp::link::{INTERFACE, Info, listed};
use serde_json::{Value, json};

/// How long a connection may take to give the token.
const GREETING: Duration = Duration::from_secs(5);
/// How often the thread that waits for connections looks whether it is
/// to stop.
const LOOK: Duration = Duration::from_millis(50);

/// Something asked for over a connection, to be answered once.
pub struct Request {
    /// The tool (`docs/mcp-interface.md`, chapter 4).
    pub tool: String,
    /// What the tool is given.
    pub with: Value,
    answer: Sender<Result<Value, String>>,
}

impl Request {
    /// Give the result, or why it could not be done.
    pub fn answer(self, outcome: Result<Value, String>) {
        // The connection may be gone: then no one waits for the answer.
        let _ = self.answer.send(outcome);
    }
}

/// The connection switched on: the window listens until this is dropped.
pub struct Listening {
    info: Info,
    folder: PathBuf,
    requests: Receiver<Request>,
    stop: Arc<AtomicBool>,
    streams: Arc<Mutex<Vec<TcpStream>>>,
}

impl Listening {
    /// Begin to listen on a free port of this computer, with a new token,
    /// and write the file that tells `pmesh-mcp` of both into `folder`.
    /// `wake` is called, from another thread, whenever something was
    /// asked for: a window that is left alone draws no frames, and would
    /// let it wait.
    pub fn start(
        folder: &Path,
        project: Option<String>,
        started: String,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> Result<Listening, String> {
        let listener =
            TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(|e| format!("no port: {e}"))?;
        let port = listener.local_addr().map_err(|e| e.to_string())?.port();
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes).map_err(|e| format!("no random numbers: {e}"))?;
        let token: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        let info = Info {
            port,
            token: token.clone(),
            pid: std::process::id(),
            project,
            started,
        };
        info.write(folder)
            .map_err(|e| format!("{}: {e}", folder.display()))?;
        remove_left_files(folder, info.pid);

        let (sender, requests) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let streams: Arc<Mutex<Vec<TcpStream>>> = Arc::default();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(wake);
        {
            let (stop, streams) = (stop.clone(), streams.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let Ok((stream, _)) = listener.accept() else {
                        std::thread::sleep(LOOK);
                        continue;
                    };
                    let (token, sender, wake) = (token.clone(), sender.clone(), wake.clone());
                    let streams = streams.clone();
                    std::thread::spawn(move || {
                        converse(stream, &token, &sender, &*wake, &streams);
                        wake();
                    });
                }
            });
        }
        Ok(Listening {
            info,
            folder: folder.to_path_buf(),
            requests,
            stop,
            streams,
        })
    }

    pub fn port(&self) -> u16 {
        self.info.port
    }

    /// The next thing asked for, if something is waiting.
    pub fn next(&self) -> Option<Request> {
        self.requests.try_recv().ok()
    }

    /// Tell in the file which project is open now, if it is another.
    pub fn set_project(&mut self, project: Option<String>) {
        if self.info.project != project {
            self.info.project = project;
            // Without the file the window is not found; it goes on
            // listening all the same.
            let _ = self.info.write(&self.folder);
        }
    }
}

impl Drop for Listening {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = std::fs::remove_file(Info::path(&self.folder, self.info.pid));
        if let Ok(streams) = self.streams.lock() {
            for stream in streams.iter() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
    }
}

/// Remove the files of windows that are gone without removing theirs, as
/// one that was killed: those at whose port nothing listens.
fn remove_left_files(folder: &Path, own: u32) {
    for other in listed(folder) {
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, other.port));
        if other.pid != own && TcpStream::connect_timeout(&address, LOOK).is_err() {
            let _ = std::fs::remove_file(Info::path(folder, other.pid));
        }
    }
}

/// Speak with one connection until it ends (2.3): take the token, then
/// hand on what is asked for, one request at a time, and write the
/// answers.
fn converse(
    stream: TcpStream,
    token: &str,
    requests: &Sender<Request>,
    wake: &(dyn Fn() + Send + Sync),
    streams: &Mutex<Vec<TcpStream>>,
) {
    // The listener does not block; what it accepts may not either.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let _ = stream.set_read_timeout(Some(GREETING));
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    if reader.read_line(&mut line).is_err() {
        return;
    }
    let hello: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
    let given = hello.get("token").and_then(Value::as_str).unwrap_or("");
    // Without the token, the connection is closed and nothing is said.
    if !same(given, token) {
        return;
    }
    let app = concat!("pmesh-gui ", env!("CARGO_PKG_VERSION"));
    let greeting = json!({ "ok": true, "interface": INTERFACE, "app": app });
    if writeln!(writer, "{greeting}").is_err() {
        return;
    }
    let _ = reader.get_ref().set_read_timeout(None);
    if let (Ok(mut streams), Ok(stream)) = (streams.lock(), writer.try_clone()) {
        streams.push(stream);
    }
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(read) if read > 0 => {}
            _ => break,
        }
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = serde_json::from_str(&line).unwrap_or(Value::Null);
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let outcome = match request.get("do").and_then(Value::as_str) {
            None => Err("the line is not a request: it has no `do`".to_string()),
            Some(tool) => {
                let (answer, outcome) = channel();
                let request = Request {
                    tool: tool.to_string(),
                    with: request.get("with").cloned().unwrap_or_else(|| json!({})),
                    answer,
                };
                if requests.send(request).is_err() {
                    break; // the window listens no more
                }
                wake();
                // Until the window has done it: generating a mesh takes
                // its time.
                outcome
                    .recv()
                    .unwrap_or_else(|_| Err("the window stopped listening".to_string()))
            }
        };
        let reply = match outcome {
            Ok(result) => json!({ "id": id, "ok": true, "result": result }),
            Err(why) => json!({ "id": id, "ok": false, "error": why }),
        };
        // As one piece: written piece by piece, a long answer (a picture,
        // a surface) would be sent in as many small packets as it has
        // numbers.
        let mut reply = reply.to_string();
        reply.push('\n');
        if writer.write_all(reply.as_bytes()).is_err() {
            break;
        }
    }
}

/// Whether two words are the same, found in a time that does not tell
/// where they differ.
fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |all, (x, y)| all | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use penguinmesh_mcp::link::Window;
    use std::sync::atomic::AtomicUsize;

    fn folder_for(name: &str) -> PathBuf {
        let folder =
            std::env::temp_dir().join(format!("pmesh-listen-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        folder
    }

    fn listen(folder: &Path) -> (Listening, Arc<AtomicUsize>) {
        let woken = Arc::new(AtomicUsize::new(0));
        let count = woken.clone();
        let listening = Listening::start(
            folder,
            Some("/work/case.pmesh.json".into()),
            "2026-11-24T09:50:22Z".into(),
            move || {
                count.fetch_add(1, Ordering::Relaxed);
            },
        )
        .unwrap();
        (listening, woken)
    }

    /// Wait for something to be asked for, as the window does between
    /// frames.
    fn next(listening: &Listening) -> Request {
        for _ in 0..500 {
            if let Some(request) = listening.next() {
                return request;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("nothing was asked for");
    }

    // 5: what is asked for with the token reaches the window, which is
    // woken for it, and the answer goes back.
    #[test]
    fn what_is_asked_for_reaches_the_window_and_is_answered() {
        let folder = folder_for("ask");
        let (listening, woken) = listen(&folder);
        let found = listed(&folder);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].port, listening.port());
        assert_eq!(found[0].token.len(), 64);
        assert_eq!(found[0].pid, std::process::id());
        let info = found[0].clone();
        let asking = std::thread::spawn(move || {
            let mut window = Window::connect(&info, "test").unwrap();
            assert!(window.app.starts_with("pmesh-gui "));
            let first = window.ask("state", &json!({}));
            let second = window.ask("act", &json!({ "lines": ["undo"] }));
            (first, second)
        });
        let request = next(&listening);
        assert_eq!(
            (request.tool.as_str(), &request.with),
            ("state", &json!({}))
        );
        assert!(woken.load(Ordering::Relaxed) > 0);
        request.answer(Ok(json!({ "step": "ridges" })));
        let request = next(&listening);
        assert_eq!(request.with, json!({ "lines": ["undo"] }));
        request.answer(Err("nothing to undo".into()));
        let (first, second) = asking.join().unwrap();
        assert_eq!(first, Ok(json!({ "step": "ridges" })));
        assert_eq!(second, Err("nothing to undo".to_string()));
        std::fs::remove_dir_all(folder).unwrap();
    }

    // 5: a connection without the token, or with another, is closed and
    // nothing of it is done.
    #[test]
    fn nothing_is_taken_without_the_token() {
        let folder = folder_for("token");
        let (listening, _) = listen(&folder);
        let info = listed(&folder).remove(0);
        let forged = Info {
            token: "0".repeat(64),
            ..info.clone()
        };
        assert!(Window::connect(&forged, "test").is_err());
        // Something else than the first line that is expected.
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, info.port)).unwrap();
        writeln!(stream, "{}", json!({ "id": 1, "do": "act", "with": {} })).unwrap();
        let mut answer = String::new();
        let read = BufReader::new(stream).read_line(&mut answer).unwrap();
        assert_eq!((read, answer.as_str()), (0, ""));
        assert!(listening.next().is_none());
        std::fs::remove_dir_all(folder).unwrap();
    }

    // A window that was killed leaves its file: the next one that
    // listens removes it.
    #[test]
    fn the_file_of_a_window_that_is_gone_is_removed() {
        let folder = folder_for("left");
        // A port at which nothing listens: one that was just let go.
        let port = {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            listener.local_addr().unwrap().port()
        };
        let left = Info {
            port,
            token: "0".repeat(64),
            pid: 1,
            project: None,
            started: String::new(),
        };
        left.write(&folder).unwrap();
        let (listening, _) = listen(&folder);
        let found = listed(&folder);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].port, listening.port());
        std::fs::remove_dir_all(folder).unwrap();
    }

    // 5: the file is for its user alone, and goes when the connection is
    // switched off; the connections are closed then.
    #[test]
    fn switched_off_the_file_goes_and_the_connections_close() {
        let folder = folder_for("off");
        let (mut listening, _) = listen(&folder);
        let path = Info::path(&folder, std::process::id());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        // Another project is open: the file tells it, with the same token.
        let before = listed(&folder).remove(0);
        listening.set_project(Some("/work/other.pmesh.json".into()));
        let info = listed(&folder).remove(0);
        assert_eq!(info.project.as_deref(), Some("/work/other.pmesh.json"));
        assert_eq!(info.token, before.token);

        let mut window = Window::connect(&info, "test").unwrap();
        drop(listening);
        assert!(!path.exists());
        assert_eq!(
            window.ask("state", &json!({})),
            Err("the window closed the connection".to_string())
        );
        // Nothing listens there any more, once the thread has looked.
        std::thread::sleep(4 * LOOK);
        assert!(Window::connect(&info, "test").is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
