//! `pmesh-mcp`: the MCP server of PenguinMesh. An AI client starts it and
//! speaks MCP to it over standard input and output; it passes the tools
//! that are called on to the window that is open (`pmesh-gui`), and the
//! answers back (ADR 0020, `docs/mcp-interface.md`).

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

use penguinmesh_mcp::link::{self, Info, Window};
use penguinmesh_mcp::rpc::{self, Call, Step};
use serde_json::Value;

const HELP: &str = "\
PenguinMesh MCP server: relays the tool calls of an AI client to the open window

An AI client starts this program and speaks MCP to it over standard input and
output. The window (pmesh-gui) takes what is asked once its connection is
switched on: the AI button of the window, or `pmesh-gui --mcp`.

Usage: pmesh-mcp [OPTIONS]

Options:
      --window <PID>  The window to speak to, by the number of its process, where
                      more than one is open with its connection switched on
  -h, --help          Print help
  -V, --version       Print version";

/// What a tool answers when there is no window to pass it to (3).
const NO_WINDOW: &str = "\
No PenguinMesh window is listening. Ask the user to start the window (pmesh-gui) and switch on \
its AI connection with the AI button, or to start it as `pmesh-gui --mcp FILE`; then call the \
tool again.";

fn main() -> ExitCode {
    let mut chosen = None;
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return ExitCode::SUCCESS;
            }
            "-V" | "--version" => {
                println!("pmesh-mcp {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "--window" => match arguments.next().and_then(|pid| pid.parse::<u32>().ok()) {
                Some(pid) => chosen = Some(pid),
                None => {
                    eprintln!("error: --window takes the number of a process");
                    return ExitCode::FAILURE;
                }
            },
            other => {
                eprintln!("error: '{other}' is not understood; see --help");
                return ExitCode::FAILURE;
            }
        }
    }
    serve(chosen);
    ExitCode::SUCCESS
}

/// Read messages, one a line, until the input ends, and write the
/// answers, one a line. A tool that is called is done beside the
/// reading, so that others can be called while it takes its time.
fn serve(chosen: Option<u32>) {
    let output = Arc::new(Mutex::new(std::io::stdout()));
    // The requests the client gave up while their tools were being done.
    let cancelled: Arc<Mutex<HashSet<String>>> = Arc::default();
    let running: Arc<Mutex<HashSet<String>>> = Arc::default();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        match rpc::take(&line) {
            Step::Nothing => {}
            Step::Answer(answer) => write(&output, &answer),
            Step::Cancel(id) => {
                if lock(&running).contains(&id) {
                    lock(&cancelled).insert(id);
                }
            }
            Step::Call(call) => {
                let id = rpc::key(&call.id);
                lock(&running).insert(id.clone());
                let (output, cancelled, running) =
                    (output.clone(), cancelled.clone(), running.clone());
                std::thread::spawn(move || {
                    let outcome = ask_window(chosen, &call);
                    // Nothing is written for a request that was given up.
                    if !lock(&cancelled).contains(&id) {
                        write(&output, &rpc::finish(&call, outcome));
                    }
                    // Done only once the answer is written: when the input
                    // has ended, the program goes on until then.
                    lock(&running).remove(&id);
                    lock(&cancelled).remove(&id);
                });
            }
        }
    }
    // The input ended. Tools that are being done are answered first: a
    // program that pipes its calls in and closes waits for the answers,
    // however long they take. A client that is gone does not read them,
    // and ends this server itself if it does not want to wait.
    while !lock(&running).is_empty() {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Write a message as one line. Nothing else is written to the output.
fn write(output: &Mutex<std::io::Stdout>, message: &Value) {
    let mut output = lock(output);
    // A client that is gone is found out by the input ending.
    let mut line = message.to_string();
    line.push('\n');
    let _ = output.write_all(line.as_bytes());
    let _ = output.flush();
}

/// Pass a tool on to the window, and give back its answer.
fn ask_window(chosen: Option<u32>, call: &Call) -> Result<Value, String> {
    let folder = link::folder().ok_or(NO_WINDOW)?;
    let mut window = find_window(&folder, chosen)?;
    window.ask(&call.name, &call.arguments)
}

/// The window to speak to: the one that listens, or the chosen one of
/// several (2.2). A file whose window does not answer is passed over.
fn find_window(folder: &Path, chosen: Option<u32>) -> Result<Window, String> {
    let client = concat!("pmesh-mcp ", env!("CARGO_PKG_VERSION"));
    let mut wrong_version = None;
    let mut open: Vec<(Info, Window)> = Vec::new();
    for info in link::listed(folder) {
        match Window::connect(&info, client) {
            Ok(window) => open.push((info, window)),
            Err(why) if why.contains("version") => wrong_version = Some(why),
            Err(_) => {}
        }
    }
    let list = |open: &[(Info, Window)]| -> String {
        let lines: Vec<String> = open
            .iter()
            .map(|(info, _)| {
                let project = info.project.as_deref().unwrap_or("no project open");
                format!("  process {}: {project}", info.pid)
            })
            .collect();
        lines.join("\n")
    };
    if let Some(pid) = chosen {
        let listening = list(&open);
        return match open.into_iter().find(|(info, _)| info.pid == pid) {
            Some((_, window)) => Ok(window),
            None if listening.is_empty() => Err(wrong_version.unwrap_or(NO_WINDOW.into())),
            None => Err(format!(
                "The window of process {pid}, which this server was started for (--window), \
                 is not listening. These windows are:\n{listening}"
            )),
        };
    }
    match open.len() {
        0 => Err(wrong_version.unwrap_or(NO_WINDOW.into())),
        1 => Ok(open.remove(0).1),
        _ => Err(format!(
            "More than one PenguinMesh window is listening:\n{}\nAsk the user which one is \
             meant, and to start this server for it: `pmesh-mcp --window PROCESS` in the \
             settings of the AI client; or to switch off the AI connection in the others.",
            list(&open)
        )),
    }
}
