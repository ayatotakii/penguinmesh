//! `pmesh-mcp` as a client starts it: messages in at its standard input,
//! answers out at its standard output, and a window, played here by a
//! thread, at the other end (`docs/mcp-interface.md`, chapter 5).

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use penguinmesh_mcp::link::{INTERFACE, Info};
use serde_json::{Value, json};

/// A folder of its own for the files of the windows of a test.
fn folder(name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("pmesh-mcp-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// The server, started as a client starts it.
struct Server {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
    next: u64,
}

impl Server {
    fn start(runtime: &Path, arguments: &[&str]) -> Server {
        let mut child = Command::new(env!("CARGO_BIN_EXE_pmesh-mcp"))
            .args(arguments)
            .env("XDG_RUNTIME_DIR", runtime)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        Server {
            input: child.stdin.take(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            next: 1,
        }
    }

    fn send(&mut self, message: &Value) {
        writeln!(self.input.as_mut().unwrap(), "{message}").unwrap();
    }

    /// The next line of the output, which must be a message.
    fn read(&mut self) -> Value {
        let mut line = String::new();
        assert!(self.output.read_line(&mut line).unwrap() > 0, "no answer");
        let message: Value = serde_json::from_str(&line).expect("a line that is not JSON");
        assert_eq!(message["jsonrpc"], "2.0", "{line}");
        message
    }

    /// Call a tool as a client of 2025-11-25 does, and read the answer.
    fn call(&mut self, name: &str, arguments: Value) -> Value {
        let id = self.next;
        self.next += 1;
        let params = json!({ "name": name, "arguments": arguments });
        self.send(&json!({ "jsonrpc": "2.0", "id": id, "method": "tools/call", "params": params }));
        let answer = self.read();
        assert_eq!(answer["id"], id);
        answer
    }

    /// Close the input, and read what is still written: nothing but
    /// messages. The server ends by itself.
    fn end(mut self) -> Vec<Value> {
        drop(self.input.take());
        let rest: Vec<Value> = (&mut self.output)
            .lines()
            .map(|line| serde_json::from_str(&line.unwrap()).expect("a line that is not JSON"))
            .collect();
        assert!(self.child.wait().unwrap().success());
        rest
    }
}

/// A window that listens in `folder` as the process `pid`, played by a
/// thread: it takes the token, and answers what it is asked with `answer`.
fn window(
    folder: &Path,
    pid: u32,
    project: &str,
    answer: impl Fn(&str, &Value) -> Result<Value, String> + Send + Sync + 'static,
) -> Info {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let info = Info {
        port: listener.local_addr().unwrap().port(),
        token: format!("{pid:064x}"),
        pid,
        project: Some(project.to_string()),
        started: "2026-11-24T09:50:22Z".into(),
    };
    info.write(&folder.join("penguinmesh")).unwrap();
    let token = info.token.clone();
    let answer = std::sync::Arc::new(answer);
    std::thread::spawn(move || {
        // Every connection is answered by itself, as the window does.
        for stream in listener.incoming() {
            let Ok(stream) = stream else { break };
            let (token, answer) = (token.clone(), answer.clone());
            std::thread::spawn(move || {
                let mut writer = stream.try_clone().unwrap();
                let mut lines = BufReader::new(stream).lines();
                let hello: Value = match lines.next() {
                    Some(Ok(line)) => serde_json::from_str(&line).unwrap_or(Value::Null),
                    _ => return,
                };
                // A connection without the token is closed, with no answer.
                if hello["token"] != token.as_str() {
                    return;
                }
                let greeting =
                    json!({ "ok": true, "interface": INTERFACE, "app": "pmesh-gui test" });
                writeln!(writer, "{greeting}").unwrap();
                for line in lines {
                    let Ok(line) = line else { break };
                    let request: Value = serde_json::from_str(&line).unwrap();
                    let tool = request["do"].as_str().unwrap();
                    let reply = match answer(tool, &request["with"]) {
                        Ok(result) => json!({ "id": request["id"], "ok": true, "result": result }),
                        Err(why) => json!({ "id": request["id"], "ok": false, "error": why }),
                    };
                    if writeln!(writer, "{reply}").is_err() {
                        break;
                    }
                }
            });
        }
    });
    info
}

fn text(answer: &Value) -> &str {
    answer["result"]["content"][0]["text"].as_str().unwrap()
}

// 5: both ways of beginning are answered, and nothing but messages is
// written to the output.
#[test]
fn both_revisions_are_answered_at_the_output() {
    let runtime = folder("revisions");
    let mut server = Server::start(&runtime, &[]);
    // 2025-11-25.
    let params = json!({
        "protocolVersion": "2025-11-25",
        "capabilities": {},
        "clientInfo": { "name": "test", "version": "1" },
    });
    server.send(&json!({ "jsonrpc": "2.0", "id": 0, "method": "initialize", "params": params }));
    let hello = server.read();
    assert_eq!(hello["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(hello["result"]["serverInfo"]["name"], "pmesh-mcp");
    server.send(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));
    server.send(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }));
    let list = server.read();
    assert_eq!(list["id"], 1);
    assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 10);
    // 2026-07-28, to the same process.
    let meta = json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    });
    let discover = json!({ "jsonrpc": "2.0", "id": "d", "method": "server/discover", "params": { "_meta": meta } });
    server.send(&discover);
    let found = server.read();
    assert_eq!(found["id"], "d");
    assert_eq!(found["result"]["resultType"], "complete");
    assert_eq!(found["result"]["supportedVersions"][0], "2026-07-28");
    // A line that is no message, and an empty one.
    server.send(&json!("words"));
    assert_eq!(server.read()["error"]["code"], -32600);
    writeln!(server.input.as_mut().unwrap()).unwrap();
    writeln!(server.input.as_mut().unwrap(), "{{ not json").unwrap();
    assert_eq!(server.read()["error"]["code"], -32700);
    assert!(server.end().is_empty());
    std::fs::remove_dir_all(runtime).unwrap();
}

// 5: without a window, a tool tells what is to be done.
#[test]
fn without_a_window_a_tool_tells_what_to_do() {
    let runtime = folder("none");
    let mut server = Server::start(&runtime, &[]);
    let answer = server.call("state", json!({}));
    assert_eq!(answer["result"]["isError"], true);
    assert!(text(&answer).contains("File > AI connection"), "{answer}");
    assert!(text(&answer).contains("pmesh-gui --mcp"), "{answer}");
    // A file left by a window that is gone is passed over.
    let stale = Info {
        port: 1,
        token: "0".repeat(64),
        pid: 77,
        project: None,
        started: String::new(),
    };
    stale.write(&runtime.join("penguinmesh")).unwrap();
    let answer = server.call("state", json!({}));
    assert!(text(&answer).contains("No PenguinMesh window"), "{answer}");
    // What is wrong with the call itself is an error of the protocol.
    let wrong = server.call("query", json!({ "what": "rivers" }));
    assert_eq!(wrong["error"]["code"], -32602);
    server.end();
    std::fs::remove_dir_all(runtime).unwrap();
}

#[test]
fn a_tool_is_passed_to_the_window_and_its_answer_back() {
    let runtime = folder("one");
    window(
        &runtime,
        500,
        "/work/case.pmesh.json",
        |tool, with| match tool {
            "state" => Ok(json!({ "step": "ridges", "ridges": 14 })),
            "screenshot" => Ok(json!({ "width": 2, "area": with["area"], "png": "iVBORw0KGgo=" })),
            "act" => Err("line 1 (ridge-segments 99 4): there is no ridge 99".into()),
            other => Err(format!("{other}: not played")),
        },
    );
    let mut server = Server::start(&runtime, &[]);
    let state = server.call("state", json!({}));
    assert_eq!(state["result"]["isError"], false);
    let told: Value = serde_json::from_str(text(&state)).unwrap();
    assert_eq!(told, json!({ "step": "ridges", "ridges": 14 }));

    let shot = server.call("screenshot", json!({ "area": "view" }));
    let content = shot["result"]["content"].as_array().unwrap();
    let told: Value = serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(told, json!({ "width": 2, "area": "view" }));
    let picture = json!({ "type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png" });
    assert_eq!(content[1], picture);

    // What the window could not do is the result of the tool.
    let failed = server.call("act", json!({ "lines": ["ridge-segments 99 4"] }));
    assert_eq!(failed["result"]["isError"], true);
    assert!(text(&failed).contains("there is no ridge 99"));
    server.end();
    std::fs::remove_dir_all(runtime).unwrap();
}

// A long answer is written out whole although the input has ended, as
// when a program pipes one call in (`echo ... | pmesh-mcp`): the server
// used to end while the answer was still being written.
#[test]
fn a_long_answer_is_written_whole_after_the_input_has_ended() {
    let runtime = folder("long");
    let points: Vec<Value> = (0..200_000).map(|i| json!([i, 0.5, 1.5, 2.5])).collect();
    let surface = json!({ "points": points });
    let told = surface.clone();
    window(&runtime, 500, "/work/case.pmesh.json", move |_, _| {
        Ok(told.clone())
    });
    let mut server = Server::start(&runtime, &[]);
    let call = json!({ "name": "geometry", "arguments": { "max_points": 1_000_000 } });
    server.send(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call }));
    let rest = server.end();
    assert_eq!(rest.len(), 1);
    // On one line, without indentation.
    let answer = text(&rest[0]);
    assert!(!answer.contains('\n'));
    assert_eq!(serde_json::from_str::<Value>(answer).unwrap(), surface);
    std::fs::remove_dir_all(runtime).unwrap();
}

// 5: a connection without the right token is closed and nothing is done.
#[test]
fn the_window_is_not_reached_without_its_token() {
    let runtime = folder("token");
    let info = window(&runtime, 600, "/work/case.pmesh.json", |_, _| {
        panic!("nothing is to be done")
    });
    // The file tells another token than the window has.
    let forged = Info {
        token: "f".repeat(64),
        ..info
    };
    forged.write(&runtime.join("penguinmesh")).unwrap();
    let mut server = Server::start(&runtime, &[]);
    let answer = server.call("state", json!({}));
    assert_eq!(answer["result"]["isError"], true);
    assert!(text(&answer).contains("No PenguinMesh window"), "{answer}");
    server.end();
    std::fs::remove_dir_all(runtime).unwrap();
}

#[test]
fn of_several_windows_one_is_chosen() {
    let runtime = folder("two");
    window(&runtime, 700, "/work/wing.pmesh.json", |_, _| {
        Ok(json!("wing"))
    });
    window(&runtime, 701, "/work/duct.pmesh.json", |_, _| {
        Ok(json!("duct"))
    });
    let mut server = Server::start(&runtime, &[]);
    let answer = server.call("state", json!({}));
    assert_eq!(answer["result"]["isError"], true);
    let told = text(&answer);
    assert!(
        told.contains("process 700: /work/wing.pmesh.json"),
        "{told}"
    );
    assert!(
        told.contains("process 701: /work/duct.pmesh.json"),
        "{told}"
    );
    assert!(told.contains("--window"), "{told}");
    server.end();

    let mut server = Server::start(&runtime, &["--window", "701"]);
    assert_eq!(text(&server.call("state", json!({}))), "duct");
    server.end();
    let mut server = Server::start(&runtime, &["--window", "9"]);
    let answer = server.call("state", json!({}));
    assert!(text(&answer).contains("process 9"), "{answer}");
    assert!(text(&answer).contains("process 700"), "{answer}");
    server.end();
    std::fs::remove_dir_all(runtime).unwrap();
}

// A tool that takes its time does not hold up the others, and nothing is
// written for a request that was given up.
#[test]
fn tools_are_done_side_by_side_and_can_be_given_up() {
    let runtime = folder("slow");
    let (release, held) = std::sync::mpsc::channel::<()>();
    let held = std::sync::Mutex::new(held);
    // What the window is asked for, and whether the lines were done to
    // their end.
    let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    let finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (record, done) = (asked.clone(), finished.clone());
    window(&runtime, 800, "/work/case.pmesh.json", move |tool, _| {
        record.lock().unwrap().push(tool.to_string());
        if tool == "act" {
            // Until the test lets it go.
            let _ = held.lock().unwrap().recv();
            done.store(true, std::sync::atomic::Ordering::SeqCst);
            return Ok(json!("generated"));
        }
        Ok(json!("quick"))
    });
    let mut server = Server::start(&runtime, &[]);
    let slow =
        json!({ "name": "act", "arguments": { "lines": ["generate-surface 0.2 0.25 0.5"] } });
    server.send(&json!({ "jsonrpc": "2.0", "id": "slow", "method": "tools/call", "params": slow }));
    // Answered while the other is still being done.
    assert_eq!(text(&server.call("state", json!({}))), "quick");
    let params = json!({ "requestId": "slow", "reason": "the user stopped it" });
    server
        .send(&json!({ "jsonrpc": "2.0", "method": "notifications/cancelled", "params": params }));
    assert_eq!(text(&server.call("state", json!({}))), "quick");
    release.send(()).unwrap();
    assert_eq!(text(&server.call("state", json!({}))), "quick");
    assert!(
        server.end().is_empty(),
        "an answer to a request that was given up"
    );
    // 3: giving the call up told the window nothing, and what it was
    // doing went on to its end.
    assert!(finished.load(std::sync::atomic::Ordering::SeqCst));
    let mut asked = asked.lock().unwrap().clone();
    asked.sort();
    assert_eq!(asked, ["act", "state", "state", "state"]);
    std::fs::remove_dir_all(runtime).unwrap();
}
