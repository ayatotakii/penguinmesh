//! The messages of MCP that `pmesh-mcp` reads and writes
//! (`docs/mcp-interface.md`, chapter 3), for the two revisions of the
//! protocol it answers: the one that begins with `initialize`
//! (2025-11-25), and the one in which every request tells its revision
//! (2026-07-28).

use serde_json::{Map, Value, json};

use crate::tools;

/// The revision in which every request tells its revision.
pub const MODERN: &str = "2026-07-28";
/// The revision that begins with `initialize`.
pub const LEGACY: &str = "2025-11-25";

const VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";
const CAPABILITIES_KEY: &str = "io.modelcontextprotocol/clientCapabilities";
const SERVER_KEY: &str = "io.modelcontextprotocol/serverInfo";

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const UNSUPPORTED_VERSION: i64 = -32022;

/// How long a client may keep the list of tools, which never changes
/// while the server runs: a day, in milliseconds.
const LIST_TTL_MS: u64 = 86_400_000;

/// A tool that is called.
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub id: Value,
    /// Whether the request told its revision (2026-07-28).
    pub modern: bool,
    pub name: String,
    pub arguments: Value,
}

/// What to do with a message that was read.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// Nothing is answered.
    Nothing,
    /// Answer with this message.
    Answer(Value),
    /// Do what the tool does, and answer with [`finish`].
    Call(Call),
    /// The request of this id is given up by the client: nothing is to be
    /// written for it any more. The id is given as [`key`] makes it.
    Cancel(String),
}

/// The id of a request as a key to tell requests apart.
pub fn key(id: &Value) -> String {
    id.to_string()
}

fn server() -> Value {
    json!({ "name": "pmesh-mcp", "title": "PenguinMesh", "version": env!("CARGO_PKG_VERSION") })
}

fn error(id: Option<&Value>, code: i64, message: impl Into<String>, data: Option<Value>) -> Value {
    let mut error = json!({ "code": code, "message": message.into() });
    if let Some(data) = data {
        error["data"] = data;
    }
    let mut answer = json!({ "jsonrpc": "2.0", "error": error });
    if let Some(id) = id {
        answer["id"] = id.clone();
    }
    answer
}

/// The result of a request; one that told its revision gets
/// `resultType`.
fn result(id: &Value, modern: bool, mut result: Value) -> Value {
    if modern {
        result["resultType"] = "complete".into();
    }
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

/// Read a message, one line of the input, and tell what to do with it.
pub fn take(line: &str) -> Step {
    let Ok(message) = serde_json::from_str::<Value>(line) else {
        return Step::Answer(error(None, PARSE_ERROR, "Parse error", None));
    };
    let Some(fields) = message.as_object() else {
        return Step::Answer(error(None, INVALID_REQUEST, "Invalid Request", None));
    };
    let Some(method) = fields.get("method").and_then(Value::as_str) else {
        // An answer to something: this server asks nothing.
        if fields.contains_key("result") || fields.contains_key("error") {
            return Step::Nothing;
        }
        return Step::Answer(error(None, INVALID_REQUEST, "Invalid Request", None));
    };
    let empty = Map::new();
    let params = fields
        .get("params")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let Some(id) = fields.get("id") else {
        // A notification: nothing is answered.
        if method == "notifications/cancelled"
            && let Some(id) = params.get("requestId")
        {
            return Step::Cancel(key(id));
        }
        return Step::Nothing;
    };
    if !(id.is_string() || id.is_i64() || id.is_u64()) {
        let why = "Invalid Request: the id must be a string or an integer";
        return Step::Answer(error(None, INVALID_REQUEST, why, None));
    }
    let meta = params.get("_meta").and_then(Value::as_object);
    let version = meta.and_then(|meta| meta.get(VERSION_KEY));
    if method == "initialize" {
        return Step::Answer(result(
            id,
            false,
            json!({
                "protocolVersion": LEGACY,
                "capabilities": { "tools": {} },
                "serverInfo": server(),
                "instructions": tools::INSTRUCTIONS,
            }),
        ));
    }
    let modern = version.is_some();
    if let Some(version) = version {
        if version.as_str() != Some(MODERN) {
            let data = json!({ "supported": [MODERN, LEGACY], "requested": version });
            let why = "Unsupported protocol version";
            return Step::Answer(error(Some(id), UNSUPPORTED_VERSION, why, Some(data)));
        }
        if !meta.is_some_and(|meta| meta.get(CAPABILITIES_KEY).is_some_and(Value::is_object)) {
            let why = format!("Invalid params: `_meta` must carry {CAPABILITIES_KEY}");
            return Step::Answer(error(Some(id), INVALID_PARAMS, why, None));
        }
    }
    let answer = match (method, modern) {
        ("server/discover", true) => result(
            id,
            true,
            json!({
                "supportedVersions": [MODERN, LEGACY],
                "capabilities": { "tools": {} },
                "_meta": { SERVER_KEY: server() },
                "instructions": tools::INSTRUCTIONS,
                "ttlMs": LIST_TTL_MS,
                "cacheScope": "public",
            }),
        ),
        ("server/discover", false) => {
            let why = format!("Invalid params: `_meta` must carry {VERSION_KEY}");
            error(Some(id), INVALID_PARAMS, why, None)
        }
        // Gone from the revision in which requests tell theirs.
        ("ping", false) => result(id, false, json!({})),
        ("tools/list", _) => {
            if params.get("cursor").is_some_and(|cursor| !cursor.is_null()) {
                error(Some(id), INVALID_PARAMS, "Invalid cursor", None)
            } else if modern {
                let list = json!({
                    "tools": tools::listed(),
                    "ttlMs": LIST_TTL_MS,
                    "cacheScope": "public",
                });
                result(id, true, list)
            } else {
                result(id, false, json!({ "tools": tools::listed() }))
            }
        }
        ("tools/call", _) => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                let why = "Invalid params: the name of the tool is missing";
                return Step::Answer(error(Some(id), INVALID_PARAMS, why, None));
            };
            let Some(schema) = tools::schema(name) else {
                let why = format!("Unknown tool: {name}");
                return Step::Answer(error(Some(id), INVALID_PARAMS, why, None));
            };
            let arguments = match params.get("arguments") {
                None | Some(Value::Null) => json!({}),
                Some(arguments) => arguments.clone(),
            };
            if let Err(why) = tools::check(&arguments, &schema, "arguments") {
                let why = format!("Invalid params: {why}");
                return Step::Answer(error(Some(id), INVALID_PARAMS, why, None));
            }
            return Step::Call(Call {
                id: id.clone(),
                modern,
                name: name.to_string(),
                arguments,
            });
        }
        _ => {
            let why = format!("Method not found: {method}");
            error(Some(id), METHOD_NOT_FOUND, why, None)
        }
    };
    Step::Answer(answer)
}

/// The answer to a tool that was called: what the window gave, or why it
/// could not be done, which is a result too, marked as an error (3).
///
/// What the window gives is put into the answer as text, JSON on one
/// line for all that is not a text already. A picture, which the window gives as PNG
/// in base64 under `png`, is put beside it as an image.
pub fn finish(call: &Call, outcome: Result<Value, String>) -> Value {
    let text = |text: String| json!({ "type": "text", "text": text });
    let content = match outcome {
        Ok(mut value) => {
            let picture = value
                .as_object_mut()
                .and_then(|fields| fields.remove("png"))
                .and_then(|png| png.as_str().map(str::to_string));
            let words = match &value {
                Value::String(words) => words.clone(),
                other => other.to_string(),
            };
            let mut content = vec![text(words)];
            if let Some(data) = picture {
                content.push(json!({ "type": "image", "data": data, "mimeType": "image/png" }));
            }
            json!({ "content": content, "isError": false })
        }
        Err(why) => json!({ "content": [text(why)], "isError": true }),
    };
    result(&call.id, call.modern, content)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answer(line: &Value) -> Value {
        match take(&line.to_string()) {
            Step::Answer(answer) => answer,
            other => panic!("{other:?}"),
        }
    }

    fn modern(id: u64, method: &str, mut params: Value) -> Value {
        params["_meta"] = json!({
            VERSION_KEY: MODERN,
            CAPABILITIES_KEY: {},
            "io.modelcontextprotocol/clientInfo": { "name": "test", "version": "1" },
        });
        json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })
    }

    // 3: a client that begins with `initialize` is answered as 2025-11-25
    // has it.
    #[test]
    fn a_client_that_begins_with_initialize_is_answered() {
        let hello = json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "test", "version": "1" },
            },
        });
        let got = answer(&hello);
        assert_eq!(got["id"], 1);
        assert_eq!(got["result"]["protocolVersion"], LEGACY);
        assert_eq!(got["result"]["capabilities"], json!({ "tools": {} }));
        assert_eq!(got["result"]["serverInfo"]["name"], "pmesh-mcp");
        assert!(got["result"].get("resultType").is_none());
        // A client of an older revision is told the one this server has.
        let mut older = hello.clone();
        older["params"]["protocolVersion"] = "2024-11-05".into();
        assert_eq!(answer(&older)["result"]["protocolVersion"], LEGACY);

        let initialized = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        assert_eq!(take(&initialized.to_string()), Step::Nothing);
        let ping = json!({ "jsonrpc": "2.0", "id": "p", "method": "ping" });
        assert_eq!(
            answer(&ping),
            json!({ "jsonrpc": "2.0", "id": "p", "result": {} })
        );

        let list = answer(&json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }));
        let listed = list["result"]["tools"].as_array().unwrap();
        assert_eq!(listed.len(), tools::names().len());
        assert!(list["result"].get("ttlMs").is_none());
        assert!(list["result"].get("resultType").is_none());
    }

    // 3: a client that tells its revision with every request is answered
    // as 2026-07-28 has it.
    #[test]
    fn a_client_that_tells_its_revision_is_answered() {
        let got = answer(&modern(1, "server/discover", json!({})));
        let found = &got["result"];
        assert_eq!(found["resultType"], "complete");
        assert_eq!(found["supportedVersions"], json!([MODERN, LEGACY]));
        assert_eq!(found["capabilities"], json!({ "tools": {} }));
        assert_eq!(found["_meta"][SERVER_KEY]["name"], "pmesh-mcp");
        assert_eq!(found["cacheScope"], "public");
        assert!(found["ttlMs"].is_u64());

        let list = answer(&modern(2, "tools/list", json!({})));
        assert_eq!(list["result"]["resultType"], "complete");
        assert_eq!(list["result"]["cacheScope"], "public");
        assert!(list["result"]["ttlMs"].is_u64());
        assert_eq!(list["result"]["tools"][0]["name"], "state");
        assert_eq!(
            answer(&modern(3, "tools/list", json!({ "cursor": "x" })))["error"]["code"],
            INVALID_PARAMS
        );

        // A revision this server does not have: told which it has.
        let mut other = modern(4, "tools/list", json!({}));
        other["params"]["_meta"][VERSION_KEY] = "1900-01-01".into();
        let refused = answer(&other);
        assert_eq!(refused["error"]["code"], UNSUPPORTED_VERSION);
        assert_eq!(
            refused["error"]["data"]["supported"],
            json!([MODERN, LEGACY])
        );
        assert_eq!(refused["error"]["data"]["requested"], "1900-01-01");
        // What a request must carry is missing.
        let mut bare = modern(5, "tools/list", json!({}));
        bare["params"]["_meta"]
            .as_object_mut()
            .unwrap()
            .remove(CAPABILITIES_KEY);
        assert_eq!(answer(&bare)["error"]["code"], INVALID_PARAMS);
        // `ping` is gone from this revision.
        assert_eq!(
            answer(&modern(6, "ping", json!({})))["error"]["code"],
            METHOD_NOT_FOUND
        );
        // Asked without a revision, as a client of the older one would not.
        let plain = json!({ "jsonrpc": "2.0", "id": 7, "method": "server/discover" });
        assert_eq!(answer(&plain)["error"]["code"], INVALID_PARAMS);
    }

    #[test]
    fn a_call_is_checked_before_it_is_done() {
        let call = |arguments: Value| {
            let params = json!({ "name": "query", "arguments": arguments });
            json!({ "jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": params })
        };
        let step = take(&call(json!({ "what": "ridges" })).to_string());
        let Step::Call(found) = step else {
            panic!("{step:?}")
        };
        assert_eq!((found.name.as_str(), found.modern), ("query", false));
        assert_eq!(found.arguments, json!({ "what": "ridges" }));
        assert_eq!(found.id, 9);
        let wrong = answer(&call(json!({ "what": "rivers" })));
        assert_eq!(wrong["error"]["code"], INVALID_PARAMS);
        let params = json!({ "name": "fly" });
        let unknown =
            json!({ "jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": params });
        let unknown = answer(&unknown);
        assert_eq!(unknown["error"]["code"], INVALID_PARAMS);
        assert_eq!(unknown["error"]["message"], "Unknown tool: fly");
        // Without arguments, a tool that needs none is called.
        let params = json!({ "name": "state" });
        let bare = modern(3, "tools/call", params);
        let Step::Call(found) = take(&bare.to_string()) else {
            panic!()
        };
        assert!(found.modern);
        assert_eq!(found.arguments, json!({}));
    }

    #[test]
    fn what_a_tool_gives_is_text_and_a_picture() {
        let call = |modern| Call {
            id: json!("a"),
            modern,
            name: "screenshot".into(),
            arguments: json!({}),
        };
        let done = finish(&call(true), Ok(json!({ "width": 4, "png": "QUJD" })));
        let result = &done["result"];
        assert_eq!(done["id"], "a");
        assert_eq!(result["resultType"], "complete");
        assert_eq!(result["isError"], false);
        assert_eq!(result["content"][0]["type"], "text");
        let text: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(text, json!({ "width": 4 }));
        let picture = json!({ "type": "image", "data": "QUJD", "mimeType": "image/png" });
        assert_eq!(result["content"][1], picture);
        // What could not be done is a result too.
        let failed = finish(&call(false), Err("ridge 99 does not exist".into()));
        assert_eq!(failed["result"]["isError"], true);
        assert_eq!(
            failed["result"]["content"][0]["text"],
            "ridge 99 does not exist"
        );
        assert!(failed["result"].get("resultType").is_none());
        // A text is given as it is.
        let words = finish(&call(false), Ok(json!("done")));
        assert_eq!(words["result"]["content"][0]["text"], "done");
    }

    #[test]
    fn what_is_not_a_request_is_told_or_passed_over() {
        assert_eq!(answer_of("{ not json")["error"]["code"], PARSE_ERROR);
        assert_eq!(answer_of("[1, 2]")["error"]["code"], INVALID_REQUEST);
        assert_eq!(
            answer_of("{\"jsonrpc\":\"2.0\"}")["error"]["code"],
            INVALID_REQUEST
        );
        let null_id = json!({ "jsonrpc": "2.0", "id": null, "method": "ping" });
        assert_eq!(answer(&null_id)["error"]["code"], INVALID_REQUEST);
        let unknown = json!({ "jsonrpc": "2.0", "id": 1, "method": "resources/list" });
        assert_eq!(answer(&unknown)["error"]["code"], METHOD_NOT_FOUND);
        // An answer, and a notification this server has no use for.
        let reply = json!({ "jsonrpc": "2.0", "id": 1, "result": {} });
        assert_eq!(take(&reply.to_string()), Step::Nothing);
        let note = json!({ "jsonrpc": "2.0", "method": "notifications/progress" });
        assert_eq!(take(&note.to_string()), Step::Nothing);
        // A request that is given up.
        let params = json!({ "requestId": 9, "reason": "the user stopped it" });
        let cancel =
            json!({ "jsonrpc": "2.0", "method": "notifications/cancelled", "params": params });
        assert_eq!(take(&cancel.to_string()), Step::Cancel(key(&json!(9))));
    }

    fn answer_of(line: &str) -> Value {
        match take(line) {
            Step::Answer(answer) => answer,
            other => panic!("{other:?}"),
        }
    }
}
