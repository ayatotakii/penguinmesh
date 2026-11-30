//! The tools the window offers (`docs/mcp-interface.md`, chapter 4): their
//! names, what they take, and what an AI client is told about them.

use serde_json::{Value, json};

/// The lines `act` does not take: what they do is for the person at the
/// window to do (4.7).
pub const REFUSED: [&str; 5] = [
    "open",
    "save",
    "export-surface",
    "export-volume",
    "export-part",
];

/// What a client is told about the server as a whole.
pub const INSTRUCTIONS: &str = "\
PenguinMesh is a mesh generator; these tools work on the window of it that the user has open, \
on the project as it is there, saved or not. Begin with `state`. `screenshot` shows what the \
user sees; `pick` tells what is at a pixel of that picture. `query` gives the numbers. \
`actions` lists what `act` can do; every line `act` does is one step the user can undo, and is \
written to the log of the session. `line` finds the points for a new ridge, as the tools the \
user draws ridges with do. `geometry` gives the surface itself in numbers, points and \
triangles: where a ridge should run is often found better by computing on them than by \
reading a picture, and the points found go to `line` or to `act` as `add-ridge`. For the \
whole surface, have a program of yours call `geometry` and compute, rather than reading the \
numbers yourself. `show` changes only what is looked at. `stop` stops a mesh being generated, \
as the Cancel button of the window does; giving up a call does not stop it. Saving, exporting and \
opening files are left to the user. Ridges are told by their numbers, parts by their position in \
the list of parts, points by their index in the surface of all parts, and patches as \
PART:TRIANGLE, a part and a triangle of its own surface that lies in the patch.";

const AREA: &str = "`window` for the whole window (default), `view` for the 3D view alone.";
const MAX_WIDTH: &str = "Scale the picture down to this width in pixels if it is wider.";

/// The tools, in the order they are listed: for each its name, title,
/// description, the schema of its arguments, and whether it leaves the
/// project as it is.
fn table() -> Vec<(&'static str, &'static str, &'static str, Value, bool)> {
    let object = |properties: Value, required: Value| {
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        })
    };
    vec![
        (
            "state",
            "State of the window",
            "The state of the open window in brief: the project file, the step shown, how many \
             parts, ridges and patches there are, whether the surface mesh, the layers and the \
             volume mesh are there, out of date or being made (with their counts and whether \
             their required properties hold), what is selected, the errors and warnings shown, \
             and how many steps can be undone and done again.",
            object(json!({}), json!([])),
            true,
        ),
        (
            "query",
            "Numbers of the project",
            "The values of one kind of thing in the project, as `pmesh ... --json` prints them: \
             `parts` (pmesh project list), `ridges` and `patches` (pmesh ridges: corners, \
             ridges with their layers, patches with their keys PART:TRIANGLE), `points` (pmesh \
             points: into how many segments every ridge is divided, whether by a rule of its \
             own, and the shortest and longest of them), `layers` (pmesh \
             layers: the layers of the volume mesh and why they cannot be made as set), \
             `surface-mesh` and `volume-mesh` (the measurements of the generated meshes), \
             `borders` (pmesh project borders: the open borders of the surface). The \
             measurements of the meshes and the defects of the layers come with `places`: \
             positions of the worst element and of the first ten of what is counted (folds, \
             faces that cut each other, elements turned inside out). Give one to `show` as \
             view.target to look at it.",
            object(
                json!({
                    "what": {
                        "type": "string",
                        "enum": ["parts", "ridges", "points", "patches", "layers", "surface-mesh", "volume-mesh", "borders"],
                    },
                    "ids": {
                        "type": "array",
                        "items": { "type": "integer" },
                        "description": "For `ridges` and `points`, the numbers of the ridges wanted; for \
                                        `parts`, their positions; for `patches`, their numbers. \
                                        All of them if left out.",
                    },
                }),
                json!(["what"]),
            ),
            true,
        ),
        (
            "screenshot",
            "Picture of the window",
            "A PNG picture of the window as the user sees it, with a text that tells its size in \
             pixels, where the 3D view lies in it, the camera and the step shown. Hidden parts \
             are not in it, and what is cut open is cut open.",
            object(
                json!({
                    "area": { "type": "string", "enum": ["window", "view"], "description": AREA },
                    "max_width": { "type": "integer", "minimum": 64, "description": MAX_WIDTH },
                }),
                json!([]),
            ),
            true,
        ),
        (
            "pick",
            "What is at a pixel",
            "What is seen at a pixel of a picture that `screenshot` gave: the part, the patch \
             (number and key), the triangle, the position on the surface, the point and the \
             mesh edge near it that Knife and Extend take there (the edge as its two points, \
             the nearer one first), and the ridge that a click there selects: in the Ridges \
             step any ridge, in the Volume step one of the ridges drawn for their fans, in \
             place of the layers and the patch. Give `x` and `y`, or `positions` \
             for several pixels at once, which are answered in their order under `at`: the \
             positions found along a line in the picture can be given to `line` as `through`. \
             Give `area` and `max_width` as they were given to `screenshot`.",
            object(
                json!({
                    "x": { "type": "number", "description": "Pixels from the left edge of the picture." },
                    "y": { "type": "number", "description": "Pixels from the top edge of the picture." },
                    "positions": {
                        "type": "array",
                        "minItems": 1,
                        "items": { "type": "array", "items": { "type": "number" } },
                        "description": "Several pixels, as [[x, y], ...], in place of `x` and `y`.",
                    },
                    "area": { "type": "string", "enum": ["window", "view"], "description": AREA },
                    "max_width": { "type": "integer", "minimum": 64, "description": MAX_WIDTH },
                }),
                json!([]),
            ),
            true,
        ),
        (
            "show",
            "Change what is looked at",
            "Change what the window shows, without changing the project: the step, what is \
             selected, the camera, what is drawn, and where meshes are cut open for looking \
             inside. Nothing of it is a step to undo. Use it to point the user at what you are \
             talking about, and to look inside a volume mesh: in the Volume step the surface \
             mesh is drawn whole in front of the volume mesh while its eye is open \
             (display.surface_mesh, or the eyes of single patches). Only what is given is \
             changed.",
            object(
                json!({
                    "step": { "type": "string", "enum": ["geometry", "ridges", "surface", "volume"] },
                    "select": {
                        "type": "object",
                        "description": "One of {\"ridges\": [numbers]}, {\"part\": position}, \
                                        {\"patches\": [\"PART:TRIANGLE\", ...]}, \
                                        {\"fan_ridges\": [numbers]} (ridges selected in the \
                                        Volume step to set their fans, in place of the \
                                        patches), or {} for nothing.",
                        "properties": {
                            "ridges": { "type": "array", "items": { "type": "integer" } },
                            "part": { "type": "integer" },
                            "patches": { "type": "array", "items": { "type": "string" } },
                            "fan_ridges": { "type": "array", "items": { "type": "integer" } },
                        },
                        "additionalProperties": false,
                    },
                    "view": {
                        "type": "object",
                        "description": "{\"fit\": true} turns to what is selected, else to \
                                        everything shown, and keeps the direction; \
                                        {\"from\": [x, y, z]} looks from that direction at what \
                                        it looks at now; {\"eye\": [x, y, z], \"target\": [x, y, \
                                        z]} puts the camera there. `fit` may be given with \
                                        `from`. The z axis is up, or the direction `up` if it \
                                        is given, with any of these or alone.",
                        "properties": {
                            "fit": { "type": "boolean" },
                            "from": { "type": "array", "items": { "type": "number" } },
                            "up": { "type": "array", "items": { "type": "number" } },
                            "eye": { "type": "array", "items": { "type": "number" } },
                            "target": { "type": "array", "items": { "type": "number" } },
                        },
                        "additionalProperties": false,
                    },
                    "display": {
                        "type": "object",
                        "description": "What is drawn, by the names `state` lists under \
                                        `display`, each true or false, such as \
                                        {\"surface_mesh\": true, \"triangle_edges\": false}. \
                                        `fewer_layers` marks the places where fewer layers \
                                        were made along ridges than set, on the surface mesh, \
                                        and turns the view to them.",
                    },
                    "surface_mesh_patches": {
                        "type": "object",
                        "description": "The eyes of patches in the surface mesh: \
                                        {\"patches\": [\"PART:TRIANGLE\", ...], \"shown\": \
                                        false} leaves their faces out of the picture.",
                        "properties": {
                            "patches": { "type": "array", "items": { "type": "string" } },
                            "shown": { "type": "boolean" },
                        },
                        "required": ["patches", "shown"],
                        "additionalProperties": false,
                    },
                    "layers": {
                        "type": "object",
                        "description": "How the layers of the volume mesh on a part are shown, \
                                        where the volume mesh is not: {\"part\": position, \
                                        \"shown\": true, \"cut_open\": false}. The plane of \
                                        `clip` is theirs after it.",
                        "properties": {
                            "part": { "type": "integer" },
                            "shown": { "type": "boolean" },
                            "cut_open": { "type": "boolean" },
                        },
                        "required": ["part"],
                        "additionalProperties": false,
                    },
                    "clip": {
                        "type": "object",
                        "description": "The plane that the volume mesh, or the layers of a \
                                        part, are cut open at in the Volume step: \
                                        {\"normal\": [x, y, z], \"point\": [x, y, z]}. What \
                                        lies on the side the normal points to is taken away; \
                                        the plane passes through the point. `plane_in_view` \
                                        draws the plane with its handle or not. `state` tells \
                                        the plane as it is (window.clip).",
                        "properties": {
                            "normal": { "type": "array", "items": { "type": "number" } },
                            "point": { "type": "array", "items": { "type": "number" } },
                            "plane_in_view": { "type": "boolean" },
                        },
                        "additionalProperties": false,
                    },
                    "cell_opacity": {
                        "type": "number",
                        "description": "How much the cells of the volume mesh and of the layers \
                                        hide what lies behind them, from 0.05 to 1 (everything).",
                    },
                    "view_cuts": {
                        "type": "object",
                        "description": "Geometry step: cut the view of the parts at planes \
                                        across axes, as {\"x\": {\"at\": 0.1, \"keep\": \
                                        \"above\"}, \"y\": null}; null takes a plane away. \
                                        The parts stay whole: the action `cut` cuts them.",
                    },
                }),
                json!([]),
            ),
            true,
        ),
        (
            "actions",
            "What act can do",
            "The lines `act` takes: for each kind of action its name, what follows the name, \
             what it does, and an example.",
            object(json!({}), json!([])),
            true,
        ),
        (
            "act",
            "Change the project",
            "Do actions on the project in the window, one line each, in their order (`actions` \
             lists them). Every line is one step the user can undo. Generating a mesh, or \
             improving it, is waited for. Stops at the first line that cannot be done, leaving the lines before it done, \
             and tells which line and why; if a line cannot be read, none is done. The answer \
             gives for every line what the window noted of it, such as the measurements of a \
             generated mesh. Lines that open, save or export files are not taken.",
            object(
                json!({
                    "lines": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1,
                        "description": "Lines such as \"segment-size 0.04\" or \
                                        \"ridge-segments 3,4 12\".",
                    },
                }),
                json!(["lines"]),
            ),
            false,
        ),
        (
            "line",
            "Points for a new ridge",
            "The points a new ridge would run through, along mesh edges, found as the Draw and \
             Extend tools of the Ridges step find them; nothing is changed. Give either \
             `through` or `along`. The answer has the points, and under `act` the line that \
             makes them a ridge when given to the tool `act`.",
            object(
                json!({
                    "through": {
                        "type": "array",
                        "minItems": 2,
                        "description": "Places to pass, in order (Draw): each the index of a \
                                        point, or a position [x, y, z], which is taken to the \
                                        nearest point of the surface. Places are joined by \
                                        paths along mesh edges.",
                    },
                    "shortest": {
                        "type": "boolean",
                        "description": "With `through`. false (default): edges where the \
                                        surface folds count shorter, so that the path between \
                                        two points on a crease follows the crease. true: the \
                                        shortest path, whatever the creases.",
                    },
                    "part": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "With `through`: take positions to the points of this \
                                        part only.",
                    },
                    "along": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "minItems": 2,
                        "description": "The two points of one mesh edge (Extend), as `pick` \
                                        gives them under `edge`: the line runs on from the edge \
                                        both ways, along the edge that turns least, until it \
                                        meets a ridge or itself, or turns by more than the \
                                        corner angle.",
                    },
                    "straight": {
                        "type": "boolean",
                        "description": "With `along`. false (default): the line keeps to the \
                                        creases it meets. true: it goes as straight as the \
                                        edges allow.",
                    },
                }),
                json!([]),
            ),
            true,
        ),
        (
            "geometry",
            "The surface in numbers",
            "The surface of all parts itself: its points, as [index, x, y, z], and its \
             triangles, as [point, point, point, part, patch], for finding by computation \
             where a ridge should run (the outermost point of every section of a blade, the \
             points on a circle, ...). The points are numbered as `line` (`through`), the \
             action `add-ridge` and `pick` number them. Without arguments, all of it; `box` \
             and `part` narrow it. More points than `max_points` (2000 unless given) are \
             refused, with their number: a long answer is for a program, not for you to \
             read. To compute on the whole surface, let a program of yours ask for it with \
             `max_points` raised: it runs `pmesh-mcp`, writes one line {\"jsonrpc\": \
             \"2.0\", \"id\": 1, \"method\": \"tools/call\", \"params\": {\"name\": \
             \"geometry\", \"arguments\": {\"max_points\": 100000000}}} to its standard \
             input, and reads one line back, whose result.content[0].text is this answer \
             as JSON. The project is not changed.",
            object(
                json!({
                    "box": {
                        "type": "object",
                        "description": "{\"min\": [x, y, z], \"max\": [x, y, z]}: the points in \
                                        this box only, and the triangles with all three \
                                        corners in it.",
                        "properties": {
                            "min": { "type": "array", "items": { "type": "number" } },
                            "max": { "type": "array", "items": { "type": "number" } },
                        },
                        "required": ["min", "max"],
                        "additionalProperties": false,
                    },
                    "part": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "The points and triangles of this part only.",
                    },
                    "max_points": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "The most points the answer may hold (2000 unless \
                                        given). Raise it only from a program that reads \
                                        the answer.",
                    },
                }),
                json!([]),
            ),
            true,
        ),
        (
            "stop",
            "Stop generating",
            "Stop the surface mesh or the volume mesh being generated in the window, or the \
             volume mesh being improved again, as its Cancel button does, whoever began it. \
             The meshes stay as they were before the generating began, and `act` lines that waited for it answer that generating was \
             cancelled in the window. Giving up a call (notifications/cancelled) does not stop \
             what the window generates; this does. Tells under `stopped` what was stopped; \
             when nothing is being generated, nothing is done. The layers of the volume mesh, \
             made again in the background, are not stopped.",
            object(json!({}), json!([])),
            false,
        ),
    ]
}

/// The names of the tools, in the order they are listed.
pub fn names() -> Vec<&'static str> {
    table().into_iter().map(|tool| tool.0).collect()
}

/// Whether a tool leaves the project as it is.
pub fn reads_only(name: &str) -> bool {
    table().into_iter().any(|tool| tool.0 == name && tool.4)
}

/// The tools as `tools/list` gives them.
pub fn listed() -> Vec<Value> {
    table()
        .into_iter()
        .map(|(name, title, description, schema, reads_only)| {
            // What `act` does can be undone, `stop` leaves the project as
            // it is, and both reach nothing but the window.
            let annotations = if reads_only {
                json!({ "readOnlyHint": true, "openWorldHint": false })
            } else {
                json!({ "readOnlyHint": false, "destructiveHint": false, "openWorldHint": false })
            };
            json!({
                "name": name,
                "title": title,
                "description": description,
                "inputSchema": schema,
                "annotations": annotations,
            })
        })
        .collect()
}

/// The schema of the arguments of a tool, if there is such a tool.
pub fn schema(name: &str) -> Option<Value> {
    table()
        .into_iter()
        .find(|tool| tool.0 == name)
        .map(|tool| tool.3)
}

/// Whether `value` is as `schema` says, for the few words of JSON Schema
/// the tools use: `type`, `properties`, `required`, `additionalProperties:
/// false`, `items`, `enum`, `minimum` and `minItems`. Tells what is wrong,
/// at `at`.
pub fn check(value: &Value, schema: &Value, at: &str) -> Result<(), String> {
    let is = match schema.get("type").and_then(Value::as_str) {
        Some("object") => value.is_object(),
        Some("array") => value.is_array(),
        Some("string") => value.is_string(),
        Some("boolean") => value.is_boolean(),
        Some("number") => value.is_number(),
        Some("integer") => value.is_i64() || value.is_u64(),
        _ => true,
    };
    if !is {
        let wanted = schema["type"].as_str().unwrap_or_default();
        return Err(format!("{at} must be of type {wanted}"));
    }
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array)
        && !allowed.contains(value)
    {
        let allowed: Vec<String> = allowed.iter().map(Value::to_string).collect();
        return Err(format!("{at} must be one of {}", allowed.join(", ")));
    }
    if let (Some(least), Some(number)) = (
        schema.get("minimum").and_then(Value::as_f64),
        value.as_f64(),
    ) && number < least
    {
        return Err(format!("{at} must be {least} at least"));
    }
    if let Some(items) = value.as_array() {
        let least = schema.get("minItems").and_then(Value::as_u64).unwrap_or(0);
        if (items.len() as u64) < least {
            return Err(format!("{at} must have {least} items at least"));
        }
        if let Some(each) = schema.get("items") {
            for (k, item) in items.iter().enumerate() {
                check(item, each, &format!("{at}[{k}]"))?;
            }
        }
    }
    if let Some(fields) = value.as_object() {
        let known = schema.get("properties").and_then(Value::as_object);
        for name in schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if !fields.contains_key(name) {
                return Err(format!("{at} must have `{name}`"));
            }
        }
        for (name, field) in fields {
            match known.and_then(|known| known.get(name)) {
                Some(schema) => check(field, schema, &format!("{at}.{name}"))?,
                None if schema.get("additionalProperties") == Some(&Value::Bool(false)) => {
                    return Err(format!("{at} has no `{name}`"));
                }
                None => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tools_are_listed_with_what_they_take() {
        assert_eq!(
            names(),
            [
                "state",
                "query",
                "screenshot",
                "pick",
                "show",
                "actions",
                "act",
                "line",
                "geometry",
                "stop"
            ]
        );
        for tool in listed() {
            assert_eq!(tool["inputSchema"]["type"], "object");
            // 4: `act` changes the project, `stop` what is being
            // generated; neither destroys what cannot be had again.
            let changes = tool["name"] == "act" || tool["name"] == "stop";
            assert_eq!(tool["annotations"]["readOnlyHint"], !changes);
            if changes {
                assert_eq!(tool["annotations"]["destructiveHint"], false);
            }
            assert_eq!(tool["annotations"]["openWorldHint"], false);
            assert_eq!(reads_only(tool["name"].as_str().unwrap()), !changes);
        }
        assert!(schema("fly").is_none());
    }

    #[test]
    fn arguments_are_checked_against_the_schema() {
        let query = schema("query").unwrap();
        assert!(
            check(
                &json!({ "what": "ridges", "ids": [3, 4] }),
                &query,
                "arguments"
            )
            .is_ok()
        );
        let wrong = [
            (json!({}), "must have `what`"),
            (json!({ "what": "rivers" }), "must be one of"),
            (
                json!({ "what": "ridges", "ids": [3.5] }),
                "arguments.ids[0] must be of type integer",
            ),
            (json!({ "what": "ridges", "all": true }), "has no `all`"),
            (json!([1]), "must be of type object"),
        ];
        for (arguments, why) in wrong {
            let error = check(&arguments, &query, "arguments").unwrap_err();
            assert!(error.contains(why), "{error}");
        }
        let act = schema("act").unwrap();
        assert!(check(&json!({ "lines": [] }), &act, "arguments").is_err());
        assert!(check(&json!({ "lines": ["undo"] }), &act, "arguments").is_ok());
        let shot = schema("screenshot").unwrap();
        assert!(check(&json!({ "max_width": 10 }), &shot, "arguments").is_err());
        assert!(
            check(
                &json!({ "area": "view", "max_width": 800 }),
                &shot,
                "arguments"
            )
            .is_ok()
        );
    }
}
