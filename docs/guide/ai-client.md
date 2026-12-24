# Working on the window with an AI client (MCP)

An AI client that speaks the [Model Context Protocol](https://modelcontextprotocol.io) can work on the window you have open: it sees what you see, reads the numbers of the project, and changes the project, while you watch and take over at any time.

1. Tell the client to start `pmesh-mcp` as an MCP server over standard input and output. In Claude Code:

   ```
   claude mcp add penguinmesh -- pmesh-mcp
   ```

   This takes `pmesh-mcp` from your `PATH`; give its whole path if it is elsewhere. On macOS it is in `/Applications/PenguinMesh.app/Contents/MacOS`.

2. In the window, switch on the **AI** button at the right end of the top bar, or start the window with it on:

   ```
   pmesh-gui --mcp case.pmesh.json
   ```

The button shows *AI: on* while the window listens, and *AI: working…* while a line of `act` is being done. The tools the client gets:

| Tool | What it does |
|---|---|
| `state` | The state of the window in brief: the project, the step shown, whether the meshes are there and up to date, what is selected, the messages shown |
| `query` | The values of the parts, ridges, grid points on the ridges, patches, layers, meshes or borders, as `pmesh ... --json` prints them, with the places of the worst element and of what is wrong (folds, elements turned inside out) |
| `screenshot` | A picture of the window, or of the 3D view alone |
| `pick` | What is at a pixel of that picture, or at several pixels at once: the part, the patch, the position, the point, the mesh edge and the ridge there |
| `show` | Changes what is looked at: the step, the selection, the camera, what is drawn, the eyes of patches and layers, the plane the volume mesh or the layers are cut open at, the opacity of the cells, and the planes the view of the parts is cut at |
| `actions` | Lists the lines `act` takes |
| `act` | Does actions on the project, one line each, in the words of the log of the session (`segment-size 0.04`, `ridge-segments 3,4 12`, `generate-surface 0.2 0.25 0.5`) |
| `line` | Finds the points for a new ridge, as the **Draw** and **Extend** tools do: a path through given points or positions, or the line through a mesh edge. `act` with `add-ridge` makes them a ridge |
| `geometry` | The surface of all parts in numbers, points and triangles, all of it or what lies in a box or belongs to a part, for finding by computation where a ridge should run. A long answer is for a program of the AI client to ask for and read |
| `stop` | Stops the surface mesh or the volume mesh being generated, as **Cancel** in the window does |

- Every line `act` does is a step you can undo, and is written to the log of the session, after a comment that it came over the AI connection. Generating a mesh is waited for; **Cancel** in the window or the tool `stop` stops it. A client that gives up waiting for an answer does not stop it: the mesh is generated to its end, and the client can look at it afterwards.
- The client cannot open, save or export files: that stays with you.
- The window listens on this computer only (127.0.0.1), on a port the system chooses, and takes a connection only with a token it makes anew every time the connection is switched on. The port and the token are written to a file that only you can read (`$XDG_RUNTIME_DIR/penguinmesh/`), where `pmesh-mcp` finds them. The file goes when the connection is switched off or the window is closed.
- With more than one window listening, start the server for one of them: `pmesh-mcp --window PID`, with the number of the process of the window.

`pmesh-mcp` answers the revisions 2025-11-25 and 2026-07-28 of the protocol. What is exchanged is laid down in [docs/mcp-interface.md](../mcp-interface.md) (in Japanese).
