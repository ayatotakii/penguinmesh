# PenguinMesh

A next-generation mesh generator for the AI era, written in Rust. It generates unstructured meshes for numerical simulation.

PenguinMesh aims to be easy to use and to produce high-quality meshes. Every feature is available from the command line, and the results of every command can be printed as JSON, so people and AI agents can use it in the same way.

![The PenguinMesh window at work on a penguin: the STL file is imported, a ridge is drawn around a flipper, and the surface mesh, the layers and the volume mesh are generated and cut open](docs/images/penguin-window.gif)

*From an STL file of a penguin to a volume mesh, in the PenguinMesh window.*

**[Website](https://ayatotakii.github.io/penguinmesh/)** · **[Try it in your browser](https://ayatotakii.github.io/penguinmesh/app/)**

## Download

The links below always give the latest release. Earlier releases are on the [Releases](https://github.com/ayatotakii/penguinmesh/releases) page.

| System | Installer | Archive |
|---|---|---|
| Windows (x86-64) | [`.msi`](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-windows-x64.msi) | [`.zip`](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-windows-x64.zip) |
| macOS (Apple silicon) | [`.dmg`](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-macos-arm64.dmg) | [`.tar.gz`](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-macos-arm64.tar.gz) |
| macOS (Intel) | [`.dmg`](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-macos-x64.dmg) | [`.tar.gz`](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-macos-x64.tar.gz) |
| Linux (x86-64) | [AppImage](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-linux-x64.AppImage) (GUI only), [`.deb`](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-linux-x64.deb) (Debian, Ubuntu), [`.rpm`](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-linux-x64.rpm) (Fedora, openSUSE) | [`.tar.gz`](https://github.com/ayatotakii/penguinmesh/releases/latest/download/penguinmesh-linux-x64.tar.gz) |

## Features

- **Surfaces.** Reads `.stl`, `.obj`, `.vtk` and `.vtp` files and reports their defects: holes, non-manifold edges, inconsistent orientation.
- **Ridges.** Detects the feature lines of a surface, or takes lines drawn by hand, and keeps them as mesh edges, divided as you specify.
- **Surface mesh.** Triangles, structured grids of quadrilaterals, or mostly quadrilaterals (quad-dominant), chosen patch by patch. Layers of thin quadrilaterals can be added along ridges.
- **Volume mesh.** Tetrahedra that fill the inside without changing the surface mesh; layers of prisms and hexahedra on the surface; and, optionally, cubes of several sizes inside, joined to each other and to the rest so that all cells meet face to face (no hanging nodes).
- **Three ways to use it.** A command line (`pmesh`), a 3D window (`pmesh-gui`), and an MCP server (`pmesh-mcp`) that lets an AI client operate the window you have open. What the window does, the command line does too.

## Build from source

Install [Rust](https://www.rust-lang.org/tools/install) (tested with Rust 1.100), then:

```
cargo build --release
```

The executables are `target/release/pmesh` (command line), `target/release/pmesh-gui` (window) and `target/release/pmesh-mcp` (the MCP server through which an AI client operates the window). The examples below assume that the programs are on your `PATH`.

The tests run on Linux, Windows and macOS. The window needs a graphics driver that supports Vulkan or OpenGL, and on Linux also X11 or Wayland; the command line needs neither.

The tests mesh whole shapes, so they take a few minutes:

```
cargo test
```

## Quick start

```
# Look at a surface: size, defects, triangle quality
pmesh info samples/box_cylinder.stl

# Surface mesh with an edge length of about 0.1; the ridges are detected from the angles between neighboring triangles
pmesh surface samples/box_cylinder.stl --size 0.1 -o surface.vtk

# Volume mesh with cubes inside
pmesh volume surface.vtk --cubes -o volume.vtk
```

Each command prints a report; with `--json`, it prints the report as JSON. Meshes are written as `.vtk` files, which can be opened in ParaView; surface meshes can also be written as `.obj` and `.stl` files, and volume meshes in the native format of SU2 (`.su2`), or as the mesh of an OpenFOAM case (`constant/polyMesh`).

Settings for individual parts, ridges and patches (how a ridge is divided, quadrilaterals on a patch, layers) are kept in a project file:

```
# Make a project from a surface file
pmesh project import case.pmesh.json samples/box_cylinder.stl

# Detect the ridges
pmesh project detect case.pmesh.json

# Set the edge length
pmesh project set case.pmesh.json --size 0.1

# Generate the surface mesh and the volume mesh from the project
pmesh volume case.pmesh.json --cubes -o volume.vtk
```

The window opens the same project:

```
pmesh-gui case.pmesh.json
```

## Working with an AI client

An AI client that supports the [Model Context Protocol](https://modelcontextprotocol.io) (MCP) can operate the window you have open: it sees what you see, reads the project's values and the mesh reports, and changes the project, while you watch and can take over at any time. Each action it takes can be undone and is written as one line in the session log.

```
claude mcp add penguinmesh -- pmesh-mcp   # in Claude Code
pmesh-gui --mcp case.pmesh.json
```

On macOS, `pmesh-mcp` is in `/Applications/PenguinMesh.app/Contents/MacOS`.

The tools the client gets, and what it cannot do, are in [Working with an AI client](docs/guide/ai-client.md).

## Documentation

User guide:

- [The window](docs/guide/window.md): the workflow steps, the outliner, the tools, the session log
- [Projects and parts](docs/guide/projects-and-parts.md): importing surfaces, boxes and spheres, placing, cutting and closing parts
- [Ridges and grid points](docs/guide/ridges.md): detecting and drawing ridges, dividing them, linking them
- [Surface mesh](docs/guide/surface-mesh.md): triangles and quadrilaterals, smooth surfaces, layers along ridges
- [Volume mesh](docs/guide/volume-mesh.md): tetrahedra, cubes inside, the outer box, size regions, layers, improving the quality
- [Working with an AI client](docs/guide/ai-client.md): the connection and its tools

Every command has built-in help: `pmesh --help`, `pmesh project --help`.

Theory and design (in Japanese):

- Theory guides: [surface meshing](docs/theory/surface-meshing.md), [surface meshing with quadrilaterals](docs/theory/quad-surface-meshing.md), [layers](docs/theory/layers.md), [volume meshing](docs/theory/volume-meshing.md), [volume meshing with a hierarchical grid](docs/theory/hierarchical-grid-meshing.md)
- [VISION](docs/VISION.md), [ARCHITECTURE](docs/ARCHITECTURE.md), [MCP interface](docs/mcp-interface.md), [ROADMAP](docs/ROADMAP.md)

Bug reports are welcome; see [CONTRIBUTING](CONTRIBUTING.md).

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in PenguinMesh by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
