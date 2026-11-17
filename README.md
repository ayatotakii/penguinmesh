# PenguinMesh

A next-generation mesh generator for the AI era: unstructured meshes for CFD, written in Rust. Early development.

PenguinMesh aims to be easy to use, high in quality and rich in features. Everything it does is available from the command line with machine-readable output, so people and AI agents can drive it alike. The meshing methods are not fixed in advance; they follow what measurably works best.

Today PenguinMesh can inspect an STL surface, extract its ridges (feature lines), and edit them in a 3D window.

## Build

Install [Rust](https://www.rust-lang.org/tools/install), then:

```
cargo build --release
```

The executables are `target/release/pmesh` (command line) and `target/release/pmesh-gui` (window).

## Usage

```
# Inspect a surface: holes, non-manifold edges, inconsistent orientation, triangle quality
pmesh info samples/box_cylinder.stl
pmesh info samples/box_cylinder.stl --json

# Convert for ParaView, with per-triangle quality as cell data
pmesh convert samples/box_cylinder.stl out.vtk
```

### Ridges

```
# Detect ridges and list them with the corners and patches they form
pmesh ridges samples/box_cylinder.stl
pmesh ridges samples/box_cylinder.stl --feature-angle 20 --json

# Edit ridges in the window
pmesh-gui samples/box_cylinder.stl
```

In the window:

- **Detect** finds ridges from the feature angle; **Clear** removes them all.
- **Select** tool: click a ridge, then press Delete to remove it.
- **Draw** tool: click mesh points one after another to lay a line along mesh edges; the path to the point under the pointer is shown as you move. Double-click, Enter or right-click makes the line a ridge. Backspace takes back the last point, Esc drops the line. The view can be rotated while drawing.
- **Save recipe** writes the ridges to `<name>.recipe.json` next to the STL file.

The saved ridges can be used from the command line:

```
pmesh ridges samples/box_cylinder.stl --recipe samples/box_cylinder.recipe.json
```

`pmesh-gui FILE.stl --screenshot out.png` writes a picture of the surface without opening a window.

## Documentation

The design documents are in Japanese for now.

- [VISION](docs/VISION.md): goals and principles
- [ARCHITECTURE](docs/ARCHITECTURE.md): design
- [ROADMAP](docs/ROADMAP.md): milestones
- [CONTRIBUTING](CONTRIBUTING.md): commit, versioning and branch rules

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
