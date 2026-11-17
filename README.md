# PenguinMesh

A next-generation mesh generator for the AI era: unstructured meshes for CFD, written in Rust. Early development.

PenguinMesh aims to be easy to use, high in quality and rich in features. Everything it does is available from the command line with machine-readable output, so people and AI agents can drive it alike. The meshing methods are not fixed in advance; they follow what measurably works best.

Today PenguinMesh can inspect an STL or OBJ surface, extract its ridges (feature lines), and edit them in a 3D window.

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

In the window, the tools of the ridge mode are **Select** and **Add ridge**:

- **Detect** finds ridges from the feature angle; **Clear** removes them all.
- **Select** tool: click a ridge to select it, or drag a rectangle to select every ridge it touches (also hidden ones). Hold Shift to add to the selection; Shift-click removes a selected ridge; Ctrl+A selects all. Delete removes the selected ridges.
- **Add ridge** tool: click mesh points one after another to lay a line along mesh edges; the path to the point under the pointer is shown as you move. Double-click, Enter or right-click makes the line a ridge. Backspace takes back the last point, Esc drops the line. The view can be turned while adding.
- **Size for all ridges** divides every ridge into grid points about that far apart.
- With ridges selected, **Segments** gives each of them that number of segments, and **Size** gives each the number of segments that comes closest to that length, so ridges of different lengths get different numbers. **Growth** makes the segments grow from one end to the other.
- Changing **Size for all ridges** replaces the segments and sizes set for single ridges. **Locked** protects a ridge from that, and from settings applied to several ridges at once.
- **Save recipe** writes the ridges and their division to `<name>.recipe.json` next to the surface file.

The saved ridges can be used from the command line:

```
pmesh ridges samples/box_cylinder.stl --recipe samples/box_cylinder.recipe.json
```

The recipe can also be made and changed from the command line, one step at a time. A ridge keeps its number while other ridges are added or removed, and can be given a name to refer to it by:

```
pmesh recipe detect samples/box_cylinder.stl work.recipe.json
pmesh recipe remove samples/box_cylinder.stl work.recipe.json --ridge 0,3
pmesh recipe add    samples/box_cylinder.stl work.recipe.json --through 12,40,7
pmesh recipe set    samples/box_cylinder.stl work.recipe.json --size 0.2 --ridge 5 --segments 16 --growth 2
pmesh recipe name   samples/box_cylinder.stl work.recipe.json --ridge 12 --name rim
pmesh recipe set    samples/box_cylinder.stl work.recipe.json --ridge rim --segments 24
```

### Grid points on ridges

```
# Divide every ridge into segments of length 0.2 and report spacing and deviation
pmesh points samples/box_cylinder.stl --size 0.2
pmesh points samples/box_cylinder.stl --size 0.2 --vtk points.vtk

# Use the ridges, segment size and per-ridge settings saved by the GUI
pmesh points samples/box_cylinder.stl --recipe samples/box_cylinder.recipe.json
```

The report lists, per ridge, the number of segments, the shortest and longest spacing, and the deviation: the largest distance of the ridge from the straight segments between its grid points.

### Surface mesh

```
# Fill the faces with triangles of about the given size; the grid points on the ridges are kept
pmesh surface samples/box_cylinder.stl --size 0.1 -o surface.vtk
pmesh surface samples/box_cylinder.stl --recipe work.recipe.json --max-size 0.3 --json
```

The report lists the properties the mesh must have (ridge points kept, a valid surface without self-intersections) and its quality (smallest angle, shape, edge length against the target size).

In the window, **Generate** under *Surface mesh* does the same in the background; **Show the surface mesh** switches between the result and the original surface, and **Export…** saves it as `.vtk` or `.stl`. Changing the ridges or their division discards the generated mesh.

`pmesh-gui FILE.stl --screenshot out.png` writes a picture of the surface without opening a window; add `--surface` to generate and show the surface mesh.

## Documentation

The design documents are in Japanese for now.

- [VISION](docs/VISION.md): goals and principles
- [Theory guide: surface meshing](docs/theory/surface-meshing.md): the theory and algorithms the meshing code follows
- [ARCHITECTURE](docs/ARCHITECTURE.md): design
- [ROADMAP](docs/ROADMAP.md): milestones
- [CONTRIBUTING](CONTRIBUTING.md): commit, versioning and branch rules

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
