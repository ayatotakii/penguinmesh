# PenguinMesh

A next-generation mesh generator for the AI era: unstructured meshes for CFD, written in Rust. Early development.

PenguinMesh aims to be easy to use, high in quality and rich in features. Everything it does is available from the command line with machine-readable output, so people and AI agents can drive it alike. The meshing methods are not fixed in advance; they follow what measurably works best.

Today PenguinMesh can inspect an STL surface and report its triangle quality.

## Build

Install [Rust](https://www.rust-lang.org/tools/install), then:

```
cargo build --release
```

The executable is `target/release/pmesh`.

## Usage

```
# Inspect a surface: holes, non-manifold edges, inconsistent orientation, triangle quality
pmesh info samples/box_cylinder.stl
pmesh info samples/box_cylinder.stl --json

# Convert for ParaView, with per-triangle quality as cell data
pmesh convert samples/box_cylinder.stl out.vtk
```

## Documentation

The design documents are in Japanese for now.

- [VISION](docs/VISION.md): goals and principles
- [ARCHITECTURE](docs/ARCHITECTURE.md): design
- [ROADMAP](docs/ROADMAP.md): milestones
- [CONTRIBUTING](CONTRIBUTING.md): commit, versioning and branch rules

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
