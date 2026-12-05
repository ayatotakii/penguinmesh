# Contributing

Bug reports are welcome. If you would like to change something, please open an issue first. Issues and pull requests can be written in English or Japanese.

## Reporting a bug

Open an issue. A good report includes:

- the geometry that shows the bug: a file, as small as possible, or the commands that make it;
- what you did: the commands, or the session log of the window (see [The window](docs/guide/window.md));
- what happened, and what you expected;
- the version (`pmesh --version`) and your operating system.

## Proposing a change

To build and test PenguinMesh, see [Build](README.md#build).

- Open an issue before writing code. This avoids duplicate work and makes sure that the change fits the direction of the project.
- A change to an algorithm begins with a change to the theory guide, which is written in Japanese (see [Theory guide comes first](#theory-guide-comes-first)). Describe the change you want in the issue, and we will work out the revision of the guide with you there.
- Send a change as a pull request from a fork. Create the branch from `main` and keep it short-lived. Name the branch after the type of change and its subject, for example `feat/ridge-detection`.
- Before opening a pull request, run `cargo fmt` and make sure that `cargo clippy --all-targets -- -D warnings` and `cargo test` pass. CI runs the same checks on every pull request.
- A bug fix includes the geometry that reproduces the bug, added as a test case under `tests/cases/`.
- A new feature must be available from the command line, not only in the window, and must come with tests.
- A new dependency must have a license compatible with MIT and Apache-2.0 (MIT, Apache-2.0 or BSD). Dependencies under the GPL or AGPL are not accepted.
- Your contributions are licensed under the same terms as the project; see [License](README.md#license).

## Branches

- `main` is the development branch. It must always pass the tests and the linter.
- Releases are marked by tags (`v0.2.0`), not by a branch.

## Theory guide comes first

The theory and the computational methods of this tool — algorithms, the theory and formulas behind them, geometric predicates — are specified in the theory guide under `docs/theory/` (in Japanese). Most of it is about meshing algorithms, but the rules below apply to every computational method. The guide is the source: people read it and change it. The code implements it ([ADR 0005](docs/adr/0005-theory-manual-is-the-source.md), in Japanese).

- To change an algorithm, change the theory guide first, then the code.
- The comment of a function that implements an algorithm names the section of the guide that it follows.
- Every check that the guide marks as required (「必須」) must have a test.
- If the code needs a decision the guide does not make, add it to the guide before writing the code.

## Commit messages: Conventional Commits

Follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/).

```
<type>(<scope>): <description>

<body: what changed and why, optional>

<footer: optional>
```

Examples:

```
feat(core): detect ridges by dihedral angle
fix(cli): report missing input file with its path
docs: explain how ridges are divided
```

| Type | Use for | Version effect |
|---|---|---|
| `feat` | A new feature | Bumps MINOR |
| `fix` | A bug fix | Bumps PATCH |
| `perf` | A speed-up that does not change results | Bumps PATCH |
| `refactor` | Restructuring without a change in behavior | None |
| `test` | Adding or correcting tests | None |
| `docs` | Documentation only | None |
| `build` | Build configuration or dependencies | None |
| `ci` | CI configuration | None |
| `chore` | Anything else | None |

- The **scope** is optional. When used, it is the crate name without `penguinmesh-`: `core`, `cli`, `gui`, `mcp`.
- The **description** is one short sentence in English that says what the change does.
- Mark a **breaking change** with `!` after the type (`feat(cli)!: ...`) and add a footer `BREAKING CHANGE: <what changes>`.
- One commit serves one purpose.

## Versions: Semantic Versioning

PenguinMesh follows [Semantic Versioning 2.0.0](https://semver.org/). A version has the form `MAJOR.MINOR.PATCH`.

Compatibility is kept for three public interfaces:

1. The `pmesh` CLI: subcommands, options and the structure of `--json` output
2. The project file format
3. The public API of `penguinmesh-core`

Before `1.0.0` (versions `0.y.z`):

- A new feature or a breaking change bumps `y` (`0.1.0` → `0.2.0`).
- Bug fixes alone bump `z` (`0.1.0` → `0.1.1`).

`1.0.0` is released once the workflow from reading geometry to writing a volume mesh is complete and the project file format is declared stable.

The version is set once in `[workspace.package] version` of the workspace `Cargo.toml` and shared by all crates. Each release gets a Git tag of the form `v0.2.0`.
