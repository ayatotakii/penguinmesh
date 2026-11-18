# Contributing

## Branches

- `main` is the development tip. It must always pass the tests and the linter.
- Work on a short-lived branch cut from `main`, merge it back when done, then delete it. Name it after the kind of change and its subject, for example `feat/ridge-detection`.
- Stable versions are marked by tags (`v0.2.0`), not by a branch. There is no `develop` branch.

## Theory guide comes first

The theory and the computational methods of this tool — algorithms, the theory and formulas behind them, geometric tests — are specified in the theory guide under `docs/theory/` (in Japanese). Meshing algorithms are the main part, but the rule is not limited to them. The guide is the source that people read and change; the code implements it (ADR 0005).

- To change an algorithm, change the theory guide first, then the code.
- A function that implements an algorithm names the section it follows in its comment.
- Every check the guide marks as required has a test.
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
docs: add M1 completion criteria to the roadmap
```

| Type | Use for | Version effect |
|---|---|---|
| `feat` | A new feature | Bumps MINOR |
| `fix` | A bug fix | Bumps PATCH |
| `perf` | A speed-up that does not change results | Bumps PATCH |
| `refactor` | Restructuring without a change in behaviour | None |
| `test` | Adding or correcting tests | None |
| `docs` | Documentation only | None |
| `build` | Build configuration or dependencies | None |
| `ci` | CI configuration | None |
| `chore` | Anything else | None |

- The **scope** is optional. When used, it is the crate name without the prefix: `core`, `cli`, `gui`, `mcp`.
- The **description** is one short sentence saying what the change does: in English, imperative mood, lower-case first letter, no trailing period, at most 72 characters.
- Mark a **breaking change** with `!` after the type (`feat(cli)!: ...`) and add a footer `BREAKING CHANGE: <what changes>`.
- One commit serves one purpose.

## Versions: Semantic Versioning

Follow [Semantic Versioning 2.0.0](https://semver.org/). Versions are `MAJOR.MINOR.PATCH`.

Compatibility covers three public interfaces:

1. The `pmesh` CLI: subcommands, options and the structure of `--json` output
2. The project file format
3. The public API of `penguinmesh-core`

Before `1.0.0` (versions `0.y.z`):

- A new feature or a breaking change bumps `y` (`0.1.0` → `0.2.0`).
- Bug fixes alone bump `z` (`0.1.0` → `0.1.1`).

`1.0.0` is released once the workflow from reading geometry to writing a volume mesh is complete and the project file format is declared stable.

The version is set once in `[workspace.package] version` of the workspace `Cargo.toml` and shared by all crates. Each release gets a Git tag of the form `v0.2.0`.
