# CLAUDE.md

PenguinMesh: AI時代の次世代メッシャーを目指す、非構造メッシュ生成ソフト。Rust製。
メッシュ生成の方式は固定していない。稜線ベースの方式を最初に試すが、品質と使いやすさの実測しだいで変える(`docs/VISION.md`)。

作業を始める前に読むもの:
- `docs/VISION.md` — 目的、原則、やらないこと
- `docs/ARCHITECTURE.md` — 層の構成、パイプライン、データ
- `docs/ROADMAP.md` — 現在の段階と完了条件
- `docs/adr/` — 設計判断とその理由
- `CONTRIBUTING.md` — ブランチ運用、コミットメッセージ(Conventional Commits)、バージョン(SemVer)の規約

## コマンド

```
cargo build                 # 実行ファイルは target/debug/pmesh と pmesh-gui
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt
```

変更を終える前に `cargo fmt`、`cargo test`、`cargo clippy` を通すこと。
`cargo` にパスが通っていないシェルでは `~/.cargo/bin/cargo` を使う。

GUIの見た目を確認するとき:

```
pmesh-gui FILE.stl --screenshot out.png      # ウィンドウなしで3D表示だけをPNGにする
pmesh-gui FILE.stl --capture-window out.png  # ウィンドウを開き、画面全体をPNGにして終了する
```

## 守ること

- **コアはGUIに依存しない。** `penguinmesh-core` から `penguinmesh-gui` や描画系クレートを参照しない。
- **機能はコマンドAPIとして足す。** GUIだけでできる操作を作らない。CLIから同じことができる状態を保つ。
- **機能には品質の測定とテストを付ける。** メッシュを作る機能を足すときは、品質指標による検査と形状コーパスのケースを一緒に足す。
- **不具合を直すときは再現する形状を `tests/cases/` に追加する。**
- **幾何判定は厳密述語を使う。** 許容誤差の定数を場当たりに足して通さない。
- **結果は決定的にする。** 同じ入力で結果が変わる実装(順序が不定なハッシュの走査、乱数の種の未固定など)を入れない。
- **依存の追加は慎重に。** MIT / Apache-2.0 / BSD と両立するものだけ。GPL・AGPL系は不可。メッシュ生成アルゴリズムは自前で実装する。
- **設計を変える判断は `docs/adr/` に1件1ファイルで残し、`docs/ARCHITECTURE.md` を更新する。**
