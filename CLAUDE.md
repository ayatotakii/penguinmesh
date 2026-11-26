# CLAUDE.md

PenguinMesh: AI時代の次世代メッシャーを目指す、非構造メッシュ生成ソフト。Rust製。
メッシュ生成の方式は固定していない。稜線ベースの方式を最初に試すが、品質と使いやすさの実測しだいで変える(`docs/VISION.md`)。

作業を始める前に読むもの:
- `docs/VISION.md` — 目的、原則、やらないこと
- `docs/ARCHITECTURE.md` — 層の構成、パイプライン、データ
- `docs/ROADMAP.md` — 現在の段階と完了条件
- `docs/adr/` — 設計判断とその理由
- `docs/mcp-interface.md` — AI のクライアントがウィンドウを使うための取り決め(MCP)。`penguinmesh-mcp` と、`penguinmesh-gui` の接続の部分は、これを実装したもの(ADR 0020)
- `docs/theory/` — 理論マニュアル。本ツールの理論と計算手法のソースで、コードはこれを実装したもの(ADR 0005)
- `CONTRIBUTING.md` — ブランチ運用、コミットメッセージ(Conventional Commits)、バージョン(SemVer)の規約

## コマンド

```
cargo build                 # 実行ファイルは target/debug/pmesh、pmesh-gui、pmesh-mcp
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt
```

変更を終える前に `cargo fmt`、`cargo test`、`cargo clippy` を通すこと。

GUIの見た目を確認するとき:

```
pmesh-gui FILE.stl --screenshot out.png      # ウィンドウなしで3D表示だけをPNGにする
pmesh-gui FILE.stl --capture-window out.png  # ウィンドウを開き、画面全体をPNGにして終了する
pmesh-gui FILE.stl --surface --screenshot out.png  # 稜線を自動抽出し、表面メッシュを生成して、その表示をPNGにする(--capture-window とも併用可)
pmesh-gui FILE.stl --volume --screenshot out.png   # 表面メッシュと体積メッシュを生成して、体積メッシュの断面をPNGにする(同上)
```

## 守ること

- **コアはGUIに依存しない。** `penguinmesh-core` から `penguinmesh-gui` や描画系クレートを参照しない。
- **機能はコマンドAPIとして足す。** GUIだけでできる操作を作らない。CLIから同じことができる状態を保つ。
- **機能には品質の測定とテストを付ける。** メッシュを作る機能を足すときは、品質指標による検査とテスト用の形状集のケースを一緒に足す。
- **不具合を直すときは再現する形状を `tests/cases/` に追加する。**
- **幾何判定は厳密述語を使う。** 許容誤差の定数を場当たりに足して通さない。
- **結果は決定的にする。** 同じ入力で結果が変わる実装(順序が不定なハッシュの走査、乱数の種の未固定など)を入れない。
- **依存の追加は慎重に。** MIT / Apache-2.0 / BSD と両立するものだけ。GPL・AGPL系は不可。メッシュ生成アルゴリズムは自前で実装する。
- **設計を変える判断は `docs/adr/` に1件1ファイルで残し、`docs/ARCHITECTURE.md` を更新する。**
- **本ツールの理論と計算手法は、理論マニュアルがソースである(ADR 0005)。**
  - アルゴリズムを実装する関数のコメントに、従っている節を書く(例: `理論マニュアル 6.2 手順 2`)。
  - 理論マニュアルが「必須」とする検証項目には、テストを置く。
  - 文書にない判断が必要になったら、コードに書く前に理論マニュアルへ追記し、利用者に知らせる。
  - アルゴリズムを変えるときは、先に理論マニュアルを改める。
