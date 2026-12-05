# CLAUDE.md

PenguinMesh: 数値解析のための非構造メッシュを生成するソフト。Rust製。
コマンドライン(`pmesh`)、ウィンドウ(`pmesh-gui`)、MCPサーバー(`pmesh-mcp`)から、人とAIが同じ機能を使う。

## 文書

かかわる作業のときに読む。

- `docs/VISION.md` — 目的、原則、やらないこと。メッシュ生成の方式は固定しない
- `docs/ARCHITECTURE.md` — 層の構成、パイプライン、データ
- `docs/ROADMAP.md` — 段階ごとの項目と完了条件
- `docs/adr/` — 設計判断とその理由
- `docs/theory/` — 理論マニュアル。本ツールの理論と計算手法のソースで、コードはこれを実装したもの(ADR 0005)
- `docs/mcp-interface.md` — AI のクライアントがウィンドウを使うための取り決め(MCP)。`penguinmesh-mcp` と、`penguinmesh-gui` の接続の部分は、これを実装したもの(ADR 0020)
- `docs/guide/` — 利用の手引き(英語)
- `CONTRIBUTING.md` — ブランチ運用、コミットメッセージ(Conventional Commits)、バージョン(SemVer)の規約

## コマンド

変更を終える前に、下の `cargo fmt`、`cargo clippy`、`cargo test` を通す。

```
cargo build                 # 実行ファイルは target/debug/pmesh、pmesh-gui、pmesh-mcp
cargo fmt
cargo clippy --all-targets -- -D warnings
cargo test                  # 形状を端から端までメッシュにするので、数分かかる
```

ウィンドウの見た目を確認するとき:

```
pmesh-gui FILE.stl --screenshot out.png      # ウィンドウなしで3D表示だけをPNGにする
pmesh-gui FILE.stl --capture-window out.png  # ウィンドウを開き、画面全体をPNGにして終了する
pmesh-gui FILE.stl --surface --screenshot out.png  # 稜線を自動抽出し、表面メッシュを生成して、その表示をPNGにする(--capture-window とも併用可)
pmesh-gui FILE.stl --volume --screenshot out.png   # 表面メッシュと体積メッシュを生成して、体積メッシュの断面をPNGにする(同上)
```

`--capture-window` と、選択やドラッグを与えるオプションは `--help` に出ない。`crates/penguinmesh-gui/src/main.rs` の `Args` にある。

## 守ること

- **コアはGUIに依存しない。** `penguinmesh-core` から `penguinmesh-gui` や描画系クレートを参照しない。
- **機能はコアに作り、`pmesh` から使えるようにする。** ウィンドウだけでできる操作を作らない。
- **機能には品質の測定とテストを付ける。** メッシュを作る機能を足すときは、品質指標による検査とテスト用の形状集のケースを一緒に足す。
- **不具合を直すときは再現する形状を `tests/cases/` に追加する。**
- **幾何判定は厳密述語を使う。** 許容誤差の定数を場当たりに足して通さない。
- **結果は決定的にする。** 同じ入力で結果が変わる実装(順序が不定なハッシュの走査、乱数の種の未固定など)を入れない。
- **依存は MIT / Apache-2.0 / BSD と両立するものだけ。** GPL・AGPL系は不可。メッシュ生成アルゴリズムは自前で実装する。
- **設計を変える判断は `docs/adr/` に1件1ファイルで残し、`docs/ARCHITECTURE.md` を更新する。**
- **コードのコメント、画面の表示、メッセージ、コミットメッセージは英語で書く。** 綴りはアメリカ式。
- **本ツールの理論と計算手法は、理論マニュアルがソースである(ADR 0005)。**
  - アルゴリズムを変えるときは、先に理論マニュアルを改める。
  - 文書にない判断が必要になったら、コードに書く前に理論マニュアルへ追記し、利用者に知らせる。
  - アルゴリズムを実装する関数のコメントに、従っている節を書く(例: `theory guide, volume meshing 6.2 step 2`)。
  - 理論マニュアルが「必須」とする検証項目には、テストを置く。
- **MCP のツールと接続を変えるときは、先に `docs/mcp-interface.md` を改める。** 同文書が「必須」とする項目には、テストを置く。
