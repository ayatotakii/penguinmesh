---
type: theory-manual
title: 表面メッシュ生成
status: reviewed
revision: 1
authors:
  - Ayato Takii
  - Claude Fable 5.2 (AI)
generated:
  by: Claude Fable 5.2 (AI)
  at: 2026-11-17
verified:
  - by: Ayato Takii
    at: 2026-11-17
    revision: 1
    scope: all
---

# 理論マニュアル: 表面メッシュ生成

| | |
|---|---|
| 状態 | 第 1 版 |
| 著者 | Ayato Takii、AI(Claude Fable 5.2) |
| 初稿 | AI(Claude Fable 5.2)、2026-11-17 |
| 人による確認 | 全体を確認済み(Ayato Takii、2026-11-17) |

表面メッシュ生成が基づく理論と、採用するアルゴリズムの仕様をまとめる。

- **第1部(1〜4章)**: メッシュ生成の理論。前提知識は、高校の幾何と、ベクトルの内積・外積だけでよい。
- **第2部(5〜6章)**: 採用する方法と、その仕様。

---

# 第1部 理論

## 1. メッシュ生成とは何か

### 1.1 何を作るのか

物体の表面を、小さな三角形で隙間なく覆ったものを**表面メッシュ**という。流体の計算では、この表面メッシュから空間の内側へ向かって四面体などを詰めて**体積メッシュ**を作り、その 1 個 1 個の要素の上で方程式を解く。表面メッシュは体積メッシュの境界になるので、表面メッシュの質が、計算全体の精度と安定性を左右する。

CAD が書き出す STL も三角形の集まりである。ただし、これは**形を表すため**の三角形であり、平らな面は大きな三角形 2 枚で、円柱は細長い三角形の束で表される。計算に使うには、**計算に適した形と大きさ**の三角形で覆い直す必要がある。この作業がメッシュ生成である。

### 1.2 良い三角形とは

計算に適した三角形とは、**正三角形に近い**三角形である。理由は次の 2 つである。

- 有限体積法では、隣り合う要素の値から、勾配や面を通る流束を再構成する。ゆがんだ要素の上では、この再構成の精度が落ちる。広く使われるグリーン・ガウス法の勾配は、一般の非構造メッシュでは精度が保てなくなることが示されている [Syrakos ほか 2017]。
- つぶれた要素(面積がほぼ 0)があると、連立方程式の条件が悪くなって解きにくくなる。また、陽的な時間積分では、安定に進められる時間刻みが小さくなる [Shewchuk 2002b]。

三角形の質は、数値で測る。辺の長さを $a, b, c$、面積を $A$ とする。

| 尺度 | 定義 | 正三角形 | つぶれた三角形 |
|---|---|---|---|
| 最小角 $\theta_{\min}$ | 3 つの内角のうち最小のもの | 60° | 0° に近づく |
| 形状指標 $q$ | $\dfrac{4\sqrt{3}\,A}{a^2 + b^2 + c^2}$ | 1 | 0 に近づく |
| 外接円半径と最短辺の比 $\rho$ | $R / \ell_{\min}$ | $1/\sqrt{3} \approx 0.577$ | 大きくなる |

形状指標 $q$ は Bhatia と Lawrence が提案した尺度である [Shewchuk 2002b]。$\rho$ と最小角の間には $\rho = \dfrac{1}{2 \sin\theta_{\min}}$ という関係がある [Shewchuk 2002a]。つまり「$\rho$ を小さく抑える」と「最小角を大きく保つ」は同じことである。

メッシュ全体を評価するときは、平均ではなく**最も質の悪い三角形**を見る。計算が不安定になる原因は、最も質の悪い三角形にあるからである。

### 1.3 良いメッシュとは

個々の三角形の形が良くても、それだけで良いメッシュになるわけではない。メッシュ全体として、次の 3 つを満たす必要がある。

1. **形に忠実である**: メッシュが元の形から離れていない。
2. **大きさが場所に合っている**: 細かくしたい場所は細かく、そうでない場所は粗い。また、大きさが**急に変わらない**。
3. **つながりが正しい**: 隙間も重なりもなく、表と裏がそろっている。

2 番目の性質でいう「場所ごとの望ましい辺の長さ」を**サイズ場**と呼び、$h(\mathbf{x})$ と書く。サイズ場は 3章で詳しく述べる。

### 1.4 メッシュ生成の 2 つの問い

メッシュを作るとは、次の 2 つを決めることである。

- **点をどこに置くか**
- **点をどうつなぐか**

以降の章で扱う方法の違いは、ほとんどがこの 2 つの問いへの答え方の違いである。よく知られた**ドロネー三角形分割は「どうつなぐか」への答え**であり、「どこに置くか」には答えない。ほかの方法が必要になるのは、このためである。

---

## 2. ドロネー三角形分割

### 2.1 定義: 空円の性質

平面の上にいくつかの点があるとき、これらを三角形でつなぐ方法は何通りもある。その中で、

> **どの三角形の外接円の内側にも、ほかの点が入っていない**

という性質(**空円の性質**)を満たすつなぎ方を、**ドロネー三角形分割**という [Delaunay 1934]。

![空円の性質と辺の入れ替え](figures/delaunay-flip.svg)

図の左は、4 つの点を横の対角線でつないだものである。下の三角形の外接円の中に、上の点が入っているので、ドロネーではない。対角線を縦に取り替えると(右)、どちらの外接円にもほかの点が入らなくなる。

### 2.2 ドロネー三角形分割の利点

ドロネー三角形分割には、次の性質がある。

- **最小角が最大になる**: 同じ点の集まりに対するあらゆるつなぎ方の中で、最小の角が最も大きくなる [Lawson 1977; Shewchuk 2012]。つまり、与えられた点に対して、細長い三角形が最も少なくなるつなぎ方である。
- **局所的な操作で作れる**: 上の図の「対角線の入れ替え」を、空円の性質を満たさない場所がなくなるまで繰り返すだけで、必ずドロネー三角形分割に到達する [Lawson 1977]。
- **速く作れる**: 点を 1 つずつ足していく方法がある [Bowyer 1981; Watson 1981]。足す順序を無作為にし、足す点がどの三角形に入るかを速く探す仕組みを併用すると、点の数 $n$ に対して、計算の手間の期待値が $O(n \log n)$ になる [Clarkson & Shor 1989; Guibas ほか 1992]。

### 2.3 ドロネー三角形分割だけでは不十分な理由

「最小角が最大」は、**点の位置が決まっている場合**に成り立つ性質である。点の位置が悪ければ、ドロネー三角形分割でも細長い三角形ができる。たとえば、点がほぼ一直線上に並んでいれば、どうつないでも細長い三角形になる。

したがって、良いメッシュを作るには、**良い位置に点を置く方法**が別に必要である。4章で扱う方法は、どれもこの「点の置き方」の工夫である。

### 2.4 境界の保持: 制約付きドロネー三角形分割

メッシュを作る領域には境界があり、境界の辺は必ずメッシュの辺になっていなければならない。ところが、ドロネーの規則だけでつなぐと、境界の辺を横切る三角形ができることがある。

そこで、指定した辺を必ず含むように規則を緩めたものを**制約付きドロネー三角形分割**という [Lee & Lin 1986; Chew 1989]。空円の条件を、「指定した辺にさえぎられて三角形の内部から見えない点は、数えない」と変える [Shewchuk 2012]。

### 2.5 ボロノイ図との関係

ドロネー三角形分割には、対になる図がある(この関係を双対という)。各点について「ほかのどの点よりもその点に近い」領域を集めたものを**ボロノイ図**といい、ボロノイ図で隣り合う領域の点どうしを結ぶと、ドロネー三角形分割になる。三角形の外心は、ボロノイ図の頂点である [Shewchuk 2012]。この関係は、4.5 節の変分法で使う。

---

## 3. 曲面とサイズ場

### 3.1 平面の方法を曲面に適用する

ここまでは、平面の上の話であった。しかし、物体の表面は曲がっている。平面の方法を曲面で使うには、2 つの立場がある。

- **パラメータ空間法**: 曲面の各点を平面の上の点に対応づける。これを**パラメータ化**という(地球儀から世界地図を作るのと同じ操作である)。平面でメッシュを作り、対応をたどって元の曲面に戻す。対応づけると面が伸び縮みするので、平面の側では、伸び縮みを打ち消すように大きさを変えてメッシュを作る [Borouchaki ほか 2000]。
- **直接法**: 曲面の上で直接、点を置き、三角形を作る。パラメータ化は必要ない。その代わり、新しい点を曲面の上に載せる処理(**投影**)が必要になる [Ito & Nakahashi 2002]。

CAD の曲面はもともと式で表されているので、パラメータ空間法が自然である。一方、STL は三角形の集まりであり、式による表現を持たない。パラメータ空間法を使うなら、パラメータ化を計算で求める必要がある [Remacle ほか 2010]。この方法が使えるのは、穴の数(種数)が 0 で、縁を少なくとも 1 つ持つ面である。そうでない面は、先に条件を満たす部分に分ける必要がある [Remacle ほか 2010]。

### 3.2 サイズ場

サイズ場 $h(\mathbf{x})$ は、望ましい辺の長さを、面の上のすべての点に与えたものである。サイズ場は、次の 3 つから決まる [Persson 2006]。

1. **境界から**: 面の縁(稜線)の上の点の間隔は、先に決まっている。面の内側は、これと滑らかにつながらなければならない。
2. **曲率から**: 曲率の大きい場所は、細かくしなければ形を正しく表せない。曲率半径 $r$ の円弧を長さ $h$ の弦で置き換えたとき、弦と円弧の最大の隔たり $\varepsilon$ は $\varepsilon = r - \sqrt{r^2 - h^2/4}$ である。隔たりを $\varepsilon$ 以下にするには $h \le 2\sqrt{2 r \varepsilon - \varepsilon^2}$ とする。
3. **近接から**: 向かい合う面が近い場所(薄い隙間)では、その間に数層の要素が入るように小さくする。

### 3.3 勾配の制限

サイズ場が急に変わる場所では、大きい三角形と小さい三角形が隣り合うことになり、正三角形に近い形では埋められない。そこで、サイズ場の勾配の大きさを $\lvert \nabla h \rvert \le g$ と制限する [Persson 2006]。これは、次の条件と同じである。

$$ h(\mathbf{x}) \le h(\mathbf{y}) + g \,\lVert \mathbf{x} - \mathbf{y} \rVert $$

$g$ は「距離 1 進むごとに、大きさが最大でどれだけ増えてよいか」である。$g = 0.2$ なら、隣り合う辺の長さの比はおよそ 1.2 倍までに収まる。

![サイズ場と勾配の制限](figures/size-field.svg)

任意に与えたサイズ場から、この条件を満たす最大のサイズ場を作る操作を、**勾配の制限**という [Persson 2006]。同じ目的で、隣り合う辺の大きさの比を調べ、比が大きすぎる所の大きさを小さく補正する方法もある [Borouchaki ほか 1998]。

---

## 4. メッシュ生成の方法

### 4.0 方法の分類

| 系統 | 点をどこに置くか | どうつなぐか | 代表例 |
|---|---|---|---|
| A. ドロネー細分化 | 質の悪い三角形の外心 | ドロネー | Triangle、CGAL |
| B. 前進フロント法 | 境界から内側へ、理想の位置に 1 点ずつ | 置いた点で三角形を 1 枚作る | MEGG3D |
| C. フロンタル・ドロネー | フロントから理想の位置 | ドロネー、または辺の入れ替え | Gmsh、AFLR |
| D. 局所修正によるリメッシュ | 既存のメッシュの辺を分割・縮約して調整 | 辺の入れ替え | Mmg、PMP |
| E. 変分法 | エネルギーが最小になる位置へ動かす | ドロネー | 重心ボロノイ分割 |
| F. 場に沿う方法 | 方向の場に合わせて格子状に | 格子から取り出す | Instant Meshes |
| G. 学習による方法 | 学習したモデルが決める | 既存の方法 | 研究段階 |

A〜C は、何もない状態からメッシュを作る方法である。D と E は、既存のメッシュを改善する方法である。

### 4.1 ドロネー細分化(A)

**概要**: 質の悪い三角形を見つけるたびに、その外心に点を足す。

![ドロネー細分化](figures/refinement.svg)

**手順**
1. 境界の辺を含む制約付きドロネー三角形分割を作る。
2. 質の悪い三角形(外接円半径と最短辺の比 $\rho$ が上限 $B$ を超えるもの)を 1 つ選ぶ。
3. その**外心**に点を足し、ドロネーの規則でつなぎ直す。
4. 質の悪い三角形がなくなるまで繰り返す。

**外心を選ぶ理由**: 外心は 3 頂点から同じ距離にあり、空円の性質から、その距離より近くにほかの点はない。したがって、外心に点を足しても、短い辺ができない。短い辺ができなければ、点を無限に足し続けることはできないので、処理は必ず終わる。

**保証**: 入力の境界の辺どうしのなす角が 60° 以上であれば、$B \ge \sqrt{2}$(最小角 約 20.7° に相当)で必ず止まる。できるメッシュの要素数は、同じ最小角を満たすメッシュの最小の要素数の定数倍に収まる [Ruppert 1995; Shewchuk 2012]。Chew の方法は $B = 1$(30°)で止まるが、要素数についての保証はない [Chew 1993]。この方法は、$B \ge \sqrt{5}/2$(約 26.5°)であれば、要素数の保証も成り立つ [Shewchuk 2002a]。

このように「必ず止まる」ことと「最小角の下限」が証明されている方法は、ほかに四分木に基づく方法 [Bern ほか 1994] がある。ただし、ドロネー細分化より多くの三角形を作る [Shewchuk 2002a]。

**境界の扱い**: 足そうとする外心が、境界の辺を直径とする円の内側(円周上を含む)に入るときは、外心を足さない。代わりに、その**境界の辺の中点**に点を足す。つまり、境界の辺を分割する [Shewchuk 2012]。

**曲面への拡張**: 空間の点のドロネー分割から、曲面に対応する三角形だけを取り出したものを**制限ドロネー三角形分割**という。点が曲面の細かさに対して十分に密なら、これが元の曲面と同じつながり方になり、元の曲面との距離が小さく、面積も近いことが示されている [Boissonnat & Oudot 2005]。

**長所と短所**
- 長所: 必ず止まることと、最小角の下限が保証されている。計算が速い。
- 短所: 点の位置を「質の悪い三角形の外心」という受動的な規則で決めるので、できるメッシュは不ぞろいになりやすい。また、境界の辺を分割する必要がある。

### 4.2 前進フロント法(B)

**概要**: 境界から内側へ向かって、正三角形に近い三角形を 1 枚ずつ作っていく。

![前進フロント法](figures/advancing-front.svg)

**手順** [Peraire ほか 1987; Löhner & Parikh 1988]
1. 境界の辺の集まりを**フロント**(前線)とする。フロントは「埋めた領域」と「まだ埋めていない領域」の境目である。
2. フロントから辺を 1 本選ぶ。目標の大きさが場所によって大きく変わるときは、最も短い辺を選ぶ。
3. 選んだ辺 AB の垂直二等分線の上で、A と B から距離 $\delta$ だけ離れた位置を、**理想の点**とする。$\delta$ は辺の中点での目標の大きさであり、$0.55\,\lvert AB \rvert$ 以上、$2\,\lvert AB \rvert$ 以下に収める。$\delta$ が辺の長さに等しければ、正三角形の頂点の位置になる。
4. 理想の点の近くにフロント上の点があれば、新しい点を置かず、その点を使う。
5. 作ろうとする三角形が、フロントのほかの辺と交わらないことを確かめる。
6. 三角形を 1 枚作り、フロントを更新する。フロントがなくなるまで繰り返す。

**長所と短所**
- 長所: 境界の辺をそのまま使う。境界に沿って、整った三角形の列ができる。場所ごとの大きさを制御しやすい。
- 短所: 手順 4 と 5 の判定が複雑である。フロントどうしが出会う場所で、フロントを閉じられないことがある。**止まる保証がない**。

フロントが出会う場所には質の悪い三角形ができやすいので、最後に平滑化と辺の入れ替えで直すのが通例である。

**STL の上で直接行う方法** [Ito & Nakahashi 2002]: STL を曲面の定義(背景格子)として使い、前進フロント法を曲面の上で直接行う。手順は次のとおりである。
1. STL の辺のうち、両側の面の折れ角が指定した値より大きいものをつないで、稜線を復元する。稜線は、折れ曲がる点で分けて、滑らかな稜線の集まりにする。あとでスプライン補間を使えるようにするためである。
2. 稜線の上に、分割数と、間隔を決める伸長関数のパラメータを指定して、点を並べる。これが最初のフロントになる。
3. フロントから最も短い辺を選ぶ。辺の中点 $\mathbf{r}_M$ から、$\mathbf{r} = \mathbf{r}_M + \delta\,(\mathbf{n}_M \times \mathbf{s})$ の位置に新しい点を仮に置く。$\mathbf{n}_M$ は中点を含む STL の三角形の法線、$\mathbf{s}$ は辺の向きの単位ベクトル、$\delta$ は曲率から決める長さである。この点を STL の面の上に写す。
4. 最初のフロントで囲まれた領域ごとに、フロントがなくなるまで繰り返す。
5. STL が粗いと、できたメッシュは元の形を十分に表さない。そこで、メッシュを作ったあとに、頂点の位置と法線から決まる二次の曲面の上へ点を移す(面の復元)。

この方法は、非構造メッシュ生成ソフト MEGG3D(Mixed-Element Grid Generator in 3 Dimensions)に実装されている [Ito 2013]。

### 4.3 フロンタル・ドロネー(C)

**概要**: 点の位置は前進フロント法の考えで決め、つなぎ方はドロネー三角形分割で決める。

前進フロント法の弱点は、点の位置とつなぎ方を同時に決めることに由来する。そこで、点の位置だけを前進フロント法の考えで決め、つなぎ方はドロネーに任せる [Rebay 1993]。こうすると、交差の判定が必要なくなり、常に有効な三角形分割が保たれる。

**手順** [Rebay 1993]
1. 境界の点だけで、制約付きドロネー三角形分割を作る(内部は大きな三角形で埋まっている)。
2. 領域の内側の三角形を、目標の大きさに達した「受理済み」と、まだ達していない「未受理」に分ける。未受理の三角形のうち、受理済みの三角形か領域の外側の三角形に隣り合うものを「活動中」、それ以外を「待機中」とする。
3. 活動中の三角形のうち、外接円半径が最も大きいものを選ぶ。その三角形が、受理済み(または外側)の三角形と共有する辺を PQ とする。
4. 辺 PQ の中点 M から、選んだ三角形の外心 $C_A$ へ向かう線分の上に、新しい点を足す(下の式)。この線分は、ドロネー三角形分割と対になるボロノイ図の辺である。
5. ドロネーの規則でつなぎ直し、新しい三角形を分類する。活動中の三角形がなくなるまで繰り返す。

**点の位置** [Rebay 1993]: $p = \tfrac{1}{2}\lvert PQ \rvert$、$q = \lvert C_A M \rvert$ とし、点 M での目標の外接円半径を $\rho_M$ とする。
$$ \hat{\rho}_M = \min\!\Bigl(\max(\rho_M,\ p),\ \frac{p^2 + q^2}{2q}\Bigr), \qquad d = \hat{\rho}_M + \sqrt{\hat{\rho}_M^2 - p^2} $$
中点 M から、外心 $C_A$ の方向へ $d$ だけ進んだ位置に点を置く。P、Q を通り半径が $\rho_M$ の円と、線分との交点が理想の位置である。$\max$ は、P と Q を通る円の半径が $p$ より小さくなれないことによる。$\min$ は、点が外心より先に出ないようにするためである。点は活動中の三角形の外接円の内側にあるので、つなぎ直すと、目標の長さに合う辺 PX と QX が必ずできる。

Gmsh はこの方法を採用している [Remacle ほか 2013]。

**評価**: Gmsh は面のメッシュ用に複数の方法を持つ。そのマニュアルは、非常に複雑な曲面では MeshAdapt が最も頑健であり、要素の質が重要なときは Frontal-Delaunay を試すべきであり、非常に大きな平面のメッシュでは Delaunay が最も速い、としている [Gmsh マニュアル]。

**AFLR**: 前進フロントの考えで点を置き、つなぎ方は、品質の基準に従う局所的なつなぎ直しを繰り返して改善する方法である [Marcum & Weatherill 1995]。基準は、二次元では「最大の角を最小にする」であり、三次元では、ドロネーの基準を当てたあとに同種の基準を当てる。表面メッシュは、面を平面に写した空間の中で作る [Marcum 2001]。NASA や航空宇宙分野の研究機関で使われている [Garner ほか 2026]。

**曲面の上で直接行う方法**: 制限ドロネー細分化に、前進フロント型の点の置き方を組み合わせた方法がある [Engwirda & Ivers 2016]。

### 4.4 局所修正によるリメッシュ(D)

**概要**: 既存のメッシュに 4 つの局所的な操作を繰り返し適用して、少しずつ改善する。

![局所修正の4つの操作](figures/local-operations.svg)

**手順**: 目標の辺の長さを $L$ として、次を 5 回から 10 回繰り返す [Botsch & Kobbelt 2004; Botsch ほか 2010]。
1. **辺の分割**: $\frac{4}{3}L$ より長い辺を、中点で 2 つに分ける。
2. **辺の縮約**: $\frac{4}{5}L$ より短い辺を、1 点につぶす。ただし、つぶすと $\frac{4}{3}L$ より長い辺ができる場合は行わない。
3. **辺の入れ替え**: 対角線を取り替えると、頂点に集まる辺の数(**次数**)が理想に近づくなら、取り替える。理想の次数は、面の内側の頂点で 6、縁の頂点で 4 である。
4. **平滑化**: 各頂点を、隣接する頂点の重心へ向けて動かす。ただし**接平面の中だけで**動かす。
5. **投影**: 動かした頂点を、元の曲面の上に戻す。

**しきい値 $\frac{4}{3}$ と $\frac{4}{5}$ の由来**: 長さ $\ell$ の辺を分けると、長さ $\ell/2$ の辺が 2 本できる。分ける前と後で、目標 $L$ からのずれが同じになる境目は、$\lvert \ell - L \rvert = \lvert \ell/2 - L \rvert$ から $\ell = \frac{4}{3}L$ となる。縮約では、長さ $\ell$ の辺をつぶすと周りの辺が $\frac{3}{2}\ell$ 程度になると見て、$\lvert \ell - L \rvert = \lvert \frac{3}{2}\ell - L \rvert$ から $\ell = \frac{4}{5}L$ とする [Bern 2020]。長さがこの 2 つの値の間にある辺は変更しないので、分割と縮約が交互に繰り返されることがない。

**次数が重要である理由**: 正三角形だけで平面を埋めると、どの頂点にも 6 本の辺が集まる。次数が 6 から外れた頂点の周りでは、三角形は正三角形になれない。したがって、次数を 6 にそろえることが、三角形の形をそろえることになる。

**平滑化の式**: 頂点を $\mathbf{p}$、隣の頂点の重心を $\mathbf{g}$、その頂点での面の法線を $\mathbf{n}$(長さ 1)とすると、
$$ \mathbf{p}' = \mathbf{p} + \lambda\,\bigl(\mathbf{I} - \mathbf{n}\mathbf{n}^{\mathsf T}\bigr)(\mathbf{g} - \mathbf{p}) $$
$(\mathbf{I} - \mathbf{n}\mathbf{n}^{\mathsf T})$ は「法線方向の成分を取り除く」操作である。面に沿ってだけ動かすので、形はほとんど変わらず、点の並びだけが均される。$\lambda$ は動きを抑える係数である [Botsch & Kobbelt 2004]。重心 $\mathbf{g}$ の取り方には、隣接する頂点を等しく扱う方法 [Botsch ほか 2010] と、各頂点が受け持つ面積で重みを付ける方法 [Botsch & Kobbelt 2004] がある。

**場所によって大きさを変える方法**: $L$ を定数とせず、辺のある場所でのサイズ場の値とする。平滑化では、周りの三角形の重心を、三角形の面積と重心でのサイズ場の値で重みを付けて平均し、その点へ向けて動かす [Dunyach ほか 2013]。

**縁と特徴線の保持**: 特徴線の上の辺は入れ替えない。特徴線の上の頂点は、特徴線に沿ってだけ動かし、縮約も特徴線に沿ってだけ行う。角の頂点は動かさず、どの操作の対象にもしない [Botsch ほか 2010]。

**形状への忠実さを保つ方法**: メッシュと元の形のハウスドルフ距離に上限 $\varepsilon$ を与え、主曲率から目標の大きさを決めて、曲率の大きい場所を細かくする方法がある(Mmg)[Dapogny ほか 2014]。

**長所と短所**
- 長所: パラメータ化も交差の判定も必要ない。穴のある面でも筒でも、同じように適用できる。**途中のどの時点でも有効なメッシュ**なので、フロントを閉じられずに失敗する、ということがない。
- 短所: 最小角の下限は証明されていない。既存のメッシュから出発するので、出発点のメッシュの質が極端に悪いと、最初の数回の繰り返しで操作が適用しにくい。境界沿いの三角形の並びの整い方は、前進フロント法に及ばない。

### 4.5 変分法(E)

**概要**: 「良い点の配置」をエネルギーの式で定義し、それが最小になるまで点を動かす。

**重心ボロノイ分割(CVT)**: 2.5 節のボロノイ図で、各点が自分の領域の**重心**にあるような配置をいう。次のエネルギーを最小にする配置がこれにあたる [Du ほか 1999]。
$$ E = \sum_i \int_{V_i} \rho(\mathbf{x})\, \lVert \mathbf{x} - \mathbf{x}_i \rVert^2 \, d\mathbf{x} $$
$V_i$ は点 $\mathbf{x}_i$ のボロノイ領域、$\rho$ は「どこを密にしたいか」を表す重みである。二次元では、最適な重心ボロノイ分割の領域は正六角形になる [Du ほか 1999]。このとき、対になるドロネー三角形分割は正三角形に近い三角形でできている [Alliez ほか 2005]。

**解き方**: 「ボロノイ図を作る → 各点を自分の領域の重心へ動かす」を繰り返す(ロイドの方法)[Lloyd 1982]。準ニュートン法(L-BFGS 法)を使うと、ロイドの方法より速く収束する [Liu ほか 2009]。曲面の上では、ボロノイ領域を曲面で切り取って計算する [Yan ほか 2009]。

**最適ドロネー三角形分割(ODT)**: 別のエネルギー(区分線形補間の誤差)を最小にする配置である [Chen & Xu 2004]。四面体メッシュでは、重心ボロノイ分割はつぶれた四面体を多く生じるのに対し、こちらは形の良い要素を作りやすいとされる [Alliez ほか 2005]。

**長所と短所**
- 長所: 点の配置の質は、最も高い部類に入る。
- 短所: 計算量が大きい。

### 4.6 場に沿う方法、四角形主体のメッシュ(F)

曲面の上に「向き」の場を作り、その向きにそろった格子から要素を取り出す方法である [Jakob ほか 2015]。四角形を主体にしたメッシュや、流れに沿って細長い要素を並べたメッシュに向く。同じ細かさの三角形メッシュに比べて、四角形主体のメッシュでは体積メッシュの要素数と計算時間が減った、という報告がある [Ouyang ほか 2026]。

### 4.7 学習による方法(G)

学習を使うメッシュ生成の総説 [Lei ほか 2024] は、方法を 6 系統(変形、分類、等値面、ドロネー、パラメータ化、前進フロント)に整理している。同総説によれば、学習を使う前進フロント法は平面のメッシュに限られている。実用に近いのは、メッシュそのものを学習モデルに作らせる方向より、サイズ場のような「判断」を学習に任せる方向である。

### 4.8 体積メッシュ(参考)

体積メッシュの生成は、表面メッシュの次の段階である。ここでは系統だけを挙げる。

| 系統 | 内容 | 例 |
|---|---|---|
| 制約付きドロネー四面体分割 | 表面を保ったまま、内部に点を足す | TetGen、Gmsh |
| 前進フロント法(三次元) | 表面から内側へ四面体を積む | AFLR3 |
| 直交格子の切り取り | 直交格子を形状で切り取る | snappyHexMesh |
| 包絡を使う頑健な方法 | 入力の欠陥を、許した幅の中で吸収する [Hu ほか 2018; 2020] | fTetWild |
| 境界層メッシュ | 表面から法線方向に薄い層を押し出す | 各種 |

表面メッシュの設計に関わる点は 2 つある。1 つは、表面メッシュがそのまま体積メッシュの境界になることである。もう 1 つは、境界層を作る場合、表面の三角形の質がそのまま層の質になることである。

---

# 第2部 採用する方法

## 5. 問題設定

### 5.1 入力と出力

| | 内容 |
|---|---|
| 入力 1 | 離散形状 $S$: STL や OBJ から読んだ三角形の集まり |
| 入力 2 | 稜線グラフ: 稜線、角点、稜線で囲まれた面パッチ |
| 入力 3 | 稜線上の格子点: あらかじめ与えられた分割 |
| 入力 4 | サイズ場 $h(\mathbf{x})$ |
| 出力 | 表面メッシュ $M$ |

**入力 3 が、一般のリメッシュと異なる点である。** 面パッチの縁の頂点はあらかじめ決まっており、内側だけを三角形で埋める。隣り合う面パッチは縁の頂点を共有するので、面パッチを 1 枚ずつ別々に処理しても、つなぎ目は必ず一致する。

### 5.2 満たすべき性質

生成したメッシュ $M$ が満たすべき性質と、それを測る量を定める。

| 番号 | 性質 | 内容 | 測る量 | 扱い |
|---|---|---|---|---|
| R1 | 縁を守る | 稜線上の格子点が、指定どおりの位置と順序で $M$ の頂点になる | すべての格子点が一致するか | 必須 |
| R2 | 形に忠実 | $M$ が $S$ から離れていない | $d_H(M,S) = \max_{\mathbf{p} \in M} \min_{\mathbf{q} \in S} \lVert \mathbf{p} - \mathbf{q} \rVert$ | 測定 |
| R3 | 要素の質 | 最も質の悪い三角形でも、形が崩れていない | 最小角の最小値。形状指標 $q$ の最小値。内側の頂点のうち、次数が 6 であるものの割合 | 測定 |
| R4 | 大きさ | 辺の長さがサイズ場に近く、急に変わらない | 辺の長さ ÷ サイズ場の値の、最小値と最大値 | 測定 |
| R5 | つながり | 隙間も重なりもなく、表と裏がそろっている | 向きが一致するか。1 本の辺を共有する三角形が 2 枚までか。自己交差がないか | 必須 |
| R6 | 決定性と頑健さ | 同じ入力から同じ結果が出る。入力に細長い三角形があっても破綻しない | 2 回の結果が完全に一致するか | 必須 |

- 「必須」の性質を満たさない結果は、正しい結果として扱わない。
- 「測定」の量は、測って報告する。どの値であれば十分かは、用途によって異なるので、この文書では定めない。
- 最小角と形状指標は 1.2 節、次数は 4.4 節で定義した。

### 5.3 各方法の適否

記号の意味は、◎ 適している、○ 可能、△ 工夫が必要、である。

| | A 細分化 | B 前進フロント | C フロンタル | D 局所修正 | E 変分法 |
|---|---|---|---|---|---|
| R1 縁を守る | △ 縁の分割が必要 | ◎ | ○ | ◎ | ○ |
| R3 最も質の悪い三角形 | ○ 保証あり | ○ フロントが出会う場所で質が落ちる | ◎ | ○ 保証はない | ◎ |
| 三角形の並びの整い方 | △ | ◎ 縁沿いが特に良い | ◎ | ○ | ◎ |
| R6 失敗したとき | ◎ 必ず終わる | △ フロントが閉じない | ○ | ◎ 常に有効なメッシュ | ○ |
| パラメータ化 | 必要 | 不要 | 必要 | 不要 | 不要 |

この表から、次のことがわかる。

- A は、縁を固定するという R1 と両立しにくい。A の保証は、縁の分割を許すことが前提である(4.1 節)。
- B と C は、要素の質と並びの整い方で優れる。しかし、失敗したときに有効なメッシュが残らない。
- D は、どの性質にも致命的な弱点がない。
- **D の 4 つの操作は、B や C を採用しても必要になる。** どの方法も、仕上げに平滑化と辺の入れ替えを行うからである。

---

## 6. 局所修正による表面メッシュ生成の手順

### 6.1 方針: 2 段階に分けて構成する

- **第 1 段階**: 局所修正によるリメッシュ(D)を、面パッチごとに、直接法で行う。
- **第 2 段階**: 第 1 段階の結果が 5.2 節の基準に達しない場合に、前進フロント型の点の置き方(B)を加え、第 1 段階の操作を仕上げに使う。

第 1 段階から始める理由は、次の 3 つである。

1. 常に有効なメッシュが得られる方法を、最初の基礎にできる。
2. 第 1 段階の構成要素(投影、4 つの操作、サイズ場、品質の測定)は、第 2 段階でもそのまま使う。
3. 第 2 段階が必要かどうかを、第 1 段階の結果を測ってから判断できる。

**予想される弱点**: 縁沿いの三角形の並びの整い方は、MEGG3D のような前進フロント法に及ばない可能性が高い。その場合は第 2 段階へ進む。

### 6.2 第 1 段階: 局所修正によるリメッシュの手順

4.4 節の方法を、5.1 節の問題に合わせて用いる。面パッチごとに行う。

文献の方法をそのまま用いると不都合が生じた箇所と、文献に定めのない箇所には、独自の処置を定めた。そのような箇所には **[独自の処置]** と記し、理由を添える。

独自の処置に現れるしきい値と回数は、記号で表す。その値は、この文書では定めない。

**手順 0: 準備(全体で 1 回)**
- $S$ の三角形を探すための木(BVH。三角形を箱の階層にまとめたもの)を、面パッチごとに作る。ある点に最も近い $S$ の上の点を、速く求めるために使う。
- サイズ場を作る(6.3 節)。

**手順 1: 稜線を格子点で置き換える**
- 稜線の辺を、格子点の位置で分割する。
- 格子点でない稜線上の頂点を、稜線に沿って縮約して取り除く。
- これ以降、稜線上の辺と頂点は**固定**する。分割も縮約も入れ替えも移動もしない。これで R1 が保たれる。
- 面パッチの縁のうち稜線でない部分(面が途切れる縁など)も、同じく固定する。
- **[独自の処置]** 稜線上の頂点を縮約できないことがある。縮約する辺の両端に、辺の向かいの頂点以外の共通の隣の頂点があると、縮約によってつながりが壊れるためである。その場合は、取り除く頂点とその共通の隣の頂点を結ぶ辺を中点で分割し、縮約をやり直す。入力の三角形が粗く細長いと、この状況が起きる。

**手順 2: 繰り返し**

各回で、次の 4 つの操作を順に行う。$L_e$ は、辺 $e$ の中点でのサイズ場の値である。

| 操作 | 行う条件 | 行わない条件 |
|---|---|---|
| 分割 | $\ell_e > \frac{4}{3}L_e$ | 固定された辺 |
| 縮約 | $\ell_e < \frac{4}{5}L_e$ | 固定された頂点を動かすことになる。周りの三角形が裏返る。つながりが壊れる。長すぎる辺ができる(下記) |
| 入れ替え | 次数のずれの合計 $\sum \lvert d(v) - d^\ast(v) \rvert$ が減る | 固定された辺。入れ替えた先の辺がすでにある。三角形の向きが大きく変わる(下記) |
| 平滑化 | 内側の頂点すべて | 動かすと周りの三角形が裏返る |

- 分割で足した頂点と、平滑化で動かした頂点は、$S$ に投影する(6.4 節)。
- 縮約で「つながりが壊れる」とは、縮約する辺の両端に共通する隣の頂点が、辺の向かいの頂点とちょうど一致しない場合をいう。
- 三角形が「裏返る」とは、操作の後の法線が、操作の前の法線と反対を向く(内積が正でない)こと、または面積が 0 になることをいう。

操作ごとの定めは、次のとおりである。

*縮約で残す頂点*
- 辺の一方の端が固定されていれば、その端を残す。両端が固定されていれば、縮約しない。
- どちらも固定されていなければ、辺の一方の端へつぶす [Botsch ほか 2010]。辺の中点へつぶす方法もあるが [Botsch & Kobbelt 2004]、端へつぶせば投影をやり直さずに済む。
- **[独自の処置]** どちらの端を残すかを、文献は定めていない。番号の小さい端を残す。それができなければ、番号の大きい端を残す。

*縮約でできる辺の長さの制限*
- **[独自の処置]** 縮約する辺の長さが目標の $1/k$ 倍($k = L_e / \ell_e$)であるとき、縮約の後に残る辺が、どれも目標の $k$ 倍未満であれば縮約する。
- 文献の条件は「$\frac{4}{3}L$ より長い辺ができるなら縮約しない」である [Botsch ほか 2010]。この条件をそのまま用いると、きわめて短い辺が残り続けた。入力の細長い三角形の 2 本の長い辺を分割すると、中点どうしがほぼ同じ位置に来る。この 2 点を結ぶ短い辺を縮約すると、周りの辺がわずかに伸びて $\frac{4}{3}L$ を超えるので、縮約が毎回拒まれるためである。
- 上の条件は、辺の長さが目標の $\frac{4}{5}$ 倍に近いとき($k = \frac{5}{4}$)、文献の条件とほぼ同じ($\frac{5}{4}L$)になる。短すぎる度合いが大きい辺ほど、縮約を広く認める。

*理想の次数 $d^\ast$*
- 次数は、面パッチの中で数える。つまり、その面パッチの三角形の辺だけを数える。
- 内側の頂点では 6 とする。
- **[独自の処置]** 固定された頂点では、その面パッチがその頂点で占める角度を 60° で割って四捨五入した値(1 以上)を、その頂点に集まる三角形の数の理想とする。面パッチの縁の頂点では、辺の数は三角形の数より 1 多いので、1 を加える。
- 文献は「縁の頂点で 4」と定める [Botsch & Kobbelt 2004]。これは、まっすぐな縁(角度 180°)の場合であり、上の定めでも $180/60 + 1 = 4$ になる。角点や、折れ曲がった稜線の上の頂点にも、同じ考えで値が定まる。

*入れ替えで三角形の向きが大きく変わる場合*
- **[独自の処置]** 入れ替えの後の 2 枚の三角形のどちらかの法線が、入れ替えの前の 2 枚のどちらかの法線と、角 $\theta_f$ 以上の角をなすとき、入れ替えない。
- 文献は平面に近い面を想定しており、この条件を定めていない。曲がった面で、形を大きく変える入れ替えを防ぐために置いた。

*平滑化*
- 頂点の移動先は、周りの三角形の重心を、三角形の面積と、重心でのサイズ場の値で重みを付けて平均した点とする [Dunyach ほか 2013]。4.4 節の式で、接平面の中の成分だけを取り出して動かす。
- **[独自の処置]** 係数は $\lambda = 1$ とする。頂点は番号の小さい順に 1 つずつ動かし、動かした結果を、次の頂点の計算にすぐ用いる。文献は $\lambda$ の値と、動かす順序を定めていない。

*繰り返しの終わり方*
- **[独自の処置]** 1 回の繰り返しで分割と縮約を行った辺の数が、その面パッチの辺の数の $\varepsilon_s$ 倍以下であれば、その回を「落ち着いた回」とする。落ち着いた回が続けて $N_q$ 回あれば終える。繰り返しの回数には、上限 $N_{\max}$ を置く。
- 文献は「5 回程度」[Botsch & Kobbelt 2004]、または 10 回 [Botsch ほか 2010] と定める。入力の三角形が目標よりはるかに大きいと、分割を繰り返して目標の大きさに達するまでに、それ以上の回数が必要になる。回数を固定すると、目標を小さくしたときに質の悪い三角形が残る。
- 「分割と縮約が 1 回も起きない」ことを終了の条件にすると、終わらない場合がある。一部の辺が、分割と縮約を交互に繰り返し続けるためである。

**手順 3: 仕上げ**
- 辺の入れ替えを、今度は「2 枚の三角形の最小角が大きくなるなら行う」という基準(ドロネーの基準)で当てる。入れ替えが起きなくなるまで繰り返す。繰り返しの回数には、上限 $N_f$ を置く。
- 5.2 節の量を測る。

**決定性の規則**(R6)
- 辺と頂点は、番号の小さい順に処理する。
- 値が同じで選べないときは、番号の小さいほうを選ぶ。
- 乱数は使わない。

**幾何の判定**
- 「裏返るかどうか」のような符号の判定は、丸め誤差で答えが変わらない計算法(厳密な述語)[Shewchuk 1997] を使う。「この値より小さければ 0 とみなす」という定数で済ませない。

### 6.3 サイズ場

第 1 段階では、**縁から決まるサイズ場**を使う(3.2 節の 1)。サイズ場は、面パッチごとに作る。

1. 面パッチの縁の各頂点 $\mathbf{p}_i$ に、その頂点に集まる縁の辺の長さの平均 $h_i$ を割り当てる。稜線の途中の頂点では、両隣の区間の長さの平均になる。
2. 面の内側の点 $\mathbf{x}$ では、
$$ h(\mathbf{x}) = \min\Bigl(h_{\max},\ \min_i \bigl( h_i + g\,\lVert \mathbf{x} - \mathbf{p}_i \rVert \bigr)\Bigr) $$
とする。$g$ は勾配の上限、$h_{\max}$ は全体の上限である。$\mathbf{p}_i$ は、その面パッチの縁の頂点だけを取る。

この式は、3.3 節の勾配の制限を必ず満たす(各項が傾き $g$ の円錐で、その最小値を取っているため)。凸な領域では、これが勾配の制限を満たす最大のサイズ場である [Persson 2006]。縁が細かければその近くは細かく、縁から離れるにつれて粗くなるサイズ場になる。

- **[独自の処置]** $\mathbf{p}_i$ を、その面パッチの縁の頂点に限る。薄い板の表と裏のように、別の面パッチの縁が直線距離で近くにあっても、その影響を受けないようにするためである。
- **[独自の処置]** 角点のように 3 本以上の縁の辺が集まる頂点では、$h_i$ を、集まる辺すべての長さの平均とする。

**既知の限界**: 距離を直線距離で測っているので、同じ面パッチの中で「直線では近いが、面に沿うと遠い」場所があると、必要以上に細かくなる。この限界を除くには、直線距離の代わりに、面に沿った距離を使う。

曲率と近接によるサイズ場(3.2 節の 2 と 3)は、この版では扱わない。

### 6.4 面への投影

新しい頂点や動かした頂点を、$S$ の上に戻す操作である。

- **方法**: BVH を使って、その点に最も近い $S$ の三角形と、その三角形の上で最も近い点を求める。
- **探す範囲**: 探す対象を、その頂点が属する面パッチの三角形に限る。稜線の向こう側の面に点が移ってしまうのを防ぐためである。
- **既知の限界**: STL は平らな三角形の集まりなので、円柱のような面では、頂点は「本来の曲面」ではなく「それを粗く近似した多面体」の上に載る。改善するには、$S$ の三角形の上に、頂点の位置と法線に合う曲がった面を当てはめる方法がある [Vlachos ほか 2001]。これは、稜線をスプラインで補間する問題と共通の課題である。

### 6.5 第 2 段階: 前進フロント型の点配置(必要な場合)

前進フロント型の点の置き方を、次のどちらかの方法で加える。

- **(a) 直接法の前進フロント**: 4.2 節のとおり、縁から内側へ三角形を積む [Ito & Nakahashi 2002]。
- **(b) フロント順に点だけを置く**: 縁から内側へ、層ごとに理想の位置へ点だけを置き、つなぎ方は辺の入れ替えに任せる。4.3 節の考えを直接法に適用したものである。

(b) を優先する。交差の判定が必要なく、第 1 段階の操作をそのまま使えるからである。

---

## 7. 参考文献

### ドロネー三角形分割(1〜2章)
- [Delaunay 1934] B. Delaunay, "Sur la sphère vide. A la mémoire de Georges Voronoï," Bulletin de l'Académie des Sciences de l'URSS, VII série, Classe des sciences mathématiques et naturelles, no. 6, pp. 793–800, 1934.
- [Lawson 1977] C. L. Lawson, "Software for C¹ surface interpolation," in *Mathematical Software III* (J. R. Rice, ed.), Academic Press, pp. 161–194, 1977. [DOI](https://doi.org/10.1016/B978-0-12-587260-7.50011-X)
- [Bowyer 1981] A. Bowyer, "Computing Dirichlet tessellations," The Computer Journal 24(2), pp. 162–166, 1981. [DOI](https://doi.org/10.1093/comjnl/24.2.162)
- [Watson 1981] D. F. Watson, "Computing the n-dimensional Delaunay tessellation with application to Voronoi polytopes," The Computer Journal 24(2), pp. 167–172, 1981. [DOI](https://doi.org/10.1093/comjnl/24.2.167)
- [Lee & Lin 1986] D. T. Lee, A. K. Lin, "Generalized Delaunay triangulation for planar graphs," Discrete & Computational Geometry 1, pp. 201–217, 1986. [DOI](https://doi.org/10.1007/BF02187695)
- [Chew 1989] L. P. Chew, "Constrained Delaunay triangulations," Algorithmica 4, pp. 97–108, 1989. [DOI](https://doi.org/10.1007/BF01553881)
- [Clarkson & Shor 1989] K. L. Clarkson, P. W. Shor, "Applications of random sampling in computational geometry, II," Discrete & Computational Geometry 4, pp. 387–421, 1989. [DOI](https://doi.org/10.1007/BF02187740)
- [Guibas ほか 1992] L. J. Guibas, D. E. Knuth, M. Sharir, "Randomized incremental construction of Delaunay and Voronoi diagrams," Algorithmica 7, pp. 381–413, 1992. [DOI](https://doi.org/10.1007/BF01758770)
- [Shewchuk 1997] J. R. Shewchuk, "Adaptive precision floating-point arithmetic and fast robust geometric predicates," Discrete & Computational Geometry 18(3), pp. 305–363, 1997. [DOI](https://doi.org/10.1007/PL00009321)
- [Shewchuk 2002b] J. R. Shewchuk, "What is a good linear finite element? Interpolation, conditioning, anisotropy, and quality measures," 2002. [著者のページ](https://people.eecs.berkeley.edu/~jrs/papers/elemj.pdf)
- [Shewchuk 2012] J. R. Shewchuk, "Lecture notes on Delaunay mesh generation," University of California at Berkeley, 2012. [著者のページ](https://people.eecs.berkeley.edu/~jrs/meshpapers/delnotes.pdf)
- [Syrakos ほか 2017] A. Syrakos, S. Varchanis, Y. Dimakopoulos, A. Goulas, J. Tsamopoulos, "A critical analysis of some popular methods for the discretisation of the gradient operator in finite volume methods," Physics of Fluids 29, 127103, 2017. [arXiv:1606.05556](https://arxiv.org/abs/1606.05556)

### 曲面とサイズ場(3章)
- [Borouchaki ほか 2000] H. Borouchaki, P. Laug, P.-L. George, "Parametric surface meshing using a combined advancing-front generalized Delaunay approach," Int. J. Numer. Methods Eng. 49(1–2), pp. 233–259, 2000.
- [Borouchaki ほか 1998] H. Borouchaki, F. Hecht, P. J. Frey, "Mesh gradation control," Int. J. Numer. Methods Eng. 43(6), pp. 1143–1165, 1998.
- [Persson 2006] P.-O. Persson, "Mesh size functions for implicit geometries and PDE-based gradient limiting," Engineering with Computers 22(2), pp. 95–109, 2006. [DOI](https://doi.org/10.1007/s00366-006-0014-1)
- [Remacle ほか 2010] J.-F. Remacle, C. Geuzaine, G. Compère, E. Marchandise, "High-quality surface remeshing using harmonic maps," Int. J. Numer. Methods Eng. 83(4), pp. 403–425, 2010. [DOI](https://doi.org/10.1002/nme.2824)

### ドロネー細分化(4.1)
- [Chew 1993] L. P. Chew, "Guaranteed-quality mesh generation for curved surfaces," Proc. 9th Annual Symposium on Computational Geometry, ACM, pp. 274–280, 1993. [DOI](https://doi.org/10.1145/160985.161150)
- [Bern ほか 1994] M. Bern, D. Eppstein, J. Gilbert, "Provably good mesh generation," J. Comput. Syst. Sci. 48(3), pp. 384–409, 1994. [DOI](https://doi.org/10.1016/S0022-0000(05)80059-5)
- [Ruppert 1995] J. Ruppert, "A Delaunay refinement algorithm for quality 2-dimensional mesh generation," J. Algorithms 18(3), pp. 548–585, 1995. [DOI](https://doi.org/10.1006/jagm.1995.1021)
- [Shewchuk 2002a] J. R. Shewchuk, "Delaunay refinement algorithms for triangular mesh generation," Computational Geometry 22(1–3), pp. 21–74, 2002. [DOI](https://doi.org/10.1016/S0925-7721(01)00047-5)
- [Boissonnat & Oudot 2005] J.-D. Boissonnat, S. Oudot, "Provably good sampling and meshing of surfaces," Graphical Models 67(5), pp. 405–451, 2005. [DOI](https://doi.org/10.1016/j.gmod.2005.01.004)

### 前進フロント法とフロンタル・ドロネー(4.2、4.3)
- [Peraire ほか 1987] J. Peraire, M. Vahdati, K. Morgan, O. C. Zienkiewicz, "Adaptive remeshing for compressible flow computations," J. Comput. Phys. 72(2), pp. 449–466, 1987. [DOI](https://doi.org/10.1016/0021-9991(87)90093-3)
- [Löhner & Parikh 1988] R. Löhner, P. Parikh, "Generation of three-dimensional unstructured grids by the advancing-front method," Int. J. Numer. Methods Fluids 8(10), pp. 1135–1149, 1988. [DOI](https://doi.org/10.1002/fld.1650081003)
- [Rebay 1993] S. Rebay, "Efficient unstructured mesh generation by means of Delaunay triangulation and Bowyer–Watson algorithm," J. Comput. Phys. 106(1), pp. 125–138, 1993. [DOI](https://doi.org/10.1006/jcph.1993.1097)
- [Marcum & Weatherill 1995] D. L. Marcum, N. P. Weatherill, "Unstructured grid generation using iterative point insertion and local reconnection," AIAA J. 33(9), pp. 1619–1625, 1995. [DOI](https://doi.org/10.2514/3.12701)
- [Marcum 2001] D. L. Marcum, "Efficient generation of high-quality unstructured surface and volume grids," Engineering with Computers 17(3), pp. 211–233, 2001. [DOI](https://doi.org/10.1007/PL00013386)
- [Ito & Nakahashi 2002] Y. Ito, K. Nakahashi, "Direct surface triangulation using stereolithography data," AIAA J. 40(3), pp. 490–496, 2002. [DOI](https://doi.org/10.2514/2.1672)
- [Ito 2013] Y. Ito, "Challenges in unstructured mesh generation for practical and efficient computational fluid dynamics simulations," Computers & Fluids 85, pp. 47–52, 2013. [DOI](https://doi.org/10.1016/j.compfluid.2012.09.031) / [著者版(JAXA)](https://jaxa.repo.nii.ac.jp/record/22356/files/PA2012074.pdf)
- [Remacle ほか 2013] J.-F. Remacle, F. Henrotte, T. Carrier-Baudouin, E. Béchet, E. Marchandise, C. Geuzaine, T. Mouton, "A frontal Delaunay quad mesh generator using the L∞ norm," Int. J. Numer. Methods Eng. 94(5), pp. 494–512, 2013. [著者版](https://gmsh.info/doc/preprints/gmsh_quad2_preprint.pdf)
- [Engwirda & Ivers 2016] D. Engwirda, D. Ivers, "Off-centre Steiner points for Delaunay-refinement on curved surfaces," Computer-Aided Design 72, pp. 157–171, 2016. [DOI](https://doi.org/10.1016/j.cad.2015.10.007) / [arXiv:1501.04002](https://arxiv.org/abs/1501.04002)
- [Garner ほか 2026] K. Garner, D. Marcum, N. Chrisochoides, "Parallelizing legacy mesh generation software: lessons learned from a pseudo-constrained parallel data refinement approach for advancing front local reconnection," 2026. [arXiv:2607.12253](https://arxiv.org/abs/2607.12253)
- [Gmsh マニュアル] C. Geuzaine, J.-F. Remacle, *Gmsh Reference Manual*, 4.15.2 版, 2026, "Choosing the right unstructured algorithm." [gmsh.info](https://gmsh.info/doc/texinfo/gmsh.html)

### 局所修正によるリメッシュ(4.4)
- [Botsch & Kobbelt 2004] M. Botsch, L. Kobbelt, "A remeshing approach to multiresolution modeling," Eurographics Symposium on Geometry Processing, 2004. [著者版](https://www.graphics.rwth-aachen.de/media/papers/remeshing1.pdf)
- [Botsch ほか 2010] M. Botsch, L. Kobbelt, M. Pauly, P. Alliez, B. Lévy, *Polygon Mesh Processing*, A K Peters, 2010(6.5.3 節 Incremental Remeshing)。
- [Dunyach ほか 2013] M. Dunyach, D. Vanderhaeghe, L. Barthe, M. Botsch, "Adaptive remeshing for real-time mesh deformation," Eurographics 2013 Short Papers, pp. 29–32, 2013. [著者版](https://cg.cs.tu-dortmund.de/publications/2013-remeshing.pdf)。しきい値は著者版の表記に従う。出版された版では $\frac{4}{5}$ と $\frac{4}{3}$ が入れ替わって印刷されている。
- [Dapogny ほか 2014] C. Dapogny, C. Dobrzynski, P. Frey, "Three-dimensional adaptive domain remeshing, implicit domain meshing, and applications to free and moving boundary problems," J. Comput. Phys. 262, pp. 358–378, 2014. [DOI](https://doi.org/10.1016/j.jcp.2014.01.005)
- [Bern 2020] "Remeshing," 3D Geometry Processing 講義スライド, University of Bern, 2020. [スライド](https://slides.cgg.unibe.ch/GP20/09_Remeshing.html)
- [Vlachos ほか 2001] A. Vlachos, J. Peters, C. Boyd, J. L. Mitchell, "Curved PN triangles," ACM Symposium on Interactive 3D Graphics, pp. 159–166, 2001. [DOI](https://doi.org/10.1145/364338.364387)

### 変分法(4.5)
- [Lloyd 1982] S. P. Lloyd, "Least squares quantization in PCM," IEEE Trans. Inf. Theory 28(2), pp. 129–137, 1982. [DOI](https://doi.org/10.1109/TIT.1982.1056489)
- [Du ほか 1999] Q. Du, V. Faber, M. Gunzburger, "Centroidal Voronoi tessellations: applications and algorithms," SIAM Review 41(4), pp. 637–676, 1999. [DOI](https://doi.org/10.1137/S0036144599352836)
- [Chen & Xu 2004] L. Chen, J. Xu, "Optimal Delaunay triangulations," J. Comput. Math. 22(2), pp. 299–308, 2004.
- [Alliez ほか 2005] P. Alliez, D. Cohen-Steiner, M. Yvinec, M. Desbrun, "Variational tetrahedral meshing," ACM Trans. Graph. 24(3), pp. 617–625, 2005. [DOI](https://doi.org/10.1145/1073204.1073238)
- [Liu ほか 2009] Y. Liu, W. Wang, B. Lévy, F. Sun, D.-M. Yan, L. Lu, C. Yang, "On centroidal Voronoi tessellation — energy smoothness and fast computation," ACM Trans. Graph. 28(4), Article 101, 2009. [DOI](https://doi.org/10.1145/1559755.1559758)
- [Yan ほか 2009] D.-M. Yan, B. Lévy, Y. Liu, F. Sun, W. Wang, "Isotropic remeshing with fast and exact computation of restricted Voronoi diagram," Computer Graphics Forum 28(5), pp. 1445–1454, 2009. [DOI](https://doi.org/10.1111/j.1467-8659.2009.01521.x)

### そのほか(4.6〜4.8)
- [Jakob ほか 2015] W. Jakob, M. Tarini, D. Panozzo, O. Sorkine-Hornung, "Instant field-aligned meshes," ACM Trans. Graph. 34(6), 2015. [DOI](https://doi.org/10.1145/2816795.2818078)
- [Hu ほか 2018; 2020] Y. Hu, Q. Zhou, X. Gao, A. Jacobson, D. Zorin, D. Panozzo, "Tetrahedral meshing in the wild," ACM Trans. Graph. 37(4), Article 60, 2018. [DOI](https://doi.org/10.1145/3197517.3201353) / Y. Hu, T. Schneider, B. Wang, D. Zorin, D. Panozzo, "Fast tetrahedral meshing in the wild," ACM Trans. Graph. 39(4), 2020. [DOI](https://doi.org/10.1145/3386569.3392385)
- [Lei ほか 2024] N. Lei, Z. Li, Z. Xu, Y. Li, X. Gu, "What's the situation with intelligent mesh generation: a survey and perspectives," IEEE Trans. Vis. Comput. Graph. 30(8), pp. 4997–5017, 2024. [DOI](https://doi.org/10.1109/TVCG.2023.3281781) / [arXiv:2211.06009](https://arxiv.org/abs/2211.06009)
- [Ouyang ほか 2026] X. Ouyang, L. Tian, W. Dai, X. Sun, J. Wang, C. Xu, "A feature-preserving quadrilateral-dominant surface mesh generation method with curvature adaptation via Cartesian grid front projection," Engineering with Computers 42(1), Article 24, 2026. [DOI](https://doi.org/10.1007/s00366-025-02240-x)
