# diatomspec

分光定数から二原子分子の回転・振動・電子スペクトルを計算する Python パッケージです。デスクトップ GUI も付いています。計算方式は 2 つあり、同じ入力ファイルから切り替えて使えます。

- **方式B（既定）：有効ハミルトニアン**（PGOPHER などと同じ方式）。各振動準位 v の回転構造を、分光定数から組んだ Hund の場合 (a) 基底の行列を J ごとに対角化して求めます。入力した定数がそのまま準位に反映されます。
- **方式A：Duo 連携**（コマンドとライブラリのみ。GUI は v1.2.1 から方式Bだけです）。定数からポテンシャル曲線と結合曲線を作って [Duo](https://github.com/ExoMol/Duo) の入力を生成し、Duo で変分計算した線リストを読み込みます。振動と回転の相互作用（遠心力歪み、J に依存する FCF）や、高い振動準位まで、曲線から一貫して計算されます。

![N2 second positive system](docs/n2_sps.png)

## できること

| 項目 | 内容 |
|---|---|
| 対象 | 任意の ²ˢ⁺¹Λ 状態（Σ±, Π, Δ …、一重項〜多重項、整数/半整数 J） |
| 有効ハミルトニアン | T, B, D, H, A, A_D, λ, λ_D, γ, γ_D, Λ型二重項 o, p, q, p_D, q_D |
| パリティ | σ_v 固有基底でブロック対角化。e/f と全パリティ ± を厳密に分離 |
| 定数の入力 | Dunham 型の平衡定数（Te, ωe, ωexe, …, Be, αe, …）と、v ごとの値の両方。v ごとの値が優先 |
| 線強度 | 固有ベクトルと 3j 記号から計算するので、中間結合（(a)–(b)）の HLF やサテライト枝も自動的に出る |
| 振動 | 定数から RKR ポテンシャル（または Morse）を作り、sinc-DVR で FCF を計算。μ(r) の多項式も指定可。バンド強度の直接指定も可 |
| 強度 | 発光（ν⁴ または ν³、T_rot と T_vib の 2 温度、または振動分布を直接指定）。吸収はコマンドラインと Python からのみ |
| 核スピン | 等核分子の s/a 統計重み（ボソン・フェルミオン） |
| 出力 | 線リスト CSV、合成スペクトル（Gauss / Lorentz / Voigt、空気波長 / 真空波長 / 波数） |

## インストールと実行

```powershell
pip install numpy scipy matplotlib
python -m diatomspec examples/n2_sps.toml --lines lines.csv --spectrum spec.csv --plot spec.png
python -m diatomspec examples/n2_sps.toml --method A --plot spec_duo.png   # 方式A（Duo）
python examples/plot_n2_sps.py      # docs/n2_sps.png を再生成
python -m unittest discover -s tests -t .
```

## GUI（デスクトップ版）

![GUI](docs/gui.png)

**Windows で Python なしで使う**：[Releases](https://github.com/keipero/diatomspec/releases) から `diatomspec-1.3.0-win64.zip` をダウンロードし、すべて展開してから `diatomspec.exe` を起動します。コード署名はしていないので、初回に Windows の警告が出ることがあります。

**Python から使う**（リポジトリのフォルダで）：

```powershell
pip install ".[gui]"
diatomspec-gui                        # または python -m diatomspec.gui
python -m diatomspec.gui --system OH_AX
python -m diatomspec.gui examples/n2_sps.toml
```

- 発光系ライブラリの 33 系を選ぶか、TOML の入力ファイルを開いて計算します。
- 回転温度、振動温度、線幅、範囲を変えると、グラフがすぐに更新されます（線リストは計算し直しません）。v′、v″、J の上限を変えたときは「線リストを計算」を押します。
- 実測スペクトル（2列のテキストまたは CSV）を重ね、残差を表示できます。倍率と一定のベースラインは最小二乗で自動調整します。
- 「実測とフィット」タブで、複数の発光系を同時にフィットし、系ごとの成分に分けて表示できます（v1.1.0 から。下の「実測スペクトルのフィッティング」を参照）。
- 「ファイル」タブで、フォルダ内のスペクトルファイル（.csv .txt .dat .asc .tsv）を一覧にできます。クリック（または ↑↓）で点線のプレビューを重ね、ダブルクリック（または Enter）で実測スペクトルとして読み込みます。右クリックで水銀灯のデータとしても読み込めます。名前で絞り込み（スペース区切りで複数語）、名前・更新日時・大きさで並べ替えでき、最後に開いたフォルダを覚えています。
- 「ファイル」→「作業状態を保存…」で、計算の設定、実測スペクトル、飽和の設定、フィットする系とその設定、校正（水銀線の選択を含む）、ファイル一覧のフォルダを1つの JSON ファイルに保存します。「作業状態を開く…」で復元でき、保存時にフィットしていれば、フィットもやり直します。ファイルの場所は、作業状態のファイルからの相対パスと絶対パスの両方で記録します。データのフォルダごと移動しても開けます。`python -m diatomspec.gui 作業状態.json` でも開けます。フィットの結果そのものは保存しません。結果を残すときは「結果を CSV に保存…」を使ってください。
- 「校正」タブで、波長分解能・波長軸・相対感度を校正できます（v1.2.0 から。下の「分光器の校正」を参照）。
- 配色は黒基調です。「表示」→「明るい配色」で切り替えられます。
- 線の一覧は並べ替えと絞り込みができます。行を選ぶと、グラフ上に位置が表示されます。
- スペクトル、線リスト（CSV）、グラフ（PNG）を保存できます。
- GUI は常に方式B（有効ハミルトニアン）で計算します。方式A（Duo）は v1.2.1 で GUI から外しました。使うときは、下の「方式A（Duo 連携）」のコマンドを使ってください。

## 実測スペクトルのフィッティング

1つまたは複数の発光系を重ね合わせ、系ごとの回転温度・振動温度・強度を、共通の線幅・波長のずれ・ベースラインと一緒に最小二乗で求めます。

```powershell
python -m diatomspec.fit measured.csv --systems OH_AX N2_SPS --fwhm 0.1 --range 306 318
python -m diatomspec.fit data/*.csv --systems N2p_FNS N2_SPS --fwhm 0.1 --out results   # 一括処理
```

```python
from diatomspec import fit
x, y = fit.read_spectrum("measured.csv")
r = fit.fit_systems(x, y, ["OH_AX", "N2_SPS"], fwhm=0.1, range=(306, 318), baseline=1)
print(r.report())
r.components[0].curve            # 系ごとの成分
xs, ys, n = fit.deconvolve(x, y, r.fwhm)
```

- `--free-vib`：v′ ごとの占有数を独立に求めます（振動分布がボルツマン分布でない場合）。値は各 v′ の最低準位の占有数の比で、`vib_population` にそのまま使えます。
- `--share-T-rot`：回転温度を全系で共通にします。`--exclude 308.5 309`：原子線などの範囲を除きます。`--lorentz 0.02`：フォークト形にします。
- 誤差は最小二乗の統計誤差（1σ）です。残差に系統的なずれがあるときは、その分だけ広げます。分子定数、感度補正、モデルの仮定による誤差は含みません。
- **飽和の検出**：生のカウントから、飽和した（または飽和しかけた）点を見つけ、フィットと校正から除きます。GUI ではグラフに赤い帯で示します。目安は次の3つです。どれかに当てはまると、飽和レベルの 95 % 以上の点と、その両隣の1点を使いません。
  - 最大値が A/D 変換の上限（12〜20 ビット）に2点以上ある
  - 離れた複数のピークが同じ高さ（0.5 % 以内）で頭打ちになっていて、どの頂点も平らになっている
  - 最も高いピークの頂点が、その幅のピークにしては平らすぎる（バンドヘッドは急な側の幅で判断）

  経験則による判定なので、見逃しや誤検出はありえます。検出器の飽和レベルが分かっている場合は、GUI の「飽和」で「レベルを指定」を選ぶか、コマンドで `--saturation 65535` のように指定してください。`--saturation off` で検出を止められます。
- 範囲内にない系や決まらない温度は「注意」として表示します。
- **強度は、分光器の相対感度を補正したものを使ってください。** 補正していないと温度がずれますが、フィットでは検出できません。
- 回転分布はボルツマン分布を仮定します。OH(A) のように高い回転準位が過剰なことがある系では、残差を確かめてください。
- 自己吸収と、画素の幅による平均化は考慮していません。
- デコンボリューション（Richardson–Lucy 法）は線を見分けるための表示用です。雑音のレベルに達すると反復を止めます。温度はフィットから求めてください。

合成スペクトル（OH A–X 900 K ＋ N₂ SPS 450 K、306〜318 nm、画素 0.03 nm）での確認：雑音なしでは回転温度が 2 K 以内で戻ります。最大値の 2 % の雑音を加えた 60 回では、平均が 900.5 K と 452.9 K、ばらつきが 10 K と 41 K で、表示される誤差とほぼ合いました。実測では、放電の N₂ SPS＋N₂⁺ FNS のスペクトル1本で、校正後の残差が最大値の 0.73 % rms になることを確かめました。温度が正しいかどうかは、別の方法とは比べていません。

## 分光器の校正（波長分解能・波長軸・感度）

GUI の「校正」タブ、または次のコマンドで使えます（空気中の波長 nm のデータが対象です）。

```powershell
python -m diatomspec.calibrate plasma.csv --lamp mercury.csv --systems N2_SPS N2p_FNS --save calibration.json --out corrected.csv
```

| 校正 | 方法 | 注意 |
|---|---|---|
| 波長分解能 | 水銀灯の輝線にガウス関数を当てはめ、半値全幅を求めます | 放電と同じスリット幅で測ったデータを使ってください |
| 波長軸 | 強いバンドヘッドごとに狭い範囲で計算スペクトルを合わせ、ずれを多項式（既定は2次）で表します。水銀輝線も基準にできます | ぼけた頭の頂点は頭の位置と一致しないため、頂点の波長は直接使いません |
| 相対感度 | 同じ v′ から出るバンドの強度比は A 係数の比で決まるので、測定との差から感度曲線を求めます（分岐比法） | 使ったバンドの範囲（例：337～427 nm）だけ有効です。検出器の飽和、自己吸収、バンドの重なりがあると誤ります |

- 感度の式の次数は、ばらつきが 10 % 以下になる最小の次数を自動で選びます。強度比の数が少ないと、良し悪しは確かめられません。結果の「ずれ」の列を見てください。可能なら標準光源での校正を優先してください。
- 感度の基準は、計算と同じ「エネルギー強度」です。暗電流などの一定の底上げ（既定はデータの 5 パーセンタイル）を引いてから割ります。
- A 係数で裏付けがあるのは `N2_SPS` と `N2p_FNS` です。Gilmore ら (1992) の A 係数（Keilhauer ら astro-ph/0511153 の引用）を再現する遷移モーメント関数 `tdm_poly` を入れてあり、主要バンドの比は 3 % 以内で一致します。**他の系は、遷移モーメントが一定という近似なので、感度校正には使わないでください**。
- 水銀線は自動で選びます。近くの弱い線と重なる線（313.15、313.18、366.33、434.75 nm）、頂点が平らな（飽和した）線、当てはめが外れた線は使いません。線幅は、使った線の幅の中央値です。
- 使う線は自分でも選べます。GUI では、校正の結果の表のチェックを外すと、線幅と、水銀輝線から求めた波長軸の補正をすぐに計算し直します（「使う水銀線を選ぶ」で表を出し直せます）。コマンドでは `--lamp-exclude 365.02 404.66` で外し、`--lamp-include 366.33` で自動では外す線を加えます。使った線は校正ファイルに記録されます。飽和しかけの強い線や、解析する波長から遠い線を外すときに使ってください。
- 水銀線の波長は NIST の表の値です。334.148 nm と 407.784 nm だけは、この表にないため一次資料で確認できていません。

## 入力ファイル（TOML）

```toml
[molecule]
masses_amu = [14.0030740048, 14.0030740048]   # または reduced_mass_amu
homonuclear = true
nuclear_spin = 1.0

[states.C]
Lambda = 1
S = 1
gu = "u"                 # 等核分子では必須。Σ 状態には reflection = "+" / "-"
[states.C.equilibrium]   # Te, we, wexe, weye, weze, Be, alphae, gammae, De, betae, He
Te = 89136.88
we = 2047.17
Be = 1.8247
A  = 39.2                # 微細構造定数はスカラー、または (v+1/2) の多項式係数 [a0, a1, ...]
[states.C.levels.0]      # v ごとの上書き。キー: T B D H A A_D lambda lambda_D gamma gamma_D o p q p_D q_D
A = 39.47

[simulation]
mode = "emission"        # "emission" | "absorption"
T_rot = 350.0
T_vib = 3000.0
Jmax = 60
[[simulation.transitions]]
upper = "C"
lower = "B"
v_upper = [0, 1, 2]
v_lower = [0, 1, 2, 3]
[simulation.spectrum]
axis = "wavelength_air"
range = [290.0, 410.0]
fwhm = 0.10
```

## 同梱の入力例（文献値）

| ファイル | 系 | 定数の出典 |
|---|---|---|
| [examples/n2_sps.toml](examples/n2_sps.toml) | N₂ 第 2 正帯 C³Πᵤ → B³Πg | B: Western et al. (2018) の v ごとの全定数（v = 0–9）。C: Huber & Herzberg（NIST WebBook 経由）、A = 39.2（Budó） |
| [examples/n2_fps.toml](examples/n2_fps.toml) | N₂ 第 1 正帯 B³Πg → A³Σᵤ⁺ | A（v = 0–8）、B（v = 0–9）: Western et al. (2018) の v ごとの全定数 |
| [examples/n2p_fns.toml](examples/n2p_fns.toml) | N₂⁺ 第 1 負帯 B²Σᵤ⁺ → X²Σg⁺ | Huber & Herzberg（NIST WebBook 経由）、γ: Colbourn & Douglas (1977) |
| [examples/oh_ax.toml](examples/oh_ax.toml) | OH A²Σ⁺ → X²Πᵢ（306 nm 系） | Huber & Herzberg（NIST WebBook 経由）。X は Maillard ら (1976) の v 依存の A, p, q, D、A は Moore & Richards (1971) の γ_v。ν₀₀ = 32402.39 cm⁻¹ |
| [examples/cn_violet.toml](examples/cn_violet.toml) | CN 紫外系 B²Σ⁺ → X²Σ⁺ | Huber & Herzberg（NIST WebBook 経由）、γ₀: X は 0.00725（マイクロ波）、B は 0.01565（Cook & Levy 1973） |

- Western, Carter-Blatchford, Crozet, Ross, Morville, Tokaryk, "The spectrum of N₂ from 4,500 to 15,700 cm⁻¹ revisited with PGOPHER", JQSRT 219 (2018), Tables 1–2（arXiv:1905.02528）
- K. P. Huber and G. Herzberg, *Constants of Diatomic Molecules* (1979)（NIST Chemistry WebBook）

各ファイルの冒頭に、値の出典と換算方法（エネルギー原点の合わせ方など）を書いてあります。

> **注意（C³Πᵤ）**: Roux, Michaud & Vervloet, J. Mol. Spectrosc. 158, 270 (1993) の C³Πᵤ の v ごとの定数（λ, γ, o, p, q）は入手できなかったため、0 にしてあります。De も H&H に記載がないため、Kratzer の式による推定値を使っています。論文を入手したら `[states.C.levels.v]` に書き加えてください。
>
> **注意（FPS）**: B–A の電子遷移モーメントは r に強く依存します。既定の「モーメント一定（FCF のみ）」ではバンド間の強度比が定量的になりません。`tdm_poly` または `band_strength` で与えてください。

### 文献のバンドヘッドとの比較（FWHM 0.10 nm の合成スペクトルのピーク位置、空気波長 nm）

文献値は Lofthus & Krupenie, J. Phys. Chem. Ref. Data 6, 113 (1977) の Table 28（FPS）、29（SPS）、42（FNS）です（Pearse & Gaydon などのデータの集成）。

| 系 | バンド | 計算 | 文献 |
|---|---|---|---|
| SPS | 0-0 / 0-1 / 0-2 / 1-0 / 2-0 | 337.08 / 357.63 / 380.42 / 315.86 / 297.63 | 337.13 / 357.69 / 380.49 / 315.93 / 297.68 |
| FPS | 2-0 / 3-1 / 4-2 | 775.32 / 762.62 / 750.42 | 775.37 / 762.68 / 750.47 |
| FNS | 0-0 / 0-1 / 1-0 / 0-2 | 391.40 / 427.78 / 358.20 / 470.90 | 391.44 / 427.81 / 358.21 / 470.92 |

SPS が系統的に 0.05〜0.07 nm（約 5 cm⁻¹）短波長側にずれているのは、C³Πᵤ の微細構造定数が 0 であることと、H&H の T 値の原点の定義の違いによると考えられます。

![N2 first positive system](docs/n2_fps.png)
![N2+ first negative system](docs/n2p_fns.png)

### 窒素以外の分子（OH, CN）

同じプログラムで、異核分子の 2 例を計算しました（方式B、空気波長 nm）。

| 系 | 比較の対象 | 計算 | 文献 |
|---|---|---|---|
| OH A–X (0,0) | R1 / R2 / Q1 / Q2 の頭 | 306.379 / 306.780 / 307.844 / 308.986 | 306.357 / 306.776 / 307.844 / 308.986（Dieke & Crosswhite、de Izarra 2000 による引用） |
| CN B–X | 0-0 / 1-1 / 2-2 / 0-1 / 1-0 の P 枝の頭 | 388.30 / 387.13 / 386.19 / 421.57 / 359.02 | 388.34 / 387.14 / 386.19 / 421.60 / 359.04 |

- OH は、Dieke & Crosswhite の線の表（de Izarra 2000 の表、113 本）とも照合しました。99 本が上準位エネルギー 1.5 cm⁻¹ 以内で対応し、線位置の差は中央値 0.007 nm、rms 0.020 nm、最大 0.048 nm です。上準位エネルギーは中央値 −0.03 cm⁻¹ で一致しており、ずれは J″ ≈ 15〜19 の X²Π 準位（A_D などの遠心力補正を入れていない）に集中しています。
- de Izarra の本文は R1 の頭を「306.537 nm」と書いていますが、同じ論文の要旨（306.357 nm）と線の表から、数字の入れ替わった誤記と判断しました。
- 方式A でも両系とも方式Bと同じ線の組（OH 1024 本、CN 4302 本）が得られます。曲線補正後の線位置の差（rms）は、CN が 0.2〜0.4 cm⁻¹、OH が 0.5〜2 cm⁻¹ です。OH は v ごとの定数が 2 準位分しかなく、非調和性も強いため、RKR ポテンシャルの精度が下がります。

![OH A-X](docs/oh_ax.png)
![CN violet](docs/cn_violet.png)

## 発光系ライブラリ（名前で呼び出し）

主要な二原子分子の発光系 33 種の定数を [diatomspec/data/systems](diatomspec/data/systems) にまとめてあり、名前で呼び出して計算できます。

```python
from diatomspec import systems
systems.list_systems()                                   # 一覧
r = systems.simulate("C2_Swan", T_rot=4000, T_vib=6000, fwhm=0.1)
r["x"], r["y"], r["lines"]                               # スペクトルと線リスト
cfg = systems.load_system("OH_AX")                       # 入力の辞書（自由に編集可）
```

```powershell
python -m diatomspec --list-systems
python -m diatomspec --system NH_AX --T-rot 3000 --fwhm 0.05 --plot nh.png
```

| 分子 | 系（キー） |
|---|---|
| N₂ | `N2_SPS`（C–B）、`N2_FPS`（B–A） |
| N₂⁺ | `N2p_FNS`（B–X）、`N2p_Meinel`（A–X） |
| OH | `OH_AX` |
| CN | `CN_violet`（B–X）、`CN_red`（A–X） |
| CH | `CH_AX`（431 nm）、`CH_BX`（389 nm）、`CH_CX`（314 nm） |
| C₂ | `C2_Swan`（d–a）、`C2_DeslandresDAzambuja`（C–A）、`C2_Mulliken`（D–X）、`C2_Phillips`（A–X） |
| CO | `CO_Angstrom`（B–A）、`CO_3rdPositive`（b–a）、`CO_4thPositive`（A–X、真空紫外） |
| NO | `NO_gamma`（A–X）、`NO_beta`（B–X） |
| O₂ / O₂⁺ | `O2_SchumannRunge`（B–X）、`O2p_FNS`（b–a） |
| NH | `NH_AX` |
| AlO | `AlO_BX` |
| CO⁺ | `COp_CometTail`（A–X、comet-tail）、`COp_1stNegative`（B–X） |
| H₂ | `H2_Fulcher`（d–a、Q 枝のみ） |
| BH / SiH | `BH_AX`（433 nm）、`SiH_AX`（414 nm） |
| SiO / PN | `SiO_AX`、`PN_AX`（紫外） |
| MgO | `MgO_BX`（500 nm） |
| AlCl / BCl | `AlCl_AX`（261 nm）、`BCl_AX`（272 nm） |

- **定数の出典**：N₂ の 2 系・N₂⁺ FNS・OH・CN violet は `examples/` の詳しい入力（v ごとの定数）をそのまま使っています。残りの 28 系は [tools/build_systems.py](tools/build_systems.py) が NIST WebBook の Huber–Herzberg の表（[tools/nist_diatomic.py](tools/nist_diatomic.py) で取得）から生成したもの（CO⁺ だけは WebBook に表がないため書籍 p.170 から転記）で、スピン–軌道定数 A、λ、γ、Λ型二重項 q は表の脚注から手で写し、各ファイルの `[system].notes` に脚注番号を書いてあります。 高次の振動・回転項も脚注にしかないため、同じく手で加えています。WebBook 側の誤り・欠落（CO A¹Π の高次項、H₂ d の De、MgO B の Te、BH のΛ型二重項）は、書籍の紙面を見て直しました。
- **位置の決め方**：上の状態の v=0 は、表の測定値の帯原点 ν₀₀ に合わせています。一重項と H₂ の ν₀₀ は −BΛ² を含む「ゼロ線」の定義（書籍の序文 p. x）なので、その分（`origin_shift`）を補正しています。多重項は Hill–Van Vleck 式の原点です。Te から計算した ν₀₀ との差（転記の検算）は各ファイルの `nu00_from_Te` にあります。1 cm⁻¹ を超えるのは CH B–X（B 状態の定数が不確か）、CO Ångström（表の ν₀₀ が摂動補正前）、NO の 2 系（表の ν₀₀ の原点が X²Π₃/₂ のため、Te から配置）です。
- **検証の程度**：文献値と照合済みなのは 11 系です。詳細入力の 5 系に加えて、次の 6 系を [tools/check_heads.py](tools/check_heads.py) で照合できます。残りの 22 系は ν₀₀ の検算のみで、高い v や J では 0.1 nm 程度以上ずれることがあります。各系の注意点（摂動・前期解離・入れていない項）は `[system].notes` を見てください。

  | 系 | 照合先 | 差 |
  |---|---|---|
  | `CO_Angstrom` | Krupenie (1966) の帯頭 8 本 | rms 0.020 nm、最大 0.040 nm（A 状態の準位間隔は同じ表の帯原点から） |
  | `CO_3rdPositive` | 同 10 本 | rms 0.014 nm、最大 0.019 nm（v′=1 の位置はこの表に合わせた） |
  | `CO_4thPositive` | 同 帯原点 42 個 | rms 2.1 cm⁻¹、最大 4.8 cm⁻¹（A 状態の準位間隔は同じ表から） |
  | `COp_CometTail` | 同 帯頭 17 本 | rms 0.030 nm、最大 0.081 nm（A = −122.0 cm⁻¹ はこの表に合わせた。書籍の値は −117.5） |
  | `COp_1stNegative` | 同 18 本 | rms 0.012 nm、最大 0.035 nm |
  | `H2_Fulcher` | 2-2 帯の Q 線 4 本（Crosswhite 1972、Anguš 2012 の引用） | rms 0.021 nm、最大 0.034 nm |
- **H₂ Fulcher-α**：d³Πu⁻ から出る Q 枝だけを計算します（入力の `delta_N = [0]`）。R・P 枝は d³Πu⁺ が e³Σu⁺ と強く結合していて位置が合わないため、出力しません。実測スペクトルには R・P 枝や他の H₂ の線も現れます。また `T_rot` は d 状態の回転温度で、ガス温度そのものではありません。
- **v1.0.0 からの修正**：v1.0.0 の `CO_Angstrom`、`CO_4thPositive`、`CO_3rdPositive`、`C2_Phillips`、`C2_DeslandresDAzambuja`、`O2_SchumannRunge`、`NO_gamma`、`NO_beta`、`CH_CX` には、高次項の欠落または帯原点の定義の取り違えによるずれがありました。大きいのは O₂ Schumann–Runge の高い v″（v″=14 で約 56 cm⁻¹ ≈ 0.6 nm）と CO Ångström の (0,3) 帯（約 0.7 nm）です。

![built-in systems](docs/systems_overview.png)

## 文献

使った文献・リンクの一覧と確認状況は [references/README.md](references/README.md) にあります。

## 報告書

手法・検証・計算可能な範囲と限界をまとめた二段組の報告書：[report/report.pdf](report/report.pdf)（ソースは `report/report.tex`、図は `report/make_figures.py` で再生成）。

## 方式A（Duo 連携）

```powershell
$env:DUO_EXE = "C:\path\to\duo.exe"     # または [duo] executable = "..."、または PATH 上の duo
python -m diatomspec examples/n2_fps.toml --method A --lines lines_duo.csv
python examples/compare_methods.py          # 方式AとBの比較図 docs/method_A_vs_B.png
```

Duo 本体は同梱していません。[ExoMol/Duo](https://github.com/ExoMol/Duo) の `executables/` にある Windows 用のビルド済み実行ファイル（動作確認は `duo-win-220626.exe`）を使うか、ソースからビルドしてください。入力ファイルには `[duo] atoms = ["N-14", "N-14"]` が必要です。

定数から Duo の入力への変換規則：

| 項目 | Duo への渡し方 |
|---|---|
| ポテンシャル | RKR（`potential = "morse"` なら Morse）を格子で与える。v ごとの T と B が 3 準位以上あれば、それらに合わせた多項式から RKR を作り、なければ平衡定数を使う |
| エネルギー原点 | v=0 の準位が T_0 に来るように置く。さらに 1 回目の Duo 実行で零点エネルギーのずれを測り、上の状態の最低準位が方式Bと一致するよう、ずらして再計算する |
| A | `spin-orbit` の対角要素 A·Λ·Σ（Σ = S） |
| λ | `spin-spin` の f_SS = (2/3)λ |
| γ | `spin-rot` |
| o, p, q | `lambda-opq` = o+p+q、`lambda-p2q` = p+2q、`lambda-q` = q |
| v 依存性 | 各定数を r の多項式（既定は 2 次まで）にし、振動の期待値 ⟨v|X(r)|v⟩ が各準位の値と一致するよう最小二乗で決める |
| v の割り当て | Duo のラベルは高 J・高 v で入れ替わるため、各 (J, パリティ) で方式Bの準位とエネルギー順に照合して v、\|Ω\|、e/f を付け直す |
| 遷移モーメント | 1 D の定数（または `tdm_poly`）。Einstein A から S ∝ A(2J′+1)/ν³ を求め、方式Bと同じ強度計算に渡す |

方式Bとの比較：

- 低い J の準位は 0.001 cm⁻¹ で一致しました。e/f の並び、つまり Λ型二重項とスピン–スピン項の符号規約まで一致しています。
- バンド強度比は 0.1% 以内で一致しました。
- 較正した v=0 のバンドでは、線位置のずれが 0.05 cm⁻¹ 未満です（相互相関で評価）。
- v>0 では、RKR ポテンシャルから Duo で解いた振動エネルギーの誤差が残り、N₂ FPS 2-0 で約 0.3 cm⁻¹ ずれます。これは下の「曲線の補正」で解消できます。
- 高い J では、遠心力歪みをポテンシャルの形から計算するため、入力した D との差が出ます（N₂ SPS の C 状態で J=20 のとき約 0.4 cm⁻¹）。

![method A vs B](docs/method_A_vs_B.png)

### 曲線の補正（`[duo] refine = true`）

Duo の準位を方式Bの項値に合わせるように、各状態の曲線を補正します。

- **補正項**：ポテンシャルへの局在した加算補正 ΔU(r) = Σ c_k y^k · exp[−(y/1.5w)⁴]（y = r − r_e、w は使う準位の回転点の半幅）と、`bob-rot` の α(r) = Σ a_k y^k（回転の運動エネルギーに (1+α) を掛ける項）です。
- **フィットに使うデータ**：要求したすべての v について、J = J_min, J_min+5, … ≤ J_max の全微細構造成分を使います。
- **解き方**：Duo を順計算に使い、Levenberg–Marquardt 法で解きます。ヤコビアンは Duo の有限差分で求めます。
- **Duo の FITTING を使わない理由**：Duo 組み込みの FITTING は解析関数のポテンシャルのパラメータを最適化する仕組みで、数値の表で与えたポテンシャルには向かないためです。

| 例 | 補正前の rms | 補正後の rms | 計算時間 |
|---|---|---|---|
| N₂ FPS（B v=0–3, A v=0–2, J ≤ 40、333 準位） | 1.31 cm⁻¹ | 0.098 cm⁻¹ | 約 25 秒 |
| N₂ SPS 0-1（C v=0, B v=1, J ≤ 50） | 0.93 cm⁻¹ | 0.082 cm⁻¹ | 約 15 秒 |

補正後のスペクトルのずれ（方式Bとの相互相関）は、FPS 2-0 で 0.285 → 0.017 cm⁻¹、SPS 0-1 で 0.31 → 0.04 cm⁻¹ になりました。残差の大部分は B³Πg の高 J に出ます。Duo に渡していない A_D（J=40 で約 0.7 cm⁻¹ に相当）が主な原因です。

## 規約

- 基底は |Λ_s, Σ, Ω; J⟩（Λ_s = ±Λ、Ω = Λ_s + Σ）。分子固定系の J± は異常交換関係に従います（J₊ は Ω を下げる）。
- N² = (J − S − L)² のうち L_z の部分のみを残し、遠心力歪みは −D N⁴ + H N⁶ とします。D 系の定数は [N², ·]₊/2 の形で入れます。
- スピン–スピン相互作用は (2/3)λ(3S_z² − S²)、スピン–回転相互作用は γ N·S です。
- Λ型二重項は Brown & Merer (1979) の形で、¹Π では E(e) − E(f) = q J(J+1) となります（テストで確認済み）。
- σ_v|Λ, Σ, Ω⟩ = (−1)^(J−S+s) |−Λ, −Σ, −Ω⟩（s は Σ⁻ 状態で 1）。e/f は全パリティと (−1)^J（半整数 J では (−1)^(J−1/2)）の関係で決めます。
- 線強度は S = (2J′+1)(2J″+1)|Σ c′c″ (−1)^(J′−Ω′) (J′ 1 J″; −Ω′ q Ω″) μ_q|² で、|μ_e| = 1 とします。和則は Σ_{J″} S = (2J′+1) です。Π–Σ 遷移では標準的な HLF の正規化のちょうど 2 倍になります。−Λ 成分の μ の符号は、パリティ選択則が厳密に成り立つように決め、その成立を毎回検査します。
- 発光強度 ∝ g_ns · exp(−hcE_rot′/kT_rot) · N_v′ · ν⁴ · S · |R_v′v″|²。最大値を 1 に規格化しています。

## 検証（tests/）

- ²Π：Hill–Van Vleck の厳密式との一致
- ²Σ：スピン–回転分裂の厳密式との一致
- ¹Π：Λ型二重項の符号と大きさ
- 乱数の定数を与えたときに [H, σ_v] = 0 となること（Σ±, Π, Δ、S = 1/2 〜 2）
- ¹Σ–¹Σ と ¹Π–¹Σ の HLF、³Π–³Π の和則、パリティ選択則
- RKR + DVR で G(v) が再現されること、同じ状態どうしの FCF が単位行列になること、N₂ SPS の FCF が文献の目安（0-0 ≈ 0.45 など）に合うこと
- SPS 0-0、FNS 0-0、FPS 2-0 のピークが文献のバンドヘッドから ±0.1 nm 以内にあること
- フィット：系ごとの温度、線幅、波長のずれ、占有数が、独立に作った合成スペクトルの設定値に戻ること。存在しない系が「検出されたとは言えない」と報告されること
- 校正：波長軸の誤差、線幅、感度曲線が、合成スペクトルに与えた値に戻ること。N₂ SPS と N₂⁺ FNS のバンド強度比が文献の A 係数の比に合うこと
- GUI の強度とスペクトルが、ライブラリの関数の結果と一致すること（PySide6 がない環境では省略）

## 現状の制限

- 電子状態間の摂動（スピン軌道相互作用などによる状態間の結合）は扱いません。状態ごとに独立に計算します。
- 超微細構造は扱いません。
- FCF は回転なし（J = 0）の波動関数から計算しています（Herman–Wallis 効果なし）。
- 一次の RKR です。高次の Dunham 項が大きい状態では、DVR の振動準位が G(v) から数 cm⁻¹ ずれることがあります（線位置は定数から直接計算するので影響しません）。
- 二原子分子のみに対応しています。
- 発光系ライブラリの 33 系のうち、文献の帯頭・帯原点・線と照合したのは 11 系です。残りの 22 系は帯原点 ν₀₀ の検算までです。
- 方式A：A_D、λ_D、γ_D、p_D、q_D などの D 項は Duo に渡していません。高Jでは Duo の振動基底を Jmax に応じて自動で増やすため、計算時間が延びます（SPS を J≤150 で約8分、J≤60 なら数十秒）。v ごとの振動エネルギーの精度は、RKR ポテンシャルの精度で決まります。
- 多数の行列を Python で組み立てているため、Jmax が大きく多数のバンドを含む計算では数十秒かかります。

## 謝辞・ライセンス

MIT License。`diatomspec/wigner.py` の 3j 記号は [Duo](https://github.com/ExoMol/Duo)（S. N. Yurchenko et al., MIT License）の `three_j` を移植したものです。詳細は [LICENSE](LICENSE) を参照してください。
