# 文献・リンク一覧

diatomspec の実装、入力例の定数、検証に使った文献とリンクをまとめたものです。

## 手元の保存ファイル（`references/files/`、Git には含めない）

ダウンロードした論文の PDF とウェブページのコピーは `references/files/` に保存しています。著作権のある論文を公開リポジトリで再配布しないよう、このフォルダは `.gitignore` で除外しています。必要なら下のリンクから取得してください。

| ファイル | 内容 | 取得元 |
|---|---|---|
| `Western2018_N2_PGOPHER_arXiv1905.02528.pdf` | Western ら、N₂ の PGOPHER 再解析（Table 1–2 の v ごとの定数） | https://arxiv.org/pdf/1905.02528 |
| `Jans_N2_SPS_linelist_OSTI2311352.pdf` | Jans、N₂ 第二正帯（SPS）の線リスト（Sandia） | https://www.osti.gov/servlets/purl/2311352 |
| `Jans2023_ISMS_slides_OSTI2430904.pdf` | Jans、ISMS 2023 の発表資料（SAND2023-05346C） | https://www.osti.gov/servlets/purl/2430904 |
| `deIzarra2000_JPhysD33_1697_OH_pyrometer.pdf` | de Izarra、OH の紫外帯を使った温度計（OH の頭と線の表） | https://gustavus.edu/chemistry/pchem/Izarra_UV_OH_pyrometer.pdf |
| `OH_DiekeCrosswhite_lines_from_deIzarra2000_table.json` | 上の論文の線の表から抽出した 113 本（λ [nm], 強度, E_u [cm⁻¹]） | 上の PDF から抽出 |
| `LofthusKrupenie1977_JPCRD6_113.pdf` | Lofthus & Krupenie、N₂ と N₂⁺ のスペクトルの総説（バンドヘッドの表） | https://srd.nist.gov/jpcrdreprint/1.555546.pdf |
| `NIST_WebBook_N2_constants.html` | NIST WebBook、N₂ の二原子分子定数（Huber–Herzberg） | https://webbook.nist.gov/cgi/cbook.cgi?ID=C7727379&Mask=1000 |
| `NIST_WebBook_N2plus_constants.html` | 同、N₂⁺ | https://webbook.nist.gov/cgi/cbook.cgi?ID=C13966046&Mask=1000 |
| `NIST_WebBook_OH_constants.html` | 同、OH | https://webbook.nist.gov/cgi/cbook.cgi?ID=C3352576&Mask=1000 |
| `NIST_WebBook_CN_constants.html` | 同、CN | https://webbook.nist.gov/cgi/cbook.cgi?ID=C2074875&Units=SI&Mask=1000 |
| `Krupenie1966_NSRDS-NBS5_CO.pdf` | Krupenie、CO と CO⁺ の帯スペクトル（帯頭・帯原点の表。Table 4、6、13、30、32 を照合に使用） | https://nvlpubs.nist.gov/nistpubs/Legacy/NSRDS/nbsnsrds5.pdf |
| `Angus2012_WDS_H2_Fulcher.pdf` | M. Anguš ほか、H₂ Fulcher-α 2-2 帯の Q 線の波長（Table 1、Crosswhite 1972 の引用） | https://physics.mff.cuni.cz/wds/proc/pdf12/WDS12_218_f2_Angus.pdf |
| `Keilhauer2006_astro-ph0511153.pdf` | Keilhauer ら、N₂ の蛍光。Table 1、2 に Gilmore, Laher, Espy, JPCRD 21, 1005 (1992) の A 係数と寿命の引用（原典は未入手） | https://arxiv.org/pdf/astro-ph/0511153 |
| （保存なし） | NIST Handbook of Basic Atomic Spectroscopic Data、水銀の強い線（空気中の波長） | https://physics.nist.gov/PhysRefData/Handbook/Tables/mercurytable2.htm |

## 0. 発光系ライブラリ（diatomspec/data/systems）

NIST Chemistry WebBook の「Constants of diatomic molecules」（Huber & Herzberg 1979）を [tools/nist_diatomic.py](../tools/nist_diatomic.py) で取得し、[tools/build_systems.py](../tools/build_systems.py) で入力ファイルにしています。取得したページは `references/files/NIST_WebBook_<分子>_constants.html`、解析結果は `references/files/nist_json/<分子>.json` に保存しています（どちらも Git には含めない）。各系の NIST の URL は TOML の `[system].nist_url` にあります。

| 分子 | NIST ID |
|---|---|
| N₂ | C7727379 |
| N₂⁺ | C13966046 |
| O₂ | C7782447 |
| O₂⁺ | C12185078 |
| OH | C3352576 |
| CN | C2074875 |
| CH | NIST の名前検索 "methylidyne" |
| C₂ | 同 "dicarbon" |
| CO | 同 "carbon monoxide" |
| NO | 同 "nitric oxide" |
| NH | 同 "imidogen" |
| AlO | 同 "aluminum monoxide" |
| BH、SiH、SiO、PN、MgO、AlCl、BCl、H₂ | 分子ごとのページ（URL は各 TOML の `nist_url`） |
| CO⁺ | WebBook に表がないため、書籍 p.170–171 から転記（`tools/build_systems.py` の `TABLES`） |

各系で使った脚注（A、λ、γ、q などの出典）は TOML の `[system].notes` に書いてあります。

## 1. 入力例の分光定数

| 文献 | 使った箇所 |
|---|---|
| K. P. Huber, G. Herzberg, *Constants of Diatomic Molecules* (Van Nostrand Reinhold, 1979)。NIST Chemistry WebBook 経由（上表のリンク） | N₂ の B, C, A 状態の平衡定数、N₂⁺ の B, X、OH の X, A、CN の X, B。脚注に引用されている値として、OH X の A_v, p_v, q_v, D_v（Maillard ら 1976）、OH A の γ_v と H₀（Moore & Richards 1971）、CN の γ₀（X: マイクロ波、B: Cook & Levy 1973）、N₂⁺ の γ（Colbourn & Douglas 1977）、N₂ C の A = 39.2（Budó 1935） |
| C. M. Western, L. Carter-Blatchford, P. Crozet, A. J. Ross, J. Morville, D. W. Tokaryk, "The spectrum of N₂ from 4,500 to 15,700 cm⁻¹ revisited with PGOPHER", J. Quant. Spectrosc. Radiat. Transf. **219** (2018)。arXiv:1905.02528 | N₂ A³Σᵤ⁺（v = 0–8）と B³Πg（v = 0–9）の v ごとの全定数（Table 1–2） |
| Roux, Michaud, Vervloet, "High-Resolution Fourier Spectrometry of ¹⁴N₂ Violet Emission Spectrum: Extensive Analysis of the C³Πu → B³Πg System", J. Mol. Spectrosc. **158**, 270–277 (1993)。doi:10.1006/jmsp.1993.1071 | **未入手**（有料）。N₂ C³Πᵤ の λ, γ, o, p, q はこのため 0 にしている |

## 2. 理論・手法

| 文献 | 使った箇所 |
|---|---|
| S. N. Yurchenko, L. Lodi, J. Tennyson, A. V. Stolyarov, Comput. Phys. Commun. **202**, 262 (2016) | 方式A で使う Duo。3j 記号の実装も Duo から移植（MIT ライセンス） |
| Duo（ソースとビルド済み実行ファイル）: https://github.com/ExoMol/Duo | 検証に使った実行ファイル `executables/duo-win-220626.exe`。入力規約は同梱の `docs/source/*.rst`（fields, fitting, spectra など） |
| C. M. Western, J. Quant. Spectrosc. Radiat. Transf. **186**, 221 (2017)（PGOPHER） | 有効ハミルトニアン法の考え方 |
| J. M. Brown, A. J. Merer, J. Mol. Spectrosc. **74**, 488 (1979)。doi:10.1016/0022-2852(79)90172-3 | Λ型二重項の o, p, q の形（未入手） |
| K. Wohlfart et al., Stark deceleration of OH radicals in low-field-seeking and high-field-seeking quantum states, https://arxiv.org/abs/0807.4022 | OH X²Π₃/₂ J=3/2 の e 成分が Λ型二重項の下側（絶対基底状態）であるという記述。本実装の Λ型二重項の符号の確認に使用（HTML 版で確認） |
| JPL Molecular Spectroscopy Catalog, OH (17001): https://spec.jpl.nasa.gov/ftp/pub/catalog/c017001.cat | OH X²Π の Λ型二重項の周波数（1612/1665/1667/1720 MHz など）。大きさの比較に使用。量子数の符号の意味は説明書に記載がなく、e/f の判定には使っていない |
| E. L. Hill, J. H. Van Vleck, Phys. Rev. **32**, 250 (1928) | ²Π の解析解（テスト） |
| A. L. G. Rees, Proc. Phys. Soc. **59**, 998 (1947) | RKR 法 |
| D. T. Colbert, W. H. Miller, J. Chem. Phys. **96**, 1982 (1992) | sinc-DVR |
| D. C. Morton, Astrophys. J. Suppl. Ser. **130**, 403 (2000) | 真空波長から空気波長への換算 |

## 3. 検証に使った文献値

| 値 | 出典 | 確認状況 |
|---|---|---|
| OH A–X (0,0) の頭 R1 306.357 / R2 306.776 / Q1 307.844 / Q2 308.986 nm と 113 本の線位置 | C. de Izarra, J. Phys. D: Appl. Phys. **33**, 1697 (2000)（Dieke & Crosswhite の値の引用） | PDF で確認。本文の R1「306.537 nm」は、要旨と線の表から 306.357 の誤記と判断した |
| CN 紫外系 0-0 / 1-1 / 0-1 の頭（約 3883 / 3871 / 4215 Å） | Line lists for the A–X and B–X systems of CN（arXiv:1408.3828） https://arxiv.org/pdf/1408.3828 | 検索結果の記述で確認（Å 単位の精度） |
| CN の頭の小数 2 桁の値（388.34, 387.14, 386.19, 421.60, 359.04 nm） | Pearse & Gaydon, *The Identification of Molecular Spectra* | **原典未確認**（記憶による値。テストで使用） |
| N₂ SPS のバンドヘッド（0-0 3371.3, 1-0 3159.3, 0-1 3576.9, 0-2 3804.9, 2-0 2976.8, 1-1 3338.9, 1-2 3536.7, 2-3 3500.5, 1-3 3755.4, 2-4 3710.5, 0-3 4059.4 Å） | Lofthus & Krupenie, J. Phys. Chem. Ref. Data **6**, 113 (1977), Table 29。doi:10.1063/1.555546 | **原典で確認**。OCR で列がずれていたため、波長とバンドを並び順で対応づけた |
| N₂ FPS のバンドヘッド（2-0 7753.67, 3-1 7626.76, 4-2 7504.70 Å） | 同 Table 28 | **原典で確認**。2-0 と 4-2 は表の帯原点（12933.31, 13361.13 cm⁻¹）と計算値の対応で、3-1 は並び順で判定。従来の 775.3 / 762.6 / 750.4 nm は丸めた値だったので 775.37 / 762.68 / 750.47 nm に更新 |
| N₂⁺ FNS のバンドヘッド（0-0 3914.4, 0-1 4278.1, 1-0 3582.1, 0-2 4709.2 Å） | 同 Table 42 | **原典で確認** |
| OH (0,0) 帯の位置の参考 | NBS Circular 541（Dieke & Crosswhite に基づく OH の図表） https://nvlpubs.nist.gov/nistpubs/Legacy/circ/nbscircular541.pdf | 検索結果で存在を確認のみ |

## 4. 参照したが値には使っていないもの

- E. R. Jans、N₂ SPS の線リスト（上表の OSTI 2311352、2430904）：C³Πᵤ の定数の候補として読んだが、入力例には使っていない。
- Fast, Furneaux, Meek, OH A–X (0,0) の高精度測定: https://arxiv.org/abs/1805.10194 （検索で見つけたのみ）

## 5. DOI 一覧（Crossref で確認）

| 文献 | DOI | 入手状況 |
|---|---|---|
| Lofthus & Krupenie, J. Phys. Chem. Ref. Data 6, 113–307 (1977) | [10.1063/1.555546](https://doi.org/10.1063/1.555546) | NIST の無料公開版を保存 |
| Western ら, JQSRT 219, 127–141 (2018) | [10.1016/j.jqsrt.2018.07.017](https://doi.org/10.1016/j.jqsrt.2018.07.017) | arXiv 版を保存 |
| Roux, Michaud, Vervloet, J. Mol. Spectrosc. 158, 270–277 (1993) | [10.1006/jmsp.1993.1071](https://doi.org/10.1006/jmsp.1993.1071) | **未入手**（N₂ C³Πu の λ, γ, o, p, q） |
| Colbourn & Douglas, J. Mol. Spectrosc. 65, 332–333 (1977) | [10.1016/0022-2852(77)90203-x](https://doi.org/10.1016/0022-2852(77)90203-x) | 未入手（N₂⁺ の γ。値は NIST の脚注から） |
| Yurchenko ら, Comput. Phys. Commun. 202, 262–275 (2016)（Duo） | [10.1016/j.cpc.2015.12.021](https://doi.org/10.1016/j.cpc.2015.12.021) | 未入手（ソフトの文書を使用） |
| de Izarra, J. Phys. D 33, 1697–1704 (2000) | [10.1088/0022-3727/33/14/309](https://doi.org/10.1088/0022-3727/33/14/309) | 保存 |

- N₂ C³Πu の A = 39.2 cm⁻¹ の出典として引用している Budó (1935) は、Crossref で該当論文を特定できませんでした（見つかったのは同著者の 1937 年の強度公式の論文 doi:10.1007/bf01371563 で、別の論文です）。
- CN のバンドヘッドの小数 2 桁の値（Pearse & Gaydon）は、本（ISBN のみで DOI なし）のため原典未確認のままです。
