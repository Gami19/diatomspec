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
| `NIST_WebBook_N2_constants.html` | NIST WebBook、N₂ の二原子分子定数（Huber–Herzberg） | https://webbook.nist.gov/cgi/cbook.cgi?ID=C7727379&Mask=1000 |
| `NIST_WebBook_N2plus_constants.html` | 同、N₂⁺ | https://webbook.nist.gov/cgi/cbook.cgi?ID=C13966046&Mask=1000 |
| `NIST_WebBook_OH_constants.html` | 同、OH | https://webbook.nist.gov/cgi/cbook.cgi?ID=C3352576&Mask=1000 |
| `NIST_WebBook_CN_constants.html` | 同、CN | https://webbook.nist.gov/cgi/cbook.cgi?ID=C2074875&Units=SI&Mask=1000 |

## 1. 入力例の分光定数

| 文献 | 使った箇所 |
|---|---|
| K. P. Huber, G. Herzberg, *Constants of Diatomic Molecules* (Van Nostrand Reinhold, 1979)。NIST Chemistry WebBook 経由（上表のリンク） | N₂ の B, C, A 状態の平衡定数、N₂⁺ の B, X、OH の X, A、CN の X, B。脚注に引用されている値として、OH X の A_v, p_v, q_v, D_v（Maillard ら 1976）、OH A の γ_v と H₀（Moore & Richards 1971）、CN の γ₀（X: マイクロ波、B: Cook & Levy 1973）、N₂⁺ の γ（Colbourn & Douglas 1977）、N₂ C の A = 39.2（Budó 1935） |
| C. M. Western, L. Carter-Blatchford, P. Crozet, A. J. Ross, J. Morville, D. W. Tokaryk, "The spectrum of N₂ from 4,500 to 15,700 cm⁻¹ revisited with PGOPHER", J. Quant. Spectrosc. Radiat. Transf. **219** (2018)。arXiv:1905.02528 | N₂ A³Σᵤ⁺（v = 0–8）と B³Πg（v = 0–9）の v ごとの全定数（Table 1–2） |
| Roux, Michaud, Vervloet, J. Mol. Spectrosc. **158**, 270 (1993) | **未入手**。N₂ C³Πᵤ の λ, γ, o, p, q はこのため 0 にしている |

## 2. 理論・手法

| 文献 | 使った箇所 |
|---|---|
| S. N. Yurchenko, L. Lodi, J. Tennyson, A. V. Stolyarov, Comput. Phys. Commun. **202**, 262 (2016) | 方式A で使う Duo。3j 記号の実装も Duo から移植（MIT ライセンス） |
| Duo（ソースとビルド済み実行ファイル）: https://github.com/ExoMol/Duo | 検証に使った実行ファイル `executables/duo-win-220626.exe`。入力規約は同梱の `docs/source/*.rst`（fields, fitting, spectra など） |
| C. M. Western, J. Quant. Spectrosc. Radiat. Transf. **186**, 221 (2017)（PGOPHER） | 有効ハミルトニアン法の考え方 |
| J. M. Brown, A. J. Merer, J. Mol. Spectrosc. **74**, 488 (1979) | Λ型二重項の o, p, q の形 |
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
| N₂ SPS / FPS、N₂⁺ FNS のバンドヘッド（README の比較表） | Pearse & Gaydon などの標準的な表 | **原典未確認**（記憶による値。テストで使用） |
| OH (0,0) 帯の位置の参考 | NBS Circular 541（Dieke & Crosswhite に基づく OH の図表） https://nvlpubs.nist.gov/nistpubs/Legacy/circ/nbscircular541.pdf | 検索結果で存在を確認のみ |

## 4. 参照したが値には使っていないもの

- E. R. Jans、N₂ SPS の線リスト（上表の OSTI 2311352、2430904）：C³Πᵤ の定数の候補として読んだが、入力例には使っていない。
- Fast, Furneaux, Meek, OH A–X (0,0) の高精度測定: https://arxiv.org/abs/1805.10194 （検索で見つけたのみ）
