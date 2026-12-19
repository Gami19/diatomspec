# macOS（Apple Silicon）

日本語 / English

## ソースから実行 / Run from source

```bash
# リポジトリのルートで / from the repository root
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[gui]"
python -m diatomspec.gui
# または / or:  diatomspec-gui
```

CLI もそのまま使えます / The CLI works the same way:

```bash
python -m diatomspec examples/n2_sps.toml --spectrum spec.csv
python -m unittest discover -s tests -t .
# または / or:  pytest -q
```

GUI のテストはオフスクリーンで実行できます / GUI tests can run offscreen:

```bash
QT_QPA_PLATFORM=offscreen pytest -q
```

## .app のビルド / Build the .app

Apple Silicon（arm64）の macOS で、リポジトリのルートから:

On Apple Silicon (arm64) macOS, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy PySide6-Essentials pyqtgraph pyinstaller
bash tools/build_app.sh
bash tools/verify_app.sh
```

成果物 / Output:

- `dist/diatomspec.app` — アプリ本体 / the application bundle
- `dist/diatomspec-<version>-macos-arm64.zip` — 配布用アーカイブ（`.app`・`LICENSE`・`README.md`・第三者ライセンス）

`tools/build_app.sh` は `pyproject.toml` の版を読み、`icon.png` から `.icns` を生成し、PyInstaller（`--windowed --onedir`）でバンドルし、アドホック署名（`codesign --sign -`）してから `ditto` で zip します。

`tools/build_app.sh` reads the version from `pyproject.toml`, builds a `.icns` from `icon.png`, runs PyInstaller (`--windowed --onedir`), ad-hoc signs the bundle (`codesign --sign -`), then packs the zip with `ditto`.

Windows 向けの `tools/build_exe.ps1` と同じく、`matplotlib` / `tkinter` は除外し、`diatomspec/data/systems` と `icon.png` を同梱します。BOLOS（GNU LGPL v2）はアーカイブに埋めず、差し替え可能な素の `.py`（および `LICENSE.txt` / `ORIGIN.md`）として `diatomspec/_vendor/bolos/` に置きます。

Same as `tools/build_exe.ps1` on Windows: `matplotlib` / `tkinter` are excluded, and `diatomspec/data/systems` plus `icon.png` are bundled. BOLOS (GNU LGPL v2) is shipped as plain replaceable `.py` files (plus `LICENSE.txt` / `ORIGIN.md`) under `diatomspec/_vendor/bolos/`, not inside the PyInstaller archive.

## 初回起動（Gatekeeper） / First launch (Gatekeeper)

配布 zip の署名は**アドホック**です（Developer ID ではありません）。初回は Gatekeeper がブロックすることがあります。

The distributable is **ad-hoc** signed (not Developer ID). Gatekeeper may block the first launch.

1. zip を展開する / Unzip the archive.
2. `diatomspec.app` を右クリック → **開く** / Right-click `diatomspec.app` → **Open**.
3. 警告ダイアログで再度 **開く** / Confirm **Open** in the dialog.

または「システム設定」→「プライバシーとセキュリティ」で、ブロックされたアプリの横の「このまま開く」を選びます。

Or use **System Settings → Privacy & Security** and choose **Open Anyway** for the blocked app.

`xattr` で隔離属性を外す方法もあります（自分がビルドした・信頼できる zip のみ）:

You can also clear the quarantine attribute (only for builds you trust):

```bash
xattr -dr com.apple.quarantine dist/diatomspec.app
```

## CI

`.github/workflows/mac-ci.yml` が `macos-15`（Apple Silicon）で `pytest`、`tools/build_app.sh`、`tools/verify_app.sh` を実行し、zip を artifact としてアップロードします。

`.github/workflows/mac-ci.yml` runs `pytest`, `tools/build_app.sh`, and `tools/verify_app.sh` on `macos-15` (Apple Silicon) and uploads the zip as a workflow artifact.
