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
- `dist/diatomspec-<version>-macos-arm64.zip.sha256` — SHA-256 チェックサム（`shasum -a 256 -c` 用）

`tools/build_app.sh` は `pyproject.toml` の版を読み、`icon.png` から `.icns` を生成し、PyInstaller（`--windowed --onedir`）でバンドルし、アドホック署名（`codesign --sign -`）してから `ditto` で zip し、同名の `.sha256` を書き出します。

`tools/build_app.sh` reads the version from `pyproject.toml`, builds a `.icns` from `icon.png`, runs PyInstaller (`--windowed --onedir`), ad-hoc signs the bundle (`codesign --sign -`), packs the zip with `ditto`, then writes a matching `.sha256` sidecar.

Windows 向けの `tools/build_exe.ps1` と同じく、`matplotlib` / `tkinter` は除外し、`diatomspec/data/systems` と `icon.png` を同梱します。BOLOS（GNU LGPL v2）はアーカイブに埋めず、差し替え可能な素の `.py`（および `LICENSE.txt` / `ORIGIN.md`）として `diatomspec/_vendor/bolos/` に置きます。

Same as `tools/build_exe.ps1` on Windows: `matplotlib` / `tkinter` are excluded, and `diatomspec/data/systems` plus `icon.png` are bundled. BOLOS (GNU LGPL v2) is shipped as plain replaceable `.py` files (plus `LICENSE.txt` / `ORIGIN.md`) under `diatomspec/_vendor/bolos/`, not inside the PyInstaller archive.

## ダウンロードの検証 / Verify a downloaded build

zip と `.sha256` を同じフォルダに置き、チェックサムを確認します:

Place the zip and `.sha256` in the same folder, then verify:

```bash
shasum -a 256 -c diatomspec-<version>-macos-arm64.zip.sha256
```

GitHub Actions のビルド provenance（Artifact Attestation）がある場合は、さらに:

When a GitHub Actions build provenance attestation is available:

```bash
gh attestation verify diatomspec-<version>-macos-arm64.zip --repo Gami19/diatomspec
```

## 初回起動（Gatekeeper） / First launch (Gatekeeper)

配布 zip の署名は**アドホック**です（Developer ID ではありません）。初回は Gatekeeper がブロックすることがあります。

The distributable is **ad-hoc** signed (not Developer ID). Gatekeeper may block the first launch.

安全な開き方（Gatekeeper をシステム全体で無効にしないでください）:

Safe first-launch options (**never** disable Gatekeeper system-wide):

1. zip を展開する / Unzip the archive.
2. 「システム設定」→「プライバシーとセキュリティ」で、ブロックされたアプリの横の **このまま開く** を選ぶ / In **System Settings → Privacy & Security**, choose **Open Anyway** for the blocked app.
3. または、自分がビルドした・信頼できる zip だけ、隔離属性を外す / Or, only for a build you made or fully trust, clear quarantine:

```bash
xattr -dr com.apple.quarantine diatomspec.app
```

## プライバシーと署名 / Privacy and signing

`diatomspec` はローカルで動作し、テレメトリや外向きのネットワーク呼び出しはありません。

`diatomspec` runs locally with no telemetry and no outbound network calls.

公開配布のために Apple Developer ID 署名と Notarization が必要になった場合は、GitHub Secrets（証明書・公証用認証情報）経由で後から追加できます。

If public distribution ever needs Apple Developer ID signing and Notarization, that can be added later via GitHub Secrets (certificate and notarization credentials).

## CI

`.github/workflows/mac-ci.yml` が `macos-15`（Apple Silicon）で `pytest`、`tools/build_app.sh`、`tools/verify_app.sh`（SHA-256 検証を含む）を実行し、`.zip` と `.zip.sha256` を artifact としてアップロードし、同一リポジトリの実行では build provenance attestation を付与します。

`.github/workflows/mac-ci.yml` runs `pytest`, `tools/build_app.sh`, and `tools/verify_app.sh` (including SHA-256 checks) on `macos-15` (Apple Silicon), uploads the `.zip` and `.zip.sha256` as workflow artifacts, and attaches a build provenance attestation on same-repository runs.
