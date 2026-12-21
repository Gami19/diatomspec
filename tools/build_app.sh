#!/usr/bin/env bash
# Build dist/diatomspec-<version>-macos-arm64.zip (run from the repository root,
# in a clean venv with:  pip install numpy scipy PySide6-Essentials pyqtgraph pyinstaller )
#
# BOLOS (GNU LGPL v2) is shipped as plain .py files, not inside the archive, so that it
# can be replaced: Contents/.../diatomspec/_vendor/bolos/  (same layout as Windows
# _internal/diatomspec/_vendor/bolos/; see tools/build_exe.ps1).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "tools/build_app.sh must be run on macOS." >&2
  exit 1
fi

PYTHON="${PYTHON:-python3}"
VERSION="$("$PYTHON" -c "import tomllib, pathlib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text())['project']['version'])")"
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "warning: expected Apple Silicon (arm64), got $ARCH; archive name still uses macos-arm64" >&2
fi

BUILD_DIR="${ROOT}/build"
ICONSET="${BUILD_DIR}/diatomspec.iconset"
ICNS="${BUILD_DIR}/diatomspec.icns"
APP="${ROOT}/dist/diatomspec.app"
STAGE="${ROOT}/dist/diatomspec"
ZIP="${ROOT}/dist/diatomspec-${VERSION}-macos-arm64.zip"
SHA256="${ZIP}.sha256"
ICON_PNG="${ROOT}/diatomspec/data/icon.png"
BOLOS="${ROOT}/diatomspec/_vendor/bolos"

rm -rf "$ICONSET" "$ICNS" "$APP" "$STAGE" "$ZIP" "$SHA256"
mkdir -p "$BUILD_DIR" "$ICONSET"

# Generate a multi-resolution .icns from the package PNG (sips + iconutil).
# Source icon is 256x256; larger slots are upscaled for Finder / Retina.
make_icon() {
  local size="$1" out="$2"
  sips -z "$size" "$size" "$ICON_PNG" --out "$out" >/dev/null
}
for base in 16 32 128 256 512; do
  make_icon "$base" "${ICONSET}/icon_${base}x${base}.png"
  make_icon $((base * 2)) "${ICONSET}/icon_${base}x${base}@2x.png"
done
iconutil -c icns "$ICONSET" -o "$ICNS"

# Plain replaceable BOLOS sources (LGPL v2); expand globs for macOS --add-data.
ADD_BOLOS=()
for f in "$BOLOS"/*.py "$BOLOS/LICENSE.txt" "$BOLOS/ORIGIN.md"; do
  [[ -f "$f" ]] || { echo "missing BOLOS file: $f" >&2; exit 1; }
  ADD_BOLOS+=(--add-data "${f}:diatomspec/_vendor/bolos")
done

# PyInstaller: macOS uses ":" as the --add-data separator (";" on Windows).
"$PYTHON" -m PyInstaller --noconfirm --clean --windowed --onedir \
  --name diatomspec \
  --target-arch arm64 \
  --osx-bundle-identifier com.diatomspec.gui \
  --paths . \
  --add-data "${ROOT}/diatomspec/data/systems:diatomspec/data/systems" \
  --add-data "${ROOT}/diatomspec/data/atoms:diatomspec/data/atoms" \
  --add-data "${ROOT}/diatomspec/data/coverage.json:diatomspec/data" \
  --add-data "${ROOT}/diatomspec/data/icon.png:diatomspec/data" \
  --icon "$ICNS" \
  --exclude-module matplotlib \
  --exclude-module tkinter \
  --exclude-module diatomspec._vendor.bolos \
  "${ADD_BOLOS[@]}" \
  --hidden-import scipy.sparse \
  --hidden-import scipy.sparse.linalg \
  --hidden-import scipy.integrate \
  --hidden-import scipy.interpolate \
  --hidden-import scipy.constants \
  --hidden-import scipy.signal \
  --hidden-import scipy.ndimage \
  --hidden-import scipy.stats \
  --hidden-import diatomspec.identify_gui \
  --hidden-import diatomspec.cards_gui \
  --hidden-import diatomspec.molcards_gui \
  --hidden-import diatomspec.picker \
  --hidden-import logging \
  --specpath build \
  tools/gui_main.py

PLIST="${APP}/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString ${VERSION}" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string ${VERSION}" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion ${VERSION}" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleVersion string ${VERSION}" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :NSHighResolutionCapable true" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :NSHighResolutionCapable bool true" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleName diatomspec" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleName string diatomspec" "$PLIST"
/usr/libexec/PlistBuddy -c "Set :CFBundleDisplayName diatomspec" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleDisplayName string diatomspec" "$PLIST"

# Ad-hoc code sign: nested Mach-O / libraries first, then the .app.
sign_item() {
  codesign --force --sign - --timestamp=none "$1" 2>/dev/null || true
}
while IFS= read -r -d '' f; do
  sign_item "$f"
done < <(find "$APP/Contents" -type f \( -name "*.dylib" -o -name "*.so" \) -print0 2>/dev/null || true)
while IFS= read -r -d '' f; do
  sign_item "$f"
done < <(find "$APP/Contents" -type d -name "*.framework" -print0 2>/dev/null || true)
while IFS= read -r -d '' f; do
  if file "$f" 2>/dev/null | grep -q "Mach-O"; then
    sign_item "$f"
  fi
done < <(find "$APP/Contents/MacOS" -type f -print0 2>/dev/null || true)
codesign --force --deep --sign - --timestamp=none "$APP"
codesign --verify --deep --strict "$APP"

# Staging folder (mirrors the Windows zip layout: app + LICENSE + licenses).
mkdir -p "$STAGE"
rm -rf "${STAGE}/diatomspec.app"
ditto "$APP" "${STAGE}/diatomspec.app"
cp LICENSE README.md "$STAGE/"
"$PYTHON" tools/collect_licenses.py "${STAGE}/licenses"

# Preserve macOS symlinks / resource forks / .app metadata.
ditto -c -k --sequesterRsrc --keepParent "$STAGE" "$ZIP"

# SHA-256 sidecar (basename inside the file so `shasum -a 256 -c` works from the download folder).
(
  cd "$(dirname "$ZIP")"
  shasum -a 256 "$(basename "$ZIP")" > "$(basename "$SHA256")"
)

echo "Built ${ZIP}"
echo "Checksum ${SHA256}"
