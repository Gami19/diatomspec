#!/usr/bin/env bash
# Validate a diatomspec.app bundle (structure, Info.plist, data, BOLOS, signature, smoke test).
# Usage: tools/verify_app.sh [path/to/diatomspec.app]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="${1:-${ROOT}/dist/diatomspec.app}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "tools/verify_app.sh must be run on macOS." >&2
  exit 1
fi

fail() { echo "verify_app: $*" >&2; exit 1; }

[[ -d "$APP" ]] || fail "missing app bundle: $APP"
[[ -d "$APP/Contents" ]] || fail "missing Contents/"
[[ -f "$APP/Contents/Info.plist" ]] || fail "missing Info.plist"
[[ -d "$APP/Contents/MacOS" ]] || fail "missing MacOS/"
[[ -d "$APP/Contents/Resources" ]] || fail "missing Resources/"

# Executable (PyInstaller names it after --name).
BIN=""
for cand in "$APP/Contents/MacOS/diatomspec" "$APP/Contents/MacOS/"*; do
  if [[ -f "$cand" && -x "$cand" ]]; then
    BIN="$cand"
    break
  fi
done
[[ -n "$BIN" ]] || fail "no executable under Contents/MacOS"

PLIST="$APP/Contents/Info.plist"
for key in CFBundleShortVersionString CFBundleVersion CFBundleIdentifier; do
  val="$(/usr/libexec/PlistBuddy -c "Print :${key}" "$PLIST" 2>/dev/null || true)"
  [[ -n "$val" ]] || fail "Info.plist missing ${key}"
  echo "  ${key}=${val}"
done
HR="$(/usr/libexec/PlistBuddy -c "Print :NSHighResolutionCapable" "$PLIST" 2>/dev/null || true)"
[[ "$HR" == "true" ]] || fail "NSHighResolutionCapable must be true (got: ${HR:-unset})"

# App icon (.icns referenced by CFBundleIconFile, or Resources/*.icns).
ICON_FILE="$(/usr/libexec/PlistBuddy -c "Print :CFBundleIconFile" "$PLIST" 2>/dev/null || true)"
if [[ -n "$ICON_FILE" ]]; then
  [[ "$ICON_FILE" == *.icns ]] || ICON_FILE="${ICON_FILE}.icns"
  [[ -f "$APP/Contents/Resources/${ICON_FILE}" ]] || fail "missing icon ${ICON_FILE}"
else
  ls "$APP/Contents/Resources/"*.icns >/dev/null 2>&1 || fail "no .icns in Resources/"
fi

# Embedded package data (PyInstaller MEIPASS / Frameworks / Resources layouts).
FOUND_SYSTEMS=0
FOUND_ICON=0
while IFS= read -r -d '' f; do
  FOUND_SYSTEMS=1
  break
done < <(find "$APP/Contents" -path "*/diatomspec/data/systems/*.toml" -print0 2>/dev/null)
while IFS= read -r -d '' f; do
  FOUND_ICON=1
  break
done < <(find "$APP/Contents" -path "*/diatomspec/data/icon.png" -print0 2>/dev/null)
[[ "$FOUND_SYSTEMS" -eq 1 ]] || fail "embedded data/systems/*.toml not found"
[[ "$FOUND_ICON" -eq 1 ]] || fail "embedded data/icon.png not found"
# Spot-check a few well-known systems.
for key in N2_SPS OH_AX CN_violet; do
  find "$APP/Contents" -path "*/diatomspec/data/systems/${key}.toml" | grep -q . \
    || fail "missing system ${key}.toml"
done

# BOLOS as plain replaceable .py (LGPL v2), not archived into the PYZ.
BOLOS_DIR=""
while IFS= read -r -d '' d; do
  BOLOS_DIR="$d"
  break
done < <(find "$APP/Contents" -type d -path "*/diatomspec/_vendor/bolos" -print0 2>/dev/null)
[[ -n "$BOLOS_DIR" ]] || fail "diatomspec/_vendor/bolos/ not found in bundle"
for need in __init__.py grid.py parser.py process.py solver.py target.py LICENSE.txt ORIGIN.md; do
  [[ -f "${BOLOS_DIR}/${need}" ]] || fail "missing plain BOLOS file: ${need}"
done
# Ensure they are plain source (not only inside a .pyc-only tree).
[[ -s "${BOLOS_DIR}/solver.py" ]] || fail "BOLOS solver.py is empty"
echo "  BOLOS plain sources: ${BOLOS_DIR}"

echo "Verifying ad-hoc code signature..."
codesign --verify --deep --strict "$APP"
codesign -dv --verbose=2 "$APP" 2>&1 | head -20

# Smoke test: --help exits before the event loop (works headless with offscreen).
echo "Smoke test: $(basename "$BIN") --help"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
"$BIN" --help >/dev/null

# Import BOLOS from the plain .py files in the frozen MEIPASS layout (LGPL replaceability).
echo "Smoke test: import diatomspec._vendor.bolos from plain .py in the bundle"
MEIPASS=""
for cand in \
  "$APP/Contents/Frameworks" \
  "$APP/Contents/Resources" \
  "$APP/Contents/MacOS" \
  "$(dirname "$BIN")" \
  "$(dirname "$BIN")/_internal"
do
  if [[ -f "$cand/diatomspec/_vendor/bolos/solver.py" ]]; then
    MEIPASS="$cand"
    break
  fi
done
[[ -n "$MEIPASS" ]] || fail "could not locate MEIPASS with plain bolos/.py"
PYTHON="${PYTHON:-python3}"
BOLOS_FILE="$("$PYTHON" -c "
import sys
sys.path.insert(0, r'''$MEIPASS''')
from diatomspec._vendor.bolos import solver
print(solver.__file__)
")"
echo "  imported bolos.solver from ${BOLOS_FILE}"
[[ "$BOLOS_FILE" == *.py ]] || fail "bolos.solver did not load from a plain .py file"
[[ "$BOLOS_FILE" == *"/diatomspec/_vendor/bolos/"* ]] || fail "bolos.solver path is not under _vendor/bolos"

echo "verify_app: OK ($APP)"
