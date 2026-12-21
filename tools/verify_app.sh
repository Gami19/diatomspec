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
FOUND_ATOMS=0
FOUND_COVERAGE=0
FOUND_ICON=0
while IFS= read -r -d '' f; do
  FOUND_SYSTEMS=1
  break
done < <(find "$APP/Contents" -path "*/diatomspec/data/systems/*.toml" -print0 2>/dev/null)
while IFS= read -r -d '' f; do
  FOUND_ATOMS=1
  break
done < <(find "$APP/Contents" -path "*/diatomspec/data/atoms/*.csv" -print0 2>/dev/null)
while IFS= read -r -d '' f; do
  FOUND_COVERAGE=1
  break
done < <(find "$APP/Contents" -path "*/diatomspec/data/coverage.json" -print0 2>/dev/null)
while IFS= read -r -d '' f; do
  FOUND_ICON=1
  break
done < <(find "$APP/Contents" -path "*/diatomspec/data/icon.png" -print0 2>/dev/null)
[[ "$FOUND_SYSTEMS" -eq 1 ]] || fail "embedded data/systems/*.toml not found"
[[ "$FOUND_ATOMS" -eq 1 ]] || fail "embedded data/atoms/*.csv not found"
[[ "$FOUND_COVERAGE" -eq 1 ]] || fail "embedded data/coverage.json not found"
[[ "$FOUND_ICON" -eq 1 ]] || fail "embedded data/icon.png not found"
# Spot-check a few well-known systems and atomic line lists.
for key in N2_SPS OH_AX CN_violet; do
  find "$APP/Contents" -path "*/diatomspec/data/systems/${key}.toml" | grep -q . \
    || fail "missing system ${key}.toml"
done
for key in Ar_I H_I He_I; do
  find "$APP/Contents" -path "*/diatomspec/data/atoms/${key}.csv" | grep -q . \
    || fail "missing atoms ${key}.csv"
  find "$APP/Contents" -path "*/diatomspec/data/systems/${key}.toml" | grep -q . \
    || fail "missing atom system ${key}.toml"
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

# scipy.signal / scipy.ndimage / scipy.stats: collected as package trees (extensions on disk).
echo "Smoke test: scipy.signal / scipy.ndimage / scipy.stats present in the bundle"
for pkg in signal ndimage stats; do
  find "$APP/Contents" -path "*/scipy/${pkg}/*" 2>/dev/null | grep -q . \
    || fail "scipy/${pkg} not found in bundle (hidden-import / collect)"
  echo "  found scipy/${pkg}/"
done

# atoms + GUI modules (+ scipy submodules) must be in the PYZ or as collected modules.
# Host Python cannot import PYZ entries; inspect the archive TOC instead.
# PyInstaller 6 onedir/macOS embeds the CArchive (and PYZ) in Contents/MacOS/<exe>,
# so a glob of *.pyz files on disk is not enough.
echo "Smoke test: atoms / identify_gui / cards_gui / molcards_gui / picker in PyInstaller archive"
"$PYTHON" -c "
import sys
from pathlib import Path

from PyInstaller.archive.readers import CArchiveReader, ZlibArchiveReader

app = Path(r'''$APP''')
exe = Path(r'''$BIN''')
names = set()
pyz_found = False

def add_toc(archive):
    toc = archive.toc
    names.update(toc.keys() if hasattr(toc, 'keys') else toc)

def add_pyz(archive, label):
    global pyz_found
    try:
        add_toc(archive)
        pyz_found = True
    except Exception as e:
        print(f'  warning: could not read PYZ {label}: {e}', file=sys.stderr)

# Standalone *.pyz (older / alternate layouts).
for pyz in app.rglob('*.pyz'):
    try:
        add_pyz(ZlibArchiveReader(str(pyz)), pyz)
    except Exception as e:
        print(f'  warning: could not read {pyz}: {e}', file=sys.stderr)

# CArchive embedded in the frozen executable (PyInstaller 6 macOS .app).
if exe.is_file():
    try:
        pkg = CArchiveReader(str(exe))
        names.update(pkg.toc)
        for key, entry in pkg.toc.items():
            typecode = entry[-1] if isinstance(entry, tuple) and entry else None
            if typecode == 'z' or 'PYZ' in str(key).upper() or str(key).endswith('.pyz'):
                try:
                    add_pyz(pkg.open_embedded_archive(key), f'{exe.name}:{key}')
                except Exception as e:
                    print(f'  warning: could not open embedded {key}: {e}', file=sys.stderr)
    except Exception as e:
        print(f'  warning: could not read CArchive from {exe}: {e}', file=sys.stderr)

if not pyz_found:
    print('no PyInstaller PYZ archive found in the .app (standalone or embedded)', file=sys.stderr)
    sys.exit(1)

# Collected as loose .py / .pyc outside the PYZ (rare, but accept).
for mod, pattern in (
    ('diatomspec.identify_gui', 'identify_gui.py*'),
    ('diatomspec.cards_gui', 'cards_gui.py*'),
    ('diatomspec.molcards_gui', 'molcards_gui.py*'),
    ('diatomspec.picker', 'picker.py*'),
    ('diatomspec.atoms', 'atoms.py*'),
):
    for p in app.rglob(pattern):
        if 'diatomspec' in p.parts or mod != 'diatomspec.atoms':
            names.add(mod)
            break

def present(mod: str) -> bool:
    if mod in names:
        return True
    prefix = mod + '.'
    return any(n == mod or str(n).startswith(prefix) for n in names)

required = (
    'diatomspec.atoms',
    'diatomspec.identify_gui',
    'diatomspec.cards_gui',
    'diatomspec.molcards_gui',
    'diatomspec.picker',
)
optional_pyz = ('scipy.signal', 'scipy.ndimage', 'scipy.stats')  # often only as package dirs
hard = [m for m in required if not present(m)]
if hard:
    print('missing from PYZ/collected modules: ' + ', '.join(hard), file=sys.stderr)
    sys.exit(1)
for m in required:
    print(f'  ok (PYZ/collected): {m}')
for m in optional_pyz:
    if present(m):
        print(f'  ok (PYZ/collected): {m}')
    else:
        print(f'  ok (package dir): {m}')
"

# Frozen data layout expected by diatomspec.paths.data_dir() / atoms.DATA / systems.COVERAGE.
echo "Smoke test: frozen data_dir layout (systems + atoms + coverage under MEIPASS diatomspec/data)"
DATA_ROOT=""
for cand in \
  "$MEIPASS" \
  "$APP/Contents/Frameworks" \
  "$APP/Contents/Resources" \
  "$APP/Contents/MacOS"
do
  if [[ -f "$cand/diatomspec/data/atoms/Ar_I.csv" \
     && -f "$cand/diatomspec/data/systems/Ar_I.toml" \
     && -f "$cand/diatomspec/data/coverage.json" ]]; then
    DATA_ROOT="$cand"
    break
  fi
done
[[ -n "$DATA_ROOT" ]] || fail "frozen layout missing diatomspec/data/{atoms/Ar_I.csv,systems/Ar_I.toml,coverage.json}"
echo "  data_dir layout: $DATA_ROOT/diatomspec/data"

# SHA-256 of the distributable zip (written by tools/build_app.sh).
VERSION="$(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$PLIST" 2>/dev/null || true)"
[[ -n "$VERSION" ]] || fail "could not read CFBundleShortVersionString for checksum check"
ZIP="${ROOT}/dist/diatomspec-${VERSION}-macos-arm64.zip"
SHA256="${ZIP}.sha256"
[[ -f "$ZIP" ]] || fail "missing distributable archive: $ZIP"
[[ -f "$SHA256" ]] || fail "missing checksum file: $SHA256"
echo "Verifying SHA-256: $(basename "$SHA256")"
(
  cd "$(dirname "$ZIP")"
  shasum -a 256 -c "$(basename "$SHA256")"
)

echo "verify_app: OK ($APP)"
