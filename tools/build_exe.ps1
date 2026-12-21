# BOLOS (GNU LGPL v2) is shipped as plain .py files, not inside the archive, so that it
# can be replaced: _internal/diatomspec/_vendor/bolos/.
# Build dist\diatomspec-<version>-win64.zip (run from the repository root, in a clean venv with
#   pip install numpy scipy PySide6-Essentials pyqtgraph pyinstaller )
param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$version = (Select-String -Path pyproject.toml -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
& $Python -m PyInstaller --noconfirm --clean --windowed --onedir --name diatomspec `
    --paths . --add-data "$PWD/diatomspec/data/systems;diatomspec/data/systems" `
    --add-data "$PWD/diatomspec/data/atoms;diatomspec/data/atoms" `
    --add-data "$PWD/diatomspec/data/coverage.json;diatomspec/data" `
    --add-data "$PWD/diatomspec/data/icon.png;diatomspec/data" --icon "$PWD/tools/icon.ico" `
    --exclude-module matplotlib --exclude-module tkinter `
    --exclude-module diatomspec._vendor.bolos `
    --add-data "$PWD/diatomspec/_vendor/bolos/*.py;diatomspec/_vendor/bolos" `
    --add-data "$PWD/diatomspec/_vendor/bolos/LICENSE.txt;diatomspec/_vendor/bolos" `
    --add-data "$PWD/diatomspec/_vendor/bolos/ORIGIN.md;diatomspec/_vendor/bolos" `
    --hidden-import scipy.sparse --hidden-import scipy.sparse.linalg --hidden-import scipy.integrate `
    --hidden-import scipy.interpolate --hidden-import scipy.constants --hidden-import scipy.signal --hidden-import scipy.ndimage --hidden-import scipy.stats --hidden-import diatomspec.identify_gui --hidden-import diatomspec.cards_gui --hidden-import diatomspec.molcards_gui --hidden-import diatomspec.picker --hidden-import logging `
    --specpath build tools/gui_main.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
$out = "dist/diatomspec"
Copy-Item LICENSE, README.md $out
& $Python tools/collect_licenses.py "$out/licenses"
if ($LASTEXITCODE -ne 0) { throw "collect_licenses failed" }
Compress-Archive -Path $out -DestinationPath "dist/diatomspec-$version-win64.zip" -Force
