# Build dist\diatomspec-<version>-win64.zip (run from the repository root, in a clean venv with
#   pip install numpy scipy PySide6-Essentials pyqtgraph pyinstaller )
param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$version = (Select-String -Path pyproject.toml -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
& $Python -m PyInstaller --noconfirm --clean --windowed --onedir --name diatomspec `
    --paths . --add-data "$PWD/diatomspec/data/systems;diatomspec/data/systems" `
    --add-data "$PWD/diatomspec/data/icon.png;diatomspec/data" --icon "$PWD/tools/icon.ico" `
    --exclude-module matplotlib --exclude-module tkinter --specpath build tools/gui_main.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
$out = "dist/diatomspec"
Copy-Item LICENSE, README.md $out
& $Python tools/collect_licenses.py "$out/licenses"
if ($LASTEXITCODE -ne 0) { throw "collect_licenses failed" }
Compress-Archive -Path $out -DestinationPath "dist/diatomspec-$version-win64.zip" -Force
