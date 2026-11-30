# Legt eine Desktop- und Startmenue-Verknuepfung fuer die FEM-GUI an (Windows).
# Normalerweise per Doppelklick auf install_desktop_icon.bat starten.
# Optional anderes Python (z.B. venv):  .\install_desktop_icon.ps1 -Python C:\pfad\venv\Scripts\python.exe
param([string]$Python = "")
$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not (Test-Path "$dir\fem_gui.py")) { throw "fem_gui.py nicht im Ordner $dir" }

if (-not $Python) {
    if ($env:VIRTUAL_ENV -and (Test-Path "$env:VIRTUAL_ENV\Scripts\python.exe")) {
        $Python = "$env:VIRTUAL_ENV\Scripts\python.exe"
    } else {
        $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
        if (-not $cmd) { $cmd = Get-Command py.exe -ErrorAction SilentlyContinue }
        if (-not $cmd) { throw "Python nicht gefunden. Python installieren oder -Python <Pfad> angeben." }
        $Python = $cmd.Source
        if ($cmd.Name -eq "py.exe") { $Python = (& py -c "import sys;print(sys.executable)").Trim() }
    }
}
# pythonw.exe = Python ohne Konsolenfenster
$pyw = Join-Path (Split-Path -Parent $Python) "pythonw.exe"
if (-not (Test-Path $pyw)) { $pyw = $Python }

& $Python -c "import qtpy, pyvista, pyvistaqt" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "WARNUNG: $Python findet qtpy/pyvista/pyvistaqt nicht (pip install -r requirements.txt)" -ForegroundColor Yellow
}

$ws = New-Object -ComObject WScript.Shell
$targets = @(
    (Join-Path ([Environment]::GetFolderPath("Desktop")) "FEM interaktiv.lnk"),
    (Join-Path ([Environment]::GetFolderPath("Programs")) "FEM interaktiv.lnk")
)
foreach ($t in $targets) {
    $s = $ws.CreateShortcut($t)
    $s.TargetPath = $pyw
    $s.Arguments = '"' + "$dir\fem_gui.py" + '"'
    $s.WorkingDirectory = $dir
    $s.IconLocation = "$dir\fem_icon.ico"
    $s.Description = "FEM interaktiv"
    $s.Save()
    Write-Host "Verknuepfung: $t"
}
Write-Host "Fehlerausgaben des Programms: $env:USERPROFILE\fem_gui.log"
