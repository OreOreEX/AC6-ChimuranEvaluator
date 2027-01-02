# AC6 3v3 realtime eval launcher
#   .\run.ps1                                  start the app (open a recording from the menu)
#   .\run.ps1 C:\path\to\ac6_team.mp4          play recording with live eval
#   .\run.ps1 0 --live                          OBS Virtual Camera (device 0)
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
$uv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
if (-not (Test-Path $uv)) {
    Write-Host "Installing uv..."
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
}
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $uv venv --python 3.12 .venv
}
# cheap when already satisfied; picks up packages added by an update (e.g. audio)
& $uv pip install -q --python .venv\Scripts\python.exe -r requirements.txt
if ($Rest -and $Rest[0] -eq "overlay") {
    $args2 = @($Rest | Select-Object -Skip 1)
    & .venv\Scripts\python.exe overlay_server.py @args2
} elseif ($Rest -and $Rest[0] -eq "qt") {
    # PySide6 (Qt) version of the player; installed only when used (about 100 MB)
    & $uv pip install -q --python .venv\Scripts\python.exe -r requirements-qt.txt
    $args2 = @($Rest | Select-Object -Skip 1)
    & .venv\Scripts\python.exe realtime_qt.py @args2
} elseif ($Rest -and $Rest[0] -eq "dataset") {
    $args2 = @($Rest | Select-Object -Skip 1)
    & .venv\Scripts\python.exe dataset.py @args2
} elseif ($Rest) { & .venv\Scripts\python.exe realtime.py @Rest } else { & .venv\Scripts\python.exe realtime.py }
