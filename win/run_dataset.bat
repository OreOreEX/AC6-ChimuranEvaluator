@echo off
rem Dataset: analyse recordings into dataset\<id>\ (raw HUD observations + evaluation per match)
rem   drag and drop .mp4 files onto this file, or:
rem   run_dataset.bat C:\rec\a.mp4 C:\rec\b.mp4     analyse (known recordings are skipped)
rem   run_dataset.bat --reeval                      rebuild the evaluation only (no video needed)
rem   run_dataset.bat --list                        list the matches
if "%~1"=="" goto list
if "%~1"=="--list" goto list
if "%~1"=="--reeval" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" dataset reeval
  goto end
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" dataset build %*
goto end
:list
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" dataset list
:end
pause
