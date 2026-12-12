@echo off
rem Overlay mode: analyze the screen at 2 Hz and serve http://127.0.0.1:8765/ (settings), /bar, /panel
rem   run_overlay.bat                 last used input (first run: monitor 1); switch at http://127.0.0.1:8765/
rem   run_overlay.bat --window armoredcore6.exe   only the AC6 window (add --hud to draw over the game)
rem   run_overlay.bat --screen 2      force monitor 2
rem   run_overlay.bat --camera 0      OBS Virtual Camera / capture card
rem   run_overlay.bat --video x.mp4   recording, real-time pace (test)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" overlay %*
