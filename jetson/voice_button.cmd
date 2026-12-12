@echo off
chcp 65001 >nul
rem Demo talk button (Windows, double-click). Enter = record 4s on the Jetson mic, transcribe, run.
rem Needs the Jetson hub started with jetson/hub_fifo.sh (see hub/README.md).
cd /d "%~dp0.."
python jetson\voice_button.py %*
pause
