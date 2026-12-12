@echo off
chcp 65001 >nul
rem Hub screen + read the hub speech lines on this PC speaker (Windows, double-click).
rem Hub must run via jetson/hub_fifo.sh logging to ~/hub_console.log. If USB drops, just reopen this.
cd /d "%~dp0.."
ssh -o ServerAliveInterval=5 hansungai@192.168.55.1 "tail -n 0 -F ~/hub_console.log" | python jetson\speak_laptop.py
pause
