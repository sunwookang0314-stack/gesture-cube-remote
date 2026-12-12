@echo off
chcp 65001 >nul
rem 허브 화면 + "말:" 줄을 이 PC 스피커로 (윈도우, 더블클릭). 젯슨 허브를 hub_fifo.sh로 켜고 ~/hub_console.log에 남길 때
rem USB가 끊기면 이 창만 다시 켜면 된다 (허브는 젯슨에서 계속 돎)
cd /d "%~dp0.."
ssh -o ServerAliveInterval=5 hansungai@192.168.55.1 "tail -n 0 -F ~/hub_console.log" | python jetson\speak_laptop.py
pause
