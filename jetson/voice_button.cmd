@echo off
chcp 65001 >nul
rem 시연용 말하기 버튼 (윈도우, 더블클릭). 엔터 = 4초 녹음 → 받아쓰기 → 실행. 젯슨 허브는 jetson/hub_fifo.sh로 켜져 있어야 함
cd /d "%~dp0.."
python jetson\voice_button.py %*
pause
