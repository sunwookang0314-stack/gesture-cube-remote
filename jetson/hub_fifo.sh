#!/bin/bash
# 허브를 키보드 대신 파이프 ~/hub_in 으로 줄을 받게 켠다 (12/12 승하, 젯슨에서 실행).
# 윈도우 터미널에서 ssh -t로 한글을 치면 허브 입력 스레드가 UnicodeDecodeError로 죽어서 만든 우회.
# 노트북에서 jetson/voice_button.py 로 v(녹음)·문장을 보낸다. 젯슨 안에서는:
#   printf 'v\n' > ~/hub_in                  # 4초 녹음 → 받아쓰기 → 실행
#   printf '%s\n' '> 공부할게' > ~/hub_in    # 문장 명령
# USB가 끊겨도 허브가 안 꺼지게 하려면:
#   PYTHONUNBUFFERED=1 setsid nohup bash jetson/hub_fifo.sh > ~/hub_console.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
rm -f ~/hub_in && mkfifo ~/hub_in
sleep infinity > ~/hub_in &                  # 쓰는 쪽을 하나 열어 둬야 printf가 끝나도 허브 입력이 안 닫힘
S=$!
trap 'kill $S 2>/dev/null; rm -f ~/hub_in' EXIT
python3 hub/main.py --mqtt fake "$@" < ~/hub_in
