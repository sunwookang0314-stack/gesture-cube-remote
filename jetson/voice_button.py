"""시연용 말하기 버튼 — 노트북(맥·윈도우)에서 실행 (12/12 승하).

    python3 jetson/voice_button.py [hansungai@192.168.55.1]

엔터만 누르면 젯슨 허브에 v를 보내 4초 녹음 → Whisper 받아쓰기 → 바로 실행.
글자를 치고 엔터 = 그 문장을 폰 명령으로 보냄 (마이크가 안 될 때 대신). q = 끝 (허브는 안 끔).
허브는 젯슨에서 bash jetson/hub_fifo.sh 로 켜져 있어야 한다. 줄을 UTF-8 그대로 넘겨서 윈도우에서도 한글이 안 깨진다.
"""
import subprocess
import sys

HOST = sys.argv[1] if len(sys.argv) > 1 else "hansungai@192.168.55.1"


def send(line):
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=8", HOST, "cat >> ~/hub_in"], input=(line + "\n").encode("utf-8"))
    return r.returncode == 0


print("=" * 44)
print("  엔터 = 말하기 (누르고 바로 4초 안에 말한다)")
print("  글자 + 엔터 = 그 문장을 대신 보냄 · q = 끝")
print("=" * 44)
while True:
    try:
        line = input("\n[엔터를 누르고 말하세요] ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if line.lower() == "q":
        break
    if not line:
        print("   ● 녹음 중 … 지금 말하세요 (4초)" if send("v") else "   젯슨 연결 안 됨 — USB·ssh 확인")
    else:
        print("   보냄" if send("> " + line.lstrip("> ")) else "   젯슨 연결 안 됨 — USB·ssh 확인")
