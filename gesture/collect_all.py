"""동작 데이터 한 사람 몫 (6동작 x 윗면 2개 x 40회. 윗면은 1번과 그 반대쪽 6번, README 3절 면 번호). 윈도우·맥 공통. 큐브 보드를 노트북에 꽂고 레포 폴더에서:

    python gesture/collect_all.py --person chanhee      # 맥은 python3

--person은 동작을 하는 사람 (영문). 사람마다 다르게 써야 데이터가 안 섞인다.
동작마다 스페이스바(시작) → 동작 → 엔터(끝) (collect.py --key). 40번이 차면 다음 동작으로 넘어가기 전에 엔터를 한 번 더 기다린다.
tap·double_tap·idle은 마이크도 녹음한다 (B2 소리 결합, 문서 3.5). 셋 다 같은 USB 마이크, 시연 때도 그 마이크.
파일 하나를 다 찍을 때마다 check_file.py로 바로 점검한다 (버린 동작, 같은 값 줄, 감지 기준값 여유). '다시 찍기'면 끝에 모아서 알려 준다.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from collect import LABELS, find_port

HERE = Path(__file__).resolve().parent
TIPS = {"shake": "손에 들고 1초쯤 흔들기", "flip": "위아래 뒤집기 (뒤집고 놓는 데까지)", "tap": "큐브를 손가락으로 한 번 톡",
        "double_tap": "손가락으로 톡톡 두 번", "rotate": "다이얼처럼 세운 축으로 돌리기",
        "idle": "집어 들기, 내려놓기, 책상에 툭 놓기, 들고 걷기를 섞기 (뒤집지 않음)"}
AUDIO = ("tap", "double_tap", "idle")


def run(args):
    """collect.py 실행. Ctrl+C는 collect.py가 받아서 지금까지 것을 저장하니 끝날 때까지 기다린다."""
    p = subprocess.Popen([sys.executable, str(HERE / "collect.py"), *args])
    try:
        return p.wait()
    except KeyboardInterrupt:
        return p.wait()


def mic_check():
    """맥은 터미널에 마이크 권한이 없으면 에러 없이 0만 녹음된다 → 시작 전에 2초 들어 본다."""
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError:
        sys.exit("마이크 녹음에 sounddevice가 필요하다: pip install sounddevice numpy  (마이크 없이 하려면 --no-audio)")
    print(f"녹음 마이크: {sd.query_devices(sd.default.device[0])['name']}")
    input("2초 동안 책상을 손가락으로 두드린다. 준비되면 엔터 ")
    x = sd.rec(32000, samplerate=16000, channels=1, dtype="int16")
    sd.wait()
    peak = int(np.abs(x.astype(np.int32)).max())
    print(f"가장 큰 소리 {peak} (32767이 최대)")
    if peak == 0:
        sys.exit("소리가 0이다. 맥이면 시스템 설정 > 개인정보 보호 및 보안 > 마이크에서 터미널을 켜고 터미널을 다시 연다."
                 " 윈도우면 소리 설정에서 기본 입력 장치를 확인한다.")
    print("시연 때 쓸 USB 마이크가 아니면 Ctrl+C로 멈추고, 소리 설정에서 기본 입력을 USB 마이크로 바꾼 뒤 다시 실행한다.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True, help="동작을 하는 사람 (영문, 예: chanhee)")
    ap.add_argument("--port", help="안 주면 자동으로 찾음 (예: /dev/cu.usbmodem1101, COM4)")
    ap.add_argument("--labels", nargs="+", default=LABELS, choices=LABELS)
    ap.add_argument("--faces", nargs="+", type=int, default=[1, 6], choices=range(1, 7), help="위로 둘 면 번호 (기본 1과 반대쪽 6)")
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--no-audio", action="store_true", help="마이크 없이")
    a = ap.parse_args()

    port = a.port or find_port()
    print(f"포트 {port}")
    failed = []
    try:
        if not a.no_audio:
            mic_check()
        if run(["--check", "--port", port]):
            sys.exit("점검 실패 - 멈춤 (큐브 선·펌웨어 확인)")
        for g in a.labels:
            for f in a.faces:
                side = f"{f}번 면" + (" (1번의 반대쪽, 뒤집어 놓은 상태)" if f == 6 else "")
                input(f"\n=== [{g}] {TIPS[g]} / {side}이 위로 / 준비되면 엔터 ")
                audio = ["--audio"] if (not a.no_audio and g in AUDIO) else []
                t0 = time.time()
                if run(["--port", port, "--person", a.person, "--label", g, "--face", str(f),
                        "--count", str(a.count), "--key", *audio]):
                    failed.append(f"{g} 면{f}")
                    print(f"!! {g} 면{f} 다시 찍어야 함")
                    continue
                new = [p for p in (HERE / "data" / "raw" / a.person).glob(f"{g}_face{f}_*.csv") if p.stat().st_mtime >= t0 - 1]
                if new and subprocess.run([sys.executable, str(HERE / "check_file.py"), str(max(new, key=lambda p: p.stat().st_mtime))]).returncode:
                    failed.append(f"{g} 면{f}")
                    print(f"!! {g} 면{f} 다시 찍어야 함 (위 점검)")
    except KeyboardInterrupt:
        print("\n중단")
    print(f"\n저장 위치: {HERE / 'data' / 'raw' / a.person}  (이 폴더를 통째로 압축해서 넘기기)")
    if failed:
        print("다시 찍을 것:", ", ".join(failed),
              f"\n  예: python gesture/collect_all.py --person {a.person} --labels {failed[0].split()[0]} --faces {failed[0][-1]}")


if __name__ == "__main__":
    main()
