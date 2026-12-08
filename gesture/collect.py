"""큐브 동작 데이터 수집기 (방향성 문서 3.2).

Arduino(firmware/cube_arduino)가 보내는 100Hz IMU를 끊김 없이 파일에 저장하고,
스위치를 누르고 있는 구간에 동작 이름(라벨)을 붙인다. 창 자르기는 여기서 하지 않는다
(시연 때와 같은 자동 분할 코드로 나중에 자른다 — 학습 입력과 실행 입력을 같게 하려고).

    # 1) 하드웨어 점검 (IMU 100Hz, 중력 1g, 조도, 스위치, PING)
    python collect.py --check
    python collect.py --check --actuators        # 부저·LED·서보도 한 번씩 움직여 봄
    python collect.py --check --sec 30 --shake   # 30초 세게 흔들면서 끊김만 확인 (선 접촉)

    # 2) 수집: 한 번 실행 = 한 사람 · 한 동작 · 한 윗면
    python collect.py --person seungha --label shake --face 1 --count 40
    python collect.py --person seungha --label tap --face 2 --count 40 --audio   # 마이크도 같이 녹음 (3.5)

동작 하나를 할 때마다 스위치를 누른 채로 하고, 끝나면 뗀다. idle은 누른 채로
집어 들기·내려놓기·책상에 툭 놓기·들고 걷기를 섞는다(뒤집지 않고).
스위치가 없으면 --key: 스페이스바를 누르고 동작, 끝나면 엔터 (윈도우·맥 공통, 이 터미널 창에서).
    python collect.py --keytest          # 보드 없이 키 입력만 시험
한 사람 몫을 한 번에 돌리는 건 collect_all.py.
--count 번 떼면 2초 더 받은 뒤 끝난다 (마지막 동작의 1.5초 창이 다 들어가게). 중간에 Ctrl+C를 눌러도 그때까지 저장된다.

결과: data/raw/<사람>/<동작>_face<면>_<시각>.csv (+ .json 기록, --audio면 .wav)
  csv 칸: t_host(초, epoch), ms(Arduino), ax, ay, az, gx, gy, gz(원시 int16), light, sw, seg, label
  seg = 몇 번째 누름인지(누르고 있지 않으면 0), label = 누르고 있을 때만 동작 이름
"""
import argparse
import csv
import json
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import serial
from serial.tools import list_ports

LABELS = ["shake", "flip", "tap", "double_tap", "rotate", "idle"]
BAUD = 115200
ACC_LSB_PER_G = 4096.0      # ±8g (2.6)
GYRO_LSB_PER_DPS = 32.8     # ±1000°/s (2.6)
IMU_HZ = 100
GAP_MS = 15                 # 샘플 간격이 이보다 길면 끊김으로 셈
TAIL_SEC = 2.0              # 마지막 누름 뒤 더 받는 시간. 창은 시작점 뒤 1.25초가 필요해서, 짧게 누른 두드리기도 잘리도록 2초
STALE_SEC = 0.05            # 점검 끝에 마지막 샘플이 이보다 오래됐으면 스트림이 멈춘 것
INT16 = (-32768, 32767)
HERE = Path(__file__).resolve().parent


def find_port():
    ports = list(list_ports.comports())
    good = [p for p in ports if p.vid in (0x2341, 0x2A03, 0x1A86)          # Arduino, Arduino.org, CH340 (윈도우는 이름이 'USB 직렬 장치'라 VID로)
            or any(k in (p.device + " " + (p.description or "")).lower()
                   for k in ("usbmodem", "usbserial", "arduino", "ch340", "wchusb"))]
    if len(good) == 1:
        return good[0].device
    if len(good) > 1:                     # 포트 두 개 구성(큐브 Nano + 빵판 UNO): IMU D줄이 오는 보드를 고른다
        imu = [p.device for p in good if sends_imu(p.device)]
        if len(imu) == 1:
            print(f"보드 {len(good)}개 중 IMU가 오는 {imu[0]}를 씀 (다른 건 --port로)")
            return imu[0]
    print("Arduino 포트를 고르지 못했다. --port로 지정한다. 보이는 포트:")
    for p in ports:
        print("  ", p.device, "-", p.description)
    sys.exit(1)


def sends_imu(port, sec=3.0):
    """포트를 잠깐 열어 D줄이 오는지 본다. UNO는 열 때 재시작(약 1.6초)해서 3초 본다. 못 열면 False."""
    try:
        with serial.Serial(port, BAUD, timeout=0.2) as ser:
            t0 = time.time()
            while time.time() - t0 < sec:
                if ser.readline().startswith(b"D,"):
                    return True
    except (serial.SerialException, OSError):
        pass
    return False


def open_board(port):
    """포트를 열면 UNO가 리셋된다 → 부팅 줄(I,BOOT)을 기다린다."""
    ser = serial.Serial(port, BAUD, timeout=0.2)
    t0, info = time.time(), []
    while time.time() - t0 < 4:
        line = ser.readline().decode("ascii", "ignore").strip()
        if line.startswith("I,"):
            info.append(line)
            print(" ", line)
            if line.startswith("I,IMU"):
                return ser, info
    print("부팅 정보를 못 받았다 (펌웨어를 올렸는지, 포트·속도 115200이 맞는지 확인). 그래도 계속한다.")
    return ser, info


def parse_d(p):
    """D줄 칸 목록 → (ms, [6축]) 또는 None. 칸 수 8개, 정수, ms ≥ 0, 6축이 int16 범위일 때만 유효한 샘플."""
    if len(p) != 8 or p[0] != "D":
        return None
    try:
        ms, *v = (int(x) for x in p[1:])
    except ValueError:
        return None
    if ms < 0 or any(not INT16[0] <= x <= INT16[1] for x in v):
        return None
    return ms, v


def send(ser, text):
    ser.write((text + "\n").encode("ascii"))


class Audio:
    """마이크를 WAV로 녹음. 첫 블록의 PC 시각을 기록해 IMU(t_host)와 맞춘다 (정밀도 수십 ms, 3.2)."""

    def __init__(self, path, rate=16000):
        import sounddevice as sd    # --audio일 때만 필요
        self.wav = wave.open(str(path), "wb")
        self.wav.setnchannels(1)
        self.wav.setsampwidth(2)
        self.wav.setframerate(rate)
        self.rate, self.t0, self.frames = rate, None, 0
        self.stream = sd.InputStream(samplerate=rate, channels=1, dtype="int16", callback=self._cb)
        self.stream.start()

    def _cb(self, data, n, time_info, status):
        if self.t0 is None:
            self.t0 = time.time() - n / self.rate      # 이 블록 첫 샘플의 대략적 시각
        self.wav.writeframes(data.tobytes())
        self.frames += n

    def close(self):
        self.stream.stop()
        self.stream.close()
        self.wav.close()
        return {"rate": self.rate, "t0_host": self.t0, "frames": self.frames, "seconds": round(self.frames / self.rate, 2)}


def check(ser, actuators, sec=5.0, shake=False):
    send(ser, "C,PING")
    stats = {"D": 0, "gaps": 0, "bad": 0, "ack": [], "err": []}
    last = {"light": None, "sw": None, "acc_g": None, "gyro_dps": None}
    prev_ms, last_d, t0 = None, None, time.time()
    plan = [(1.0, "C,BEEP,confirm"), (1.5, "C,LED,50"), (2.5, "C,LED,0"), (3.0, "C,SERVO,60"), (4.0, "C,SERVO,90")] if actuators else []
    if shake:
        print(f"  {sec:.0f}초 동안 큐브를 세게 흔든다 (선 접촉 확인)")
    while time.time() - t0 < sec:
        while plan and time.time() - t0 >= plan[0][0]:
            send(ser, plan.pop(0)[1])
        f = ser.readline().decode("ascii", "ignore").strip().split(",")
        if f[0] == "D":
            d = parse_d(f)
            if d is None:                                   # 칸 수·범위가 틀린 줄은 샘플로 안 셈
                stats["bad"] += 1
                continue
            ms, v = d
            if prev_ms is not None and ms - prev_ms > GAP_MS:
                stats["gaps"] += 1
            prev_ms, last_d = ms, time.time()
            stats["D"] += 1
            last["acc_g"] = round(sum(a * a for a in v[0:3]) ** 0.5 / ACC_LSB_PER_G, 3)
            last["gyro_dps"] = round(max(abs(g) for g in v[3:6]) / GYRO_LSB_PER_DPS, 1)
        elif f[0] == "L" and len(f) == 2 and f[1].isdigit():
            last["light"] = int(f[1])
        elif f[0] == "B" and len(f) == 2 and f[1] in ("0", "1"):
            last["sw"] = int(f[1])
            print("  스위치", "누름" if f[1] == "1" else "뗌")
        elif f[0] == "A":
            stats["ack"].append(f[1])
        elif f[0] == "E":
            stats["err"].append(",".join(f))
    rate = stats["D"] / sec
    stale = None if last_d is None else time.time() - last_d        # 끝 무렵 멈춤은 다음 샘플이 없어 간격으로 안 잡힘
    if stale is not None and stale > STALE_SEC:
        stats["gaps"] += 1
    imu_err = [e for e in stats["err"] if e.startswith("E,IMU")]
    print(f"\nIMU {rate:.1f}Hz (목표 {IMU_HZ}) · 끊김 {stats['gaps']}"
          + (f" (끝 {stale * 1000:.0f}ms 동안 샘플 없음)" if stale is not None and stale > STALE_SEC else "")
          + f" · 깨진 D줄 {stats['bad']} · 가속도 크기 {last['acc_g']}g (가만히 두면 약 1.0) · "
          f"자이로 최대 {last['gyro_dps']}°/s · 조도 {last['light']} · 스위치 {last['sw']}")
    print("ACK:", stats["ack"] or "없음", "| 오류:", stats["err"] or "없음")
    # README 2절 통과 기준: 약 100Hz, 끊김 0, IMU 읽기 오류 없음, 가만히 1g, PING 응답
    fails = []
    if abs(rate - IMU_HZ) >= 3:
        fails.append(f"IMU {rate:.1f}Hz")
    if stats["gaps"]:
        fails.append(f"끊김 {stats['gaps']}")
    if imu_err:
        fails.append(f"IMU 읽기 오류 {len(imu_err)}")
    if stats["bad"]:
        fails.append(f"깨진 D줄 {stats['bad']}")
    if not shake and not (last["acc_g"] and 0.8 < last["acc_g"] < 1.2):     # 흔들기 점검은 1g를 안 봄
        fails.append(f"가속도 {last['acc_g']}g")
    if "PING" not in stats["ack"]:
        fails.append("PING 응답 없음")
    print("점검 통과" if not fails else "점검 실패: " + ", ".join(fails)
          + " — 끊김·읽기 오류면 큐브 선 접촉, 가속도가 1g가 아니면 측정 범위·배선 확인")
    return not fails


class Keys:
    """--key: 스페이스바 = 누름 시작, 엔터 = 누름 끝 (윈도우·맥·리눅스 공통, 이 터미널 창에서).
    터미널은 키를 뗀 순간을 알려 주지 않아서 '누르고 있는 동안'을 못 읽는다. 키 하나로 시작·끝을 번갈아 하면
    꾹 눌렀을 때 자동 반복(윈도우 기본 0.5초 뒤부터)이 끝으로 읽혀 그 뒤가 다 뒤집힌다. 그래서 키를 둘로 나눴다:
    스페이스는 몇 번을 눌러도 '시작', 엔터는 몇 번을 눌러도 '끝'이라 꾹 눌러도, 한 번 빼먹어도 어긋나지 않는다."""

    def __init__(self, read=None):
        self.state, self._restore = 0, None
        if read:                                    # 시험용
            self._read = read
        elif sys.platform == "win32":
            import msvcrt
            self._read = lambda: msvcrt.getwch() if msvcrt.kbhit() else ""
        else:
            import os, select, termios, tty
            if not sys.stdin.isatty():
                sys.exit("--key는 터미널 창에서 직접 실행해야 한다")
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            tty.setcbreak(fd)                       # 엔터 없이 한 글자씩, 화면에 안 찍힘 (Ctrl+C는 그대로)
            self._restore = lambda: termios.tcsetattr(fd, termios.TCSAFLUSH, old)   # 남은 키 입력은 버림
            self._read = lambda: os.read(fd, 1).decode("ascii", "ignore") if select.select([fd], [], [], 0)[0] else ""

    def poll(self):
        while True:
            c = self._read()
            if not c:
                return self.state
            if c == " ":
                self.state = 1
            elif c in "\r\n":
                self.state = 0

    def close(self):
        self.poll()                                 # 윈도우: 남은 키 입력 비우기 (다음 엔터 대기로 새지 않게)
        if self._restore:
            self._restore()


def collect(ser, info, args):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) / args.person
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"{args.label}_face{args.face}_{stamp}"
    f = open(base.with_suffix(".csv"), "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["t_host", "ms", "ax", "ay", "az", "gx", "gy", "gz", "light", "sw", "seg", "label"])
    audio = Audio(base.with_suffix(".wav")) if args.audio else None

    key = Keys() if args.key else None
    light, sw, seg, active, presses, events = None, 0, 0, False, [], []
    valid = 0                                   # IMU 샘플이 들어온 누름만 셈
    n_d, gaps, bad, prev_ms, last_flush = 0, 0, 0, None, time.time()
    done_at, t_start = None, time.time()
    if not any(i.startswith("I,IMU,ok") for i in info):
        print("! IMU가 준비되지 않았다 (I,IMU,ok 없음) — 큐브 선을 확인한다. IMU 샘플이 없는 누름은 세지 않는다.")

    def switch(new, now):                       # 스위치(또는 --key 스페이스바)가 바뀜
        nonlocal seg, active, valid, done_at, sw
        if new == 1 and sw == 0 and done_at is None:          # 다 모은 뒤 꼬리 2초 동안의 누름은 기록 안 함
            seg += 1
            active = True
            presses.append({"seg": seg, "t_start": round(now, 4), "ms_start": prev_ms, "n": 0})
            if key:
                print(f"  ▶ {valid + 1}번째 시작 (동작이 끝나면 엔터)")
        elif new == 0 and active:
            active = False
            pr = presses[-1]
            pr.update(t_end=round(now, 4), ms_end=prev_ms, sec=round(now - pr["t_start"], 2))
            if pr["n"] == 0:                                 # IMU가 빠졌거나 끊긴 동안 누름
                pr["ok"] = False
                print(f"  ✗ {args.label} {pr['sec']:.2f}s — 유효한 IMU 샘플 0개, 안 셈 (큐브 선 확인 후 다시)")
            else:
                pr["ok"] = True
                valid += 1
                note = " ← 너무 짧음, 확인" if pr["sec"] < 0.2 else (" ← 김 (창은 1.5초)" if pr["sec"] > 4 else "")
                print(f"  {valid:>3}/{args.count} {args.label} {pr['sec']:.2f}s · {pr['n']}샘플{note}")
                if valid >= args.count:
                    done_at = now + TAIL_SEC
        sw = new

    how = "스페이스바를 누르고 동작, 끝나면 엔터" if key else "스위치를 누른 채로 동작하고 떼세요"
    print(f"\n[{args.person}] {args.label} · 윗면 {args.face} · {args.count}번. {how}. (Ctrl+C로 중단)\n")
    try:
        while done_at is None or time.time() < done_at:
            raw = ser.readline()
            if not raw:
                continue
            now = time.time()
            p = raw.decode("ascii", "ignore").strip().split(",")
            if key:
                k = key.poll()
                if k != sw:
                    switch(k, now)
            try:
                if p[0] == "D":
                    d = parse_d(p)
                    if d is None:                                # 칸 수·int16 범위가 틀리면 저장·집계 안 함
                        raise ValueError
                    ms, v = d
                    if prev_ms is not None and ms - prev_ms > GAP_MS:
                        gaps += 1
                    prev_ms = ms
                    n_d += 1
                    if active:
                        presses[-1]["n"] += 1
                    w.writerow([f"{now:.4f}", ms, *v, light if light is not None else "", sw,
                                seg if active else 0, args.label if active else ""])
                elif p[0] == "L":
                    light = int(p[1])
                elif p[0] == "B":
                    if not key:                                          # --key면 보드 스위치 줄은 안 씀
                        switch(int(p[1]), now)
                elif p[0] in ("E", "I", "A"):
                    events.append({"t": round(now, 4), "line": ",".join(p)})
                    if p[0] == "E":
                        print("  !", ",".join(p))
                else:
                    bad += 1
            except (ValueError, IndexError):
                bad += 1
            if now - last_flush > 1:
                f.flush()
                last_flush = now
    except KeyboardInterrupt:
        print("\n중단 — 지금까지 받은 것을 저장한다.")
    except serial.SerialException as e:
        print(f"\nArduino 연결이 끊겼다 ({e}) — 지금까지 받은 것을 저장한다. USB를 다시 꽂고 이 동작은 다시 모은다.")
    finally:
        if key:
            key.close()
        f.close()
        meta = {
            "person": args.person, "label": args.label, "face": args.face, "count_target": args.count,
            "presses": presses, "imu_samples": n_d, "imu_gaps": gaps, "bad_lines": bad,
            "seconds": round(time.time() - t_start, 1), "port": ser.port, "firmware": info, "events": events,
            "imu_hz": IMU_HZ, "acc_lsb_per_g": ACC_LSB_PER_G, "gyro_lsb_per_dps": GYRO_LSB_PER_DPS,
            "audio": audio.close() if audio else None, "created": stamp,
        }
        base.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        skipped = sum(1 for p in presses if p.get("ok") is False)
        print(f"\n저장: {base.with_suffix('.csv')} · 누름 {valid}/{args.count}"
              + (f" (IMU 없는 누름 {skipped}번 뺌)" if skipped else "")
              + f" · IMU {n_d}샘플 · 끊김 {gaps} · 깨진 줄 {bad}")
        if gaps or bad:
            print("끊김·깨진 줄이 있다 — 선 접촉과 USB를 확인한다. 많으면 이 파일은 다시 모은다.")
    ok = n_d > 0 and valid >= args.count
    if not ok:
        print("수집 실패: " + ("IMU 샘플을 하나도 못 받음 — 큐브 선·펌웨어 확인" if n_d == 0
                              else f"유효한 누름 {valid}/{args.count}") + " → 이 동작은 다시 모은다")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="예: /dev/cu.usbmodem1101, COM3 (없으면 자동으로 찾음)")
    ap.add_argument("--check", action="store_true", help="하드웨어 점검 5초")
    ap.add_argument("--actuators", action="store_true", help="--check 때 부저·LED·서보도 움직여 봄")
    ap.add_argument("--sec", type=float, default=5.0, help="--check 측정 시간 (초)")
    ap.add_argument("--shake", action="store_true", help="--check를 흔들면서: 끊김만 보고 1g 기준은 안 봄 (보통 --sec 30)")
    ap.add_argument("--person", help="수집한 사람 (영문, 예: seungha)")
    ap.add_argument("--label", choices=LABELS)
    ap.add_argument("--face", type=int, choices=range(1, 7), help="위를 향한 면 번호 1~6")
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--audio", action="store_true", help="마이크도 녹음 (pip install sounddevice numpy)")
    ap.add_argument("--key", action="store_true", help="스위치 대신 키보드: 스페이스바 = 시작, 엔터 = 끝 (윈도우·맥)")
    ap.add_argument("--keytest", action="store_true", help="보드 없이 --key 키 입력만 시험 (10초)")
    ap.add_argument("--out", default=str(HERE / "data" / "raw"), help="저장 폴더 (기본 gesture/data/raw)")
    args = ap.parse_args()
    if args.keytest:
        key, st, t0 = Keys(), 0, time.time()
        print("10초 동안 스페이스(시작)와 엔터(끝)를 번갈아 눌러 본다. 꾹 누르거나 같은 키를 여러 번 눌러도 한 번만 찍혀야 정상")
        try:
            while time.time() - t0 < 10:
                k = key.poll()
                if k != st:
                    st = k
                    print(f"  {time.time() - t0:5.2f}s", "▶ 시작" if k else "■ 끝")
                time.sleep(0.01)
        finally:
            key.close()
        return
    if not args.check and not (args.person and args.label and args.face):
        ap.error("수집에는 --person, --label, --face가 필요하다 (점검만 하려면 --check)")

    ser, info = open_board(args.port or find_port())
    try:
        if args.check:
            sys.exit(0 if check(ser, args.actuators, args.sec, args.shake) else 1)
        if not collect(ser, info, args):
            sys.exit(1)
    finally:
        ser.close()


if __name__ == "__main__":
    main()
