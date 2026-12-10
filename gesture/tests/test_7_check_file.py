"""check_file.py (찍자마자 점검)와 find_port (보드 두 개면 IMU가 오는 쪽). 보드 없이 돈다.
수집 리허설 전체(가짜 Nano + 가짜 키 → collect_all → check_file → dataset → train)는 맥에서 pty로 따로 돌려 봤다 (PR 설명)."""
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G))
OUT = Path(__file__).parent / "out" / "7"
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)

import collect, synth  # noqa: E402
from imu import read_stream, write_team  # noqa: E402

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c   # noqa: E731
res = []
subprocess.run([sys.executable, str(G / "synth.py"), "--out", str(OUT / "syn"), "--people", "1", "--reps", "10",
                "--faces", "top"], check=True, capture_output=True)
tap = OUT / "syn" / "p1" / "tap_facetop_synth.csv"


def run(*files):
    r = subprocess.run([sys.executable, str(G / "check_file.py"), *map(str, files)], capture_output=True, text=True,
                       encoding="utf-8", cwd=G)
    return r.returncode, r.stdout


def variant(name, fn):
    t, raw, btn = read_stream(tap)
    t, raw, btn = fn(t, raw.copy(), btn.copy())
    (OUT / "p1").mkdir(exist_ok=True)
    write_team(OUT / "p1" / name, t, raw, btn, "tap")
    return OUT / "p1" / name


rc, txt = run(tap)
res.append(ok(rc == 0 and "문제 없음" in txt and "같은 값 줄: 0/" in txt, "합성 tap → 문제 없음, 같은 값 줄 0"))


def hold(t, raw, btn, fs=99.0):                  # 센서 99Hz를 100Hz로 읽기: 가끔 앞 샘플을 한 번 더
    k = np.floor(np.floor(np.arange(len(raw)) / 100.0 * fs) * 100.0 / fs).astype(int)
    return t, raw[k], btn


rc, txt = run(variant("tap_face1_dup.csv", hold))
res.append(ok(rc == 0 and "PR #18" in txt, f"센서 99Hz → 같은 값 줄 경고 (다시 찍기는 아님): {[l for l in txt.splitlines() if '같은 값' in l][:1]}"))


def weak(t, raw, btn):                           # 가속도 크기의 1g 차이와 자이로를 1/4로: 기준값 1.5배를 못 넘는 누름
    a = raw[:, :3].astype(float)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    raw[:, :3] = np.round(a * (4096 + (n - 4096) / 4) / n).astype(np.int16)
    raw[:, 3:] = (raw[:, 3:] / 4).astype(np.int16)
    return t, raw, btn


rc, txt = run(variant("tap_face1_weak.csv", weak))
res.append(ok("약한 누름" in txt and "! 약한 누름" in txt, "움직임 1/4 → 약한 누름 경고"))


def noisy(t, raw, btn):                          # 가만히 있을 때 자이로 잡음 40°/s
    raw[:, 3:] = np.clip(raw[:, 3:] + np.random.default_rng(0).normal(0, 40 * 32.8 / 3, raw[:, 3:].shape), -32768, 32767)
    return t, raw.astype(np.int16), btn


rc, txt = run(variant("tap_face1_noisy.csv", noisy))
res.append(ok("잡음이 기준값 절반을 넘음" in txt, "가만히 있을 때 잡음 큼 → 경고"))


def early(t, raw, btn):                          # 누름을 0.6초 늦게 시작: 움직임이 누르기 전에 시작 → 버림
    on = np.flatnonzero(np.diff(btn, prepend=0) == 1)
    for a in on[:EARLY_N]:
        btn[a:a + 60] = 0
    return t, raw, btn


EARLY_N = 1
rc, txt = run(variant("tap_face1_early1.csv", early))
res.append(ok(rc == 0 and "다시 안 찍어도 됨" in txt, "누르기 전에 움직인 누름 1개 → 10% 이하라 그대로, 끝나는 코드 0"))
EARLY_N = 8
rc, txt = run(variant("tap_face1_early.csv", early))
res.append(ok(rc == 1 and "다시 찍기" in txt, "누르기 전에 움직인 누름 8개 → 10% 넘음, 다시 찍기, 끝나는 코드 1"))

# find_port: 보드 두 개(큐브 Nano + 빵판 UNO)면 D줄이 오는 쪽
P = lambda d: types.SimpleNamespace(device=d, vid=0x2341, description="Arduino")   # noqa: E731
collect.list_ports.comports = lambda: [P("/dev/uno"), P("/dev/nano")]
collect.sends_imu = lambda port, sec=3.0: port == "/dev/nano"
res.append(ok(collect.find_port() == "/dev/nano", "보드 두 개 → IMU 오는 Nano"))
collect.sends_imu = lambda port, sec=3.0: True
try:
    collect.find_port(); picked = True
except SystemExit:
    picked = False
res.append(ok(not picked, "둘 다 IMU가 오면 고르지 않고 --port 안내"))

print(f"\n{sum(res)}/{len(res)} 통과")
sys.exit(0 if all(res) else 1)
