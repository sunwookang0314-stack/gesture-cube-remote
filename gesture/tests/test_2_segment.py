"""누름마다 창 자르기(segment.cut_windows)에서 버리는 경우들 검사 (test_1_synth.py가 만든 tests/out/1/synth를 쓴다)."""
import sys
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1]          # gesture 폴더
sys.path.insert(0, str(G))
OUT = Path(__file__).parent / "out" / "1"
import imu, segment, phone   # noqa: E402

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c   # noqa: E731
res = []
Z = lambda n: np.zeros((n, 3))   # noqa: E731

# 지적 1: 흔들기(100~240) 도중에 누름 → 움직임 꼬리만 든 창에 라벨이 붙으면 안 된다.
# 0.15초 늦게(115) 누르면 움직임 시작(첫 감지 101)부터 창, 0.4초 늦게(140) 누르면 버린다.
acc = np.tile([0, 0, 1.0], (600, 1)); acc[100:240, 0] = 2 * np.sin(np.arange(140) * 0.6)
raw1 = imu.from_units(acc, Z(600))
bb = np.zeros(600, int); bb[115:300] = 1
w1 = [s for s, _, _ in segment.cut_windows(raw1, bb, "shake")]
bb = np.zeros(600, int); bb[140:300] = 1
info = {}
w1b = [s for s, _, _ in segment.cut_windows(raw1, bb, "shake", info=info)]
res.append(ok(w1 == [76] and w1b == [] and info["drop"] == {"누르기 0.25초 넘게 전에 움직임 시작": 1},
              f"조금 늦게 누름 → 움직임 시작부터 창 {w1}, 많이 늦게 누름 → 버림 {w1b} {dict(info['drop'])}"))

# 검수 3차 1번: 두 번 두드리기의 첫 탭(100)을 누름(115) 전에 시작 → 둘째 탭(125)만 든 창이 남으면 안 된다
acc = np.tile([0, 0, 1.0], (500, 1)); acc[100:103, 2] = -2.0; acc[125:128, 2] = -2.0
raw2 = imu.from_units(acc, Z(500))
bb = np.zeros(500, int); bb[115:200] = 1
info = {}
wa = [s for s, _, _ in segment.cut_windows(raw2, bb, "double_tap", info=info)]
bb = np.zeros(500, int); bb[95:200] = 1
wb = [s for s, _, _ in segment.cut_windows(raw2, bb, "double_tap")]
res.append(ok(wa == [] and info["drop"] == {"움직임 시작 앞 0.4초 안에 다른 움직임": 1} and wb == [75],
              f"두 번 두드리기를 누르기 전에 시작 → 버림 {wa}, 둘 다 누름 안 → 첫 탭 기준 창 {wb}"))

# 검수 4차: 0.4초 검사는 double_tap만. shake는 시작 0.3초 전 움직임이 창(0.25초 전부터) 밖이라 살린다
acc = np.tile([0, 0, 1.0], (500, 1)); acc[100:103, 2] = -2.0; acc[131:200, 0] = 2 * np.sin(np.arange(69) * 0.6)
bb = np.zeros(500, int); bb[125:220] = 1
ws = [s for s, _, _ in segment.cut_windows(imu.from_units(acc, Z(500)), bb, "shake")]
res.append(ok(ws == [107], f"shake는 0.3초 전 다른 움직임이 있어도 창 {ws} (double_tap이면 버림)"))
# 검수 4차: 동작 도중 스위치가 잠깐 떨어졌다 다시 눌림 → 같은 창이 두 번 나오면 안 된다
acc = np.tile([0, 0, 1.0], (500, 1)); acc[100:200, 0] = 2 * np.sin(np.arange(100) * 0.6)
bb = np.zeros(500, int); bb[95:150] = 1; bb[154:230] = 1
info = {}
wd = [(s, g) for s, _, g in segment.cut_windows(imu.from_units(acc, Z(500)), bb, "shake", info=info)]
res.append(ok(wd == [(76, 1)] and info["drop"] == {"앞 누름과 같은 움직임": 1}, f"스위치 튐 → 창 하나 {wd} {dict(info['drop'])}"))
# 검수 4차: 1.5초보다 짧은 파일 → 짧은 창 없이 '파일 끝'으로 버림
acc = np.tile([0, 0, 1.0], (130, 1)); acc[5:40, 0] = 2 * np.sin(np.arange(35) * 0.6)
bb = np.zeros(130, int); bb[3:60] = 1
info = {}
wsh = segment.cut_windows(imu.from_units(acc, Z(130)), bb, "shake", info=info)
res.append(ok(wsh == [] and info["drop"] == {"창이 파일 끝을 넘음": 1}, f"130줄 파일 → 창 {len(wsh)}개 {dict(info['drop'])}"))

# 지적 2: 탭(100) 뒤 1초 만에 다시 누르고 흔들기(210~350) → 두 번째 반복도 잡혀야 한다
acc = np.tile([0, 0, 1.0], (800, 1)); acc[100:103, 2] = -2.0; acc[210:350, 0] = 2 * np.sin(np.arange(140) * 0.6)
bb = np.zeros(800, int); bb[90:110] = 1; bb[200:360] = 1
w2 = [s for s, _, _ in segment.cut_windows(imu.from_units(acc, Z(800)), bb, "shake")]
res.append(ok(w2 == [75, 186], f"앞 창이 열린 채 다시 누른 반복도 잡고, 창은 그 동작 첫 감지(211, sin 0에서 시작)의 0.25초 전부터: {w2}"))

# 지적 4: 수집 파일인데 누름이 0번이면 멈춘다
try:
    segment.cut_windows(imu.from_units(acc, Z(800)), np.zeros(800, int), "shake")
    res.append(ok(False, "누름 0번 수집 파일 거부"))
except ValueError:
    res.append(ok(True, "누름 0번 수집 파일 거부"))

# 지적 9: 머리줄만 있는 파일
ep = OUT / "p9_tap_top_empty.csv"
ep.write_text(imu.HEADER + "\n")
t0, r0, _ = imu.read_stream(ep)
res.append(ok(len(t0) == 0 and r0.shape == (0, 6), "머리줄만 있는 파일 → 0줄"))

# 지적 7: 합성 뒤집기 — 각 반복 직전 쉬는 자세의 기울기 (중력이 한 축에 거의 다 실려야 함)
t, r, b = imu.read_stream(OUT / "synth" / "p1" / "flip_facetop_synth.csv")
a, _ = imu.to_units(r)
before = np.flatnonzero(np.diff(b, prepend=0) == 1) - 5
v = a[before]
tilt = np.degrees(np.arccos(np.abs(v).max(1) / np.linalg.norm(v, axis=1)))
res.append(ok(tilt.max() < 12, f"합성 뒤집기 반복 전 기울기 최대 {tilt.max():.1f}° (12° 미만)"))

# 지적 8: 폰 이동평균 — 끝값 보존 + 짧은 봉우리(5ms)가 100Hz에서 사라지지 않음
tt = np.arange(0, 2, 0.002)                                  # 500Hz
x = np.zeros((len(tt), 3)); x[:, 2] = 1.0; x[500:503, 2] = 4.0  # 6ms짜리 3g 봉우리
sm = phone.smooth(tt, x)
res.append(ok(abs(sm[0, 2] - 1) < 1e-9 and abs(sm[-1, 2] - 1) < 1e-9 and sm[:, 2].max() > 1.5,
              f"폰 이동평균: 양 끝 {sm[0, 2]:.3f}/{sm[-1, 2]:.3f}, 봉우리 {sm[:, 2].max():.2f}g 남음"))

print(f"\n{sum(res)}/{len(res)} 통과")
sys.exit(0 if all(res) else 1)
