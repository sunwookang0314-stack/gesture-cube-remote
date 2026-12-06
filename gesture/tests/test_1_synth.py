"""imu·segment·synth·phone 검사. 여기서 만든 tests/out/1/synth를 test_2·3·4가 쓰니 맨 먼저 돌린다."""
import sys
import zipfile
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1]          # gesture 폴더
sys.path.insert(0, str(G))
OUT = Path(__file__).parent / "out" / "1"
OUT.mkdir(parents=True, exist_ok=True)

import imu, segment, synth, phone   # noqa: E402

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c   # noqa: E731
res = []

# 1. 단위·파일 이름
raw = imu.from_units(np.array([[0, 0, 1.0], [8.5, -9, 0.5]]), np.array([[0, 0, 0], [1100, -50.0, 10]]))
res.append(ok(raw[0, 2] == 4096 and raw[1, 0] == 32767 and raw[1, 1] == -32768 and raw[1, 3] == 32767,
              f"from_units 1g=4096, ±8g·±1000°/s 넘으면 잘림: {raw.tolist()}"))
acc, gyr = imu.to_units(raw)
res.append(ok(abs(acc[0, 2] - 1) < 1e-6 and abs(gyr[1, 1] + 50) < 0.02, "to_units 왕복"))
res.append(ok(imu.parse_name("p1_double_tap_top_20261206-1.csv") == ("p1", "double_tap", "top")
              and imu.parse_name("p2_tap_bottom_synth.csv") == ("p2", "tap", "bottom"), "parse_name (double_tap 밑줄)"))
try:
    imu.parse_name("p1_jump_top_x.csv"); res.append(ok(False, "없는 동작 이름 거부"))
except ValueError:
    res.append(ok(True, "없는 동작 이름 거부"))


# 3. 합성 파일 → 창 자르기
SY = OUT / "synth"
sys.argv = ["synth.py", "--out", str(SY), "--people", "3", "--reps", "20", "--faces", "top", "bottom", "--seed", "0"]
synth.main()
files = sorted(SY.rglob("*.csv"))
res.append(ok(len(files) == 3 * 6 * 2, f"합성 파일 {len(files)}개"))
per_label, problems, idle_files = {c: 0 for c in imu.CLASSES}, [], []
for fp in files:
    _, label, face = imu.parse_name(fp)
    t, r, b = imu.read_stream(fp)
    presses = int((np.diff(b, prepend=0) == 1).sum())
    wins = segment.cut_windows(r, b, label)
    starts = [s for s, _, _ in wins]
    per_label[label] += len(wins)
    if any(w.shape != (150, 6) or w.dtype != np.int16 for _, w, _ in wins):
        problems.append(f"{fp.name}: 창 모양")
    if label == "idle" and any(b2 - a2 < 150 for a2, b2 in zip(starts, starts[1:])):
        problems.append(f"{fp.name}: idle 창 겹침")
    if label != "idle":
        if len(wins) != presses:
            problems.append(f"{fp.name}: 누름 {presses}번인데 창 {len(wins)}개")
        trig_seg = []
    else:
        idle_files.append((fp.name, len(wins), presses))
    # 창 내용이 원본 그 자리와 같은지
    if any(not np.array_equal(w, r[s:s + 150]) for s, w, _ in wins):
        problems.append(f"{fp.name}: 창 내용이 원본과 다름")
res.append(ok(not problems, "창 자르기 규칙 " + ("이상 없음" if not problems else f"{len(problems)}건: " + "; ".join(problems[:12]))))
print("   클래스별 창 수:", per_label)
print("   idle 파일 (창, 누름):", [(n[:14], w, p_) for n, w, p_ in idle_files])
res.append(ok(all(w > 0 for _, w, _ in idle_files), "idle 파일마다 창이 나옴"))

# 4. 실시간처럼 샘플 하나씩 넣었을 때도 같은 자리 (Segmenter 하나로 학습·시연 공용인지)
fp = SY / "p1" / "shake_facetop_synth.csv"
t, r, b = imu.read_stream(fp)
seg, live = segment.Segmenter(), []
for s in r:
    w = seg.push(s)
    if w:
        live.append(w[1]); seg.hold()
off = [s for s, _, _ in segment.cut_windows(r, b * 0, "shake", switch=False)]   # 스위치 없음 모드 = 창마다 한 번
res.append(ok(live == off, f"실시간 push/hold 와 cut_windows(스위치 없음) 창 위치 같음 ({len(live)}개)"))
gap = min(b2 - a2 for a2, b2 in zip(live, live[1:]))
res.append(ok(gap >= 150 + segment.COOLDOWN - segment.PRE, f"스위치 없음(=시연) 창 간격 최소 {gap} ≥ {150 + segment.COOLDOWN - segment.PRE} (쿨다운)"))
# 같은 누름 구간 안 두 번째 창은 버린다: 2.5초 흔들기 한 번 누름 → 창 1개
rng = np.random.default_rng(5); acc = np.tile([0, 0, 1.0], (700, 1)); acc[100:350, 0] = 2 * np.sin(np.arange(250) * 0.3)
acc[450:700, 0] = 2 * np.sin(np.arange(250) * 0.3)
bb = np.zeros(700, int); bb[90:360] = 1
w_ = segment.cut_windows(imu.from_units(acc, np.zeros((700, 3))), bb, "shake")
res.append(ok([s_ for s_, _, _ in w_] == [77], f"한 누름 안 긴 흔들기 → 첫 창만, 누름 밖 흔들기 버림: {[s_ for s_, _, _ in w_]}"))

# 5. 감지 경계: 정지 상태는 안 잘리고, 천천히 돌리기(자이로만)는 잘린다
still = imu.from_units(np.tile([0, 0, 1.0], (1000, 1)) + np.random.default_rng(1).normal(0, 0.01, (1000, 3)),
                       np.random.default_rng(2).normal(0, 1.0, (1000, 3)))
res.append(ok(segment.cut_windows(still, np.zeros(1000, int), "idle", switch=False) == [], "정지 10초 → 창 0개"))
gy = np.zeros((300, 3)); gy[100:200, 2] = 90.0
rot = imu.from_units(np.tile([0, 0, 1.0], (300, 1)), gy)
res.append(ok(len(segment.cut_windows(rot, np.zeros(300, int), "rotate", switch=False)) == 1, "가속도 변화 없이 z축 90°/s 회전 → 창 1개"))

# 6. 폰 변환기: 200Hz 근처 들쭉날쭉한 시각, m/s²·rad/s
rng = np.random.default_rng(3)
ta = np.cumsum(rng.uniform(0.004, 0.006, 1000)); tg = np.cumsum(rng.uniform(0.004, 0.006, 1000)) + 0.01
acc_csv = '"Time (s)","Acceleration x (m/s^2)","Acceleration y (m/s^2)","Acceleration z (m/s^2)"\n' + \
    "\n".join(f"{x:.6E},{0.0:.6E},{0.0:.6E},{9.80665:.6E}" for x in ta)
gyr_csv = '"Time (s)","Gyroscope x (rad/s)","Gyroscope y (rad/s)","Gyroscope z (rad/s)"\n' + \
    "\n".join(f"{x:.6E},{0.0:.6E},{np.pi / 2:.6E},{0.0:.6E}" for x in tg)
zp = OUT / "phyphox_export.zip"
with zipfile.ZipFile(zp, "w") as z:
    z.writestr("Accelerometer.csv", acc_csv); z.writestr("Gyroscope.csv", gyr_csv); z.writestr("meta/device.csv", "x\n")
t, raw = phone.convert(*phone.read_export(zp))
acc, gyr = imu.to_units(raw)
res.append(ok(np.all(np.diff(t) >= 9) and np.all(np.diff(t) <= 11) and np.allclose(acc[:, 2], 1, atol=1e-3)
              and np.allclose(gyr[:, 1], 90, atol=0.05) and abs(len(t) - (min(ta[-1], tg[-1]) - max(ta[0], tg[0])) * 100) <= 1,
              f"phyphox 변환: {len(t)}줄, 간격 {sorted(set(np.diff(t).tolist()))}, az={acc[0, 2]:.4f}g, gy={gyr[0, 1]:.3f}°/s"))
lin = acc_csv.replace("Acceleration x", "Linear Acceleration x")
try:
    phone.convert(lin, gyr_csv); res.append(ok(False, "중력 뺀 가속도 거부"))
except ValueError:
    res.append(ok(True, "중력 뺀 가속도 거부"))

print(f"\n{sum(res)}/{len(res)} 통과")
sys.exit(0 if all(res) else 1)
