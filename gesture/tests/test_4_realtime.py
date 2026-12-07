"""realtime.GestureRecognizer가 학습 창 자르기(segment.cut_windows, 스위치 없는 경로)와 같은 창을 내는지
+ 잘린 샘플, conf 경계, 창이 열린 채 pause, hold(), 쿨다운을 실제 시간으로 재는지(PR #9 찬희 리뷰).
파일을 빠르게 넣으니 replay=True(쿨다운을 샘플 수로)로 돌리고, 실제 시간 쿨다운은 time.monotonic을 바꿔 끼워 본다.
모델은 test_1_synth.py가 만든 합성 데이터로 여기서 학습한다 (노트북 CPU 1~2분)."""
import sys
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1]          # gesture 폴더
sys.path.insert(0, str(G))
HERE = Path(__file__).parent
import imu, segment, realtime   # noqa: E402

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c   # noqa: E731
res = []
LABELS = ("shake", "tap", "double_tap", "flip", "rotate", "idle")


class Fake:
    """항상 같은 클래스·확률을 내는 가짜 모델 (float64로 계산해 경계값 시험이 float32 오차에 안 걸리게)."""
    def __init__(self, label, conf):
        p = np.full(len(imu.CLASSES), (1 - conf) / (len(imu.CLASSES) - 1))
        p[imu.CLASSES.index(label)] = conf
        self.logits = np.log(p)[None]

    def run(self, _, feed):
        assert feed["imu"].shape == (1, 150, 6) and feed["imu"].dtype == np.float32
        return [self.logits]


files = [HERE / "out/1/synth/p3" / f"{g}_facetop_synth.csv" for g in LABELS]
parts = [imu.read_stream(f) for f in files]
raw = np.concatenate([r for _, r, _ in parts])
label_at = np.concatenate([[g] * len(r) for g, (_, r, _) in zip(LABELS, parts)])
print(f"스트림 {len(raw)}샘플 ({len(raw) / imu.FS:.0f}초)")


def run(rec, pause=None, inject=None):
    out = []
    for i, s in enumerate(raw):
        if pause:
            rec.paused = pause[0] <= i < pause[1]
        if inject is not None and i == inject:
            rec.push(s[:5])                           # 잘린 줄
        ev = rec.push(s)
        if ev:
            out.append((i, ev))
    return out


def fresh(label, conf):
    rec.sess, rec.seg, rec.cool_until = Fake(label, conf), segment.Segmenter(), None
    return rec


trig_of = lambda ev: ev["i"]   # noqa: E731  (감지 샘플 번호. t는 그 샘플의 epoch 시각)
offline = lambda label: [-(g + 1) for _, _, g in segment.cut_windows(raw, np.zeros(len(raw), int), label, switch=False)]  # noqa: E731
OUT = HERE / "out" / "4"
model = OUT / "model" / "model.onnx"
import os, subprocess   # noqa: E401, E402
env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
for cmd in (["dataset.py", str(HERE / "out/1/synth"), "--out", str(OUT / "w.npz")],
            ["train.py", str(OUT / "w.npz"), "--out", str(OUT / "model"), "--epochs", "30"]):
    r = subprocess.run([sys.executable, "-B", *cmd], capture_output=True, text=True, encoding="utf-8", cwd=G, env=env)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
print("시험용 모델:", r.stdout.strip().splitlines()[-1])
rec = realtime.GestureRecognizer(model, replay=True)

# 0) t = 감지 샘플의 epoch 시각: 마지막(지금) 샘플에서 (n-1-i)/FS만큼 되짚은 값 → time.time()보다 창 길이쯤 앞
import time   # noqa: E402
r0 = fresh("idle", 0.9)
evs0, t_now = [], None
for s in raw:
    ev0 = r0.push(s)
    if ev0:
        t_now = time.time()
        evs0.append((ev0, r0.seg.n, t_now))
        if len(evs0) >= 3:
            break
res.append(ok(all(abs((tn - (n - 1 - e["i"]) / imu.FS) - e["t"]) < 0.05 and 1.0 < tn - e["t"] < 1.6 for e, n, tn in evs0),
              f"t는 감지 샘플의 epoch 시각 (지금보다 {[round(tn - e['t'], 2) for e, _, tn in evs0]}초 앞)"))
# 1) 늘 idle → 쿨다운 없음 → 학습 idle 경로와 같은 감지 위치
got = [trig_of(ev) for _, ev in run(fresh("idle", 0.9))]
res.append(ok(got == offline("idle"), f"늘 idle → 감지 위치가 cut_windows(idle)와 같음 ({len(got)}개)"))
# 2) 늘 shake 0.9 → 매번 쿨다운 → 학습 비-idle 폰 경로와 같음
got = [trig_of(ev) for _, ev in run(fresh("shake", 0.9))]
res.append(ok(got == offline("shake") and len(got) < len(offline("idle")),
              f"늘 shake 0.9 → cut_windows(shake)와 같음 ({len(got)}개, 쿨다운으로 idle보다 적음)"))
# 3) conf 경계: 0.5999 → 0.59(쿨다운 없음), 0.6001 → 0.6(쿨다운), 0.999 → 0.99 (학습 데이터 최대)
e1 = run(fresh("shake", 0.5999))
e2 = run(fresh("shake", 0.6001))
e3 = run(fresh("shake", 0.999))
res.append(ok([trig_of(e) for _, e in e1] == offline("idle") and {e["conf"] for _, e in e1} == {0.59}
              and [trig_of(e) for _, e in e2] == offline("shake") and {e["conf"] for _, e in e2} == {0.6}
              and {e["conf"] for _, e in e3} == {0.99},
              "conf 0.5999→0.59 쿨다운 없음 / 0.6001→0.6 쿨다운 / 0.999→0.99"))

# 4) 창이 열린 채로 pause → 그 창은 버리고 쿨다운도 안 걸림, 풀린 뒤 다시 감지
first = offline("shake")[3]                              # 네 번째 감지 = 그때 창이 열림
P = (first + 10, first + 400)
evs = run(fresh("shake", 0.9), pause=P)
inside = [i for i, _ in evs if P[0] <= i < P[1]]
dropped = first not in [trig_of(e) for _, e in evs]
after = [trig_of(e) for i, e in evs if i >= P[1]]
res.append(ok(not inside and dropped and after and after[0] >= P[1] - segment.PRE and not rec.paused,
              f"감지 {first}로 창이 열린 뒤 pause {P} → 그 창 버림, pause 중 결과 0, 풀린 뒤 {len(after)}개"))
# 5) 잘린 샘플(5개)이 창이 열린 직후 들어와도 인식기가 안 멈춤
base = run(fresh("shake", 0.9))
evs = run(fresh("shake", 0.9), inject=first + 1)
res.append(ok([trig_of(e) for _, e in evs] == [trig_of(e) for _, e in base], f"창이 열린 직후 5개짜리 줄 → 무시, 결과 {len(evs)}개 그대로"))
# 6) hold() 공개: 부른 뒤 1.5초 동안 감지 안 함
r6 = fresh("shake", 0.9)
for s in raw[:first - 5]:
    r6.push(s)
r6.hold()
got = []
for i, s in enumerate(raw[first - 5:], first - 5):
    if r6.push(s):
        got.append(i)
res.append(ok(got and got[0] >= first - 5 + segment.COOLDOWN + segment.PRE, f"hold() 뒤 첫 결과는 샘플 {got[0]} (1.5초 넘어서)"))

# 7) 진짜 ONNX(합성 데이터로 학습한 시험용 모델): 결과가 같은 창을 따로 돌린 값과 같은지, 라벨이 맞는지
import onnxruntime as ort   # noqa: E402
sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
rec = realtime.GestureRecognizer(model, replay=True)
evs = run(rec)
same, hit, n = True, 0, 0
for i, ev in evs:
    start = i + 1 - imu.WIN                       # 창이 찬 순간의 버퍼 = 마지막 150샘플
    lg = sess.run(None, {"imu": raw[start:start + imu.WIN][None].astype(np.float32)})[0][0]
    p = np.exp(lg - lg.max())
    p /= p.sum()
    same &= imu.CLASSES[int(p.argmax())] == ev["gesture"] and min(int(p.max() * 100 + 1e-9) / 100, 0.99) == ev["conf"]
    truth = label_at[trig_of(ev)]
    if truth != "idle":
        n += 1
        hit += ev["gesture"] == truth
res.append(ok(same and max(e["conf"] for _, e in evs) <= 0.99, f"진짜 ONNX {len(evs)}개 결과가 같은 창 단독 추론과 같음, conf 최대 0.99"))
res.append(ok(n and hit / n >= 0.7, f"비-idle 구간 감지 {n}개 중 그 파일 라벨과 같은 것 {hit} ({hit / max(n, 1):.0%}, 합성 모델 참고값)"))
ms = [ev["infer_ms"] for _, ev in evs]
res.append(ok(all(m > 0 for m in ms), f"추론 시간 중앙값 {np.median(ms):.2f}ms (노트북 CPU, onnxruntime)"))
print("결과 예:", evs[0][1])

# 8) 실제 시간 쿨다운 (replay=False). 시계를 샘플마다 0.01초씩 직접 돌린다. 계속 흔드는 입력이라 막히지 않으면 바로 감지된다
clock = [0.0]
real_mono, realtime.time.monotonic = realtime.time.monotonic, lambda: clock[0]
shake = imu.from_units(np.column_stack([2 * np.sin(np.arange(2000) * 0.6), np.zeros(2000), np.ones(2000)]), np.zeros((2000, 3)))


def live(ack_sec, imu_stops):
    """첫 결과(shake 0.9 → 쿨다운) 뒤 paused로 ack_sec 기다림. imu_stops면 그동안 샘플이 안 온다. 다음 결과까지 샘플 수."""
    r = realtime.GestureRecognizer(model)
    r.sess = Fake("shake", 0.9)
    it, k, nxt = iter(shake), None, None
    for i, sm in enumerate(it):
        clock[0] += 0.01
        if r.push(sm):
            k = i
            break
    r.paused = True
    if imu_stops:
        clock[0] += ack_sec
    else:
        for _ in range(int(ack_sec * 100)):
            clock[0] += 0.01
            r.push(next(it))
    r.paused = False
    for sm in it:
        clock[0] += 0.01
        ev = r.push(sm)
        if ev:
            nxt = ev["i"]
            break
    return k, nxt


k, n1 = live(3.0, True)
res.append(ok(n1 == k + 1, f"ACK 3초 동안 IMU 끊김 → 풀자마자 다음 감지 (인식 샘플 {k}, 다음 감지 {n1})"))
k, n2 = live(0.3, False)
res.append(ok(n2 is not None and k + 150 <= n2 <= k + 151, f"ACK 0.3초, IMU 계속 → 인식 1.5초 뒤 감지 (인식 {k}, 다음 감지 {n2})"))
r = realtime.GestureRecognizer(model)
r.sess = Fake("idle", 0.9)
r.hold()
clock[0] += 0.5
blocked = not any(r.push(sm) for sm in shake[:200])          # 시계는 0.5초만 갔으니 샘플 200개가 와도 막힘
clock[0] += 1.0
res.append(ok(blocked and any(r.push(sm) for sm in shake[200:400]), "hold() 뒤 1.5초는 샘플 수가 아니라 시계로 잼"))
realtime.time.monotonic = real_mono

print(f"\n{sum(res)}/{len(res)} 통과")
sys.exit(0 if all(res) else 1)
