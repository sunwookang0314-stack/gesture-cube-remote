"""collect.py가 쓰는 형식 그대로 만든 파일을 dataset.py가 읽는지,
나누기 누수, 빈 묶음 경고, 학습·ONNX 한 바퀴."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1]          # gesture 폴더
sys.path.insert(0, str(G))
HERE = Path(__file__).parent
OUT = HERE / "out" / "3"
import shutil   # noqa: E402
shutil.rmtree(OUT, ignore_errors=True)        # 앞 실행이 남긴 파일(뒤 시험의 tap_face2 등)이 첫 build에 섞이지 않게

import dataset, imu   # noqa: E402

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c   # noqa: E731
res = []
HEAD = ["t_host", "ms", "ax", "ay", "az", "gx", "gy", "gz", "light", "sw", "seg", "label"]


def team_collect(path, label, count, lines, tail=2.0):
    """collect.py collect()의 쓰기 분기를 옮겼다. 시리얼 대신 (now, 줄) 목록을 받는다.
    tail = 다 모은 뒤 더 받는 초 (collect.py TAIL_SEC, 예전 수집기는 1.0)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(HEAD)
    light, sw, seg, active, done_at = None, 0, 0, False, None
    for now, line in lines:
        if done_at is not None and now >= done_at:
            break
        p = line.split(",")
        if p[0] == "D":
            ms, *v = (int(x) for x in p[1:8])
            w.writerow([f"{now:.4f}", ms, *v, light if light is not None else "", sw,
                        seg if active else 0, label if active else ""])
        elif p[0] == "L":
            light = int(p[1])
        elif p[0] == "B":
            new = int(p[1])
            if new == 1 and sw == 0 and done_at is None:
                seg += 1
                active = True
            elif new == 0 and active:
                active = False
                if seg >= count:
                    done_at = now + tail
            sw = new
    f.close()


def stream(n_press, extra=True, seed=0):
    """Arduino 줄 흉내: 부팅 B,0 → 쉼 → L → (쉼 60, B,1, 쉼 5, 흔들기 40, 쉼 30, B,0) × n → 다 모은 뒤 0.65초 안에 한 번 더 누름."""
    rng = np.random.default_rng(seed)
    out, ms, samples = [], 1000, []

    def d(moving):
        nonlocal ms
        t = ms / 1000
        if moving:
            v = [8000 * np.sin(2 * np.pi * 5 * t), 0, 4096, 0, 0, 9000 * np.sin(2 * np.pi * 5 * t)]
        else:
            v = [0, 0, 4096, 0, 0, 0]
        v = [int(x + rng.integers(-30, 31)) for x in v]
        samples.append(v)
        out.append((1.7e9 + t, "D," + ",".join(map(str, [ms, *v]))))
        ms += 10

    def ev(s):
        out.append((1.7e9 + ms / 1000, s))

    ev("I,BOOT,cube_arduino v1"), ev("B,0")
    for _ in range(30):
        d(False)
    ev("L,512")
    for _ in range(n_press):
        for _ in range(60):
            d(False)
        ev("B,1")
        for k in range(75):
            d(5 <= k < 45)
        ev("B,0")
    for _ in range(20):
        d(False)
    if extra:
        ev("B,1")
        for k in range(45):
            d(k >= 5)
        ev("B,0")
    for _ in range(200):
        d(False)
    return out, samples


# 1. collect.py 형식 파일 하나 (옆에 .json·.wav도 있음)
raw_dir = OUT / "raw"
f1 = raw_dir / "seungha" / "shake_face1_20261206-141500.csv"
lines, samples = stream(6)
team_collect(f1, "shake", 6, lines)
f1.with_suffix(".json").write_text(json.dumps({"person": "seungha"}), encoding="utf-8")
f1.with_suffix(".wav").write_bytes(b"RIFF0000WAVE")
rows = list(csv.reader(open(f1, encoding="utf-8")))[1:]
t, raw, btn = imu.read_stream(f1)
sw = np.array([int(r[9]) for r in rows])
res.append(ok(rows[0][8] == "" and rows[-1][8] == "512", "light 칸: 조도 줄 전엔 빈칸, 뒤엔 값 (그래도 읽힘)"))
res.append(ok(np.array_equal(raw, np.array(samples[:len(raw)], np.int16)) and (np.diff(t) == 10).all(),
              f"원시 6축·ms 그대로 {len(raw)}줄"))
presses = int((np.diff(btn, prepend=0) == 1).sum())
res.append(ok(presses == 6 and btn.sum() == 6 * 75, f"누름 = seg>0: 6번·{btn.sum()}샘플 (기대 6번·450)"))
res.append(ok(sw.sum() == 6 * 75 + 45, f"다 모은 뒤 누름은 sw에만 남음: sw 합 {sw.sum()} → sw로 읽었으면 7번째 동작이 생겼다"))
res.append(ok(imu.parse_name(f1) == ("seungha", "shake", "1"), f"팀 경로 이름 → {imu.parse_name(f1)}"))

# 2. 폴더 모으기 + 나누기 (누름 6번 → 4/1/1), .json·.wav는 무시
X, y, person, face, src, start, group = dataset.build([raw_dir])
sp = dataset.split(src, group, start)
res.append(ok(len(y) == 6 and set(person) == {"seungha"} and set(face) == {"1"}
              and src[0] == str(Path("seungha") / f1.name), f"build: 창 {len(y)}, 사람 {set(person)}, src {src[0]}"))
# 1.35초 간격이라 이웃 누름 창끼리 겹친다 → val·test와 샘플을 나누는 train 창은 뺀다(-1)
res.append(ok(sp.tolist() == [0, 0, 0, -1, 1, 2], f"6구간 → val·test와 겹친 train 창 하나만 뺌: {sp.tolist()}"))
# 1.35초 간격 반복(창 1.5초보다 짧음): 창마다 그 동작 첫 감지(95·231·365·501·635·771)의 25샘플 전
res.append(ok(sorted(start.tolist()) == [70, 206, 340, 476, 610, 746], f"빠른 반복도 창이 동작 시작에 맞음: {sorted(start.tolist())}"))

# 3. 누름 2번 파일 → 전부 train, dataset.py가 경고
f2 = raw_dir / "seungha" / "tap_face2_20261206-150000.csv"
team_collect(f2, "tap", 2, stream(2, extra=False, seed=1)[0])
env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
r = subprocess.run([sys.executable, "-B", str(G / "dataset.py"), str(raw_dir), "--out", str(OUT / "w_small.npz")],
                   capture_output=True, text=True, encoding="utf-8", cwd=G, env=env)
d = np.load(OUT / "w_small.npz")
tap = d["y"] == imu.CLASSES.index("tap")
res.append(ok(r.returncode == 0 and (d["split"][tap] == 0).all() and "val/tap" in r.stdout and "test/seungha/tap" in r.stdout,
              f"누름 2번 파일 → 전부 train + 경고: {[l for l in r.stdout.splitlines() if 'tap' in l][-1][:90]!r}"))

# 4. 합성 데이터(test_1_synth.py 산출물)에서 누름 구간이 두 묶음에 걸치지 않는지
syn = HERE / "out" / "1" / "synth"
X, y, person, face, src, start, group = dataset.build([syn])
sp = dataset.split(src, group, start)
pairs = {}
for s, g, k in zip(src, group, sp):
    pairs.setdefault((s, g), set()).add(int(k))
leak = [p for p, v in pairs.items() if len(v) > 1]
per_file = {s: set(sp[src == s].tolist()) for s in set(src.tolist())}
res.append(ok(not leak and all(v == {0, 1, 2} for v in per_file.values()),
              f"합성 {len(per_file)}파일 · 구간 {len(pairs)}개: 두 묶음에 걸친 구간 {len(leak)}, 모든 파일에 train/val/test 있음"))
order_ok = all(start[(src == s) & (sp == 0)].max() < start[(src == s) & (sp == 2)].min() for s in per_file)
res.append(ok(order_ok, "파일마다 test는 train보다 시간상 뒤"))

# 5. 학습 2 epoch → metrics·ONNX
r1 = subprocess.run([sys.executable, "-B", str(G / "dataset.py"), str(syn), "--out", str(OUT / "w_syn.npz")],
                    capture_output=True, text=True, encoding="utf-8", cwd=G, env=env)
r2 = subprocess.run([sys.executable, "-B", str(G / "train.py"), str(OUT / "w_syn.npz"), "--out", str(OUT / "model"),
                     "--epochs", "2"], capture_output=True, text=True, encoding="utf-8", cwd=G, env=env)
if r2.returncode:
    print(r2.stdout[-1500:], r2.stderr[-1500:])
m = json.load(open(OUT / "model" / "metrics.json", encoding="utf-8")) if r2.returncode == 0 else {}
need = {"epochs", "val_balanced_acc", "test_acc", "test_balanced_acc", "test_acc_rotated", "test_recall", "confusion",
        "onnx_check", "params", "idle_false_trigger", "missing"}
chk = m.get("onnx_check", {})
res.append(ok(r1.returncode == 0 and r2.returncode == 0 and need <= set(m) and m["epochs"] == 2,
              f"train.py 2 epoch 끝까지, metrics 키 {sorted(need - set(m)) or '다 있음'}"))
res.append(ok(chk and all(chk["argmax_same"].values()) and chk["max_abs_diff"] < 1e-3,
              f"ONNX 배치 1·8·32·128 argmax 같음, 최대 차 {chk.get('max_abs_diff')}"))

# 6. 고장 난 파일들: 파일 끝·잘린 마지막 줄·센서 0줄·센서 끊김
bad = OUT / "bad"
# (a) 마지막 탭을 바로 떼면 예전 수집기(다 모은 뒤 1초)는 창이 파일 끝을 넘는다 → '다시 찍기' 경고 없이 이유만.
#     지금 수집기(TAIL_SEC 2초)는 그 반복도 창이 된다
lines, _ = stream(4, extra=False, seed=2)
k = max(i for i, (_, l) in enumerate(lines) if l == "B,1")            # 마지막 누름: 쉼 5 + 짧은 움직임 10 뒤 바로 뗌
tail = lines[k + 1:k + 6] + lines[k + 6:k + 16] + [(lines[k + 16][0], "B,0")]
d_ms = int(tail[-2][1].split(",")[1])
rest = [(1.7e9 + (d_ms + 10 * j) / 1000, f"D,{d_ms + 10 * j},0,0,4096,0,0,0") for j in range(1, 300)]
fa = bad / "end" / "seungha" / "tap_face1_20261206-160000.csv"
for tl, want in ((1.0, "창 3"), (2.0, "창 4")):
    team_collect(fa, "tap", 4, lines[:k + 1] + tail + rest, tail=tl)
    r = subprocess.run([sys.executable, "-B", str(G / "dataset.py"), str(bad / "end"), "--out", str(OUT / "w_end.npz")],
                       capture_output=True, text=True, encoding="utf-8", cwd=G, env=env)
    line = next((l for l in r.stdout.splitlines() if "tap_face1" in l), "")
    good = ("창이 파일 끝을 넘음 1" in line and "다시 찍기" not in line) if tl == 1.0 else "버" not in line and "넘음" not in line
    res.append(ok(good and want in line, f"수집기 꼬리 {tl}초: {line!r}"))
# (b) 강제 종료로 마지막 줄이 잘림 → 그 줄만 버리고 경고
fb = bad / "trunc.csv"
src_text = f1.read_text(encoding="utf-8")
fb.write_text(src_text[:-9], encoding="utf-8", newline="")
import warnings   # noqa: E402
with warnings.catch_warnings(record=True) as wl:
    warnings.simplefilter("always")
    tb, rb, _ = imu.read_stream(fb)
res.append(ok(len(rb) == len(raw) - 1 and np.array_equal(rb, raw[:-1]) and any("잘려" in str(x.message) for x in wl),
              f"잘린 마지막 줄만 버림: {len(raw)} → {len(rb)}줄, 경고 {[str(x.message)[-20:] for x in wl]}"))
# (c) 센서 0줄 파일 → 경로가 붙은 원인 메시지
fc_ = bad / "nod" / "seungha" / "flip_face1_20261206-170000.csv"
team_collect(fc_, "flip", 2, [(1.7e9, "B,0"), (1.7e9 + 1, "B,1"), (1.7e9 + 2, "B,0")])
try:
    dataset.build([bad / "nod"]); msg = ""
except ValueError as e:
    msg = str(e)
res.append(ok("flip_face1" in msg and "D줄" in msg, f"센서 0줄: {msg[-60:]!r}"))
# (d) 창 안에서 센서가 0.3초 끊긴 반복은 뺀다
fd = bad / "gap" / "seungha" / "shake_face1_20261206-180000.csv"
lines, _ = stream(6, extra=False, seed=3)
k = [i for i, (_, l) in enumerate(lines) if l == "B,1"][2]               # 셋째 누름 안 D줄 30개를 빼서 ms 끊김
lines = lines[:k + 20] + lines[k + 50:]
team_collect(fd, "shake", 6, lines)
X_, y_, *_ = dataset.build([bad / "gap"])
res.append(ok(len(y_) == 5, f"센서 끊긴 반복 1개 빼고 창 {len(y_)}개 (기대 5)"))

# 7. train.py 입구 검사 (PR #9 찬희 리뷰: 예전 npz, 세트 간 샘플 공유, val·test에 빠진 동작)
res.append(ok(m.get("missing") == {"val": [], "test": []} and isinstance(m.get("idle_false_trigger"), float),
              f"합성 데이터: 빠진 동작 없음, idle 오작동 {m.get('idle_false_trigger')}"))
d = dict(np.load(OUT / "w_syn.npz"))


def train_on(name, dd, epochs="1"):
    np.savez(OUT / name, **dd)
    r = subprocess.run([sys.executable, "-B", str(G / "train.py"), str(OUT / name), "--out", str(OUT / ("m_" + name[:-4])),
                        "--epochs", epochs], capture_output=True, text=True, encoding="utf-8", cwd=G, env=env)
    return r.returncode, r.stdout + r.stderr


rc, txt = train_on("w_old.npz", {"X": d["X"], "y": d["y"], "i_start": d["start"]})
res.append(ok(rc != 0 and "dataset.py" in txt and "Traceback" not in txt, f"예전 segment.py npz(split·src 없음) → 멈춤: {txt.strip()[-80:]!r}"))
t0 = int(np.flatnonzero(d["split"] == 2)[0])
dd = {k: np.concatenate([v, v[t0:t0 + 1]]) if k != "classes" else v for k, v in d.items()}
dd["start"][-1] += 10
dd["split"][-1] = 0
rc, txt = train_on("w_overlap.npz", dd)
res.append(ok(rc != 0 and "원시 샘플" in txt, f"test 창과 10샘플 어긋난 train 창 → 멈춤: {txt.strip()[-60:]!r}"))
dd = dict(d)
dd["split"] = np.where(d["split"] == 2, -1, d["split"])
rc, txt = train_on("w_notest.npz", dd)
res.append(ok(rc != 0 and "test" in txt and "0개" in txt, f"test 0개 → 멈춤: {txt.strip()[-60:]!r}"))
idle = d["y"] == imu.CLASSES.index("idle")
dd = dict(d)
dd["split"] = np.where((d["split"] == 2) & idle, -1, d["split"])
rc, txt = train_on("w_noidle.npz", dd)
mi = json.load(open(OUT / "m_w_noidle" / "metrics.json", encoding="utf-8")) if rc == 0 else {}
res.append(ok(rc == 0 and "test에 창이 없는 동작 ['idle']" in txt and "평가 불가" in txt
              and mi["test_recall"]["idle"] is None and mi["idle_false_trigger"] is None and mi["missing"]["test"] == ["idle"],
              "test에 idle 없음 → 경고, idle 재현율·오작동 = null (0으로 안 찍힘)"))

print(f"\n{sum(res)}/{len(res)} 통과")
sys.exit(0 if all(res) else 1)
