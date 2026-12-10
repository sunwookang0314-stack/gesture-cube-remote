"""b2_audio.py 한 바퀴: 합성 IMU(test_1이 만든 것)에 가짜 녹음을 붙여서 소리 특징 값과 세 조건 비교가 끝까지 도는지.
가짜 녹음: tap은 누름마다 딸깍 1번, double_tap은 0.25초 간격 2번, idle은 소음만. 여기 정확도는 보고서 숫자가 아니다.
누름 시작·끝마다 두드림보다 큰 키 소리도 넣는다 → b2_audio가 그 구간을 안 덮으면 idle 최댓값·tap 둘째 봉우리 검사가 깨진다."""
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

G = Path(__file__).resolve().parents[1]          # gesture 폴더
sys.path.insert(0, str(G))
HERE = Path(__file__).parent
SRC, OUT = HERE / "out" / "1" / "synth", HERE / "out" / "6"     # test_1이 만든 합성 수집 파일
shutil.rmtree(OUT, ignore_errors=True)

import b2_audio   # noqa: E402

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c   # noqa: E731
res = []
RATE, CLICKS = 16000, {"tap": [0.3], "double_tap": [0.3, 0.55], "idle": []}     # 누름 시작 뒤 몇 초에 딸깍
T0 = 1000.0                                                                      # 녹음 시작 시각(가짜). csv t_host는 0부터라 일부러 다르게 둠

rng = np.random.default_rng(0)
raw = OUT / "raw"
for f in sorted(SRC.rglob("*.csv")):
    label = f.stem.split("_face")[0]
    if label not in CLICKS:
        continue
    dst = raw / f.parent.name / f.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = f.read_text(encoding="utf-8").splitlines()
    t = np.array([float(r.split(",")[0]) for r in rows[1:]])
    seg = np.array([int(r.split(",")[10]) for r in rows[1:]])
    dst.write_text("\n".join([rows[0]] + [f"{T0 + tt:.4f}," + r.split(",", 1)[1] for tt, r in zip(t, rows[1:])]) + "\n",
                   encoding="utf-8")                                             # t_host만 녹음 시계(T0~)로 옮김
    x = rng.normal(0, 30, int((t[-1] + 1) * RATE))
    on = np.diff((seg > 0).astype(int), prepend=0, append=0)
    starts, ends = np.flatnonzero(on[:-1] == 1), np.flatnonzero(on[1:] == -1)    # 누름마다 첫 샘플, 마지막 샘플
    for s in starts:
        for at in CLICKS[label]:
            i = int((t[s] + at) * RATE)
            x[i:i + 80] += rng.normal(0, 8000, 80)                                # 5ms 딸깍
    for k in np.concatenate([starts, ends]):                                     # 키 소리: 누른 0.01초 뒤부터 0.1초
        i = int((t[k] + 0.01) * RATE)
        x[i:i + 1600] += rng.normal(0, 12000, 1600)
    with wave.open(str(dst.with_suffix(".wav")), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(np.clip(x, -32768, 32767).astype(np.int16).tobytes())
    dst.with_suffix(".json").write_text(json.dumps({"audio": {"rate": RATE, "t0_host": T0}}), encoding="utf-8")
files = sorted(raw.rglob("*.csv"))
res.append(ok(len(files) >= 6, f"가짜 녹음을 붙인 파일 {len(files)}개 (tap·double_tap·idle)"))


def sh(*args):
    r = subprocess.run([sys.executable, *args], cwd=G, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout + r.stderr


code, log = sh("dataset.py", str(raw), "--out", str(OUT / "windows.npz"))
res.append(ok(code == 0, "dataset.py가 그 폴더를 읽음"))
d = np.load(OUT / "windows.npz")
feat = b2_audio.audio_features(raw, d["src"], d["start"])
y = np.array(list(d["classes"]))[d["y"].astype(int)]
med = {c: np.nanmedian(feat[y == c], 0) for c in CLICKS}
res.append(ok(not np.isnan(feat).any(), "모든 창에 소리 특징이 붙음"))
res.append(ok(med["tap"][0] > 30 and med["double_tap"][0] > 30 and med["idle"][0] < 10,
              f"최댓값: tap {med['tap'][0]:.0f} · double_tap {med['double_tap'][0]:.0f} dB는 크고 idle {med['idle'][0]:.0f} dB는 작다"))
res.append(ok(med["tap"][1] < -20 and med["double_tap"][1] > -6,
              f"둘째 봉우리: tap {med['tap'][1]:.0f} dB(한 번) · double_tap {med['double_tap'][1]:.0f} dB(두 번)"))

code, log = sh("b2_audio.py", str(OUT / "windows.npz"), str(raw), "--levels")
res.append(ok(code == 0 and "최댓값" in log and "test 정확도" not in log, "--levels는 표만 찍고 학습 안 함"))

code, log = sh("b2_audio.py", str(OUT / "windows.npz"), str(raw), "--out", str(OUT), "--epochs", "8", "--seeds", "2")
print(log.strip())
r = json.loads((OUT / "b2_audio.json").read_text(encoding="utf-8")) if code == 0 else {}
res.append(ok(code == 0 and list(r.get("results", {})) == list(b2_audio.VARIANTS), "세 조건 결과가 b2_audio.json에 저장됨"))
res.append(ok(code == 0 and all(len(v["test_acc"]) == 2 and np.sum(v["confusion_sum"]) == 2 * r["test_windows"]
                                for v in r["results"].values()), "조건마다 같은 test 창을 시드 수만큼 평가"))

one = files[0]
one.with_suffix(".wav").unlink()                         # 녹음이 없는 파일: 그 창만 빠지고 나머지는 그대로
feat2 = b2_audio.audio_features(raw, d["src"], d["start"])
gone = np.array([s.replace("\\", "/") == str(one.relative_to(raw)).replace("\\", "/") for s in d["src"]])
res.append(ok(np.isnan(feat2[gone]).all() and not np.isnan(feat2[~gone]).any(), "wav가 없는 파일의 창만 nan"))
for f in raw.rglob("*.wav"):
    f.unlink()
code, log = sh("b2_audio.py", str(OUT / "windows.npz"), str(raw), "--levels")
res.append(ok(code != 0 and "소리가 있는 창이 없다" in log, "녹음이 하나도 없으면 이유를 말하고 멈춤"))

print(f"\n{sum(res)}/{len(res)} 통과")
sys.exit(0 if all(res) else 1)
