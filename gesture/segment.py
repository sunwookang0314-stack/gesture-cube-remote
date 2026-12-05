"""동작 구간 자동 분할 (방향성 문서 3.2·3.3). 학습 데이터 만들 때와 시연 때 **같은 Segmenter**를 쓴다.

움직임 세기가 기준을 넘으면 그 앞 0.25초 + 뒤 1.25초 = 1.5초(150샘플) 창을 자른다.
  움직임 세기: 가속도 크기와 1g의 차이(흔들기·두드리기·뒤집기)  또는  자이로 크기(돌리기 — 가속도가 거의 안 변함)

학습 데이터 라벨 규칙 (3.2)
  - 창의 시작점(trigger)이 스위치 누른 구간 안이면 그 구간의 라벨
  - 한 구간에서 창이 여러 개 잘리면 **첫 창만** 라벨 (실행 때 쿨다운과 같은 규칙), 나머지는 버림
  - 단 idle 구간은 잘린 창을 **전부** idle로 씀 (실행 때 걷기·내려놓기가 창 여러 개로 계속 들어오므로)
  - 누르지 않은 구간에서 잘린 창은 버림

    python segment.py                       # data/raw/** → data/windows.npz + 클래스별 잡힘률 표
    python segment.py --acc-thr 0.3         # 기준값 바꿔 보기 (잡힘률이 낮은 클래스가 있으면)

시연(메인 루프)에서는:
    seg = Segmenter()
    for t, raw6 in 스트림:  w = seg.push(t, raw6);  if w: 분류 → idle 아니면 seg.pause() … LLM·ACK 끝나면 seg.resume()
"""
import argparse
import csv
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

HZ = 100
WIN = 150                  # 1.5초 (3.2)
PRE = 25                   # 시작점 앞 0.25초도 창에 넣음 (동작 시작 부분이 잘리지 않게)
ACC_LSB_PER_G = 4096.0     # ±8g (2.6)
GYRO_LSB_PER_DPS = 32.8    # ±1000°/s (2.6)
ACC_THR_G = 0.25           # |‖a‖ − 1g| 기준 — 부품 오면 잡힘률 표 보고 조정
GYRO_THR_DPS = 60.0        # ‖g‖ 기준
COOLDOWN_SEC = 1.5         # 3.3: idle이 아닌 동작 뒤 새 창 무시
CLASSES = ["shake", "flip", "tap", "double_tap", "rotate", "idle"]
HERE = Path(__file__).resolve().parent


def to_units(raw):
    """원시 int16 (…,6) → float32 [g, g, g, °/s, °/s, °/s]."""
    x = np.asarray(raw, dtype=np.float32).copy()
    x[..., :3] /= ACC_LSB_PER_G
    x[..., 3:] /= GYRO_LSB_PER_DPS
    return x


def motion(u, acc_thr=ACC_THR_G, gyro_thr=GYRO_THR_DPS):
    """샘플 하나(단위 변환된 6값)가 움직임인지."""
    acc_dev = abs(float(np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)) - 1.0)
    gyro = float(np.sqrt(u[3] ** 2 + u[4] ** 2 + u[5] ** 2))
    return acc_dev > acc_thr or gyro > gyro_thr


class Segmenter:
    """스트리밍 분할기. push()에 샘플을 하나씩 넣으면, 창이 완성될 때 dict를 돌려준다.

    돌려주는 것: {"x": (150,6) float32 단위 변환값, "t_start", "t_trigger", "t_end": 각 샘플의 t, "i_trigger": 몇 번째 샘플}
    창이 끝나기 전에는 새 시작점을 찾지 않는다 (창끼리 안 겹침).
    """

    def __init__(self, acc_thr=ACC_THR_G, gyro_thr=GYRO_THR_DPS, pre=PRE, win=WIN):
        self.acc_thr, self.gyro_thr, self.pre, self.win = acc_thr, gyro_thr, pre, win
        self.buf = deque(maxlen=win)          # (t, units)
        self.i = -1                           # 지금까지 받은 샘플 번호
        self.left = 0                         # 창 완성까지 남은 샘플 수
        self.trigger = None
        self.blocked_until = -1               # 이 샘플 번호까지는 새 시작점 무시 (쿨다운)
        self.paused = False                   # LLM 응답·ACK 기다리는 중 (3.3)

    def cooldown(self, sec=COOLDOWN_SEC):
        """idle이 아닌 동작을 인식했을 때: sec초 동안 새 창 무시."""
        self.blocked_until = max(self.blocked_until, self.i + int(sec * HZ))

    def pause(self):
        self.paused = True

    def resume(self, cooldown_sec=COOLDOWN_SEC):
        """LLM 응답과 ACK가 끝나면 호출. 쿨다운은 resume 시점부터 다시 셈 (둘 다 지나야 새 창, 3.3)."""
        self.paused = False
        self.cooldown(cooldown_sec)

    def push(self, t, raw6):
        self.i += 1
        u = to_units(raw6)
        self.buf.append((t, u))
        if self.left:
            self.left -= 1
            if self.left == 0:
                ts = [b[0] for b in self.buf]
                return {"x": np.stack([b[1] for b in self.buf]), "t_start": ts[0], "t_trigger": self.trigger[0],
                        "t_end": ts[-1], "i_trigger": self.trigger[1]}
            return None
        if self.paused or self.i <= self.blocked_until or len(self.buf) <= self.pre:
            return None
        if motion(u, self.acc_thr, self.gyro_thr):
            self.trigger = (t, self.i)
            self.left = self.win - self.pre - 1
        return None


# ---------------- 학습 데이터 만들기 ----------------
def segment_file(csv_path, acc_thr, gyro_thr):
    """수집 파일 하나 → 라벨 붙은 창 목록과 누름 통계."""
    meta = json.loads(Path(csv_path).with_suffix(".json").read_text(encoding="utf-8"))
    label = meta["label"]
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    seg_col = [int(r["seg"]) for r in rows]
    seg = Segmenter(acc_thr, gyro_thr)
    taken, windows, dropped_outside, dropped_extra = set(), [], 0, 0
    for r in rows:
        w = seg.push(float(r["t_host"]), [int(r[k]) for k in ("ax", "ay", "az", "gx", "gy", "gz")])
        if w is None:
            continue
        s = seg_col[w["i_trigger"]]
        if s == 0:
            dropped_outside += 1
            continue
        if s in taken and label != "idle":
            dropped_extra += 1
            continue
        taken.add(s)
        windows.append({**w, "seg": s})
    presses = [p["seg"] for p in meta["presses"] if "t_end" in p]
    return windows, {"label": label, "presses": len(presses), "caught": len(taken & set(presses)),
                     "windows": len(windows), "dropped_outside": dropped_outside, "dropped_extra": dropped_extra,
                     "imu_gaps": meta.get("imu_gaps", 0)}, meta


def build(raw_dir, acc_thr, gyro_thr):
    X, y, groups, person, face, label, t0, src = [], [], [], [], [], [], [], []
    stats = defaultdict(Counter)
    files = sorted(Path(raw_dir).glob("*/*.csv"))
    if not files:
        raise SystemExit(f"{raw_dir}에 수집 파일이 없다 (collect.py로 먼저 모은다)")
    for f in files:
        wins, st, meta = segment_file(f, acc_thr, gyro_thr)
        for k in ("presses", "caught", "windows", "dropped_outside", "dropped_extra", "imu_gaps"):
            stats[st["label"]][k] += st[k]
        for w in wins:
            X.append(w["x"])
            y.append(CLASSES.index(meta["label"]))
            groups.append(f"{f.relative_to(raw_dir)}#{w['seg']}")      # 같은 누름에서 나온 창은 한 그룹 (분할 누출 방지)
            person.append(meta["person"]); face.append(meta["face"]); label.append(meta["label"])
            t0.append(w["t_start"]); src.append(str(f.relative_to(raw_dir)))
    return (dict(X=np.stack(X).astype(np.float32), y=np.array(y, dtype=np.int64), groups=np.array(groups),
                 person=np.array(person), face=np.array(face, dtype=np.int64), label=np.array(label),
                 t_start=np.array(t0), src=np.array(src), classes=np.array(CLASSES),
                 config=np.array(json.dumps({"hz": HZ, "win": WIN, "pre": PRE, "acc_thr_g": acc_thr,
                                             "gyro_thr_dps": gyro_thr, "units": "g, deg/s"}))), stats)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(HERE / "data" / "raw"))
    ap.add_argument("--out", default=str(HERE / "data" / "windows.npz"))
    ap.add_argument("--acc-thr", type=float, default=ACC_THR_G, help="|‖a‖−1g| 기준 (g)")
    ap.add_argument("--gyro-thr", type=float, default=GYRO_THR_DPS, help="‖g‖ 기준 (°/s)")
    args = ap.parse_args()

    data, stats = build(args.raw, args.acc_thr, args.gyro_thr)
    np.savez_compressed(args.out, **data)
    print(f"기준: 가속도 {args.acc_thr}g · 자이로 {args.gyro_thr}°/s\n")
    print(f"{'동작':<11}{'누름':>6}{'잡힘':>6}{'잡힘률':>8}{'창':>6}{'구간 밖':>8}{'추가 창 버림':>12}{'끊김':>6}")
    for c in CLASSES:
        s = stats.get(c)
        if not s:
            continue
        rate = 100 * s["caught"] / max(1, s["presses"])
        flag = "  ← 기준이 높음?" if rate < 90 else ""
        print(f"{c:<11}{s['presses']:>6}{s['caught']:>6}{rate:>7.0f}%{s['windows']:>6}{s['dropped_outside']:>8}"
              f"{s['dropped_extra']:>12}{s['imu_gaps']:>6}{flag}")
    per = Counter(zip(data["person"].tolist(), data["label"].tolist()))
    print("\n사람 × 동작 창 수:", dict(sorted(per.items())))
    print(f"\n저장: {args.out} — 창 {len(data['y'])}개, 모양 {data['X'].shape}")


if __name__ == "__main__":
    main()
