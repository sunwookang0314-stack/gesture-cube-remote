"""수집 파일 하나를 찍자마자 점검 — 40번을 다 찍고 나서야 dataset.py에서 문제를 알면 늦어서 (collect_all.py가 파일마다 부름).

    python gesture/check_file.py gesture/data/raw/seungha/tap_face1_20261209-141500.csv   # 여러 개도 됨

보는 것
  1. 창 자르기 (dataset.py와 같은 코드): 누름 수 / 잡힌 창 수 / 버린 이유. '다시 찍기'면 이 파일을 다시 찍는다
  2. 같은 값 줄: 6축이 바로 앞 줄과 똑같은 줄의 비율. 센서 갱신 속도가 읽는 속도(100Hz)와 같으면 같은 샘플을 두 번
     읽어서 생긴다 (Nano BMI270 기본 100Hz, PR #18 리뷰). 가만히 있어도 잡음이 있어서 진짜 샘플끼리는 거의 안 겹친다
  3. 감지 기준값(segment.py ACC_TH 0.25g, GYR_TH 60°/s)과의 여유
     - 가장 조용한 1초의 잡음이 기준값의 절반을 넘으면 가만히 있어도 움직임으로 잡힐 수 있다
     - 누름마다 가장 큰 값이 기준값의 1.5배를 못 넘는 누름이 많으면 동작이 약하게 잡힌다 (기준을 낮추거나 세게)
기준값은 합성 데이터로만 정했다. 실제 첫 파일들의 이 숫자를 보고 segment.py를 고친다 (README 5절).
끝나는 코드: 다시 찍어야 하면 1, 아니면 0 (경고만 있으면 0)
"""
import sys
from pathlib import Path

import numpy as np

from dataset import REDO_FRAC, cut_file
from imu import FS, to_units
from segment import ACC_TH, GYR_TH

DUP_WARN = 0.005     # 같은 값 줄이 0.5% 넘으면 경고 (시계가 0.5%만 어긋나도 그만큼 생김. 진짜 잡음끼리 겹칠 확률은 0.1% 안팎)
NOISE_FRAC = 0.5     # 조용한 1초 잡음이 기준값의 이 비율을 넘으면 경고
PEAK_MULT = 1.5      # 누름 최댓값이 기준값의 이 배수를 못 넘으면 '약함'
WEAK_WARN = 0.2      # 약한 누름이 이 비율을 넘으면 경고


def signals(raw):
    acc, gyr = to_units(raw)
    return np.abs(np.linalg.norm(acc, axis=1) - 1.0), np.linalg.norm(gyr, axis=1)


def quiet_noise(dev, gm, btn):
    """누르지 않은 구간에서 가장 조용한 1초(100샘플)의 99% 값. 1초짜리 조용한 구간이 없으면 None."""
    best = None
    free = np.flatnonzero(btn == 0)
    runs = np.split(free, np.flatnonzero(np.diff(free) != 1) + 1) if len(free) else []
    for r in runs:
        for a in range(0, len(r) - FS + 1, FS // 2):
            i = r[a:a + FS]
            q = (float(np.percentile(dev[i], 99)), float(np.percentile(gm[i], 99)))
            if best is None or q[0] / ACC_TH + q[1] / GYR_TH < best[0] / ACC_TH + best[1] / GYR_TH:
                best = q
    return best


def check(path):
    r = cut_file(path)
    raw, btn, label = r["raw"], r["btn"], r["label"]
    warn = []
    print(f"{path}\n  창: {r['line']}")

    same = (np.diff(raw, axis=0) == 0).all(axis=1)
    dup = float(same.mean()) if len(same) else 0.0
    print(f"  같은 값 줄: {int(same.sum())}/{len(same)} ({dup:.1%})")
    if dup > DUP_WARN:
        warn.append(f"같은 값 줄 {dup:.1%} → 센서 갱신 속도가 100Hz 그대로일 수 있다 (Nano면 펌웨어 ODR 400Hz, PR #18)")

    dev, gm = signals(raw)
    q = quiet_noise(dev, gm, btn)
    if q is None:
        print("  조용한 1초 없음 (누름 사이에 큐브를 내려놓은 1초가 없음) — 잡음은 --check로 본다")
    else:
        print(f"  조용한 1초 잡음(99%): 가속도 {q[0]:.3f}g (기준 {ACC_TH}g) · 자이로 {q[1]:.1f}°/s (기준 {GYR_TH:g}°/s)")
        if q[0] > NOISE_FRAC * ACC_TH or q[1] > NOISE_FRAC * GYR_TH:
            warn.append("가만히 있을 때 잡음이 기준값 절반을 넘음 → 시연 때 가만히 있어도 움직임으로 잡힐 수 있다")

    if label != "idle":
        seg_id = np.cumsum(np.diff(btn, prepend=0) == 1) * (btn == 1)
        peaks = [(float(dev[seg_id == s].max()), float(gm[seg_id == s].max()))
                 for s in range(1, int(seg_id.max()) + 1) if (seg_id == s).any()]
        if peaks:
            pa, pg = np.array(peaks).T
            weak = (pa < PEAK_MULT * ACC_TH) & (pg < PEAK_MULT * GYR_TH)
            print(f"  누름마다 최댓값 중앙값: 가속도 {np.median(pa):.2f}g ({np.median(pa) / ACC_TH:.1f}배) · "
                  f"자이로 {np.median(pg):.0f}°/s ({np.median(pg) / GYR_TH:.1f}배) · 약한 누름 {int(weak.sum())}/{len(peaks)}")
            if weak.mean() > WEAK_WARN:
                warn.append(f"약한 누름 {weak.mean():.0%} → 동작을 조금 더 크게 (tap은 손에 들고 치기, README 3절) 하거나 segment.py 기준값을 낮춘다")

    for w in warn:
        print("  ! " + w)
    if r["redo"]:
        print(f"  → 다시 찍기 (버린 동작이 누름의 {REDO_FRAC:.0%}를 넘음)")
    elif not warn:
        print("  → 문제 없음")
    return bool(r["redo"])


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bad = []
    for p in sys.argv[1:]:
        try:
            if check(Path(p)):
                bad.append(p)
        except ValueError as e:
            print(f"{p}\n  ! 읽기 실패: {e}")
            bad.append(p)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
