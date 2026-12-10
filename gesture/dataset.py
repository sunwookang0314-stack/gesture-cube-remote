"""수집 파일들 → 학습 창 묶음(npz). 문서 3.2: train/val/test = 70/15/15, 사람마다 세 묶음에 다 들어가게.

사용: python dataset.py data/raw --out data/windows.npz         (팀 수집기 폴더. 사람별 하위 폴더까지 읽는다)
      python dataset.py --phone raw_phone --out ...              (폰 녹화처럼 스위치 없는 파일)
파일마다 '누른 횟수 vs 잡힌 창 수'와 버린 이유(segment.cut_windows)를 찍는다. '다시 찍기'가 붙으면 그 파일을
다시 찍는다(버린 게 누름의 10%를 넘을 때만 — 40번 중 4개까지는 그대로 둔다). 마지막 반복이 파일 끝에 걸려 버려진 것(Ctrl+C로 끊었거나, 다 모은 뒤 1초만 더 받던 예전 수집기 파일)은
다시 찍을 필요가 없다. 지금 수집기는 2초 더 받아서(TAIL_SEC) 이 경우가 안 생긴다.

나누기: 창 하나하나를 섞지 않는다. 파일마다 누른 구간을 시간 순으로 앞 70%는 train, 다음 15%는 val,
마지막 15%는 test로 보낸다. 창을 섞으면 같은 누름에서 잘린 이웃 창(특히 idle 걷기)이 train과 test에
갈라 들어가 test 정확도가 부풀려진다. 파일마다 나누니 사람·동작·윗면이 세 묶음에 다 들어간다.
"""
import argparse
from pathlib import Path

import numpy as np

from imu import CLASSES, parse_name, read_stream
from segment import cut_windows

SPLIT = (0.70, 0.15, 0.15)


GAP_MS = 15          # 창 안 샘플 간격이 이보다 길면 센서가 끊긴 창이라 뺀다 (팀 수집기와 같은 기준)


REDO_FRAC = 0.1     # 버린 동작이 누름의 이 비율을 넘으면 다시 찍기 (40번 중 4개까지는 창 36개 이상이라 그대로 씀)

def cut_file(f, switch=True):
    """수집 파일 하나 → 창 자르기 결과 dict (dataset.py와 check_file.py가 같이 씀).
    wins = [(시작, 창, 구간)], drop = 버린 이유별 개수, redo = 다시 찍어야 할 만큼 버려졌나, line = 한 줄 요약."""
    try:
        p, label, fc = parse_name(f)
        t, raw, btn = read_stream(f)
        if len(raw) == 0:
            raise ValueError("IMU 샘플(D줄)이 0개다 → 센서 연결 확인")
        info = {}
        wins = cut_windows(raw, btn, label, switch, info)
    except ValueError as e:
        raise ValueError(f"{f}: {e}") from None
    drop = info.get("drop", {})
    keep = [w for w in wins if np.diff(t[w[0]:w[0] + 150]).max() <= GAP_MS]
    if len(keep) < len(wins):
        drop["센서 끊김(샘플 간격 15ms 초과)"] = len(wins) - len(keep)
        wins = keep
    presses = int((np.diff(btn, prepend=0) == 1).sum())
    note = "".join(f" · {k} {v}" for k, v in drop.items())
    lost = sum(v for k, v in drop.items() if k != "창이 파일 끝을 넘음")
    redo = lost > REDO_FRAC * presses if presses else lost > 0
    if redo:
        note += "  ← 동작이 버려짐, 다시 찍기"
    elif lost:
        note += f" (누름의 {REDO_FRAC:.0%} 이하라 다시 안 찍어도 됨)"
    elif drop.get("창이 파일 끝을 넘음"):
        note += " (수집이 마지막 반복 바로 뒤에 끝나서다. 다시 찍을 필요 없음)"
    if info.get("delay"):
        note += f" · 누름→첫 감지 중앙값 {int(np.median(info['delay']))}샘플"
    line = f"누름 {presses if presses else '없음(창마다 1회)'} / 창 {len(wins)}{note}"
    return dict(person=p, label=label, face=fc, t=t, raw=raw, btn=btn, wins=wins, drop=drop, redo=redo,
                presses=presses, info=info, line=line)


def build(dirs, phone_dirs=()):
    X, y, person, face, src, start, group = [], [], [], [], [], [], []
    for d, switch in [(d, True) for d in dirs] + [(d, False) for d in phone_dirs]:
        for f in sorted(Path(d).rglob("*.csv")):
            r = cut_file(f, switch)
            print(f"{f.relative_to(d)}: {r['line']}")
            for s, w, g in r["wins"]:
                X.append(w), y.append(CLASSES.index(r["label"])), person.append(r["person"]), face.append(r["face"])
                src.append(str(f.relative_to(d))), start.append(s), group.append(g)
    return (np.array(X, np.int16).reshape(-1, 150, 6), np.array(y), np.array(person), np.array(face),
            np.array(src), np.array(start), np.array(group))


def split(src, group, start):
    """파일마다 누른 구간을 시간 순으로 70/15/15. 0=train 1=val 2=test, -1=뺌. 구간이 3개 이하인 파일은 전부 train
    (15%를 반올림하면 0개). 누름마다 자른 창은 이웃 누름의 창과 겹칠 수 있어서, val·test 창과 샘플을 나누는
    train 창은 뺀다 (파일마다 경계에서 1개 안팎). val은 모델 고르기에 안 쓰므로 val·test끼리 겹치는 건 둔다."""
    out = np.zeros(len(src), int)
    for f in sorted(set(src.tolist())):
        idx = np.flatnonzero(src == f)
        groups = sorted(set(group[idx].tolist()), key=lambda g: start[idx][group[idx] == g].min())
        n = len(groups)
        n_te, n_va = int(round(n * SPLIT[2])), int(round(n * SPLIT[1]))
        for k, g in enumerate(groups):
            out[idx[group[idx] == g]] = 2 if k >= n - n_te else 1 if k >= n - n_te - n_va else 0
        s, k = start[idx], out[idx].copy()
        out[idx[[k[i] == 0 and bool(((np.abs(s - s[i]) < 150) & (k > 0)).any()) for i in range(len(idx))]]] = -1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", help="스위치로 라벨을 단 수집 폴더 (하위 폴더까지)")
    ap.add_argument("--phone", nargs="*", default=[], help="스위치 없는 폰 녹화 폴더")
    ap.add_argument("--out", default="data/windows.npz")
    a = ap.parse_args()
    X, y, person, face, src, start, group = build(a.dirs, a.phone)
    sp = split(src, group, start)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, X=X, y=y, person=person, face=face, src=src, start=start, group=group, split=sp,
                        classes=np.array(CLASSES))
    print(f"\n{a.out}: 창 {len(y)}개 (묶음 경계에서 겹쳐 뺀 창 {int((sp == -1).sum())}개)")
    empty = []
    for k, name in enumerate(("train", "val", "test")):
        cnt = np.bincount(y[sp == k], minlength=len(CLASSES))
        print(f"  {name:5s} {int((sp == k).sum()):4d}  " + " ".join(f"{c}={n}" for c, n in zip(CLASSES, cnt)))
        empty += [f"{name}/{c}" for c, n in zip(CLASSES, cnt) if n == 0]
    for p in sorted(set(person.tolist())):              # 사람마다 val·test에 다 들어갔는지
        for k, name in ((1, "val"), (2, "test")):
            cnt = np.bincount(y[(sp == k) & (person == p)], minlength=len(CLASSES))
            empty += [f"{name}/{p}/{c}" for c, n in zip(CLASSES, cnt) if n == 0]
    if empty:
        print(f"\n경고: 창이 0개인 묶음 {len(empty)}개 → 그 사람·동작을 더 찍는다 (누름 3번 이하 파일은 전부 train으로 감):")
        print("  " + ", ".join(empty))


if __name__ == "__main__":
    main()
