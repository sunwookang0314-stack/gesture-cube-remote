"""B 파트 공통: IMU 스트림 형식·단위·파일 (방향성 문서 2.6·3.2).

수집 파일 한 개 = 한 사람이 한 동작을 한 윗면 방향으로 여러 번 한 연속 기록.
기본은 팀 수집기(레포 gesture/collect.py, PR #2) 형식이다.
  경로: <사람>/<동작>_face<윗면>_<시각>.csv   예) seungha/double_tap_face1_20261206-141500.csv
  열:   t_host,ms,ax,ay,az,gx,gy,gz,light,sw,seg,label   (ax~gz는 MPU6050 원시 int16, 동작 구간은 seg>0)
phone.py가 쓰는 형식도 읽는다: {사람}_{동작}_{윗면}_{시각}.csv, 열 t_ms,ax,ay,az,gx,gy,gz,btn
"""
import io
import warnings
from pathlib import Path

import numpy as np

FS = 100                      # Hz — Arduino가 10ms마다 D줄 하나
WIN = 150                     # 창 1.5초
CLASSES = ["shake", "flip", "tap", "double_tap", "rotate", "idle"]
ACC_LSB = 4096.0              # ±8g 설정에서 1g당 값 (MPU6050 AFS_SEL=2)
GYR_LSB = 32.8                # ±1000°/s 설정에서 1°/s당 값 (FS_SEL=2)
HEADER = "t_ms,ax,ay,az,gx,gy,gz,btn"                              # 옛 형식
TEAM_HEADER = "t_host,ms,ax,ay,az,gx,gy,gz,light,sw,seg,label"      # 팀 수집기 형식
# 시각(ms), 6축, 누름. 팀 형식의 누름은 sw가 아니라 seg>0으로 본다: 수집기는 다 모은 뒤 1초 동안의 누름을
# 기록하지 않으려고 seg·label을 비우지만 sw는 1로 남긴다.
COLS = {HEADER: (0, 1, 2, 3, 4, 5, 6, 7), TEAM_HEADER: (1, 2, 3, 4, 5, 6, 7, 10)}


def read_stream(path):
    """수집 CSV → (t_ms int64[N], raw int16[N,6], btn int8[N] 0/1). 머리줄로 형식을 알아낸다."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    head = text.split("\n", 1)[0].strip()
    if head not in COLS:
        raise ValueError(f"{path}: 모르는 머리줄 {head!r} (팀 수집기 형식은 {TEAM_HEADER!r})")
    # 수집기를 강제로 끄면 마지막 줄이 중간에 잘린다(줄바꿈 없이 끝남) → 그 줄만 버린다
    if not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
        warnings.warn(f"{path}: 마지막 줄이 중간에 잘려 있어 버렸다")
    # 쓰는 칸만 읽는다: 팀 형식의 light는 조도 줄이 오기 전엔 비어 있고 label은 글자다
    a = np.loadtxt(io.StringIO(text), delimiter=",", skiprows=1, usecols=COLS[head], dtype=np.int64,
                   ndmin=2).reshape(-1, 8)
    return a[:, 0], a[:, 1:7].astype(np.int16), (a[:, 7] > 0).astype(np.int8)


def write_team(path, t_ms, raw, btn, label):
    """팀 수집기와 같은 칸·값으로 쓴다 (합성 데이터용). light는 비우고, seg는 몇 번째 누름인지, label은 누를 때만."""
    btn = np.asarray(btn)
    seg = np.cumsum(np.diff(btn, prepend=0) == 1) * (btn == 1)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(TEAM_HEADER + "\n")
        for t, r, b, s in zip(t_ms, raw, btn, seg):
            f.write(f"{t / 1000:.4f},{t},{','.join(str(int(v)) for v in r)},,{b},{s},{label if b else ''}\n")


def write_stream(path, t, raw, btn):
    a = np.column_stack([t, raw, btn]).astype(np.int64)
    np.savetxt(path, a, fmt="%d", delimiter=",", header=HEADER, comments="")


def to_units(raw):
    """원시 int16 → (가속도 g, 자이로 °/s), float32."""
    x = np.asarray(raw, dtype=np.float32)
    return x[..., :3] / ACC_LSB, x[..., 3:] / GYR_LSB


def from_units(acc_g, gyr_dps):
    """g·°/s → 원시 int16 (센서처럼 ±32767에서 잘림)."""
    x = np.concatenate([np.asarray(acc_g) * ACC_LSB, np.asarray(gyr_dps) * GYR_LSB], axis=-1)
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)


def parse_name(path):
    """파일 경로 → (사람, 동작, 윗면). 팀 형식은 사람이 폴더 이름이다.
    동작 이름에 밑줄이 있어서(double_tap) 동작 목록과 맞춰 자른다."""
    path = Path(path)
    if "_face" in path.stem:                       # 팀 형식: <사람>/<동작>_face<윗면>_<시각>.csv
        label, rest = path.stem.split("_face", 1)
        if label in CLASSES:
            return path.parent.name, label, rest.split("_")[0]
        raise ValueError(f"{path}: 동작 {label!r}이 {CLASSES}에 없다")
    parts = path.stem.split("_")
    for k in (2, 1):
        label = "_".join(parts[1:1 + k])
        if label in CLASSES and len(parts) > 1 + k:
            return parts[0], label, parts[1 + k]
    raise ValueError(f"{path}: 이름이 '사람_동작_윗면_시각' 꼴이 아니거나 동작이 {CLASSES}에 없다")
