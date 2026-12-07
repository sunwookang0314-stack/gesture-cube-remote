"""합성 수집 파일 — 부품이 오기 전에 파이프라인(분할→학습→ONNX→TensorRT)이 끝까지 도는지 보는 용도.
여기서 나온 정확도는 실제 큐브 정확도가 아니다. 보고서·발표 숫자로 쓰지 않는다.

센서 방향(회전 행렬 R: 센서→세계)을 샘플마다 적분하고
  가속도계 = Rᵀ(중력 반대 방향 1g + 선가속도),  자이로 = Rᵀ(세계 각속도)
로 만든다. 그래서 뒤집기는 중력 성분 부호가 실제로 뒤집히고, 돌리기는 가속도 크기가 거의 안 변한다.
사용: python synth.py --out raw_synth --people 3 --reps 20 --faces top bottom
결과는 팀 수집기와 같은 형식·경로다: raw_synth/<사람>/<동작>_face<윗면>_synth.csv
"""
import argparse
from pathlib import Path

import numpy as np

from imu import CLASSES, FS, from_units, write_team

DT = 1.0 / FS
EZ = np.array([0.0, 0.0, 1.0])
FACES = {"top": [0, 0, 1], "bottom": [0, 0, -1], "front": [0, 1, 0],
         "back": [0, -1, 0], "left": [1, 0, 0], "right": [-1, 0, 0]}   # 위를 보는 센서 축


def rotm(axis, ang):
    n = np.linalg.norm(axis)
    if n < 1e-12 or ang == 0:
        return np.eye(3)
    k = np.asarray(axis) / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def start_pose(face, rng):
    """face 축이 위를 보게 놓고, 세계 z축으로 아무렇게나 돌리고, 조금 기울인다."""
    f = np.asarray(FACES[face], float)
    axis = np.cross(f, EZ)
    R = rotm(axis, np.arccos(np.clip(f @ EZ, -1, 1))) if np.linalg.norm(axis) > 1e-9 else \
        (np.eye(3) if f[2] > 0 else rotm([1, 0, 0], np.pi))
    tilt = rotm(rng.normal(size=3) * [1, 1, 0], np.radians(rng.uniform(0, 8)))
    return tilt @ rotm(EZ, rng.uniform(0, 2 * np.pi)) @ R


def bump(n):
    return 0.5 * (1 - np.cos(2 * np.pi * np.arange(n) / max(n - 1, 1)))


def horiz(rng, z=0.3):
    v = rng.normal(size=3) * [1, 1, z]
    return v / np.linalg.norm(v)


def impulse(n_total, at, amp, width, rng):
    """두드림·부딪힘 충격: 반사인 펄스 + 반대 부호 울림 (저역 필터 44Hz를 거친 모양)."""
    x = np.zeros(n_total)
    w = np.sin(np.pi * np.arange(width) / width)
    x[at:at + width] += -amp * w[:max(0, min(width, n_total - at))]
    r = at + width
    ring = 0.35 * amp * np.sin(np.pi * np.arange(width + 1) / (width + 1)) * rng.uniform(0.6, 1.0)
    x[r:r + width + 1] += ring[:max(0, min(width + 1, n_total - r))]
    return x


# 동작마다 (세계 각속도 rad/s [n,3], 선가속도 g [n,3]) 를 돌려준다. s = 사람별 (시간 배율, 세기 배율)
def g_shake(rng, s):
    n = int(rng.uniform(0.6, 1.4) * s[0] * FS)
    t = np.arange(n) * DT
    f = rng.uniform(3, 6)
    env = np.sqrt(bump(n))
    a = (rng.uniform(1.0, 3.0) * s[1] * np.sin(2 * np.pi * f * t) * env)[:, None] * horiz(rng)
    w = (np.radians(rng.uniform(50, 200)) * np.sin(2 * np.pi * f * t + rng.uniform(0, 3)) * env)[:, None] * horiz(rng)
    return w, a


def g_flip(rng, s):
    n = int(rng.uniform(0.4, 0.9) * s[0] * FS)
    w = bump(n)[:, None] * horiz(rng, z=0)                           # 수평축으로 돌려야 다른 면이 반듯이 위로 온다
    w *= np.pi / (np.linalg.norm(w, axis=1).sum() * DT)            # 다 돌면 정확히 180도
    a = (0.3 * s[1] * np.sin(2 * np.pi * np.arange(n) / n))[:, None] * EZ
    return w, a


def _taps(rng, s, k):
    gaps = [int(rng.uniform(0.12, 0.35) * FS) for _ in range(k - 1)]
    width = [int(rng.integers(2, 5)) for _ in range(k)]
    n = 10 + sum(gaps) + sum(width) + 20
    az, gyr, at = np.zeros(n), np.zeros((n, 3)), 10
    for j in range(k):
        az += impulse(n, at, rng.uniform(1.0, 4.0) * s[1], width[j], rng)
        gyr[at:at + width[j] + 2] += np.radians(rng.uniform(5, 30)) * horiz(rng)
        at += width[j] + (gaps[j] if j < k - 1 else 0)
    return gyr, az[:, None] * EZ


def g_tap(rng, s):
    return _taps(rng, s, 1)


def g_double_tap(rng, s):
    return _taps(rng, s, 2)


def g_rotate(rng, s):
    n = int(rng.uniform(1.0, 2.0) * s[0] * FS)
    yaw = np.radians(rng.uniform(60, 200)) * rng.choice([-1, 1]) * bump(n)
    wob = np.radians(rng.uniform(2, 10)) * np.sin(2 * np.pi * rng.uniform(1, 3) * np.arange(n) * DT)
    w = yaw[:, None] * EZ + wob[:, None] * horiz(rng)
    a = rng.normal(0, 0.03, size=(n, 3))
    return w, a


def g_idle(rng, s):
    kind = rng.choice(["pickup", "walk", "thud"])
    if kind == "pickup":            # 들어 올렸다 기울였다 내려놓기 (내려놓는 충격 포함)
        n1, n2 = int(rng.uniform(0.6, 1.2) * FS), int(rng.uniform(0.3, 0.6) * FS)
        ax = horiz(rng)
        th = np.radians(rng.uniform(20, 45))
        half = bump(n1 // 2)
        rate = np.concatenate([half, -half]) * th / (half.sum() * DT)
        w = np.vstack([rate[:, None] * ax, np.zeros((n2 + 25, 3))])
        az = np.concatenate([0.3 * np.sin(np.linspace(0, 2 * np.pi, len(rate))),
                             -0.2 * bump(n2), impulse(25, 0, rng.uniform(0.5, 1.5), int(rng.integers(5, 9)), rng)])
        return w, az[:, None] * EZ
    if kind == "walk":              # 들고 걷기
        n = int(rng.uniform(2.5, 4.0) * FS)
        t = np.arange(n) * DT
        f = rng.uniform(1.6, 2.2)
        a = (rng.uniform(0.2, 0.5) * np.abs(np.sin(np.pi * f * t)) - 0.15)[:, None] * EZ \
            + (0.1 * np.sin(2 * np.pi * f * t))[:, None] * horiz(rng)
        w = (np.radians(rng.uniform(15, 40)) * np.sin(np.pi * f * t))[:, None] * horiz(rng)
        return w, a
    n0 = int(rng.uniform(0.15, 0.3) * FS)   # 책상에 툭 놓기: 살짝 떨어지는 구간 뒤 부딪힘
    az = np.concatenate([-rng.uniform(0.3, 0.6) * bump(n0),
                         impulse(25, 0, rng.uniform(1.0, 2.5), int(rng.integers(3, 7)), rng)])
    w = np.zeros((len(az), 3))
    w[:n0] = np.radians(rng.uniform(5, 25)) * bump(n0)[:, None] * horiz(rng)
    return w, az[:, None] * EZ


GEN = {"shake": g_shake, "flip": g_flip, "tap": g_tap, "double_tap": g_double_tap,
       "rotate": g_rotate, "idle": g_idle}


def session(label, face, reps, rng, s, bias):
    """한 파일: 쉬기 → (스위치 누름 → 동작 → 뗌 → 쉬기) × reps."""
    W, A, B = [], [], []

    def rest(sec, b):
        n = int(sec * FS)
        W.append(np.radians(rng.normal(0, 0.8, size=(n, 3))))    # 손 떨림
        A.append(rng.normal(0, 0.006, size=(n, 3)))
        B.append(np.full(n, b))

    rest(rng.uniform(1.0, 2.0), 0)
    for _ in range(reps):
        rest(0.2, 1)                                   # 스위치를 먼저 누르고 움직인다
        w, a = GEN[label](rng, s)
        W.append(w), A.append(a), B.append(np.ones(len(w), int))
        rest(0.2, 1)
        rest(rng.uniform(1.2, 2.5), 0)
    W, A, B = np.vstack(W), np.vstack(A), np.concatenate(B)
    R = start_pose(face, rng)
    acc, gyr = np.empty_like(A), np.empty_like(W)
    for i in range(len(W)):
        acc[i] = R.T @ (EZ + A[i])
        gyr[i] = np.degrees(R.T @ W[i])
        R = rotm(W[i], np.linalg.norm(W[i]) * DT) @ R
    acc += bias[0] + rng.normal(0, 0.008, acc.shape)
    gyr += bias[1] + rng.normal(0, 0.5, gyr.shape)
    t = np.arange(len(B)) * 10
    return t, from_units(acc, gyr), B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="raw_synth")
    ap.add_argument("--people", type=int, default=3)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--faces", nargs="+", default=["top", "bottom"], choices=list(FACES))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in range(1, a.people + 1):
        s = (rng.uniform(0.8, 1.25), rng.uniform(0.8, 1.25))
        bias = (rng.normal(0, 0.02, 3), rng.normal(0, 2.0, 3))
        for label in CLASSES:
            for face in a.faces:
                t, raw, btn = session(label, face, a.reps, rng, s, bias)
                (out / f"p{p}").mkdir(exist_ok=True)
                write_team(out / f"p{p}" / f"{label}_face{face}_synth.csv", t, raw, btn, label)
    print(f"{out}: {a.people}명 × {len(CLASSES)}동작 × {len(a.faces)}면 × {a.reps}회")


if __name__ == "__main__":
    main()
