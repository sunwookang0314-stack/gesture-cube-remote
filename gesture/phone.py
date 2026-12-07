"""폰 IMU 앱(phyphox) 내보내기 → 수집 CSV. 부품 오기 전 파이프라인 확인용 (문서 3.2).
센서·축 방향·무게가 큐브와 달라서 폰 데이터 정확도는 큐브로 옮겨지지 않는다.

phyphox에서: 가속도(중력 포함, 'with g')와 자이로스코프를 같이 켠 실험으로 녹화
  → 내보내기 'CSV (Comma, decimal point)' → zip
녹화 방법: 동작 1번 → 3초 쉬기, 를 반복 (스위치가 없어서 잘린 창 하나하나를 동작 1번으로 센다.
          동작 감지 뒤 약 2.75초는 다음 동작을 못 잡는다 — 시연 때 쿨다운과 같다)
사용: python phone.py 내보낸.zip --person p1 --label shake --face top
      python dataset.py --phone raw_phone --out data/phone.npz
"""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np

from imu import CLASSES, FS, from_units, write_stream


def load_csv(text):
    """phyphox CSV → (시각 s, xyz [N,3], 머리줄). 첫 열 시각, 다음 세 열 x·y·z."""
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    head = rows[0]
    data = np.array([[float(v) for v in r[:4]] for r in rows[1:]], dtype=np.float64)
    return data[:, 0], data[:, 1:4], " ".join(head).lower()


def smooth(t, x):
    """폰은 200~500Hz라 100Hz로 바로 보간하면 짧은 두드림 봉우리가 빠질 수 있다 → 10ms 이동평균 뒤 보간."""
    k = max(1, int(round(0.01 / np.median(np.diff(t)))))
    if k == 1:
        return x
    xp = np.pad(x, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")   # 0으로 채우면 양 끝 값이 줄어든다
    return np.column_stack([np.convolve(xp[:, j], np.ones(k) / k, mode="valid") for j in range(3)])


def convert(acc_text, gyr_text):
    """두 센서를 공통 100Hz 시각에 선형 보간해서 원시 int16(±8g·±1000°/s 기준)으로 바꾼다."""
    ta, a, ha = load_csv(acc_text)
    tg, g, hg = load_csv(gyr_text)
    if "linear" in ha:
        raise ValueError("중력을 뺀 'Linear Acceleration'이다. 중력 포함('with g') 가속도로 다시 녹화해라")
    a = a / 9.80665 if "m/s" in ha else a                    # m/s² → g
    g = np.degrees(g) if "rad" in hg else g                  # rad/s → °/s
    a, g = smooth(ta, a), smooth(tg, g)
    t = np.arange(max(ta[0], tg[0]), min(ta[-1], tg[-1]), 1.0 / FS)
    acc = np.column_stack([np.interp(t, ta, a[:, k]) for k in range(3)])
    gyr = np.column_stack([np.interp(t, tg, g[:, k]) for k in range(3)])
    return np.round((t - t[0]) * 1000).astype(np.int64), from_units(acc, gyr)


def read_export(path):
    """zip(또는 CSV가 든 폴더)에서 가속도·자이로 CSV 글을 찾는다."""
    p = Path(path)
    if p.is_dir():
        files = {f.name: f.read_text(encoding="utf-8-sig") for f in p.glob("*.csv")}
    else:
        with zipfile.ZipFile(p) as z:
            files = {Path(n).name: z.read(n).decode("utf-8-sig") for n in z.namelist() if n.lower().endswith(".csv")}
    acc = [t for n, t in files.items() if "acc" in n.lower()]
    gyr = [t for n, t in files.items() if "gyr" in n.lower()]
    if len(acc) != 1 or len(gyr) != 1:
        raise ValueError(f"가속도·자이로 CSV를 하나씩 못 찾았다: {sorted(files)}")
    return acc[0], gyr[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export", help="phyphox 내보내기 zip 또는 폴더")
    ap.add_argument("--person", required=True)
    ap.add_argument("--label", required=True, choices=CLASSES)
    ap.add_argument("--face", required=True)
    ap.add_argument("--out", default="raw_phone")
    a = ap.parse_args()
    assert "_" not in a.person + a.face, "사람·윗면 이름에 밑줄(_)을 쓰지 마라"
    t, raw = convert(*read_export(a.export))
    out = Path(a.out) / f"{a.person}_{a.label}_{a.face}_{Path(a.export).stem.replace('_', '-')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_stream(out, t, raw, np.zeros(len(t), int))
    print(f"{out}: {len(t)}줄 = {len(t) / FS:.1f}초")


if __name__ == "__main__":
    main()
