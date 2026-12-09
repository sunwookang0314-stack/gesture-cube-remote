"""B2 (문서 3.5·9장): 두드리기 구분에 마이크 소리를 더하면 나아지는지 — IMU만 vs IMU+소리.

사용: python b2_audio.py data/windows.npz data/raw --levels      # 소리 크기 표만 (마이크가 탭 소리를 잡는지, 몇 초)
      python b2_audio.py data/windows.npz data/raw --out out     # 학습해서 비교 → out/b2_audio.json
둘째 인자는 dataset.py에 준 수집 폴더 그대로다 (.csv 옆의 .json·.wav를 읽는다. wav는 git에 없으니 수집 폴더째 받아야 한다).

대상: tap / double_tap / idle 창 가운데 소리가 같이 녹음된 것 (collect.py --audio, collect_all.py는 이 셋을 알아서 녹음).
창과 train/test 나누기는 dataset.py가 만든 npz 그대로 → 세 조건이 같은 창·같은 나누기·같은 시드로 돌고 소리 숫자만 다르다.
소리 특징 (창 1.5초 구간을 10ms 조각으로 나눠 조각마다 RMS를 dB로):
  최댓값      = 가장 큰 조각 − 그 파일 조각의 하위 10% 값 (주변 소음보다 몇 dB 튀었나)
                소음 기준을 중앙값으로 잡으면 안 된다: 빠르게 반복해 찍은 파일은 조각 절반이 두드림·키 잔향이라 중앙값이 동작마다
                달라지고(12/9: tap 22~28, double_tap 34~36, idle 15~18 dB. 하위 10%는 셋 다 11~15), 파일 하나가 동작 하나라 정답이 샌다.
  둘째 봉우리 = 최댓값 자리에서 0.1초 넘게 떨어진 조각 중 가장 큰 것 − 최댓값 (한 번 두드리면 크게 음수, 두 번이면 0 근처)
누름 시작·끝 시각(csv sw 열이 바뀐 때. 다 모은 뒤 꼬리 2초의 누름도 여기엔 남는다)의 앞 0.02초 ~ 뒤 0.2초는 소음 수준으로 덮고 잰다: --key의 스페이스·엔터(또는 스위치) 소리가
두드리는 소리만큼 크게 녹음돼서(12/9 내장 마이크: 누른 직후 +29 dB, 0.2초 뒤 +4 dB), 안 덮으면 idle도 tap처럼 보인다.
둘 다 '창 안 어딘가'만 보므로 소리와 IMU 시각이 수십 ms 어긋나도 안 바뀐다 (3.2: 시각 차이 특징은 젯슨 수집 전엔 안 씀).
모델은 train.py의 1D CNN(학습 설정도 같음)이고, 소리 숫자를 입력 채널로 더한다 (창 150샘플 내내 같은 값):
  IMU만(= train.Net 그대로) / IMU+소리(최댓값) / IMU+소리(최댓값·둘째 봉우리)
마지막 FC 앞에 이어 붙이는 방식은 쓰지 않는다: 새 가중치 몇 개가 수백 번 갱신으로는 덜 커져서, 소리만으로 완벽히
갈리는 합성 데이터(tests/test_6)에서도 0.93에 그쳤다. 입력 채널로 넣으면 같은 데이터에서 1.00.
"""
import argparse
import json
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from imu import WIN
from train import ROT24, Net, balanced, confusion, rotate

B2 = ["tap", "double_tap", "idle"]
FRAME = 0.01                # 초. 소리 조각 길이
APART = 10                  # 조각. 둘째 봉우리는 최댓값에서 이만큼(0.1초) 넘게 떨어진 곳에서 찾음 (두 번 두드리기 간격은 0.12초 이상)
KEY = (2, 20)               # 조각. 누름 시작·끝 시각의 앞 0.02초 ~ 뒤 0.2초 = 키(스위치) 누르는 소리
VARIANTS = {"IMU만": [], "IMU+소리(최댓값)": [0], "IMU+소리(최댓값·둘째 봉우리)": [0, 1]}


def frame_db(path):
    """wav → 10ms 조각마다 RMS (dB, int16 값 기준)."""
    with wave.open(str(path)) as w:
        n = int(w.getframerate() * FRAME)
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    x = x[:len(x) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1.0)


def audio_features(raw_dir, src, start):
    """창마다 [최댓값, 둘째 봉우리] (dB). 소리가 없는 파일이거나 창이 녹음 밖이면 nan."""
    feat = np.full((len(src), 2), np.nan, np.float32)
    for f in sorted(set(src.tolist())):
        csv = Path(raw_dir) / f.replace("\\", "/")            # npz를 윈도우에서 만들고 맥에서 돌려도 되게
        meta, wav = csv.with_suffix(".json"), csv.with_suffix(".wav")
        if not (meta.exists() and wav.exists()):
            continue
        a = json.loads(meta.read_text(encoding="utf-8")).get("audio")
        if not a or a.get("t0_host") is None:
            continue
        db = frame_db(wav)
        floor = np.percentile(db, 10)
        t, sw = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=(0, 9), ndmin=2).T   # t_host: 마이크와 같은 PC 시계
        for tk in t[np.flatnonzero(np.diff(sw)) + 1]:         # 키 소리 구간은 소음 수준으로
            k = int((tk - a["t0_host"]) / FRAME)
            db[max(k - KEY[0], 0):max(k + KEY[1], 0)] = floor
        for i in np.flatnonzero(src == f):
            lo = int((t[start[i]] - a["t0_host"]) / FRAME)
            hi = int((t[start[i] + WIN - 1] - a["t0_host"]) / FRAME) + 1
            if lo < 0 or hi > len(db) or hi - lo <= 2 * APART + 1:
                continue
            seg = db[lo:hi]
            k = int(seg.argmax())
            rest = np.concatenate([seg[:max(k - APART, 0)], seg[k + APART + 1:]])
            feat[i] = seg[k] - floor, rest.max() - seg[k]
    return feat


class Fusion(Net):
    """train.Net 입력에 소리 숫자 k개를 채널로 더함 (k=0이면 train.Net 그대로)."""

    def __init__(self, k):
        super().__init__(len(B2))
        if k:
            self.features[0] = torch.nn.Conv1d(6 + k, 32, 7, padding=3)

    def forward(self, x, aux):
        x = x.transpose(1, 2) * self.scale
        return self.head(self.features(torch.cat([x, aux[:, :, None].expand(-1, -1, x.shape[2])], 1)).mean(-1))


def run(X, A, y, sp, seed, epochs):
    """train.py와 같은 설정(Adam 1e-3, cosine, 배치 64, 회전 24가지, 클래스 가중치, 마지막 epoch)으로 학습 → test 혼동행렬."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Fusion(A.shape[1])
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tr, te = torch.tensor(np.flatnonzero(sp == 0)), torch.tensor(np.flatnonzero(sp == 2))
    cnt = np.bincount(y[tr].numpy(), minlength=len(B2))
    weight = torch.tensor(cnt.sum() / (len(B2) * np.maximum(cnt, 1)), dtype=torch.float32)
    rots = torch.tensor(ROT24)
    for _ in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            xb = rotate(X[b], rots[torch.tensor(rng.integers(0, 24, len(b)))])
            loss = F.cross_entropy(model(xb, A[b]), y[b], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        return confusion(y[te].numpy(), model(X[te], A[te]).argmax(1).numpy(), len(B2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("raw", nargs="?", default="data/raw", help="dataset.py에 준 수집 폴더")
    ap.add_argument("--out", default="out")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--levels", action="store_true", help="소리 크기 표만 찍고 끝 (학습 안 함)")
    a = ap.parse_args()
    d = np.load(a.npz)
    cls = list(d["classes"])
    pick = np.isin(d["y"], [cls.index(c) for c in B2])
    y = np.array([B2.index(cls[k]) for k in d["y"][pick]], dtype=np.int64)
    sp = d["split"][pick]
    feat = audio_features(a.raw, d["src"][pick], d["start"][pick])
    has = ~np.isnan(feat[:, 0])
    print(f"tap·double_tap·idle 창 {len(y)}개 중 소리가 있는 창 {int(has.sum())}개")
    if not has.any():
        raise SystemExit(f"소리가 있는 창이 없다 → {a.raw} 아래 .csv 옆에 .wav·.json이 있는지 (collect.py --audio로 찍었는지) 확인")
    levels = {}
    for i, c in enumerate(B2):
        m = has & (y == i)
        if m.any():
            p10, med, p90 = np.percentile(feat[m, 0], [10, 50, 90])
            levels[c] = {"windows": int(m.sum()), "max_db": round(float(med), 1), "second_db": round(float(np.median(feat[m, 1])), 1)}
            print(f"  {c:>10}  창 {int(m.sum()):4d}  최댓값 {med:5.1f} dB (10~90%: {p10:.1f}~{p90:.1f})  둘째 봉우리 {np.median(feat[m, 1]):6.1f} dB")
    print("  최댓값 = 주변 소음보다 몇 dB 튀었나. tap이 10 dB 안쪽이거나 idle과 비슷하면 마이크가 두드리는 소리를 못 잡는 것"
          " → 마이크를 큐브 가까이, 입력 장치·음량 확인. 그래도 안 되면 B2는 대체 실험으로 (문서 3.5)")
    if a.levels:
        return

    keep = has & (sp >= 0)                                   # 세 조건 모두 소리가 있는 창만 (같은 창으로 비교)
    X, y_t, sp, feat = torch.tensor(d["X"][pick][keep], dtype=torch.float32), torch.tensor(y[keep]), sp[keep], feat[keep]
    empty = [f"{name}/{c}" for k, name in ((0, "train"), (2, "test")) for i, c in enumerate(B2)
             if not ((sp == k) & (y[keep] == i)).any()]
    if empty:
        raise SystemExit(f"소리가 있는 창이 0개인 묶음: {empty} → 그 동작을 --audio로 더 찍는다 (누름 4번 이상이어야 test에 들어감)")
    mu, sd = feat[sp == 0].mean(0), feat[sp == 0].std(0) + 1e-6          # 표준화는 train 값으로만
    Z = torch.tensor((feat - mu) / sd)
    n_te = int((sp == 2).sum())
    print(f"\ntrain {int((sp == 0).sum())} / test {n_te} 창 · 시드 {a.seeds}개 · epoch {a.epochs}  (test 창 하나 = {100 / n_te:.1f}%p)")
    res = {}
    for name, cols in VARIANTS.items():
        cms = [run(X, Z[:, cols], y_t, sp, s, a.epochs) for s in range(a.seeds)]
        acc, bal, cm = [float(np.trace(c) / c.sum()) for c in cms], [balanced(c) for c in cms], np.sum(cms, 0)
        recall = {c: round(float(cm[i, i] / cm[i].sum()), 3) for i, c in enumerate(B2)}
        res[name] = {"test_acc_mean": float(np.mean(acc)), "test_acc_std": float(np.std(acc)), "test_acc": acc,
                     "test_balanced_acc_mean": float(np.mean(bal)), "test_recall": recall, "confusion_sum": cm.tolist()}
        print(f"  {name:<26} test 정확도 {np.mean(acc):.3f} ± {np.std(acc):.3f} · 균형 {np.mean(bal):.3f} · 재현율 "
              + " ".join(f"{c} {v:.2f}" for c, v in recall.items()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"classes": B2, "features": ["max_db (파일 소음 하위 10% 대비)", "second_peak_db (최댓값 대비)"], "levels": levels,
               "train_windows": int((sp == 0).sum()), "test_windows": n_te, "seeds": a.seeds, "epochs": a.epochs,
               "confusion": "행=정답, 열=예측, 시드 합", "results": res},
              open(out / "b2_audio.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"저장: {out}/b2_audio.json")


if __name__ == "__main__":
    main()
