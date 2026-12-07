"""동작 분류 1D CNN 학습 → ONNX (방향성 문서 3.2·3.6).

    python train_cnn.py                          # data/windows.npz → runs/<시각>/
    python train_cnn.py --epochs 80 --no-rot     # 회전 늘리기 끄고 비교

입력: segment.py가 만든 창 (N, 150, 6) — 단위 g, °/s.  정규화(평균·표준편차)는 모델 안에 들어가서 ONNX에도 같이 간다.
분할: 누름 단위 그룹으로 train/val/test = 70/15/15, (사람, 동작)마다 고르게 → test에 모든 사람이 섞임 (3.2)
늘리기(학습만): 큐브를 x·y·z축으로 180° 돌린 것 (가속도·자이로 두 축 부호를 같이 뒤집음 — 윗면 방향이 바뀐 효과, 3.2),
              시작점 ±8샘플 밀기, 세기 0.9~1.1배, 작은 잡음
결과(runs/<시각>/)
  model.onnx       입력 x (batch,150,6) → 출력 prob (batch,6). 배치 크기는 동적 (TensorRT 배치별 측정용, 3.6)
  model.pt         PyTorch 가중치·설정
  metrics.json     test 정확도·클래스별·혼동행렬·conf 0.6 거르기 효과·FLOPs(Roofline용)
  calib_val.npy    val 창 — TensorRT INT8 보정 데이터 (3.6: 보정 데이터 = val)
  test_x.npy, test_y.npy   정밀도별 정확도 측정용 (FP32/FP16/INT8 엔진에 같은 test를 넣음)
"""
import argparse
import json
import random
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
CONF_MIN = 0.6     # 4.4-A P1: 이보다 낮으면 무시


class GestureCNN(nn.Module):
    """Conv1D 3층 + GAP + FC (3.6). 입력 (B,150,6) 단위 g·°/s → 로짓 (B,클래스)."""

    def __init__(self, n_cls, mean, std, width=32, dropout=0.3):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).view(1, 1, 6))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).view(1, 1, 6))

        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())

        w = width
        self.body = nn.Sequential(block(6, w, 7), nn.MaxPool1d(2), block(w, 2 * w, 5), nn.MaxPool1d(2),
                                  block(2 * w, 2 * w, 3), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(2 * w, n_cls))

    def forward(self, x):
        x = ((x - self.mean) / self.std).transpose(1, 2)
        return self.head(self.body(x))


class WithSoftmax(nn.Module):
    """ONNX로 내보낼 때 확률까지 (실행 코드가 conf를 바로 씀)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.softmax(self.m(x), dim=1)


# ---------------- 데이터 ----------------
def split_groups(d, seed, frac=(0.70, 0.15, 0.15)):
    """누름(그룹) 단위로 나누되 (사람, 동작)마다 같은 비율. 그룹이 3개 이상이면 val·test에 최소 1개씩."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for g, p, l in sorted(set(zip(d["groups"].tolist(), d["person"].tolist(), d["label"].tolist()))):
        by[(p, l)].append(g)
    part = {}
    for key in sorted(by):
        gs = by[key]
        rng.shuffle(gs)
        n = len(gs)
        n_te = max(1, round(n * frac[2])) if n >= 3 else 0
        n_va = max(1, round(n * frac[1])) if n >= 3 else 0
        for i, g in enumerate(gs):
            part[g] = "test" if i < n_te else ("val" if i < n_te + n_va else "train")
    return np.array([part[g] for g in d["groups"].tolist()])


def check_split(d, part):
    """① train·val·test가 하나라도 비면 멈춤 (지표가 NaN이 됨)  ② 다른 세트끼리 같은 원시 샘플을 쓰는 창이 없는지."""
    n = {k: int((part == k).sum()) for k in ("train", "val", "test")}
    if min(n.values()) == 0:
        by = defaultdict(set)
        for g, p, l in zip(d["groups"].tolist(), d["person"].tolist(), d["label"].tolist()):
            by[(p, l)].add(g)
        short = {f"{p}·{l}": len(gs) for (p, l), gs in sorted(by.items()) if len(gs) < 3}
        raise SystemExit(f"빈 세트가 있음 {n} — 누름 단위로 나누므로 (사람, 동작)마다 잡힌 누름이 3개 이상 있어야 val·test에 들어감.\n"
                         f"누름이 3개 미만인 조합: {short or '없음 (전체 데이터가 너무 적음)'} → 더 모은 뒤 segment.py부터 다시")
    if "i_start" not in d:
        print("주의: windows.npz에 i_start가 없음(예전 segment.py) — 세트 간 샘플 겹침 검사를 못 함. segment.py를 다시 돌린다")
        return
    win = int(d["win"]) if "win" in d else d["X"].shape[1]
    spans = defaultdict(list)
    for s, i, p in zip(d["src"].tolist(), d["i_start"].tolist(), part.tolist()):
        spans[s].append((i, i + win - 1, p))
    bad = []
    for s, sp in spans.items():
        sp.sort()
        for (a0, a1, ap), (b0, b1, bp) in zip(sp, sp[1:]):
            if b0 <= a1 and ap != bp:
                bad.append(f"{s} 샘플 {b0}~{a1} ({ap}·{bp})")
    if bad:
        raise SystemExit(f"세트끼리 원시 샘플이 겹치는 창 {len(bad)}쌍: {bad[:3]} … → segment.py 최신판으로 다시 자른다")


ROTS = [np.ones(6, np.float32)] + [np.array(s * 2, np.float32) for s in ([1, -1, -1], [-1, 1, -1], [-1, -1, 1])]


def augment(x, rng, rot=True):
    """x: (B,150,6) numpy. 학습 배치에만."""
    x = x.copy()
    b = len(x)
    if rot:                                                   # 180° 회전: 두 축 부호를 가속도·자이로에 같이 (거울상은 안 씀)
        x *= np.stack([ROTS[i] for i in rng.integers(0, 4, b)])[:, None, :]
    shift = rng.integers(-8, 9, b)                             # 시작점 흔들림
    for i, s in enumerate(shift):
        if s:
            x[i] = np.roll(x[i], s, axis=0)
            if s > 0:
                x[i, :s] = x[i, s]
            else:
                x[i, s:] = x[i, s - 1]
    x *= rng.uniform(0.9, 1.1, (b, 1, 1)).astype(np.float32)
    x[..., :3] += rng.normal(0, 0.01, x[..., :3].shape).astype(np.float32)
    x[..., 3:] += rng.normal(0, 1.0, x[..., 3:].shape).astype(np.float32)
    return x


# ---------------- 평가 ----------------
@torch.no_grad()
def predict(model, x, device, bs=256):
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(x[i:i + bs]).to(device)), 1).cpu().numpy() for i in range(0, len(x), bs)]
    return np.concatenate(out) if out else np.zeros((0, model.head[-1].out_features), np.float32)


def report(prob, y, classes):
    pred = prob.argmax(1)
    n = len(classes)
    cm = np.zeros((n, n), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    per = {c: round(100 * cm[i, i] / cm[i].sum(), 1) if cm[i].sum() else None for i, c in enumerate(classes)}
    f1s = []
    for i in range(n):
        tp, fp, fn = cm[i, i], cm[:, i].sum() - cm[i, i], cm[i].sum() - cm[i, i]
        if cm[i].sum():
            f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    conf = prob.max(1)
    keep = conf >= CONF_MIN
    idle = classes.index("idle") if "idle" in classes else -1
    # 시연에서 실제로 문제가 되는 것: idle(일상 움직임)이 다른 동작으로, conf 0.6 이상으로 잡혀 LLM까지 가는 경우
    false_trigger = int(((y == idle) & (pred != idle) & keep).sum()) if idle >= 0 else None
    return {"정확도(%)": round(100 * (pred == y).mean(), 1), "macro F1": round(float(np.mean(f1s)), 3),
            "클래스별 정확도(%)": per, "혼동행렬(행=정답, 열=예측)": cm.tolist(),
            f"conf {CONF_MIN} 미만으로 버려지는 비율(%)": round(100 * (~keep).mean(), 1),
            f"conf {CONF_MIN} 이상만 남겼을 때 정확도(%)": round(100 * (pred[keep] == y[keep]).mean(), 1) if keep.any() else None,
            "idle을 다른 동작으로 잘못 잡아 LLM까지 가는 수": false_trigger, "개수": int(len(y))}


def flops(model, win):
    """샘플 1개당 FLOPs(곱셈·덧셈 2회로 셈)·파라미터·활성값 크기 — Roofline 점 찍기용 (3.6)."""
    total, acts = 0, 0
    hooks = []

    def conv(m, i, o):
        nonlocal total, acts
        total += 2 * o.shape[-1] * m.out_channels * m.in_channels * m.kernel_size[0]
        acts += o.numel()

    def lin(m, i, o):
        nonlocal total, acts
        total += 2 * m.in_features * m.out_features
        acts += o.numel()

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, win, 6, device=next(model.parameters()).device))
    for h in hooks:
        h.remove()
    params = sum(p.numel() for p in model.parameters())
    return {"FLOPs/샘플": int(total), "파라미터 수": int(params), "가중치 바이트(FP32)": int(params * 4),
            "conv·linear 출력 활성값 수/샘플": int(acts),
            "참고": "산술 강도 ≈ FLOPs ÷ (가중치 + 입력 + 활성값 바이트). 배치를 키우면 가중치는 한 번만 읽혀 강도가 오른다"}


# ---------------- 메인 ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "data" / "windows.npz"))
    ap.add_argument("--out", default=str(HERE / "runs"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-rot", action="store_true", help="180° 회전 늘리기 끄기 (효과 비교용)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    d = dict(np.load(args.data, allow_pickle=False))
    classes = d["classes"].tolist()
    present = sorted(set(d["y"].tolist()))
    if len(present) < len(classes):
        print("주의: 데이터에 없는 클래스:", [classes[i] for i in range(len(classes)) if i not in present])
    part = split_groups(d, args.seed)
    check_split(d, part)
    X, y = d["X"], d["y"]
    tr, va, te = (part == "train"), (part == "val"), (part == "test")
    print(f"창 {len(y)}개 → train {tr.sum()} / val {va.sum()} / test {te.sum()} · 장치 {device}")
    print("test 사람×동작:", dict(sorted(Counter(zip(d["person"][te].tolist(), d["label"][te].tolist())).items())))

    mean, std = X[tr].reshape(-1, 6).mean(0), X[tr].reshape(-1, 6).std(0) + 1e-6
    model = GestureCNN(len(classes), mean, std, args.width).to(device)
    counts = np.bincount(y[tr], minlength=len(classes)).astype(np.float32)
    weight = torch.tensor(np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / len(classes), 0), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)                  # idle 창이 많아도 다른 동작이 묻히지 않게
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) / stamp
    out.mkdir(parents=True, exist_ok=True)
    best, best_state, t0 = -1, None, time.time()
    Xtr, ytr = X[tr], y[tr]
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(ytr))
        tot = 0.0
        for i in range(0, len(order), args.batch):
            idx = order[i:i + args.batch]
            xb = torch.from_numpy(augment(Xtr[idx], rng, rot=not args.no_rot)).to(device)
            yb = torch.from_numpy(ytr[idx]).to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        val = report(predict(model, X[va], device), y[va], classes) if va.any() else {"정확도(%)": 0, "macro F1": 0}
        score = val["macro F1"]
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            print(f"epoch {ep:>3} loss {tot / len(ytr):.4f} · val 정확도 {val['정확도(%)']}% F1 {score} ({time.time() - t0:.0f}s)")

    model.load_state_dict(best_state)
    test = report(predict(model, X[te], device), y[te], classes)
    print("\n[test]", json.dumps({k: v for k, v in test.items() if "혼동" not in k}, ensure_ascii=False))
    print("혼동행렬(행=정답, 열=예측)", classes)
    for c, row in zip(classes, test["혼동행렬(행=정답, 열=예측)"]):
        print(f"  {c:<11}", row)

    # 저장 + ONNX (동적 배치)
    model.cpu().eval()
    cfg = {"classes": classes, "width": args.width, "win": int(X.shape[1]), "seg_config": json.loads(str(d["config"])),
           "mean": mean.tolist(), "std": std.tolist(), "conf_min": CONF_MIN, "rot_aug": not args.no_rot, "seed": args.seed}
    torch.save({"state_dict": model.state_dict(), "config": cfg}, out / "model.pt")
    onnx_path = out / "model.onnx"
    # opset 17 + GlobalAveragePool: 젯슨 TensorRT 8.6(JetPack 6.0)·10.x 둘 다 읽음.
    # 새 변환기(dynamo)는 opset 18 ReduceMean으로 내보내고 17로 못 낮춰서, 되면 예전 변환기(TorchScript)를 쓴다.
    # 감싼 모듈도 eval()로 — 학습 모드로 내보내면 내보낸 뒤 모델 전체가 학습 모드로 돌아감
    export_kw = dict(input_names=["x"], output_names=["prob"], dynamic_axes={"x": {0: "batch"}, "prob": {0: "batch"}},
                     opset_version=17)
    try:
        torch.onnx.export(WithSoftmax(model).eval(), (torch.zeros(1, X.shape[1], 6),), str(onnx_path), dynamo=False, **export_kw)
    except (TypeError, RuntimeError) as e:
        print("예전 ONNX 변환기를 못 써서 새 변환기로 내보냄 (opset이 18일 수 있음 — TensorRT 버전 확인):", type(e).__name__)
        torch.onnx.export(WithSoftmax(model).eval(), (torch.zeros(1, X.shape[1], 6),), str(onnx_path), **export_kw)
    model.eval()
    np.save(out / "calib_val.npy", X[va]); np.save(out / "test_x.npy", X[te]); np.save(out / "test_y.npy", y[te])

    onnx_check = None
    try:                                                       # ONNX가 PyTorch와 같은 답을 내는지
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        p_onnx = sess.run(None, {"x": X[te]})[0]
        p_torch = predict(model, X[te], "cpu")
        import onnx
        onnx_check = {"opset": [o.version for o in onnx.load(str(onnx_path)).opset_import],
                      "최대 확률 차이": float(np.abs(p_onnx - p_torch).max()),
                      "예측 일치(%)": float(round(100 * (p_onnx.argmax(1) == p_torch.argmax(1)).mean(), 2)),
                      "배치 1·8·32 실행": [list(sess.run(None, {"x": X[te][:b]})[0].shape) for b in (1, 8, 32) if len(X[te]) >= b]}
        print("ONNX 확인:", onnx_check)
    except ImportError:
        print("onnx·onnxruntime이 없어 ONNX 확인은 건너뜀 (pip install onnx onnxruntime)")

    metrics = {"test": test, "best_val_macro_f1": best, "split": {k: int(v.sum()) for k, v in
               (("train", tr), ("val", va), ("test", te))}, "flops": flops(model, X.shape[1]),
               "onnx_check": onnx_check, "args": vars(args), "device": device}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(classes), encoding="utf-8")
    print(f"\n저장: {out}  (model.onnx · model.pt · metrics.json · calib_val.npy · test_x/y.npy)")
    print("FLOPs:", metrics["flops"]["FLOPs/샘플"], "· 파라미터:", metrics["flops"]["파라미터 수"])


if __name__ == "__main__":
    main()
