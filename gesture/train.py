"""1D CNN 학습 → test 혼동행렬 → ONNX(동적 배치) → onnxruntime과 출력 비교 (문서 3.6).

사용: python train.py data/windows.npz --out out            (기본 구조 invlag. --variant base = 12/9 이전 구조)
입력은 원시 int16 값을 float로 바꾼 [배치, 150, 6] 그대로다. 단위 맞추기(÷4096, ÷32.8)는 모델 안에서 한다
→ 젯슨 실행 코드·TensorRT·INT8 보정이 모두 같은 입력을 받는다.
늘리기: 정육면체 회전 24가지를 무작위로 적용 (문서 3.2 '축 부호 뒤집기'). 축 하나만 뒤집으면 거울상이라
자이로 회전 방향이 실제로 나올 수 없는 값이 되므로, 행렬식 +1인 부호·순서 바꾸기만 쓴다.
이 늘리기가 '다른 면이 위'와 같아지려면 센서가 큐브 한가운데에 면과 평행하게 붙어 있어야 한다
(중심에서 3cm 떨어지면 뒤집기 회전의 원심 가속도만 약 0.5g가 어긋난다). 안 찍은 면 하나를 test 전용으로 찍어 확인한다.
클래스 불균형: idle은 누른 구간의 창을 다 써서 다른 동작보다 몇 배 많다 → 손실에 클래스 빈도 역수 가중치를 주고,
정확도는 클래스별 재현율 평균(균형 정확도)으로 본다. 모델은 마지막 epoch을 쓴다(val 100개 안팎에서 최고 epoch을
고르면 잡음을 고르게 된다. 학습률이 cosine으로 0까지 내려가서 마지막 epoch이 안정적이다).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from imu import ACC_LSB, CLASSES, GYR_LSB, WIN
from realtime import CONF_MIN

NPZ_KEYS = {"X", "y", "split", "src", "start", "classes"}      # dataset.py가 쓰는 칸
ROT24 = np.array([np.diag(s)[list(p)] for p in itertools.permutations(range(3))
                  for s in itertools.product([1, -1], repeat=3) if np.linalg.det(np.diag(s)[list(p)]) > 0],
                 dtype=np.float32)
HP = 9                      # invlag: |a| 고역 통과용 국소 평균 길이(샘플). 충격(2~3샘플)보다 길고 되튐 간격(약 10샘플)보다 짧게
LAGS = list(range(3, 41))   # invlag: 충격 간격 0.03~0.40초. 되튐(약 0.1초)과 두 번 두드리기 둘째 충격(약 0.22초)을 다 덮음
EPS = 0.05 ** 2             # g^2. 정지 잡음(약 0.01 g)이 간격 점수를 키우지 않게 (감지 문턱 0.25 g보다 훨씬 작게)
VARIANTS = ("base", "invlag")


class Net(nn.Module):
    """Conv1D 3층 + 전역 평균 풀링 + FC. 마지막 층은 dilation 4 → 한 특징이 보는 길이 0.5초
    (dilation 없으면 0.26초라 0.3초 간격의 두 번 두드리기를 한 특징이 같이 못 본다).
    variant="invlag" (12/9 실데이터에서 tap↔double_tap 혼동 때문에 추가. 모두 forward 안에서 계산 → 입력은 원시 [B,150,6] 그대로):
      - 회전에 안 변하는 채널 3개를 더함: |a|-1 (g), |a| 고역 통과(|a| - 국소 평균 HP샘플), |gyro|/250
      - |a| 고역 통과의 절댓값 e(t)로 간격 L(LAGS)마다 max_t e(t)e(t+L) / (max e² + EPS) 를 FC 앞에 붙임
        → 되튐(0.05~0.13초)과 둘째 두드림(0.18~0.30초)을 간격으로 가른다. base는 '세게 치면 double'을 배웠다.
    variant="base"는 12/9 이전 구조 그대로 (b2_audio.Fusion이 이걸 상속해 쓴다)."""

    def __init__(self, n_cls=len(CLASSES), variant="base"):
        super().__init__()
        assert variant in VARIANTS, variant
        self.variant = variant
        self.inv = self.lag = variant == "invlag"
        scale = [1 / ACC_LSB] * 3 + [1 / GYR_LSB / 250] * 3      # 가속도 g, 자이로 (°/s)/250 → 둘 다 대략 ±4
        self.register_buffer("scale", torch.tensor(scale).view(1, 6, 1))
        if self.inv:                                             # base는 버퍼를 안 만든다 → 12/9 이전 model.pt가 그대로 열린다
            self.register_buffer("box", torch.ones(1, 1, HP) / HP)
            cnt = F.conv1d(torch.ones(1, 1, WIN), torch.ones(1, 1, HP), padding=HP // 2)
            self.register_buffer("inv_cnt", HP / cnt)            # 창 끝에서는 있는 샘플만 평균 (Conv+Mul만 써서 TensorRT 그대로)

        def block(i, o, k, d=1):
            return [nn.Conv1d(i, o, k, padding=d * (k // 2), dilation=d), nn.BatchNorm1d(o), nn.ReLU()]
        self.features = nn.Sequential(*block(6 + 3 * self.inv, 32, 7), nn.MaxPool1d(2), *block(32, 64, 5),
                                      nn.MaxPool1d(2), *block(64, 64, 3, d=4))
        self.head = nn.Linear(64 + len(LAGS) * self.lag, n_cls)

    def forward(self, x):                      # x: [B, 150, 6] 원시값(float)
        x = x.transpose(1, 2) * self.scale
        if self.inv or self.lag:
            a, g = x[:, :3], x[:, 3:]
            am = torch.sqrt((a * a).sum(1, keepdim=True) + 1e-6)          # [B,1,T] g
            hp = am - F.conv1d(am, self.box, padding=HP // 2) * self.inv_cnt
        if self.inv:
            gm = torch.sqrt((g * g).sum(1, keepdim=True) + 1e-6)
            x = torch.cat([x, am - 1, hp, gm], 1)
        h = self.features(x).mean(-1)
        if self.lag:
            e = hp.abs()[:, 0]                                          # [B,T]
            den = e.amax(1, keepdim=True) ** 2 + EPS
            r = torch.stack([(e[:, :-L] * e[:, L:]).amax(1) for L in LAGS], 1) / den
            h = torch.cat([h, r], 1)
        return self.head(h)


def rotate(x, mats):
    """x [B,150,6], mats [B,3,3] → 가속도·자이로에 같은 회전."""
    return torch.cat([x[..., :3] @ mats.transpose(1, 2), x[..., 3:] @ mats.transpose(1, 2)], -1)


@torch.no_grad()
def predict(model, X, bs=256):
    model.eval()
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


def confusion(y, p, n=len(CLASSES)):
    m = np.zeros((n, n), int)
    np.add.at(m, (y, p), 1)
    return m


def balanced(cm):
    """클래스별 재현율 평균 (그 묶음에 있는 클래스만)."""
    have = cm.sum(1) > 0
    return float((np.diag(cm)[have] / cm.sum(1)[have]).mean())


def shared_samples(src, start, sp):
    """train 창 중 같은 파일의 val·test 창과 원시 샘플을 나눠 쓰는 창 수. dataset.split이 빼므로 0이어야 한다."""
    bad = 0
    for f in set(src[sp == 0].tolist()):
        a, b = start[(src == f) & (sp == 0)], start[(src == f) & (sp > 0)]
        if len(b):
            bad += int((np.abs(a[:, None] - b[None]) < WIN).any(1).sum())
    return bad


def train(X, y, sp, epochs, seed, variant="base"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(variant=variant)
    opt = torch.optim.Adam(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xtr, ytr = X[sp == 0], y[sp == 0]
    Xva, yva = X[sp == 1], y[sp == 1]
    cnt = np.bincount(ytr.numpy(), minlength=len(CLASSES))
    weight = torch.tensor(cnt.sum() / (len(CLASSES) * np.maximum(cnt, 1)), dtype=torch.float32)
    print("train 클래스 수:", dict(zip(CLASSES, cnt.tolist())), "→ 손실 가중치", [round(float(w), 2) for w in weight])
    rots = torch.tensor(ROT24)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            xb = rotate(Xtr[b], rots[torch.tensor(rng.integers(0, 24, len(b)))])
            loss = F.cross_entropy(model(xb), ytr[b], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 10 == 0 or ep + 1 == epochs:
            va = balanced(confusion(yva.numpy(), predict(model, Xva).argmax(1).numpy()))
            print(f"epoch {ep + 1}: loss {loss.item():.3f}  val 균형 정확도 {va:.3f}")
    return model, va


def export_onnx(model, path):
    model.eval()
    torch.onnx.export(model, (torch.zeros(1, WIN, 6),), str(path), input_names=["imu"], output_names=["logits"],
                      dynamic_axes={"imu": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)


def check_onnx(model, path, X):
    """onnxruntime 출력이 PyTorch와 같은지, 배치 1·8·32·128 모두 (동적 배치 확인)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out, worst = {}, 0.0
    for bs in (1, 8, 32, 128):
        n = -(-len(X) // bs) * bs
        xs = np.resize(X.numpy(), (n, WIN, 6))          # 배치 크기로 나누어떨어지게 앞에서부터 반복해 채움
        ref = predict(model, torch.tensor(xs)).numpy()
        got = np.concatenate([sess.run(None, {"imu": xs[i:i + bs]})[0] for i in range(0, n, bs)])
        worst = max(worst, float(np.abs(got - ref).max()))
        out[bs] = bool((got.argmax(1) == ref.argmax(1)).all())
    return {"max_abs_diff": worst, "argmax_same": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", default="out")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="invlag", choices=VARIANTS, help="모델 구조 (Net 설명 참고)")
    a = ap.parse_args()
    d = np.load(a.npz)
    if NPZ_KEYS - set(d.files):
        raise SystemExit(f"{a.npz}에 {sorted(NPZ_KEYS - set(d.files))} 칸이 없다. dataset.py가 만든 파일이 아니다"
                         f"(예전 segment.py 결과 등) → python dataset.py data/raw --out {a.npz} 로 다시 만든다")
    assert list(d["classes"]) == CLASSES, "npz의 동작 목록이 imu.CLASSES와 다르다"
    X, y, sp = torch.tensor(d["X"], dtype=torch.float32), torch.tensor(d["y"]), d["split"]
    bad = shared_samples(d["src"], d["start"], sp)
    if bad:
        raise SystemExit(f"train 창 {bad}개가 val·test 창과 원시 샘플을 같이 쓴다 → dataset.py로 다시 만든다")
    print(f"train {int((sp == 0).sum())} / val {int((sp == 1).sum())} / test {int((sp == 2).sum())}")
    empty = [k for j, k in enumerate(("train", "val", "test")) if not (sp == j).any()]
    if empty:
        raise SystemExit(f"{empty} 창이 0개다 → dataset.py 경고를 보고 누름 4번 이상인 파일을 더 찍는다")
    missing = {k: [c for i, c in enumerate(CLASSES) if not (d["y"][sp == j] == i).any()]
               for j, k in ((1, "val"), (2, "test"))}
    for k, cs in missing.items():
        if cs:
            print(f"경고: {k}에 창이 없는 동작 {cs} → 그 동작은 {k}에서 평가 안 됨 (dataset.py 경고의 사람·동작을 더 찍는다)")
    model, val_bal = train(X, y, torch.tensor(sp), a.epochs, a.seed, a.variant)

    Xte, yte = X[sp == 2], y[sp == 2].numpy()
    prob = torch.softmax(predict(model, Xte), 1).numpy()
    pte = prob.argmax(1)
    cm = confusion(yte, pte)
    rot = torch.tensor(ROT24)[torch.tensor(np.random.default_rng(1).integers(0, 24, len(Xte)))]
    acc_rot = float((predict(model, rotate(Xte, rot)).argmax(1).numpy() == yte).mean())
    recall = {c: round(float(cm[i, i] / cm[i].sum()), 3) if cm[i].sum() else None for i, c in enumerate(CLASSES)}
    idle = yte == CLASSES.index("idle")         # idle 창을 동작으로, conf 0.6 이상으로 읽은 비율 = 시연 오작동 (P1 거르기 뒤)
    false_trig = float(((pte[idle] != CLASSES.index("idle")) & (prob[idle].max(1) >= CONF_MIN)).mean()) if idle.any() else None
    print(f"\nval 균형 정확도 {val_bal:.3f} / test 정확도 {(pte == yte).mean():.3f} · 균형 {balanced(cm):.3f}"
          f" / test를 무작위로 돌려 넣었을 때 {acc_rot:.3f}")
    print(f"idle 오작동(conf {CONF_MIN} 이상으로 동작이라 읽음): "
          + (f"{false_trig:.3f} (idle {int(idle.sum())}창)" if idle.any() else "test에 idle이 없어 평가 불가"))
    print("혼동행렬 (행=정답, 열=예측):", " ".join(f"{c[:6]:>6}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"  {c:>10} " + " ".join(f"{v:6d}" for v in cm[i]))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    export_onnx(model, out / "model.onnx")
    chk = check_onnx(model, out / "model.onnx", Xte)
    print("ONNX 확인:", chk)
    np.savez_compressed(out / "eval_sets.npz", X_val=X[sp == 1].numpy(), y_val=y[sp == 1].numpy(),
                        X_test=Xte.numpy(), y_test=yte)          # INT8 보정(val)·정밀도별 정확도(test)용
    json.dump({"classes": CLASSES, "input": "imu [batch,150,6] float32 = MPU6050 원시 int16 값", "output": "logits",
               "variant": a.variant, "epochs": a.epochs, "seed": a.seed, "val_balanced_acc": val_bal, "test_acc": float((pte == yte).mean()),
               "test_balanced_acc": balanced(cm),
               "test_acc_rotated": acc_rot, "test_recall": recall, "idle_false_trigger": false_trig,
               "missing": missing, "confusion": cm.tolist(), "onnx_check": chk,
               "params": sum(p.numel() for p in model.parameters())},
              open(out / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"저장: {out}/model.pt, model.onnx, eval_sets.npz, metrics.json")


if __name__ == "__main__":
    main()
