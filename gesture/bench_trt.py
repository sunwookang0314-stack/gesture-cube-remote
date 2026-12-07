"""젯슨에서: TensorRT 정밀도·배치별 정확도와 지연 (문서 3.6, 9장). prep_trt.py가 만든 폴더만 있으면 된다.

사용 (전력 모드·클럭을 먼저 고정하고, LLM 서버는 꺼 둔다 — GPU를 같이 쓰면 숫자가 섞인다):
    sudo nvpmodel -q ; sudo jetson_clocks            # 지금 모드 기록, 클럭 고정 (반납 전 원래대로)
    python3 bench_trt.py trt_inputs --out trt_results
하는 일:
    1) 엔진 12개 빌드: fp32(TF32 끔) / fp16 / int8(Q/DQ) × 배치 1·8·32·128. 빌드 시간 기록
    2) 엔진마다 test 정확도, onnxruntime FP32 출력과의 차이(같은 클래스 비율·최대 차이)
    3) 엔진마다 지연: GPU 실행 중앙값(CUDA 이벤트), 왕복 중앙값(복사 포함), 처리량(창/초 = 배치 ÷ GPU 중앙값)
    4) 환경: TensorRT 버전, 기기 이름, nvpmodel 모드
    5) trtexec가 있으면 같은 엔진을 trtexec로 한 번 더 재서 GPU Compute Time 중앙값을 같이 적는다(교차 확인용, 실패해도 계속)
결과: trt_results/results.json(전부), results.csv(표), confusion_<정밀도>.csv, engines/
엔진은 만든 GPU·TensorRT 버전에서만 돈다 → 젯슨 결과는 젯슨에서 만든 엔진으로만 잰다.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import tensorrt as trt

from trt_run import TrtSession, build

PRECISIONS = ("fp32", "fp16", "int8")
BATCHES = (1, 8, 32, 128)


def sh(*cmd):
    try:
        r = subprocess.run(list(cmd), capture_output=True, text=True, timeout=60)
        return (r.stdout + r.stderr).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def env():
    model = Path("/proc/device-tree/model")
    return {"tensorrt": trt.__version__,
            "device": model.read_text(errors="ignore").strip("\x00\n") if model.exists() else sh("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
            "nvpmodel": sh("nvpmodel", "-q") if shutil.which("nvpmodel") else "", "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def trtexec_median(engine, batch):
    exe = shutil.which("trtexec") or ("/usr/src/tensorrt/bin/trtexec" if os.path.exists("/usr/src/tensorrt/bin/trtexec") else None)
    if not exe:
        return None
    out = sh(exe, f"--loadEngine={engine}", f"--shapes=imu:{batch}x150x6", "--warmUp=500", "--duration=5")
    m = re.search(r"GPU Compute Time:.*?median = ([0-9.]+) ms", out)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default="trt_results")
    ap.add_argument("--iters", type=int, default=300)
    a = ap.parse_args()
    src, out = Path(a.inputs), Path(a.out)
    (out / "engines").mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    X, y, ref = np.load(src / "test_X.npy"), np.load(src / "test_y.npy"), np.load(src / "ref_fp32.npy")
    n_cls = len(meta["classes"])
    rows, conf = [], {}
    info = {"env": env(), "meta": meta}
    print(json.dumps(info["env"], ensure_ascii=False))
    for prec in PRECISIONS:
        onnx = src / ("model_int8_qdq.onnx" if prec == "int8" else "model.onnx")
        for bs in BATCHES:
            eng = out / "engines" / f"{prec}_b{bs}.engine"
            t0 = time.time()
            build(onnx, prec, bs, eng)
            build_s = time.time() - t0
            sess = TrtSession(eng)
            logits = np.concatenate([sess.run(None, {"imu": X[i:i + bs]})[0] for i in range(0, len(X), bs)])
            pred = logits.argmax(1)
            gpu, e2e = sess.time(a.iters)
            row = {"precision": prec, "batch": bs, "acc": float((pred == y).mean()),
                   "same_class_as_fp32_ort": float((pred == ref.argmax(1)).mean()),
                   "max_abs_diff_vs_fp32_ort": float(np.abs(logits - ref).max()),
                   "gpu_ms_median": float(np.median(gpu)), "gpu_ms_p90": float(np.percentile(gpu, 90)),
                   "e2e_ms_median": float(np.median(e2e)), "windows_per_s": bs / float(np.median(gpu)) * 1000,
                   "trtexec_gpu_ms_median": trtexec_median(eng, bs), "build_s": round(build_s, 1),
                   "engine_kb": round(eng.stat().st_size / 1024, 1)}
            rows.append(row)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
            if bs == BATCHES[-1]:
                cm = np.zeros((n_cls, n_cls), int)
                np.add.at(cm, (y, pred), 1)
                conf[prec] = cm.tolist()
                with open(out / f"confusion_{prec}.csv", "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    w.writerow(["정답\\예측"] + meta["classes"])
                    w.writerows([[c] + r for c, r in zip(meta["classes"], cm.tolist())])
    info.update(rows=rows, confusion=conf)
    (out / "results.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n저장: {out}/results.json, results.csv, confusion_*.csv")


if __name__ == "__main__":
    main()
