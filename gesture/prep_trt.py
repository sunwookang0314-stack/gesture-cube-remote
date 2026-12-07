"""노트북에서: 젯슨 TensorRT 측정에 들고 갈 입력 묶음을 만든다 (문서 3.6).

사용: python prep_trt.py data/windows.npz out/model.onnx --out trt_inputs
만드는 것 (trt_inputs/):
    model.onnx            학습한 FP32 모델 (동적 배치) 그대로
    model_int8_qdq.onnx   INT8용. onnxruntime으로 Q/DQ 노드를 넣는다. 보정 데이터 = val 창(문서 3.6), 대칭 int8,
                          가중치는 채널별, Conv·Gemm만, bias는 float 그대로 → TensorRT가 읽는 Q/DQ 모양
    test_X.npy·test_y.npy test 창(split 2)과 정답
    ref_fp32.npy          onnxruntime FP32 출력 (젯슨 엔진 출력과 비교용)
    meta.json             클래스, 창 수, 파일 해시, onnxruntime 기준 정확도(FP32·Q/DQ)
젯슨에서는 bench_trt.py가 이 폴더만 읽는다. 양자화를 젯슨에서 하지 않으니 젯슨에 onnxruntime이 없어도 된다.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static


class ValReader(CalibrationDataReader):
    def __init__(self, X, bs=32):
        self.batches = iter([{"imu": X[i:i + bs]} for i in range(0, len(X), bs)])

    def get_next(self):
        return next(self.batches, None)


def run(path, X):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(None, {"imu": X[i:i + 256]})[0] for i in range(0, len(X), 256)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("onnx")
    ap.add_argument("--out", default="trt_inputs")
    a = ap.parse_args()
    d = np.load(a.npz)
    X, y, sp = d["X"].astype(np.float32), d["y"], d["split"]
    Xva, Xte, yte = X[sp == 1], X[sp == 2], y[sp == 2]
    if len(Xva) == 0 or len(Xte) == 0:
        raise SystemExit("val 또는 test 창이 0개다 (dataset.py 결과 확인)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.onnx, out / "model.onnx")
    quantize_static(str(out / "model.onnx"), str(out / "model_int8_qdq.onnx"), ValReader(Xva),
                    quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv", "Gemm"], per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True, "QuantizeBias": False})
    np.save(out / "test_X.npy", Xte)
    np.save(out / "test_y.npy", yte)
    ref = run(out / "model.onnx", Xte)
    q = run(out / "model_int8_qdq.onnx", Xte)
    np.save(out / "ref_fp32.npy", ref)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]   # noqa: E731
    meta = {"classes": [str(c) for c in d["classes"]], "n_test": int(len(yte)), "n_calib_val": int(len(Xva)),
            "npz_sha256": sha(a.npz), "onnx_sha256": sha(out / "model.onnx"), "qdq_sha256": sha(out / "model_int8_qdq.onnx"),
            "ort_acc_fp32": float((ref.argmax(1) == yte).mean()), "ort_acc_int8_qdq": float((q.argmax(1) == yte).mean()),
            "ort_argmax_same_fp32_vs_qdq": float((ref.argmax(1) == q.argmax(1)).mean())}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
