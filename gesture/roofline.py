"""Roofline 준비 (문서 3.6). 모델 연산량(FLOPs)·메모리 이동량을 ONNX에서 세고, 젯슨 측정과 Orin Nano 한계값을 합친다.

사용:
    python roofline.py trt_inputs/model.onnx                                   # 연산량·이동량만 (젯슨 없이)
    python roofline.py trt_inputs/model.onnx --bench trt_results/results.json --peaks orin_peaks.json --plot roofline.png
FLOPs (창 하나): Conv = 2 × (Cin/group × 커널) × 출력 원소 수, Gemm = 2 × 가중치 수 × 행 수 (곱하기+더하기를 2로 셈).
    ReLU·MaxPool·평균·곱하기는 출력 원소 수만큼 (전체의 1% 안팎).
이동량(바이트)은 두 기준을 같이 낸다 (실제 값은 둘 사이)
    최소 = 입력 + 출력 + 가중치 (층 사이 값이 칩 안에 머문다고 볼 때)
    최대 = 층마다 입력을 읽고 출력을 쓴 합 + 가중치 (층을 하나도 안 합칠 때)
    원소 크기: fp32 4, fp16 2, int8 1바이트. 엔진 입출력은 정밀도와 상관없이 fp32다.
산술 강도 = FLOPs ÷ 바이트, 한계 성능 = min(최대 연산 성능, 산술 강도 × 대역폭).
측정 성능 = 배치 FLOPs ÷ GPU 중앙값 시간. 두 한계선보다 한참 아래면 커널 실행 같은 고정 비용이 지배한다고 해석한다(문서 3.6).
orin_peaks.json = Orin Nano Super MAXN_SUPER 공식 값(대역폭·FP16·INT8 Dense)과 FP32 계산값, 출처는 파일 안. 비어 있으면 표만 낸다.
"""
import argparse
import json
from math import prod

import onnx
from onnx import numpy_helper, shape_inference

ESIZE = {"fp32": 4, "fp16": 2, "int8": 1}


def count(onnx_path):
    m = onnx.load(onnx_path)
    d0 = m.graph.input[0].type.tensor_type.shape.dim[0]
    d0.Clear()
    d0.dim_value = 1                                       # 창 하나 기준으로 모양을 푼다
    m = shape_inference.infer_shapes(m)
    shape = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
             for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    flops, act, layers = 0, 0, []
    for n in m.graph.node:
        out = prod(shape[n.output[0]])
        if n.op_type == "Conv":
            w = init[n.input[1]].shape                     # (Cout, Cin/group, 커널)
            f = 2 * prod(w[1:]) * out
        elif n.op_type == "Gemm":
            f = 2 * init[n.input[1]].size * (out // shape[n.output[0]][-1])
        else:
            f = out
        a = sum(prod(shape[i]) for i in n.input if i in shape) + out
        flops, act = flops + f, act + a
        layers.append({"op": n.op_type, "out": shape[n.output[0]], "flops": f, "act_elems": a})
    params = sum(v.size for v in init.values() if v.ndim > 0)
    io = prod(shape[m.graph.input[0].name]) + prod(shape[m.graph.output[0].name])
    return {"flops_per_window": flops, "params": params, "io_elems_per_window": io, "act_elems_per_window": act,
            "layers": layers}


def traffic(c, prec, batch):
    e = ESIZE[prec]
    lo = batch * c["io_elems_per_window"] * 4 + c["params"] * e
    hi = batch * (c["act_elems_per_window"] * e + c["io_elems_per_window"] * (4 - e)) + c["params"] * e
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--bench")
    ap.add_argument("--peaks")
    ap.add_argument("--plot")
    a = ap.parse_args()
    c = count(a.onnx)
    print(f"창 하나: {c['flops_per_window'] / 1e6:.3f} MFLOPs, 가중치 {c['params']:,}개, 입출력 원소 {c['io_elems_per_window']}")
    for L in c["layers"]:
        print(f"  {L['op']:10s} 출력 {str(L['out']):14s} {L['flops']:>10,} FLOPs")
    bench = json.load(open(a.bench, encoding="utf-8"))["rows"] if a.bench else []
    peaks = json.load(open(a.peaks, encoding="utf-8")) if a.peaks else None
    if peaks and (not peaks.get("bandwidth_GBps") or None in peaks.get("peak_GFLOPS", {}).values()):
        print(f"\n{a.peaks}가 아직 비어 있다 → 한계 성능 없이 표만 낸다")
        peaks = None
    rows = []
    print("\n정밀도 배치  GFLOP  산술 강도(이동 최대 기준 ~ 최소 기준)  측정 GFLOPS  한계 GFLOPS(같은 순서)")
    for prec in ESIZE:
        for bs in (1, 8, 32, 128):
            f = c["flops_per_window"] * bs
            lo, hi = traffic(c, prec, bs)
            m = next((r for r in bench if r["precision"] == prec and r["batch"] == bs), None)
            meas = f / (m["gpu_ms_median"] / 1000) / 1e9 if m else None
            roof = (min(peaks["peak_GFLOPS"][prec], f / lo * peaks["bandwidth_GBps"]),
                    min(peaks["peak_GFLOPS"][prec], f / hi * peaks["bandwidth_GBps"])) if peaks else None
            rows.append({"precision": prec, "batch": bs, "gflop": f / 1e9, "ai_min_traffic": f / lo, "ai_max_traffic": f / hi,
                         "measured_gflops": meas, "roof_gflops": roof})
            print(f"{prec:6s}{bs:>5d}{f / 1e9:>9.4f}{f / hi:>11.1f} ~ {f / lo:<10.1f}"
                  f"{meas if meas is None else round(meas, 2)!s:>13s}{'' if roof is None else f'{roof[1]:.0f}~{roof[0]:.0f}':>14s}")
    if a.plot and peaks:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        have = {f.name for f in font_manager.fontManager.ttflist}            # 한글 글꼴 (노트북은 맑은 고딕)
        plt.rcParams["font.family"] = next((f for f in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "AppleGothic")
                                            if f in have), "DejaVu Sans")
        plt.rcParams["axes.unicode_minus"] = False
        import numpy as np
        fig, ax = plt.subplots(figsize=(7, 5))
        xs = np.logspace(0, 4, 200)
        colors = {"fp32": "tab:blue", "fp16": "tab:orange", "int8": "tab:green"}
        for prec in ESIZE:
            ax.plot(xs, np.minimum(peaks["peak_GFLOPS"][prec], xs * peaks["bandwidth_GBps"]), color=colors[prec],
                    label=f"{prec} 한계")
            pts = [r for r in rows if r["precision"] == prec and r["measured_gflops"]]
            ax.hlines([r["measured_gflops"] for r in pts], [r["ai_max_traffic"] for r in pts],
                      [r["ai_min_traffic"] for r in pts], color=colors[prec], linewidth=2)   # 실제 강도는 이 사이
            ax.scatter([r["ai_max_traffic"] for r in pts], [r["measured_gflops"] for r in pts], color=colors[prec], marker="o")
            for r in pts:
                ax.annotate(str(r["batch"]), (r["ai_max_traffic"], r["measured_gflops"]), fontsize=8)
        ax.set(xscale="log", yscale="log", xlabel="산술 강도 (FLOPs/바이트). 점 = 이동 최대 기준, 선 끝 = 최소 기준", ylabel="GFLOPS",
               title=f"Roofline ({peaks.get('power_mode')})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
        print(f"그림: {a.plot}")
    return rows


if __name__ == "__main__":
    main()
