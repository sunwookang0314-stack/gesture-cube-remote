"""TensorRT 엔진 만들기·돌리기 (젯슨·Kaggle 공용, 문서 3.6).

pycuda 없이 ctypes로 CUDA 런타임(libcudart)을 부른다 → 젯슨에 tensorrt 파이썬 모듈만 있으면 패키지를 더 안 깐다.

build(onnx, precision, batch, out)  엔진 파일 하나. 배치 크기마다 따로 만든다(최적화 프로필 min=opt=max=batch).
    fp32 : TF32 끔 (Orin은 Ampere라 그대로 두면 FP32 엔진 안에서 TF32가 켜질 수 있다)
    fp16 : FP16 허용 (TF32 끔)
    int8 : prep_trt.py가 만든 Q/DQ ONNX를 strongly typed로 빌드. TensorRT 10부터 보정기(implicit) 방식은
           권장 경로가 아니고 Q/DQ(explicit)가 공식 경로다. 정밀도 플래그는 주지 않는다(Q/DQ가 정한다)
TrtSession(engine).run(None, {"imu": x}) → [logits]
    onnxruntime InferenceSession.run과 같은 모양이라 realtime.py가 그대로 쓴다. x가 엔진 배치보다 작으면 0으로 채워 돌린다.
"""
import ctypes
import glob
import os
import site
import time

import numpy as np
import tensorrt as trt

LOGGER = trt.Logger(trt.Logger.WARNING)
H2D, D2H = 1, 2


def _load_cudart():
    cands = ["libcudart.so", "libcudart.so.12"]
    for d in ["/usr/local/cuda/lib64", "/usr/local/cuda/targets/aarch64-linux/lib"] + site.getsitepackages():
        cands += sorted(glob.glob(os.path.join(d, "libcudart.so*"))) + sorted(
            glob.glob(os.path.join(d, "nvidia", "cuda_runtime", "lib", "libcudart.so*")))
    for c in cands:
        try:
            return ctypes.CDLL(c)
        except OSError:
            pass
    raise OSError("libcudart를 못 찾았다 (젯슨: /usr/local/cuda/lib64 확인)")


class Cuda:
    def __init__(self):
        self.lib = _load_cudart()
        for f in ("cudaMalloc", "cudaFree", "cudaMemcpyAsync", "cudaStreamCreate", "cudaStreamSynchronize",
                  "cudaEventCreate", "cudaEventRecord", "cudaEventSynchronize", "cudaEventElapsedTime"):
            getattr(self.lib, f).restype = ctypes.c_int

    def _ok(self, rc, what):
        if rc:
            raise RuntimeError(f"{what} 실패 (cudaError {rc})")

    def malloc(self, n):
        p = ctypes.c_void_p()
        self._ok(self.lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)), "cudaMalloc")
        return p.value

    def free(self, p):
        self.lib.cudaFree(ctypes.c_void_p(p))

    def copy(self, dst, src, n, kind, stream):
        self._ok(self.lib.cudaMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(src), ctypes.c_size_t(n),
                                          ctypes.c_int(kind), ctypes.c_void_p(stream)), "cudaMemcpyAsync")

    def stream(self):
        s = ctypes.c_void_p()
        self._ok(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return s.value

    def sync(self, stream):
        self._ok(self.lib.cudaStreamSynchronize(ctypes.c_void_p(stream)), "cudaStreamSynchronize")

    def event(self):
        e = ctypes.c_void_p()
        self._ok(self.lib.cudaEventCreate(ctypes.byref(e)), "cudaEventCreate")
        return e.value

    def record(self, e, stream):
        self._ok(self.lib.cudaEventRecord(ctypes.c_void_p(e), ctypes.c_void_p(stream)), "cudaEventRecord")

    def elapsed_ms(self, a, b):
        self._ok(self.lib.cudaEventSynchronize(ctypes.c_void_p(b)), "cudaEventSynchronize")
        f = ctypes.c_float()
        self._ok(self.lib.cudaEventElapsedTime(ctypes.byref(f), ctypes.c_void_p(a), ctypes.c_void_p(b)),
                 "cudaEventElapsedTime")
        return f.value


def build(onnx_path, precision, batch, out_path=None):
    """엔진 바이트를 돌려주고 out_path가 있으면 저장한다."""
    builder = trt.Builder(LOGGER)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if precision == "int8" else 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, LOGGER)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("ONNX 읽기 실패: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    if precision != "int8":
        config.clear_flag(trt.BuilderFlag.TF32)
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    shape = (batch,) + tuple(network.get_input(0).shape)[1:]
    profile = builder.create_optimization_profile()
    profile.set_shape(network.get_input(0).name, shape, shape, shape)
    config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"엔진 빌드 실패: {precision} 배치 {batch}")
    blob = bytes(blob)
    if out_path:
        with open(out_path, "wb") as f:
            f.write(blob)
    return blob


class TrtSession:
    def __init__(self, engine):
        self.cuda = Cuda()
        if not isinstance(engine, (bytes, bytearray)):
            with open(engine, "rb") as f:
                engine = f.read()
        self.engine = trt.Runtime(LOGGER).deserialize_cuda_engine(engine)
        if self.engine is None:
            raise RuntimeError("엔진 읽기 실패 (다른 GPU·TensorRT 버전에서 만든 엔진은 못 쓴다)")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.in_shape = tuple(self.engine.get_tensor_profile_shape(self.inp, 0)[2])
        self.batch = self.in_shape[0]
        self.ctx.set_input_shape(self.inp, self.in_shape)
        self.out_shape = tuple(self.ctx.get_tensor_shape(self.out))
        self.h_in = np.zeros(self.in_shape, trt.nptype(self.engine.get_tensor_dtype(self.inp)))
        self.h_out = np.zeros(self.out_shape, trt.nptype(self.engine.get_tensor_dtype(self.out)))
        self.d_in, self.d_out = self.cuda.malloc(self.h_in.nbytes), self.cuda.malloc(self.h_out.nbytes)
        self.ctx.set_tensor_address(self.inp, self.d_in)
        self.ctx.set_tensor_address(self.out, self.d_out)
        self.stream = self.cuda.stream()

    def _exec(self):
        if not self.ctx.execute_async_v3(self.stream):
            raise RuntimeError("execute_async_v3 실패")

    def run(self, _names, feed):
        x = np.asarray(next(iter(feed.values())), self.h_in.dtype)
        n = len(x)
        if n > self.batch:
            raise ValueError(f"엔진 배치 {self.batch}보다 큰 입력 {n}")
        self.h_in[:n] = x
        self.h_in[n:] = 0
        self.cuda.copy(self.d_in, self.h_in.ctypes.data, self.h_in.nbytes, H2D, self.stream)
        self._exec()
        self.cuda.copy(self.h_out.ctypes.data, self.d_out, self.h_out.nbytes, D2H, self.stream)
        self.cuda.sync(self.stream)
        return [self.h_out[:n].copy()]

    def time(self, iters=300, warmup=50):
        """(GPU 실행 ms 목록, 왕복 ms 목록). GPU = CUDA 이벤트로 잰 execute만, 왕복 = 복사·실행·복사·동기화 전체."""
        start, end = self.cuda.event(), self.cuda.event()
        for _ in range(warmup):
            self.run(None, {"x": self.h_in})
        gpu, e2e = [], []
        for _ in range(iters):
            self.cuda.record(start, self.stream)
            self._exec()
            self.cuda.record(end, self.stream)
            gpu.append(self.cuda.elapsed_ms(start, end))
        for _ in range(iters):
            t0 = time.perf_counter()
            self.run(None, {"x": self.h_in})
            e2e.append((time.perf_counter() - t0) * 1000)
        return gpu, e2e
