"""실시간 동작 인식 (덩어리 4). 메인 루프가 Serial D줄을 하나씩 넣으면 창이 찰 때마다 분류 결과를 돌려준다.

학습 창을 자를 때와 같은 Segmenter(segment.py)를 쓴다 → 시연 때 창 위치가 학습(폰 녹화 경로)과 같다.
쿨다운 1.5초(4.4-A P2 앞부분)는 여기서 건다: idle이 아니고 conf가 CONF_MIN 이상일 때만.
쿨다운은 인식한 때부터 실제 시간(time.monotonic)으로 잰다. 샘플 수로 세면 LLM을 기다리는 동안 IMU가 안 들어올 때
쿨다운이 그만큼 늘어난다(PR #9 찬희 리뷰). 수집 파일을 빠르게 다시 넣어 볼 때는 replay=True로 샘플 수(100개 = 1초)로
세서 학습 창 자르기(segment.cut_windows)와 같은 자리가 나오게 한다.
LLM 응답·ACK를 기다리는 동안(P2 뒷부분)은 메인 루프가 paused=True로 둔다. 그동안 끝난 창은 버린다.
paused=False로 풀면 멈춤만 풀린다. 인식 뒤 1.5초가 이미 지났으면 바로 다음 동작을 받는다.
idle과 conf 미달 결과도 그대로 돌려준다. 거르기(P1)와 로그(P9)는 메인 루프가 한다.

사용:
    rec = GestureRecognizer()                    # 모델 경로를 안 주면 DEFAULT_MODELS에서 먼저 있는 것 (젯슨 엔진 → 노트북 ONNX)
    ev = rec.push([ax, ay, az, gx, gy, gz])      # D줄 원시값 6개 (100Hz)
    # ev = None 또는 {"gesture": "flip", "conf": 0.93, "t": 1733420000.12, "i": 1234, "infer_ms": 0.8}
다른 폴더(hub/main.py 등)에서 import해도 되게 이 폴더를 sys.path에 넣는다 (imu·segment·trt_run을 그냥 import한다).

메인 루프가 지킬 것
- push는 샘플이 들어오는 대로 부른다(Serial 읽기 스레드에서). LLM을 기다리는 동안 Serial을 안 읽으면 쌓인 샘플이
  paused=False 뒤에 한꺼번에 들어가서, 기다리는 동안 한 동작이 풀리자마자 인식된다(LLM이 두 번 불림).
  한 스레드로 짤 거면 paused=False 직전에 ser.reset_input_buffer()로 쌓인 걸 버린다.
- 다이얼 모드(3.4) 동안은 paused=True. 인식 결과는 감지 뒤 1.25~1.5초에 나오고 rotate 뒤 쿨다운도 걸려서
  '두드리면 다이얼 끝'을 이 결과로는 못 잡는다(검수 실측). 끝나면 paused=False 하고 바로 hold()를 부른다.
- conf는 float 그대로 ctx에 넣는다(cube_tools.user_content가 json으로 쓴다). "0.60" 같은 문자열로 바꾸면 학습과 달라진다.

t는 감지한 샘플(움직임이 기준을 처음 넘은 샘플)의 시각이다(time.time()과 같은 epoch 초). 결과는 창이 다 찬 뒤
(감지 뒤 약 1.24초) 나오므로 지금 시각에서 그만큼을 되짚어 계산한다. 메인 루프가 time.time() - t로 재면
'동작 → 반응' 전체(창 기다림 + 추론 + LLM + ACK)가 된다(9장). i는 감지한 샘플 번호(시작 뒤 받은 샘플 수 기준)다.
conf는 소수 둘째 자리에서 버리고 0.99를 넘지 않게 한다. LLM 학습 데이터가 0.6~0.99 두 자리였고,
버려야 '0.6 미만 = 인식 안 됨'이 확률과 정확히 맞는다(반올림이면 0.595가 0.6으로 통과).
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from imu import CLASSES, FS  # noqa: E402
from segment import COOLDOWN, Segmenter  # noqa: E402

CONF_MIN = 0.6       # 이보다 낮으면 인식 안 된 것으로 본다 (P1, 문서 3.3). 메인 루프도 이 값을 import해서 쓴다
DEFAULT_MODELS = [HERE / "trt_results" / "engines" / "fp16_b1.engine",   # 젯슨: 레포 gesture 폴더에서 bench_trt.py를 돌렸을 때
                  Path.home() / "jetson_kit" / "gesture" / "trt_results" / "engines" / "fp16_b1.engine",   # 젯슨: jetson_kit/gesture에서 돌렸을 때 (jetson/README)
                  HERE / "out" / "model.onnx"]                           # 노트북: gesture 폴더에서 train.py --out out


class GestureRecognizer:
    def __init__(self, model_path=None, replay=False):
        """model_path가 .engine이면 TensorRT(젯슨, bench_trt.py가 만든 배치 1 엔진), .onnx면 onnxruntime(노트북).
        replay=True: 쿨다운을 받은 샘플 수로 센다 (파일을 실제 속도보다 빠르게 넣을 때)."""
        self.replay = replay
        self.cool_until = None                    # 쿨다운이 끝나는 시각 (_now 기준), 없으면 None
        if model_path is None:
            model_path = next((p for p in DEFAULT_MODELS if p.exists()), None)
            if model_path is None:
                raise FileNotFoundError("동작 모델이 없다: " + " / ".join(map(str, DEFAULT_MODELS)))
        self.model_path = Path(model_path)            # 허브 --check가 어떤 모델을 열었는지 보여 줌
        if str(model_path).endswith((".engine", ".plan")):
            from trt_run import TrtSession
            self.sess = TrtSession(model_path)
        else:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.sess.run(None, {"imu": np.zeros((1, 150, 6), np.float32)})   # 첫 추론만 느림(노트북 69ms → 이후 0.1ms)
        self.seg = Segmenter()

    @property
    def paused(self):
        return self.seg.paused

    @paused.setter
    def paused(self, value):
        self.seg.paused = bool(value)

    def _now(self):
        return self.seg.n / FS if self.replay else time.monotonic()

    def hold(self):
        """지금부터 1.5초 동안 감지 안 함 (인식했을 때, 다이얼이 끝났을 때 메인 루프가 부른다)."""
        self.cool_until = self._now() + COOLDOWN / FS

    def push(self, sample):
        s = np.asarray(sample, np.int16)
        if s.shape != (6,):                       # 포트를 연 직후·버퍼를 비운 직후 잘린 줄. 넣으면 창이 영영 안 찬다
            return None
        if self.cool_until is not None and self._now() >= self.cool_until - 1e-6:
            self.cool_until = None
        self.seg.resume = 2 ** 62 if self.cool_until is not None else 0   # 쿨다운은 Segmenter의 샘플 수 대신 이 시각으로
        w = self.seg.push(s)
        if w is None or self.paused:
            return None
        trig, _, win = w
        t_trig = time.time() - (self.seg.n - 1 - trig) / FS      # 마지막 샘플(지금 받은 것)에서 감지 샘플까지 되짚기
        t0 = time.perf_counter()
        logits = self.sess.run(None, {"imu": win[None].astype(np.float32)})[0][0]
        ms = (time.perf_counter() - t0) * 1000
        p = np.exp(logits - logits.max())
        k = int(p.argmax())
        gesture, conf = CLASSES[k], min(int(p[k] / p.sum() * 100 + 1e-9) / 100, 0.99)
        if gesture != "idle" and conf >= CONF_MIN:
            self.hold()
        return {"gesture": gesture, "conf": conf, "t": round(t_trig, 3), "i": trig, "infer_ms": round(ms, 2)}
