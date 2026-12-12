# 최종 동작 모델 (12/10)

시연과 젯슨 측정에 쓰는 동작 인식 모델의 데이터, 구조, 결과, 주의사항을 적는다.
모델과 데이터 묶음은 git에 없고(`out/`·`*.npz`가 `.gitignore`) 릴리스 `gesture-model-1210`에 있다.

## 1. 파일 (릴리스 `gesture-model-1210`)

```bash
gh release download gesture-model-1210 -R sxnhxa/iot_final -D final_model
cd final_model && sha256sum -c SHA256SUMS.txt
```

- `model.onnx`: 시연·젯슨용. 구조 invlag, 시드 0. sha256 앞 16자리 `70e1a625c3ba3a59`
- `model.pt`, `metrics.json`, `eval_sets.npz`: `train.py`가 같이 만든 파일
- `trt_inputs.zip`: `prep_trt.py` 결과 6개. 젯슨 `bench_trt.py` 입력이다. `meta.json`의 `onnx_sha256`이 `70e1a625c3ba3a59`
- `windows.npz`: `dataset.py` 결과 650창
- `windows_notail.npz`: 학습에 쓴 묶음 (2절 '뒤 동작이 들어온 창')
- `intrusion_flags_union.npy`: 뒤 동작이 들어온 창 표시. bool 650개, `windows.npz`와 같은 순서
- `base_model.onnx`, `base_metrics.json`, `trt_inputs_base.zip`: 12/9까지 쓰던 구조(base)로 같은 데이터를 학습한 모델. 비교용이고, 젯슨에서 invlag 변환이 안 될 때 대신 쓴다. sha256 앞 16자리 `15f63b21c2dbe09f`

## 2. 데이터

| 사람 | shake | flip | tap | double_tap | rotate | idle | 합 |
|---|---|---|---|---|---|---|---|
| 선우 | 74 | 136 | 78 | 79 | 121 | 83 | 571 |
| 찬희 | 79 | 0 | 0 | 0 | 0 | 0 | 79 |

- 원시 파일: 선우는 PR #34(`data-sunwoo`), 찬희는 PR #37(`data-chanhee`, 12/9 시점 shake 2파일). 승하형 데이터는 아직 없어서 안 들어갔다
- 큐브 면은 1번과 6번이 위인 경우만 찍었다 (1면 322창, 6면 328창)
- 나누기는 `dataset.py` 그대로다 (파일마다 시간 순 70/15/15). train 454 / val 98 / test 95 / 경계에서 뺀 창 3
- 뒤 동작이 들어온 창: tap과 double_tap을 1.5초보다 빨리 반복해서, 창 뒷부분에 다음 누름의 두드림이 들어온 창이 60개(tap 29, double_tap 31) 있다. 이 가운데 train에 있던 32개만 뺐다(`split = -1`). 그래서 학습은 train 422창으로 했다. val 15개와 test 10개는 평가 세트를 손대지 않으려고 그대로 뒀다. 나머지 3개는 경계에서 이미 빠져 있던 창이다
- 센서는 Nano 33 BLE Rev2에 들어 있는 BMI270이다. 100Hz, ±8g(1g = 4096), ±1000°/s(1°/s = 32.8). 코드와 `metrics.json`에는 `MPU6050`이라고 적혀 있는데 설정값과 환산은 같다
- idle 파일 2개와 tap 6면 파일 일부는 면 번호가 실제와 반대로 기록돼 있다. 학습에는 면 번호를 안 쓴다. 보고서에 면별 창 수를 쓸 때만 주의한다

## 3. 구조: base와 invlag

`train.py --variant`로 고른다. 기본값은 invlag다.

- `base`: 6채널 → Conv 3층 → 전역 평균 → FC. 파라미터 24,742개
- `invlag`: base에 아래 두 가지를 더했다. 파라미터 25,642개
  - 회전해도 안 변하는 채널 3개: 가속도 크기 − 1g, 그 크기에서 주변 9샘플(0.09초) 평균을 뺀 값(충격만 남는다), 자이로 크기
  - 충격 간격 특징 38개: 충격 세기 e(t)와 L샘플 뒤 e(t+L)를 곱한 값의 최댓값을, 가장 큰 충격의 제곱으로 나눈 것. L은 3~40샘플(0.03~0.40초)이다. 두 번 두드리면 그 간격에 해당하는 L에서 값이 커지고, 한 번이면 전부 작다. 전역 평균 뒤 FC 앞에 붙인다
- 입력(`imu` [배치,150,6])과 출력(`logits`)은 두 구조가 같다. `realtime.py`, `prep_trt.py`, `bench_trt.py`, 허브는 안 고쳤다
- 바꾼 이유: base는 tap과 double_tap을 충격 세기로 나눴다. 650창 전체에서 tap 확률의 최댓값이 0.595라서 허브 기준(conf 0.6 이상)으로는 tap이 한 번도 실행되지 않았고, test tap 12창 중 5창은 double_tap으로 실행됐다
- 구조는 train 안에서만 골랐다. 큐브 면으로 둘로 나눈 교차검증(1면으로 학습해서 6면 평가, 그 반대)으로 후보를 비교했고, test는 구조를 정한 뒤 한 번만 봤다

## 4. 결과 (test 95창, 시드 0, 노트북 onnxruntime)

| | base | invlag |
|---|---|---|
| 확률이 가장 높은 동작이 정답 | 83 (87.4%) | 93 (97.9%) |
| 시연 기준 정답 | 77 (81.1%) | 92 (96.8%) |
| 틀린 동작이 실행됨 | 6 | 0 |
| INT8(Q/DQ) 정확도 | 0.863 | 0.979 |

시연 기준은 `realtime.py`와 같은 규칙이다. idle이 아니고 conf가 0.6 이상일 때만 실행된 것으로 친다. idle 창은 아무것도 실행되지 않으면 정답이다.

| 동작 | 창 | base 정답 | base 틀린 실행 | invlag 정답 | invlag 틀린 실행 |
|---|---|---|---|---|---|
| shake | 23 | 23 | 0 | 23 | 0 |
| flip | 20 | 20 | 0 | 20 | 0 |
| tap | 12 | 0 | 5 | 11 | 0 |
| double_tap | 12 | 8 | 0 | 11 | 0 |
| rotate | 17 | 15 | 1 | 16 | 0 |
| idle | 11 | 11 | 0 | 11 | 0 |

(정답과 틀린 실행은 시연 기준이다.)

- invlag가 놓친 3창은 전부 conf가 0.6에 못 미쳐 실행이 안 된 경우다. tap 1창(conf 0.55), 약하게 친 double_tap 1창(tap 0.40으로 읽음), rotate 1창(conf 0.58)
- idle 1창을 tap 0.50으로 읽었다. 0.6 미만이라 실행은 안 된다
- invlag의 INT8은 FP32와 95창 모두 같은 답을 냈다. base는 92창에서 같았다
- 젯슨 TensorRT(12/10, TensorRT 10.3, MAXN_SUPER): FP32·FP16·INT8을 배치 1·8·32·128로 만든 엔진 12개가 전부 93창(97.9%)이고, 95창 모두 노트북 FP32와 같은 동작을 냈다. 틀린 두 창도 노트북과 같다(double_tap 1창과 idle 1창을 tap으로 읽음)
- 배치 1의 GPU 시간 중앙값은 FP32 0.64ms, FP16 0.78ms, INT8 0.62ms다. `jetson_clocks`를 켜지 않고 잰 값이라 보고서에 넣을 지연은 다시 잰다. 결과는 젯슨 `~/jetson_kit/gesture/trt_results/results.json`에 있다

## 5. 다시 만드는 법

`gesture` 폴더에서 돌린다. 릴리스의 `intrusion_flags_union.npy`를 `gesture` 폴더에 먼저 둔다.

```bash
python dataset.py data/raw --out data/windows.npz
python -c "import numpy as np; d=dict(np.load('data/windows.npz')); f=np.load('intrusion_flags_union.npy'); d['split']=np.where(f&(d['split']==0),-1,d['split']); np.savez('data/windows_notail.npz',**d)"
python train.py data/windows_notail.npz --out out                    # invlag, 시드 0
python prep_trt.py data/windows_notail.npz out/model.onnx --out trt_inputs
```

- 둘째 줄로 만든 `windows_notail.npz`는 배열 9개가 릴리스 파일과 같지만 압축 방식이 달라 파일 해시는 다르다. 그래서 `meta.json`의 `npz_sha256`도 릴리스와 다르게 나온다
- 같은 코드와 데이터로 다시 학습해도 PC의 스레드 수에 따라 가중치가 조금 달라진다(다시 학습했을 때 최대 0.0225 차이. test 95창의 답은 전부 같았다). 그래서 해시는 릴리스 파일과 다르게 나온다. 시연과 측정에는 릴리스 파일을 쓴다
- `intrusion_flags_union.npy`는 `windows.npz`의 창 순서에 맞춘 것이라 원시 파일이 바뀌면 못 쓴다

## 6. 젯슨에서

- 젯슨에 있는 `trt_inputs` 폴더를 릴리스 `trt_inputs.zip`의 6개 파일로 바꾼다. 12/7에 만든 `jetson_kit`에는 합성 데이터 모델이 들어 있다. (키트를 만드는 `make_kit.py`는 레포에 없고 선우 노트북에만 있다. 12/10 키트는 선우가 새 모델로 다시 만들었다)
- 옮긴 뒤 확인: `grep onnx_sha256 ~/jetson_kit/gesture/trt_inputs/meta.json` → `70e1a625c3ba3a59`
- 엔진 만들기: `trt_inputs`가 있는 `gesture` 폴더에서 `python3 bench_trt.py trt_inputs --out trt_results`
- `realtime.py`가 엔진을 찾는 순서는 ① 레포 `gesture/trt_results/engines/fp16_b1.engine` ② `~/jetson_kit/gesture/trt_results/engines/fp16_b1.engine` ③ `gesture/out/model.onnx`다. 엔진 파일에는 어떤 ONNX로 만들었는지가 안 남는다. 그래서 ①에 예전 엔진이 남아 있으면 ②에 새 엔진을 만들어도 경고 없이 예전 엔진이 열린다
- 그래서 엔진을 만들기 전에 두 폴더의 예전 `trt_results`를 모두 다른 이름으로 바꿔 둔다. 만든 뒤에는 `trt_results/results.json`의 `meta` 안 `onnx_sha256`이 `70e1a625c3ba3a59`인지 보고, `python3 hub/main.py --check`가 찍는 모델 경로가 방금 만든 엔진인지 확인한다
- 허브는 sudo 없이 띄운다 (sudo면 `~`가 `/root`가 돼서 ②를 못 찾는다). `hub/config.json`의 `gesture_model`에 경로를 직접 쓸 때는 `~` 없이 절대경로로 쓴다
- invlag는 12/10에 TensorRT 10.3으로 변환됐고 FP32, FP16, INT8 엔진이 모두 93/95다(4절). 시연은 FP16 배치 1 엔진(`fp16_b1.engine`)으로 한다
- 변환이 안 되면 릴리스 `trt_inputs_base.zip`으로 같은 명령을 돌린다(`python3 bench_trt.py trt_inputs_base --out trt_results_base`). `realtime.py`는 이 폴더를 찾지 않으므로 `hub/config.json`의 `gesture_model`에 `trt_results_base/engines/fp16_b1.engine`의 절대경로를 적는다. 이 경우 tap은 시연에서 쓰지 않는다

## 7. 시연할 때

- tap과 double_tap은 큐브를 손에 들고 친다. 책상에 놓고 치면 충격이 책상으로 빠져서 감지가 안 된다. 학습 데이터도 전부 손에 들고 친 것이다
- 동작과 동작 사이는 1.5초 넘게 띄운다. 빨리 이어서 하면 창 하나에 다음 동작이 같이 들어온다
- double_tap은 두 번을 비슷한 세기로 친다. 둘 중 하나가 약하면 tap 쪽으로 읽히고 conf가 0.6 아래로 떨어진다
- 큐브를 내려놓으면서 90° 비틀면 rotate로 읽혀 다이얼 모드가 켜진다. base 모델에서 conf 0.78~0.88로 확인했고 invlag로는 따로 확인하지 않았다. 놓을 때 비틀지 않는다
- shake는 보통 세기로 흔든다. 12/10 실물 확인에서 일부러 세게 흔든 4번이 전부 double_tap으로 실행됐다(conf 0.93~0.99). 보통 세기로 흔든 8번은 전부 shake였다
- rotate는 큐브를 수평으로 둔 채 돌린다. 돌리면서 기울였을 때 flip이 2번 실행됐다(conf 0.77, 0.84)
- 큐브를 세게 내려놓지 않는다. 세게 내려놓아서 여러 번 튄 1번이 double_tap 0.99로 실행됐다

## 8. 숫자를 읽을 때

- test는 train과 같은 날 찍은 같은 파일의 마지막 15%다. 사람은 두 명이고 찬희는 shake만 있다. 면도 두 개뿐이다. 다른 사람이 처음 들고 하면 이 숫자보다 낮게 나온다
- 다른 사람에 대해 잰 값은 하나뿐이다. 선우 데이터로만 학습한 base 모델에 찬희 shake 79창을 넣으면 확률이 가장 높은 동작 기준으로 76창, 시연 기준으로 52창이 맞았다. invlag로는 재지 않았다
- 시드: base는 시드 0~4로 학습했을 때 test가 80~83창(평균 86.3%)이었고, 릴리스에 넣은 시드 0은 83창이다. invlag는 test를 한 번만 쓰려고 시드 0만 봤다. test에서 창 하나가 1.05%p다
- 뒤 동작이 들어온 창을 빼서 정확도가 올랐다고 쓰지 않는다. base에서 뺀 것과 안 뺀 것의 차이가 창 1개 안팎이었고, 빼기로 한 결정은 test 결과를 본 뒤에 했다. "빼도 나빠지지 않았다"까지만 말할 수 있다
- invlag의 구조는 교차검증으로 골랐지만, 개선을 시작한 계기가 base의 test 결과(tap 실행 0)였다. 그래서 test 93창을 처음 보는 데이터에 대한 값으로 읽으면 안 된다
- 12/10부터 큐브에 든 Nano 33 BLE는 학습 데이터를 찍은 보드와 다른 보드다(펌웨어는 같다). 아래 실물 확인은 전부 새 보드로 했다
- 실물 확인 1 (12/10 12:21, 노트북 onnxruntime, 선우): 단계마다 그 동작을 여러 번 하고 나온 결과를 셌다. 일부러 틀리게 한 시도(세게 흔들기, 약하게 치기, 돌리면서 기울이기, 세게 내려놓기)가 섞여 있다

| 단계 | 그 동작으로 실행 | conf 0.6 미만이라 실행 안 됨 | 다른 동작으로 실행 |
|---|---|---|---|
| tap | 5 | 2 | 0 |
| double_tap | 7 | 7 (4번은 tap으로 읽음) | 0 |
| shake | 8 | 0 | 4 (double_tap) |
| flip | 5 | 0 | 0 |
| rotate | 8 | 5 (1번은 flip으로 읽음) | 2 (flip) |
| idle | | 1 (flip으로 읽음) | 1 (double_tap) |

- 이 기록을 젯슨 FP16 엔진에 다시 넣었을 때 창 80개 중 77개는 같은 위치에서 같은 답이 나왔고(conf 차이 0.01 이하), 3개는 창 위치가 1~2샘플 밀렸는데 답은 같았다. 실행된 것도 양쪽 다 40건이다
- 실물 확인 2 (12/10 16시 반쯤, 젯슨 허브 `python3 hub/main.py --mqtt fake`, 두 번 합쳐 약 10분, 선우): 실행 38번(tap 5, double_tap 10, shake 4, flip 11, rotate 8), conf 0.6 미만이라 실행 안 된 게 19번(tap 6, double_tap 9, rotate 4)이다. 어떤 동작을 하려던 건지는 적어 두지 않아서 이 숫자로 정확도를 말할 수는 없다
