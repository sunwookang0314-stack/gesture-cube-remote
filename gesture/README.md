# 동작 인식 (B 파트): 수집 → 창 자르기 → 학습 → 젯슨

기준: `docs/AIoT_기말프로젝트_방향성_최종.md` 2.5(핀), 2.6(Serial), 3.2(수집 계획)

## 1. 펌웨어 올리기

1. `firmware/cube_arduino/cube_arduino.ino` 열기 → 보드 **Arduino UNO** → 업로드
2. 시리얼 모니터 115200으로 열면 `I,BOOT` → `I,IMU,ok,who=0x68` → `D,...` 줄이 쏟아지면 정상 (확인 후 모니터는 닫는다 — 열려 있으면 수집기가 포트를 못 씀)

배선 (2.5): MPU6050 SDA→A4 · SCL→A5 · VCC→5V · GND, 조도 A0, 스위치 D2(다른 쪽은 GND), LED 램프 D6, 부저 D8. (서보는 뺐음 12/9)
⚠️ 11주차 배선은 스위치가 D6이므로 **스위치를 D2로 먼저 옮긴 뒤** LED를 D6에 꽂는다.

## 2. 점검

```bash
pip install -r requirements.txt
python collect.py --check               # 포트는 자동으로 찾음. 안 되면 --port /dev/cu.usbmodemXXXX (Mac) / COM3 (Windows)
python collect.py --check --actuators   # 부저 삑 → LED 켜졌다 꺼짐
```

통과 기준: IMU 약 100Hz, **끊김 0, `E,IMU` 읽기 오류 0**, **가만히 두면 가속도 약 1.0g**(1g가 아니면 측정 범위나 배선 문제), PING 응답. 하나라도 어긋나면 `점검 실패: …`로 이유를 찍고 끝나는 코드 1.
큐브를 세게 흔들면서 `python collect.py --check --sec 30 --shake`로 30초 동안 끊김이 0인지 본다 (선 접촉. 흔드는 중이라 1g 기준은 안 봄).
점검은 끝나기 직전에 IMU가 멈춘 것(마지막 샘플이 50ms보다 오래됨)과 칸 수·int16 범위가 틀린 `D`줄도 실패로 친다.

## 3. 수집

한 번 실행 = 한 사람 · 한 동작 · 한 윗면. **수집 스위치는 배선에서 뺐다(PR #33) → 키보드 `--key`로 찍는다: 큐브를 멈춘 채 스페이스 → 동작 → 끝나면 엔터.**
큐브 Nano의 USB를 노트북에 바로 꽂고 찍는다.

```bash
python collect_all.py --person seungha                                        # 한 사람 몫을 한 번에 (맥은 python3) ← 보통 이것
python collect.py --person seungha --label shake --face 1 --count 40 --key   # 한 동작·한 면만
python collect.py --person seungha --label tap --face 1 --count 40 --key --audio   # 두드리기는 마이크도 (3.5)
```

- **`--key`**: 스페이스바 = 시작, 엔터 = 끝 (윈도우·맥 공통, 수집기를 띄운 터미널 창에서). 터미널은 키를 떼는 순간을 못 읽어서 키를 둘로 나눴다 → 꾹 누르거나 같은 키를 두 번 눌러도 한 번으로 센다. `--key`면 보드 스위치(`B`줄)는 안 본다. 키 입력만 볼 때는 `python collect.py --keytest` (보드 없이 10초)
- **한 사람 몫 `collect_all.py`**: 마이크 2초 시험 → `--check` → 6동작 × 윗면 2개(기본 1번과 반대쪽 6번) × 40번을 `--key`로 차례대로 돌린다. `tap`·`double_tap`·`idle`은 `--audio`가 알아서 붙는다
  - 마이크 시험에서 소리가 0이면 멈추고 고치는 법을 알려 준다 (맥은 터미널에 마이크 권한이 없으면 에러 없이 0만 녹음된다)
  - 실패한 동작은 끝에 다시 찍는 명령과 같이 나온다. 일부만 다시: `--labels tap idle --faces 1`, 마이크 없이: `--no-audio`
  - 끝나면 `data/raw/<사람>` 폴더를 통째로 압축해서 넘긴다 (`.wav`가 git에 없어서 B2는 이 폴더가 있어야 돈다)
  - **파일마다 바로 점검** (`check_file.py`): 한 동작·한 면을 다 찍을 때마다 창 자르기 결과(5절과 같은 코드), 같은 값 줄 비율, 감지 기준값 여유를 찍는다. `다시 찍기`면 끝의 '다시 찍을 것' 목록에 들어간다. 따로 돌릴 때는 `python gesture/check_file.py <csv 여러 개>`
- **보드 두 개가 꽂혀 있으면** (큐브 Nano + 빵판 UNO) 포트를 3초씩 열어 `D`줄이 오는 보드를 고른다 (UNO는 이때 재시작). 못 고르면 포트 목록을 찍고 멈추니 `--port`로 준다

**처음 수집하는 날 (본 수집 전 10분)**
1. `python gesture/collect.py --check` → 통과 (Nano면 `--port <Nano 포트>`)
2. 연습 이름으로 짧게: `python gesture/collect_all.py --person test_<이름> --labels tap rotate idle --faces 1 --count 5`
3. 파일마다 찍히는 점검 줄을 본다
   - `같은 값 줄` 경고 → 센서 갱신 속도 문제 (Nano BMI270 기본 100Hz, PR #18 리뷰). 펌웨어를 고친 뒤 시작한다
   - `잡음이 기준값 절반을 넘음` 또는 `약한 누름` 경고 → 본 수집을 멈추고 숫자를 공유해서 5절 기준값을 먼저 정한다
   - `누름→첫 감지 중앙값`이 0~3샘플 → 스위치·키보드를 누르는 충격이 잡힘 (아래 '스위치는 큐브에 붙이지 말고')
4. 다 괜찮으면 `data/raw/test_<이름>` 폴더를 지우고 (남기면 학습에 섞임) 본 수집

찍는 법 (선우가 12/9에 찍으면서 정한 것, #34 — 세 사람이 같게 찍어야 데이터가 맞는다)
- **큐브를 멈춘 상태에서 스페이스를 누르고, 그다음에 동작한다.** 스페이스보다 먼저 움직이면 `dataset.py`가 그 누름을 버린다. 키보드를 누르는 진동(0.02~0.04g)은 동작으로 안 잡힌다
- **tap·double_tap은 큐브를 손에 들고 친다.** 책상에 놓고 치면 충격이 0.17~0.48g라 감지 기준 0.25g를 5번 중 2번만 넘었고, 손에 들면 0.82~1.22g로 다 넘었다. 시연 때도 손에 들고 친다
- **flip은 반대쪽 면이 위로 오게 끝까지** 뒤집는다 (35~56°만 기울인 묶음은 뺐다)
- 동작: `shake` `flip` `tap` `double_tap` `rotate` `idle`
- `idle`: 스페이스와 엔터 사이에 집어 들기 · **손에서 고쳐 잡기** · 내려놓기 · **책상에 툭 놓기**(두드리기와 제일 헷갈림) · 들고 걷기를 섞는다. 뒤집지는 않는다. 손에 들고 치는 tap과 헷갈리지 않게 고쳐 잡기를 꼭 넣는다
- 예전 배선의 스위치(`B`줄, D2)도 `--key` 없이 실행하면 그대로 읽는다. 그때는 스위치를 큐브에 붙이지 말고 다른 손으로 누른다
- 윗면: 클래스마다 **두 면 이상**(가능하면 6면) — 큐브 면 번호 스티커 기준
- **센서 위치**: IMU는 큐브 **한가운데에 면과 평행하게** 고정한다. 학습 때 윗면 방향을 늘리는 회전(축 부호 뒤집기, 3.2)이 이걸 전제로 함 — 중심에서 3cm 떨어지면 뒤집을 때 원심 가속도만 약 0.5g 어긋남
- **면 번호 스티커**: 주사위처럼 **마주 보는 면의 합이 7**(1↔6, 2↔5, 3↔4)이 되게 붙인다 → 반대 면 수집이 안 헷갈림
- IMU 샘플이 없는 누름·칸 수나 int16 범위가 틀린 `D`줄은 횟수·CSV에 안 들어간다 (끝에 `깨진 줄`로 셈)
- 목표: 3명 × 클래스당 40회 이상 → 클래스당 약 120개
- 누름 시간이 0.2초보다 짧거나 4초보다 길면 경고가 뜬다. 창은 1.5초라 동작은 그 안에 끝낸다
- 끝에 `끊김`·`깨진 줄`이 0이 아니면 선을 확인하고 그 동작은 다시 모은다
- 누르는 동안 IMU 샘플이 하나도 안 들어온 누름(큐브 선 빠짐 등)은 `✗ … 안 셈`으로 표시하고 횟수에 안 넣는다. IMU 샘플을 하나도 못 받았거나 목표 횟수를 못 채우면 `수집 실패`, 끝나는 코드 1
- Ctrl+C로 끊어도 그때까지는 저장된다

## 4. 결과 파일

`data/raw/<사람>/<동작>_face<면>_<시각>.csv` (+ `.json`, `--audio`면 `.wav`)

| 칸 | 뜻 |
|---|---|
| `t_host` | PC 시각(초) — 마이크 녹음과 맞출 때 씀 |
| `ms` | Arduino 시각(ms) — 끊김 확인용 |
| `ax ay az gx gy gz` | 원시 int16 (가속도 4096 = 1g, 자이로 32.8 = 1°/s) |
| `light` | 조도 0~1023 (5Hz 값을 이어 붙임) |
| `sw` | 누름 1/0 (`--key`면 스페이스~엔터, 스위치면 스위치) |
| `seg` | 몇 번째 누름인지 (누르고 있지 않으면 0) |
| `label` | 누르고 있을 때만 동작 이름 |

`.json`에는 누름별 시작·끝 시각, 샘플 수, 끊김, 펌웨어 정보, 녹음 시작 시각이 들어간다.
창 자르기는 여기서 하지 않는다. 시연과 같은 자동 분할 코드(`segment.py`)로 자른다(3.2, 3.3).
`.wav`는 용량이 커서 git에 올리지 않는다(`.gitignore`). 필요하면 드라이브 링크로 공유한다.

## 5. 창 자르기·데이터 묶음 (`dataset.py`, `segment.py`, 3.2·3.3)

```bash
python dataset.py data/raw --out data/windows.npz      # 사람별 하위 폴더까지 읽음 (.json·.wav는 무시)
```

- 파일마다 `누름 N / 창 M`과 버린 이유를 한 줄씩 찍는다. `← 동작이 버려짐, 다시 찍기`가 붙은 파일은 다시 찍는다 (버린 게 누름의 10%를 넘을 때만 붙는다. 40번 중 1~4개는 그대로 둔다)
- 같은 줄의 `누름→첫 감지 중앙값`이 0~3샘플이면 누르는 충격이 움직임으로 잡힌 것이다 (누르는 충격이 잡혔거나 움직이면서 눌렀음 → 3절 '찍는 법')
- 감지: |‖a‖−1g| > 0.25g 또는 ‖자이로‖ > 60°/s (`segment.py`의 `ACC_TH`·`GYR_TH`). 문서 3.3은 가속도만 적었지만 rotate는 가속도 크기가 거의 안 변해서 자이로를 같이 본다
- idle 아닌 동작: 누름마다 창 하나, 그 움직임이 시작하기 0.25초 전부터 1.5초(150샘플). 이웃 누름의 창끼리는 겹칠 수 있다 (1.5초보다 빨리 반복하면 창을 안 겹치게 할 때 동작 중간부터 잘리고 마지막 반복이 빠졌다)
- 버리는 누름: 누름 안에 움직임 없음 / 누르기 0.25초 넘게 전에 움직임 시작 / 움직임 시작 앞 0.25초(double_tap은 0.4초) 안에 다른 움직임 / 창이 파일 끝을 넘음 / 창 안 샘플 간격이 15ms 넘음(센서 끊김)
- idle: 누른 구간 안에서 잘린 창을 전부 쓰고, 창끼리는 안 겹친다
- 나누기: 파일마다 누름을 시간 순으로 70/15/15 (train/val/test). val·test 창과 원시 샘플을 같이 쓰는 train 창은 뺀다(`split = -1`, 파일마다 경계에서 1개 안팎). 누름이 3번 이하인 파일은 전부 train으로 가고, val·test에 창이 0개인 사람·동작은 끝에 경고로 나온다
- npz 칸: `X`[N,150,6] 원시 int16, `y`, `person`, `face`, `src`(파일), `start`(파일 안 시작 샘플), `group`(누름 번호), `split`(0/1/2/−1), `classes`
- 기준값(0.25g, 60°/s, 0.25초)은 합성 데이터로만 맞췄다. 실제 첫 파일의 `check_file.py` 숫자를 보고 바꾼다
  - `조용한 1초 잡음`이 기준의 절반을 넘으면 그 기준을 올린다 (시연 때 가만히 있어도 창이 열림)
  - `누름마다 최댓값`이 기준의 1.5배를 못 넘는 누름이 많으면 기준을 내린다. tap·double_tap은 가속도 배수, rotate는 자이로 배수를 본다
  - 바꾸면 `segment.py`의 `ACC_TH`·`GYR_TH` 한 곳만 고친다 (수집 파일에서 창 자르기와 시연이 같은 값을 씀). 수집 파일은 원시값이라 다시 찍을 필요 없다

## 6. 학습 (`train.py`, 3.6)

```bash
pip install torch onnx onnxruntime
python train.py data/windows.npz --out out             # CPU로 충분 (실데이터 650창 60 epoch 노트북에서 1~2분). 구조는 기본 invlag
python train.py data/windows.npz --out out_base --variant base    # 12/9까지 쓰던 구조 (비교용)
```

- 1D CNN: Conv 3층(마지막 층 dilation 4, 0.3초 간격 두 번 두드리기를 한 특징이 같이 보게) + BatchNorm + 전역 평균 + FC. 입력은 원시 int16을 float로 바꾼 [배치,150,6] 그대로고 단위 맞추기는 모델 안에서 한다 (젯슨 코드·TensorRT·INT8 보정이 같은 입력)
- 구조 두 가지 (`--variant`). 입력·출력이 같아서 `realtime.py`·`prep_trt.py`·`bench_trt.py`는 어느 쪽이든 그대로 쓴다
  - `base`: 위 구조 그대로, 파라미터 24,742개
  - `invlag`(기본): base에 회전해도 안 변하는 채널 3개(가속도 크기 − 1g, 그 크기의 고역 통과, 자이로 크기)와 충격 간격 특징 38개(0.03~0.40초 뒤에 충격이 또 있었는지)를 더했다. 파라미터 25,642개. base는 tap과 double_tap을 충격 세기로 나눠서 실데이터 tap이 conf 0.6을 못 넘었다 → [MODEL.md](MODEL.md)
- 늘리기: 정육면체 회전 24가지 (행렬식 +1인 축 순서·부호 바꾸기. 축 하나만 뒤집으면 거울상이라 자이로 방향이 실제로 안 나오는 값이 된다). 이게 '다른 면이 위'와 같아지려면 센서가 큐브 한가운데에 면과 평행하게 붙어 있어야 한다
- 손실에 클래스 빈도 역수 가중치, 정확도는 균형 정확도(동작별 재현율 평균). 모델은 마지막 epoch (학습률 cosine)
- 입구 검사 (PR #9 찬희 리뷰): dataset.py가 만든 npz가 아니면(예전 segment.py 결과 등) 멈춤 · train 창이 val·test 창과 원시 샘플을 같이 쓰면 멈춤 · train·val·test 중 0개인 세트가 있으면 멈춤 · val·test에 없는 동작은 경고하고 metrics에 `null`로 남김 (0으로 안 찍힘)
- 결과 `out/`: `model.pt`, `model.onnx`(opset 17, 동적 배치, 출력 logits), `metrics.json`(균형 정확도, 동작별 재현율, `idle_false_trigger` = test idle 창을 conf 0.6 이상 동작으로 읽은 비율 = 시연 오작동, 혼동행렬, ONNX 배치 1·8·32·128 확인), `eval_sets.npz`
- 실데이터 결과(12/10, 선우 6동작 + 찬희 shake 650창): test 95창에서 93창, 시연 기준(conf 0.6 이상만 실행)으로 92창. 모델 파일은 릴리스 `gesture-model-1210`에 있다. 데이터 한계와 시연·젯슨 주의사항은 [MODEL.md](MODEL.md)

### 소리 결합 실험 (`b2_audio.py`, 3.5 B2)

```bash
python b2_audio.py data/windows.npz data/raw --levels    # 소리 크기 표만 (몇 초). 첫 tap 파일을 찍자마자 마이크가 탭 소리를 잡는지 본다
python b2_audio.py data/windows.npz data/raw --out out   # IMU만 vs IMU+소리 → out/b2_audio.json
```

- 대상: `tap`·`double_tap`·`idle` 창 가운데 `.wav`가 있는 것. 창과 train/test 나누기는 npz 그대로라 세 조건이 같은 창·같은 시드로 돈다
- 소리 특징 2개 (창 1.5초를 10ms 조각으로 나눈 RMS, dB): **최댓값** = 가장 큰 조각 − 그 파일 소음(조각의 하위 10%. 중앙값은 두드림 잔향에 끌려 동작마다 달라져서 안 씀), **둘째 봉우리** = 최댓값에서 0.1초 넘게 떨어진 곳의 가장 큰 조각 − 최댓값 (한 번 두드리면 크게 음수, 두 번이면 0 근처). 소리와 IMU의 시각 차이는 안 쓴다 (3.2). 누름 시작·끝(csv `sw` 열이 바뀐 때)의 앞 0.02초 ~ 뒤 0.2초는 키·스위치 소리라 소음 수준으로 덮고 잰다
- 조건: IMU만(= `train.Net` 그대로) / +최댓값 / +최댓값·둘째 봉우리. 소리 숫자는 입력 채널로 더한다. 학습 설정은 `train.py`와 같고 시드 5개의 test 정확도 평균 ± 표준편차를 찍는다
- `test 창 하나 = ○%p`도 같이 나온다. 조건 사이 차이가 그보다 작으면 차이로 보지 않는다
- `--levels`에서 tap 최댓값이 10 dB 안쪽이거나 idle과 비슷하면 마이크가 탭을 못 잡는 것 → 마이크를 큐브 가까이 두고 입력 장치를 확인한다. 그래도 안 되면 B2는 대체 실험으로 (9장)
- 창 300개 안팎이면 노트북 CPU로 2분쯤

## 7. 시연 때 인식 (`realtime.py`)

```python
from realtime import GestureRecognizer, CONF_MIN      # CONF_MIN = 0.6
rec = GestureRecognizer()      # gesture/trt_results/engines/fp16_b1.engine → ~/jetson_kit/gesture/trt_results/engines/fp16_b1.engine → out/model.onnx 순서로 찾음 (rec.model_path)
ev = rec.push([ax, ay, az, gx, gy, gz])   # D줄 하나마다. 창이 차면 {"gesture", "conf", "t", "i", "infer_ms"}, 아니면 None
```

- 창 자르기는 5절과 같은 `Segmenter`. 결과는 움직임 감지 뒤 약 1.24초에 나온다 (`t` = 감지 샘플의 epoch 시각)
- 쿨다운: idle이 아니고 conf ≥ 0.6이면 인식한 때부터 1.5초 감지 안 함. 실제 시간으로 재서 LLM을 기다리는 동안 IMU가 안 들어와도 늘어나지 않는다 (PR #9 찬희 리뷰)
- LLM·ACK 기다리는 동안 `rec.paused = True`, 풀면 멈춤만 풀린다. 다이얼이 끝나면 `rec.paused = False` 다음 `rec.hold()`
- `push`는 Serial 읽기 스레드에서 샘플이 오는 대로 부른다. 수집 파일을 빠르게 다시 넣어 볼 때는 `GestureRecognizer(모델, replay=True)` (쿨다운을 샘플 수로 셈 → 5절 창 위치와 같음)

## 8. TensorRT·Roofline (3.6)

```bash
# 노트북: INT8 Q/DQ ONNX(보정 = val 창) + test 묶음 → trt_inputs/
python prep_trt.py data/windows.npz out/model.onnx --out trt_inputs
# 젯슨: LLM 서버 끄고 sudo jetson_clocks 뒤. fp32·fp16·int8 × 배치 1·8·32·128 = 엔진 12개, 정확도·지연
python3 bench_trt.py trt_inputs --out trt_results
# 노트북: FLOPs·이동량 + 젯슨 결과 + Orin Nano 한계값 → 표·그림
python roofline.py trt_inputs/model.onnx --bench trt_results/results.json --peaks orin_peaks.json --plot roofline.png
```

- `trt_run.py`는 TensorRT 엔진 실행기. `realtime.py`에 `.engine` 경로를 주면 이걸로 돈다
- 엔진은 만든 GPU·TensorRT 버전에서만 돈다 → 젯슨 숫자는 젯슨에서 만든 엔진으로만 잰다
- `orin_peaks.json`: Orin Nano Super **MAXN_SUPER** 기준 — 대역폭 102 GB/s, FP16 17 TFLOPS, INT8 33 TOPS(Dense)는 NVIDIA 공식 표, FP32 2,089 GFLOPS는 CUDA 코어 1024 × 2 × 1.02GHz 계산값. 출처·근거는 파일 안. 다른 전력 모드로 재면 값을 바꿔야 함

## 9. 부품 없이 흐름 확인 (`synth.py`, `phone.py`, `tests/`)

```bash
python synth.py --out raw_synth --people 3 --reps 20 --faces top bottom   # 합성 수집 파일. 정확도는 보고서에 안 씀
python tests/test_1_synth.py && python tests/test_2_segment.py && python tests/test_3_dataset_train.py && python tests/test_4_realtime.py
python tests/test_5_collect_key.py && python tests/test_6_b2_audio.py     # --key 수집(가짜 보드·가짜 키), B2(합성 IMU + 가짜 녹음)
```

- 테스트는 순서대로 돌린다 (1이 만든 합성 데이터를 2·3·4가 씀). 결과는 `tests/out/`(git 제외), 파일마다 끝에 `n/n 통과`, 하나라도 틀리면 끝나는 코드 1. 1~4 합쳐 약 45초, 5·6은 약 25초 (6은 1이 만든 합성 데이터를 씀)
- `phone.py`: phyphox 내보내기 zip → 수집 CSV (스위치 없는 파일이라 `dataset.py --phone 폴더`로 읽음)
