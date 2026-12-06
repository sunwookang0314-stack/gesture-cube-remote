# 동작 데이터 수집 (B 파트)

기준: `docs/AIoT_기말프로젝트_방향성_최종.md` 2.5(핀), 2.6(Serial), 3.2(수집 계획)

## 1. 펌웨어 올리기

1. Arduino IDE → 라이브러리 매니저에서 **Servo** 설치 (Wire는 기본 포함)
2. `firmware/cube_arduino/cube_arduino.ino` 열기 → 보드 **Arduino UNO** → 업로드
3. 시리얼 모니터 115200으로 열면 `I,BOOT` → `I,IMU,ok,who=0x68` → `D,...` 줄이 쏟아지면 정상 (확인 후 모니터는 닫는다 — 열려 있으면 수집기가 포트를 못 씀)

배선 (2.5): MPU6050 SDA→A4 · SCL→A5 · VCC→5V · GND, 조도 A0, 스위치 D2(다른 쪽은 GND), 백업 LED D6, 부저 D8, 서보 D9.
⚠️ 11주차 배선은 스위치가 D6이므로 **스위치를 D2로 먼저 옮긴 뒤** LED를 D6에 꽂는다.

## 2. 점검

```bash
pip install -r requirements.txt
python collect.py --check               # 포트는 자동으로 찾음. 안 되면 --port /dev/cu.usbmodemXXXX (Mac) / COM3 (Windows)
python collect.py --check --actuators   # 부저 삑 → LED 켜졌다 꺼짐 → 서보 60°→90°
```

통과 기준: IMU 약 100Hz, **끊김 0, `E,IMU` 읽기 오류 0**, **가만히 두면 가속도 약 1.0g**(1g가 아니면 측정 범위나 배선 문제), PING 응답. 하나라도 어긋나면 `점검 실패: …`로 이유를 찍고 끝나는 코드 1.
큐브를 30초 세게 흔들면서 한 번 더 돌려서 끊김이 0인지 본다 (선 접촉).

## 3. 수집

한 번 실행 = 한 사람 · 한 동작 · 한 윗면. **동작할 때 스위치를 누르고 있다가 끝나면 뗀다.**

```bash
python collect.py --person seungha --label shake --face 1 --count 40
python collect.py --person seungha --label tap --face 1 --count 40 --audio   # 두드리기는 마이크도 (3.5)
```

- **스위치는 큐브에 붙이지 말고 다른 손으로 누른다** (빵판에 두거나 선을 빼서 손에 쥠). 큐브에 붙어 있으면 누르는 충격이 움직임 시작으로 잡혀서 창이 일찍 시작되고 동작 뒷부분이 잘린다
- 동작: `shake` `flip` `tap` `double_tap` `rotate` `idle`
- `idle`: 누른 채로 집어 들기 · 내려놓기 · **책상에 툭 놓기**(두드리기와 제일 헷갈림) · 들고 걷기를 섞는다. 뒤집지는 않는다
- 윗면: 클래스마다 **두 면 이상**(가능하면 6면) — 큐브 면 번호 스티커 기준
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
| `sw` | 스위치 1/0 |
| `seg` | 몇 번째 누름인지 (누르고 있지 않으면 0) |
| `label` | 누르고 있을 때만 동작 이름 |

`.json`에는 누름별 시작·끝 시각, 샘플 수, 끊김, 펌웨어 정보, 녹음 시작 시각이 들어간다.
창 자르기는 여기서 하지 않는다. 시연과 같은 자동 분할 코드(`segment.py`)로 자른다(3.2, 3.3).
`.wav`는 용량이 커서 git에 올리지 않는다(`.gitignore`). 필요하면 드라이브 링크로 공유한다.

## 5. 창 자르기 (`segment.py`, 3.3)

```bash
python segment.py                    # data/raw/** → data/windows.npz + 클래스별 잡힘률 표
python segment.py --acc-thr 0.3      # 잡힘률 90% 밑인 클래스가 있으면 기준값을 바꿔 본다
```

- 움직임 세기(|‖a‖−1g| > 0.25g 또는 ‖자이로‖ > 60°/s)가 기준을 넘으면 그 앞 0.25초 + 뒤 1.25초 = **1.5초(150샘플)** 창
- 라벨: 창 시작점이 누른 구간 안이면 그 라벨. 한 누름에서 **첫 창만** (idle은 전부), 누르지 않은 구간의 창은 버림
- 표의 `잡힘률`이 낮으면 그 클래스는 기준이 높거나 동작이 약한 것 → 기준값을 바꾸거나 다시 찍는다
- **창끼리 원시 샘플을 나눠 쓰지 않는다** — 새 창은 앞 창의 마지막 샘플 뒤에서만 시작 (같은 샘플이 학습·시험 양쪽에 들어가지 않게). `windows.npz`에 창마다 `i_start`(파일 안 샘플 번호)를 같이 저장
- 잡힌 창이 0개면 표만 보여 주고 저장하지 않는다 (수집·기준값 확인 안내)
- 시연 때도 같은 `Segmenter` 클래스를 쓴다: 창 → 분류 → idle이 아니면 `cooldown()`(인식한 때부터 1.5초) + `pause()` → LLM·ACK 끝나면 `resume()`(멈춤만 풂). 1.5초와 ACK 끝 **둘 다** 지나야 새 창 (3.3)

## 6. 학습 (`train_cnn.py`, 3.6)

```bash
pip install torch onnx onnxruntime
python train_cnn.py                  # data/windows.npz → runs/<시각>/
python train_cnn.py --epochs 80 --width 48 --device cuda
```

- 1D CNN (Conv 3층 + BatchNorm + 전역 평균 + FC, 약 2.5만 파라미터). 정규화(평균·표준편차)는 모델 안에 들어 있어서 실행 때 따로 안 해도 된다
- 나누기: **누름 단위**로 묶어서 (사람, 동작)별 70/15/15 — 같은 누름의 창이 학습·시험에 갈라지지 않게. 나눈 뒤 ① train·val·test 중 빈 세트가 있으면 누름이 3개 미만인 (사람, 동작)을 알려 주고 멈춤 ② 다른 세트끼리 같은 원시 샘플을 쓰는 창이 있으면 멈춤
- 늘리기: 큐브 180° 회전(두 축 부호 뒤집기), 시간 이동 ±8샘플, 크기 0.9~1.1, 잡음. `--no-rot`로 회전 끔
- 결과 폴더: `model.pt`, `model.onnx`(opset 17, 동적 배치, 출력은 softmax 확률), `metrics.json`(정확도·macro F1·혼동행렬·conf 0.6 거르기 효과·FLOPs), `labels.json`, `calib_val.npy`(INT8 보정용), `test_x.npy`·`test_y.npy`(TensorRT 정밀도별 정확도용)
- 12/5 가짜 데이터로만 흐름 확인 (ONNX 출력이 PyTorch와 같음, 배치 1·8·32 실행). **실데이터 정확도는 아직 없음**
