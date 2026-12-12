# 제스처 큐브 리모컨

> 손에 쥔 큐브를 뒤집고·흔들고·돌리거나 마이크에 말하면, 젯슨 안의 작은 LLM이 방 상황(밝기·시각·모드)을 보고 조명·타이머를 알맞게 움직이고 무엇을 했는지 알려 준다. 인터넷 없이 젯슨 안에서만 돈다.
> 시연 영상: TBD (12/14 발표)

지능형 IoT 통신시스템 2026 기말 프로젝트 — Jetson Orin Nano 기반 LLM 오케스트레이터 + 딥러닝 전문가 모델 지능형 IoT 에이전트 (Perceive → Plan → Act → Report)

```
큐브 = Arduino Nano 33 BLE (보드 안 IMU BMI270) ─USB Serial─┐
Arduino UNO (LED 램프 D2~D5 · 부저 D8) ─────USB Serial─┤
USB 마이크 ──────────────────────────────────USB─┴ Jetson ─ MQTT ─ 폰 (명령·알림)
                                            ├ 동작 인식 1D CNN (TensorRT)
                                            ├ Whisper base (USB 마이크 → 글, whisper.cpp)
                                            └ Qwen3 0.6B LoRA (llama-server, 함수 호출)
```

설계 전체: [`docs/AIoT_기말프로젝트_방향성_최종.md`](docs/AIoT_기말프로젝트_방향성_최종.md) · 배선도: [`docs/wiring.html`](docs/wiring.html) · 진행 상황: [`docs/TODO.md`](docs/TODO.md)

## 1. 시스템 구성

- **Jetson 모델 / JetPack 버전**: Jetson Orin Nano 8GB 개발자 키트 / JetPack TBD (받는 날 `bash jetson/jetson_check.sh`의 `l4t` 줄로 기입)
- **LLM 오케스트레이터**: Qwen3 0.6B + LoRA 튜닝(v2) → GGUF → `llama-server`. 같은 test 160상황 함수 호출 정확도 튜닝 전 18.8% → **튜닝 후 76.2%** (방향성 문서 5.3, `llm/results/`)
- **전문가 모델(딥러닝)**: IMU 6축 100Hz 창을 받는 1D CNN 동작 분류 (`shake` `flip` `tap` `double_tap` `rotate` `idle` 6클래스, 3.1) → ONNX → TensorRT FP32/FP16/INT8
- **음성 입력**: Jetson USB 마이크 → 4초 녹음 → whisper.cpp **base**(한국어 받아쓰기, CPU) → 받아쓴 글을 폰 명령과 같은 길로 LLM에. 12/12 젯슨 측정 13문장: 받아쓰기 11/13 · 맞는 함수 호출 12/12 · 받아쓰기 4.4초 (tiny 2.0초·5/13, small 17초) (`jetson/voice_check.py`, [`hub/README.md`](hub/README.md) "마이크로 말해서 명령")
- **LLM에 제공하는 함수(도구) 10개** (`llm/cube_tools.py`): `set_light` `change_light` `set_blind` `set_mode` `start_timer` `stop_timer` `start_dial` `notify_phone` `get_status` `remap_gesture`
- **센서·액추에이터와 핀 연결표** — 12/10 배선, 펌웨어 `firmware/cube_arduino/cube_arduino.ino` v2-led4 맨 위 주석 기준 (방향성 문서 2.5와 `docs/wiring.html`은 그 전 배선)

| 부품 | 핀 | 비고 |
|---|---|---|
| IMU BMI270 (Arduino Nano 33 BLE 보드 안, 큐브 한가운데) | 배선 없음 (보드 내부 I2C), Nano → Jetson USB | ±8g / ±1000°/s, 100Hz (`firmware/cube_nano33ble/`, 허브 `config.json` `imu_port`) |
| LED 램프 4개 (= 무드등) | UNO D2·D3·D4·D5 → 저항 → LED → GND (하나씩) | `C,LED,0~100`, 네 개가 같이 밝아짐 |
| 부저 (능동) | UNO D8 → 저항 → 부저 +, 부저 − → GND | 확인음·타이머 끝 |
| USB 마이크 | Jetson USB (ALSA `plughw:2,0`, `arecord -l`의 USB 장치) | 16kHz·모노·16비트, 4초 녹음 → Whisper. 입력 볼륨 0%면 `amixer -c 2 sset Mic 80% cap` |
| 조도센서 CdS | 뺌 (UNO A0 비어 있음, 펌웨어 `LIGHT_SENSOR=false`) | A0를 내부 풀업으로 묶어 늘 밝음(약 1023)으로 보냄 → 어두움 판단 안 함 |
| 음성 스피커 DFR1173 | 뺌 (펌웨어 핀만 D12→1kΩ→RX, TX→D11, BUSY→D10) | 말은 노트북 스피커가 읽음 (`jetson/speak_laptop.py`) |
| 서보 (블라인드) | 뺌 (12/9) | 블라인드는 허브에서 상태만 바꾸는 가상 장치 |

## 2. 디렉터리 구조

```
docs/       방향성 문서(설계 기준), TODO(진행 기록), wiring.html(배선도)
firmware/   cube_arduino/ — Arduino UNO 펌웨어 (Serial 규칙 2.6, delay() 없는 비차단)
gesture/    동작 데이터 수집(collect.py) · 자동 분할(segment.py) · 1D CNN 학습·ONNX 내보내기(train_cnn.py)
llm/        함수·검증·도구 결과(cube_tools.py), 정답 규칙(rules.py), 데이터 생성, 채점(eval_fc.py), 튜닝 노트북(colab/), 결과(results/)
hub/        메인 루프 — 큐브·폰·음성·이벤트 → LLM 한 턴 → 장치 실행·ACK → 보고 (main.py, serial_link.py, dial.py, stt.py(Whisper 받아쓰기), fakes.py, config.json)
jetson/     젯슨 점검(jetson_check.sh)·설치(jetson_setup.sh), Whisper 설치(whisper_setup.sh)·음성 측정(voice_check.py),
            시연 도구: hub_fifo.sh(허브 켜기)·voice_button.py/.cmd(엔터 = 말하기)·speak_laptop.py/speak_hub.cmd(노트북 스피커)
```

팀원 모듈과 맞춘 함수 모양(동작 인식 `GestureRecognizer`, `run_turn`, `light.set`, `mqtt_link`)은 [`hub/README.md`](hub/README.md) "팀원 모듈과 맞춘 모양".

## 3. 전문가 모델 준비

```bash
pip install -r gesture/requirements.txt
python gesture/collect.py ...        # 동작 데이터 수집 (gesture/README.md 3절)
python gesture/segment.py ...        # 시연 때와 같은 코드로 창 자르기 (5절)
python gesture/train_cnn.py ...      # 학습 → model.onnx (opset 17, softmax 출력) + INT8 보정 데이터 (6절)
```

- 모델 파일 다운로드 경로: TBD (학습 후 기입)
- TensorRT 엔진 빌드: `trtexec --onnx=model.onnx --saveEngine=... [--fp16 | --int8]` — 정확한 명령·배치 크기는 TBD (방향성 문서 3.6, 9장)

## 4. LLM Fine-tuning (Colab · Kaggle)

- 노트북: [`llm/colab/`](llm/colab/) — `finetune_qwen3-0.6b-v2.ipynb`(Colab) / `_kaggle.ipynb`(Kaggle, 끊김 없이 끝까지 실행). 노트북은 `colab/make_notebooks.py`로 만든다
- 데이터셋: `llm/data/train_v2.jsonl`(학습) · `dev.jsonl`(체크포인트 고르기) · `test.jsonl`(평가 160상황, 튜닝 전후 같은 것). messages 형식, 정답은 `llm/rules.py`가 만든다 (방향성 문서 5장)
- 순서: 파일 업로드 → 모두 실행 → 학습 → 병합 → GGUF 변환 → **GGUF 다운로드** → 채점. 젯슨으로는 `scp <gguf> 사용자@젯슨IP:~/jetson_kit/` 후 `SHA256SUMS`로 확인
- 자세한 것: [`llm/README.md`](llm/README.md)

## 5. Jetson 환경 설치

```bash
bash jetson/jetson_check.sh           # 항목마다 OK/FAIL/WARN — 무엇이 모자란지
bash jetson/jetson_setup.sh           # 모자란 것만 설치 (apt·pip --user·블루투스·mosquitto·시각·dialout)
bash jetson/jetson_setup.sh --build-llama   # llama-server가 없으면 CUDA 빌드
bash jetson/whisper_setup.sh          # 음성: whisper.cpp 빌드 + 모델 tiny·base·small → build/whisper/ (sudo 없음, cmake 필요)
python3 jetson/voice_check.py --mic-test    # 음성: USB 마이크 소리 크기 확인 (3초 녹음)
```

- 교내 Wi-Fi는 로그인 페이지 때문에 설치가 막힘 → 폰 핫스팟(데이터 켬)으로. 반납 전 되돌리기는 [`jetson/README.md`](jetson/README.md)
- llama-server: `llama-server -m ~/jetson_kit/<모델>.gguf --jinja -c 4096 --host 127.0.0.1 --port 8080` — **`-m` 로컬 경로**로, 인터넷 끊기 전에 띄움 (8장 0번)

## 6. 실행 방법

```bash
pip install pyserial numpy
python hub/main.py --check                                 # 시연 직전 초기화·점검 (8장 0번)
python hub/main.py                                         # 실물: Arduino + 동작 모델 + LLM + 무드등 + MQTT
python hub/main.py --fake --script hub/demo_scenes.txt     # 부품·모델 없이 시연 장면 2~10 재생
```

순서: llama-server → `python hub/main.py --check` → `python hub/main.py`. 부품마다 가짜로 바꾸는 옵션(`--serial fake` `--gestures keys` `--llm rules` `--light fake` `--mqtt fake`)과 설정(`hub/config.json`)은 [`hub/README.md`](hub/README.md). Arduino 펌웨어는 Arduino IDE로 `firmware/cube_arduino/cube_arduino.ino`를 올린다.

### 음성으로 명령 (마이크 + 노트북 스피커)

```bash
# 젯슨: 허브를 파이프 입력으로 켠다 (USB가 끊겨도 허브는 안 꺼짐)
PYTHONUNBUFFERED=1 setsid nohup bash jetson/hub_fifo.sh > ~/hub_console.log 2>&1 < /dev/null &
# 노트북 1: 허브 화면 + '말:' 줄을 스피커로   (윈도우: jetson\speak_hub.cmd 더블클릭)
ssh hansungai@192.168.55.1 'tail -n 0 -F ~/hub_console.log' | python3 jetson/speak_laptop.py
# 노트북 2: 엔터 = 4초 녹음 → 받아쓰기 → 바로 실행, 글자+엔터 = 그 문장을 보냄   (윈도우: jetson\voice_button.cmd)
python3 jetson/voice_button.py
```

허브 입력에 `v`를 넣어도 같다(`printf 'v\n' > ~/hub_in`). 말소리가 없으면(크기 1000 넘는 소리 0.1초 미만) 받아쓰지 않는다. 확인 단계 없이 바로 실행하므로 받아쓰기가 틀리면 틀린 대로 실행된다. 노트북에는 젯슨 SSH 키를 등록해 둔다(안 하면 엔터마다 비밀번호를 묻는다).

## 7. 검증 방법

- **테스트 시나리오**: `hub/demo_scenes.txt` (입력 동작·명령 → context → 기대 함수 호출 → 장치 ACK → 보고). 정답 규칙 자체 검사는 `python llm/test_rules.py`
- **튜닝 전후 비교**: `python llm/eval_fc.py --tag <이름> --prompt short` — 같은 test 160상황, 단계별 지표 (5.3)
- **추론 지연·정확도**: TensorRT FP32(TF32 끔)/FP16/INT8 × 배치 1·8·32·128 — 측정 스크립트 TBD (9장)
- **전체 루프 지연**: `hub/logs/*.jsonl`의 `llm_ms`·`loop_ms` (P9)
- **음성**: `python3 jetson/voice_check.py` — 문장 13개를 녹음해 모델별(tiny·base·small) 받아쓰기 일치·초, 받아쓴 글로 LLM 함수 호출 일치를 잰다 → `build/voice/<시각>/summary.txt`

## 8. 팀원 및 역할

| 팀원 | 담당 역할 (구체적 작업·산출물) | 기여도(%) |
|------|------|------|
| 선우 | A LLM: 정답 규칙·데이터·튜닝·채점 (`llm/`) · B 동작 인식 모델 학습·TensorRT | TBD |
| 승하 | C: Arduino 펌웨어(`firmware/`), 배선(`docs/wiring.html`), 동작 수집·분할·학습 코드(`gesture/`), 메인 루프(`hub/`), 젯슨 점검·설치(`jetson/`) | TBD |
| 찬희 | 젯슨 환경, MQTT(`hub/mqtt_link.py`), 무드등(`hub/light.py`), B2 결합 실험, 보고서 뼈대 | TBD |
