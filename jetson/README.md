# 젯슨 점검·설치

젯슨은 빌려 쓰는 시간이 짧아서, 받는 날에는 코드를 새로 안 쓰고 이 두 스크립트로 환경부터 맞춘다 (선우 문서 「젯슨전_할일」 2절·5절).

```bash
bash jetson/jetson_check.sh            # 점검표: 항목마다 OK / FAIL / WARN / INFO 한 줄, 끝나는 코드 = FAIL 개수
bash jetson/jetson_setup.sh --dry-run  # 무엇을 깔고 바꿀지 명령만 보기
bash jetson/jetson_setup.sh            # FAIL·WARN 난 것만 설치·설정 → 끝나면 점검 다시
bash jetson/jetson_setup.sh --build-llama   # llama-server가 없을 때 CUDA로 빌드 (20~40분)
```

## 점검하는 것

| 묶음 | 항목 |
|---|---|
| 보드 | JetPack(L4T) 버전, python3, `import tensorrt`, `trtexec`, CUDA·pycuda, 전력 모드(`nvpmodel -q`), `tegrastats`, `jtop` |
| 자원 | 홈 여유 5GB 이상 (GGUF 4개 약 2GB + 엔진), RAM·스왑, **시각**(낮/밤 판단에 들어감), 인터넷 여부 |
| 무드등 | 블루투스 컨트롤러 켜짐, `bleak`로 BLE 기기 스캔 |
| MQTT (7장) | mosquitto 설치, **설정 3줄**(`listener 1883` · `allow_anonymous false` · `password_file`), 브로커 실행 중 |
| 파이썬 | numpy · pyserial · jinja2 · requests · bleak · paho-mqtt (sounddevice는 마이크 쓸 때만) |
| 장치 | dialout 그룹(Serial 권한), `/dev/ttyACM*` 읽기·쓰기, USB 마이크(`arecord -l`) |
| LLM | `llama-server` 위치와 CUDA 빌드 여부 (`LLAMA_SERVER=경로`로 지정 가능), `~/jetson_kit` 해시(`SHA256SUMS`) |

## setup이 하는 것 / 안 하는 것

- **함**: apt(bluez, mosquitto, alsa-utils, libportaudio2), `pip install --user`(여러 사람이 쓰는 젯슨), 블루투스 켜기, dialout 그룹, MQTT 비밀번호·설정 3줄·재시작, jtop, **시계 맞추기**(웹 서버 Date 머리글로 — NTP가 막힌 망에서도 됨), `--build-llama`면 llama.cpp CUDA 빌드
- **안 함 (안내만)**: JetPack 구성품(TensorRT·trtexec·nvpmodel·tegrastats), 전력 모드 변경, 남의 파일 지우기
- 처음 실행할 때 지금 상태를 `~/.cube_snapshot`에 적어 둠 (전력 모드, 활성 네트워크, 그룹, mosquitto가 원래 있었는지)

## 젯슨 받는 날 순서 (선우 문서 5절)

1. 연결은 **선우 노트북**으로 (USB 고정 IP가 이 노트북에만 잡혀 있음)
2. `bash jetson/jetson_check.sh` → FAIL이 있으면 젯슨을 **폰 핫스팟(데이터 켬)** 에 붙이고 `bash jetson/jetson_setup.sh`
   - 교내 Wi-Fi(HANSUNG-INFO)는 로그인 페이지에 막혀서 apt·pip가 안 됨
   - `nmcli dev wifi connect "<이름>" password "<비밀번호>"`
3. `jetson_kit` 복사 → `bash jetson/jetson_check.sh`의 `kit` 줄이 OK(해시 일치)인지
   - 선우: kit 폴더에 `sha256sum *.gguf *.onnx > SHA256SUMS` 넣어 주기
4. dialout·jtop을 새로 깔았으면 **다시 로그인**한 뒤 점검 한 번 더
5. 그다음은 측정(TensorRT 벤치 → 전체 루프 → LLM 채점 6회)

## 반납 전 되돌리기

`~/.cube_snapshot`를 보고:
- 전력 모드: `sudo nvpmodel -m <원래 번호>`
- 네트워크: 추가한 핫스팟 연결 지우기 `nmcli con delete "<핫스팟 이름>"`
- MQTT: 원래 mosquitto가 없었으면 `sudo systemctl disable --now mosquitto`, 우리 설정 `sudo rm /etc/mosquitto/conf.d/cube.conf /etc/mosquitto/passwd`
- 결과 파일(로그·측정 JSON) 챙기기

## 확인한 것 (12/6)

- 맥(bash 3.2)에서 `jetson_check.sh`: 젯슨 항목(L4T·TensorRT·trtexec·nvpmodel·tegrastats)과 없는 패키지·bluez·mosquitto·dialout이 **FAIL로 제대로 찍힘**, 있는 패키지는 OK와 버전, 끝나는 코드 15 = FAIL 개수
- `jetson_setup.sh --dry-run`: FAIL 키에 맞는 apt·pip·설정 명령만 골라냄, 못 까는 것은 "직접 할 것"으로
- **실제 젯슨(우분투)에서는 아직 안 돌려 봄** — 받는 날 처음 돌릴 때 출력 그대로 단톡에 공유
