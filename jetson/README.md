# 젯슨 점검·설치

젯슨은 빌려 쓰는 시간이 짧아서, 받는 날에는 코드를 새로 안 쓰고 이 두 스크립트로 환경부터 맞춘다 (선우 문서 「젯슨전_할일」 2절·5절).

```bash
bash jetson/jetson_check.sh            # 점검표: 항목마다 OK / FAIL / WARN / INFO 한 줄, 끝나는 코드 = FAIL 개수
bash jetson/jetson_setup.sh --dry-run  # 무엇을 깔고 바꿀지 명령만 보기
bash jetson/jetson_setup.sh            # FAIL·WARN 난 것만 설치·설정 → 끝나면 점검 다시, 끝나는 코드 = 남은 FAIL 개수
CUBE_MQTT_PASS=<비밀번호> bash jetson/jetson_check.sh   # MQTT 로그인 접속까지 확인
```

## 인터넷 없이 파이썬 패키지 깔기

젯슨에 인터넷이 안 되면(교내 Wi-Fi 로그인, 핫스팟 실패) `jetson_setup.sh`가 알아서 오프라인으로 돌면서 레포에 들어 있는 `jetson/wheels/`로 깐다. 따로 깔 때는 아래처럼. 레포를 `scp -r iot_final hansungai@192.168.55.1:~/`로 복사하면 같이 간다.

> **윈도우 노트북에서 보낼 때**: Git for Windows는 기본으로 줄 끝을 CRLF로 바꿔서, 그대로 보내면 `.sh`가 첫 줄에서 `$'\r': command not found`로 죽는다. 레포의 `.gitattributes`(`*.sh text eol=lf`)가 이걸 막지만 **그 전에 받은 사본은 그대로**다. 젯슨에서 이 한 줄이면 고쳐진다: `sed -i 's/\r$//' ~/iot_final/jetson/*.sh`

```bash
cd ~/iot_final
bash jetson/install_wheels.sh --dry-run   # 없는 것만 골라서 보여 줌
bash jetson/install_wheels.sh             # pip --user 로 설치 → import 확인
```

들어 있는 것: pyserial · paho-mqtt · requests(+certifi·charset_normalizer·idna·urllib3) · **jinja2**(+markupsafe, `llm/agent.py`가 프롬프트를 만들 때 씀) · numpy 1.26.4. 전부 aarch64 · 파이썬 3.10(JetPack 6) 용. numpy는 젯슨에 이미 있으면 안 건드린다. 다시 받을 때(아무 노트북):

```bash
python3 -m pip download pyserial paho-mqtt requests jinja2 "numpy<2" -d jetson/wheels --only-binary=:all: \
  --python-version 3.10 --implementation cp --abi cp310 \
  --platform manylinux_2_35_aarch64 --platform manylinux_2_28_aarch64 --platform manylinux_2_17_aarch64 --platform manylinux2014_aarch64
```

## 점검하는 것

| 묶음 | 항목 |
|---|---|
| 보드 | JetPack(L4T) 버전, python3, `import tensorrt`, `trtexec`, 전력 모드(`nvpmodel -q`), `tegrastats`, `jtop` (nvcc·pycuda·cuda-python은 INFO만 — 선우 TensorRT 스크립트는 ctypes로 `libcudart`를 부름) |
| 자원 | 홈 여유 **10GB 이상** (jetson_kit 약 3GB + llama.cpp 도커 이미지 몇 GB), RAM·스왑, **시각**(낮/밤 판단에 들어감 — 인터넷 시각과 2분 넘게 다르면 FAIL, 인터넷이 없으면 WARN으로 지금 시각을 보여 줌), 인터넷 여부 |
| MQTT (7장) | mosquitto 설치, **설정 3줄**(`listener 1883` · `allow_anonymous false` · `password_file`) — mosquitto가 실제로 읽는 `mosquitto.conf`·`conf.d/*.conf`만, 주석 줄 빼고. 브로커 실행 중, **실제로 열린 주소**(`ss -ltn`, 127.0.0.1에만 열리면 FAIL), **실제 접속**(익명은 거절돼야 OK, `CUBE_MQTT_PASS`를 주면 `cube` 로그인 접속까지) |
| 파이썬 | numpy · pyserial · jinja2 · requests · paho-mqtt (sounddevice는 마이크 쓸 때만). 무드등은 LED 램프(Arduino D6)라 블루투스 검사는 뺐음 |
| 장치 | dialout 그룹(Serial 권한), `/dev/ttyACM*` **전부** 읽기·쓰기(나노 + UNO면 둘), `/dev/serial/by-id/` 이름 출력 → `hub/config.json` `serial_port`·`imu_port`에 그대로, USB 마이크(`arecord -l`) |
| LLM | **도커**: sudo 없이 `docker info`, nvidia 런타임, `docker image inspect` 14주차 llama.cpp 이미지(선우 `run_llm_eval.sh`와 같음). 직접 빌드한 `llama-server`는 있든 없든 INFO. `~/jetson_kit` 해시(`SHA256SUMS`)와 `models/*.gguf` 개수, **동작 엔진** `fp16_b1.engine`(레포 `gesture/trt_results` 또는 `jetson_kit/gesture/trt_results` — 없으면 WARN, bench_trt 전이면 정상) |

## setup이 하는 것 / 안 하는 것

- **함**: **맨 먼저 시계 맞추기**(HTTP 응답의 Date 머리글 — 인증서 검사가 없어서 시계가 많이 틀려도 됨, NTP가 막힌 망에서도 됨) → 그다음 HTTPS 확인(안 되면 **오프라인 모드**로 계속, 인증서 오류면 '시계 확인' 안내), apt(mosquitto, alsa-utils, libportaudio2), `pip install --user`(여러 사람이 쓰는 젯슨, 오프라인이면 `jetson/wheels`), dialout·docker 그룹, llama.cpp 도커 이미지 받기, MQTT 비밀번호·설정 3줄·재시작, jtop
- **안 덮음**: `conf.d/cube.conf`가 이미 있고 우리 3줄과 다르면 그대로 두고 내용만 보여 줌 → 바꿔도 되면 `--force-mqtt-conf`(백업 뒤 바꿈). 비밀번호 파일이 이미 있으면 `cube` 계정만 추가(백업 뒤)
- **오프라인 모드** (인터넷 없음 또는 `--offline`): 파이썬은 `install_wheels.sh`, dialout·docker 그룹, mosquitto가 이미 깔려 있으면 설정 3줄·재시작까지 함. apt·`docker pull`·jtop은 '직접 할 것'에 남김 → 그게 필요하면 폰 핫스팟에 붙이고 다시 실행
- **안 함 (안내만)**: JetPack 구성품(TensorRT·trtexec·nvpmodel·tegrastats), nvidia 컨테이너 런타임, 전력 모드 변경, 남의 파일 지우기
- 처음 실행할 때 지금 상태를 `~/.cube_snapshot`에 적고 (전력 모드, 활성 네트워크, 그룹, mosquitto가 원래 있었는지), `/etc/mosquitto` 원본을 내용째 `~/.cube_backup/mosquitto-orig`에 복사. 바꾸는 파일은 `~/.cube_backup/<이름>.<시각>`으로 백업

## 시연 LLM 서버 (도커, 선우 `run_llm_eval.sh`와 같은 이미지)

```bash
docker run -d --name cube_demo --runtime=nvidia --network host \
  -v ~/jetson_kit/models:/models:ro \
  ghcr.io/nvidia-ai-iot/llama_cpp:r36.4-tegra-aarch64-cu126-22.04 \
  llama-server -m /models/qwen3-0.6b-cube-v4-Q8_0.gguf --jinja -c 4096 -ngl 99 --reasoning-budget 0 \
  --host 127.0.0.1 --port 8080
```

hub `config.json`의 `llm_url`(`http://127.0.0.1:8080`)과 같은 주소. 끄기: `docker rm -f cube_demo`

## 젯슨 받는 날 순서 (선우 문서 5절)

1. 연결은 **선우 노트북**으로 (USB 고정 IP가 이 노트북에만 잡혀 있음)
2. 시계부터: `sudo date -s "2026-12-09 13:05:00"` (지금 시각)
3. `bash jetson/jetson_check.sh` → FAIL이 있으면 `bash jetson/jetson_setup.sh` (인터넷 없어도 됨 — 할 수 있는 것만 하고 나머지는 '직접 할 것'으로)
   - mosquitto·llama.cpp 이미지가 없다고 나오면 그때만 **폰 핫스팟(데이터 켬)** 에 붙이고 다시: `nmcli dev wifi connect "<이름>" password "<비밀번호>"` (교내 Wi-Fi는 로그인 페이지에 막힘)
4. `jetson_kit` 복사 → `bash jetson/jetson_check.sh`의 `kit` 줄이 OK(해시 일치, `SHA256SUMS`는 선우 `make_kit.py`가 만듦)인지
5. dialout·docker 그룹·jtop을 새로 깔았으면 **다시 로그인**한 뒤 점검 한 번 더
6. 그다음은 측정(TensorRT 벤치 → 전체 루프 → LLM 채점 8회, `run_llm_eval.sh`)

## 반납 전 되돌리기

`~/.cube_snapshot`를 보고:
- 전력 모드: `sudo nvpmodel -m <원래 번호>`
- 네트워크: 추가한 핫스팟 연결 지우기 `nmcli con delete "<핫스팟 이름>"`
- MQTT:
  - 원래 mosquitto가 **있었으면** 원본으로: `sudo rm -rf /etc/mosquitto && sudo cp -a ~/.cube_backup/mosquitto-orig /etc/mosquitto && sudo systemctl restart mosquitto`
  - 원래 **없었으면**: `sudo systemctl disable --now mosquitto`, 우리 설정 `sudo rm /etc/mosquitto/conf.d/cube.conf /etc/mosquitto/passwd`
- 도커: `docker rm -f cube_demo`, 원래 docker 그룹이 아니었으면 `sudo gpasswd -d $USER docker`
- 파이썬 패키지: `bash jetson/uninstall_wheels.sh` — `install_wheels.sh`가 새로 깐 것만 지움(기록 `~/.cube_backup/wheels_installed.txt`, 먼저 `--dry-run`으로 보기). 설치 전 `pip --user` 목록은 `~/.cube_snapshot`에
- 결과 파일(로그·측정 JSON) 챙기기

## 확인한 것 (12/7, 오프라인 모드)

- 맥에서 `jetson_setup.sh --offline --dry-run`: 파이썬은 `install_wheels.sh`(없는 5개 골라 냄), apt·jtop·mosquitto 설정은 '직접 할 것'으로, 끝나는 코드 0
- `jetson_check.sh`에 블루투스 줄 없음, 파이썬 5개만 검사
- `/dev/ttyACM*` 여러 개·`/dev/serial/by-id` 출력은 맥에 장치가 없어서 젯슨에서 처음 확인

## 확인한 것 (12/7, PR #12 리뷰 반영)

가짜 명령(curl·sudo·date·ss·mosquitto_pub·docker)을 PATH 앞에 두고 `CUBE_MQ_DIR`(시험용, 설정 폴더 위치)로 맥에서 돌림:
- 설정 OK + 0.0.0.0 열림 + 익명 거절 → mosq_conf·listen·auth OK
- `listener 1883 127.0.0.1` + 인증 줄은 `.bak`에만 + 익명 됨 → conf·listen·auth 셋 다 FAIL, 주석 처리된 설정 → FAIL
- `CUBE_MQTT_PASS` 틀림 → auth FAIL, docker 권한 없음 → docker_group FAIL, 이미지 없음 → setup이 `docker pull`
- 기존 `cube.conf`(listener 2883) → setup이 안 덮고 안내, `--force-mqtt-conf` → `~/.cube_backup/cube.conf.<시각>` 백업 뒤 바꿈, `mosquitto-orig`에 원본 그대로
- 기존 비밀번호 파일 → 백업 뒤 `cube`만 추가
- pypi 인증서 오류(curl 60) → 시계부터 맞춘 뒤 '시계 확인' 안내, 연결 안 됨(curl 6) → '핫스팟' 안내 (12/7부터는 둘 다 멈추지 않고 오프라인 모드로 계속)
- 마지막 점검 FAIL 8개 → setup 끝나는 코드 8 (안내문을 찍어도 유지), `--dry-run`은 0
- `jetson_kit/models/*.gguf` 2개 + 해시 → `kit` OK, GGUF 2개

## 확인한 것 (12/6)

- 맥(bash 3.2)에서 `jetson_check.sh`: 젯슨 항목(L4T·TensorRT·trtexec·nvpmodel·tegrastats)과 없는 패키지·bluez·mosquitto·dialout이 **FAIL로 제대로 찍힘**, 있는 패키지는 OK와 버전, 끝나는 코드 15 = FAIL 개수
- `jetson_setup.sh --dry-run`: FAIL 키에 맞는 apt·pip·설정 명령만 골라냄, 못 까는 것은 "직접 할 것"으로
- **실제 젯슨(우분투)에서는 아직 안 돌려 봄** — 받는 날 처음 돌릴 때 출력 그대로 단톡에 공유
