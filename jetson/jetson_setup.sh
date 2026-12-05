#!/usr/bin/env bash
# jetson_check.sh에서 FAIL·WARN 난 것만 한 번에 설치·설정하고, 끝나면 점검을 다시 돌린다.
#
#   bash jetson/jetson_setup.sh                 # 설치 (sudo 비밀번호 물어봄)
#   bash jetson/jetson_setup.sh --dry-run       # 무엇을 할지 명령만 보여 줌
#   bash jetson/jetson_setup.sh --build-llama   # llama-server가 없으면 CUDA로 빌드 (약 20~40분)
#   bash jetson/jetson_setup.sh --mqtt-user cube
#
# 먼저: 교내 Wi-Fi(HANSUNG-INFO)는 로그인 페이지 때문에 apt·pip가 막힘 → **폰 핫스팟(모바일 데이터 켬)** 에 연결
#   nmcli dev wifi connect "<핫스팟 이름>" password "<비밀번호>"
# 여러 사람이 쓰는 젯슨이라 파이썬 패키지는 pip --user 로만 깐다.
# 처음 실행할 때 지금 상태(전력 모드·네트워크·그룹)를 ~/.cube_snapshot 에 적어 둠 → 반납 전에 되돌릴 때 봄.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
DRY=0; BUILD_LLAMA=0; MQTT_USER=cube
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --build-llama) BUILD_LLAMA=1 ;;
    --mqtt-user) MQTT_USER="$2"; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
  esac
  shift
done

run() { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
have() { command -v "$1" >/dev/null 2>&1; }
NOTES=""
note() { NOTES="${NOTES}  - $*
"; }

# ---------- 0. 인터넷 ----------
if ! curl -s -m 8 -o /dev/null https://pypi.org/simple/; then
  echo "인터넷이 안 됨. 교내 Wi-Fi는 로그인 페이지에 막혀서 설치가 안 됨."
  echo "폰 핫스팟(모바일 데이터 켬)에 연결한 뒤 다시: nmcli dev wifi connect \"<이름>\" password \"<비밀번호>\""
  exit 1
fi

# ---------- 1. 되돌리기용 기록 ----------
SNAP="$HOME/.cube_snapshot"
if [ ! -f "$SNAP" ] && [ "$DRY" = 0 ]; then
  {
    echo "# jetson_setup.sh 처음 실행 전 상태 — $(date '+%F %T')"
    echo "## nvpmodel"; nvpmodel -q 2>/dev/null
    echo "## 활성 네트워크"; nmcli -t -f NAME,TYPE,DEVICE con show --active 2>/dev/null
    echo "## 그룹"; id -nG
    echo "## mosquitto 설치돼 있었나"; (have mosquitto || [ -x /usr/sbin/mosquitto ]) && echo yes || echo no
    echo "## /etc/mosquitto/conf.d"; ls /etc/mosquitto/conf.d 2>/dev/null
  } > "$SNAP"
  echo "지금 상태를 $SNAP 에 적어 둠 (반납 전에 되돌릴 때 봄)"
fi

# ---------- 2. 무엇이 모자란지 ----------
KEYS=$(bash "$HERE/jetson_check.sh" --keys)
echo "점검에서 모자란 것:"; echo "${KEYS:-  (없음)}" | sed 's/^/  /'
JP=""; CU=""; APT=""; PIP=""; DO_BT=0; DO_JTOP=0; DO_DIALOUT=0; DO_MQTT_CONF=0; DO_MQTT_RUN=0; DO_LLAMA=0
while read -r lv key; do
  [ -z "${key:-}" ] && continue
  case "$key" in
    pip:sounddevice) PIP="$PIP sounddevice"; APT="$APT libportaudio2" ;;
    pip:*) PIP="$PIP ${key#pip:}" ;;
    mosquitto) APT="$APT mosquitto mosquitto-clients"; DO_MQTT_CONF=1; DO_MQTT_RUN=1 ;;
    mosq_conf) DO_MQTT_CONF=1; DO_MQTT_RUN=1 ;;
    mosq_running) DO_MQTT_RUN=1 ;;
    ble) APT="$APT bluez"; DO_BT=1 ;;
    jtop) DO_JTOP=1 ;;
    dialout) DO_DIALOUT=1 ;;
    mic) APT="$APT alsa-utils" ;;
    llama) DO_LLAMA=1 ;;
    time) ;;   # 아래에서 늘 맞춤
    l4t|python|trt_py|trtexec|nvpmodel|tegrastats) JP="$JP $key" ;;
    cuda|cuda_py) CU="$CU $key" ;;
    disk) note "disk: 홈 여유 공간 부족 — 지난 사람 파일은 지우지 말고 담당 조교·교수님께 문의" ;;
    kit) note "kit: 선우 노트북에서 jetson_kit 복사 → 해시 확인 (scp -r jetson_kit 사용자@젯슨IP:~/)" ;;
    arduino) note "arduino: Arduino USB 꽂고 ls /dev/ttyACM* 확인" ;;
    ble_scan) note "ble_scan: 무드등 전원 켜고 bash jetson/jetson_check.sh 다시" ;;
    *) note "$key: 수동 확인" ;;
  esac
done <<EOF
$KEYS
EOF
[ -n "$JP" ] && note "JetPack 구성품 없음:$JP — 여기서 안 깖. JetPack 버전부터 확인 (sudo apt install nvidia-jetpack 은 용량·시간이 커서 선우와 상의)"
[ -n "$CU" ] && note "CUDA 관련 없음:$CU — TensorRT 추론 스크립트가 필요로 하면 선우와 상의 (pip install --user cuda-python)"

# ---------- 3. apt ----------
if [ -n "$APT" ]; then
  run sudo apt-get update
  # shellcheck disable=SC2086
  run sudo apt-get install -y $APT
fi

# ---------- 4. pip (--user) ----------
if [ -n "$PIP" ]; then
  # shellcheck disable=SC2086
  run python3 -m pip install --user -U $PIP
fi

# ---------- 5. 블루투스 ----------
if [ "$DO_BT" = 1 ]; then
  run sudo systemctl enable --now bluetooth
  have rfkill && run sudo rfkill unblock bluetooth
  run bluetoothctl power on
fi

# ---------- 6. jtop ----------
if [ "$DO_JTOP" = 1 ]; then
  run sudo -H python3 -m pip install -U jetson-stats   # jtop은 서비스라 시스템 pip로 (공식 설치 방법)
  note "jtop: 처음 설치하면 다시 로그인(또는 재부팅)해야 jtop이 뜸"
fi

# ---------- 7. Serial 권한 ----------
if [ "$DO_DIALOUT" = 1 ]; then
  run sudo usermod -aG dialout "$USER"
  note "dialout: 로그아웃 후 다시 로그인해야 적용 (급하면 newgrp dialout)"
fi

# ---------- 8. MQTT (7장) ----------
if [ "$DO_MQTT_CONF" = 1 ]; then
  run sudo mkdir -p /etc/mosquitto/conf.d
  if [ ! -f /etc/mosquitto/passwd ]; then
    echo "MQTT 비밀번호를 정함 (폰 앱에도 같은 아이디 '$MQTT_USER'·비밀번호를 넣음)"
    run sudo mosquitto_passwd -c /etc/mosquitto/passwd "$MQTT_USER"
  fi
  run sudo chown root:mosquitto /etc/mosquitto/passwd
  run sudo chmod 0640 /etc/mosquitto/passwd
  echo "+ /etc/mosquitto/conf.d/cube.conf 에 설정 3줄"
  if [ "$DRY" = 0 ]; then
    printf 'listener 1883\nallow_anonymous false\npassword_file /etc/mosquitto/passwd\n' | sudo tee /etc/mosquitto/conf.d/cube.conf >/dev/null
  fi
fi
if [ "$DO_MQTT_RUN" = 1 ]; then
  run sudo systemctl enable mosquitto
  run sudo systemctl restart mosquitto
fi

# ---------- 9. 시각 (늘) ----------
# 젯슨은 부팅 때마다 시계가 밀림 → 인터넷 있을 때 웹 서버 Date 머리글로 맞춤 (NTP가 막힌 망에서도 됨)
hd=$(curl -sI -m 8 https://www.google.com | tr -d '\r' | sed -n 's/^[Dd]ate: //p' | head -1)
if [ -n "$hd" ] && date -d "$hd" +%s >/dev/null 2>&1; then
  skew=$(( $(date -d "$hd" +%s) - $(date +%s) ))
  if [ "${skew#-}" -gt 30 ]; then
    echo "시계가 ${skew}초 어긋남"
    run sudo date -s "$hd"
  else
    echo "시계 OK (차이 ${skew}초)"
  fi
else
  note "time: 웹 시각을 못 받음 — sudo date -s 'YYYY-MM-DD HH:MM:SS' 로 직접"
fi

# ---------- 10. llama-server ----------
if [ "$DO_LLAMA" = 1 ]; then
  if [ "$BUILD_LLAMA" = 1 ]; then
    APTB=""
    have cmake || APTB="$APTB cmake"
    have git || APTB="$APTB git"
    # shellcheck disable=SC2086
    [ -n "$APTB" ] && run sudo apt-get install -y $APTB build-essential
    [ -d "$HOME/llama.cpp" ] || run git clone --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"
    run cmake -S "$HOME/llama.cpp" -B "$HOME/llama.cpp/build" -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
    run cmake --build "$HOME/llama.cpp/build" --config Release -j"$(nproc 2>/dev/null || echo 4)" --target llama-server
  else
    note "llama: 수업(14주차) 때 빌드해 둔 llama.cpp가 있는지 먼저 찾기 (find / -name llama-server 2>/dev/null) → 있으면 LLAMA_SERVER=경로, 없으면 --build-llama"
  fi
fi

# ---------- 11. 다시 점검 ----------
echo
if [ "$DRY" = 1 ]; then
  echo "(--dry-run: 실제로는 아무것도 안 바꿈)"
else
  bash "$HERE/jetson_check.sh"
fi
if [ -n "$NOTES" ]; then
  echo
  echo "직접 할 것:"
  printf '%s' "$NOTES"
fi
