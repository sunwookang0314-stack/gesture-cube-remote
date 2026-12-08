#!/usr/bin/env bash
# jetson_check.sh에서 FAIL·WARN 난 것만 한 번에 설치·설정하고, 끝나면 점검을 다시 돌린다.
#
#   bash jetson/jetson_setup.sh                 # 설치 (sudo 비밀번호 물어봄)
#   bash jetson/jetson_setup.sh --dry-run       # 무엇을 할지 명령만 보여 줌
#   bash jetson/jetson_setup.sh --mqtt-user cube
#   bash jetson/jetson_setup.sh --force-mqtt-conf   # 이미 있는 cube.conf가 우리 것과 달라도 백업하고 바꿈
#   bash jetson/jetson_setup.sh --offline       # 인터넷 확인 없이 오프라인으로
#
# 인터넷이 없으면(교내 Wi-Fi 로그인 페이지, 핫스팟 없음) 멈추지 않고 오프라인으로 할 수 있는 것만 한다:
#   파이썬 = jetson/wheels (install_wheels.sh), dialout·docker 그룹, mosquitto가 이미 있으면 설정 3줄.
#   apt(mosquitto 등)·docker pull·jtop은 '직접 할 것'에 남김 → 필요하면 폰 핫스팟(모바일 데이터 켬)에 붙이고 다시
#   nmcli dev wifi connect "<핫스팟 이름>" password "<비밀번호>"
# 여러 사람이 쓰는 젯슨이라 파이썬 패키지는 pip --user 로만 깐다.
# 처음 실행할 때 지금 상태(전력 모드·네트워크·그룹)를 ~/.cube_snapshot 에, /etc/mosquitto 원본을 ~/.cube_backup 에 둠
# → 반납 전에 되돌릴 때 씀 (jetson/README.md '반납 전 되돌리기').
# 끝나는 코드 = 마지막 점검의 FAIL 개수 (--dry-run이면 0).
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
DRY=0; FORCE_MQ=0; MQTT_USER=cube; OFFLINE=0
LLAMA_IMG="ghcr.io/nvidia-ai-iot/llama_cpp:r36.4-tegra-aarch64-cu126-22.04"   # jetson_check.sh와 같음
BACKUP="$HOME/.cube_backup"
MQ_DIR="${CUBE_MQ_DIR:-/etc/mosquitto}"                # 시험할 때만 바꿈
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --force-mqtt-conf) FORCE_MQ=1 ;;
    --offline) OFFLINE=1 ;;
    --mqtt-user) MQTT_USER="$2"; shift ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
  esac
  shift
done

run() { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
have() { command -v "$1" >/dev/null 2>&1; }
NOTES=""
note() { NOTES="${NOTES}  - $*
"; }

# ---------- 0. 시각 → 인터넷 ----------
# 젯슨은 부팅 때마다 시계가 밀림. 시계가 많이 틀리면 HTTPS 인증서 검사가 실패해서 apt·pip·docker가 다 막힘
# → HTTPS를 쓰기 전에 먼저 맞춤. 시각은 인증서 검사가 없는 HTTP 응답의 Date 머리글에서 읽음 (NTP가 막힌 망에서도 됨).
web_date() {
  local hd
  hd=$(curl -sI -m 8 http://www.google.com 2>/dev/null | tr -d '\r' | sed -n 's/^[Dd]ate: //p' | head -1)
  [ -z "$hd" ] && hd=$(curl -skI -m 8 https://www.google.com 2>/dev/null | tr -d '\r' | sed -n 's/^[Dd]ate: //p' | head -1)  # -k: 시각만 읽음
  echo "$hd"
}
hd=""; [ "$OFFLINE" = 0 ] && hd=$(web_date)
if [ -n "$hd" ] && date -d "$hd" +%s >/dev/null 2>&1; then
  skew=$(( $(date -d "$hd" +%s) - $(date +%s) ))
  if [ "${skew#-}" -gt 30 ]; then
    echo "시계가 ${skew}초 어긋남 → 맞춤"
    run sudo date -s "$hd"
  else
    echo "시계 OK (차이 ${skew}초)"
  fi
else
  note "time: 웹 시각을 못 받음 — sudo date -s 'YYYY-MM-DD HH:MM:SS' 로 직접 (지금 $(date '+%F %T'))"
fi

if [ "$OFFLINE" = 0 ]; then
  curl -sI -m 8 -o /dev/null https://pypi.org/simple/pip/; rc=$?   # 머리글만 (pypi.org/simple/ 자체는 50MB 목록이라 핫스팟이면 8초 안에 못 받음)
  case "$rc" in
    0) ;;
    28)
      echo "인터넷이 느림 (8초 안에 pypi 응답 없음, curl 28) → 오프라인으로 진행"
      note "net: 느림 — 핫스팟 신호를 확인하고 다시 실행하면 apt·docker pull까지 됨"
      OFFLINE=1 ;;
    35|51|58|59|60|77|80|82|83|90|91)
      echo "HTTPS 인증서 확인 실패 (curl $rc) — 대개 시계가 틀려서임. 지금 젯슨 시각: $(date '+%F %T %Z')"
      echo "→ 오프라인으로 진행. 인터넷으로 설치하려면 sudo date -s 'YYYY-MM-DD HH:MM:SS' 로 맞춘 뒤 다시"
      note "net: HTTPS 인증서 실패 — 시계를 맞추고 다시 실행하면 apt·docker pull까지 됨 (시각이 맞는데도 이러면 교내망 → 폰 핫스팟)"
      OFFLINE=1 ;;
    *)
      echo "인터넷이 안 됨 (curl $rc) → 오프라인으로 할 수 있는 것만 함"
      OFFLINE=1 ;;
  esac
fi
[ "$OFFLINE" = 1 ] && echo "오프라인 모드: 파이썬은 jetson/wheels, apt·docker pull·jtop은 건너뛰고 안내만"

# ---------- 1. 되돌리기용 기록 ----------
SNAP="$HOME/.cube_snapshot"
if [ ! -f "$SNAP" ] && [ "$DRY" = 0 ]; then
  {
    echo "# jetson_setup.sh 처음 실행 전 상태 — $(date '+%F %T')"
    echo "## nvpmodel"; nvpmodel -q 2>/dev/null
    echo "## 활성 네트워크"; nmcli -t -f NAME,TYPE,DEVICE con show --active 2>/dev/null
    echo "## 그룹"; id -nG
    echo "## mosquitto 설치돼 있었나"; (have mosquitto || [ -x /usr/sbin/mosquitto ]) && echo yes || echo no
    echo "## $MQ_DIR/conf.d"; ls $MQ_DIR/conf.d 2>/dev/null
    echo "## docker 그룹"; id -nG | tr ' ' '\n' | grep -qx docker && echo yes || echo no
    echo "## pip --user (설치 전)"; python3 -m pip list --user --format=freeze 2>/dev/null
  } > "$SNAP"
  echo "지금 상태를 $SNAP 에 적어 둠 (반납 전에 되돌릴 때 봄)"
  if [ -d $MQ_DIR ]; then                     # 설정 파일 내용까지 원본 그대로 (파일 이름만으론 못 되돌림)
    mkdir -p "$BACKUP"
    sudo cp -a $MQ_DIR "$BACKUP/mosquitto-orig" && echo "$MQ_DIR 원본을 $BACKUP/mosquitto-orig 에 복사"
  fi
fi

# ---------- 2. 무엇이 모자란지 ----------
KEYS=$(bash "$HERE/jetson_check.sh" --keys)
echo "점검에서 모자란 것:"; echo "${KEYS:-  (없음)}" | sed 's/^/  /'
JP=""; APT=""; PIP=""; DO_JTOP=0; DO_DIALOUT=0; DO_MQTT_CONF=0; DO_MQTT_RUN=0; DO_DOCKER_GROUP=0; DO_PULL=0
while read -r lv key; do
  [ -z "${key:-}" ] && continue
  case "$key" in
    pip:sounddevice) PIP="$PIP sounddevice"; APT="$APT libportaudio2" ;;
    pip:*) PIP="$PIP ${key#pip:}" ;;
    mosquitto) APT="$APT mosquitto mosquitto-clients"; DO_MQTT_CONF=1; DO_MQTT_RUN=1 ;;
    mosq_conf|mosq_listen|mosq_auth) DO_MQTT_CONF=1; DO_MQTT_RUN=1 ;;
    mosq_running) DO_MQTT_RUN=1 ;;
    jtop) DO_JTOP=1 ;;
    dialout) DO_DIALOUT=1 ;;
    mic) APT="$APT alsa-utils" ;;
    docker_group) DO_DOCKER_GROUP=1; DO_PULL=1 ;;      # 그룹이 없으면 이미지 확인도 못 했음
    llama_img) DO_PULL=1 ;;
    docker) note "docker: 데몬이 안 돌거나 없음 — sudo systemctl start docker, 없으면 JetPack 구성 확인 (14주차 때 쓴 것)" ;;
    docker_gpu) note "docker_gpu: nvidia 런타임 없음 — sudo apt install nvidia-container-toolkit 은 선우와 상의" ;;
    time) ;;   # 맨 앞에서 맞춤
    l4t|python|trt_py|trtexec|nvpmodel|tegrastats) JP="$JP $key" ;;
    disk) note "disk: 홈 여유 10GB 미만 — 지난 사람 파일은 지우지 말고 담당 조교·교수님께 문의" ;;
    kit) note "kit: 선우 노트북에서 jetson_kit 복사 → 해시 확인 (scp -r jetson_kit 사용자@젯슨IP:~/)" ;;
    arduino) note "arduino: Arduino USB 꽂고 ls /dev/ttyACM* 확인" ;;
    *) note "$key: 수동 확인" ;;
  esac
done <<EOF
$KEYS
EOF
[ -n "$JP" ] && note "JetPack 구성품 없음:$JP — 여기서 안 깖. JetPack 버전부터 확인 (sudo apt install nvidia-jetpack 은 용량·시간이 커서 선우와 상의)"

# ---------- 3. apt ----------
if [ -n "$APT" ] && [ "$OFFLINE" = 1 ]; then
  note "apt:$APT — 인터넷이 필요함 (폰 핫스팟에 붙이고 다시 실행)"
elif [ -n "$APT" ]; then
  run sudo apt-get update
  # shellcheck disable=SC2086
  run sudo apt-get install -y $APT
fi

# ---------- 4. pip (--user) ----------
if [ -n "$PIP" ] && [ "$OFFLINE" = 1 ]; then
  if [ "$DRY" = 1 ]; then echo "+ bash $HERE/install_wheels.sh"; bash "$HERE/install_wheels.sh" --dry-run; else run bash "$HERE/install_wheels.sh"; fi
  echo "$PIP" | grep -q sounddevice && note "pip:sounddevice — wheels에 없음 (마이크 쓸 때만, 인터넷 필요)"
elif [ -n "$PIP" ]; then
  # shellcheck disable=SC2086
  run python3 -m pip install --user -U $PIP
fi

# ---------- 5. jtop ----------
if [ "$DO_JTOP" = 1 ] && [ "$OFFLINE" = 1 ]; then
  note "jtop: 인터넷이 필요함 — 없어도 tegrastats로 측정은 됨 (시연 화면용일 뿐)"
elif [ "$DO_JTOP" = 1 ]; then
  run sudo -H python3 -m pip install -U jetson-stats   # jtop은 서비스라 시스템 pip로 (공식 설치 방법)
  note "jtop: 처음 설치하면 다시 로그인(또는 재부팅)해야 jtop이 뜸"
fi

# ---------- 6. Serial 권한 ----------
if [ "$DO_DIALOUT" = 1 ]; then
  run sudo usermod -aG dialout "$USER"
  note "dialout: 로그아웃 후 다시 로그인해야 적용 (급하면 newgrp dialout)"
fi

# ---------- 7. MQTT (7장) ----------
# 이미 있는 설정은 덮지 않음: cube.conf가 우리 것과 다르면 멈추고 안내 (--force-mqtt-conf면 백업 뒤 바꿈)
CUBE_CONF=$MQ_DIR/conf.d/cube.conf
WANT_CONF='listener 1883
allow_anonymous false
password_file /etc/mosquitto/passwd'
if [ "$DO_MQTT_CONF" = 1 ] && ! have mosquitto_passwd; then
  note "mosquitto: 설치가 안 돼 있어서 설정 3줄을 못 씀 — 인터넷 될 때 다시 실행 (폰 MQTT가 이게 있어야 됨)"
  DO_MQTT_CONF=0; DO_MQTT_RUN=0
fi
if [ "$DO_MQTT_CONF" = 1 ]; then
  TS=$(date +%Y%m%d-%H%M%S)
  run sudo mkdir -p $MQ_DIR/conf.d
  if [ ! -f $MQ_DIR/passwd ]; then
    echo "MQTT 비밀번호를 정함 (폰 앱·hub의 CUBE_MQTT_PASS에도 같은 아이디 '$MQTT_USER'·비밀번호)"
    run sudo mosquitto_passwd -c $MQ_DIR/passwd "$MQTT_USER"
    run sudo chown root:mosquitto $MQ_DIR/passwd
    run sudo chmod 0640 $MQ_DIR/passwd
  elif [ "$DRY" = 1 ]; then
    echo "(dry-run: 기존 $MQ_DIR/passwd 에 '$MQTT_USER'가 있는지는 sudo가 필요해서 건너뜀 — 없으면 그 계정만 추가함)"
  elif ! sudo grep -q "^${MQTT_USER}:" "$MQ_DIR/passwd"; then
    run mkdir -p "$BACKUP"; run sudo cp -a $MQ_DIR/passwd "$BACKUP/passwd.$TS"
    echo "기존 비밀번호 파일에 '$MQTT_USER'만 추가 (다른 계정은 그대로)"
    run sudo mosquitto_passwd $MQ_DIR/passwd "$MQTT_USER"
  fi
  if [ -f "$CUBE_CONF" ] && [ "$(cat "$CUBE_CONF" 2>/dev/null)" != "$WANT_CONF" ] && [ "$FORCE_MQ" = 0 ]; then
    echo "! $CUBE_CONF 가 이미 있고 우리 설정과 다름 → 안 덮음. 지금 내용:"
    sed 's/^/    /' "$CUBE_CONF"
    note "mosq_conf: 기존 $CUBE_CONF 를 그대로 둠 — 누구 것인지 확인한 뒤 바꿔도 되면 --force-mqtt-conf (백업 뒤 바꿈)"
  elif [ ! -f "$CUBE_CONF" ] || [ "$(cat "$CUBE_CONF" 2>/dev/null)" != "$WANT_CONF" ]; then
    if [ -f "$CUBE_CONF" ]; then
      run mkdir -p "$BACKUP"; run sudo cp -a "$CUBE_CONF" "$BACKUP/cube.conf.$TS"
      echo "기존 $CUBE_CONF 를 $BACKUP/cube.conf.$TS 로 백업"
    fi
    echo "+ $CUBE_CONF 에 설정 3줄"
    [ "$DRY" = 0 ] && printf '%s\n' "$WANT_CONF" | sudo tee "$CUBE_CONF" >/dev/null
  else
    echo "$CUBE_CONF 는 이미 우리 설정 — 점검이 FAIL이면 다른 설정 파일이 1883·익명 허용을 덮는지 확인"
    note "mosq_conf: cube.conf는 맞는데 점검이 FAIL — grep -rn 'listener\|allow_anonymous' $MQ_DIR/ 로 충돌 찾기"
  fi
fi
if [ "$DO_MQTT_RUN" = 1 ]; then
  run sudo systemctl enable mosquitto
  run sudo systemctl restart mosquitto
fi

# ---------- 8. 도커 · llama.cpp 이미지 (LLM 서버는 도커로, 선우 run_llm_eval.sh와 같음) ----------
DSUDO=""
if [ "$DO_DOCKER_GROUP" = 1 ]; then
  run sudo usermod -aG docker "$USER"
  note "docker_group: 다시 로그인해야 sudo 없이 docker가 됨 (급하면 newgrp docker)"
  DSUDO="sudo"                                     # 이번 실행에선 그룹이 아직 안 먹으니 sudo로 받음
fi
if [ "$DO_PULL" = 1 ] && [ "$OFFLINE" = 1 ] && [ "$DO_DOCKER_GROUP" = 1 ]; then
  note "llama_img: docker 권한이 없어서 이미지가 있는지 아직 모름 — 다시 로그인 뒤 check (없으면 핫스팟으로 docker pull)"
elif [ "$DO_PULL" = 1 ] && [ "$OFFLINE" = 1 ]; then
  note "llama_img: 이미지가 없는데 인터넷이 없음 — 핫스팟으로 docker pull (몇 GB)"
elif [ "$DO_PULL" = 1 ]; then
  echo "llama.cpp 이미지 받기 (몇 GB, 핫스팟 데이터 주의)"
  run $DSUDO docker pull "$LLAMA_IMG"
fi

# ---------- 9. 다시 점검 ----------
echo
RC=0
if [ "$DRY" = 1 ]; then
  echo "(--dry-run: 실제로는 아무것도 안 바꿈)"
else
  bash "$HERE/jetson_check.sh"; RC=$?               # 안내문을 찍어도 점검 결과가 사라지지 않게
fi
if [ -n "$NOTES" ]; then
  echo
  echo "직접 할 것:"
  printf '%s' "$NOTES"
fi
exit "$RC"
