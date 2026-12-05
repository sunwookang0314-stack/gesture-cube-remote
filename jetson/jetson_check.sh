#!/usr/bin/env bash
# 젯슨 받자마자 돌리는 점검. 항목마다 한 줄: OK / FAIL(꼭 필요한데 없음) / WARN(없어도 되지만 확인) / INFO
#
#   bash jetson/jetson_check.sh                 # 점검표
#   bash jetson/jetson_check.sh --kit ~/jetson_kit   # 선우 jetson_kit 위치가 다르면
#   bash jetson/jetson_check.sh --keys          # FAIL·WARN 키만 (jetson_setup.sh가 씀)
#
# FAIL이 있으면 → 폰 핫스팟(데이터 켬)에 붙이고 bash jetson/jetson_setup.sh
# 끝나는 코드 = FAIL 개수. 맥·일반 리눅스에서 돌리면 젯슨 항목이 FAIL로 찍히는 게 정상.
set -u

MODE=print
KIT="${HOME}/jetson_kit"
while [ $# -gt 0 ]; do
  case "$1" in
    --keys) MODE=keys ;;
    --kit) KIT="$2"; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
  esac
  shift
done

NF=0; NW=0
say() {  # 수준 키 설명
  local lv="$1" key="$2"; shift 2
  [ "$lv" = FAIL ] && NF=$((NF + 1))
  [ "$lv" = WARN ] && NW=$((NW + 1))
  if [ "$MODE" = keys ]; then
    if [ "$lv" = FAIL ] || [ "$lv" = WARN ]; then echo "$lv $key"; fi
    return 0
  fi
  printf '[%-4s] %-16s %s\n' "$lv" "$key" "$*"
}
have() { command -v "$1" >/dev/null 2>&1; }
tmo() { local s="$1"; shift; if have timeout; then timeout "$s" "$@"; else "$@"; fi; }
py() { python3 -c "$1" 2>/dev/null; }
section() { [ "$MODE" = print ] && printf '\n== %s ==\n' "$1"; return 0; }

[ "$MODE" = print ] && echo "젯슨 점검 — $(hostname) · $(date '+%F %T')"

# ---------------- 보드·성능 ----------------
section "보드 · TensorRT · 전력"
if [ -f /etc/nv_tegra_release ]; then
  say OK l4t "$(head -1 /etc/nv_tegra_release | sed 's/^# //' | cut -c1-70)"
  jp=$(dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null)
  [ -n "$jp" ] && say INFO jetpack "nvidia-jetpack $jp"
else
  say FAIL l4t "젯슨이 아님 (/etc/nv_tegra_release 없음)"
fi

if have python3 && py 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)'; then
  say OK python "$(python3 --version 2>&1)"
else
  say FAIL python "python3 3.8 이상 없음"
fi

v=$(py 'import tensorrt as t; print(t.__version__)')
if [ -n "$v" ]; then say OK trt_py "tensorrt $v (python)"; else say FAIL trt_py "python3 -c 'import tensorrt' 실패"; fi

TRTEXEC=""
for p in "$(command -v trtexec 2>/dev/null)" /usr/src/tensorrt/bin/trtexec; do
  [ -n "$p" ] && [ -x "$p" ] && { TRTEXEC="$p"; break; }
done
if [ -n "$TRTEXEC" ]; then say OK trtexec "$TRTEXEC"; else say FAIL trtexec "trtexec 없음 (보통 /usr/src/tensorrt/bin/trtexec)"; fi

if [ -x /usr/local/cuda/bin/nvcc ]; then
  say OK cuda "$(/usr/local/cuda/bin/nvcc --version | tail -1 | cut -c1-60)"
else
  say WARN cuda "nvcc 없음 (/usr/local/cuda) — TensorRT만 쓰면 괜찮음"
fi
if py 'import pycuda' || py 'import cuda'; then
  say OK cuda_py "pycuda 또는 cuda-python 있음"
else
  say WARN cuda_py "pycuda·cuda-python 없음 — TensorRT python 추론 스크립트가 쓰는지 선우에게 확인"
fi

if have nvpmodel; then
  say OK nvpmodel "$(nvpmodel -q 2>/dev/null | grep -i 'power mode' | head -1)"
else
  say FAIL nvpmodel "nvpmodel 없음 (전력 모드 확인 불가)"
fi
if have tegrastats || [ -x /usr/bin/tegrastats ]; then say OK tegrastats "전력·메모리 기록 가능"; else say FAIL tegrastats "tegrastats 없음 (9장 전력 측정)"; fi
if have jtop; then say OK jtop "시연 화면용"; else say WARN jtop "jtop 없음 (시연 8장 1번 '온디바이스 증명' 화면)"; fi

# ---------------- 저장공간·메모리·시각 ----------------
section "저장공간 · 메모리 · 시각 · 네트워크"
free_kb=$(df -Pk "$HOME" | awk 'NR==2{print $4}')
free_gb=$((free_kb / 1024 / 1024))
if [ "$free_kb" -ge $((5 * 1024 * 1024)) ]; then
  say OK disk "홈 여유 ${free_gb}GB (GGUF 4개 약 2GB + 엔진)"
else
  say FAIL disk "홈 여유 ${free_gb}GB — 5GB 이상 필요 (GGUF 4개 약 2GB + 엔진·로그)"
fi
if [ -r /proc/meminfo ]; then
  mt=$(awk '/MemTotal/{printf "%.1f", $2/1048576}' /proc/meminfo)
  sw=$(awk '/SwapTotal/{printf "%.1f", $2/1048576}' /proc/meminfo)
  say INFO mem "RAM ${mt}GB · 스왑 ${sw}GB"
fi
yr=$(date +%Y)
if [ "$yr" -ge 2026 ]; then
  say OK time "$(date '+%F %T %Z') — 실제 시각과 다르면 setup이 맞춤 (낮/밤 판단에 들어감)"
else
  say FAIL time "$(date '+%F %T') — 시계가 밀림 (젯슨은 부팅 때마다), 낮/밤 판단이 틀어짐"
fi
if tmo 4 ping -c 1 8.8.8.8 >/dev/null 2>&1; then
  say INFO net "인터넷 됨 — 설치는 가능, 시연 때는 끊어야 함 (8장 1번)"
else
  say INFO net "인터넷 없음 — 설치하려면 폰 핫스팟(모바일 데이터 켬)에 연결"
fi

# ---------------- 블루투스 (무드등) ----------------
section "블루투스 · MQTT · 장치"
if have bluetoothctl; then
  n=$(tmo 5 bluetoothctl list 2>/dev/null | grep -c Controller)
  if [ "$n" -ge 1 ]; then
    if tmo 5 bluetoothctl show 2>/dev/null | grep -q "Powered: yes"; then
      say OK ble "블루투스 컨트롤러 켜짐"
      if py 'import bleak'; then
        found=$(tmo 12 python3 - <<'EOF' 2>/dev/null
import asyncio
from bleak import BleakScanner
print(len(asyncio.run(BleakScanner.discover(timeout=5))))
EOF
)
        if [ "${found:-0}" -ge 1 ]; then say OK ble_scan "BLE 기기 ${found}개 보임 (bleak)"; else say WARN ble_scan "BLE 스캔에서 기기 0개 — 무드등 켜고 다시"; fi
      fi
    else
      say FAIL ble "블루투스 컨트롤러가 꺼져 있음"
    fi
  else
    say FAIL ble "블루투스 컨트롤러 없음 → USB 블루투스 동글 필요 (2.7)"
  fi
else
  say FAIL ble "bluetoothctl 없음 (bluez)"
fi

# ---------------- MQTT (7장) ----------------
if have mosquitto || [ -x /usr/sbin/mosquitto ]; then
  say OK mosquitto "mosquitto 설치됨"
  if grep -rqsE '^listener[[:space:]]+1883' /etc/mosquitto/ \
     && grep -rqsE '^allow_anonymous[[:space:]]+false' /etc/mosquitto/ \
     && grep -rqsE '^password_file' /etc/mosquitto/; then
    say OK mosq_conf "listener 1883 · 비밀번호 설정됨 (폰 접속 가능)"
  else
    say FAIL mosq_conf "설정 3줄 없음 → localhost만 받음, 폰이 못 붙음 (7장)"
  fi
  if have systemctl && systemctl is-active --quiet mosquitto; then
    say OK mosq_running "브로커 실행 중"
  else
    say FAIL mosq_running "브로커가 안 돌고 있음"
  fi
else
  say FAIL mosquitto "mosquitto 없음"
fi

# ---------------- 파이썬 패키지 ----------------
for spec in numpy:numpy serial:pyserial jinja2:jinja2 requests:requests bleak:bleak paho.mqtt:paho-mqtt; do
  mod=${spec%%:*}; pkg=${spec#*:}
  if py "import $mod"; then
    ver=$(py "import importlib.metadata as m; print(m.version('$pkg'))")
    say OK "pip:$pkg" "${ver:-있음}"
  else
    say FAIL "pip:$pkg" "python3에서 import $mod 실패"
  fi
done
if py 'import sounddevice'; then say OK pip:sounddevice "마이크 녹음 가능"; else say WARN pip:sounddevice "없음 — 마이크(3.5 B2) 쓸 때만 필요"; fi

# ---------------- Arduino·마이크 ----------------
if id -nG 2>/dev/null | tr ' ' '\n' | grep -qx dialout; then
  say OK dialout "계정($(id -un))이 dialout 그룹 (Serial 권한)"
else
  say FAIL dialout "계정($(id -un))이 dialout 그룹이 아님 → /dev/ttyACM0 못 엶"
fi
ports=$(ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null)
if [ -n "$ports" ]; then
  p=$(echo "$ports" | head -1)
  if [ -r "$p" ] && [ -w "$p" ]; then say OK arduino "$p 읽기·쓰기 가능"; else say FAIL arduino "$p 권한 없음 (dialout 그룹 → 다시 로그인)"; fi
else
  say WARN arduino "Arduino 안 꽂힘 (/dev/ttyACM*)"
fi
if have arecord; then
  card=$(arecord -l 2>/dev/null | grep -i usb | head -1)
  if [ -n "$card" ]; then say OK mic "$(echo "$card" | cut -c1-60)"; else say WARN mic "USB 마이크 안 보임 (arecord -l)"; fi
else
  say WARN mic "arecord 없음 (alsa-utils)"
fi

# ---------------- LLM 서버·모델 묶음 ----------------
section "LLM · jetson_kit"
LS=""
for p in "${LLAMA_SERVER:-}" "$(command -v llama-server 2>/dev/null)" "$HOME/llama.cpp/build/bin/llama-server" "$HOME/llama.cpp/llama-server"; do
  [ -n "$p" ] && [ -x "$p" ] && { LS="$p"; break; }
done
if [ -n "$LS" ]; then
  if (ldd "$LS" 2>/dev/null; "$LS" --version 2>&1) | grep -qi cuda; then
    say OK llama "$LS (CUDA 빌드)"
  else
    say WARN llama "$LS — CUDA 빌드가 아닌 것 같음 (CPU로 돌면 느림)"
  fi
else
  say FAIL llama "llama-server 없음 (setup --build-llama 또는 LLAMA_SERVER=경로)"
fi
if [ -d "$KIT" ]; then
  ng=$(ls "$KIT"/*.gguf 2>/dev/null | wc -l | tr -d ' ')
  if [ -f "$KIT/SHA256SUMS" ]; then
    if have sha256sum; then sumcmd="sha256sum -c --quiet SHA256SUMS"; else sumcmd="shasum -a 256 -c --quiet SHA256SUMS"; fi
    if (cd "$KIT" && $sumcmd >/dev/null 2>&1); then say OK kit "$KIT — 해시 일치, GGUF ${ng}개"; else say FAIL kit "$KIT — 해시 불일치 (복사 중 깨짐, 다시 복사)"; fi
  else
    say WARN kit "$KIT — SHA256SUMS 없음, GGUF ${ng}개 (해시 확인 못 함)"
  fi
else
  say WARN kit "jetson_kit 아직 복사 전 ($KIT)"
fi

if [ "$MODE" = print ]; then
  printf '\nFAIL %d개 · WARN %d개' "$NF" "$NW"
  if [ "$NF" -gt 0 ]; then printf ' → 폰 핫스팟(데이터 켬)에 붙이고 bash jetson/jetson_setup.sh\n'; else printf ' → 준비 끝\n'; fi
fi
exit "$NF"
