#!/usr/bin/env bash
# 인터넷 없는 젯슨에 허브·LLM 턴에 필요한 파이썬 패키지를 jetson/wheels/ 에서 깐다.
#   bash jetson/install_wheels.sh            # 없는 것만 설치 (pip --user, 여러 사람이 쓰는 젯슨)
#   bash jetson/install_wheels.sh --dry-run  # 무엇을 깔지 보기만
# wheels/ = 젯슨용(ARM 리눅스 aarch64, 파이썬 3.10) 파일. 노트북 OS와 상관없이 레포를 scp로 복사하면 같이 간다.
# numpy는 젯슨에 이미 있으면 안 건드림 (시스템 numpy를 바꾸면 다른 사람 환경이 깨질 수 있음).
set -u
DIR="$(cd "$(dirname "$0")" && pwd)/wheels"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1

PKGS=""
# 확인할 것|깔 것. paho는 2.x만 (허브 mqtt_link가 CallbackAPIVersion을 씀 — 공용 계정에 1.x가 있으면 import는 돼도 허브가 죽음)
while IFS='|' read -r test pkg; do
  if python3 -c "$test" 2>/dev/null; then
    echo "있음  $pkg"
  else
    echo "없음  $pkg → 설치"
    PKGS="$PKGS $pkg"
  fi
done <<'LIST'
import serial|pyserial
import paho.mqtt.client as m; m.CallbackAPIVersion|paho-mqtt>=2
import requests|requests
import jinja2|jinja2
import numpy|numpy
LIST
[ -z "$PKGS" ] && { echo "전부 있음"; exit 0; }

if python3 -m pip --version >/dev/null 2>&1; then
  CMD="python3 -m pip install --user --no-index --find-links $DIR$PKGS"
  echo "+ $CMD"
  [ $DRY = 1 ] && exit 0
  $CMD || exit 1
else
  # pip조차 없으면: wheel은 zip이라 사용자 site-packages에 그대로 풀면 import 됨 (numpy가 이미 있으면 numpy는 빼고)
  echo "pip 없음 → wheel을 사용자 site-packages에 직접 풀기"
  [ $DRY = 1 ] && exit 0
  SKIP_NUMPY=0; python3 -c "import numpy" 2>/dev/null && SKIP_NUMPY=1
  python3 - "$DIR" "$SKIP_NUMPY" <<'PY' || exit 1
import site, sys, zipfile
from pathlib import Path
src, skip_numpy = Path(sys.argv[1]), sys.argv[2] == "1"
dst = Path(site.getusersitepackages()); dst.mkdir(parents=True, exist_ok=True)
for w in sorted(src.glob("*.whl")):
    if skip_numpy and w.name.startswith("numpy-"):
        continue
    zipfile.ZipFile(w).extractall(dst)
    print("풀었음", w.name)
PY
fi
python3 -c "import serial, numpy, requests, jinja2, paho.mqtt.client as m; m.CallbackAPIVersion; print('import 확인 OK')"
