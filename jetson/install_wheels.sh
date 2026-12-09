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
REC="$HOME/.cube_backup/wheels_installed.txt"   # 반납 전 되돌리기용: 이 스크립트가 새로 깐 것 (jetson/uninstall_wheels.sh가 읽음)
user_list() { python3 -m pip list --user --format=freeze 2>/dev/null | cut -d= -f1 | sort; }

if python3 -m pip --version >/dev/null 2>&1; then
  CMD="python3 -m pip install --user --no-index --find-links $DIR$PKGS"
  echo "+ $CMD"
  [ $DRY = 1 ] && exit 0
  before=$(user_list)
  $CMD || exit 1
  mkdir -p "$(dirname "$REC")"
  comm -13 <(echo "$before") <(user_list) | sed 's/^/pip /' >> "$REC"   # 의존(certifi 등)까지 새로 생긴 것만
  echo "새로 깐 것: $(grep -c '^pip ' "$REC" 2>/dev/null)개 → $REC (반납 전 bash jetson/uninstall_wheels.sh)"
else
  # pip조차 없으면: wheel은 zip이라 사용자 site-packages에 그대로 풀면 import 됨 (numpy가 이미 있으면 numpy는 빼고)
  echo "pip 없음 → 없는 것과 그 의존 wheel만 사용자 site-packages에 직접 풀기 (시스템에 있는 requests·urllib3 등은 안 덮음)"
  [ $DRY = 1 ] && exit 0
  mkdir -p "$(dirname "$REC")"
  python3 - "$DIR" "$REC" $PKGS <<'PY' || exit 1
import importlib.util, site, sys, zipfile
from pathlib import Path
src, rec, pkgs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
DEPS = {"pyserial": [], "paho-mqtt>=2": [], "numpy": [], "jinja2": ["markupsafe"],
        "requests": ["certifi", "charset_normalizer", "idna", "urllib3"]}
WHEEL = {"pyserial": "pyserial", "paho-mqtt>=2": "paho_mqtt", "numpy": "numpy", "jinja2": "jinja2", "requests": "requests"}
want = []
for p in pkgs:
    want.append(WHEEL[p])
    want += [d for d in DEPS[p] if importlib.util.find_spec(d) is None]   # 의존은 없을 때만
dst = Path(site.getusersitepackages()); dst.mkdir(parents=True, exist_ok=True)
with open(rec, "a") as out:
    for name in want:
        w = next(iter(sorted(src.glob(name + "-*.whl"))), None)
        if w is None:
            sys.exit(f"wheel 없음: {name}")
        z = zipfile.ZipFile(w)
        tops = sorted({n.split("/")[0] for n in z.namelist()})
        z.extractall(dst)
        for t in tops:
            out.write(f"dir {dst / t}\n")
        print("풀었음", w.name)
PY
fi
python3 -c "import serial, numpy, requests, jinja2, paho.mqtt.client as m; m.CallbackAPIVersion; print('import 확인 OK')"
