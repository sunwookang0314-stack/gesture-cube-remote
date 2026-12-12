#!/usr/bin/env bash
# 젯슨에 whisper.cpp(음성 → 글자)를 빌드하고 모델을 받아 build/whisper/ 에 놓는다. sudo는 안 쓴다.
#
#   bash jetson/whisper_setup.sh                      # 소스 받기 → CPU 빌드 → 모델 tiny·base·small → 샘플 전사 확인
#   bash jetson/whisper_setup.sh --models "tiny base" # 모델을 골라서
#   bash jetson/whisper_setup.sh --check              # 깔린 것만 확인 (받거나 빌드하지 않음)
#   bash jetson/whisper_setup.sh --download-only      # 인터넷 되는 컴퓨터(맥·윈도우 Git Bash)에서 받기만
#                                                     #   → build/whisper_dl/ 를 젯슨 ~/iot_final/build/whisper_dl/ 로 복사한 뒤 젯슨에서 그냥 실행
#
# 결과:  build/whisper/whisper-cli            실행 파일 (찬희 hub/stt.py 가 부르는 것과 같은 프로그램)
#        build/whisper/ggml-<이름>.bin        다국어 모델 (한국어 됨)
#        build/whisper/jfk.wav                확인용 영어 샘플
# 끝나는 코드: 0 = 됨, 1 = 실패, 2 = 빌드 도구(cmake·g++·make) 없음
# 받은 파일이 이미 있고 크기가 맞으면 다시 안 받는다. 빌드도 실행 파일이 있으면 건너뛴다(--rebuild 로 다시).
set -u

VER="1.9.6"                                   # whisper.cpp 릴리스 (2026-11-23)
SRC_URL="https://github.com/ggml-org/whisper.cpp/archive/refs/tags/v${VER}.tar.gz"
MODEL_URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
MODELS="tiny base small"
MODE=all
REBUILD=0

while [ $# -gt 0 ]; do
  case "$1" in
    --models) [ $# -ge 2 ] || { echo "--models 뒤에 이름을 준다 (예: --models \"tiny base\")"; exit 1; }
              MODELS="$2"; shift ;;
    --check) MODE=check ;;
    --download-only) MODE=download ;;
    --rebuild) REBUILD=1 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "모르는 옵션: $1"; exit 1 ;;
  esac
  shift
done

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DL="$REPO/build/whisper_dl"                   # 받은 것 (소스 묶음·모델)
SRC="$REPO/build/whisper_src"                 # 소스를 푼 곳
OUT="$REPO/build/whisper"                     # 허브·측정 스크립트가 쓰는 곳
TGZ="$DL/whisper.cpp-v${VER}.tar.gz"

have() { command -v "$1" >/dev/null 2>&1; }
fsize() { wc -c < "$1" 2>/dev/null | tr -d ' '; }
sha256() { if have sha256sum; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
model_size() {   # 바이트 (2026-12-11 huggingface 기준)
  case "$1" in tiny) echo 77691713 ;; base) echo 147951465 ;; small) echo 487601967 ;; *) echo "" ;; esac
}
model_sha() {
  case "$1" in
    tiny) echo be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21 ;;
    base) echo 60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe ;;
    small) echo 1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b ;;
    *) echo "" ;;
  esac
}
model_ok() {     # 이름 경로 → 크기가 맞으면 0
  [ -f "$2" ] && [ "$(fsize "$2")" = "$(model_size "$1")" ]
}
fetch() {        # 주소 파일 — 끊기면 이어 받기
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 --retry-delay 2 -C - -o "$2" "$1"
}

for m in $MODELS; do
  [ -n "$(model_size "$m")" ] || { echo "모르는 모델 이름: $m (tiny·base·small 중에서)"; exit 1; }
done

# ---------------- 확인만 ----------------
if [ "$MODE" = check ]; then
  rc=0
  if [ -x "$OUT/whisper-cli" ]; then echo "[OK  ] 실행 파일  $OUT/whisper-cli"; else echo "[FAIL] 실행 파일 없음  $OUT/whisper-cli"; rc=1; fi
  for m in $MODELS; do
    f="$OUT/ggml-$m.bin"
    if model_ok "$m" "$f"; then echo "[OK  ] 모델 $m  $f"; else echo "[FAIL] 모델 $m 없음 또는 크기 다름  $f"; rc=1; fi
  done
  exit $rc
fi

# ---------------- 1. 받기 ----------------
have curl || { echo "curl이 없다. (젯슨) sudo apt-get install -y curl"; exit 1; }
have tar  || { echo "tar가 없다."; exit 1; }
echo "== 1. 받기 (이미 있으면 건너뜀) → $DL"
mkdir -p "$DL"
if [ -s "$TGZ" ] && tar -tzf "$TGZ" >/dev/null 2>&1; then
  echo "   소스 묶음 있음: $(basename "$TGZ")"
else
  rm -f "$TGZ"
  echo "   소스 받는 중: $SRC_URL"
  fetch "$SRC_URL" "$TGZ" && tar -tzf "$TGZ" >/dev/null 2>&1 || {
    echo "   소스를 못 받았다. 인터넷이 안 되면: 다른 컴퓨터에서 bash jetson/whisper_setup.sh --download-only 를 돌리고"
    echo "   그 컴퓨터의 build/whisper_dl/ 폴더를 젯슨 $DL 로 복사한 뒤 다시 실행한다."
    exit 1; }
fi
for m in $MODELS; do
  f="$DL/ggml-$m.bin"
  if model_ok "$m" "$OUT/ggml-$m.bin" || model_ok "$m" "$f"; then
    echo "   모델 $m 있음"
  else
    echo "   모델 $m 받는 중 ($(( $(model_size "$m") / 1048576 ))MB)"
    fetch "$MODEL_URL/ggml-$m.bin" "$f"
    model_ok "$m" "$f" || { echo "   모델 $m 크기가 다르다(받다가 끊김). 다시 실행하면 이어 받는다."; exit 1; }
  fi
  [ -f "$f" ] && [ "$(sha256 "$f")" != "$(model_sha "$m")" ] && { echo "   모델 $m 해시가 다르다. $f 를 지우고 다시 실행한다."; exit 1; }
done
if [ "$MODE" = download ]; then
  echo
  echo "받기 끝. 이 폴더를 젯슨으로 복사한다 (두 줄):"
  echo "   ssh hansungai@<젯슨 주소> mkdir -p iot_final/build"
  echo "   scp -r \"$DL\" hansungai@<젯슨 주소>:iot_final/build/"
  echo "그다음 젯슨에서: cd ~/iot_final && bash jetson/whisper_setup.sh"
  exit 0
fi

# ---------------- 2. 빌드 ----------------
echo "== 2. 빌드 (CPU, 젯슨에서 몇 분)"
if [ -x "$OUT/whisper-cli" ] && [ "$REBUILD" = 0 ]; then
  echo "   실행 파일 있음 → 건너뜀 (다시 하려면 --rebuild)"
else
  miss=""
  for c in cmake make; do have "$c" || miss="$miss $c"; done
  have g++ || have c++ || miss="$miss g++"
  if [ -n "$miss" ]; then
    echo "   빌드 도구가 없다:$miss"
    echo "   인터넷에 붙인 뒤(폰 핫스팟: nmcli dev wifi connect \"<이름>\" password \"<비밀번호>\") 아래를 치고 다시 실행한다."
    echo "      sudo apt-get update && sudo apt-get install -y cmake build-essential"
    exit 2
  fi
  rm -rf "$SRC" && mkdir -p "$SRC" && tar -xzf "$TGZ" -C "$SRC" || { echo "   소스 풀기 실패"; exit 1; }
  W="$SRC/whisper.cpp-$VER"
  [ -d "$W" ] || { echo "   푼 폴더가 예상과 다르다: $(ls "$SRC")"; exit 1; }
  jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
  # 정적 링크(BUILD_SHARED_LIBS=OFF): 실행 파일 하나만 옮겨도 돌게. GPU는 안 씀(hub/stt.py 가 -ng 로 부름)
  ( cd "$W" && cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_TESTS=OFF \
      > "$SRC/cmake.log" 2>&1 \
    && cmake --build build -j "$jobs" --config Release --target whisper-cli > "$SRC/build.log" 2>&1 ) || {
    echo "   빌드 실패. 마지막 줄:"; tail -15 "$SRC/build.log" 2>/dev/null || tail -15 "$SRC/cmake.log"
    echo "   전체 기록: $SRC/cmake.log , $SRC/build.log (이 두 파일을 선우에게 보낸다)"
    exit 1; }
  mkdir -p "$OUT"
  cp "$W/build/bin/whisper-cli" "$OUT/whisper-cli" && cp "$W/samples/jfk.wav" "$OUT/jfk.wav" || { echo "   복사 실패"; exit 1; }
  echo "   빌드 끝: $OUT/whisper-cli"
fi

# ---------------- 3. 모델 놓기 ----------------
echo "== 3. 모델 → $OUT"
mkdir -p "$OUT"
for m in $MODELS; do
  if model_ok "$m" "$OUT/ggml-$m.bin"; then :; else cp "$DL/ggml-$m.bin" "$OUT/ggml-$m.bin" || exit 1; fi
  echo "   ggml-$m.bin"
done

# ---------------- 4. 확인: 영어 샘플을 받아써 본다 (hub/stt.py 와 같은 옵션, 언어만 en) ----------------
echo "== 4. 확인 (샘플 11초짜리를 가장 작은 모델로)"
first=$(echo $MODELS | cut -d' ' -f1)
tmp=$(mktemp -d)
t0=$(date +%s)
"$OUT/whisper-cli" -ng -t 4 -l en -m "$OUT/ggml-$first.bin" -f "$OUT/jfk.wav" -otxt -of "$tmp/out" > "$tmp/log" 2>&1
rc=$?
t1=$(date +%s)
txt=$(cat "$tmp/out.txt" 2>/dev/null)
if [ "$rc" = 0 ] && echo "$txt" | grep -qi "country"; then
  echo "   받아쓴 글: $txt"
  echo "   걸린 시간: $((t1 - t0))초 (모델 $first)"
  rm -rf "$tmp"
  echo
  echo "설치 끝. 다음: 마이크를 꽂고  python3 jetson/voice_check.py --mic-test"
  exit 0
fi
echo "   전사 실패 (끝나는 코드 $rc). 기록:"; tail -12 "$tmp/log"
echo "   이 출력을 그대로 선우에게 보낸다."
exit 1
