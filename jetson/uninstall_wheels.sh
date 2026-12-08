#!/usr/bin/env bash
# 반납 전: install_wheels.sh가 새로 깐 파이썬 패키지만 지운다 (공용 계정 ~/.local에 안 남게).
#   bash jetson/uninstall_wheels.sh            # 지우기
#   bash jetson/uninstall_wheels.sh --dry-run  # 무엇을 지울지 보기만
# 기록 ~/.cube_backup/wheels_installed.txt — "pip 이름"(pip로 깐 것) / "dir 경로"(pip 없이 푼 것)
set -u
REC="$HOME/.cube_backup/wheels_installed.txt"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
[ -f "$REC" ] || { echo "기록 없음 ($REC) — install_wheels.sh로 깐 게 없음"; exit 0; }
PIPS=$(sed -n 's/^pip //p' "$REC" | sort -u | tr '\n' ' ')
DIRS=$(sed -n 's/^dir //p' "$REC" | sort -u)
if [ -n "$PIPS" ]; then
  echo "+ python3 -m pip uninstall -y $PIPS"
  [ $DRY = 1 ] || python3 -m pip uninstall -y $PIPS
fi
for d in $DIRS; do
  case "$d" in "$HOME"/.local/*) ;; *) echo "건너뜀 (~/.local 밖): $d"; continue ;; esac   # 사용자 폴더 밖은 절대 안 지움
  echo "+ rm -rf $d"
  [ $DRY = 1 ] || rm -rf "$d"
done
[ $DRY = 1 ] || mv "$REC" "$REC.done.$(date +%Y%m%d-%H%M%S)"
