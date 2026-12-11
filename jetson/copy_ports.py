"""예전 폴더의 hub/config.json에서 보드 포트 두 줄(serial_port, imu_port)만 지금 폴더로 옮긴다.

    python3 jetson/copy_ports.py ~/iot_final_1210

젯슨의 레포 폴더를 새 코드로 바꾼 뒤에 쓴다. 다른 설정(타이머 기본값 등)은 새 코드의 값을 그대로 둔다.
"""
import json
import re
import sys
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit(__doc__)
old_path = Path(sys.argv[1]).expanduser() / "hub" / "config.json"
new_path = Path(__file__).resolve().parent.parent / "hub" / "config.json"
if not old_path.exists():
    sys.exit("예전 설정 파일이 없다: {}".format(old_path))
old = json.loads(old_path.read_text(encoding="utf-8"))
text = new_path.read_text(encoding="utf-8")
for key in ("serial_port", "imu_port"):
    if key not in old:
        print("{}: 예전 설정에 없음 → 그대로 둠".format(key))
        continue
    text, n = re.subn(r'("%s":\s*)("[^"]*"|null)' % key, lambda m: m.group(1) + json.dumps(old[key]), text)
    print("{} = {}{}".format(key, old[key], "" if n == 1 else "  ← 새 config.json에서 이 키를 못 찾음, 직접 넣는다"))
json.loads(text)        # 깨졌으면 여기서 멈추고 안 씀
new_path.write_text(text, encoding="utf-8")
print("옮김: {} → {}".format(old_path, new_path))
