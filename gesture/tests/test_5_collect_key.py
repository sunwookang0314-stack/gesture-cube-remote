"""collect.py --key (스페이스 = 시작, 엔터 = 끝): 키 논리와, 가짜 보드·가짜 키로 collect()를 끝까지.
보드·키보드 없이 돈다. 진짜 키보드는 python collect.py --keytest 로 본다."""
import csv
import json
import shutil
import sys
import time
import types
from pathlib import Path

G = Path(__file__).resolve().parents[1]          # gesture 폴더
sys.path.insert(0, str(G))
OUT = Path(__file__).parent / "out" / "5"
shutil.rmtree(OUT, ignore_errors=True)

import collect   # noqa: E402

ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c   # noqa: E731
res = []


def states(seq):
    """폴링마다 들어온 글자들 → 상태가 바뀐 순서 (처음 상태 포함)."""
    buf = []
    k = collect.Keys(read=lambda: buf.pop(0) if buf else "")
    out = []
    for chars in seq:
        buf.extend(chars)
        out.append(k.poll())
    return [s for i, s in enumerate(out) if i == 0 or s != out[i - 1]]


res.append(ok(states([" ", "\r"]) == [1, 0] and states([" ", "\n"]) == [1, 0], "스페이스 = 시작, 엔터(\\r·\\n) = 끝"))
res.append(ok(states([" "] * 40 + ["\r"] * 40) == [1, 0], "꾹 눌러 같은 글자가 계속 들어와도 한 번"))
res.append(ok(states([" ", " ", "\r", "\r", " "]) == [1, 0, 1], "같은 키를 두 번 눌러도 안 뒤집힘"))
res.append(ok(states(["\r", "\r"]) == [0], "시작 없이 엔터만 누르면 아무 일 없음"))
res.append(ok(states(["a", "\xe0", "H", " "]) == [0, 1], "다른 키·화살표는 무시"))
res.append(ok(states([" \r"]) == [0], "한꺼번에 들어온 글자는 순서대로"))


class FakeSer:
    port = "FAKE"

    def __init__(self):
        self.n = 0

    def readline(self):
        time.sleep(0.002)
        self.n += 1
        return f"D,{self.n * 10},0,0,4096,0,0,0\r\n".encode()


# (초, 글자): 누름 3번. 둘째는 스페이스 두 번, 셋째 끝은 엔터 두 번, 다 모은 뒤(꼬리 2초)에도 스페이스
SCRIPT = [(0.10, " "), (0.50, "\r"), (0.80, " "), (0.95, " "), (1.30, "\r"),
          (1.60, " "), (2.00, "\r"), (2.10, "\r"), (2.50, " "), (2.80, "\r")]


class FakeKeys(collect.Keys):
    def __init__(self):
        self.t0, self.todo = time.time(), list(SCRIPT)
        super().__init__(read=self._r)

    def _r(self):
        if self.todo and time.time() - self.t0 >= self.todo[0][0]:
            return self.todo.pop(0)[1]
        return ""


collect.Keys = FakeKeys
args = types.SimpleNamespace(out=str(OUT), person="tester", label="tap", face=1, count=3, audio=False, key=True)
done = collect.collect(FakeSer(), ["I,IMU,ok"], args)
js = sorted(OUT.glob("tester/tap_face1_*.json"))[-1]
meta = json.loads(js.read_text(encoding="utf-8"))
pr = meta["presses"]
rows = list(csv.DictReader(open(js.with_suffix(".csv"), encoding="utf-8")))
res.append(ok(done and len(pr) == 3 and all(p["ok"] for p in pr), "누름 3번으로 끝남 (꼬리 동안의 스페이스는 안 셈)"))
res.append(ok([round(p["sec"], 1) for p in pr] == [0.4, 0.5, 0.4], f"누름 길이 {[p['sec'] for p in pr]}"))
res.append(ok(sorted({r["seg"] for r in rows if r["seg"] != "0"}) == ["1", "2", "3"]
              and all((r["label"] == "tap") == (r["seg"] != "0") for r in rows), "csv의 seg·label이 누른 구간에만"))
res.append(ok(all(sum(1 for r in rows if r["seg"] == str(p["seg"])) == p["n"] for p in pr), "누름마다 라벨 붙은 줄 수 = 기록된 샘플 수"))

print(f"\n{sum(res)}/{len(res)} 통과")
sys.exit(0 if all(res) else 1)
