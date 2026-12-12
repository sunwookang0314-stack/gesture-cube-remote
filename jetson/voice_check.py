"""음성 명령 측정 — 문장을 하나씩 말하면 녹음 → Whisper 전사 → v4 함수 호출까지 돌리고 표로 남긴다.

    python3 jetson/voice_check.py --mic-test          # 마이크만: 3초 녹음해서 소리 크기를 본다 (LLM 필요 없음)
    python3 jetson/voice_check.py                     # 문장 13개: 엔터 → 4초 녹음 → 전사(모델마다) → LLM
    python3 jetson/voice_check.py --only 1,2,8        # 몇 개만
    python3 jetson/voice_check.py --no-llm            # LLM 서버 없이 전사만
    python3 jetson/voice_check.py --wav 폴더          # 녹음 대신 폴더의 01.wav, 02.wav … (16kHz·모노·16비트)

준비: bash jetson/whisper_setup.sh → build/whisper/ , LLM 서버(jetson/README.md '시연 LLM 서버'), USB 마이크
결과: build/voice/<시각>/ 에 NN.wav · results.jsonl · summary.txt → 이 폴더를 통째로 선우에게 보낸다

무엇을 재나
  - 전사: Whisper가 받아쓴 글이 말한 문장과 같은가 (띄어쓰기·문장부호는 안 봄), 몇 초 걸리나
  - 호출: 받아쓴 글을 폰 명령처럼 v4에 넣었을 때 맞는 함수를 부르나 (llm/agent.py run_turn, 장치는 안 움직임)
  - 기준: 같은 문장을 글자 그대로 넣었을 때의 v4 답 ('글자 그대로' 줄). 여기서 틀리면 음성 탓이 아니다
Whisper 옵션은 찬희 hub/stt.py 와 같다 (-ng -t 4 -l ko). 파이썬 3.10에서 돈다.
"""
import argparse
import array
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WHISPER = REPO / "build" / "whisper"

# (말할 문장, 그때 방 상태(기본: 낮·밝음·모드 없음·조명 꺼짐·타이머 없음), 기대 호출 [이름, 꼭 맞아야 하는 인자])
# 12/11 노트북에서 글자 그대로 넣었을 때 v4가 전부 이 호출을 냈다. 13번은 초 단위라 v4 혼자서는 3분으로 답한다 → 전사만 본다
SENTENCES = [
    ("불 켜줘", {}, [["set_light", {"level": 60}]]),
    ("불 꺼줘", {"light": 60}, [["set_light", {"level": 0}]]),
    ("조금 더 밝았으면 좋겠어", {"light": 10, "mode": "sleep"}, [["change_light", {"direction": "up"}]]),
    ("조금 어둡게 해줘", {"light": 60}, [["change_light", {"direction": "down"}]]),
    ("밝기 30으로 해줘", {"light": 60}, [["set_light", {"level": 30}]]),
    ("공부할게", {}, [["set_mode", {"mode": "study"}]]),
    ("나 이제 잘래", {"light": 60}, [["set_mode", {"mode": "sleep"}]]),
    ("타이머 켜줘", {}, [["start_timer", {}]]),
    ("25분 타이머 켜줘", {}, [["start_timer", {"minutes": 25}]]),
    ("타이머 꺼줘", {"timer_left_min": 5}, [["stop_timer", {}]]),
    ("흔들기를 상태 확인으로 바꿔줘", {}, [["remap_gesture", {"gesture": "shake", "action": "status"}]]),
    ("지금 상태 알려줘", {"light": 60}, [["get_status", {}]]),
    ("타이머 3초로 맞춰줘", {}, None),
]
TYPED = "글자 그대로"


def norm(text):
    """띄어쓰기·문장부호를 뺀 글자 (hub/stt.py light_command 와 같은 방식)."""
    text = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in text if not ch.isspace() and not unicodedata.category(ch).startswith("P"))


def find_mic():
    """arecord -l 에서 USB 마이크를 찾아 'plughw:카드,장치'로. 없으면 (None, 목록 글)."""
    try:
        out = subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=10).stdout
    except FileNotFoundError:
        return None, "arecord가 없다 (sudo apt-get install -y alsa-utils)"
    cards = re.findall(r"^card (\d+): (.*?), device (\d+):(.*)$", out, flags=re.M)
    for card, name, dev, rest in cards:
        if "usb" in (name + rest).lower():        # 줄 어디든 USB (jetson_check.sh 의 mic 줄과 같은 기준)
            return "plughw:{},{}".format(card, dev), name
    if cards:
        return None, "USB라고 적힌 녹음 장치가 없다. arecord -l 출력:\n" + out + "\n쓸 장치를 --device plughw:카드,장치 로 준다"
    return None, "녹음 장치가 하나도 없다 (마이크가 꽂혔는지, arecord -l)"


def record(device, sec, path):
    """sec초 녹음 (16kHz·모노·16비트 = hub/stt.py 가 받는 모양). 실패하면 이유 글."""
    cmd = ["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", "16000", "-c", "1", "-d", str(sec), str(path)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=sec + 10)
    except FileNotFoundError:
        return "arecord가 없다 (sudo apt-get install -y alsa-utils)"
    except subprocess.TimeoutExpired:
        return "녹음이 안 끝남 (장치가 멈춤)"
    if r.returncode != 0 or not Path(path).exists():
        return "녹음 실패: " + (r.stderr.strip() or "코드 {}".format(r.returncode))
    return None


def level(path):
    """(최댓값 0~32767, 길이 초). 16비트 모노가 아니면 예외."""
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError("16kHz·모노·16비트 WAV가 아니다: {}".format(path))
        n = w.getnframes()
        data = array.array("h", w.readframes(n))
    if sys.byteorder == "big":
        data.byteswap()
    peak = max((abs(v) for v in data), default=0)
    return peak, n / 16000.0


def level_note(peak):
    if peak < 500:
        return "거의 무음 → 마이크가 안 잡혔다 (다른 장치를 잡았거나 음소거)"
    if peak < 3000:
        return "작다 → 마이크에 더 가까이"
    if peak >= 32000:
        return "너무 크다(찢어짐) → 조금 떨어져서"
    return "적당"


def transcribe(cli, model, wav):
    """(글, 걸린 초). hub/stt.py 와 같은 옵션."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "t"
        t0 = time.perf_counter()
        r = subprocess.run([str(cli), "-ng", "-t", "4", "-l", "ko", "-m", str(model), "-f", str(Path(wav).resolve()),
                            "-otxt", "-of", str(out)], capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
        sec = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError("whisper-cli 코드 {}: {}".format(r.returncode, r.stderr.strip()[-300:]))
        return out.with_suffix(".txt").read_text(encoding="utf-8").strip(), sec


def calls_ok(expect, calls):
    """기대한 함수가 같은 순서로 불렸고, 적어 둔 인자가 같으면 True."""
    if len(expect) != len(calls):
        return False
    for (name, args), (got, got_args) in zip(expect, calls):
        if name != got or any(got_args.get(k) != v for k, v in args.items()):
            return False
    return True


def show_calls(calls):
    return " → ".join("{}({})".format(n, json.dumps(a, ensure_ascii=False)) for n, a in calls) or "(호출 없음)"


class LLM:
    """v4에 문장을 폰 명령처럼 넣는다. 장치는 안 움직인다(execute가 아무것도 안 함)."""

    def __init__(self, url, timer_default_sec):
        sys.path[:0] = [str(REPO / "llm")]
        from agent import run_turn           # jinja2·requests 필요 (bash jetson/install_wheels.sh)
        from test_rules import ctx
        import requests
        requests.get(url + "/health", timeout=5).raise_for_status()
        self.run_turn, self.ctx, self.url, self.sec = run_turn, ctx, url, timer_default_sec

    def ask(self, text, state):
        out = self.run_turn(self.ctx(**state), text, lambda name, args: None, url=self.url, timer_default_sec=self.sec)
        err = next((s["error"] for s in out["steps"] if s.get("error")), None)
        if err:                              # 서버가 죽었거나 HTTP 오류 — run_turn은 예외 대신 steps에 남긴다. 모델 오답으로 세지 않게 예외로
            raise RuntimeError(err)
        return [[n, a] for n, a, _ in out["calls"]], out["say"], out["ms"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mic-test", action="store_true", help="마이크만 확인")
    ap.add_argument("--device", help="녹음 장치 (기본: arecord -l 의 USB 마이크, 예 plughw:2,0)")
    ap.add_argument("--sec", type=int, default=4, help="문장마다 녹음 초 (기본 4)")
    ap.add_argument("--models", nargs="+", help="쓸 모델 이름 (기본: build/whisper 에 있는 것 전부, 예 tiny base)")
    ap.add_argument("--only", help="문장 번호만 (예 1,2,8)")
    ap.add_argument("--wav", type=Path, help="녹음 대신 이 폴더의 NN.wav 를 씀")
    ap.add_argument("--no-llm", action="store_true", help="전사만")
    ap.add_argument("--url", help="LLM 서버 (기본: hub/config.json 의 llm_url)")
    a = ap.parse_args()

    cfg = json.loads((REPO / "hub" / "config.json").read_text(encoding="utf-8"))
    url = a.url or cfg.get("llm_url", "http://127.0.0.1:8080")
    cli = WHISPER / "whisper-cli"
    found = sorted(WHISPER.glob("ggml-*.bin"), key=lambda p: p.stat().st_size)
    models = [(p.stem[5:], p) for p in found if not a.models or p.stem[5:] in a.models]

    device = a.device
    if not a.wav:
        if not device:
            device, name = find_mic()
            if not device:
                sys.exit(name)
            print("마이크: {} ({})".format(device, name))

    if a.mic_test:
        out = REPO / "build" / "voice"
        out.mkdir(parents=True, exist_ok=True)
        wav = out / "mic_test.wav"
        print("3초 녹음한다. 지금 '불 켜줘'라고 말한다 …")
        err = record(device, 3, wav)
        if err:
            sys.exit(err)
        try:
            peak, sec = level(wav)
        except (ValueError, wave.Error, EOFError) as e:
            sys.exit("녹음 파일을 못 읽는다: {}".format(e))
        print("소리 크기 {} / 32767 → {}  ({:.1f}초, {})".format(peak, level_note(peak), sec, wav))
        if cli.exists() and models:
            text, s = transcribe(cli, models[0][1], wav)
            print("받아쓴 글({}): {!r}  {:.1f}초".format(models[0][0], text, s))
        else:
            print("whisper-cli·모델이 아직 없다 → bash jetson/whisper_setup.sh")
        return

    if not cli.exists() or not models:
        sys.exit("whisper-cli 또는 모델이 없다 ({}) → bash jetson/whisper_setup.sh".format(WHISPER))
    try:
        picks = [int(x) for x in a.only.split(",")] if a.only else list(range(1, len(SENTENCES) + 1))
    except ValueError:
        sys.exit("--only 는 번호를 쉼표로 (예 1,2,8): {}".format(a.only))
    if any(not 1 <= n <= len(SENTENCES) for n in picks):
        sys.exit("--only 번호는 1~{} 사이: {}".format(len(SENTENCES), a.only))

    llm = None
    if not a.no_llm:
        try:
            llm = LLM(url, cfg.get("timer_default_sec", 1500))
        except Exception as e:      # 서버가 안 떠 있음·jinja2 없음 등 → 전사만 계속
            print("LLM을 못 쓴다 ({}: {}) → 전사만 잰다.".format(type(e).__name__, str(e)[:120]))
            print("   서버 띄우기는 jetson/README.md '시연 LLM 서버', 패키지는 bash jetson/install_wheels.sh")

    out = REPO / "build" / "voice" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "results.jsonl").open("w", encoding="utf-8")
    print("모델: {} · LLM: {} · 결과 폴더: {}".format(", ".join(m for m, _ in models), url if llm else "안 씀", out))
    last = {}       # (문장 번호, 모델) → 마지막 시도 기록

    def keep(row):
        log.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.flush()
        last[(row["n"], row["model"])] = row

    for n in picks:
        sentence, state, expect = SENTENCES[n - 1]
        tries = 0
        while True:
            tries += 1
            wav = (a.wav / "{:02d}.wav".format(n)) if a.wav else out / "{:02d}.wav".format(n)
            if a.wav:
                if not wav.exists():
                    print("[{}/{}] {} — {} 없음, 건너뜀".format(n, len(SENTENCES), sentence, wav.name))
                    break
                print("\n[{}/{}] {}  ({})".format(n, len(SENTENCES), sentence, wav.name))
            else:
                print("\n[{}/{}] 말할 문장:  {}".format(n, len(SENTENCES), sentence))
                try:
                    key = input("   엔터를 누르고 바로 말한다 ({}초 녹음).  s = 건너뜀, q = 끝  > ".format(a.sec)).strip().lower()
                except EOFError:
                    key = "q"
                if key == "q":
                    picks = []
                    break
                if key == "s":
                    break
                print("   ● 녹음 중 … 지금 말한다")
                err = record(device, a.sec, wav)
                if err:
                    sys.exit(err)
            try:
                peak, _ = level(wav)
            except (ValueError, wave.Error, EOFError) as e:      # --wav 로 준 파일이 16kHz·모노·16비트가 아님 등
                print("   이 파일은 못 쓴다: {}".format(e))
                if a.wav:
                    break
                continue                                         # 녹음이면 같은 문장을 다시
            print("   소리 크기 {} → {}".format(peak, level_note(peak)))
            if llm and expect is not None and (n, TYPED) not in last:      # 기준: 같은 문장을 글자 그대로 (문장마다 한 번)
                try:
                    calls, say, ms = llm.ask(sentence, state)
                    keep({"n": n, "sentence": sentence, "model": TYPED, "text": sentence, "text_ok": True, "calls": calls,
                          "calls_ok": calls_ok(expect, calls), "say": say, "llm_ms": ms, "expect": expect})
                except Exception as e:
                    print("   LLM 오류 ({}) → 이 문장부터 전사만".format(str(e)[:120]))
                    llm = None
            for model, path in models:
                row = {"n": n, "sentence": sentence, "try": tries, "wav": wav.name, "peak": peak, "model": model, "expect": expect}
                try:
                    text, sec = transcribe(cli, path, wav)
                except Exception as e:
                    print("   {:<6} 전사 실패: {}".format(model, e))
                    keep(dict(row, error=str(e)))
                    continue
                row.update(text=text, stt_s=round(sec, 2), text_ok=norm(text) == norm(sentence))
                line = "   {:<6} {:5.1f}초  전사 {}  {!r}".format(model, sec, "O" if row["text_ok"] else "X", text)
                if llm and expect is not None and text:
                    try:
                        calls, say, ms = llm.ask(text, state)
                        row.update(calls=calls, calls_ok=calls_ok(expect, calls), say=say, llm_ms=ms)
                        line += "\n          호출 {}  {}  ({:.1f}초)  \"{}\"".format("O" if row["calls_ok"] else "X", show_calls(calls), ms / 1000, say)
                    except Exception as e:           # 이 행은 호출 채점에서 빠진다 (calls_ok 없음)
                        line += "\n          LLM 오류: {}  (서버 확인: curl -s {}/health)".format(str(e)[:120], llm.url)
                keep(row)
                print(line)
            if a.wav:
                break
            try:
                again = input("   r = 이 문장 다시 녹음, 엔터 = 다음  > ").strip().lower()
            except EOFError:
                again = ""
            if again != "r":
                break
        if not picks:
            break
    log.close()

    # ---------------- 요약 (문장마다 마지막 시도만) ----------------
    lines = ["음성 측정 요약 — {} · 녹음 {}초 · 마이크 {}".format(out.name, a.sec, device or a.wav), ""]
    names = ([TYPED] if any(m == TYPED for _, m in last) else []) + [m for m, _ in models]
    lines.append("{:<12} {:>9} {:>9} {:>14} {:>12}".format("모델", "전사 일치", "호출 일치", "전사 초(중앙·최대)", "LLM 초(중앙)"))
    for m in names:
        rows = [r for (_, mm), r in sorted(last.items()) if mm == m and "error" not in r]
        if not rows:
            continue
        judged = [r for r in rows if "calls_ok" in r]
        stt = [r["stt_s"] for r in rows if "stt_s" in r]
        ms = [r["llm_ms"] for r in judged]
        lines.append("{:<12} {:>9} {:>9} {:>14} {:>12}".format(
            m, "{}/{}".format(sum(r["text_ok"] for r in rows), len(rows)),
            "{}/{}".format(sum(r["calls_ok"] for r in judged), len(judged)) if judged else "-",
            "{:.1f} · {:.1f}".format(statistics.median(stt), max(stt)) if stt else "-",
            "{:.1f}".format(statistics.median(ms) / 1000) if ms else "-"))
    wrong = [r for (_, m), r in sorted(last.items()) if m != TYPED and (not r.get("text_ok") or r.get("calls_ok") is False)]
    if wrong:
        lines += ["", "틀린 것 (문장 → 받아쓴 글 → 호출)"]
        for r in wrong:
            lines.append("  {:>2} {:<6} {} → {!r} → {}".format(
                r["n"], r["model"], r["sentence"], r.get("text", r.get("error", "")),
                (("O " if r["calls_ok"] else "X ") + show_calls(r["calls"])) if "calls" in r else "-"))
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    print("\n이 폴더를 통째로 선우에게 보낸다: {}".format(out))


if __name__ == "__main__":
    main()
