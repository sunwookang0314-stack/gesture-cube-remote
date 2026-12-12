#!/usr/bin/env python3
"""허브가 찍는 '말: …' 문장을 노트북 스피커로 읽어 준다. 노트북에서 돌린다(젯슨이 아니다).

  ssh -t hansungai@<젯슨 주소> 'cd ~/iot_final && python3 hub/main.py --mqtt fake' | python3 jetson/speak_laptop.py

허브 출력은 받은 대로 화면에 다시 찍고, '말:' 줄의 문장과 타이머 끝만 운영체제 음성으로 읽는다(맥 say, 윈도우 내장 음성).
판단과 인식은 전부 젯슨에서 하고 노트북은 젯슨이 만든 문장을 소리로 바꾸기만 한다. 인터넷이 없어도 된다.
윈도우에서는 PowerShell 말고 명령 프롬프트(cmd)에서 돌린다(PowerShell은 파이프를 지나며 한글이 깨진다).

  --test          "소리 확인입니다." 한 문장을 읽고 끝 (목소리가 나는지 먼저 볼 때)
  --dry           소리 없이, 읽을 문장만 [읽음] 줄로 찍는다
  --voice 이름    맥 목소리 이름 (기본 Yuna. 깔린 한국어 목소리 보기: say -v '?' | grep ko_KR)
"""
import argparse
import base64
import codecs
import os
import platform
import queue
import re
import subprocess
import sys
import threading

SAY = re.compile(r"(?:^|\s)말: (.+?)(?:\s+\(LLM .*)?\s*$")    # 앞이 공백인 "말:"만 (도움말: 은 아님). 뒤의 "(LLM …ms · 전체 …ms)"는 안 읽는다
QUOTES = dict.fromkeys(map(ord, "'\"`‘’‚‛“”"))               # PowerShell은 굽은 따옴표도 따옴표로 읽는다 → 문장에서 뺀다


def sentence(line):
    """허브 출력 한 줄 → 읽을 문장 (읽을 게 없으면 None)."""
    if "⏰" in line and "타이머 끝" in line:
        return "타이머가 끝났어요."                           # 허브가 폰(cube/alert)에 보내는 문장과 같다
    m = SAY.search(line)
    return m.group(1) if m else None


def speak_cmd(text, voice):
    """(명령, 표준입력으로 넣을 바이트). 문장은 셸을 거치지 않는다. 지원 안 하는 운영체제면 (None, None)."""
    system = platform.system()
    if system == "Darwin":
        return ["say", "-v", voice], text.encode("utf-8")     # 문장은 표준입력으로 → '-'로 시작해도 옵션으로 안 읽힌다
    if system == "Windows":
        ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "try { $s.SelectVoiceByHints(0, 0, 0, [Globalization.CultureInfo]'ko-KR') } catch {}; "
              f"$s.Speak('{text.translate(QUOTES)}')")
        return ["powershell", "-NoProfile", "-EncodedCommand", base64.b64encode(ps.encode("utf-16-le")).decode()], None
    return None, None


def speak(text, voice, dry):
    cmd, data = speak_cmd(text, voice)
    if dry or cmd is None:
        print(f"[읽음] {text}", flush=True)
        return
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    more = {"input": data} if data is not None else {"stdin": subprocess.DEVNULL}   # 허브 출력이 오는 표준입력을 물려주지 않는다
    try:
        if subprocess.run(cmd, **more, **quiet).returncode and cmd[0] == "say":      # 그 이름의 목소리가 없음 → 기본 목소리로
            subprocess.run(["say"], **more, **quiet)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[소리 실패] {type(e).__name__}: {e}", flush=True)


def check():
    assert sentence("[12:00:01]    말: 조명을 밝기 60으로 켰어요.   (LLM 1450.2ms · 전체 2740ms)\r") == "조명을 밝기 60으로 켰어요."
    assert sentence("[12:00:02]    말: 큐브를 뒤집어서 수면 모드로 전환했어요.") == "큐브를 뒤집어서 수면 모드로 전환했어요."
    assert sentence("[12:00:03] ⏰ 타이머 끝 → 부저 alert + 폰 알림") == "타이머가 끝났어요."
    assert sentence("[12:00:04]    [폰] cube/log: 조명을 밝기 60으로 켰어요.") is None
    assert sentence("[12:00:05] 키보드 입력 받는 중 (도움말: python hub/main.py -h)") is None
    assert "'" not in "it’s 'x'".translate(QUOTES) and "’" not in "it’s 'x'".translate(QUOTES)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--voice", default="Yuna")
    a = ap.parse_args()
    sys.stdout.reconfigure(errors="replace", newline="")
    if a.test:
        check()
        speak("소리 확인입니다.", a.voice, a.dry)
        return

    q = queue.Queue()

    def worker():
        while True:
            text = q.get()
            while text is not None and q.qsize() > 1:          # 기다리는 문장이 셋 이상이면 오래된 것부터 건너뛴다
                text = q.get()
            if text is None:
                return
            speak(text, a.voice, a.dry)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    decode, buf = codecs.getincrementaldecoder("utf-8")("replace").decode, ""
    try:
        while True:
            chunk = os.read(0, 4096)        # 줄 단위로 안 기다리고 받은 대로 찍는다 (ssh -t에서는 친 글자도 이 길로 돌아온다)
            if not chunk:
                break
            text = decode(chunk)
            sys.stdout.write(text)
            sys.stdout.flush()
            *lines, buf = (buf + text).split("\n")
            for line in lines:
                s = sentence(line)
                if s:
                    q.put(s)
    except KeyboardInterrupt:
        pass
    q.put(None)
    t.join(timeout=30)


if __name__ == "__main__":
    main()
