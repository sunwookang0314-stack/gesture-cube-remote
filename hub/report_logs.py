"""측정 로그 → 9장 숫자 표 (보고서·발표용). 목요일 젯슨에서 잰 것을 노트북에서 바로 정리한다.

    python hub/report_logs.py hub/logs/20261210-*.jsonl
    python hub/report_logs.py hub/logs/ --tegra tegrastats_loop.log --md report_1210.md --json report_1210.json

입력
  - 허브 로그 (hub/logs/<시각>.jsonl, P9): 동작·명령·턴·장치 호출. 파일 여러 개·폴더 가능
  - tegrastats 로그 (선택): `tegrastats --interval 1000 > ~/tegrastats_loop.log`
    줄마다 앞에 날짜·시각이 찍힘 (JetPack 5 이상). 젯슨 시간대는 허브 로그와 겹치는 쪽으로 자동으로 맞춤 (--tz-offset으로 고정 가능)

나오는 것 (9장 체크리스트 순서)
  - 전체 루프 응답 시간: 입력(동작 감지·폰 명령) → 보고까지 loop_ms, 입력 종류별
  - 동작 → 무드등 반응: 동작 감지 → 조명 ACK까지 (at_ms), 인식 대기 · LLM · 장치 ACK로 나눔
  - LLM: 턴 시간, 단계(서버 요청)별 서버 시간, 단계 수, 프롬프트 토큰
  - 동작 인식: 동작별 개수·conf, 추론 시간 infer_ms
  - 장치 호출 ACK: 함수별 ms·실패
  - 전력·메모리 (tegrastats): 대기 / 허브 실행 중(LLM 쉼) / LLM 추론 중 — VDD_IN, RAM, GPU, CPU
  - 함수 호출 로그 예시 (R1·R2 증빙): 입력 → 호출 → 보고
"""
import argparse
import json
import re
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

LIGHT_CALLS = {"set_light", "change_light", "set_mode"}


# ---------------- 읽기 ----------------
def read_hub(paths):
    files = []
    for p in paths:
        p = Path(p)
        files += sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    recs = []
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                print(f"! {f.name}:{n} JSON 아님 — 건너뜀", file=sys.stderr)
                continue
            r["_file"] = f.name
            recs.append(r)
    return files, recs


TS = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})")
RAM = re.compile(r"RAM (\d+)/(\d+)MB")
SWAP = re.compile(r"SWAP (\d+)/(\d+)MB")
GPU = re.compile(r"GR3D_FREQ (\d+)%")
CPU = re.compile(r"CPU \[([^\]]*)\]")
VIN = re.compile(r"(?:VDD_IN|POM_5V_IN) (\d+)mW")


def read_tegra(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = RAM.search(line)
        if not m:
            continue
        ts = TS.match(line)
        cpu = [int(x.split("%")[0]) for x in (CPU.search(line).group(1).split(",") if CPU.search(line) else []) if "%" in x]
        rows.append({
            "naive": datetime.strptime(ts.group(1), "%m-%d-%Y %H:%M:%S") if ts else None,
            "ram": int(m.group(1)), "ram_total": int(m.group(2)),
            "swap": int(SWAP.search(line).group(1)) if SWAP.search(line) else None,
            "gpu": int(GPU.search(line).group(1)) if GPU.search(line) else None,
            "cpu": sum(cpu) / len(cpu) if cpu else None,
            "vin": int(VIN.search(line).group(1)) if VIN.search(line) else None,
        })
    return rows


# ---------------- 정리 ----------------
def stats(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    return {"n": len(xs), "median": statistics.median(xs), "p90": xs[min(len(xs) - 1, int(round(0.9 * (len(xs) - 1))))],
            "mean": statistics.fmean(xs), "min": xs[0], "max": xs[-1]}


def input_kind(turn):
    ctx = turn.get("ctx") or {}
    if turn.get("command"):
        return "폰 명령"
    if ctx.get("event"):
        return f"이벤트 {ctx['event']}"
    if ctx.get("gesture"):
        return "동작"
    return "기타"


def analyze(recs):
    turns, calls, gestures, errors, pending = [], [], [], [], []
    for r in recs:
        k = r.get("kind")
        if k == "call":
            calls.append(r)
            pending.append(r)
        elif k == "turn":
            r["_calls"] = pending
            pending = []
            turns.append(r)
        elif k == "gesture":
            gestures.append(r)
        elif k == "error" or (k in ("dial_fail",)):
            errors.append(r)
    out = {"turns": len(turns), "gestures": len(gestures), "calls": len(calls)}

    # 전체 루프
    loop = {}
    for t in turns:
        loop.setdefault(input_kind(t), []).append(t.get("loop_ms"))
    out["loop_ms"] = {k: stats(v) for k, v in sorted(loop.items())}
    out["llm_ms"] = {k: stats([t.get("llm_ms") for t in turns if input_kind(t) == k]) for k in sorted(loop)}

    # 동작 → 무드등 ACK
    wait = [round((g["got"] - g["t"]) * 1000) for g in gestures if isinstance(g.get("got"), (int, float)) and isinstance(g.get("t"), (int, float))]
    light_at, light_ack = [], []
    for t in turns:
        if input_kind(t) != "동작":
            continue
        for c in t["_calls"]:
            if c.get("name") in LIGHT_CALLS and not c.get("error") and c.get("at_ms") is not None:
                light_at.append(c["at_ms"])
                light_ack.append(c.get("ms"))
                break
    out["gesture_to_light"] = {"at_ms": stats(light_at), "recog_wait_ms": stats(wait), "light_call_ms": stats(light_ack)}

    # LLM 단계
    steps = [s for t in turns for s in (t.get("steps") or [])]
    tps = []
    for s in steps:
        if s.get("predicted_per_second"):
            tps.append(s["predicted_per_second"])
        elif s.get("predicted_n") and s.get("predicted_ms"):
            tps.append(s["predicted_n"] / s["predicted_ms"] * 1000)
    out["llm_steps"] = {"server_ms": stats([s.get("server_ms") for s in steps]),
                        "steps_per_turn": stats([len(t.get("steps") or []) for t in turns if t.get("steps")]),
                        "prompt_tokens": stats([s.get("prompt_tokens") for s in steps]),
                        "tokens_per_sec": stats(tps),
                        "request_errors": sum(1 for s in steps if s.get("error")),
                        "rejected": sum(1 for s in steps if s.get("rejected")),
                        "guard": sum(1 for s in steps if s.get("guard"))}

    # 동작 인식
    per = {}
    for g in gestures:
        per.setdefault(g.get("gesture"), []).append(g)
    out["gesture"] = {name: {"n": len(v), "conf_mean": statistics.fmean(x.get("conf") or 0 for x in v)} for name, v in sorted(per.items(), key=lambda x: str(x[0]))}
    out["infer_ms"] = stats([g.get("infer_ms") for g in gestures])

    # 장치 호출
    by = {}
    for c in calls:
        by.setdefault(c.get("name"), []).append(c)
    out["call_ms"] = {n: {**(stats([c.get("ms") for c in v]) or {"n": 0}), "fail": sum(1 for c in v if c.get("error"))} for n, v in sorted(by.items())}
    out["errors"] = [{"t": e.get("t"), "where": e.get("where") or e.get("kind"), "error": str(e.get("error"))[-160:]} for e in errors]
    return out, turns


def tegra_phases(rows, recs, turns, tz_offset):
    ts_rows = [r for r in rows if r["naive"]]
    hub_t = [r["t"] for r in recs if isinstance(r.get("t"), (int, float)) and r.get("kind") != "gesture"]
    res = {"samples": len(rows), "with_time": len(ts_rows), "tz_offset": None, "phases": {}}
    if not rows:
        return res
    res["all"] = summarize_tegra(rows)
    if not ts_rows or not hub_t:
        return res
    lo, hi = min(hub_t), max(hub_t)

    def epoch(r, off):
        return r["naive"].replace(tzinfo=timezone(timedelta(hours=off))).timestamp()
    if tz_offset is None:                         # 허브 로그와 가장 많이 겹치는 시간대
        tz_offset = max(range(-12, 15), key=lambda o: sum(1 for r in ts_rows if lo - 600 <= epoch(r, o) <= hi + 600))
    res["tz_offset"] = tz_offset
    llm = [(t["t"] - (t.get("llm_ms") or 0) / 1000, t["t"]) for t in turns if t.get("llm_ms")]
    ph = {"대기 (허브 실행 전)": [], "허브 실행 중 · LLM 쉼 (동작 모델만)": [], "LLM 추론 중": [], "허브 끝난 뒤": []}
    for r in ts_rows:
        e = epoch(r, tz_offset)
        if e < lo:
            ph["대기 (허브 실행 전)"].append(r)
        elif e > hi:
            ph["허브 끝난 뒤"].append(r)
        elif any(a - 0.5 <= e <= b + 0.5 for a, b in llm):   # tegrastats는 1초 평균이라 앞뒤 0.5초 여유
            ph["LLM 추론 중"].append(r)
        else:
            ph["허브 실행 중 · LLM 쉼 (동작 모델만)"].append(r)
    res["phases"] = {k: summarize_tegra(v) for k, v in ph.items() if v}
    return res


def summarize_tegra(rows):
    def col(k):
        return [r[k] for r in rows if r[k] is not None]
    return {"n": len(rows), "vin_mw": stats(col("vin")), "ram_mb": stats(col("ram")),
            "ram_total_mb": rows[0]["ram_total"], "gpu_pct": stats(col("gpu")), "cpu_pct": stats(col("cpu")),
            "swap_mb": stats(col("swap"))}


# ---------------- 표 ----------------
def f(x, nd=0):
    if x is None:
        return "—"
    return f"{x:,.{nd}f}"


def srow(label, s, nd=0, unit=""):
    if not s:
        return f"| {label} | 0 | — | — | — | — |"
    return f"| {label} | {s['n']} | {f(s['median'], nd)}{unit} | {f(s['p90'], nd)}{unit} | {f(s['min'], nd)}{unit} | {f(s['max'], nd)}{unit} |"


HEAD = "| | 개수 | 중앙값 | p90 | 최소 | 최대 |\n|---|---:|---:|---:|---:|---:|"


def call_text(c):
    name, args, res = c
    a = ",".join(f"{v}" for v in (args or {}).values())
    return f"{name}({a}){'' if (res or {}).get('ok') else ' ✗'}"


def markdown(files, out, turns, tegra, examples):
    L = [f"# 측정 정리 — {', '.join(f.name for f in files)}", ""]
    L += [f"턴 {out['turns']}개 · 동작 감지 {out['gestures']}개 · 장치 호출 {out['calls']}개 · 오류 {len(out['errors'])}개", ""]
    L += ["## 전체 루프 응답 시간 (입력 → 보고, ms)", "", "동작은 감지한 샘플 시각부터 잼 (창이 다 찰 때까지 기다리는 시간 포함).", "", HEAD]
    L += [srow(k, s) for k, s in out["loop_ms"].items()]
    L += ["", "### 그중 LLM (run_turn 전체, ms)", "", HEAD] + [srow(k, s) for k, s in out["llm_ms"].items()]
    g = out["gesture_to_light"]
    L += ["", "## 동작 → 무드등 반응 (ms)", "", HEAD,
          srow("동작 감지 → 조명 ACK", g["at_ms"]),
          srow("└ 인식 대기 (창 채우기 + 추론)", g["recog_wait_ms"]),
          srow("└ 조명 명령 ACK (C,LED)", g["light_call_ms"], 1),
          "", "나머지(대략 LLM 판단 시간)는 위 둘을 뺀 값."]
    s = out["llm_steps"]
    L += ["", "## LLM 단계 (서버 요청 한 번 = 단계)", "", HEAD,
          srow("서버 시간 (prompt + predicted, ms)", s["server_ms"], 1),
          srow("턴당 단계 수", s["steps_per_turn"]),
          srow("프롬프트 토큰", s["prompt_tokens"]),
          srow("토큰/초 (생성)", s["tokens_per_sec"], 1),
          "", f"요청 실패 {s['request_errors']} · 검증에서 막힌 호출 {s['rejected']} · 보험(CUBE_GUARD)이 고친 단계 {s['guard']}"]
    if not s["tokens_per_sec"]:
        L += ["", "토큰/초는 단계 기록에 생성 토큰 수가 없어서 비어 있음 → `llm/eval_fc.py` 채점 결과나 llama-server 로그에서."]
    L += ["", "## 동작 인식", "", "| 동작 | 개수 | 평균 conf |", "|---|---:|---:|"]
    L += [f"| {k} | {v['n']} | {v['conf_mean']:.2f} |" for k, v in out["gesture"].items()]
    L += ["", HEAD, srow("추론 시간 infer_ms", out["infer_ms"], 2)]
    L += ["", "## 장치 호출 ACK (ms)", "", "| 함수 | 개수 | 중앙값 | p90 | 최소 | 최대 | 실패 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for n, c in out["call_ms"].items():
        L.append(f"{srow(n, c if c.get('n') else None, 1)} {c['fail']} |")
    if tegra and tegra["samples"]:
        L += ["", "## 전력 · 메모리 (tegrastats)", ""]
        if tegra["tz_offset"] is not None:
            L += [f"젯슨 시각을 UTC{tegra['tz_offset']:+d}로 보고 허브 로그와 맞춤. LLM 추론 중 = 턴마다 보고 직전 llm_ms 구간.", ""]
        elif not tegra["with_time"]:
            L += ["tegrastats 줄에 시각이 없어서 구간을 못 나눔 → 전체만.", ""]
        L += ["| 구간 | 샘플 | VDD_IN 평균 (W) | VDD_IN 최대 (W) | RAM 최대 (MB) | GPU 평균 (%) | CPU 평균 (%) |", "|---|---:|---:|---:|---:|---:|---:|"]
        rows = {**tegra.get("phases", {}), "전체": tegra.get("all")}
        for k, v in rows.items():
            if not v:
                continue
            vin = v["vin_mw"]
            L.append(f"| {k} | {v['n']} | {f(vin and vin['mean'] / 1000, 2)} | {f(vin and vin['max'] / 1000, 2)} | "
                     f"{f(v['ram_mb'] and v['ram_mb']['max'])} / {v['ram_total_mb']:,} | {f(v['gpu_pct'] and v['gpu_pct']['mean'])} | {f(v['cpu_pct'] and v['cpu_pct']['mean'])} |")
    L += ["", f"## 함수 호출 로그 예시 (R1·R2 증빙, 앞 {len(examples)}개)", "", "| 입력 | 맥락 | 호출 | 보고 | LLM ms |", "|---|---|---|---|---:|"]
    for t in examples:
        ctx = t.get("ctx") or {}
        inp = f"폰: {t['command']}" if t.get("command") else (f"이벤트 {ctx['event']}" if ctx.get("event") else f"{ctx.get('gesture')} ({ctx.get('conf')})")
        mc = f"{ctx.get('brightness')}·{ctx.get('time_of_day')}·{ctx.get('mode')}"
        calls = " → ".join(call_text(c) for c in t.get("calls") or []) or "(없음)"
        say = str(t.get("say", "")).replace("|", "/")[:60]
        L.append(f"| {inp} | {mc} | {calls} | {say} | {f(t.get('llm_ms'))} |")
    if out["errors"]:
        L += ["", "## 오류", ""] + [f"- {e['where']}: `{e['error'].splitlines()[-1] if e['error'] else ''}`" for e in out["errors"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("logs", nargs="+", help="hub/logs/*.jsonl 또는 폴더")
    ap.add_argument("--tegra", help="tegrastats 로그")
    ap.add_argument("--tz-offset", type=int, help="젯슨 시간대(시간, 예: 9 = KST). 안 주면 자동")
    ap.add_argument("--examples", type=int, default=12, help="함수 호출 로그 예시 개수")
    ap.add_argument("--md", help="마크다운으로 저장")
    ap.add_argument("--json", help="숫자를 JSON으로 저장")
    a = ap.parse_args(argv)
    files, recs = read_hub(a.logs)
    if not recs:
        sys.exit("허브 로그가 비어 있음")
    out, turns = analyze(recs)
    tegra = tegra_phases(read_tegra(a.tegra), recs, turns, a.tz_offset) if a.tegra else None
    md = markdown(files, out, turns, tegra, turns[:a.examples])
    print(md)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps({"hub": out, "tegrastats": tegra}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
