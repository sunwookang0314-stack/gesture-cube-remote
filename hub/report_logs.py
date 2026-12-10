"""측정 로그 → 9장 숫자 표 (보고서·발표용). 목요일 젯슨에서 잰 것을 노트북에서 바로 정리한다.

    python hub/report_logs.py hub/logs/20261210-*.jsonl
    python hub/report_logs.py hub/logs/ --tegra tegrastats_loop.log --md report_1210.md --json report_1210.json

입력
  - 허브 로그 (hub/logs/<시각>.jsonl, P9): 동작·명령·턴·장치 호출. 파일 여러 개·폴더 가능
  - tegrastats 로그 (선택): `tegrastats --interval 1000 > ~/tegrastats_loop.log`
    줄마다 앞에 날짜·시각이 찍힘 (JetPack 5 이상). 젯슨 시간대는 허브 start 기록의 utc_offset을 씀
    (옛 로그라 없으면 허브 로그와 겹치는 쪽으로 추정, --tz-offset으로 고정 가능)

나오는 것 (9장 체크리스트 순서)
  - 전체 루프 응답 시간: 입력(동작 감지·폰 명령) → 보고까지 loop_ms, 입력 종류별
  - 동작 → 무드등 반응: 동작 감지 → 조명 ACK까지 (at_ms), 인식 대기 · LLM · 장치 ACK로 나눔
  - LLM: 턴 시간, 단계(서버 요청)별 서버 시간, 단계 수, 프롬프트 토큰
  - 동작 인식: 동작별 개수·conf, 추론 시간 infer_ms
  - 장치 호출 ACK: 함수별 ms·실패
  - 전력·메모리 (tegrastats): 허브 꺼짐 / 허브 켜짐·LLM 쉼 / LLM 추론 중 — VDD_IN, RAM, GPU, CPU
    허브 구간 = 파일마다 start(모델 로드 전)~stop 기록. 'LLM 추론 중' = 그 1초가 통째로 llm_ms 구간 안에 든 샘플만
시간 표는 실패가 없는 턴·성공한 호출만 쓴다 (ACK 타임아웃 1초가 섞이면 p90이 튐). 뺀 개수는 이유별로 따로 찍음.
  - 함수 호출 로그 예시 (R1·R2 증빙): 입력 → 호출 → 보고
"""
import argparse
import glob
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
    for arg in paths:
        for p in sorted(glob.glob(arg)) or [arg]:        # 윈도우 PowerShell은 *.jsonl을 안 펼쳐서 여기서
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
    p90 = statistics.quantiles(xs, n=10, method="inclusive")[8] if len(xs) >= 2 else xs[0]   # 보간 (적은 개수에서 p90 = 최대가 안 되게)
    return {"n": len(xs), "median": statistics.median(xs), "p90": p90,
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


def wall(r):
    """실제 시각. skip(시계 앞당기기)을 쓴 기록은 t가 밀려 있어서 wall을 따로 남김."""
    return r.get("wall", r.get("t"))


def turn_problem(t):
    """시간 표에서 뺄 이유 (없으면 None): 장치 호출 실패 · LLM 요청 실패 · 검증에서 막힌 호출."""
    if any(c.get("error") for c in t["_calls"]):
        return "장치 호출 실패"
    steps = t.get("steps") or []
    if any(s.get("error") for s in steps) or str(t.get("say", "")).startswith("(판단 실패"):
        return "LLM 요청 실패"
    if any(s.get("rejected") for s in steps):
        return "막힌 호출(rejected)"
    return None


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
        elif k == "error" or (k in ("dial_fail", "flip_fail")):
            errors.append(r)
    out = {"turns": len(turns), "gestures": len(gestures), "calls": len(calls)}
    ok_turns, excluded = [], {}
    for t in turns:
        why = turn_problem(t)
        if why:
            excluded[why] = excluded.get(why, 0) + 1
        else:
            ok_turns.append(t)
    out["excluded_turns"] = excluded

    # 전체 루프 (실패 없는 턴만)
    loop = {}
    for t in ok_turns:
        loop.setdefault(input_kind(t), []).append(t.get("loop_ms"))
    out["loop_ms"] = {k: stats(v) for k, v in sorted(loop.items())}
    out["llm_ms"] = {k: stats([t.get("llm_ms") for t in ok_turns if input_kind(t) == k]) for k in sorted(loop)}

    # 동작 → 무드등 ACK: 턴마다 짝지어서 (gesture t == turn t_in) 인식 대기 · 조명 ACK · 나머지
    by_t = {round(g["t"], 3): g for g in gestures if isinstance(g.get("t"), (int, float))}
    at, wait, ack, rest = [], [], [], []
    for t in ok_turns:
        if input_kind(t) != "동작" or not isinstance(t.get("t_in"), (int, float)):
            continue
        g = by_t.get(round(t["t_in"], 3))
        c = next((c for c in t["_calls"] if c.get("name") in LIGHT_CALLS and not c.get("error")), None)
        if not g or not isinstance(g.get("got"), (int, float)) or not c:
            continue
        a = c.get("light_at_ms", c.get("at_ms"))            # set_mode는 조명 ACK 직후 시각 (폰 발행 빼고)
        m = c.get("light_ms", c.get("ms"))
        if a is None or m is None:
            continue
        w = (g["got"] - g["t"]) * 1000
        at.append(a)
        wait.append(w)
        ack.append(m)
        rest.append(a - w - m)
    out["gesture_to_light"] = {"turns": len(at), "at_ms": stats(at), "recog_wait_ms": stats(wait),
                               "rest_ms": stats(rest), "light_call_ms": stats(ack)}

    # LLM 단계 (실패 없는 턴만). 토큰/초는 Σ생성 토큰 / Σ생성 ms (짧은 단계 값이 튀지 않게 토큰 가중)
    steps = [s for t in ok_turns for s in (t.get("steps") or [])]
    pn = [(s["predicted_n"], s["predicted_ms"]) for s in steps if s.get("predicted_n") and s.get("predicted_ms")]
    all_steps = [s for t in turns for s in (t.get("steps") or [])]
    out["llm_steps"] = {"server_ms": stats([s.get("server_ms") for s in steps]),
                        "steps_per_turn": stats([len(t.get("steps") or []) for t in ok_turns if t.get("steps")]),
                        "prompt_tokens": stats([s.get("prompt_tokens") for s in steps]),
                        "tokens_per_sec": (sum(n for n, _ in pn) / sum(m for _, m in pn) * 1000) if pn else None,
                        "tokens_steps": len(pn),
                        "request_errors": sum(1 for s in all_steps if s.get("error")),
                        "rejected": sum(1 for s in all_steps if s.get("rejected")),
                        "guard": sum(1 for s in all_steps if s.get("guard"))}

    # 동작 인식
    per = {}
    for g in gestures:
        per.setdefault(g.get("gesture"), []).append(g)
    out["gesture"] = {name: {"n": len(v), "conf_mean": statistics.fmean(x.get("conf") or 0 for x in v)} for name, v in sorted(per.items(), key=lambda x: str(x[0]))}
    out["infer_ms"] = stats([g.get("infer_ms") for g in gestures])

    # 장치 호출 (시간은 성공한 호출만, 실패는 개수로)
    by = {}
    for c in calls:
        by.setdefault(c.get("name"), []).append(c)
    out["call_ms"] = {n: {**(stats([c.get("ms") for c in v if not c.get("error")]) or {"n": 0}), "fail": sum(1 for c in v if c.get("error"))}
                      for n, v in sorted(by.items())}
    out["errors"] = [{"t": e.get("t"), "where": e.get("where") or e.get("kind"), "error": str(e.get("error"))[-160:]} for e in errors]
    out["skew_used"] = any("wall" in r for r in recs)
    return out, turns


def sessions(recs):
    """파일마다 허브 구간 [start(모델 로드 전), stop]. 기록이 없으면(옛 로그) 그 파일의 처음~끝. 실제 시각(wall) 기준."""
    by = {}
    for r in recs:
        by.setdefault(r["_file"], []).append(r)
    out = []
    for name, rs in by.items():
        ts = [wall(r) for r in rs if isinstance(wall(r), (int, float))]
        if not ts:
            continue
        st = next((r for r in rs if r.get("kind") == "start"), None)
        sp = next((r for r in rs if r.get("kind") == "stop"), None)
        out.append({"file": name, "lo": st.get("launch", wall(st)) if st else min(ts), "hi": wall(sp) if sp else max(ts),
                    "marked": bool(st and sp), "check": bool(st and st.get("check")),
                    "utc_offset": st.get("utc_offset") if st else None})
    return sorted(out, key=lambda x: x["lo"])


def tegra_phases(rows, recs, turns, tz_offset):
    ts_rows = [r for r in rows if r["naive"]]
    ses = sessions(recs)
    res = {"samples": len(rows), "with_time": len(ts_rows), "tz_offset": None, "tz_source": None, "phases": {},
           "sessions": [{k: v for k, v in x.items()} for x in ses], "warnings": []}
    if not rows:
        return res
    res["all"] = summarize_tegra(rows)
    if not ts_rows or not ses:
        return res

    def epoch(r, off):
        return r["naive"].replace(tzinfo=timezone(timedelta(hours=off))).timestamp()
    offs = {x["utc_offset"] for x in ses if x["utc_offset"] is not None}
    if tz_offset is not None:
        res["tz_source"] = "--tz-offset"
    elif len(offs) == 1:                          # 허브가 같은 젯슨 시계로 남긴 값 (tegrastats와 같음)
        tz_offset, res["tz_source"] = offs.pop(), "허브 start 기록"
    else:                                         # 옛 로그: 허브 구간과 가장 많이 겹치는 시간대
        def score(o):
            return sum(1 for r in ts_rows if any(x["lo"] <= epoch(r, o) <= x["hi"] for x in ses))
        sc = {o: score(o) for o in range(-12, 15)}
        best = max(sc.values())
        tops = [o for o, v in sc.items() if v == best]
        tz_offset, res["tz_source"] = (9 if 9 in tops else tops[0]), "추정"
        if len(tops) > 1 or best == 0:
            res["warnings"].append(f"시간대 추정이 확실하지 않음 (후보 {tops}) → --tz-offset 9 처럼 직접 주기")
    res["tz_offset"] = tz_offset
    llm = [(wall(t) - t["llm_ms"] / 1000, wall(t)) for t in turns if t.get("llm_ms") and isinstance(wall(t), (int, float))]
    ph = {"허브 꺼짐": [], "허브 켜짐 · LLM 쉼": [], "LLM 추론 중": []}
    hit = set()
    for r in ts_rows:
        e = epoch(r, tz_offset)                   # tegrastats 시각은 초 단위로 잘림 → 이 샘플은 [e, e+1)
        if not any(x["lo"] <= e < x["hi"] for x in ses):
            ph["허브 꺼짐"].append(r)
            continue
        inside = [i for i, (a, b) in enumerate(llm) if a <= e and e + 1 <= b]   # 그 1초가 통째로 LLM 구간 안
        if inside:
            ph["LLM 추론 중"].append(r)
            hit.update(inside)
        elif any(a - 1 < e < b for a, b in llm):  # 일부만 겹침 → 어느 쪽에도 안 넣음
            continue
        else:
            ph["허브 켜짐 · LLM 쉼"].append(r)
    res["phases"] = {k: summarize_tegra(v) for k, v in ph.items() if v}
    res["llm_turns"], res["llm_turns_hit"] = len(llm), len(hit)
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
    if out["excluded_turns"]:
        L += ["시간 표에서 뺀 턴: " + " · ".join(f"{k} {v}개" for k, v in out["excluded_turns"].items()), ""]
    if out["skew_used"]:
        L += ["⚠ `skip`(시계 앞당기기)을 쓴 기록이 있음 — 전력 구간은 실제 시각(wall)으로 나눴지만, 측정용이면 skip 없이 다시 돌리기", ""]
    L += ["## 전체 루프 응답 시간 (입력 → 보고, ms)", "",
          "동작은 감지한 샘플 시각부터 잼 (창이 다 찰 때까지 기다리는 시간 포함). 폰 명령은 run_turn 직전부터 (MQTT 수신·큐 대기 빠짐).", "", HEAD]
    L += [srow(k, s) for k, s in out["loop_ms"].items()]
    L += ["", "### 그중 LLM (run_turn 전체, ms)", "", HEAD] + [srow(k, s) for k, s in out["llm_ms"].items()]
    g = out["gesture_to_light"]
    L += ["", f"## 동작 → 무드등 반응 (ms, 조명을 켠 동작 턴 {g['turns']}개를 턴마다 나눔)", "", HEAD,
          srow("동작 감지 → 조명 ACK", g["at_ms"]),
          srow("└ 인식 대기 (got − t)", g["recog_wait_ms"]),
          srow("└ LLM 판단 등 (나머지)", g["rest_ms"]),
          srow("└ 조명 명령 ACK (C,LED)", g["light_call_ms"], 1),
          "", "인식 대기의 대부분은 잰 값이 아니라 `realtime.py`가 샘플 수로 거꾸로 계산한 창 길이(설계값)다 → 보고서엔 '창 (설계) + 추론 infer_ms'로.",
          "`set_mode`는 조명 ACK 직후 시각(`light_at_ms`)을 써서 폰 발행 시간은 안 들어간다."]
    s = out["llm_steps"]
    L += ["", "## LLM 단계 (서버 요청 한 번 = 단계)", "", HEAD,
          srow("서버 시간 (prompt + predicted, ms)", s["server_ms"], 1),
          srow("턴당 단계 수", s["steps_per_turn"]),
          srow("프롬프트 토큰", s["prompt_tokens"]),
          "", f"토큰/초 (생성, Σ토큰 ÷ Σ생성 ms, 단계 {s['tokens_steps']}개): **{f(s['tokens_per_sec'], 1)}**",
          "", f"요청 실패 {s['request_errors']} · 막힌 호출(`rejected` — 검증·실패 뒤 호출·반복 호출 차단 포함) {s['rejected']} · 보험(CUBE_GUARD)이 고친 단계 {s['guard']}"]
    if not s["tokens_per_sec"]:
        L += ["", "토큰/초는 단계 기록에 `predicted_n`·`predicted_ms`가 없어서 비어 있음 (llm/agent.py가 남기기 전 로그) → `llm/eval_fc.py` 채점 결과에서."]
    L += ["", "## 동작 인식", "", "| 동작 | 개수 | 평균 conf |", "|---|---:|---:|"]
    L += [f"| {k} | {v['n']} | {v['conf_mean']:.2f} |" for k, v in out["gesture"].items()]
    L += ["", HEAD, srow("추론 시간 infer_ms", out["infer_ms"], 2)]
    L += ["", "## 장치 호출 ACK (ms, 성공한 호출만)", "", "| 함수 | 개수 | 중앙값 | p90 | 최소 | 최대 | 실패 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for n, c in out["call_ms"].items():
        L.append(f"{srow(n, c if c.get('n') else None, 1)} {c['fail']} |")
    if tegra and tegra["samples"]:
        L += ["", "## 전력 · 메모리 (tegrastats)", ""]
        if tegra["tz_offset"] is not None:
            ses = tegra["sessions"]
            L += [f"젯슨 시각을 UTC{tegra['tz_offset']:+g}로 봄 ({tegra['tz_source']}). 허브 구간 {len(ses)}개"
                  + (f" (그중 --check {sum(1 for x in ses if x['check'])}개)" if any(x['check'] for x in ses) else "")
                  + ("" if all(x["marked"] for x in ses) else " — start/stop 기록이 없는 옛 로그는 처음~끝 기록으로") + ".",
                  f"LLM 추론 중 = 그 1초가 통째로 턴의 llm_ms 구간 안에 든 샘플만 (LLM 턴 {tegra['llm_turns']}개 중 {tegra['llm_turns_hit']}개에 샘플 있음). "
                  "일부만 겹친 샘플은 어느 구간에도 안 넣음.",
                  "허브 꺼짐 = llama-server가 모델을 올린 채 쉬는 상태 + 그 사이 다른 작업(TRT 빌드·채점)도 섞일 수 있음. "
                  "보고서의 LLM 전력은 `eval_fc`로 요청을 연달아 보내는 구간에서 따로 재고, 이 표는 참고로.", ""]
            L += [f"⚠ {w}" for w in tegra["warnings"]] + ([""] if tegra["warnings"] else [])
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
