# v4 튜닝 노트북의 원본. 이 파일을 고친 뒤 `python colab/make_notebook_v4.py`로 노트북을 다시 만든다 (노트북을 직접 고치지 않는다).
# `# %%` 한 줄이 칸 하나다. `# %% [markdown]` 칸은 줄 앞의 `# `를 떼고 설명 칸이 된다. __NEED__ 는 생성기가 파일 해시로 바꾼다.

# %% [markdown]
# # 큐브 리모컨 함수 호출 튜닝 — Qwen3 0.6B v4 (Kaggle판)
#
# v3(공식 79.4%)까지 틀리던 이유를 실험으로 확인하고 고친 판이다. 모델(Qwen3 0.6B)·LoRA 설정·채점 코드(`eval_fc`)·시험지(`test.jsonl`)는 v1~v3와 같다. 데이터, 학습량, 체크포인트 고르기가 다르다.
#
# **v3까지 확인한 원인** (노트북 PC에서 v3 GGUF에 직접 물어 확인, README "v4" 절)
#
# 1. 학습이 모자랐다. v3는 자기가 학습한 줄 중 '지금 상태 하나로 답이 갈리는' 46줄을 다시 물었을 때 23줄만 맞혔다. dev 정확도도 학습이 끝날 때까지 오르는 중이었다(56 → 60 → 71 → 71, 296스텝).
# 2. 빈 칸이 많았다. 뒤집기(모드 전환)의 16칸(밝기 2 × 시간 2 × 모드 4) 중 가장 적은 칸은 학습에 1줄이었다. 시연 5번 칸(어두움·낮·공부 모드)은 10줄.
# 3. 허브가 실제로 보내는 입력과 달랐다. 허브는 동작·명령이 오면 `idle_min`이 늘 0인데 학습에는 0이 1%였다. 모드를 바꾸면 조명·블라인드가 같이 바뀌는 것, 짧은 타이머 설정값도 없었다.
# 4. 체크포인트를 dev 100상황 하나로 골랐고 동점이면 뒤쪽을 골랐다. 고른 것 하나만 남겨서 다른 체크포인트를 볼 수 없었다.
#
# **v4에서 바꾼 것**
#
# - 데이터 `train_v4.jsonl`: v3 학습 상황을 그대로 두고, 답을 가르는 칸 하나만 다르고 나머지는 같은 '쌍둥이' 상황과 허브가 실제로 만드는 상태를 더했다(`make_data.py --v4`). 새 문장은 쓰지 않았다. 평가 전용 문장·context는 v3와 같은 검사로 막는다.
# - 학습량: 줄 수 × epoch이 v3의 약 9배다(10,282줄 × 4 epoch, v3는 2,368줄 × 2 epoch). 그 시간을 내려고 모든 줄에 똑같이 붙는 앞부분(system 문구 + 함수 목록, 1,015토큰)을 스텝마다 한 번만 계산한다. 이 방식이 원래 방식과 loss·기울기가 같은지 학습 전에 스스로 확인하고, 다르면 원래 방식으로 돈다.
# - 체크포인트: 학습 중 5번 채점하고 5개를 모두 `ckpt/`에 남긴다. 고르는 규칙은 아래에 미리 적어 둔다. 고르는 데 `test.jsonl`은 쓰지 않는다.
# - 한 번에 끝나게: GGUF 변환을 학습 전에 원본 모델로 한 번 돌려 본다. 변환기는 v3를 만든 날의 판으로 고정한다. 전체 시간을 정해 두고 학습 스텝 수를 거기에 맞춘다.
#
# **체크포인트 고르는 규칙** (돌리기 전에 정한 것)
#
# 1. dev 정확도 = `dev.jsonl` 100상황 + `dev_v4.jsonl` 200상황을 합친 300상황의 상황 정확도.
# 2. 가장 높은 dev 정확도에서 2점 안에 있는 체크포인트만 후보로 둔다(300상황에서 2점은 6상황이고, 이 정도 차이는 우연으로도 생긴다).
# 3. 후보 중 시연 대본 상황(`demo_v4.jsonl`의 core·var)을 가장 많이 맞힌 것 → 같으면 dev 정확도 → 대본 밖 상황(walk) → 더 뒤 스텝.
# 4. 시연 8번 문장("책 좀 보게 더 환하게 해 봐")은 채점해서 찍기만 하고 고르는 데 넣지 않는다. 학습에 없는 문장이라는 설명을 지키려는 것이다.
#
# 규칙으로 고른 것이 `qwen3-0.6b-cube-v4-Q8_0.gguf`이고 공식 수치는 이 파일로 잰다. 그다음 순위 2개는 `-alt1`, `-alt2`로 같이 내보낸다. 시연 날 문제가 생기면 바꿔 끼울 예비용이고 공식 수치에는 쓰지 않는다.
#
# **실행**: 데이터셋에 파일 7개를 올리고 `Save & Run All (Commit)`. Accelerator는 GPU T4, Internet은 On. 맨 위 칸의 `TOTAL_BUDGET_H`(전체 시간)에 맞춰 학습 스텝 수가 정해진다. 이 노트북의 수치는 참고용이고 공식 수치는 받은 GGUF를 노트북 PC에서 `eval_fc.py`로 다시 잰 값이다.

# %% [markdown]
# ## ① 준비
#
# 파일 판을 해시로 확인한다. 데이터가 다르면 멈춘다. `eval_fc.py`는 달라도 경고만 찍는다. 줄바꿈(Windows CRLF / GitHub LF)은 상관없다.

# %%
import gc, glob, hashlib, json, math, os, random, shutil, subprocess, sys, tarfile, time, traceback, urllib.request
T0 = time.time()

PILOT = False            # True면 전 과정을 줄여서 한 번 돌린다 (GPU 경로·변환·출력 확인용, 약 10분). 본 학습은 False
DRY = os.environ.get("CUBE_DRY") == "1"      # 노트북 PC CPU 검수용. Kaggle에서는 켜지지 않는다
TOTAL_BUDGET_H = 8.0     # 이 노트북 전체에 쓸 시간. 학습 스텝 수를 여기에 맞춘다 (Kaggle 한 번 실행 한도 12시간)
TARGET_EPOCHS = 4.0      # 시간이 남아도 이만큼만 학습한다
ROWS, SUB = 8, 2         # 한 스텝에 보는 줄 수 / 그 줄을 GPU에 한 번에 올리는 묶음 크기 (메모리가 모자라면 스스로 줄인다). T4에서 2로 스텝당 3.2초
N_CHECKS = 5             # 학습 중 채점 횟수 = 남기는 체크포인트 수
BAND = 2.0               # 고르는 규칙 2번의 2점
LLAMA_TAG = "b13007"     # GGUF 변환기 판. v3 GGUF를 만든 날(2026-12-05)의 llama.cpp
TMP = os.environ.get("CUBE_TMP", "/tmp/cube_v4")
os.makedirs(TMP, exist_ok=True)
os.makedirs("ckpt", exist_ok=True)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # 줄 길이가 스텝마다 달라 생기는 GPU 메모리 조각남을 줄인다 (torch를 부르기 전에 정한다)


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}분]", *a, flush=True)


if not DRY:   # 노트북 PC CPU 검수(2026-12-04) 때와 같은 판으로 고정한다
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.12.1", "peft==0.22.0",
                    "accelerate", "sentencepiece", "gguf", "protobuf"], check=True)


def sha(name):   # eval_fc.py의 test_sha256과 같은 방식: 줄바꿈을 CRLF로 통일한 뒤 해시
    return hashlib.sha256(open(name, "rb").read().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()[:16]


NEED = __NEED__
for name in NEED:   # 올린 데이터셋(/kaggle/input 아래)에서 찾아 작업 폴더로 복사한다. 같은 이름이 여럿이면 판이 맞는 것을 고른다
    found = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=lambda p: sha(p) != NEED[name])
    if found and not os.path.exists(name):
        shutil.copy(found[0], name)
for name, want in NEED.items():
    assert os.path.exists(name), f"{name} 이 없다 — 오른쪽 Input에 올린 데이터셋에 없다"
    got = sha(name)
    if name == "eval_fc.py" and got != want:
        print(f"주의: eval_fc.py 판이 다르다 ({got}) — 채점 코드가 바뀌었으면 튜닝 전 측정도 같은 판으로 다시 잰다")
        continue
    assert got == want, f"{name} 판이 다르다 ({got} ≠ {want}) — 레포 llm 폴더의 최신 파일을 올린다. 데이터를 다시 만들었으면 노트북도 다시 만든다"
    print("OK", name, got)

# %%
MODEL_ID = "Qwen/Qwen3-0.6B"
OUT_DIR = "qwen3-0.6b-cube-v4"
LR = 2e-4

import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from peft import LoraConfig, get_peft_model
from huggingface_hub import snapshot_download
from cube_tools import TOOLS, SYSTEM_PROMPT
import eval_fc
transformers.logging.set_verbosity_error()      # 생성할 때마다 뜨는 설정 경고(max_length 등)를 끈다

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or DRY, "GPU가 안 붙었다 — Settings의 Accelerator를 GPU T4로 켜고 다시 돌린다"
print(torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "| torch", torch.__version__, "| transformers", transformers.__version__)

for attempt in range(4):     # 모델 파일을 한 번 받아 두고 그 뒤로는 받아 둔 폴더만 읽는다 (몇 시간 뒤 저장할 때 인터넷에 기대지 않게)
    try:
        SNAP = snapshot_download(MODEL_ID)
        break
    except Exception as e:
        log(f"모델 받기 실패 {attempt + 1}/4: {e!r}")
        time.sleep(30)
else:
    raise RuntimeError("모델을 받지 못했다 — Settings의 Internet이 On인지 확인한다")
tok = AutoTokenizer.from_pretrained(SNAP)
model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32).to(device)   # T4는 bf16을 흉내만 내서 느리다 → v2·v3와 같이 fp32
print(f"파라미터 {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

# Qwen3의 '생각하기'를 끈다 (서버의 --reasoning-budget 0, eval_fc 렌더러와 같은 조건)
TEMPLATE_KW = dict(tools=TOOLS, enable_thinking=False)
eos = model.generation_config.eos_token_id
EOS_IDS = set(eos if isinstance(eos, list) else [eos])


def hf_predict(messages, gold):
    """messages = 정답 앞부분(호출 인자는 dict 그대로). eval_fc.ask()와 같게 온도 0·최대 128토큰. v1~v3 노트북과 같은 함수다."""
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True, **TEMPLATE_KW).to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=128, do_sample=False)
    n = ids["input_ids"].shape[1]
    new = out[0][n:]
    if len(new) and int(new[-1]) in EOS_IDS:   # 서버는 끝 토큰 글자를 출력에 넣지 않는다
        new = new[:-1]
    text = tok.decode(new, skip_special_tokens=False)
    return text.split("<end_function_call>")[0], {"prompt_tokens": n}


def run_suite(rows):
    """상황마다 eval_fc.run_item으로 채점한다. 한 상황이 예외로 죽어도 그 상황만 틀린 것으로 치고 계속한다."""
    res = []
    for s in rows:
        try:
            res.append(eval_fc.run_item(s, SYSTEM_PROMPT, lambda msgs: msgs, hf_predict))
        except Exception as e:
            res.append({"id": s["id"], "type": s["type"], "remap_kind": None, "ok": False, "steps": [], "crash": repr(e)[:300]})
    return res


def evaluate(rows, show=8):
    model.eval()
    res, t0 = [], time.time()
    for n in range(0, len(rows), 20):
        res += run_suite(rows[n:n + 20])
        print(f"  {len(res)}/{len(rows)} 상황 · 정답 {sum(r['ok'] for r in res)} · {time.time() - t0:.0f}s", flush=True)
    for r in [r for r in res if not r["ok"]][:show]:
        st = next((st for st in r["steps"] if st["verdict"] != "ok"), None)
        print("X", r["id"], *((f"단계{st['step']}", st["verdict"], "| 정답", st["gold"], "| 출력", st["got"] or st["text"][:60]) if st else (r.get("crash"),)))
    summ = {k: v for k, v in eval_fc.summarize(res).items() if not k.startswith("평균")}   # 속도는 젯슨 값만 쓴다
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return res, summ

# %% [markdown]
# ## ② 데이터
#
# `make_data.py --v4`와 `make_demo.py`가 만든 파일을 그대로 쓴다. 노트북에서 데이터를 새로 만들지 않는다.
#
# 줄마다 마지막 assistant 메시지(함수 호출 또는 말)에만 loss를 건다(v1~v3와 같다). 모든 줄의 앞부분이 어디까지 같은지도 여기서 센다.

# %%
load = lambda name: [json.loads(l) for l in open(name, encoding="utf-8")]
train_rows, dev_rows, dev4_rows = load("train_v4.jsonl"), load("dev.jsonl"), load("dev_v4.jsonl")
demo_rows, eval_rows = load("demo_v4.jsonl"), load("test.jsonl")
assert all(r["messages"][0]["content"] == SYSTEM_PROMPT for r in train_rows + dev_rows + dev4_rows + demo_rows + eval_rows), \
    "system 문구가 cube_tools와 다르다"
if PILOT or DRY:        # 줄인 판: 전 과정이 도는지만 본다
    pick = lambda rows, n: rows[::max(1, len(rows) // n)][:n]
    n_dev, n_dev4, n_final = (2, 2, 2) if DRY else (6, 8, 8)
    demo_rows = ([s for s in demo_rows if s["case"] == "core" and not s["hold"]][:1 if DRY else 3] + [s for s in demo_rows if s["hold"]][:1]
                 + [s for s in demo_rows if s["case"] == "var" and not s["hold"]][:1] + [s for s in demo_rows if s["case"] == "walk"][:1])
    dev_rows, dev4_rows, eval_final = pick(dev_rows, n_dev), pick(dev4_rows, n_dev4), pick(eval_rows, n_final)
    QUICK = pick(eval_rows, 2 if DRY else 4)
    TOTAL_BUDGET_H, N_CHECKS = 0.75, 2
else:
    eval_final, QUICK = eval_rows, eval_rows[::4]
SCRIPT_IDS = [s["id"] for s in demo_rows if s["case"] in ("core", "var") and not s["hold"]]
CORE_IDS = [s["id"] for s in demo_rows if s["case"] == "core" and not s["hold"]]
WALK_IDS = [s["id"] for s in demo_rows if s["case"] == "walk"]
HOLD_IDS = [s["id"] for s in demo_rows if s["hold"]]
SCENE = {s["id"]: s["scene"] for s in demo_rows}
print(len(train_rows), "학습 줄 / dev", len(dev_rows), "+ dev_v4", len(dev4_rows), "상황 / 시연 모의", len(demo_rows),
      f"상황(대본 {len(SCRIPT_IDS)}, 대본 밖 {len(WALK_IDS)}, 8번 문장 {len(HOLD_IDS)}) / 평가", len(eval_rows), "상황")


def encode(messages):
    """[정답 직전까지 = 프롬프트] + [정답] 으로 나누고, 정답 부분만 loss를 계산하게 한다 (v1~v3와 같은 함수)."""
    prev = messages[:-1]
    full = tok.apply_chat_template(messages, tokenize=False, **TEMPLATE_KW)
    for gen in (True, False):
        prefix = tok.apply_chat_template(prev, tokenize=False, add_generation_prompt=gen, **TEMPLATE_KW)
        if full.startswith(prefix):
            break
    else:
        raise ValueError("프롬프트와 정답을 나눌 수 없음")
    p = tok(prefix, add_special_tokens=False)["input_ids"]
    t = tok(full[len(prefix):], add_special_tokens=False)["input_ids"]
    return p + t, [-100] * len(p) + t


t = time.time()
data = [encode(r["messages"]) for r in train_rows]
lens = sorted(len(x) for x, _ in data)
print(f"길이: 최대 {lens[-1]} / 중간 {lens[len(lens) // 2]} 토큰 ({time.time() - t:.0f}s)")
print("정답 부분 예:", repr(tok.decode([t for t in data[0][1] if t != -100])))
assert lens[-1] <= 1500, "줄이 예상보다 길다 (v3 최대 1288) — 데이터를 확인한다"

# 모든 줄에 똑같이 붙는 앞부분 (system 문구 + 함수 목록 + user 메시지 머리)
NP = len(data[0][0])
for x, _ in data:
    n = 0
    while n < min(NP, len(x)) and x[n] == data[0][0][n]:
        n += 1
    NP = n
PRE = data[0][0][:NP]
suf = [(x[NP:], y[NP:]) for x, y in data]
assert all(v == -100 for _, y in data for v in y[:NP + 1]) and all(len(x) > 1 for x, _ in suf), "앞부분에 정답 토큰이 들어 있다"
print(f"같은 앞부분 {NP}토큰 / 줄마다 다른 뒷부분: 최대 {max(len(x) for x, _ in suf)}, 중간 {sorted(len(x) for x, _ in suf)[len(suf) // 2]}토큰")

# %% [markdown]
# ## ③ GGUF 변환을 먼저 돌려 본다
#
# 학습이 끝난 뒤에 변환이 실패하면 몇 시간이 날아간다. 그래서 아직 학습하지 않은 모델로 [LoRA 합치기 → 저장 → 토크나이저 복사 → Q8_0 GGUF 변환]을 한 번 끝까지 돌린다. 여기서 실패하면 학습 전에 멈춘다.
#
# 체크포인트마다 원본 모델을 CPU에 새로 올려서 LoRA 가중치를 넣고 합친다. 학습 중인 GPU 모델은 건드리지 않는다. 합치기 전과 후의 출력이 같은지도 같이 찍는다.

# %%
LORA_CFG = dict(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",          # v1~v3와 같다
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
# 토크나이저는 학습하지 않았으므로 원본 파일을 그대로 복사한다 (transformers 5.x가 다시 저장한 토크나이저는 변환기의 어휘 크기 검사에서
# 실패할 수 있다). chat 템플릿도 원본 그대로 GGUF에 들어간다 → eval_fc가 /props로 읽어 학습 때와 같은 모양으로 그린다.
TOKENIZER_FILES = {"tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja", "vocab.json", "merges.txt"}
PROBE = torch.tensor([data[0][0][-256:]])


def get_converter():
    """llama.cpp 변환 스크립트. 고정한 판의 소스 묶음에서 필요한 것만 푼다. 안 되면 최신판을 git으로 받는다."""
    script = os.path.join(TMP, f"llama.cpp-{LLAMA_TAG}", "convert_hf_to_gguf.py")
    if os.path.exists(script):
        return script
    try:
        tgz = os.path.join(TMP, "llama.tar.gz")
        if not os.path.exists(tgz):
            urllib.request.urlretrieve(f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_TAG}.tar.gz", tgz)
        with tarfile.open(tgz) as tf:
            keep = [m for m in tf.getmembers() if m.name.split("/")[1:2] and m.name.split("/")[1] in ("convert_hf_to_gguf.py", "conversion", "gguf-py")]
            tf.extractall(TMP, members=keep, filter="data")
        assert os.path.exists(script)
        return script
    except Exception as e:
        log(f"고정한 판({LLAMA_TAG})을 못 받았다: {e!r} → 최신판을 받는다")
        dest = os.path.join(TMP, "llama.cpp-head")
        if not os.path.exists(dest):
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", dest], check=True)
        return os.path.join(dest, "convert_hf_to_gguf.py")


def export_gguf(state, name):
    """LoRA 가중치(state. None이면 학습 전 초기값)를 원본에 합쳐 Q8_0 GGUF로 만든다. (파일 이름, 합치기 전후 출력 차이)를 돌려준다."""
    t, tmp, out = time.time(), os.path.join(TMP, name), f"{name}-Q8_0.gguf"
    shutil.rmtree(tmp, ignore_errors=True)
    pm = get_peft_model(AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.float32), LoraConfig(**LORA_CFG))
    if state is not None:
        missing, unexpected = pm.load_state_dict(state, strict=False)
        assert not unexpected and not any("lora_" in k for k in missing), "LoRA 가중치를 넣지 못했다"
    pm.eval()
    with torch.no_grad():
        before = pm(input_ids=PROBE).logits[0, -1]
        merged = pm.merge_and_unload()      # LoRA 보조 가중치를 원래 가중치에 합쳐 보통 모델로 만든다
        diff = float((merged(input_ids=PROBE).logits[0, -1] - before).abs().max())
    merged.save_pretrained(tmp)
    for f in os.listdir(SNAP):
        if f in TOKENIZER_FILES:
            shutil.copy(os.path.join(SNAP, f), os.path.join(tmp, f))
    r = subprocess.run([sys.executable, get_converter(), tmp, "--outfile", out, "--outtype", "q8_0"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0 and os.path.exists(out), "GGUF 변환 실패:\n" + ((r.stdout or "") + (r.stderr or ""))[-3000:]
    size = os.path.getsize(out)
    assert size > 4e8 and open(out, "rb").read(4) == b"GGUF", f"GGUF 파일이 이상하다 ({size}바이트)"
    del pm, merged
    shutil.rmtree(tmp, ignore_errors=True)
    gc.collect()
    log(f"{out} {size / 2**20:.0f}MB · 합치기 전후 출력 차이 {diff:.2e} · {time.time() - t:.0f}s")
    if diff > 1e-2:
        print(f"주의: 합치기 전후 출력 차이가 크다 ({diff:.2e}) — 이 GGUF는 채점 전에 확인한다")
    return out, diff


smoke, _ = export_gguf(None, "smoke")
SMOKE_SIZE = os.path.getsize(smoke)
os.remove(smoke)
log("변환 경로 확인 끝 (학습 전 모델, 파일은 지웠다)")

# %% [markdown]
# ## ④ 학습 전 확인
#
# `eval_fc.run_item()`이 상황마다 정답 대화의 앞부분을 넣고 다음 assistant 메시지 하나를 예측하게 한다. 판정(`grade`)과 집계(`summarize`)는 `eval_fc.py`와 같다. 여기서는 40상황만 재서 채점 경로가 도는지 본다. 공식 튜닝 전 수치는 README에 있다: 원본 Qwen3 0.6B 짧은 문구 18.1%, 규칙 문구 18.8% (노트북 CPU, GGUF).

# %%
before_res, before = evaluate(QUICK)
assert not any("crash" in r for r in before_res), "채점 경로가 죽는다: " + str(next(r["crash"] for r in before_res if "crash" in r))

# %% [markdown]
# ## ⑤ 학습
#
# - LoRA 설정, 학습률(2e-4, 5% warmup 뒤 cosine), 기울기 자르기(1.0)는 v1~v3와 같다. 한 스텝에 보는 줄 수는 16에서 8로 줄였다(같은 줄 수로 가중치를 두 배 자주 고친다).
# - **앞부분 한 번만 계산**: 한 스텝의 8줄은 앞 1,015토큰이 글자까지 같다. 앞부분을 한 번 계산해 층마다 나온 중간값(K/V)을 8줄이 같이 쓰고, 줄마다 다른 뒷부분만 따로 계산한다. 기울기는 뒷부분에서 앞부분 중간값까지 구해 모은 뒤 앞부분을 한 번만 거슬러 올라간다. 수식으로는 줄마다 통째로 계산한 것과 같은 값이다.
# - 그래도 구현이 틀릴 수 있으니 학습 전에 같은 8줄을 두 방식으로 계산해 loss와 기울기를 비교한다. 다르면 원래 방식(v3와 같은 줄 단위)으로 돈다. 20스텝 뒤에 loss를 한 번 더 비교한다.
# - 스텝 수는 속도를 재서 `TOTAL_BUDGET_H` 안에 끝나게 정한다. 학습 중에도 남은 시간을 보고, 모자라면 일찍 끝내고 마지막 채점을 한다.
# - GPU 메모리가 모자라면 묶음 크기를 반으로 줄여 그 스텝을 다시 한다. loss가 숫자가 아니면 그 스텝을 버린다.

# %%
torch.manual_seed(0)                      # LoRA 보조 행렬 초기값 고정 (다시 돌려도 같은 출발점)
model = get_peft_model(model, LoraConfig(**LORA_CFG))
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"학습 파라미터 {sum(p.numel() for p in trainable) / 1e6:.1f}M")
opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
core = model.get_base_model()             # LoRA가 층 안에 끼워진 원래 모델. 몸통(core.model)과 단어 사전 층(core.lm_head)을 따로 부른다
body, head = core.model, core.lm_head
PRE_IDS = torch.tensor([PRE], device=device)
OOM = torch.cuda.OutOfMemoryError
inject_oom = False                        # 줄인 판에서만 켠다: 메모리 부족을 한 번 흉내 내 복구 경로를 시험한다


def prefix_kv():
    """앞부분을 한 번 계산해 층마다 (K, V)를 돌려준다. 기울기가 흐르는 값이다 (LoRA가 앞부분 계산에도 들어가므로)."""
    out = body(input_ids=PRE_IDS, use_cache=True)
    return [(l.keys, l.values) for l in out.past_key_values.layers]


def suffix_losses(kv, rows):
    """뒷부분 묶음을 앞부분 (K, V)에 이어 계산한다. 줄마다 정답 토큰 평균 loss를 돌려준다 (v3의 줄 단위 loss와 같은 값)."""
    B, T = len(rows), max(len(x) for x, _ in rows)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    lab = torch.full((B, T), -100, dtype=torch.long)
    att = torch.zeros((B, NP + T), dtype=torch.long)
    att[:, :NP] = 1
    for i, (x, y) in enumerate(rows):
        ids[i, :len(x)], lab[i, :len(y)], att[i, NP:NP + len(x)] = torch.tensor(x), torch.tensor(y), 1
    ids, lab, att = ids.to(device), lab.to(device), att.to(device)
    cache = DynamicCache(ddp_cache_data=[(k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in kv])
    h = body(input_ids=ids, attention_mask=att, past_key_values=cache, use_cache=True).last_hidden_state
    keep = lab[:, 1:] != -100                              # 다음 토큰이 정답인 자리만 단어 사전 크기로 편다
    ce = torch.nn.functional.cross_entropy(head(h[:, :-1][keep]).float(), lab[:, 1:][keep], reduction="none")
    return torch.zeros(B, device=device).index_add(0, keep.nonzero()[:, 0], ce) / keep.sum(1)


def fast_step(idx, sub):
    """줄 번호 idx의 평균 loss 기울기를 쌓는다 (앞부분 한 번). 줄마다의 loss를 idx 순서로 돌려준다."""
    global inject_oom
    kv = prefix_kv()
    leaf = [(k.detach().requires_grad_(True), v.detach().requires_grad_(True)) for k, v in kv]
    order = sorted(idx, key=lambda j: len(suf[j][0]))      # 길이가 비슷한 줄끼리 묶어 빈칸 채우기를 줄인다
    losses = {}
    for i in range(0, len(order), sub):
        part = order[i:i + sub]
        per = suffix_losses(leaf, [suf[j] for j in part])
        (per.sum() / len(idx)).backward()                  # LoRA 기울기(뒷부분 몫)와 앞부분 (K, V)에 대한 기울기가 쌓인다
        losses.update(zip(part, per.detach().tolist()))
        if inject_oom:
            inject_oom = False
            raise OOM("메모리 부족 흉내 (줄인 판에서 복구 경로 시험)")
    torch.autograd.backward([t for pair in kv for t in pair], [t.grad for pair in leaf for t in pair])   # 앞부분 몫
    return [losses[j] for j in idx]


def naive_step(idx):
    """v3와 같은 방식: 줄마다 통째로 계산한다."""
    losses = []
    for j in idx:
        x, y = data[j]
        loss = model(input_ids=torch.tensor([x], device=device), labels=torch.tensor([y], device=device)).loss
        (loss / len(idx)).backward()
        losses.append(loss.item())
    return losses


def grad_vec():
    # float64로 바꿔서 비교한다: 1000만 개를 float32로 더하면 cos가 1.001처럼 나와 0.999 기준이 흔들린다
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in trainable]).double()


def same_loss(idx):
    """두 방식의 줄별 loss 차이 (기울기 없이)."""
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            a = suffix_losses(prefix_kv(), [suf[j] for j in idx]).tolist()
            b = [model(input_ids=torch.tensor([data[j][0]], device=device), labels=torch.tensor([data[j][1]], device=device)).loss.item() for j in idx]
    finally:
        model.train(was)
    return max(abs(x - y) for x, y in zip(a, b)), a, b


FAST, SUB_NOW, n_oom = True, SUB, 0
probe = sorted(range(len(data)), key=lambda j: -len(data[j][0]))[:ROWS // 2] + list(range(ROWS - ROWS // 2))   # 가장 긴 줄 4개 + 앞 4줄
peak = lambda: torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
reset_peak = lambda: torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
try:
    model.eval()                          # dropout을 꺼야 두 방식이 같은 값을 낸다
    opt.zero_grad(set_to_none=True)
    reset_peak()
    t = time.time()
    la = fast_step(probe, SUB_NOW)
    t_fast, m_fast = time.time() - t, peak()
    ga = grad_vec()
    opt.zero_grad(set_to_none=True)
    reset_peak()
    t = time.time()
    try:
        lb = naive_step(probe)
    except OOM:                           # 줄 단위 방식만 메모리가 모자란 경우: 비교할 수 없으니 빠른 방식을 그대로 쓴다
        lb = None
    if lb is None:
        print(f"줄 단위 방식이 메모리 부족이라 두 방식 비교를 건너뛴다 (앞부분 한 번 방식 {t_fast:.1f}s · GPU 최대 {m_fast:.1f}GB). "
              "같은 비교는 축소 실행(pilot)에서 통과했다")
    else:
        t_naive, m_naive = time.time() - t, peak()
        gb = grad_vec()
        d_loss = max(abs(x - y) for x, y in zip(la, lb))
        cos = float(torch.nn.functional.cosine_similarity(ga, gb, dim=0))
        ratio = float(ga.norm() / gb.norm())
        print(f"두 방식 비교 ({ROWS}줄, 묶음 {SUB_NOW}): loss 차이 최대 {d_loss:.2e} · 기울기 방향 일치(cos) {cos:.6f} · 크기 비 {ratio:.5f} · "
              f"시간 {t_fast:.1f}s / {t_naive:.1f}s" + (f" · GPU 최대 {m_fast:.1f}GB / {m_naive:.1f}GB" if device == "cuda" else ""))
        assert d_loss < 5e-3 and cos > 0.999 and abs(ratio - 1) < 0.01, "두 방식의 값이 다르다"
        del gb
    del ga
except Exception:
    traceback.print_exc()
    FAST = False
    print("→ 앞부분 한 번만 계산하는 방식을 쓰지 않고 v3와 같은 줄 단위 방식으로 학습한다")
opt.zero_grad(set_to_none=True)
gc.collect()
if device == "cuda":
    torch.cuda.empty_cache()


def do_step(idx):
    """한 스텝의 기울기를 쌓고 줄별 loss를 돌려준다. 메모리가 모자라면 묶음을 줄여 다시 하고, 그래도 안 되면 None."""
    global SUB_NOW, n_oom
    while True:
        try:
            return fast_step(idx, SUB_NOW) if FAST else naive_step(idx)
        except OOM as e:
            err = str(e)[:80]
        opt.zero_grad(set_to_none=True)      # 여기는 except 밖이다 (예외가 잡고 있던 메모리가 풀린 뒤)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        n_oom += 1
        if not FAST or SUB_NOW == 1:
            log(f"메모리 부족으로 이 스텝을 버린다 ({err})")
            return None
        SUB_NOW //= 2
        log(f"메모리 부족 → 묶음 크기 {SUB_NOW}로 줄여 다시 한다 ({err})")


# 속도를 재서 스텝 수를 정한다 (dropout이 켜진 학습 상태로 2스텝, 가중치는 고치지 않는다)
inject_oom = FAST and (PILOT or DRY)
model.train()
random.seed(0)
t = time.time()
for _ in range(2):
    assert do_step(random.sample(range(len(data)), ROWS)) is not None, "속도 재기 스텝이 메모리 부족으로 실패했다"
    opt.zero_grad(set_to_none=True)
SEC_STEP = (time.time() - t) / 2
N_ITEMS = len(dev_rows) + len(dev4_rows) + len(demo_rows)
CHECK_SEC = N_ITEMS * 3.6                                  # 채점 한 번 예상 시간 (v3: 상황당 3.35초). 첫 채점 뒤 실제 값으로 바꾼다
END_RESERVE = 300 + len(eval_final) * 4.5 + 3 * 150        # 끝난 뒤 쓸 시간: 여유 + 평가 채점 + GGUF 3개
DEADLINE = T0 + TOTAL_BUDGET_H * 3600
target = int(TARGET_EPOCHS * (len(data) // ROWS))
fit = int((DEADLINE - time.time() - END_RESERVE - N_CHECKS * CHECK_SEC) / SEC_STEP)
steps = (24 if PILOT else 3) if PILOT or DRY else min(target, fit)
assert steps >= (1 if PILOT or DRY else 300), f"시간이 모자라 {steps}스텝밖에 못 돈다 — TOTAL_BUDGET_H를 늘린다"
CHECK_AT = sorted({max(1, round(steps * i / N_CHECKS)) for i in range(1, N_CHECKS + 1)})
log(f"방식: {'앞부분 한 번' if FAST else '줄 단위(v3)'} · 스텝당 {SEC_STEP:.1f}s · 계획 {steps}스텝 = {steps * ROWS / len(data):.2f} epoch "
    f"(목표 {target}스텝, 시간 안에 되는 양 {fit}스텝) · 채점 스텝 {CHECK_AT} · 학습 예상 {steps * SEC_STEP / 3600:.1f}시간")


def lr_at(s):
    """s = 이미 끝낸 스텝 수. v1~v3의 get_cosine_schedule_with_warmup(5% warmup)과 같은 모양."""
    w = max(1, int(steps * 0.05))
    return LR * s / w if s < w else LR * 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, steps - w)))


def batches():
    while True:
        order = list(range(len(data)))
        random.shuffle(order)
        for i in range(0, len(order) - ROWS + 1, ROWS):    # epoch 끝에 ROWS로 안 나눠떨어지는 줄은 그 epoch에서 뺀다 (다음 epoch에 다시 섞인다)
            yield order[i:i + ROWS]


def replan():
    """남은 시간 안에 끝나게 스텝 수를 줄인다 (늘리지는 않는다). 채점이 예상보다 오래 걸려서 학습 스텝이 크게 깎일 때는
    남은 채점 횟수를 줄인다. 학습량이 모자랐던 것이 v3의 원인이라 스텝을 먼저 지킨다."""
    global steps, CHECK_AT
    ahead = [c for c in CHECK_AT if c > step]
    if not ahead or not step_sec:
        return
    sec = sum(step_sec[-20:]) / len(step_sec[-20:])
    room = DEADLINE - time.time() - END_RESERVE
    can = lambda k: min(steps, step + max(0, int((room - k * CHECK_SEC) / sec)))      # 채점을 k번 더 할 때 갈 수 있는 스텝
    k = len(ahead)
    if can(k) >= steps:
        return
    while k > 1 and can(k) - step < 0.7 * (can(1) - step):
        k -= 1
    steps = can(k)
    CHECK_AT = sorted({c for c in CHECK_AT if c <= step} | {round(step + (steps - step) * i / k) for i in range(1, k + 1)})
    log(f"남은 시간이 모자라다 (스텝당 {sec:.1f}s, 채점 한 번 {CHECK_SEC:.0f}s) → 스텝 수를 {steps}로 줄인다. 채점 스텝 {CHECK_AT}")


history, states, train_log, step_sec = [], {}, [], []
count = lambda rs, ids=None: sum(r["ok"] for r in rs if ids is None or r["id"] in ids)


def checkpoint(step):
    """LoRA 가중치를 ckpt/에 남기고 dev·dev_v4·시연 모의 세트를 채점한다. test는 쓰지 않는다."""
    global CHECK_SEC
    t = time.time()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(state, f"ckpt/step_{step:05d}.pt")
    states[step] = state
    model.eval()
    try:
        r_dev, r_dev4, r_demo = run_suite(dev_rows), run_suite(dev4_rows), run_suite(demo_rows)
    finally:
        model.train()
    types = {}
    for r in r_dev + r_dev4:
        types.setdefault(r["type"], [0, 0])
        types[r["type"]][0] += r["ok"]
        types[r["type"]][1] += 1
    h = {"step": step, "epoch": round(step * ROWS / len(data), 2), "dev": count(r_dev), "dev4": count(r_dev4),
         "pooled": round((count(r_dev) + count(r_dev4)) / (len(r_dev) + len(r_dev4)) * 100, 1),
         "demo_script": count(r_demo, SCRIPT_IDS), "demo_core": count(r_demo, CORE_IDS), "demo_walk": count(r_demo, WALK_IDS),
         "hold": count(r_demo, HOLD_IDS), "types": {k: f"{a}/{b}" for k, (a, b) in types.items()},
         "demo_fail": [f"{r['id']} {SCENE[r['id']]}" for r in r_demo if not r["ok"]],
         "crash": sum("crash" in r for r in r_dev + r_dev4 + r_demo), "sec": round(time.time() - t)}
    history.append(h)
    json.dump({"history": history, "train_log": train_log}, open("history.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    CHECK_SEC = time.time() - t if len(history) == 1 else max(CHECK_SEC, time.time() - t)   # 첫 채점부터는 실제 걸린 시간으로
    log(f"[채점] step {step} ({h['epoch']} epoch): dev {h['dev']}/{len(r_dev)} + dev_v4 {h['dev4']}/{len(r_dev4)} = {h['pooled']}% · "
        f"시연 대본 {h['demo_script']}/{len(SCRIPT_IDS)} (core {h['demo_core']}/{len(CORE_IDS)}) · 대본 밖 {h['demo_walk']}/{len(WALK_IDS)} · "
        f"8번 문장 {h['hold']}/{len(HOLD_IDS)} · {h['types']} · {h['sec']}s")
    if h["demo_fail"]:
        print("   시연 모의에서 틀린 것:", h["demo_fail"][:12])


random.seed(0)
model.train()
opt.zero_grad(set_to_none=True)
reset_peak()                              # 여기부터 찍히는 GPU 최대 메모리는 학습 중의 값이다
step, skipped, recent, t_train, gen = 0, 0, [], time.time(), batches()
train_error = None
try:
    while step < steps:
        t_s = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        losses = do_step(next(gen))
        if losses is None or not all(math.isfinite(x) for x in losses):
            opt.zero_grad(set_to_none=True)
            skipped += 1
            if skipped > 20:
                log("버린 스텝이 20개를 넘었다 → 학습을 여기서 끝낸다")
                break
            continue
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        step_sec.append(time.time() - t_s)
        recent.append(sum(losses) / len(losses))
        if FAST and step == min(20, steps):      # 가중치가 움직인 뒤에도 두 방식의 loss가 같은지 한 번 더 본다
            try:
                d, _, _ = same_loss(probe[:4])
                print(f"   {step}스텝 뒤 두 방식 loss 차이 최대 {d:.2e}", flush=True)
                assert d < 5e-3, "두 방식의 loss가 다르다"
            except Exception:
                traceback.print_exc()
                FAST = False
                log("→ 여기서부터 v3와 같은 줄 단위 방식으로 학습한다 (스텝 수는 남은 시간에 맞춰 줄인다)")
        if step % 20 == 0 or step == steps:
            sec = time.time() - t_train
            train_log.append({"step": step, "loss": round(sum(recent) / len(recent), 4), "lr": lr_at(step - 1), "min": round(sec / 60, 1)})
            log(f"step {step}/{steps} ({step * ROWS / len(data):.2f} epoch) loss {train_log[-1]['loss']:.4f} (최근 {len(recent)}스텝 평균) · "
                f"스텝당 {sum(step_sec[-20:]) / len(step_sec[-20:]):.1f}s" + (f" · GPU 최대 {peak():.1f}GB" if device == "cuda" else "")
                + (f" · 버린 스텝 {skipped}" if skipped else ""))
            recent = []
            replan()
        if step in CHECK_AT or step == steps:
            try:
                checkpoint(step)
            except Exception:
                traceback.print_exc()
            replan()
except Exception as e:      # 학습이 중간에 죽어도(GPU 오류 등) 그때까지 남긴 체크포인트로 고르기와 GGUF 변환을 한다
    traceback.print_exc()
    train_error = repr(e)[:300]
    log(f"학습이 {step}스텝에서 멈췄다: {train_error}")
if not history or history[-1]["step"] != step:
    try:
        checkpoint(step)
    except Exception:
        traceback.print_exc()
TRAIN_MIN = (time.time() - t_train) / 60
log(f"학습 끝: {step}스텝 ({step * ROWS / len(data):.2f} epoch) · 학습+채점 {TRAIN_MIN:.0f}분 · 메모리 부족 {n_oom}번 · 버린 스텝 {skipped}")

# %% [markdown]
# ## ⑥ 체크포인트 고르기 → GGUF
#
# 맨 위에 적은 규칙대로 고른다. 고른 것이 `qwen3-0.6b-cube-v4-Q8_0.gguf`, 그다음 순위 2개가 `-alt1`, `-alt2`다. LoRA 가중치는 `ckpt/step_*.pt`로도 남아 있어서 다른 체크포인트를 나중에 노트북 PC에서 GGUF로 만들 수 있다.

# %%
exports, chosen, order = {}, None, []
if history:
    top = max(h["pooled"] for h in history)
    order = sorted(history, key=lambda h: (h["pooled"] >= top - BAND, h["demo_script"], h["pooled"], h["demo_walk"], h["step"]), reverse=True)
    chosen = order[0]
    print("step  epoch  dev(300)  시연 대본  대본 밖  8번 문장")
    for h in history:
        mark = {0: "  <- 고른 것", 1: "  <- alt1", 2: "  <- alt2"}.get(order.index(h), "")
        print(f"{h['step']:5d}  {h['epoch']:4.2f}  {h['pooled']:6.1f}%  {h['demo_script']:3d}/{len(SCRIPT_IDS)}  {h['demo_walk']:3d}/{len(WALK_IDS)}  "
              f"{h['hold']}/{len(HOLD_IDS)}{'' if h['pooled'] >= top - BAND else '  (후보 밖)'}{mark}")
    todo = [(OUT_DIR, chosen)] + [(f"{OUT_DIR}-alt{i}", h) for i, h in enumerate(order[1:3], 1)]
else:       # 채점이 한 번도 안 됐다 (있어서는 안 되는 경우). 마지막 가중치라도 내보낸다
    print("주의: 채점 기록이 없다 → 마지막 가중치를 그대로 내보낸다")
    states[step] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
    todo = [(OUT_DIR, {"step": step})]
for name, h in todo:
    try:
        f, diff = export_gguf(states[h["step"]], name)
        exports[name] = {"file": f, "step": h["step"], "merge_diff": diff, "size": os.path.getsize(f), "size_vs_smoke": os.path.getsize(f) - SMOKE_SIZE}
    except Exception:
        traceback.print_exc()
        print(f"주의: {name} 변환 실패 — ckpt/step_{h['step']:05d}.pt 로 노트북 PC에서 다시 만든다")
print(json.dumps(exports, ensure_ascii=False, indent=1))
print(sorted(f for f in os.listdir(".") if f.endswith(".gguf")), sorted(os.listdir("ckpt")))

# %% [markdown]
# ## ⑦ 학습 후 채점 (고른 체크포인트, 160상황)
#
# 여기서 처음으로 `test.jsonl`을 잰다. 고르기가 끝난 뒤다. 공식 수치는 받은 GGUF를 노트북 PC에서 `eval_fc.py`로 다시 잰 값이고, 이 칸은 미리 보는 값이다. 결과 요약은 `qwen3-0.6b-cube-v4_hf_eval.json`으로 저장한다.

# %%
summary = {"model": MODEL_ID, "need": NEED, "pilot": PILOT, "fast_path": FAST, "rows_per_step": ROWS, "sub_batch": SUB_NOW,
           "sec_per_step": round(sum(step_sec) / max(1, len(step_sec)), 2), "sec_per_step_probe": round(SEC_STEP, 2), "steps": step, "planned_steps": steps, "epochs": round(step * ROWS / len(data), 2),
           "train_min": round(TRAIN_MIN, 1), "train_error": train_error, "gpu_peak_gb": round(peak(), 2) if device == "cuda" else None, "oom": n_oom, "skipped_steps": skipped, "shared_prefix_tokens": NP,
           "rule": f"dev+dev_v4 최고에서 {BAND}점 안 → 시연 대본 → dev → 대본 밖 → 뒤 스텝. 8번 문장과 test는 안 씀",
           "chosen_step": chosen and chosen["step"], "order": [h["step"] for h in order], "history": history, "exports": exports,
           "before_quick": before, "train_log": train_log, "llama_tag": LLAMA_TAG}
dump = lambda: json.dump(summary, open(f"{OUT_DIR}_hf_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
dump()
try:
    if chosen:
        missing, unexpected = model.load_state_dict(states[chosen["step"]], strict=False)
        assert not unexpected and not any("lora_" in k for k in missing), "LoRA 가중치를 되돌리지 못했다"
    after_res, after = evaluate(eval_final)
    quick_ids = {s["id"] for s in QUICK}
    after_q = eval_fc.summarize([r for r in after_res if r["id"] in quick_ids])["상황 정확도(%)"]
    print(f"같은 {len(QUICK)}상황: 학습 전 {before['상황 정확도(%)']}% → 학습 후 {after_q}%")
    print(f"{len(eval_final)}상황 학습 후 {after['상황 정확도(%)']}% (v3 공식 79.4%, 튜닝 전 규칙 문구 18.8%)")
    summary.update(after_quick=after_q, after_160=after, after_fail=[r["id"] for r in after_res if not r["ok"]])
    dump()
except Exception:
    traceback.print_exc()
log(f"끝. 전체 {(time.time() - T0) / 3600:.2f}시간")

# %% [markdown]
# ## 끝난 뒤
#
# 1. 버전 페이지 `Output`에서 `qwen3-0.6b-cube-v4-Q8_0.gguf`와 `qwen3-0.6b-cube-v4_hf_eval.json`을 받는다(예비용 `-alt1`, `-alt2`와 `ckpt/`도 같이 받아 둔다). 출력이 찍힌 이 노트북도 받아 둔다. 학습 기록이고 보고서 근거다.
# 2. 노트북 PC에서 공식 재채점 (`llm` 폴더, 튜닝 후는 짧은 문구 하나):
#    ```
#    llama-server -m <models 폴더>/qwen3-0.6b-cube-v4-Q8_0.gguf --jinja -c 4096 --reasoning-budget 0 --host 127.0.0.1 --port 8080
#    python eval_fc.py --tag ft-qwen3-0.6b-v4 --prompt short
#    ```
#    결과 요약의 `test_sha256`이 튜닝 전과 같아야 같은 시험지다.
# 3. 젯슨: `scp qwen3-0.6b-cube-v4-Q8_0.gguf hansungai@<JETSON_IP>:~/models/`. 보고서 숫자(정확도·속도)는 젯슨에서 다시 잰 값을 쓴다.
