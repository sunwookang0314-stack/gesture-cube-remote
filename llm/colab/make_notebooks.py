"""Colab 튜닝 노트북 생성기. 14주차 Finetune_Colab.ipynb를 큐브 데이터에 맞게 고친 판을 모델마다 하나씩 만든다.

    python colab/make_notebooks.py            # llm 폴더에서 실행 → colab/finetune_<모델>.ipynb, finetune_<모델>_kaggle.ipynb

두 노트북은 모델 설정만 다르고 나머지 셀은 같다. 노트북을 직접 고치지 말고 여기를 고친 뒤 다시 만든다.
올릴 파일의 해시는 만들 때의 llm 폴더 파일로 박는다. 데이터를 다시 만들면 노트북도 다시 만들고 튜닝 전 측정도 다시 한다.
"""
import hashlib
import json
from pathlib import Path

LLM = Path(__file__).resolve().parent.parent
FILES = {"cube_tools.py": LLM / "cube_tools.py", "eval_fc.py": LLM / "eval_fc.py",
         "train.jsonl": LLM / "data" / "train.jsonl", "test.jsonl": LLM / "data" / "test.jsonl"}
# v2: 학습 데이터만 다르고(train_v2.jsonl) 체크포인트 고르기용 dev.jsonl이 붙는다. test.jsonl은 v1과 같은 파일
FILES_V2 = {"cube_tools.py": LLM / "cube_tools.py", "eval_fc.py": LLM / "eval_fc.py",
            "train_v2.jsonl": LLM / "data" / "train_v2.jsonl", "dev.jsonl": LLM / "data" / "dev.jsonl",
            "test.jsonl": LLM / "data" / "test.jsonl"}
# v3: v2와 같고 학습 데이터만 train_v3.jsonl
FILES_V3 = {**{k: v for k, v in FILES_V2.items() if k != "train_v2.jsonl"}, "train_v3.jsonl": LLM / "data" / "train_v3.jsonl"}

MODELS = {
    "qwen3-0.6b": dict(
        title="Qwen3 0.6B", model_id="Qwen/Qwen3-0.6B", lora=True, lr=2e-4,
        out_dir="qwen3-0.6b-cube", tag="ft-qwen3-0.6b", server_extra=" --reasoning-budget 0",
        base_short=18.1, base_rules=18.8, old_file="qwen3-0.6b-arduino-Q8_0.gguf", jetson_mode="ft-qwen3-0.6b",
        how="LoRA (원래 가중치는 고정하고 층마다 붙인 작은 보조 행렬만 학습한 뒤 합친다)", size="약 610MB",
        w14="187스텝에 약 47분(가장 긴 줄 639토큰)"),
    "functiongemma": dict(
        title="FunctionGemma 270M", model_id="unsloth/functiongemma-270m-it", lora=False, lr=5e-5,
        out_dir="functiongemma-cube", tag="ft-functiongemma-270m", server_extra="",
        base_short=1.9, base_rules=3.1, old_file="functiongemma-arduino-Q8_0.gguf", jetson_mode="ft-functiongemma",
        how="전체 학습 (단어 사전만 고정)", size="약 280MB",
        w14="187스텝에 약 15분(가장 긴 줄 447토큰)"),
    # v2: v1 튜닝(67.5%)이 평가 전용 문장에서 무너진 것을 고친 판. 모델·LoRA 설정은 v1과 같고 데이터·체크포인트 고르기·정밀도만 다르다
    "qwen3-0.6b-v2": dict(
        title="Qwen3 0.6B (v2 데이터)", model_id="Qwen/Qwen3-0.6B", lora=True, lr=2e-4,
        out_dir="qwen3-0.6b-cube-v2", tag="ft-qwen3-0.6b-v2", server_extra=" --reasoning-budget 0",
        base_short=18.1, base_rules=18.8, old_file="qwen3-0.6b-arduino-Q8_0.gguf", jetson_mode="ft-qwen3-0.6b",
        how="LoRA (원래 가중치는 고정하고 층마다 붙인 작은 보조 행렬만 학습한 뒤 합친다)", size="약 610MB",
        w14="187스텝에 약 47분(가장 긴 줄 639토큰)", v2=True),
    # v3: v2(76.2%)가 '이미 그 상태'로 답해 틀린 것을 고친 판. 설정은 v2와 같고 학습 데이터만 다르다
    "qwen3-0.6b-v3": dict(
        title="Qwen3 0.6B (v3 데이터)", model_id="Qwen/Qwen3-0.6B", lora=True, lr=2e-4,
        out_dir="qwen3-0.6b-cube-v3", tag="ft-qwen3-0.6b-v3", server_extra=" --reasoning-budget 0",
        base_short=18.1, base_rules=18.8, old_file="qwen3-0.6b-arduino-Q8_0.gguf", jetson_mode="ft-qwen3-0.6b",
        how="LoRA (원래 가중치는 고정하고 층마다 붙인 작은 보조 행렬만 학습한 뒤 합친다)", size="약 610MB",
        w14="187스텝에 약 47분(가장 긴 줄 639토큰)", v2=True, v3=True),
}


def sha(p):
    """eval_fc.py의 test_sha256과 같은 방식: 줄바꿈을 CRLF로 통일한 뒤 해시 (CRLF/LF 어느 쪽 파일이든 같은 값)."""
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()[:16]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def cells(m, kaggle=False):
    v2, v3 = m.get("v2", False), m.get("v3", False)
    files = FILES_V3 if v3 else FILES_V2 if v2 else FILES
    need = {name: sha(p) for name, p in files.items()}
    train_file = "train_v3.jsonl" if v3 else "train_v2.jsonl" if v2 else "train.jsonl"
    n_rows = sum(1 for _ in open(files[train_file], encoding="utf-8"))
    n_files = len(files)
    plat = "Kaggle" if kaggle else "Colab"
    if kaggle:
        run_how = f'''**실행**: Kaggle `Code → New Notebook → File → Import Notebook`으로 이 파일을 연다. 오른쪽 `Settings`에서 `Accelerator → GPU T4 x2`, `Internet → On`(휴대폰 인증한 계정만 켜진다). P100은 고르지 않는다(최신 PyTorch가 지원을 끊어 실패할 수 있다). GPU 2장 중 1장만 쓴다. ① 설명대로 파일 4개를 올린 뒤 오른쪽 위 `Save Version → Save & Run All (Commit)`으로 돌린다. 이렇게 돌리면 Kaggle 서버가 혼자 끝까지 돌리므로 **탭을 닫거나 PC를 재워도 안 끊긴다.** 진행 상황은 버전 페이지의 로그에서 본다. 14주차 Colab T4에서는 학습이 {m["w14"]} 걸렸다(같은 T4다). 이번 데이터는 스텝이 152개로 적지만 줄이 훨씬 길어서 더 오래 걸린다. 학습 칸이 10스텝마다 남은 시간을 찍는다.'''
        upload = '''오른쪽 패널 `Input`에서 **새 데이터셋으로 업로드**해 아래 4개를 올린다(이름은 아무거나, 예: `cube-llm`). 폴더 없이 그냥 올리면 된다. 아래 칸이 `/kaggle/input` 아래에서 찾아 작업 폴더로 복사한다.'''
        find = '''
import glob
for name in NEED:   # 올린 데이터셋(/kaggle/input 아래)에서 찾아 작업 폴더로 복사한다. 같은 이름이 여럿이면 판이 맞는 것을 고른다
    found = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=lambda p: sha(p) != NEED[name])
    if found and not os.path.exists(name):
        shutil.copy(found[0], name)'''
        missing = "오른쪽 Input에 올린 데이터셋에 없다"
        clone_dest, llama = " /tmp/llama.cpp", "/tmp/llama.cpp"   # /kaggle/working에 두면 llama.cpp 소스가 출력으로 같이 저장된다
        dl_md = '''GGUF는 `/kaggle/working`(출력 폴더)에 저장된다. `Save & Run All`로 돌렸으면 끝난 뒤 버전 페이지 `Output`에서 **`{out}-Q8_0.gguf` 파일 하나만** 내려받는다. 전체 받기는 zip으로 묶여 와서 노트북 PC의 자동 재채점이 못 알아본다. 편집기에서 직접 돌렸으면 아래 칸이 찍는 링크를 누른다.'''
        dl = 'from IPython.display import FileLink, display\ndisplay(FileLink(f"{OUT_DIR}-Q8_0.gguf"))   # 편집기에서 돌렸을 때 누르는 링크. Save & Run All이면 버전 페이지 Output에서 받는다'
        dl_json = 'display(FileLink(f"{OUT_DIR}_hf_eval.json"))'
        keep_nb = "**출력이 찍힌 이 노트북을 내려받아 둔다**(버전 페이지 또는 편집기 `File` 메뉴)."
    else:
        run_how = f'''**런타임**: `런타임 → 런타임 유형 변경 → T4 GPU`. 그다음 `런타임 → 모두 실행`. 14주차 같은 노트북에서는 학습이 {m["w14"]} 걸렸다. 이번 데이터는 스텝이 152개로 적지만 줄이 훨씬 길어서 더 오래 걸린다(줄 길이는 ④ 칸이 찍는다). 학습 칸이 10스텝마다 남은 시간을 찍는다. **탭을 닫거나 PC를 재우면 세션이 끊긴다.**'''
        upload = '''왼쪽 **파일** 패널(폴더 아이콘)에 아래 4개를 끌어 놓는다. 폴더 없이 그냥 올리면 된다.'''
        find = ""
        missing = "왼쪽 파일 패널에 올린다"
        clone_dest, llama = "", "llama.cpp"
        dl_md = '''`{out}-Q8_0.gguf`를 내려받는다. 다운로드가 멈추면 왼쪽 파일 패널에서 파일 우클릭 → 다운로드. 채점 전에 받아 두는 이유는 맨 위 순서 설명에 있다.'''
        dl = 'from google.colab import files\nfiles.download(f"{OUT_DIR}-Q8_0.gguf")'
        dl_json = 'files.download(f"{OUT_DIR}_hf_eval.json")'
        keep_nb = "**이 노트북을 `파일 → 다운로드 → .ipynb`로 받아 둔다.**"
    data_desc, v2_note = "`train.jsonl` 1,216줄", ""
    file_rows = "| `train.jsonl` | `llm/data/train.jsonl` |"
    data_files = "데이터 3개(`cube_tools.py`, `train.jsonl`, `test.jsonl`)"
    if v2:
        steps_v2 = 2 * n_rows // 16
        run_how = run_how.replace("파일 4개", f"파일 {n_files}개").replace(
            "이번 데이터는 스텝이 152개로 적지만 줄이 훨씬 길어서 더 오래 걸린다",
            f"v2 데이터는 {n_rows:,}줄·{steps_v2}스텝이고 반 epoch마다 dev 채점(100상황)이 끼어서 v1(T4에서 학습 1시간 28분)보다 "
            f"오래 걸릴 수 있다. 정밀도도 v1과 달라서(아래) 속도는 ④ 칸이 찍는 남은 시간을 본다")
        upload = upload.replace("아래 4개", f"아래 {n_files}개")
        data_desc = (f"`train_v2.jsonl` {n_rows:,}줄 (`make_data.py --v2`: v1 학습 문장에 새 문장을 더하고 v1 튜닝 뒤 틀린 상황을 더 넣었다). "
                     f"체크포인트 고르기용 `dev.jsonl` 100상황은 학습에도 평가에도 없는 문장만 쓴다")
        v2_note = '''
- **v1과 다른 점** (v1 튜닝 결과 67.5%: 평가 전용 문장에서 무너졌다 — 의도마다 학습 문장 10개를 외웠다)
  1. 데이터: 위 `train_v2.jsonl`. 평가 전용 낱말은 학습 문장에 넣지 않았다(`make_data.BAN`, 코드로 검사). `test.jsonl`은 v1과 같은 파일이다.
  2. 반 epoch마다 `dev.jsonl`로 채점해 dev 상황 정확도가 가장 높은 체크포인트를 GGUF로 만든다. 고르는 데 test를 쓰지 않는다.
  3. 정밀도: bf16을 진짜로 지원하는 GPU(A100 등)에서만 bf16을 쓴다. T4는 bf16을 흉내만 내서 느리므로 fp32로 돌린다.'''
        file_rows = "| `train_v2.jsonl` | `llm/data/train_v2.jsonl` |\n| `dev.jsonl` | `llm/data/dev.jsonl` |"
        data_files = "데이터 4개(`cube_tools.py`, `train_v2.jsonl`, `dev.jsonl`, `test.jsonl`)"
    epoch_reset = ""
    if v3:
        run_how = run_how.replace("v2 데이터는", "v3 데이터는").replace(
            "v1(T4에서 학습 1시간 28분)보다 오래 걸릴 수 있다",
            "v2와 비슷하게 걸린다(v2는 T4에서 dev 채점 4회를 포함한 학습 루프 약 2시간 30분, 커널 전체 약 2시간 45분)")
        data_desc = (f"`train_v3.jsonl` {n_rows:,}줄 (`make_data.py --v3`). 문장 후보는 v2와 같고 뽑힌 문장은 상황 수가 바뀌어 일부 다르다. "
                     f"'이미 그 상태'와 '바꿔야 함'이 지금 상태 하나 차이로 갈리는 상황을 더했다. "
                     f"체크포인트 고르기용 `dev.jsonl` 100상황은 v2와 같다")
        v2_note = v2_note.replace("위 `train_v2.jsonl`", "위 `train_v3.jsonl`") + '''
  4. v3: v2(76.2%)는 v1이 맞힌 17상황을 틀렸고 그중 11개는 호출 없이 '이미'라고 답했다("이미 공부 모드예요" 5, "이미 그렇게 돼 있어요" 4, "이미 수면 모드예요" 2). test에서 공부·수면 모드일 때 뒤집은 12상황을 보면 v1은 바꿔야 하는 7개를 다 맞히고 '이미' 5개를 다 틀렸고, v2는 반대로 '이미' 5개만 맞히고 바꿔야 하는 7개 중 1개만 맞혔다. 밝기·시간을 비교하기보다 학습 데이터에 많은 쪽 답을 따라간 것으로 보여서, v3는 '이미'와 '바꿈'이 갈리는 경계 상황(예: 공부 모드인데 밝은 밤, 밝은 낮)끼리 수가 비슷하게 했다.
  5. v3: epoch 끝에서 16으로 안 나눠떨어져 남은 기울기를 다음 epoch 첫 스텝에 섞지 않는다(PR #1 리뷰 3번). v3 데이터는 2,368줄 = 16×148이라 이번 학습에는 버릴 기울기가 없다.'''
        file_rows = file_rows.replace("train_v2.jsonl", "train_v3.jsonl")
        data_files = data_files.replace("train_v2.jsonl", "train_v3.jsonl")
        epoch_reset = "\n    opt.zero_grad()   # 앞 epoch 끝에서 16으로 안 나눠떨어져 남은 기울기를 버린다 (PR #1 리뷰 3번)"
    lora_setup = '''
torch.manual_seed(0)                      # LoRA 보조 행렬 초기값 고정 (다시 돌려도 같은 출발점)
from peft import LoraConfig, get_peft_model
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)''' if m["lora"] else '''
for p in model.get_input_embeddings().parameters():   # 단어 사전(어휘 26만 개, 전체의 절반 이상)은 고정
    p.requires_grad = False'''
    merge = '''
model = model.merge_and_unload()          # LoRA 보조 가중치를 원래 가중치에 합쳐 보통 모델로 만든다''' if m["lora"] else ""
    stop = ''',
                             # eval_fc.ask()의 stop과 같게 첫 호출 끝에서 멈춘다 (안 멈추면 128토큰까지 헛생성)
                             stop_strings=["<end_function_call>"], tokenizer=tok''' if not m["lora"] else ""

    bf16_line = "use_bf16 = torch.cuda.is_bf16_supported()"
    data_cell = '''
train_rows = [json.loads(l) for l in open("train.jsonl", encoding="utf-8")]
eval_rows = [json.loads(l) for l in open("test.jsonl", encoding="utf-8")]
assert all(r["messages"][0]["content"] == SYSTEM_PROMPT for r in train_rows + eval_rows), "system 문구가 cube_tools와 다르다"
print(len(train_rows), "학습 줄 /", len(eval_rows), "평가 상황")
print(json.dumps(train_rows[0], ensure_ascii=False)[:500])
'''
    dev_setup = dev_check = restore = dev_json = ""
    if v2:
        bf16_line = ("use_bf16 = torch.cuda.get_device_capability()[0] >= 8   "
                     "# bf16을 진짜로 지원하는 GPU(8.0 이상)만 쓴다. T4(7.5)는 흉내만 내서 느리다 → fp32")
        data_cell = '''
train_rows = [json.loads(l) for l in open("train_v2.jsonl", encoding="utf-8")]
dev_rows = [json.loads(l) for l in open("dev.jsonl", encoding="utf-8")]      # 체크포인트 고르기용 (학습·평가에 없는 문장)
eval_rows = [json.loads(l) for l in open("test.jsonl", encoding="utf-8")]
assert all(r["messages"][0]["content"] == SYSTEM_PROMPT for r in train_rows + dev_rows + eval_rows), "system 문구가 cube_tools와 다르다"
print(len(train_rows), "학습 줄 /", len(dev_rows), "dev 상황 /", len(eval_rows), "평가 상황")
print(json.dumps(train_rows[0], ensure_ascii=False)[:500])
'''
        dev_setup = '''
# 반 epoch마다 dev로 채점해 가장 좋은 체크포인트(LoRA 보조 가중치)를 기억해 둔다. 고르는 데 test는 쓰지 않는다.
CHECK_EVERY = steps // (2 * EPOCHS)
history, best = [], {"dev": -1.0}

def dev_check(step):
    model.eval()
    t = time.time()
    res = [eval_fc.run_item(s, SYSTEM_PROMPT, lambda msgs: msgs, hf_predict) for s in dev_rows]
    model.train()
    summ = eval_fc.summarize(res)
    acc = summ["상황 정확도(%)"]
    history.append({"step": step, "dev": acc, "유형별": summ["유형별 상황 정확도(%)"],
                    "불필요 호출(호출 불필요 상황)": summ["불필요 호출 비율 — 호출 불필요 상황(%)"]})
    mark = ""
    if acc >= best["dev"]:      # 같으면 더 학습한 쪽을 고른다
        best.update(dev=acc, step=step,
                    state={k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k})
        mark = "  <- 지금까지 최고"
    print(f"  [dev] step {step}: 상황 정확도 {acc}% {summ['유형별 상황 정확도(%)']} ({time.time() - t:.0f}s){mark}")
'''
        dev_check = '''
            if step % CHECK_EVERY == 0 or step == steps:
                dev_check(step)'''
        restore = '''
print(f"고른 체크포인트: step {best['step']} (dev {best['dev']}%) / dev 기록:", [(h["step"], h["dev"]) for h in history])
missing, unexpected = model.load_state_dict(best["state"], strict=False)
assert not unexpected and not any("lora_" in k for k in missing), "LoRA 가중치를 되돌리지 못했다"'''
        dev_json = ', "chosen_step": best["step"], "dev_history": history'
        if v3:
            data_cell = data_cell.replace("train_v2.jsonl", "train_v3.jsonl")

    return [
        md(f'''
# 큐브 리모컨 함수 호출 튜닝 — {m["title"]}{" (Kaggle판)" if kaggle else ""}

14주차 `Finetune_Colab.ipynb`를 기말 프로젝트 데이터(`llm/`)에 맞게 고친 판이다. 이 노트북은 **{m["title"]}만** 학습한다. 다른 모델은 다른 노트북(`finetune_*.ipynb`)을 쓴다.

- 학습 방법: {m["how"]}
- 학습 데이터: {data_desc}. system 문구는 짧은 것(`cube_tools.SYSTEM_PROMPT`)이다. 규칙은 문구에 넣지 않고 데이터로 가르친다.
- 채점: `eval_fc`의 단계별 채점(160상황)을 그대로 쓴다. 서버 대신 이 노트북의 모델에 묻는 것만 다르다.{v2_note}

**순서**: ① 준비 → ② 데이터 → ③ 학습 전 확인 → ④ 학습 → ⑤ 저장 → ⑥ GGUF 변환 → ⑦ GGUF 다운로드 → ⑧ 학습 후 채점

GGUF를 먼저 받고 채점을 맨 뒤에 둔다. 채점 중에 세션이 끊기면 {plat} 디스크도 같이 사라지기 때문이다.

{run_how}

**이 노트북의 수치는 참고용이다.** 공식 전후 비교는 ⑦에서 받은 GGUF를 `eval_fc.py`로 다시 잰 값으로 한다. 끝나면 **이 노트북도 `파일 → 다운로드 → .ipynb`로 받아 둔다.** 출력(loss, 채점)이 학습 기록이고 보고서 근거다.
'''),
        md(f'''
## ① 준비

{upload}

| 파일 | 레포 위치 |
|---|---|
| `cube_tools.py` | `llm/cube_tools.py` |
| `eval_fc.py` | `llm/eval_fc.py` |
{file_rows}
| `test.jsonl` | `llm/data/test.jsonl` |

아래 칸이 파일 판을 해시로 확인한다. {data_files}가 다르면 멈춘다. 판이 다르면 튜닝 전 측정과 다른 시험지로 재게 된다. `eval_fc.py`는 달라도 경고만 찍는다. 줄바꿈(Windows CRLF / GitHub LF)은 상관없다.

라이브러리는 노트북 PC CPU 검수(2026-12-04) 때와 같은 판으로 고정한다.
'''),
        code(f'''
!pip install -q "transformers==5.12.1" "peft==0.22.0" accelerate sentencepiece
import os, shutil, hashlib

def sha(name):   # eval_fc.py의 test_sha256과 같은 방식: 줄바꿈을 CRLF로 통일한 뒤 해시
    return hashlib.sha256(open(name, "rb").read().replace(b"\\r\\n", b"\\n").replace(b"\\n", b"\\r\\n")).hexdigest()[:16]

NEED = {json.dumps(need, indent=4)}   # 튜닝 전 측정(README)과 같은 판{find}
for name, want in NEED.items():
    if not os.path.exists(name) and os.path.exists(f"data/{{name}}"):
        shutil.copy(f"data/{{name}}", name)
    assert os.path.exists(name), f"{{name}} 이 없다 — {missing}"
    got = sha(name)
    if name == "eval_fc.py" and got != want:
        print(f"주의: eval_fc.py 판이 다르다 ({{got}}) — 채점 코드가 바뀌었으면 튜닝 전 측정도 같은 판으로 다시 잰다")
        continue
    assert got == want, f"{{name}} 판이 다르다 ({{got}} ≠ {{want}}) — 레포 llm 폴더의 최신 파일을 올린다. 데이터를 다시 만들었으면 노트북도 다시 만든다"
    print("OK", name, got)
'''),
        code(f'''
MODEL_ID = "{m["model_id"]}"
OUT_DIR = "{m["out_dir"]}"       # 14주차 {m["old_file"]}와 겹치지 않는 이름
LR = {m["lr"]}

import json, random, time
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from cube_tools import TOOLS, SYSTEM_PROMPT
import eval_fc
transformers.logging.set_verbosity_error()      # 생성할 때마다 뜨는 설정 경고(max_length 등)를 끈다

device = "cuda"
{bf16_line}
print(torch.cuda.get_device_name(0), "| bf16:", use_bf16, "| transformers", transformers.__version__)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
print(f"파라미터 {{sum(p.numel() for p in model.parameters()) / 1e6:.0f}}M")

# Qwen3의 '생각하기'를 끈다 (서버의 --reasoning-budget 0, eval_fc 렌더러와 같은 조건). FunctionGemma는 무시한다.
TEMPLATE_KW = dict(tools=TOOLS, enable_thinking=False)
'''),
        md('''
## ② 데이터

`make_data.py`가 만든 파일을 그대로 쓴다. 노트북에서 데이터를 새로 만들지 않는다.
'''),
        code(data_cell),
        md(f'''
## ③ 학습 전 확인

`eval_fc.run_item()`이 상황마다 정답 대화의 앞부분을 넣고 다음 assistant 메시지 하나를 예측하게 한다. 그 예측을 서버 대신 아래 `hf_predict()`가 맡는다. 판정(`grade`)과 집계(`summarize`)는 `eval_fc.py`와 같다.

여기서는 **40상황만** 잰다(4개마다 1개, 유형이 고루 섞임). 채점 경로가 제대로 도는지 학습 전에 확인하는 용도다. 공식 튜닝 전 수치는 README에 있다: 원본 {m["title"].split(" (")[0]} 짧은 문구 {m["base_short"]}%, 규칙 문구 {m["base_rules"]}% (노트북 CPU, GGUF).
'''),
        code(f'''
eos = model.generation_config.eos_token_id
EOS_IDS = set(eos if isinstance(eos, list) else [eos])

def hf_predict(messages, gold):
    """messages = 정답 앞부분(호출 인자는 dict 그대로). eval_fc.ask()와 같게 온도 0·최대 128토큰, 첫 호출 끝에서 자른다."""
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True, **TEMPLATE_KW).to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = model.generate(**ids, max_new_tokens=128, do_sample=False{stop})
    n = ids["input_ids"].shape[1]
    new = out[0][n:]
    if len(new) and int(new[-1]) in EOS_IDS:   # 서버는 끝 토큰 글자를 출력에 넣지 않는다 (남기면 '호출}}<end_of_turn>'이 bad_json)
        new = new[:-1]
    text = tok.decode(new, skip_special_tokens=False)
    return text.split("<end_function_call>")[0], {{"prompt_tokens": n}}


def evaluate(rows, show=8):
    model.eval()
    res, t0 = [], time.time()
    for n, s in enumerate(rows, 1):
        res.append(eval_fc.run_item(s, SYSTEM_PROMPT, lambda msgs: msgs, hf_predict))
        if n % 20 == 0 or n == len(rows):
            print(f"  {{n}}/{{len(rows)}} 상황 · 정답 {{sum(r['ok'] for r in res)}} · {{time.time() - t0:.0f}}s")
    errors = [st for r in res for st in r["steps"] if st["verdict"] == "error"]
    assert not errors, f"예측이 실패한 단계 {{len(errors)}}개: {{errors[0]['text']}}"
    for r in [r for r in res if not r["ok"]][:show]:
        st = next(st for st in r["steps"] if st["verdict"] != "ok")
        print("X", r["id"], f"단계{{st['step']}}", st["verdict"], "| 정답", st["gold"], "| 출력", st["got"] or st["text"][:60])
    summ = {{k: v for k, v in eval_fc.summarize(res).items() if not k.startswith("평균")}}   # 속도는 젯슨 값만 쓴다
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return res, summ


QUICK = eval_rows[::4]
before_res, before = evaluate(QUICK)
'''),
        md(f'''
## ④ 학습

- 줄마다 마지막 assistant 메시지(함수 호출 또는 말)에만 loss를 건다. 프롬프트 부분은 `-100`으로 가린다. 호출 상황은 단계별로 줄이 나뉘어 있어서 호출과 보고를 둘 다 배운다(README "꼭 알아야 할 것" 1).
- {m["how"]}.
- 한 번에 보는 줄 수는 14주차와 같은 16줄이다. 다만 BATCH 2×ACCUM 8을 1×16으로 바꿨다. 이번 줄이 14주차보다 훨씬 길어서 T4 메모리가 모자랄 위험을 줄이려는 것이다.
'''),
        code(f'''
def encode(messages):
    """[정답 직전까지 = 프롬프트] + [정답] 으로 나누고, 정답 부분만 loss를 계산하게 한다."""
    prev = messages[:-1]
    full = tok.apply_chat_template(messages, tokenize=False, **TEMPLATE_KW)
    for gen in (True, False):   # 모델마다 정답 앞에 '답변 시작 표시'가 붙는지가 다르다
        prefix = tok.apply_chat_template(prev, tokenize=False, add_generation_prompt=gen, **TEMPLATE_KW)
        if full.startswith(prefix):
            break
    else:
        raise ValueError("프롬프트와 정답을 나눌 수 없음")
    p = tok(prefix, add_special_tokens=False)["input_ids"]
    t = tok(full[len(prefix):], add_special_tokens=False)["input_ids"]
    return p + t, [-100] * len(p) + t

data = [encode(r["messages"]) for r in train_rows]
lens = sorted(len(x) for x, _ in data)
print("길이: 최대", lens[-1], "/ 중간", lens[len(lens) // 2], "토큰")
print("정답 부분 예:", repr(tok.decode([t for t in data[0][1] if t != -100])))
{lora_setup}
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"학습 파라미터 {{sum(p.numel() for p in trainable) / 1e6:.1f}}M")

EPOCHS, BATCH, ACCUM = 2, 1, 16
opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
steps = EPOCHS * len(data) // (BATCH * ACCUM)
sched = get_cosine_schedule_with_warmup(opt, int(steps * 0.05), steps)
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
{dev_setup}
def batches():
    order = list(range(len(data)))
    random.shuffle(order)
    for i in range(0, len(order), BATCH):
        chunk = [data[j] for j in order[i:i + BATCH]]
        n = max(len(x) for x, _ in chunk)
        ids = torch.tensor([x + [pad_id] * (n - len(x)) for x, _ in chunk])
        lab = torch.tensor([y + [-100] * (n - len(y)) for _, y in chunk])
        att = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in chunk])
        yield ids.to(device), att.to(device), lab.to(device)

random.seed(0)
model.train()
step, t0 = 0, time.time()
for epoch in range(EPOCHS):{epoch_reset}
    for k, (ids, att, lab) in enumerate(batches()):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / ACCUM
        loss.backward()
        if (k + 1) % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 10 == 0 or step == steps:
                sec = time.time() - t0
                print(f"epoch {{epoch + 1}} step {{step}}/{{steps}} loss {{loss.item() * ACCUM:.4f}} "
                      f"({{sec / 60:.0f}}분, 남은 시간 약 {{sec / step * (steps - step) / 60:.0f}}분)"){dev_check}
'''),
        md('''
## ⑤ 저장
'''),
        code(f'''{restore}{merge}
model.save_pretrained(OUT_DIR)

# 토크나이저는 학습하지 않았으므로 원본 파일을 그대로 복사한다.
# (transformers 5.x가 다시 저장한 토크나이저는 GGUF 변환기의 어휘 크기 검사에서 실패할 수 있다)
# chat 템플릿도 원본 그대로 GGUF에 들어간다 → eval_fc가 /props로 읽어 학습 때와 같은 모양으로 그린다.
from huggingface_hub import hf_hub_download, list_repo_files
TOKENIZER_FILES = {{"tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja", "vocab.json", "merges.txt"}}
for name in list_repo_files(MODEL_ID):
    if name in TOKENIZER_FILES:
        shutil.copy(hf_hub_download(MODEL_ID, name), os.path.join(OUT_DIR, name))
print(sorted(os.listdir(OUT_DIR)))
'''),
        md(f'''
## ⑥ GGUF 변환

llama.cpp 변환 스크립트로 Q8_0 GGUF를 만든다({m["size"]}). 튜닝 전 측정도 Q8_0으로 쟀다.
'''),
        code(f'''
if not os.path.exists("{llama}"):
    !git clone -q --depth 1 https://github.com/ggml-org/llama.cpp.git{clone_dest}
!pip install -q gguf sentencepiece protobuf
!python {llama}/convert_hf_to_gguf.py {{OUT_DIR}} --outfile {{OUT_DIR}}-Q8_0.gguf --outtype q8_0
!ls -lh *.gguf
'''),
        md(f'''
## ⑦ GGUF 다운로드

{dl_md.format(out=m["out_dir"])}
'''),
        code(dl),
        md(f'''
## ⑧ 학습 후 채점

160상황 전부 잰다. 같은 40상황끼리 학습 전후도 같이 찍는다. 공식 비교 기준은 튜닝 전 규칙 문구 {m["base_rules"]}%다(방향성 문서 4.1). 결과 요약은 `{m["out_dir"]}_hf_eval.json`으로 저장해 내려받는다.
'''),
        code(f'''
after_res, after = evaluate(eval_rows)
quick_ids = {{s["id"] for s in QUICK}}
after_q = eval_fc.summarize([r for r in after_res if r["id"] in quick_ids])["상황 정확도(%)"]
print(f"같은 40상황: 학습 전 {{before['상황 정확도(%)']}}% → 학습 후 {{after_q}}%")
print(f"160상황 학습 후 {{after['상황 정확도(%)']}}% (공식 비교 기준: 튜닝 전 규칙 문구 {m["base_rules"]}%)")
json.dump({{"model": MODEL_ID, "need": NEED, "before_40": before, "after_40_상황정확도": after_q, "after_160": after{dev_json}}},
          open(f"{{OUT_DIR}}_hf_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
'''),
        code(dl_json),
        md(f'''
## 끝난 뒤

1. {keep_nb}
2. 노트북 PC에서 공식 재채점 (`llm` 폴더, 튜닝 후는 짧은 문구 하나):
   ```
   llama-server -m <models 폴더>/{m["out_dir"]}-Q8_0.gguf --jinja -c 4096{m["server_extra"]} --host 127.0.0.1 --port 8080
   python eval_fc.py --tag {m["tag"]} --prompt short
   ```
   결과 요약의 `test_sha256`이 튜닝 전과 같아야 같은 시험지다.
3. 젯슨: `scp {m["out_dir"]}-Q8_0.gguf hansungai@<JETSON_IP>:~/models/`. 14주차 `start_server.sh`는 `{m["old_file"]}` 파일을 찾으니 `FT_FILE` 이름을 바꾼 뒤 `./start_server.sh {m["jetson_mode"]}`. 보고서 숫자(정확도·속도)는 젯슨에서 다시 잰 값을 쓴다.
'''),
    ]


def main(names=tuple(MODELS)):
    for name in names:
        for kaggle in (False, True):   # Colab판, Kaggle판 (셀은 같고 파일 올리기·내려받기·안내 문구만 다르다)
            nb = {"nbformat": 4, "nbformat_minor": 0,
                  "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                               "kernelspec": {"name": "python3", "display_name": "Python 3"}},
                  "cells": cells(MODELS[name], kaggle)}
            out = Path(__file__).with_name(f"finetune_{name}{'_kaggle' if kaggle else ''}.ipynb")
            out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print("wrote", out.name)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or tuple(MODELS))
