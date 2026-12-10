"""v4 튜닝 노트북 생성기. 칸 내용은 finetune_v4_cells.py에 있고 여기서는 노트북 파일로 옮기기만 한다.

    python colab/make_notebook_v4.py          # llm 폴더에서 실행 → colab/finetune_qwen3-0.6b-v4_kaggle.ipynb, colab/finetune_qwen3-0.6b-v4.ipynb

v1~v3 노트북(make_notebooks.py)과 따로 둔 이유: v4는 칸 구성이 달라서(변환 먼저 돌려 보기, 앞부분 한 번만 계산, 체크포인트 여러 개)
같은 생성기에 조건을 더 얹으면 v1~v3 노트북이 바뀔 위험이 있다.
공식 v4 GGUF는 Kaggle판으로 만들었다(T4, 전체 6.45시간). Colab판은 칸이 같고 파일 올리기·저장 위치(Google Drive)·안내 문구만 COLAB_EDITS대로 바꾼 것이다.
올릴 파일의 해시는 만들 때의 llm 폴더 파일로 박는다. 데이터를 다시 만들면 노트북도 다시 만든다.
"""
import json
from pathlib import Path

from make_notebooks import LLM, code, md, sha

HERE = Path(__file__).resolve().parent
FILES_V4 = {"cube_tools.py": LLM / "cube_tools.py", "eval_fc.py": LLM / "eval_fc.py",
            "train_v4.jsonl": LLM / "data" / "train_v4.jsonl", "dev.jsonl": LLM / "data" / "dev.jsonl",
            "dev_v4.jsonl": LLM / "data" / "dev_v4.jsonl", "demo_v4.jsonl": LLM / "data" / "demo_v4.jsonl",
            "test.jsonl": LLM / "data" / "test.jsonl"}
OUT = {"kaggle": HERE / "finetune_qwen3-0.6b-v4_kaggle.ipynb", "colab": HERE / "finetune_qwen3-0.6b-v4.ipynb"}

# Colab판: Kaggle판 원본 글자에서 이것만 바꾼다. 앞 글자는 원본에 정확히 한 번 있어야 한다 (원본이 바뀌면 여기서 멈춘다)
COLAB_EDITS = [
    ("v4 (Kaggle판)", "v4 (Colab판)"),
    ("# **실행**: 데이터셋에 파일 7개를 올리고 `Save & Run All (Commit)`. Accelerator는 GPU T4, Internet은 On. ",
     "# **실행**: 먼저 `런타임 → 런타임 유형 변경 → T4 GPU`(파일을 올린 뒤에 바꾸면 올린 파일이 사라진다). 그다음 왼쪽 **파일** 패널(폴더 아이콘) "
     "맨 위(`sample_data` 폴더 안 말고)에 아래 ① 칸의 파일 7개(`llm/` 폴더의 `cube_tools.py`·`eval_fc.py`, `llm/data/`의 jsonl 5개)를 "
     "폴더 없이 끌어 놓고, 업로드가 끝나면 `런타임 → 모두 실행`. 처음에 Google Drive 연결 허용 창이 뜨면 허용한다. "
     "체크포인트(`ckpt/`)·학습 기록·GGUF를 내 드라이브 `cube_v4/`에 바로 써서 세션이 중간에 끊겨도 남는다(드라이브 여유 약 2.5GB 필요). "
     "Colab 보안 비밀에 `HF_TOKEN`을 넣어 둔 계정이면 접근 허용 창이 뜨는데, 누를 때까지 멈춰 있으니 아무거나 누른다.\n"
     "#\n"
     "# **Kaggle판과의 관계**: 칸은 `finetune_qwen3-0.6b-v4_kaggle.ipynb`와 같고 파일 올리기·저장 위치·안내 문구만 다르다. "
     "공식 v4 GGUF(test 160상황 98.1%)는 같은 칸을 Kaggle T4에서 돌려 만들었다(학습 372.5분, 전체 6.45시간, GPU 메모리 최대 11.5GB). "
     "Colab도 같은 T4라 시간이 비슷할 텐데, Colab 무료 세션은 그만큼 이어진다는 보장이 없다(탭을 닫거나 PC를 재우면 끊긴다). "
     "전 과정이 도는지만 빠르게 보려면 맨 위 칸의 `PILOT = True`(약 10분)로 돌린다. 이때는 드라이브 `cube_v4_pilot/`에 쓴다.\n"
     "#\n"
     "# "),
    ("Kaggle에서는 켜지지 않는다", "Colab에서는 켜지지 않는다"),
    ("(Kaggle 한 번 실행 한도 12시간)", "(Colab 무료 세션은 이보다 먼저 끊길 수 있다 — 위 설명)"),
    ('for name in NEED:   # 올린 데이터셋(/kaggle/input 아래)에서 찾아 작업 폴더로 복사한다. 같은 이름이 여럿이면 판이 맞는 것을 고른다\n'
     '    found = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True), key=lambda p: sha(p) != NEED[name])\n'
     '    if found and not os.path.exists(name):\n'
     '        shutil.copy(found[0], name)\n', ""),
    ('os.makedirs("ckpt", exist_ok=True)\n',
     'SAVE = None\n'
     'if not DRY:   # Colab: 세션이 끊겨도 남게 체크포인트·기록을 Google Drive에 바로 쓴다 (처음에 허용 창이 뜬다)\n'
     '    from google.colab import drive\n'
     '    drive.mount("/content/drive")\n'
     '    SAVE = "/content/drive/MyDrive/cube_v4" + ("_pilot" if PILOT else "")\n'
     '    os.makedirs(f"{SAVE}/ckpt", exist_ok=True)\n'
     '    for p in ("ckpt", "history.json", "qwen3-0.6b-cube-v4_hf_eval.json"):\n'
     '        if os.path.islink(p):\n'
     '            os.remove(p)\n'
     '        assert not os.path.exists(p), f"작업 폴더의 {p}를 지우고 이 칸부터 다시 돌린다 (드라이브로 이어 놓을 자리)"\n'
     '        os.symlink(f"{SAVE}/{p}", p)\n'
     '    print("저장 위치:", SAVE)\n'
     'os.makedirs("ckpt", exist_ok=True)\n'),
    ('print(json.dumps(exports, ensure_ascii=False, indent=1))',
     'if SAVE:   # test 채점 전에 GGUF도 드라이브로 옮겨 둔다\n'
     '    for e in exports.values():\n'
     '        shutil.copy(e["file"], SAVE)\n'
     'print(json.dumps(exports, ensure_ascii=False, indent=1))'),
    ("오른쪽 Input에 올린 데이터셋에 없다", "왼쪽 파일 패널 맨 위(sample_data 안 말고)에 올리고 업로드가 끝난 뒤 이 칸부터 다시 돌린다"),
    ("Settings의 Accelerator를 GPU T4로 켜고 다시 돌린다", "런타임 → 런타임 유형 변경 → T4 GPU로 바꾸고 다시 돌린다"),
    ("Settings의 Internet이 On인지 확인한다", "인터넷 연결을 확인하고 이 칸부터 다시 돌린다"),
    ("# 1. 버전 페이지 `Output`에서 `qwen3-0.6b-cube-v4-Q8_0.gguf`와 `qwen3-0.6b-cube-v4_hf_eval.json`을 받는다(예비용 `-alt1`, `-alt2`와 `ckpt/`도 같이 받아 둔다). 출력이 찍힌 이 노트북도 받아 둔다.",
     "# 1. 내 드라이브 `cube_v4/`에서 `qwen3-0.6b-cube-v4-Q8_0.gguf`와 `qwen3-0.6b-cube-v4_hf_eval.json`을 받는다"
     "(예비용 `-alt1`, `-alt2`와 `ckpt/`, `history.json`도 같은 폴더에 있다). "
     "세션이 중간에 끊겼으면 그때까지의 `ckpt/step_*.pt`와 `history.json`이 거기 남아 있다. "
     "출력이 찍힌 이 노트북도 `파일 → 다운로드 → .ipynb`로 받아 둔다."),
]


def cells(colab=False):
    need = json.dumps({name: sha(p) for name, p in FILES_V4.items()}, indent=4)
    src = (HERE / "finetune_v4_cells.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert src.count("__NEED__") == 2, "__NEED__ 자리는 설명 한 번 + 코드 한 번"
    if colab:
        for old, new in COLAB_EDITS:
            assert src.count(old) == 1, f"Colab판 바꿀 자리가 원본에 {src.count(old)}번: {old[:40]!r}"
            src = src.replace(old, new)
        assert "kaggle" not in src.lower().replace("kaggle판", "").replace("_kaggle.ipynb", "").replace("kaggle t4", ""), "Kaggle 안내가 남았다"
    out = []
    for part in src.split("\n# %%")[1:]:                 # 첫 조각은 이 파일 설명 주석
        head, _, body = part.partition("\n")
        if head.strip() == "[markdown]":
            lines = [l[2:] if l.startswith("# ") else l[1:] if l.startswith("#") else l for l in body.splitlines()]
            out.append(md("\n".join(lines)))
        else:
            assert not head.strip(), f"모르는 칸 머리: {head!r}"
            out.append(code(body.replace("NEED = __NEED__", f"NEED = {need}")))
    return out


def main():
    for plat, path in OUT.items():
        nb = {"nbformat": 4, "nbformat_minor": 0,
              "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                           "kernelspec": {"name": "python3", "display_name": "Python 3"}},
              "cells": cells(colab=plat == "colab")}
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        kinds = [c["cell_type"] for c in nb["cells"]]
        print("wrote", path.name, f"({kinds.count('code')} code + {kinds.count('markdown')} markdown 칸)")


if __name__ == "__main__":
    main()
