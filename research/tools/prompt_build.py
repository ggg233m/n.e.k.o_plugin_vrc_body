"""训练与推理**共用**的 prompt 构造函数（2026-11-26）。

为什么必须有这个模块
------------------
2026-11-26 的排查发现：训练侧用 `continue_final_message=True` + 手工拼
THINK_CLOSE/ACTION_HEAD，推理侧（llama.cpp）走标准 chat template，
**两边各拼各的**，结果模型从未学过生成 `<think></think><|action_start|>`，
任何标准推理栈都跑不出动作。

根因是「同一件事写了两遍」。现在收敛到一处：
  * `build_messages()`（sft_corpus）产出的 msgs 是唯一输入；
  * 训练 = 模板渲染 `msgs + [assistant: tgt]`，label 覆盖 assistant 段；
  * 推理 = 模板渲染 `msgs`，`add_generation_prompt=True`。

⚠️ 旧 ckpt（2026-11-26 之前训的）只认 `legacy_prefill=True` 的形态：
prompt 停在 `<|action_start|` 的 `|` 上。新 ckpt 不要再用这个分支。
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "research" / "tools") not in sys.path:
    sys.path.insert(0, str(_ROOT / "research" / "tools"))

import action_text as AT

THINK_OPEN = "<think>"
THINK_CLOSE = "\n\n</think>\n\n"
ASST_MARKER = "<|im_start|>assistant\n"


def render_training(proc, msgs, tgt):
    """训练：把目标 assistant 轮一起交给模板，让模板注入 think 块。

    返回 (full_text, label_prefix_marker)。label 由调用方按 marker 切分。
    """
    full = list(msgs[:-1]) + [{"role": "assistant", "content": tgt}]
    return proc.apply_chat_template(full, tokenize=False, add_generation_prompt=False)


def render_inference(proc, msgs, legacy_prefill: bool = False):
    """推理：返回 (prompt_text, prefill_text)。

    `prefill_text` 是**已经包含在 prompt 里**的 assistant 前缀；
    生成结果要把它剥掉才能得到纯动作。新 ckpt 应传 legacy_prefill=False，
    此时 prefill_text 为空串。
    """
    if not legacy_prefill:
        # 新 ckpt：标准模板，模型自己生成 <think></think><|action_start|>
        return proc.apply_chat_template(msgs[:-1], tokenize=False,
                                        add_generation_prompt=True), ""
    # 旧 ckpt：prompt 停在 `<|action_start|` 的 `|` 上，模型从 `>` 开始生成
    head = list(msgs[:-1]) + [{"role": "assistant", "content": THINK_OPEN}]
    p0 = proc.apply_chat_template(head, tokenize=False,
                                  continue_final_message=True,
                                  add_generation_prompt=False)
    return p0 + THINK_CLOSE + AT.ACTION_HEAD, THINK_CLOSE + AT.ACTION_HEAD


def label_span(tok, ids_row, n_real):
    """从一条已 tokenize 的序列里切出 label 区间 [start, end)。

    规则：start = 最后一个 `<|im_start|>assistant\n` 之后；
          end   = 去掉尾部换行/空格（推理遇到 `<|im_end|>` 就停，那个换行不会被生成）。
    """
    mk = tok.encode(ASST_MARKER, add_special_tokens=False)
    n_mk = len(mk)
    pos = -1
    for j in range(n_real - n_mk, -1, -1):
        if ids_row[j:j + n_mk] == mk:
            pos = j + n_mk
            break
    if pos < 0:
        raise ValueError("找不到 assistant marker")
    end = n_real
    while end > pos and ids_row[end - 1] in (198, 201):
        end -= 1
    return pos, end


def strip_prefill(text: str, prefill: str) -> str:
    """生成结果去掉已预填部分。"""
    if prefill and text.startswith(prefill):
        return text[len(prefill):]
    return text