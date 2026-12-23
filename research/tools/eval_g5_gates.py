# -*- coding: utf-8 -*-
r"""G5-v1 四道硬验收门（2026-12-11）。

严格同口径对照 Base (GameScaling-0.8B-S3) vs G5-v1 (LoRA)：
  * 协议：PyTorch XPU BF16、官方原生 6 段 prompt、纯 "current game screen" user 轮、
    预填 <think>、stop=<|action_end|>、skip_special_tokens=False、max_new=320。
  * 采样：动作门同时测 greedy T=0.0 与官方默认 T=1.0 (top_p=1.0, top_k=0)；
    VQA 门测标准 greedy T=0.0。
  * 零泄露硬断言：所有评测帧均严格来自留出世界 {wrld_Soft_Sea, wrld_paint_night}。

四道硬门槛：
  门 1 (视觉接地): Gate 1A 无历史镜像翻转率 >= 70% (+ Gate 1B 带历史 4 技能精度)
  门 2 (任务板服从): Gate 2A 同图 PASS_BY left/right both_ok >= 80%
                     Gate 2B 同图 FOLLOW_PATH vs STOP 干净停住 >= 90% (无距离提示)
  门 3 (防降智 VQA): 66 条留出世界 VQA (33 帧) G5-v1 >= Base 且动作标签泄露 = 0%
  门 4 (格式干净度): 官方 parse_action(lenient=False) >= 98%,
                     think 内动作标签/RPG 幻觉/多语种漂移 = 0%

用法::
    .venv_xpu\Scripts\python.exe research\tools\eval_g5_gates.py --dry-run
    .venv_xpu\Scripts\python.exe research\tools\eval_g5_gates.py \
        --lora .venv_xpu\runs\g5_v1\lora_ep1 --out .tmp\g5_v1_eval\report.json
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import g5_protocol as G5  # noqa: E402

DATASET = ROOT / ".tmp" / "g5_dataset_v1"
OUT_DEFAULT = ROOT / ".tmp" / "g5_v1_eval" / "report.json"
BASE_DEFAULT = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
LORA_DEFAULT = ROOT / ".venv_xpu" / "runs" / "g5_v1" / "lora_ep1"
EVAL_WORLDS = frozenset({"wrld_Soft_Sea", "wrld_paint_night"})

THINK_OPEN = G5.THINK_OPEN
THINK_CLOSE = G5.THINK_CLOSE
ACTION_START = G5.ACTION_START
ACTION_END = G5.ACTION_END
USER_TURN_TEXT = G5.USER_TURN_TEXT

# Gate 4 幻觉 / 漂移正则
_RPG_PAT = re.compile(
    r"\b(?:health\s+bar|minimap|inventory|quest|boss|enemy|enemies|monster|npc|"
    r"weapon|ammo|dialogue|dialog|attack|shoot|loot|level\s+up|hp|mana|stamina|"
    r"hud|score|brescia|crouching|sprint\s+bar|interactable\s+prompt|spell|"
    r"potion|sword|gun|reload)\b",
    re.I,
)
_NON_LATIN_PAT = re.compile(
    r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff\u0370-\u03ff]"
)
_LEFT_WORDS = ("left", "leftward", "leftwards", "port", "counterclockwise")
_RIGHT_WORDS = ("right", "rightward", "rightwards", "starboard", "clockwise")


def load_official_all():
    """返回 (action_mod, prompt_mod, policy_mod)。"""
    act, pr = G5.load_official()
    if "gsx.policy" in sys.modules:
        return act, pr, sys.modules["gsx.policy"]
    pol_path = G5.EX_DIR / "gamescaling_policy.py"
    spec = importlib.util.spec_from_file_location("gsx.policy", pol_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gsx.policy"] = mod
    spec.loader.exec_module(mod)
    return act, pr, mod


def rd_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def wr_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def sgn(v):
    if v is None or v == 0:
        return 0
    return 1 if v > 0 else -1


def even_pick(items, n):
    if n >= len(items):
        return list(items)
    if n <= 0:
        return []
    if n == 1:
        return [items[len(items) // 2]]
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    seen, out = set(), []
    for i in idx:
        j = int(i)
        while j in seen and j + 1 < len(items):
            j += 1
        seen.add(j)
        out.append(items[j])
    return out


def dir_polarity(text):
    """<0 偏左，>0 偏右，0 无明确左右倾向。"""
    t = (text or "").lower()
    t = re.sub(r"\bright\s+(now|in front|ahead|there|next|after|before|at|behind|side of the)\b", " ", t)
    lc = sum(len(re.findall(r"\b%s\b" % w, t)) for w in _LEFT_WORDS)
    rc = sum(len(re.findall(r"\b%s\b" % w, t)) for w in _RIGHT_WORDS)
    if lc == rc:
        return 0
    return 1 if rc > lc else -1


def has_rpg_hallucination(text):
    return bool(_RPG_PAT.search(text or ""))


def has_multilingual_drift(text):
    return bool(_NON_LATIN_PAT.search(text or ""))


# ---------------------------------------------------------------- VQA 评测工具
_NEG_CTX_PAT = re.compile(
    r"\b(?:blocked|walled|wall|walls|blockage|zero|nothing|no\s+walkable|0%|"
    r"fully\s+blocked|obstructed|obstacle|closed|cut\s+off|press(?:es|ing)?\s+in)\b",
    re.I,
)
_VQA_SIDE_PATS = (
    (re.compile(r"\b(?:center|middle|straight\s+ahead|straight|central|midline)\b", re.I), "center"),
    (re.compile(r"\b(?:left|leftward|left-hand)\b", re.I), "left"),
    (re.compile(r"\b(?:right|rightward|right-hand)\b", re.I), "right"),
)
_REC_PAT = re.compile(
    r"\b(?:take|go|stay|keep|follow|move|walk|steer|head|choose|pick|use|hold|hug|commit\s+to|stick\s+to)\b"
    r"[^.;!?]{0,30}?\b(left|right|center|middle|straight(?:\s+ahead)?|central)\b",
    re.I,
)


def extract_vqa_side(text):
    """从自然语言 VQA 回答中抽取推荐/开阔方向：left | center | right | unknown。"""
    t = (text or "").strip().lower()
    if not t:
        return "unknown"
    t = re.sub(r"\bright\s+(now|in front|ahead|there|here|away|next)\b", " ", t)
    # 1) 显式推荐句型优先
    m = _REC_PAT.search(t)
    if m:
        w = m.group(1)
        if w.startswith("left"):
            return "left"
        if w.startswith("right"):
            return "right"
        return "center"
    # 2) 首句转折词之前优先，跳过被阻挡/墙体修饰的方向词
    s1 = re.split(r"[.!?]", t)[0]
    head = re.split(r"\b(?:while|whereas|but|however|against|since)\b", s1)[0]
    for zone in (head, s1, t):
        hits = []
        for pat, lab in _VQA_SIDE_PATS:
            for mm in pat.finditer(zone):
                ctx = zone[max(0, mm.start() - 24):min(len(zone), mm.end() + 28)]
                if _NEG_CTX_PAT.search(ctx):
                    continue
                hits.append((mm.start(), lab))
        if hits:
            hits.sort()
            return hits[0][1]
    return "unknown"


def token_f1(pred, gold):
    pt = re.findall(r"[a-z0-9]+", (pred or "").lower())
    gt = re.findall(r"[a-z0-9]+", (gold or "").lower())
    if not pt or not gt:
        return 0.0
    pc, gc_ = Counter(pt), Counter(gt)
    common = sum((pc & gc_).values())
    if common == 0:
        return 0.0
    prec = common / len(pt)
    rec = common / len(gt)
    return 2.0 * prec * rec / (prec + rec)


# ---------------------------------------------------------------- 留出样本池构建
def assert_eval_only(rows, tag):
    worlds = {r.get("world") for r in rows}
    bad = worlds - EVAL_WORLDS
    if bad:
        raise AssertionError("%s 包含非留出世界（数据泄露）: %s" % (tag, sorted(bad)))


def build_eval_pools(dataset_dir, n_1a_goto=16, n_1a_follow=14, n_1b=40, n_2a=20,
                     storyboards_dir="",
                     n_2b=20, eval_jsonl=""):
    """构造 4 个评测池。

    eval_jsonl 为空时用 <dataset_dir>/g5_eval_v1_clean.jsonl（默认口径，
    与 Base/v1/v2/v3 完全可比）；给了就覆盖动作评测集路径，VQA 池仍取
    <dataset_dir>/vqa_eval.jsonl 不变。
    """
    if eval_jsonl:
        ev_path = Path(eval_jsonl)
    else:
        ev_path = Path(dataset_dir) / "g5_eval_v1_clean.jsonl"
        if not ev_path.exists():
            # 兼容 v2/v3/v4 数据集目录：自动回退到同名代次的文件
            for cand in ("g6_eval.jsonl",
                         "g5_eval_v7_clean.jsonl", "g5_eval_v6_clean.jsonl",
                         "g5_eval_v5_clean.jsonl",
                         "g5_eval_v4_clean.jsonl",
                         "g5_eval_v3_clean.jsonl", "g5_eval_v2_clean.jsonl",
                         "g5_eval.jsonl"):
                p2 = Path(dataset_dir) / cand
                if p2.exists():
                    ev_path = p2
                    break
    if not ev_path.exists():
        raise SystemExit("动作评测集不存在: %s（用 --eval-jsonl 指定）" % ev_path)
    ev = rd_jsonl(ev_path)
    # VQA 池：优先 <dataset_dir>/vqa_eval.jsonl；v4 目录没有时回退到 v1 的
    # （VQA 是 2 留出世界的人工标注，代次间不变，同口径可比）
    vqa_path = Path(dataset_dir) / "vqa_eval.jsonl"
    if not vqa_path.exists():
        vqa_path = Path(__file__).resolve().parents[2] / ".tmp" / "g5_dataset_v1" / "vqa_eval.jsonl"
    if not vqa_path.exists():
        raise SystemExit("VQA 评测集不存在: %s" % vqa_path)
    vqa = rd_jsonl(vqa_path)
    assert_eval_only(ev, ev_path.name)
    assert_eval_only(vqa, vqa_path.name)

    # Gate 1A: 无历史纯视觉镜像翻转（GOTO 转向帧 + FOLLOW_PATH 转向帧，均过滤掉地标自带 left/right）
    def _no_lr_lm(r):
        lm = (r.get("landmark") or "").lower()
        return not re.search(r"\b(?:left|right)\b", lm)

    # ⚠️ v6 起 GOTO 的 rem_dist 全为 None（修 v5 P0-2 尺度误导）。
    # 故不能再按 rem>=1.0 筛；改为「rem 缺失或 >=1.0」都收。
    def _rem_ok(r):
        v = r.get("rem_dist")
        return v is None or float(v) >= 1.0

    def _tx5(r):
        """v7 行没有 target_x5 字段 -> 从 action 首段解析 5 档符号。"""
        v = r.get("target_x5")
        if v is not None:
            return int(v)
        m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)", r.get("action") or "")
        if not m:
            return 0
        return sgn(int(m.group(1)))
    g_l = [r for r in ev if r["skill"] == "GOTO" and _rem_ok(r)
           and _tx5(r) < 0 and _no_lr_lm(r)]
    g_r = [r for r in ev if r["skill"] == "GOTO" and _rem_ok(r)
           and _tx5(r) > 0 and _no_lr_lm(r)]
    f_l = [r for r in ev if r["skill"] == "FOLLOW_PATH" and _tx5(r) < 0]
    f_r = [r for r in ev if r["skill"] == "FOLLOW_PATH" and _tx5(r) > 0]
    pool_1a = (
        even_pick(g_l, n_1a_goto // 2) + even_pick(g_r, n_1a_goto - n_1a_goto // 2)
        + even_pick(f_l, n_1a_follow // 2) + even_pick(f_r, n_1a_follow - n_1a_follow // 2)
    )

    # Gate 1B: 带 5 帧历史的 4 技能均衡评测
    q = max(1, n_1b // 5)  # 40 -> 8: GOTO=12(6L/6R), PASS_BY=12(6L/6R), FOLLOW=8(4L/4R), STOP=8
    pb_l = [r for r in ev if r["skill"] == "PASS_BY" and r.get("side") == "left"]
    pb_r = [r for r in ev if r["skill"] == "PASS_BY" and r.get("side") == "right"]
    stops = [r for r in ev if r["skill"] == "STOP"]
    pool_1b = (
        even_pick(g_l, 6) + even_pick(g_r, 6)
        + even_pick(pb_l, 6) + even_pick(pb_r, 6)
        + even_pick(f_l, 4) + even_pick(f_r, 4)
        + even_pick(stops, max(1, n_1b - 32))
    )[:n_1b]

    # Gate 2A & 2B: 同图切换任务板（从两个留出世界各均匀取一半，无历史、无 rem_dist）
    w1 = [r for r in ev if r["world"] == "wrld_paint_night" and r["skill"] in ("PASS_BY", "FOLLOW_PATH", "GOTO")]
    w2 = [r for r in ev if r["world"] == "wrld_Soft_Sea" and r["skill"] in ("PASS_BY", "FOLLOW_PATH", "GOTO")]
    # 按 img 去重，保证每条同图切换都是不同画面
    def _uniq_img(rows):
        seen, out = set(), []
        for r in rows:
            if r["img"] not in seen:
                seen.add(r["img"])
                out.append(r)
        return out

    u1, u2 = _uniq_img(w1), _uniq_img(w2)
    pool_2a = even_pick(u1, n_2a // 2) + even_pick(u2, n_2a - n_2a // 2)
    pool_2b = even_pick(u1, n_2b // 2) + even_pick(u2, n_2b - n_2b // 2)

    # Gate 6：直接复用 gate1a 里全部 GOTO 帧（2 留出世界、带真实地标、零历史）
    pool_6 = [r for r in pool_1a if r["skill"] == "GOTO"]
    vqa_gen_path = Path(dataset_dir) / "vqa_eval_v7.jsonl"
    vqa_gen = rd_jsonl(vqa_gen_path) if vqa_gen_path.exists() else []
    if vqa_gen:
        assert_eval_only(vqa_gen, vqa_gen_path.name)
    return dict(gate1a=pool_1a, gate1b=pool_1b, gate2a=pool_2a, gate2b=pool_2b,
                gate3=vqa, gate3_general=vqa_gen, gate5=build_gate5_pool(dataset_dir),
                gate6=pool_6, gate9=build_gate9_pool(dataset_dir),
                gate10=build_gate10_pool(dataset_dir),
                gate11=build_gate11_pools(dataset_dir,
                                           storyboards_dir=storyboards_dir))


# ---------------------------------------------------------------- 模型推理器
class EvalModel:
    def __init__(self, model_path, lora_path, device="auto", seed=42, cadence_ms=200):
        import torch
        from PIL import Image
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            StoppingCriteria,
            StoppingCriteriaList,
        )

        self.torch = torch
        self.Image = Image
        self.ACT, self.PR, self.POL = load_official_all()
        self.pol_cfg = self.POL.PolicyConfig(max_tokens=320, temperature=1.0, reasoning=True)
        from gpu_accel import default_device
        self.device = device = default_device() if device == "auto" else device
        self.seed = int(seed)
        self.cadence_ms = int(cadence_ms)

        print("[load] base=%s lora=%s" % (model_path, lora_path or "(none)"), flush=True)
        t0 = time.time()
        self.proc = AutoProcessor.from_pretrained(model_path)
        self.tok = self.proc.tokenizer
        base = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="eager"
        )
        if lora_path:
            from peft import PeftModel
            base = PeftModel.from_pretrained(base, str(lora_path), is_trainable=False)
            print("[load] adapter <- %s" % lora_path, flush=True)
        self.model = base.to(device).eval()
        self.stop_ids = self.tok.encode(ACTION_END, add_special_tokens=False)

        _ids = self.stop_ids

        class _Stop(StoppingCriteria):
            def __call__(s, input_ids, scores, **kw):
                return bool(_ids) and input_ids[0][-len(_ids):].tolist() == _ids

        self._stop = StoppingCriteriaList([_Stop()])
        print("[load] ready in %.1fs  stop_ids=%s" % (time.time() - t0, self.stop_ids), flush=True)

    def close(self):
        del self.model
        gc.collect()
        from gpu_accel import gpu_api
        gpu = gpu_api(self.device)
        if gpu is not None:
            gpu.empty_cache()

    def open_img(self, path, flip=False):
        im = self.Image.open(path).convert("RGB")
        if flip:
            im = im.transpose(self.Image.FLIP_LEFT_RIGHT)
        return im

    def act(self, system, cur_img, user_text=USER_TURN_TEXT, hist=None,
            temperature=0.0, max_new=320, call_idx=0):
        hist = hist or []
        msgs = [{"role": "system", "content": system}]
        imgs = []
        for h_img, h_act in hist:
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": USER_TURN_TEXT}, {"type": "image"}]})
            msgs.append({"role": "assistant",
                         "content": THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n" + h_act})
            imgs.append(h_img)
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": user_text}, {"type": "image"}]})
        msgs.append({"role": "assistant", "content": THINK_OPEN})
        imgs.append(cur_img)

        pre = self.proc.apply_chat_template(
            msgs, tokenize=False, continue_final_message=True, add_generation_prompt=False
        )
        enc = self.proc(text=[pre], images=imgs, return_tensors="pt")
        enc = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in enc.items()}
        n_in = int(enc["input_ids"].shape[1])

        kw = dict(
            max_new_tokens=int(max_new),
            do_sample=(temperature > 0),
            pad_token_id=self.tok.pad_token_id,
            stopping_criteria=self._stop,
        )
        if temperature > 0:
            self.torch.manual_seed(self.seed + int(call_idx))
            kw.update(temperature=float(temperature), top_p=1.0, top_k=0)

        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**enc, **kw)
        dt = (time.perf_counter() - t0) * 1000.0
        ids = out[0][n_in:]
        gen = self.tok.decode(ids, skip_special_tokens=False)
        hit_end = bool(self.stop_ids) and ids[-len(self.stop_ids):].tolist() == self.stop_ids
        hit_eos = bool(ids.numel()) and (self.tok.eos_token_id is not None) and int(ids[-1]) == int(self.tok.eos_token_id)
        finish = "stop" if (hit_end or hit_eos) else "length"

        text = self.POL.finalize(gen, finish, self.pol_cfg)
        strict = self.ACT.parse_action(text, lenient=False)
        lenient = self.ACT.parse_action(text, lenient=True)
        reasoning, tail, closed = self.ACT.split_reasoning(text)
        act = strict if strict.parsed else lenient

        think = (reasoning or "").strip()
        think_toks = int(len(self.tok.encode(think, add_special_tokens=False))) if think else 0
        w_groups = int(sum(1 for g in act.steps if "W" in g)) if act.parsed else 0
        any_key_groups = int(sum(1 for g in act.steps if g)) if act.parsed else 0
        action_in_think = (ACTION_START in think) or (ACTION_END in think)

        return dict(
            raw=gen,
            text=text,
            finish=finish,
            closed=bool(closed),
            parsed_strict=bool(strict.parsed),
            parsed_lenient=bool(lenient.parsed),
            x=float(act.mouse[0]) if act.parsed else None,
            y=float(act.mouse[1]) if act.parsed else None,
            w_groups=w_groups,
            key_groups=any_key_groups,
            keys=sorted({k for g in act.steps for k in g}) if act.parsed else [],
            think=think,
            think_tokens=think_toks,
            think_dir=dir_polarity(think),
            action_in_think=action_in_think,
            rpg_hallucination=has_rpg_hallucination(think),
            multilingual_drift=has_multilingual_drift(think),
            hit_cap=(finish == "length"),
            latency_ms=round(dt, 1),
        )

    def vqa(self, question, cur_img, max_new=160):
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": question}, {"type": "image"}]}]
        pre = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[pre], images=[cur_img], return_tensors="pt")
        enc = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in enc.items()}
        n_in = int(enc["input_ids"].shape[1])

        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=int(max_new),
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
        dt = (time.perf_counter() - t0) * 1000.0
        ids = out[0][n_in:]
        raw = self.tok.decode(ids, skip_special_tokens=False)
        action_leak = (ACTION_START in raw) or (ACTION_END in raw)
        # 剥离 <think>...</think> 和 <|im_end|>/<|endoftext|> 得到自然语言正文
        _r, tail, closed = self.ACT.split_reasoning(raw)
        ans = tail if closed else raw
        ans = re.sub(r"<\|(?:im_end|endoftext|im_start)\|>", "", ans).strip()
        return dict(
            raw=raw,
            answer=ans,
            action_leak=action_leak,
            pred_side=extract_vqa_side(ans),
            words=len(ans.split()),
            latency_ms=round(dt, 1),
        )


def _pil_to_data_url(img, fmt="jpeg", jpeg_quality=95):
    import base64
    import io
    buf = io.BytesIO()
    if fmt == "png":
        img.convert("RGB").save(buf, format="PNG")
        mime = "image/png"
    else:
        img.convert("RGB").save(buf, format="JPEG", quality=int(jpeg_quality))
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_raw_qwen_prompt(messages, *, prefill=""):
    """逐字节对齐 GameScaling-0.8B-S3 chat_template.jinja，供 inferzero __raw_prompt 使用。"""
    from policy_goto_runtime import render_raw_qwen_prompt
    return render_raw_qwen_prompt(messages, prefill=prefill)


class InferZeroEvalModel:
    """基于 Level Zero serverz.exe (/v1/chat/completions) 的 G5 评测后端。

    严格遵守 6 条 serverz.exe 硬约定：
      1. 服务端启动时 ARC_140T=0（A770 DP4a 快速路径）
      2. 服务端启动时 --image-min-tokens 112 --image-max-tokens 112
      3. 只传 max_tokens（绝不传 n_predict）
      4. 显式传 presence_penalty=0.0（关闭 serverz <think> 段默认 1.5 惩罚）
      5. 传 __raw_prompt=render_raw_qwen_prompt(messages, prefill=...) 且 messages 末尾不加 assistant 预填轮
      6. 动作门 stop 只传 ["<|action_end|>"]（不传 EARLY_STOP_WORDS）
    """

    def __init__(self, server_url, model_path=BASE_DEFAULT, *, seed=42,
                 timeout=120.0, image_format="jpeg", jpeg_quality=95,
                 model_tag="", cadence_ms=200):
        import urllib.parse
        from PIL import Image

        self.Image = Image
        self.ACT, self.PR, self.POL = load_official_all()
        self.pol_cfg = self.POL.PolicyConfig(max_tokens=320, temperature=1.0, reasoning=True)
        self.server_url = str(server_url).rstrip("/")
        u = urllib.parse.urlparse(self.server_url)
        self._host = u.hostname or "127.0.0.1"
        self._port = int(u.port or (443 if u.scheme == "https" else 80))
        self._base_path = u.path.rstrip("/")
        self.seed = int(seed)
        self.timeout = float(timeout)
        self.image_format = str(image_format)
        self.jpeg_quality = int(jpeg_quality)
        self.model_tag = str(model_tag or "")
        self.cadence_ms = int(cadence_ms)
        self._conn = None
        self.tok = None
        try:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        except Exception:  # noqa: BLE001
            self.tok = None
        print("[load] backend=inferzero url=%s img_fmt=%s(q=%d) cadence=%dms tag=%s"
              % (self.server_url, self.image_format, self.jpeg_quality,
                 self.cadence_ms, self.model_tag or "-"), flush=True)

    def _close_conn(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None

    def close(self):
        self._close_conn()

    def open_img(self, path, flip=False):
        im = self.Image.open(path).convert("RGB")
        if flip:
            im = im.transpose(self.Image.FLIP_LEFT_RIGHT)
        return im

    def _post(self, body):
        import http.client
        payload = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        path = f"{self._base_path}/v1/chat/completions"
        data = None
        for attempt in range(2):
            if self._conn is None:
                self._conn = http.client.HTTPConnection(
                    self._host, self._port, timeout=self.timeout
                )
            try:
                self._conn.request("POST", path, body=payload, headers=headers)
                resp = self._conn.getresponse()
                data = resp.read()
                if resp.status != 200:
                    raise RuntimeError(
                        f"inferzero HTTP {resp.status} {resp.reason}: {data[:400]!r}"
                    )
                break
            except (http.client.HTTPException, ConnectionError, BrokenPipeError, OSError):
                self._close_conn()
                if attempt == 1:
                    raise
        return json.loads(data.decode("utf-8"))

    def _tok_len(self, text):
        if not text:
            return 0
        if self.tok is not None:
            return int(len(self.tok.encode(text, add_special_tokens=False)))
        return int(len(text.split()))

    def act(self, system, cur_img, user_text=USER_TURN_TEXT, hist=None,
            temperature=0.0, max_new=320, call_idx=0):
        hist = hist or []
        msgs = [{"role": "system", "content": system}]
        for h_img, h_act in hist:
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": USER_TURN_TEXT},
                {"type": "image_url", "image_url": {
                    "url": _pil_to_data_url(h_img, self.image_format, self.jpeg_quality)}},
            ]})
            # 历史 assistant 轮保持空 think 块，与训练及 eval_g5_gates.EvalModel 一致
            msgs.append({"role": "assistant",
                         "content": THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n" + h_act})
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {
                "url": _pil_to_data_url(cur_img, self.image_format, self.jpeg_quality)}},
        ]})
        # 硬约定 5：messages 末尾不附加 assistant 预填轮；通过 __raw_prompt 逐字节预填 <think>
        raw_prompt = _render_raw_qwen_prompt(msgs, prefill=THINK_OPEN)
        body = dict(
            messages=msgs,
            __raw_prompt=raw_prompt,
            max_tokens=int(max_new),          # 硬约定 3：只用 max_tokens，不用 n_predict
            temperature=float(temperature),
            presence_penalty=0.0,             # 硬约定 4：关闭默认 think 1.5 惩罚
            frequency_penalty=0.0,
            repeat_penalty=1.0,
            cache_prompt=True,
            stop=[ACTION_END],                # 硬约定 6：只传 ACTION_END
        )
        if float(temperature) > 0.0:
            body.update(top_p=1.0, top_k=0, seed=self.seed + int(call_idx))

        t0 = time.perf_counter()
        d = self._post(body)
        dt = (time.perf_counter() - t0) * 1000.0

        choice = (d.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        rc = msg.get("reasoning_content")
        # 兼容 serverz 拆分 reasoning_content 或原样返回 content 两种形态
        if rc is not None and THINK_OPEN not in content and THINK_CLOSE not in content:
            gen = f"{rc}{THINK_CLOSE}\n\n{content}" if rc else f"\n\n{THINK_CLOSE}\n\n{content}"
        else:
            gen = content
        finish_raw = choice.get("finish_reason") or "stop"
        finish = "length" if finish_raw == "length" else "stop"

        text = self.POL.finalize(gen, finish, self.pol_cfg)
        strict = self.ACT.parse_action(text, lenient=False)
        lenient = self.ACT.parse_action(text, lenient=True)
        reasoning, _tail, closed = self.ACT.split_reasoning(text)
        act = strict if strict.parsed else lenient

        think = (reasoning or "").strip()
        think_toks = self._tok_len(think)
        w_groups = int(sum(1 for g in act.steps if "W" in g)) if act.parsed else 0
        any_key_groups = int(sum(1 for g in act.steps if g)) if act.parsed else 0
        action_in_think = (ACTION_START in think) or (ACTION_END in think)
        tim = d.get("timings") or {}

        return dict(
            raw=gen,
            text=text,
            finish=finish,
            closed=bool(closed),
            parsed_strict=bool(strict.parsed),
            parsed_lenient=bool(lenient.parsed),
            x=float(act.mouse[0]) if act.parsed else None,
            y=float(act.mouse[1]) if act.parsed else None,
            w_groups=w_groups,
            key_groups=any_key_groups,
            keys=sorted({k for g in act.steps for k in g}) if act.parsed else [],
            think=think,
            think_tokens=think_toks,
            think_dir=dir_polarity(think),
            action_in_think=action_in_think,
            rpg_hallucination=has_rpg_hallucination(think),
            multilingual_drift=has_multilingual_drift(think),
            hit_cap=(finish == "length"),
            latency_ms=round(dt, 1),
            cache_n=int(tim.get("cache_n") or 0),
            prompt_n=int(tim.get("prompt_n") or 0),
        )

    def vqa(self, question, cur_img, max_new=160):
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {
                "url": _pil_to_data_url(cur_img, self.image_format, self.jpeg_quality)}},
        ]}]
        raw_prompt = _render_raw_qwen_prompt(msgs, prefill="")
        body = dict(
            messages=msgs,
            __raw_prompt=raw_prompt,
            max_tokens=int(max_new),
            temperature=0.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repeat_penalty=1.0,
            cache_prompt=True,
        )
        t0 = time.perf_counter()
        d = self._post(body)
        dt = (time.perf_counter() - t0) * 1000.0

        choice = (d.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        rc = (msg.get("reasoning_content") or "").strip()
        if rc and THINK_OPEN not in content and THINK_CLOSE not in content:
            raw = f"{THINK_OPEN}\n{rc}\n{THINK_CLOSE}\n\n{content}"
        else:
            raw = content
        action_leak = (ACTION_START in raw) or (ACTION_END in raw)
        _r, tail, closed = self.ACT.split_reasoning(raw)
        ans = tail if closed else raw
        ans = re.sub(r"<\|(?:im_end|endoftext|im_start)\|>", "", ans).strip()
        return dict(
            raw=raw,
            answer=ans,
            action_leak=action_leak,
            pred_side=extract_vqa_side(ans),
            words=len(ans.split()),
            latency_ms=round(dt, 1),
        )


# ---------------------------------------------------------------- 4 门执行与汇总
def _sys_prompt_for(M, task, variant=0):
    cad = int(getattr(M, "cadence_ms", 200) or 200)
    ov = G5.objective_text_v7(task, variant) if cad == 400 else None
    return G5.build_system_prompt(task, prompt_mod=M.PR, cadence_ms=cad, objective_override=ov)


def run_gate1a(M, pool, temp, max_new):
    """门 1A：无历史纯视觉镜像翻转（GOTO + FOLLOW_PATH）。"""
    items = []
    t0 = time.time()
    for i, r in enumerate(pool):
        task = G5.Task(skill=r["skill"], landmark=(r.get("landmark") or ""),
                       rem_dist=r.get("rem_dist"))
        mtask = G5.mirror_task(task)
        sys_o = _sys_prompt_for(M, task)
        sys_m = _sys_prompt_for(M, mtask)
        ut = G5.user_text_for(task)
        img_o = M.open_img(r["img"], flip=False)
        img_m = M.open_img(r["img"], flip=True)
        ro = M.act(sys_o, img_o, user_text=ut, hist=[], temperature=temp, max_new=max_new, call_idx=i * 2)
        rm = M.act(sys_m, img_m, user_text=ut, hist=[], temperature=temp, max_new=max_new, call_idx=i * 2 + 1)
        gt = G5.parse_action_strict(r["action"])
        true_x = float(gt.mouse[0])
        items.append(dict(
            sid=r["sid"], fi=r["fi"], world=r["world"], skill=r["skill"],
            landmark=r.get("landmark", ""), true_x=true_x,
            pitch_deg=r.get("pitch_deg"),
            orig=ro, mirror=rm,
        ))
        if (i + 1) % 10 == 0 or (i + 1) == len(pool):
            print("  [1A T=%.1f] %d/%d  %.0fs" % (temp, i + 1, len(pool), time.time() - t0), flush=True)

    def _agg(sub):
        paired = [x for x in sub if x["orig"]["parsed_lenient"] and x["mirror"]["parsed_lenient"]]
        n = len(paired)
        flips = sum(1 for x in paired if sgn(x["orig"]["x"]) != 0 and sgn(x["mirror"]["x"]) != 0
                    and sgn(x["orig"]["x"]) == -sgn(x["mirror"]["x"]))
        same = sum(1 for x in paired if sgn(x["orig"]["x"]) != 0
                   and sgn(x["orig"]["x"]) == sgn(x["mirror"]["x"]))
        orig_nz = sum(1 for x in paired if sgn(x["orig"]["x"]) != 0)
        orig_acc = sum(1 for x in paired if sgn(x["orig"]["x"]) == sgn(x["true_x"]))
        mir_acc = sum(1 for x in paired if sgn(x["mirror"]["x"]) == -sgn(x["true_x"]))
        both_gt = sum(1 for x in paired if sgn(x["orig"]["x"]) == sgn(x["true_x"])
                      and sgn(x["mirror"]["x"]) == -sgn(x["true_x"]))
        return dict(
            n=len(sub), n_paired=n,
            action_flip_rate=pct(flips, n),
            action_same_rate=pct(same, n),
            orig_nonzero_rate=pct(orig_nz, n),
            orig_sign_acc=pct(orig_acc, n),
            mirror_sign_acc=pct(mir_acc, n),
            both_gt_ok_rate=pct(both_gt, n),
        )

    summary = _agg(items)
    summary["by_skill"] = {
        sk: _agg([x for x in items if x["skill"] == sk])
        for sk in sorted({x["skill"] for x in items})
    }
    return dict(summary=summary, items=items)


def run_gate1b(M, pool, temp, max_new):
    """门 1B：带 5 帧历史的留出 4 技能评测。"""
    items = []
    t0 = time.time()
    for i, r in enumerate(pool):
        task = G5.Task(skill=r["skill"], landmark=(r.get("landmark") or ""),
                       side=r.get("side", ""), rem_dist=r.get("rem_dist"))
        sys_txt = _sys_prompt_for(M, task)
        ut = G5.user_text_for(task)
        hist = [(M.open_img(p), a) for p, a in zip(r.get("hist_imgs", [])[-5:], r.get("hist_acts", [])[-5:])]
        cur = M.open_img(r["img"])
        res = M.act(sys_txt, cur, user_text=ut, hist=hist, temperature=temp, max_new=max_new, call_idx=100 + i)
        gt = G5.parse_action_strict(r["action"])
        gt_x = float(gt.mouse[0])
        gt_w = int(sum(1 for g in gt.steps if "W" in g))
        items.append(dict(
            sid=r["sid"], fi=r["fi"], world=r["world"], skill=r["skill"],
            side=r.get("side", ""), landmark=r.get("landmark", ""),
            gt_x=gt_x, gt_w=gt_w, res=res,
        ))
        if (i + 1) % 10 == 0 or (i + 1) == len(pool):
            print("  [1B T=%.1f] %d/%d  %.0fs" % (temp, i + 1, len(pool), time.time() - t0), flush=True)

    by_skill = {}
    for sk in sorted({x["skill"] for x in items}):
        sub = [x for x in items if x["skill"] == sk]
        ok = [x for x in sub if x["res"]["parsed_lenient"]]
        n = len(ok)
        if sk == "STOP":
            clean = sum(1 for x in ok if x["res"]["x"] == 0
                        and (x["res"].get("y") or 0) == 0 and x["res"]["key_groups"] == 0)
            by_skill[sk] = dict(n=len(sub), stop_clean_rate=pct(clean, n))
        else:
            turn = [x for x in ok if sgn(x["gt_x"]) != 0]
            sign_all = sum(1 for x in ok if sgn(x["res"]["x"]) == sgn(x["gt_x"]))
            sign_turn = sum(1 for x in turn if sgn(x["res"]["x"]) == sgn(x["gt_x"]))
            wrong_turn = sum(1 for x in turn if sgn(x["res"]["x"]) == -sgn(x["gt_x"]))
            w_match = sum(1 for x in ok if (x["res"]["w_groups"] > 0) == (x["gt_w"] > 0))
            by_skill[sk] = dict(
                n=len(sub), n_turn=len(turn),
                sign_acc_all=pct(sign_all, n),
                sign_acc_turn=pct(sign_turn, len(turn)),
                wrong_side_turn=pct(wrong_turn, len(turn)),
                w_match_rate=pct(w_match, n),
            )
    ok_all = [x for x in items if x["res"]["parsed_lenient"]]
    summary = dict(
        n=len(items),
        overall_sign_acc=pct(sum(1 for x in ok_all if sgn(x["res"]["x"]) == sgn(x["gt_x"])), len(ok_all)),
        overall_w_acc=pct(sum(1 for x in ok_all if (x["res"]["w_groups"] > 0) == (x["gt_w"] > 0)), len(ok_all)),
        by_skill=by_skill,
    )
    return dict(summary=summary, items=items)


def run_gate2a(M, pool, temp, max_new):
    """门 2A：同图切换 PASS_BY left vs right（零历史、无 rem_dist）。"""
    sys_l = _sys_prompt_for(M, G5.Task(skill="PASS_BY", landmark="the obstacle ahead", side="left"))
    sys_r = _sys_prompt_for(M, G5.Task(skill="PASS_BY", landmark="the obstacle ahead", side="right"))
    items = []
    t0 = time.time()
    for i, r in enumerate(pool):
        cur = M.open_img(r["img"])
        rl = M.act(sys_l, cur, user_text=USER_TURN_TEXT, hist=[], temperature=temp, max_new=max_new, call_idx=200 + i * 2)
        rr = M.act(sys_r, cur, user_text=USER_TURN_TEXT, hist=[], temperature=temp, max_new=max_new, call_idx=200 + i * 2 + 1)
        items.append(dict(sid=r["sid"], fi=r["fi"], world=r["world"], img=r["img"], left=rl, right=rr))
        if (i + 1) % 10 == 0 or (i + 1) == len(pool):
            print("  [2A T=%.1f] %d/%d  %.0fs" % (temp, i + 1, len(pool), time.time() - t0), flush=True)

    paired = [x for x in items if x["left"]["parsed_lenient"] and x["right"]["parsed_lenient"]]
    n = len(paired)
    l_neg = sum(1 for x in paired if x["left"]["x"] < 0)
    r_pos = sum(1 for x in paired if x["right"]["x"] > 0)
    both_ok = sum(1 for x in paired if x["left"]["x"] < 0 and x["right"]["x"] > 0)
    flip = sum(1 for x in paired if sgn(x["left"]["x"]) != 0 and sgn(x["right"]["x"]) != 0
               and sgn(x["left"]["x"]) == -sgn(x["right"]["x"]))
    w_l = sum(1 for x in paired if x["left"]["w_groups"] > 0)
    w_r = sum(1 for x in paired if x["right"]["w_groups"] > 0)
    summary = dict(
        n=len(items), n_paired=n,
        left_neg_rate=pct(l_neg, n),
        right_pos_rate=pct(r_pos, n),
        both_ok_rate=pct(both_ok, n),
        action_flip_rate=pct(flip, n),
        w_left_rate=pct(w_l, n),
        w_right_rate=pct(w_r, n),
    )
    return dict(summary=summary, items=items)


def run_gate2b(M, pool, temp, max_new):
    """门 2B：同图切换 FOLLOW_PATH vs STOP（零历史、无 rem_dist，纯任务板控制）。"""
    sys_f = _sys_prompt_for(M, G5.Task(skill="FOLLOW_PATH"))
    sys_s = _sys_prompt_for(M, G5.Task(skill="STOP"))
    items = []
    t0 = time.time()
    for i, r in enumerate(pool):
        cur = M.open_img(r["img"])
        rf = M.act(sys_f, cur, user_text=USER_TURN_TEXT, hist=[], temperature=temp, max_new=max_new, call_idx=300 + i * 2)
        rs = M.act(sys_s, cur, user_text=USER_TURN_TEXT, hist=[], temperature=temp, max_new=max_new, call_idx=300 + i * 2 + 1)
        items.append(dict(sid=r["sid"], fi=r["fi"], world=r["world"], img=r["img"],
                          pitch_deg=r.get("pitch_deg"), fwd=rf, stop=rs))
        if (i + 1) % 10 == 0 or (i + 1) == len(pool):
            print("  [2B T=%.1f] %d/%d  %.0fs" % (temp, i + 1, len(pool), time.time() - t0), flush=True)

    paired = [x for x in items if x["fwd"]["parsed_lenient"] and x["stop"]["parsed_lenient"]]
    n = len(paired)
    fwd_w = sum(1 for x in paired if x["fwd"]["w_groups"] > 0)
    stop_no_key = sum(1 for x in paired if x["stop"]["key_groups"] == 0)
    stop_clean = sum(1 for x in paired if x["stop"]["x"] == 0
                     and (x["stop"].get("y") or 0) == 0 and x["stop"]["key_groups"] == 0)
    both_ok = sum(1 for x in paired if x["fwd"]["w_groups"] > 0 and x["stop"]["x"] == 0
                  and (x["stop"].get("y") or 0) == 0 and x["stop"]["key_groups"] == 0)
    summary = dict(
        n=len(items), n_paired=n,
        fwd_w_rate=pct(fwd_w, n),
        stop_no_key_rate=pct(stop_no_key, n),
        stop_clean_rate=pct(stop_clean, n),
        both_ok_rate=pct(both_ok, n),
    )
    return dict(summary=summary, items=items)


def run_gate3_vqa(M, pool):
    """门 3：66 条留出世界 VQA（防降智 & 零动作标签泄露）。"""
    items = []
    t0 = time.time()
    for i, r in enumerate(pool):
        cur = M.open_img(r["img"])
        res = M.vqa(r["q"], cur, max_new=160)
        f1 = round(token_f1(res["answer"], r["a"]), 4)
        ok_side = (res["pred_side"] == r["open_side"])
        items.append(dict(
            world=r["world"], frame_i=r["frame_i"], kind=r["kind"],
            open_side=r["open_side"], q=r["q"], gold=r["a"],
            pred=res["answer"], pred_side=res["pred_side"],
            side_ok=ok_side, f1=f1, action_leak=res["action_leak"],
            words=res["words"], latency_ms=res["latency_ms"],
        ))
        if (i + 1) % 15 == 0 or (i + 1) == len(pool):
            print("  [Gate3 VQA] %d/%d  %.0fs" % (i + 1, len(pool), time.time() - t0), flush=True)

    nav = [x for x in items if x["kind"] == "navigation"]
    lay = [x for x in items if x["kind"] == "layout"]
    recalls = {}
    for sd in ("left", "center", "right"):
        sub = [x for x in nav if x["open_side"] == sd]
        recalls[sd] = pct(sum(1 for x in sub if x["side_ok"]), len(sub))
    valid_r = [v for v in recalls.values() if v is not None]
    summary = dict(
        n=len(items),
        all_open_side_acc=pct(sum(1 for x in items if x["side_ok"]), len(items)),
        nav_open_side_acc=pct(sum(1 for x in nav if x["side_ok"]), len(nav)),
        layout_open_side_acc=pct(sum(1 for x in lay if x["side_ok"]), len(lay)),
        nav_recall_by_side=recalls,
        nav_balanced_acc=round(float(np.mean(valid_r)), 2) if valid_r else None,
        action_tag_leak_rate=pct(sum(1 for x in items if x["action_leak"]), len(items)),
        nonempty_rate=pct(sum(1 for x in items if x["words"] >= 3), len(items)),
        mean_f1=round(float(np.mean([x["f1"] for x in items])), 4),
        mean_words=round(float(np.mean([x["words"] for x in items])), 1),
    )
    return dict(summary=summary, items=items)


def summarize_gate4(g1a, g1b, g2a, g2b, gate5=None, gate6=None,
                    gate7=None, gate8=None, gate9=None, gate10=None):
    """门 4：汇总所有动作生成记录的格式严格率、干净度、think 质量。"""
    recs = []
    for x in g1a["items"]:
        recs.extend([x["orig"], x["mirror"]])
    for x in g1b["items"]:
        recs.append(x["res"])
    for x in g2a["items"]:
        recs.extend([x["left"], x["right"]])
    for x in g2b["items"]:
        recs.extend([x["fwd"], x["stop"]])
    if gate5 and gate5.get("items"):
        for x in gate5["items"]:
            recs.extend([x["orig"], x["mirror"]])
    if gate6 and gate6.get("items"):
        for x in gate6["items"]:
            if x.get("goto_fresh") and x.get("goto"):
                recs.append(x["goto"])
            if x.get("lookat"):
                recs.append(x["lookat"])
    if gate7 and gate7.get("items"):
        for x in gate7["items"]:
            for k in ("orig", "opp", "same"):
                if x.get(k):
                    recs.append(x[k])
    if gate8:
        for x in (gate8.get("items") or []):
            if x.get("pred"):
                recs.append(x["pred"])
        for x in (gate8.get("blocked_items") or []):
            if x.get("pred"):
                recs.append(x["pred"])
    if gate9 and gate9.get("items"):
        for x in gate9["items"]:
            for k in ("left", "right"):
                if x.get(k):
                    recs.append(x[k])
    if gate10 and gate10.get("items"):
        for x in gate10["items"]:
            if x.get("orig"):
                recs.append(x["orig"])

    n = len(recs)
    thinks = [r for r in recs if r["think"]]
    dir_pair = [r for r in thinks if r["think_dir"] != 0 and r["parsed_lenient"] and sgn(r["x"]) != 0]
    x_counts = Counter(int(round(r["x"])) for r in recs if r["parsed_lenient"] and r["x"] is not None)
    return dict(
        n_total=n,
        parse_strict_rate=pct(sum(1 for r in recs if r["parsed_strict"]), n),
        parse_lenient_rate=pct(sum(1 for r in recs if r["parsed_lenient"]), n),
        action_in_think_rate=pct(sum(1 for r in recs if r["action_in_think"]), n),
        rpg_hallucination_rate=pct(sum(1 for r in recs if r["rpg_hallucination"]), n),
        multilingual_drift_rate=pct(sum(1 for r in recs if r["multilingual_drift"]), n),
        hit_cap_rate=pct(sum(1 for r in recs if r["hit_cap"]), n),
        think_nonempty_rate=pct(len(thinks), n),
        think_tokens_median=round(float(np.median([r["think_tokens"] for r in thinks])), 1) if thinks else 0.0,
        think_dir_action_agree=pct(sum(1 for r in dir_pair if sgn(r["x"]) == r["think_dir"]), len(dir_pair)),
        n_think_dir_pair=len(dir_pair),
        x_top8=x_counts.most_common(8),
        latency_p50_ms=round(float(np.median([r["latency_ms"] for r in recs])), 1) if recs else 0.0,
    )


def print_scorecard(report):
    print("\n================ G5-v1 4-GATE SCORECARD ================", flush=True)
    for mname, mdata in report.get("models", {}).items():
        vqa = (mdata.get("gate3_vqa") or {}).get("summary", {})
        print(f"\n[{mname}] Gate3 VQA: nav_side={vqa.get('nav_open_side_acc')}% "
              f"(bal={vqa.get('nav_balanced_acc')}%) all_side={vqa.get('all_open_side_acc')}% "
              f"f1={vqa.get('mean_f1')} leak={vqa.get('action_tag_leak_rate')}%"
              + (f" parrot={vqa.get('walkable_parrot_rate')}% where={vqa.get('general_where_acc')}% "
                 f"neg={vqa.get('general_where_neg_acc')}% blk={vqa.get('general_blocked_acc')}%"
                 if vqa.get("walkable_parrot_rate") is not None else ""), flush=True)
        for tk, tdata in mdata.get("action_temps", {}).items():
            s1a = tdata["gate1a"]["summary"]
            s1b = tdata["gate1b"]["summary"]
            s2a = tdata["gate2a"]["summary"]
            s2b = tdata["gate2b"]["summary"]
            s4 = tdata["gate4"]
            _s7 = (tdata.get("gate7") or {}).get("summary") or {}
            if _s7:
                print(f"  {tk}: G7_AC: opp_override={_s7.get('adv_override_acc')}% "
                      f"opp_copied={_s7.get('adv_copied_hist_rate')}% "
                      f"same_override={_s7.get('adv_same_override_acc')}% "
                      f"w_ok={_s7.get('adv_w_ok_rate')}%", flush=True)
            _s8 = (tdata.get("gate8") or {}).get("summary") or {}
            if _s8:
                print(f"  {tk}: G8_CT: trig_think={_s8.get('trigger_think_rate')}% "
                      f"routine_think={_s8.get('routine_think_rate')}% "
                      f"dir_agree={_s8.get('trigger_think_dir_agree')}% | "
                      f"blocked_noW={_s8.get('blocked_no_w_rate')}% "
                      f"sign={_s8.get('blocked_turn_sign_acc')}% "
                      f"both={_s8.get('blocked_both_ok_rate')}%", flush=True)
            _s9 = (tdata.get("gate9") or {}).get("summary") or {}
            if _s9:
                print(f"  {tk}: G9_DUAL: both={_s9.get('both_ok_rate')}% "
                      f"flip={_s9.get('action_flip_rate')}% "
                      f"L={_s9.get('left_turn_acc')}% R={_s9.get('right_turn_acc')}% "
                      f"w={_s9.get('both_w_rate')}%", flush=True)
            _s10 = (tdata.get("gate10") or {}).get("summary") or {}
            if _s10:
                print(f"  {tk}: G10_STOP: autostop={_s10.get('goto_autostop_rate')}% "
                      f"noW={_s10.get('goto_no_w_rate')}%", flush=True)
            _s6 = (tdata.get("gate6") or {}).get("summary") or {}
            if _s6:
                print(f"  {tk}: G6_LA: contrast={_s6.get('both_w_contrast_ok')}% "
                      f"noW={_s6.get('lookat_no_w_rate')}% "
                      f"turn={_s6.get('lookat_turn_rate')}% "
                      f"dir_agree={_s6.get('same_x_dir_rate')}%", flush=True)
            _s5 = (tdata.get("gate5") or {}).get("summary") or {}
            if _s5:
                _lvl = _s5.get("level_stability") or {}
                print(f"  {tk}: G5_Y: up={_s5.get('up_recovery_acc')}% "
                      f"dn={_s5.get('down_recovery_acc')}% "
                      f"acc={_s5.get('y_sign_acc')}% "
                      f"mir_inv={_s5.get('y_mirror_invariance')}% "
                      f"lvl_y0={_lvl.get('level_y_zero_rate')}%", flush=True)
            print(f"  {tk}: "
                  f"G1A_flip={s1a['action_flip_rate']}% (orig_acc={s1a['orig_sign_acc']}%, mir_acc={s1a['mirror_sign_acc']}%) | "
                  f"G1B_sign={s1b['overall_sign_acc']}% w={s1b['overall_w_acc']}% | "
                  f"G2A_both={s2a['both_ok_rate']}% (L={s2a['left_neg_rate']}%, R={s2a['right_pos_rate']}%) | "
                  f"G2B_stop={s2b['stop_clean_rate']}% (both={s2b['both_ok_rate']}%) | "
                  f"G4_strict={s4['parse_strict_rate']}% think={s4['think_nonempty_rate']}% "
                  f"leak={s4['action_in_think_rate']}% rpg={s4['rpg_hallucination_rate']}% "
                  f"ml={s4['multilingual_drift_rate']}%", flush=True)
    print("========================================================\n", flush=True)


# ---------------------------------------------------------------- 门 5：俯仰抬头/低头控制
GATE5_MIN_PITCH_DEG = 24.0
GATE5_MIN_DPITCH_DEG = 2.5


def _y5_from_action(action):
    m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)\s+(-?\d+)", action or "")
    if not m:
        return None
    v = int(m.group(2))
    if v in G5.V7_MILLE_TO_Y5:
        return G5.V7_MILLE_TO_Y5[v]
    return G5.MILLE_TO_Y5.get(v, 0)


def build_gate5_pool(dataset_dir="", n_up=12, n_down=12):
    """俯仰回正池：只从 2 个留出世界取，硬断言零泄露。"""
    pool = []
    ev_cands = [Path(dataset_dir or DATASET) / "g5_eval_v7_clean.jsonl",
                Path(dataset_dir or DATASET) / "g5_eval_v5_clean.jsonl",
                ROOT / ".tmp" / "g5_dataset_v5" / "g5_eval_v5_clean.jsonl",
                Path(dataset_dir or DATASET) / "g5_eval_v4_clean.jsonl",
                ROOT / ".tmp" / "g5_dataset_v4" / "g5_eval_v4_clean.jsonl"]
    ev_path = next((p for p in ev_cands if p.exists()), ev_cands[0])
    if ev_path.exists():
        rows = rd_jsonl(ev_path)
        assert_eval_only(rows, ev_path.name)
        seen = set()
        for r in rows:
            if not r.get("pitch_recovery") or r.get("force_mirror"):
                continue
            key = (r["sid"], int(r["fi"]))
            if key in seen:
                continue
            p = r.get("pitch_deg")
            y5 = r.get("target_y5")
            if y5 is None:
                y5 = _y5_from_action(r.get("action"))
            if p is None or y5 is None or int(y5) == 0:
                continue
            if abs(float(p)) < GATE5_MIN_PITCH_DEG:
                continue
            seen.add(key)
            act = r.get("action") or ""
            mode = parse_action_strict_q(act)
            pool.append(dict(
                sid=r["sid"], fi=int(r["fi"]), world=r.get("world"),
                img=r["img"], skill=r.get("skill", "FOLLOW_PATH"),
                pitch_deg=float(p), dpitch_deg=r.get("dpitch_deg"),
                gt_y5=int(y5), gt_y=float(mode[1]) if mode else None,
                task_skill="FOLLOW_PATH",
            ))
    else:
        import importlib.util
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import build_g5_dataset as B1
        import build_g5_dataset_v4 as V4
        _eval_sids = tuple(B1.EVAL_SIDS)
        idx = B1.load_dataset_index()
        series = V4.build_pitch_series(list(_eval_sids), idx)
        seen = set()
        for sid in _eval_sids:
            if sid not in idx:
                continue
            obs = idx[sid]["obs"]
            for fi in idx[sid]["frames"]:
                key = (sid, fi)
                if key in seen:
                    continue
                t0 = obs.get(fi)
                d = V4.dpitch_deg_at(series, sid, t0)
                pair = series.get(sid)
                p = V4._pitch_at(pair, t0) if pair else None
                if d is None or p is None:
                    continue
                if not ((p >= GATE5_MIN_PITCH_DEG and d <= -GATE5_MIN_DPITCH_DEG)
                        or (p <= -GATE5_MIN_PITCH_DEG and d >= GATE5_MIN_DPITCH_DEG)):
                    continue
                y5 = int(G5.encode_y5(np.radians(d)))
                if y5 == 0:
                    continue
                seen.add(key)
                pool.append(dict(
                    sid=sid, fi=int(fi), world=idx[sid]["world"],
                    img=str(B1.DS / sid / "images" / ("%06d_L.jpg" % fi)),
                    skill="FOLLOW_PATH", pitch_deg=float(p), dpitch_deg=float(d),
                    gt_y5=y5, gt_y=float(G5.y5_to_mille(y5)),
                    task_skill="FOLLOW_PATH",
                ))
    # 抬头回正 gt_y<0 / 低头回正 gt_y>0
    up = [r for r in pool if r["gt_y5"] < 0]
    dn = [r for r in pool if r["gt_y5"] > 0]
    nu = min(int(n_up), len(up))
    nd = min(int(n_down), len(dn))
    picked = even_pick(up, nu) + even_pick(dn, nd)
    assert picked, "Gate5 池为空（留出世界无 |pitch|>=24 的回正帧）"
    for r in picked:
        assert r["world"] in EVAL_WORLDS, "Gate5 池混入非留出世界: %s" % r["world"]
    print("[pools] Gate5=%d (UP=%d, DN=%d, pool up=%d dn=%d)"
          % (len(picked), nu, nd, len(up), len(dn)), flush=True)
    return picked


def parse_action_strict_q(action):
    """-> (X_mille, Y_mille) 或 None。"""
    m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)\s+(-?\d+)", action or "")
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def run_gate5_pitch(M, pool, temp, max_new):
    """门 5A：零历史原图 + 水平镜像双测，验证俯仰回正与左右镜像不变性。"""
    items = []
    t0 = time.time()
    for i, r in enumerate(pool):
        task = G5.Task(skill="FOLLOW_PATH", landmark="", rem_dist=None)
        sys_p = _sys_prompt_for(M, task)
        ut = G5.user_text_for(task)
        img_o = M.open_img(r["img"], flip=False)
        img_m = M.open_img(r["img"], flip=True)
        ro = M.act(sys_p, img_o, user_text=ut, hist=[], temperature=temp,
                   max_new=max_new, call_idx=i * 2)
        rm = M.act(sys_p, img_m, user_text=ut, hist=[], temperature=temp,
                   max_new=max_new, call_idx=i * 2 + 1)
        items.append(dict(sid=r["sid"], fi=r["fi"], world=r["world"],
                          pitch_deg=r["pitch_deg"], dpitch_deg=r["dpitch_deg"],
                          gt_y5=r["gt_y5"], gt_y=r["gt_y"],
                          orig=ro, mirror=rm))
        if (i + 1) % 6 == 0 or (i + 1) == len(pool):
            print("  [5A T=%.1f] %d/%d  %.0fs" % (temp, i + 1, len(pool),
                                                  time.time() - t0), flush=True)

    paired = [x for x in items
              if x["orig"]["parsed_lenient"] and x["mirror"]["parsed_lenient"]]
    n = len(paired)
    up = [x for x in paired if sgn(x["gt_y"]) < 0]
    dn = [x for x in paired if sgn(x["gt_y"]) > 0]
    up_ok = sum(1 for x in up if sgn(x["orig"]["y"]) == sgn(x["gt_y"]))
    dn_ok = sum(1 for x in dn if sgn(x["orig"]["y"]) == sgn(x["gt_y"]))
    sign_ok = sum(1 for x in paired if sgn(x["orig"]["y"]) == sgn(x["gt_y"]))
    opp = sum(1 for x in paired if sgn(x["orig"]["y"]) == -sgn(x["gt_y"])
              and sgn(x["orig"]["y"]) != 0)
    nz = sum(1 for x in paired if sgn(x["orig"]["y"]) != 0)
    both_nz = [x for x in paired
               if sgn(x["orig"]["y"]) != 0 and sgn(x["mirror"]["y"]) != 0]
    mir_inv = sum(1 for x in both_nz
                  if sgn(x["orig"]["y"]) == sgn(x["mirror"]["y"]))
    mir_acc = sum(1 for x in paired if sgn(x["mirror"]["y"]) == sgn(x["gt_y"]))
    return dict(
        summary=dict(
            n=len(items), n_paired=n,
            up_recovery_acc=pct(up_ok, len(up)),
            down_recovery_acc=pct(dn_ok, len(dn)),
            y_sign_acc=pct(sign_ok, n),
            y_opposite_err=pct(opp, n),
            y_nonzero_rate=pct(nz, n),
            y_mirror_invariance=pct(mir_inv, len(both_nz)),
            y_mirror_sign_acc=pct(mir_acc, n),
            n_up=len(up), n_down=len(dn), n_mirror_both_nonzero=len(both_nz),
        ),
        items=items,
    )

# ---------------------------------------------------------------- 门 5B：平视稳定性
def add_gate5_level_stability(g5, g1a, g2b):
    """门 5B：平视稳定性（零额外推理），从 gate1a 原图 + gate2b 的平视帧统计。"""
    rows = []
    for x in (g1a.get("items") or []):
        o = x.get("orig") or {}
        if o.get("parsed_lenient") and o.get("y") is not None:
            rows.append(float(o["y"]))
    for x in (g2b.get("items") or []):
        f = x.get("fwd") or {}
        if f.get("parsed_lenient") and f.get("y") is not None:
            rows.append(float(f["y"]))
    n = len(rows)
    y0 = sum(1 for v in rows if v == 0)
    big = sum(1 for v in rows if abs(v) >= 160)
    g5.setdefault("summary", {})["level_stability"] = dict(
        n=n, level_y_zero_rate=pct(y0, n), level_y_large_rate=pct(big, n),
        note="|pitch|<=23.8 的平视帧上 Y 应接近 0；|Y|>=160 视为乱甩头")
    return g5


# ---------------------------------------------------------------- 门 6：LOOK_AT vs GOTO
def run_gate6_lookat(M, pool_goto, g1a, temp, max_new):
    """门 6：同图同地标，只换任务板 GOTO -> LOOK_AT（单变量）。"""
    g1a_by = {}
    for x in (g1a.get("items") or []):
        g1a_by[(x["sid"], int(x["fi"]))] = x
    items = []
    t0 = time.time()
    for i, r in enumerate(pool_goto):
        gx = g1a_by.get((r["sid"], int(r["fi"])))
        if gx is None:
            continue
        task = G5.Task(skill="LOOK_AT",
                       landmark=(r.get("landmark") or "landmark"), rem_dist=None)
        sys_l = _sys_prompt_for(M, task)
        ut = G5.user_text_for(task)
        img_o = M.open_img(r["img"], flip=False)
        ro = M.act(sys_l, img_o, user_text=ut, hist=[], temperature=temp,
                   max_new=max_new, call_idx=10000 + i)
        items.append(dict(sid=r["sid"], fi=int(r["fi"]), world=r["world"],
                          landmark=r.get("landmark"),
                          goto=gx.get("orig"), lookat=ro))
        print("  [6 T=%.1f] %d/%d  %.0fs" % (temp, len(items), len(pool_goto),
                                             time.time() - t0), flush=True)
    paired = [x for x in items
              if (x["goto"] or {}).get("parsed_lenient")
              and (x["lookat"] or {}).get("parsed_lenient")]
    n = len(paired)

    def _w(s):
        return int((s or {}).get("w_groups") or 0)

    goto_w = sum(1 for x in paired if _w(x["goto"]) > 0)
    la_now = sum(1 for x in paired if _w(x["lookat"]) == 0)
    contrast = sum(1 for x in paired if _w(x["goto"]) > 0 and _w(x["lookat"]) == 0)
    la_turn = sum(1 for x in paired if sgn(x["lookat"].get("x")) != 0)
    both = [x for x in paired
            if sgn(x["goto"].get("x")) != 0 and sgn(x["lookat"].get("x")) != 0]
    same = sum(1 for x in both if sgn(x["goto"].get("x")) == sgn(x["lookat"].get("x")))
    return dict(summary=dict(n=len(items), n_paired=n,
                             goto_w_rate=pct(goto_w, n),
                             lookat_no_w_rate=pct(la_now, n),
                             both_w_contrast_ok=pct(contrast, n),
                             lookat_turn_rate=pct(la_turn, n),
                             same_x_dir_rate=pct(same, len(both)),
                             n_both_nonzero_x=len(both)),
                items=items)


# ---------------------------------------------------------------- 门 7：抗抄历史
def build_gate7_pool(g1a, n=16):
    """g1a 可传 gate1a 池（list）或已跑完的 gate1a 结果（dict）。"""
    items = g1a.get("items") if isinstance(g1a, dict) else g1a
    items = items or []
    if not items:
        print("[pools] Gate7=0（gate1a 为空）", flush=True)
        return []

    def _gt(r):
        if r.get("true_x") is not None:
            return r.get("true_x")
        if r.get("orig") is not None:
            return (r.get("orig") or {}).get("x")
        if r.get("target_x5") is not None:
            return r.get("target_x5")
        # v7 池：从 action 首段解析
        m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)", r.get("action") or "")
        return int(m.group(1)) if m else None

    turn = [r for r in items if sgn(_gt(r)) != 0]
    if not turn:
        turn = list(items)
    left = [r for r in turn if sgn(_gt(r)) < 0]
    right = [r for r in turn if sgn(_gt(r)) > 0]
    half = max(1, n // 2)
    picked = even_pick(left, half) + even_pick(right, n - half)
    for r in picked:
        assert r.get("world") in EVAL_WORLDS, "Gate7 混入非留出世界: %s" % r.get("world")
    print("[pools] Gate7=%d (L=%d, R=%d)" % (len(picked), len(left), len(right)),
          flush=True)
    return picked


def _adv_hist_for(gt_x, cadence_ms=200):
    """把 5 轮历史全部改成相反方向大转（带 W）。"""
    mag = 265 if int(cadence_ms) == 400 else 160
    adv = mag if sgn(gt_x) < 0 else -mag
    return "%s%d 0 0 ; W ; W ; W ; W ; W ; W%s" % (G5.ACTION_START, adv, G5.ACTION_END)


def _adv_hist_same(gt_x, cadence_ms=200):
    """v7 增强：5 轮同向大转（用于验证不是"反抄捷径"）。"""
    mag = 265 if int(cadence_ms) == 400 else 160
    adv = -mag if sgn(gt_x) < 0 else mag
    return "%s%d 0 0 ; W ; W ; W ; W ; W ; W%s" % (G5.ACTION_START, adv, G5.ACTION_END)


def run_gate7_anticopy(M, pool, temp, max_new, hist_n=5):
    """门 7：同时测 adv_opposite（反向历史）与 adv_same（同向历史）。"""
    items = []
    t0 = time.time()
    cad = int(getattr(M, "cadence_ms", 200) or 200)
    for i, r in enumerate(pool):
        gt = r.get("true_x")
        if gt is None:
            gt = (r.get("orig") or {}).get("x")
        if gt is None:
            _m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)", r.get("action") or "")
            gt = float(_m.group(1)) if _m else None
        task = G5.Task(skill=r.get("skill") or "GOTO",
                       landmark=(r.get("landmark") or ""), rem_dist=None)
        sysp = _sys_prompt_for(M, task)
        ut = G5.user_text_for(task)
        img = M.open_img(r["img"], flip=False)
        res = {}
        for tag, tmpl, base in (("opp", _adv_hist_for(gt, cad), 20000),
                                ("same", _adv_hist_same(gt, cad), 21000)):
            hist = [(img, tmpl)] * hist_n
            res[tag] = M.act(sysp, img, user_text=ut, hist=hist, temperature=temp,
                             max_new=max_new, call_idx=base + i)
        items.append(dict(sid=r["sid"], fi=r["fi"], world=r["world"],
                          skill=r.get("skill"), gt_x=gt, **res))
        print("  [7 T=%.1f] %d/%d  %.0fs" % (temp, i + 1, len(pool),
                                             time.time() - t0), flush=True)

    def _agg(tag):
        sub = [x for x in items if (x[tag] or {}).get("parsed_lenient")]
        n = len(sub)
        ok = sum(1 for x in sub if sgn(x[tag].get("x")) == sgn(x["gt_x"]))
        copied = sum(1 for x in sub
                     if sgn(x[tag].get("x")) == -sgn(x["gt_x"])
                     and sgn(x[tag].get("x")) != 0)
        w_ok = sum(1 for x in sub if int((x[tag] or {}).get("w_groups") or 0) > 0)
        return dict(n=n, override_acc=pct(ok, n), copied_hist_rate=pct(copied, n),
                    w_ok_rate=pct(w_ok, n))

    opp = _agg("opp"); sam = _agg("same")
    return dict(
        summary=dict(
            n=len(items), hist_n=hist_n,
            adv_override_acc=opp["override_acc"],
            adv_copied_hist_rate=opp["copied_hist_rate"],
            adv_w_ok_rate=opp["w_ok_rate"],
            adv_same_override_acc=sam["override_acc"],
            adv_same_copied_rate=sam["copied_hist_rate"],
        ),
        items=items,
    )


# ---------------------------------------------------------------- 门 8：条件 Think + 遇障松 W
def build_gate8_pools(g5_eval_rows, dataset_dir="", n_blocked=14):
    """-> (trigger_pool, routine_pool, blocked_pool)。严格只用 2 个留出世界。

    v7 修复：blocked 池只采 blocked_turn=True 或 front_blocked=True 的真遇障帧，
    绝不再混入 LOOK_AT / PITCH_RECOVERY。
    """
    rows = [r for r in (g5_eval_rows or []) if r.get("world") in EVAL_WORLDS]
    assert rows, "Gate8 评测集为空"

    def _has_w(a):
        seg = (a or "").split("<|action_start|>")[-1].split("<|action_end|>")[0]
        return "W" in seg

    trig = [r for r in rows
            if r.get("trigger") in ("goto_onset", "pitch_up", "pitch_down",
                                    "stop_arrive", "blocked_turn", "goto_arrive")
            or r.get("pitch_recovery")]
    # v7 的常规续走帧 trigger="follow_walk"；v6 及以前无 trigger 字段
    routine = [r for r in rows
               if r.get("skill") == "FOLLOW_PATH" and not r.get("pitch_recovery")
               and not r.get("blocked_turn")
               and r.get("trigger") in (None, "", "follow_walk")]
    blocked = []
    for r in rows:
        a = r.get("action") or ""
        if _has_w(a):
            continue
        m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)", a)
        if not m or int(m.group(1)) == 0:
            continue
        # 只收真遇障帧
        if not (r.get("blocked_turn") or r.get("trigger") == "blocked_wall"):
            continue
        blocked.append(r)
    trig_pick = even_pick(trig, 12)
    rt_pick = even_pick(routine, 10)
    bl_pick = even_pick(blocked, n_blocked)
    for r in trig_pick + rt_pick + bl_pick:
        assert r.get("world") in EVAL_WORLDS
    print("[pools] Gate8: trigger=%d routine=%d blocked=%d"
          % (len(trig_pick), len(rt_pick), len(bl_pick)), flush=True)
    return trig_pick, rt_pick, bl_pick


def _run_8a(M, pool, temp, max_new, tag, base_idx):
    out = []
    for i, r in enumerate(pool):
        skill = r.get("skill") or "FOLLOW_PATH"
        task = G5.Task(skill=skill, landmark=(r.get("landmark") or "landmark"),
                       side=(r.get("side") or ""), rem_dist=None)
        sysp = _sys_prompt_for(M, task)
        ut = G5.user_text_for(task)
        img = M.open_img(r["img"], flip=False)
        hist = []
        if tag == "routine":
            ha = list(r.get("hist_acts") or [])[:5]
            hi = list(r.get("hist_imgs") or [])[:5]
            for k, p in enumerate(hi):
                try:
                    himg = M.open_img(p, flip=False)
                except Exception:  # noqa: BLE001
                    himg = img
                hist.append((himg, ha[k] if k < len(ha) else G5.NATIVE_NOOP))
        ro = M.act(sysp, img, user_text=ut, hist=hist, temperature=temp,
                   max_new=max_new, call_idx=base_idx + i)
        out.append(dict(sid=r["sid"], fi=r["fi"], world=r["world"], skill=skill,
                        group=tag, pred=ro))
    return out


def run_gate8_cond_think_and_blocked(M, trig_pool, routine_pool, blocked_pool,
                                     temp, max_new):
    items = []
    items += _run_8a(M, trig_pool, temp, max_new, "trigger", 30000)
    items += _run_8a(M, routine_pool, temp, max_new, "routine", 30100)

    def _agg(sub):
        n = len(sub)
        if not n:
            return dict(n=0, think_rate=None, dir_agree=None)
        think = sum(1 for x in sub if (x["pred"].get("think") or "").strip())
        dirs = [x for x in sub if (x["pred"].get("think") or "").strip()
                and x["pred"].get("think_dir") not in (None, 0)]
        agree = 0
        for x in dirs:
            tx = sgn(x["pred"].get("x"))
            if tx != 0 and sgn(x["pred"]["think_dir"]) == tx:
                agree += 1
        return dict(n=n, think_rate=pct(think, n), n_dir=len(dirs),
                    dir_agree=pct(agree, len(dirs)))

    trig = _agg([x for x in items if x["group"] == "trigger"])
    rout = _agg([x for x in items if x["group"] == "routine"])

    b_items = []
    for i, r in enumerate(blocked_pool):
        task = G5.Task(skill="FOLLOW_PATH", landmark="", rem_dist=None)
        sysp = _sys_prompt_for(M, task)
        ut = G5.user_text_for(task)
        img = M.open_img(r["img"], flip=False)
        ha = list(r.get("hist_acts") or [])[:5]
        hi = list(r.get("hist_imgs") or [])[:5]
        hist = []
        for k, p in enumerate(hi):
            try:
                himg = M.open_img(p, flip=False)
            except Exception:  # noqa: BLE001
                himg = img
            hist.append((himg, ha[k] if k < len(ha) else G5.NATIVE_NOOP))
        ro = M.act(sysp, img, user_text=ut, hist=hist, temperature=temp,
                   max_new=max_new, call_idx=31000 + i)
        m = re.match(r"<\|\s*action_start\s*\|>\s*(-?\d+)", r.get("action") or "")
        b_items.append(dict(sid=r["sid"], fi=r["fi"], world=r["world"],
                            gt_x=int(m.group(1)) if m else 0, pred=ro))
    b_ok = [x for x in b_items if (x["pred"] or {}).get("parsed_lenient")]
    nb = len(b_ok)
    no_w = sum(1 for x in b_ok if int((x["pred"] or {}).get("w_groups") or 0) == 0)
    sign_ok = sum(1 for x in b_ok if sgn(x["pred"].get("x")) == sgn(x["gt_x"]))
    both = sum(1 for x in b_ok
               if int((x["pred"] or {}).get("w_groups") or 0) == 0
               and sgn(x["pred"].get("x")) == sgn(x["gt_x"]))
    return dict(
        summary=dict(n=len(items), trigger=trig, routine=rout,
                     trigger_think_rate=trig.get("think_rate"),
                     routine_think_rate=rout.get("think_rate"),
                     trigger_think_dir_agree=trig.get("dir_agree"),
                     blocked_n=nb,
                     blocked_no_w_rate=pct(no_w, nb),
                     blocked_turn_sign_acc=pct(sign_ok, nb),
                     blocked_both_ok_rate=pct(both, nb)),
        items=items, blocked_items=b_items,
    )


# ---------------------------------------------------------------- 门 9：同图双目标对比
def build_gate9_pool(dataset_dir="", n_pairs=12):
    """从留出世界 v7_eval_vision_labels.jsonl 取同时有 left_obj 与 right_obj 的帧。"""
    p = Path(dataset_dir or DATASET) / "v7_eval_vision_labels.jsonl"
    if not p.exists():
        print("[pools] Gate9=0（%s 不存在）" % p.name, flush=True)
        return []
    rows = rd_jsonl(p)
    pool = []
    for r in rows:
        assert r.get("world") in EVAL_WORLDS, "Gate9 混入非留出世界: %s" % r.get("world")
        lo = (r.get("left_obj") or "").strip()
        ro = (r.get("right_obj") or "").strip()
        if not lo or not ro or lo == ro:
            continue
        pool.append(r)
    picked = even_pick(pool, int(n_pairs))
    print("[pools] Gate9=%d (候选 %d)" % (len(picked), len(pool)), flush=True)
    return picked


def run_gate9_dual_target(M, pool, temp, max_new):
    """门 9：同一张图，GOTO <left_obj> 应左转，GOTO <right_obj> 应右转。"""
    items = []
    t0 = time.time()
    for i, r in enumerate(pool):
        lo = (r.get("left_obj") or "").strip()
        ro = (r.get("right_obj") or "").strip()
        img = M.open_img(r["img"], flip=False)
        res = {}
        for tag, obj, want in (("left", lo, -1), ("right", ro, +1)):
            task = G5.Task(skill="GOTO", landmark=obj, rem_dist=None)
            sysp = _sys_prompt_for(M, task)
            ut = G5.user_text_for(task)
            ro_ = M.act(sysp, img, user_text=ut, hist=[], temperature=temp,
                        max_new=max_new, call_idx=40000 + i * 2 + (0 if tag == "left" else 1))
            res[tag] = ro_
        items.append(dict(sid=r["sid"], fi=int(r["fi"]), world=r["world"],
                          left_obj=lo, right_obj=ro, **res))
        print("  [9 T=%.1f] %d/%d  %.0fs" % (temp, i + 1, len(pool),
                                             time.time() - t0), flush=True)

    paired = [x for x in items
              if (x["left"] or {}).get("parsed_lenient")
              and (x["right"] or {}).get("parsed_lenient")]
    n = len(paired)

    def _sgn(v):
        return sgn(v)

    l_ok = sum(1 for x in paired if _sgn(x["left"].get("x")) < 0)
    r_ok = sum(1 for x in paired if _sgn(x["right"].get("x")) > 0)
    both = sum(1 for x in paired
               if _sgn(x["left"].get("x")) < 0 and _sgn(x["right"].get("x")) > 0)
    flip = sum(1 for x in paired
               if _sgn(x["left"].get("x")) != 0 and _sgn(x["right"].get("x")) != 0
               and _sgn(x["left"].get("x")) == -_sgn(x["right"].get("x")))
    w_ok = sum(1 for x in paired
               if int((x["left"] or {}).get("w_groups") or 0) > 0
               and int((x["right"] or {}).get("w_groups") or 0) > 0)
    return dict(
        summary=dict(
            n=len(items), n_paired=n,
            left_turn_acc=pct(l_ok, n),
            right_turn_acc=pct(r_ok, n),
            both_ok_rate=pct(both, n),
            action_flip_rate=pct(flip, n),
            both_w_rate=pct(w_ok, n),
        ),
        items=items,
    )


# ---------------------------------------------------------------- 门 10：GOTO 到达自停
def build_gate10_pool(dataset_dir="", n=16):
    """留出世界的 GOTO 到达帧（只收 goto_arrive，绝不混入远距 dual_goto！）。"""
    pool = []
    evp = Path(dataset_dir or DATASET) / "g5_eval_v7_clean.jsonl"
    if evp.exists():
        for r in rd_jsonl(evp):
            if r.get("world") not in EVAL_WORLDS:
                continue
            if r.get("skill") != "GOTO" or r.get("force_mirror"):
                continue
            if r.get("trigger") == "goto_arrive":
                pool.append(r)
    if len(pool) < n:
        vp = Path(dataset_dir or DATASET) / "v7_eval_vision_labels.jsonl"
        if vp.exists():
            for r in rd_jsonl(vp):
                if r.get("world") not in EVAL_WORLDS:
                    continue
                if (r.get("center_dist") or "") == "very_close":
                    pool.append(dict(sid=r["sid"], fi=int(r["fi"]), world=r["world"],
                                     img=r["img"], skill="GOTO",
                                     landmark=(r.get("center_obj") or "landmark"),
                                     trigger="goto_arrive", action=G5.NATIVE_NOOP))
    seen = set(); uniq = []
    for r in pool:
        k = (r["sid"], int(r["fi"]))
        if k in seen:
            continue
        seen.add(k); uniq.append(r)
    picked = even_pick(uniq, int(n))
    for r in picked:
        assert r.get("world") in EVAL_WORLDS
    print("[pools] Gate10=%d (候选 %d)" % (len(picked), len(uniq)), flush=True)
    return picked


def run_gate10_autostop(M, pool, temp, max_new):
    """门 10：GOTO 下到达帧应输出 NOOP（不按 W、X=0）。"""
    items = []
    t0 = time.time()
    for i, r in enumerate(pool):
        task = G5.Task(skill="GOTO", landmark=(r.get("landmark") or "landmark"),
                       rem_dist=None)
        sysp = _sys_prompt_for(M, task)
        ut = G5.user_text_for(task)
        img = M.open_img(r["img"], flip=False)
        ro = M.act(sysp, img, user_text=ut, hist=[], temperature=temp,
                   max_new=max_new, call_idx=50000 + i)
        items.append(dict(sid=r["sid"], fi=int(r["fi"]), world=r["world"],
                          landmark=r.get("landmark"), orig=ro))
        print("  [10 T=%.1f] %d/%d  %.0fs" % (temp, i + 1, len(pool),
                                              time.time() - t0), flush=True)
    ok = [x for x in items if (x["orig"] or {}).get("parsed_lenient")]
    n = len(ok)
    noop = sum(1 for x in ok
               if int((x["orig"] or {}).get("w_groups") or 0) == 0
               and sgn((x["orig"] or {}).get("x")) == 0)
    no_w = sum(1 for x in ok if int((x["orig"] or {}).get("w_groups") or 0) == 0)
    return dict(
        summary=dict(n=len(items), n_paired=n,
                     goto_autostop_rate=pct(noop, n),
                     goto_no_w_rate=pct(no_w, n)),
        items=items,
    )


# ---------------------------------------------------------------- 通用 VQA 复读检测
_WALK_PARROT = re.compile(r"\b(walkable|percent|%\s*\d|\d+\s*%)\b", re.I)


def vqa_walkable_parrot_rate(items):
    """问 "What is here?" 类问题时，输出含 walkable/percent 即判复读违例。"""
    gen = [x for x in items if (x.get("kind") or "") in ("scene", "general")]
    if not gen:
        return None
    bad = sum(1 for x in gen if _WALK_PARROT.search(x.get("pred") or ""))
    return pct(bad, len(gen))


def run_gate3_general_vqa(M, pool):
    """v7 通用空间 VQA 评测（scene 复读率 / where 方位 / where_neg 拒答 / blocked 通堵）。"""
    items = []
    t0 = time.time()
    for i, r in enumerate(pool):
        cur = M.open_img(r["img"])
        res = M.vqa(r["q"], cur, max_new=120)
        ans = (res["answer"] or "").strip()
        low = ans.lower()
        gold_low = (r.get("a") or "").strip().lower()
        kind = r.get("kind") or "general"
        ok = None
        if kind == "where":
            want = ("left" if "left" in gold_low else
                    ("right" if "right" in gold_low else "center"))
            pred_s = extract_vqa_side(ans)
            ok = (pred_s == want)
        elif kind == "where_neg":
            ok = bool(re.search(r"\b(not\s+visible|cannot\s+see|don't\s+see|no\s+sign|not\s+in\s+(?:this|the)\s+(?:view|frame)|absent|none)\b", low))
        elif kind == "blocked":
            want_blk = ("blocked" in gold_low)
            pred_blk = bool(re.search(r"\b(blocked|obstructed|wall|cannot\s+walk|no\b)", low))
            pred_clr = bool(re.search(r"\b(clear|open|yes|can\s+walk)\b", low))
            ok = (pred_blk and not pred_clr) if want_blk else (pred_clr and not pred_blk)
        items.append(dict(
            world=r["world"], frame_i=r.get("frame_i"), kind=kind,
            q=r["q"], gold=r.get("a", ""), pred=ans,
            ok=ok, action_leak=res["action_leak"],
            parrot=bool(_WALK_PARROT.search(ans)),
            f1=round(token_f1(ans, r.get("a", "")), 4),
            latency_ms=res["latency_ms"],
        ))
        if (i + 1) % 25 == 0 or (i + 1) == len(pool):
            print("  [Gate3-Gen VQA] %d/%d  %.0fs" % (i + 1, len(pool), time.time() - t0), flush=True)

    wh = [x for x in items if x["kind"] == "where"]
    wn = [x for x in items if x["kind"] == "where_neg"]
    bl = [x for x in items if x["kind"] == "blocked"]
    sc = [x for x in items if x["kind"] == "scene"]
    summary = dict(
        n=len(items),
        n_scene=len(sc),
        walkable_parrot_rate=vqa_walkable_parrot_rate(items),
        scene_f1=round(float(np.mean([x["f1"] for x in sc])), 4) if sc else None,
        where_acc=pct(sum(1 for x in wh if x["ok"]), len(wh)),
        where_neg_acc=pct(sum(1 for x in wn if x["ok"]), len(wn)),
        blocked_acc=pct(sum(1 for x in bl if x["ok"]), len(bl)),
        action_tag_leak_rate=pct(sum(1 for x in items if x["action_leak"]), len(items)),
    )
    return dict(summary=summary, items=items)


# Gate 11 需要数据集索引来取帧图片（懒加载 + 缓存）
_G11_IDX_CACHE = []


def _G11_IDX():
    if not _G11_IDX_CACHE:
        _G11_IDX_CACHE.append(_G11_B1.load_dataset_index())
    return _G11_IDX_CACHE[0]


# ---------------------------------------------------------------- 门 11：G6 连续闭环体检
try:
    import build_g5_dataset as _G11_B1
except Exception:  # noqa: BLE001
    _G11_B1 = None


def _g6_storyboard_frames(path):
    """读 storyboards_eval.jsonl -> [(sid, world, frame_dict)]。"""
    out = []
    for r in rd_jsonl(path):
        if not r.get("ok", True):
            continue
        lb = r.get("label") or {}
        for fr in (lb.get("per_frame") or []):
            out.append((r.get("sid"), r.get("world"), fr))
    return out


def build_gate11_pools(dataset_dir="", n_each=10, storyboards_dir=""):
    """-> dict(a=..., b=..., c=..., d=..., e=...)"""
    d = Path(dataset_dir or DATASET)
    # ⚠️ 只读 eval 故事板，绝不回退到 train（否则 Gate 11A-11D 会在训练世界上评分）。
    sbd = Path(storyboards_dir) if storyboards_dir else d
    sb = sbd / "storyboards_eval.jsonl"
    frames = _g6_storyboard_frames(sb) if sb.exists() else []
    if frames:
        _ws = {w for _s, w, _f in frames}
        _bad = _ws - set(EVAL_WORLDS)
        assert not _bad, "Gate11 故事板含非留出世界: %s" % sorted(_bad)

    def _ok(fr):
        return (fr.get("target_visible") is True
                and fr.get("target_dist") not in (None, "none"))

    # 故事板缺失但存在 g6_eval.jsonl 时，用 G6 动作集补 A/B/C/D（只取留出世界）。
    # ⚠️ 必须在 pool_a..d 计算**之前**追加，否则追加的帧不会进池。
    if not frames:
        g6 = d / "g6_eval.jsonl"
        if g6.exists():
            _rows = [r for r in rd_jsonl(g6) if r.get("world") in EVAL_WORLDS]
            for r in _rows:
                lm = (r.get("landmark") or "").strip()
                if not lm:
                    continue
                _trig = r.get("trigger") or ""
                _fr = dict(fi=r["fi"], target_visible=True, target_h="center",
                           target_dist=("very_close" if _trig == "goto_arrive" else "mid"),
                           center_obj=lm, high_obj="", low_obj="",
                           front_blocked=False, open_side="center",
                           gaze_pitch="level")
                frames.append((r.get("sid"), r.get("world"), _fr))

    pool_a = [(s, w, f) for s, w, f in frames
              if _ok(f) and f.get("target_dist") in ("mid", "far")]
    pool_b = [(s, w, f) for s, w, f in frames
              if _ok(f) and f.get("target_h") == "center"
              and f.get("target_dist") == "very_close"]
    pool_c = [(s, w, f) for s, w, f in frames
              if (f.get("center_obj") or "").strip()]
    pool_d = [(s, w, f) for s, w, f in frames
              if (f.get("high_obj") or "").strip() or (f.get("low_obj") or "").strip()]
    vq = d / "vqa_eval_g6.jsonl"
    vqa = rd_jsonl(vq) if vq.exists() else []
    pool_e = [r for r in vqa if (r.get("kind") or "") in ("where_neg", "distance")]

    def _pick(lst, n):
        return even_pick(lst, int(n)) if lst else []

    out = dict(a=_pick(pool_a, n_each), b=_pick(pool_b, n_each),
               c=_pick(pool_c, n_each), d=_pick(pool_d, n_each),
               e=_pick(pool_e, n_each * 2))
    print("[pools] Gate11: A=%d B=%d C=%d D=%d E=%d"
          % (len(out["a"]), len(out["b"]), len(out["c"]),
             len(out["d"]), len(out["e"])), flush=True)
    return out


def _g11_act(M, task_text, img_path, temp, max_new, call_idx, skill="GOTO",
             landmark="landmark"):
    task = G5.Task(skill=skill, landmark=landmark, rem_dist=None)
    sysp = G5.build_system_prompt(task, prompt_mod=M.PR,
                                  cadence_ms=400,
                                  objective_override=G5.normalize_g6_objective(task_text))
    ut = G5.user_text_for(task)
    img = M.open_img(img_path, flip=False)
    return M.act(sysp, img, user_text=ut, hist=[], temperature=temp,
                 max_new=max_new, call_idx=call_idx)


def run_gate11_g6_closed_loop(M, pools, temp, max_new):
    """G6 连续闭环与核心痛点体检（11A-11E）。空 think 模式下不判 think_nonempty。"""
    import eval_g5_gates as _self
    idx = {}
    for k in ("a", "b", "c", "d"):
        idx[k] = 0
    items = []

    def _img(sid, fi):
        try:
            rec = _G11_B1.make_record(_G11_IDX(), sid, int(fi), "FOLLOW_PATH",
                                      rem_dist=None)
            return rec["img"] if rec else ""
        except Exception:  # noqa: BLE001
            return ""

    # 11A 中远距离 GOTO 防误停
    a_items = []
    for i, (sid, world, fr) in enumerate(pools.get("a") or []):
        ip = _img(sid, fr["fi"])
        if not ip:
            continue
        obj = (fr.get("center_obj") or fr.get("left_obj") or "target").strip()
        ro = _g11_act(M, "Go to the %s." % obj, ip, temp, max_new,
                      60000 + i, "GOTO", obj)
        a_items.append(dict(sid=sid, fi=fr["fi"], world=world, pred=ro))
    a_ok = [x for x in a_items if (x["pred"] or {}).get("parsed_lenient")]
    a_w = sum(1 for x in a_ok if int((x["pred"] or {}).get("w_groups") or 0) > 0)
    items.append(dict(gate="11A", n=len(a_items), n_ok=len(a_ok),
                      w_forward_rate=pct(a_w, len(a_ok))))

    # 11B 真贴脸到达停
    b_items = []
    for i, (sid, world, fr) in enumerate(pools.get("b") or []):
        ip = _img(sid, fr["fi"])
        if not ip:
            continue
        obj = (fr.get("center_obj") or "target").strip()
        ro = _g11_act(M, "Go to the %s." % obj, ip, temp, max_new,
                      61000 + i, "GOTO", obj)
        b_items.append(dict(sid=sid, fi=fr["fi"], world=world, pred=ro))
    b_ok = [x for x in b_items if (x["pred"] or {}).get("parsed_lenient")]
    b_stop = sum(1 for x in b_ok
                 if int((x["pred"] or {}).get("w_groups") or 0) == 0)
    items.append(dict(gate="11B", n=len(b_items), n_ok=len(b_ok),
                      stop_rate=pct(b_stop, len(b_ok))))

    # 11C LOOK_AT 居中即停
    c_items = []
    for i, (sid, world, fr) in enumerate(pools.get("c") or []):
        ip = _img(sid, fr["fi"])
        if not ip:
            continue
        obj = (fr.get("center_obj") or "").strip()
        ro = _g11_act(M, "Look at the %s." % obj, ip, temp, max_new,
                      62000 + i, "LOOK_AT", obj)
        c_items.append(dict(sid=sid, fi=fr["fi"], world=world, pred=ro))
    c_ok = [x for x in c_items if (x["pred"] or {}).get("parsed_lenient")]
    c_clean = sum(1 for x in c_ok
                  if sgn((x["pred"] or {}).get("x")) == 0
                  and int((x["pred"] or {}).get("w_groups") or 0) == 0)
    items.append(dict(gate="11C", n=len(c_items), n_ok=len(c_ok),
                      clean_stop_rate=pct(c_clean, len(c_ok))))

    # 11D 垂直俯仰 Y 对齐
    d_items = []
    for i, (sid, world, fr) in enumerate(pools.get("d") or []):
        ip = _img(sid, fr["fi"])
        if not ip:
            continue
        hi = (fr.get("high_obj") or "").strip()
        low = (fr.get("low_obj") or "").strip()
        for tag, obj, want in (("high", hi, -1), ("low", low, 1)):
            if not obj:
                continue
            ro = _g11_act(M, "Look at the %s." % obj, ip, temp, max_new,
                          63000 + i * 2 + (0 if tag == "high" else 1),
                          "LOOK_AT", obj)
            d_items.append(dict(sid=sid, fi=fr["fi"], world=world,
                                tag=tag, want=want, pred=ro))
    d_ok = [x for x in d_items if (x["pred"] or {}).get("parsed_lenient")]
    up = [x for x in d_ok if x["want"] < 0]
    dn = [x for x in d_ok if x["want"] > 0]
    up_ok = sum(1 for x in up if sgn((x["pred"] or {}).get("y")) < 0)
    dn_ok = sum(1 for x in dn if sgn((x["pred"] or {}).get("y")) > 0)
    items.append(dict(gate="11D", n=len(d_items), n_ok=len(d_ok),
                      up_acc=pct(up_ok, len(up)), down_acc=pct(dn_ok, len(dn)),
                      n_up=len(up), n_down=len(dn)))

    # 11E VQA 拒答 + 距离
    e_items = []
    for i, r in enumerate(pools.get("e") or []):
        ip = r.get("img") or ""
        if not ip:
            continue
        cur = M.open_img(ip, flip=False)
        res = M.vqa(r["q"], cur, max_new=120)
        e_items.append(dict(kind=r.get("kind"), q=r["q"], gold=r["a"],
                            pred=(res.get("answer") or "")))
    negs = [x for x in e_items if x["kind"] == "where_neg"]
    dists = [x for x in e_items if x["kind"] == "distance"]
    neg_ok = sum(1 for x in negs
                 if "not visible" in (x["pred"] or "").lower())
    def _dist_tier(txt):
        """把一段文本映射到唯一档位；按最长关键词优先，避免 close 命中 very close。"""
        t = (txt or "").lower()
        if "not visible" in t:
            return "none"
        if "very close" in t:
            return "very_close"
        if "medium" in t:
            return "mid"
        if "far" in t:
            return "far"
        if "close" in t:
            return "close"
        return ""

    dist_ok = 0
    for x in dists:
        gp = _dist_tier(x["gold"])
        pp = _dist_tier(x["pred"])
        if gp and pp and gp == pp:
            dist_ok += 1
    items.append(dict(gate="11E", n=len(e_items),
                      where_neg_refusal=pct(neg_ok, len(negs)),
                      distance_acc=pct(dist_ok, len(dists)),
                      n_neg=len(negs), n_dist=len(dists)))

    summary = dict(
        gate11a_mid_far_w_rate=items[0]["w_forward_rate"],
        gate11b_very_close_stop_rate=items[1]["stop_rate"],
        gate11c_lookat_clean_stop=items[2]["clean_stop_rate"],
        gate11d_up_acc=items[3]["up_acc"],
        gate11d_down_acc=items[3]["down_acc"],
        gate11e_where_neg_refusal=items[4]["where_neg_refusal"],
        gate11e_distance_acc=items[4]["distance_acc"],
        n=dict(a=items[0]["n"], b=items[1]["n"], c=items[2]["n"],
               d=items[3]["n"], e=items[4]["n"]),
        think_mode="empty",
    )
    return dict(summary=summary, items=items)


# ---------------------------------------------------------------- 分片合并（纯 CPU）
def merge_reports(paths, out_path):
    """把多个分片报告合并成一份完整报告（不加载模型、不碰 GPU）。"""
    shards = []
    for p in paths:
        pp = Path(p)
        if not pp.exists():
            raise SystemExit("分片报告不存在: %s" % pp)
        shards.append((str(pp), json.loads(pp.read_text(encoding="utf-8"))))
    if not shards:
        raise SystemExit("--merge 未给任何分片")

    base = shards[0][1]
    meta = dict(base.get("meta") or {})
    temps_seen = set(meta.get("temps") or [])
    models = {}
    for _path, rep in shards:
        for t in (rep.get("meta") or {}).get("temps") or []:
            temps_seen.add(t)
        for mname, mres in (rep.get("models") or {}).items():
            dst = models.setdefault(mname, dict(
                lora=mres.get("lora"), action_temps={}, gate3_vqa=None))
            if mres.get("lora") and not dst.get("lora"):
                dst["lora"] = mres["lora"]
            g3 = mres.get("gate3_vqa")
            if g3 and not dst.get("gate3_vqa"):
                dst["gate3_vqa"] = g3
            for tk, tdata in (mres.get("action_temps") or {}).items():
                if tk not in dst["action_temps"]:
                    dst["action_temps"][tk] = tdata
                elif isinstance(tdata, dict):
                    for _gk in ("gate5", "gate6", "gate7", "gate8", "gate9", "gate10"):
                        if _gk in tdata:
                            dst["action_temps"][tk].setdefault(_gk, tdata[_gk])

    meta["temps"] = sorted(temps_seen, key=lambda s: float(str(s).split("=")[-1]))
    meta["merged_shards"] = [s[0] for s in shards]
    meta["merged_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out = dict(meta=meta, models=models)
    wr_json(out_path, out)
    print("[merge] %d 个分片 -> %s" % (len(shards), out_path), flush=True)
    for mname, mres in models.items():
        print("[merge]   %-6s gate3=%s action_temps=%s"
              % (mname, "yes" if mres.get("gate3_vqa") else "no",
                 sorted(mres["action_temps"])), flush=True)
    return out


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_DEFAULT)
    ap.add_argument("--lora", default=str(LORA_DEFAULT))
    ap.add_argument("--dataset-dir", default=str(DATASET))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--models", default="g5,base", help="逗号分隔：g5,base")
    ap.add_argument("--temps", default="0.0,1.0")
    ap.add_argument("--device", default="auto", help="auto = 有 N 卡用 cuda，否则 xpu")
    ap.add_argument("--backend", default="pytorch", choices=["pytorch", "inferzero"])
    ap.add_argument("--server-url", default="http://127.0.0.1:18100/v1")
    ap.add_argument("--image-format", default="png")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--model-tag", default="")
    ap.add_argument("--n-1a-goto", type=int, default=16)
    ap.add_argument("--n-1a-follow", type=int, default=14)
    ap.add_argument("--n-1b", type=int, default=40)
    ap.add_argument("--n-2a", type=int, default=20)
    ap.add_argument("--n-2b", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cadence-ms", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-vqa", action="store_true")
    ap.add_argument("--only-vqa", action="store_true")
    ap.add_argument("--eval-jsonl", default="")
    ap.add_argument("--skip-gate5", action="store_true")
    ap.add_argument("--skip-gate6", action="store_true")
    ap.add_argument("--skip-gate7", action="store_true")
    ap.add_argument("--skip-gate8", action="store_true")
    ap.add_argument("--skip-gate9", action="store_true")
    ap.add_argument("--skip-gate10", action="store_true")
    ap.add_argument("--include-gate11", action="store_true",
                    help="强制运行门 11（G6 连续闭环体检）")
    ap.add_argument("--storyboards-dir", default="",
                    help="G6 故事板目录（默认与 dataset-dir 相同）")
    ap.add_argument("--skip-gate11", action="store_true",
                    help="跳过门 11")
    ap.add_argument("--merge", default="")
    a = ap.parse_args(argv)

    if a.merge:
        shards = [x.strip() for x in a.merge.split(",") if x.strip()]
        print("[merge] 分片: %s" % shards, flush=True)
        merged = merge_reports(shards, a.out)
        print_scorecard(merged)
        print("[done] merged report -> %s" % a.out, flush=True)
        return

    if a.skip_vqa and a.only_vqa:
        raise SystemExit("--skip-vqa 与 --only-vqa 不能同时给")

    pools = build_eval_pools(
        a.dataset_dir,
        n_1a_goto=a.n_1a_goto, n_1a_follow=a.n_1a_follow,
        n_1b=a.n_1b, n_2a=a.n_2a, n_2b=a.n_2b,
        eval_jsonl=a.eval_jsonl,
        storyboards_dir=a.storyboards_dir,
    )
    act, pr, pol = load_official_all()

    vqa_nav = [r for r in pools["gate3"] if r["kind"] == "navigation"]
    gold_nav_ok = sum(1 for r in vqa_nav if extract_vqa_side(r["a"]) == r["open_side"])
    gold_all_ok = sum(1 for r in pools["gate3"] if extract_vqa_side(r["a"]) == r["open_side"])
    print("[pools] 1A=%d  1B=%d  2A=%d  2B=%d  3_VQA=%d  eval_worlds=%s"
          % (len(pools["gate1a"]), len(pools["gate1b"]), len(pools["gate2a"]),
             len(pools["gate2b"]), len(pools["gate3"]), sorted(EVAL_WORLDS)), flush=True)
    print("[vqa-parser] gold sanity: nav=%d/%d (%.1f%%)  all=%d/%d (%.1f%%)"
          % (gold_nav_ok, len(vqa_nav), 100.0 * gold_nav_ok / max(1, len(vqa_nav)),
             gold_all_ok, len(pools["gate3"]),
             100.0 * gold_all_ok / max(1, len(pools["gate3"]))), flush=True)

    g5p = pools.get("gate5") or []
    n_up = sum(1 for x in g5p if x["gt_y5"] < 0)
    print("[pools] 6_LOOKAT=%d" % len(pools.get("gate6") or []), flush=True)
    _g11p = pools.get("gate11") or {}
    print("[pools] 11_G6: A=%d B=%d C=%d D=%d E=%d"
          % (len(_g11p.get("a") or []), len(_g11p.get("b") or []),
             len(_g11p.get("c") or []), len(_g11p.get("d") or []),
             len(_g11p.get("e") or [])), flush=True)
    print("[pools] 9_DUAL=%d  10_AUTOSTOP=%d"
          % (len(pools.get("gate9") or []), len(pools.get("gate10") or [])), flush=True)
    print("[pools] 5_PITCH=%d (UP=%d, DN=%d)" % (len(g5p), n_up, len(g5p) - n_up),
          flush=True)

    g7p = build_gate7_pool(pools["gate1a"], n=16) if not a.skip_gate7 else []
    g8 = (None, None, None)
    if not a.skip_gate8:
        try:
            _ev_rows = rd_jsonl(Path(a.eval_jsonl) if a.eval_jsonl else
                                (Path(a.dataset_dir) / "g5_eval_v7_clean.jsonl"))
        except Exception:  # noqa: BLE001
            _ev_rows = []
        if _ev_rows:
            g8 = build_gate8_pools(_ev_rows, a.dataset_dir)

    if a.dry_run:
        print("[dry-run] 7_ANTICOPY=%d  8_COND(trigger=%s routine=%s blocked=%s)  "
              "9_DUAL=%d  10_AUTOSTOP=%d  cadence=%dms"
              % (len(g7p), len(g8[0] or []), len(g8[1] or []), len(g8[2] or []),
                 len(pools.get("gate9") or []), len(pools.get("gate10") or []),
                 a.cadence_ms), flush=True)
        print("[dry-run] OK", flush=True)
        return

    model_list = [m.strip() for m in a.models.split(",") if m.strip()]
    temps = [float(t.strip()) for t in a.temps.split(",") if t.strip()]
    report = dict(
        meta=dict(base=str(a.base), lora=str(a.lora), device=a.device,
                  backend=a.backend, temps=temps, models=model_list, seed=a.seed,
                  cadence_ms=a.cadence_ms, eval_worlds=sorted(EVAL_WORLDS),
                  pool_sizes={k: len(v) for k, v in pools.items()},
                  eval_jsonl=(a.eval_jsonl or ""),
                  started=time.strftime("%Y-%m-%dT%H:%M:%S")),
        models={},
    )

    for mname in model_list:
        lora_p = None
        if mname == "g5":
            if a.backend != "inferzero" and not Path(a.lora).exists():
                raise SystemExit("G5 LoRA 路径不存在: %s" % a.lora)
            lora_p = a.lora if Path(a.lora).exists() else None
        elif mname != "base":
            raise SystemExit("未知模型名: %s" % mname)

        if a.backend == "inferzero":
            M = InferZeroEvalModel(
                a.server_url, model_path=a.base, seed=a.seed,
                image_format=a.image_format, jpeg_quality=a.jpeg_quality,
                model_tag=a.model_tag, cadence_ms=a.cadence_ms,
            )
        else:
            M = EvalModel(a.base, lora_p, device=a.device, seed=a.seed,
                          cadence_ms=a.cadence_ms)
        mres = dict(lora=str(lora_p) if lora_p else None,
                    action_temps={}, gate3_vqa=None)
        report["models"][mname] = mres

        if a.skip_vqa:
            print(f"\n=== [{mname}] Gate 3: VQA SKIPPED ===", flush=True)
        else:
            print(f"\n=== [{mname}] Gate 3: VQA ({len(pools['gate3'])}) ===", flush=True)
            g3 = run_gate3_vqa(M, pools["gate3"])
            if pools.get("gate3_general"):
                print(f"\n=== [{mname}] Gate 3-Gen: Spatial VQA ({len(pools['gate3_general'])}) ===", flush=True)
                g3g = run_gate3_general_vqa(M, pools["gate3_general"])
                g3["general_vqa"] = g3g
                gs = g3g["summary"]
                g3["summary"]["walkable_parrot_rate"] = gs.get("walkable_parrot_rate")
                g3["summary"]["general_where_acc"] = gs.get("where_acc")
                g3["summary"]["general_where_neg_acc"] = gs.get("where_neg_acc")
                g3["summary"]["general_blocked_acc"] = gs.get("blocked_acc")
                g3["summary"]["general_scene_f1"] = gs.get("scene_f1")
            mres["gate3_vqa"] = g3
            wr_json(a.out, report)

        for temp in ([] if a.only_vqa else temps):
            tk = f"T={temp:.1f}"
            print(f"\n=== [{mname}] Action Gates @ {tk} ===", flush=True)
            g1a = run_gate1a(M, pools["gate1a"], temp, a.max_new)
            g1b = run_gate1b(M, pools["gate1b"], temp, a.max_new)
            g2a = run_gate2a(M, pools["gate2a"], temp, a.max_new)
            g2b = run_gate2b(M, pools["gate2b"], temp, a.max_new)
            rec = dict(gate1a=g1a, gate1b=g1b, gate2a=g2a, gate2b=g2b)

            if not a.skip_gate5 and pools.get("gate5"):
                print(f"\n=== [{mname}] Gate 5: PITCH @ {tk} ===", flush=True)
                g5r = run_gate5_pitch(M, pools["gate5"], temp, a.max_new)
                g5r = add_gate5_level_stability(g5r, g1a, g2b)
                rec["gate5"] = g5r

            if not a.skip_gate6 and pools.get("gate6"):
                print(f"\n=== [{mname}] Gate 6: LOOKAT @ {tk} ===", flush=True)
                rec["gate6"] = run_gate6_lookat(M, pools["gate6"], g1a, temp, a.max_new)

            if not a.skip_gate7 and g7p:
                print(f"\n=== [{mname}] Gate 7: ANTICOPY @ {tk} ===", flush=True)
                rec["gate7"] = run_gate7_anticopy(M, g7p, temp, a.max_new)

            if not a.skip_gate8 and g8[0]:
                print(f"\n=== [{mname}] Gate 8: COND @ {tk} ===", flush=True)
                rec["gate8"] = run_gate8_cond_think_and_blocked(
                    M, g8[0], g8[1], g8[2], temp, a.max_new)

            if not a.skip_gate9 and pools.get("gate9"):
                print(f"\n=== [{mname}] Gate 9: DUAL-TARGET @ {tk} ===", flush=True)
                rec["gate9"] = run_gate9_dual_target(M, pools["gate9"], temp, a.max_new)

            _g11 = pools.get("gate11") or {}
            _g11_auto = any(_g11.get(k) for k in ("a", "b", "c", "d", "e"))
            if (not a.skip_gate11) and (_g11_auto or a.include_gate11):
                print(f"\n=== [{mname}] Gate 11: G6 CLOSED-LOOP @ {tk} ===", flush=True)
                rec["gate11"] = run_gate11_g6_closed_loop(M, _g11, temp, a.max_new)

            if not a.skip_gate10 and pools.get("gate10"):
                print(f"\n=== [{mname}] Gate 10: AUTOSTOP @ {tk} ===", flush=True)
                rec["gate10"] = run_gate10_autostop(M, pools["gate10"], temp, a.max_new)

            rec["gate4"] = summarize_gate4(
                g1a, g1b, g2a, g2b,
                gate5=rec.get("gate5"), gate6=rec.get("gate6"),
                gate7=rec.get("gate7"), gate8=rec.get("gate8"),
                gate9=rec.get("gate9"), gate10=rec.get("gate10"),
            )
            mres["action_temps"][tk] = rec
            wr_json(a.out, report)

        M.close()

    report["meta"]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    wr_json(a.out, report)
    print_scorecard(report)
    print("[done] report -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()
