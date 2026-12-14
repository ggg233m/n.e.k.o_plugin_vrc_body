# -*- coding: utf-8 -*-
r"""GameScaling-0.8B-S3 Force-Think 补测（选项 A，2026-12-10）。

上一轮发现：官方 checkpoint 在 greedy(do_sample=False) 下塌缩为
「立即闭合 think + 全 0 动作」；在官方默认 T=1.0 下才会真的思考、才会出键位。
本脚本把「思考」从"运气"变成"受控变量"：用 LogitsProcessor 在前 N 个新 token
里禁止闭合 think 标签，逼模型先写完思考再给动作，然后让它自然闭合。

**不改动任何主训练/部署代码**（sft_train / sft_corpus / action_text /
policy_goto_runtime 都不 import、不修改）；只复用上一轮探针里的公共件。

协议（与上一轮完全一致，官方原生）：
  * system prompt = 官方 build_system_prompt()，六段字面骨架逐字不动，
    目标只写进 Game Rules 段的 ## Current Objective；
  * user 轮只有官方常量 "current game screen" + 图，无任何 [self] 遥测卡片；
  * 预填 think 开标签，continue_final_message=True / add_generation_prompt=False，
    stop=[action_end]，skip_special_tokens=False；
  * 采样 = 官方默认 T=1.0, top_p=1.0, top_k=0, do_sample=True；
  * 解析 = 官方 parse_action() / split_reasoning()，strict 与 lenient 都记。

Force-Think 的实现（tokenizer 实测，不是猜的）：
  think 闭合标签 -> [248069]   **单 token**
  think 开标签   -> [248068]   单 token
  所以「禁止闭合」= 在这一个 id 上打 -inf，不需要处理多 token 拼写；
  禁掉它同时也就禁掉了「空换行直接闭合」这条捷径。

用法::

    .venv_xpu\Scripts\python.exe research\tools\probe_gs_force_think.py
    .venv_xpu\Scripts\python.exe research\tools\probe_gs_force_think.py --stages smoke
    .venv_xpu\Scripts\python.exe research\tools\probe_gs_force_think.py --shard 0/2 --out .tmp\gs_native_probe\optA_shard0.json
    .venv_xpu\Scripts\python.exe research\tools\probe_gs_force_think.py --merge ".tmp\gs_native_probe\optA_shard*.json" --out .tmp\gs_native_probe\results_optA.json

输出：.tmp/gs_native_probe/results_optA.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).resolve().parent / "probe_gs_native_vrc.py"
OUT_DEFAULT = ROOT / ".tmp" / "gs_native_probe" / "results_optA.json"

THINK_CLOSE_ID = 248069          # think 闭合标签单 token（实测）
IM_START_ID = 248045             # <|im_start|>
IM_END_ID = 248046               # <|im_end|>
EOS_ID = 248044                  # <|endoftext|>
# 强制思考窗口内一并禁掉的"结构逃逸"token
ESCAPE_IDS = (THINK_CLOSE_ID, IM_START_ID, IM_END_ID, EOS_ID)
MIN_THINK_TOKENS = 16


def load_probe():
    """把上一轮的探针当模块加载，复用官方加载器 / prompt / 数据集件。"""
    spec = importlib.util.spec_from_file_location("gsn", PROBE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gsn"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------- 指标小工具
def sgn(v):
    return 0 if v == 0 else (1 if v > 0 else -1)


def pct(a, b):
    return (100.0 * a / b) if b else float("nan")


LEFT_WORDS = ("left", "leftwards", "port", "counterclockwise", "anti-clockwise")
RIGHT_WORDS = ("right", "rightwards", "starboard", "clockwise")


def direction_counts(text):
    t = (text or "").lower()
    # 去掉 "right now" / "right in front" / "right ahead" 这类非方位用法
    t = re.sub(r"\bright (now|in front|ahead|there|next|after|before|at|behind|side of the)\b", " ", t)
    lc = sum(len(re.findall(r"\b%s\b" % w, t)) for w in LEFT_WORDS)
    rc = sum(len(re.findall(r"\b%s\b" % w, t)) for w in RIGHT_WORDS)
    return lc, rc


def dir_polarity(text):
    """<0 偏左，>0 偏右，0 没有方位词或左右均衡。"""
    lc, rc = direction_counts(text)
    if lc == rc:
        return 0
    return 1 if rc > lc else -1


def mention_landmark(text, landmark):
    """think 里是否提到目标地标（整串命中 / 末词命中 两档）。"""
    t = (text or "").lower()
    lm = (landmark or "").strip().lower()
    if not lm:
        return "none"
    if lm in t:
        return "exact"
    head = lm.split()[-1]
    if len(head) >= 4 and re.search(r"\b%s" % re.escape(head), t):
        return "head"
    return "none"


def stats(vals):
    if not vals:
        return dict(n=0)
    a = np.asarray(vals, float)
    return dict(n=int(len(a)), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)), mean=float(a.mean()),
                abs_median=float(np.median(np.abs(a))),
                abs_p90=float(np.percentile(np.abs(a), 90)),
                min=float(a.min()), max=float(a.max()))


# --------------------------------------------------------------- 带 Force-Think 的 Runner
class ForceThinkRunner:
    def __init__(self, args, probe):
        import torch
        from transformers import (AutoProcessor, AutoModelForImageTextToText,
                                  StoppingCriteria, StoppingCriteriaList)
        from transformers import LogitsProcessorList

        from PIL import Image

        self.torch = torch
        self.Image = Image
        self.LP = LogitsProcessorList
        self.P = probe
        self.ACT, self.PR, self.POL = probe.load_official(probe.EX_DIR)
        self.cfg = self.POL.PolicyConfig(max_tokens=args.max_new, temperature=1.0,
                                         reasoning=True, history_len=5)

        print("[load] %s ..." % args.model, flush=True)
        t0 = time.time()
        self.proc = AutoProcessor.from_pretrained(args.model)
        self.tok = self.proc.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="eager")
        self.model.to(args.device)
        self.model.eval()
        self.stop_ids = self.tok.encode(self.ACT.ACTION_END, add_special_tokens=False)
        close_ids = self.tok.encode("</think>", add_special_tokens=False)
        assert close_ids == [THINK_CLOSE_ID], "close tag is not single token: %s" % close_ids
        print("[load] %.1fs  action_end=%s  think_close=%s"
              % (time.time() - t0, self.stop_ids, close_ids), flush=True)

        _RC, _ids = StoppingCriteria, self.stop_ids

        class StopEnd(_RC):
            def __call__(s, ids, scores, **kw):
                return bool(_ids) and ids[0][-len(_ids):].tolist() == _ids

        self._stop = StoppingCriteriaList([StopEnd()])

    class _BanClose:
        """前 min_tokens 个新 token 内禁止"提前收尾"。

        只禁 think 闭合标签不够：实测模型会改用 chat 模板逃逸，直接吐
        "<|im_start|>assistant\n<think>\n\n" 循环，把动作挤到最后（smoke 第 2 帧就是这样，
        think_tokens=0）。所以窗口内同时禁掉这几个"结构逃逸"token：
          </think>     248069
          <|im_start|> 248045
          <|im_end|>   248046
          <|endoftext|> 248044
        """

        def __init__(self, prompt_len, ban_ids, min_tokens):
            self.prompt_len, self.ban_ids, self.min_tokens = prompt_len, list(ban_ids), min_tokens

        def __call__(self, input_ids, scores):
            if input_ids.shape[1] - self.prompt_len < self.min_tokens:
                scores[:, self.ban_ids] = -float("inf")
            return scores

    def image(self, path_or_pil, size=None):
        if isinstance(path_or_pil, str):
            img = self.Image.open(path_or_pil).convert("RGB")
        else:
            img = path_or_pil
        if size is not None and img.size != tuple(size):
            img = img.resize(tuple(size), self.Image.BILINEAR)
        return img

    def run(self, system, cur_img, history=None, *, temperature=1.0,
            force_think=True, min_think=MIN_THINK_TOKENS):
        hist = history or []
        msgs = [{"role": "system", "content": system}]
        imgs = []
        for img, act_text in hist:
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": self.PR.USER_TURN_TEXT}, {"type": "image"}]})
            msgs.append(self.POL.assistant_turn(act_text, ""))
            imgs.append(img)
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": self.PR.USER_TURN_TEXT}, {"type": "image"}]})
        msgs.append({"role": "assistant", "content": self.cfg.prefill})
        imgs.append(cur_img)

        pre = self.proc.apply_chat_template(msgs, tokenize=False,
                                            continue_final_message=True,
                                            add_generation_prompt=False)
        enc = self.proc(text=[pre], images=imgs, return_tensors="pt")
        enc = {k: (v.to(self.model.device) if hasattr(v, "to") else v) for k, v in enc.items()}
        n_in = int(enc["input_ids"].shape[1])

        kw = dict(max_new_tokens=self.cfg.max_tokens, do_sample=(temperature > 0),
                  pad_token_id=self.tok.pad_token_id,
                  stopping_criteria=self._stop)
        if temperature > 0:
            kw.update(temperature=float(temperature), top_p=1.0, top_k=0)
        if force_think:
            kw["logits_processor"] = self.LP(
                [self._BanClose(n_in, ESCAPE_IDS, int(min_think))])

        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(**enc, **kw)
        dt = (time.perf_counter() - t0) * 1000.0
        ids = out[0][n_in:]
        gen = self.tok.decode(ids, skip_special_tokens=False)
        _ids = self.stop_ids
        hit_end = bool(_ids) and ids[-len(_ids):].tolist() == _ids
        hit_eos = ids.numel() and int(ids[-1]) == int(self.tok.eos_token_id)
        finish = "stop" if (hit_end or hit_eos) else "length"
        text = self.POL.finalize(gen, finish, self.cfg)
        strict = self.ACT.parse_action(text, lenient=False)
        lenient = self.ACT.parse_action(text, lenient=True)
        reasoning, tail, closed = self.ACT.split_reasoning(text)
        act = strict if strict.parsed else lenient
        return dict(
            raw=gen, text=text, finish=finish, closed=bool(closed),
            reasoning=reasoning, tail=tail,
            think_chars=len(reasoning or ""),
            think_tokens=int(len(self.tok.encode(reasoning, add_special_tokens=False))) if reasoning else 0,
            parsed_strict=bool(strict.parsed), parsed_lenient=bool(lenient.parsed),
            x=float(act.mouse[0]), y=float(act.mouse[1]), z=float(act.mouse[2]),
            steps=act.steps, w_groups=int(sum(1 for g in act.steps if g)),
            n_new=int(ids.shape[0]), latency_ms=dt, prompt_tokens=n_in,
            hit_cap=(finish == "length"),
        )


# --------------------------------------------------------------- 汇总
def _get(item, key):
    """支持 "left.res" 这种点路径，避免元组嵌套写死。"""
    cur = item
    for part in key.split("."):
        cur = cur[part]
    return cur


def summary_actions(items, key="res"):
    res = [_get(i, key) for i in items]
    ok_l = [r for r in res if r["parsed_lenient"]]
    ok_s = [r for r in res if r["parsed_strict"]]
    think = [r for r in res if (r["reasoning"] or "").strip()]
    out = dict(
        n=len(res),
        parse_strict=dict(k=len(ok_s), pct=pct(len(ok_s), len(res))),
        parse_lenient=dict(k=len(ok_l), pct=pct(len(ok_l), len(res))),
        think_nonempty=dict(k=len(think), pct=pct(len(think), len(res))),
        think_chars=stats([r["think_chars"] for r in think]),
        think_tokens=stats([r["think_tokens"] for r in think]),
        hit_cap=dict(k=sum(1 for r in res if r["hit_cap"]),
                     pct=pct(sum(1 for r in res if r["hit_cap"]), len(res))),
        latency_ms=stats([r["latency_ms"] for r in res]),
    )
    xs = [r["x"] for r in ok_l]
    out["x_dist"] = stats(xs)
    out["nonzero_rate"] = pct(sum(1 for v in xs if v != 0), len(xs)) if xs else float("nan")
    out["w_present_rate"] = pct(sum(1 for r in ok_l if r["w_groups"] > 0), len(ok_l)) if ok_l else float("nan")
    out["w_groups_mean"] = float(np.mean([r["w_groups"] for r in ok_l])) if ok_l else float("nan")
    L = [i for i in items if i.get("true_x", 0) < 0 and _get(i, key)["parsed_lenient"]]
    R = [i for i in items if i.get("true_x", 0) > 0 and _get(i, key)["parsed_lenient"]]
    acL = pct(sum(1 for i in L if sgn(_get(i, key)["x"]) < 0), len(L)) if L else float("nan")
    acR = pct(sum(1 for i in R if sgn(_get(i, key)["x"]) > 0), len(R)) if R else float("nan")
    out["acc_left"], out["acc_right"] = acL, acR
    out["n_left"], out["n_right"] = len(L), len(R)
    out["sign_acc"] = (pct(sum(1 for i in items if _get(i, key)["parsed_lenient"]
                              and sgn(_get(i, key)["x"]) == sgn(i["true_x"])), len(ok_l))
                       if ok_l else float("nan"))
    out["balanced_acc"] = ((acL + acR) / 2.0) if (L and R) else float("nan")
    out["wrong_side"] = (pct(sum(1 for i in items if _get(i, key)["parsed_lenient"]
                                and sgn(_get(i, key)["x"]) == -sgn(i["true_x"])), len(ok_l))
                         if ok_l else float("nan"))
    mh = [mention_landmark(r["reasoning"], i.get("landmark")) for i, r in zip(items, res)]
    out["landmark_mention"] = dict(
        exact=pct(sum(1 for m in mh if m == "exact"), len(mh)),
        any=pct(sum(1 for m in mh if m in ("exact", "head")), len(mh)))
    out["think_dir_present"] = pct(sum(1 for r in res if dir_polarity(r["reasoning"]) != 0), len(res))
    return out


def build_e2_summary(items):
    both = [i for i in items if i["orig"]["res"]["parsed_lenient"]
            and i["mirror"]["res"]["parsed_lenient"]]
    return dict(
        mirror=summary_actions(items, "mirror.res"), n_paired=len(both),
        action_flip_rate=pct(sum(1 for i in both if sgn(i["orig"]["res"]["x"]) != 0
                                 and sgn(i["mirror"]["res"]["x"]) != 0
                                 and sgn(i["orig"]["res"]["x"]) == -sgn(i["mirror"]["res"]["x"])),
                             len(both)),
        action_same_rate=pct(sum(1 for i in both if sgn(i["orig"]["res"]["x"]) != 0
                                and sgn(i["orig"]["res"]["x"]) == sgn(i["mirror"]["res"]["x"])),
                            len(both)),
        think_dir_flip_rate=pct(sum(1 for i in items if i["dir_orig"]["pol"] != 0
                                    and i["dir_mirror"]["pol"] != 0
                                    and i["dir_orig"]["pol"] == -i["dir_mirror"]["pol"]), len(items)),
        think_dir_same_rate=pct(sum(1 for i in items if i["dir_orig"]["pol"] != 0
                                    and i["dir_orig"]["pol"] == i["dir_mirror"]["pol"]), len(items)),
        think_dir_present=pct(sum(1 for i in items if i["dir_orig"]["pol"] != 0), len(items)),
        landmark_mention_orig=summary_actions(items, "orig.res")["landmark_mention"],
        landmark_mention_mirror=summary_actions(items, "mirror.res")["landmark_mention"],
    )


def build_e3_summary(items):
    ok_l = [i for i in items if i["left"]["res"]["parsed_lenient"]]
    ok_r = [i for i in items if i["right"]["res"]["parsed_lenient"]]
    both = [i for i in items if i["left"]["res"]["parsed_lenient"]
            and i["right"]["res"]["parsed_lenient"]]
    return dict(
        n=len(items), n_paired=len(both),
        left_parse=pct(len(ok_l), len(items)), right_parse=pct(len(ok_r), len(items)),
        left_neg=pct(sum(1 for i in ok_l if i["left"]["res"]["x"] < 0), len(ok_l)),
        right_pos=pct(sum(1 for i in ok_r if i["right"]["res"]["x"] > 0), len(ok_r)),
        both_ok=pct(sum(1 for i in both if i["left"]["res"]["x"] < 0
                       and i["right"]["res"]["x"] > 0), len(both)),
        action_flip=pct(sum(1 for i in both if sgn(i["left"]["res"]["x"]) != 0
                            and sgn(i["right"]["res"]["x"]) != 0
                            and sgn(i["left"]["res"]["x"]) == -sgn(i["right"]["res"]["x"])),
                        len(both)),
        think_dir_flip=pct(sum(1 for i in items if i["dir_left"] != 0
                               and i["dir_right"] != 0
                               and i["dir_left"] == -i["dir_right"]), len(items)),
        think_dir_left_is_left=pct(sum(1 for i in items if i["dir_left"] < 0),
                                   max(1, sum(1 for i in items if i["dir_left"] != 0))),
        think_dir_right_is_right=pct(sum(1 for i in items if i["dir_right"] > 0),
                                     max(1, sum(1 for i in items if i["dir_right"] != 0))),
        w_left_mean=float(np.mean([i["left"]["res"]["w_groups"] for i in both])) if both else float("nan"),
        w_right_mean=float(np.mean([i["right"]["res"]["w_groups"] for i in both])) if both else float("nan"),
        landmark_left=summary_actions(items, "left.res")["landmark_mention"],
        landmark_right=summary_actions(items, "right.res")["landmark_mention"],
    )


def build_dt1_summary(items):
    hi_items = [dict(sid=i["sid"], i0=i["i0"], landmark=i["landmark"],
                     true_x=i["true_x"], res=i["hi"]["res"])
                for i in items if i.get("hi")]
    sD = dict(n=len(items), n_hi=len(hi_items),
              lo=summary_actions(items, "lo.res"),
              match_diff_mean=(float(np.mean([i["hi"]["match_diff"] for i in items if i.get("hi")]))
                               if hi_items else None))
    if hi_items:
        sD["hi"] = summary_actions(hi_items, "res")
        both = [i for i in items if i.get("hi") and i["lo"]["res"]["parsed_lenient"]
                and i["hi"]["res"]["parsed_lenient"]]
        sD["n_paired"] = len(both)
        sD["sign_agree"] = (pct(sum(1 for i in both
                                    if sgn(i["lo"]["res"]["x"]) == sgn(i["hi"]["res"]["x"])),
                                len(both)) if both else float("nan"))
        sD["absx_lo"] = float(np.median([abs(i["lo"]["res"]["x"]) for i in both])) if both else float("nan")
        sD["absx_hi"] = float(np.median([abs(i["hi"]["res"]["x"]) for i in both])) if both else float("nan")
    return sD


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--stages", default="smoke,E1,E2,E3,DT1")
    ap.add_argument("--frames-e1", type=int, default=15)
    ap.add_argument("--frames-e3", type=int, default=10)
    ap.add_argument("--frames-d", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--min-think", type=int, default=MIN_THINK_TOKENS)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--img-size-d", default="854x480")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--merge", default="")
    a = ap.parse_args(argv)

    if a.stages == "all":
        a.stages = "smoke,E1,E2,E3,DT1"
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if a.merge:
        paths = sorted(Path().glob(a.merge))
        if not paths:
            raise SystemExit("no shard matched: %s" % a.merge)
        parts = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        res = dict(meta=dict(shards=[p.name for p in paths], n_shards=len(parts),
                             merged_at=time.strftime("%Y-%m-%dT%H:%M:%S")))
        res["meta"].update(parts[0].get("meta", {}))
        res["meta"]["n_shards"] = len(parts)
        if any("smoke" in p for p in parts):
            res["smoke"] = next(p["smoke"] for p in parts if "smoke" in p)
        e1 = []
        for p in parts:
            e1 += (p.get("E1") or {}).get("items", [])
        if e1:
            seen, uniq = set(), []
            for it in e1:
                k = (it["sid"], it["i0"])
                if k in seen:
                    continue
                seen.add(k)
                uniq.append(it)
            uniq.sort(key=lambda t: (t["sid"], t["i0"]))
            res["E1"] = dict(items=uniq, summary=summary_actions(uniq, "orig.res"))
            res["E2"] = dict(items=uniq, summary=build_e2_summary(uniq))
        for st, fn in (("E3", build_e3_summary), ("DT1", build_dt1_summary)):
            items = []
            for p in parts:
                items += (p.get(st) or {}).get("items", [])
            if not items:
                continue
            seen, uniq = set(), []
            for it in items:
                k = (it["sid"], it["i0"])
                if k in seen:
                    continue
                seen.add(k)
                uniq.append(it)
            uniq.sort(key=lambda t: (t["sid"], t["i0"]))
            res[st] = dict(items=uniq, summary=fn(uniq))
        res["meta"]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[merge] %d shards -> %s" % (len(parts), out_path), flush=True)
        return

    k, n = [int(v) for v in a.shard.split("/")]
    n = max(1, n)

    def shard_of(items):
        return [x for i, x in enumerate(items) if i % n == k]

    P = load_probe()

    print("[data] clause pack ...", flush=True)
    per_sid, ev = P.load_pack_frames()
    onsets = P.find_onsets(per_sid)
    left = [r for r in onsets if r["x"] < 0]
    right = [r for r in onsets if r["x"] > 0]
    pick_all = P.even_pick(left, a.frames_e1) + P.even_pick(right, a.frames_e1)
    pick_all.sort(key=lambda r: (r["sid"], r["i0"]))
    e12 = P.even_pick(pick_all, a.frames_e1)
    e3f = P.even_pick(pick_all, a.frames_e1)[:a.frames_e3]
    dfr = P.even_pick(pick_all, a.frames_d)
    print("[data] onset=%d  E1/E2=%d  E3=%d  DT1=%d"
          % (len(onsets), len(e12), len(e3f), len(dfr)), flush=True)

    res = dict(meta=dict(
        model=a.model, device=a.device, dtype="bfloat16", attn="eager",
        protocol="GameScaling official + Force-Think (LogitsProcessor bans think-close)",
        temperature=a.temp, max_new_tokens=a.max_new, min_think_tokens=a.min_think,
        think_close_id=THINK_CLOSE_ID, telemetry_card="absent",
        n_onset_total=len(onsets), n_eval_frames=len(ev),
        shard="%d/%d" % (k, n), stages=stages,
        started=time.strftime("%Y-%m-%dT%H:%M:%S")))

    R = ForceThinkRunner(a, P)
    ACT = R.ACT

    if "smoke" in stages:
        print("[smoke] 2 frames ...", flush=True)
        rows = []
        for f in e12[:2]:
            system = P.build_system(R.PR, P.obj_goto(f["landmark"]))
            r = R.run(system, R.image(f["img"]), temperature=a.temp, min_think=a.min_think)
            rows.append(dict(landmark=f["landmark"], true_x=f["x"], res=r))
            print("  smoke lm=%-14s think_tok=%-3d strict=%-5s X=%+8.0f finish=%s"
                  % (f["landmark"], r["think_tokens"], r["parsed_strict"], r["x"], r["finish"]),
                  flush=True)
            print("    THINK[:220]=%r" % (r["reasoning"] or "")[:240], flush=True)
        res["smoke"] = dict(items=rows,
                            ok=all(x["res"]["parsed_strict"] and x["res"]["think_tokens"] > 0
                                   for x in rows))
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[smoke] ok=%s" % res["smoke"]["ok"], flush=True)

    if "E1" in stages or "E2" in stages:
        sub = shard_of(e12)
        print("[E1/E2] %d frames (shard) x {orig, mirror}" % len(sub), flush=True)
        items = []
        t0 = time.time()
        for n_, f in enumerate(sub):
            system = P.build_system(R.PR, P.obj_goto(f["landmark"]))
            cur = R.image(f["img"])
            r1 = R.run(system, cur, temperature=a.temp, min_think=a.min_think)
            r2 = R.run(system, cur.transpose(R.Image.FLIP_LEFT_RIGHT),
                       temperature=a.temp, min_think=a.min_think)
            lc1, rc1 = direction_counts(r1["reasoning"])
            lc2, rc2 = direction_counts(r2["reasoning"])
            items.append(dict(
                sid=f["sid"], i0=f["i0"], img=f["img"], landmark=f["landmark"],
                true_x=f["x"], true_deg_frame=f["deg_frame"],
                objective=P.obj_goto(f["landmark"]),
                orig=dict(res=r1), mirror=dict(res=r2),
                dir_orig=dict(left=lc1, right=rc1, pol=dir_polarity(r1["reasoning"])),
                dir_mirror=dict(left=lc2, right=rc2, pol=dir_polarity(r2["reasoning"])),
                landmark_orig=mention_landmark(r1["reasoning"], f["landmark"]),
                landmark_mirror=mention_landmark(r2["reasoning"], f["landmark"]),
            ))
            print("  [E1/E2] %d/%d  %.0fs" % (n_ + 1, len(sub), time.time() - t0), flush=True)
        if "E1" in stages:
            res["E1"] = dict(items=items, summary=summary_actions(items, "orig.res"))
        if "E2" in stages:
            res["E2"] = dict(items=items, summary=build_e2_summary(items))
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    if "E3" in stages:
        sub = shard_of(e3f)
        print("[E3] %d frames x {left, right} objective" % len(sub), flush=True)
        items = []
        t0 = time.time()
        for n_, f in enumerate(sub):
            cur = R.image(f["img"])
            sys_l = P.build_system(R.PR, P.OBJ_B1_LEFT)
            sys_r = P.build_system(R.PR, P.OBJ_B1_RIGHT)
            rl = R.run(sys_l, cur, temperature=a.temp, min_think=a.min_think)
            rr = R.run(sys_r, cur, temperature=a.temp, min_think=a.min_think)
            items.append(dict(
                sid=f["sid"], i0=f["i0"], img=f["img"], landmark=f["landmark"],
                true_x=f["x"], objective_left=P.OBJ_B1_LEFT, objective_right=P.OBJ_B1_RIGHT,
                left=dict(res=rl), right=dict(res=rr),
                dir_left=dir_polarity(rl["reasoning"]),
                dir_right=dir_polarity(rr["reasoning"])))
            print("  [E3] %d/%d  %.0fs" % (n_ + 1, len(sub), time.time() - t0), flush=True)
        res["E3"] = dict(items=items, summary=build_e3_summary(items))
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    if "DT1" in stages:
        import cv2
        dw, dh = [int(x) for x in a.img_size_d.lower().split("x")]
        sub = shard_of(dfr)
        print("[DT1] %d frames x {448x256, %dx%d}" % (len(sub), dw, dh), flush=True)
        from build_policy_dataset import to_policy_rgb
        caps = {}
        SEARCH = (-3, -2, -1, 0, 1)

        def _read(sid, kk):
            if sid not in caps:
                p = P.REC_ROOT / sid / "L.mp4"
                if not p.exists():
                    return None
                caps[sid] = cv2.VideoCapture(str(p))
            cap = caps[sid]
            if not cap.isOpened():
                return None
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(kk)))
            ok, fr = cap.read()
            return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None

        def grab(sid, fno, ref_rgb):
            ref = np.asarray(ref_rgb, np.int16)
            best = (None, None, 1e9)
            for off in SEARCH:
                fr = _read(sid, fno + off)
                if fr is None:
                    continue
                pp = to_policy_rgb(fr, (448, 256)).astype(np.int16)
                d = float(np.mean(np.abs(pp - ref)))
                if d < best[2]:
                    best = (fr, -off, d)
            return best

        def fno_of(p):
            return int(re.search(r"(\d+)_L\.jpg$", Path(p).name).group(1))

        items = []
        t0 = time.time()
        for n_, f in enumerate(sub):
            system = P.build_system(R.PR, P.obj_goto(f["landmark"]))
            lo_img = R.image(f["img"])
            r_lo = R.run(system, lo_img, temperature=a.temp, min_think=a.min_think)
            hi_rgb, off, diff = grab(f["sid"], fno_of(f["img"]),
                                     np.asarray(lo_img, np.uint8))
            rec = dict(sid=f["sid"], i0=f["i0"], img=f["img"], landmark=f["landmark"],
                       true_x=f["x"], objective=P.obj_goto(f["landmark"]),
                       lo=dict(res=r_lo, size="448x256"), hi=None)
            if hi_rgb is not None:
                hi = R.Image.fromarray(to_policy_rgb(hi_rgb, (dw, dh)))
                r_hi = R.run(system, hi, temperature=a.temp, min_think=a.min_think)
                rec["hi"] = dict(res=r_hi, size="%dx%d" % (dw, dh),
                                 match_offset=int(off), match_diff=float(diff))
            items.append(rec)
            print("  [DT1] %d/%d  %.0fs" % (n_ + 1, len(sub), time.time() - t0), flush=True)
        for c in caps.values():
            c.release()
        res["DT1"] = dict(items=items, summary=build_dt1_summary(items))
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    res["meta"]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] -> %s" % out_path, flush=True)


if __name__ == "__main__":
    main()
