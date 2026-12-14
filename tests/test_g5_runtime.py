# -*- coding: utf-8 -*-
r"""G5-v5 实时推理运行时的契约测试（2026-12-14）。

全程本地 mock HTTP server，不打真实 `serverz.exe`，不碰 SteamVR / VRChat / GPU。

覆盖六条验收：
  1. 严格遵守 `serverz.exe` 六条 HTTP 硬约定（逐字节核对请求体）；
  2. `set_task()` 的智能缓存判定（换技能/地标/侧别清历史，仅改 rem_dist 保留历史）；
  3. `batch_evict [5, 16]` 连续 20 步的前缀逐字节稳定性与淘汰行为；
  4. 双轴解析与安全兜底（6 技能 / reasoning_content 拆分 / 超时全零且不污染历史）；
  5. `g5_output_bridge.py` 的符号、限幅、OSC 编码、dry_run、急停；
  6. `g5_test_ui.py` 的 HTTP API（配置、预览、单步推理、VQA、E-STOP）。

跑法（`.venv` 与 `.venv_xpu` 都可以，本文件不 import torch）：

    .venv_xpu\\Scripts\\python.exe -m pytest tests/test_g5_runtime.py -q
"""
from __future__ import annotations

import json
import math
import re
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "research" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import g5_protocol as G5            # noqa: E402
import g5_runtime as R             # noqa: E402


# ---------------------------------------------------------------- mock serverz
class _State:
    """mock serverz.exe 的可观测状态：收到的请求体 + 待回放的回答。"""

    def __init__(self):
        self.requests: list[dict] = []
        self.replies: list = []
        self.idx = 0
        self.status = 200
        self.delay_s = 0.0
        self.timings: dict = {}
        self.get_paths: list[str] = []

    def reply(self) -> dict:
        item = self.replies[min(self.idx, len(self.replies) - 1)] if self.replies else ""
        self.idx += 1
        return item


class _Handler(BaseHTTPRequestHandler):
    state: _State = None      # 由 fixture 注入

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n).decode("utf-8")
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"__parse_error__": raw[:200]}
        st = self.state
        st.requests.append(body)
        if st.delay_s:
            time.sleep(st.delay_s)
        if st.status != 200:
            payload = b'{"error":"boom"}'
            self.send_response(st.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        item = st.reply()
        if isinstance(item, dict) and "choices" in item:
            payload_obj = item
        else:
            payload_obj = {"choices": [{"message": {"content": str(item)}}]}
        if st.timings:
            payload_obj = dict(payload_obj)
            payload_obj["timings"] = dict(st.timings)
        payload = json.dumps(payload_obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802
        st = self.state
        st.get_paths.append(self.path)
        if self.path not in ("/health", "/v1/models"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        payload = json.dumps({"ok": True, "models": ["g5v5"]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):  # 静音
        return


@pytest.fixture()
def serverz():
    state = _State()
    _Handler.state = state
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        yield state, httpd.server_port
    finally:
        httpd.shutdown()
        httpd.server_close()


def _img(w=448, h=256, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def _act_text(x=0, y=0, groups=None):
    """官方动作串：`X Y Z ; g1 ; g2 ; g3 ; g4 ; g5 ; g6`。"""
    gs = list(groups) if groups is not None else [""] * G5.CHUNK_STEPS
    gs = (gs + [""] * G5.CHUNK_STEPS)[:G5.CHUNK_STEPS]
    body = "%d %d 0 ; %s" % (int(x), int(y), " ; ".join(gs))
    return G5.ACTION_START + body + G5.ACTION_END


def _mk(serverz, **kw):
    """构造一个连到 mock serverz 的 G5Runtime。"""
    state, port = serverz
    kw.setdefault("timeout", 5.0)
    return R.G5Runtime(server_url="http://127.0.0.1:%d" % port, **kw), state


# ================================================================ 验收 1：六条硬约定
class TestServerzHardContracts:
    """`serverz.exe` 六条硬约定：任何一条破了都不会报错，只会静默降质，所以必须字面核对。"""

    def test_contract_3_only_max_tokens_never_n_predict(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        rt.act(_img(), preprocessed=True)
        body = st.requests[-1]
        assert "n_predict" not in body, "硬约定 3：绝不传 n_predict（inferzero 只认 max_tokens）"
        assert body["max_tokens"] == 160
        rt.close()

    def test_contract_4_explicit_penalties(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        rt.act(_img(), preprocessed=True)
        body = st.requests[-1]
        assert body["presence_penalty"] == 0.0, \
            "硬约定 4：必须显式传 presence_penalty=0.0，否则 serverz 给 think 段注入 1.5"
        assert body["frequency_penalty"] == 0.0
        assert body["repeat_penalty"] == 1.0
        assert body["temperature"] == 0.0
        # 贪心（T=0）时不应该带采样参数（会白白触发排序开销）
        assert "top_k" not in body
        rt.close()

    def test_contract_4_top_k_when_sampling(self, serverz):
        """T>0 时默认配 top_k=40：248K 词表在 CPU 上全量排序会肉眼可见地拖慢。"""
        rt, st = _mk(serverz, temperature=0.7)
        st.replies = [_act_text()]
        rt.act(_img(), preprocessed=True)
        body = st.requests[-1]
        assert body["temperature"] == 0.7
        assert body["top_k"] == 40
        assert body["top_p"] == 1.0
        rt.close()

    def test_contract_5_raw_prompt_and_no_prefill_turn(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        rt.act(_img(), preprocessed=True)
        body = st.requests[-1]
        msgs = body["messages"]
        assert msgs[-1]["role"] == "user", "硬约定 5：messages 末尾绝不附加 assistant 预填轮"
        assert all(m["role"] != "assistant" for m in msgs), "首步不该有 assistant 历史轮"
        assert body["__raw_prompt"] == R.render_raw_qwen_prompt(msgs, prefill=G5.THINK_OPEN)
        assert body["__raw_prompt"].endswith("<|im_start|>assistant\n<think>"), \
            "动作模式必须用 THINK_OPEN 预填"
        # messages 仍保留 image_url 供服务端抽图
        imgs = [p for p in msgs[-1]["content"] if p.get("type") == "image_url"]
        assert len(imgs) == 1 and imgs[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
        rt.close()

    def test_contract_6_stop_is_only_action_end(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        rt.act(_img(), preprocessed=True)
        body = st.requests[-1]
        assert body["stop"] == [G5.ACTION_END], \
            "硬约定 6：动作模式 stop 只传 [ACTION_END]，绝不传 EARLY_STOP_WORDS"
        rt.close()

    def test_contract_2_server_command_image_tokens(self):
        cmd = R.server_command(port=18100)
        assert "--image-min-tokens" in cmd and "--image-max-tokens" in cmd
        assert cmd[cmd.index("--image-min-tokens") + 1] == "112"
        assert cmd[cmd.index("--image-max-tokens") + 1] == "112"
        assert cmd[cmd.index("--ctx") + 1] == "8192", "默认 --ctx 8192"
        assert cmd[cmd.index("--port") + 1] == "18100"

    def test_contract_1_arc_140t_env(self):
        env = R.server_env({"PATH": "/x"})
        assert env["ARC_140T"] == "0"
        assert env["PATH"] == "/x", "必须保留既有环境变量"

    def test_ask_vqa_has_no_stop_and_empty_prefill(self, serverz):
        rt, st = _mk(serverz)
        st.replies = ["The open path is to the left."]
        out = rt.ask_vqa(_img(), "which way is open?", preprocessed=True)
        body = st.requests[-1]
        assert "stop" not in body, "VQA 模式不传 stop"
        assert "__raw_prompt" in body
        assert body["__raw_prompt"] == R.render_raw_qwen_prompt(body["messages"], prefill="")
        assert not body["__raw_prompt"].endswith("<think>"), "VQA 模式 prefill 必须为空"
        assert body["__raw_prompt"].endswith("<|im_start|>assistant\n")
        # VQA 单轮通道：无 system prompt、无历史
        assert [m["role"] for m in body["messages"]] == ["user"]
        assert out["answer"].startswith("The open path")
        assert out["pred_side"] == "left"
        assert out["action_leak"] is False
        assert rt.hist == [], "VQA 不得写入动作历史"
        rt.close()

    def test_raw_prompt_matches_legacy(self):
        """`render_raw_qwen_prompt` 必须与 legacy 实现**逐字节一致**。

        legacy 文件禁止修改，但可以对拍：一旦两边漂移，GGUF 内嵌模板就对不上，
        前缀缓存与训练口径会同时失效，而且是静默的。
        """
        legacy = pytest.importorskip("policy_goto_runtime")
        msgs = [
            {"role": "system", "content": "sys text"},
            {"role": "user", "content": [
                {"type": "text", "text": G5.USER_TURN_TEXT},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}},
            ]},
            {"role": "assistant", "content": _act_text(55, 0, ["W"] * 6)},
            {"role": "user", "content": [
                {"type": "text", "text": G5.USER_TURN_TEXT},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBB"}},
            ]},
        ]
        for prefill in (G5.THINK_OPEN, ""):
            assert (R.render_raw_qwen_prompt(msgs, prefill=prefill)
                    == legacy.render_raw_qwen_prompt(msgs, prefill=prefill)), \
                "prefill=%r 时与 legacy 不一致" % prefill

    def test_vqa_side_matches_eval_script(self):
        """VQA 方向抽取必须与已验证的评测脚本同口径。"""
        ev = pytest.importorskip("eval_g5_gates")
        samples = [
            "The path is open to the left.",
            "Head right, the left side is blocked.",
            "Go straight ahead.",
            "I cannot tell.",
            "Turn left while the right wall is close.",
            "Take the right fork.",
            "",
        ]
        for s in samples:
            assert R.extract_vqa_side(s) == ev.extract_vqa_side(s), "不一致: %r" % s


# ================================================================ 验收 2：任务板与提示词
class TestTaskBoard:
    def test_skill_change_resets_history(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text(55, 0, ["W"] * 6)]
        rt.act(_img(), preprocessed=True)
        assert len(rt.hist) == 1
        out = rt.set_task(G5.Task(skill="LOOK_AT", landmark="lantern"))
        assert out["system_prompt_changed"] is True
        assert out["history_reset"] is True
        assert rt.hist == []
        rt.close()

    def test_landmark_and_side_change_resets_history(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        rt.set_task(G5.Task(skill="PASS_BY", landmark="bench", side="left"))
        rt.act(_img(), preprocessed=True)
        assert len(rt.hist) == 1
        # 侧别变了 -> objective 变 -> system prompt 变 -> 必须清历史
        out = rt.set_task(G5.Task(skill="PASS_BY", landmark="bench", side="right"))
        assert out["system_prompt_changed"] is True
        assert rt.hist == []
        rt.close()

    def test_rem_dist_only_keeps_history_and_prefix(self, serverz):
        """**核心用例**：仅更新 rem_dist 时 system prompt 逐字节不动，历史与前缀缓存全保留。"""
        rt, st = _mk(serverz)
        st.replies = [_act_text(0, 0, ["W"] * 3)]
        rt.set_task(G5.Task(skill="GOTO", landmark="tent", rem_dist=8.0))
        rt.act(_img(seed=0), preprocessed=True)        # 第 1 步写历史
        before_prompt = rt._sys_prompt
        before_hist = list(rt.hist)
        resets_before = rt.n_resets
        assert len(before_hist) == 1
        # 只改 rem_dist：system prompt 必须一字不动
        rt.act(_img(seed=1), preprocessed=True, rem_dist=5.0)
        assert rt._sys_prompt == before_prompt, "rem_dist 不得进 system prompt"
        assert len(rt.hist) == 2, "仅改 rem_dist 不得清历史"
        assert rt.hist[0]["act_text"] == before_hist[0]["act_text"]
        assert rt.n_resets == resets_before, "仅改 rem_dist 不得触发任何重置"
        # user 轮文本应更新成 5.0
        assert "5.0m" in rt.preview_prompt()["user_text"]
        rt.close()

    def test_set_task_explicit_reset_flags(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        rt.act(_img(), preprocessed=True)
        assert len(rt.hist) == 1
        # 显式 False：即使 prompt 变了也不清
        rt.set_task(G5.Task(skill="EXPLORE"), reset_history=False)
        assert len(rt.hist) == 1
        # 显式 True：prompt 没变也清
        rt.set_task(G5.Task(skill="EXPLORE"), reset_history=True)
        assert rt.hist == []
        rt.close()

    def test_custom_objective_only_replaces_objective_line(self, serverz):
        rt, st = _mk(serverz)
        base_prompt = rt._sys_prompt
        objective = rt.preview_prompt()["system_prompt"]
        out = rt.set_task(None, custom_objective="Walk to the blue tent and wait.")
        assert out["system_prompt_changed"] is True
        prompt = rt._sys_prompt
        assert "Walk to the blue tent and wait." in prompt
        # 官方 6 段骨架必须逐字保留（改标题会掉格式）
        for marker in ("**Game Rules**", "**Common Keys in VRChat**",
                       "**Output Format**", "**Explanation**", "**Key Naming Rules**",
                       "## Current Objective"):
            assert marker in prompt, "自定义 Objective 不得破坏骨架: %r" % marker
        # 原来的 GOTO objective 应该被替换掉
        assert "Turn the camera with Mouse X and Mouse Y" not in prompt
        assert objective != prompt
        rt.close()

    def test_custom_system_prompt_fully_replaces(self, serverz):
        rt, st = _mk(serverz)
        rt.set_task(None, custom_system_prompt="ONLY THIS TEXT")
        assert rt._sys_prompt == "ONLY THIS TEXT"
        assert rt.preview_prompt()["system_prompt"] == "ONLY THIS TEXT"
        rt.close()

    def test_preview_prompt_matches_what_is_sent(self, serverz):
        """`preview_prompt()` 说的必须就是真发出去的那一份。"""
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        rt.set_task(G5.Task(skill="GOTO", landmark="sign", rem_dist=4.5))
        pv = rt.preview_prompt()
        rt.act(_img(), preprocessed=True)
        body = st.requests[-1]
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][0]["content"] == pv["system_prompt"]
        user_text = body["messages"][-1]["content"][0]["text"]
        assert user_text == pv["user_text"] == G5.user_text_for(rt.task)
        assert "4.5m" in user_text
        rt.close()

    def test_empty_string_clears_override(self, serverz):
        rt, st = _mk(serverz)
        rt.set_task(None, custom_objective="custom thing")
        assert "custom thing" in rt._sys_prompt
        rt.set_task(None, custom_objective="")
        assert "custom thing" not in rt._sys_prompt
        assert "Turn the camera with Mouse X" in rt._sys_prompt
        rt.close()


# ================================================================ 验收 3：batch_evict 前缀稳定
class TestBatchEvictHistory:
    def test_prefix_is_bytewise_stable_for_16_steps(self, serverz):
        """batch_evict [5, 16]：前 16 步只追加，第 t 步 messages[:-2] == 第 t-1 步 messages。"""
        rt, st = _mk(serverz, history_mode="batch_evict", n_history=5, max_turns=16)
        st.replies = [_act_text(0, 0, ["W"] * 6)]
        seen = []
        for k in range(16):
            rt.act(_img(seed=k), preprocessed=True)
            msgs = st.requests[-1]["messages"]
            seen.append(msgs)
            if k > 0:
                prev = seen[k - 1]
                assert msgs[:-2] == prev, (
                    "第 %d 步的前缀与第 %d 步不一致（prompt cache 会全废）" % (k, k - 1))
            # 每步恰好追加「1 张图 + 1 个动作」
            assert len(msgs) == 2 + 2 * k
        assert rt.n_evictions == 0, "16 步内不该淘汰"
        assert len(rt.hist) == 16
        rt.close()

    def test_eviction_keeps_last_n_history(self, serverz):
        """第 16 步触发一次淘汰，之后保留最近 5 帧图文。"""
        rt, st = _mk(serverz, history_mode="batch_evict", n_history=5, max_turns=16)
        st.replies = [_act_text(0, 0, ["W"] * 6)]
        for k in range(20):
            rt.act(_img(seed=k), preprocessed=True)
        assert rt.n_evictions == 1, "20 步应恰好淘汰一次"
        assert len(rt.hist) == 20 - 11, \
             "淘汰后保留 5 轮，之后又追加了 4 轮 -> 9"
        assert rt.n_resets == 0, "batch_evict 不得归零重置"
        # 保留的最近 5 轮保留图片（hist_img=5），更老的那批不带图
        with_img = [h["has_img"] for h in rt.hist]
        assert sum(1 for v in with_img if v) >= 1
        rt.close()

    def test_prefix_stable_after_eviction(self, serverz):
        """淘汰之后前缀重新回到逐字节稳定（这是 batch_evict 的全部价值）。"""
        rt, st = _mk(serverz, history_mode="batch_evict", n_history=5, max_turns=8)
        st.replies = [_act_text(0, 0, ["W"] * 6)]
        prev = None
        evictions_before = 0
        for k in range(14):
            rt.act(_img(seed=k), preprocessed=True)
            msgs = st.requests[-1]["messages"]
            if prev is not None and rt.n_evictions == evictions_before:
                assert msgs[:-2] == prev, "第 %d 步（未淘汰的那一步）前缀漂了" % k
            prev = msgs
            evictions_before = rt.n_evictions
        assert rt.n_evictions >= 1
        rt.close()

    def test_history_assistant_turns_are_pure_action_text(self, serverz):
        """历史 assistant 轮只存纯正规化动作串：不能带 think（会污染且撑爆上下文）。

        这里显式用 `hist_action_mode="real"`，否则默认 `auto` 会把 GOTO 的历史动作
        改写成 NATIVE_NOOP（那是另一个特性，见 TestHistActionMode）。本用例测的是
        「历史里存的到底是不是纯动作串」，与 NOOP 改写正交。
        """
        rt, st = _mk(serverz, hist_action_mode="real")
        st.replies = [{"choices": [{"message": {
            "content": _act_text(55, 0, ["W"] * 6),
            "reasoning_content": "I should walk toward the tent.",
        }}]}]
        rt.act(_img(), preprocessed=True)
        assert rt.hist[0]["act_text"] == _act_text(55, 0, ["W"] * 6)
        assert "I should walk" not in rt.hist[0]["act_text"]
        st.replies = [_act_text()]
        rt.act(_img(seed=9), preprocessed=True)
        assistant_turns = [m for m in st.requests[-1]["messages"] if m["role"] == "assistant"]
        assert len(assistant_turns) == 1
        assert assistant_turns[0]["content"] == _act_text(55, 0, ["W"] * 6)
        assert G5.THINK_OPEN not in assistant_turns[0]["content"]
        rt.close()

    def test_history_images_are_reused_not_reencoded(self, serverz):
        """历史图 base64 必须被原样复用：重编码会改字节、直接废掉 img_cache。"""
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        rt.act(_img(seed=3), preprocessed=True)
        first_b64 = rt.hist[0]["b64"]
        rt.act(_img(seed=4), preprocessed=True)
        msgs = st.requests[-1]["messages"]
        hist_img = msgs[1]["content"][1]["image_url"]["url"]
        assert hist_img == first_b64
        assert rt.hist[0]["b64"] == first_b64
        rt.close()

    def test_append_only_sawtooth_reset(self, serverz):
        """append_only 到顶整段清空（对照组行为）。"""
        rt, st = _mk(serverz, history_mode="append_only", max_turns=4)
        st.replies = [_act_text()]
        for k in range(4):
            rt.act(_img(seed=k), preprocessed=True)
        assert rt.n_resets == 0, "追加到 max_turns 的那一拍还不该重置"
        assert len(rt.hist) == 4
        rt.act(_img(seed=4), preprocessed=True)
        assert rt.n_resets == 1, "到顶之后的下一次 act 才做锯齿重置"
        assert len(rt.hist) == 1
        assert rt.n_evictions == 0
        rt.close()

    def test_sliding_window_pads(self, serverz):
        """sliding 保留旧的左填充行为（对照实验用）。"""
        rt, st = _mk(serverz, history_mode="sliding", n_history=3)
        st.replies = [_act_text()]
        rt.act(_img(seed=0), preprocessed=True)
        msgs = st.requests[-1]["messages"]
        assert len(msgs) == 2, "首步无历史"
        rt.act(_img(seed=1), preprocessed=True)
        # 左填充：仍不足 n_history 时用第一轮复制补齐 -> messages 恒为 1 + 2*n_history
        msgs = st.requests[-1]["messages"]
        assert len(msgs) == 2 + 2 * 3,\
            "system + 3 对填充历史 + 当前 user"
        rt.close()

    def test_batch_evict_validation(self):
        with pytest.raises(ValueError):
            R.G5Runtime(history_mode="batch_evict", n_history=16, max_turns=16)
        with pytest.raises(ValueError):
            R.G5Runtime(history_mode="nope")


# ================================================================ 验收 4：双轴解析与安全兜底
class TestParsingAndSafety:
    @pytest.mark.parametrize("skill,groups,x,y", [
        ("GOTO", ["W"] * 6, 55, 0),
        ("FOLLOW_PATH", ["W"] * 6, -55, 0),
        ("PASS_BY", ["W", "W", "A", "A", "W", "W"], 160, 0),
        ("LOOK_AT", [""] * 6, -160, 55),
        ("STOP", [""] * 6, 0, 0),
        ("EXPLORE", ["W"] * 3, 0, -55),
    ])
    def test_six_skills_parse(self, serverz, skill, groups, x, y):
        rt, st = _mk(serverz)
        rt.set_task(G5.Task(skill=skill, landmark="lantern"))
        st.replies = [_act_text(x, y, groups)]
        out = rt.act(_img(), preprocessed=True)
        assert out["error"] is None
        assert out["parsed_strict"] is True, "6 技能的标准输出必须过官方严格解析"
        assert out["x_mille"] == float(x)
        assert out["y_mille"] == float(y)
        assert out["w_groups"] == sum(1 for g in groups if g == "W")
        rt.close()

    def test_look_at_has_zero_w(self, serverz):
        """LOOK_AT 是原地转身：W 必须为 0（否则会边走边转）。"""
        rt, st = _mk(serverz)
        rt.set_task(G5.Task(skill="LOOK_AT", landmark="poster"))
        st.replies = [_act_text(-160, 55, [""] * 6)]
        out = rt.act(_img(), preprocessed=True)
        assert out["w_groups"] == 0
        assert out["forward_axis"] == 0.0
        assert out["yaw_deg"] != 0.0 and out["pitch_deg"] != 0.0
        assert out["stop"] is False, "还在转身，不是停止"
        rt.close()

    def test_stop_skill_zero_action(self, serverz):
        """STOP 技能：全零动作 + stop=True。"""
        rt, st = _mk(serverz)
        rt.set_task(G5.Task(skill="STOP"))
        st.replies = [_act_text(0, 0, [""] * 6)]
        out = rt.act(_img(), preprocessed=True)
        assert out["x5"] == 0 and out["y5"] == 0 and out["w_groups"] == 0
        assert out["forward_axis"] == 0.0
        assert out["yaw_deg"] == 0.0 and out["pitch_deg"] == 0.0
        assert out["stop"] is True
        rt.close()

    def test_pitch_recovery_nonzero_y(self, serverz):
        """PITCH_RECOVERY 类样本：Y 必须非零（G5 用大 Y 档把相机拉回平视）。"""
        rt, st = _mk(serverz)
        st.replies = [_act_text(0, -160, [""] * 6)]
        out = rt.act(_img(), preprocessed=True)
        assert out["y_mille"] == -160.0
        assert out["y5"] == -2
        assert out["pitch_deg"] < 0, "Y<0 = 抬头"
        rt.close()

    def test_reasoning_content_split_form(self, serverz):
        """serverz 把 think 拆到 reasoning_content 时也必须能解析。"""
        rt, st = _mk(serverz)
        st.replies = [{"choices": [{"message": {
            "content": _act_text(160, 0, ["W"] * 6),
            "reasoning_content": "The tent is to my right; turn right and walk.",
        }}]}]
        out = rt.act(_img(), preprocessed=True)
        assert out["parsed_strict"] is True
        assert out["x5"] == 2
        assert "turn right" in out["think"]
        rt.close()

    def test_inline_think_form(self, serverz):
        """think 直接内联在 content 里（未拆分形态）。"""
        rt, st = _mk(serverz)
        st.replies = ["<think>\n\n</think>\n\n" + _act_text(-55, 0, ["W"] * 6)]
        out = rt.act(_img(), preprocessed=True)
        assert out["parsed_strict"] is True
        assert out["x5"] == -1
        assert out["think"] == ""
        rt.close()

    def test_stop_word_stripped_action_end_restored(self, serverz):
        """stop 词被服务端剥掉时必须自动补回 ACTION_END（否则整块解析失败）。"""
        rt, st = _mk(serverz)
        st.replies = [G5.ACTION_START + "55 0 0 ; W ; W ; W ; W ; W ; W"]
        out = rt.act(_img(), preprocessed=True)
        assert out["parsed_strict"] is True, "缺 ACTION_END 应被 finalize 补回"
        assert out["x5"] == 1
        assert out["action_text"].endswith(G5.ACTION_END)
        rt.close()

    def test_prefill_not_consumed_still_parses(self, serverz):
        """**真实 bug 回归**：serverz 走 `__raw_prompt` 预填时 `<think>` 不在返回文本里。

        此时 `finalize()` 会按官方口径补回 `<think>`，若模型这一步直接吐动作串（自适应
        think 允许不思考），动作串就被埋进一个**未闭合**的 think 里，严格解析必然失败、
        整块退化成空动作 —— 线上表现是「模型明明给了动作，角色却不动」。
        """
        rt, st = _mk(serverz)
        # 服务端只回动作串（不含 think，也没被剥掉 action 标签）
        st.replies = [_act_text(160, 0, ["W"] * 6)]
        out = rt.act(_img(), preprocessed=True)
        assert out["parsed"] is True, "预填未被消费时仍必须解析出动作"
        assert out["x5"] == 2
        assert out["w_groups"] == 6
        assert out["forward_axis"] == 1.0
        rt.close()

    def test_span_recovery_does_not_leak_from_think(self):
        """恢复只能取**最后一个**动作串：think 里引用的格式说明不能被当成动作执行。

        官方 `parse_action` 的文档明确点了这个坑（思考模型会把格式抄给自己）。
        """
        rt = R.G5Runtime(server_url="http://127.0.0.1:1")
        quoted = ("The format is " + _act_text(-160, 0, [""] * 6)
                  + " but I will walk.")
        raw = (G5.THINK_OPEN + "\n" + quoted + "\n" + G5.THINK_CLOSE + "\n\n"
               + _act_text(55, 0, ["W"] * 6))
        out = rt._parse_action(raw)
        assert out["parsed"] is True
        assert out["x5"] == 1, "必须执行 </think> 之后那一个，不是 think 里被引用的"
        assert out["w_groups"] == 6
        rt.close()

    def test_bare_action_body_recovered(self, serverz):
        """服务端把动作标签当特殊 token 一并剥掉时，只剩 `55 0 0 ; ...` 裸体也要认。"""
        rt, st = _mk(serverz)
        st.replies = ["55 0 0 ; W ; W ; W ; W ; W ; W"]
        out = rt.act(_img(), preprocessed=True)
        assert out["parsed"] is True
        assert out["x5"] == 1
        assert out["w_groups"] == 6
        rt.close()

    def test_http_timeout_returns_zero_and_no_history(self, serverz):
        """超时必须返回全零安全动作，且**不写脏历史**（脏历史会污染后续所有前缀）。"""
        rt, st = _mk(serverz)
        rt.timeout = 0.25
        st.delay_s = 1.0
        st.replies = [_act_text(160, 0, ["W"] * 6)]
        out = rt.act(_img(), preprocessed=True)
        assert out["error"] is not None
        assert out["stop"] is True
        assert out["x5"] == 0 and out["y5"] == 0 and out["w_groups"] == 0
        assert out["forward_axis"] == 0.0
        assert out["yaw_deg"] == 0.0 and out["pitch_deg"] == 0.0
        assert rt.hist == [], "失败的一拍绝不能进历史"
        assert rt.n_calls == 0
        rt.close()

    def test_http_500_returns_zero_and_no_history(self, serverz):
        rt, st = _mk(serverz)
        st.status = 500
        out = rt.act(_img(), preprocessed=True)
        assert out["error"] is not None
        assert out["stop"] is True
        assert rt.hist == []
        rt.close()

    def test_unparseable_reply_falls_back_to_noop_history(self, serverz):
        """解析不出来时历史写官方 NATIVE_NOOP（把失败写回上下文会教它继续失败）。"""
        rt, st = _mk(serverz)
        st.replies = ["I am not sure what to do here."]
        out = rt.act(_img(), preprocessed=True)
        assert out["parsed"] is False
        assert rt.hist[-1]["act_text"] == G5.NATIVE_NOOP
        rt.close()

    def test_zero_action_dict_shape(self):
        rt = R.G5Runtime(server_url="http://127.0.0.1:1")
        z = rt._zero_action(error="boom", latency_ms=1.0)
        for key in ("x_mille", "y_mille", "x5", "y5", "w_groups", "key_groups",
                    "keys", "action_text", "think", "parsed_strict", "parsed_lenient",
                    "yaw_deg", "correction_deg", "pitch_deg", "forward_axis",
                    "strafe_axis", "backward", "stop", "latency_ms", "cache_n",
                    "prompt_n", "history_len", "history_mode", "evictions", "error"):
            assert key in z, "安全兜底字典缺字段 %r" % key
        assert z["stop"] is True
        assert z["action_text"] == G5.NATIVE_NOOP
        rt.close()


class TestPhysicsMapping:
    """5 档 -> 物理量。**符号约定在这里锁死**，桥接层与 UI 都依赖它。"""

    def test_yaw_sign_and_correction(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text(160, 0, [""] * 6)]       # X>0 = 右转
        out = rt.act(_img(), preprocessed=True)
        assert out["yaw_deg"] == rt.yaw_table[2] > 0, "G5 X>0 = 右转 -> yaw_deg 右正"
        assert out["correction_deg"] == -out["yaw_deg"], \
            "service/scheduler 的 correction_deg 是左正，必须取负"
        rt.close()

    def test_pitch_sign_down_is_positive(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text(0, 160, [""] * 6)]       # Y>0 = 低头
        out = rt.act(_img(), preprocessed=True)
        assert out["pitch_deg"] > 0, "G5 Y>0 = 低头 -> pitch_deg 正 = 低头"
        rt.close()

    def test_pitch_deadband(self, serverz):
        """平视防抖：最小档（4 度）应在默认 0.6 度死区内仍然有效，但与档位一致。"""
        rt, st = _mk(serverz)
        st.replies = [_act_text(0, 55, [""] * 6)]
        out = rt.act(_img(), preprocessed=True)
        assert out["pitch_deg"] == pytest.approx(rt.pitch_table[1])
        rt.close()

    def test_pitch_soft_limit(self):
        rt = R.G5Runtime(server_url="http://127.0.0.1:1",
                         pitch_table={-2: -80.0, -1: -40.0, 0: 0.0, 1: 40.0, 2: 80.0},
                         pitch_soft_limit_deg=30.0)
        parsed = dict(x5=0, y5=2, w_groups=0, keys=[], groups=[[]] * 6)
        ph = rt._physics(parsed)
        assert ph["pitch_deg"] == 30.0, "运行时软限幅必须生效"
        rt.close()

    def test_forward_and_strafe_axes(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text(0, 0, ["W", "W", "W", "D", "D", "D"])]
        out = rt.act(_img(), preprocessed=True)
        assert out["w_groups"] == 3, "只有含 W 的组计入前进"
        assert out["forward_axis"] == 0.5
        assert out["strafe_axis"] == 1.0, "D = 右移 -> +1"
        assert out["backward"] is False
        assert "D" in out["keys"] and "W" in out["keys"]
        rt.close()

    def test_backward_flag(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text(0, 0, ["S"] * 6)]
        out = rt.act(_img(), preprocessed=True)
        assert out["forward_axis"] == 0.0
        assert out["backward"] is True
        rt.close()

    def test_keys_sorted_and_unique(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text(0, 0, ["W", "A", "W", "D", "Shift", ""])]
        out = rt.act(_img(), preprocessed=True)
        assert out["keys"] == sorted(set(out["keys"]))
        assert "Shift" in out["keys"]
        rt.close()


# ================================================================ 验收 3b：hist_action_mode 与 stateless
class TestHistActionMode:
    """历史动作三档（auto / noop / real）与 0-history 纯单帧模式。

    背景（2026-12-14 实机）：留出世界 20261031_034606 连续 30 帧回放中，带真实历史动作 +
    batch_evict [5, 16] 会彻底锁死右转（L=0, R=30）；把历史动作换成 G5.NATIVE_NOOP
    立刻解锁（L=18, R=12）。原因是 5 档 X 是**累计**偏航，模型会把上一拍的真实动作当成
    「继续这么做」的强先验，连续同号一路累加。
    """

    def test_default_window_is_3_8(self):
        """默认窗口改成 [3, 8]：0.6 s 短时视觉记忆 + 淘汰重算压在块节拍内。"""
        rt = R.G5Runtime(server_url="http://127.0.0.1:1")
        assert rt.history_mode == "batch_evict"
        assert rt.n_history == 3
        assert rt.max_turns == 8
        assert rt.hist_img == 3
        assert rt.hist_action_mode == "auto"
        rt.close()

    def test_noop_mode_writes_native_noop_keeps_image(self, serverz):
        """noop：历史图必须保留，历史 assistant 动作一律写 NATIVE_NOOP。"""
        rt, st = _mk(serverz, hist_action_mode="noop")
        st.replies = [_act_text(160, 0, ["W"] * 6)]
        rt.act(_img(seed=0), preprocessed=True)
        rt.act(_img(seed=1), preprocessed=True)
        assert len(rt.hist) == 2
        for h in rt.hist:
            assert h["act_text"] == G5.NATIVE_NOOP, "noop 档必须写官方空动作"
            assert h["b64"], "图必须保留"
            assert h["has_img"] is True
        msgs = st.requests[-1]["messages"]
        assistants = [m for m in msgs if m["role"] == "assistant"]
        assert len(assistants) == 1
        assert assistants[0]["content"] == G5.NATIVE_NOOP
        assert rt.hist[0]["real_act_text"] == _act_text(160, 0, ["W"] * 6)
        rt.close()

    def test_noop_mode_prefix_stays_bytewise_stable(self, serverz):
        """noop 档下连续步前缀必须逐字节稳定（act_text 写入即冻结）。"""
        rt, st = _mk(serverz, hist_action_mode="noop",
                     history_mode="batch_evict", n_history=3, max_turns=8)
        st.replies = [_act_text(55, 0, ["W"] * 3)]
        seen = []
        for k in range(8):
            rt.act(_img(seed=k), preprocessed=True)
            msgs = st.requests[-1]["messages"]
            seen.append(msgs)
            if k > 0:
                assert msgs[:-2] == seen[k - 1], (
                    "第 %d 步前缀漂了（NOOP 冻结失效）" % k)
        assert rt.n_evictions == 0
        rt.close()

    def test_real_mode_keeps_actual_actions(self, serverz):
        """real：原行为，历史保留模型真实动作（对照实验用）。"""
        rt, st = _mk(serverz, hist_action_mode="real")
        st.replies = [_act_text(160, 0, ["W"] * 6)]
        rt.act(_img(), preprocessed=True)
        assert rt.hist[0]["act_text"] == _act_text(160, 0, ["W"] * 6)
        assert rt.hist[0]["act_text"] != G5.NATIVE_NOOP
        rt.close()

    def test_auto_mode_noop_for_goto(self, serverz):
        """auto：GOTO 属普通技能 -> 写 NOOP。"""
        rt, st = _mk(serverz, hist_action_mode="auto")
        rt.set_task(G5.Task(skill="GOTO", landmark="tent"))
        st.replies = [_act_text(160, 0, ["W"] * 6)]
        rt.act(_img(), preprocessed=True)
        assert rt.hist[0]["act_text"] == G5.NATIVE_NOOP
        rt.close()

    def test_auto_mode_noop_for_follow_path(self, serverz):
        """auto：FOLLOW_PATH 也属普通技能 -> 写 NOOP。"""
        rt, st = _mk(serverz, hist_action_mode="auto")
        rt.set_task(G5.Task(skill="FOLLOW_PATH"))
        st.replies = [_act_text(0, 0, ["W"] * 6)]
        rt.act(_img(), preprocessed=True)
        assert rt.hist[0]["act_text"] == G5.NATIVE_NOOP
        rt.close()

    def test_auto_mode_real_for_look_at(self, serverz):
        """auto：LOOK_AT 是例外 -> 保留真实动作（原地大角扫视要记住转过多少）。"""
        rt, st = _mk(serverz, hist_action_mode="auto")
        rt.set_task(G5.Task(skill="LOOK_AT", landmark="poster"))
        st.replies = [_act_text(-160, 55, [""] * 6)]
        rt.act(_img(), preprocessed=True)
        # 历史存的是**正规化**动作串（normalize_action_text 会收掉尾部空格），
        # 语义上就是模型这一步的真实动作，不等于官方 NATIVE_NOOP。
        want = R.normalize_action_text(_act_text(-160, 55, [""] * 6))
        assert rt.hist[0]["act_text"] == want
        assert rt.hist[0]["act_text"] != G5.NATIVE_NOOP
        rt.close()

    def test_auto_mode_switching_skill_resets_history(self, serverz):
        """auto 下 FOLLOW_PATH -> LOOK_AT：system_prompt 变 -> 历史清空（天然干净）。"""
        rt, st = _mk(serverz, hist_action_mode="auto")
        rt.set_task(G5.Task(skill="FOLLOW_PATH"))
        st.replies = [_act_text(0, 0, ["W"] * 6)]
        rt.act(_img(), preprocessed=True)
        assert len(rt.hist) == 1 and rt.hist[0]["act_text"] == G5.NATIVE_NOOP
        out = rt.set_task(G5.Task(skill="LOOK_AT", landmark="poster"))
        assert out["system_prompt_changed"] is True
        assert rt.hist == []
        rt.close()

    def test_invalid_hist_action_mode_raises(self):
        with pytest.raises(ValueError):
            R.G5Runtime(server_url="http://127.0.0.1:1", hist_action_mode="bogus")

    def test_stateless_sends_only_system_and_user(self, serverz):
        """history_mode=stateless：连续 5 步 messages 恒为 [system, user]。"""
        rt, st = _mk(serverz, history_mode="stateless")
        # 生效窗口为 0（配置值保留用户意图，见 effective_* 的注释）
        assert rt.effective_n_history == 0 and rt.effective_max_turns == 0
        assert rt.stats()["n_history"] == 0 and rt.stats()["max_turns"] == 0
        st.replies = [_act_text(55, 0, ["W"] * 6)]
        for k in range(5):
            rt.act(_img(seed=k), preprocessed=True)
            msgs = st.requests[-1]["messages"]
            assert [m["role"] for m in msgs] == ["system", "user"], (
                "第 %d 步 messages 不是 [system, user]" % k)
            assert len(msgs) == 2
        assert rt.hist == [], "stateless 不写历史"
        rt.close()

    def test_stateless_emits_no_assistant_turn(self, serverz):
        """stateless 下连 assistant 预填轮都不存在（硬约定 5 照旧）。"""
        rt, st = _mk(serverz, history_mode="stateless")
        st.replies = [_act_text()]
        rt.act(_img(), preprocessed=True)
        body = st.requests[-1]
        assert all(m["role"] != "assistant" for m in body["messages"])
        assert body["messages"][-1]["role"] == "user"
        rt.close()


# ================================================================ 验收 4b：VQA 与动作采样解耦
class TestVqaSamplingDecoupling:
    """VQA 通道的采样参数必须与动作通道彻底解耦。

    背景（2026-12-14 实机）：UI 把动作 temperature 调到 0.3 后，ask_vqa() 复用动作通道的
    (presence_penalty=0.0, repeat_penalty=1.0, top_p=1.0, top_k=40) 会让 0.8B 在开放/中文
    问答下掉进复读死循环；改成 (1.0, 1.1, 0.8, 20) 后，T=0.0 与 T=0.7 都恢复流畅。
    """

    def test_defaults_are_independent(self):
        rt = R.G5Runtime(server_url="http://127.0.0.1:1")
        assert rt.temperature == 0.0
        assert rt.vqa_temperature == 0.0
        assert rt.vqa_presence_penalty == 1.0
        assert rt.vqa_repeat_penalty == 1.1
        assert rt.vqa_top_p == 0.8
        assert rt.vqa_top_k == 20
        rt.close()

    def test_act_keeps_hard_contracts_under_high_temperature(self, serverz):
        """temperature=0.8 时动作通道仍必须严守硬约定 4 / 6。"""
        rt, st = _mk(serverz, temperature=0.8)
        st.replies = [_act_text(55, 0, ["W"] * 6)]
        rt.act(_img(), preprocessed=True)
        body = st.requests[-1]
        assert body["temperature"] == 0.8
        assert body["presence_penalty"] == 0.0, "动作通道必须保持 0.0（硬约定 4）"
        assert body["frequency_penalty"] == 0.0
        assert body["repeat_penalty"] == 1.0
        assert body["stop"] == [G5.ACTION_END]
        assert "n_predict" not in body
        assert body["__raw_prompt"].endswith("<|im_start|>assistant\n<think>")
        rt.close()

    def test_vqa_ignores_action_temperature(self, serverz):
        """同实例（动作 T=0.8）调用 ask_vqa：必须用 vqa_temperature=0.0，不是 0.8。"""
        rt, st = _mk(serverz, temperature=0.8)
        st.replies = ["The path is clear ahead."]
        out = rt.ask_vqa(_img(), "is it clear?", preprocessed=True)
        body = st.requests[-1]
        assert body["temperature"] == 0.0, "VQA 不得继承动作通道的 0.8"
        assert body["temperature"] != rt.temperature
        assert body["presence_penalty"] == 1.0
        assert body["repeat_penalty"] == 1.1
        assert "stop" not in body, "VQA 模式不传 stop"
        assert "n_predict" not in body
        assert body["__raw_prompt"] == R.render_raw_qwen_prompt(body["messages"], prefill="")
        assert not body["__raw_prompt"].endswith("<think>")
        assert out["error"] is None
        rt.close()

    def test_vqa_temperature_zero_still_sends_penalties(self, serverz):
        """T=0 时仍必须传 presence / repeat 惩罚（中文贪心照样复读）。"""
        rt, st = _mk(serverz)
        st.replies = ["ok"]
        rt.ask_vqa(_img(), "q", preprocessed=True)
        body = st.requests[-1]
        assert body["temperature"] == 0.0
        assert body["presence_penalty"] == 1.0
        assert body["repeat_penalty"] == 1.1
        assert "top_k" not in body
        assert "top_p" not in body
        rt.close()

    def test_vqa_per_call_override_adds_top_p_top_k(self, serverz):
        """逐次覆写 temperature=0.7 时必须附带 top_p / top_k，且不动动作通道。"""
        rt, st = _mk(serverz)
        st.replies = ["ok"]
        rt.ask_vqa(_img(), "q", preprocessed=True, temperature=0.7)
        body = st.requests[-1]
        assert body["temperature"] == 0.7
        assert body["top_p"] == 0.8
        assert body["top_k"] == 20
        assert body["presence_penalty"] == 1.0
        assert body["repeat_penalty"] == 1.1
        assert rt.temperature == 0.0
        rt.close()

    def test_vqa_per_call_override_all_params(self, serverz):
        rt, st = _mk(serverz)
        st.replies = ["ok"]
        rt.ask_vqa(_img(), "q", preprocessed=True, temperature=0.5,
                   presence_penalty=0.4, repeat_penalty=1.05, top_p=0.9, top_k=50)
        body = st.requests[-1]
        assert body["temperature"] == 0.5
        assert body["presence_penalty"] == 0.4
        assert body["repeat_penalty"] == 1.05
        assert body["top_p"] == 0.9
        assert body["top_k"] == 50
        rt.close()

    def test_vqa_does_not_touch_action_history_or_temperature(self, serverz):
        """VQA 全程不得改动作历史，也不得改动作通道的 T。"""
        rt, st = _mk(serverz, temperature=0.2)
        st.replies = [_act_text(55, 0, ["W"] * 6)]
        rt.act(_img(), preprocessed=True)
        hist_before = [dict(h) for h in rt.hist]
        st.replies = ["answer"]
        rt.ask_vqa(_img(seed=9), "q", preprocessed=True)
        assert rt.hist == hist_before
        assert rt.temperature == 0.2
        assert rt.vqa_temperature == 0.0
        rt.close()

    def test_act_after_vqa_still_uses_action_params(self, serverz):
        """VQA 之后再 act，动作通道参数不能被 VQA 那一组污染。"""
        rt, st = _mk(serverz, temperature=0.0)
        st.replies = ["answer"]
        rt.ask_vqa(_img(), "q", preprocessed=True)
        st.replies = [_act_text()]
        rt.act(_img(), preprocessed=True)
        body = st.requests[-1]
        assert body["temperature"] == 0.0
        assert body["presence_penalty"] == 0.0
        assert body["repeat_penalty"] == 1.0
        assert body["stop"] == [G5.ACTION_END]
        rt.close()


# ================================================================ 验收 5：输出桥接
def _free_udp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return int(port)


def _decode_osc(packets):
    """解 OSC 包。用仓库既有的 `osc.decode_osc_packet`（桥接模块不 re-export 它）。"""
    from neko_anyadance_body.osc import decode_osc_packet
    out = []
    for p in packets:
        try:
            out.extend(decode_osc_packet(p))
        except Exception:  # noqa: BLE001 - 非 OSC 包（HMD 帧）直接跳过
            continue
    return out


class _UdpCollector:
    """收 UDP 包（HMD 帧 / OSC 包）的本地监听。"""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.05)
        self.port = self.sock.getsockname()[1]
        self.packets: list[bytes] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                data, _ = self.sock.recvfrom(65535)
            except (socket.timeout, OSError):
                continue
            self.packets.append(data)

    def drain(self, wait=0.25):
        time.sleep(wait)
        out = list(self.packets)
        self.packets.clear()
        return out

    def close(self):
        self._stop.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self._th.join(timeout=1.0)


class TestOutputBridge:
    @pytest.fixture()
    def bridge_mod(self):
        return pytest.importorskip("g5_output_bridge")

    def test_import_has_expected_symbols(self, bridge_mod):
        for name in ("OutputBridge", "DirectHmdOscSink", "BackendHttpSink"):
            assert hasattr(bridge_mod, name), "缺符号 %r" % name

    def test_dry_run_sends_nothing(self, bridge_mod):
        """默认 dry_run=True：一个真实 UDP 包都不发。"""
        hmd = _UdpCollector()
        osc = _UdpCollector()
        try:
            br = bridge_mod.OutputBridge(
                mode="direct", dry_run=True,
                hmd_host="127.0.0.1", hmd_port=hmd.port,
                osc_host="127.0.0.1", osc_port=osc.port,
            )
            out = br.send(dict(yaw_deg=12.0, correction_deg=-12.0, pitch_deg=5.0,
                               forward_axis=1.0, strafe_axis=0.0, backward=False,
                               stop=False))
            assert out.get("dry_run") is True
            assert hmd.drain(0.2) == [], "dry_run 不得发 HMD 帧"
            assert osc.drain(0.2) == [], "dry_run 不得发 OSC 包"
            br.close()
        finally:
            hmd.close()
            osc.close()

    def test_osc_vertical_encoding_when_live(self, bridge_mod):
        """非 dry_run 时必须真的发出 /input/Vertical，且值等于 forward_axis。"""
        hmd = _UdpCollector()
        osc = _UdpCollector()
        try:
            br = bridge_mod.OutputBridge(
                mode="direct", dry_run=False,
                hmd_host="127.0.0.1", hmd_port=hmd.port,
                osc_host="127.0.0.1", osc_port=osc.port,
            )
            br.send(dict(yaw_deg=0.0, correction_deg=0.0, pitch_deg=0.0,
                         forward_axis=0.75, strafe_axis=0.0, backward=False,
                         stop=False), hold_ms=300)
            addrs = _decode_osc(osc.drain(0.4))
            vertical = [m for m in addrs if m[0] == "/input/Vertical"]
            assert vertical, "/input/Vertical 未发出"
            assert any(abs(float(m[1][0]) - 0.75) < 1e-6 for m in vertical)
            br.close()
        finally:
            hmd.close()
            osc.close()

    def test_emergency_stop_zeroes_axes(self, bridge_mod):
        hmd = _UdpCollector()
        osc = _UdpCollector()
        try:
            br = bridge_mod.OutputBridge(
                mode="direct", dry_run=False,
                hmd_host="127.0.0.1", hmd_port=hmd.port,
                osc_host="127.0.0.1", osc_port=osc.port,
            )
            br.send(dict(yaw_deg=0.0, correction_deg=0.0, pitch_deg=0.0,
                         forward_axis=1.0, strafe_axis=0.5, backward=False,
                         stop=False), hold_ms=500)
            osc.drain(0.3)
            br.emergency_stop()
            decoded = _decode_osc(osc.drain(0.4))
            zeros = [m for m in decoded if m[0] == "/input/Vertical" and float(m[1][0]) == 0.0]
            assert zeros, "急停必须立刻把 /input/Vertical 归零"
            st = br.status()
            assert st["estop"] is True
            br.close()
        finally:
            hmd.close()
            osc.close()

    def test_hmd_pitch_sign_inverts(self, bridge_mod):
        """**关键符号**：G5 pitch_deg=+10（低头）-> euler_rotation(pitch_deg=-10)。"""
        hmd = _UdpCollector()
        osc = _UdpCollector()
        try:
            br = bridge_mod.OutputBridge(
                mode="direct", dry_run=False,
                hmd_host="127.0.0.1", hmd_port=hmd.port,
                osc_host="127.0.0.1", osc_port=osc.port, rate_hz=60.0,
            )
            br.send(dict(yaw_deg=0.0, correction_deg=0.0, pitch_deg=10.0,
                         forward_axis=0.0, strafe_axis=0.0, backward=False,
                         stop=False), hold_ms=200)
            pkts = hmd.drain(0.6)
            assert pkts, "未发出 HMD 帧"
            got = None
            for p in pkts:
                obj = json.loads(p.decode("utf-8"))
                rot = obj.get("devices", {}).get("hmd", {}).get("pose", {}).get("rotation_xyzw")
                if rot:
                    got = rot
            assert got is not None, "HMD 帧里没有 rotation_xyzw"
            from neko_anyadance_body.scheduler import BodyScheduler
            euler = BodyScheduler._quat_to_euler_deg(tuple(got))
            assert euler["pitch_deg"] < -1.0, (
                "G5 pitch_deg=+10（低头）应得到 scheduler pitch_deg 约 -10，实得 %r"
                % (euler["pitch_deg"],))
            br.close()
        finally:
            hmd.close()
            osc.close()

    def test_hmd_pitch_clamped(self, bridge_mod):
        br = bridge_mod.OutputBridge(mode="direct", dry_run=True)
        br.send(dict(yaw_deg=0.0, correction_deg=0.0, pitch_deg=200.0,
                     forward_axis=0.0, strafe_axis=0.0, backward=False, stop=False))
        st = br.status()
        assert -45.0001 <= float(st["pitch_deg"]) <= 45.0001, \
            "俯仰必须限幅到 [-45, +45]"
        br.close()

    def test_reset_pitch_returns_level(self, bridge_mod):
        br = bridge_mod.OutputBridge(mode="direct", dry_run=True)
        br.send(dict(yaw_deg=0.0, correction_deg=0.0, pitch_deg=20.0,
                     forward_axis=0.0, strafe_axis=0.0, backward=False, stop=False))
        assert abs(float(br.status()["pitch_deg"])) > 1.0
        br.reset_pitch()
        assert abs(float(br.status()["pitch_deg"])) < 1e-6
        br.close()

    def test_yaw_correction_negated(self, bridge_mod):
        """G5 yaw=+12（右转）-> scheduler correction_deg=-12（左正右负）。"""
        br = bridge_mod.OutputBridge(mode="direct", dry_run=True)
        br.send(dict(yaw_deg=12.0, correction_deg=-12.0, pitch_deg=0.0,
                     forward_axis=0.0, strafe_axis=0.0, backward=False, stop=False))
        st = br.status()
        # status.yaw_deg 是 HMD 累加器（scheduler 口径，左正）：G5 右转 +12 必须落成 -12
        assert float(st["yaw_deg"]) == pytest.approx(-12.0, abs=0.05), \
            "G5 x_mille>0 = 右转，HMD 累加器必须记成 -12（scheduler 左正）"
        hmd_cmd = [c for c in st["last_commands"] if c.get("channel") == "hmd"][0]
        assert float(hmd_cmd["yaw_deg"]) == pytest.approx(-12.0, abs=0.05)
        # 四元数也要对上：yaw=-12 度 -> y = sin(-6°) ≈ -0.1045
        import math as _m
        assert float(hmd_cmd["rotation_xyzw"][1]) == pytest.approx(
            _m.sin(_m.radians(-6.0)), abs=1e-3)
        br.close()

    def test_backend_mode_reports_no_pitch(self, bridge_mod):
        """模式 B 无法控制 HMD pitch —— 必须如实返回，不能撒谎。"""
        br = bridge_mod.OutputBridge(mode="backend", dry_run=True,
                                     base_url="http://127.0.0.1:1")
        out = br.reset_pitch()
        assert out.get("ok") is False
        assert "pitch" in str(out.get("reason", "")).lower()
        br.close()


# ================================================================ 验收 6：测试 UI 的 HTTP API
def g5_ui_html() -> str:
    """取 UI 的最终单页 HTML（含内联 JS）。"""
    ui_mod = pytest.importorskip("g5_test_ui")
    return ui_mod.HTML_PAGE


def _png_b64(w=448, h=256, seed=0):
    """一张真实可解码的 PNG（UI 的 upload 源要过 Pillow 解码）。"""
    import base64
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(_img(w, h, seed)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestUiHttpApi:
    """把 UI 的 App 装进一个临时 HTTP server 跑（端口由内核分配，不占硬编码端口）。"""

    @pytest.fixture()
    def ui(self, serverz):
        ui_mod = pytest.importorskip("g5_test_ui")
        state, szport = serverz
        app = ui_mod.build_app(server_url="http://127.0.0.1:%d" % szport)
        httpd = ui_mod.AppServer(("127.0.0.1", 0), ui_mod.Handler, app)
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        url = "http://127.0.0.1:%d" % httpd.server_address[1]
        try:
            yield app, url, state
        finally:
            app.shutdown()
            httpd.shutdown()
            httpd.server_close()

    @staticmethod
    def _get(url, path, timeout=15.0):
        import urllib.request
        with urllib.request.urlopen(url + path, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    @staticmethod
    def _post(url, path, body=None, timeout=30.0):
        import urllib.error
        import urllib.request
        data = json.dumps(body or {}).encode("utf-8")
        req = urllib.request.Request(url + path, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8") or "{}")

    def _upload(self, url, seed=0):
        return self._post(url, "/api/upload", {"image": _png_b64(seed=seed)})

    # ---------------------------------------------------------- 状态与配置
    def test_state_endpoint(self, ui):
        app, url, _ = ui
        status, body = self._get(url, "/api/state")
        assert status == 200
        for key in ("config", "preview_prompt", "stats", "bridge", "dry_run",
                    "loop", "sources", "skills", "serverz", "collector"):
            assert key in body, "/api/state 缺字段 %r" % key
        assert "system_prompt" in body["preview_prompt"]
        assert "user_text" in body["preview_prompt"]
        assert "GOTO" in body["skills"]

    def test_state_reports_bridge_and_serverz(self, ui):
        app, url, _ = ui
        _, body = self._get(url, "/api/state")
        assert "mode" in body["bridge"]
        assert "estop" in body["bridge"]
        assert "running" in body["serverz"]

    def test_config_update(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/config", {
            "temperature": 0.3, "max_tokens": 128, "hz": 5.0,
        })
        assert status == 200
        assert body["ok"] is True
        _, st = self._get(url, "/api/state")
        assert float(st["config"]["temperature"]) == 0.3
        assert int(st["config"]["max_tokens"]) == 128
        assert float(st["config"]["hz"]) == 5.0

    def test_config_hist_action_mode_is_structural(self, ui):
        """hist_action_mode 是结构性参数：热更新必须清历史并回报 history_reset。"""
        app, url, state = ui
        state.replies = [_act_text(55, 0, ["W"] * 6)]
        self._upload(url)
        self._post(url, "/api/step", {})
        _, before = self._get(url, "/api/state")
        assert before["stats"]["history_len"] >= 1
        status, body = self._post(url, "/api/config", {"hist_action_mode": "noop"})
        assert status == 200
        assert body["ok"] is True
        assert body["history_reset"] is True, "hist_action_mode 改动必须清历史"
        assert "hist_action_mode" in body["applied"]
        assert body["history_len"] == 0
        _, st = self._get(url, "/api/state")
        assert st["config"]["hist_action_mode"] == "noop"
        assert st["stats"]["history_len"] == 0

    def test_config_hist_action_mode_switch_to_real(self, ui):
        app, url, state = ui
        state.replies = [_act_text(160, 0, ["W"] * 6)]
        self._upload(url)
        self._post(url, "/api/config", {"hist_action_mode": "real"})
        self._post(url, "/api/step", {})
        _, st = self._get(url, "/api/state")
        assert st["config"]["hist_action_mode"] == "real"
        assert st["stats"]["hist_action_mode"] == "real"
        assert st["stats"]["history_len"] >= 1

    def test_config_stateless_is_structural(self, ui):
        """切到 stateless 也属结构性改动：清历史。"""
        app, url, state = ui
        state.replies = [_act_text()]
        self._upload(url)
        self._post(url, "/api/step", {})
        status, body = self._post(url, "/api/config", {"history_mode": "stateless"})
        assert status == 200
        assert body["history_reset"] is True
        assert body["history_len"] == 0
        _, st = self._get(url, "/api/state")
        assert st["config"]["history_mode"] == "stateless"
        assert "stateless" in st["history_modes"]

    def test_config_vqa_soft_params_never_reset_history(self, ui):
        """VQA 采样参数是软参数：改它们绝不能清动作历史。"""
        app, url, state = ui
        state.replies = [_act_text(55, 0, ["W"] * 6)]
        self._upload(url)
        self._post(url, "/api/step", {})
        _, before = self._get(url, "/api/state")
        hist_before = before["stats"]["history_len"]
        assert hist_before >= 1
        payload = {"vqa_temperature": 0.7, "vqa_presence_penalty": 1.2,
                   "vqa_repeat_penalty": 1.15, "vqa_top_p": 0.85, "vqa_top_k": 25}
        status, body = self._post(url, "/api/config", payload)
        assert status == 200
        assert body["ok"] is True
        assert body["history_reset"] is False, "VQA 软参数不得清历史"
        assert body["structural_keys"] == []
        _, after = self._get(url, "/api/state")
        assert after["stats"]["history_len"] == hist_before
        cfg = after["config"]
        assert float(cfg["vqa_temperature"]) == 0.7
        assert float(cfg["vqa_presence_penalty"]) == 1.2
        assert float(cfg["vqa_repeat_penalty"]) == 1.15
        assert float(cfg["vqa_top_p"]) == 0.85
        assert int(cfg["vqa_top_k"]) == 25

    def test_config_vqa_params_reach_ask_vqa(self, ui):
        """热更新后的 VQA 参数必须真的出现在 ask_vqa 的请求体里。"""
        app, url, state = ui
        self._post(url, "/api/config", {"vqa_temperature": 0.6,
                                        "vqa_presence_penalty": 0.9,
                                        "vqa_repeat_penalty": 1.08,
                                        "vqa_top_p": 0.75, "vqa_top_k": 30})
        self._upload(url)
        state.replies = ["Go left here."]
        status, body = self._post(url, "/api/vqa", {"question": "which way?"})
        assert status == 200
        assert body["ok"] is True, body.get("error")
        req = state.requests[-1]
        assert req["temperature"] == 0.6
        assert req["presence_penalty"] == 0.9
        assert req["repeat_penalty"] == 1.08
        assert req["top_p"] == 0.75
        assert req["top_k"] == 30
        assert "stop" not in req
        assert "n_predict" not in req

    def test_config_rejects_bad_hist_action_mode(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/config", {"hist_action_mode": "bogus"})
        assert status == 400
        assert "error" in body

    def test_config_rejects_bad_vqa_values(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/config", {"vqa_top_p": 5.0})
        assert status == 400
        assert "error" in body

    def test_defaults_exposed_in_state(self, ui):
        """UI 默认值必须是新的 [3, 8] / auto / 280 / VQA 那一组。"""
        app, url, _ = ui
        _, st = self._get(url, "/api/state")
        cfg = st["config"]
        assert int(cfg["n_history"]) == 3
        assert int(cfg["max_turns"]) == 8
        assert int(cfg["hist_img"]) == 3
        assert cfg["hist_action_mode"] == "auto"
        assert int(cfg["send_hold_ms"]) == 280
        assert float(cfg["vqa_temperature"]) == 0.0
        assert float(cfg["vqa_presence_penalty"]) == 1.0
        assert float(cfg["vqa_repeat_penalty"]) == 1.1
        assert float(cfg["vqa_top_p"]) == 0.8
        assert int(cfg["vqa_top_k"]) == 20
        assert "hist_action_modes" in st
        assert set(st["hist_action_modes"]) == {"auto", "noop", "real"}

    def test_params_note_lists_hist_action_mode(self, ui):
        """静态提示与每帧刷新的 JS 文案必须都列出 hist_action_mode。

        这两处曾不一致：HTML 静态行列了它、JS 每帧刷新却只列到 hist_img，
        结果页面上看到的是缺项的那份，让人误以为 hist_action_mode 是软参数。
        """
        html = g5_ui_html()
        notes = [ln for ln in html.splitlines()
                 if "结构性参数" in ln]
        assert len(notes) >= 2, "应同时存在静态提示与 JS 刷新文案"
        for ln in notes:
            assert "hist_action_mode" in ln, (
                "这条提示漏列 hist_action_mode：%r" % ln.strip()[:120])
    def test_html_exposes_new_controls(self, ui):
        """页面必须真的暴露 hist_action_mode 下拉与 VQA 采样输入。"""
        import urllib.request
        app, url, _ = ui
        with urllib.request.urlopen(url + "/", timeout=15) as r:
            html = r.read().decode("utf-8")
        for marker in ("selHistActionMode", "hist_action_mode",
                       "inpVqaTemp", "inpVqaPresence", "inpVqaRepeat",
                       "inpVqaTopP", "inpVqaTopK", "btnApplyVqa",
                       "stateless", "inpSendHold"):
            assert marker in html, "页面缺 %r" % marker
    def test_config_rejects_bad_values(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/config", {"temperature": 99.0})
        assert status == 400
        assert "error" in body

    # ---------------------------------------------------------- 提示词预览
    def test_preview_does_not_mutate_active_prompt(self, ui):
        """`/api/preview` 只渲染、不落地（否则每点一次预览就换掉任务板）。"""
        app, url, _ = ui
        _, before = self._get(url, "/api/state")
        prompt_before = before["preview_prompt"]["system_prompt"]
        status, body = self._post(url, "/api/preview", {
            "skill": "STOP", "landmark": "nothing", "side": "", "rem_dist": None,
        })
        assert status == 200
        assert body["ok"] is True
        assert "system_prompt" in body and "user_text" in body
        assert body["system_prompt"] != prompt_before, "预览应渲染新任务板"
        _, after = self._get(url, "/api/state")
        assert after["preview_prompt"]["system_prompt"] == prompt_before, \
            "预览不得改变生效中的任务板"

    def test_preview_custom_objective(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/preview", {
            "skill": "GOTO", "landmark": "tent", "side": "", "rem_dist": 5.0,
            "custom_objective": "Walk to the red tent and wait.",
        })
        assert status == 200
        assert "Walk to the red tent and wait." in body["system_prompt"]
        assert "**Game Rules**" in body["system_prompt"], "自定义 Objective 必须保骨架"

    def test_preview_custom_system_prompt(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/preview", {
            "skill": "GOTO", "custom_system_prompt": "ONLY THIS",
        })
        assert status == 200
        assert body["system_prompt"] == "ONLY THIS"

    # ---------------------------------------------------------- 任务板
    def test_task_endpoint_applies(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/task", {
            "skill": "GOTO", "landmark": "lantern", "side": "", "rem_dist": 6.0,
        })
        assert status == 200
        assert body["ok"] is True
        assert body["system_prompt_changed"] is True
        _, st = self._get(url, "/api/state")
        assert st["preview_prompt"]["task"]["skill"] == "GOTO"
        assert st["preview_prompt"]["task"]["landmark"] == "lantern"

    def test_task_rem_dist_only_keeps_history(self, ui):
        """仅改 rem_dist 不得清历史（与 G5Runtime.set_task 的智能缓存判定一致）。"""
        app, url, state = ui
        state.replies = [_act_text(0, 0, ["W"] * 3)]
        self._upload(url)
        self._post(url, "/api/task", {"skill": "GOTO", "landmark": "tent", "rem_dist": 8.0})
        self._post(url, "/api/step", {})
        _, mid = self._get(url, "/api/state")
        assert mid["stats"]["history_len"] >= 1
        resets_before = mid["stats"]["resets"]
        status, body = self._post(url, "/api/task", {"rem_dist": 4.0})
        assert status == 200
        assert body["system_prompt_changed"] is False
        assert body["history_reset"] is False
        _, after = self._get(url, "/api/state")
        assert after["stats"]["history_len"] >= 1, "仅改 rem_dist 不得清历史"
        assert after["stats"]["resets"] == resets_before

    def test_task_invalid_skill_returns_400(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/task", {"skill": "NOT_A_SKILL"})
        assert status == 400
        assert "error" in body

    def test_reset_history_endpoint(self, ui):
        app, url, state = ui
        state.replies = [_act_text()]
        self._upload(url)
        self._post(url, "/api/step", {})
        _, before = self._get(url, "/api/state")
        assert before["stats"]["history_len"] >= 1
        status, body = self._post(url, "/api/reset_history", {})
        assert status == 200
        _, after = self._get(url, "/api/state")
        assert after["stats"]["history_len"] == 0

    # ---------------------------------------------------------- 单步推理
    def test_upload_and_frame(self, ui):
        app, url, _ = ui
        status, body = self._upload(url)
        assert status == 200
        assert body["ok"] is True
        assert (body["width"], body["height"]) == (448, 256)
        status, frame = self._post(url, "/api/frame", {})
        assert status == 200
        assert frame["ok"] is True
        assert frame["policy_width"] == 448 and frame["policy_height"] == 256

    def test_frame_jpeg_endpoint(self, ui):
        import urllib.request
        app, url, _ = ui
        self._upload(url)
        with urllib.request.urlopen(url + "/api/frame.jpg", timeout=15) as r:
            assert r.status == 200
            assert r.headers.get_content_type() == "image/jpeg"
            blob = r.read()
        assert blob[:2] == b"\xff\xd8", "应返回 JPEG"

    def test_step_endpoint_runs_inference(self, ui):
        app, url, state = ui
        state.replies = [_act_text(55, 0, ["W"] * 6)]
        self._upload(url)
        status, body = self._post(url, "/api/step", {})
        assert status == 200
        assert body["ok"] is True, body.get("error")
        action = body["action"]
        assert action["x5"] == 1
        assert action["forward_axis"] == 1.0
        assert action["parsed"] is True
        assert "latency_ms" in action
        assert body["send"] is not None, "dry_run 下也必须返回下发记录"
        assert body["log_entry"]["dry_run"] is True

    def test_step_without_frame_is_graceful(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/step", {})
        assert status == 200
        assert body["ok"] is False
        assert body["error"], "没有帧时必须给出明确原因"

    def test_log_endpoint(self, ui):
        app, url, state = ui
        state.replies = [_act_text()]
        self._upload(url)
        self._post(url, "/api/step", {})
        status, body = self._get(url, "/api/log")
        assert status == 200
        assert isinstance(body, (list, dict))

    # ---------------------------------------------------------- VQA
    def test_vqa_endpoint(self, ui):
        app, url, state = ui
        state.replies = ["The open lane is on the right."]
        self._upload(url)
        status, body = self._post(url, "/api/vqa", {"question": "which way is open?"})
        assert status == 200
        assert body["ok"] is True, body.get("error")
        assert body["pred_side"] == "right"
        assert body["action_leak"] is False
        assert "latency_ms" in body

    def test_vqa_requires_question(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/vqa", {})
        assert status == 400
        assert "error" in body

    # ---------------------------------------------------------- 安全
    def test_estop_endpoint_locks(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/estop", {})
        assert status == 200
        assert body.get("ok") is True
        _, st = self._get(url, "/api/state")
        assert st["bridge"]["estop"] is True
        assert st["bridge"]["locked"] is True

    def test_estop_then_step_is_blocked(self, ui):
        """急停闩锁期间，推理可以跑但下发必须被挡住。"""
        app, url, state = ui
        state.replies = [_act_text(160, 0, ["W"] * 6)]
        self._upload(url)
        self._post(url, "/api/estop", {})
        status, body = self._post(url, "/api/step", {})
        assert status == 200
        send = body["send"] or {}
        assert send.get("ok") is not True or send.get("blocked") is True, \
            "急停闩锁期间下发必须被挡住"

    def test_pitch_reset_endpoint(self, ui):
        app, url, _ = ui
        status, body = self._post(url, "/api/pitch_reset", {})
        assert status == 200
        assert isinstance(body, dict)
        assert "ok" in body

    def test_dry_run_toggle(self, ui):
        app, url, _ = ui
        _, st = self._get(url, "/api/state")
        assert st["dry_run"] is True, "默认必须是 dry_run"
        status, body = self._post(url, "/api/dry_run", {"dry_run": False})
        assert status == 200
        assert body["dry_run"] is False
        _, st = self._get(url, "/api/state")
        assert st["dry_run"] is False
        self._post(url, "/api/dry_run", {"dry_run": True})
        _, st = self._get(url, "/api/state")
        assert st["dry_run"] is True

    # ---------------------------------------------------------- 降级与容错
    def test_health_and_warmup_degrade_gracefully(self, ui):
        """serverz 不在线时必须优雅返回，不能 500。"""
        app, url, _ = ui
        status, body = self._post(url, "/api/health", {})
        assert status == 200
        assert "ok" in body
        status, body = self._post(url, "/api/warmup", {})
        assert status == 200
        assert "ok" in body

    def test_index_html(self, ui):
        import urllib.request
        app, url, _ = ui
        with urllib.request.urlopen(url + "/", timeout=15) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
        assert "E-STOP" in html or "E_STOP" in html or "estop" in html.lower()
        for marker in ("GOTO", "FOLLOW_PATH", "PASS_BY", "LOOK_AT", "STOP", "EXPLORE"):
            assert marker in html, "技能按钮缺 %r" % marker
        assert "Dry" in html or "dry" in html
        assert "VQA" in html or "vqa" in html
        assert "<script" in html

    def test_bad_json_returns_400(self, ui):
        import urllib.error
        import urllib.request
        app, url, _ = ui
        req = urllib.request.Request(url + "/api/task", data=b"not json", method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                assert r.status == 400
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

    def test_unknown_path_404(self, ui):
        import urllib.error
        import urllib.request
        app, url, _ = ui
        try:
            urllib.request.urlopen(url + "/api/nope", timeout=10)
            raise AssertionError("未知路径应 404")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404

# ================================================================ 遥测与收尾
class TestStatsAndLifecycle:
    def test_stats_percentiles(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        for k in range(5):
            rt.act(_img(seed=k), preprocessed=True)
        stats = rt.stats()
        assert stats["n"] == 5
        assert stats["p50"] is not None and stats["p95"] is not None
        assert stats["p95"] >= stats["p50"]
        assert stats["history_len"] == 5
        assert stats["history_mode"] == "batch_evict"
        rt.close()

    def test_cache_hit_rate_from_timings(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        st.timings = {"cache_n": 800, "prompt_n": 200}
        rt.act(_img(), preprocessed=True)
        st.timings = {"cache_n": 900, "prompt_n": 100}
        rt.act(_img(seed=1), preprocessed=True)
        stats = rt.stats()
        assert stats["cache_hit_rate"] == pytest.approx(1700.0 / 2000.0, rel=1e-4)
        rt.close()

    def test_warmup_does_not_pollute(self, serverz):
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        rt.act(_img(), preprocessed=True)
        hist_before = len(rt.hist)
        calls_before = rt.n_calls
        res = rt.warmup()
        assert res["ok"] is True
        assert len(rt.hist) == hist_before
        assert rt.n_calls == calls_before
        rt.close()

    def test_health_ok_when_server_up(self, serverz):
        rt, st = _mk(serverz)
        out = rt.health()
        assert out["ok"] is True
        rt.close()

    def test_health_reports_down(self):
        rt = R.G5Runtime(server_url="http://127.0.0.1:%d" % _free_udp_port(), timeout=0.2)
        out = rt.health()
        assert out["ok"] is False
        rt.close()

    def test_preprocessed_false_resizes(self, serverz):
        """`preprocessed=False` 必须先把 1080x606 缩到 448x256 再送。"""
        rt, st = _mk(serverz)
        st.replies = [_act_text()]
        big = np.random.default_rng(0).integers(0, 255, (606, 1080, 3), dtype=np.uint8)
        rt.act(big, preprocessed=False)      # 不抛就说明 resize 生效
        assert len(rt.hist) == 1
        rt.close()

    def test_resize_geometry_matches_policy_resize(self):
        """运行时用的 resize 必须就是训练/推理那份 `policy_resize.to_policy_rgb`。"""
        from policy_resize import to_policy_rgb as ref
        big = np.random.default_rng(2).integers(0, 255, (606, 1080, 3), dtype=np.uint8)
        got = R._to_policy_rgb(big, R.POLICY_SIZE)
        want = ref(big, R.POLICY_SIZE)
        assert got.shape == (256, 448, 3) == want.shape
        assert np.array_equal(got, want), "resize 几何漂移了（训练/推理必须同一份）"

    def test_close_is_idempotent(self, serverz):
        rt, st = _mk(serverz)
        rt.close()
        rt.close()

