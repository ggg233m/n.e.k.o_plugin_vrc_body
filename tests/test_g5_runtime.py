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

    def test_default_window_is_3_6(self):
        """默认窗口改成 [3, 6]（G6）：严格 3+3 最高 6 帧循环。

        n_history=3 + hist_img=3 历史 + 当前帧 = 4~6 帧，max_turns=6 恰好封顶；
        max_turns 必须 > n_history（batch_evict 硬约束）。
        """
        rt = R.G5Runtime(server_url="http://127.0.0.1:1")
        assert rt.history_mode == "batch_evict"
        assert rt.n_history == 3
        assert rt.max_turns == 6
        assert rt.hist_img == 3
        assert rt.max_turns == rt.n_history + rt.hist_img, "必须是严格 3+3"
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

    def test_auto_mode_noop_for_look_at_too(self, serverz):
        """auto：G6 起 LOOK_AT 也写 NOOP（取消例外，避免开环抄历史死转）。

        旧行为（LOOK_AT 保留真实动作）会让原地扫视一路累加同号转角 -> 死转。
        需要真实历史做对照实验请显式传 hist_action_mode="real"。
        """
        rt, st = _mk(serverz, hist_action_mode="auto")
        rt.set_task(G5.Task(skill="LOOK_AT", landmark="poster"))
        st.replies = [_act_text(-160, 55, [""] * 6)]
        rt.act(_img(), preprocessed=True)
        assert R.HIST_ACTION_REAL_SKILLS == (), "auto 档不应再有真实动作例外"
        assert rt.hist[0]["act_text"] == G5.NATIVE_NOOP, \
            "auto 档下 LOOK_AT 也必须写 NATIVE_NOOP"
        # 真实动作仍保留在 real_act_text，供 real 档/审计使用
        assert rt.hist[0]["real_act_text"] == R.normalize_action_text(
            _act_text(-160, 55, [""] * 6))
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

    def test_hmd_pitch_sign_inverts(self, bridge_mod):
        """**关键符号**：G5 pitch_deg=+10（低头）-> euler_rotation(pitch_deg=-10)。"""
        hmd = _UdpCollector()
        osc = _UdpCollector()
        try:
            br = bridge_mod.OutputBridge(
                mode="direct", dry_run=False,
                hmd_host="127.0.0.1", hmd_port=hmd.port,
                osc_host="127.0.0.1", osc_port=osc.port,
                smooth_ms=0.0)
            # 输入是 G5 语义的 pitch_deg（正=低头）；桥接层内部翻成 hmd_pitch_deg
            br.send({"pitch_deg": 10.0, "yaw_deg": 0.0}, hold_ms=200)
            import time as _t
            _t.sleep(0.12)
            # HMD 帧是 JSON（protocol.encode_head_frame），取最后一帧验符号
            frames = list(hmd.packets)
            assert frames, "必须发出 HMD 帧"
            import json as _j
            doc = _j.loads(frames[-1].decode("utf-8", "replace"))
            quat = doc["devices"]["hmd"]["pose"]["rotation_xyzw"]
            _pitch = bridge_mod._quat_to_euler_deg(quat)["pitch_deg"]
            br.close()
            assert abs(_pitch - (-10.0)) < 1.5, \
                "pitch_deg=+10(低头) 应编码成 euler pitch=-10，实际 %.2f" % _pitch
        finally:
            try:
                osc.close()
            except Exception:
                pass
            try:
                hmd.close()
            except Exception:
                pass


# ---------------------------------------------------------------- 17: v7 实机接线 (2026-12-15)
def _ui():
    import importlib
    return importlib.import_module("g5_test_ui")


def test_ui_default_cadence_is_200_backward_compatible():
    """默认必须仍是 200ms，保证既有实机行为不变。"""
    UI = _ui()
    cfg = UI.DEFAULT_CONFIG
    assert int(cfg["cadence_ms"]) == 200
    assert int(cfg["send_hold_ms"]) == 280


def test_ui_make_runtime_passes_cadence():
    """_make_runtime 必须把 cadence_ms 传给 G5Runtime（否则 UI 永远跑 200ms）。"""
    import inspect as _i
    UI = _ui()
    src = _i.getsource(UI.App._make_runtime)
    assert 'cadence_ms=int(cfg["cadence_ms"])' in src


def test_ui_runtime_switches_v7_tables():
    """cadence=400 必须切到 V7_YAW/PITCH_TABLE。"""
    import json as _j
    UI = _ui()
    R = __import__("g5_runtime")
    out = {}
    for cad in (200, 400):
        cfg = _j.loads(_j.dumps(UI.DEFAULT_CONFIG))
        cfg["cadence_ms"] = cad
        if cad == 400:
            cfg["yaw_table"] = dict(R.V7_YAW_TABLE)
            cfg["pitch_table"] = dict(R.V7_PITCH_TABLE)
        rt = R.G5Runtime(
            server_url=cfg["server_url"], history_mode=cfg["history_mode"],
            n_history=int(cfg["n_history"]), max_turns=int(cfg["max_turns"]),
            hist_img=int(cfg["hist_img"]), hist_action_mode=str(cfg["hist_action_mode"]),
            append_hist_img=bool(cfg["append_hist_img"]),
            temperature=float(cfg["temperature"]), max_tokens=int(cfg["max_tokens"]),
            image_format=str(cfg["image_format"]), jpeg_quality=int(cfg["jpeg_quality"]),
            timeout=float(cfg["timeout"]), top_k=int(cfg["top_k"]),
            cadence_ms=int(cfg["cadence_ms"]),
            yaw_table={int(k): float(v) for k, v in cfg["yaw_table"].items()},
            pitch_table={int(k): float(v) for k, v in cfg["pitch_table"].items()},
            pitch_deadband_deg=float(cfg["pitch_deadband_deg"]),
            pitch_soft_limit_deg=float(cfg["pitch_soft_limit_deg"]),
            vqa_temperature=float(cfg["vqa_temperature"]),
            vqa_presence_penalty=float(cfg["vqa_presence_penalty"]),
            vqa_repeat_penalty=float(cfg["vqa_repeat_penalty"]),
            vqa_top_p=float(cfg["vqa_top_p"]), vqa_top_k=int(cfg["vqa_top_k"]))
        out[cad] = (rt.cadence_ms, dict(rt.yaw_table))
        rt.close()
    assert out[200][0] == 200 and out[400][0] == 400
    assert out[200][1] == dict(R.DEFAULT_YAW_TABLE)
    assert out[400][1] == dict(R.V7_YAW_TABLE)


def test_ui_effective_hold_ms_never_shorter_than_beat():
    """400ms 档位 hold 必须 >= 一拍，否则后半拍会被后续中性帧顶掉。"""
    import json as _j
    UI = _ui()

    class _F:
        pass

    for cad, lo in ((200, 280), (400, 420)):
        o = _F()
        o._cfg = _j.loads(_j.dumps(UI.DEFAULT_CONFIG))
        o._cfg["cadence_ms"] = cad
        got = UI.App._effective_hold_ms(o)
        assert got >= lo, "cadence=%d 时 hold=%d < %d" % (cad, got, lo)
        assert got >= cad, "hold 必须 >= 节拍"
    # 200ms 保持旧值不变
    o = _F(); o._cfg = _j.loads(_j.dumps(UI.DEFAULT_CONFIG))
    assert UI.App._effective_hold_ms(o) == 280


def test_ui_cadence_rejects_illegal_value():
    """cadence_ms 只接受 200 / 400。"""
    import json as _j
    UI = _ui()
    app = UI.App.__new__(UI.App)
    app._lock = __import__("threading").RLock()
    app._cfg = _j.loads(_j.dumps(UI.DEFAULT_CONFIG))
    for bad in (300, 100, 0):
        try:
            app.update_config({"cadence_ms": bad})
        except Exception:
            continue
        raise AssertionError("cadence_ms=%s 应被拒" % bad)


def test_ui_bridge_smooth_follows_cadence():
    """make_bridge 必须把 smooth_ms 递给 DirectHmdOscSink（否则 2.5Hz 抽搐）。"""
    import json as _j
    UI = _ui()
    for cad, want in ((200, 0.200), (400, 0.400)):
        cfg = _j.loads(_j.dumps(UI.DEFAULT_CONFIG))
        cfg["bridge_mode"] = "direct"
        cfg["dry_run"] = True
        cfg["cadence_ms"] = cad
        b, reason = UI.make_bridge(cfg)
        assert b.__class__.__name__ == "OutputBridge", reason
        sink = b._sink
        assert sink.__class__.__name__ == "DirectHmdOscSink"
        assert abs(float(sink.smooth_s) - want) < 1e-6, \
            "cadence=%d smooth_s=%.4f 期望 %.4f" % (cad, sink.smooth_s, want)
        b.close()


def test_ui_bridge_backend_mode_not_broken():
    """backend 模式不能因 smooth_ms 参数崩溃（BackendHttpSink 没有该参数）。"""
    import json as _j
    UI = _ui()
    cfg = _j.loads(_j.dumps(UI.DEFAULT_CONFIG))
    cfg["bridge_mode"] = "backend"
    cfg["dry_run"] = True
    cfg["cadence_ms"] = 400
    b, reason = UI.make_bridge(cfg)
    assert b.__class__.__name__ == "OutputBridge", reason
    assert b._sink.__class__.__name__ == "BackendHttpSink"
    b.close()


def test_ui_sink_kwargs_not_dropped():
    """OutputBridge 有 **sink_kwargs，旧过滤会让 hmd_port/rate_hz 全丢，必须不丢。"""
    import json as _j
    UI = _ui()
    cfg = _j.loads(_j.dumps(UI.DEFAULT_CONFIG))
    cfg["bridge_mode"] = "direct"
    cfg["dry_run"] = True
    cfg["hmd_port"] = 39570
    b, _ = UI.make_bridge(cfg)
    sink = b._sink
    assert int(getattr(sink, "hmd_port", -1)) == 39570, "hmd_port 被丢弃了"
    assert float(getattr(sink, "rate_hz", 0.0)) > 1.0, "rate_hz 被丢弃了"
    b.close()


def test_bridge_interpolation_is_linear():
    """smooth_ms>0 时 HMD 转角必须在拍内线性推进（0 -> 全量）。"""
    import math as _m
    import time as _t
    OB = __import__("g5_output_bridge")
    sink = OB.DirectHmdOscSink(dry_run=True, smooth_ms=400.0, rate_hz=60.0)
    try:
        sink.yaw_rad += _m.radians(24.0)
        sink._ramp_from_yaw = 0.0
        sink._ramp_from_pitch = 0.0
        got = []
        for frac in (0.0, 0.5, 1.0):
            sink._ramp_t0 = _t.perf_counter() - frac * sink.smooth_s
            y, _p = sink._interpolated_angles_rad()
            got.append(round(_m.degrees(y), 2))
        assert got[0] == 0.0, got
        assert abs(got[1] - 12.0) < 1.5, got
        assert abs(got[2] - 24.0) < 0.5, got
    finally:
        sink.close()

def test_ui_html_has_cadence_control():
    """UI 必须真的渲染出 cadence_ms 控件（否则后端接线用户也设不了）。"""
    UI = _ui()
    html = UI.HTML_PAGE
    assert 'id="selCadence"' in html, "缺少 cadence_ms 下拉"
    assert 'value="400"' in html and 'value="200"' in html
    assert ".row.four" in html, "缺少四列布局 CSS"


def test_ui_js_submits_and_syncs_cadence():
    """前端必须把 cadence_ms 提交上去，并在刷新时回填。"""
    UI = _ui()
    html = UI.HTML_PAGE
    assert 'cadence_ms: Number($("selCadence").value)' in html
    assert "cfg.cadence_ms" in html
    assert "CADENCE_TABLES" in html, "缺少节拍->表的联动"


def test_ui_api_accepts_cadence_roundtrip():
    """HTTP 层：POST cadence_ms=400 应生效且被标为结构性变更。"""
    import json as _j
    import threading
    import urllib.request as _u
    UI = _ui()
    app = UI.build_app()
    srv = UI.AppServer(("127.0.0.1", 0), UI.Handler, app)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % port
    try:
        def _post(body):
            req = _u.Request(base + "/api/config",
                             data=_j.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
            with _u.urlopen(req, timeout=15) as r:
                return _j.loads(r.read().decode())

        r = _post({"cadence_ms": 400, "yaw_table": [-24, -8, 0, 8, 24],
                   "pitch_table": [-15, -6, 0, 6, 15]})
        assert r.get("ok") is True
        assert "cadence_ms" in (r.get("structural_keys") or []), r
        assert r.get("history_reset") is True
        cfg = app.config()
        assert int(cfg["cadence_ms"]) == 400
        assert [float(x) for x in cfg["yaw_table_list"]] == [-24, -8, 0, 8, 24]
        # 非法值必须 400
        try:
            _post({"cadence_ms": 300})
        except Exception:
            pass
        else:
            raise AssertionError("cadence_ms=300 应被拒")
    finally:
        srv.shutdown()



# ---------------------------------------------------------------- 18: 2026-12-15 四项硬 Bug 回归
def test_cadence_rebuild_preserves_task_board_and_custom_prompt(serverz):
    """切 cadence_ms 重建 runtime 后必须完整保留任务板与自定义提示词（不再静默清空）。

    旧行为：update_config 的 _REBUILD_KEYS 分支 `self._rt = self._make_runtime()`，
    新 runtime 的默认任务是 GOTO landmark=''，于是用户已设好的 GOTO <物体> 被清掉。
    """
    import json as _j
    state, port = serverz
    UI = _ui()
    app = UI.build_app(server_url='http://127.0.0.1:%d' % port)
    try:
        # 设任务板 + 自定义 objective
        app.set_task({'skill': 'GOTO', 'landmark': 'lantern', 'side': '', 'rem_dist': 4.5,
                      'custom_objective': 'Walk to the red lantern.'})
        old_rt = app._rt
        old_prompt_200 = old_rt._sys_prompt
        assert old_rt.task.skill == 'GOTO' and old_rt.task.landmark == 'lantern'
        assert app._rt.custom_objective == 'Walk to the red lantern.'

        # 切 400ms 节拍 -> 重建 runtime
        res = app.update_config({'cadence_ms': 400})
        assert res['ok'] is True
        assert 'cadence_ms' in res['structural_keys']
        assert res['history_reset'] is True
        new_rt = app._rt
        assert new_rt is not old_rt, 'cadence 变了必须重建 runtime'
        assert int(new_rt.cadence_ms) == 400
        # 任务板完整保留
        assert new_rt.task.skill == 'GOTO', new_rt.task
        assert new_rt.task.landmark == 'lantern', new_rt.task
        assert abs(float(new_rt.task.rem_dist) - 4.5) < 1e-9
        assert new_rt.custom_objective == 'Walk to the red lantern.'
        # 并按新节拍重新渲染 system prompt（不是照抄旧的 200ms 文本）
        assert new_rt._sys_prompt != old_prompt_200, '400ms 的 prompt 必须与 200ms 不同'
        assert 'Walk to the red lantern.' in new_rt._sys_prompt
        assert int(new_rt.cadence_ms) == 400
        # 旧 runtime 的 prompt 仍是 200ms 版（对照）
        assert '200ms' in old_prompt_200 or '200 ms' in old_prompt_200
        # 切回去同样保留
        res2 = app.update_config({'cadence_ms': 200})
        assert res2['ok'] is True
        assert app._rt.task.landmark == 'lantern'
        assert app._rt.custom_objective == 'Walk to the red lantern.'
    finally:
        app.shutdown()


def test_cadence_rebuild_preserves_custom_system_prompt(serverz):
    """完全自定义 system prompt 在 cadence 重建后也必须保留。"""
    state, port = serverz
    UI = _ui()
    app = UI.build_app(server_url='http://127.0.0.1:%d' % port)
    try:
        app.set_task({'skill': 'LOOK_AT', 'landmark': 'poster',
                      'custom_system_prompt': 'ONLY THIS SYSTEM TEXT'})
        assert app._rt._sys_prompt == 'ONLY THIS SYSTEM TEXT'
        app.update_config({'cadence_ms': 400})
        assert app._rt._sys_prompt == 'ONLY THIS SYSTEM TEXT'
        assert app._rt.task.skill == 'LOOK_AT' and app._rt.task.landmark == 'poster'
    finally:
        app.shutdown()


def test_make_bridge_hmd_rate_hz_is_60_independent_of_inference_hz():
    """DirectHmdOscSink 的 rate_hz 必须是 HMD 重发频率 60Hz，不能被推理 hz（2.5/4）带偏。

    旧行为：make_bridge 传 rate_hz = float(cfg['hz']) if >1 else 60.0，
    hz=2.5 时 HMD 线程只有 2.5Hz —— 400ms 插值只分到 1 个采样点，头还会被顶回。
    """
    import json as _j
    UI = _ui()
    for hz in (2.5, 4.0, 8.0, 0.5):
        cfg = _j.loads(_j.dumps(UI.DEFAULT_CONFIG))
        cfg['bridge_mode'] = 'direct'
        cfg['dry_run'] = True
        cfg['hz'] = hz
        b, reason = UI.make_bridge(cfg)
        try:
            assert b.__class__.__name__ == 'OutputBridge', reason
            sink = b._sink
            assert sink.__class__.__name__ == 'DirectHmdOscSink'
            assert float(sink.rate_hz) == 60.0, (
                'hz=%.1f 时 HMD rate_hz=%.2f，应为 60.0' % (hz, sink.rate_hz))
        finally:
            b.close()
    # 显式配置 hmd_rate_hz 时必须生效（不被 60 写死）
    cfg = _j.loads(_j.dumps(UI.DEFAULT_CONFIG))
    cfg['bridge_mode'] = 'direct'; cfg['dry_run'] = True; cfg['hz'] = 2.5
    cfg['hmd_rate_hz'] = 90.0
    b, reason = UI.make_bridge(cfg)
    try:
        assert float(b._sink.rate_hz) == 90.0
    finally:
        b.close()
    # 默认配置必须带 hmd_rate_hz=60.0
    assert float(UI.DEFAULT_CONFIG['hmd_rate_hz']) == 60.0


def test_forward_scale_055_scales_forward_axis_and_keeps_history(serverz):
    """forward_scale=0.55：W 组数 -> forward_axis 被缩放；0 仍为 0；不清历史。"""
    state, port = serverz
    state.replies = [_act_text(0, 0, ['W'] * 6)]
    UI = _ui()
    app = UI.build_app(server_url='http://127.0.0.1:%d' % port)
    try:
        assert abs(float(UI.DEFAULT_CONFIG['forward_scale']) - 0.55) < 1e-9
        # runtime 类默认必须保持 1.0（向后兼容）
        rt0 = R.G5Runtime(server_url='http://127.0.0.1:%d' % port)
        assert float(rt0.forward_scale) == 1.0
        rt0.close()

        # 上传一张图并走 /api/step（dry_run）
        import base64, io
        from PIL import Image as _Im
        buf = io.BytesIO(); _Im.fromarray(np.zeros((256, 448, 3), np.uint8)).save(buf, format='PNG')
        app.set_upload({'image': base64.b64encode(buf.getvalue()).decode('ascii')})
        state.replies = [_act_text(0, 0, ['W'] * 6)]
        res = app.step(send=True)
        assert res['ok'] is True, res.get('error')
        sent = res['sent_action']
        # 缩放后的 forward_axis = 1.0 * 0.55
        assert abs(sent['forward_axis'] - 0.55) < 1e-9, sent
        assert abs(sent['forward_scale_applied'] - 0.55) < 1e-9
        # 日志里也能看到缩放前后
        entry = res['log_entry']
        assert abs(entry['forward_axis'] - 0.55) < 1e-9
        assert abs(entry['forward_scale_applied'] - 0.55) < 1e-9
        assert abs(entry['raw_forward_axis'] - 1.0) < 1e-9, '原始 forward 必须留档'
        assert abs(entry['forward_axis_sent'] - 0.55) < 1e-9, '实际下发值必须留档'
        assert entry['stop'] is False, '0.55 的 forward 不能被判成 stop'
        # 原始动作不受缩放影响（回给前端的 action.forward_axis 应是 runtime 缩放后的）
        assert abs(res['action']['raw_forward_axis'] - 1.0) < 1e-9

        # 改 forward_scale 是软参数：不清历史
        hist_before = len(app._rt.hist)
        assert hist_before >= 1
        cfg_res = app.update_config({'forward_scale': 0.3})
        assert cfg_res['ok'] is True
        assert cfg_res['history_reset'] is False, 'forward_scale 改动不得清历史'
        assert cfg_res['structural_keys'] == []
        assert len(app._rt.hist) == hist_before

        # 0.3 生效：1.0 * 0.3
        state.replies = [_act_text(0, 0, ['W'] * 6)]
        res2 = app.step(send=True)
        assert abs(res2['sent_action']['forward_axis'] - 0.3) < 1e-9

        # 0.0 仍为 0.0
        state.replies = [_act_text(0, 0, [''] * 6)]
        res3 = app.step(send=True)
        assert res3['sent_action']['forward_axis'] == 0.0

        # 范围 0.1~1.0：越界拒收
        for bad in (0.05, 1.5, 0.0):
            try:
                app.update_config({'forward_scale': bad})
            except Exception:
                continue
            raise AssertionError('forward_scale=%s 应被拒' % bad)

        # UI 参数面板必须真的渲染出 forward_scale 与 hmd_rate_hz 控件并接线
        html = UI.HTML_PAGE
        assert 'id="inpForwardScale"' in html
        assert 'id="inpHmdRateHz"' in html
        assert 'forward_scale: Number($("inpForwardScale").value)' in html
        assert 'hmd_rate_hz: Number($("inpHmdRateHz").value)' in html
        assert 'cfg.forward_scale' in html and 'cfg.hmd_rate_hz' in html
    finally:
        app.shutdown()


def test_resolve_mmproj_for_model_matches_and_falls_back(tmp_path):
    """_resolve_mmproj_for_model：同前缀自动匹配 g5v7-mmproj-q8.gguf，找不到回退 DEFAULT。"""
    UI = _ui()
    d = tmp_path
    (d / 'g5v7-q8_0.gguf').write_bytes(b'x')
    mm = d / 'g5v7-mmproj-q8.gguf'
    mm.write_bytes(b'x')
    # g5v7 前缀的三种模型名都匹配到同一个 mmproj
    for name in ('g5v7-q8_0.gguf', 'g5v7-pure-q4k.gguf', 'g5v7-q4k-outq8.gguf'):
        (d / name).write_bytes(b'x')
        got, matched = UI._resolve_mmproj_for_model(str(d / name))
        assert matched is True, name
        assert Path(got).name == 'g5v7-mmproj-q8.gguf', (name, got)
        assert Path(got).parent == d
    # 显式给了 mmproj -> 原样使用，绝不覆盖
    explicit = str(d / 'custom-mmproj.gguf')
    got, matched = UI._resolve_mmproj_for_model(str(d / 'g5v7-q8_0.gguf'), explicit)
    assert got == explicit and matched is True
    # 没有同名 mmproj -> 回退 DEFAULT_MMPROJ_GGUF（matched=False）
    other = d / 'g5v9-q8_0.gguf'
    other.write_bytes(b'x')
    got, matched = UI._resolve_mmproj_for_model(str(other))
    assert matched is False
    assert Path(got).resolve() == Path(R.DEFAULT_MMPROJ_GGUF).resolve()
    # 前缀抽取
    assert UI._model_prefix_for_mmproj('g5v7-q8_0.gguf') == 'g5v7'
    assert UI._model_prefix_for_mmproj('g5v7-pure-q4k.gguf') == 'g5v7'
    assert UI._model_prefix_for_mmproj('g5v7-q4k-outq8.gguf') == 'g5v7'
    assert UI._model_prefix_for_mmproj('g5v7.gguf') == 'g5v7'


def test_serverz_start_uses_resolved_mmproj(tmp_path):
    """serverz_start()：不传 mmproj 时按所选模型自动匹配，返回里能看到实际 mmproj。

    用假 exe（python -c ...）避免真的起 serverz；它只负责被创建后立刻退出。
    """
    import os, sys as _sys
    UI = _ui()
    d = tmp_path
    model = d / 'g5v7-q8_0.gguf'; model.write_bytes(b'x')
    (d / 'g5v7-mmproj-q8.gguf').write_bytes(b'x')
    # 假的 exe：只睡一下（用 -c 不能直接当 exe 用，写一个 .cmd）
    fake = d / 'fake_serverz.cmd'
    fake.write_text('@echo off\r\ntimeout /t 5 >nul\r\n', encoding='ascii')
    app = UI.build_app()
    try:
        res = app.serverz_start({'model': str(model), 'exe': str(fake), 'ctx': 4096})
        try:
            assert res['ok'] is True, res.get('error')
            assert res['mmproj_matched'] is True
            assert Path(res['mmproj']).name == 'g5v7-mmproj-q8.gguf'
            st = app.serverz_status()
            assert Path(st['mmproj']).name == 'g5v7-mmproj-q8.gguf'
        finally:
            app.serverz_stop()
        # 无同名 mmproj -> 回退默认并标 matched=False
        other = d / 'g5v9-q8_0.gguf'; other.write_bytes(b'x')
        res2 = app.serverz_start({'model': str(other), 'exe': str(fake), 'ctx': 4096})
        try:
            assert res2['ok'] is True, res2.get('error')
            assert res2['mmproj_matched'] is False
            assert Path(res2['mmproj']).resolve() == Path(R.DEFAULT_MMPROJ_GGUF).resolve()
        finally:
            app.serverz_stop()
    finally:
        app.shutdown()


# ================================================================ 验收 7：5-Bin MAP 与大转降速
def _lp_choice(content: str, lp_entries: list[tuple[str, dict[str, float]]]) -> dict:
    """构造带 OpenAI 风格 logprobs 的 mock serverz 响应。"""
    lp_content = []
    for tok, mp in lp_entries:
        lp_content.append({
            "token": tok,
            "logprob": float(mp[tok]),
            "top_logprobs": [{"token": k, "logprob": float(v)} for k, v in mp.items()],
        })
    return {
        "choices": [{
            "message": {"content": content},
            "logprobs": {"content": lp_content},
        }]
    }


def test_map5_fast_path_prunes_without_extra_requests(serverz):
    """对侧分支上界 <= 已选分支最优得分时，分支定界精确剪枝：只发 1 次请求，0ms 额外开销。"""
    rt, st = _mk(serverz, cadence_ms=400, x_decode_mode="map5", neg_x_bias=0.23)
    st.replies = [_lp_choice(
        ">0 0 0 ; W ; W ; W ; W ; W ; W",
        [(">", {">": -0.105, ">-": -2.303}), ("0", {"0": -0.105, "9": -3.0, "2": -4.0})],
    )]
    res = rt.act(_img(), preprocessed=True)
    assert len(st.requests) == 1, "精确剪枝应只发 1 次请求"
    assert res["parsed_strict"] is True
    assert res["x5"] == 0 and res["w_groups"] == 6
    assert res["x_decode_mode"] == "map5"
    assert res["map5_probed"] is False and res["map5_flipped"] is False
    assert st.requests[0]["logprobs"] is True
    assert st.requests[0]["__raw_prompt"].endswith(R.EMPTY_ACTION_PREFILL)
    rt.close()


def test_map5_rescues_greedy_pooling_reversal_to_left(serverz):
    """贪心池化把 P(-265)=0.45 翻成 +265 时，map5 探针精准救回 -265 并续写 Y+W。"""
    rt, st = _mk(serverz, cadence_ms=400, x_decode_mode="map5", neg_x_bias=0.0)
    st.replies = [
        _lp_choice(
            ">265 0 0 ; W ; W ; W ; W ; W ; W",
            [(">", {">": -0.598, ">-": -0.799}), ("2", {"2": -0.673, "0": -0.713, "9": -5.0})],
        ),
        _lp_choice(
            "2",
            [("2", {"2": -0.051, "9": -3.0})],
        ),
        # 回归真实 serverz.exe 行为：续写段开头空格会被剥掉（"0 0 ; ..." 而非 " 0 0 ; ..."）
        {"choices": [{"message": {"content": "0 0 ; W ; W ; W ; W ; W ; W"}}]},
    ]
    res = rt.act(_img(), preprocessed=True)
    assert len(st.requests) == 3
    assert st.requests[1]["__raw_prompt"].endswith(R.EMPTY_ACTION_PREFILL + ">-")
    assert st.requests[1]["max_tokens"] == 1
    assert st.requests[2]["__raw_prompt"].endswith(R.EMPTY_ACTION_PREFILL + ">-265")
    assert res["parsed_strict"] is True
    assert res["x_mille"] == -265.0 and res["x5"] == -2
    assert res["w_groups"] == 6
    assert res["map5_probed"] is True and res["map5_flipped"] is True
    assert res["map5_greedy_x"] == 265
    assert rt.stats()["map5_probed"] == 1 and rt.stats()["map5_flipped"] == 1
    rt.close()


def test_map5_probed_but_no_flip_skips_third_call(serverz):
    """对侧探针后最优仍是贪心 bin 时，直接复用 Call 1 完整输出，不发第 3 次请求。"""
    rt, st = _mk(serverz, cadence_ms=400, x_decode_mode="map5", neg_x_bias=0.0)
    st.replies = [
        _lp_choice(
            ">90 0 0 ; W ; W ; W ; W ; W ; W",
            [(">", {">": -0.60, ">-": -0.80}), ("9", {"9": -0.50, "0": -0.95, "2": -4.0})],
        ),
        _lp_choice("9", [("9", {"9": -0.70, "2": -0.75})]),
    ]
    res = rt.act(_img(), preprocessed=True)
    assert len(st.requests) == 2, "未翻转时应跳过 Call 3"
    assert res["x_mille"] == 90.0 and res["x5"] == 1
    assert res["map5_probed"] is True and res["map5_flipped"] is False
    rt.close()


def test_map5_neg_x_bias_breaks_close_tie_to_left(serverz):
    """+265 与 -265 相差仅 0.15 nats 时，neg_x_bias=0.23 能精准翻左，0.0 则保持右转。"""
    def _run(bias):
        st = serverz[0]
        st.requests.clear(); st.idx = 0
        st.replies = [
            _lp_choice(">265 0 0 ;  ;  ;  ;  ;  ;",
                       [(">", {">": -0.60, ">-": -0.80}), ("2", {"2": -0.10, "0": -3.0, "9": -3.0})]),
            _lp_choice("2", [("2", {"2": -0.05, "9": -3.5})]),
            {"choices": [{"message": {"content": " 0 0 ;  ;  ;  ;  ;  ;"}}]},
        ]
        rt = R.G5Runtime(server_url="http://127.0.0.1:%d" % serverz[1],
                         cadence_ms=400, x_decode_mode="map5", neg_x_bias=bias)
        try:
            return rt.act(_img(), preprocessed=True)
        finally:
            rt.close()

    r0 = _run(0.0)
    r1 = _run(0.23)
    assert r0["x_mille"] == 265.0 and r0["map5_flipped"] is False
    assert r1["x_mille"] == -265.0 and r1["map5_flipped"] is True


def test_map5_falls_back_when_sampling_or_200ms_digits(serverz):
    """T>0 自动回退单次采样；200ms 节拍动态按 {-160,-55,0,55,160} 首位数字匹配。"""
    rt, st = _mk(serverz, cadence_ms=200, x_decode_mode="map5", temperature=0.5)
    st.replies = [_act_text(55, 0, ["W"] * 6)]
    r_samp = rt.act(_img(), preprocessed=True)
    assert len(st.requests) == 1
    assert "logprobs" not in st.requests[0]
    assert r_samp["x_decode_mode"] == "greedy" and r_samp["x_mille"] == 55.0
    rt.close()

    st.requests.clear(); st.idx = 0
    rt2, _ = _mk(serverz, cadence_ms=200, x_decode_mode="map5", neg_x_bias=0.0)
    st.replies = [
        _lp_choice(">160 0 0 ; W ; W ; W ; W ; W ; W",
                   [(">", {">": -0.60, ">-": -0.80}), ("1", {"1": -0.65, "0": -0.75, "5": -4.0})]),
        _lp_choice("1", [("1", {"1": -0.05, "5": -3.5})]),
        {"choices": [{"message": {"content": " 0 0 ; W ; W ; W ; W ; W ; W"}}]},
    ]
    r200 = rt2.act(_img(), preprocessed=True)
    assert r200["x_mille"] == -160.0 and r200["x5"] == -2 and r200["map5_flipped"] is True
    rt2.close()


def test_hard_turn_forward_scale_damps_only_extreme_x5(serverz):
    """hard_turn_forward_scale=0.0 只在 |x5|==2 时把前进油门置零，±1/0 档保持原速且 stop=False。"""
    rt, st = _mk(serverz, cadence_ms=400, forward_scale=0.55, hard_turn_forward_scale=0.0)
    st.replies = [
        _act_text(265, 0, ["W"] * 6),
        _act_text(-265, 0, ["W"] * 6),
        _act_text(90, 0, ["W"] * 6),
        _act_text(0, 0, ["W"] * 6),
    ]
    r_p2 = rt.act(_img(), preprocessed=True)
    r_m2 = rt.act(_img(), preprocessed=True)
    r_p1 = rt.act(_img(), preprocessed=True)
    r_0 = rt.act(_img(), preprocessed=True)
    assert r_p2["x5"] == 2 and r_p2["forward_axis"] == 0.0 and r_p2["hard_turn_damped"] is True
    assert r_p2["stop"] is False and abs(r_p2["yaw_deg"] - 24.0) < 1e-6
    assert r_p2["raw_forward_axis"] == 1.0
    assert r_m2["x5"] == -2 and r_m2["forward_axis"] == 0.0 and r_m2["hard_turn_damped"] is True
    assert r_m2["stop"] is False and abs(r_m2["yaw_deg"] + 24.0) < 1e-6
    assert r_p1["x5"] == 1 and abs(r_p1["forward_axis"] - 0.55) < 1e-9 and r_p1["hard_turn_damped"] is False
    assert r_0["x5"] == 0 and abs(r_0["forward_axis"] - 0.55) < 1e-9 and r_0["hard_turn_damped"] is False
    rt.close()


def test_ui_map5_and_hard_turn_config_and_html_wiring(serverz):
    """UI 默认开启 map5 + neg_x_bias=0.23 + hard_turn_forward_scale=0.0，均为软参数不清历史。"""
    state, port = serverz
    UI = _ui()
    assert UI.DEFAULT_CONFIG["x_decode_mode"] == "map5"
    assert abs(float(UI.DEFAULT_CONFIG["neg_x_bias"]) - 0.23) < 1e-9
    assert float(UI.DEFAULT_CONFIG["hard_turn_forward_scale"]) == 0.0

    app = UI.build_app(server_url="http://127.0.0.1:%d" % port)
    try:
        app._rt.hist.append({"b64": "x", "act_text": G5.NATIVE_NOOP, "has_img": False})
        res = app.update_config({
            "x_decode_mode": "greedy",
            "neg_x_bias": 0.15,
            "hard_turn_forward_scale": 0.25,
        })
        assert res["ok"] is True
        assert res["history_reset"] is False and res["structural_keys"] == []
        assert len(app._rt.hist) == 1
        assert app._rt.x_decode_mode == "greedy"
        assert abs(app._rt.neg_x_bias - 0.15) < 1e-9
        assert abs(app._rt.hard_turn_forward_scale - 0.25) < 1e-9

        for bad in ({"x_decode_mode": "beam99"}, {"neg_x_bias": 5.0}, {"hard_turn_forward_scale": -0.1}):
            with pytest.raises(UI.BadRequest):
                app.update_config(bad)

        html = UI.HTML_PAGE
        for needle in (
            'id="selXDecodeMode"', 'id="inpNegXBias"', 'id="inpHardTurnFwdScale"',
            'x_decode_mode: $("selXDecodeMode").value',
            'neg_x_bias: Number($("inpNegXBias").value)',
            'hard_turn_forward_scale: Number($("inpHardTurnFwdScale").value)',
        ):
            assert needle in html, "HTML 缺少接线: %s" % needle
    finally:
        app.shutdown()
