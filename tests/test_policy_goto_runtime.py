# -*- coding: utf-8 -*-
"""policy_goto_runtime 的接口契约测试（2026-12-10）。

用本地 mock HTTP server 跑，不打真实 llama-server。

覆盖 6 条验收：
  1. 历史卡片 last_x 严格等于该步推理前的旧 last_x（Bug1）
  2. 历史 act_text 完整保留 W/Y（Bug2）
  3. block[1]（vz）与 w（6 档）正确映射（Bug3）
  4. append-only 下连续 5 步，第 t 步的 messages[:-2] 与第 t-1 步的**逐字段完全一致**
  5. 达到 max_turns 触发锯齿清空重置
  6. set_goal() 切换目标时清空历史并重置 last_x
"""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "research" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import policy_goto_runtime as R  # noqa: E402


# ------------------------------------------------------------------ mock server
class _State:
    def __init__(self):
        self.requests = []
        self.replies = []
        self.idx = 0


class _Handler(BaseHTTPRequestHandler):
    state: _State = None      # 由 fixture 注入

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        st = self.state
        st.requests.append(body)
        reply = st.replies[min(st.idx, len(st.replies) - 1)]
        st.idx += 1
        if isinstance(reply, dict):
            payload = json.dumps(reply).encode()
        else:
            payload = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):  # 静音
        return


@pytest.fixture()
def server():
    state = _State()
    _Handler.state = state
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield state, httpd.server_port
    httpd.shutdown()
    httpd.server_close()


def _img(w=448, h=256, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def _act(x, ws):
    """构造官方格式的动作串（X Y Z + 6 组 => 共 7 个分号）。"""
    xs = ("+%d" % x) if x >= 0 else str(x)
    groups = "".join(((" " + g) if g else "") + " ;" for g in (["W"] * ws + [""] * (6 - ws)))
    return "<|action_start|>%s +3 +0 ;%s<|action_end|>" % (xs, groups)


def _reply(think, x, ws):
    """模拟 llama-server 的续写内容（不含预填的 think 开标签）。"""
    return "%s</think>\n\n%s" % (think, _act(x, ws))


# ------------------------------------------------------------------ 1: Bug1
def test_history_card_uses_previous_last_x(server):
    state, port = server
    state.replies = [_reply("step0", 2, 3), _reply("step1", -1, 6), _reply("step2", 0, 0)]
    rt = R.GotoRuntime(port=port, goal="go to the lamp", n_history=20,
                       history_mode="append_only")
    rt.act(_img(seed=1), body=[0.0, 1.0, 0.0], preprocessed=True)
    rt.act(_img(seed=2), body=[0.0, 1.0, 0.0], preprocessed=True)
    rt.act(_img(seed=3), body=[0.0, 1.0, 0.0], preprocessed=True)

    # 第 3 次请求的历史里，第 1 轮卡片应写 last_x=+0（推理前），不是 +2
    msgs = state.requests[2]["messages"]
    cards = [m["content"][0]["text"] if isinstance(m["content"], list) else m["content"]
             for m in msgs if m["role"] == "user"]
    assert "last_x=+0" in cards[0]
    # 第 2 轮卡片写的是第 1 步之后才更新出来的 +2
    assert "last_x=+2" in cards[1]


# ------------------------------------------------------------------ 2: Bug2
def test_history_keeps_w_and_y(server):
    state, port = server
    state.replies = [_reply("a", 1, 4), _reply("b", 0, 0)]
    rt = R.GotoRuntime(port=port, history_mode="append_only")
    rt.act(_img(seed=1), body=[0.0, 2.0, 0.0], preprocessed=True)
    rt.act(_img(seed=2), body=[0.0, 2.0, 0.0], preprocessed=True)

    assistants = [m["content"] for m in state.requests[1]["messages"]
                  if m["role"] == "assistant"]
    assert assistants, "历史里应该有 assistant 轮"
    hist_act = assistants[0]
    assert "W" in hist_act, "W 必须保留: %r" % hist_act
    assert "+3" in hist_act, "Y 必须保留: %r" % hist_act
    assert hist_act.count(";") == 7, "应是 6 组（7 个分号）: %r" % hist_act


# ------------------------------------------------------------------ 3: Bug3
def test_block_vz_and_w_mapping(server):
    state, port = server
    state.replies = [_reply("x", 2, 3)]
    rt = R.GotoRuntime(port=port)
    out = rt.act(_img(), body=[0.0, 1.0, 0.0], preprocessed=True)
    assert out["w"] == 3
    assert R.W_STEPS == 6, "W_STEPS 必须与训练侧 CHUNK_STEPS=6 一致"
    assert out["block"][1] > 0.0, "block[1] 不能恒为 0"
    assert out["block"][1] == pytest.approx(3 / 6 * float(R.AT.VZ_FULL), rel=1e-6)
    assert out["block"][2] == pytest.approx(2 * R.X_STEP_DEG)
    assert out["correction_deg"] == pytest.approx(-2 * R.X_STEP_DEG)


# ------------------------------------------------------------------ 4: prefix
def test_append_only_prefix_is_byte_stable(server):
    state, port = server
    state.replies = [_reply("s%d" % i, i % 3 - 1, i % 7) for i in range(6)]
    rt = R.GotoRuntime(port=port, history_mode="append_only", max_turns=99,
                       append_hist_img=True)
    for i in range(5):
        rt.act(_img(seed=i), body=[0.0, 1.0, 0.0], preprocessed=True)

    reqs = state.requests
    assert len(reqs) == 5

    def prefix(body):
        # 去掉最后一对 (current user, assistant prefill)
        return body["messages"][:-2]

    for t in range(1, 5):
        prev, cur = prefix(reqs[t - 1]), prefix(reqs[t])
        # 第 t 步的前缀 = 第 t-1 步的前缀 + 上一轮追加的一对
        assert len(cur) == len(prev) + 2, "前缀必须只增不减"
        assert cur[: len(prev)] == prev, "第 %d 步前缀与第 %d 步不一致" % (t, t - 1)
    # 逐字符核对首轮
    assert json.dumps(prefix(reqs[0]), sort_keys=True) == \
           json.dumps(prefix(reqs[1])[: len(prefix(reqs[0]))], sort_keys=True)


def test_append_only_differs_from_sliding_padding(server):
    state, port = server
    state.replies = [_reply("s", 0, 0)] * 4
    ap = R.GotoRuntime(port=port, history_mode="append_only", n_history=20)
    sl = R.GotoRuntime(port=port, history_mode="sliding", n_history=20, hist_img=1)
    for i in range(2):
        ap.act(_img(seed=i), preprocessed=True)
    n_ap = len(state.requests[-1]["messages"])
    for i in range(2):
        sl.act(_img(seed=i), preprocessed=True)
    n_sl = len(state.requests[-1]["messages"])
    assert n_ap < n_sl, "append_only 不应做左填充（%d vs %d）" % (n_ap, n_sl)


# ------------------------------------------------------------------ 5: sawtooth
def test_sawtooth_reset_at_max_turns(server):
    state, port = server
    state.replies = [_reply("s", 1, 2)] * 12
    rt = R.GotoRuntime(port=port, history_mode="append_only", max_turns=3)
    lens = []
    for i in range(6):
        out = rt.act(_img(seed=i), preprocessed=True)
        lens.append(out["history_len"])
    # 到 3 触发清空 -> 长度序列是 1,2,3 -> 清 -> 1,2,3
    assert lens[:3] == [1, 2, 3], lens
    assert lens[3] == 1, "到 max_turns 必须清空重置: %s" % lens
    # 6 步 / max_turns=3 => 恰好 1 次重置（第 4 步开头清空，之后 1,2,3 还没到顶）
    assert rt.n_resets == 1, "应恰好重置 1 次: %d" % rt.n_resets
    # 重置后请求体不该继续膨胀
    assert len(state.requests[3]["messages"]) < len(state.requests[2]["messages"])


# ------------------------------------------------------------------ 6: set_goal
def test_set_goal_resets_history_and_last_x(server):
    state, port = server
    state.replies = [_reply("s", 2, 6)] * 4
    rt = R.GotoRuntime(port=port, history_mode="append_only", goal="go to the easel")
    rt.act(_img(seed=1), preprocessed=True)
    assert rt.last_x == 2 and len(rt.hist) == 1

    rt.set_goal("go to the mirror")
    assert rt.goal == "go to the mirror"
    assert len(rt.hist) == 0, "换目标必须清空历史"
    assert rt.last_x == 0, "换目标必须归零 last_x"

    out = rt.act(_img(seed=2), preprocessed=True)
    assert out["history_len"] == 1
    msgs = state.requests[-1]["messages"]
    cards = [m["content"][0]["text"] if isinstance(m["content"], list) else m["content"]
             for m in msgs if m["role"] == "user"]
    assert "goal=go to the mirror" in cards[-1]
    assert "last_x=+0" in cards[-1], "新任务第一帧的 last_x 必须是 +0"


def test_set_goal_without_reset_keeps_history(server):
    state, port = server
    state.replies = [_reply("s", 1, 2)] * 3
    rt = R.GotoRuntime(port=port, history_mode="append_only")
    rt.act(_img(seed=1), preprocessed=True)
    rt.set_goal("go elsewhere", reset_history=False)
    assert len(rt.hist) == 1
    assert rt.last_x == 1


# ------------------------------------------------------------------ 兼容性
def test_act_returns_legacy_fields(server):
    state, port = server
    state.replies = [_reply("th", 1, 2)]
    rt = R.GotoRuntime(port=port)
    out = rt.act(_img(), body=[0.0, 1.0, 0.0], preprocessed=True)
    for k in ("block", "x", "w", "think", "correction_deg", "stop", "latency_ms"):
        assert k in out, "缺字段 %s" % k
    assert out["think"] == "th"
    assert out["stop"] is False
    assert len(out["block"]) == 3


def test_act_accepts_raw_1080x606_frame(server):
    """preprocessed=False 时走 to_policy_rgb（不崩即可）。"""
    state, port = server
    state.replies = [_reply("raw", 0, 0)]
    rt = R.GotoRuntime(port=port)
    out = rt.act(_img(1080, 606), preprocessed=False)
    assert "error" not in out
    assert out["x"] == 0


def test_http_error_returns_safe_noop(server):
    state, port = server
    rt = R.GotoRuntime(port=port, timeout=2.0)
    # 打一个没人监听的端口
    rt.port = 1
    out = rt.act(_img(), preprocessed=True)
    assert out["x"] == 0 and out["w"] == 0
    assert out["block"] == [0.0, 0.0, 0.0]
    assert "error" in out


def test_bad_history_mode_rejected():
    with pytest.raises(ValueError):
        R.GotoRuntime(history_mode="nope")


def test_norm_act_text_fallback():
    """解析失败时回退合法全零串（但仍带 X 与 W 组数）。"""
    t = R._norm_act_text("<think>garbage</think>", 1, 2)
    assert t.startswith(R.AT.ACTION_START) and t.endswith(R.AT.ACTION_END)
    assert "+1" in t
    assert t.count(";") == 7


def test_early_stop_reconstructs_exact_action_and_keys(server):
    """early_stop 在首个 '<' 处截断后，必须借助 stopping_word 100% 还原 W 与分号。"""
    state, port = server
    state.replies = [
        # 模拟 llama-server 命中 " W<" 停止（把末尾 " W<" 从 content 剥离并写入 stopping_word）
        {
            "choices": [{"message": {"content": "walk</think>\n\n<|action_start|>+0 +0 +0 ; W ; W ; W ; W ; W ;"}}],
            "stopping_word": " W<",
        },
        # 模拟命中 ";<" 停止（空按键）
        {
            "choices": [{"message": {"content": "turn</think>\n\n<|action_start|>-2 +0 +0 ; ; ; ; ; ; "}}],
            "stopping_word": ";<",
        },
    ]
    rt = R.GotoRuntime(port=port, history_mode="append_only", early_stop=True)
    out0 = rt.act(_img(seed=10), body=[0.0, 2.0, 0.0], preprocessed=True)
    assert out0["x"] == 0 and out0["w"] == 6
    out1 = rt.act(_img(seed=11), body=[0.0, 0.0, 0.0], preprocessed=True)
    assert out1["x"] == -2 and out1["w"] == 0
    # 历史写入必须与完整输出完全一致
    assert rt.hist[0]["act_text"] == "<|action_start|>+0 +0 +0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    assert rt.hist[1]["act_text"] == "<|action_start|>-2 +0 +0 ; ; ; ; ; ; ;<|action_end|>"


# ------------------------------------------------------------------ 7: inferzero
def test_inferzero_request_contract_and_raw_prompt(server):
    """inferzero 后端必须发送 max_tokens、presence_penalty=0 与逐字节对齐的 __raw_prompt。"""
    state, port = server
    state.replies = [
        {
            "choices": [{"message": {"content": "turn left</think>\n\n" + _act(-2, 0)}}],
            "timings": {"cache_n": 496, "prompt_n": 180, "prompt_ms": 35.0, "predicted_ms": 138.0},
        },
        {
            "choices": [{"message": {"content": "walk straight</think>\n\n" + _act(0, 6)}}],
            "timings": {"cache_n": 710, "prompt_n": 184, "prompt_ms": 36.0, "predicted_ms": 140.0},
        },
    ]
    rt = R.GotoRuntime.for_inferzero(port=port, goal="go to the sofa", n_history=20, max_turns=36)
    out0 = rt.act(_img(seed=1), body=[0.0, 0.0, 0.0], preprocessed=True)
    out1 = rt.act(_img(seed=2), body=[0.0, 2.0, 0.0], preprocessed=True)

    assert out0["x"] == -2 and out0["w"] == 0 and out0["think"] == "turn left"
    assert out1["x"] == 0 and out1["w"] == 6 and out1["think"] == "walk straight"
    assert out1["backend"] == "inferzero"
    assert out1["cache_n"] == 710 and out1["prompt_n"] == 184

    req0, req1 = state.requests[0], state.requests[1]
    for req in (req0, req1):
        assert req["max_tokens"] == 90
        assert "n_predict" not in req
        assert req["presence_penalty"] == 0.0
        assert req["frequency_penalty"] == 0.0
        assert req["repeat_penalty"] == 1.0
        assert req["stop"] == [R.AT.ACTION_END]
        assert req["messages"][-1]["role"] == "user"
        assert req["__raw_prompt"].endswith("<|im_start|>assistant\n<think>")

    # 历史 assistant 轮必须带 G4 GGUF 模板要求的空 think 块，且图片占位符对齐
    p1 = req1["__raw_prompt"]
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n" + _act(-2, 0) + "<|im_end|>\n" in p1
    assert p1.count("<|vision_start|><|image_pad|><|vision_end|>") == 2
    # 第 0 帧的 user+system 前缀必须是第 1 帧 __raw_prompt 的严格逐字节前缀
    p0_head = req0["__raw_prompt"].rsplit("<|im_start|>assistant\n", 1)[0]
    assert p1.startswith(p0_head)

    st = rt.stats()
    assert st["evictions"] == 0
    assert st["cache_hit_rate"] == pytest.approx((496 + 710) / (496 + 180 + 710 + 184))


def test_inferzero_g5_adaptive_empty_prefill(server):
    """prefill=''（G5 自适应 think）同时兼容无 think 帧与有 think 帧。"""
    state, port = server
    state.replies = [
        _act(0, 6),                                    # 90% 非 think 帧：直接出动作
        "<think>avoid chair</think>\n\n" + _act(2, 3), # 10% think 帧：自行开闭 <think>
    ]
    rt = R.GotoRuntime.for_inferzero(port=port, prefill="")
    o0 = rt.act(_img(seed=1), preprocessed=True)
    o1 = rt.act(_img(seed=2), preprocessed=True)
    assert state.requests[0]["__raw_prompt"].endswith("<|im_start|>assistant\n")
    assert o0["think"] == "" and o0["x"] == 0 and o0["w"] == 6
    assert o1["think"] == "avoid chair" and o1["x"] == 2 and o1["w"] == 3


def test_inferzero_reasoning_content_fallback(server):
    """若服务端拆分 reasoning_content 与 content，仍能正确解析 think 与动作。"""
    state, port = server
    state.replies = [{
        "choices": [{"message": {"reasoning_content": "steer right", "content": _act(2, 4)}}],
    }]
    rt = R.GotoRuntime.for_inferzero(port=port)
    out = rt.act(_img(seed=1), preprocessed=True)
    assert out["think"] == "steer right" and out["x"] == 2 and out["w"] == 4


# ------------------------------------------------------------------ 8: batch_evict
def test_batch_evict_preserves_inertia_and_prefix_stability(server):
    """batch_evict 到 max_turns 一次性淘汰旧块：保留 last_x 惯性、仅淘汰时裁图、批次内前缀逐字节稳定。"""
    state, port = server
    state.replies = [_reply("s%d" % i, 2 if i == 5 else 1, 6) for i in range(10)]
    rt = R.GotoRuntime.for_inferzero(
        port=port, n_history=3, max_turns=6, hist_img=2,
        append_hist_img=True, history_mode="batch_evict",
    )
    outs = [rt.act(_img(seed=i), body=[0.0, 2.0, 0.0], preprocessed=True) for i in range(9)]
    lens = [o["history_len"] for o in outs]
    # 0..5 增长到 6 -> 第 6 步开头批量淘汰 3 轮保留 3 轮，推理后追加到 4 -> 5 -> 6
    assert lens == [1, 2, 3, 4, 5, 6, 4, 5, 6], lens
    assert rt.n_evictions == 1
    assert rt.n_resets == 0

    reqs = state.requests

    def prompt_before_gen(req):
        return req["__raw_prompt"].rsplit("<|im_start|>assistant\n", 1)[0]

    # 批次 1 内（帧 0..5）：每一帧都是上一帧的严格逐字节超集
    for t in range(1, 6):
        assert reqs[t]["__raw_prompt"].startswith(prompt_before_gen(reqs[t - 1]))

    # 第 6 步淘汰后：保留最近 3 轮（其中最老 1 轮裁成纯文本、后 2 轮留图）+ 当前帧 1 图 = 共 3 图
    assert reqs[6]["__raw_prompt"].count("<|vision_start|><|image_pad|><|vision_end|>") == 3
    # 关键：不丢惯性！第 5 步输出 x=2，第 6 步卡片仍带 last_x=+2（没有像 SASH 那样归零）
    cur_user_6 = reqs[6]["messages"][-1]["content"][0]["text"]
    assert "last_x=+2" in cur_user_6

    # 批次 2 内（帧 6..8）：保留轮的图文结构冻结不变，前缀再次严格逐字节超集增长！
    for t in (7, 8):
        assert reqs[t]["__raw_prompt"].startswith(prompt_before_gen(reqs[t - 1])), (
            "批次 2 内第 %d 帧前缀不应断开" % t
        )
    # 帧 7 新增 1 图 -> 共 4 图；帧 8 再增 1 图 -> 共 5 图
    assert reqs[7]["__raw_prompt"].count("<|vision_start|><|image_pad|><|vision_end|>") == 4
    assert reqs[8]["__raw_prompt"].count("<|vision_start|><|image_pad|><|vision_end|>") == 5


def test_validation_and_inferzero_launch_helpers(server):
    state, port = server
    state.replies = [{
        "choices": [{"message": {"content": "ok"}}],
        "timings": {"cache_n": 0, "prompt_n": 640},
    }]
    with pytest.raises(ValueError):
        R.GotoRuntime(backend="nope")
    with pytest.raises(ValueError):
        R.GotoRuntime(history_mode="batch_evict", n_history=20, max_turns=20)
    cmd = R.inferzero_server_cmd(port=18123, ctx=8192, image_tokens=112)
    assert "--port" in cmd and "18123" in cmd
    assert "--image-min-tokens" in cmd and "--image-max-tokens" in cmd
    assert cmd[cmd.index("--image-min-tokens") + 1] == "112"
    assert cmd[cmd.index("--image-max-tokens") + 1] == "112"
    env = R.inferzero_server_env({})
    assert env["ARC_140T"] == "0"

    rt = R.GotoRuntime.for_inferzero(port=port)
    assert rt.max_turns == 30 and rt.n_history == 20 and rt.history_mode == "batch_evict"
    wu_ms = rt.warmup()
    assert wu_ms >= 0.0
    assert len(state.requests) == 1
    assert state.requests[0]["max_tokens"] == 2
    assert "<|vision_start|><|image_pad|><|vision_end|>" in state.requests[0]["__raw_prompt"]
    assert len(rt.hist) == 0 and rt.n_calls == 0 and rt.n_resets == 0
    assert rt.stats() == {"n": 0}
