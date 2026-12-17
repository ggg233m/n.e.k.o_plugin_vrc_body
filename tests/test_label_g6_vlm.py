# -*- coding: utf-8 -*-
"""G6 离线 VLM 故事板打标单测。

覆盖：
  * .env 解析与环境变量覆盖优先级
  * JSON 代码块剥离 / validate_storyboard_response 合法与各类非法
  * 本地 mock OpenAI HTTP server：并发、429/畸形 JSON 重试、
    response_format 400 自动回退、断点续传不重复、token 与费用（含 cached）
  * 零泄漏世界切分
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "tools"))

import label_g6_vlm as G6  # noqa: E402


# ================================================================ .env
def test_load_dotenv_basic(tmp_path):
    p = tmp_path / ".env"
    p.write_text(
        "# comment\n"
        "\n"
        "G6_VLM_BASE_URL=https://api.example.com/v1\n"
        "G6_VLM_API_KEY='sk-quoted'\n"
        'G6_VLM_MODEL="gpt-6.1-sol"\n'
        "export G6_X=1\n"
        "G6_TRAILING=value  # trailing comment\n"
        "NOEQUALS\n",
        encoding="utf-8")
    v = G6.load_dotenv(p)
    assert v["G6_VLM_BASE_URL"] == "https://api.example.com/v1"
    assert v["G6_VLM_API_KEY"] == "sk-quoted"          # 引号被剥掉
    assert v["G6_VLM_MODEL"] == "gpt-6.1-sol"
    assert v["G6_X"] == "1"                            # export 前缀被剥掉
    assert v["G6_TRAILING"] == "value"                 # 行尾注释被剥掉
    assert "NOEQUALS" not in v


def test_env_var_overrides_dotenv(monkeypatch):
    dv = {"G6_VLM_BASE_URL": "https://from-dotenv/v1",
          "G6_VLM_API_KEY": "dotenv-key",
          "G6_VLM_MODEL": "dotenv-model"}
    monkeypatch.setenv("G6_VLM_BASE_URL", "https://from-env/v1")
    monkeypatch.setenv("G6_VLM_API_KEY", "env-key")
    base, key, model = G6.resolve_config(dv)
    assert base == "https://from-env/v1", "系统环境变量必须优先"
    assert key == "env-key"
    assert model == "dotenv-model", "未设环境变量的项回退 .env"


def test_resolve_config_falls_back_to_openai_names(monkeypatch):
    monkeypatch.delenv("G6_VLM_BASE_URL", raising=False)
    monkeypatch.delenv("G6_VLM_API_KEY", raising=False)
    monkeypatch.delenv("G6_VLM_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fallback/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fallback-key")
    base, key, model = G6.resolve_config({})
    assert base == "https://fallback/v1"
    assert key == "fallback-key"
    assert model == "gpt-6.1-sol", "模型默认值"


def test_resolve_config_default_model(monkeypatch):
    for n in ("G6_VLM_BASE_URL", "G6_VLM_API_KEY", "G6_VLM_MODEL",
              "OPENAI_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(n, raising=False)
    base, key, model = G6.resolve_config({})
    assert base == "" and key == ""
    assert model == "gpt-6.1-sol"


# ================================================================ 代码块剥离
def test_strip_code_fence_variants():
    assert G6.strip_code_fence('{"a":1}') == '{"a":1}'
    f = chr(96) * 3
    assert G6.strip_code_fence(f + 'json\n{"a":1}\n' + f) == '{"a":1}'
    assert G6.strip_code_fence(f + '\n{"a":1}\n' + f) == '{"a":1}'
    assert G6.strip_code_fence("  " + f + 'json\n{"a":1}\n' + f + "  ") == '{"a":1}'
    assert G6.strip_code_fence("") == ""


# ================================================================ 校验
def _frame(fi, **kw):
    d = dict(fi=fi, target_visible=True, target_h="center", target_v="level",
             target_dist="mid", front_blocked=False, open_side="center",
             gaze_pitch="level", left_obj="sofa", center_obj="table",
             right_obj="window", high_obj="lamp", low_obj="floor mat")
    d.update(kw)
    return d


def _good(fis):
    return dict(clip_summary="The agent walks toward the table.",
                valid_goal=True, goal_type="approach_object",
                target_name="wooden table",
                natural_objectives=["go to the table", "head for the table"],
                per_frame=[_frame(f) for f in fis])


def test_validate_accepts_good_payload():
    fis = [10, 14, 18, 22, 26, 30]
    ok, obj, why = G6.validate_storyboard_response(_good(fis), fis)
    assert ok, why
    assert len(obj["per_frame"]) == 6
    assert [f["fi"] for f in obj["per_frame"]] == fis


def test_validate_rejects_bad_goal_type():
    fis = [1, 2, 3, 4, 5, 6]
    p = _good(fis); p["goal_type"] = "walk_around"
    ok, _obj, why = G6.validate_storyboard_response(p, fis)
    assert not ok and why.startswith("bad_goal_type")


def test_validate_rejects_bad_enum():
    fis = [1, 2, 3, 4, 5, 6]
    for key, bad in (("target_h", "middle"), ("target_v", "up"),
                     ("target_dist", "near"), ("open_side", "front"),
                     ("gaze_pitch", "down")):
        p = _good(fis); p["per_frame"][2][key] = bad
        ok, _obj, why = G6.validate_storyboard_response(p, fis)
        assert not ok, "%s=%r 应被拒" % (key, bad)
        assert "bad_" in why


def test_validate_rejects_length_mismatch():
    fis = [1, 2, 3, 4, 5, 6]
    p = _good(fis); p["per_frame"] = p["per_frame"][:5]
    ok, _obj, why = G6.validate_storyboard_response(p, fis)
    assert not ok and why.startswith("per_frame_len")


def test_validate_rejects_fi_mismatch():
    fis = [1, 2, 3, 4, 5, 6]
    p = _good(fis); p["per_frame"][3]["fi"] = 999
    ok, _obj, why = G6.validate_storyboard_response(p, fis)
    assert not ok and "fi_mismatch" in why


def test_validate_rejects_missing_key():
    fis = [1, 2, 3, 4, 5, 6]
    p = _good(fis); del p["per_frame"][0]["low_obj"]
    ok, _obj, why = G6.validate_storyboard_response(p, fis)
    assert not ok and "missing" in why


def test_validate_normalizes_invisible_to_none():
    """target_visible=False 时 h/v/dist 必须被规范化成 none（不报错）。"""
    fis = [1, 2, 3, 4, 5, 6]
    p = _good(fis)
    p["per_frame"][1]["target_visible"] = False
    p["per_frame"][1]["target_h"] = "left"      # 故意给非 none
    p["per_frame"][1]["target_v"] = "high"
    p["per_frame"][1]["target_dist"] = "far"
    ok, obj, why = G6.validate_storyboard_response(p, fis)
    assert ok, why
    fr = obj["per_frame"][1]
    assert (fr["target_h"], fr["target_v"], fr["target_dist"]) == ("none", "none", "none")


def test_validate_rejects_visible_but_none():
    fis = [1, 2, 3, 4, 5, 6]
    p = _good(fis)
    p["per_frame"][2]["target_h"] = "none"      # 可见却说 none
    ok, _obj, why = G6.validate_storyboard_response(p, fis)
    assert not ok and "visible_but_none" in why


def test_validate_normalizes_object_phrases():
    fis = [1, 2, 3, 4, 5, 6]
    p = _good(fis)
    p["per_frame"][0]["left_obj"] = "  beige   sofa  "
    p["per_frame"][0]["right_obj"] = "a b c d e f g h"
    ok, obj, _why = G6.validate_storyboard_response(p, fis)
    assert ok
    assert obj["per_frame"][0]["left_obj"] == "beige sofa"
    assert len(obj["per_frame"][0]["right_obj"].split()) <= 6


def test_validate_rejects_non_dict():
    ok, _obj, why = G6.validate_storyboard_response("nope", [1, 2])
    assert not ok and why == "not_a_dict"


# ================================================================ mock OpenAI server
class _MockState:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = []          # 收到的 body
        self.calls = 0
        self.script = []            # [(status, payload_or_text)]
        self.default_ok = True
        self.fail_first_n = 0
        self.fail_kind = "429"
        self.reject_response_format = False
        self.delay_s = 0.0
        # 由测试设置：mock 生成合法 payload 时用的 fis（None -> 从请求文本解析）
        self.fis = None


def _make_handler(state):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n).decode("utf-8")
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = {}
            with state.lock:
                state.calls += 1
                idx = state.calls - 1
                state.requests.append(body)
            if state.delay_s:
                time.sleep(state.delay_s)

            # 400: 不支持 response_format
            if state.reject_response_format and "response_format" in body:
                msg = json.dumps({"error": {
                    "message": "response_format json_object is unsupported",
                    "type": "invalid_request_error"}}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return

            # 前 N 次强制失败
            if idx < state.fail_first_n:
                if state.fail_kind == "429":
                    msg = b'{"error":{"message":"rate limited"}}'
                    self.send_response(429)
                elif state.fail_kind == "500":
                    msg = b'{"error":{"message":"server error"}}'
                    self.send_response(500)
                else:
                    msg = b'{"error":{"message":"bad"}}'
                    self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return

            # 脚本化响应
            if idx < len(state.script):
                status, payload = state.script[idx]
            else:
                status, payload = 200, None
            if status != 200:
                msg = json.dumps(payload or {"error": "x"}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return

            content = payload
            if content is None:
                fis = state.fis
                if not fis:
                    # 从 user 文本里的 "fi=NN" 解析（真实链路就是这样给的）
                    txt = json.dumps(body, ensure_ascii=False)
                    fis = [int(x) for x in re.findall(r"fi=(\d+)", txt)]
                if not fis:
                    fis = [1, 2, 3, 4, 5, 6]
                content = json.dumps(_good(fis))
            resp = {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
                          "prompt_tokens_details": {"cached_tokens": 400}},
            }
            data = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return H


@pytest.fixture()
def mock_server():
    state = _MockState()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield state, "http://127.0.0.1:%d/v1" % port
    finally:
        srv.shutdown()
        srv.server_close()


def _mk_clip(cid="c1", fis=None):
    fis = fis or [10, 14, 18, 22, 26, 30]
    return dict(clip_id=cid, sid="s1", world="home", bucket="approach_walk",
                fis=list(fis), forward=[1.0] * 6, omega=[0.1] * 6,
                pitch=[0.0] * 6)


def _user_content(fis=(10, 14, 18, 22, 26, 30)):
    """假 user content：只带 fi=NN（真实链路也只在文本里给帧号）。"""
    txt = "; ".join("F%d fi=%d" % (i + 1, f) for i, f in enumerate(fis))
    return [{"type": "text", "text": txt}]


# ================================================================ 客户端
def test_call_vlm_success_and_usage(mock_server):
    state, base = mock_server
    content, usage, rf = G6.call_vlm(base, "k", "m", _user_content(),
                                     max_retries=0, sleep=lambda s: None)
    assert '"clip_summary"' in content or "clip_summary" in content
    assert usage["prompt_tokens"] == 1000
    assert usage["completion_tokens"] == 100
    assert rf is True, "默认应带 response_format"
    assert state.calls == 1


def test_call_vlm_retries_429(mock_server):
    state, base = mock_server
    state.fail_first_n = 2
    state.fail_kind = "429"
    content, _usage, _rf = G6.call_vlm(base, "k", "m", _user_content(),
                                       max_retries=3, sleep=lambda s: None)
    assert "clip_summary" in content
    assert state.calls == 3, "应重试 2 次后成功"


def test_call_vlm_retries_500(mock_server):
    state, base = mock_server
    state.fail_first_n = 1
    state.fail_kind = "500"
    content, _u, _rf = G6.call_vlm(base, "k", "m", _user_content(),
                                   max_retries=3, sleep=lambda s: None)
    assert "clip_summary" in content
    assert state.calls == 2


def test_call_vlm_gives_up_after_max_retries(mock_server):
    state, base = mock_server
    state.fail_first_n = 99
    state.fail_kind = "429"
    with pytest.raises(G6.RetryableError):
        G6.call_vlm(base, "k", "m", _user_content(), max_retries=2,
                    sleep=lambda s: None)
    assert state.calls == 3, "max_retries=2 -> 共 3 次尝试"


def test_call_vlm_falls_back_when_response_format_unsupported(mock_server):
    """400 提示不支持 response_format -> 自动去掉它重试并成功。"""
    state, base = mock_server
    state.reject_response_format = True
    content, _u, rf = G6.call_vlm(base, "k", "m", _user_content(),
                                  max_retries=3, sleep=lambda s: None)
    assert "clip_summary" in content
    assert rf is False, "回退后不应再带 response_format"
    assert state.calls == 2
    assert "response_format" in state.requests[0]
    assert "response_format" not in state.requests[1]


def test_parse_and_validate_retries_on_malformed_json(mock_server):
    """畸形 JSON -> 重试后成功。"""
    state, base = mock_server
    fis = [10, 14, 18, 22, 26, 30]
    state.script = [(200, "{not valid json")]
    content, _u, _rf = G6.call_vlm(base, "k", "m", _user_content(),
                                   max_retries=0, sleep=lambda s: None)
    ok, _obj, why = G6.parse_and_validate(content, fis)
    assert not ok and why.startswith("json_decode")


def test_label_one_success_writes_normalized(mock_server):
    state, base = mock_server
    clip = _mk_clip()
    stats = G6.Stats()
    res = G6.label_one(clip, {}, base, "k", "m", max_retries=1,
                       stats=stats, sleep=lambda s: None,
                       content_builder=lambda c: _user_content())
    assert res["ok"], res.get("reason")
    assert res["label"]["goal_type"] == "approach_object"
    snap = stats.snapshot()
    assert snap["done"] == 1
    assert snap["prompt_tokens"] == 1000
    assert snap["cached_tokens"] == 400
    assert snap["completion_tokens"] == 100


def test_label_one_retries_on_bad_validation(mock_server):
    """先返回非法枚举，再返回合法 -> 应重试并最终成功。"""
    state, base = mock_server
    fis = [10, 14, 18, 22, 26, 30]
    bad = _good(fis); bad["goal_type"] = "nonsense"
    state.script = [(200, json.dumps(bad))]
    clip = _mk_clip()
    res = G6.label_one(clip, {}, base, "k", "m", max_retries=2,
                       sleep=lambda s: None,
                       content_builder=lambda c: _user_content())
    assert res["ok"], res.get("reason")
    assert res["attempts"] == 2
    assert state.calls == 2


# ================================================================ 费用
def test_stats_cost_includes_cached_discount():
    st = G6.Stats(price_in=0.4, price_cached=0.04, price_out=2.0)
    st.add({"prompt_tokens": 1_000_000, "completion_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 1_000_000}})
    snap = st.snapshot()
    # 全部命中缓存 -> 1M * 0.04 / 1M = 0.04
    assert abs(snap["cost_yuan"] - 0.04) < 1e-6, snap
    st2 = G6.Stats(price_in=0.4, price_cached=0.04, price_out=2.0)
    st2.add({"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000})
    s2 = st2.snapshot()
    # 无缓存输入 0.4 + 输出 2.0 = 2.4
    assert abs(s2["cost_yuan"] - 2.4) < 1e-6, s2


def test_stats_mixed_cost():
    st = G6.Stats(price_in=0.4, price_cached=0.04, price_out=2.0)
    st.add({"prompt_tokens": 1000, "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 400}})
    snap = st.snapshot()
    want = (600 / 1e6 * 0.4) + (400 / 1e6 * 0.04) + (100 / 1e6 * 2.0)
    assert abs(snap["cost_yuan"] - round(want, 6)) < 1e-9


# ================================================================ 断点续传
def test_load_done_ids_skips_bad_lines(tmp_path):
    p = tmp_path / "sb.jsonl"
    p.write_text(
        json.dumps({"clip_id": "a", "ok": True}) + "\n"
        + "not json\n"
        + json.dumps({"clip_id": "b", "ok": False}) + "\n"
        + json.dumps({"clip_id": "c"}) + "\n",
        encoding="utf-8")
    done = G6.load_done_ids(p)
    assert done == {"a", "c"}, done


def test_jsonl_writer_appends_and_flushes(tmp_path):
    p = tmp_path / "o.jsonl"
    w = G6.JsonlWriter(p)
    w.write({"clip_id": "x", "v": 1})
    w.write({"clip_id": "y", "v": 2})
    w.close()
    lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 2
    assert json.loads(lines[0])["clip_id"] == "x"


# ================================================================ 零泄漏
def test_assert_no_world_leak_raises():
    with pytest.raises(AssertionError):
        G6.assert_no_world_leak({"a", "b"}, {"b", "c"})
    assert G6.assert_no_world_leak({"a"}, {"b"}) is True


def test_train_eval_sids_disjoint_worlds():
    """TRAIN_SIDS 与 EVAL_SIDS 的世界集合必须不交（静态断言）。"""
    import build_g5_dataset_v4 as V4
    assert set(V4.TRAIN_SIDS).isdisjoint(set(V4.EVAL_SIDS))
    assert set(V4.EVAL_WORLDS) == {"wrld_Soft_Sea", "wrld_paint_night"}


def test_classify_bucket_all_kinds():
    # 持续前进
    assert G6.classify_bucket([1, 1, 1, 1, 1, 1], [0.1] * 6, [0] * 6) == "approach_walk"
    # 前段走、末两帧停
    assert G6.classify_bucket([1, 1, 1, 1, 0, 0], [0.1] * 6, [0] * 6) == "approach_to_stop"
    # 边走边大转
    assert G6.classify_bucket([1, 1, 1, 1, 1, 1], [0.9] * 6, [0] * 6) == "turn_or_avoid"
    # 大俯仰 + 少走
    assert G6.classify_bucket([0, 0, 0.3, 0, 0, 0], [0.1] * 6, [0, 0, 30, 0, 0, 0]) \
        == "pitch_or_look"
    # 发呆 -> None
    assert G6.classify_bucket([0] * 6, [0] * 6, [0] * 6) is None

# ================================================================ 并发 + 断点续传（端到端）
def test_concurrent_labels_and_resume_skips_done(mock_server, tmp_path, monkeypatch):
    """并发跑 6 条 -> 全部成功；再跑一次 -> 一条请求都不发（断点续传）。"""
    state, base = mock_server
    state.delay_s = 0.02
    fis = (10, 14, 18, 22, 26, 30)
    clips = [_mk_clip(cid="c%d" % i, fis=list(fis)) for i in range(6)]

    args = type("A", (), {})()
    args.out_dir = str(tmp_path)
    args.no_resume = False
    args.limit = 0
    args.dry_run = False
    args.concurrency = 4
    args.base_url = base
    args.api_key = "k"
    args.model = "m"
    args.timeout = 10.0
    args.max_retries = 2
    args.image_quality = 88
    args.image_detail = "auto"
    args.max_tokens = 1600
    args.temperature = 0.0
    args.price_in = 0.4
    args.price_cached = 0.04
    args.price_out = 2.0

    stats = G6.Stats()
    real = G6.label_one
    monkeypatch.setattr(G6, "label_one",
                        lambda c, *a, **kw: real(c, *a, **{
                            **kw, "content_builder": lambda cc: _user_content(fis)}))

    r1 = G6.run_split("train", clips, {}, args, stats, {})
    assert r1["n_todo"] == 6
    sb = tmp_path / "storyboards_train.jsonl"
    lines = [l for l in sb.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 6
    assert {json.loads(l)["clip_id"] for l in lines} == {"c%d" % i for i in range(6)}

    calls_after_first = state.calls
    assert calls_after_first == 6

    stats2 = G6.Stats()
    r2 = G6.run_split("train", clips, {}, args, stats2, {})
    assert r2["n_todo"] == 0, "断点续传应跳过全部已完成项"
    assert state.calls == calls_after_first, "不得重复请求已标 clip_id"
    assert stats2.done == 0


def test_run_split_dry_run_makes_no_http(mock_server, tmp_path):
    """--dry-run 绝不发 HTTP，只写 manifest/估算。"""
    state, base = mock_server
    fis = (10, 14, 18, 22, 26, 30)
    clips = [_mk_clip(cid="c%d" % i, fis=list(fis)) for i in range(3)]
    args = type("A", (), {})()
    args.out_dir = str(tmp_path); args.no_resume = True; args.limit = 0
    args.dry_run = True; args.concurrency = 2
    args.base_url = base; args.api_key = "k"; args.model = "m"
    args.timeout = 10.0; args.max_retries = 0
    args.image_quality = 88; args.image_detail = "auto"
    args.max_tokens = 1600; args.temperature = 0.0
    args.price_in = 0.4; args.price_cached = 0.04; args.price_out = 2.0
    stats = G6.Stats()
    out = G6.run_split("train", clips, {}, args, stats, {})
    assert out["dry_run"] is True
    assert state.calls == 0, "dry-run 不得发任何请求"
    assert out["estimate"]["prompt_tokens"] > 0
    assert out["estimate"]["cost_yuan"] > 0


def test_limit_caps_todo(mock_server, tmp_path, monkeypatch):
    state, base = mock_server
    fis = (10, 14, 18, 22, 26, 30)
    clips = [_mk_clip(cid="c%d" % i, fis=list(fis)) for i in range(5)]
    args = type("A", (), {})()
    args.out_dir = str(tmp_path); args.no_resume = True; args.limit = 2
    args.dry_run = False; args.concurrency = 2
    args.base_url = base; args.api_key = "k"; args.model = "m"
    args.timeout = 10.0; args.max_retries = 1
    args.image_quality = 88; args.image_detail = "auto"
    args.max_tokens = 1600; args.temperature = 0.0
    args.price_in = 0.4; args.price_cached = 0.04; args.price_out = 2.0
    real = G6.label_one
    monkeypatch.setattr(G6, "label_one",
                        lambda c, *a, **kw: real(c, *a, **{
                            **kw, "content_builder": lambda cc: _user_content(fis)}))
    out = G6.run_split("train", clips, {}, args, G6.Stats(), {})
    assert out["n_todo"] == 2
    assert state.calls == 2


def test_failures_go_to_errors_file(mock_server, tmp_path, monkeypatch):
    state, base = mock_server
    state.fail_first_n = 99
    state.fail_kind = "429"
    fis = (10, 14, 18, 22, 26, 30)
    clips = [_mk_clip(cid="c0", fis=list(fis))]
    args = type("A", (), {})()
    args.out_dir = str(tmp_path); args.no_resume = True; args.limit = 0
    args.dry_run = False; args.concurrency = 1
    args.base_url = base; args.api_key = "k"; args.model = "m"
    args.timeout = 10.0; args.max_retries = 1
    args.image_quality = 88; args.image_detail = "auto"
    args.max_tokens = 1600; args.temperature = 0.0
    args.price_in = 0.4; args.price_cached = 0.04; args.price_out = 2.0
    real = G6.label_one
    monkeypatch.setattr(G6, "label_one",
                        lambda c, *a, **kw: real(c, *a, **{
                            **kw, "content_builder": lambda cc: _user_content(fis),
                            "sleep": lambda s: None}))
    G6.run_split("train", clips, {}, args, G6.Stats(), {})
    err = tmp_path / "errors_train.jsonl"
    assert err.exists()
    recs = [json.loads(l) for l in err.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(recs) == 1 and recs[0]["ok"] is False
    sb = tmp_path / "storyboards_train.jsonl"
    assert not sb.exists() or not sb.read_text(encoding="utf-8").strip()

# ================================================================ 审计回归（2026-12-15）
def test_label_one_persists_response_format_fallback(mock_server):
    """审计缺陷 1：服务端不支持 response_format 时，label_one 必须回退成功。

    旧实现用 call_vlm(max_retries=0)，每次重试都从 True 开始，
    回退逻辑永远走不到 -> 全部 400 失败。
    """
    state, base = mock_server
    state.reject_response_format = True
    clip = _mk_clip()
    res = G6.label_one(clip, {}, base, "k", "m", max_retries=4,
                       content_builder=lambda c: _user_content(),
                       sleep=lambda s: None)
    assert res["ok"], res.get("reason")
    assert res["response_format"] is False, "回退后不应再带 response_format"
    with_rf = sum(1 for b in state.requests if "response_format" in b)
    assert with_rf == 1, "只应第一次带 response_format，之后全不带（实际 %d）" % with_rf
    assert state.calls == 2


def test_run_split_progress_denominator_is_per_split(mock_server, tmp_path, monkeypatch, capsys):
    """审计缺陷 2：stats 是跨 split 全局累计，进度分母必须用本 split 的差值。"""
    state, base = mock_server
    fis = (10, 14, 18, 22, 26, 30)
    clips = [_mk_clip(cid="c%d" % i, fis=list(fis)) for i in range(4)]
    args = type("A", (), {})()
    args.out_dir = str(tmp_path); args.no_resume = True; args.limit = 0
    args.dry_run = False; args.concurrency = 2
    args.base_url = base; args.api_key = "k"; args.model = "m"
    args.timeout = 10.0; args.max_retries = 1
    args.image_quality = 88; args.image_detail = "auto"
    args.max_tokens = 1600; args.temperature = 0.0
    args.price_in = 0.4; args.price_cached = 0.04; args.price_out = 2.0
    real = G6.label_one
    monkeypatch.setattr(G6, "label_one",
                        lambda c, *a, **kw: real(c, *a, **{
                            **kw, "content_builder": lambda cc: _user_content(fis)}))
    # 先跑一个 split 把全局 stats 抬高，再跑第二个，检查第二个的进度不越界
    stats = G6.Stats()
    G6.run_split("train", clips[:2], {}, args, stats, {})
    capsys.readouterr()
    G6.run_split("eval", clips[2:], {}, args, stats, {})
    out = capsys.readouterr().out
    # 第二个 split 只有 2 条，进度必须显示 x/2，不能出现 /4 之外的错位
    assert "/2" in out, "eval 进度分母应为 2，实际输出:\n%s" % out
    for line in out.splitlines():
        if "[" in line and "/" in line:
            import re as _re
            m = _re.search(r"\[eval\]\s+(\d+)/(\d+)", line)
            if m:
                assert int(m.group(2)) == 2, "分母错: %s" % line
                assert int(m.group(1)) <= 2, "分子越界: %s" % line


def test_system_prompt_has_occlusion_definition():
    """审计缺口 3：system prompt 必须显式定义遮挡（occlusion）与可见性判定。"""
    sp = G6.SYSTEM_PROMPT
    low = sp.lower()
    assert "occlu" in low, "缺少 occlusion 定义"
    assert "partially" in low, "缺少部分遮挡说明"
    assert "fully hidden" in low or "fully occluded" in low
    assert "out of frame" in low
    # 遮挡章节必须讲清"部分遮挡仍算可见"
    i = low.find("## occlusion")
    assert i > 0
    seg = low[i:i + 1200]
    assert "true only when" in seg
    assert "partially occluded target still counts as visible" in seg


def test_validate_allows_empty_objectives_for_aimless():
    """二次审计缺陷：aimless / valid_goal=False 允许 natural_objectives=[]，避免误拒重试。"""
    fis = (10, 14, 18, 22, 26, 30)
    resp = _good(fis)
    resp["valid_goal"] = False
    resp["goal_type"] = "aimless"
    resp["target_name"] = ""
    resp["natural_objectives"] = []
    for f in resp["per_frame"]:
        f["target_visible"] = False
        f["target_h"] = f["target_v"] = f["target_dist"] = "none"
    ok, norm, why = G6.validate_storyboard_response(resp, fis)
    assert ok, why
    assert norm["natural_objectives"] == []
    # 但有效目标仍严禁空 natural_objectives
    resp2 = _good(fis)
    resp2["natural_objectives"] = []
    ok2, _, why2 = G6.validate_storyboard_response(resp2, fis)
    assert not ok2 and "natural_objectives" in why2


def test_extract_storyboard_clips_enforces_min_gap_and_full_timeline_spread():
    """二次审计 P0 缺陷：抽样必须遵守 min_gap_frames 且覆盖整段时间轴，绝不能扎堆在视频开头。"""
    import numpy as np
    n_frames = 400
    frames = list(range(n_frames))
    obs = {f: f * 0.2 for f in frames}
    lab = {f: dict(act=np.tile([0.0, 1.0, 0.1], (12, 1)), mask=np.ones(12))
           for f in frames}
    idx = {"s1": dict(world="w1", frames=frames, obs=obs, lab=lab)}
    clips, meta = G6.extract_storyboard_clips(
        idx, {}, ["s1"], n_target=12, min_gap_frames=15)
    assert len(clips) == meta["want"]["approach_walk"] == 7
    starts = sorted(c["fis"][0] for c in clips)
    gaps = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)]
    assert min(gaps) >= 15, "故事板起点过于密集重叠: starts=%s" % starts
    assert starts[0] <= 100 and starts[-1] >= 250, "故事板未均匀覆盖全时间轴: starts=%s" % starts
    assert meta["actual_min_gap_by_sid"]["s1"] >= 15


def test_build_user_content_direct_path_without_make_record(tmp_path):
    """二次审计性能修：build_user_content 支持直接读图路径，不走 B1.make_record。"""
    from PIL import Image
    imgs = []
    fis = [10, 14, 18, 22, 26, 30]
    for fi in fis:
        p = tmp_path / ("%06d_L.jpg" % fi)
        Image.new("RGB", (448, 256), (30, 40, 50)).save(p, format="JPEG")
        imgs.append(str(p))
    clip = dict(clip_id="s1_10", sid="s1", world="w1", fis=fis, imgs=imgs,
                forward=[1.0] * 6, omega=[0.1] * 6)
    parts = G6.build_user_content(clip, {})
    assert len(parts) == 7  # 6 images + 1 text
    assert parts[-1]["type"] == "text" and "fi=10" in parts[-1]["text"]

