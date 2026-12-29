# -*- coding: utf-8 -*-
"""``research/tools/dsh_nav_ctl.py`` CLI 路由与输出契约测试。

从 ``tests/test_nav_semantic.py`` 拆出，确保主线测试套件不加载 ``research/tools/``。
"""
from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "research" / "tools" / "dsh_nav_ctl.py"


def _load_ctl(module_name: str = "dsh_nav_ctl_under_test"):
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_forwards_goal_snapped_m(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl goto-landmark --wait 应透出后端返回的 goal_snapped_m。"""
    mod = _load_ctl("dsh_nav_ctl_snap_m")

    class _FakeCli:
        def __init__(self, resp: dict) -> None:
            self._resp = resp

        def post(self, path: str, body: dict) -> dict:
            assert path == "/worldmodel/navmesh/goto_landmark"
            return dict(self._resp)

    monkeypatch.setattr(mod, "_resolve_endpoint", lambda *a, **kw: ("http://127.0.0.1:1", "tok"))
    monkeypatch.setattr(mod, "_wait_loop", lambda *a, **kw: {"ok": True, "reason": "arrived"})
    for resp, expected in [
        ({"ok": True, "landmark": {"entity_id": "e1"}, "goal_xy_m": [1.0, 2.0], "goal_snapped_m": 0.301}, 0.301),
        ({"ok": True, "landmark": {"entity_id": "e1"}, "goal_xy_m": [1.0, 2.0]}, None),
    ]:
        monkeypatch.setattr(mod, "NavClient", lambda *a, _r=resp, **kw: _FakeCli(_r))
        rc = mod.main(["goto-landmark", "--id", "e1", "--wait"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        if expected is None:
            assert "goal_snapped_m" not in payload
        else:
            assert payload["goal_snapped_m"] == expected


def test_wait_loop_blind_spot_exit_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """dsh_nav_ctl._wait_loop 在脱盲后 12 s 宽限期内不误取消，超时后正常取消。"""
    mod = _load_ctl("dsh_nav_ctl_grace_test")

    def _run_wait(seq: list[tuple[float, dict]]):
        idx = {"i": 0}
        cancelled = {"n": 0}

        class _Cli:
            def get(self, _path):
                i = min(idx["i"], len(seq) - 1)
                idx["i"] += 1
                return seq[i][1]

            def post(self, _path, _body):
                cancelled["n"] += 1
                return {"ok": True}

        monkeypatch.setattr(mod.time, "monotonic", lambda: seq[min(max(idx["i"] - 1, 0), len(seq) - 1)][0])
        monkeypatch.setattr(mod.time, "sleep", lambda _dt: None)
        res = mod._wait_loop(_Cli(), timeout_s=40.0, poll_s=0.25, stall_s=30.0, blocked_s=4.0, auto_cancel=True)
        return res, cancelled["n"]

    def _st(mode, state, reason, x=0.0):
        return {
            "running": True, "mode": mode, "pose": {"xy_m": [x, 0.0], "theta_rad": 0.0},
            "last_step": {"state": state, "reason": reason}, "last_plan": {}, "semantic": {},
        }

    # 脱盲缓行后 6 s 都在 start_unknown，第 7 s 恢复 following 并完成 -> 不应被 4 s blocked_s 误取消
    res_ok, n_c = _run_wait([
        (0.0, _st("explore", "blind_spot_exit", "start_unknown", 0.0)),
        (1.0, _st("explore", "blind_spot_exit", "start_unknown", 1.7)),
        (2.0, _st("explore", "blocked", "start_unknown", 1.7)),
        (7.0, _st("explore", "blocked", "start_unknown", 1.7)),
        (8.0, _st("explore", "following", "ok", 2.0)),
        (9.0, _st("done", "done", "no_frontier", 3.0)),
    ])
    assert res_ok["ok"] is True and n_c == 0

    # 超过 12 s 宽限 + 4 s blocked_s 仍 blocked -> 正常取消
    res_fail, n_c2 = _run_wait([
        (0.0, _st("explore", "blind_spot_exit", "start_unknown", 1.7)),
        (10.0, _st("explore", "blocked", "start_unknown", 1.7)),
        (12.5, _st("explore", "blocked", "start_unknown", 1.7)),
        (17.0, _st("explore", "blocked", "start_unknown", 1.7)),
    ])
    assert res_fail["ok"] is False and res_fail["done_reason"] == "blocked:start_unknown" and n_c2 == 1

    # 仅原地 start_unknown_scan 未真正走出去 -> 不给 12 s 宽限，按正常 4 s 取消
    res_scan, n_c3 = _run_wait([
        (0.0, _st("explore", "stalled_scan", "start_unknown_scan", 0.0)),
        (1.0, _st("explore", "blocked", "start_unknown", 0.0)),
        (5.5, _st("explore", "blocked", "start_unknown", 0.0)),
    ])
    assert res_scan["ok"] is False and res_scan["done_reason"] == "blocked:start_unknown" and n_c3 == 1


def test_overview_world_id_fallback_and_goto_frontier(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl overview 回退查 world_id、下载缩略图并透传 goto-frontier。"""
    ctl = _load_ctl("dsh_ctl_mm")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    png_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    want_wid = "wrld_t_id"
    ann_v = {
        "image_size": [128, 128],
        "frontier_revision": 1,
        "frontiers": [
            {"id": "F1", "goal_xy_m": [1.0, 0.0], "thumb_kf": 10},
            {"id": "F2", "goal_xy_m": [2.0, 0.0], "thumb_kf": 11},
        ],
    }
    thumb_worlds: list[str] = []

    def _fake_get(self, path, params=None, **kw):
        if path == "/worldmodel/navmesh/memory":
            return {"world_list": [{"world_key": "wrld_t", "world_id": want_wid}]}
        return {
            "running": True, "pose": {"xy_m": [0.0, 0.0], "theta_rad": 0.0},
            "last_plan": {"grid": {"observed_free_m2": 100.0}},
            "memory": {"world_key": "wrld_t", "session_id": "s1"},  # 模拟旧后端缺 world_id 触发回退
            "grid_png_base64": png_b64, "grid_meta": ann_v,
        }

    monkeypatch.setattr(ctl.NavClient, "get", _fake_get)
    monkeypatch.setattr(
        ctl.NavClient, "get_bytes",
        lambda self, path, params=None, **kw: (thumb_worlds.append(str((params or {}).get("world"))), b"\xff\xd8\xfffake")[1],
    )
    out_png = tmp_path / "ov.png"
    tdir = tmp_path / "thumbs"
    rc = ctl.main(["overview", "--out", str(out_png), "--thumbs-dir", str(tdir)])
    assert rc == 0 and out_png.exists() and out_png.stat().st_size > 1000
    assert thumb_worlds and all(w == want_wid for w in thumb_worlds)
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and len(payload["frontiers"]) == len(ann_v["frontiers"])
    assert any(Path(p).exists() for p in payload["thumbs"].values())
    monkeypatch.setattr(ctl.NavClient, "post", lambda self, path, body=None, **kw: {
        "ok": True, "mode": "goto_frontier", "frontier": {"id": body["id"]}, "goal_xy_m": [1.0, 2.0],
    })
    assert ctl.main(["goto-frontier", "F2"]) == 0
    assert json.loads(capsys.readouterr().out)["frontier"]["id"] == "F2"


def test_recall_kf_downloads_and_compact_landmarks_best_kf(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl recall-kf --out-dir 下载 JPEG，landmarks 精简输出含 best_kf。"""
    ctl = _load_ctl("dsh_ctl_rc")
    comp = ctl._compact_landmarks({"available": True, "entities": [
        {"entity_id": "e1", "label": "snowman", "kf_ids": [1, 3], "best_kf_id": 3, "center_map_world": [1, 2, 0]},
    ]}, 10)
    assert comp["entities"][0]["best_kf"] == 3
    r_hist = {
        "ok": True,
        "history_count": 1,
        "keyframes": [{"k": 12, "thumb_url": "/worldmodel/navmesh/memory/thumb?world=wrld_t&session=s1&k=12"}],
    }
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, path, params=None, **kw: r_hist)
    monkeypatch.setattr(ctl.NavClient, "get_bytes", lambda self, path, params=None, **kw: b"\xff\xd8\xffok")
    odir = tmp_path / "rec"
    assert ctl.main(["recall-kf", "-q", "christmas tree", "--history", "--out-dir", str(odir)]) == 0
    out_j = json.loads(capsys.readouterr().out)
    assert out_j["ok"] is True and Path(out_j["keyframes"][0]["path"]).exists()


def test_zones_goto_relative_clamp_and_recall_zone_routing(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl zones / goto-zone / goto-dir / goto --clamp / recall-kf --zone 路由校验。"""
    ctl = _load_ctl("dsh_ctl_zn")
    calls: list[tuple[str, str, object]] = []
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, p, params=None, **kw: (calls.append(("GET", p, params)) or {"ok": True, "zones": []}))
    monkeypatch.setattr(ctl.NavClient, "post", lambda self, p, body=None, **kw: (calls.append(("POST", p, body)) or {"ok": True}))
    assert ctl.main(["zones", "--limit", "4"]) == 0
    assert ctl.main(["goto-zone", "origin"]) == 0
    assert ctl.main(["goto-dir", "--dir", "left", "4.5"]) == 0
    assert ctl.main(["goto", "10", "20", "--clamp"]) == 0
    assert ctl.main(["recall-kf", "--zone", "Z1"]) == 0
    capsys.readouterr()
    assert calls[0][:2] == ("GET", "/worldmodel/navmesh/zones")
    assert calls[1] == ("POST", "/worldmodel/navmesh/goto_zone", {"id": "origin"})
    assert calls[2] == ("POST", "/worldmodel/navmesh/goto_relative", {"dist_m": 4.5, "direction": "left"})
    assert calls[3] == ("POST", "/worldmodel/navmesh/goto", {"x": 10.0, "y": 20.0, "clamp": True})
    assert calls[4][1] == "/worldmodel/navmesh/recall_kf" and calls[4][2]["zone"] == "Z1"


def test_context_text_cli_routing(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl context -q ... --text 路由与输出校验。"""
    ctl = _load_ctl("dsh_ctl_ctx")
    got_q: list[object] = []
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, p, params=None, **kw: (got_q.append((p, params)) or {"text": "HI_CTX"}))
    assert ctl.main(["context", "-q", "sofa", "--text"]) == 0
    assert "HI_CTX" in capsys.readouterr().out
    assert got_q[0][0] == "/worldmodel/navmesh/context" and got_q[0][1]["q"] == "sofa"


def test_wait_loop_recognizes_explore_saturated() -> None:
    """dsh_nav_ctl._wait_loop 识别 explore_saturated 为 ok=True。"""
    ctl = _load_ctl("dsh_ctl_sat")
    cli = type("_C", (), {"get": lambda self, p, **kw: {
        "running": True, "mode": "done", "pose": {"xy_m": [5.0, 5.0], "theta_rad": 0.0},
        "last_step": {"state": "explore_done", "reason": "explore_saturated"},
        "last_plan": {"reason": "explore_saturated"},
    }})()
    wr = ctl._wait_loop(cli, timeout_s=5.0, poll_s=0.25, stall_s=10.0)
    assert wr["ok"] is True and wr["done_reason"] == "explore_saturated"


def test_landmarks_major_only_passes_include_props_zero(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl landmarks --major-only 透传 include_props=0 且输出含 tier/note。"""
    ctl = _load_ctl("dsh_ctl_s1")
    fake_major = [
        {"entity_id": "ent_m1", "label": "wooden easel", "category": "furniture", "tier": "major", "note": "large canvas",
         "center_map_world": [4.5, 3.0, 0.8], "kf_ids": [1, 2], "best_kf_id": 1},
        {"entity_id": "ent_m2", "label": "wooden worktable", "category": "furniture", "tier": "major", "note": "",
         "center_map_world": [5.0, 3.2, 0.6], "kf_ids": [1], "best_kf_id": 1},
    ]
    got_p: list[object] = []
    monkeypatch.setattr(
        ctl.NavClient, "get",
        lambda self, p, params=None, **kw: (got_p.append((p, params)) or {
            "available": True, "revision": 3, "entities": fake_major, "frontiers": [], "active_landmark": None,
        }),
    )
    assert ctl.main(["landmarks", "--major-only"]) == 0
    out_cli = json.loads(capsys.readouterr().out)
    assert got_p[0][1]["include_props"] == "0"
    assert out_cli["entities"][0]["tier"] == "major" and out_cli["entities"][0]["note"] == "large canvas"


def test_landmarks_affordance_filter_and_aff_output(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl landmarks -a sit 透传 affordance 并输出 aff。"""
    ctl = _load_ctl("dsh_ctl_s23")
    fake_bench = [
        {
            "entity_id": "ent_b1", "label": "wooden bench", "category": "furniture", "tier": "major",
            "affordances": ["sit"], "note": "near wall", "center_map_world": [2.5, 2.0, 0.4],
            "kf_ids": [1, 2], "best_kf_id": 1,
        },
    ]
    got_p: list[object] = []
    monkeypatch.setattr(
        ctl.NavClient, "get",
        lambda self, p, params=None, **kw: (got_p.append((p, params)) or {
            "available": True, "revision": 5, "entities": fake_bench, "frontiers": [], "active_landmark": None,
        }),
    )
    assert ctl.main(["landmarks", "-a", "sit"]) == 0
    out_cli = json.loads(capsys.readouterr().out)
    assert got_p[0][1]["affordance"] == "sit"
    assert out_cli["entities"][0]["aff"] == ["sit"]


def test_fast_loop_commands_save_images_without_leaking_base64(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl snap --annotate / brief / act / find-goto 落盘图片且不泄 base64。"""
    ctl = _load_ctl("dsh_ctl_fast")
    som_b64 = base64.b64encode(b"\xff\xd8\xfffake").decode("ascii")
    marks = [{"mark": "#1", "entity_id": "ent_00001", "label": "door"}]
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, p, params=None, **kw: (
        {"ok": True, "available": True, "data_base64": som_b64, "marks": marks}
        if p == "/worldmodel/navmesh/som"
        else {"ok": True, "static_rev": "abc", "prompt_text": "P", "som_frame": {"available": True, "data_base64": som_b64, "marks": marks}}
    ))
    monkeypatch.setattr(ctl.NavClient, "post", lambda self, p, body=None, **kw: {
        "ok": True, "done_reason": "landmark_arrived",
        "receipt": {"som_frame": {"available": True, "data_base64": som_b64, "marks": marks}},
    })
    som_p1 = tmp_path / "som1.jpg"
    assert ctl.main(["snap", "--annotate", "--out", str(som_p1)]) == 0
    j1 = json.loads(capsys.readouterr().out)
    assert som_p1.exists() and "data_base64" not in j1 and j1["marks"][0]["mark"] == "#1"

    som_p2 = tmp_path / "som2.jpg"
    assert ctl.main(["brief", "--since-rev", "abc", "--som-out", str(som_p2)]) == 0
    j2 = json.loads(capsys.readouterr().out)
    assert som_p2.exists() and "data_base64" not in j2["som_frame"]

    som_p3 = tmp_path / "som3.jpg"
    assert ctl.main(["act", "goto", "--mark", "#1", "--wait-s", "5", "--som-out", str(som_p3)]) == 0
    j3 = json.loads(capsys.readouterr().out)
    assert som_p3.exists() and "data_base64" not in j3["receipt"]["som_frame"]

    som_p4 = tmp_path / "som4.jpg"
    assert ctl.main(["find-goto", "-a", "mirror", "--wait", "--som-out", str(som_p4)]) == 0
    j4 = json.loads(capsys.readouterr().out)
    assert som_p4.exists() and j4["done_reason"] == "landmark_arrived"


def test_follow_and_act_follow_routing(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl follow 与 act follow 路由校验。"""
    ctl = _load_ctl("dsh_ctl_flw")
    posted: list[tuple[str, object]] = []
    monkeypatch.setattr(ctl.NavClient, "post", lambda self, p, body=None, **kw: (posted.append((p, body)) or {"ok": True, "mode": "follow_player"}))
    assert ctl.main(["follow", "Alice", "--stop-dist", "1.8"]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert posted[-1][0] == "/worldmodel/navmesh/follow" and posted[-1][1]["target"] == "Alice"
    assert ctl.main(["act", "follow", "--player", "P1", "--wait-s", "0"]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert posted[-1][0] == "/worldmodel/navmesh/act" and posted[-1][1]["action"] == "follow" and posted[-1][1]["player"] == "P1"


def test_compact_status_and_brief_both_images_routing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dsh_nav_ctl _compact_status 透出 mirror_guard/follow_goal/vrchat_log 且 brief --som-out + --ov-out 走 both。"""
    ctl = _load_ctl("dsh_ctl_vl")
    comp = ctl._compact_status({
        "running": True,
        "mode": "idle",
        "mirror_guard": {"active_mirrors": 1, "points_clipped": 42},
        "follow_goal": {"state": "holding", "tag": "Alice"},
        "vrchat_log": {"active": True, "other_players_count": 1},
    })
    assert comp["mirror_guard"]["active_mirrors"] == 1
    assert comp["follow_goal"]["state"] == "holding"
    assert comp["vrchat_log"]["active"] is True
    got_calls: list[tuple[str, object]] = []
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, p, params=None, **kw: (got_calls.append((p, params)) or {"ok": True}))
    assert ctl.main(["brief", "--som-out", str(tmp_path / "a.jpg"), "--ov-out", str(tmp_path / "b.png")]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert got_calls[-1][0] == "/worldmodel/navmesh/brief" and got_calls[-1][1]["with_image"] == "both"
