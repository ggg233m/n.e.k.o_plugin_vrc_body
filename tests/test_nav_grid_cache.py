"""栅格版本缓存与前端可见性暂停回归。"""
from __future__ import annotations

from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_online as nav_online_mod
from neko_anyadance_body.backend.service import BackendService
from neko_anyadance_body.backend.nav_online import OnlineNavigator


def _stub_nav(monkeypatch):
    calls = {"render": 0, "encode": 0}

    rendered = {}

    def render(ng, layer, *, prior, layer_snap, prior_view=None):
        calls["render"] += 1
        rendered["prior_view"] = prior_view
        rendered["layer_snap"] = layer_snap
        return SimpleNamespace(shape=(8, 8, 3)), {"layer": layer}

    def encode(img, ng, layer, ramp, est, *, contract, goal, walked_snap, annotations, semantic):
        calls["encode"] += 1
        return {
            "png_base64": "cG5n", "rows": 8, "cols": 8, "layer": layer, "ramp": ramp,
            "est": est.get("state"),
        }

    monkeypatch.setattr(nav_online_mod, "render_grid_layer", render)
    monkeypatch.setattr(nav_online_mod, "encode_grid_view", encode)
    nav = OnlineNavigator.__new__(OnlineNavigator)
    nav._nav_lock = threading.RLock()
    nav._prior = None
    nav._layer_snap = None
    nav._layer_snap_at = 0.0
    nav._layer_view_at = 0.0
    nav._map_updates = 0
    nav._map_yaw_rev = 0
    nav._map_shift_rev = 0
    nav._semantic = None
    nav._clock = lambda: 100.0
    nav._est = lambda offset=None: {"state": "localized", "xy": (1.0, 2.0), "theta": 0.0}
    cells = {"est": (1, 2), "goal": (5, 6)}

    class FakeNg:
        def to_cell(self, pt):
            if pt[0] == 1.0 and pt[1] == 2.0:
                return cells["est"]
            if pt[0] == 9.0:
                return cells["goal"]
            return (0, 0)

    ng = FakeNg()
    nav.session = SimpleNamespace(ng=ng, contract=None, goal_xy=lambda: (9.0, 8.0))
    return nav, calls, cells, ng, rendered


def test_grid_view_checked_caches_until_map_or_overlay_state_changes(monkeypatch) -> None:
    nav, calls, cells, ng, _rendered = _stub_nav(monkeypatch)
    first, token, unchanged = nav.grid_view_checked("tristate")
    assert unchanged is False and first is not None and first["png_base64"] == "cG5n"
    assert isinstance(token, str) and len(token) == 16
    assert calls == {"render": 1, "encode": 1}

    second, token2, unchanged2 = nav.grid_view_checked("tristate", known_version=token)
    assert unchanged2 is True and second is None and token2 == token
    assert calls == {"render": 1, "encode": 1}

    # 地图更新计数变化 -> 重新渲染
    nav._map_updates += 1
    third, token3, unchanged3 = nav.grid_view_checked("tristate", known_version=token)
    assert unchanged3 is False and third is not None
    assert token3 != token and calls == {"render": 2, "encode": 2}

    # 位姿所在格变化 -> 重新渲染
    cells["est"] = (2, 2)
    fourth, token4, unchanged4 = nav.grid_view_checked("tristate", known_version=token3)
    assert unchanged4 is False and fourth is not None and token4 != token3

    # 图层变化 -> 不同 token；返回的 dict 是可修改副本，缓存不被破坏
    fifth, token5, unchanged5 = nav.grid_view_checked("clearance")
    assert unchanged5 is False and token5 != token4
    fifth.pop("png_base64")
    again, token6, unchanged6 = nav.grid_view_checked("clearance", known_version=token5)
    assert unchanged6 is True and token6 == token5
    # 模拟 apply 发布新 ng 对象（即使地图计数未变，id 也变）
    nav.session.ng = type(ng)()
    seventh, token7, unchanged7 = nav.grid_view_checked("clearance", known_version=token5)
    assert unchanged7 is False and seventh is not None and token7 != token5


def test_navmesh_status_unchanged_omits_png_but_keeps_live_status() -> None:
    navmesh = SimpleNamespace(
        status=lambda: {"running": False, "pose": {"x": 1.2}},
        grid_view_checked=lambda layer, known_version=None: (None, "v1", True),
        grid_view=lambda layer, annotate=False: (_ for _ in ()).throw(AssertionError("should use checked")),
    )
    svc = BackendService.__new__(BackendService)
    svc.navmesh = navmesh
    svc.vrchat_log = None
    svc._locomotion_controller = None
    status = BackendService.navmesh_status(svc, include_grid=True, grid_version="v1")
    assert status["grid_unchanged"] is True and status["grid_version"] == "v1"
    assert "grid_png_base64" not in status and "grid_meta" not in status
    assert status["pose"] == {"x": 1.2}


def test_navmesh_status_gives_version_to_new_frontend_and_keeps_old_contract() -> None:
    view = {"png_base64": "cG5n", "rows": 4, "cols": 4, "layer": "tristate", "ramp": {}}
    navmesh = SimpleNamespace(
        status=lambda: {"running": True},
        grid_view_checked=lambda layer, known_version=None: (dict(view), "v1", False),
    )
    svc = BackendService.__new__(BackendService)
    svc.navmesh = navmesh
    svc.vrchat_log = None
    svc._locomotion_controller = None
    first = BackendService.navmesh_status(svc, include_grid=True)
    assert first["grid_version"] == "v1" and first["grid_png_base64"] == "cG5n"
    assert "grid_unchanged" not in first
    second = BackendService.navmesh_status(svc, include_grid=True, grid_version="old")
    assert second["grid_unchanged"] is False and second["grid_png_base64"] == "cG5n"
    assert second["grid_meta"]["rows"] == 4
    # 旧调用方（无 grid_version、无 grid_view_checked 的假 navmesh）仍走 grid_view
    legacy = SimpleNamespace(
        status=lambda: {"running": True},
        grid_view=lambda layer, annotate=False: dict(view),
    )
    svc.navmesh = legacy
    old = BackendService.navmesh_status(svc, include_grid=True)
    assert old["grid_png_base64"] == "cG5n" and old["grid_meta"]["rows"] == 4


def test_frontend_pauses_when_hidden_and_tracks_grid_version() -> None:
    text = Path(__file__).resolve().parents[1].joinpath("backend", "standalone_ui", "navmesh.js").read_text(encoding="utf-8")
    for needle in ("document.hidden", "visibilitychange", "grid_version", "grid_unchanged",
                   "if (s.grid_version) gridVersion = s.grid_version",
                   "s.grid_unchanged === true && meta && lastPng",
                   "gridVersion = null;",
                   "gridVersion && meta && lastPng"):
        assert needle in text, needle



def test_grid_view_checked_prior_token_uses_same_snapshot_once(monkeypatch) -> None:
    nav, calls, cells, ng, rendered = _stub_nav(monkeypatch)

    class FakePrior:
        def __init__(self):
            self.calls = 0
            self.overlay = SimpleNamespace(applied_mask=object())

        def view(self):
            self.calls += 1
            # 与真实 PriorConsumer 一样：未刷新时返回同一个 overlay 对象
            return self.overlay, {"state": "ok", "prior": {"base_sid": "world"}}

        def refresh(self):
            self.overlay = SimpleNamespace(applied_mask=object())

    prior = FakePrior()
    nav._prior = prior
    first, token, unchanged = nav.grid_view_checked("prior")
    assert unchanged is False and first is not None
    assert prior.calls == 1, "prior view must be taken once for token+render"
    assert rendered["prior_view"] is not None
    assert rendered["prior_view"][0] is prior.overlay
    # 计算 token 需要读当前 overlay（每次调用只读 1 次，不重复用于渲染）；命中时不再渲染
    hit, token2, unchanged2 = nav.grid_view_checked("prior", known_version=token)
    assert hit is None and unchanged2 is True and token2 == token
    assert prior.calls == 2 and calls == {"render": 1, "encode": 1}
    # prior overlay 变化 -> token 变化且渲染拿到的是新同一份快照（该次调用仍只取 1 次 view）
    prior.refresh()
    changed, token3, unchanged3 = nav.grid_view_checked("prior", known_version=token)
    assert unchanged3 is False and changed is not None and token3 != token
    assert prior.calls == 3
    assert rendered["prior_view"][0] is prior.overlay
    # 非 prior 图层不依赖 overlay：prior 变化后 tristate token 仍不变且不取 prior.view
    tri1, tri_token, _ = nav.grid_view_checked("tristate")
    calls_before = prior.calls
    refreshed, tri_token2, tri_unchanged = nav.grid_view_checked("tristate", known_version=tri_token)
    assert refreshed is None and tri_unchanged is True and tri_token2 == tri_token
    assert prior.calls == calls_before, "non-prior layers must not touch prior.view()"


def test_grid_view_checked_layer_snap_dependency_is_per_layer(monkeypatch) -> None:
    nav, calls, cells, ng, rendered = _stub_nav(monkeypatch)
    nav._layer_snap = {"surface": object()}
    _, tri_token, _ = nav.grid_view_checked("tristate")
    nav._layer_snap = {"surface": object()}  # 仅高度快照替换，ng 未变
    tri_same, tri_token2, tri_unchanged = nav.grid_view_checked("tristate", known_version=tri_token)
    assert tri_unchanged is True and tri_same is None and tri_token2 == tri_token
    surf, surf_token, surf_unchanged = nav.grid_view_checked("surface")
    assert surf is not None and surf_unchanged is False
    nav._layer_snap = {"surface": object()}
    surf2, surf_token2, surf_unchanged2 = nav.grid_view_checked("surface", known_version=surf_token)
    assert surf_unchanged2 is False and surf2 is not None and surf_token2 != surf_token


def test_grid_view_checked_encode_failure_returns_no_token_and_clears_cache(monkeypatch) -> None:
    nav, calls, cells, ng, rendered = _stub_nav(monkeypatch)
    good, token, _ = nav.grid_view_checked("tristate")
    assert good is not None and token and "tristate" in nav._grid_view_cache
    # 状态变化 + 编码失败：不得返回可用 token，也不得留下旧缓存
    nav._map_updates += 1
    monkeypatch.setattr(nav_online_mod, "encode_grid_view", lambda *a, **k: None)
    failed, failed_token, unchanged = nav.grid_view_checked("tristate", known_version=token)
    assert failed is None and failed_token is None and unchanged is False
    assert "tristate" not in nav._grid_view_cache

def test_grid_view_checked_none_grid_clears_cache(monkeypatch) -> None:
    nav, calls, cells, ng, rendered = _stub_nav(monkeypatch)
    view, token, unchanged = nav.grid_view_checked("tristate")
    assert view is not None and token and nav._grid_view_cache
    nav.session.ng = None
    view2, token2, unchanged2 = nav.grid_view_checked("tristate", known_version=token)
    assert view2 is None and token2 is None and unchanged2 is False
    assert nav._grid_view_cache == {}

