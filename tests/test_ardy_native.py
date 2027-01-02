"""用同一批输入检查 Rust 和 Python 两条 ARDY 路径。"""
import io
import json
import math

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import ardy_bridge as bridge, ardy_native as native
from neko_anyadance_body.backend.ardy_retarget import ArdyRetargeter
from neko_anyadance_body.backend.config import BodyProfile

requires_rust = pytest.mark.skipif(native.STATUS != "ready", reason="未构建 ARDY Rust 模块")


def _response(n):
    angles = np.linspace(-.5, 1.2, n)
    rots = np.tile(np.eye(3), (n, 27, 1, 1))
    for t, a in enumerate(angles):
        c, s = math.cos(a), math.sin(a)
        rots[t, 0] = ((c, 0, s), (0, 1, 0), (-s, 0, c))
        rots[t, 24] = ((1, 0, 0), (0, c, -s), (0, s, c))
        rots[t, 10] = ((-1, 0, 0), (0, 1, 0), (0, 0, -1))
        rots[t, 16] = ((1, 0, 0), (0, -1, 0), (0, 0, -1))
    return {
        "session_id": "回放", "committed": False, "seq": 2**55 + 1,
        "extra": {"local_rot_mats": [], "message": "保留未知字段"},
        "pose": {
            "root_positions": [[.2 * math.sin(a), 1.0, .6 * a] for a in angles],
            "local_rot_mats": rots.tolist(), "root_heading": angles.tolist(),
            "foot_contacts": [[1., 1., 0., 0.]] * n, "optional": None,
        },
    }


def _raw(response):
    return json.dumps(response, ensure_ascii=False).encode()


def test_missing_library_and_explicit_disable(monkeypatch):
    monkeypatch.setenv("VRC_ARDY_RUST", "0")
    assert native._load() == (None, "disabled")
    monkeypatch.setattr(native, "_lib", None)
    response = _response(3)
    assert native.decode_step(_raw(response), json.loads) == response
    assert len(ArdyRetargeter().retarget_pose_dict(response["pose"])) == 3


def test_unavailable_or_old_library(monkeypatch):
    monkeypatch.delenv("VRC_ARDY_RUST", raising=False)
    monkeypatch.setattr(native.Path, "is_file", lambda self: False)
    assert native._load() == (None, "not_built")
    monkeypatch.setattr(native.Path, "is_file", lambda self: True)
    monkeypatch.setattr(
        native.Path, "stat",
        lambda self, *a, **kw: (_ for _ in ()).throw(FileNotFoundError(str(self))),
    )
    monkeypatch.setattr(native.ct, "CDLL", lambda _: object())
    assert native._load() == (None, "incompatible")


@pytest.mark.parametrize("body", [
    {"error": "backend busy"}, {"pose": None}, {"pose": {"local_rot_mats": []}},
    {"pose": {"local_rot_mats": [[[1, 2, 3]]]}}, _response(129),
])
def test_unsupported_step_preserves_original(body):
    assert native.decode_step(_raw(body), json.loads) == body
    with pytest.raises(json.JSONDecodeError):
        native.decode_step(b'{"pose":', json.loads)


@requires_rust
def test_bridge_only_uses_array_for_step(monkeypatch):
    response = _response(17)
    raw = _raw(response)
    monkeypatch.setattr(bridge, "urlopen", lambda *a, **kw: io.BytesIO(raw))
    assert bridge.ArdyHttpClient("http://localhost").step({}) == response
    b = bridge.ArdyMotionBridge(bridge.ArdyRuntimeSettings(enabled=True), BodyProfile())
    assert b.snapshot()["rust_kernel"] == "ready"
    assert b.client.health() == response
    parsed = b.client.step({})
    pose = parsed["pose"]
    assert isinstance(pose["local_rot_mats"], np.ndarray)
    opts = dict(stride_scale=.85, fps=20., want_turn_sign=1.)
    turn = bridge._pose_turn_quality_metrics(pose, **opts)
    assert turn[2] is not None
    assert turn == bridge._pose_turn_quality_metrics(response["pose"], **opts)
    assert bridge._pose_min_head_y_ratio(pose) == bridge._pose_min_head_y_ratio(response["pose"])
    pose["local_rot_mats"] = pose["local_rot_mats"].tolist()
    assert parsed == response


@requires_rust
def test_chain_bounds_and_identity_cutoff():
    pose = _response(12)["pose"]
    rots = np.tile(np.eye(3), (12, 27, 1, 1))
    pose["local_rot_mats"] = rots
    root_y = [1.] * 12
    off = np.array([[0., -.3, 0.], [0., -.2, 0.]])
    heights, delta = native.chain_heights(rots, root_y, 19, off)
    np.testing.assert_allclose(heights, .5)
    assert delta == 0.
    assert native.chain_heights(rots, root_y, 26, off) is None
    assert native.chain_heights(rots[::-1], root_y, 19, off) is None
    assert native.chain_heights(rots, root_y[:-1], 19, off) is None
    opts = dict(stride_scale=1., fps=20., want_turn_sign=-1.)
    rots[1, 23, 0, 1] = 1e-4
    assert bridge._pose_turn_quality_metrics(pose, **opts)[2] is None
    rots[1, 23, 0, 1] = np.nextafter(1e-4, 1.)
    assert bridge._pose_turn_quality_metrics(pose, **opts)[2] == 0.


@requires_rust
@pytest.mark.parametrize("n,options", [
    (1, dict(stabilize_mode="off")),
    (13, dict(stabilize_mode="idle")),
    (40, dict(stabilize_mode="walking")),
    (40, dict(stabilize_mode="walking", is_braking=True, navigation_settle=True)),
    (30, dict(stabilize_mode="turning", navigation_settle=True)),
    (53, dict(stabilize_mode="expressive", preserve_relative_yaw=True, expressive_travel=True)),
])
def test_retarget_equivalence(monkeypatch, n, options):
    raw = _raw(_response(n))
    model = ArdyRetargeter(BodyProfile(height_m=1.73), hand_reach_scale=.82, head_mount_up_m=.09)
    options.update(anchor_heading_rad=.3, anchor_origin_xz=(.23, -.34), open_hands=True)
    def run():
        anchors, handoff = [], []
        frames = model.retarget_pose_dict(native.decode_step(raw, json.loads)["pose"],
            out_anchors=anchors, out_yaw_handoff=handoff, **options)
        return frames, anchors, handoff
    with monkeypatch.context() as patch:
        patch.setattr(native, "_lib", None)
        expected, anchors, handoff = run()
    # 禁止此处悄悄走回退，避免两次都用 Python 时误报一致。
    monkeypatch.setattr(model, "_extract_device_anchors_single", lambda *a: pytest.fail("意外回退"))
    actual, actual_anchors, actual_handoff = run()
    assert actual_anchors == anchors and actual_handoff == handoff
    assert len(expected) == len(actual) == n
    for ref, got in zip(expected, actual):
        assert got.root_offset_xz == ref.root_offset_xz
        assert got.controllers == ref.controllers
        for key, dev in ref.devices.items():
            other = got.devices[key]
            np.testing.assert_allclose(dev.position, other.position, atol=1e-12, rtol=0)
            np.testing.assert_allclose(dev.rotation, other.rotation, atol=1e-12, rtol=0)
