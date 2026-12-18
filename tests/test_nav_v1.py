# -*- coding: utf-8 -*-
"""V1 双系统视觉导航小脑单元测试（接地解析/置信度/双目3D/极坐标避障/控制状态机/桥符号对齐/回放）。"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from research.tools.g5_output_bridge import _extract_command
from research.tools.nav_v1.controller import (
    ActionCommand,
    ControllerConfig,
    NavController,
    plan_turn_steps,
)
from research.tools.nav_v1.grounder import (
    CameraIntrinsics,
    GroundingResult,
    compute_first_token_margin,
    parse_first_bbox,
)
from research.tools.nav_v1.stereo_geometry import (
    ClearanceProfile,
    StereoGeometryConfig,
    Target3D,
    compute_clearance_profile,
    depitch_points,
    project_bbox_to_3d,
)


def _make_grounding(
    *,
    visible: bool = True,
    bearing: float = 0.0,
    elev: float = 0.0,
    margin: float = 5.0,
    box_h: float = 0.25,
    box_area: float = 0.08,
) -> GroundingResult:
    return GroundingResult(
        obj="table",
        visible=visible,
        raw_visible=visible,
        bbox_norm=(400.0, 400.0, 600.0, 650.0) if visible else None,
        center_norm=(500.0, 525.0) if visible else None,
        bearing_ccw_deg=bearing if visible else None,
        elev_up_deg=elev if visible else None,
        box_w_frac=box_area / max(1e-3, box_h) if visible else 0.0,
        box_h_frac=box_h if visible else 0.0,
        box_area_frac=box_area if visible else 0.0,
        first_token="```" if visible else "There",
        logp_box=-0.01 if visible else -3.0,
        logp_refuse=-5.01 if visible else -0.1,
        margin=margin,
        wall_ms=350.0,
        prompt_ms=70.0,
        predicted_ms=270.0,
        predicted_n=35,
        finish_reason="stop",
        raw_content="",
    )


# ------------------------------------------------------------------ 1. Grounder 解析与置信度
def test_parse_first_bbox_handles_stop_truncated_and_refusal() -> None:
    # stop 截停后的局部 JSON（2026-12-17 实测样本）
    truncated = '```json\n[\n\t{"bbox_2d": [277, 298, 398, 598]'
    assert parse_first_bbox(truncated) == (277.0, 298.0, 398.0, 598.0)

    # 完整 JSON
    full = '```json\n[\n\t{"bbox_2d": [10, 20, 300, 400], "label": "chair"}\n]\n```'
    assert parse_first_bbox(full) == (10.0, 20.0, 300.0, 400.0)

    # 负样本自然语言拒答 → None
    assert parse_first_bbox("There is no object belonging to the provided categories: red bus") is None
    assert parse_first_bbox("[]") is None

    # 0..1 归一化浮点兼容
    assert parse_first_bbox('{"bbox_2d": [0.1, 0.2, 0.5, 0.6]}') == (100.0, 200.0, 500.0, 600.0)


def test_first_token_margin_separates_positive_and_ambiguous_negative() -> None:
    pos_choice = {
        "logprobs": {
            "content": [
                {
                    "token": "```",
                    "logprob": -0.005,
                    "top_logprobs": [
                        {"token": "```", "logprob": -0.005},
                        {"token": "There", "logprob": -6.5},
                    ],
                }
            ]
        }
    }
    tok, lpb, lpr, margin = compute_first_token_margin(pos_choice)
    assert tok == "```"
    assert lpb == pytest.approx(-0.005)
    assert lpr == pytest.approx(-6.5)
    assert margin == pytest.approx(6.495)

    # 暗夜假阳性：argmax 选了 ```，但 margin 仅 +0.085 < 1.0 → 应被闸门拦截
    fp_choice = {
        "logprobs": {
            "content": [
                {
                    "token": "```",
                    "logprob": -0.712,
                    "top_logprobs": [
                        {"token": "```", "logprob": -0.712},
                        {"token": "There", "logprob": -0.797},
                    ],
                }
            ]
        }
    }
    _, _, _, fp_margin = compute_first_token_margin(fp_choice)
    assert fp_margin is not None and fp_margin < 1.0


def test_camera_intrinsics_pinhole_signs_and_fov() -> None:
    K = np.array([[303.75, 0.0, 540.0], [0.0, 303.75, 303.0], [0.0, 0.0, 1.0]])
    intr = CameraIntrinsics.from_matrix(K, (1080, 606))
    assert intr.horizontal_fov_deg == pytest.approx(121.28, abs=0.1)

    # 左侧像素 → 正 bearing (CCW/左转)；上方像素 → 正 elev (抬头)
    b_left, e_up = intr.pixel_to_angles_deg(540.0 - 303.75, 303.0 - 303.75)
    assert b_left == pytest.approx(45.0, abs=1e-3)
    assert e_up == pytest.approx(45.0, abs=1e-3)

    # 右下像素 → 负 bearing, 负 elev
    b_right, e_down = intr.pixel_to_angles_deg(540.0 + 303.75, 303.0 + 303.75)
    assert b_right == pytest.approx(-45.0, abs=1e-3)
    assert e_down == pytest.approx(-45.0, abs=1e-3)


# ------------------------------------------------------------------ 2. Stereo 3D 与极坐标避障
def test_depitch_points_exact_rotation() -> None:
    # 相机抬头 +90° 时，相机正前 (1, 0, 0) 应指向水平系正上方 (0, 0, 1)
    pts = np.array([[1.0, 0.2, 0.0]], dtype=np.float32)
    lvl = depitch_points(pts, pitch_up_deg=90.0)
    assert lvl[0, 0] == pytest.approx(0.0, abs=1e-5)
    assert lvl[0, 1] == pytest.approx(0.2, abs=1e-5)
    assert lvl[0, 2] == pytest.approx(1.0, abs=1e-5)

    # 相机低头 -30° 时，水平前方 (1, 0, 0) 在相机系下是 (cos30, 0, +sin30)，去俯仰应还原回 (1, 0, 0)
    p = math.radians(30.0)
    pts_cam = np.array([[math.cos(p), 0.0, math.sin(p)]], dtype=np.float32)
    restored = depitch_points(pts_cam, pitch_up_deg=-30.0)
    assert restored[0, 0] == pytest.approx(1.0, abs=1e-5)
    assert restored[0, 2] == pytest.approx(0.0, abs=1e-5)


def test_project_bbox_to_3d_locks_foreground_over_background_wall() -> None:
    intr = CameraIntrinsics(width=1000, height=1000, fx=500.0, fy=500.0, cx=500.0, cy=500.0)
    cfg = StereoGeometryConfig(world_scale=1.0, min_target_points=10)
    rng = np.random.default_rng(42)
    # 前景目标在 x=2.0m（画面中央 [400..600]），后面有一堵墙在 x=5.0m
    fg = np.column_stack([
        np.full(60, 2.0) + rng.normal(0, 0.03, 60),
        rng.uniform(-0.15, 0.15, 60),
        rng.uniform(-0.15, 0.15, 60),
    ])
    bg = np.column_stack([
        np.full(60, 5.0) + rng.normal(0, 0.03, 60),
        rng.uniform(-0.4, 0.4, 60),
        rng.uniform(-0.4, 0.4, 60),
    ])
    pts = np.vstack([fg, bg]).astype(np.float32)
    t3d = project_bbox_to_3d((400.0, 400.0, 600.0, 600.0), pts, intr, cfg)
    assert t3d.valid
    assert t3d.dist_m == pytest.approx(2.0, abs=0.12)


def test_clearance_profile_detects_center_obstacle_and_excludes_floor_and_target() -> None:
    cfg = StereoGeometryConfig(world_scale=1.0, default_eye_height_m=1.25)
    rng = np.random.default_rng(7)
    # 地面点 z = -1.25m
    floor = np.column_stack([
        rng.uniform(0.6, 3.8, 1200),
        rng.uniform(-2.0, 2.0, 1200),
        np.full(1200, -1.25) + rng.normal(0, 0.01, 1200),
    ])
    # 正前方 x = 1.2m, y ∈ [-0.25, +0.25], 高出地面 0.5..1.1m 的矮桌/灌木
    obs = np.column_stack([
        np.full(400, 1.2) + rng.normal(0, 0.02, 400),
        rng.uniform(-0.25, 0.25, 400),
        rng.uniform(-0.75, -0.15, 400),
    ])
    pts = np.vstack([floor, obs]).astype(np.float32)

    prof = compute_clearance_profile(pts, cfg)
    assert prof.floor_z_world_m == pytest.approx(-1.25, abs=0.06)
    # 正前应检出障碍（~1.05m），而两侧空旷（>3.5m）
    assert prof.front_clear_m < 1.3
    assert prof.left_clear_m > 3.0
    assert prof.right_clear_m > 3.0

    # 若这堆点正是目标本体，传入 exclude_target 后应放行
    t3d = Target3D(True, 1.2, 1.2, 0.0, 0.8, 0.0, 100)
    prof_excl = compute_clearance_profile(pts, cfg, exclude_target=t3d, target_exclude_radius_m=0.5)
    assert prof_excl.front_clear_m > 3.0


# ------------------------------------------------------------------ 3. 控制器与 OutputBridge 符号核验
def test_action_command_bridge_sign_alignment() -> None:
    # 向左转 +15°、抬头 +10°、前进 0.6
    cmd = ActionCommand(delta_yaw_ccw_deg=15.0, delta_pitch_up_deg=10.0, forward_axis=0.6)
    extracted = _extract_command(cmd.to_bridge_action(), pitch_limit_deg=45.0)
    # OutputBridge 约定：correction_deg > 0 为左转，hmd_pitch_deg > 0 为抬头
    assert extracted["correction_deg"] == pytest.approx(15.0)
    assert extracted["hmd_pitch_deg"] == pytest.approx(10.0)
    assert extracted["vertical"] == pytest.approx(0.6)


def test_controller_ego_reprojection_and_avoidance_and_arrival() -> None:
    ctrl = NavController("table", ControllerConfig(stop_dist_m=0.90, arrival_confirm_frames=2))
    # 1) 目标在左侧 +30°、距离 2.5m
    ctrl.update_observation(_make_grounding(bearing=30.0, elev=5.0), Target3D(True, 2.5, 2.16, 1.25, 0.6, 30.0, 80), now_s=1.0)
    # 自身左转 +12° → 目标相对车体应缩回 +18°
    ctrl.apply_ego_rotation(delta_yaw_ccw_deg=12.0, delta_pitch_up_deg=5.0)
    assert ctrl.target.bearing_ccw_deg == pytest.approx(18.0)
    assert ctrl.target.elev_up_deg == pytest.approx(0.0)

    # 2) 正前方 0.5m 有障碍，左侧空旷 → 避障器应往左拨开而不是直撞
    ctrl.update_observation(_make_grounding(bearing=0.0), Target3D(True, 2.5, 2.5, 0.0, 0.6, 0.0, 80), now_s=2.0)
    angles = tuple(float(a) for a in range(-60, 61, 10))
    # 中心 [-10, 0, +10] 堵在 0.4m，左侧 [+20..+60] 全通 4.0m，右侧 [-60..-20] 较窄 1.0m
    inflated = tuple(
        0.4 if abs(a) <= 10 else (4.0 if a >= 20 else 1.0)
        for a in angles
    )
    prof = ClearanceProfile(angles, inflated, inflated, 0.4, 4.0, 1.0, -1.25, 200, 1000)
    cmd, outcome = ctrl.step_approach(prof, now_s=2.0)
    assert outcome is None
    assert cmd.steer_heading_deg >= 20.0
    assert cmd.mode == "avoid_left"

    # 3) 连续 2 帧到达 <= 0.90m → 触发 arrived 并停止
    clear_all = ClearanceProfile(angles, tuple(4.0 for _ in angles), tuple(4.0 for _ in angles), 4.0, 4.0, 4.0, -1.25, 0, 1000)
    ctrl.update_observation(_make_grounding(bearing=3.0), Target3D(True, 0.80, 0.80, 0.04, 0.6, 3.0, 80), now_s=3.0)
    cmd1, out1 = ctrl.step_approach(clear_all, now_s=3.0)
    assert out1 is None  # 第 1 帧等待二次确认
    ctrl.update_observation(_make_grounding(bearing=2.0), Target3D(True, 0.78, 0.78, 0.03, 0.6, 2.0, 80), now_s=3.4)
    cmd2, out2 = ctrl.step_approach(clear_all, now_s=3.4)
    assert out2 is not None and out2.status == "arrived"
    assert cmd2.stop is True


def test_controller_lost_and_osc_stall_self_termination() -> None:
    ctrl = NavController("tent", ControllerConfig(lost_max_obs=3, stall_recover_s=1.0, stall_abort_s=2.5))
    angles = tuple(float(a) for a in range(-60, 61, 10))
    clear_all = ClearanceProfile(angles, tuple(4.0 for _ in angles), tuple(4.0 for _ in angles), 4.0, 4.0, 4.0, -1.25, 0, 1000)

    # 先看到目标，再连续 3 帧不可见 → 自动返回 lost
    ctrl.update_observation(_make_grounding(bearing=-20.0), Target3D(True, 3.0, 2.8, -1.0, 0.5, -20.0, 50), now_s=1.0)
    ctrl.update_observation(_make_grounding(visible=False, margin=-1.5), None, now_s=1.4)
    cmd_r, out_r = ctrl.step_approach(clear_all, now_s=1.4)
    assert out_r is None and cmd_r.mode == "reacquire" and cmd_r.delta_yaw_ccw_deg < 0  # 朝最后可见右侧回找

    ctrl.update_observation(_make_grounding(visible=False, margin=-1.5), None, now_s=1.8)
    ctrl.update_observation(_make_grounding(visible=False, margin=-1.5), None, now_s=2.2)
    cmd_l, out_l = ctrl.step_approach(clear_all, now_s=2.2)
    assert out_l is not None and out_l.status == "lost" and cmd_l.stop

    # OSC 堵转：一直下发前进但速度 < 0.08m/s → 先 recover 后 abort blocked
    ctrl.reset("tent")
    ctrl.update_observation(_make_grounding(bearing=0.0), Target3D(True, 3.0, 3.0, 0.0, 0.5, 0.0, 50), now_s=10.0)
    cmd_go, _ = ctrl.step_approach(clear_all, now_s=10.0, osc_speed_mps=0.0)
    assert cmd_go.forward_axis > 0.3
    # 堵住 1.2s → recover（期间 VLM 仍正常看到目标）
    ctrl.step_approach(clear_all, now_s=10.1, osc_speed_mps=0.01)
    ctrl.update_observation(_make_grounding(bearing=0.0), Target3D(True, 3.0, 3.0, 0.0, 0.5, 0.0, 50), now_s=11.3)
    cmd_rec, out_rec = ctrl.step_approach(clear_all, now_s=11.3, osc_speed_mps=0.01)
    assert out_rec is None and cmd_rec.mode == "stall_recover"
    # 脱困后依然顶死到 13.0s（不重置 _stall_since_s）→ 自动终止 blocked
    ctrl.update_observation(_make_grounding(bearing=0.0), Target3D(True, 3.0, 3.0, 0.0, 0.5, 0.0, 50), now_s=12.8)
    cmd_blk, out_blk = ctrl.step_approach(clear_all, now_s=13.0, osc_speed_mps=0.0)
    assert out_blk is not None and out_blk.status == "blocked" and cmd_blk.stop


def test_plan_turn_steps_sums_to_exact_angle() -> None:
    cmds = plan_turn_steps(-40.0, max_step_deg=15.0)
    assert cmds[-1].stop is True
    assert sum(c.delta_yaw_ccw_deg for c in cmds[:-1]) == pytest.approx(-40.0)


def test_replay_on_real_navmesh_recording_npz_and_sgbm(tmp_path: Path) -> None:
    rec_dir = _REPO_ROOT / "navmesh_recordings" / "20261031_001200"
    if not rec_dir.exists():
        pytest.skip("navmesh_recordings/20261031_001200 not present")
    from research.tools.nav_v1.replay import run_replay

    def fake_locate(rgb: np.ndarray, obj: str, intr: CameraIntrinsics) -> GroundingResult:
        # 指向画室右侧木桌区域 [650, 520, 950, 820]
        u, v = intr.norm_to_pixel(800.0, 670.0)
        b, e = intr.pixel_to_angles_deg(u, v)
        return _make_grounding(visible=True, bearing=b, elev=e, margin=5.5)

    for src in ("npz", "sgbm"):
        out_dir = tmp_path / f"rep_{src}"
        res = run_replay(
            rec_dir,
            "wooden worktable",
            start_kf=0,
            end_kf=10,
            stride=5,
            stereo_source=src,
            locate_fn=fake_locate,
            out_dir=out_dir,
        )
        assert res["summary"]["frames_total"] == 3
        assert res["summary"]["stereo_3d_valid_count"] >= 2
        assert (out_dir / "sheet_replay.jpg").exists()
        assert (out_dir / "replay_results.json").exists()


def test_osc_velocity_monitor_unconfirmed_and_graceful_stop() -> None:
    from research.tools.nav_v1.live_runner import OscVelocityMonitor

    # 绑定临时随机空闲端口（listen_port=0 不会占用 9001）
    mon = OscVelocityMonitor(listen_port=0)
    try:
        started = mon.start()
        st = mon.status()
        assert started is True, f"OscVelocityMonitor failed to start: {st}"
        assert st["available"] is True
        # 尚未收到 Avatar 回传 VelocityX/Z 时必须返回 None，绝不能假报 0.0 误判堵转
        assert mon.read_speed_mps() is None
    finally:
        mon.stop()


def test_web_ui_http_api_roundtrip_and_dry_run_turn() -> None:
    import json
    import threading
    import time
    import urllib.request

    from research.tools.nav_v1.web_ui import NavV1AppState, create_server

    state = NavV1AppState(
        server_url="http://127.0.0.1:18999",  # 离线端口，验证健康检查不阻塞
        osc_listen_port=0,
        auto_connect_camera=False,
    )
    httpd = create_server(state, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()

    def get(path: str) -> bytes:
        with urllib.request.urlopen(base + path, timeout=3.0) as r:
            assert r.status == 200
            return r.read()

    def post(path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as r:
            assert r.status == 200
            return json.loads(r.read().decode("utf-8"))

    try:
        html = get("/").decode("utf-8")
        assert "Nav V1" in html and "/api/hud.jpg" in html

        jpg = get("/api/hud.jpg")
        assert jpg[:2] == b"\xff\xd8"  # 合法 JPEG 占位图

        st = json.loads(get("/api/status").decode("utf-8"))
        assert st["dry_run"] is True
        assert st["estop"] is False
        assert st["config"]["margin_threshold"] == pytest.approx(1.0)

        # 热更新配置
        cfg_res = post("/api/config", {"margin_threshold": 2.0, "x_bias_px_448": 0.0, "stop_dist_m": 1.1})
        assert cfg_res["ok"] is True
        assert cfg_res["config"]["margin_threshold"] == pytest.approx(2.0)
        assert cfg_res["config"]["stop_dist_m"] == pytest.approx(1.1)

        # dry_run 下执行确定性 turn(+30°)，校验 HMD 累加角精确为 +30° 且自终止 turned
        r_turn = post("/api/skill", {"skill": "turn", "deg": 30.0})
        assert r_turn["ok"] is True
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = json.loads(get("/api/status").decode("utf-8"))
            if not st["task"]["running"] and st["task"]["last_outcome"] is not None:
                break
            time.sleep(0.05)
        assert st["task"]["last_outcome"]["status"] == "turned"
        assert st["euler_deg"]["yaw_deg"] == pytest.approx(30.0, abs=0.5)

        # E-STOP 锁死与解除
        assert post("/api/estop", {})["estop"] is True
        assert json.loads(get("/api/status").decode("utf-8"))["estop"] is True
        assert post("/api/resume", {})["estop"] is False
        assert json.loads(get("/api/status").decode("utf-8"))["estop"] is False
    finally:
        httpd.shutdown()
        httpd.server_close()
        state.close()


def test_live_bug_regressions_15hz_spin_latency_pitch_and_mirror_arrival() -> None:
    angles = tuple(float(a) for a in range(-60, 61, 10))
    clear_all = ClearanceProfile(
        angles, tuple(4.0 for _ in angles), tuple(4.0 for _ in angles), 4.0, 4.0, 4.0, -1.25, 0, 1000
    )
    ctrl = NavController("avatar mirror", ControllerConfig(stop_dist_m=0.90, arrival_confirm_frames=2))

    # 1) 15Hz (dt=0.067s) 转向速率回归：绝不能再出现 14~18°/tick (210~270°/s) 的高速陀螺
    ctrl.update_observation(
        _make_grounding(bearing=45.0, elev=20.0),
        Target3D(True, 3.0, 2.1, 2.1, 0.8, 45.0, 80),
        now_s=1.0,
    )
    cmd_15hz, _ = ctrl.step_approach(clear_all, now_s=1.067, dt_s=0.067, current_pitch_up_deg=20.0)
    assert 0.0 < cmd_15hz.delta_yaw_ccw_deg <= 4.0  # <= 55 deg/s * 0.067s ≈ 3.7°
    # approach 期间抬头 +20° 应平缓往 0° 回平（delta_pitch_up < 0）
    assert cmd_15hz.delta_pitch_up_deg < 0.0

    # reacquire 在 15Hz 下每拍也必须被限在 <= 2.2°（~28 deg/s），不再 210°/s 狂转
    ctrl.update_observation(_make_grounding(visible=False, margin=-1.0), None, now_s=1.2)
    cmd_reacq, _ = ctrl.step_approach(clear_all, now_s=1.267, dt_s=0.067, current_pitch_up_deg=15.0)
    assert cmd_reacq.mode == "reacquire"
    assert 0.0 < abs(cmd_reacq.delta_yaw_ccw_deg) <= 2.2
    assert cmd_reacq.delta_pitch_up_deg < 0.0

    # 2) Smith Predictor 异步延迟补偿：抓拍时目标偏左 +20°，推理 380ms 期间自身已左转 +16° → 补偿后仅剩 +4°
    ctrl.update_observation(
        _make_grounding(bearing=20.0, elev=0.0),
        Target3D(True, 2.5, 2.3, 0.85, 0.8, 20.0, 80),
        now_s=2.0,
        ego_delta_yaw_since_capture_deg=16.0,
    )
    assert ctrl.target.bearing_ccw_deg == pytest.approx(4.0, abs=1e-3)

    # 3) 镜面穿透 + 硬近墙护栏：镜中虚像 dist3D=3.29m 但物理前障仅 0.38m、镜子占 85% 画面
    close_wall = ClearanceProfile(
        angles, tuple(0.38 if abs(a) <= 10 else 3.0 for a in angles),
        tuple(0.38 if abs(a) <= 10 else 3.0 for a in angles),
        0.38, 3.0, 3.0, -1.25, 400, 1000,
    )
    ctrl.update_observation(
        _make_grounding(bearing=2.0, box_h=0.85, box_area=0.72),
        Target3D(True, 3.29, 3.29, 0.1, 0.8, 2.0, 80),
        now_s=2.4,
    )
    # 同一帧 VLM 连续跑两拍 15Hz：硬护栏必须立刻停走（fwd=0），但不能靠同一帧误计两次到达
    c1, o1 = ctrl.step_approach(close_wall, now_s=2.46, dt_s=0.067)
    assert o1 is None and c1.forward_axis == 0.0
    c1b, o1b = ctrl.step_approach(close_wall, now_s=2.53, dt_s=0.067)
    assert o1b is None and c1b.forward_axis == 0.0

    # 第 2 帧独立 VLM 确认同样贴镜 → 立刻自终止 arrived
    ctrl.update_observation(
        _make_grounding(bearing=1.0, box_h=0.88, box_area=0.75),
        Target3D(True, 3.25, 3.25, 0.05, 0.8, 1.0, 80),
        now_s=2.8,
    )
    c2, o2 = ctrl.step_approach(close_wall, now_s=2.85, dt_s=0.067)
    assert o2 is not None and o2.status == "arrived" and c2.stop is True


def test_live_runner_euler_no_gimbal_flip_beyond_90_deg() -> None:
    from research.tools.nav_v1.live_runner import LiveNavV1

    runner = LiveNavV1(dry_run=True, osc_listen_port=0)
    try:
        runner.open(need_camera=False, warmup_vlm=False)
        for target_yaw in (120.0, -150.0, 175.0):
            runner._bridge._sink.yaw_rad = math.radians(target_yaw)
            runner._bridge._sink.pitch_rad = 0.0
            runner._bridge._sink._ramp_t0 = 0.0
            eu = runner._current_euler_deg()
            assert eu["yaw_deg"] == pytest.approx(target_yaw, abs=0.1)
            assert eu["pitch_deg"] == pytest.approx(0.0, abs=0.1)
    finally:
        runner.close()


# ------------------------------------------------------------------ 4. 3D OBB 几何校准单元测试
def test_obb_v2_tear_gate_label_classification_and_wall_plane_inscribed_rect() -> None:
    from research.tools.nav_v1.obb_3d import (
        classify_obb_mode,
        detect_stereo_tear,
        extract_frame_obbs,
        _project_lvl_points_to_image,
    )

    # 1) 词边界分类回归：'indoor grass patch' 绝不能匹配 'door' 变成竖墙；泛地板自动跳过
    assert classify_obb_mode("indoor grass patch", "hazard_zone", navigable=False) == "floor_patch"
    assert classify_obb_mode("dark doorway", "doorway", navigable=True) == "wall_plane"
    assert classify_obb_mode("wooden floor", "prop", navigable=True) == "skip_floor"
    assert classify_obb_mode("glowing blue pool", "hazard_zone", navigable=False) == "floor_patch"
    assert classify_obb_mode("wooden worktable", "furniture", navigable=True) == "solid_obb"

    # 2) L/R 撕裂门控：地面塌缩到 -0.55m 必拦；正常地面 -1.28m 与悬崖 -1.66m 必放行
    rng = np.random.default_rng(7)
    def _make_floor(z_val: float, n: int = 400) -> np.ndarray:
        return np.column_stack([
            rng.uniform(0.8, 3.5, n),
            rng.uniform(-1.5, 1.5, n),
            np.full(n, z_val) + rng.normal(0.0, 0.015, n),
        ]).astype(np.float32)

    torn_bad, _, _ = detect_stereo_tear(_make_floor(-0.55), default_eye_height_m=1.26)
    torn_ok, _, _ = detect_stereo_tear(_make_floor(-1.28), default_eye_height_m=1.26)
    torn_cliff, _, _ = detect_stereo_tear(_make_floor(-1.66), default_eye_height_m=1.26)
    assert torn_bad is True
    assert torn_ok is False
    assert torn_cliff is False

    # 3) 俯仰 -17° 斜看墙面门洞：wall_plane RANSAC + 内接矩形应精确反演出真实门尺寸（宽 ~1.0m, 高 ~2.0m）
    intr = CameraIntrinsics(width=1080, height=606, fx=303.75, fy=303.75, cx=540.0, cy=303.0)
    pitch_deg = -17.0
    # 真实斜墙：法线朝向 (cos 25°, sin 25°)，距相机 d = 2.6m，门宽 s ∈ [-0.5, +0.5] (1.0m)，高 z ∈ [-1.26, +0.74] (2.0m)
    ang = math.radians(25.0)
    nv = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
    tv = np.array([nv[1], -nv[0]], dtype=np.float64)
    d_wall = 2.6
    # 生成真实门四周的墙面点 + 地板点
    ss = rng.uniform(-1.4, 1.4, 2500)
    zz = rng.uniform(-1.26, 1.2, 2500)
    wall_xy = nv[None, :] * d_wall + tv[None, :] * ss[:, None]
    wall_lvl = np.column_stack([wall_xy, zz]).astype(np.float32)
    floor_lvl = _make_floor(-1.26, 800)
    scene_lvl = np.vstack([wall_lvl, floor_lvl])
    scene_cam = depitch_points(scene_lvl, pitch_up_deg=-pitch_deg)

    # 计算真实门 4 个 3D 角点在俯仰图像中的外接 2D AABB
    door_corners_lvl = np.array([
        [*(nv * d_wall + tv * (-0.5)), -1.26],
        [*(nv * d_wall + tv * (+0.5)), -1.26],
        [*(nv * d_wall + tv * (+0.5)), +0.74],
        [*(nv * d_wall + tv * (-0.5)), +0.74],
    ], dtype=np.float32)
    uv_d, ok_d = _project_lvl_points_to_image(door_corners_lvl, intr, pitch_up_deg=pitch_deg)
    assert np.all(ok_d)
    x1n = float(uv_d[:, 0].min()) / intr.width * 1000.0
    x2n = float(uv_d[:, 0].max()) / intr.width * 1000.0
    y1n = float(uv_d[:, 1].min()) / intr.height * 1000.0
    y2n = float(uv_d[:, 1].max()) / intr.height * 1000.0

    accepted, rejected, meta = extract_frame_obbs(
        [{"label": "dark doorway", "category": "doorway", "navigable": True, "bbox_2d": [x1n, y1n, x2n, y2n]}],
        scene_cam,
        intr,
        world_scale=1.0,
        pitch_up_deg=pitch_deg,
        default_eye_height_m=1.26,
    )
    assert meta["stereo_torn"] is False
    assert len(accepted) == 1, f"rejected={rejected}"
    _, obb, _ = accepted[0]
    assert obb.fit_mode == "wall_plane"
    assert obb.size_lwh[0] == pytest.approx(1.0, abs=0.14)
    assert obb.size_lwh[2] == pytest.approx(2.0, abs=0.16)

    # 4) 前景归属测试：前景画架挡住后景无深度铁架，铁架必须被拒收而非复制画架坐标
    easel_lvl = np.column_stack([
        rng.uniform(1.8, 2.2, 600),
        rng.uniform(-0.25, 0.25, 600),
        rng.uniform(-1.10, 0.20, 600),
    ]).astype(np.float32)
    s2_cam = depitch_points(np.vstack([easel_lvl, floor_lvl]), pitch_up_deg=0.0)
    uv_e, _ = _project_lvl_points_to_image(easel_lvl, intr, pitch_up_deg=0.0)
    ex1, ex2 = float(uv_e[:, 0].min()) / intr.width * 1000.0, float(uv_e[:, 0].max()) / intr.width * 1000.0
    ey1, ey2 = float(uv_e[:, 1].min()) / intr.height * 1000.0, float(uv_e[:, 1].max()) / intr.height * 1000.0
    acc2, rej2, _ = extract_frame_obbs(
        [
            {"label": "wooden easel", "category": "prop", "navigable": True, "bbox_2d": [ex1, ey1, ex2, ey2]},
            {"label": "metal shelving", "category": "furniture", "navigable": True, "bbox_2d": [ex1 - 20, ey1 - 20, ex2 + 20, ey2 + 20]},
        ],
        s2_cam,
        intr,
        world_scale=1.0,
        pitch_up_deg=0.0,
        default_eye_height_m=1.26,
    )
    assert len(acc2) == 1 and acc2[0][0]["label"] == "wooden easel"
    assert any(r["label"] == "metal shelving" for r in rej2)

    # 5) 深度差 4cm（3.17m vs 3.21m）同心框回归：不能因 0.1m 粗取整打平导致小框后景反抢前景
    from research.tools.nav_v1.semantic_map import apply_near_depth_dimming
    from research.tools.nav_v1.obb_3d import draw_map_obb_reprojection

    rgb = np.full((606, 1080, 3), 200, dtype=np.uint8)
    # 仅画面左侧 u=200..300 有 2.0m 近景，右侧 u=800..900 无近景
    near_pts = np.column_stack([
        np.full(300, 2.0),
        rng.uniform(1.5, 2.2, 300),
        rng.uniform(-0.3, 0.3, 300),
    ]).astype(np.float32)
    dim = apply_near_depth_dimming(rgb, near_pts, intr, world_scale=1.0, max_range_world_m=5.0, far_gain=0.5)
    assert float(dim[300, 260].mean()) > float(dim[300, 900].mean()) + 60.0

    # 地图回投正交逆变换：正前方 3m 的框应被画进画面，背后 -3m 的框必须跳过
    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    T_eye = np.eye(4, dtype=np.float64)
    intr_s = intr.scaled(640, 360)
    c_front = [[3.0, -0.3, -0.3], [3.4, -0.3, -0.3], [3.4, 0.3, -0.3], [3.0, 0.3, -0.3],
               [3.0, -0.3, 0.3], [3.4, -0.3, 0.3], [3.4, 0.3, 0.3], [3.0, 0.3, 0.3]]
    c_back = [[-p[0], p[1], p[2]] for p in c_front]
    assert draw_map_obb_reprojection(canvas, c_front, T_eye, 0.755, intr_s, (0, 255, 0), label="box") is True
    assert draw_map_obb_reprojection(canvas, c_back, T_eye, 0.755, intr_s, (0, 255, 0), label="back") is False


def test_obb_v3_prop_no_floor_snap_hazard_levels_manhattan_and_merge_dedup() -> None:
    from research.tools.nav_v1.obb_3d import (
        canonical_label_family,
        classify_hazard_level,
        compute_global_manhattan_rad,
        extract_obb_3d_for_frame,
        merge_map_obbs,
        _box_corners_from_rect,
        _project_lvl_points_to_image,
    )

    # 1) 硬/软危险区分
    assert classify_hazard_level("indoor grass patch", "hazard_zone") == ("soft", False)
    assert classify_hazard_level("glowing blue pool", "hazard_zone") == ("hard", True)
    assert classify_hazard_level("cliff edge", "hazard_zone") == ("hard", True)
    assert classify_hazard_level("wooden worktable", "furniture") == ("none", False)

    # 2) 同义词族归一（避免 'mop' 误吞 'mop bucket'）
    assert canonical_label_family("wooden worktable") == canonical_label_family("wooden side table")
    assert canonical_label_family("teal door") == canonical_label_family("dark doorway")
    assert canonical_label_family("mop") != canonical_label_family("mop bucket")

    # 3) 全局曼哈顿圆均值抗离群（5 帧 ~22° + 1 帧 80° 离群 → 仍稳在 ~22°）
    rad, conf = compute_global_manhattan_rad([(21.5, 0.8), (22.5, 0.85), (23.0, 0.7), (21.0, 0.75), (22.0, 0.8), (80.0, 0.8)])
    assert rad is not None and conf >= 0.70
    assert math.degrees(rad) == pytest.approx(22.0, abs=1.0)

    # 4) prop 在货架下层（离地 0.40..0.65m）绝不能被拉到地面；furniture 可以贴地
    rng = np.random.default_rng(11)
    intr = CameraIntrinsics(width=1080, height=606, fx=303.75, fy=303.75, cx=540.0, cy=303.0)
    floor = np.column_stack([rng.uniform(0.8, 3.2, 600), rng.uniform(-1.5, 1.5, 600), np.full(600, -1.26)]).astype(np.float32)
    shelf_pot = np.column_stack([rng.uniform(1.8, 2.0, 400), rng.uniform(-0.15, 0.15, 400), rng.uniform(-0.86, -0.60, 400)]).astype(np.float32)
    pts = np.vstack([floor, shelf_pot])
    uv, _ = _project_lvl_points_to_image(shelf_pot, intr)
    box = (float(uv[:, 0].min()) / intr.width * 1000, float(uv[:, 1].min()) / intr.height * 1000,
           float(uv[:, 0].max()) / intr.width * 1000, float(uv[:, 1].max()) / intr.height * 1000)
    obb_prop, _, _ = extract_obb_3d_for_frame(box, "black pot", "prop", pts, intr, world_scale=1.0, floor_z_override=-1.26)
    obb_furn, _, _ = extract_obb_3d_for_frame(box, "wooden stool", "furniture", pts, intr, world_scale=1.0, floor_z_override=-1.26)
    assert obb_prop is not None and obb_prop.height_above_floor_range[0] > 0.30
    assert obb_furn is not None and obb_furn.height_above_floor_range[0] == pytest.approx(0.0, abs=0.02)

    # 5) 跨圈合并防拉胖 + 同帧两张独立凳子不误合
    def _mk(kf: int, lbl: str, cx: float, cy: float, q: float = 1.0) -> dict:
        r = np.array([[cx - 0.2, cy - 0.15], [cx + 0.2, cy - 0.15], [cx + 0.2, cy + 0.15], [cx - 0.2, cy + 0.15]])
        c8, fp4, ctr, lwh, _ = _box_corners_from_rect(r, -1.26, -0.76)
        return {
            "kf_id": kf, "label": lbl, "category": "furniture", "fit_mode": "solid_obb",
            "size_lwh": lwh, "coverage": 0.6, "quality_score": q,
            "center_map_world": list(ctr), "footprint_map_world": fp4, "corners_8_map_world": c8,
            "_pts_map": np.asarray(c8, dtype=np.float32),
        }

    # SM-4：默认固定 drift_thr_m=0.65m 下，跨圈 Δkf=250 漂移 1.2m 不再误并；
    # 在 0.65m 内或显式放宽 drift_thr_m=1.3 时合并为 1 个，且长度保持 0.40m（不拉胖成 1.6m）
    pair_far = [_mk(0, "wooden stool", 0.0, 0.0, q=1.2), _mk(250, "wooden stool", 1.2, 0.0, q=0.8)]
    assert len(merge_map_obbs(pair_far)) == 2
    m1 = merge_map_obbs([_mk(0, "wooden stool", 0.0, 0.0, q=1.2), _mk(250, "wooden stool", 0.55, 0.0, q=0.8)])
    assert len(m1) == 1
    assert m1[0]["kf_ids"] == [0, 250]
    assert m1[0]["size_lwh"][0] == pytest.approx(0.40, abs=0.02)
    m1_wide = merge_map_obbs(pair_far, drift_thr_m=1.3)
    assert len(m1_wide) == 1
    assert m1_wide[0]["kf_ids"] == [0, 250]
    assert m1_wide[0]["size_lwh"][0] == pytest.approx(0.40, abs=0.02)

    # 同帧相距 1.1m 的两张独立凳子 → 保持 2 个
    m2 = merge_map_obbs([_mk(16, "wooden stool", 0.0, 0.0), _mk(16, "wooden stool", 1.1, 0.0)])
    assert len(m2) == 2






