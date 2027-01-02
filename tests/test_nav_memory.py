from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import config
from neko_anyadance_body.backend import nav_memory
from neko_anyadance_body.backend.nav_memory import (MemoryConfig, NavMemoryStore, config_from_plugin,
                                                    load_features, world_dir_name)

WORLD = {"world_key": "wrld_abc:inst/1", "world_name": "泳池", "world_source": "manual_id"}


def feat(n: int = 50) -> SimpleNamespace:
    rng = np.random.default_rng(n)
    return SimpleNamespace(xyz=rng.normal(size=(n, 3)).astype(np.float32),
                           des3d=rng.integers(0, 255, (n, 32), dtype=np.uint8),
                           K=np.eye(3), size=(720, 405), eye_y=0.0, uv=np.zeros((n, 2)))


def table(n: int) -> dict:
    T = np.repeat(np.eye(4)[None], n, 0)
    T[:, 0, 3] = np.arange(n)
    return {"ids": np.arange(n), "T_map": T, "T_dr": T, "dist_m": np.arange(n, dtype=float),
            "t_s": np.arange(n, dtype=float)}


class NavMemoryStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = NavMemoryStore(self.root, MemoryConfig(min_session_keyframes=3))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _session(self, n: int = 5, refresh_last: bool = False) -> str:
        w, reason = self.store.begin(WORLD, {"world_scale": 0.755})
        self.assertIsNone(reason)
        thumb = np.zeros((405, 720, 3), np.uint8)
        for k in range(n):
            w.keyframe(k, feat(), thumb[:180, :320], refresh=refresh_last and k == n - 1)
        self.store.end(table(n))
        return w.session_id

    def test_unknown_world_or_disabled_never_writes(self) -> None:
        self.assertEqual(self.store.begin({"world_key": None}, {})[1], "world_unknown")
        off = NavMemoryStore(self.root, MemoryConfig(enabled=False))
        self.assertEqual(off.begin(WORLD, {})[1], "memory_disabled")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_list_worlds_can_skip_the_size_walk(self) -> None:
        """``sizes=False`` 必须**真的不扫目录**：体积是纯展示值，但 ``_dir_bytes`` 递归 stat
        上万个文件（现役 10957 个 / 126 MB），会把只想要"有哪些世界"的调用方超时打爆
        （2026-10-06 实况：栅格页读世界列表 8 s 超时 → 面板报 abort）。"""
        from neko_anyadance_body.backend import nav_memory
        self._session(5)
        calls: list[int] = []
        real = nav_memory._dir_bytes

        def spy(path):
            calls.append(1)
            return real(path)

        nav_memory._dir_bytes = spy
        try:
            light = self.store.list_worlds(sizes=False)
            self.assertEqual(calls, [], "sizes=False 时一次都不该扫")
            self.assertIsNone(light[0]["mb"], "没缓存过就如实报 None，不假装知道体积")
            full = self.store.list_worlds()
            self.assertEqual(len(calls), 1, "要体积时扫一次")
            self.assertGreater(full[0]["mb"], 0)
            self.store.list_worlds()                      # 命中 TTL 缓存
            self.assertEqual(len(calls), 1, "60 s 内不该重复扫")
            again = self.store.list_worlds(sizes=False)
            self.assertIsNotNone(again[0]["mb"], "缓存过的体积可以白给")
            self.assertIsInstance(self.store.summary(sizes=False), dict)
        finally:
            nav_memory._dir_bytes = real

    def test_session_roundtrip_and_refresh_replaces_previous(self) -> None:
        sid = self._session(5, refresh_last=True)
        wid = world_dir_name(WORLD["world_key"])
        self.assertNotIn("/", wid)
        info = self.store.session(wid, sid)
        self.assertEqual(info["status"], "complete")
        self.assertEqual(info["keyframes"], 5)
        self.assertEqual(info["features"], 4)          # kf 3 让位给原地补帧 kf 4
        self.assertEqual(info["thumbnails"], [0, 1, 2, 4])
        poses = self.store.load_poses(wid, sid)
        self.assertEqual(poses["has_feat"].tolist(), [True, True, True, False, True])
        f = load_features(self.root / wid / "sessions" / sid / "kf" / "000004.npz")
        self.assertEqual(f["des3d"].shape, (50, 32))
        self.assertTrue(self.store.thumbnail(wid, sid, 0).startswith(b"\xff\xd8"))
        self.assertEqual(self.store.list_worlds()[0]["world_key"], WORLD["world_key"])

    def test_short_session_is_discarded(self) -> None:
        self._session(2)
        self.assertEqual(self.store.list_sessions(world_dir_name(WORLD["world_key"])), [])

    def test_active_session_is_protected(self) -> None:
        w, _ = self.store.begin(WORLD, {})
        wid = world_dir_name(WORLD["world_key"])
        self.assertEqual(self.store.begin(WORLD, {})[1], "session_already_active")
        with self.assertRaises(PermissionError):
            self.store.delete_session(wid, w.session_id)
        with self.assertRaises(PermissionError):
            self.store.delete_world(wid)
        self.assertEqual(self.store.prune()["deleted"], [])
        self.store.end(None)

    def test_ids_from_http_cannot_escape_root(self) -> None:
        sid = self._session()
        for bad in ("..", "../x", "a/b", "", "c:\\x"):
            with self.assertRaises((ValueError, KeyError)):
                self.store.list_sessions(bad)
        wid = world_dir_name(WORLD["world_key"])
        for bad in ("..", "../../x", "a/b"):
            with self.assertRaises(ValueError):
                self.store.delete_session(wid, bad)
        self.assertTrue((self.root / wid / "sessions" / sid).exists())

    def test_prune_keeps_pinned_and_deletes_oldest(self) -> None:
        store = NavMemoryStore(self.root, MemoryConfig(min_session_keyframes=1, max_sessions_per_world=2))
        self.store = store
        sids = []
        for _ in range(3):
            sids.append(self._session(3))
            time.sleep(1.05)                           # sid 精度是秒
        wid = world_dir_name(WORLD["world_key"])
        # prune 在 end 里自动跑：第三个结束时删掉最旧的。
        self.assertEqual([s["session_id"] for s in store.list_sessions(wid)], sids[:0:-1])
        store.update_session(wid, sids[1], pinned=True, label="  出生点旁  ")
        sids.append(self._session(3))
        left = {s["session_id"]: s for s in store.list_sessions(wid)}
        self.assertEqual(set(left), {sids[1], sids[3]})
        self.assertEqual(left[sids[1]]["label"], "出生点旁")
        with self.assertRaises(ValueError):
            store.update_session(wid, sids[1], pinned="yes")

    def test_recover_marks_crashed_session(self) -> None:
        w, _ = self.store.begin(WORLD, {})
        w.poses(table(3))
        time.sleep(0.2)
        meta_path = w.dir / "session.json"
        fresh = NavMemoryStore(self.root, MemoryConfig())      # 模拟重启：新进程不知道旧 writer
        self.assertEqual(fresh.recover(), 1)
        self.assertEqual(json.loads(meta_path.read_text(encoding="utf-8"))["status"], "interrupted")
        self.store.end(None)

    def test_plugin_config_maps_field_for_field(self) -> None:
        cfg = config.BodyConfig.from_mapping({"navmesh": {"memory": {"max_total_mb": 100, "enabled": False}}})
        mem = config_from_plugin(cfg.navmesh.memory)
        self.assertEqual((mem.max_total_mb, mem.enabled), (100.0, False))
        with self.assertRaises(ValueError):
            config.BodyConfig.from_mapping({"navmesh": {"memory": {"max_totl_mb": 1}}})

    def test_atomic_write_unique_tmp_fsync_retry_and_cleanup(self) -> None:
        target = self.root / "state.json"
        target.write_bytes(b"old")
        seen_srcs: list[Path] = []
        real_replace = os.replace
        calls = {"n": 0}

        def flaky_replace(src, dst):
            seen_srcs.append(Path(src))
            calls["n"] += 1
            if calls["n"] < 3:
                raise PermissionError(5, "Access is denied")
            return real_replace(src, dst)

        with mock.patch("neko_anyadance_body.backend.nav_memory.os.fsync") as m_fsync, \
                mock.patch("neko_anyadance_body.backend.nav_memory.os.replace", side_effect=flaky_replace), \
                mock.patch("neko_anyadance_body.backend.nav_memory.time.sleep"):
            nav_memory._write_atomic(target, b"new")
        self.assertEqual(target.read_bytes(), b"new")
        self.assertGreaterEqual(m_fsync.call_count, 1)
        self.assertEqual(calls["n"], 3)
        self.assertNotEqual(seen_srcs[0].name, target.name + ".tmp")
        self.assertIn(f".tmp.{os.getpid()}.", seen_srcs[0].name)
        self.assertEqual(list(self.root.glob("state.json.tmp*")), [])

        # 持续失败时保留原文件并清理唯一临时文件
        with mock.patch("neko_anyadance_body.backend.nav_memory.os.replace",
                        side_effect=PermissionError(5, "locked")), \
                mock.patch("neko_anyadance_body.backend.nav_memory.time.sleep"):
            with self.assertRaises(PermissionError):
                nav_memory._write_atomic(target, b"broken")
        self.assertEqual(target.read_bytes(), b"new")
        self.assertEqual(list(self.root.glob("state.json.tmp*")), [])

    def test_write_npz_atomic_uses_file_object_no_double_suffix(self) -> None:
        npz_path = self.root / "arr.npz"
        nav_memory._write_npz_atomic(npz_path, a=np.array([1, 2, 3]), label="ok")
        self.assertTrue(npz_path.is_file())
        self.assertEqual(list(self.root.glob("arr.npz.tmp*")), [])
        with np.load(npz_path) as z:
            self.assertEqual(z["a"].tolist(), [1, 2, 3])
            self.assertEqual(str(z["label"]), "ok")

        # 失败时不遗留 .tmp 或 .tmp.npz
        with mock.patch("neko_anyadance_body.backend.nav_memory.os.replace",
                        side_effect=PermissionError(5, "locked")), \
                mock.patch("neko_anyadance_body.backend.nav_memory.time.sleep"):
            with self.assertRaises(PermissionError):
                nav_memory._write_npz_atomic(npz_path, a=np.array([9]))
        self.assertEqual(list(self.root.glob("arr.npz.tmp*")), [])
        with np.load(npz_path) as z:
            self.assertEqual(z["a"].tolist(), [1, 2, 3])

    def test_end_keeps_active_during_close_and_clears_on_error(self) -> None:
        w, reason = self.store.begin(WORLD, {})
        self.assertIsNone(reason)
        assert w is not None
        wid = world_dir_name(WORLD["world_key"])
        entered = threading.Event()
        release = threading.Event()
        real_close = w.close

        def slow_close(tbl, status="complete", timeout_s=5.0):
            entered.set()
            self.assertTrue(release.wait(timeout=5.0))
            return real_close(tbl, status, timeout_s=timeout_s)

        w.close = slow_close  # type: ignore[method-assign]
        t = threading.Thread(target=lambda: self.store.end(table(3)))
        t.start()
        self.assertTrue(entered.wait(timeout=5.0))
        try:
            # close 刷盘期间 _active 仍有效：并发删改与重开会话必须被拒绝
            self.assertIs(self.store._active, w)
            with self.assertRaises(PermissionError):
                self.store.delete_session(wid, w.session_id)
            with self.assertRaises(PermissionError):
                self.store.update_session(wid, w.session_id, label="race")
            with self.assertRaises(PermissionError):
                self.store.delete_world(wid)
            self.assertEqual(self.store.begin(WORLD, {})[1], "session_already_active")
            self.assertIsNone(self.store.end(None))
        finally:
            release.set()
            t.join(timeout=5.0)
        self.assertIsNone(self.store._active)
        self.assertIsNone(self.store._active_world)

        # writer.close() 抛异常时 finally 仍必须清理 _active
        w2, reason2 = self.store.begin(WORLD, {})
        self.assertIsNone(reason2)
        assert w2 is not None
        real_close2 = w2.close
        w2.close = mock.Mock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
        try:
            with self.assertRaises(RuntimeError):
                self.store.end(None)
            self.assertIsNone(self.store._active)
            self.assertIsNone(self.store._active_world)
        finally:
            real_close2(None)

    def _make_raw_session(self, wdir: Path, sid: str, payload_bytes: int = 16) -> Path:
        sdir = wdir / "sessions" / sid
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "session.json").write_text(json.dumps({"session_id": sid, "status": "complete", "pinned": False}),
                                           encoding="utf-8")
        (sdir / "blob.bin").write_bytes(b"x" * payload_bytes)
        return sdir

    def test_prune_protects_prior_and_merged_ancestors_and_cleans_orphans(self) -> None:
        store = NavMemoryStore(self.root, MemoryConfig(min_session_keyframes=1, max_sessions_per_world=2))
        wdir = self.root / world_dir_name(WORLD["world_key"])
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "world.json").write_text(json.dumps({"world_key": WORLD["world_key"]}), encoding="utf-8")
        s_a = self._make_raw_session(wdir, "20260101_000001")
        s_b = self._make_raw_session(wdir, "20260101_000002")
        s_c = self._make_raw_session(wdir, "20260101_000003")
        s_d = self._make_raw_session(wdir, "20260101_000004")
        xdir = wdir / "xsession"
        xdir.mkdir()
        # 链 C -> B -> A（C 同时引用 base_sid=A 与 parent_sid=B），B 为旧版（缺 parent_sid）
        m_ba = xdir / f"merged_{s_b.name}_into_{s_a.name}.npz"
        a_ba = xdir / f"align_{s_b.name}_into_{s_a.name}.json"
        m_cb = xdir / f"merged_{s_c.name}_into_{s_b.name}.npz"
        a_cb = xdir / f"align_{s_c.name}_into_{s_b.name}.json"
        np.savez_compressed(m_ba, base_sid=s_a.name)
        a_ba.write_text(json.dumps({"new_sid": s_b.name, "old_sid": s_a.name}), encoding="utf-8")
        np.savez_compressed(m_cb, base_sid=s_a.name, parent_sid=s_b.name)
        a_cb.write_text(json.dumps({"new_sid": s_c.name, "old_sid": s_b.name}), encoding="utf-8")
        # 损坏 merged 不应拖垮 prune
        (xdir / f"merged_{s_d.name}_into_{s_a.name}.npz").write_bytes(b"not a zip archive")
        # 既有孤儿（DEAD 与 SHORT 均无会话目录）+ 临时文件
        m_dead = xdir / f"merged_DEAD_into_{s_d.name}.npz"
        a_dead = xdir / f"align_DEAD_into_{s_d.name}.json"
        m_short = xdir / "merged_SHORT.npz"
        a_short = xdir / "align_SHORT.json"
        tmp_keep = xdir / f"merged_{s_b.name}_into_{s_a.name}.npz.tmp.1.2.abcd"
        np.savez_compressed(m_dead, base_sid=s_d.name)
        a_dead.write_text("{}", encoding="utf-8")
        np.savez_compressed(m_short, base_sid=s_a.name)
        a_short.write_text("{}", encoding="utf-8")
        tmp_keep.write_bytes(b"tmp")
        # prior.json 保护 A
        pdir = wdir / "prior"
        pdir.mkdir()
        (pdir / "prior.json").write_text(json.dumps({"base_sid": s_a.name}), encoding="utf-8")
        (pdir / "prior.npz").write_bytes(b"prior")

        self.assertTrue(store._protected(s_a))
        self.assertTrue(store._protected(s_b))
        self.assertFalse(store._protected(s_c))
        self.assertFalse(store._protected(s_d))

        out = store.prune()
        # A 与 B 受保护，叶子 C 与 D 被驱逐以回到 max_sessions_per_world=2
        left = sorted(p.name for p in (wdir / "sessions").iterdir())
        self.assertEqual(left, [s_a.name, s_b.name], out)
        # 存活 B->A 产物、prior 与 tmp 保留
        self.assertTrue(m_ba.is_file() and a_ba.is_file())
        self.assertTrue((pdir / "prior.json").is_file() and (pdir / "prior.npz").is_file())
        self.assertTrue(tmp_keep.is_file())
        # 被删 C/D 与既有孤儿产物全部清理
        for gone in (m_cb, a_cb, xdir / f"merged_{s_d.name}_into_{s_a.name}.npz",
                     m_dead, a_dead, m_short, a_short):
            self.assertFalse(gone.exists(), f"orphan not removed: {gone.name}")

        # 全局配额超限时 prior.json 的 base_sid / parent_sid 仍永不删
        (pdir / "prior.json").write_text(
            json.dumps({"base_sid": s_a.name, "parent_sid": s_b.name}), encoding="utf-8")
        store.cfg.max_sessions_per_world = 0
        store.cfg.max_total_mb = 0.0
        store.prune()
        self.assertEqual(sorted(p.name for p in (wdir / "sessions").iterdir()), [s_a.name, s_b.name])

    def test_hdd_io_kf_skips_fsync_and_prune_avoids_rglob(self) -> None:
        """HDD I/O 优化：kf/thumb 不逐帧 fsync，poses/meta 保留 fsync；已结束会话 list_sessions/prune 免 rglob。"""
        with mock.patch("neko_anyadance_body.backend.nav_memory.os.fsync") as m_fsync:
            w, reason = self.store.begin(WORLD, {"world_scale": 0.755})
            self.assertIsNone(reason)
            assert w is not None
            fsync_after_begin = m_fsync.call_count
            self.assertGreaterEqual(fsync_after_begin, 2)  # world.json + session.json
            thumb = np.zeros((180, 320, 3), np.uint8)
            for k in range(5):
                w.keyframe(k, feat(), thumb, refresh=False)
            # 等待 5 帧全部落盘后再验 fsync 次数：kf/*.npz 与 thumb/*.jpg 均不得触发 os.fsync
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline and w.status()["thumbs"] < 5:
                time.sleep(0.01)
            self.assertEqual(w.status()["features"], 5)
            self.assertEqual(w.status()["thumbs"], 5)
            self.assertEqual(m_fsync.call_count, fsync_after_begin)
            # end() 写 poses.npz + session.json 必须仍走 fsync
            self.store.end(table(5))
            self.assertGreater(m_fsync.call_count, fsync_after_begin)

        wid = world_dir_name(WORLD["world_key"])
        with mock.patch("neko_anyadance_body.backend.nav_memory._dir_bytes",
                        side_effect=AssertionError("completed session should use session.json bytes")):
            sessions = self.store.list_sessions(wid)
            self.assertEqual(len(sessions), 1)
            self.assertGreater(sessions[0]["mb"], 0.0)
            self.assertEqual(self.store.prune()["deleted"], [])

    def test_pose_flush_skips_when_unchanged(self) -> None:
        """无新增关键帧且无回环更新时，跨过 pose_flush_s 不重复压缩重刷 poses.npz。"""
        from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

        now = [10.0]
        nav = OnlineNavigator(
            motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
            stop_motion=lambda: None, drive_block_reason=lambda: "test",
            cfg=OnlineNavConfig(loop_closure=False, map_min_interval_s=99.0, stereo_backend="sgbm"),
            clock=lambda: now[0],
        )
        pose_calls: list[dict] = []

        class _Mem:
            cfg = SimpleNamespace(thumb_width=16, pose_flush_s=1.0)
            dir = self.root / "mem_only"

            def keyframe(self, k, feat_obj, thumb, refresh):
                pass

            def poses(self, tbl):
                pose_calls.append(tbl)

        nav._mem = _Mem()  # type: ignore[assignment]
        nav._mem_flushed_at = 0.0
        pts = np.array([[2.0, 0.0, -1.5], [2.1, 0.1, -1.5], [2.2, -0.1, -1.5]], np.float32)
        g = np.full((64, 64), 120, np.uint8)
        nav._commit_keyframe(0, pts, np.eye(4), None, 10.0, "new", nav._mem, None, None, (g, g))

        step = [0]

        class _TwoTickEvent(threading.Event):
            def wait(self, timeout: float | None = None) -> bool:
                step[0] += 1
                if step[0] == 1:
                    return True
                if step[0] == 2:
                    # 推进时间远超 pose_flush_s 但未加新帧、未回环 -> 不得重复写 poses.npz
                    now[0] = 50.0
                    nav._pending.append(("kick", None))
                    return True
                nav._stop.set()
                return True

        nav._mapping_loop(gen=nav._gen, stop_ev=nav._stop, map_ev=_TwoTickEvent())
        self.assertEqual(len(pose_calls), 1)
        self.assertAlmostEqual(nav._mem_flushed_at, 50.0)

    def test_thumb_thinning_640p_and_executive_passthrough(self) -> None:
        """缩略图默认 640 宽按位移/转角抽稀（首帧与 refresh 替换必存），640×360 JPEG 在 VLM 侧免二次重编。"""
        import base64
        import math
        import cv2
        from neko_anyadance_body.backend import executive
        from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

        cfg_p = config.BodyConfig.from_mapping({}).navmesh.memory
        mem_cfg = config_from_plugin(cfg_p)
        self.assertEqual(mem_cfg.thumb_width, 640)
        self.assertEqual(mem_cfg.thumb_quality, 75)
        self.assertAlmostEqual(mem_cfg.thumb_min_dist_m, 0.8)
        self.assertAlmostEqual(mem_cfg.thumb_min_yaw_deg, 25.0)
        self.assertEqual(executive.ExecutiveSettings().recall_max_width, 640)
        self.assertEqual(executive.ExecutiveSettings().frame_max_width, 640)

        nav = OnlineNavigator(
            motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
            stop_motion=lambda: None, drive_block_reason=lambda: "test",
            cfg=OnlineNavConfig(loop_closure=False, world_scale=1.0, stereo_backend="sgbm"),
        )
        stub_mem = SimpleNamespace(cfg=mem_cfg)
        rgb = np.zeros((720, 1280, 3), np.uint8)
        pts = np.zeros((4, 3), np.float32)

        def _pose(x: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
            T = np.eye(4)
            rad = math.radians(yaw_deg)
            T[0, 0] = T[1, 1] = math.cos(rad)
            T[0, 1] = -math.sin(rad)
            T[1, 0] = math.sin(rad)
            T[0, 3] = x
            return T

        # 0: 首帧必存，缩放到 640x360
        nav._commit_keyframe(0, pts, _pose(0.0, 0.0), None, 1.0, "new", stub_mem, rgb, None, (rgb, rgb))
        # 1: refresh 替换有图帧 0 -> 必存
        nav._commit_keyframe(1, pts, _pose(0.05, 0.0), None, 1.5, "refresh", stub_mem, rgb, None, (rgb, rgb))
        # 2: 位移 0.25m、转角 5°（均未达阈值）-> 跳过缩略图
        nav._commit_keyframe(2, pts, _pose(0.30, 5.0), None, 2.0, "new", stub_mem, rgb, None, (rgb, rgb))
        # 3: 移动 >= 0.8m -> 存图
        nav._commit_keyframe(3, pts, _pose(0.90, 5.0), None, 3.0, "new", stub_mem, rgb, None, (rgb, rgb))
        # 4: 原地转角 >= 25° -> 存图
        nav._commit_keyframe(4, pts, _pose(0.90, 35.0), None, 4.0, "new", stub_mem, rgb, None, (rgb, rgb))
        frames = [it for kd, it in nav._pending if kd == "kf"]
        self.assertEqual([f.thumb is not None for f in frames], [True, True, False, True, True])
        self.assertEqual(frames[0].thumb.shape[:2], (360, 640))

        # 640x360 且 >20KB <=120KB 的高细节 JPEG 必须原样透传（不二次重编）；960x540 仍缩到 640 宽
        rng = np.random.default_rng(123)
        img640 = rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
        ok, buf640 = cv2.imencode(".jpg", img640, [int(cv2.IMWRITE_JPEG_QUALITY), 30])
        self.assertTrue(ok)
        raw640 = buf640.tobytes()
        self.assertGreater(len(raw640), 20_000)
        self.assertLessEqual(len(raw640), 120_000)
        b64_640 = base64.b64encode(raw640).decode("ascii")
        self.assertEqual(executive._downscale_jpeg_b64(b64_640, max_width=640, quality=75), b64_640)

        img960 = rng.integers(0, 256, size=(540, 960, 3), dtype=np.uint8)
        ok2, buf960 = cv2.imencode(".jpg", img960, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        self.assertTrue(ok2)
        out_b64 = executive._downscale_jpeg_b64(base64.b64encode(buf960.tobytes()).decode("ascii"), max_width=640, quality=75)
        dec = cv2.imdecode(np.frombuffer(base64.b64decode(out_b64), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(dec.shape[:2], (360, 640))


if __name__ == "__main__":
    unittest.main()
