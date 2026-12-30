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


if __name__ == "__main__":
    unittest.main()
