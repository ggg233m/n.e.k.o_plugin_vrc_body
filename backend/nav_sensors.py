# -*- coding: utf-8 -*-
"""OpenVR 位姿、双目采集、设备恢复和自身遮挡处理。OpenVR 仍在打开传感器时加载。"""
from __future__ import annotations

import ctypes
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np


# 列 = base 的 x/y/z 轴在 SteamVR 站立系（x 右 y 上 z 后）中的坐标。
C_BASE = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])


def hmd_to_base_rotation(r_hmd: np.ndarray) -> np.ndarray:
    return C_BASE.T @ np.asarray(r_hmd, float).reshape(3, 3) @ C_BASE


#: 打开 SteamVR 时的自检/报错话术。为什么需要：``openvr.init()`` 本身只检查 ``VR_InitInternal2``
#: 的错误码，失败时**抛异常没问题**；但"错误码是 OK、拿到的 IVRSystem 却是空指针"这条路径
#: 不会报错，直到第一次调用（``getEyeToHeadTransform``）才在原生层**读空指针崩掉**
#: （2026-10-06 实况：``sensors_open: OSError: exception: access violation reading 0x0000000000000000``）。
#: 所以先用两个**不需要初始化**的自检函数（官方注释写明它们就是为了"判断有没有可能初始化"）
#: 把"SteamVR 没开 / 头显没接"挡在 init 之前，再把任何原生崩翻译成人能照着做的话。
_STEAMVR_TIPS = ("先启动 SteamVR 并等头显就绪，再点「启动」；"
                 "若刚重启过 SteamVR，请把后端也重启一次——本进程持有的本地 VR 上下文可能已失效。")


def _steamvr_preflight(openvr: Any) -> str | None:
    """返回拒绝原因（None = 可以试 init）。只调**不需要 VR_Init 的安全函数**。"""
    try:
        installed = bool(openvr.isRuntimeInstalled())
    except Exception:                                     # noqa: BLE001 - 探测不了就别拦
        installed = True
    if not installed:
        return f"OpenVR runtime 未安装（isRuntimeInstalled=False）。{_STEAMVR_TIPS}"
    try:
        hmd = bool(openvr.isHmdPresent())
    except Exception:                                     # noqa: BLE001
        return None
    if not hmd:
        return (f"SteamVR 没在运行或头显未就绪（isHmdPresent=False，这个检查不需要初始化 VR）。"
                f"{_STEAMVR_TIPS}")
    return None


def _steamvr_failed(exc: BaseException | None) -> str:
    """原生层失败 → 人话（**保留原始文本**：它是现场证据，不许吞）。"""
    raw = "" if exc is None else f"{type(exc).__name__}: {exc}"
    if isinstance(exc, OSError):
        return (f"打开 SteamVR 时原生层崩了（{raw}）。这通常是 SteamVR 没运行/正在退出"
                f"（拿到了空指针）。{_STEAMVR_TIPS}")
    return f"打开 SteamVR 失败（{raw or '未知原因'}）。{_STEAMVR_TIPS}"


# 帧号和系统时间同时停滞时回退到当前头显旋转。
_FT_STALE_S = 0.4


class _FallbackD3D11DeviceRemovedError(RuntimeError):
    """``openvr_mirror`` 未导出 ``D3D11DeviceRemovedError``（或测试桩缺失）时的占位异常。"""

    def __init__(self, message: str = "D3D11 device removed", *, hr: int = 0, reason: int | None = None) -> None:
        super().__init__(message)
        self.hr = int(hr)
        self.reason = None if reason is None else int(reason)


class _FallbackMirrorDescChangedError(RuntimeError):
    """``openvr_mirror`` 未导出 ``MirrorDescChangedError``（或测试桩缺失）时的占位异常。"""


def _has_d3d_ptr(ptr: Any) -> bool:
    """判断 D3D11 指针/句柄是否非空（拒绝 None / 0 / c_void_p(0)，保留测试用真值替身对象）。"""
    if ptr is None:
        return False
    if isinstance(ptr, ctypes.c_void_p):
        return bool(ptr.value)
    if isinstance(ptr, int):
        return ptr != 0
    return bool(getattr(ptr, "value", ptr))


def _mirror_error_types() -> tuple[type[BaseException], type[BaseException]]:
    """惰性获取 ``openvr_mirror`` 的设备丢失与描述变化异常类（缺失时退回占位类）。"""
    try:
        from . import openvr_mirror as _om
    except Exception:  # noqa: BLE001
        return _FallbackD3D11DeviceRemovedError, _FallbackMirrorDescChangedError
    dev_removed = getattr(_om, "D3D11DeviceRemovedError", None)
    desc_changed = getattr(_om, "MirrorDescChangedError", None)
    if not (isinstance(dev_removed, type) and issubclass(dev_removed, BaseException)):
        dev_removed = _FallbackD3D11DeviceRemovedError
    if not (isinstance(desc_changed, type) and issubclass(desc_changed, BaseException)):
        desc_changed = _FallbackMirrorDescChangedError
    return dev_removed, desc_changed


class StereoCaptureRecovery:
    """单次采集会话的恢复状态。重建镜像与重建设备分别限次，成功也不返还次数。"""

    def __init__(self, sensors: Any, *, max_rebuilds: int, max_device_rebuilds: int,
                 report: Callable[[str, BaseException], None]) -> None:
        self._sensors = sensors
        self._report = report
        self._limits = {False: max_rebuilds, True: max_device_rebuilds}
        self._attempts = {False: 0, True: 0}
        self._reported_cap: set[bool] = set()
        self._reported_unavailable = False
        self._needs_device = False
        self.none_streak = 0

    def recovered(self) -> bool:
        """收到有效帧或重建成功后清除连续失败，返回是否需要同步状态。"""
        if not self.none_streak and not self._reported_unavailable:
            return False
        self.none_streak = 0
        self._reported_unavailable = False
        return True

    def _null_device(self) -> bool:
        sensors = self._sensors
        if not (hasattr(sensors, "_device") and hasattr(sensors, "_context")):
            return False
        return not (_has_d3d_ptr(sensors._device) and _has_d3d_ptr(sensors._context))

    def attempt(self, *, reason: str, recreate_device: bool = False, exc: BaseException | None = None) -> bool:
        """只在感知线程调用。设备丢失后，即使下一次只有空帧，也必须先恢复设备。"""
        recreate_device = recreate_device or self._needs_device or self._null_device()
        self._needs_device = recreate_device
        rebuild = getattr(self._sensors, "rebuild_eyes", None)
        if not callable(rebuild):
            if not self._reported_unavailable:
                self._reported_unavailable = True
                error = exc if exc is not None else RuntimeError(f"{reason}; rebuild_eyes unavailable")
                self._report("stereo_capture", error)
            return False
        used, cap = self._attempts[recreate_device], self._limits[recreate_device]
        if used >= cap:
            if recreate_device not in self._reported_cap:
                self._reported_cap.add(recreate_device)
                self._report("stereo_rebuild", RuntimeError(
                    f"{reason}; rebuild cap exhausted ({used}/{cap}, recreate_device={recreate_device})"
                ))
            return False
        self._attempts[recreate_device] += 1
        try:
            ok = bool(rebuild(recreate_device=recreate_device))
        except Exception as err:  # noqa: BLE001
            ok = False
            detail = f"raised: {type(err).__name__}: {err}"
        else:
            detail = "failed"
        if not ok:
            self._needs_device = recreate_device or self._null_device()
            self._report("stereo_rebuild", RuntimeError(
                f"{reason}; rebuild_eyes(recreate_device={recreate_device}) {detail}"
            ))
            return False
        self._needs_device = self._null_device()
        self.recovered()
        return True


def _validate_stereo_eye_pair(left: Any, right: Any, *, mirror_mod: Any = None) -> None:
    """ST-8：校验左右镜像眼纹理指针互异且 staging 尺寸一致（跳过未暴露两属性的测试桩）。"""
    if (getattr(left, "texture_ptr", None) is None
            or getattr(right, "texture_ptr", None) is None
            or getattr(left, "_stage_size", None) is None
            or getattr(right, "_stage_size", None) is None):
        return
    mod = mirror_mod
    if mod is None:
        try:
            from . import openvr_mirror as mod
        except Exception:  # noqa: BLE001
            mod = None
    fn = None if mod is None else getattr(mod, "validate_stereo_eyes", None)
    if callable(fn):
        fn(left, right)
        return
    l_ptr, r_ptr = int(left.texture_ptr), int(right.texture_ptr)
    if l_ptr == r_ptr:
        raise RuntimeError(f"left/right MirrorEye share the same texture_ptr ({l_ptr:#x})")
    l_sz, r_sz = tuple(left._stage_size), tuple(right._stage_size)
    if l_sz != r_sz:
        raise RuntimeError(f"left/right MirrorEye _stage_size mismatch ({l_sz!r} != {r_sz!r})")


_SelfCapsule = (
    tuple[tuple[float, float, float], tuple[float, float, float], float]
    | tuple[tuple[float, float, float], tuple[float, float, float], float, str]
)


def build_self_hand_capsules_from_poses(
    r_hmd: np.ndarray,
    p_hmd: np.ndarray,
    controllers: Sequence[tuple[np.ndarray, int]],
    *,
    baseline_m: float = 0.0,
    hand_radius_m: float = 0.18,
    forearm_radius_m: float = 0.15,
    torso_radius_m: float = 0.0,
    hip_pos: np.ndarray | None = None,
    max_reach_m: float = 1.25,
) -> tuple[_SelfCapsule, ...]:
    """从 OpenVR 站立系（+X 右 +Y 上 -Z 前，追踪米）HMD、手柄与可选髋部位置构造左眼 base 系紧凑剔除胶囊体。

    仅依赖 3D 位置（不受 Index/Quest/虚拟手柄握把倾角影响）；双目点云与 OpenVR 追踪位姿同属追踪米，
    因此对任意 avatar 身高缩放（world_scale）自动 1:1 对齐。
    """
    r_arr = np.asarray(r_hmd, dtype=np.float64)
    p_arr = np.asarray(p_hmd, dtype=np.float64)
    if r_arr.shape != (3, 3) or p_arr.shape != (3,):
        return ()
    if not (np.all(np.isfinite(r_arr)) and np.all(np.isfinite(p_arr))):
        return ()
    hand_r = float(hand_radius_m)
    forearm_r = float(forearm_radius_m)
    torso_r = float(torso_radius_m)
    reach_lim = float(max_reach_m)
    if not (
        math.isfinite(hand_r)
        and hand_r > 0.0
        and math.isfinite(forearm_r)
        and forearm_r >= 0.0
        and math.isfinite(torso_r)
        and torso_r >= 0.0
    ):
        return ()
    up_s = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    fwd_raw = np.array([-r_arr[0, 2], 0.0, -r_arr[2, 2]], dtype=np.float64)
    fwd_n = float(np.linalg.norm(fwd_raw))
    if fwd_n > 1e-4:
        fwd_h = fwd_raw / fwd_n
        right_h = np.cross(fwd_h, up_s)
    else:
        right_raw = np.array([r_arr[0, 0], 0.0, r_arr[2, 0]], dtype=np.float64)
        rn = float(np.linalg.norm(right_raw))
        right_h = (right_raw / rn) if rn > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        fwd_h = np.cross(up_s, right_h)
    eye_y_off = 0.5 * float(baseline_m) if (math.isfinite(float(baseline_m)) and float(baseline_m) > 0.0) else 0.0
    # C_BASE.T @ R_hmd.T 将 OpenVR 站立系偏移直接旋到 HMD base 系（+x 前 +y 左 +z 上）
    rot_stand_to_base = C_BASE.T @ r_arr.T

    def _to_base(pt_stand: np.ndarray) -> tuple[float, float, float]:
        pb = rot_stand_to_base @ (pt_stand - p_arr)
        return (float(pb[0]), float(pb[1] - eye_y_off), float(pb[2]))

    out: list[_SelfCapsule] = []
    for p_ctrl_raw, role in controllers:
        p_ctrl = np.asarray(p_ctrl_raw, dtype=np.float64).reshape(-1)
        if p_ctrl.size != 3 or not np.all(np.isfinite(p_ctrl)):
            continue
        rel = p_ctrl - p_arr
        reach = float(np.linalg.norm(rel))
        if not math.isfinite(reach) or reach > reach_lim:
            continue
        role_i = int(role)
        if role_i == 1:
            side = -1.0
        elif role_i == 2:
            side = 1.0
        else:
            side = -1.0 if float(np.dot(rel, right_h)) < 0.0 else 1.0
        p_sh = p_arr + (side * 0.18) * right_h - 0.24 * up_s - 0.04 * fwd_h
        # 手掌/指尖胶囊：从手腕中心向外（沿肩→手方向）延伸 8 cm，包覆掌心、手指与近距视差晕边
        v_out = p_ctrl - p_sh
        d_out = float(np.linalg.norm(v_out))
        p_tip = (p_ctrl + 0.08 * (v_out / d_out)) if d_out > 0.05 else p_ctrl
        a_hand = _to_base(p_ctrl)
        b_hand = _to_base(p_tip)
        if max(a_hand[0], b_hand[0]) + hand_r > 0.0:
            out.append((a_hand, b_hand, hand_r))
        # 前臂胶囊：仅从手腕向肩肘后下方回缩（<= 32 cm），绝不向房间前方外延
        if forearm_r > 0.0:
            p_el = p_sh - 0.08 * up_s
            v_arm = p_el - p_ctrl
            d_arm = float(np.linalg.norm(v_arm))
            if d_arm > 0.05:
                seg_len = min(0.32, 0.65 * d_arm)
                p_fa = p_ctrl + seg_len * (v_arm / d_arm)
                b_fa = _to_base(p_fa)
                if max(a_hand[0], b_fa[0]) + forearm_r > 0.0:
                    out.append((a_hand, b_fa, forearm_r))
    # 自身躯干/胸口胶囊：上端对齐领口（眼下 14 cm），在 clip_self_hand_points 中沿脊柱上端平切于眼下 4 cm，
    # 消除低头 -10°..-25° 时双目底沿扫到自身领结/胸口/上裙触发 0.16 m 假近障，绝不遮蔽眼平或 >= 0.28 m 真实障碍。
    if torso_r > 0.0:
        p_top = p_arr - 0.14 * up_s + 0.055 * fwd_h
        p_bot: np.ndarray | None = None
        if hip_pos is not None:
            hp = np.asarray(hip_pos, dtype=np.float64).reshape(-1)
            if hp.size == 3 and np.all(np.isfinite(hp)):
                dy_h = float(p_arr[1] - hp[1])
                dh_h = float(math.hypot(float(hp[0] - p_arr[0]), float(hp[2] - p_arr[2])))
                if 0.15 <= dy_h <= 0.85 and dh_h <= 0.45:
                    p_bot = hp - 0.14 * up_s + 0.055 * fwd_h
        if p_bot is None:
            p_bot = p_arr - 0.58 * up_s + 0.04 * fwd_h
        if float(p_bot[1]) > float(p_top[1]) - 0.08:
            p_bot = p_top - 0.08 * up_s
        a_torso = _to_base(p_top)
        b_torso = _to_base(p_bot)
        if max(a_torso[0], b_torso[0]) + torso_r > 0.0:
            out.append((a_torso, b_torso, torso_r, "torso"))
    return tuple(out)


def clip_self_hand_points(
    points_base: np.ndarray,
    capsules: Sequence[_SelfCapsule],
) -> tuple[np.ndarray, int]:
    """胶囊只用于找候选点：手部胶囊需腕部实测点佐证与深度连续；躯干胶囊严格限定在眼平线下并带贴墙护栏。"""
    if not len(points_base) or not capsules:
        return points_base, 0
    min_x = min(min(cap[0][0], cap[1][0]) - cap[2] for cap in capsules)
    max_x = max(max(cap[0][0], cap[1][0]) + cap[2] for cap in capsules)
    min_y = min(min(cap[0][1], cap[1][1]) - cap[2] for cap in capsules)
    max_y = max(max(cap[0][1], cap[1][1]) + cap[2] for cap in capsules)
    min_z = min(min(cap[0][2], cap[1][2]) - cap[2] for cap in capsules)
    max_z = max(max(cap[0][2], cap[1][2]) + cap[2] for cap in capsules)
    in_box = (
        (points_base[:, 0] >= min_x)
        & (points_base[:, 0] <= max_x)
        & (points_base[:, 1] >= min_y)
        & (points_base[:, 1] <= max_y)
        & (points_base[:, 2] >= min_z)
        & (points_base[:, 2] <= max_z)
    )
    cand = np.flatnonzero(in_box)
    if not len(cand):
        return points_base, 0
    sub = np.asarray(points_base[cand], dtype=np.float32)
    drop = np.zeros(len(cand), dtype=bool)
    for cap in capsules:
        a, b, r = cap[0], cap[1], cap[2]
        kind = cap[3] if len(cap) >= 4 else "hand"
        a_v = np.array(a, dtype=np.float32)
        b_v = np.array(b, dtype=np.float32)
        ab = b_v - a_v
        ab_len2 = float(np.dot(ab, ab))
        ap = sub - a_v
        if kind == "torso":
            if ab_len2 > 1e-10:
                t = np.clip((ap @ ab) / ab_len2, 0.0, 1.0)
                diff = ap - t[:, None] * ab
                # 上端沿脊柱方向平切于领口上方 +10 cm（即眼平线下 4 cm），绝不向上鼓入眼平视野
                u_up = -ab / np.float32(math.sqrt(ab_len2))
                below_eye = (ap @ u_up) <= np.float32(0.10)
            else:
                diff = ap
                below_eye = np.ones(len(cand), dtype=bool)
            d2 = np.einsum("ij,ij->i", diff, diff)
            tight = (d2 <= r * r) & below_eye
            if np.any(tight):
                # 贴墙护栏：仅当躯干上方眼平中央视野（|y|<=0.30 m）存在横向连续（>=16 cm）的实体墙面（>=60 点）时，
                # 才放弃躯干剔除以保留完整墙面点云；防止脸侧 4-5 cm 宽的发丝反杀整个胸口/领口剔除。
                t_max_x = float(max(a[0], b[0]) + r)
                t_eye_z = float(a[2] + 0.12)
                wall_above = (
                    (points_base[:, 0] > 0.0)
                    & (points_base[:, 0] <= t_max_x + 0.04)
                    & (np.abs(points_base[:, 1]) <= 0.30)
                    & (points_base[:, 2] >= t_eye_z)
                )
                n_wa = int(np.count_nonzero(wall_above))
                if n_wa >= 60:
                    wy = points_base[wall_above, 1]
                    if float(np.max(wy) - np.min(wy)) >= 0.16:
                        continue
                drop |= tight
            continue
        # 手柄坐标只是先验。骨段穿过障碍物时，不能拿障碍物本身当作手腕的证据。
        if np.count_nonzero(np.einsum("ij,ij->i", ap, ap) <= min(r, 0.05) ** 2) < 3:
            continue
        if ab_len2 > 1e-10:
            t = np.clip((ap @ ab) / ab_len2, 0.0, 1.0)
            diff = ap - t[:, None] * ab
        else:
            diff = ap
        d2 = np.einsum("ij,ij->i", diff, diff)
        # 大胶囊含控制器定位误差和视差晕边，不能直接把整片空间宣告为可通行。
        # 手腕两侧各留至多 8 cm，向指尖/肘部延伸的部分只取贴近骨段的点。
        wrist = np.max(np.abs(ap), axis=1) <= 0.08
        core = d2 <= 0.087 ** 2
        tight = (d2 <= r * r) & (wrist | core)
        # 正对手掌的窄物面也可能落在胶囊内。只保留从腕部深度向两边连续的剔除区间。
        # 以 0 标出腕部所在层，按相机前向深度分层，不依赖点云的输入顺序。
        depth = np.sort(np.append(ap[tight, 0], np.float32(0.0)))
        gaps = np.flatnonzero(np.diff(depth) > 0.035)
        if len(gaps):
            split = int(np.searchsorted(depth[gaps], 0.0))
            if split:
                tight &= ap[:, 0] >= depth[gaps[split - 1] + 1]
            if split < len(gaps):
                tight &= ap[:, 0] <= depth[gaps[split]]
        drop |= tight
    n_drop = int(np.count_nonzero(drop))
    if n_drop == 0:
        return points_base, 0
    keep = np.ones(len(points_base), dtype=bool)
    keep[cand[drop]] = False
    return points_base[keep], n_drop


class OpenVRSensors:
    """同一个 OpenVR Background 会话里取 HMD 姿态和镜像双目。

    D3D11 立即上下文不是线程安全的，所以本类的方法只能在感知线程里调用。
    ``openvr`` 惰性导入：没装 / SteamVR 没开时 ``open()`` 抛出，不影响 backend 其他部分。
    """

    def __init__(self, target_width: int = 720, *, clock: Callable[[], float] | None = None) -> None:
        self.target_width = int(target_width)
        self._clock: Callable[[], float] = time.perf_counter if clock is None else clock
        self._vr: Any = None
        self._system: Any = None
        self._compositor: Any = None
        self._overlay: Any = None
        self._inited = False          # init 成功过才允许 shutdown（见 close）
        self._device = self._context = None
        self._eyes: list[Any] = []
        self.last_stereo_rotation: np.ndarray | None = None
        self.last_stereo_img_age_s: float | None = None
        self.last_stereo_ft_ts: float | None = None
        self._ft_last_key: tuple[int, float] | None = None
        self._ft_last_advance_at: float | None = None
        self._ft_clock_offset: float | None = None
        self._ft_last_age_s: float | None = None
        self._ft_last_ts: float | None = None
        self._poses: Any = None
        self._dev_props: dict[int, dict[str, Any]] = {}
        self.fx = self.cx = self.cy = 0.0
        self.baseline_m = 0.0
        self.size = (0, 0)
        self.rebuilds = 0

    def _reset_ft_state(self) -> None:
        self.last_stereo_rotation = None
        self.last_stereo_img_age_s = None
        self.last_stereo_ft_ts = None
        self._ft_last_key = None
        self._ft_last_advance_at = None
        self._ft_clock_offset = None
        self._ft_last_age_s = None
        self._ft_last_ts = None

    def open(self) -> dict[str, Any]:
        self._reset_ft_state()
        self.rebuilds = 0
        import openvr

        from .openvr_mirror import MirrorEye, create_device, projection_intrinsics

        reason = _steamvr_preflight(openvr)
        if reason:
            raise RuntimeError(reason)
        self._vr = openvr
        try:
            self._system = openvr.init(openvr.VRApplication_Background)
        except Exception as exc:                          # noqa: BLE001 - openvr 的错误码异常
            raise RuntimeError(_steamvr_failed(exc)) from exc
        if self._system is None:                          # 空指针：下面第一句调用就会崩
            raise RuntimeError("openvr.init() 返回了空对象（SteamVR 没就绪/正在启停）；"
                               f"继续调用会在原生层读空指针。{_STEAMVR_TIPS}")
        self._inited = True
        try:
            eye_x = [self._system.getEyeToHeadTransform(e)[0][3] for e in (openvr.Eye_Left, openvr.Eye_Right)]
            baseline_m = float(eye_x[1] - eye_x[0])
            if not math.isfinite(baseline_m) or baseline_m <= 0.0:
                raise RuntimeError(f"invalid stereo baseline_m: {baseline_m!r} (eye_x={eye_x!r})")
            self.baseline_m = baseline_m
            self._device, self._context = create_device()
            compositor = openvr.VRCompositor()
            self._compositor = compositor
            get_ov = getattr(openvr, "VROverlay", None)
            if callable(get_ov):
                try:
                    self._overlay = get_ov()
                except Exception:  # noqa: BLE001 - 仅用于检测 Dashboard，失败不阻断 open()
                    self._overlay = None
            for eye in (openvr.Eye_Left, openvr.Eye_Right):
                self._eyes.append(MirrorEye(compositor, self._device, self._context, eye,
                                            gpu_downscale=(self.target_width, 1)))
            _validate_stereo_eye_pair(self._eyes[0], self._eyes[1])
            src = (self._eyes[0].desc["Width"], self._eyes[0].desc["Height"])
            self.size = self._eyes[0].gpu_size or src
            self.fx, _fy, self.cx, self.cy = projection_intrinsics(self._system, openvr.Eye_Left, self.size, src)
            # 全部 64 个槽位：录制要手柄/追踪器位姿（自身身体进点云的离线标注）。
            # 原来只开 1 个槽 ⇒ 只拿得到 HMD。多出的只是一次原生 memcpy，每拍照样只读 HMD。
            self._poses = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()
            # 丢弃最多 2 帧预热双目：SteamVR 镜像纹理刚建好时右眼偶发残留旧帧（实测首帧撕裂偏角 ~40°）。
            # 仅在双目句柄具备 map_rgb + (snapshot|copy) 时执行，避免干扰极简测试桩。
            if len(self._eyes) >= 2 and all(
                callable(getattr(e, "map_rgb", None))
                and (callable(getattr(e, "snapshot", None)) or callable(getattr(e, "copy", None)))
                for e in self._eyes[:2]
            ):
                for _wi in range(2):
                    try:
                        _warm = self.read_stereo_rgb()
                    except Exception:  # noqa: BLE001 - 预热失败不阻断 open()
                        break
                    if _warm is None:
                        break
                    if _wi == 0:
                        time.sleep(0.015)
                self._reset_ft_state()
        except OSError as exc:                            # 原生崩（空指针/dll 失效）走这里
            self.close()
            raise RuntimeError(_steamvr_failed(exc)) from exc
        except Exception:
            self.close()
            raise
        return {"size": list(self.size), "fx": round(self.fx, 2), "cx": round(self.cx, 2),
                "cy": round(self.cy, 2), "baseline_m": round(self.baseline_m, 4)}

    def hmd_rotation(self) -> np.ndarray | None:
        vr = self._vr
        self._system.getDeviceToAbsoluteTrackingPose(vr.TrackingUniverseStanding, 0.0, self._poses)
        pose = self._poses[vr.k_unTrackedDeviceIndex_Hmd]
        if not pose.bPoseIsValid:
            return None
        m = pose.mDeviceToAbsoluteTracking
        # 2026-10-30: also keep the TRANSLATION (last column of the 3x4 matrix).
        #
        # Why: this is the only channel that gives an absolute POSITION reading.
        # Every other displacement comes from integrating OSC VelocityX/Z, which
        # accumulates error (1.14 m left after 890 m, measured on 7 3D-verified
        # same-place pairs). Four algorithm routes all failed - see
        # Docs/长会话漂移-四条路线全否与判据修正（2026-10-30）.md.
        #
        # A virtual SteamVR driver (AnyaDance) may be able to command HMD position
        # directly, which would make displacement a measurement instead of an
        # estimate. But first we must check whether VRChat stick locomotion moves
        # the HMD in the tracking universe at all (it moves the avatar, not the
        # play area), so this line only RECORDS; it changes no behaviour.
        rot = np.array([[m[i][j] for j in range(3)] for i in range(3)], float)
        if not np.all(np.isfinite(rot)):
            return None
        self.last_hmd_position = np.array([m[0][3], m[1][3], m[2][3]], float)
        return rot

    def _capture_frame_timing_rotation(self) -> np.ndarray | None:
        """读取合成器最近一帧的 HMD 旋转（OpenVR 站立系 3×3）。

        注意：``pyopenvr`` 的封装 ``comp.getFrameTiming(0)`` 不会初始化
        ``Compositor_FrameTiming.m_nSize``（默认 0，应为 ``sizeof(ft)``），
        OpenVR 原生层会直接拒掉并返回 False；必须显式填入 ``m_nSize`` 后直调
        ``function_table.getFrameTiming``。不可用或无效时返回 ``None``，
        由上层回退到 ``hmd_rotation()``（predict=0.0）。
        """
        self._ft_last_age_s = None
        self._ft_last_ts = None
        comp = self._compositor
        vr = self._vr
        if comp is None or vr is None:
            return None
        try:
            if comp.getTrackingSpace() != vr.TrackingUniverseStanding:
                return None
            ft = vr.Compositor_FrameTiming()
            ft.m_nSize = ctypes.sizeof(ft)
            ok = comp.function_table.getFrameTiming(ctypes.byref(ft), 0)
            pose = ft.m_HmdPose
            if (not ok or not pose.bDeviceIsConnected or not pose.bPoseIsValid
                    or pose.eTrackingResult != vr.TrackingResult_Running_OK):
                return None
            m = pose.mDeviceToAbsoluteTracking
            rot = np.array([[float(m[i][j]) for j in range(3)] for i in range(3)], float)
            if not np.all(np.isfinite(rot)):
                return None
            if not (abs(float(np.linalg.det(rot)) - 1.0) < 1e-2):
                return None
            if not (float(np.max(np.abs(rot.T @ rot - np.eye(3)))) < 1e-2):
                return None
            ft_idx = int(ft.m_nFrameIndex)
            ft_ts = float(ft.m_flSystemTimeInSeconds)
            if not math.isfinite(ft_ts):
                return None
            now = float(self._clock())
            if self._ft_last_key is None:
                self._ft_last_key = (ft_idx, ft_ts)
                self._ft_last_advance_at = now
            else:
                prev_idx, prev_ts = self._ft_last_key
                if ft_idx < prev_idx or ft_ts < prev_ts:
                    return None
                if ft_idx > prev_idx or ft_ts > prev_ts:
                    self._ft_last_key = (ft_idx, ft_ts)
                    self._ft_last_advance_at = now
                elif self._ft_last_advance_at is None or (now - self._ft_last_advance_at) > _FT_STALE_S:
                    return None
            # SteamVR m_flSystemTimeInSeconds 与 perf_counter() 存在跨天纪元差（实测 ~694,941 s），
            # 用运行最小值 raw_off = now - ft_ts 消掉固定纪元偏移，得到相对最小传输延迟的动态帧龄。
            raw_off = now - ft_ts
            if math.isfinite(raw_off):
                if self._ft_clock_offset is None or raw_off < self._ft_clock_offset:
                    self._ft_clock_offset = raw_off
                self._ft_last_age_s = max(0.0, raw_off - self._ft_clock_offset)
                self._ft_last_ts = ft_ts
            return rot
        except Exception:                                 # noqa: BLE001 - 回退到 predict=0.0
            self._ft_last_age_s = None
            self._ft_last_ts = None
            return None

    def read_stereo_rgb(self) -> tuple[np.ndarray, np.ndarray] | None:
        """两眼同帧 RGB（记忆缩略图要彩色）；``read_stereo`` 是它的灰度版。"""
        self.last_stereo_rotation = None
        self.last_stereo_img_age_s = None
        self.last_stereo_ft_ts = None
        if len(self._eyes) < 2:
            return None
        left_eye, right_eye = self._eyes[0], self._eyes[1]
        for idx, eye in enumerate((left_eye, right_eye)):
            check = getattr(eye, "desc_changed", None)
            if callable(check) and check():
                _dev_removed_cls, desc_changed_cls = _mirror_error_types()
                raise desc_changed_cls(f"mirror texture descriptor changed (eye={idx})")
        # 与 openvr_mirror.read_stereo 相同：两眼先连续 snapshot 再 downsample（无拆分接口的旧桩退回
        # copy），flush 冲刷后再统一 Map；避免左眼 GenerateMips 插在右眼抓拍前拉大跨眼时差（ST-9）。
        # 在 right + flush 后立刻采样合成器最近一帧的 m_HmdPose（不把 Map 阻塞算进来），
        # 以匹配镜像纹理的实际渲染时刻（实测空闲滞后 ~18 ms、LAS2 负载 ~64 ms，
        # FrameTiming(0).m_HmdPose 与画面锁帧到 ~0.1–0.5°）。
        try:
            l_snap = getattr(left_eye, "snapshot", None)
            r_snap = getattr(right_eye, "snapshot", None)
            l_down = getattr(left_eye, "downsample", None)
            r_down = getattr(right_eye, "downsample", None)
            if callable(l_snap) and callable(r_snap) and callable(l_down) and callable(r_down):
                l_snap()
                r_snap()
                l_down()
                r_down()
            else:
                left_eye.copy()
                right_eye.copy()
            flush = getattr(right_eye, "flush", None)
            if callable(flush):
                flush()
            self._ft_last_age_s = None
            self._ft_last_ts = None
            rot = self._capture_frame_timing_rotation()
            img_age_s, ft_ts = self._ft_last_age_s, self._ft_last_ts
            left, right = left_eye.map_rgb(), right_eye.map_rgb()
        except Exception as exc:  # noqa: BLE001
            dev_removed_cls, desc_changed_cls = _mirror_error_types()
            if isinstance(exc, (dev_removed_cls, desc_changed_cls)):
                self.last_stereo_rotation = None
                self.last_stereo_img_age_s = None
                self.last_stereo_ft_ts = None
                raise
            raise
        if left is None or right is None:
            return None
        self.last_stereo_rotation = rot
        self.last_stereo_img_age_s = img_age_s if rot is not None else None
        self.last_stereo_ft_ts = ft_ts if rot is not None else None
        return left, right

    def _close_eyes(self) -> None:
        for eye in self._eyes:
            try:
                eye.close()
            except Exception:  # noqa: BLE001 - 关闭路径尽力而为
                pass
        self._eyes = []

    def _release_device(self) -> None:
        from .d3d11 import _release

        if self._context is not None:
            _release(self._context)
        if self._device is not None:
            _release(self._device)
        self._device = self._context = None

    def rebuild_eyes(self, *, recreate_device: bool = False) -> bool:
        """重建双目 ``MirrorEye``（可选重建 D3D11 设备/上下文），并重读内参与基线。

        失败或新基线非有限 / ``<= 0`` 时关闭已建眼句柄并返回 ``False``，不覆写旧内参/基线。
        """
        vr = self._vr
        system = self._system
        if vr is None or system is None:
            return False
        self._reset_ft_state()
        self._close_eyes()
        try:
            from . import openvr_mirror as _om
            MirrorEye = _om.MirrorEye
            projection_intrinsics = _om.projection_intrinsics
        except Exception:  # noqa: BLE001
            return False
        if recreate_device:
            self._release_device()
            try:
                self._device, self._context = _om.create_device()
            except Exception:  # noqa: BLE001
                self._device = self._context = None
                return False
        if not (_has_d3d_ptr(self._device) and _has_d3d_ptr(self._context)):
            # 绝不把 NULL ID3D11Device*/ID3D11DeviceContext* 传入 OpenVR getMirrorTextureD3D11；
            # 若 create_device 返回半空句柄，释放另一半避免泄漏。
            if recreate_device:
                self._release_device()
            return False
        try:
            eye_x = [system.getEyeToHeadTransform(e)[0][3] for e in (vr.Eye_Left, vr.Eye_Right)]
            baseline_m = float(eye_x[1] - eye_x[0])
            if not math.isfinite(baseline_m) or baseline_m <= 0.0:
                return False
            get_comp = getattr(vr, "VRCompositor", None)
            compositor = get_comp() if callable(get_comp) else self._compositor
            if compositor is None:
                return False
            new_eyes: list[Any] = []
            try:
                for eye in (vr.Eye_Left, vr.Eye_Right):
                    new_eyes.append(MirrorEye(compositor, self._device, self._context, eye,
                                              gpu_downscale=(self.target_width, 1)))
                _validate_stereo_eye_pair(new_eyes[0], new_eyes[1], mirror_mod=_om)
                src = (new_eyes[0].desc["Width"], new_eyes[0].desc["Height"])
                size = new_eyes[0].gpu_size or src
                fx, _fy, cx, cy = projection_intrinsics(system, vr.Eye_Left, size, src)
            except Exception:  # noqa: BLE001
                for e in new_eyes:
                    try:
                        e.close()
                    except Exception:  # noqa: BLE001
                        pass
                return False
            if not (math.isfinite(fx) and fx > 0.0 and math.isfinite(cx) and math.isfinite(cy)):
                for e in new_eyes:
                    try:
                        e.close()
                    except Exception:  # noqa: BLE001
                        pass
                return False
            self._compositor = compositor
            self._eyes = new_eyes
            self.baseline_m = baseline_m
            self.size = size
            self.fx, self.cx, self.cy = float(fx), float(cx), float(cy)
            self.rebuilds += 1
            return True
        except Exception:  # noqa: BLE001
            self._close_eyes()
            return False

    def read_stereo(self) -> tuple[np.ndarray, np.ndarray] | None:
        pair = self.read_stereo_rgb()
        if pair is None:
            return None
        return cv2.cvtColor(pair[0], cv2.COLOR_RGB2GRAY), cv2.cvtColor(pair[1], cv2.COLOR_RGB2GRAY)

    def snapshot_devices(self) -> list[dict[str, Any]]:
        """所有已连接 OpenVR 设备的位姿（追踪站立系，与 HMD 同一拍）+ 类别/角色/型号。

        不再调 ``getDeviceToAbsoluteTrackingPose``：读的是本拍 ``hmd_rotation()`` 刚填好的 ``_poses``，
        所以手柄/追踪器与 HMD、与紧随其后采的双目帧是**同一时刻**。只在录制的关键帧拍上调。
        ``T`` 是 3×4（OpenVR 原生 +y 上、−z 前，追踪米），离线用 ``inv(T_hmd) @ T_dev`` 换到头部系。
        型号等静态属性按 (槽位, 类别) 缓存：每个设备只问一次。
        """
        vr, sys_ = self._vr, self._system
        out = []
        for i in range(len(self._poses)):
            if not sys_.isTrackedDeviceConnected(i):
                continue
            cls = int(sys_.getTrackedDeviceClass(i))
            props = self._dev_props.get(i)
            if props is None or props["c"] != cls:
                props = {"c": cls}
                # 不是所有设备都有这些属性：取不到/为空就不记。
                for p, k in ((vr.Prop_SerialNumber_String, "serial"), (vr.Prop_ModelNumber_String, "model"),
                             (vr.Prop_TrackingSystemName_String, "sys"), (vr.Prop_ControllerType_String, "ctype")):
                    try:
                        v = sys_.getStringTrackedDeviceProperty(i, p)
                    except Exception:  # noqa: BLE001 - openvr 的属性错误码异常
                        continue
                    if v:
                        props[k] = v
                self._dev_props[i] = props
            pose = self._poses[i]
            m = pose.mDeviceToAbsoluteTracking
            # 角色每次都读：两只手柄会互换左右。
            out.append({"i": i, **props, "r": int(sys_.getControllerRoleForTrackedDeviceIndex(i)),
                        "v": bool(pose.bPoseIsValid),
                        "T": [[round(float(m[a][b]), 4) for b in range(4)] for a in range(3)]})
        return out

    def self_hand_capsules(
        self,
        *,
        hand_radius_m: float = 0.18,
        forearm_radius_m: float = 0.15,
        torso_radius_m: float = 0.25,
    ) -> tuple[_SelfCapsule, ...]:
        """复用本拍 ``hmd_rotation()`` 刚填好的 ``_poses``，提取有效手柄与髋部构造左眼 base 系自身剔除胶囊体。

        不重新调用 ``getDeviceToAbsoluteTrackingPose``，不查字符串属性，开销 < 35 µs。
        """
        vr, sys_ = self._vr, self._system
        poses = self._poses
        if vr is None or sys_ is None or poses is None:
            return ()
        hmd_idx = int(getattr(vr, "k_unTrackedDeviceIndex_Hmd", 0))
        if not (0 <= hmd_idx < len(poses)):
            return ()
        hmd_pose = poses[hmd_idx]
        if not hmd_pose.bPoseIsValid:
            return ()
        hm = hmd_pose.mDeviceToAbsoluteTracking
        r_hmd = np.array([[float(hm[a][b]) for b in range(3)] for a in range(3)], dtype=np.float64)
        p_hmd = np.array([float(hm[0][3]), float(hm[1][3]), float(hm[2][3])], dtype=np.float64)
        ctrl_cls = int(getattr(vr, "TrackedDeviceClass_Controller", 2))
        tracker_cls = int(getattr(vr, "TrackedDeviceClass_GenericTracker", 3))
        ctrls: list[tuple[np.ndarray, int]] = []
        hip_pos: np.ndarray | None = None
        best_hip_err = math.inf
        for i in range(len(poses)):
            if i == hmd_idx or not sys_.isTrackedDeviceConnected(i):
                continue
            dev_cls = int(sys_.getTrackedDeviceClass(i))
            if dev_cls not in (ctrl_cls, tracker_cls):
                continue
            pose = poses[i]
            if not pose.bPoseIsValid:
                continue
            m = pose.mDeviceToAbsoluteTracking
            p_dev = np.array([float(m[0][3]), float(m[1][3]), float(m[2][3])], dtype=np.float64)
            if dev_cls == ctrl_cls:
                role = int(sys_.getControllerRoleForTrackedDeviceIndex(i))
                ctrls.append((p_dev, role))
            elif torso_radius_m > 0.0:
                dy = float(p_hmd[1] - p_dev[1])
                dh = float(math.hypot(float(p_dev[0] - p_hmd[0]), float(p_dev[2] - p_hmd[2])))
                if 0.20 <= dy <= 0.78 and dh <= 0.40:
                    err = abs(dy - 0.45) + 0.5 * dh
                    if err < best_hip_err:
                        best_hip_err = err
                        hip_pos = p_dev
        if not ctrls and torso_radius_m <= 0.0:
            return ()
        return build_self_hand_capsules_from_poses(
            r_hmd,
            p_hmd,
            ctrls,
            baseline_m=float(self.baseline_m),
            hand_radius_m=float(hand_radius_m),
            forearm_radius_m=float(forearm_radius_m),
            torso_radius_m=float(torso_radius_m),
            hip_pos=hip_pos,
        )

    def is_dashboard_visible(self) -> bool:
        """检测 SteamVR Dashboard 悬浮菜单是否正在显示（避免把悬浮窗当成眼前 1 m 实体墙建进地图）。"""
        ov = self._overlay
        if ov is None and self._vr is not None and self._system is not None:
            get_ov = getattr(self._vr, "VROverlay", None)
            if callable(get_ov):
                try:
                    ov = self._overlay = get_ov()
                except Exception:  # noqa: BLE001
                    ov = None
        if ov is not None:
            fn = getattr(ov, "isDashboardVisible", None)
            if callable(fn):
                try:
                    return bool(fn())
                except Exception:  # noqa: BLE001
                    return False
        return False

    def dashboard_command(self) -> Path:
        """只允许收起 VRChat 场景的仪表盘，使用当前 OpenVR 运行时自带的命令。"""
        from .openvr_source import vrchat_scene
        if not vrchat_scene(self._compositor):
            raise RuntimeError("无法确认当前场景为 VRChat")
        runtime = Path(self._vr.getRuntimePath())
        if not runtime.is_absolute():
            raise RuntimeError("SteamVR 运行时路径不可用")
        return runtime / "bin" / "win64" / "vrcmd.exe"

    def close(self) -> None:
        self._close_eyes()
        self._compositor = None
        self._overlay = None
        self._reset_ft_state()
        self._release_device()
        # 只有 init 成功过才 shutdown：失败路径上再调一次 VR_Shutdown，本身就是又一次
        # 读已失效上下文的机会（同一个 0x0 崩法）。
        if self._system is not None and self._inited and self._vr is not None:
            try:
                self._vr.shutdown()
            except Exception:                             # noqa: BLE001 - 关闭路径尽力而为
                pass
            self._inited = False
        self._system = None
