# -*- coding: utf-8 -*-
"""在线增量 3D 语义建图的异步云端 VLM 工作线程（零 ``research/`` 依赖、零 GPU 显存）。

只使用标准库 + ``numpy`` + ``cv2``：
- 读取环境变量或仓库根目录 ``.env`` 中的 ``G6_VLM_*`` / ``OPENAI_*`` / ``VRC_SEMANTIC_VLM_*``；
  **绝不**把 ``api_key`` 写进日志、异常文本或 ``status()``。
- 复用验证过的 v3 系统提示词（字节恒定以吃满前缀缓存）与 ``apply_near_depth_dimming`` 远景柔暗引导。
- 并发硬上限 ``<= 10``；请求失败/超时自动调 ``semantic_map.release_ticket(ticket)`` 回滚覆盖占位。
- 注意颜色空间：``OnlineNavigator`` 的 ``read_stereo_rgb`` 返回 **RGB**，本模块编码 JPEG 前统一转 BGR。
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

import cv2
import numpy as np

from .nav_obb import PinholeIntrinsics
from .nav_semantic import CoverageTicket, IncrementalSemanticMap

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)

# gpt-6.1-sol 按量计费参考单价（人民币元 / 1M tokens）
_PRICE_IN_PER_M = 0.4
_PRICE_CACHED_PER_M = 0.04
_PRICE_OUT_PER_M = 2.0

_HARD_MAX_CONCURRENCY = 10

VlmCallable = Callable[..., tuple[str, list[dict[str, Any]], dict[str, Any]]]


def load_dotenv_file(path: str | Path | None = None) -> dict[str, str]:
    """极简 ``KEY=VALUE`` 解析（忽略注释/空行/引号）；不修改 ``os.environ``。"""
    p = Path(path) if path is not None else (_REPO_ROOT / ".env")
    vals: dict[str, str] = {}
    if not p.is_file():
        return vals
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return vals
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        elif " #" in v:
            v = v.split(" #", 1)[0].rstrip()
        if k:
            vals[k] = v
    return vals


def resolve_vlm_config(dotenv_path: str | Path | None = None) -> tuple[str, str, str, str]:
    """返回 ``(base_url, api_key, model, reasoning_effort)``（环境变量优先于 ``.env``）。"""
    dv = load_dotenv_file(dotenv_path)

    def _pick(*names: str, default: str = "") -> str:
        for n in names:
            v = os.environ.get(n)
            if v and v.strip():
                return v.strip()
        for n in names:
            v = dv.get(n)
            if v and v.strip():
                return v.strip()
        return default

    base_url = _pick("VRC_SEMANTIC_VLM_BASE_URL", "G6_VLM_BASE_URL", "OPENAI_BASE_URL")
    api_key = _pick("VRC_SEMANTIC_VLM_API_KEY", "G6_VLM_API_KEY", "OPENAI_API_KEY")
    model = _pick("VRC_SEMANTIC_VLM_MODEL", "G6_VLM_MODEL", default="gpt-6.1-sol")
    effort = _pick("VRC_SEMANTIC_VLM_REASONING_EFFORT", default="low")
    return base_url, api_key, model, effort


def is_dark_frame(rgb: np.ndarray, *, min_mean_luma: float = 10.0) -> bool:
    """极暗/黑屏加载帧检测（借鉴暗帧跳过逻辑，避免浪费云端 VLM 配额）。"""
    if min_mean_luma <= 0.0 or rgb is None or rgb.size == 0:
        return False
    arr = np.asarray(rgb)
    # 抽稀 1/8 像素，亚毫秒级
    sub = arr[::8, ::8]
    if sub.size == 0:
        return False
    if sub.ndim == 3 and sub.shape[2] >= 3:
        luma = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
        return float(luma.mean()) < float(min_mean_luma)
    return float(sub.mean()) < float(min_mean_luma)


def build_semantic_system_prompt(max_landmarks: int = 15, *, dimmed_far: bool = True) -> str:
    """构造字节级恒定的 v3 语义建图系统提示词（最大化 OpenAI/兼容端前缀缓存命中）。"""
    dim_rule = (
        "6. Distant pixels beyond ~4.8m are softly darkened in the image. Focus on objects inside the BRIGHT "
        "near/mid-range region (~0.6 to 4.8m) and avoid spending quota on the darkened distant background.\n"
        if dimmed_far
        else ""
    )
    return (
        "You are an embodied navigation 3D semantic mapper for VRChat worlds.\n"
        "Given a single first-person RGB image from a VR camera, detect EVERY distinct, clearly visible "
        "STATIC object, furniture piece, architectural fixture (door, window, mirror, portal), wall decor "
        "(individual framed painting/poster), tabletop prop cluster (e.g. stack of books, potted plant, box, "
        "lamp), stool/chair, easel, shelf, and hazardous/non-walkable floor zone (e.g. glowing teleport pool, "
        "water, cliff edge, indoor grass patch, overgrown floor).\n\n"
        "Rules:\n"
        "1. Do NOT label generic walkable plain floors, dark wooden floors, shadows, flat rugs/inlays, "
        "ceilings, sky, empty bare walls, self-avatar parts, HUD overlays, tiny scattered paper scraps, "
        "or OVERHEAD/CEILING decorations (string lights, fairy lights, hanging icicles, ceiling beams, "
        "overhead trusses, ceiling light fixtures, palm fronds/tree canopies, hanging banners). "
        "Only label ground-level or eye-level landmarks that a walking player interacts with or walks around.\n"
        "2. Do NOT detect reflections inside mirrors as real objects (label the mirror panel itself as "
        '"avatar mirror" or "mirror").\n'
        "3. Prioritize objects within ~0.6 to 4.8 meters (close/medium distance). Do NOT detect very far "
        "background objects (> 5.5m) unless they are major portals/hazards.\n"
        '4. Use short, consistent lowercase English canonical labels (e.g. "wooden worktable", '
        '"wooden stool", "chair", "wooden easel", "grandfather clock", "metal shelving", '
        '"wooden sideboard", "dark cabinet", "large window", "dark doorway", "framed painting", '
        '"potted plant", "stack of books", "wooden crate", "hanging lamp", "tree trunk", '
        '"avatar mirror", "glowing blue pool", "indoor grass patch", "sofa", "portal", "signboard").\n'
        f"5. Output up to {int(max_landmarks)} distinct clearest objects per image. Put tighter boxes on "
        "individual items rather than one huge box merging unrelated furniture, and list foreground items cleanly.\n"
        f"{dim_rule}"
        "7. Coordinates MUST be normalized integers 0-1000: [x1, y1, x2, y2] with origin top-left (x right, y down).\n"
        "8. Use category `hazard_zone` ONLY for genuinely impassable hazards (glowing teleport pools, deep water, "
        "cliffs, voids, lava, glass barriers, dense overgrown grass). NEVER label flat dark wood floor, shadows, "
        "or color-contrasted flat flooring as `hazard_zone`. Set `navigable`: true for reachable destinations "
        "(furniture, doors, mirrors, paintings, props); false ONLY for impassable hazards.\n"
        "9. Output STRICT JSON only (no markdown fences):\n"
        "{\n"
        '  "scene_summary": "short 1-sentence description",\n'
        '  "landmarks": [\n'
        "    {\n"
        '      "label": "canonical English label",\n'
        '      "category": "furniture|mirror|doorway|portal|prop|hazard_zone|decor",\n'
        '      "navigable": true,\n'
        '      "bbox_2d": [x1, y1, x2, y2],\n'
        '      "note": "brief cue"\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def apply_near_depth_dimming(
    rgb: np.ndarray,
    pts_cam_track: np.ndarray,
    intrinsics: PinholeIntrinsics,
    *,
    world_scale: float = 0.755,
    max_range_world_m: float = 5.0,
    far_gain: float = 0.50,
) -> np.ndarray:
    """将双目有效测距（``<= max_range_world_m``）之外的远景像素柔和压暗（输入/输出均为 RGB uint8）。"""
    if len(pts_cam_track) == 0 or rgb.size == 0:
        return rgb
    h, w = rgb.shape[:2]
    pts_w = np.asarray(pts_cam_track, dtype=np.float32) * float(world_scale)
    r_xy = np.hypot(pts_w[:, 0], pts_w[:, 1])
    ok = (pts_w[:, 0] >= 0.35) & (r_xy <= max_range_world_m)
    if not np.any(ok):
        return rgb
    intr_s = intrinsics if (intrinsics.width == w and intrinsics.height == h) else intrinsics.scaled(w, h)
    u = np.round(intr_s.fx * (-pts_w[ok, 1] / pts_w[ok, 0]) + intr_s.cx).astype(np.int32)
    v = np.round(intr_s.fy * (-pts_w[ok, 2] / pts_w[ok, 0]) + intr_s.cy).astype(np.int32)
    in_img = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not np.any(in_img):
        return rgb
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[v[in_img], u[in_img]] = 255
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    mask = cv2.dilate(mask, k_dil)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (41, 41), 0)
    gain = float(far_gain) + (1.0 - float(far_gain)) * alpha
    if rgb.ndim == 2:
        return np.clip(rgb.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    return np.clip(rgb.astype(np.float32) * gain[:, :, None], 0.0, 255.0).astype(np.uint8)


def encode_rgb_jpeg_data_url(
    rgb: np.ndarray,
    *,
    size_wh: tuple[int, int] = (720, 405),
    quality: int = 88,
) -> str:
    """将 **RGB** uint8 图像等比/定尺缩放到 ``size_wh`` 并编码为 JPEG data URL。"""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.shape[2] == 4:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    else:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    tw, th = int(size_wh[0]), int(size_wh[1])
    if tw > 0 and th > 0 and (bgr.shape[1] != tw or bgr.shape[0] != th):
        bgr = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("jpeg_encode_failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _strip_fence(text: str) -> str:
    s = (text or "").strip()
    m = _FENCE_RE.search(s)
    return m.group(1).strip() if m else s


def _sanitize_error(exc: BaseException, api_key: str) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    if api_key:
        msg = msg.replace(api_key, "***")
    return msg[:240]


def _post_json(url: str, body: dict[str, Any], api_key: str, *, timeout_s: float = 75.0) -> dict[str, Any]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f"http_{exc.code}: {raw}") from None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise RuntimeError(f"net_{type(exc).__name__}: {exc}") from None


def query_cloud_vlm_landmarks(
    rgb: np.ndarray,
    *,
    base_url: str,
    api_key: str,
    model: str,
    img_size: tuple[int, int] = (720, 405),
    max_landmarks: int = 15,
    dimmed_far: bool = True,
    reasoning_effort: str = "low",
    timeout_s: float = 75.0,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """调用 OpenAI 兼容云端 VLM 标出单帧显著静态语义地标与 ``bbox_2d``（0..1000）。"""
    data_url = encode_rgb_jpeg_data_url(rgb, size_wh=img_size, quality=88)
    sys_prompt = build_semantic_system_prompt(max_landmarks=max_landmarks, dimmed_far=dimmed_far)
    range_hint = " in the bright near/mid-range area (~0.6-4.8m)" if dimmed_far else " within ~0.6-4.8m"
    user_content = [
        {"type": "image_url", "image_url": {"url": data_url}},
        {
            "type": "text",
            "text": (
                f"Identify up to {int(max_landmarks)} distinct, clearly visible static objects, furniture, "
                f"doors/windows, paintings, props, and hazard zones{range_hint} (skip plain walkable floors, "
                "ceilings, sky, and bare walls). Output strict JSON with scene_summary and "
                "landmarks[].bbox_2d (0-1000 integers)."
            ),
        },
    ]
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": 2800,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort

    resp: dict[str, Any] | None = None
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = _post_json(url, body, api_key, timeout_s=timeout_s)
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            msg = str(exc)
            if "http_400" in msg:
                if "response_format" in body and "response_format" in msg.lower():
                    body.pop("response_format", None)
                    continue
                if "reasoning_effort" in body and "reasoning" in msg.lower():
                    body.pop("reasoning_effort", None)
                    continue
                if "response_format" in body:
                    body.pop("response_format", None)
                    continue
                break
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    if resp is None:
        raise RuntimeError(_sanitize_error(last_exc or RuntimeError("empty_response"), api_key))

    content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    usage = resp.get("usage") or {}
    data = json.loads(_strip_fence(content))
    summary = str(data.get("scene_summary") or "").strip()
    valid_lms: list[dict[str, Any]] = []
    for item in data.get("landmarks") or []:
        if not isinstance(item, dict):
            continue
        box = item.get("bbox_2d")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except (TypeError, ValueError):
            continue
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        x1, x2 = max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))
        y1, y2 = max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))
        if (x2 - x1) < 5.0 or (y2 - y1) < 5.0:
            continue
        label = str(item.get("label") or "").strip().lower()
        if not label:
            continue
        valid_lms.append(
            {
                "label": label,
                "category": str(item.get("category") or "prop").strip().lower(),
                "navigable": bool(item.get("navigable", True)),
                "bbox_2d": [x1, y1, x2, y2],
                "note": str(item.get("note") or "").strip(),
            }
        )
    return summary, valid_lms, usage


def _estimate_cost_rmb(usage: dict[str, Any]) -> tuple[int, int, int, float]:
    p_tok = int(usage.get("prompt_tokens") or 0)
    c_tok = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
    cached = max(0, min(p_tok, cached))
    uncached = max(0, p_tok - cached)
    cost = (
        uncached * _PRICE_IN_PER_M
        + cached * _PRICE_CACHED_PER_M
        + c_tok * _PRICE_OUT_PER_M
    ) / 1_000_000.0
    return p_tok, cached, c_tok, cost


class SemanticVlmWorker:
    """有界并发（硬上限 ``<= 10``）的异步云端 VLM 派发器，不阻塞采集/双目/建图线程。"""

    def __init__(
        self,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "gpt-6.1-sol",
        reasoning_effort: str = "low",
        max_workers: int = 6,
        max_landmarks: int = 15,
        dim_far: bool = True,
        img_size: tuple[int, int] = (720, 405),
        timeout_s: float = 75.0,
        vlm_fn: VlmCallable | None = None,
    ) -> None:
        self._base_url = str(base_url or "")
        self._api_key = str(api_key or "")
        self._model = str(model or "gpt-6.1-sol")
        self._reasoning_effort = str(reasoning_effort or "")
        self._max_workers = max(1, min(_HARD_MAX_CONCURRENCY, int(max_workers)))
        self._max_landmarks = int(max_landmarks)
        self._dim_far = bool(dim_far)
        self._img_size = (int(img_size[0]), int(img_size[1]))
        self._timeout_s = float(timeout_s)
        self._vlm_fn = vlm_fn

        self._lock = threading.Lock()
        self._closed = False
        self._pool = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="navmesh-sem-vlm")
        self._in_flight = 0
        self._calls_ok = 0
        self._calls_err = 0
        self._prompt_tokens = 0
        self._cached_tokens = 0
        self._completion_tokens = 0
        self._cost_rmb = 0.0
        self._last_latency_s: float | None = None
        self._last_error: str | None = None
        self._last_summary: str = ""
        self._last_kf_id: int | None = None

    def submit(
        self,
        ticket: CoverageTicket,
        rgb_snapshot: np.ndarray,
        pts_snapshot: np.ndarray,
        intrinsics: PinholeIntrinsics,
        semantic_map: IncrementalSemanticMap,
        *,
        on_committed: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        with self._lock:
            if self._closed or self._in_flight >= self._max_workers:
                return False
            self._in_flight += 1
        try:
            self._pool.submit(
                self._run_one,
                ticket,
                rgb_snapshot,
                pts_snapshot,
                intrinsics,
                semantic_map,
                on_committed,
            )
            return True
        except RuntimeError:
            with self._lock:
                self._in_flight = max(0, self._in_flight - 1)
            return False

    def _run_one(
        self,
        ticket: CoverageTicket,
        rgb_snapshot: np.ndarray,
        pts_snapshot: np.ndarray,
        intrinsics: PinholeIntrinsics,
        semantic_map: IncrementalSemanticMap,
        on_committed: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        t0 = time.perf_counter()
        try:
            img_in = rgb_snapshot
            if self._dim_far:
                img_in = apply_near_depth_dimming(
                    rgb_snapshot,
                    pts_snapshot,
                    intrinsics,
                    world_scale=semantic_map.cfg.world_scale,
                    max_range_world_m=semantic_map.cfg.max_range_world_m,
                    far_gain=0.50,
                )
            if self._vlm_fn is not None:
                summary, lms, usage = self._vlm_fn(
                    img_in,
                    max_landmarks=self._max_landmarks,
                    dimmed_far=self._dim_far,
                )
            else:
                summary, lms, usage = query_cloud_vlm_landmarks(
                    img_in,
                    base_url=self._base_url,
                    api_key=self._api_key,
                    model=self._model,
                    img_size=self._img_size,
                    max_landmarks=self._max_landmarks,
                    dimmed_far=self._dim_far,
                    reasoning_effort=self._reasoning_effort,
                    timeout_s=self._timeout_s,
                )
            dt = time.perf_counter() - t0
            p_tok, cached, c_tok, cost = _estimate_cost_rmb(usage or {})
            res = semantic_map.commit_vlm_result(ticket, lms, pts_snapshot, intrinsics)
            with self._lock:
                self._calls_ok += 1
                self._prompt_tokens += p_tok
                self._cached_tokens += cached
                self._completion_tokens += c_tok
                self._cost_rmb += cost
                self._last_latency_s = round(dt, 2)
                self._last_summary = str(summary or "")[:180]
                self._last_kf_id = int(ticket.kf_id)
                self._last_error = None
            if on_committed is not None and res.get("accepted"):
                try:
                    on_committed(res)
                except Exception:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001 - VLM 失败绝不拖垮导航线程
            semantic_map.release_ticket(ticket)
            err = _sanitize_error(exc, self._api_key)
            with self._lock:
                self._calls_err += 1
                self._last_latency_s = round(time.perf_counter() - t0, 2)
                self._last_error = err
        finally:
            with self._lock:
                self._in_flight = max(0, self._in_flight - 1)

    def shutdown(self, *, wait: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._pool.shutdown(wait=wait, cancel_futures=True)
        except TypeError:
            self._pool.shutdown(wait=wait)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model": self._model,
                "max_workers": self._max_workers,
                "in_flight": self._in_flight,
                "calls_ok": self._calls_ok,
                "calls_err": self._calls_err,
                "prompt_tokens": self._prompt_tokens,
                "cached_tokens": self._cached_tokens,
                "completion_tokens": self._completion_tokens,
                "cost_rmb": round(self._cost_rmb, 5),
                "last_latency_s": self._last_latency_s,
                "last_kf_id": self._last_kf_id,
                "last_summary": self._last_summary,
                "last_error": self._last_error,
            }
