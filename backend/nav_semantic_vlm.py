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
from collections import deque
import http.client
import inspect
import json
import math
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
from .nav_semantic import CoverageTicket, IncrementalSemanticMap, VALID_AFFORDANCES

_DYNAMIC_PERSON_RE = re.compile(r"\b(person|people|player|avatar|human|character|user|someone|man|woman|girl|boy)\b", re.IGNORECASE)
_STATIC_FIGURE_RE = re.compile(r"\b(statue|mannequin|figurine|poster|painting|portrait|picture|mirror|cutout|doll|plush|plushie|sculpture)\b", re.IGNORECASE)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)

# gpt-6.1-sol 按量计费参考单价（人民币元 / 1M tokens）
_PRICE_IN_PER_M = 0.4
_PRICE_CACHED_PER_M = 0.04
_PRICE_OUT_PER_M = 2.0

# 内部洞填充混合阈值：少量洞（<=6）走原循环更快，多洞走一次 LUT 布尔索引；
# 两条路径输出逐像素等价（606x1080 实测交叉点约 6~8 个内部洞）。
_DIMMING_HOLE_LOOP_MAX = 6

_HARD_MAX_CONCURRENCY = 10
_DEFAULT_TIMEOUT_S = 25.0
_MAX_ATTEMPT_TIMEOUT_S = 25.0
_MAX_ATTEMPTS = 3
_MAX_RETRY_AFTER_S = 15.0
_FAST_FAIL_HTTP_CODES = frozenset({401, 403, 404})
_HTTP_CODE_RE = re.compile(r"\bhttp_(\d{3})\b")
_DEFAULT_BREAKER_THRESHOLD = 3
_DEFAULT_BREAKER_BASE_S = 5.0
_DEFAULT_BREAKER_MAX_S = 120.0

VlmCallable = Callable[..., tuple[str, list[dict[str, Any]], dict[str, Any]]]


class VlmAbortedError(RuntimeError):
    """VLM 请求因 ``should_abort``、关闭或会话切换被主动中止。"""


class _VlmHttpError(RuntimeError):
    """携带 HTTP 状态码与可选 ``Retry-After`` 的内部请求异常。"""

    def __init__(self, status_code: int, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.retry_after_s = retry_after_s


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After")
        if raw is None:
            return None
        val = float(str(raw).strip())
        if math.isfinite(val) and val >= 0.0:
            return val
    except (TypeError, ValueError, AttributeError):
        return None
    return None


def _extract_http_error(exc: BaseException) -> tuple[int | None, float | None]:
    if isinstance(exc, _VlmHttpError):
        return exc.status_code, exc.retry_after_s
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code), _parse_retry_after(getattr(exc, "headers", None))
    m = _HTTP_CODE_RE.search(str(exc))
    if m:
        return int(m.group(1)), None
    return None, None


def _check_abort(should_abort: Callable[[], bool] | None) -> bool:
    return bool(should_abort is not None and should_abort())


def _abortable_sleep(
    delay_s: float,
    should_abort: Callable[[], bool] | None,
    *,
    slice_s: float = 0.05,
) -> bool:
    """可中断等待；若期间触发 ``should_abort`` 返回 ``True``。"""
    rem = float(delay_s)
    if rem <= 0.0:
        return _check_abort(should_abort)
    if should_abort is None:
        time.sleep(rem)
        return False
    while rem > 1e-6:
        if should_abort():
            return True
        step = rem if rem < slice_s else slice_s
        t0 = time.monotonic()
        time.sleep(step)
        elapsed = time.monotonic() - t0
        rem -= elapsed if elapsed > step else step
    return bool(should_abort())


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

    base_url = _pick("VRC_SEMANTIC_VLM_BASE_URL", "G6_VLM_BASE_URL", "VRC_EXEC_BASE_URL", "OPENAI_BASE_URL")
    api_key = _pick("VRC_SEMANTIC_VLM_API_KEY", "G6_VLM_API_KEY", "VRC_EXEC_API_KEY", "OPENAI_API_KEY")
    model = _pick("VRC_SEMANTIC_VLM_MODEL", "G6_VLM_MODEL", "VRC_EXEC_MODEL", default="gpt-6.1-sol")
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
    """构造字节级恒定的 v4 语义建图系统提示词（带 room_zone 与 affordances，最大化前缀缓存命中）。"""
    dim_rule = (
        "6. Distant pixels beyond ~3.8m are softly darkened in the image. Focus on objects inside the BRIGHT "
        "near/mid-range region (~0.6 to 3.8m) and avoid spending quota on the darkened distant background.\n"
        if dimmed_far
        else ""
    )
    return (
        "You are an embodied navigation 3D semantic mapper for VRChat worlds.\n"
        "Given a single first-person RGB image from a VR camera, detect EVERY distinct, clearly visible "
        "STATIC object, furniture piece, architectural fixture (door, window, mirror, portal, video screen), "
        "wall decor (individual framed painting/poster), notable tabletop prop cluster (e.g. stack of books, "
        "potted plant, crate, lamp), stool/chair, easel, shelf, and hazardous/non-walkable floor zone "
        "(e.g. glowing teleport pool, water, cliff edge, indoor grass patch, overgrown floor).\n\n"
        "Rules:\n"
        "1. Do NOT label generic walkable plain floors, dark wooden floors, shadows, flat rugs/inlays, "
        "ceilings, sky, empty bare walls, self-avatar parts, OTHER PLAYERS / AVATARS / PEOPLE / MOVING CHARACTERS, "
        "HUD overlays, tiny scattered paper scraps / single small bottles / cups / pens, "
        "or OVERHEAD/CEILING decorations (string lights, fairy lights, hanging icicles, ceiling beams, "
        "overhead trusses, ceiling light fixtures, palm fronds/tree canopies, hanging banners). "
        "Only label ground-level or eye-level STATIC landmarks that a walking player interacts with or walks around.\n"
        "2. Mirrors in VRChat can be framed OR frameless flat rectangular reflective panels flush on a wall, "
        "showing a mirror-image reflection of the same room or your own avatar. Label the mirror panel itself "
        'as "avatar mirror" or "mirror" (category="mirror", affordances=["mirror"]) — do NOT mistake a '
        'frameless mirror for a "doorway" or "window", and do NOT detect reflections inside mirrors as real objects.\n'
        "3. Prioritize objects within ~0.6 to 3.8 meters (close/medium distance). Do NOT detect very far "
        "background objects (> 3.8m) unless they are major portals/hazards.\n"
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
        "9. Set top-level `room_zone` to a concise 1-3 word lowercase functional zone name (e.g. "
        '"art studio", "lounge", "mirror corner", "hallway", "entrance", "balcony", "bedroom"). '
        "For each landmark, optionally include `affordances` using ONLY tags from "
        '["sit","mirror","portal","door","screen","interact"] when clearly applicable (omit or [] if none): '
        '"sit"=chair/stool/bench/sofa, "mirror"=avatar mirror, "portal"=world portal, "door"=door/gate, '
        '"screen"=TV/video player/display board, "interact"=ONLY explicit clickable controls/buttons/switches/'
        "panels/levers/pickups (NEVER tag ordinary passive furniture, tables, easels, shelves, books, plants, "
        "canvases, or decor as \"interact\").\n"
        "10. Output STRICT JSON only (no markdown fences):\n"
        "{\n"
        '  "room_zone": "short 1-3 word zone name",\n'
        '  "scene_summary": "short 1-sentence description",\n'
        '  "landmarks": [\n'
        "    {\n"
        '      "label": "canonical English label",\n'
        '      "category": "furniture|mirror|doorway|portal|prop|hazard_zone|decor",\n'
        '      "navigable": true,\n'
        '      "affordances": ["sit"],\n'
        '      "bbox_2d": [x1, y1, x2, y2],\n'
        '      "note": "brief cue"\n'
        "    }\n"
        "  ]\n"
        "}"
    )


def _fill_enclosed_holes(mask: np.ndarray) -> np.ndarray:
    """把不接触图像四边的 0 连通域填成 255（原地修改并返回 mask）。

    少量内部洞沿用逐标签循环；内部洞较多时用一次 LUT 布尔索引，避免
    O(内部洞数 * 全图像素) 的退化。两条路径语义逐像素一致。
    """
    bg = (mask == 0).astype(np.uint8)
    n_cc, cc_labels = cv2.connectedComponents(bg, connectivity=4)
    if n_cc > 1:
        border_lbls = {
            int(x) for x in np.unique(np.concatenate([
                cc_labels[0, :], cc_labels[-1, :], cc_labels[:, 0], cc_labels[:, -1],
            ]))
        }
        border_lbls.discard(0)
        interior_n = (n_cc - 1) - len(border_lbls)
        if interior_n <= _DIMMING_HOLE_LOOP_MAX:
            for lbl_id in range(1, n_cc):
                if lbl_id not in border_lbls:
                    mask[cc_labels == lbl_id] = 255
        else:
            keep = np.ones(n_cc, dtype=bool)
            keep[0] = False
            for lbl_id in border_lbls:
                keep[lbl_id] = False
            mask[keep[cc_labels]] = 255
    return mask


def apply_near_depth_dimming(
    rgb: np.ndarray,
    pts_cam_track: np.ndarray,
    intrinsics: PinholeIntrinsics,
    *,
    world_scale: float = 0.755,
    max_range_world_m: float = 3.775,
    far_gain: float = 0.65,
) -> np.ndarray:
    """将双目有效测距（``<= max_range_world_m``）之外的远景像素柔和压暗（输入/输出均为 RGB uint8）。

    被近景墙面/地板包围的封闭内部空洞（如近墙无边框镜面内部因反射距离 > 3.8 m 落出近景掩码）
    会自动填充保留全亮，避免把镜子压成黑框让单目 VLM 误判成 ``dark doorway``。
    """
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
    # 封闭内部空洞（不接触图像四边的远距洞）保留全亮，防止近墙镜面被压暗伪装成暗门洞；
    # 少量洞走原循环、多洞走 LUT，见 _fill_enclosed_holes。
    mask = _fill_enclosed_holes(mask)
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


def _post_json(
    url: str,
    body: dict[str, Any],
    api_key: str,
    *,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    should_abort: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    if _check_abort(should_abort):
        raise VlmAbortedError("vlm_aborted")
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            if _check_abort(should_abort):
                raise VlmAbortedError("vlm_aborted")
            payload = resp.read()
        if _check_abort(should_abort):
            raise VlmAbortedError("vlm_aborted")
        return json.loads(payload.decode("utf-8", errors="replace"))
    except VlmAbortedError:
        raise
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:  # noqa: BLE001
            pass
        retry_after = _parse_retry_after(getattr(exc, "headers", None))
        raise _VlmHttpError(int(exc.code), f"http_{exc.code}: {raw}", retry_after_s=retry_after) from None
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise RuntimeError(f"net_{type(exc).__name__}: {exc}") from None


_REAL_POST_JSON = _post_json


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
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    should_abort: Callable[[], bool] | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """调用 OpenAI 兼容云端 VLM 标出单帧显著静态语义地标与 ``bbox_2d``（0..1000）。"""
    if _check_abort(should_abort):
        raise VlmAbortedError("vlm_aborted")
    total_budget_s = max(0.05, float(timeout_s))
    deadline = time.monotonic() + total_budget_s
    data_url = encode_rgb_jpeg_data_url(rgb, size_wh=img_size, quality=88)
    sys_prompt = build_semantic_system_prompt(max_landmarks=max_landmarks, dimmed_far=dimmed_far)
    range_hint = " in the bright near/mid-range area (~0.6-3.8m)" if dimmed_far else " within ~0.6-3.8m"
    user_content = [
        {"type": "image_url", "image_url": {"url": data_url}},
        {
            "type": "text",
            "text": (
                f"Identify up to {int(max_landmarks)} distinct, clearly visible static objects, furniture, "
                f"doors/windows/mirrors/portals, paintings, notable prop clusters, and hazard zones{range_hint} "
                "(skip plain walkable floors, ceilings, sky, bare walls, players/avatars, and tiny stray clutter). "
                "Output strict JSON with room_zone, scene_summary, and landmarks[].bbox_2d (0-1000 integers)."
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
    for attempt in range(_MAX_ATTEMPTS):
        if _check_abort(should_abort):
            raise VlmAbortedError("vlm_aborted")
        rem = deadline - time.monotonic()
        if attempt > 0 and rem <= 0.05:
            break
        req_timeout = max(0.05, min(rem, _MAX_ATTEMPT_TIMEOUT_S))
        try:
            if should_abort is not None and _post_json is _REAL_POST_JSON:
                resp = _post_json(url, body, api_key, timeout_s=req_timeout, should_abort=should_abort)
            else:
                resp = _post_json(url, body, api_key, timeout_s=req_timeout)
            if _check_abort(should_abort):
                raise VlmAbortedError("vlm_aborted")
            break
        except VlmAbortedError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if _check_abort(should_abort):
                raise VlmAbortedError("vlm_aborted") from None
            status_code, retry_after = _extract_http_error(exc)
            if status_code in _FAST_FAIL_HTTP_CODES:
                break
            if status_code == 400:
                low_msg = str(exc).lower()
                if "response_format" in body and "response_format" in low_msg:
                    body.pop("response_format", None)
                    continue
                if "reasoning_effort" in body and "reasoning" in low_msg:
                    body.pop("reasoning_effort", None)
                    continue
                if "response_format" in body:
                    body.pop("response_format", None)
                    continue
                if "reasoning_effort" in body:
                    body.pop("reasoning_effort", None)
                    continue
                break
            if attempt >= _MAX_ATTEMPTS - 1:
                break
            if status_code == 429:
                raw_delay = retry_after if retry_after is not None else (2.0 * (2**attempt))
                delay = min(_MAX_RETRY_AFTER_S, max(0.0, float(raw_delay)))
            else:
                delay = 1.5 * (attempt + 1)
            rem = deadline - time.monotonic()
            if rem <= delay + 0.05:
                break
            if _abortable_sleep(delay, should_abort):
                raise VlmAbortedError("vlm_aborted") from None
    if _check_abort(should_abort):
        raise VlmAbortedError("vlm_aborted")
    if resp is None:
        raise RuntimeError(_sanitize_error(last_exc or RuntimeError("empty_response"), api_key))

    content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    usage = resp.get("usage") or {}
    data = json.loads(_strip_fence(content))
    summary = str(data.get("scene_summary") or "").strip()
    room_zone = " ".join(str(data.get("room_zone") or "").strip().lower().split())[:32]
    if room_zone and isinstance(usage, dict):
        usage = {**usage, "room_zone": room_zone}
    valid_aff_set = frozenset(VALID_AFFORDANCES)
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
        if _DYNAMIC_PERSON_RE.search(label) and not _STATIC_FIGURE_RE.search(label):
            continue
        raw_aff = item.get("affordances")
        affs: list[str] = []
        if isinstance(raw_aff, (list, tuple)):
            for a_it in raw_aff:
                a_s = str(a_it or "").strip().lower()
                if a_s in valid_aff_set and a_s not in affs:
                    affs.append(a_s)
        valid_lms.append(
            {
                "label": label,
                "category": str(item.get("category") or "prop").strip().lower(),
                "navigable": bool(item.get("navigable", True)),
                "affordances": affs,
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
    """有界并发（硬上限 ``<= 10``）的异步云端 VLM 派发器（守护线程 + 连续失败熔断），不阻塞采集/双目/建图线程。"""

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
        timeout_s: float = _DEFAULT_TIMEOUT_S,
        vlm_fn: VlmCallable | None = None,
        breaker_threshold: int = _DEFAULT_BREAKER_THRESHOLD,
        breaker_base_s: float = _DEFAULT_BREAKER_BASE_S,
        breaker_max_s: float = _DEFAULT_BREAKER_MAX_S,
    ) -> None:
        self._base_url = str(base_url or "")
        self._api_key = str(api_key or "")
        self._model = str(model or "gpt-6.1-sol")
        self._reasoning_effort = str(reasoning_effort or "")
        self._max_workers = max(1, min(_HARD_MAX_CONCURRENCY, int(max_workers)))
        self._max_landmarks = int(max_landmarks)
        self._dim_far = bool(dim_far)
        self._img_size = (int(img_size[0]), int(img_size[1]))
        self._timeout_s = max(0.05, float(timeout_s))
        self._vlm_fn = vlm_fn
        self._breaker_threshold = max(1, int(breaker_threshold))
        self._breaker_base_s = max(0.01, float(breaker_base_s))
        self._breaker_max_s = max(self._breaker_base_s, float(breaker_max_s))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._queue: deque[
            tuple[
                CoverageTicket,
                np.ndarray,
                np.ndarray,
                PinholeIntrinsics,
                IncrementalSemanticMap,
                Callable[[dict[str, Any]], None] | None,
                Callable[[], bool] | None,
            ]
        ] = deque()
        self._threads: list[threading.Thread] = []
        self._idle_workers = 0
        self._in_flight = 0
        self._calls_ok = 0
        self._calls_err = 0
        self._calls_aborted = 0
        self._calls_rejected_breaker = 0
        self._consecutive_failures = 0
        self._breaker_open_until = 0.0
        self._breaker_trips = 0
        self._prompt_tokens = 0
        self._cached_tokens = 0
        self._completion_tokens = 0
        self._cost_rmb = 0.0
        self._last_latency_s: float | None = None
        self._last_error: str | None = None
        self._last_summary: str = ""
        self._last_kf_id: int | None = None

    def _breaker_remaining_locked(self, now: float) -> float:
        rem = self._breaker_open_until - now
        return rem if rem > 0.0 else 0.0

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._idle_workers += 1
                    try:
                        self._cond.wait()
                    finally:
                        self._idle_workers -= 1
                if self._closed:
                    # 队列剩余任务已由 shutdown() 取出并统一递减 _in_flight 与 release_ticket
                    return
                task = self._queue.popleft()
            self._run_one(*task)

    def submit(
        self,
        ticket: CoverageTicket,
        rgb_snapshot: np.ndarray,
        pts_snapshot: np.ndarray,
        intrinsics: PinholeIntrinsics,
        semantic_map: IncrementalSemanticMap,
        *,
        on_committed: Callable[[dict[str, Any]], None] | None = None,
        should_abort: Callable[[], bool] | None = None,
        exclude_bboxes_norm: tuple[tuple[float, float, float, float], ...] = (),
    ) -> bool:
        with self._cond:
            if self._closed or self._in_flight >= self._max_workers:
                return False
            if self._breaker_remaining_locked(time.monotonic()) > 0.0:
                self._calls_rejected_breaker += 1
                return False
            self._in_flight += 1
            self._queue.append(
                (
                    ticket,
                    rgb_snapshot,
                    pts_snapshot,
                    intrinsics,
                    semantic_map,
                    on_committed,
                    should_abort,
                    tuple(exclude_bboxes_norm or ()),
                )
            )
            if self._idle_workers == 0 and len(self._threads) < self._max_workers:
                th = threading.Thread(
                    target=self._worker_loop,
                    name=f"navmesh-sem-vlm-{len(self._threads)}",
                    daemon=True,
                )
                self._threads.append(th)
                th.start()
            self._cond.notify()
            return True

    def _run_one(
        self,
        ticket: CoverageTicket,
        rgb_snapshot: np.ndarray,
        pts_snapshot: np.ndarray,
        intrinsics: PinholeIntrinsics,
        semantic_map: IncrementalSemanticMap,
        on_committed: Callable[[dict[str, Any]], None] | None,
        should_abort: Callable[[], bool] | None,
        exclude_bboxes_norm: tuple[tuple[float, float, float, float], ...] = (),
    ) -> None:
        t0 = time.perf_counter()

        def _is_aborted() -> bool:
            if self._closed:
                return True
            t_sid = getattr(ticket, "session_id", None)
            m_sid = getattr(semantic_map, "_session_id", None)
            if t_sid is not None and m_sid is not None and t_sid != m_sid:
                return True
            return bool(should_abort is not None and should_abort())

        def _safe_release() -> None:
            try:
                semantic_map.release_ticket(ticket)
            except Exception:  # noqa: BLE001
                pass

        try:
            if _is_aborted():
                raise VlmAbortedError("vlm_aborted")
            with self._lock:
                if self._breaker_remaining_locked(time.monotonic()) > 0.0:
                    self._calls_rejected_breaker += 1
                    _safe_release_needed = True
                else:
                    _safe_release_needed = False
            if _safe_release_needed:
                _safe_release()
                return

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
            if _is_aborted():
                raise VlmAbortedError("vlm_aborted")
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
                    should_abort=_is_aborted,
                )
            if _is_aborted():
                raise VlmAbortedError("vlm_aborted")
            dt = time.perf_counter() - t0
            p_tok, cached, c_tok, cost = _estimate_cost_rmb(usage or {})
            commit_kw: dict[str, Any] = {}
            room_zone_v = (usage or {}).get("room_zone") if isinstance(usage, dict) else None
            try:
                c_params = inspect.signature(semantic_map.commit_vlm_result).parameters
                has_vk = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in c_params.values())
                if "scene_summary" in c_params or has_vk:
                    commit_kw["scene_summary"] = summary
                if room_zone_v and ("room_zone" in c_params or has_vk):
                    commit_kw["room_zone"] = room_zone_v
                if exclude_bboxes_norm and ("exclude_bboxes_norm" in c_params or has_vk):
                    commit_kw["exclude_bboxes_norm"] = exclude_bboxes_norm
            except (TypeError, ValueError):
                pass
            res = semantic_map.commit_vlm_result(ticket, lms, pts_snapshot, intrinsics, **commit_kw)
            with self._lock:
                self._calls_ok += 1
                self._consecutive_failures = 0
                self._breaker_open_until = 0.0
                self._prompt_tokens += p_tok
                self._cached_tokens += cached
                self._completion_tokens += c_tok
                self._cost_rmb += cost
                self._last_latency_s = round(dt, 2)
                self._last_summary = str(summary or "")[:180]
                self._last_kf_id = int(ticket.kf_id)
                self._last_error = None
            if on_committed is not None and res.get("accepted") and not _is_aborted():
                try:
                    on_committed(res)
                except Exception:  # noqa: BLE001
                    pass
        except VlmAbortedError:
            _safe_release()
            with self._lock:
                self._calls_aborted += 1
        except Exception as exc:  # noqa: BLE001 - VLM 失败绝不拖垮导航线程
            _safe_release()
            err = _sanitize_error(exc, self._api_key)
            now = time.monotonic()
            with self._lock:
                self._calls_err += 1
                self._consecutive_failures += 1
                if self._consecutive_failures >= self._breaker_threshold:
                    exp = self._consecutive_failures - self._breaker_threshold
                    backoff = min(self._breaker_max_s, self._breaker_base_s * (2.0 ** min(exp, 20)))
                    self._breaker_open_until = max(self._breaker_open_until, now + backoff)
                    self._breaker_trips += 1
                self._last_latency_s = round(time.perf_counter() - t0, 2)
                self._last_error = err
        finally:
            with self._lock:
                self._in_flight = max(0, self._in_flight - 1)

    def shutdown(self, *, wait: bool = False) -> None:
        with self._cond:
            self._closed = True
            cancelled = list(self._queue)
            self._queue.clear()
            if cancelled:
                self._in_flight = max(0, self._in_flight - len(cancelled))
                self._calls_aborted += len(cancelled)
            self._cond.notify_all()
            threads = list(self._threads)
        # 在锁外释放被取消队列任务的票据，避免与 semantic_map._lock 交叉加锁
        for task in cancelled:
            ticket, semantic_map = task[0], task[4]
            try:
                semantic_map.release_ticket(ticket)
            except Exception:  # noqa: BLE001
                pass
        if wait:
            cur = threading.current_thread()
            for th in threads:
                if th is not cur and th.is_alive():
                    th.join()

    def status(self) -> dict[str, Any]:
        with self._lock:
            breaker_rem = self._breaker_remaining_locked(time.monotonic())
            return {
                "model": self._model,
                "max_workers": self._max_workers,
                "in_flight": self._in_flight,
                "closed": self._closed,
                "calls_ok": self._calls_ok,
                "calls_err": self._calls_err,
                "calls_aborted": self._calls_aborted,
                "calls_rejected_breaker": self._calls_rejected_breaker,
                "consecutive_failures": self._consecutive_failures,
                "breaker_open": breaker_rem > 0.0,
                "breaker_retry_in_s": round(breaker_rem, 2),
                "breaker_trips": self._breaker_trips,
                "prompt_tokens": self._prompt_tokens,
                "cached_tokens": self._cached_tokens,
                "completion_tokens": self._completion_tokens,
                "cost_rmb": round(self._cost_rmb, 5),
                "last_latency_s": self._last_latency_s,
                "last_kf_id": self._last_kf_id,
                "last_summary": self._last_summary,
                "last_error": self._last_error,
            }
