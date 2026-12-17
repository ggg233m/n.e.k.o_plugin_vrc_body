# -*- coding: utf-8 -*-
"""System 2: Qwen3.5-2B / 4B 零样本原生 ``bbox_2d`` 接地器（走本地 inferzero ``serverz.exe``）。

核心工程约定（均来自 2026-12-16/17 实测定案）：
1. 严格 ``PROMPT_BBOX_2D`` + ``temperature=0.0`` + ``presence_penalty=0.0`` + ``reasoning_effort="none"``。
2. ``stop=[', "label"', ',"label"', '\\n]\\n']`` + ``max_tokens=48``：在首个 ``bbox_2d`` 坐标 ``]`` 处立刻截停，
   33/33 零精度损失，2B 中位压到 ~368ms（max 389ms），彻底消灭多框刷屏长尾，同时不截断负样本拒答文本。
3. 首 token ``logprobs`` 置信度闸门（ROC-AUC 0.97）：
   ``margin = logP(box_start) - logP(refuse_start)``，2B 默认 ``margin >= 1.0``、4B 默认 ``>= 2.0``。
4. 2B 水平系统性右偏补偿：镜像实测 ``median((cx_orig + cx_flip) - W) = +23.74px``（@448px），
   单帧固定偏移为半值 ``+11.9px``，默认对 2B 施加 ``x_bias_px_448 = -12.0``（4B 可设 0.0）。
5. 精确针孔内参转角：优先使用真实相机内参 ``K = (fx, fy, cx, cy)``，不再盲猜 FOV；
   方向约定与 ``g5_output_bridge`` 及 ``backend/nav_mapping`` 统一：**左正右负（CCW+）、上正下负（抬头+）**。
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
import re
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

import cv2
import numpy as np


PROMPT_BBOX_2D = (
    'Locate the {obj} in the image and report its bbox coordinates in JSON format: '
    '{{"bbox_2d": [x1, y1, x2, y2], "label": "{obj}"}}. '
    'Coordinates are normalized integers 0-1000 (origin top-left, x right, y down). '
    'If the {obj} is not visible, return [].'
)

DEFAULT_STOP_SEQUENCES: tuple[str, ...] = (', "label"', ',"label"', "\n]\n")

# 2026-12-17 实测首 token 集合：出框起始 vs 拒答起始
BOX_START_TOKENS: frozenset[str] = frozenset({
    "```", "[", "{", '{"', "```json", "json", "Here", "`",
})
REFUSE_START_TOKENS: frozenset[str] = frozenset({
    "There", "No", "I", "The", "This", "Sorry", "Not", "None",
    "Unfortunately", "We", "As", "Based",
})

_BBOX_RE = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*'
    r'(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]'
)
_FALLBACK_ARRAY_RE = re.compile(
    r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*'
    r'(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]'
)


@dataclass(frozen=True)
class CameraIntrinsics:
    """针孔相机内参（与 ``backend/openvr_mirror.py`` 及 ``navmesh_recordings`` 同口径）。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_matrix(cls, K: np.ndarray, size_wh: Sequence[int]) -> "CameraIntrinsics":
        w, h = int(size_wh[0]), int(size_wh[1])
        return cls(
            width=w,
            height=h,
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
        )

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        horizontal_fov_deg: float = 102.45,
    ) -> "CameraIntrinsics":
        fx = (float(width) * 0.5) / math.tan(math.radians(horizontal_fov_deg * 0.5))
        return cls(
            width=int(width),
            height=int(height),
            fx=fx,
            fy=fx,
            cx=float(width) * 0.5,
            cy=float(height) * 0.5,
        )

    def scaled(self, new_w: int, new_h: int) -> "CameraIntrinsics":
        sx = float(new_w) / float(self.width)
        sy = float(new_h) / float(self.height)
        return CameraIntrinsics(
            width=int(new_w),
            height=int(new_h),
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
        )

    def pixel_to_angles_deg(self, u: float, v: float) -> tuple[float, float]:
        """像素 ``(u, v)`` → ``(bearing_ccw_deg, elev_up_deg)``。

        - ``bearing_ccw_deg > 0``：目标在画面左侧（应左转，正 ``correction_deg``）；
        - ``elev_up_deg > 0``：目标在画面上方（应抬头，正 ``hmd_pitch_deg``）。
        """
        bearing_rad = -math.atan2(float(u) - self.cx, self.fx)
        elev_rad = math.atan2(self.cy - float(v), self.fy)
        return math.degrees(bearing_rad), math.degrees(elev_rad)

    def norm_to_pixel(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        return (float(x_norm) / 1000.0) * self.width, (float(y_norm) / 1000.0) * self.height

    @property
    def horizontal_fov_deg(self) -> float:
        return math.degrees(
            math.atan2(self.cx, self.fx) + math.atan2(self.width - self.cx, self.fx)
        )


@dataclass(frozen=True)
class GrounderConfig:
    """Qwen3.5-2B / 4B 接地器配置。"""

    base_url: str = "http://127.0.0.1:18110"
    model: str = "qwen35-2b-Q4_K_M"
    input_size: tuple[int, int] = (448, 256)
    jpeg_quality: int = 88
    timeout_s: float = 60.0
    max_tokens: int = 48
    stop_sequences: tuple[str, ...] = DEFAULT_STOP_SEQUENCES
    use_logprobs: bool = True
    top_logprobs: int = 10
    # 2B 推荐 1.0（25/25 召回 + 7/8 拒答）；4B 推荐 2.0
    margin_threshold: float = 1.0
    # 2B 镜像实测单帧固定右偏 +11.9px (@448px)，补偿 -12.0；4B 设 0.0
    x_bias_px_448: float = -12.0


@dataclass(frozen=True)
class GroundingResult:
    """单次 VLM 接地输出。"""

    obj: str
    visible: bool
    raw_visible: bool
    bbox_norm: tuple[float, float, float, float] | None  # (x1, y1, x2, y2) in 0..1000
    center_norm: tuple[float, float] | None             # (cx, cy) after x_bias compensation
    bearing_ccw_deg: float | None                       # + = left, - = right
    elev_up_deg: float | None                           # + = up, - = down
    box_w_frac: float
    box_h_frac: float
    box_area_frac: float
    first_token: str | None
    logp_box: float | None
    logp_refuse: float | None
    margin: float | None
    wall_ms: float
    prompt_ms: float
    predicted_ms: float
    predicted_n: int
    finish_reason: str
    raw_content: str
    error: str | None = None


def parse_first_bbox(content: str) -> tuple[float, float, float, float] | None:
    """容错解析 ``bbox_2d`` 首个框（兼容 stop 截停后的局部 JSON）。

    返回 ``(x1, y1, x2, y2)``（限制在 0..1000，确保 x1 < x2, y1 < y2），无合法框返回 None。
    """
    if not content:
        return None
    m = _BBOX_RE.search(content)
    if m is None:
        # 仅在明显带 JSON 结构时做宽松回退，避免误抓自然语言里的数字
        if "{" in content or "```" in content:
            m = _FALLBACK_ARRAY_RE.search(content)
    if m is None:
        return None
    vals = [float(m.group(i)) for i in range(1, 5)]
    if not all(math.isfinite(v) for v in vals):
        return None
    x1, y1, x2, y2 = vals
    # 兼容极少数 0..1 浮点输出
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.05 and (x2 - x1) > 0 and (y2 - y1) > 0:
        x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    x1 = max(0.0, min(1000.0, x1))
    x2 = max(0.0, min(1000.0, x2))
    y1 = max(0.0, min(1000.0, y1))
    y2 = max(0.0, min(1000.0, y2))
    if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
        return None
    return (x1, y1, x2, y2)


def _norm_tok(token: str) -> str:
    return token.strip()


def compute_first_token_margin(
    choice: Mapping[str, Any],
) -> tuple[str | None, float | None, float | None, float | None]:
    """提取第 0 个生成 token 的 ``(first_tok, logp_box, logp_refuse, margin)``。

    ``margin = logP(box_start) - logP(refuse_start)``；缺失侧按 top-K 最小 logprob 做保守上界。
    """
    lp = choice.get("logprobs")
    if not isinstance(lp, Mapping):
        return None, None, None, None
    content = lp.get("content")
    if not isinstance(content, list) or not content:
        return None, None, None, None
    first = content[0]
    if not isinstance(first, Mapping):
        return None, None, None, None
    first_tok = str(first.get("token", ""))
    tops = first.get("top_logprobs")
    if not isinstance(tops, list) or not tops:
        # 只有单 token logprob 时退回粗判定
        lp0 = first.get("logprob")
        if lp0 is None:
            return first_tok, None, None, None
        tok_s = _norm_tok(first_tok)
        if tok_s in BOX_START_TOKENS:
            return first_tok, float(lp0), None, None
        if tok_s in REFUSE_START_TOKENS:
            return first_tok, None, float(lp0), None
        return first_tok, None, None, None

    box_lps: list[float] = []
    ref_lps: list[float] = []
    all_lps: list[float] = []
    for item in tops:
        if not isinstance(item, Mapping):
            continue
        tok = _norm_tok(str(item.get("token", "")))
        val = item.get("logprob")
        if val is None:
            continue
        fval = float(val)
        if not math.isfinite(fval):
            continue
        all_lps.append(fval)
        if tok in BOX_START_TOKENS:
            box_lps.append(fval)
        elif tok in REFUSE_START_TOKENS:
            ref_lps.append(fval)
    if not all_lps:
        return first_tok, None, None, None
    ub_unseen = min(all_lps)
    logp_box = max(box_lps) if box_lps else ub_unseen
    logp_ref = max(ref_lps) if ref_lps else ub_unseen
    return first_tok, logp_box, logp_ref, (logp_box - logp_ref)


def encode_rgb_jpeg_data_url(
    rgb: np.ndarray,
    size_wh: tuple[int, int] = (448, 256),
    quality: int = 88,
) -> str:
    """RGB uint8 图像缩放到 ``size_wh`` 并编码为 JPEG data URL。"""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB array, got {rgb.shape}")
    w, h = int(size_wh[0]), int(size_wh[1])
    if rgb.shape[1] != w or rgb.shape[0] != h:
        resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    else:
        resized = rgb
    bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class QwenBBoxGrounder:
    """调用本地 ``serverz.exe`` 执行单帧 ``bbox_2d`` 接地。"""

    def __init__(self, config: GrounderConfig | None = None) -> None:
        self.cfg = config or GrounderConfig()
        self._endpoint = self.cfg.base_url.rstrip("/") + "/v1/chat/completions"
        self._health_url = self.cfg.base_url.rstrip("/") + "/health"
        self._warmed_up = False

    def health(self, timeout_s: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(self._health_url, timeout=timeout_s) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _post(self, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s or self.cfg.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def warmup(self, rgb: np.ndarray | None = None, obj: str = "table") -> float:
        """发 1 帧图像完成首图 vision kernel 编译（约 24~34s），返回耗时 ms。"""
        if rgb is None:
            rgb = np.full((256, 448, 3), 64, dtype=np.uint8)
        t0 = time.perf_counter()
        self.locate(rgb, obj=obj, intrinsics=CameraIntrinsics.from_fov(448, 256), timeout_s=120.0)
        self._warmed_up = True
        return (time.perf_counter() - t0) * 1000.0

    def locate(
        self,
        rgb: np.ndarray,
        obj: str,
        intrinsics: CameraIntrinsics | None = None,
        *,
        timeout_s: float | None = None,
    ) -> GroundingResult:
        """定位图像中的目标 ``obj``，返回框、置信度与针孔方位角。"""
        data_url = encode_rgb_jpeg_data_url(rgb, self.cfg.input_size, self.cfg.jpeg_quality)
        prompt = PROMPT_BBOX_2D.format(obj=obj)
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "repeat_penalty": 1.0,
            "reasoning_effort": "none",
            "max_tokens": int(self.cfg.max_tokens),
            "stream": False,
        }
        if self.cfg.stop_sequences:
            payload["stop"] = list(self.cfg.stop_sequences)
        if self.cfg.use_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = int(self.cfg.top_logprobs)

        t0 = time.perf_counter()
        try:
            resp = self._post(payload, timeout_s=timeout_s)
        except Exception as exc:
            return GroundingResult(
                obj=obj,
                visible=False,
                raw_visible=False,
                bbox_norm=None,
                center_norm=None,
                bearing_ccw_deg=None,
                elev_up_deg=None,
                box_w_frac=0.0,
                box_h_frac=0.0,
                box_area_frac=0.0,
                first_token=None,
                logp_box=None,
                logp_refuse=None,
                margin=None,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                prompt_ms=0.0,
                predicted_ms=0.0,
                predicted_n=0,
                finish_reason="error",
                raw_content="",
                error=f"{type(exc).__name__}: {exc}",
            )
        wall_ms = (time.perf_counter() - t0) * 1000.0

        choices = resp.get("choices") or []
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "")
        finish_reason = str(choice.get("finish_reason") or "")
        timings = resp.get("timings") or {}
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        predicted_ms = float(timings.get("predicted_ms") or 0.0)
        predicted_n = int(timings.get("predicted_n") or 0)

        first_tok, logp_box, logp_ref, margin = compute_first_token_margin(choice)
        bbox = parse_first_bbox(content)
        raw_visible = bbox is not None

        if raw_visible:
            if margin is not None:
                visible = margin >= self.cfg.margin_threshold
            else:
                visible = True
        else:
            visible = False

        if bbox is not None:
            x1, y1, x2, y2 = bbox
            w_frac = (x2 - x1) / 1000.0
            h_frac = (y2 - y1) / 1000.0
            area_frac = w_frac * h_frac
            # 将 @448px 下的水平偏置补偿换算到 0..1000 归一化坐标
            bias_norm = (self.cfg.x_bias_px_448 / 448.0) * 1000.0
            cx_n = max(0.0, min(1000.0, 0.5 * (x1 + x2) + bias_norm))
            cy_n = max(0.0, min(1000.0, 0.5 * (y1 + y2)))
            cam = intrinsics or CameraIntrinsics.from_fov(rgb.shape[1], rgb.shape[0])
            u_px, v_px = cam.norm_to_pixel(cx_n, cy_n)
            bearing_deg, elev_deg = cam.pixel_to_angles_deg(u_px, v_px)
            center_norm: tuple[float, float] | None = (cx_n, cy_n)
        else:
            w_frac = h_frac = area_frac = 0.0
            bearing_deg = elev_deg = None
            center_norm = None

        return GroundingResult(
            obj=obj,
            visible=visible,
            raw_visible=raw_visible,
            bbox_norm=bbox,
            center_norm=center_norm,
            bearing_ccw_deg=bearing_deg,
            elev_up_deg=elev_deg,
            box_w_frac=w_frac,
            box_h_frac=h_frac,
            box_area_frac=area_frac,
            first_token=first_tok,
            logp_box=logp_box,
            logp_refuse=logp_ref,
            margin=margin,
            wall_ms=wall_ms,
            prompt_ms=prompt_ms,
            predicted_ms=predicted_ms,
            predicted_n=predicted_n,
            finish_reason=finish_reason,
            raw_content=content,
        )
