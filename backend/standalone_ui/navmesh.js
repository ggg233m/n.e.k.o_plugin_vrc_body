"use strict";

const token = new URLSearchParams(location.hash.replace(/^#/, "")).get("token") ||
  sessionStorage.getItem("nekoBackendToken") || "";
if (token) sessionStorage.setItem("nekoBackendToken", token);
const headers = token ? {"X-Neko-Backend-Token": token} : {};
const $ = (id) => document.getElementById(id);
const num = (v, d = 2) => Number.isFinite(Number(v)) ? Number(v).toFixed(d) : "—";

let meta = null, view = null, pending = null, lastPng = null, gridVersion = null, pollBusy = false, las2RestartBusy = false, las2AotiBuildBusy = false, ardyToggleBusy = false, recoverBusy = false;
let lastStereoBackend = null, lastArdyStatus = null;
let semData = {entities: [], frontiers: [], active_landmark: null}, semRev = -1, semInitChecked = false, navRunning = false;
const SEM_COLORS = {hazard_zone: "#f54137", soft_ground: "#6baf73", mirror: "#28dcf5",
  portal: "#d75feb", doorway: "#6ee137", furniture: "#ffa523", prop: "#37e6e1", decor: "#5a9bfa"};
const SEM_OV_RE = /\b(ceiling|overhead|string light|fairy light|icicle|chandelier|pendant|palm frond|canopy|rafter|skylight|hanging)\b/i;
const SEM_FAKE_FLOOR_RE = /\b(dark floor|recessed floor|floor zone)\b/i;
function isSemOverhead(e) {
  if (typeof e.is_overhead === "boolean") return e.is_overhead;
  // 兼容未重启的老后端：按 corners_8 相对相机高度与标签做兜底判定
  const c8 = e.corners_8_map_world;
  const zmin = Array.isArray(c8) && c8.length ? Math.min(...c8.map((p) => Number(p[2]) || 0)) : -1;
  const lbl = String(e.label || "");
  if (zmin >= 0.45 && (e.fit_mode !== "wall_plane" || SEM_OV_RE.test(lbl))) return true;
  if (zmin >= 0.05 && SEM_OV_RE.test(lbl)) return true;
  return false;
}
function semVisible(e) {
  if (e.hazard_level === "hard" && SEM_FAKE_FLOOR_RE.test(String(e.label || ""))) return false;
  const showOv = $("showOverhead") && $("showOverhead").checked;
  if (!showOv && isSemOverhead(e)) return false;
  return true;
}
function semColor(e) {
  if (e.hazard_level === "hard") return SEM_COLORS.hazard_zone;
  if (e.hazard_level === "soft") return SEM_COLORS.soft_ground;
  return SEM_COLORS[e.category] || SEM_COLORS.furniture;
}
function worldToPx(x, y) {
  const s = meta.world_scale, res = meta.resolution_track_m, o = meta.origin_xy_track_m;
  const cf = (x / s - o[0]) / res;
  const rf = meta.rows - (y / s - o[1]) / res;
  return [view.ox + cf * view.k, view.oy + rf * view.k];
}
const img = new Image();
img.onload = () => draw();

async function api(path, timeoutMs = 4000) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(path, {headers, cache: "no-store", signal: ctl.signal});
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    return r.json();
  } catch (e) {
    // AbortError 的原话是 "signal is aborted without reason"，直接甩出去没人看得懂
    if (e && e.name === "AbortError") throw new Error(`超时（${Math.round(timeoutMs / 1000)} s 没响应）`);
    throw e;
  } finally { clearTimeout(timer); }
}

async function command(path, body = {}) {
  const r = await fetch(path, {method: "POST", cache: "no-store",
    headers: {...headers, "Content-Type": "application/json"}, body: JSON.stringify(body)});
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

async function act(label, path, body) {
  $("msg").textContent = `${label}…`;
  try {
    const res = await command(path, body);
    const ok = res.ok !== false && res.accepted !== false;
    $("msg").textContent = `${label}：${ok ? "成功" : "被拒"}${res.reason ? " · " + res.reason : ""}`;
    return res;
  } catch (e) {
    $("msg").textContent = `${label}失败：${e.message}`;
    return null;
  } finally { poll(); }
}

// 像素（格）↔ 导航系世界米；和 NavGrid.to_world / to_cell 同一套公式。
function cellToWorld(r, c) {
  const s = meta.world_scale, res = meta.resolution_track_m, o = meta.origin_xy_track_m;
  return [(o[0] + (c + 0.5) * res) * s, (o[1] + (meta.rows - 1 - r + 0.5) * res) * s];
}
function worldToCell(x, y) {
  const s = meta.world_scale, res = meta.resolution_track_m, o = meta.origin_xy_track_m;
  return [meta.rows - 1 - Math.floor((y / s - o[1]) / res), Math.floor((x / s - o[0]) / res)];
}

function draw() {
  const cv = $("grid"), ctx = cv.getContext("2d");
  ctx.fillStyle = "#080b10";
  ctx.fillRect(0, 0, cv.width, cv.height);
  if (!meta || !img.complete || !img.naturalWidth) {
    view = null;
    ctx.fillStyle = "#8b949e"; ctx.font = "14px sans-serif";
    ctx.fillText("还没有栅格", 20, 30);
    return;
  }
  const k = Math.min(cv.width / meta.cols, cv.height / meta.rows);
  const ox = (cv.width - meta.cols * k) / 2, oy = (cv.height - meta.rows * k) / 2;
  view = {k, ox, oy};
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, ox, oy, meta.cols * k, meta.rows * k);
  // 在线增量 3D 语义 OBB 矢量叠加（纯前端绘制，不改动 _GRID_LAYERS）
  if ((!$("showSemantic") || $("showSemantic").checked) && semData.entities && semData.entities.length) {
    const ord = {floor_patch: 0, wall_plane: 1, solid_obb: 2};
    const visEnts = semData.entities.filter(semVisible);
    const sorted = [...visEnts].sort((a, b) => (ord[a.fit_mode] ?? 2) - (ord[b.fit_mode] ?? 2));
    for (const e of sorted) {
      const fp = e.footprint_map_world;
      if (!Array.isArray(fp) || fp.length < 3) continue;
      const col = semColor(e);
      const isSoft = e.hazard_level === "soft";
      const isDecor = e.category === "decor";
      const isOv = isSemOverhead(e);
      ctx.save();
      ctx.beginPath();
      fp.forEach(([wx, wy], i) => {
        const [px0, py0] = worldToPx(wx, wy);
        if (i === 0) ctx.moveTo(px0, py0); else ctx.lineTo(px0, py0);
      });
      ctx.closePath();
      ctx.globalAlpha = isOv ? 0.10 : (isSoft ? 0.16 : (isDecor ? 0.14 : 0.34));
      ctx.fillStyle = col;
      ctx.fill();
      ctx.globalAlpha = isOv ? 0.45 : (isSoft || isDecor ? 0.72 : 0.95);
      ctx.strokeStyle = col;
      ctx.lineWidth = (isOv || isSoft || isDecor) ? 1 : 2;
      if (isOv) ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();
    }
    // 标签单独一趟绘制，按多视角帧数与尺寸优先，且在 k >= 0.8（大地图）时依然显示
    if (k >= 0.8) {
      const placed = [];
      const lblSorted = [...visEnts].sort((a, b) => {
        const dk = ((b.kf_ids && b.kf_ids.length) || 0) - ((a.kf_ids && a.kf_ids.length) || 0);
        if (dk !== 0) return dk;
        const da = (a.size_lwh ? a.size_lwh[0] * a.size_lwh[1] : 0);
        const db = (b.size_lwh ? b.size_lwh[0] * b.size_lwh[1] : 0);
        return db - da;
      });
      for (const e of lblSorted) {
        if (!e.center_map_world || !e.label) continue;
        const [cx0, cy0] = worldToPx(e.center_map_world[0], e.center_map_world[1]);
        const overlap = placed.some(([px1, py1]) => Math.abs(px1 - cx0) < 58 && Math.abs(py1 - cy0) < 13);
        if (overlap) continue;
        placed.push([cx0, cy0]);
        const txt = ((e.kf_ids && e.kf_ids.length >= 2) ? `${e.label} ×${e.kf_ids.length}` : e.label).slice(0, 26);
        ctx.font = "11px sans-serif";
        const tw = ctx.measureText(txt).width;
        ctx.fillStyle = "rgba(8,11,16,0.78)";
        ctx.fillRect(cx0 - tw / 2 - 2, cy0 - 11, tw + 4, 13);
        ctx.fillStyle = semColor(e);
        ctx.fillText(txt, cx0 - tw / 2, cy0 - 1);
      }
    }
    const act = semData.active_landmark;
    if (act && act.view_xy_world && act.entity_xy_world) {
      const [vx0, vy0] = worldToPx(act.view_xy_world[0], act.view_xy_world[1]);
      const [ex0, ey0] = worldToPx(act.entity_xy_world[0], act.entity_xy_world[1]);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#37e6e1";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(vx0, vy0); ctx.lineTo(ex0, ey0); ctx.stroke();
      ctx.restore();
    }
  }
  // 1 m 刻度尺
  const cellM = meta.resolution_track_m * meta.world_scale, px = k / cellM;
  ctx.strokeStyle = "#8b949e"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(12, cv.height - 14); ctx.lineTo(12 + px, cv.height - 14); ctx.stroke();
  ctx.fillStyle = "#8b949e"; ctx.font = "12px sans-serif"; ctx.fillText("1 m", 16 + px, cv.height - 10);
  if (pending) {
    const [r, c] = worldToCell(pending[0], pending[1]);
    const x = ox + (c + 0.5) * k, y = oy + (r + 0.5) * k;
    ctx.strokeStyle = "#f85149"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.moveTo(x - 13, y); ctx.lineTo(x + 13, y); ctx.moveTo(x, y - 13); ctx.lineTo(x, y + 13); ctx.stroke();
  }
}

$("grid").addEventListener("click", (ev) => {
  if (!meta || !view) return;
  const cv = $("grid"), rect = cv.getBoundingClientRect();
  const px = (ev.clientX - rect.left) * cv.width / rect.width;
  const py = (ev.clientY - rect.top) * cv.height / rect.height;
  const c = Math.floor((px - view.ox) / view.k), r = Math.floor((py - view.oy) / view.k);
  if (r < 0 || c < 0 || r >= meta.rows || c >= meta.cols) return;
  pending = cellToWorld(r, c);
  $("clickInfo").textContent = `待确认目标 x ${num(pending[0])} / y ${num(pending[1])} m（后端会检查是否可走、是否连通）`;
  $("gotoConfirm").disabled = false; $("gotoClear").disabled = false;
  draw();
});
$("gotoConfirm").onclick = async () => {
  if (!pending) return;
  const [x, y] = pending;
  const res = await act("前往", "/worldmodel/navmesh/goto", {x, y});
  if (res && res.ok !== false) { pending = null; $("gotoConfirm").disabled = true; $("gotoClear").disabled = true; }
};
$("gotoClear").onclick = () => {
  pending = null; $("gotoConfirm").disabled = true; $("gotoClear").disabled = true;
  $("clickInfo").textContent = "点击栅格选择目标。"; draw();
};
$("start").onclick = () => act("启动", "/worldmodel/navmesh/start",
  {record: $("record").checked, record_images: $("record").checked && $("recordImages").checked,
   semantic: $("semantic") ? $("semantic").checked : undefined});
$("record").onchange = () => { $("recordImages").disabled = !$("record").checked; };
let dashboardChangeBusy = false;
$("autoCloseDashboard").onchange = async () => {
  const box = $("autoCloseDashboard");
  const enabled = box.checked;
  dashboardChangeBusy = box.disabled = true;
  try {
    await command("/worldmodel/navmesh/dashboard/auto-close", {enabled});
    $("msg").textContent = enabled ? "已启用自动关闭仪表盘，后端重启后失效。" : "已停用自动关闭仪表盘。";
  } catch (e) {
    box.checked = !enabled;
    $("msg").textContent = `设置自动关闭仪表盘失败：${e.message}`;
  } finally {
    dashboardChangeBusy = false;
    poll();
  }
};
$("stop").onclick = () => act("停止", "/worldmodel/navmesh/stop");
$("explore").onclick = () => act("探索", "/worldmodel/navmesh/explore");
$("cancel").onclick = () => act("取消目标", "/worldmodel/navmesh/cancel");
if ($("relocTracking")) {
  $("relocTracking").onclick = async () => {
    if (recoverBusy) return;
    recoverBusy = true;
    $("relocTracking").disabled = true;
    try {
      const res = await act("重新重定位", "/worldmodel/navmesh/recover", {mode: "relocalize", reason: "navmesh_ui_reloc"});
      if (res && res.ok !== false) {
        $("msg").textContent = "已重新开始 14 秒原地扫视视觉重定位（若已在未建图区域，请点「恢复追踪（重开段）」）。";
      }
    } finally {
      recoverBusy = false;
      poll();
    }
  };
}
if ($("recoverTracking")) {
  $("recoverTracking").onclick = async () => {
    if (recoverBusy) return;
    recoverBusy = true;
    $("recoverTracking").disabled = true;
    try {
      const res = await act("恢复追踪（重开段）", "/worldmodel/navmesh/recover", {mode: "restart_session", reason: "navmesh_ui_restart"});
      if (res && res.ok !== false) {
        $("msg").textContent = "正在归档旧会话并在当前安全位置重建定位段，请稍候 1~2 秒恢复追踪。";
      }
    } finally {
      recoverBusy = false;
      poll();
    }
  };
}
if ($("relaunchLas2")) {
  $("relaunchLas2").onclick = async () => {
    if (las2RestartBusy) return;
    las2RestartBusy = true;
    $("relaunchLas2").disabled = true;
    try {
      const res = await act("重新拉起 LAS2", "/worldmodel/navmesh/las2/restart", {});
      if (res && res.ok !== false) {
        if (res.already_starting) {
          $("msg").textContent = "LAS2 正在拉起/预热中，请稍候查看进度。";
        } else {
          $("msg").textContent = res.relaunching
            ? "已触发后台重新拉起 LAS2：编译期间暂由 SGBM 兜底，就绪后自动切回 LAS2。"
            : "已触发后台重新拉起 LAS2（载入与编译需数十秒，可在「双目后端 / 预热」行查看进度）。";
        }
      }
    } finally {
      las2RestartBusy = false;
      poll();
    }
  };
}
if ($("buildLas2Aoti")) {
  $("buildLas2Aoti").onclick = async () => {
    if (las2AotiBuildBusy) return;
    const aoti = lastStereoBackend && lastStereoBackend.aoti;
    const isRebuild = Boolean(aoti && aoti.ready);
    if (isRebuild && !window.confirm("当前分辨率的 AOTInductor .pt2 加速包已存在，重新编译约需 10 分钟并占用较高 CPU，确定重编吗？")) {
      return;
    }
    las2AotiBuildBusy = true;
    $("buildLas2Aoti").disabled = true;
    try {
      const res = await act(isRebuild ? "重编 LAS2 加速包" : "编译 LAS2 加速包", "/worldmodel/navmesh/las2/aoti/build", {force: isRebuild});
      if (res && res.ok !== false) {
        if (res.already_building) {
          $("msg").textContent = "LAS2 AOTInductor 加速包正在后台编译中，请稍候查看进度。";
        } else if (res.already_ready) {
          $("msg").textContent = "当前分辨率的 AOTI 加速包已就绪；重启后端或点「重新拉起 LAS2」即可生效。";
        } else {
          $("msg").textContent = "已启动后台低优先级编译 LAS2 AOTI 加速包（约需 10 分钟，不中断当前导航；完成后点「重新拉起 LAS2」或下次启动自动生效）。";
        }
      }
    } finally {
      las2AotiBuildBusy = false;
      poll();
    }
  };
}
$("arm").onclick = () => act("武装", "/autonomy/arm", {ttl_s: 1800});
$("disarm").onclick = () => act("解除武装", "/autonomy/disarm", {reason: "navmesh_ui_disarm"});
$("estop").onclick = async () => {
  await act("急停：取消目标", "/worldmodel/navmesh/cancel");
  await act("急停：停止自主", "/autonomy/stop", {reason: "navmesh_ui_estop"});
};
if ($("toggleArdy")) {
  $("toggleArdy").onclick = async () => {
    if (ardyToggleBusy) return;
    const nextEnabled = !(lastArdyStatus && lastArdyStatus.enabled);
    ardyToggleBusy = true;
    $("toggleArdy").disabled = true;
    try {
      await act(nextEnabled ? "启用 ARDY" : "关闭 ARDY", "/ardy/mode", {enabled: nextEnabled});
    } finally {
      ardyToggleBusy = false;
      if ($("toggleArdy")) $("toggleArdy").disabled = false;
    }
  };
}

function flag(el, text, cls) { el.textContent = text; el.className = `flag ${cls}`; }

// 双目后端 + LAS2 启动预热（`stereo_backend_status`）。预热跑完前开会话，首帧会在适配器锁上等它。
const WARM_LABEL = {idle: "未预热", loading: "载入模型", compiling: "预热编译中", ready: "已就绪",
                    eager: "已就绪（未编译，较慢）", failed: "载入失败"};
const AOTI_STAGE_LABEL = {env: "准备工具链", loading: "载入权重", exporting: "导出计算图",
                          compiling: "编译打包", verifying: "精度校验", done: "完成"};
function aotiSuffix(sb) {
  const mode = sb.accel_mode || (sb.worker && sb.worker.accel_mode) || (sb.prewarm && sb.prewarm.accel_mode);
  const aoti = sb.aoti;
  const parts = [];
  if (mode === "aoti") parts.push("AOTI");
  if (aoti && aoti.state === "building") {
    const stg = AOTI_STAGE_LABEL[aoti.stage] || aoti.stage || "编译中";
    const et = aoti.elapsed_s == null ? "" : ` ${Math.round(aoti.elapsed_s)} s`;
    parts.push(`编包中:${stg}${et}`);
  } else if (aoti && aoti.state === "failed" && aoti.error) {
    parts.push(`编包失败:${aoti.error}`);
  } else if (aoti && aoti.ready && mode !== "aoti") {
    parts.push("AOTI包已就绪");
  }
  return parts.length ? ` · ${parts.join(" · ")}` : "";
}
function stereoBackendText(sb) {
  if (!sb || !sb.configured) return {text: "—", cls: "warn"};
  const active = sb.active ? ` · 当前 ${sb.active}` : "";
  const w = sb.prewarm;
  if (sb.configured !== "las2" || !w) return {text: `${sb.configured}${active}`, cls: "ok"};
  const t = w.elapsed_s == null ? "" : ` ${Math.round(w.elapsed_s)} s`;
  const err = w.error ? ` · ${w.error}` : "";
  const aoti = aotiSuffix(sb);
  if (sb.relaunching) {
    return {text: `las2 · 重拉中（${WARM_LABEL[w.state] || w.state}${t}）${active}${aoti}`, cls: "warn"};
  }
  if (sb.degraded) {
    return {text: `las2 · 已降级${active}${err}${aoti}`, cls: "bad"};
  }
  if (sb.active === "las2" && sb.alive === false) {
    return {text: `las2 · 子进程已退出${sb.compile_error ? " · " + sb.compile_error : ""}${aoti}`, cls: "bad"};
  }
  if ((w.state === "ready" || w.state === "eager") && sb.can_relaunch && sb.worker == null && sb.active !== "las2") {
    return {text: `las2 · 子进程未运行${active}（可重新拉起）${aoti}`, cls: "bad"};
  }
  const cls = w.state === "ready" ? "ok" : (w.state === "failed" || w.state === "eager") ? "bad" : "warn";
  return {text: `las2 · ${WARM_LABEL[w.state] || w.state}${t}${active}${aoti}${err}`, cls};
}

function render(s, auto, ardy) {
  const running = !!s.running;
  navRunning = running;
  lastArdyStatus = ardy || null;
  if ($("ardyState")) {
    if (!ardy) {
      flag($("ardyState"), "未读取", "warn");
    } else if (!ardy.enabled) {
      flag($("ardyState"), ardy.service_ready ? "已关闭（服务在线）" : "已关闭", "warn");
    } else if (ardy.service_ready) {
      const promptSuffix = ardy.active_prompt ? ` · ${ardy.active_prompt}` : "";
      flag($("ardyState"), `运行中（${ardy.state || "active"}）${promptSuffix}`, "ok");
    } else {
      flag($("ardyState"), `已启用 · 等待服务${ardy.last_error ? " · " + ardy.last_error : ""}`, "warn");
    }
  }
  if ($("toggleArdy")) {
    const enabled = Boolean(ardy && ardy.enabled);
    $("toggleArdy").textContent = enabled ? "关闭 ARDY" : "启用 ARDY";
    $("toggleArdy").classList.toggle("primary", !enabled);
    $("toggleArdy").disabled = ardyToggleBusy;
  }
  // 仪表盘遮挡双目画面时只暂停建图，会话仍在运行，启动和停止按钮仍跟随 running。
  const dashboardPaused = running && s.dashboard_visible === true;
  const stateLabel = dashboardPaused ? "建图已暂停" : running ? "运行中" : "未运行";
  // 轮询时避免读屏软件重复播报同一状态。
  if ($("state").textContent !== stateLabel) $("state").textContent = stateLabel;
  $("state").className = dashboardPaused ? "state paused" : running ? "state running" : "state stopped";
  const close = s.dashboard_auto_close;
  if (!dashboardChangeBusy) {
    $("autoCloseDashboard").checked = !!close?.enabled;
    $("autoCloseDashboard").disabled = !close;
    $("autoCloseDashboard").parentElement.title = close
      ? "只在建图期间生效，每次打开尝试一次。后端重启后默认关闭此选项。"
      : "当前后端尚不支持此选项，请重启后端加载新版。";
  }
  const action = !dashboardPaused || !close?.enabled ? ""
    : close.state === "failed" ? "自动关闭未成功，请手动关闭。"
    : close.state === "closing" ? "正在尝试自动关闭。"
    : "持续显示 2 秒后将尝试自动关闭。";
  if ($("dashboardAction").textContent !== action) $("dashboardAction").textContent = action;
  $("dashboardHint").hidden = !dashboardPaused;
  $("start").disabled = running; $("stop").disabled = !running; $("explore").disabled = !running;
  $("record").disabled = running;
  $("recordImages").disabled = running || !$("record").checked;
  if ($("semantic")) {
    if (!semInitChecked && s.semantic && typeof s.semantic.enabled === "boolean") {
      $("semantic").checked = !!s.semantic.enabled;
      semInitChecked = true;
    }
    $("semantic").disabled = running;
  }
  const rec = s.recording;
  $("recInfo").textContent = rec ? `录制：${rec.keyframes} 关键帧${rec.images ? "（含原图）" : ""} · ${rec.mb} MB${rec.stopped ? " · " + rec.stopped : ""} · ${rec.dir}` : "";
  $("mode").textContent = s.mode || "—";
  const p = s.pose;
  $("pose").textContent = p ? `x ${num(p.xy_m[0])}  y ${num(p.xy_m[1])}  θ ${num(p.theta_rad * 180 / Math.PI, 0)}°  σ ${num(p.sigma_m)}` : "—";
  const resp = s.respawn || null;
  const poseReason = s.pose_reason || (resp && resp.state === "failed" ? "respawn_reloc_failed" : (resp && resp.state === "relocalizing" ? "respawn_relocalizing" : null));
  const trackingLost = Boolean(running && (s.pose_state !== "localized" || poseReason === "respawn_reloc_failed" || poseReason === "respawn_relocalizing"));
  if (s.recovering) {
    flag($("poseState"), "正在恢复追踪（重开定位段）…", "warn");
  } else if (poseReason === "respawn_reloc_failed") {
    const probes = resp && resp.probes != null ? ` · 已试 ${resp.probes} 次` : "";
    const why = resp && resp.last_reason ? `（${resp.last_reason}）` : "";
    flag($("poseState"), `丢追（重定位失败${probes}${why}）`, "bad");
  } else if (poseReason === "respawn_relocalizing") {
    const probes = resp && resp.probes != null ? ` · 已试 ${resp.probes} 次` : "";
    flag($("poseState"), `重定位中（原地扫视${probes}）`, "warn");
  } else if (s.pose_state === "localized") {
    const yawOff = Number(s.map_yaw_offset_deg || 0);
    const offNote = Math.abs(yawOff) >= 0.5 ? ` · 偏航对齐 ${yawOff > 0 ? "+" : ""}${num(yawOff, 1)}°` : "";
    flag($("poseState"), `localized${offNote}`, "ok");
  } else {
    flag($("poseState"), poseReason ? `${s.pose_state || "unknown"}（${poseReason}）` : (s.pose_state || "—"), running ? "warn" : "ok");
  }
  const relocBtn = $("relocTracking");
  if (relocBtn) {
    const showReloc = Boolean(running && (poseReason === "respawn_reloc_failed" || poseReason === "respawn_relocalizing"));
    relocBtn.style.display = showReloc ? "" : "none";
    relocBtn.disabled = Boolean(recoverBusy || s.recovering || poseReason === "respawn_relocalizing");
  }
  const recBtn = $("recoverTracking");
  if (recBtn) {
    recBtn.style.display = (trackingLost || s.recovering) ? "" : "none";
    recBtn.disabled = Boolean(recoverBusy || s.recovering);
    recBtn.classList.toggle("primary", Boolean(trackingLost && !s.recovering));
  }
  $("goal").textContent = s.goal_xy_m ? `${num(s.goal_xy_m[0])}, ${num(s.goal_xy_m[1])}` : "—";
  $("odo").textContent = `${num(s.odometry_distance_m, 1)} m / ${s.osc_samples ?? 0}`;
  // 静默封顶：VelocityX/Z 无心跳，丢包丢掉"停下"那个 0 包时，最后一个速度不能被永远积分。
  // 丢弃量不为 0 = 现场真的撞上了这个洞（不是误差条，是没算进去的那段）。
  const ho = s.odometry_holdout || {};
  const hoText = ho.last_sample_age_s == null ? "—" : `${num(ho.last_sample_age_s, 1)} s`;
  const odoHoldStr = `${hoText} / ${num(ho.dropped_m, 1)} m · 最长合法空档 ${num(ho.max_legit_gap_s, 2)} s`;
  flag($("odoHold"), odoHoldStr, (ho.dropped_m || 0) > 0.5
    || (ho.max_legit_gap_s || 0) > (ho.zoh_max_s || 2.5) ? "bad" : "ok");
  const sen = s.sensors;
  $("sensors").textContent = sen && sen.size ? `${sen.size[0]}×${sen.size[1]} fx ${num(sen.fx, 1)} 基线 ${num(sen.baseline_m, 3)}` : "未打开";
  lastStereoBackend = s.stereo_backend || null;
  const sbv = stereoBackendText(s.stereo_backend);
  flag($("stereoBackend"), sbv.text, sbv.cls);
  const lasBtn = $("relaunchLas2");
  if (lasBtn) {
    const sb = s.stereo_backend || {};
    const canRelaunch = sb.configured === "las2" && sb.can_relaunch !== false;
    lasBtn.style.display = canRelaunch ? "" : "none";
    if (canRelaunch) {
      const ws = sb.prewarm && sb.prewarm.state;
      const starting = Boolean(las2RestartBusy || ws === "loading" || ws === "compiling");
      const needRecovery = Boolean(sb.degraded || sb.alive === false || ws === "failed" ||
        ((ws === "ready" || ws === "eager") && sb.worker == null && sb.active !== "las2"));
      lasBtn.disabled = starting;
      lasBtn.textContent = starting ? "LAS2 拉起中…" : "重新拉起 LAS2";
      lasBtn.classList.toggle("primary", !starting && needRecovery);
    }
  }
  const aotiBtn = $("buildLas2Aoti");
  if (aotiBtn) {
    const sb = s.stereo_backend || {};
    const aoti = sb.aoti;
    const show = Boolean(sb.configured === "las2" && sb.can_relaunch !== false && aoti);
    aotiBtn.style.display = show ? "" : "none";
    if (show) {
      const building = Boolean(las2AotiBuildBusy || aoti.state === "building");
      const canBuild = aoti.can_build !== false;
      aotiBtn.disabled = building || !canBuild;
      if (building) {
        const et = aoti.elapsed_s == null ? "" : ` ${Math.round(aoti.elapsed_s)}s`;
        aotiBtn.textContent = `编包中${et}…`;
      } else {
        aotiBtn.textContent = aoti.ready ? "重编加速包" : "编译加速包";
      }
      if (!canBuild && aoti.toolchain_available === false) {
        const missing = Array.isArray(aoti.toolchain_missing) ? aoti.toolchain_missing.join("、") : "";
        aotiBtn.title = `无法编译 AOTInductor .pt2 加速包，缺少：${missing || "编译工具链"}（不编包也能正常运行）`;
      } else if (aoti.ready) {
        aotiBtn.title = `当前尺寸已有 .pt2（${aoti.size_mb ?? "?"} MB，mae ${aoti.mae ?? "—"}）；点击可重编（约 10 分钟，后台低优先级）`;
      } else {
        aotiBtn.title = "按当前分辨率在后台低优先级编译 AOTInductor .pt2 加速包（约需 10 分钟，不中断当前会话；完成后重启或点重新拉起生效）";
      }
    }
  }
  $("stereo").textContent = `${s.stereo_ms == null ? "—" : num(s.stereo_ms, 0) + " ms"} / ${s.stereo_age_s == null ? "—" : num(s.stereo_age_s, 1) + " s"}`;
  $("kf").textContent = `${s.keyframes ?? 0} / ${s.map_updates ?? 0}`;
  // 建图耗时：总数 + 最贵的那一段。29551 ms 这种量级光看总数不知道卡在哪，
  // 分段来自 nav_mapping.NavSession.compute 的 _timing 打点。
  (() => {
    const total = s.map_update_ms;
    if (total == null) { $("mapMs").textContent = "—"; return; }
    const seg = s.map_segments_ms || {};
    const top = Object.entries(seg).sort((a, b) => b[1] - a[1])[0];
    $("mapMs").textContent = top
      ? `${num(total, 0)} ms（${top[0]} ${num(top[1], 0)}）`
      : `${num(total, 0)} ms`;
    $("mapMs").title = Object.entries(seg).map(([k, v]) => `${k}: ${num(v, 1)} ms`).join("\n");
  })();
  // 两个口径都显示：世界米（对外契约，可与房间里那把实物尺直接比）与追踪米（mapper 内部量，
  // 就是事件日志里那个 1.7x）。只给一个数会让人把追踪米当世界米读——C9 的六个 cam_h 值就是这么来的。
  $("camH").textContent = s.camera_height_m == null ? "—"
    : `${num(s.camera_height_m)} m / ${num(s.camera_height_track_m)} m`;
  const lc = s.loop_closure;
  // 回环健康度：距上次回环多少关键帧 / 多少 OSC 路程。长期单涨 = 回环静默（尾部 0 回环）的现场证据。
  $("loops").textContent = lc
    ? `${lc.loops} / ${lc.loops_downweighted} / ${num(lc.correction_m)} m · 距上次回环 ${lc.kf_since_last_loop ?? "—"} 帧 / ${lc.path_since_last_loop_m ?? "—"} m`
    : "关闭";
  const yc = (lc && lc.yaw_checks) || [];
  const jumps = s.hmd_yaw_jumps || [];
  const lastYaw = yc.slice(-4).map(c => `${c.accepted ? "" : "✗"}${num(c.yaw_err_deg, 0)}°`).join(" ");
  flag($("yawDiag"), `${lastYaw || "—"} / ${jumps.length ? jumps.slice(-2).map(j => (j.neutral ? "外部中立帧 " : "") + num(j.delta_deg, 0) + "°").join(" ") : "无"}`,
       jumps.length ? "bad" : "ok");
  // 跨会话检索 + 会话末采纳（P0）：索引里几个会话 / 确认了几条约束；采纳是**会话末**才跑的，
  // 所以运行中显示"采纳中/未跑"是正常的，不是故障（别把它写成 ✗）。
  const xs = s.xsession || {};
  const mem = s.memory || {};
  const al = s.xsession_align || {};
  // 会话末做两件事：逐对采纳（本场挂到看见最多的旧会话）→ 世界树（收别的会话之间的桥）。
  // 并树的结果单独说，因为 0 采纳很常见（"已经在系里"）而 1 次采纳往往就是解开缺口的那一下。
  const wt = al.world_tree || null;
  const wtText = wt && wt.ok
    ? ` · 并树 ${wt.aligned ? "+" + wt.aligned : "无"}` +
      (wt.refused ? `（拒 ${wt.refused}）` : "")
    : (wt && wt.reason ? ` · 并树失败 ${wt.reason}` : "");
  const alText = al.state === "running" ? "采纳中"
    : al.state === "pending" ? "采纳未跑（会话末才跑）"
      : (al.ok === true ? `采纳✓${al.old_sid ? " → " + al.old_sid : ""}`
         : `采纳✗ ${al.reason || al.state || ""}`) + wtText;
  // 未启用时的 reason 是内部码（world_unknown / memory_not_configured…）。直接甩码等于没说：
  // world_unknown 是要**去设世界身份**，memory_not_configured 是**没配记忆存储**，两者动作不同。
  const XS_REASON = [["world_unknown", "未设世界身份"], ["memory_not_configured", "记忆未配置"],
                     ["disabled", "已关闭"], ["vocab_missing", "词汇树缺失"],
                     ["memory_error", "记忆出错"], ["init_error", "初始化失败"],
                     ["loading", "索引装载中"], ["no_sessions", "世界里还没有可索引的会话"]];
  const xsWhy = (why) => {
    const w = String(why || "");
    const hit = XS_REASON.find(([k]) => w.startsWith(k));
    return hit ? hit[1] : (w || "未启用");
  };
  const xsHead = xs.active === false ? xsWhy(xs.reason)
    : `${mem.world_key || "—"} · ${xs.sessions ?? 0} 会话 · 确认 ${xs.confirmed ?? 0} · 验证 ${xs.verified ?? 0}`;
  // 「确认 N」只说总量，"重识别到底认出谁了"看不出来（2026-10-06 实况：用户走了整张图、
  // 确认 44 条含 18 条对上一场，却以为没识别）。这里把最近的确认按旧会话聚合出来：
  // 认出谁 + 平均位移 —— 位移小就说明"确实认出了同一个地方"。
  const recentCons = xs.recent || [];
  const byOld = {};
  for (const c of recentCons) {
    const k = String(c.old_sid || "?").slice(-6);
    (byOld[k] = byOld[k] || []).push(Number(c.offset_m) || 0);
  }
  const recentText = Object.keys(byOld).length
    ? " · 最近认出 " + Object.entries(byOld)
        .sort((a, b) => b[1].length - a[1].length).slice(0, 3)
        .map(([k, offs]) => `${k}×${offs.length}（位移 ${num(offs.reduce((s, v) => s + v, 0) / offs.length)} m）`)
        .join(" ")
    : "";
  // world_unknown：会话根本没进任何世界分区 ⇒ 下面"世界先验"必然也是零注入，两行要一起读。
  flag($("xsession"), `${xsHead}${recentText} · ${alText}`,
    (xs.errors || 0) > 0 ? "bad" : (xs.active === false ? "warn" : "ok"));
  // 世界先验注入（P0.3b）：ok 后面那串才是"真的补进去了几格"；被拒时的 state 是**闸门**报的
  // 原因，所以数字（核心条数/残差/核心跨度/前后半差异）一律要显示出来 —— 只说一个
  // gauge_inlier_frac 等于没说，现场没法判断是位姿漂了还是阈值太紧（判据全在核心上，见
  // backend/nav_prior.PriorConfig）。
  const pr = s.prior || {};
  const ap = pr.applied || {};
  const gp = pr.gauge || {};
  const sp = pr.split || {};
  const co = pr.core || {};
  // 核心跨度：核心横跨"命中区间"的里程占比（判据：≥ min_core_span_frac 才算全段成立）。
  const spanText = co.span_frac == null ? "" : ` · 核心跨度 ${num(co.span_frac * 100, 0)}%`;
  const gaugeText = gp.n == null ? "" :
    ` ｜ 核心 ${co.n == null ? gp.n_inlier : co.n}/${gp.n} · 残差中位 ${num(gp.pos_med_m)} m / ${num(gp.rot_med_deg, 1)}°` +
    spanText +
    (sp.m == null ? "" : ` · 前后半 ${num(sp.m)} m / ${num(sp.yaw_deg, 1)}°`);
  // `ok_tiles` = 全局一个刚体对不上整张图、降级成**按片注入**（只有过闸的那几片画进来）。
  // 文案必须说清是分片，否则"补了多少格"会被当成整张图都对上了。
  const tl = pr.tiles || {};
  const tileText = pr.state === "ok_tiles"
    ? `分片 ${tl.ok ?? 0}/${tl.n ?? 0} 片过闸 · ` : "";
  const priorOk = pr.state === "ok" || pr.state === "ok_tiles";
  // inject_free=false（默认）：free 被剥掉、只注障碍 —— 文案要能看出"free 没注"是有意为之。
  const freeText = (pr.free_dropped ?? 0) > 0
    ? `只注障碍 ${ap.applied_occ ?? 0}${ap.blocked_walked ? " · 挡走廊 " + ap.blocked_walked : ""}（free 已扣 ${pr.free_dropped}）`
    : `补 free ${ap.applied_free ?? 0} / 障碍 ${ap.applied_occ ?? 0}${ap.blocked_walked ? " · 挡走廊 " + ap.blocked_walked : ""}`;
  flag($("prior"), pr.enabled === false ? "已关闭 · " + (pr.state || "—")
    : (priorOk
        ? tileText + freeText + gaugeText
        : `${PRIOR_WHY[pr.state] || pr.state || "—"}${gaugeText}`),
    priorOk ? "ok" : (pr.enabled === false || PRIOR_SOFT.includes(pr.state) ? "warn" : "bad"));
  const sem = s.semantic || {};
  if ($("semanticState")) {
    if (!sem.enabled && !sem.entities) {
      const why = sem.reason === "missing_vlm_api_key" ? "缺少 VLM API Key（检查 .env）"
        : (sem.reason === "disabled" ? "已关闭（启动前勾选启用）" : (sem.reason || "未启用"));
      flag($("semanticState"), why, sem.reason === "missing_vlm_api_key" ? "bad" : "warn");
    } else if (sem.reason === "missing_vlm_api_key") {
      flag($("semanticState"), "缺少 VLM API Key（检查 .env）", "bad");
    } else {
      const v = sem.vlm || {};
      const stateTag = sem.active ? "运行中" : "已停止（只读）";
      const cost = v.cost_rmb != null ? ` · ¥${Number(v.cost_rmb).toFixed(4)}` : "";
      const manh = sem.manhattan_deg != null ? ` · 主轴 ${sem.manhattan_deg}°` : "";
      const err = v.calls_err ? ` · 失败 ${v.calls_err}` : "";
      const act = sem.active_landmark ? ` · 前往 ${sem.active_landmark.label} (${sem.active_landmark.state})` : "";
      flag($("semanticState"),
        `${stateTag} · ${sem.entities ?? 0} 实体（融合 ${sem.multi_view_fused ?? 0}）· 在途 ${v.in_flight ?? 0} · 完成 ${v.calls_ok ?? 0}${err}${cost}${manh}${act}`,
        v.last_error ? "warn" : "ok");
      $("semanticState").title = [v.model ? `模型: ${v.model}` : "", v.last_summary ? `最近摘要: ${v.last_summary}` : "",
        v.last_error ? `最近错误: ${v.last_error}` : "", sem.saved_path ? `存档: ${sem.saved_path}` : ""].filter(Boolean).join("\n");
    }
  }
  const curRev = Number(sem.revision ?? 0);
  semData.active_landmark = sem.active_landmark || null;
  if (curRev !== semRev) { semRev = curRev; loadLandmarks(); }
  const near = s.near_obstacle || {};
  flag($("near"), near.stop ? `停（${near.points} 点）` : `无（${near.points ?? 0} 点）`, near.stop ? "bad" : "ok");
  if (auto) {
    const armed = !!auto.armed;
    flag($("autonomy"), armed ? `已武装 ${num(auto.remaining_seconds, 0)} s` : (auto.state || "未武装"), armed ? "ok" : "warn");
  } else flag($("autonomy"), "读取失败", "bad");
  flag($("block"), s.drive_block || "无", s.drive_block ? "warn" : "ok");
  const st = s.last_step || {};
  $("step").textContent = st.state ? `${st.state}${st.reason ? " · " + st.reason : ""} · 前 ${num(st.forward)} 转 ${num(st.turn_rate)}` : "—";
  const lp = s.last_plan || {};
  $("plan").textContent = Object.keys(lp).length
    ? `规划：${lp.accepted === true ? "已接受" : lp.accepted === false ? "被拒" : "—"}${lp.reason ? " · " + lp.reason : ""}${lp.length_m != null ? " · 路径 " + num(lp.length_m) + " m" : ""}${lp.frontiers != null ? " · frontier " + lp.frontiers : ""}${lp.grid && lp.grid.walkable_center_m2 != null ? " · 可走 " + num(lp.grid.walkable_center_m2, 1) + " m²" : ""}`
    : "规划：还没有";
  $("errors").textContent = (s.errors || []).map(e => typeof e === "string" ? e : JSON.stringify(e)).join("\n");
  if (s.grid_version) gridVersion = s.grid_version;
  else if (s.grid_unchanged !== true) gridVersion = null;
  if (s.grid_unchanged === true && meta && lastPng) {
    // 后端确认底图/叠加未变：保留上一帧图像与元信息，只刷新其它状态字段。
    draw();
  } else if (s.grid_unchanged === true) {
    // 缓存命中但本页没有对应的图（例如刷新或清空过）：丢弃版本，下轮强制取完整图。
    gridVersion = null;
    draw();
  } else {
    meta = s.grid_meta || null;
    const png = s.grid_png_base64 || null;
    if (!png) { lastPng = null; draw(); }
    else if (png !== lastPng) { lastPng = png; img.src = `data:image/png;base64,${png}`; }
    else draw();
    paintLegend(meta);
  }
  if (!pending) {
    $("clickInfo").textContent = meta ? "点击栅格选择目标。" : running
      ? "等待生成首张栅格。" : "还没有栅格：先点「启动」，再手动走几步生成关键帧。";
  }
}

// 底图图例：三态用离散色块，其余用色条。色条两端读后端回的 ramp.vmin/vmax
// ——后端刻意用**固定**范围（不从数据取分位），这样帧与帧之间颜色可直接比较。
const LAYER_NOTE = {
  surface: "头顶那张面的离地高。均值系统性偏高约 0.1 m，只用于肉眼找结构，不当米制。",
  bands: "四条高度带里点数最多的那条。分不出「障碍还是楼板」——那要带内高度聚类，尚未做。",
  clearance: "格中心到最近非可走格的距离（世界米）。越大越宽裕。",
  prior: "世界先验（多场会话离线下融合）投影到本场会话帧。亮色 = 先验真补进去的格（当时 live 还是 unknown），暗色 = 先验有意见但 live 已有证据、没采纳。",
  tristate: "",
};
// 先验闸门的 state → 人话。**这些是"要不要信这张先验"的判据**，只说英文码等于没说：
// `gauge_too_few` 要再走走、`gauge_unstable` 是位姿在漂（先修定位）、`no_prior` 要先去固化。
const PRIOR_WHY = {
  idle: "待首次栅格化", not_started: "待首次栅格化", disabled: "已关闭",
  no_xsession: "无跨会话（先设世界身份）", no_prior: "世界里还没有 prior/（先跑 offline_fusion.py --write-prior）",
  gauge_too_few: "约束还不够（会话早期正常）", gauge_degenerate: "约束退化，估不出 gauge",
  gauge_few_inliers: "内点太少", gauge_inlier_frac: "位姿内部不一致（核心占比不够）",
  gauge_pos_residual: "残差太大（位姿与历史对不上）", gauge_rot_residual: "朝向残差太大",
  gauge_core_local: "自洽的那几条只挤在一小段（整场撑不起一个 gauge）",
  gauge_unstable: "会话帧在漂移（前后半估的 gauge 对不上）",
  frame_mismatch: "旧会话表与先验不同坐标系", world_scale_mismatch: "世界尺度变了（换过 avatar？）",
};
// 这些不是"出错"，是"还没到时候"：画红会让人去查一个不存在的故障。
const PRIOR_SOFT = ["idle", "no_prior", "not_started", "no_xsession", "gauge_too_few", "gauge_degenerate"];

const OVERLAY = [
  ["#0078ff", "规划路径"], ["#f00", "当前位姿"], ["#0c0", "目标"],
];
// 与后端 _prior_layer 的取色逐值对应（那里是 RGB，这里是 #rrggbb）。
const PRIOR_LEGEND = [
  ["#96e196", "先验补 free"], ["#e13c3c", "先验补 障碍"],
  ["#6ea06e", "先验 free 未采纳"], ["#823232", "先验障碍 未采纳"],
];
function paintLegend(m) {
  const layer = (m && m.layer) || "tristate";
  const bar = $("rampBar"), lg = $("legend");
  if ($("layerNote")) $("layerNote").textContent = LAYER_NOTE[layer] || "";
  if (layer === "tristate") {
    bar.style.display = "none"; lg.style.display = "";
    lg.innerHTML = [["#fff", "可走中心区"], ["#aaa", "观测 free"], ["#5a5a5a", "unknown"],
                    ["#000", "障碍"]].concat(OVERLAY)
                   .map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join("");
    return;
  }
  if (layer === "prior") {
    // 先验层的底图仍是 live 三态（便于对照），再加先验那四色。
    bar.style.display = "none"; lg.style.display = "";
    lg.innerHTML = [["#fff", "可走中心区"], ["#aaa", "live free"], ["#5a5a5a", "unknown"],
                    ["#000", "live 障碍"]].concat(PRIOR_LEGEND, OVERLAY)
                   .map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join("");
    return;
  }
  const r = (m && m.ramp) || {};
  lg.style.display = "none"; bar.style.display = "";
  if (r.available === false) {
    // 先验层不可用时图上只有 live 灰阶 —— 不写清楚，现场就会得出"世界先验和三态没区别"
    // 这个错误结论（2026-10-06 实况）。这里直接说为什么没注入。
    $("rampNote").textContent = layer === "prior"
      ? (PRIOR_WHY[r.reason] || r.reason || "不可用") + " ⇒ 本图只有 live 观测"
      : "不可用：" + (r.reason || "");
    $("rampLo").textContent = $("rampHi").textContent = "—";
    return;
  }
  if (r.bands) {
    $("rampNote").innerHTML = r.bands.map(b =>
      `<span style="margin-right:10px"><i style="display:inline-block;width:10px;height:10px;` +
      `margin-right:3px;background:rgb(${b.rgb.join(",")});border:1px solid #666"></i>${b.name}</span>`
    ).join("");
    $("rampLo").textContent = (r.edges_m || []).map(v => v.toFixed(1)).join(" / ");
    $("rampHi").textContent = "m（离地高上界）";
    $("rampStrip").style.background = "#333";
    return;
  }
  $("rampStrip").style.background = "";
  $("rampLo").textContent = (r.vmin ?? 0).toFixed(1) + (r.unit || "");
  $("rampHi").textContent = (r.vmax ?? 0).toFixed(1) + (r.unit || "") +
    (r.data_max != null ? `（图上最大 ${r.data_max}）` : "");
  $("rampNote").textContent = "";
}

async function poll() {
  if (pollBusy) return;
  pollBusy = true;
  try {
    const layer = ($("layer") && $("layer").value) || "tristate";
    const [nav, auto, ardy] = await Promise.allSettled([
      api(`/worldmodel/navmesh?grid=1&layer=${encodeURIComponent(layer)}` +
        (gridVersion && meta && lastPng ? `&grid_version=${encodeURIComponent(gridVersion)}` : "")),
      api("/autonomy"),
      api("/ardy/status"),
    ]);
    if (nav.status === "fulfilled") {
      render(
        nav.value,
        auto.status === "fulfilled" ? auto.value : null,
        ardy.status === "fulfilled" ? ardy.value : null,
      );
    }
    else {
      $("state").textContent = "后端不可达";
      $("state").className = "state lost";
      $("dashboardHint").hidden = true;
      $("autoCloseDashboard").disabled = true;
      $("msg").textContent = String(nav.reason);
    }
  } finally { pollBusy = false; }
}

// ---- 世界身份（跨会话检索 / 采纳 / 世界先验 全挂在它上面）----
// 只在进页面、设完、点按钮时拉记忆分区；`sizes=0` 让后端**别扫目录算体积**（上万个文件、
// 秒级 ⇒ 会把这里的 8 s 超时打爆，2026-10-06 实况），也**不能跟着 2 Hz 的轮询打**。
async function loadWorldIdentity() {
  try {
    const mem = await api("/worldmodel/navmesh/memory?sizes=0", 8000);
    const cur = mem.current_world || {};
    const list = mem.world_list || [];
    const priors = mem.priors || {};
    const pick = $("worldPick");
    pick.replaceChildren();
    pick.append(new Option("— 已记录的世界 —", ""));
    for (const w of list) {
      const key = w.world_key || w.world_id;
      const pri = priors[w.world_id];
      // 标签以 **key** 打头：名字相同的两个分区在这里必须能区分（2026-10-06 实况：
      // `home` 与 `wrld_home` 是**两个分区**，只显示名字会让人以为选的是同一个世界）。
      const label = `${key}${w.world_name && w.world_name !== key ? `（${w.world_name}）` : ""}` +
        ` · ${w.sessions} 会话${pri ? " · 有先验" : ""}${w.active ? " · 正在写" : ""}`;
      pick.append(new Option(label, key));
    }
    if (cur.world_key) $("worldKeyInput").value = cur.world_key;
    const curW = list.find((w) => w.world_key === cur.world_key);
    // ⚠️ `priors` 是后加的字段：老后端进程不会给。**缺字段 ≠ 没有先验**，
    // 这里必须分开说，否则会像 2026-10-06 那次一样报出"该世界还没有 prior/"这种假话
    // （明明 02:48 就固化好了，只是跑着的进程是旧代码）。
    const priKnown = Object.prototype.hasOwnProperty.call(mem, "priors");
    const pri = priKnown && curW ? (priors[curW.world_id] || null) : null;
    // 同一个世界**按名字另存了一份分区**（world_source=manual_name）时，两份记忆永远不会互相看见，
    // 而"自动识别"只在本分区里找历史 —— 这是最容易踩、也最难看出来的坑。判据只能靠相似（猜），
    // 所以措辞是"看起来像"，并明确给出可执行的动作（切过去）。
    const curKey = String(cur.world_key || "");
    const lookalike = (curKey && !curKey.startsWith("wrld_"))
      ? list.filter((w) => w.world_id !== (curW && curW.world_id) &&
          String(w.world_key || "").toLowerCase().includes(curKey.toLowerCase()))
      : [];
    const twinText = lookalike.length
      ? `｜ ⚠️ 看起来是同一个世界的另一个分区：${lookalike.map((w) =>
          `${w.world_key}（${w.sessions} 会话${priors[w.world_id] ? " · 有先验" : ""}）`).join("、")}` +
        " —— 跨会话检索与先验**只在本分区里找**，要复用就把它设为当前世界并重开会话"
      : "";
    const priText = !curW ? "" : (!priKnown
      ? " · 先验信息未上报（后端进程比 UI 旧，重启后端）"
      : (pri ? ` · 先验 ${pri.occ_cells} 障碍格 / ${pri.free_cells} 自由格（${pri.built_at || "?"}）`
             : " · 该分区还没有 prior/（先跑 offline_fusion.py --write-prior）"));
    const nameWarn = cur.world_source === "manual_name"
      ? "｜ ⚠️ 身份用的是世界**名字**而非 wrld_ 稳定 ID：同名世界会共用记忆，且换回 id 就是另一个分区"
      : "";
    // 身份是**启动时从 world_identity.json 恢复的**（你上次显式设过的值，不是系统猜的）：
    // 说出来，用户才知道现在这个 key 是哪来的、要不要改。
    const restoredWarn = cur.restored
      ? `｜ ↻ 沿用上次设置的身份${cur.restored_wall ? `（${new Date(cur.restored_wall * 1000).toLocaleString()} 保存）` : ""}`
      : "";
    $("worldHint").textContent = cur.world_key
      ? `当前：${cur.world_key}${cur.world_name && cur.world_name !== cur.world_key ? `（${cur.world_name}）` : ""}` +
        `（${cur.world_source || "?"}${curW ? ` · 分区 ${curW.world_id}` : ""}）` +
        (curW ? ` · 该分区 ${curW.sessions} 个会话` : " · 记忆里还没有这个分区的会话") + priText +
        nameWarn + restoredWarn + twinText
      : "未设世界身份：跨会话检索 / 采纳 / 世界先验都不会启动（记忆也不会写）。从上面选一个已记录的世界，或手填 wrld_… 后点「设为当前世界」。";
  } catch (e) {
    $("worldHint").textContent = `读世界列表失败：${e.message}`;
  }
}

if ($("worldPick")) $("worldPick").addEventListener("change", () => {
  if ($("worldPick").value) $("worldKeyInput").value = $("worldPick").value;
});
if ($("worldSet")) $("worldSet").onclick = async () => {
  const key = $("worldKeyInput").value.trim() || $("worldPick").value;
  if (!key) { $("msg").textContent = "先选一个已记录的世界，或填 world_key。"; return; }
  $("msg").textContent = "设置世界身份…";
  let rejectNote = "";
  try {
    const res = await command("/worldmodel/world", {world_key: key});
    const bad = res.accepted === false;
    const detail = res.error || res.reason || "";
    $("msg").textContent = bad ? `设置世界身份被拒：${detail}` : "世界身份已设置";
    if (bad) {
      rejectNote = `⚠️ 被拒：${detail}`;
      $("worldHint").textContent = rejectNote;
    } else {
      $("worldHint").textContent = "已设置。下次启动建图时将按该世界身份加载地点记忆与先验。";
    }
  } catch (e) { $("msg").textContent = `设置世界身份失败：${e.message}`; }
  await loadWorldIdentity();
  if (rejectNote) {
    const cur = $("worldHint").textContent;
    $("worldHint").textContent = cur ? `${rejectNote}｜ ${cur}` : rejectNote;
  }
};

// 切图层：立刻重画，不必等下一拍。也清掉 lastPng，否则同一张图会不刷新。
async function loadLandmarks() {
  try {
    const incOv = ($("showOverhead") && $("showOverhead").checked) ? "?include_overhead=1" : "";
    const res = await api(`/worldmodel/navmesh/landmarks${incOv}`, 4000);
    if (res && res.available) semData = res;
    else semData = {entities: [], frontiers: [], active_landmark: null};
    renderLandmarks();
    draw();
  } catch (_) {}
}
function renderLandmarks() {
  const box = $("lmList");
  if (!box) return;
  const q = ($("lmFilter") ? $("lmFilter").value : "").trim().toLowerCase();
  const ents = (semData.entities || []).filter((e) => semVisible(e) && (!q || String(e.label || "").toLowerCase().includes(q)
    || String(e.category || "").toLowerCase().includes(q)));
  box.replaceChildren();
  if (!ents.length) {
    const sp = document.createElement("span");
    sp.className = "muted";
    sp.textContent = (semData.entities && semData.entities.length) ? "没有匹配的地标。" : "未启用或尚未识别到地标。";
    box.appendChild(sp);
    return;
  }
  for (const e of ents.slice(0, 60)) {
    const row = document.createElement("div");
    row.className = "lm-row";
    const left = document.createElement("div");
    const dot = document.createElement("span");
    dot.className = "lm-dot";
    dot.style.background = semColor(e);
    const title = document.createElement("strong");
    title.textContent = e.label + (e.kf_ids && e.kf_ids.length >= 2 ? ` ×${e.kf_ids.length}` : "");
    const metaEl = document.createElement("div");
    metaEl.className = "lm-meta";
    const sz = Array.isArray(e.size_lwh) ? `${num(e.size_lwh[0], 1)}×${num(e.size_lwh[1], 1)}×${num(e.size_lwh[2], 1)}m` : "";
    const dm = e.dist_m != null ? ` · 距 ${num(e.dist_m, 1)}m` : "";
    const nb = (e.neighbors && e.neighbors.length) ? ` · 近 ${e.neighbors.join(", ")}` : "";
    metaEl.textContent = `${e.category}${e.blocks_nav ? " · 禁行" : ""} · ${sz}${dm}${nb}`;
    left.append(dot, title, metaEl);
    const btn = document.createElement("button");
    btn.textContent = "前往";
    btn.disabled = !navRunning;
    btn.onclick = () => act(`前往 ${e.label}`, "/worldmodel/navmesh/goto_landmark", {entity_id: e.entity_id});
    row.append(left, btn);
    box.appendChild(row);
  }
}
if ($("showSemantic")) $("showSemantic").addEventListener("change", () => draw());
if ($("showOverhead")) $("showOverhead").addEventListener("change", () => { semRev = -1; loadLandmarks(); });
if ($("lmFilter")) $("lmFilter").addEventListener("input", () => renderLandmarks());
if ($("lmRefresh")) $("lmRefresh").addEventListener("click", () => { semRev = -1; loadLandmarks(); });
if ($("layer")) $("layer").addEventListener("change", () => { lastPng = null; gridVersion = null; poll(); });

if ($("memoryLink") && token) $("memoryLink").href = `/navmesh/memory#token=${encodeURIComponent(token)}`;
if ($("consoleLink") && token) $("consoleLink").href = `/ui#token=${encodeURIComponent(token)}`;
if (!token) $("msg").textContent = "URL 里没有 token：用 /navmesh#token=… 打开。";
loadWorldIdentity();
poll();
document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
setInterval(() => { if (!document.hidden) poll(); }, 500);
