"use strict";

const state = {
  token: "",
  snapshot: null,
  perception: null,
  config: null,
  configInitialized: false,
  frameRevision: null,
  worldmodel: null,
  timer: null,
  // 已经点过「关停后端」：进程正在退出，轮询要停，连接失败也不再当错误喊（见 shutdownBackend）。
  shuttingDown: false,
  las2RestartBusy: false,
  las2AotiBuildBusy: false,
  ardyBusy: false,
  execBusy: false,
  executive: null,
};

const byId = (id) => document.getElementById(id);
const get = (value, path, fallback = null) => {
  let current = value;
  for (const key of path.split(".")) {
    if (current == null || typeof current !== "object" || !(key in current)) return fallback;
    current = current[key];
  }
  return current == null ? fallback : current;
};
const text = (id, value) => { byId(id).textContent = value == null || value === "" ? "—" : String(value); };
const number = (value, digits = 1) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
const boolLabel = (value, yes = "可用", no = "不可用") => value ? yes : no;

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

function toast(message, error = false) {
  const element = byId("toast");
  element.textContent = String(message);
  element.classList.toggle("error", error);
  element.classList.remove("hidden");
  window.clearTimeout(element._hideTimer);
  element._hideTimer = window.setTimeout(() => element.classList.add("hidden"), 3600);
}

function readToken() {
  const hash = new URLSearchParams(location.hash.replace(/^#/, ""));
  const fromHash = hash.get("token") || "";
  if (fromHash) {
    sessionStorage.setItem("nekoBackendToken", fromHash);
    history.replaceState(null, "", location.pathname + location.search);
  }
  state.token = fromHash || sessionStorage.getItem("nekoBackendToken") || "";
  byId("authGate").classList.toggle("hidden", Boolean(state.token));
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  headers.set("X-Neko-Backend-Token", state.token);
  if (options.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  const response = await fetch(path, { ...options, headers });
  const payload = await response.json().catch(() => ({ error: `HTTP ${response.status}` }));
  if (!response.ok) {
    if (response.status === 401) {
      sessionStorage.removeItem("nekoBackendToken");
      state.token = "";
      byId("authGate").classList.remove("hidden");
    }
    throw new Error(payload.error || `HTTP ${response.status}`);
  }
  return payload;
}

async function post(path, payload = {}) {
  return api(path, { method: "POST", body: JSON.stringify(payload) });
}

function setConnection(ok, detail = "") {
  const badge = byId("connectionBadge");
  badge.textContent = ok ? `已连接${detail ? ` · ${detail}` : ""}` : "连接失败";
  badge.className = `badge ${ok ? "ok" : "bad"}`;
}

function renderArdy(ardy) {
  const info = ardy && typeof ardy === "object" ? ardy : {};
  const enabled = Boolean(info.enabled);
  const ready = Boolean(info.service_ready);
  const stateLabel = info.state || (enabled ? "running" : "disabled");
  const vel = info.vel_drive || {};

  const badge = byId("ardyStateBadge");
  if (badge) {
    if (!enabled) {
      badge.textContent = "已关闭";
      badge.className = "badge muted";
    } else if (ready) {
      badge.textContent = `运行中 · ${stateLabel}`;
      badge.className = "badge ok";
    } else {
      badge.textContent = "已启用 · 等待服务";
      badge.className = "badge starting";
    }
  }

  const summary = !enabled
    ? `已关闭${ready ? "（服务在线）" : ""}`
    : `${ready ? "运行中" : "未就绪"} · ${stateLabel}${info.active_prompt ? ` · ${info.active_prompt}` : ""}`;
  text("ardyFact", summary);
  text("ardyServiceFact", `${ready ? "已连接" : "未就绪"}${info.service_url ? ` · ${info.service_url}` : ""}${info.text_encoder_mode ? ` · ${info.text_encoder_mode}` : ""}`);
  text(
    "ardyPromptFact",
    info.active_prompt
      ? `${info.active_prompt}${info.explicit_prompt ? "（显式）" : ""}`
      : (info.explicit_prompt || "无"),
  );
  text(
    "ardyStatsFact",
    `${info.chunks_generated ?? 0} 段 · 耗时 ${number(info.last_generation_ms, 0)} ms · 缓冲 ${number(info.buffer_remaining_s, 2)} s`,
  );
  const livingIdleOn = info.living_idle !== false;
  text(
    "ardyLivingIdleFact",
    livingIdleOn
      ? `${info.living_idle_active ? "律动中" : "已开启"} · 已触发 ${info.living_idle_count ?? 0} 次`
      : "已关闭",
  );
  text(
    "ardyVelDriveFact",
    vel.active
      ? `联动行走中（v_fwd ${number(vel.last_ardy_v_fwd_mps, 2)} m/s）`
      : (vel.enabled ? "已开启" : "关闭"),
  );
  text("ardyErrorFact", info.last_error || info.error || "无");

  const historyEl = byId("ardyHistoryLog");
  if (historyEl) {
    const recent = Array.isArray(info.recent_prompts) ? info.recent_prompts : [];
    if (!recent.length) {
      historyEl.textContent = "暂无动作提示词记录。";
    } else {
      historyEl.textContent = recent
        .slice(-8)
        .reverse()
        .map((item) => {
          const ts = Number.isFinite(Number(item.at_unix))
            ? new Date(Number(item.at_unix) * 1000).toLocaleTimeString()
            : "—";
          const status = item.accepted ? "OK" : `SKIP(${item.reason || "rejected"})`;
          const raw = item.raw_prompt || item.prompt || "—";
          const eff = item.prompt;
          const desc = eff && eff !== raw ? `${raw} → ${eff}` : String(raw);
          const src = item.source ? `[${item.source}] ` : "";
          return `${ts}  ${status}  ${src}${desc}`;
        })
        .join("\n");
    }
  }

  const enableBtn = byId("enableArdy");
  const disableBtn = byId("disableArdy");
  const livingIdleBtn = byId("toggleLivingIdle");
  const resetBtn = byId("resetArdy");
  const sendPromptBtn = byId("sendArdyPrompt");
  const clearPromptBtn = byId("clearArdyPrompt");
  if (enableBtn) enableBtn.disabled = state.ardyBusy || enabled;
  if (disableBtn) disableBtn.disabled = state.ardyBusy || !enabled;
  if (livingIdleBtn) {
    livingIdleBtn.disabled = state.ardyBusy;
    livingIdleBtn.textContent = livingIdleOn ? "活人待机：开" : "活人待机：关";
  }
  if (resetBtn) resetBtn.disabled = state.ardyBusy || !enabled;
  if (sendPromptBtn) sendPromptBtn.disabled = state.ardyBusy || !enabled;
  if (clearPromptBtn) clearPromptBtn.disabled = state.ardyBusy || !enabled;
}

function renderExecutive(exec) {
  const info = exec && typeof exec === "object" ? exec : {};
  const enabled = Boolean(info.enabled);
  const configured = Boolean(info.configured);
  const idleOn = info.idle_patrol_enabled !== false;
  const lookaheadOn = info.lookahead_enabled !== false;
  const bb = info.blackboard || {};
  const stats = info.stats || {};
  const active = info.active_goal || null;

  const badge = byId("execStateBadge");
  if (badge) {
    if (!enabled) { badge.textContent = "已关闭"; badge.className = "badge muted"; }
    else if (!configured) { badge.textContent = "未配置 .env"; badge.className = "badge warning"; }
    else if (active) { badge.textContent = `执行中 · #${active.epoch}`; badge.className = "badge ok"; }
    else { badge.textContent = "待命"; badge.className = "badge ok"; }
  }

  text(
    "execModelFact",
    `${info.model || "—"}(${info.reasoning_effort || "—"}) → 升级 ${info.think_model || "—"}(${info.think_effort || "—"})${info.base_url_host ? ` · ${info.base_url_host}` : ""}`,
  );
  text(
    "execGoalFact",
    active
      ? `epoch ${active.epoch} [${active.source}] ${active.intent}`
      : `空闲 · epoch ${bb.goal_epoch ?? 0}`,
  );
  text("execBriefFact", bb.body_brief || "—");
  const drive = info.drive || bb.drive || null;
  const gate = info.speech_gate || {};
  text(
    "execDriveFact",
    drive
      ? `${drive.mood || "—"}（${drive.mood_zh || ""}） · 好奇 ${Number(drive.curiosity ?? 0).toFixed(2)} · 精力 ${Number(drive.energy ?? 0).toFixed(2)} · 社交 ${Number(drive.social_drive ?? 0).toFixed(2)} · 新奇 ${Number(drive.novelty ?? 0).toFixed(2)} · 发言 ${gate.emitted ?? 0}/${(gate.emitted ?? 0) + (gate.suppressed ?? 0)} (${gate.last_decision || "init"})`
      : "—",
  );
  const mem = info.memory || {};
  text(
    "execMemoryFact",
    mem.digest_zh
      ? `[${mem.world_episodes ?? 0} 条] ${mem.digest_zh}`
      : (bb.memory_digest || `暂无空间情景记忆（${mem.world_episodes ?? 0} 条）`),
  );
  const histK = Number(stats.history_chars || 0) / 1000;
  text(
    "execStatsFact",
    `${stats.total_steps ?? 0} 步 · 回忆 ${stats.total_recalls ?? 0} · Lookahead ${stats.total_lookaheads ?? 0} · 思考升级 ${stats.total_escalations ?? 0} · 抢占丢旧 ${stats.total_stale_drops ?? 0} · 上下文 ${stats.history_turns ?? 0}/${stats.max_history_turns ?? 100} 轮 (${histK.toFixed(1)}k 字)`,
  );
  text("execErrorFact", info.last_error || "无");

  const traceEl = byId("execTraceLog");
  if (traceEl) {
    const trace = Array.isArray(info.recent_trace) ? info.recent_trace : [];
    if (!trace.length) {
      traceEl.textContent = "暂无中层决策轨迹。";
    } else {
      traceEl.textContent = trace
        .slice(-10)
        .reverse()
        .map((item) => {
          const ts = Number.isFinite(Number(item.ts))
            ? new Date(Number(item.ts) * 1000).toLocaleTimeString()
            : "—";
          const xy = Array.isArray(item.target_xy) ? ` (${item.target_xy.join(",")})` : "";
          const okTag = item.ok ? "OK" : `ERR(${item.reason || "fail"})`;
          const recTag = Number(item.recalled_count || 0) > 0 ? ` [回忆${item.recalled_count}图]` : "";
          const moodTag = item.mood ? ` [${item.mood}]` : "";
          const gateTag = item.speech_gate ? ` [嘴:${item.speech_gate}]` : "";
          const head = `${ts}  E${item.epoch}#${item.step}  ${okTag}  ${item.action}${xy}${recTag}${moodTag}${gateTag}  ${item.latency_ms ?? "?"}ms  ${item.brief_zh || ""}`;
          return item.thought ? `${head}\n    思考: ${item.thought}` : head;
        })
        .join("\n");
    }
  }

  const enableBtn = byId("enableExec");
  const disableBtn = byId("disableExec");
  const idleBtn = byId("toggleExecIdle");
  const laBtn = byId("toggleExecLookahead");
  const sendBtn = byId("sendExecGoal");
  const stopBtn = byId("stopExecGoal");
  if (enableBtn) enableBtn.disabled = state.execBusy || enabled;
  if (disableBtn) disableBtn.disabled = state.execBusy || !enabled;
  if (idleBtn) {
    idleBtn.disabled = state.execBusy;
    idleBtn.textContent = idleOn ? "闲时自主巡游：开" : "闲时自主巡游：关";
  }
  if (laBtn) {
    laBtn.disabled = state.execBusy;
    laBtn.textContent = lookaheadOn ? "边走边算：开" : "边走边算：关";
  }
  if (sendBtn) sendBtn.disabled = state.execBusy || !enabled || !configured;
  if (stopBtn) stopBtn.disabled = state.execBusy;
}

function renderOverview() {
  const snapshot = state.snapshot || {};
  const perception = state.perception || {};
  const body = snapshot.body || {};
  const world = perception.world || snapshot.world || {};
  const vision = get(world, "backends.vision_runtime", {});
  const detector = vision.detector || {};
  const semantic = vision.semantic || {};
  const mainLlmSemantic = vision.main_llm_semantic || {};
  const navigation = perception.navigation || snapshot.navigation || {};
  const autonomy = snapshot.autonomy || {};
  const ardy = snapshot.ardy || {};
  const worker = perception.worker || snapshot.vision_worker || {};
  const memory = world.memory || {};

  text("bodyStatus", body.output_enabled ? "运行中" : "已关闭");
  text("bodyDetail", `${body.state || "unknown"} · ${body.safety_state || "unknown"}`);
  text("detectorStatus", detector.available ? "可用" : "不可用");
  text("detectorDetail", `${detector.runtime || detector.name || "none"} · ${detector.resolved_device || detector.device || "—"}`);
  text("semanticStatus", semantic.available ? "可用" : "未连接");
  text("semanticDetail", semantic.model || semantic.reason || semantic.last_error || "not configured");
  text("navigationStatus", autonomy.armed ? "已授权" : "待授权");
  text("navigationDetail", get(navigation, "last_decision.reason", autonomy.reason || "idle"));

  text("anyadanceFact", `${get(body, "udp.target", "—")} · ${get(body, "udp.connected", "unknown")}`);
  text("oscFact", `${get(snapshot, "vrchat_osc.connection", "unknown")} · ${get(snapshot, "vrchat_osc.send_target", "—")}`);
  renderArdy(ardy);
  text("latencyFact", `${number(get(snapshot, "control_latency.last_latency_ms"), 1)} ms`);
  text("stereoFact", stereoBackendText(snapshot.stereo_backend).text);
  const lasBtn = byId("relaunchLas2");
  if (lasBtn) {
    const sb = snapshot.stereo_backend || {};
    const canRelaunch = sb.configured === "las2" && sb.can_relaunch !== false;
    lasBtn.classList.toggle("hidden", !canRelaunch);
    if (canRelaunch) {
      const ws = sb.prewarm && sb.prewarm.state;
      const starting = Boolean(state.las2RestartBusy || ws === "loading" || ws === "compiling");
      lasBtn.disabled = starting;
      lasBtn.textContent = starting ? "LAS2 拉起中…" : "重新拉起 LAS2";
    }
  }
  const aotiBtn = byId("buildLas2Aoti");
  if (aotiBtn) {
    const sb = snapshot.stereo_backend || {};
    const aoti = sb.aoti;
    const show = Boolean(sb.configured === "las2" && sb.can_relaunch !== false && aoti);
    aotiBtn.classList.toggle("hidden", !show);
    if (show) {
      const building = Boolean(state.las2AotiBuildBusy || aoti.state === "building");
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
  text("diskFact", `${get(memory, "persistence_write_count", 0)} 次 · 帧不持久化`);
  text("revisionFact", get(world, "status.revision", 0));
  text("entityCountFact", get(world, "status.entity_count", 0));
  text("observationAgeFact", `${number(get(world, "status.last_observation_age_ms"), 0)} ms`);
  text("journalFact", `${get(memory, "revision_journal.entry_count", 0)} / ${get(memory, "revision_journal.capacity", 512)}`);
  const uncertainties = Array.isArray(world.uncertainties) ? world.uncertainties : [];
  text("uncertainties", uncertainties.length ? `不确定性：${uncertainties.join("、")}` : "当前没有报告不确定性。");

  text("captureFact", `${boolLabel(worker.running, "运行中", "已停止")} · ${worker.frames_processed ?? 0} 帧`);
  text("deviceFact", `${detector.runtime || "none"} / ${detector.resolved_device || detector.device || "—"}`);
  text(
    "semanticQueueFact",
    mainLlmSemantic.enabled
      ? `${mainLlmSemantic.request_state || "none"} · revision ${mainLlmSemantic.request_revision ?? "—"} · 已提交 ${mainLlmSemantic.requests_committed ?? 0}`
      : `${get(vision, "semantic_worker.queue_depth", 0)} / ${get(vision, "semantic_worker.queue_size", 1)} · 已处理 ${get(vision, "semantic_worker.processed", 0)}`,
  );
  text("candidateFact", `${get(vision, "semantic_candidates.candidate_count", 0)} / ${get(vision, "semantic_candidates.max_candidates", 32)} · 仅内存`);

  const lines = [
    `后端：${get(snapshot, "backend.started", false) ? "running" : "unknown"}`,
    `ARDY：${ardy.enabled ? (ardy.service_ready ? (ardy.state || "running") : "waiting_service") : "disabled"}${ardy.active_prompt ? ` / ${ardy.active_prompt}` : ""}`,
    `视觉：${worker.last_error || get(vision, "last_error", "ok") || "ok"}`,
    `导航：${get(navigation, "last_decision.state", "idle")} / ${get(navigation, "last_decision.reason", "—")}`,
    `授权：${autonomy.state || "disarmed"} / ${autonomy.reason || "—"}`,
  ];
  byId("runtimeLog").textContent = lines.join("\n");
  renderEntities(world.entities || []);
  renderAutonomy(autonomy, navigation);
}

function renderEntities(entities) {
  const body = byId("entityRows");
  body.replaceChildren();
  if (!Array.isArray(entities) || entities.length === 0) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 6;
    cell.className = "empty";
    cell.textContent = "暂无实体";
    row.appendChild(cell);
    body.appendChild(row);
    return;
  }
  for (const entity of entities.slice(0, 64)) {
    const attrs = entity.attributes || {};
    const row = document.createElement("tr");
    const values = [
      entity.id,
      entity.label,
      attrs.semantic_type || "未分类",
      number(entity.confidence, 2),
      attrs.bearing_deg == null ? "—" : `${number(attrs.bearing_deg, 1)}°`,
      attrs.identity_method || "—",
    ];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value == null ? "—" : String(value);
      row.appendChild(cell);
    }
    body.appendChild(row);
  }
}

function renderAutonomy(autonomy, navigation) {
  const explorer = navigation.explorer || {};
  const behavior = navigation.behavior || {};
  text("autonomySummary", `${autonomy.state || "disarmed"} · ${autonomy.reason || "—"} · 剩余 ${number(autonomy.remaining_seconds, 0)} 秒`);
  text("goalFact", get(autonomy, "goal.text", "无"));
  text("decisionFact", `${get(navigation, "last_decision.state", "idle")} / ${get(navigation, "last_decision.reason", "—")} · 阶段 ${behavior.phase || "idle"}`);
  text("scanFact", explorer.scan_turns ?? 0);
  text("llmLoopFact", Math.max(explorer.llm_calls_in_loop ?? 0, behavior.llm_calls_in_loop ?? 0));
}

function wmMapLocalization(value) {
  switch (value) {
    case "confirmed": return "已确认";
    case "hypothesis": return "假设命中";
    case "unknown": return "未知";
    case "not_running": return "未运行";
    default: return null;
  }
}
function wmMapSource(value) {
  switch (value) {
    case "manual_id": return "手动 ID";
    case "manual_name": return "手动名称（可能重名）";
    case "unknown": return "未知";
    default: return null;
  }
}
function setInputUnlessFocused(id, value) {
  const element = byId(id);
  if (document.activeElement === element) return;
  element.value = value == null ? "" : String(value);
}

function renderWorldModel() {
  const wm = state.worldmodel || {};
  const badge = byId("wmStateBadge");
  let badgeText, badgeClass;
  if (wm.starting) { badgeText = "启动中…"; badgeClass = "badge starting"; }
  else if (wm.running) { badgeText = "运行中"; badgeClass = "badge ok"; }
  else if (wm.available) { badgeText = "已停止"; badgeClass = "badge muted"; }
  else { badgeText = "未启用"; badgeClass = "badge bad"; }
  badge.textContent = badgeText;
  badge.className = badgeClass;

  const noWorld = wm.world_key == null;
  byId("wmNoWorldBanner").classList.toggle("hidden", !noWorld);
  byId("wmConflictBanner").classList.toggle("hidden", !wm.world_conflict_risk);
  // 「沿用上次」：身份是**启动时从 world_identity.json 恢复的**（用户上次显式设过的那份），
  // 不是推断出来的。必须显示出来，否则用户会以为是系统自己猜的世界。
  const restored = byId("wmRestoredBanner");
  if (restored) {
    restored.classList.toggle("hidden", !wm.restored);
    if (wm.restored) {
      const when = wm.restored_wall ? new Date(wm.restored_wall * 1000).toLocaleString() : "?";
      restored.textContent = `↻ 沿用上次设置的世界标识（${when} 保存）：只记住你**显式设过**的值，` +
        `不是系统猜的。换了世界请直接改成新的。`;
    }
  }

  text("wmAvailable", wm.available == null ? "—" : (wm.available ? "已启用" : "未启用"));
  text("wmRunning", wm.running == null ? "—" : (wm.running ? "运行中" : (wm.starting ? "启动中…" : "已停止")));
  text("wmWorldKey", wm.world_key);
  text("wmWorldName", wm.world_name);
  text("wmWorldSource", wmMapSource(wm.world_source));
  text("wmMemoryPartition", wm.memory_partition == null ? "拒绝加载记忆" : wm.memory_partition);
  text("wmPlaces", wm.places);
  text("wmEdges", wm.edges);
  text("wmLocalization", wmMapLocalization(wm.localization));
  text("wmLastError", wm.last_error);

  // 仅在不聚焦时回填输入框，避免每 1 秒的刷新覆盖用户正在输入的内容。
  setInputUnlessFocused("wmWorldKeyInput", wm.world_key);
  setInputUnlessFocused("wmWorldNameInput", wm.world_name);
}

function value(id, fallback = "") { return byId(id).value.trim() || fallback; }
function numericValue(id) { return Number(byId(id).value); }

// 跨页入口：这些页面各自读 URL hash 里的 token（见 navmesh.js 顶部），所以链接要带上它。
function paintPageLinks() {
  const q = state.token ? `#token=${encodeURIComponent(state.token)}` : "";
  for (const id of ["linkNavmesh", "linkNavmeshMemory", "linkNavmeshCoverage"]) {
    const el = byId(id);
    if (el) el.href = el.getAttribute("href").split("#")[0] + q;
  }
}

// 「已记录的世界」下拉：直接读记忆分区（/worldmodel/navmesh/memory 的 world_list），
// 省得用户手抄 wrld_ id —— 世界标识是必填项，抄错一个字符就静默落到另一个分区。
// ⚠️ 这个接口会逐个世界扫目录算占用（_dir_bytes），**不能跟着 1 Hz 的刷新一起打**：
// 只在首次进入、保存标识之后、以及用户点刷新时拉。
async function loadKnownWorlds() {
  const pick = byId("wmWorldPick");
  if (!pick) return;
  try {
    // sizes=0：只是要"有哪些世界、几场会话、有没有先验"，别让后端递归扫目录算体积
    // （上万个文件、秒级；管理页那一列才需要）。见 NavMemoryStore.list_worlds。
    const memory = await api("/worldmodel/navmesh/memory?sizes=0");
    const list = memory.world_list || [];
    const priors = memory.priors || {};
    const hasPriors = Object.prototype.hasOwnProperty.call(memory, "priors");
    const keep = pick.value;
    pick.replaceChildren(new Option("— 选择已记录的世界 —", ""));
    for (const w of list) {
      const key = w.world_key || w.world_id;
      // 以 **key** 打头并标出"有先验"：同一物理世界可能被按名字另存成第二个分区
      // （`home` 与 `wrld_home`），只显示名字根本分不出来，选错就等于换了一套记忆。
      const label = `${key}${w.world_name && w.world_name !== key ? `（${w.world_name}）` : ""}` +
        ` · ${w.sessions} 会话${(hasPriors && priors[w.world_id]) ? " · 有先验" : ""}${w.active ? " · 正在写" : ""}`;
      pick.append(new Option(label, key));
    }
    if (list.length) pick.append(new Option(`（共 ${list.length} 个）`, ""));
    if (keep && list.some((w) => (w.world_key || w.world_id) === keep)) pick.value = keep;
  } catch (error) {
    pick.replaceChildren(new Option("记忆不可用，请手填", ""));
  }
}

function bindWorldPicker() {
  const pick = byId("wmWorldPick");
  if (!pick) return;
  pick.addEventListener("change", () => {
    const key = pick.value;
    if (!key) return;
    byId("wmWorldKeyInput").value = key;
    const found = [...pick.options].find((o) => o.value === key);
    if (found && found.textContent.includes("·")) {
      const name = found.textContent.split("·")[0].trim();
      if (name && name !== key) byId("wmWorldNameInput").value = name;
    }
  });
}

function populateConfig() {
  if (!state.config || state.configInitialized) return;
  const cfg = state.config.config || {};
  const vision = cfg.vision || {};
  const osc = cfg.vrchat_osc || {};
  const anya = cfg.anyadance || {};
  const autonomy = cfg.autonomy || {};
  const memory = cfg.world_memory || {};
  byId("cfgVisionEnabled").checked = Boolean(vision.enabled);
  byId("cfgCapture").value = vision.capture === "wgc" ? "openvr" : (vision.capture || "openvr");
  byId("cfgWindowTitle").value = vision.window_title || "";
  byId("cfgDevice").value = vision.device || "AUTO";
  byId("cfgModelPath").value = vision.model_path || "";
  byId("cfgLabelsPath").value = vision.labels_path || "";
  byId("cfgConfidence").value = vision.confidence_threshold ?? 0.25;
  byId("cfgInterval").value = vision.interval_ms ?? 33;
  byId("cfgDetectorInterval").value = vision.detector_interval_ms ?? 500;
  byId("cfgAcceleratorInterval").value = vision.detector_accelerator_interval_ms ?? 100;
  byId("cfgSemanticBackend").value = vision.semantic_backend || "none";
  byId("cfgSemanticEndpoint").value = vision.semantic_endpoint || "";
  byId("cfgSemanticModel").value = vision.semantic_model || "gpt-4o-mini";
  byId("cfgSemanticRate").value = vision.semantic_max_per_minute ?? 30;
  byId("cfgMainLlmInterval").value = vision.semantic_main_llm_min_interval_s ?? 12;
  byId("cfgAnyaHost").value = anya.host || "127.0.0.1";
  byId("cfgAnyaPort").value = anya.port ?? 39570;
  byId("cfgOscEnabled").checked = Boolean(osc.enabled);
  byId("cfgOscSendPort").value = osc.send_port ?? 9000;
  byId("cfgOscListenPort").value = osc.listen_port ?? 9001;
  byId("cfgAutonomyTtl").value = autonomy.session_ttl_minutes ?? 0;
  byId("cfgPersistWorld").checked = Boolean(memory.persist_world);
  byId("cfgPersistPlayers").checked = Boolean(memory.persist_players);
  text("settingsPath", state.config.settings_path || "配置由宿主管理");
  byId("restartBanner").classList.toggle("hidden", !state.config.restart_required);
  byId("managedBanner").classList.toggle("hidden", state.config.editable);
  byId("saveSettings").disabled = !state.config.editable;
  const hasKey = Boolean(get(state.config, "secrets.vlm_api_key", false));
  const keyBadge = byId("apiKeyBadge");
  if (vision.semantic_backend !== "openai_compatible") {
    keyBadge.textContent = ({
      main_llm: "需接入端回传语义结果",
      external: "外部注入",
    })[vision.semantic_backend] || "语义识别已关闭";
    keyBadge.className = "badge muted";
  } else {
    keyBadge.textContent = hasKey ? "API Key 已配置" : "API Key 未配置";
    keyBadge.className = `badge ${hasKey ? "ok" : "bad"}`;
  }
  state.configInitialized = true;
}

function collectConfig() {
  return {
    anyadance: {
      host: value("cfgAnyaHost", "127.0.0.1"),
      port: numericValue("cfgAnyaPort"),
    },
    vrchat_osc: {
      enabled: byId("cfgOscEnabled").checked,
      send_port: numericValue("cfgOscSendPort"),
      listen_port: numericValue("cfgOscListenPort"),
    },
    autonomy: { session_ttl_minutes: numericValue("cfgAutonomyTtl") },
    world_memory: {
      persist_world: byId("cfgPersistWorld").checked,
      persist_players: byId("cfgPersistPlayers").checked,
    },
    vision: {
      enabled: byId("cfgVisionEnabled").checked,
      source: "none",
      capture: value("cfgCapture", "desktop_mirror"),
      window_title: value("cfgWindowTitle"),
      device: value("cfgDevice", "AUTO"),
      model_path: value("cfgModelPath") || null,
      labels_path: value("cfgLabelsPath") || null,
      confidence_threshold: numericValue("cfgConfidence"),
      interval_ms: numericValue("cfgInterval"),
      detector_interval_ms: numericValue("cfgDetectorInterval"),
      detector_accelerator_interval_ms: numericValue("cfgAcceleratorInterval"),
      semantic_backend: value("cfgSemanticBackend", "none"),
      semantic_endpoint: value("cfgSemanticEndpoint") || null,
      semantic_model: value("cfgSemanticModel", "gpt-4o-mini"),
      semantic_max_per_minute: numericValue("cfgSemanticRate"),
      semantic_main_llm_min_interval_s: numericValue("cfgMainLlmInterval"),
    },
  };
}

async function refresh({ includeConfig = false } = {}) {
  if (!state.token || state.shuttingDown) return;
  try {
    const requests = [api("/snapshot"), api("/perception")];
    if (includeConfig || !state.config) requests.push(api("/config"));
    const results = await Promise.all(requests);
    state.snapshot = results[0];
    state.perception = results[1];
    if (results[2]) state.config = results[2];
    // 这批请求可能是在点「关停后端」之前发出的；回来时进程也许已经退了，别再渲染，
    // 也别把徽标刷回「已连接」——那会让刚关掉的后端看起来还活着。
    if (state.shuttingDown) return;
    setConnection(true, get(state.snapshot, "backend.dry_run", false) ? "offline" : "live");
    renderOverview();
    populateConfig();
  } catch (error) {
    // 关停后连接被拒是预期结果，不是故障：继续刷红条只会像是按钮点坏了。
    if (state.shuttingDown) return;
    setConnection(false);
    toast(error.message || String(error), true);
    return;
  }
  // 世界模型是独立子系统；即使后端尚未实现该接口，也不应中断主面板刷新。
  try {
    state.worldmodel = await api("/worldmodel/status");
    renderWorldModel();
  } catch (error) {
    // 保留上一次状态，不弹错误刷屏。
  }
  try {
    state.executive = await api("/executive/status");
    renderExecutive(state.executive);
  } catch (error) {
    // 保留上一次中层大脑状态，不影响主面板。
  }
}

async function execCommand(label, path, payload = {}) {
  if (state.execBusy) return null;
  state.execBusy = true;
  renderExecutive(state.executive || {});
  try {
    const result = await post(path, payload);
    const failed = result.ok === false || result.accepted === false;
    toast(`${label}：${failed ? (result.reason || result.error || "被拒绝") : "成功"}`, failed);
    await refresh();
    return result;
  } catch (error) {
    toast(`${label}：${error.message || error}`, true);
    return null;
  } finally {
    state.execBusy = false;
    renderExecutive(state.executive || {});
  }
}

async function command(label, path, payload = {}) {
  try {
    const result = await post(path, payload);
    toast(`${label}：${result.accepted === false ? result.reason || "被拒绝" : "已接受"}`, result.accepted === false);
    await refresh();
    return result;
  } catch (error) {
    toast(`${label}：${error.message || error}`, true);
    return null;
  }
}

async function ardyCommand(label, path, payload = {}) {
  if (state.ardyBusy) return null;
  state.ardyBusy = true;
  renderArdy(get(state.snapshot, "ardy", {}));
  try {
    const result = await post(path, payload);
    const failed = result.ok === false || result.accepted === false;
    const detail = result.reason || result.error || "";
    toast(`${label}：${failed ? (detail || "被拒绝") : "成功"}`, failed);
    await refresh();
    return result;
  } catch (error) {
    toast(`${label}：${error.message || error}`, true);
    return null;
  } finally {
    state.ardyBusy = false;
    renderArdy(get(state.snapshot, "ardy", {}));
  }
}

function stopPolling() {
  if (state.timer == null) return;
  window.clearInterval(state.timer);
  state.timer = null;
}

// /shutdown 的语义是「先回包、再慢慢拆」：200 之后几百毫秒内进程就可能把连接掐掉。
// 所以不能沿用 api()——它只按 HTTP 状态码判成败，会把「连接被拒 / 超时」报成错误，
// 而那恰恰是我们要的结果：请求都发不出去，说明后端本来就已经退了。
async function requestShutdown() {
  const controller = new AbortController();
  // 10 s 上限：后端停机有硬时限兜底，比这更久基本只能认定进程已经不在了。
  const timer = window.setTimeout(() => controller.abort(), 10000);
  try {
    const response = await fetch("/shutdown", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Neko-Backend-Token": state.token},
      body: "{}",
      signal: controller.signal,
    });
    const payload = await response.json().catch(() => ({}));
    // 只有 4xx/5xx 才是真失败（后端还活着但拒绝了）；accepted === false 同理。
    if (!response.ok || payload.accepted === false) {
      return {kind: "rejected", status: response.status, reason: payload.error || payload.reason || `HTTP ${response.status}`};
    }
    return {kind: "accepted"};
  } catch (error) {
    // AbortError = 我们自己的超时；TypeError = 连接被拒 / 被重置。都按「可能已经退出」处理。
    const detail = error && error.name === "AbortError" ? "超时没响应" : (error.message || String(error));
    return {kind: "unreachable", reason: detail};
  } finally {
    window.clearTimeout(timer);
  }
}

async function shutdownBackend() {
  const button = byId("shutdownBackend");
  if (button.disabled) return;
  // 这一下会真的结束进程：视觉、导航、身体输出全停，撤不回来，所以先问一次。
  if (!window.confirm("确定要关停独立后端吗？\n\n后端进程会退出，视觉、导航与身体输出都会停止；此页面之后无法再刷新。")) return;

  const label = button.textContent;
  button.disabled = true;
  button.textContent = "正在关停…";

  const result = await requestShutdown();

  if (result.kind === "rejected") {
    // 后端还在（token 不对 / 5xx）：把按钮还回去、保持轮询，让人能重试。
    button.disabled = false;
    button.textContent = label;
    if (result.status === 401) {
      // 和 api() 保持一致：token 失效就重新要一次，否则用户只看到一个看不懂的 401。
      sessionStorage.removeItem("nekoBackendToken");
      state.token = "";
      byId("authGate").classList.remove("hidden");
    }
    toast(`关停后端：${result.reason || "被拒绝"}`, true);
    return;
  }

  // accepted / unreachable 都意味着「它正在退或已经退了」：停轮询、锁按钮、把连接状态标成已关停，
  // 而不是继续每秒撞一次连接被拒、把正常退出画成红色错误。
  state.shuttingDown = true;
  stopPolling();
  button.disabled = true;
  button.textContent = "后端已停止";
  const badge = byId("connectionBadge");
  badge.textContent = "已关停";
  badge.className = "badge muted";
  byId("runtimeLog").textContent = "后端已停止：轮询已停止，可以关闭此页面。";
  toast(result.kind === "accepted"
    ? "后端已停止，可以关闭此页面"
    : `连不上后端（${result.reason}），可能已退出，可以关闭此页面`);
}

function bind() {
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((item) => item.classList.toggle("active", item === tab));
    document.querySelectorAll(".page").forEach((page) => page.classList.toggle("active", page.id === tab.dataset.tab));
  }));
  byId("refreshButton").addEventListener("click", async () => {
    await refresh({ includeConfig: true });
    await loadKnownWorlds();
  });
  byId("shutdownBackend").addEventListener("click", shutdownBackend);
  byId("enableBody").addEventListener("click", () => command("启用身体", "/action", { kind: "enable", params: {} }));
  byId("disableBody").addEventListener("click", () => command("禁用身体", "/action", { kind: "disable", params: {} }));
  byId("emergencyStop").addEventListener("click", () => command("急停", "/action", { kind: "stop", params: {} }));
  const enableArdyBtn = byId("enableArdy");
  if (enableArdyBtn) {
    enableArdyBtn.addEventListener("click", () => ardyCommand("启用 ARDY", "/ardy/mode", { enabled: true }));
  }
  const disableArdyBtn = byId("disableArdy");
  if (disableArdyBtn) {
    disableArdyBtn.addEventListener("click", () => ardyCommand("关闭 ARDY", "/ardy/mode", { enabled: false }));
  }
  const toggleLivingIdleBtn = byId("toggleLivingIdle");
  if (toggleLivingIdleBtn) {
    toggleLivingIdleBtn.addEventListener("click", () => {
      const curOn = get(state.snapshot, "ardy.living_idle", true) !== false;
      void ardyCommand(curOn ? "关闭活人待机" : "开启活人待机", "/ardy/mode", { living_idle: !curOn });
    });
  }
  const resetArdyBtn = byId("resetArdy");
  if (resetArdyBtn) {
    resetArdyBtn.addEventListener("click", () => ardyCommand("重置 ARDY 会话", "/ardy/reset", {}));
  }
  const sendArdyPrompt = () => {
    const prompt = value("ardyPromptInput");
    if (!prompt) {
      toast("请先输入英文动作提示词", true);
      return;
    }
    void ardyCommand("下发 ARDY 提示词", "/ardy/prompt", { prompt, duration_s: 4.0, immediate: true });
  };
  const sendArdyPromptBtn = byId("sendArdyPrompt");
  if (sendArdyPromptBtn) sendArdyPromptBtn.addEventListener("click", sendArdyPrompt);
  const ardyPromptInput = byId("ardyPromptInput");
  if (ardyPromptInput) {
    ardyPromptInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        sendArdyPrompt();
      }
    });
  }
  const clearArdyPromptBtn = byId("clearArdyPrompt");
  if (clearArdyPromptBtn) {
    clearArdyPromptBtn.addEventListener("click", () => {
      if (ardyPromptInput) ardyPromptInput.value = "";
      void ardyCommand("清空 ARDY 提示词", "/ardy/prompt", { prompt: null });
    });
  }
  const relaunchBtn = byId("relaunchLas2");
  if (relaunchBtn) {
    relaunchBtn.addEventListener("click", async () => {
      if (state.las2RestartBusy) return;
      state.las2RestartBusy = true;
      relaunchBtn.disabled = true;
      try {
        const result = await post("/worldmodel/navmesh/las2/restart", {});
        if (result.ok === false) {
          toast(`重新拉起 LAS2：${result.reason || result.error || "失败"}`, true);
        } else if (result.already_starting) {
          toast("LAS2 正在拉起/预热中，请稍候。");
        } else {
          toast(result.relaunching
            ? "已触发后台重新拉起 LAS2：编译期间暂由 SGBM 兜底，就绪后自动切回。"
            : "已触发后台重新拉起 LAS2，可在「双目后端」查看预热进度。");
        }
        await refresh();
      } catch (error) {
        toast(`重新拉起 LAS2：${error.message || error}`, true);
      } finally {
        state.las2RestartBusy = false;
        renderOverview();
      }
    });
  }
  const aotiBuildBtn = byId("buildLas2Aoti");
  if (aotiBuildBtn) {
    aotiBuildBtn.addEventListener("click", async () => {
      if (state.las2AotiBuildBusy) return;
      const aoti = get(state.snapshot, "stereo_backend.aoti", null);
      const isRebuild = Boolean(aoti && aoti.ready);
      if (isRebuild && !window.confirm("当前分辨率的 AOTInductor .pt2 加速包已存在，重新编译约需 10 分钟并占用较高 CPU，确定重编吗？")) {
        return;
      }
      state.las2AotiBuildBusy = true;
      renderOverview();
      try {
        const result = await post("/worldmodel/navmesh/las2/aoti/build", { force: isRebuild });
        if (result.ok === false) {
          toast(`编译 LAS2 加速包：${result.error || result.reason || "失败"}`, true);
        } else if (result.already_building) {
          toast("LAS2 AOTInductor 加速包正在后台编译中，请稍候。");
        } else if (result.already_ready) {
          toast("当前分辨率的 AOTI 加速包已就绪；重启或点「重新拉起 LAS2」即可生效。");
        } else {
          toast("已启动后台低优先级编译 LAS2 AOTI 加速包（约 10 分钟），完成后点「重新拉起 LAS2」或下次启动生效。");
        }
        await refresh();
      } catch (error) {
        toast(`编译 LAS2 加速包：${error.message || error}`, true);
      } finally {
        state.las2AotiBuildBusy = false;
        renderOverview();
      }
    });
  }
  byId("startVision").addEventListener("click", () => command("启动视觉", "/vision/start"));
  byId("stopVision").addEventListener("click", () => command("停止视觉", "/vision/stop", { reason: "standalone_ui" }));
  byId("wmStart").addEventListener("click", () => command("启动世界模型", "/worldmodel/start"));
  byId("wmStop").addEventListener("click", () => command("停止世界模型", "/worldmodel/stop", { reason: "standalone_ui" }));
  byId("wmSaveWorld").addEventListener("click", async () => {
    const worldKey = value("wmWorldKeyInput");
    if (!worldKey) { toast("请先填写世界标识", true); return; }
    const payload = { world_key: worldKey };
    const name = value("wmWorldNameInput");
    if (name) payload.world_name = name;
    try {
      const result = await post("/worldmodel/world", payload);
      if (result.accepted === false) {
        toast(`保存世界标识：${result.reason || "被拒绝"}`, true);
      } else {
        toast("世界标识已保存；栅格页要**重新启动会话**才会用上它。");
      }
      await refresh();
      await loadKnownWorlds();
    } catch (error) {
      toast(`保存世界标识：${error.message || error}`, true);
    }
  });
  byId("armAutonomy").addEventListener("click", () => command("自主授权", "/autonomy/arm"));
  byId("stopAutonomy").addEventListener("click", () => command("停止自主目标", "/autonomy/stop", { reason: "standalone_ui" }));
  byId("disarmAutonomy").addEventListener("click", () => command("解除自主授权", "/autonomy/disarm", { reason: "standalone_ui" }));
  const bindExec = (id, fn) => { const el = byId(id); if (el) el.addEventListener("click", fn); };
  bindExec("enableExec", () => execCommand("启用中层大脑", "/executive/config", { enabled: true }));
  bindExec("disableExec", () => execCommand("关闭中层大脑", "/executive/config", { enabled: false }));
  bindExec("toggleExecIdle", () => {
    const current = get(state.executive, "idle_patrol_enabled", true) !== false;
    return execCommand(current ? "关闭闲时巡游" : "开启闲时巡游", "/executive/config", { idle_patrol_enabled: !current });
  });
  bindExec("toggleExecLookahead", () => {
    const current = get(state.executive, "lookahead_enabled", true) !== false;
    return execCommand(current ? "关闭边走边算" : "开启边走边算", "/executive/config", { lookahead_enabled: !current });
  });
  bindExec("sendExecGoal", async () => {
    const intent = value("execGoalInput");
    if (!intent) { toast("请先输入自然语言目标", true); return; }
    await execCommand("委派中层目标", "/executive/goal", { intent, source: "standalone_ui", priority: "high" });
  });
  bindExec("stopExecGoal", () => execCommand("硬抢占停步", "/executive/stop", { reason: "standalone_ui_stop" }));
  byId("submitGoal").addEventListener("click", async () => {
    const targetId = value("targetId");
    const targetRef = value("targetRef").toUpperCase();
    const payload = {
      text: value("goalText", "寻找目标"),
      kind: value("goalKind", "explore"),
      selector: {
        semantic_type: value("selectorType", "npc"),
        min_confidence: numericValue("selectorConfidence"),
      },
      constraints: {
        max_duration_s: numericValue("goalDuration"),
        max_scan_turns: numericValue("goalScans"),
        max_forward_axis: numericValue("goalForward"),
      },
      based_on_revision: Number(get(state.perception, "world.status.revision", 0)),
    };
    if (targetId) payload.target_id = targetId;
    if (targetRef) {
      payload.target_ref = targetRef;
      payload.frame_revision = state.frameRevision;
    }
    await command("提交目标", "/autonomy/goal", payload);
  });
  byId("loadFrame").addEventListener("click", async () => {
    try {
      const frame = await api("/vision/frame?max_age_ms=3000&overlay=1");
      if (!frame.data_base64) throw new Error(frame.reason || "没有可用帧");
      const image = byId("frameImage");
      image.src = `data:${frame.mime_type || "image/jpeg"};base64,${frame.data_base64}`;
      image.classList.add("loaded");
      state.frameRevision = get(frame, "overlay.revision", frame.revision ?? null);
      byId("frameRevision").value = state.frameRevision == null ? "" : String(state.frameRevision);
      text("frameMeta", `${frame.frame_id || "frame"} · revision ${state.frameRevision ?? "—"} · ${number(frame.age_ms, 0)} ms`);
    } catch (error) {
      toast(`读取画面：${error.message || error}`, true);
    }
  });
  byId("settingsForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      state.config = await post("/config", { config: collectConfig() });
      state.configInitialized = false;
      populateConfig();
      toast("配置已校验并保存；重启独立后端后生效。");
    } catch (error) {
      toast(`保存配置：${error.message || error}`, true);
    }
  });
  byId("authForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const token = value("tokenInput");
    if (!token) return;
    state.token = token;
    sessionStorage.setItem("nekoBackendToken", token);
    byId("authGate").classList.add("hidden");
    await refresh({ includeConfig: true });
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  bind();
  bindWorldPicker();
  readToken();
  paintPageLinks();
  if (state.token) {
    await refresh({ includeConfig: true });
    await loadKnownWorlds();          // 只在这里 + 保存后 + 点刷新时拉（见 loadKnownWorlds 注释）
  }
  state.timer = window.setInterval(() => {
    if (!document.hidden) refresh();
  }, 1000);
});
