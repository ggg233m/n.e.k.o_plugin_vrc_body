import {
  Alert,
  Button,
  ButtonGroup,
  Card,
  Divider,
  Field,
  Grid,
  ImagePreview,
  JsonView,
  KeyValue,
  LogViewer,
  NumberInput,
  Page,
  Progress,
  RefreshButton,
  Select,
  Slider,
  Stack,
  StatCard,
  StatusBadge,
  Switch,
  Text,
  Toolbar,
  ToolbarGroup,
  useEffect,
  useToast,
} from "@neko/plugin-ui"
import type { HostedAction, PluginSurfaceProps } from "@neko/plugin-ui"

type ClipSummary = {
  name?: string
  duration_s?: number
  frame_count?: number
  is_pose?: boolean
  indexed?: boolean
  file_size_bytes?: number
  metadata?: {
    label?: string
    description?: string
    intents?: string[]
    source_kind?: string
    source_name?: string
  }
}

type DebugState = {
  version?: string
  updated_at_unix?: number
  body?: Record<string, any>
  awareness?: Record<string, any>
  vrchat_osc?: Record<string, any>
  chatbox_relay?: Record<string, any>
  driver_log?: Record<string, any>
  host_vmc?: Record<string, any>
  ardy?: Record<string, any>
  backend_connection?: Record<string, any>
  motion_tag_relay?: Record<string, any>
  permissions?: Record<string, any>
  world?: Record<string, any>
  vision_frame?: Record<string, any>
  vision_worker?: Record<string, any>
  autonomy?: Record<string, any>
  clips?: {
    clips?: ClipSummary[]
    invalid_clips?: Array<{ name?: string; error?: string }>
    directory?: string
    indexed_count?: number
    unindexed_count?: number
    cache?: Record<string, any>
    motion_catalog?: {
      entries?: Array<Record<string, any>>
      errors?: string[]
      missing_clips?: string[]
    }
  }
  config?: Record<string, any>
  ui_events?: Array<Record<string, any>>
}

const sideOptions = [
  { value: "left", label: "左手" },
  { value: "right", label: "右手" },
  { value: "both", label: "双手" },
]

const palmOptions = [
  { value: "neutral", label: "自然" },
  { value: "forward", label: "掌心向前" },
  { value: "down", label: "掌心向下" },
  { value: "inward", label: "掌心向内" },
]

const handOptions = [
  { value: "open", label: "张开" },
  { value: "fist", label: "握拳" },
  { value: "grip", label: "抓握" },
  { value: "point", label: "指向" },
]

const gestureOptions = [
  { value: "wave", label: "挥手" },
  { value: "nod", label: "点头" },
  { value: "bow", label: "鞠躬" },
  { value: "shake_head", label: "摇头" },
  { value: "shrug", label: "耸肩" },
  { value: "think", label: "思考" },
  { value: "point", label: "指向" },
  { value: "beckon", label: "招手靠近" },
  { value: "clap", label: "鼓掌" },
  { value: "surprise", label: "惊讶" },
  { value: "comfort", label: "安慰" },
  { value: "sigh", label: "叹气" },
]

const expressionOptions = [
  { value: "greet", label: "问候" },
  { value: "agree", label: "同意" },
  { value: "disagree", label: "否定" },
  { value: "explain", label: "解释" },
  { value: "present", label: "展示" },
  { value: "think", label: "思考" },
  { value: "celebrate", label: "庆祝" },
  { value: "question", label: "疑问" },
  { value: "emphasize", label: "强调" },
  { value: "beckon", label: "招手靠近" },
  { value: "comfort", label: "安慰" },
  { value: "apologize", label: "道歉" },
  { value: "surprise", label: "惊讶" },
  { value: "shrug", label: "无奈" },
  { value: "clap", label: "鼓掌" },
  { value: "laugh", label: "发笑" },
  { value: "sigh", label: "叹气" },
]

function fixed(value: any, digits = 1) {
  const numeric = Number(value)
  return Number.isFinite(numeric) ? numeric.toFixed(digits) : "—"
}

function timestamp(value: any) {
  const numeric = Number(value)
  return Number.isFinite(numeric) ? new Date(numeric * 1000).toLocaleTimeString() : "—"
}

export default function AnyaDanceDebugPanel(props: PluginSurfaceProps<DebugState>) {
  const state = props.state || {}
  const body = state.body || {}
  const awareness = state.awareness || {}
  const osc = state.vrchat_osc || {}
  const chatboxRelay = state.chatbox_relay || {}
  const driverLog = state.driver_log || {}
  const idleRelay = body.idle_relay || awareness.idle_relay || {}
  const hostVmc = state.host_vmc || {}
  const ardy = state.ardy || {}
  const ardyVelDrive = ardy.vel_drive || {}
  const ardyRecentPrompts: Array<Record<string, any>> = Array.isArray(ardy.recent_prompts) ? ardy.recent_prompts : []
  const backendConnection = state.backend_connection || {}
  const motionTagRelay = state.motion_tag_relay || {}
  const motionTagRecent: Array<Record<string, any>> = Array.isArray(motionTagRelay.recent) ? motionTagRelay.recent : []
  const ardyHistoryLines = (ardyRecentPrompts.length ? ardyRecentPrompts : motionTagRecent)
    .slice(-8)
    .reverse()
    .map((item) => {
      const status = item.accepted ? "OK" : `SKIP(${item.reason || "rejected"})`
      const raw = item.raw_prompt || item.prompt || "—"
      const eff = item.effective_prompt || item.prompt
      const textPrompt = eff && eff !== raw ? `${raw} → ${eff}` : String(raw)
      const src = item.source ? `[${item.source}] ` : ""
      return `${timestamp(item.at_unix)}  ${status}  ${src}${textPrompt}`
    })
  const ardyHistoryText = ardyHistoryLines.join("\n") || "暂无动作提示词记录。"
  const executive = state.executive || {}
  const execBlackboard = executive.blackboard || {}
  const execStats = executive.stats || {}
  const execDrive = executive.drive || execBlackboard.drive || null
  const execMemory = executive.memory || {}
  const execSpeechGate = executive.speech_gate || {}
  const sseStream = state.sse_stream || {}
  const execTraceLines = (Array.isArray(executive.recent_trace) ? executive.recent_trace : [])
    .slice(-8)
    .reverse()
    .map((item) => {
      const xy = Array.isArray(item.target_xy) ? ` (${item.target_xy.join(",")})` : ""
      const recTag = Number(item.recalled_count || 0) > 0 ? ` [回忆${item.recalled_count}图]` : ""
      const moodTag = item.mood ? ` [${item.mood}]` : ""
      const head = `${timestamp(item.ts)}  E${item.epoch}#${item.step}  ${item.ok ? "OK" : "ERR"}  ${item.action}${xy}${recTag}${moodTag}  ${item.latency_ms ?? "?"}ms${item.brief_zh ? `  ${item.brief_zh}` : ""}`
      return item.thought ? `${head}\n  思考: ${item.thought}` : head
    })
  const execTraceText = execTraceLines.join("\n") || "暂无中层决策轨迹。"
  // 手腕朝向和手指弯曲的零点。锁错之后每一帧都带着同样的偏移，而中转一个错误
  // 都不报——所以这段状态必须显式渲染出来，否则用户只能看着动作歪着干瞪眼。
  const calibration = idleRelay.calibration || {}
  // 等 T Pose 期间普通帧全被拒，角色停在最后一帧。这既是校准正在进行的信号，
  // 也是「宿主根本给不出 T Pose」时唯一会亮起来的灯，所以退路按钮绑在它上面。
  const calibrationWaiting = Boolean(calibration.waiting_for_t_pose_frame || calibration.held)
  // 托管宿主输出关掉时没有校准线程，严格路径会被后端直接拒绝——退路按钮得提前
  // 出现，否则用户会对着一颗永远失败的按钮反复点。
  const calibrationNeedsFallback = calibrationWaiting || hostVmc.managed === false
  const autonomy = state.autonomy || {}
  // 旧插件版本没有这段，llm_freeze 会是 undefined；下面一律按 !== false 判定，
  // 免得升级前的面板把「默认允许」显示成「已禁止」。
  const permissions = state.permissions || {}
  const [refreshFailed, setRefreshFailed] = props.useLocalState("refreshFailed", false)
  const visionFrame = state.vision_frame || {}
  const overlay = visionFrame.overlay || {}
  // 检测器/采集的真实状态在这两处，面板此前一处都没读：没有它们，「检测框尚未
  // 就绪」就只是一句无法排查的症状描述。
  const visionRuntime = state.world?.vision || state.world?.backends?.vision_runtime || {}
  const detector = visionRuntime.detector || {}
  const visionWorker = state.vision_worker || {}
  const captureSource = visionWorker.source || {}
  // dxcam 先试 DXGI 再退 WinRT。退到 WinRT 就是屏幕外沿那圈黄色捕获指示框的
  // 来源，也比 DXGI 重得多，所以「现在用的是哪条」必须能直接读到。
  const captureBackend = captureSource.backend || null
  const captureCandidateErrors = Object.entries(captureSource.candidate_errors || {})
  // 降级链：每一步失败各记一条。只报 last_error 会把整条链压成最后一个运行时的
  // 错误——OpenVINO 缺 wheel、ORT 为什么没接住，全被 OpenCV 的报错盖掉。
  const detectorFallbacks: string[] = Array.isArray(detector.device_fallbacks) ? detector.device_fallbacks : []
  // 推理慢有两种成因，给出的建议完全相反：跑在 CPU 上是「换加速器」，跑在 GPU 上
  // 还慢是「查输入尺寸/别的进程抢卡」。所以先判定算力在哪，再决定提示词。
  //
  // 权威字段是 session_providers[0]——ORT 的 provider 列表按优先级排序，真正生效
  // 的排首位。它比 runtime 名字可信：runtime 叫 onnxruntime_cuda 只说明「试过
  // CUDA」，CUDA 没激活时后端会抛错回落，但那条降级链要靠 device_fallbacks 才看得
  // 全。OpenVINO 走另一套命名（resolved_device 形如 GPU/CPU/AUTO 展开后的结果）。
  const onnxSessionProviders: string[] = Array.isArray(detector.onnxruntime?.session_providers)
    ? detector.onnxruntime.session_providers : []
  const activeProvider = onnxSessionProviders[0] || null
  const resolvedDevice = String(detector.resolved_device || detector.device || "")
  // opencv_dnn / opencv_hog 没有加速器概念，一律算 CPU；HOG 还是降级路径。
  const runtimeName = String(detector.runtime || "")
  // OpenVINO 的 AUTO 通常已被后端展开成具体设备，但注入 core（测试替身、自带运行时
  // 的调用方）拿不到 available_devices 时会把 AUTO 原样传下去。那种情况下「跑在哪」
  // 是未知的，不能当成加速器——否则会给出「算力已经用上了」这种错误结论。
  const deviceIsAccelerator =
    resolvedDevice !== "" && !/^(CPU|AUTO)\b/i.test(resolvedDevice)
  const onAccelerator = activeProvider
    ? activeProvider !== "CPUExecutionProvider"
    : runtimeName === "openvino"
      ? deviceIsAccelerator
      : false
  // 阈值取 detector_interval_ms 的 CPU 档（500 ms）：单帧推理超过检测间隔，意味着
  // 检测线程已经追不上自己的节拍，再往上堆就是排队。
  const inferenceMs = Number(detector.last_inference_ms)
  const inferenceSlow = Number.isFinite(inferenceMs) && inferenceMs > 500
  const overlayReasons: Record<string, string> = {
    frame_detection_pair_unavailable: "这一帧没有配对的检测结果（检测器未就绪或该帧被限流跳过）",
  }
  const previewSrc = !refreshFailed && visionFrame.available && visionFrame.mime === "image/jpeg" && visionFrame.data_base64
    ? `data:image/jpeg;base64,${visionFrame.data_base64}` : ""
  const previewReasons: Record<string, string> = {
    backend_unavailable: "视觉后端尚未连接",
    capture_stopped: "画面采集已停止",
    awaiting_first_frame: "采集已启动，等待第一帧画面；若持续等待，请查看下方采集来源错误",
    no_frame_cached: "等待第一帧画面",
    frame_stale: "画面已过期，等待新画面",
    window_minimized: "VRChat 窗口已最小化，已暂停观测",
    window_obscured: "VRChat 窗口被其他窗口遮挡（桌面镜像采集模式），已暂停观测",
    preview_failed: "画面读取失败，请刷新重试",
  }
  // 面板按 30 s 上限取图，所以旧图会照样显示——判「旧」交给这里，让人看见的是
  // 「这张图 4.2 秒之前」而不是一块空白。3000 ms 与 agent 侧的硬门槛对齐：越过
  // 它就说明这张图已经不够 agent 用了，值得去查链路。
  const previewAgeMs = Number(visionFrame.age_ms)
  const previewStale = Boolean(previewSrc) && Number.isFinite(previewAgeMs) && previewAgeMs > 3000
  const navigation = autonomy.navigation || {}
  // 卡墙判据的两个数据源：OSC 快照里的实时读数，以及导航器 tick 里的最后一次
  // 采样。后者在解除授权后就冻住了，所以优先用前者。
  const stall = navigation.stall || {}
  const oscMotion = osc.motion || stall.last_motion || { available: false, reason: "osc_unavailable" }
  const metrics = body.metrics || {}
  const udp = body.udp || {}
  const currentAction = body.current_action || null
  const behavior = body.behavior || awareness.behavior || {}
  const clips = Array.isArray(state.clips?.clips) ? state.clips?.clips || [] : []
  const invalidClips = Array.isArray(state.clips?.invalid_clips) ? state.clips?.invalid_clips || [] : []
  const debugAction = (props.actions || []).find((item) => item.id === "debug_command") as HostedAction | undefined
  // 能力开关单独走 panel_command（metadata.agent_auto=false）。分成两个 action 是
  // 为了让「只有用户能开关」在宿主路由层成立，而不是靠提示词约束 Agent。
  const panelAction = (props.actions || []).find((item) => item.id === "panel_command") as HostedAction | undefined
  const toast = useToast()

  const [autoRefresh, setAutoRefresh] = props.useLocalState("autoRefresh", true)
  const [busy, setBusy] = props.useLocalState("busy", false)
  const [clientLog, setClientLog] = props.useLocalState<string[]>("clientLog", [])

  const [armSide, setArmSide] = props.useLocalState("armSide", "right")
  const [elevation, setElevation] = props.useLocalState("elevation", 90)
  const [azimuth, setAzimuth] = props.useLocalState("azimuth", 0)
  const [reach, setReach] = props.useLocalState("reach", 0.9)
  const [palm, setPalm] = props.useLocalState("palm", "neutral")
  const [wristPitch, setWristPitch] = props.useLocalState("wristPitch", 0)
  const [wristYaw, setWristYaw] = props.useLocalState("wristYaw", 0)
  const [wristRoll, setWristRoll] = props.useLocalState("wristRoll", 0)
  const [armDuration, setArmDuration] = props.useLocalState("armDuration", 600)

  const [handSide, setHandSide] = props.useLocalState("handSide", "right")
  const [handPose, setHandPose] = props.useLocalState("handPose", "open")
  const [handStrength, setHandStrength] = props.useLocalState("handStrength", 1)

  const [gestureName, setGestureName] = props.useLocalState("gestureName", "wave")
  const [gestureSide, setGestureSide] = props.useLocalState("gestureSide", "right")
  const [gestureIntensity, setGestureIntensity] = props.useLocalState("gestureIntensity", 0.65)
  const [expressionIntent, setExpressionIntent] = props.useLocalState("expressionIntent", "explain")
  const [expressionSide, setExpressionSide] = props.useLocalState("expressionSide", "auto")
  const [expressionIntensity, setExpressionIntensity] = props.useLocalState("expressionIntensity", 0.45)

  const [reachSide, setReachSide] = props.useLocalState("reachSide", "right")
  const [reachHeight, setReachHeight] = props.useLocalState("reachHeight", "chest")
  const [reachDirection, setReachDirection] = props.useLocalState("reachDirection", "forward")
  const [reachDistance, setReachDistance] = props.useLocalState("reachDistance", 0.35)
  const [reachDuration, setReachDuration] = props.useLocalState("reachDuration", 700)

  const [inputAction, setInputAction] = props.useLocalState("inputAction", "grab")
  const [inputSide, setInputSide] = props.useLocalState("inputSide", "right")
  const [inputHold, setInputHold] = props.useLocalState("inputHold", 100)

  useEffect(() => {
    if (!autoRefresh) return
    // 上次刷新完成后再排下一次，避免带图上下文在慢连接上积压。
    let disposed = false
    let timer: number
    const refresh = async () => {
      try {
        await props.api.refresh()
        if (!disposed) setRefreshFailed(false)
      } catch {
        // 连接中断时隐藏旧图，防止将历史画面误认为当前识别结果。
        if (!disposed) setRefreshFailed(true)
      } finally {
        if (!disposed) timer = window.setTimeout(refresh, 1000)
      }
    }
    timer = window.setTimeout(refresh, 1000)
    return () => { disposed = true; window.clearTimeout(timer) }
  }, [autoRefresh])

  const appendLog = (line: string) => {
    setClientLog((previous) => [...previous.slice(-39), line])
  }

  const dispatch = async (
    action: HostedAction | undefined,
    missingHint: string,
    command: string,
    args: Record<string, any> = {},
  ) => {
    if (!action) {
      toast.error(missingHint)
      return null
    }
    setBusy(true)
    try {
      const response = await props.api.call(action.id, { command, arguments: args })
      const serialized = JSON.stringify(response)
      appendLog(`${new Date().toLocaleTimeString()}  ${command}  ${serialized.slice(0, 1400)}`)
      await props.api.refresh()
      toast.success(`${command} 已返回`)
      return response
    } catch (error) {
      const message = error && (error as any).message ? (error as any).message : String(error)
      appendLog(`${new Date().toLocaleTimeString()}  ${command}  ERROR ${message}`)
      toast.error(message)
      return null
    } finally {
      setBusy(false)
    }
  }

  const run = (command: string, args: Record<string, any> = {}) =>
    dispatch(debugAction, "调试 action 尚未注册，请重启插件。", command, args)

  const runSwitch = (command: string, args: Record<string, any> = {}) =>
    dispatch(panelAction, "开关 action 尚未注册，请重启插件并确认版本不低于 0.13.24。", command, args)

  // 开关滑块不保留本地乐观态：命令返回后 dispatch 里的 props.api.refresh() 会把
  // 后端真实状态拉回来，checked 始终绑定那份真相。授权失败、采集起不来这类情况
  // 下，滑块会自己弹回去，而不是停在一个假的「已开启」上。
  const toggle = (onCommand: string, offCommand: string, onArgs: Record<string, any> = {}) =>
    (next: boolean) => { void runSwitch(next ? onCommand : offCommand, next ? onArgs : {}) }

  const backendLines = (state.ui_events || []).map((event) => {
    const status = event.accepted ? "OK" : "REJECT"
    const reason = event.reason ? ` · ${event.reason}` : ""
    return `${timestamp(event.at_unix)}  ${status}  ${event.command || "unknown"}${reason}`
  })
  const logText = [...backendLines, ...clientLog].join("\n") || "暂无调试命令。"

  return (
    <Page title="AnyaDance 身体调试台" subtitle={`插件 ${state.version || "—"} · ${state.config?.anyadance_target || "127.0.0.1:39570"}`}>
      <Toolbar>
        <ToolbarGroup>
          <StatusBadge tone={body.output_enabled ? "success" : "warning"}>
            {body.output_enabled ? "身体输出中" : "身体输出关闭"}
          </StatusBadge>
          <StatusBadge tone={body.safety_state === "normal" ? "success" : "danger"}>
            {body.safety_state || "unknown"}
          </StatusBadge>
          <StatusBadge tone={osc.connection === "detected" ? "success" : "warning"}>
            OSC {osc.connection || "unknown"}
          </StatusBadge>
          <StatusBadge tone={idleRelay.connection === "detected" ? "success" : (idleRelay.connection === "listening" ? "info" : "warning")}>
            VMC {idleRelay.connection || "unknown"}
          </StatusBadge>
          <StatusBadge tone={hostVmc.active ? "success" : "warning"}>
            宿主 VMC {hostVmc.active ? "enabled" : "disabled"}
          </StatusBadge>
          <StatusBadge tone={ardy.enabled ? (ardy.service_ready ? "success" : "warning") : "info"}>
            ARDY {ardy.enabled ? (ardy.service_ready ? (ardy.state || "running") : "未就绪") : "关闭"}
          </StatusBadge>
          <StatusBadge tone={executive.enabled ? (executive.configured ? "success" : "warning") : "info"}>
            行动大脑 {executive.enabled ? (executive.configured ? (executive.active_goal ? "执行中" : "待命") : "未配置") : "关闭"}
          </StatusBadge>
          <StatusBadge tone="info">行为 {behavior.mode || "disabled"}</StatusBadge>
          <StatusBadge tone={autonomy.armed ? "success" : "warning"}>
            自主 {autonomy.state || "disarmed"}
          </StatusBadge>
          {busy ? <StatusBadge tone="info">命令执行中</StatusBadge> : null}
        </ToolbarGroup>
        <ToolbarGroup>
          <Switch checked={autoRefresh} label="每秒刷新" onChange={setAutoRefresh} />
          <RefreshButton>刷新状态</RefreshButton>
        </ToolbarGroup>
      </Toolbar>

      {!debugAction ? <Alert tone="danger">调试 action 不可用。请确认插件已经重启并加载 0.13.24。</Alert> : null}
      {debugAction && !panelAction ? <Alert tone="danger">开关 action（panel_command）不可用。能力开关需要 0.13.24 及以上版本，请重启插件。</Alert> : null}
      {backendConnection.external && backendConnection.reachable === false ? (
        <Alert tone="warning">
          独立身体后端未连接（{backendConnection.url || "未配置"}），后端启动后将自动重连。
        </Alert>
      ) : null}
      {ardy.enabled && ardy.last_error ? <Alert tone="warning">ARDY：{String(ardy.last_error)}</Alert> : null}
      {osc.last_error ? <Alert tone="warning">OSC：{String(osc.last_error)}</Alert> : null}
      {idleRelay.last_error ? <Alert tone="warning">VMC 待机中转：{String(idleRelay.last_error)}</Alert> : null}
      {idleRelay.frame_error ? <Alert tone="warning">VMC 待机帧：{String(idleRelay.frame_error)}</Alert> : null}
      {hostVmc.last_error ? <Alert tone="warning">宿主 VMC 控制：{String(hostVmc.last_error)}</Alert> : null}
      {body.last_error ? <Alert tone="danger">身体调度器：{String(body.last_error)}</Alert> : null}

      <Card title="YOLO 识别画面">
        <Stack>
          {/* 采集开关此前只能靠 Agent 或工具调 vrc_vision_start，面板上一个入口都没有，
              于是下面「画面采集未在运行」那条提示指向了一个不存在的按钮。 */}
          <Switch
            checked={Boolean(visionWorker.running)}
            disabled={busy || !panelAction}
            label={visionWorker.running ? "视觉采集：运行中" : `视觉采集：已停止${visionWorker.reason ? `（${visionWorker.reason}）` : ""}`}
            onChange={toggle("vrc_vision_start", "vrc_vision_stop")}
          />
          <Text>{autoRefresh ? "随面板自动刷新（约每秒一次）" : "自动刷新已暂停，当前为历史快照"}</Text>
          {previewSrc ? (
            <ImagePreview src={previewSrc} alt="VRChat 画面与 YOLO 检测框" />
          ) : (
            <Alert tone="warning">{refreshFailed ? "面板刷新失败，等待连接恢复" : previewReasons[visionFrame.reason] || "暂无可用识别画面，请确认视觉采集已启动"}</Alert>
          )}
          {previewSrc ? <Text>画面尺寸 {visionFrame.width} × {visionFrame.height} · 获取时帧龄 {fixed(visionFrame.age_ms, 0)} ms · 检测框 {overlay.drawn ? overlay.boxes_drawn ?? 0 : "未就绪"}</Text> : null}
          {previewStale ? (
            <Alert tone="warning">
              这张画面已有 {fixed(previewAgeMs / 1000, 1)} 秒，不是当前状态。常见原因：VRChat 窗口被遮挡（遮挡期间不推理也不刷新缓存），或采集链路被拖慢。
            </Alert>
          ) : null}
          {previewSrc && !overlay.drawn ? (
            <Alert tone="warning">
              检测框尚未就绪，当前仅显示原始画面。原因：{overlayReasons[overlay.reason] || overlay.reason || "未知"}
            </Alert>
          ) : null}
          {!detector.available ? (
            <Alert tone="danger">
              本地检测器不可用，不会有任何检测框。原因：{detector.reason || detector.last_error || detector.openvino_error || "未报告"}
            </Alert>
          ) : null}
          {!visionRuntime.capture_active ? (
            <Alert tone="warning">画面采集未在运行（{visionRuntime.capture_reason || "未报告"}），请打开本卡片顶部的「视觉采集」开关。</Alert>
          ) : null}
          <KeyValue items={[
            { key: "detector", label: "检测器", value: detector.available ? `可用${detector.degraded ? "（降级）" : ""}` : `不可用（${detector.reason || detector.last_error || "未报告"}）` },
            // 配的设备和跑起来的设备经常不是一回事，AUTO 掉到 CPU 是 22 倍延迟差。
            { key: "runtime", label: "推理运行时", value: `${detector.runtime || "—"} · ${detector.resolved_device || detector.device || "—"}${activeProvider ? ` · ${activeProvider}` : ""}` },
            { key: "inference", label: "单帧推理", value: Number.isFinite(inferenceMs) ? `${fixed(inferenceMs, 0)} ms · ${onAccelerator ? "加速器" : "CPU"}` : "尚无数据" },
            { key: "model", label: "模型路径", value: detector.model_path || (detector.model_path_configured ? "已配置" : "未配置") },
            { key: "detectAge", label: "最近一次检测", value: visionRuntime.detect_throttle?.age_ms == null ? "从未" : `${fixed(visionRuntime.detect_throttle.age_ms, 0)} ms 前` },
            { key: "pair", label: "帧/检测配对", value: visionRuntime.frame_cache?.paired ? "已配对" : "未配对" },
            // WinRT/WGC 就是屏幕外沿那圈黄色捕获指示框的来源，也比 DXGI 重。
            { key: "captureBackend", label: "采集后端", value: captureBackend ? (captureBackend === "winrt" ? "winrt（WGC，会显示黄色捕获边框）" : String(captureBackend)) : `${captureSource.name || "—"}` },
            { key: "captureFrames", label: "采集帧数", value: `${captureSource.frames ?? 0}（空帧 ${captureSource.empty_grabs ?? 0}）` },
          ]} />
          {inferenceSlow ? (
            <Alert tone="warning">
              单帧推理 {fixed(inferenceMs, 0)} ms，已超过检测间隔，检测线程追不上自己的节拍。
              {onAccelerator
                ? `当前跑在加速器上（${activeProvider || resolvedDevice || "未报告"}），`
                  + "算力已经用上了，请查输入尺寸 "
                  + `${detector.input_size?.[0] ?? "?"}×${detector.input_size?.[1] ?? "?"}`
                  + " 是否过大，以及是否有别的进程在抢同一块卡。"
                : "当前跑在 CPU 上"
                  + (activeProvider ? `（${activeProvider}）` : runtimeName ? `（${runtimeName}）` : "")
                  + "——这是最可能的原因。请确认 onnxruntime-gpu / OpenVINO 已安装且被选中；"
                  + (detectorFallbacks.length ? "下方「检测器降级链」写明了它为什么没走加速器。" : "若从未探测过加速器，请检查配置里的 device 设置。")}
              {" "}CPU 上还可以调大 plugin.toml 的 detector_interval_ms 来换取稳定，代价是检测变稀。
            </Alert>
          ) : null}
          {captureCandidateErrors.length ? (
            <Alert tone="info">
              采集候选回退：{captureCandidateErrors.map(([spec, err]) => `${spec} → ${String(err)}`).join("；")}
            </Alert>
          ) : null}
          {detectorFallbacks.length ? (
            <Alert tone="info">
              检测器降级链：{detectorFallbacks.map((entry, idx) => `${idx + 1}. ${entry}`).join("；")}
            </Alert>
          ) : null}
          {visionRuntime.last_error ? <Alert tone="danger">视觉运行时：{String(visionRuntime.last_error)}</Alert> : null}
          {visionWorker.last_error ? <Alert tone="danger">采集 worker：{String(visionWorker.last_error)}</Alert> : null}
          {captureSource.last_error ? <Alert tone="danger">采集来源：{String(captureSource.last_error)}</Alert> : null}
          {previewSrc && overlay.skew_warning ? <Alert tone="warning">检测结果与画面时间差较大，请等待下一帧。</Alert> : null}
        </Stack>
      </Card>

      <Grid cols={4}>
        <StatCard label="状态" value={body.state || "shutdown"} />
        <StatCard label="实际发送频率" value={`${fixed(metrics.actual_hz)} Hz`} />
        <StatCard label="AnyaDance 数据包" value={udp.sent_packets || 0} />
        <StatCard label="驱动已接受" value={driverLog.accepted_commands ?? "—"} />
        <StatCard label="OSC 收/发" value={`${osc.received_packets || 0} / ${osc.sent_packets || 0}`} />
      </Grid>

      <Grid cols={2}>
        <Card title="运行控制">
          <Stack>
            <Text>{awareness.summary || "暂无身体自知摘要。"}</Text>
            <Switch
              checked={Boolean(body.output_enabled)}
              disabled={busy || !panelAction}
              label={body.output_enabled ? "身体输出：已启用" : "身体输出：已关闭"}
              onChange={toggle("body_enable", "body_disable")}
            />
            {/* 急停会把动作、输入和转向一起闩住，连导航器的朝向修正都进不来，
                所以「模型能不能自己踩这脚刹车」交给用户决定。默认允许：急停是
                降权，多数时候让它能停下更安全。关掉后模型只剩普通停车。 */}
            <Switch
              checked={permissions.llm_freeze !== false}
              disabled={busy || !panelAction}
              label={permissions.llm_freeze !== false ? "允许模型急停：已允许" : "允许模型急停：已禁止"}
              onChange={toggle("llm_freeze_allow", "llm_freeze_deny")}
            />
            <ButtonGroup>
              <Button tone="info" disabled={busy || !panelAction} onClick={() => runSwitch("body_reset", { duration_ms: 600 })}>复位 T Pose</Button>
              <Button tone="danger" disabled={busy || !panelAction} onClick={() => runSwitch("body_freeze")}>立即急停</Button>
            </ButtonGroup>
            {permissions.freeze_owner === "llm" ? (
              <Alert tone="warning">当前急停由模型自己下达，它可以自行解除；要改由用户掌控，请点击「复位 T Pose」。</Alert>
            ) : null}
            {/* 动作一直是歪的时候用这个救。零点锁错不会产生任何错误——帧照收、
                last_error 是空的，只有人眼看得出来，所以按钮必须常驻，不能等
                某个状态亮了才出现。 */}
            <ButtonGroup>
              <Button tone="info" disabled={busy || !panelAction} onClick={() => runSwitch("vmc_recalibrate")}>重新校准 VMC</Button>
              {calibrationNeedsFallback ? (
                <Button tone="warning" disabled={busy || !panelAction} onClick={() => runSwitch("vmc_recalibrate", { accept_current_pose: true })}>用当前姿势作基准</Button>
              ) : null}
            </ButtonGroup>
            <Text>
              VMC 基准：{calibration.calibrated ? "已锁定" : (calibration.baseline_established ? "已失效，等待重建" : "尚未锁定")}
              {" · "}来源 {calibration.reason || "unknown"}
              {" · "}第 {calibration.generation ?? 0} 代
            </Text>
            {calibrationWaiting ? (
              <Alert tone="warning">
                正在等宿主播一次 T Pose，期间普通帧全被拒、角色停在最后一帧（已拒绝 {calibration.rejected_frames || 0} 帧）。
                宿主给不出 T Pose 时点「用当前姿势作基准」：拿下一个完整帧顶上，基准准不准取决于此刻的姿势，但至少能重新动起来。
              </Alert>
            ) : null}
            <KeyValue
              items={[
                { key: "action", label: "当前动作", value: currentAction?.motion_label || currentAction?.clip_name || currentAction?.name || "无" },
                { key: "behavior", label: "行为状态", value: behavior.mode || "disabled" },
                { key: "layers", label: "活动层", value: (behavior.active_layers || []).join(", ") || "无" },
                { key: "progress", label: "动作进度", value: currentAction ? `${fixed((currentAction.progress || 0) * 100)}%` : "—" },
                { key: "queue", label: "队列", value: body.queue_length || 0 },
                { key: "skipped", label: "跳过帧", value: metrics.skipped_frames || 0 },
              ]}
            />
            <Progress label="当前动作" value={currentAction ? Number(currentAction.progress || 0) * 100 : 0} />
          </Stack>
        </Card>

        <Card title="连接诊断">
          <KeyValue
            items={[
              {
                key: "backendConnection",
                label: "身体后端",
                value: backendConnection.url
                  ? `${backendConnection.mode || "external"} · ${backendConnection.url} · ${backendConnection.reachable ? "已连通" : "未连接"}`
                  : (backendConnection.mode || "—"),
              },
              { key: "udp", label: "AnyaDance UDP", value: udp.target || state.config?.anyadance_target || "—" },
              { key: "driverLog", label: "驱动遥测", value: driverLog.enabled === false ? "已禁用" : `${driverLog.connection || "unknown"} @ ${driverLog.listen_address || state.config?.driver_log_address || "—"}` },
              { key: "driverAck", label: "驱动确认", value: udp.connected === "detected" ? `已确认（接受 ${driverLog.accepted_commands || 0} / 拒绝 ${driverLog.rejected_commands || 0}）` : (udp.connected === "stale" ? "曾确认，已过期" : "无法确认") },
              { key: "concurrentSender", label: "并发发送者", value: body.concurrent_sender_detection === "concurrent" ? `存在其他发送者：${(udp.other_senders || []).join("、") || "未知"}` : (body.concurrent_sender_detection || "unsupported") },
              { key: "oscSend", label: "OSC 发送", value: osc.send_target || state.config?.osc_send_target || "—" },
              { key: "oscListen", label: "OSC 监听", value: osc.listen_address || state.config?.osc_listen_address || "—" },
              { key: "oscListening", label: "9001 监听", value: osc.receiver_listening ? "正常" : "未监听" },
              { key: "vmcListen", label: "N.E.K.O VMC 监听", value: idleRelay.listen_address || "—" },
              { key: "hostVmc", label: "宿主 VMC 输出", value: hostVmc.active ? `已启用 → ${hostVmc.target || "—"}` : "未启用" },
              { key: "vmcSource", label: "VMC 待机来源", value: idleRelay.applied ? "正在中转" : (idleRelay.source_available ? "已检测，当前未应用" : "尚未检测") },
              { key: "avatar", label: "Avatar ID", value: osc.avatar_id || "尚未收到" },
              { key: "sendFailures", label: "发送失败", value: `${udp.send_failures || 0} / ${osc.send_failures || 0}` },
            ]}
          />
        </Card>

        <Card title="自主控制授权">
          <Stack>
            <Text>{autonomy.reason || "必须手动授权；世界观测失败会自动降级。"}</Text>
            <KeyValue items={[
              { key: "state", label: "状态", value: autonomy.state || "disarmed" },
              // session_ttl_minutes 被加载器钳在 0，arm() 因此拿到 inf、不写
              // armed_until，remaining_seconds 恒为 null。显示「—」会让永久授权
              // 看起来像读不到剩余时间，所以这里按授权与否分开写。
              { key: "ttl", label: "剩余授权", value: !autonomy.armed ? "—" : autonomy.remaining_seconds == null ? "永久（无到期时间）" : `${fixed(autonomy.remaining_seconds, 0)} 秒` },
              { key: "revision", label: "世界 revision", value: autonomy.world_revision ?? 0 },
              { key: "goal", label: "当前目标", value: autonomy.goal?.text || "无" },
              { key: "navReason", label: "导航决策", value: navigation.last_decision?.reason || "—" },
              { key: "behaviorPhase", label: "本地行为阶段", value: navigation.behavior?.phase || "idle" },
              { key: "behaviorOutcome", label: "最近行为结果", value: navigation.behavior?.last_outcome?.reason || "—" },
              {
                key: "speed",
                label: "实测水平速度",
                // available=false 是「读不到」，不是「速度为零」——这两者混淆
                // 正是「卡墙不自知」的根源，所以这里必须显式写出来。
                value: oscMotion.available
                  ? `${fixed(oscMotion.horizontal_speed_mps, 2)} m/s`
                  : `不可测（${oscMotion.reason || "unknown"}）`,
              },
              {
                key: "stall",
                label: "卡住判定",
                // detectable 只在导航器 tick 时刷新，未授权时恒为 false；这里用
                // OSC 快照的实时读数判断「能不能观测」，避免把「还没跑」显示成
                // 「观测不到」。
                value: !oscMotion.available
                  ? "无法观测（VRChat 未回传内置移动参数）"
                  : stall.stalled
                    ? `已卡住 ×${stall.stall_count ?? 0}（换目标才解除）`
                    : `正常 ${stall.consecutive_ticks ?? 0}/${stall.threshold_ticks ?? 0}`,
              },
            ]} />
            <Switch
              checked={Boolean(autonomy.armed)}
              disabled={busy || !panelAction}
              label={autonomy.armed ? "自主移动授权：已授权（永久有效）" : "自主移动授权：未授权"}
              onChange={toggle("vrc_autonomy_arm", "vrc_autonomy_disarm")}
            />
            <ButtonGroup>
              <Button tone="warning" disabled={busy || !autonomy.armed} onClick={() => run("body_stop", { scope: "navigation" })}>停止自主目标</Button>
            </ButtonGroup>
          </Stack>
        </Card>

        <Card title="ARDY 全身动作">
          <Stack>
            <Switch
              checked={Boolean(ardy.enabled)}
              disabled={busy || !panelAction}
              label={ardy.enabled ? "ARDY 生成式全身动作：已启用" : "ARDY 生成式全身动作：已关闭"}
              onChange={toggle("ardy_enable", "ardy_disable")}
            />
            <ButtonGroup>
              <Button tone="info" disabled={busy || !panelAction || !ardy.enabled} onClick={() => runSwitch("ardy_reset")}>重置 ARDY 会话</Button>
            </ButtonGroup>
            <Text>
              启用后由 ARDY 神经动作服务驱动全身待机、行走步态与对话内联 [m: ...] 动作标签；关闭时回退常规待机与 VMD。
            </Text>
            <KeyValue
              items={[
                {
                  key: "ardyService",
                  label: "ARDY 服务",
                  value: `${ardy.service_ready ? "已连接" : "未就绪"}${ardy.service_url ? ` · ${ardy.service_url}` : ""}`,
                },
                {
                  key: "ardyState",
                  label: "运行状态",
                  value: `${ardy.state || "disabled"}${ardy.text_encoder_mode ? ` · ${ardy.text_encoder_mode}` : ""}`,
                },
                {
                  key: "ardyPrompt",
                  label: "当前提示词",
                  value: ardy.active_prompt
                    ? `${ardy.active_prompt}${ardy.explicit_prompt ? "（显式）" : ""}`
                    : (ardy.explicit_prompt || "无"),
                },
                {
                  key: "ardyChunks",
                  label: "生成与缓冲",
                  value: `${ardy.chunks_generated ?? 0} 段 · 耗时 ${fixed(ardy.last_generation_ms, 0)} ms · 缓冲 ${fixed(ardy.buffer_remaining_s, 2)} s`,
                },
                {
                  key: "ardyVelDrive",
                  label: "速度联动",
                  value: ardyVelDrive.active
                    ? "联动行走中"
                    : (ardyVelDrive.enabled ? "已开启" : "关闭"),
                },
                {
                  key: "ardyLivingIdle",
                  label: "活人待机",
                  value: ardy.living_idle === false
                    ? "已关闭"
                    : `${ardy.living_idle_active ? "律动中" : "已开启"}（已触发 ${ardy.living_idle_count ?? 0} 次）`,
                },
                {
                  key: "motionTagRelay",
                  label: "内联标签转发",
                  value: `${motionTagRelay.thread_alive ? (motionTagRelay.mode || "running") : "未运行"} · 已发 ${motionTagRelay.dispatched_count ?? 0} / 让权 ${motionTagRelay.yielded_count ?? 0} / 跳过 ${motionTagRelay.skipped_count ?? 0}`,
                },
                {
                  key: "lastMotionTag",
                  label: "最近动作标签",
                  value: (motionTagRelay.last_observed_prompt || motionTagRelay.last_prompt)
                    ? `${motionTagRelay.last_observed_prompt || motionTagRelay.last_prompt}${motionTagRelay.last_reason ? `（${motionTagRelay.last_reason}）` : ""}`
                    : "暂无",
                },
              ]}
            />
            <LogViewer text={ardyHistoryText} deps={[ardyHistoryText]} />
            {ardy.enabled && ardy.service_ready === false ? (
              <Alert tone="warning">ARDY 已启用但动作服务尚未就绪，请确认 motion-service（{ardy.service_url || "http://127.0.0.1:2346"}）正在运行。</Alert>
            ) : null}
            {ardy.error ? <Alert tone="danger">ARDY 状态读取失败：{String(ardy.error)}</Alert> : null}
            {motionTagRelay.last_error ? <Alert tone="warning">内联动作标签转发异常：{String(motionTagRelay.last_error)}</Alert> : null}
          </Stack>
        </Card>

        <Card title="中层行动大脑（Executive）">
          <Stack>
            <Switch
              checked={Boolean(executive.enabled)}
              disabled={busy || !panelAction}
              label={executive.enabled ? "中层行动大脑：已启用" : "中层行动大脑：已关闭"}
              onChange={toggle("executive_enable", "executive_disable")}
            />
            <Switch
              checked={executive.idle_patrol_enabled !== false}
              disabled={busy || !panelAction || !executive.enabled}
              label={executive.idle_patrol_enabled !== false ? "闲时自主巡游：已开启" : "闲时自主巡游：已关闭"}
              onChange={toggle("executive_idle_on", "executive_idle_off")}
            />
            <KeyValue
              items={[
                {
                  key: "execModel",
                  label: "云端模型",
                  value: `${executive.model || "—"} (${executive.reasoning_effort || "—"}) · 升级 ${executive.think_model || "—"}`,
                },
                {
                  key: "execGoal",
                  label: "当前目标",
                  value: executive.active_goal
                    ? `E${executive.active_goal.epoch} · ${executive.active_goal.intent}`
                    : `空闲（epoch ${execBlackboard.goal_epoch ?? 0}）`,
                },
                {
                  key: "execBrief",
                  label: "实时身体简报",
                  value: execBlackboard.body_brief || "—",
                },
                {
                  key: "execDrive",
                  label: "内驱状态",
                  value: execDrive
                    ? `${execDrive.mood || "—"}（${execDrive.mood_zh || ""}） · 好奇 ${Number(execDrive.curiosity ?? 0).toFixed(2)} · 精力 ${Number(execDrive.energy ?? 0).toFixed(2)} · 社交 ${Number(execDrive.social_drive ?? 0).toFixed(2)} · 发言 ${execSpeechGate.emitted ?? 0}/${(execSpeechGate.emitted ?? 0) + (execSpeechGate.suppressed ?? 0)}`
                    : "—",
                },
                {
                  key: "execMemory",
                  label: "空间情景记忆",
                  value: execMemory.digest_zh
                    ? `[${execMemory.world_episodes ?? 0} 条] ${execMemory.digest_zh}`
                    : (execBlackboard.memory_digest || "暂无空间情景记忆"),
                },
                {
                  key: "execSse",
                  label: "SSE 事件流",
                  value: `${sseStream.connected ? "已连通" : "未连"} · cursor ${sseStream.cursor ?? 0} · 收包 ${sseStream.received_count ?? 0}`,
                },
                {
                  key: "execStats",
                  label: "执行统计",
                  value: `${execStats.total_steps ?? 0} 步 · 回忆 ${execStats.total_recalls ?? 0} · Lookahead ${execStats.total_lookaheads ?? 0} · 升级 ${execStats.total_escalations ?? 0} · 丢旧 ${execStats.total_stale_drops ?? 0} · 上下文 ${execStats.history_turns ?? 0}/${execStats.max_history_turns ?? 100} 轮`,
                },
              ]}
            />
            <LogViewer text={execTraceText} deps={[execTraceText]} />
            {executive.enabled && !executive.configured ? (
              <Alert tone="warning">中层大脑尚未读取到 .env 中的 OpenAI 兼容端点配置（VRC_EXEC_* 或 VRC_SEMANTIC_VLM_*）。</Alert>
            ) : null}
            {executive.last_error ? <Alert tone="danger">中层大脑最近错误：{String(executive.last_error)}</Alert> : null}
          </Stack>
        </Card>
      </Grid>

      <Card title="手臂角度测试">
        <Grid cols={3}>
          <Field label="手臂">
            <Select value={armSide} options={sideOptions} onChange={setArmSide} />
          </Field>
          <Field label={`抬升角 ${elevation}°`}>
            <Slider value={elevation} min={0} max={180} step={1} showValue onChange={setElevation} />
          </Field>
          <Field label={`方位角 ${azimuth}°`}>
            <Slider value={azimuth} min={-180} max={180} step={1} showValue onChange={setAzimuth} />
          </Field>
          <Field label={`伸展 ${fixed(reach, 2)}`}>
            <Slider value={reach} min={0.3} max={1} step={0.05} showValue onChange={setReach} />
          </Field>
          <Field label="掌心">
            <Select value={palm} options={palmOptions} onChange={setPalm} />
          </Field>
          <Field label={`手腕俯仰 ${wristPitch}°`}>
            <Slider value={wristPitch} min={-90} max={90} step={1} showValue onChange={setWristPitch} />
          </Field>
          <Field label={`手腕偏航 ${wristYaw}°`}>
            <Slider value={wristYaw} min={-180} max={180} step={1} showValue onChange={setWristYaw} />
          </Field>
          <Field label={`手腕翻滚 ${wristRoll}°`}>
            <Slider value={wristRoll} min={-180} max={180} step={1} showValue onChange={setWristRoll} />
          </Field>
          <Field label="过渡时间 ms">
            <NumberInput value={armDuration} min={100} max={5000} step={50} onChange={(value) => setArmDuration(Number(value))} />
          </Field>
        </Grid>
        <Button tone="primary" disabled={busy} onClick={() => run("body_arm_pose", {
          mode: "polar",
          side: armSide,
          elevation_deg: elevation,
          azimuth_deg: azimuth,
          reach,
          palm,
          wrist_pitch_deg: wristPitch,
          wrist_yaw_deg: wristYaw,
          wrist_roll_deg: wristRoll,
          duration_ms: armDuration,
        })}>应用手臂姿态</Button>
      </Card>

      <Grid cols={2}>
        <Card title="手部与手势">
          <Stack>
            <Grid cols={3}>
              <Field label="手部">
                <Select value={handSide} options={sideOptions} onChange={setHandSide} />
              </Field>
              <Field label="手型">
                <Select value={handPose} options={handOptions} onChange={setHandPose} />
              </Field>
              <Field label={`力度 ${fixed(handStrength, 2)}`}>
                <Slider value={handStrength} min={0} max={1} step={0.05} showValue onChange={setHandStrength} />
              </Field>
            </Grid>
            <Button tone="primary" disabled={busy} onClick={() => run("body_hand", {
              side: handSide,
              pose: handPose,
              strength: handStrength,
              duration_ms: 300,
            })}>应用手型</Button>
            <Divider />
            <Grid cols={3}>
              <Field label="手势">
                <Select value={gestureName} options={gestureOptions} onChange={setGestureName} />
              </Field>
              <Field label="侧别">
                <Select value={gestureSide} options={sideOptions} onChange={setGestureSide} />
              </Field>
              <Field label={`强度 ${fixed(gestureIntensity, 2)}`}>
                <Slider value={gestureIntensity} min={0} max={1} step={0.05} showValue onChange={setGestureIntensity} />
              </Field>
            </Grid>
            <Button tone="info" disabled={busy} onClick={() => run("body_gesture", {
              name: gestureName,
              side: gestureSide,
              intensity: gestureIntensity,
            })}>播放程序化手势</Button>
            <Divider />
            <Text>语义表达优先选择真实 VMD；没有匹配时回退到程序化覆盖层。舞蹈、序列和抓取中的全身动作会受到保护。</Text>
            <Grid cols={3}>
              <Field label="身体动作意图">
                <Select value={expressionIntent} options={expressionOptions} onChange={setExpressionIntent} />
              </Field>
              <Field label="侧别">
                <Select value={expressionSide} options={[
                  { value: "auto", label: "自动选择" },
                  ...sideOptions,
                ]} onChange={setExpressionSide} />
              </Field>
              <Field label={`强度 ${fixed(expressionIntensity, 2)}`}>
                <Slider value={expressionIntensity} min={0} max={1} step={0.05} showValue onChange={setExpressionIntensity} />
              </Field>
            </Grid>
            <Button tone="success" disabled={busy} onClick={() => run("body_express", {
              intent: expressionIntent,
              side: expressionSide,
              intensity: expressionIntensity,
            })}>请求身体语义动作</Button>
          </Stack>
        </Card>

        <Card title="伸手抓取测试">
          <Stack>
            <Grid cols={2}>
              <Field label="手部">
                <Select value={reachSide} options={sideOptions.slice(0, 2)} onChange={setReachSide} />
              </Field>
              <Field label="高度">
                <Select value={reachHeight} options={[
                  { value: "waist", label: "腰部" },
                  { value: "chest", label: "胸口" },
                  { value: "head", label: "头部" },
                ]} onChange={setReachHeight} />
              </Field>
              <Field label="方向">
                <Select value={reachDirection} options={[
                  { value: "forward", label: "向前" },
                  { value: "inward", label: "向内" },
                  { value: "outward", label: "向外" },
                ]} onChange={setReachDirection} />
              </Field>
              <Field label={`距离 ${fixed(reachDistance, 2)} m`}>
                <Slider value={reachDistance} min={0.15} max={0.7} step={0.05} showValue onChange={setReachDistance} />
              </Field>
              <Field label="动作时间 ms">
                <NumberInput value={reachDuration} min={100} max={5000} step={50} onChange={(value) => setReachDuration(Number(value))} />
              </Field>
            </Grid>
            <Button tone="warning" disabled={busy} onClick={() => run("body_reach_and_grab", {
              side: reachSide,
              height: reachHeight,
              direction: reachDirection,
              distance_m: reachDistance,
              duration_ms: reachDuration,
            })}>伸手并触发 Grip + OSC Grab</Button>
            <Alert tone="info">该测试只能确认输入已发送，不能确认 VRChat Pickup 已经附着。</Alert>
          </Stack>
        </Card>
      </Grid>

      {/* 播放按钮已经去掉：动作选片交给 body_express 的状态机，面板不再手点片段。
          但目录诊断留着——body_express 挑不到片会静默回退到程序化覆盖层，
          只有这里的「未烘焙」「元数据错误」能说明它为什么挑不到。 */}
      <Card title=".nya 动作目录">
        {clips.length > 0 ? (
          <Stack>
            <KeyValue
              items={[
                { key: "total", label: "可用动作", value: clips.length },
                { key: "indexed", label: "已索引", value: state.clips?.indexed_count || 0 },
                { key: "unindexed", label: "待首次解析", value: state.clips?.unindexed_count || 0 },
                { key: "resident", label: "内存缓存", value: (state.clips?.cache?.resident_clips || []).join(", ") || "无" },
                { key: "lastParse", label: "上次解析", value: `${fixed(state.clips?.cache?.last_parse_ms, 0)} ms` },
                { key: "metadata", label: "语义元数据", value: state.clips?.motion_catalog?.entries?.length || 0 },
              ]}
            />
            <Text>未索引的大动作会在首次播放时后台解析；期间界面仍可刷新，后续播放直接使用缓存。</Text>
          </Stack>
        ) : (
          <Alert tone="warning">motions 目录中没有有效动作，body_express 只能走程序化覆盖层。</Alert>
        )}
        {invalidClips.length > 0 ? <Alert tone="danger">无效动作：{invalidClips.map((clip) => `${clip.name}: ${clip.error}`).join("；")}</Alert> : null}
        {(state.clips?.motion_catalog?.errors || []).length > 0 ? <Alert tone="danger">动作元数据错误：{state.clips?.motion_catalog?.errors?.join("；")}</Alert> : null}
        {(state.clips?.motion_catalog?.missing_clips || []).length > 0 ? <Alert tone="warning">尚未烘焙：{state.clips?.motion_catalog?.missing_clips?.join("、")}</Alert> : null}
      </Card>

      <Card title="VRChat 输入脉冲">
        <Stack>
          <Grid cols={3}>
            <Field label="输入">
              <Select value={inputAction} options={[
                { value: "grab", label: "Grab" },
                { value: "use", label: "Use" },
                { value: "drop", label: "Drop" },
              ]} onChange={setInputAction} />
            </Field>
            <Field label="手部">
              <Select value={inputSide} options={sideOptions.slice(0, 2)} onChange={setInputSide} />
            </Field>
            <Field label="按住 ms">
              <NumberInput value={inputHold} min={20} max={1000} step={10} onChange={(value) => setInputHold(Number(value))} />
            </Field>
          </Grid>
          <Button tone="warning" disabled={busy} onClick={() => run("body_vrchat_input", {
            action: inputAction,
            side: inputSide,
            hold_ms: inputHold,
          })}>发送并自动释放</Button>
          <Text>VRChat 必须启用 OSC；Grab、Use、Drop 的部分行为只在 VR 模式有效。</Text>
        </Stack>
      </Card>

      <Card title="聊天框转发">
        <Stack>
          {/* 只转角色说出口的那句。宿主同时抄了「她收到的指令」和「她说出的回复」，
              指令承载的是用户原话，转发它等于把私聊广播给周围所有玩家。 */}
          <Switch
            checked={Boolean(chatboxRelay.enabled)}
            disabled={busy || !panelAction}
            label={chatboxRelay.enabled ? "聊天框转发：已开启" : "聊天框转发：已关闭"}
            onChange={toggle("body_chatbox_relay_enable", "body_chatbox_relay_disable")}
          />
          <Text>
            把她真正说出口的话发送到 VRChat 聊天框（/chatbox/input），周围玩家可见。
            只转发角色发言，不转发用户的原话；超出 144 字符的部分会被截断。
          </Text>
          <KeyValue
            items={[
              { key: "forwarded", label: "已转发", value: `${chatboxRelay.forwarded_count ?? 0} 句` },
              { key: "skipped", label: "已跳过", value: `${chatboxRelay.skipped_count ?? 0} 条（非角色发言或无正文）` },
              { key: "truncated", label: "已截断", value: `${chatboxRelay.truncated_count ?? 0} 句` },
              { key: "failures", label: "发送失败", value: chatboxRelay.send_failure_count ?? 0 },
              { key: "poll", label: "轮询次数", value: `${chatboxRelay.poll_count ?? 0}（间隔 ${fixed(chatboxRelay.poll_interval_s, 1)} s）` },
              { key: "last", label: "最近转发", value: timestamp(chatboxRelay.last_forwarded_at_unix) },
              { key: "thread", label: "轮询线程", value: chatboxRelay.thread_alive ? "运行中" : "未运行" },
            ]}
          />
          {chatboxRelay.last_text ? <Text>最近一句：{String(chatboxRelay.last_text)}</Text> : null}
          {/* 宿主不可用与 OSC 发送失败是两件事：前者说明对话总线没连上，后者说明
              文本没发进 VRChat。合成一条会让排查时选错方向。 */}
          {chatboxRelay.last_source_error ? (
            <Alert tone="warning">对话总线读取失败：{String(chatboxRelay.last_source_error)}</Alert>
          ) : null}
          {chatboxRelay.last_error ? <Alert tone="danger">聊天框发送失败：{String(chatboxRelay.last_error)}</Alert> : null}
          {!osc.enabled ? <Alert tone="info">VRChat OSC 已禁用，转发不会生效。请在插件配置中启用 vrchat_osc。</Alert> : null}
        </Stack>
      </Card>

      <Grid cols={2}>
        <Card title="身体自知快照">
          <JsonView data={{ behavior, idle_relay: idleRelay, motion: awareness.motion, pose: awareness.pose, transition: awareness.transition }} />
        </Card>
        <Card title="OSC 参数回传">
          <JsonView data={{ avatar_id: osc.avatar_id, connection: osc.connection, motion: oscMotion, parameters: osc.parameters || {} }} />
        </Card>
      </Grid>

      <Card title="调试命令日志">
        <Stack>
          <LogViewer text={logText} autoScroll deps={[logText]} />
          <Button onClick={() => { setClientLog([]) }}>清除本地结果</Button>
        </Stack>
      </Card>
    </Page>
  )
}
