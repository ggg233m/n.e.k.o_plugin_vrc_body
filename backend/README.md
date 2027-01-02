# VRChat Embody 独立后端
> 架构总览与启动流程见根 [`README.md`](../README.md)；本文只讲独立后端自己。

本目录是身体控制器的粗粒度运行时边界，刻意设计为一个后端进程，而不是多个
微服务。

## 内容

- `service.py` 持有长期运行的调度器、AnyaDance UDP 输出、VMC 待机中转、
  可选的 ARDY 动作桥接、VRChat OSC、VRChat 日志追踪、驱动遥测、动作片段加载和世界状态。
- `process.py` 通过带认证的本机回环 HTTP 暴露服务。它支持 JSON/TOML 配置文件，
  可用 `--offline`/`--dry-run` 关闭 VMC、VRChat OSC、驱动遥测和 AnyaDance UDP，
  直接启动开发后端；完全省略配置时也默认使用该安全模式。
- `standalone_ui/` 是后端自己托管的零构建 Web 控制台。它不依赖 N.E.K.O UI，
  可以查看视觉/稳定 ID/导航状态、手动授权与提交目标，并保存独立运行覆盖配置。
- [Python SDK](../sdk/python/README.md) 通过 HTTP 和 SSE 访问后端。[N.E.K.O 适配器](../integrations/neko/body_client.py) 在此基础上处理宿主配置和旧版托管进程。
- `debug_cli.py` 是不依赖 SDK 的实时调试命令行，可以读取状态、注入世界观测、
  提交动作、创建高层计划、注入反馈和停止后端。
- `cognition.py` 保存有界的观测、状态新鲜度/置信度、严格计划 JSON 和执行反馈；
  它不进入 AnyaDance 的 120 Hz 控制线程，主 LLM 通过世界 delta 桥接接收主动摘要。
- `autonomy.py` 只管理手动授权、会话 TTL、世界新鲜度和急停释放；它不会绕过
  调度器盲目移动，也不会自动执行好友、邀请或世界切换。
- `adapters.py` 汇集调度器、VMC、OSC、遥测、配置和动作片段库。
  仅启用宿主 VMC 管理时加载 `host_vmc.py`。
- `vision.py` 与 `world_state.py` 是无模型依赖的感知状态基础模块；其中
  `FrameSource`/`FrameDetector`/`VisionWorker` 组成后端内采集接缝。独立配置默认通过
  `OpenVRFrameSource` 读取 SteamVR 左眼，旧 `wgc` 配置也映射到 `openvr`。
  `DesktopMirrorFrameSource`
  会自动探测 DXGI 适配器/输出，失败后按物理显示器回退 MSS；DXcam 还会在可用时尝试
  WinRT 后端。每个候选输出的错误会出现在 `/perception` 的 `source.backends` 和
  `candidate_errors` 中，不再把所有失败压缩成一个 BitBlt 错误。桌面镜像类采集配置
  `window_title` 后，`WindowTrackedFrameSource` 会按 `window_track_interval_ms` 重新
  解析窗口矩形，只在矩形真的变化时重建内部采集源（DXcam/MSS 的区域在构造时固定，
  没有改区域的接口）；窗口暂时找不到时保留上一次的矩形，不回退全屏。真正的本地检测器是
  `local_perception.OpenVinoLocalDetector`；`vision.OpenVinoLocalDetector` 只是注入式
  `infer` 的适配壳，自己不加载任何图，其 `status()` 因此不声明模型列表。
  `OpenAICompatibleSemanticBackend` 是可插拔的 VLM 接缝，不会在缺少
  依赖时伪造检测。外部 detector 只需实现 `status()` 与
  `observe(frame, now=...)`，再通过 `BackendService.attach_vision()` 注入。
  worker 使用有界 latest-frame 队列，掉帧优先于堆积，不进入 120 Hz 控制线程。
- `MssFrameSource` 保持按需懒加载（`mss` 未列入项目正式依赖）；`DxcamFrameSource` 使用
  `pyproject.toml` 已声明的 `dxcam[winrt]`。缺少对应捕获库时后端仍可启动，并在采集
  状态中报告 `available=false`。不要从兄弟插件项目导入截图服务，避免把 SDK 依赖带回独立后端。

## 采集环境

独立后端以仓库根目录 `.venv` 为准（当前解释器为 CPython 3.12.9；实际版本与已装包以
`.venv\Scripts\python.exe` 为准）。当前 `.venv` 里 `onnxruntime`、`cv2`
（`opencv-contrib-python-headless`）和 `dxcam` 可用，`mss` 未安装；不要用系统 Python 跑探针，
否则采集/检测结果不可比。`onnxruntime` 由宿主 Python 环境提供、不进插件 `vendor/`
（见 `INSTALL.md`）。

- `DesktopMirrorFrameSource` 名义上是「DXcam 失败回退 MSS」，但当前环境里 **实际只有
  DXcam 一条腿**——MSS 那一路会得到 `ModuleNotFoundError`。排查采集问题时不要假设有回退兜底。
  （2026-08 的原始采集环境记录已过时；现在不再写死 Python 小版本与 cv2 缺失结论。）

**不要"顺手补装 mss 恢复双后端"。** 实测过：窗口被拖出屏幕边缘时 MSS 确实能出帧，
但越界的那部分是**纯黑填充**（`mean=0.00 / std=0.00 / unique=1`），等于把假像素喂给
检测器，还会顺带稀释 `apparent_height`。这种"回退成功"比直接失败更危险，正是
「不可违反的约束」第 1 条要防的东西。真正的修法是把窗口矩形夹到虚拟桌面内
（`find_window_region` 已实现，并通过 `window_clamped` / `window_clamped_px` 报告
夹掉了多少）。

⚠️ `process.py` 的 `--offline`/`--dry-run` 会强制 `vision.enabled=False`
（见 `process.py` 中 offline 分支）。用它启动后 `frames_captured` 恒为 0——那是
视觉被关掉，不是采集坏了。验证采集时**不能带 `--offline`**。

独立服务使用 `backend` 包。运行代码全部位于本目录，包括配置解析、动作、姿态、协议、OSC 和控制台。独立部署时带上根目录的 `body.toml`，根据启用的功能提供模型、动作资源和依赖。后端不导入仓库根目录的 Python 文件、插件 SDK 或研究目录。

## 实时开发

### 脱离 N.E.K.O 运行

在项目根目录启动服务。无需设置模型密钥即可打开控制台。

```powershell
.\.venv\Scripts\python.exe -m backend --open-ui
```

- 模块入口等价于 `python backend/process.py --standalone`。直接运行旧脚本且不提供任何配置仍会进入离线模式。
- 默认配置为 `<config-dir>/body.toml`。仅缺少该文件时兼容旧目录的 `plugin.toml` 并提示迁移。解析失败会停止启动。
- 可用 `--config-file` 或 `--config-json` 指定另一份基础配置。独立模式再叠加 `<state-dir>/backend.settings.json`，最后应用 `--offline`。状态目录默认等于配置目录。实际来源可查看启动日志的 `config_source` 或 `GET /config` 的 `source`。
- `backend/config.py` 的 `BodyConfig` 只负责身体服务参数。`integrations/neko/plugin_config.py` 单独校验连接、聊天转发、取图预算和工具参数。服务令牌由 `--token` 指定，省略时随机生成。
- 默认接收外部 VMC 流，不调用宿主 API。需要自动管理 N.E.K.O 输出时，设置 `[vmc_idle]` 下的 `manage_host_output = true`。
- 默认 `vision.semantic_backend = "none"`。配置 `main_llm` 后由客户端领取并回传语义任务，配置 `openai_compatible` 后由后端按需调用模型。已有本地覆盖优先。该选项不控制 LAS2 或行动大脑。
- 如需临时沿用完整旧参数，使用 `python -m backend --config-file <旧全量包路径>/plugin.toml`。旧版插件的托管子进程仍沿用 `backend/process.py --config-json ...`。

启动日志会输出形如 `http://127.0.0.1:48912/#token=...` 的控制台地址。token 放在
URL fragment 中，不会作为 HTTP 请求参数发送；页面只把它保存在当前浏览器会话，
所有状态和控制 API 仍要求 `X-Neko-Backend-Token`。

### VLA 说明

旧的后端 VLA 策略头（`/policy/state`、`/policy/prompt`、`[policy]` 配置与 `.venv_xpu` worker）
已由提交 `9db1696`（2026-12-21）退役；独立控制台不再提供 VLA 配置或状态入口，也不能再按旧命令
调用 `/policy/*`。当前路线（G5-v5/v7、G6 运行时、Qwen3.5 选型）以及“研究候选、尚未接入发行面”
的边界，见 [`VLA 当前路线与 G5 运行时（2026-12-22）`](../Docs/VLA当前路线与G5运行时（2026-12-22）.md)。

独立控制台分为五页——**总览、视觉与语义、自主控制、配置、世界模型**，支持：

- 显示 OpenVINO 实际设备、语义 worker、内存候选缓存和 revision journal；
- 手动读取最新一张带框画面，不自动轮询图片；
- 启停视觉、启停身体输出、手动授权、停止和提交带 selector/constraints 的目标；
- 配置模型路径、采集窗口、推理间隔、VLM endpoint/model、OSC 和授权时长；
- 世界模型页提供 `/navmesh` 实时建图/导航、`/navmesh/memory` 记忆管理、`/coverage` 覆盖页入口；
  `/navmesh` 页面还提供 LAS2 的“重新拉起 LAS2”“编译加速包”按钮与“语义 3D (VLM)”开关。

配置面板只在点击保存时原子写一次 `backend.settings.json`，不会写视觉帧、候选或
revision 历史。模型、端口和 VLM 改动经过 `BodyConfig` 校验，保存后明确显示
“需要重启”；它不会热拆正在运行的驱动或采集句柄。API key 不进入 JSON，也不通过
`GET /config` 回显，只读取 `VRC_VLM_API_KEY` / `OPENAI_API_KEY`。环境变量中的
endpoint/model 同样优先于面板设置。由 N.E.K.O 通过 `--config-json` 管理的后端也会
提供状态页面，但配置页只读，避免两个宿主争抢配置所有权。

可指定其他覆盖文件或固定 token：

```powershell
.\.venv\Scripts\python.exe backend\process.py --standalone `
  --settings-file .\my-backend.settings.json --port 48912 --token dev
```

### 离线开发

从项目根目录启动一个不连接宿主的开发后端。动作仍会进入调度器，但 UDP 只会
进入 dry-run 计数器，不会发到网络：

```powershell
python -m backend --offline --port 48912 --token dev
```

另一个终端可以直接查看或驱动它：

```powershell
python backend/debug_cli.py --port 48912 --token dev snapshot
python backend/debug_cli.py --port 48912 --token dev ingest --json '{"source":"yolo","entities":[{"id":"button","label":"button","confidence":0.92}]}'
python backend/debug_cli.py --port 48912 --token dev plan --json '{"goal":"举右手","action":"arm_pose","params":{"side":"right","elevation_deg":110}}'
python backend/debug_cli.py --port 48912 --token dev cognition
python backend/debug_cli.py --port 48912 --token dev feedback --json '{"type":"world_changed","data":{"reason":"new_avatar"}}'
python backend/debug_cli.py --port 48912 --token dev action --kind enable --json '{}'
python backend/debug_cli.py --port 48912 --token dev shutdown
```

在没有 N.E.K.O 宿主时，后端也可以直接作为临时宿主使用。`debug_cli.py` 提供
VRChat OSC 的轻量控制入口；它不会自动启用身体输出，第一次使用仍需显式发送
`action --kind enable`：

```powershell
python backend/debug_cli.py --port 48912 --token dev action --kind enable --json '{}'
python backend/debug_cli.py --port 48912 --token dev locomotion --vertical 0.35 --duration-ms 600
python backend/debug_cli.py --port 48912 --token dev turn --horizontal -0.5 --duration-ms 500
python backend/debug_cli.py --port 48912 --token dev input --action grab --side right --hold-ms 100
python backend/debug_cli.py --port 48912 --token dev parameter --name NEKO_Action --value 1
python backend/debug_cli.py --port 48912 --token dev chatbox --text '你好'
python backend/debug_cli.py --port 48912 --token dev stop-movement
python backend/debug_cli.py --port 48912 --token dev controller --side left --control stick --y 0.35 --duration-ms 600
python backend/debug_cli.py --port 48912 --token dev autonomy-arm
python backend/debug_cli.py --port 48912 --token dev autonomy-goal --kind explore --goal "寻找 NPC" --selector-json '{"semantic_type":"npc","min_confidence":0.7}' --constraints-json '{"max_scan_turns":16,"max_forward_axis":0.3}' --based-on-revision 42
python backend/debug_cli.py --port 48912 --token dev autonomy-goal --kind explore --target-id "vision:door:1" --goal "探索这个入口"
python backend/debug_cli.py --port 48912 --token dev autonomy-goal --kind follow --target-id "avatar:session:abcd1234:7" --goal "跟随这个玩家"
python backend/debug_cli.py --port 48912 --token dev autonomy-stop
```

需要同时更新多个控制量时，可使用最多 8 条命令的批量接口；同一轴在批次内以后
出现的值为准，轴命令失败时会自动归零：

```powershell
python backend/debug_cli.py --port 48912 --token dev batch --json '{"commands":[{"kind":"locomotion","vertical":0.35,"horizontal":0.0,"duration_ms":600},{"kind":"turn","horizontal":-0.4,"duration_ms":400}]}'
```

`parameter --value` 使用 JSON 标量解析，因此 `true`、`1` 和 `0.5` 会分别作为
Bool、Int 和 Float 发送；`chatbox` 默认立即显示，使用 `--deferred` 可改为仅在
输入时显示。所有移动轴都有时限，结束时会自动归零；`stop-movement` 和
`cancel-inputs` 可用于手动释放状态。

## ARDY 生成式全身动作（可选，默认关闭）

`backend/config.py` 的 `ArdyMotionConfig` / `[ardy]` 接入外部 ARDY Core40 动作服务；后端用
`backend/ardy_bridge.py`（`ArdyMotionBridge`、`CompositeIdleSource`）和 `backend/ardy_retarget.py`
把生成的 27 关节动作转成 AnyaDance 六点帧。它与 VMC 待机中转组合：**ARDY 启用且服务就绪时优先，
没有新帧、超时或未启用时回退 VMC**；切换按 `crossfade_ms` 做融合。默认 `enabled=false`，不改变
原有 VMC 待机行为。

可选的 Rust 加速模块在 VRC Body 后端进程内处理动作响应和六点映射。可用
`.\.venv\Scripts\python.exe packaging/native_artifacts.py build`（或无 Rust 环境下 `pull`）统一构建/拉取到
`backend/_native/vrc_ardy.dll`，也可单独运行 `cargo build --locked --release --manifest-path native/ardy/Cargo.toml`，
下次启动后端时自动择新加载。已创建动作桥时可在 `GET /ardy/status` 查看 `rust_kernel`。没有构建产物时自动使用 Python，
也可在启动前设置 `VRC_ARDY_RUST=0` 强制使用 Python。外部 ARDY 推理服务无需改动。

```toml
[ardy]
enabled = false                         # 默认关闭；也可用 VRC_ARDY_ENABLED=1/true/yes/on 启用
service_url = "http://127.0.0.1:2346"   # 外部 motion-service（/pcvr/step）
timeout_s = 3.0                         # 0.3–30 s
hmd_stabilize = true
crossfade_ms = 300                      # 0–2000 ms
prefetch_lead_s = 0.90                  # 0.1–1.8 s
stale_after_s = 1.50                    # 0.2–10 s
living_idle = true                      # 待机时周期性轮换活人待机提示词
living_idle_interval_s = 5.5            # 3.0–120 s
default_prompt = "A person stands calmly."  # ≤320 字符
```

- 模型、权重与动作服务不在本仓库/发行包内；需要另行启动兼容的 `motion-service`，默认走本机回环地址。
  `service_url` 可被 `VRC_ARDY_URL` 覆盖；`ardy.enabled` 也可由 `VRC_ARDY_ENABLED` 覆盖开启。
- 运行控制：`GET /ardy/status`；`POST /ardy/mode`（`{"enabled": true|false}`）；`POST /ardy/prompt`
  （临时英文动作提示；`prompt: ""` 清除）；`POST /ardy/reset`。`GET /snapshot` 的 `ardy` 与
  `idle_relay` 字段显示 `enabled`、`service_ready`、`active_source`（`ardy`/`vmc`/`none`）和错误原因。
- 发生推理进程故障或连接中断时，`service_ready` 变为 `false`。`retry_after_s` 显示剩余等待秒数，
  `last_error` 保留到新的推理结果成功转为六点姿态。频繁移动指令不会提前触发重试。
  独立服务只更换推理子进程时继续使用主进程内的历史帧。重新探测时若发现服务 `instance` 变化，
  会放弃旧预取和旧分支，从新的历史开始生成。旧动作过期后仍按原策略回退。
- 原地转身继承落脚位置，局部姿态保留模型的换重心和抬脚动作。转身与普通待机的坐标变换
  不作为平移速度发送。
 - 枢轴补偿总平移有绝对中心包络（`_PIVOT_TOTAL_LIMIT_M`），不再在行走中靠整体平移回中。
   到达站稳后若重定向根偏移/枢轴平移仍超过阈值，ARDY 会用稀疏 `waypoints_local` 根目标和
   `joint_targets` 脚踝/脚尖约束生成一小段自然回中步态（`recenter`），不发送世界移动速度；
   失败或超限时保留小残余，不强行拖脚。
 - `GET /snapshot` 的 `body.offset_diagnostics` 分层显示 `pivot_translation`、
   `retarget_root_offset`、`recenter_local`、输出偏移；`ardy.recenter` 显示回中待处理/播放/尝试次数/
   最近距离与残余。
- 启用 ARDY 且服务就绪时，`body_express(..., motion_prompt="...")` 优先使用 ARDY 生成；否则仍走
  原有动作目录或程序化表达。完整启用步骤、依赖/健康检查、VMC 回退和偏航所有权说明见
  [`ARDY 接入与 VMC 回退（现行）`](../Docs/ARDY接入与VMC回退（现行）.md)。

## 低延迟路径

Hosted 插件的动作、移动和 OSC 调用使用后端的持久 HTTP/1.1 控制连接，避免每次
命令重新建立回环 TCP 连接；后端快照/意识状态从 120 Hz 身体控制线程中降到约 10 Hz
发布，不会让状态深拷贝阻塞姿态帧。`debug_cli.py` 的单次命令仍适合人工调试，不
适合高频循环；高频调用可以使用常驻 JSON-lines 控制会话：

自主目标被接受后，`LocalNavigator` 以约 10 Hz 运行在后端本地。它只接受新鲜、可见、
置信度足够且带方位提示的世界实体；每次只发送 220 ms 左右的受限摇杆脉冲。单帧低置信
或漏检最多复用最后可靠观测 300 ms，宽限到期、观测过期、世界不确定、会话解除或后端
停止时释放输入。它不会调用 LLM 或等待 VLM；面向实体的目标绝不会在没有目标方位时
盲目向前走。只有用户明确提交的 `depart`/`wander` 可以不绑定实体：前者短时后退；
后者必须带上多模态 LLM 根据最新画面选择的 `constraints.turn_deg`，并且只执行最多
3 秒的一条短路段。后台 Agent 若漏传角度，后端只建立 `pending_route` 内存单槽，把配对
画面主动交回主多模态 LLM 调用 `vrc_wander_step(direction=left|forward|right)`；插件会
把调用自动绑定到自己刚注入的精确请求 ID，模型不复制 revision。该协议没有 target_id、
target_ref 或 selector，后端也会显式以 `target_binding=none` 提交 wander，因此不会把
空间方向误绑定成某个角色。任务被替换、取消、超过画面执行期限或请求不匹配时直接拒绝；
在工具返回 `accepted=true` 前不会发送移动输入。导航器负责转向落地、避撞和停车，但绝不
自行选择下一条闲逛路线。
单段结束后宿主只推送一次终态和最新画面，由 LLM 决定下一段、改为接近可见目标或停止。
终态同时附带纯内存 `execution_summary`：分别记录 LLM 请求角度、成功提交的命令累计、
每次 recover 的触发原因/方向/是否提交、计时器重置次数，以及调度器虚拟 HMD 的输出朝向
变化。后者明确标为 `world_observation_verified=false`，不得冒充 VRChat 世界实测朝向。
`GET /snapshot`、`GET /perception`
和 `GET /autonomy` 的 `navigation` 字段会报告当前决策、脉冲计数和停止原因。
普通 Agent 的一次 `approach` 会在后端转换为有限的 `approach_observe`：本地依次完成
获取、朝向、接近、停稳和约 1.8 秒观察，循环内不调用 LLM。只有到达并观察完成、持续
丢失目标或绕行预算耗尽时才增加 `navigation.behavior.outcome_sequence`；宿主据此只推送
一次终态和一张新鲜画面，不会把 10 Hz 控制状态写盘或持续塞进模型上下文。
主 LLM 已完成接近后，若后台 Agent 在 15 秒内又晚到一条无文本、无目标的相同 approach，
后端只返回 `recent_approach_already_completed`，不会创建第二个语义任务或重复移动。
任何朝视觉实体移动的目标都必须由 LLM 从最新叠框画面中明确选择。LLM只提交
`target_ref`（例如 `T2`）与 `frame_revision`，后端把它解析为精确 `target_id`；无目标的
探索请求只停留在观察/规划阶段。本地导航不按 goal 文本、实体标签或
置信度自动选目标，实体暂时消失时也不会回退到同标签目标。目标方位在同侧做 EMA 平滑，明显跨过
中心时立即采用新方向。生产转向发送器把每个新 revision 的比例修正换成“当前 yaw + 修正”
的绝对目标，上一段尚未结束也能安全重定向；同一 revision 仍只发送一次。

OpenVINO 的 person/player/avatar 检测在短期 IoU 跟踪之上启用了会话级外观重识别。
对外实体 ID 是 `avatar:session:<session_token>:<number>`；底层易变的
`openvino:track:<number>` 放在 `attributes.track_entity_id`，重新进入视野后可据此确认
是否发生换轨。导航必须使用实体主 `id`，不要锁定诊断用的 `track_entity_id`。
身份特征只在内存保留，默认 30 分钟，后端重启后重新编号；它不是 VRChat
`usr_`/`avtr_`，相同 Avatar、镜像和大幅换装/视角仍可能产生歧义。

多人场景下，先读取 `world_observe`，再调用 `vrc_vision_frame` 并设置
`overlay=true`。图上的 `T1/T2` 是单帧临时编号；多模态 LLM 只负责从本次候选中排除
看起来像海报、屏幕、镜像或无法判断的目标，再把选中的 `target_ref` 与同次
`frame_revision` 交给 `vrc_autonomy_goal`。后端在有界内存中短期保存 T 编号到稳定 ID
的映射，并在执行前确认该稳定实体当前仍可见；映射过期、revision 不符或目标消失都会
拒绝执行。JPEG 不写临时图片，编号映射不写磁盘，也不增加世界持久化次数。
`overlay.paired!=true`、`drawn=false`、候选为空或 `skew_warning=true` 时保持停止并重新观察。

### 卡墙判据（movement_stalled）

检测器只看画面，永远不会报告「前面有堵墙」；VRChat 内置 Velocity 参数是唯一能区分
「正在前进」和「顶着墙推摇杆」的回传。`VrchatOscBridge.motion_feedback()` 把这些内置
参数汇总成 `body_status` 的 `body.vrchat_osc.motion`（`GET /snapshot` 的 `vrchat_osc.motion`
也带同一份读数）。`VelocityX/Z` 只有角色移动时才回传，所以导航器只接受本次前进命令
之后的新样本，并给起步保留 450 ms；静止或停包会显示 `velocity_feedback_quiet`，OSC 层
不会把历史 0 伪装成当前速度。当前 Avatar 的 X/Z 都曾成功回传后，导航器会设置
`capability_confirmed=true`：此后前进超过起步宽限仍然沉默，就按零速度累计。连续默认
4 tick 沉默或实测水平速度低于 `stall_speed_mps` 时停车，`navigation.last_decision.reason` 变成
`movement_stalled`。水平速度用 `hypot(VelocityX, VelocityZ)`，不含 `VelocityY`——否则
「贴着墙往下滑」会被读成「正在前进」。

判定会闩锁：停下之后速度未知，靠速度自己解不开。导航器会先按有限预算尝试后退/沿
滑行方向转身，预算用尽才把当前实体记为暂时不可达并交还高层决策。
`navigation.stall.detectable=false` 且 `capability_confirmed=false` 表示当前 Avatar 从未
证明支持水平速度回传，「卡墙」这件事根本无法被观测到，**不是「没卡」**；此时判据
失效并放行。Avatar 切换会清空确认状态，不会继承上一个 Avatar 的能力。

> ⚠️ 已实测确认（2026-08-23）：内置参数名有效，`VelocityX/Z` 是 avatar 本地系，且
> 只在角色移动时回传。该 avatar 跑满速度为 `2.6667 m/s`，`y = 0.28`
> 实测约为 `0.8 m/s`，`y = 0.30` 实测约为 `0.8889 m/s`。当前导航在目标框达到
> 停止尺寸的 80% 前使用 `y = 0.60` 巡航，最后 20% 再线性降到 `y = 0.25`；
> 不同 Avatar/世界的阈值仍需真机会话复核。
> 若目标短暂漏检并进入 300 ms 视觉宽限，前进轴会立即限制为 `y = 0.25`，不会
> 按 `y = 0.60` 沿旧画面继续盲走；重新获得新鲜观测后才恢复巡航。
>
> 另外 `motion` 现在还导出 `velocity_x` / `velocity_z` 与 `forward_ratio` / `slip_ratio`。
> 比起只看 `horizontal_speed_mps` 是否塌到 0，这两个比值能区分「正面墙」和「斜撞墙正在
> 滑行」——后者速度模长未必小，但前进分量已经塌了，而滑行方向就是可通行方向。

```powershell
python backend/debug_cli.py --port 48912 --token dev shell
```

然后逐行发送 JSON（每行都会立即返回一行 JSON）：

```json
{"path":"/osc/locomotion","payload":{"vertical":0.35,"horizontal":0.0,"duration_ms":600}}
{"path":"/osc/turn","payload":{"horizontal":-0.4,"duration_ms":400}}
{"path":"/osc/stop_movement","payload":{}}
```

输入 `quit` 或 `exit` 结束会话。

AnyaDance 虚拟 Index 输入使用 `POST /input/axes`、`POST /input/button` 和
`POST /input/release`；同一 UDP 发送线程将控制器叠加到 VMC/动作帧，旧输入采用
latest-wins，轴和按钮到期自动释放。`GET /autonomy`、`POST /autonomy/arm`、
`POST /autonomy/disarm`、`POST /autonomy/goal`、`POST /autonomy/stop` 管理手动授权；
`POST /autonomy/wander-step` 只供宿主把当前配对路线任务原子转换为单段闲逛，不接受人物；
`GET /world/delta?after_revision=N&wait_ms=250` 用 revision 长轮询世界变化。

视觉采集可以在后端运行期间独立启停，不需要重启 AnyaDance/OSC 控制链路：
以下示例假定后端使用 `vision.enabled = true` 的配置启动；`--offline` 会按设计强制
关闭视觉，调用 `start` 时会返回配置禁用原因。

```powershell
# 停止并释放 DXcam/WinRT/MSS 句柄，同时解除自主导航授权
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:48912/vision/stop `
  -Headers @{"X-Neko-Backend-Token"="dev"} -Body '{"reason":"manual_stop"}' `
  -ContentType 'application/json'

# 重新创建 FrameSource 并启动 worker（不会复用已关闭的 source）
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:48912/vision/start `
  -Headers @{"X-Neko-Backend-Token"="dev"} -Body '{}' `
  -ContentType 'application/json'
```

插件侧对应 `client.vision.stop()` 与 `client.vision.start()`。`start` 返回的
`worker` 状态包含实际后端和错误；配置为 `source = "external"` 时，必须先通过
`BackendService.attach_vision()` 注入新的 source，不能把已经停止的外部对象再次使用。
停止视觉会立即解除自主授权，避免没有新画面时继续导航；身体/OSC 后端保持运行。

HTTP 端点对应为 `GET /cognition`、`POST /cognition/plan` 和
`POST /cognition/feedback`。计划只做校验和记录，不会绕过现有安全调度器直接执行；
执行仍必须经过 `/action` 或插件工具。

`POST /world/ingest` 仍支持完整状态回包；高频外部发布者可设置
`"ack_only": true`，只得到 source/frame_id、实体/事件计数和 observation_count，
以及 revision、完整的本批次删除 ID 和删除计数，避免重复传输完整世界快照。
`revision` 与这批变更对应，便于调用方确认删除确认和快照属于同一提交。后端内置
worker 直接写入 `WorldStateStore`，不经过 HTTP。

生命周期来源可以在同一批次提交明确的实体删除：

```json
{
  "source": "vrchat_log",
  "events": [{
    "type": "player_left",
    "target_id": "vrchat:player:usr_123",
    "confidence": 1.0
  }],
  "remove_entity_ids": ["vrchat:player:usr_123"],
  "remove_source": "vrchat_log",
  "ack_only": true
}
```

删除只接受发布者明确给出的 ID；普通检测漏帧不会自动删除实体。带
`remove_entity_ids` 时必须同时提供非空 `remove_source`，它是删除命令的来源所有者
校验，不是可省略的提示字段；`remove_source` 不能单独触发整来源清理。实体
`source` 数组的第一项是 canonical owner，后续项只能表示辅助证据。删除和离开
事件在同一锁区间提交，响应中的 `removed_entity_ids` 和 `revision` 可用于确认
没有幽灵玩家。若世界日志
适配器运行在后端进程内，换世界时可调用
`WorldStateStore.remove_entities_by_source("vrchat_log", prefix="vrchat:player:")`；
若它是独立进程，则应维护自己的玩家 ID 集合并逐个提交删除，不能通过 HTTP 请求
一个无范围的“清空来源”操作。
水位表有界保留（默认至少覆盖一个完整删除批次）；若适配器存在很长的离线队列，
应提高 `WorldStateStore(lifecycle_watermark_limit=...)`，不要依赖过期的旧帧恢复实体。
来源/换世界清理还会移除该来源对应范围内的旧事件，避免上一世界的
`player_joined`/Contact 类事件继续满足 `event_recent` 门禁。

外部 detector 应为每个持续跟踪目标使用稳定 ID。新 detector 应显式调用
`stable_track_entity_id(source, track_id)` 生成不受类别抖动影响的
`{source}:track:{track_id}`；状态层对缺少 `id` 的旧调用仍兼容使用
`stable_entity_id(source, label, track_id)`，但它只适合类别不可变的来源。不要在
未启用 tracking 时按帧生成随机 UUID。

内置 OpenVINO detector 会进一步把 Avatar 类轨迹交给 `AvatarIdentityRegistry`：同一
track 直接延续身份，并为每个身份有界保留最多 6 个正面/侧面/背面外观原型；新 track
优先按最接近的历史视角匹配。外观描述子有两档：配置了
`vision.identity_reid_model_path` 时用 OSNet 外观嵌入（`backend/reid_embedder.py`，
512 维，阈值 `identity_reid_model_similarity`，默认 0.75）；模型缺失或
onnxruntime 不可用时回落颜色/布局直方图（阈值 `identity_reid_similarity`，默认
0.90）。两种向量维度不同、绝不混库，`identity_reid.descriptor` 报出实际生效的
一档，`identity_reid.embedder` 区分「未配置」与「配置了但加载失败」。多个旧模板
同样相似时，优先比较剔除全部人物框后的
4x8 低分辨率背景指纹；背景仍不明确时，仅在 15 秒内检测框几何明显连续，或某个模板的
稳定观测数至少达到其他候选 3 倍时复用。启发式全部失败时还有重复兜底：同帧拿到
不同身份的组合会被记为"确证不同"对（`distinct_pair_count`），打平候选剔除确证对
成员后，若剩余成员的画廊互认（跨画廊相似度过匹配阈值），判定为库内串行重复——
复用最稳身份并把其余吸并进去（`appearance_duplicate_reid`/`merged_identity_count`），
打断"失配→重复→更失配"的增殖循环；确证对成员之间绝不互相顶替，双胞胎场景会
得到一个稳定的"未知是哪一个"桶而不是无限新 ID。其余歧义仍分配新 ID，同一帧
不允许两个轨迹占用同一身份。外观不可提取、功能关闭或类别不是 Avatar 时，会安全
降级为上述
`{source}:track:{track_id}`。`identity_reid` 状态中的 `ambiguous_reused_count`、
`context_reidentified_count`、`geometry_reidentified_count`、
`established_reidentified_count`、`appearance_prototype_count` 和
`context_prototype_count` 可用于区分真正重识别与模板增殖。

视觉轨迹和会话身份只参与当前进程的导航，不进入 `world_memory.json`。外部 detector
发布逐帧观测时应在实体 attributes 中设置 `memory_scope="observation"`；状态层也会
兼容识别旧版 `*:track:*`、`avatar:session:*` 和已知本地检测来源。`GET /perception`
的 `memory.transient_entities_persisted=false` 表示此边界生效，
`memory.persistence_write_count` 可用于确认没有随每个视觉帧重复写盘。

直接接入外部世界日志前必须做字段翻译：日志适配器要把事件映射为 `type`、稳定的
`target_id`、canonical `source`，并在 `player_left` 同批提供 `remove_entity_ids`；
旧版 `{event, detail, at_unix}` 结构不能直接提交，否则会被当作 `unknown` 事件，
也不会触发玩家删除。

独立配置 `body.toml` 启用视觉采集，并将虚拟控制器更新率设为 120 Hz。以下为视觉参数示例。

```toml
[vision]
enabled = true
source = "none"
capture = "openvr"
local_backend = "openvino"
model_path = "models/yolox.xml" # 可选 XML/ONNX 路径，相对于配置目录
labels_path = "models/labels.txt" # 可选；留空时使用 COCO 名称
device = "AUTO" # AUTO / GPU / CPU，取决于已安装的 OpenVINO 插件
onnxruntime_cuda = "auto" # auto / prefer / disabled；只对 ONNX 模型生效
onnxruntime_cuda_device_id = 0 # NVIDIA CUDA device_id
fallback_backend = "none" # 显式设为 "opencv_hog" 可启用降级的仅人形模式
confidence_threshold = 0.35
input_width = 640
input_height = 640
horizontal_fov_deg = 102.45 # 相机水平视场；单一真值源见 config.CAMERA_HORIZONTAL_FOV_DEG
max_detections = 64
# 检测框宽/高占画面的最小比例，用于滤掉几十像素级的高分假阳性。0 关闭对应轴。
# min_box_ratio 是两轴的共同回退值；只写它时两轴同值（旧配置行为不变）。
min_box_ratio = 0.02
min_box_width_ratio = 0.008
min_box_height_ratio = 0.02
semantic_backend = "none" # main_llm / openai_compatible / none / external
semantic_max_per_minute = 30
semantic_main_llm_min_interval_s = 12.0
# 给 agent 看的单槽帧缓存；与 world_state 无关，不产生实体也不产生事件。
frame_cache_interval_s = 1.0
frame_max_width = 960 # 降采样宽度；0 表示不缩放
frame_jpeg_quality = 70
frame_max_per_minute = 10 # agent 主动拉图的滑动窗口上限；0 表示禁止拉图
# -1 自动探测；MSS 的 0 是虚拟桌面，物理显示器从 1 开始。
monitor_index = -1
# -1 自动探测 DXGI 设备/输出；也可以填固定索引排查多 GPU 环境。
dxcam_device_idx = -1
dxcam_output_idx = -1
dxcam_backend = "auto" # auto / dxgi / winrt
# 约 30 Hz 的 WGC/视觉采集轮询；队列为单槽，处理跟不上时丢弃旧帧。
interval_ms = 33
queue_size = 1
lifecycle_watermark_limit = 4096
# capture = "wgc" 时用它取窗口句柄后按窗口捕获（留空等于关闭采集）；桌面镜像类
# 采集则只采集该标题窗口的屏幕矩形，而不是整块显示器。仅限 Windows。
window_title = ""
# 重新解析窗口矩形的间隔（毫秒）；0 表示只在启动时解析一次。对 wgc 无效。
window_track_interval_ms = 5000
```

配置只描述 worker，不下载模型。启用视觉后，即使模型暂缺也可以用
`capture_only=true` 运行采集诊断；这时世界仍是 unknown，不会产生实体。配置了
`model_path` 后，后端会在独立视觉 worker 中加载模型。ONNX 的自动优先级为
OpenVINO NPU/GPU → ONNX Runtime CUDA（可选）→ OpenVINO CPU → ONNX Runtime
CPU → OpenCV DNN。`onnxruntime_cuda = "auto"` 只负责探测，不构成硬依赖；设为
`prefer` 可让 CUDA 抢在 OpenVINO NPU/GPU 前（适合 Intel 核显 + NVIDIA 独显）；环境里
没有 `onnxruntime-gpu`、CUDA/cuDNN 动态库不匹配或 Session 创建失败时，原因会出现在
`/perception` 的 `onnxruntime.cuda_error`，然后继续 CPU 回落。设置为 `disabled` 可
完全跳过探测。常见 YOLO/SSD 输出会被归一化为带稳定 track ID 的实体；
`attributes.bearing_deg` 和屏幕几何关系可以供本地导航使用，但没有深度模型时距离
仍然是 unknown。OpenVINO 模型包、VLM endpoint 和 API key 由部署环境提供（VLM
endpoint 可用 `VRC_VLM_ENDPOINT`、模型用 `VRC_VLM_MODEL`），没有运行时或模型时
`/perception` 会明确报告 `available=false`，不会注入占位实体。若暂时没有模型，
只能显式设置 `fallback_backend = "opencv_hog"`；该路径仅检测行人并标记
`degraded=true`，不识别玩家身份，也不产生通用物体或距离结论。

检测结果在进入跟踪器之前会先过一道最小尺寸过滤。实测真实帧里出现过 27×27 px 的
0.9 分框：跟踪器会给它分配实体 ID，导航器再用 `apparent_height` 反推距离，于是把
噪点当成一个站在很远处的人——比漏检更糟，因为它会主动驱动动作。

宽高分开设阈值（`min_box_width_ratio` 默认 0.8%、`min_box_height_ratio` 默认 2%），
因为站立的人在画面里是高而窄的：共用一个 2% 时总是宽度先卡，1920 宽下要求最小宽
38 px，按人体长宽比反推，能进入世界的最小 `apparent_height` 已经有 7%~11%，而导航
器的目标是 0.55——房间对面的人会和噪点一起被裁掉。放松宽阈值让高度成为主判据；
两条边仍然都要过关，所以墙缝和 UI 边框这类细长误检照样被挡住。

`min_box_ratio` 是两轴的共同回退值，只设置它时两轴同值，旧配置行为不变。排查漏检
时可以把相应的值设为 0 关闭该轴的过滤。当前生效值会出现在 `/perception` 的检测器
状态里（`min_box_width_ratio` / `min_box_height_ratio`）。

### 给 agent 看的帧（`GET /vision/frame`）

检测器只回答「有几个人、在哪个方位」。要确认对方是谁、菜单开着没、界面上写了什么，
需要让 agent 亲眼看画面。这条路径和 `world_state` 完全分离：帧不产生实体、不产生
事件，也**不能**用来满足 `body_reach_and_grab` 的 `preconditions`——那条路仍然只认
检测器给出的 `entity_id` 与置信度。从像素得出的结论一律是低置信视觉猜测。

`VisionRuntime` 持有一个单槽最新帧缓存，由采集 worker 自己的消费线程在
`process_frame` 里填充，位置在 `_release_frame` 之前（句柄一旦释放就编码不了了），
并按 `frame_cache_interval_s` 限流。存最新一帧而不是队列，是因为过期的画面比没有
画面更危险：agent 会把它当成现在。

`GET /vision/frame?max_age_ms=N` 返回 `data_base64` 与 `age_ms`；采集已停止、还没有
帧、或缓存超过 `max_age_ms` 时返回 `available=false` 并给出 `reason`
（`capture_stopped` / `no_frame_cached` / `frame_stale`），不会退而求其次给旧画面。
编码失败只记进 `frame_cache.last_error` 并让这次拉取报不可用，绝不打断采集——看不到
图是降级，掉帧才是故障。

### 在线 navmesh（`/worldmodel/navmesh`）

`POST /worldmodel/navmesh/start` 打开 OpenVR 会话（SteamVR 镜像双目 + HMD 朝向），
边走边建二维可行走栅格；`stop` 关闭会话。显式 start 之前不占用 SteamVR。

* 位姿：OSC `VelocityX/Z` 零阶保持积分 × HMD 朝向（航位推算，20 Hz），再由
  `nav_loop.LoopCloser` 做回环（ORB + 双目 PnP，只修平移；PnP 相对 yaw 必须与 HMD 一致）。
* 地图：`nav_mapping.KeyframeGridMapper` 按关键帧融合双目点云，三态 free / occupied / unknown；
  unknown 永远不当作可通行。`[navmesh]` 的 `stereo_backend` 默认 `las2`，缺 `.venv_las`/GPU/
  权重或加载失败时回退 `sgbm`（见下文「LAS2 双目后端」）。
* 控制：基础入口 `goto`（地图系 `x/y`）、`explore`（前沿探索）、`cancel`；另有
  `GET /worldmodel/navmesh/brief` / `POST /worldmodel/navmesh/act` 高层接口（见下；插件方法体
  `vrc_nav_brief` / `vrc_nav_act` 在 2026-12-23 收口后未注册进任何工具/调试枚举，主模型经
  `body_goal` 委派中层大脑）。未 arm、双目或位姿过期、其它自主目标在执行时
  一律不动；双目断了就停（没有近距急停不能盲走）。
* 记忆与语义：`[navmesh.memory]` 按世界保存关键帧记忆并默认开启；`[navmesh.semantic]` 为默认关闭的
  在线增量 3D 语义 OBB / 云端 VLM 层（在 `/navmesh` 页按需开启）。VLM 输出默认只走软代价、不直接写
  硬障碍；费用、隐私和配置边界见专题文档。

`GET /worldmodel/navmesh` 返回状态（含 `vrchat_log` 字段），`?grid=1` 附带栅格。全部沿用后端 token 鉴权。
地图坐标是自建地图系（追踪米），不是 VRChat 世界坐标。

#### Rust 原生导航内核（必选）与二进制产物分发

导航热路径（二维网格测地距离、目标早停加权 Dijkstra、前沿边缘邻域腐蚀、射线体素化/散射/看穿否决、
累加器稀疏散射与 BoW 硬件 popcount 量化）统一由 `native/nav`（`vrc_nav.dll`）在释放 Python GIL
下执行，生产代码不再维护第二份 Python 热路径实现。`backend/nav_native.py` 会在
`backend/_native/`（发行包内置 / 预编译同步目录，已被 `.gitignore` 忽略，不进入主分支历史）与
`native/nav/target/release/` 之间自动加载较新的库文件；缺失或 ABI 不兼容时调用即抛出明确指引异常。

**`master` 与 `native-bin` 分支关系**：
- `master` 只保存源码，永远不含 `.dll`；
- `native-bin` 是与 `master` 无共同祖先的**单提交孤儿分支（orphan branch）**，只放按平台分目录的最新编译产物
  （如 `windows-x64/vrc_nav.dll`、`vrc_ardy.dll`、`manifest.json`，其中 `manifest.json` 记录产物 `sha256` 与对应源码哈希 `source_sha256`）；
- 每次 `publish` 都会用 Git 底层对象命令生成一个 0 父提交的新根提交并覆盖 `native-bin` 指针，
  历史深度恒为 `1`（旧 DLL 随 GC 回收，不占仓库历史空间），且 `publish` / `pull` 全程不切换当前工作区分支。

产物构建、校验与无历史膨胀分发统一由 `packaging/native_artifacts.py` 管理：

```powershell
# 有 Rust 工具链的机器：本地编译并写入 backend/_native/（同时打包可选 vrc_ardy.dll）
.\.venv\Scripts\python.exe packaging/native_artifacts.py build
# 检查本地产物、manifest 与源码哈希是否一致
.\.venv\Scripts\python.exe packaging/native_artifacts.py status
# 仅在修改 native/nav 或 native/ardy 后：刷新单提交孤儿分支 native-bin 并强推覆盖远端
.\.venv\Scripts\python.exe packaging/native_artifacts.py publish --push
# 无 Rust 的开发机：检出 master 后浅拉取（--depth=1）并校验 SHA-256 到 backend/_native/
.\.venv\Scripts\python.exe packaging/native_artifacts.py pull
# 可选：安装本地 pre-push 提醒钩子（远端 native-bin 落后时仅打印提醒，不拦截推送、不自动强推）
.\.venv\Scripts\python.exe packaging/native_artifacts.py install-hook
```

`packaging/build_neko.py` 打包 `.neko-plugin` 时会自动把 `backend/_native/` 下的编译产物与
`manifest.json` 打进包内（最终用户安装插件后无需 Rust，也不需要拉取 `native-bin`），
`packaging/verify_runtime.py` 会验收 `nav_native.STATUS == "ready"` 且原生内核可执行。
在 `GET /worldmodel/navmesh` 中 `rust_dijkstra` 为 `ready` 表示库已就绪。
`packaging/native_artifacts.py` 在 Windows 下替换已被运行中进程锁定的 DLL 时会自动改名让位。

#### Agent 工具面与新增接口

后端提供在线建图接口：`GET /worldmodel/navmesh/brief`（一跳读取地标、玩家名单、可选 3D SoM/俯视图与
历史记忆检索）与 `POST /worldmodel/navmesh/act`（统一 `goto` / `find_and_goto` / `follow` /
`approach_player` / `explore` / `cancel`；支持 `mark`、`query`、`zone`、`frontier`、`direction`、`player`
等定位）。2026-12-23 收口主对话工具面后，插件侧主模型改由 `body_goal` 委派中层大脑调用这些接口；
[插件入口](../integrations/neko/__init__.py) 的 `vrc_nav_brief` / `vrc_nav_act` 方法体仍在，但不在 `@llm_tool`、`debug_command`、
`panel_command` 任何枚举里（2026-12-30 复核），Agent 当前不能直接调。参数、权限与终态见
[NavMesh Agent 工具面与当前能力（现行）](../Docs/NavMesh-Agent工具面与当前能力（现行）.md)。

其它读接口：
`GET /worldmodel/navmesh/{frontiers,zones,context,events,som,recall_kf,coverage,landmarks,memory}`
以及 `GET /worldmodel/navmesh/memory/{sessions,session,thumb}`。

写接口：
`POST /worldmodel/navmesh/{start,stop,goto,goto_relative,goto_landmark,goto_frontier,goto_zone}`、
`POST /worldmodel/navmesh/{explore,find_and_goto,follow,act,cancel}`、
`POST /worldmodel/navmesh/memory/{update,delete,prune}`，LAS2 的
`POST /worldmodel/navmesh/las2/restart`、`POST /worldmodel/navmesh/las2/aoti/build`，以及运动控制模式
`POST /worldmodel/navmesh/locomotion_mode`（带 `mode` 切换 `legacy`/`shadow`/`unified`、不带则读状态；
仅静止无目标时允许切换）、`POST /worldmodel/navmesh/locomotion_rollback`（回退 `legacy`）。
启动默认模式由环境变量 `VRC_NAVMESH_LOCOMOTION_MODE` 决定，默认 `unified`
（`backend/locomotion.py::LocomotionController`；`goto`/`goto_relative` 由它接管限速与收步）。
3D 语义 OBB / 云端 VLM 的环境变量（`G6_VLM_*`、`OPENAI_*`、`VRC_SEMANTIC_VLM_*` 或根 `.env`）、
限流与危险区护栏见 [在线 3D 语义 OBB 与云端 VLM 运维（现行）](../Docs/在线3D语义OBB与云端VLM运维（现行）.md)。

#### 内置 VRChat 日志玩家名单

独立后端在非 dry-run 时默认启动 `backend/vrchat_log.py::VRChatLogWatcher`，只读尾随 VRChat 的
`output_log_*.txt`（`VRC_LOG_DIR` 可覆盖目录，`VRC_DISABLE_LOG_WATCHER=1` 可关闭）。它维护
`vrchat:player:<id>` 实体、切房清理和 `vrchat_log` 来源水位，供 NavMesh `brief` 接口、镜面倒影/幽灵
玩家过滤等消费。日志目录不存在或 VRChat 未运行时只会是 inactive，不影响视觉链路；状态见
`GET /worldmodel/navmesh` 的 `vrchat_log`。

### 合并到当前对话的主 LLM 语义任务

`semantic_backend="main_llm"` 不调用外部 endpoint。selector 尚未解决时，运行时从
最新帧/检测配对建立一个有 TTL 的内存单槽。插件通过
`GET /semantic/request?after_request_id=...` 取走任务并以被动 `read` 消息注入宿主已有
对话，因此取图本身不会触发额外模型回合。响应包含 `request_id`、`revision`、叠框候选
和 `data_base64`；同一 pending ID 不会按帧重复返回给同一插件游标。

目标停止、解除武装或达到总时限时，后端立即释放图片单槽并为最后一个 request ID
保留一条轻量内存取消标记。插件用相同 `coalesce_key` 发送无图片取消消息，覆盖宿主中
尚未消费的旧回调；因此晚到的下一次聊天不会看到十几分钟前的 VRChat 画面，也不会
继续调用已失效的 `vrc_semantic_commit`。取消标记和图片都不写磁盘。

主多模态 LLM 在正常聊天回合内调用 `vrc_semantic_commit`，插件转发到
`POST /semantic/commit`：

```json
{
  "request_id": "semantic-request:abcd:1",
  "frame_revision": 42,
  "entities": [
    {
      "target_id": "avatar:session:abcd:3",
      "semantic_type": "npc",
      "label": "白衣 NPC",
      "confidence": 0.92
    }
  ]
}
```

已有检测框必须使用本任务中的完整 `target_id`；本地 detector 漏框时才允许提交归一化
`bbox`。后端拒绝错 request ID、错 revision、超时结果和不属于该帧的 target ID。提交只
更新会话级语义候选缓存，不把十秒前的位置直接写回世界；下一帧本地检测重新看到同一
稳定 ID 后才附加 `semantic_type`。图片、裁剪和候选均有界驻留内存，不写临时文件。

没有接入端提供语义结果时，可在 Web UI 关闭此功能或切换为 `openai_compatible`。该模式继续使用 endpoint/model/API key 与独立异步 worker。

N.E.K.O 普通插件执行器可通过 `POST /autonomy/intent` 一次提交 `find`、`approach`、
`follow`、`stop` 或 `status`。该高层入口不会绕过手动 arm：未授权时明确返回
`manual_arm_required`。其中 `approach` 会转换为一次有限的“接近并观察”，`follow`
才是持续目标。`approach/follow` 省略精确 ID 时，当前画面恰好存在一个
匹配且 `semantic_verified=true` 的目标会直接绑定；只有未确认的本地 `person`
轨迹时返回 `semantic_target_pending`，把配对画面交给宿主主多模态模型；此时外层
`accepted=false`、`semantic_request_accepted=true`、`movement_started=false`，避免宿主
把“图片任务已创建”误读成“角色已移动”。模型提交唯一匹配分类后，后端自动续接原意图，
不需要第二次移动调用；只有 `pending_navigation.accepted=true` 才表示移动真正开始。语义
请求超时会产生一次 `movement_not_started` 结果，不再静默取消。多人场景仍返回
`target_choice_required`，禁止本地代码擅自替 LLM 选人。

运行时层面 `max_age_ms <= 0` 表示不限龄，这是留给内部调用方的逃生口；`BackendService`
和 LLM 工具都把下限抬到 250 ms，否则「要最新的画面」写成 0 反而会拿到最旧的一张。

Windows 上若 DXGI 返回 `0x80070005`，`dxcam[winrt]` 已列入 `pyproject.toml` 正式依赖并随发行包提供；
`dxcam_backend = "auto"` 会在 DXGI 被拒时尝试 WinRT 合成器捕获，不需要再手动 `pip install --user`。
该路径不需要把后端提升为管理员；如果目标窗口属于受保护内容，仍可能不可捕获，状态会保留在
`source.backends`。`mss` 未列入项目正式依赖，当前默认采集环境只有 DXcam 一条腿；可选 OBS 桥见
[OBS_CAPTURE.md](OBS_CAPTURE.md)。

当前核心不内置 Contact 事件总线、Autonomy 反射规划或浏览器视觉桥。ARDY 动作生成是可选的外部
sidecar 服务（默认关闭，见上文「ARDY 生成式全身动作」），不会改变默认调度行为；VRChat 日志追踪
由内置的 `backend/vrchat_log.py` 提供（见「内置 VRChat 日志玩家名单」），不等同于 Contact 总线。

## 世界状态动作门禁

计划步骤与 `POST /action` 都可以显式声明 `preconditions`。未声明时保持原有动作
行为；声明后，认知层会在规划第一步和实际提交前分别检查一次。支持的条件为：

- `world_available`：存在未过期的世界观测，可用 `max_age_ms` 进一步限制新鲜度；
- `entity_visible`：按稳定 `entity_id` 检查可见性，并可约束 `source`、`label`、
  `state`、`min_confidence` 和 `max_age_ms`；
- `event_recent`：按 `event_type` 检查近期事件，并可约束 `target_id`、`source`、
  `min_confidence` 和 `max_age_ms`。

`entity_visible` 和 `event_recent` 未显式填写 `min_confidence` 时默认使用 `0.5`；
`event_recent` 未填写 `max_age_ms` 时默认使用 `2000` 毫秒。实体过期仍以各实体自己的
`ttl_s` 为准。紧急/安全控制动作 `stop`、`disable`、`reset`、`cancel` 永远不会被
视觉门禁阻止；若错误地携带了前置条件，响应会标记
`precondition_check.bypassed: true`。

检测器发布的实体 ID 应采用 `{source}:{track_id}` 或
`{source}:{class}:{track_id}`，并在连续帧之间保持稳定。一个带视觉门禁的动作请求示例：

```json
{
  "kind": "reach_and_grab",
  "params": {"side": "right"},
  "preconditions": [
    {
      "kind": "entity_visible",
      "entity_id": "yolo:track:7",
      "source": "yolo",
      "min_confidence": 0.8,
      "max_age_ms": 500
    }
  ]
}
```

失败响应包含 `reason_code: "world_precondition_failed"`、`replan_required: true`
及逐项 `precondition_check.failures`。门禁只读取世界状态快照，不进入或阻塞 120 Hz
身体调度线程。多步计划在创建时只预检当前第一步；后续每一步仍须在提交执行时携带
自身的 `preconditions`，以免把前一步尚未产生的世界变化误判为失败。
### WGC/OSC 时间对齐

视觉帧使用 `VisionWorker` 采集时记录的 `captured_at`（`time.monotonic()`）。
OSC 接收器保存每个 `VelocityX/Z` 样本的接收单调时间，光流处理该帧时按
`captured_at` 插值或在有界间隔内保持；超过 `0.25 s` 的旧样本和断档返回
`available=false`，不会伪造静止速度。两轴不在同一小窗口内到达时同样按 unknown 处理。


## LAS2 双目后端与 AOTInductor 加速包

在线 navmesh 的 `stereo_backend` 默认是 `"las2"`（`backend/nav_online.py::OnlineNavConfig`）；也可在
`[navmesh]` 设为 `"sgbm"` 做 A/B。LAS2（学习型立体）的 torch（CUDA 或 XPU 版）+ timm 只在 `.venv_las` 里（当前仓库
为 CPython 3.14，主 `.venv` 为 CPython 3.12；精确小版本以各自 `pyvenv.cfg` 为准）。主后端不需要装 torch
—— 默认 `stereo_subprocess=True`，会把 `.venv_las\Scripts\python.exe -m backend.stereo_worker` 拉起成独立子进程。

### AOTI 优先加载与回退

启动命令不变：

```powershell
.\.venv\Scripts\python.exe backend\process.py --standalone --open-ui
```

后端启动后在后台预热（`stereo_prewarm=True`，非阻塞），看 `GET /snapshot` 的 `stereo_backend.prewarm`
与 `stereo_backend.aoti`。加载顺序：

1. **AOTInductor `.pt2`（首选）**：按补齐到 32 倍数的尺寸（如 `606×1080 → 608×1088`）、权重哈希、
   PyTorch 版本与格式 `aoti_spv_v1` 查找匹配缓存；命中时直接用 `AOTIModelPackageLoader` 加载，
   **不需要编译器，也不拉起 16 进程编译池**。`run_single_threaded=True` 是并发稳定的前提（否则
   XPU AOTI 在 VRChat/ARDY 并发下会随机 `DEVICE_LOST`）。实机数据与根因排查见下方专题文档。
2. **回退 `torch.compile`**（XPU 或已装 Triton 的 CUDA）：无 `.pt2`、元数据过期/失配、加载失败或设了 `NEKO_LAS_AOTI=0` 时走
   编译路径（XPU 热缓存约 126–292 s，需要 MSVC `cl` 等构建环境；`_las2_env()` 会自动找 vcvars64）。
   CUDA 缺少 Triton（Windows 为 `triton-windows`、Linux 为 `triton`）时会跳过 `torch.compile`，直接使用 **eager**。
3. 编译失败退 **eager**（慢但结果相同）；缺少 `.venv_las` 或权重、同时缺少可用 CUDA 与 XPU 设备，或其它 LAS2 启动失败则**退回 SGBM**，
   后端保持可用。

**构建加速包（按需，约 10–15 分钟）**：在 `/navmesh` 页面点“编译加速包”，或调用
`POST /worldmodel/navmesh/las2/aoti/build`（JSON `{"force": true}` 可强编），后台低优先级子进程先写临时
文件并用结构化双目做 `mae < 0.5 px` 自检，通过后原子替换 `.pt2` 和 `.json`。默认缓存在
`_tc_inductor_314/aoti`（`NEKO_LAS_AOTI_DIR` 可覆盖；`TORCHINDUCTOR_CACHE_DIR` 会改变其根目录）。
XPU 编译需要 Intel oneAPI 工具链（`setvars.bat`/`icx-cl`）；CUDA 编译需要 CUDA Toolkit（Windows 另需 `clang-cl` + `triton-windows`，Linux 需 `g++` + `triton`，实验）。
N 卡的安装、选卡与环境变量见 [NVIDIA CUDA 移植（2026-12-24）](../Docs/NVIDIA-CUDA移植（2026-12-24）.md)。

**重新拉起**：页面“重新拉起 LAS2”或 `POST /worldmodel/navmesh/las2/restart`；导航运行中会先由 SGBM 兜底，
新子进程就绪后自动切回。首次编译/重编完成后，按页面提示重启后端或重新拉起 LAS2 使其生效。

完整选型、实测数字、Windows 工具链坑与 6 条并发守则见
[LAS2-M 在 Intel Arc A770 上的 AOTInductor 加速包与 Level-Zero 崩溃根治（2026-12-22）](../Docs/LAS2-XPU-AOTI加速包与LevelZero崩溃根治（2026-12-22）.md)。

### 解释器怎么选

`stereo_backend._las2_python()` 按顺序找：

1. 环境变量 `NEKO_LAS_PYTHON`（换机器 / 换路径时钉死用）；
2. `<仓库>/.venv_las/Scripts/python.exe`（默认，本仓库自带）；
3. 当前解释器 —— 这时子进程 import torch 会失败，父进程收到 `StereoWorkerError` 并**自动退回 SGBM**。

所以：**没有 `.venv_las` 的机器照常能跑，只是双目退回 SGBM**（精度低一些，功能不断）。

### 关掉子进程、强制回退与 A/B

```toml
[navmesh]
stereo_subprocess = false   # 回到进程内后端（此时必须用 .venv_las 启动整个后端）
stereo_backend = "sgbm"     # 直接禁用 LAS2，走 CPU SGBM
```

- 临时禁用 AOTI、改走 `torch.compile`：`$env:NEKO_LAS_AOTI="0"`。
- 临时全局禁用 LAS2（测试/CI）：`$env:NEKO_LAS_DISABLE="1"`。

### 环境要求与缺失时的去向

| 条件 | 缺失时的行为 |
|---|---|
| `.venv_las` 里有 torch（CUDA / XPU 版）+ timm | 启动失败 → 退回 SGBM |
| CUDA 或 XPU 设备可用 | 同上 |
| `las_ckpt/LAS2_M.pth` | 同上 |
| 匹配的 `.pt2` 缓存 | 缺失/失配/加载失败 → XPU 或已装 Triton 的 CUDA 回退 `torch.compile` |
| CUDA 环境下的 `triton`（Windows 为 `triton-windows`） | 无可用 `.pt2`、需回退 PyTorch 模型时跳过 `torch.compile`，直接使用 eager（慢但结果同）；命中 `.pt2` 仍优先运行 `.pt2` |
| AOTI 构建所需的工具链（XPU：Windows 为 oneAPI，Linux 为 `icpx`/`g++`；CUDA：CUDA Toolkit + Windows 为 `clang-cl`/`triton-windows`，Linux 为 `g++`/`triton`） | 不能新编 `.pt2`；已有 `.pt2` 的运行时加载不需要它 |
| `torch.compile` 所需的 MSVC `cl`（vcvars64） | compile 失败 → eager（慢但结果同）；`_las2_env()` 会自动找 vcvars64 |
| `PYTHONUTF8=1` | `_las2_env()` 自动补，避免 inductor 用 gbk 解 cl 输出报 UnicodeDecodeError |

### 单独验证与状态

启动后看 `GET /snapshot` 的 `stereo_backend`：`prewarm.state`（预热状态/错误）、`worker`（子进程存活与帧统计）
以及 `aoti`（`state` = `idle` / `building` / `ready` / `failed`，另含 `ready`、`stale_reason`、`build_s`、
`toolchain_available` 等字段）。也可单独触发预热：

```powershell
.\.venv\Scripts\python.exe -c "import sys;sys.path.insert(0,'.');from backend import stereo_backend as sb;print(sb.las2_prewarm((606,1080),subprocess=True))"
```

### 进程数为什么是 2 倍

`.venv_las\Scripts\python.exe` 是 venv 的启动器包装层，它会再起一个真实解释器。所以一个 LAS2 后端
在进程表里是**两个** python.exe（argv 完全相同），这不是重复启动。`adapter.real_pid` 是真正干活的
那个 pid（worker 自己写进共享内存控制块），`close()` 按它做 `taskkill /T`，两个一起收。
