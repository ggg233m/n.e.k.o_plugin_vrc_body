# ARDY 接入与 VMC 回退（现行）

> **状态**：现行运维/架构参考；审计日期 **2026-12-22**；适用于 HEAD `1320cbe`。
> 本文只描述当前工作树里已经存在的 ARDY 接入，不重述 12 月 20–21 日的逐次调参过程。**代码是最终真值**；关键证据文件与符号已写在正文中。
> 相关入口：`backend/config.py` 的 `ArdyMotionConfig` / `BodyConfig.from_mapping`、`backend/ardy_bridge.py` 的 `ArdyMotionBridge` / `CompositeIdleSource` / `compile_motion_directive`、`backend/ardy_retarget.py` 的 `ArdyRetargeter` / `assess_chunk_health`、`backend/service.py` 的 `ardy_status` / `ardy_set_enabled` / `ardy_set_prompt` / `ardy_reset` / `semantic_express` / `_ardy_motion_context`、`backend/process.py` 的 `/ardy/*` 路由、`backend/scheduler.py` 的 `BodyScheduler._sample_idle_relay`、`integrations/neko/tool_defs.py` 的 `BODY_EXPRESS.motion_prompt`。

> 📌 **2026-12-30 补记（统一运动控制器）**：`1756da8`（12-28）起，NavMesh 的 `goto` / `goto_relative` 默认走统一 `LocomotionController`（`backend/locomotion.py`，`legacy` / `shadow` / `unified`，默认 `unified`；环境变量 `VRC_NAVMESH_LOCOMOTION_MODE`，运行中 `POST /worldmodel/navmesh/locomotion_mode`、`POST /worldmodel/navmesh/locomotion_rollback`）。该控制器接管普通定点移动的限速、停距、收步与转身，`backend/ardy_footwork.py` 负责停步落脚锚定与过渡；§三 描述的 `_step_ardy_vel_drive`（50Hz 根速度→摇杆）与 `CompositeIdleSource` 仍是 ARDY 在线时的姿态/根速度来源，但不再独占导航输出。细节见 [导航与ARDY运动控制改造计划（2026-12-27）](导航与ARDY运动控制改造计划（2026-12-27）.md) 的实施状态块与 `backend/README.md`。

> 📌 **2026-12-31 复核**：§二 的 `[ardy]` 默认值（`default_prompt`、新增 `living_idle` / `living_idle_interval_s`）、§3.2 的根速度闭环常量已按当前 `backend/config.py` 与 `backend/service.py` 更新；插件侧 SDK 路径改为 `sdk/python/vrc_body_sdk.py`（`backend/client.py` 已不存在），后端配置文件名改为 `body.toml`。

## 一、当前定位与安全边界

- **默认关闭**。`ArdyMotionConfig.enabled = False`，`body.toml` 也没有写 `[ardy]` 段。显式开启后，ARDY 才作为**待机/行走/表达的主生成源**接入；关闭、离线、尚未就绪或数据过期时，`CompositeIdleSource` 自动回退到原来的 **N.E.K.O VMC 待机中转**。
- **模型服务不在本仓库、也不在发行包内**。`backend/ardy_bridge.py` 文件头写明它是连接本机 `motion-service`（`/pcvr/step`）的 loopback HTTP 桥；默认地址 `http://127.0.0.1:2346`。本仓库不负责启动、安装或管理该服务。`backend/ardy_retarget.py` 负责把 ARDY 的 CoreSkeleton27 输出做 FK 并重定向为 AnyaDance 6 点帧，不含模型推理。
- **仍需手动启用身体输出与自主授权**。ARDY 的帧只在 `BodyScheduler` 已启用且处于 `idle`、没有活动显式动作时被采样（`BodyScheduler._sample_idle_relay`）。急停、复位、显式动作等原有优先级不变；ARDY 不绕过身体安全边界。
- **没有独立网络端口或新的入站权限**。后端只向配置的 `service_url` 发 HTTP 请求；对宿主/面板仍是原有后端回环 HTTP 与插件工具面。ARDY 模型本身不随包分发，部署前确认其许可与显存预算。
- **不是“装上就生效”的默认路径**：启用前先部署并检查外部 `motion-service`；没有该服务时保持默认关闭，原有 VMC 待机中转正常工作。

## 二、配置项与默认值

配置段为 `[ardy]`，由 `backend/config.py::ArdyMotionConfig` 读取；可写在部署用 `body.toml`，也可写在独立后端的 `backend.settings.json`。当前 `body.toml` 未写该段，因此运行时取代码默认值。

| 键 | 代码默认 | 校验/范围（`BodyConfig.from_mapping`） | 作用 |
|---|---|---|---|
| `enabled` | `false` | 布尔；`VRC_ARDY_ENABLED` 也参与启动判定 | 是否启用 ARDY；默认关闭。`1/true/yes/on` 为环境变量真值。 |
| `service_url` | `http://127.0.0.1:2346` | 非空 `http://` 或 `https://` URL，禁止 NUL；`VRC_ARDY_URL` 可覆盖 | 外部 motion-service 基地址。 |
| `timeout_s` | `3.0` | `0.3`–`30.0` 秒 | `/pcvr/step` 等请求超时；`/health` 另有较短上限。 |
| `hmd_stabilize` | `true` | 布尔 | 启用分层 HMD 稳像包络；`false` 时不施加该层限幅。 |
| `crossfade_ms` | `300` | `0`–`2000` 毫秒 | `CompositeIdleSource` 在 ARDY↔VMC 及模式源切换时的帧融合时长。 |
| `prefetch_lead_s` | `0.90` | `0.1`–`1.8` 秒 | 常规预取的基础提前量。追路径、原地转身和到站收尾有独立窗口，实际值见 `prefetch_s`。 |
| `stale_after_s` | `1.50` | `0.2`–`10.0` 秒 | 播完后可收脚和保持姿态的时间。到期后判 `stale` 并让 Composite 回退。保留期间根速度为零。 |
| `default_prompt` | `A person stands calmly.` | 非空字符串，长度不超过 320 字符，禁止 NUL | 无移动/转向且无显式动作提示时的默认待机文本。 |
| `living_idle` | `true` | 布尔 | 待机时是否周期性轮换活人待机提示词（Living Idle 律动）；运行中也可经 `POST /ardy/mode` 的 `living_idle` 字段切换（`ardy_set_living_idle`）。关闭时不轮换，待机沿用 `compile_motion_directive` 给出的 `default_prompt`。 |
| `living_idle_interval_s` | `5.5` | `3.0`–`120.0` 秒 | 活人待机提示词的平均切换间隔（桥内部按该值上下浮动）。 |

示例（仅当外部服务已部署时启用）：

```toml
[ardy]
enabled = true
service_url = "http://127.0.0.1:2346"
timeout_s = 3.0
hmd_stabilize = true
crossfade_ms = 300
prefetch_lead_s = 0.90
stale_after_s = 1.50
living_idle = true
living_idle_interval_s = 5.5
default_prompt = "A person stands calmly."
```

- `backend/service.py` 启动时用 `ardy_cfg.enabled or VRC_ARDY_ENABLED` 决定是否立即启动桥线程；`VRC_ARDY_URL` 优先于 `ardy.service_url`。环境变量适用于**启动前**设置；运行中切换用 HTTP `/ardy/mode`。
- 代码内部还有一组**不从 `[ardy]` 读取**的调参默认值（`ArdyRuntimeSettings`）：`seamless_seam_ms=80`、`locomotion_crossfade_ms=100`、`reanchor_crossfade_ms=800`、`switch_history_frames=4`、`branch_lead_frames=12`、`locomotion_branch_lead_frames=4`、`max_idle_chain=0`、`max_moving_chain=0`、`relax_open_straight_heading=False`（P2 对照开关，默认关）。它们属于实现默认值；修改需要改代码/测试，不要误写进 `[ardy]` 配置。
- `backend/service.py` 的 `_locomotion_start_anticipation_ms=340`、`_ardy_standing_turn_speed_dps=95.0`、`_ardy_walk_pre_stop_lead_ms=320.0`、`_ardy_turn_pre_stop_lead_s=0.24`、`_ARDY_VEL_DRIVE_LEAD_S=0.06`、`_ARDY_VEL_DRIVE_BRAKE_LEAD_S=0.14`、`_ARDY_VEL_DRIVE_BRAKE_CUTOFF_MPS=0.20`、`_ARDY_VEL_DRIVE_PERIOD_S=0.02`、`_ARDY_VEL_DRIVE_AXIS_TTL_S=0.12`、`_ARDY_VEL_DRIVE_START_GRACE_S=3.50`、`_ARDY_VEL_DRIVE_FALLBACK_MAX_MPS=1.00`、`_ARDY_VEL_DRIVE_DECEL_TAIL_MAX_S=1.65` 也是内部常量，不是公开配置键（2026-12-31 按代码复核）。

## 三、运行时架构与帧流

```text
motion-service (外部, :2346)
  GET /health, POST /pcvr/step, POST /pcvr/reset
        │  原始 Core40/CoreSkeleton27 动作段
        ▼
ArdyMotionBridge (后台生产者线程, 预取/切换/重锚/健康看门狗)
        │  ArdyRetargeter: FK → Root-Lock → AnyaDance 六点 FrameState
        ▼
MotionTimeline (共用分支切点、起播偏移和融合相位)
        ├─ sample_motion() → 运动控制器 → OSC
        │  latest_frame() → 六点姿态
        ▼
CompositeIdleSource (primary=ARDY, fallback=VMC, crossfade_ms)
        │  latest_frame(): 有 ARDY 帧 → ardy；无帧 → VMC；都没有 → None
        ▼
BodyScheduler._sample_idle_relay()　（仅 body enabled 且 idle、无活动动作时）
        └─ 读取 yaw_handoff_rad → 原子并入 playspace 的 _yaw_rad/_yaw_target_rad

BackendService._ardy_motion_context() ── 实时导航/OSC速度/指令意图/转向
        └─ ArdyMotionBridge 生成 walking / turning / idle / expressive 指令
BackendService._step_ardy_vel_drive() ── 50Hz 根速度→VRChat 线性摇杆闭环
```

- **`ArdyMotionBridge`**（`backend/ardy_bridge.py`）：独立生产者线程，按 `stale_after_s`/`prefetch_lead_s` 预取；`/health` 返回 `ready` 与 `pcvr_supported` 才可用。它管理 `offline / loading / active / stale / error / disabled` 状态、显式提示词到期、源切换重锚、拒绝异常段并计数。
- **`ArdyRetargeter`**（`backend/ardy_retarget.py`）：CoreSkeleton27 的纯 NumPy FK；**Root-Lock** 去掉 ARDY 全局水平位移与根朝向，由导航器/调度器独占 playspace 行走与朝向；按 `walking / turning / idle / expressive` 使用不同 `HmdStabilizeEnvelope` 夹紧 HMD 姿态（`hmd_stabilize=false` 时不夹紧）。`assess_chunk_health` 对 `idle` 的弯腰漂移/手部位置或旋转抖动、以及 expressive/locomotion 的持续剧烈抖动做看门狗拒绝，并触发下一段重锚。
- **`CompositeIdleSource`**：严格主备关系。只要 `primary.latest_frame()` 有值就标 `ardy` 并返回；返回 `None` 才读 `fallback.latest_frame()`；源从 ardy 切到 vmc（或反向）时，用 `crossfade_ms` 在两端帧之间平滑过渡，并处理 ARDY 的 `yaw_handoff_rad`。
- **帧率/所有权**：ARDY 只提供 `idle_frame_source` 的六点姿态，不直接发送 UDP。真实 `BodyScheduler` 仍以自己的发送节拍输出，并对活动显式动作（精确姿态、VMD、序列、抓取、急停等）保持原有优先级；ARDY 不覆盖正在执行的显式动作。
- **偏航原子过户**（`backend/scheduler.py::_sample_idle_relay`）：ARDY 帧携带 `yaw_handoff_rad` 时，调度器把同一角度加到 `_yaw_rad` 与 `_yaw_target_rad`；这样帧内 `align_theta` 与 playspace 朝向等量对冲，SteamVR 最终朝向不会双倍旋转。这是 ARDY 表演/待机/行走切换时避免“转盘回正/躺卧”的关键约束。

行走遇障急停或切入原地转身时，桥接层从最近输出的姿态估算脚跟与脚尖的支点，在 180 ms 内原地落脚并限制骨盆上抬。连续多帧双脚接触且高差稳定时保留台阶站姿。软停仍可分两拍收拢双脚。

普通行走或转身播完仍未接上续段时，悬空的脚会原地落下。迟到的续段从实际输出姿态淡入。收脚不延长移动授权，也不延长 `stale_after_s`。显式表演和带位移的表演不使用这套断供落脚逻辑。

### 3.1 生成指令由什么决定

`compile_motion_directive` 把实时上下文变成 `(prompt, stabilize_mode, regime)`：

| 上下文 | `regime` / 稳定模式 | 行为 |
|---|---|---|
| 显式英文提示词在有效期内 | 通常 `expressive`（若正在行走则仍 `walking`） | 使用显式提示词；不因转向阈值被覆盖。 |
| 速度 ≥ 0.25 m/s | `walking` | 按前进/后退/横移及速度档选步态文本，配合根速度闭环。 |
| 静止但转向率 ≥ 0.30 rad/s | `turning` | 选左/右转文本；配合 heading-only 约束与转向限速。 |
| 其余 | `idle` | 使用 `default_prompt`。 |

`BackendService._ardy_motion_context` 汇总 OSC 速度、上层 `_locomotion_intent`、导航器转向状态和 ARDY 根速度闭环正在进行的前瞻意图；停止、转向和步行预停的提前量也在这一层协调。

### 3.2 ARDY 根速度闭环与转身协作

- `BackendService` 以约 **50 Hz** 读取 `ArdyMotionBridge.sample_motion()`。一次持锁采样返回根速度、动作段序号、目标与路径编号、转向和接近目标状态。摇杆前瞻 60 ms，减速尾迹前瞻 140 ms，本地偏航从当前时刻计算。控制器把速度换算为 VRChat 的 `move_vertical` / `move_horizontal` 轴值，TTL 为 0.12 秒。
- `backend/ardy_timeline.py` 统一计算预取切点、起播偏移和融合权重。前瞻不消费预取队列，也不发送偏航。预取失败时当前已接受的动作仍可播放。没有续段时，最后两个模型帧内（最多 100 ms）平滑收速，播完即失去根运动驱动权限。迟到的行走段从静止恢复。
- 外部服务显式返回 `committed=false`、无效序号或其他会话的结果时，桥接层丢弃候选并请求重建历史。首次推理和质量重试遵循同一规则。
- 静止起步时先等 ARDY 真正切入 `walking`（宽限 `3.50s`，覆盖首次 waypoints 编译/GPU 瞬时抖动；服务离线时 0 ms 切回开环 OSC），避免“人还没迈步、摇杆先走”的滑步；停步时保留减速尾迹（最多 `1.65s`，减速阶段前馈 `0.14s` 并在 `≤ 0.20 m/s` 松杆）；赶不上/超时由原有开环 OSC 交接或停止轴释放。
- ARDY 行走/原地转身会调整调度器转身速度和预停提前量（`_prepare_ardy_standing_turn` 等）；运行时关闭 ARDY、急停、移动停止调用 `_clear_ardy_vel_drive_state(stop_osc=True/False)`，销毁摇杆意图并释放轴。

### 3.3 可选 Rust 加速模块

在仓库根目录使用稳定版 Rust 工具链构建。Windows 上使用与 Python 同架构的 MSVC 工具链。

```powershell
cargo build --locked --release --manifest-path native/ardy/Cargo.toml
.\.venv\Scripts\python.exe -c "from backend.ardy_native import STATUS; print(STATUS)"
.\.venv\Scripts\python.exe -m pytest -q tests/test_ardy_native.py
```

模块由 VRC Body 后端在导入时在 `backend/_native/vrc_ardy.dll`（可通过 `python packaging/native_artifacts.py build|pull` 统一同步，来自单提交产物分支 `native-bin`）与 `native/ardy/target/release/vrc_ardy.dll` 之间自动择新加载，二进制不入 `master` 库。更新时使用 `packaging/native_artifacts.py` 可自动改名让位；手动执行 `cargo build` 前需先退出已加载 DLL 的 VRC Body 进程。保持外部 `motion-service` 运行即可。启动前设置 `$env:VRC_ARDY_RUST="0"` 可关闭加速，删除该环境变量后恢复自动检测。

- 桥内的 `/pcvr/step` 将 1 到 128 帧的 Core27 旋转矩阵直接解到连续的双精度数组。其他字段沿用原 JSON 解析器。旧格式、超长段和错误响应沿用完整 JSON 解析。独立 `ArdyHttpClient` 默认仍返回可序列化的列表。
- 低头和抬脚检查使用骨骼链的垂直分量。完整骨架 FK 仍使用 NumPy。Rust 批量计算六点位置、设备旋转和头部矩阵。原生调用期间释放 GIL，数值异常或布局不兼容时回退到 Python 公式。
- 两条路径共用动作质量阈值、重试、落脚、头显稳定和安全限幅。头显以髋关节为参考，计算时排除腰部追踪器安装偏移。播放线程、急停和移动授权逻辑不变。

## 四、启用、健康检查、关闭与回退

### 4.1 前置条件与健康检查

外部 `motion-service` 必须支持 `GET /health` 与 `POST /pcvr/step`。`ArdyHttpClient.health` 会读取 `ready` 与 `pcvr_supported`（缺省 `pcvr_supported=True`），并提供 `text_encoder_mode` 供状态显示。本仓库**不包含**该服务源码或启动脚本；部署后先独立确认端口：

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:2346/health -TimeoutSec 3
```

期望响应中 `ready=true` 且 `pcvr_supported` 不为 `false`。若 `ready=false`，桥会停在 `loading` 并在后台重试；若服务连不上为 `offline`；不支持 `/pcvr/step` 为 `error`。这些情况都不会让后端进程崩溃，Composite 会继续回退 VMC。

### 4.2 三种启用方式

1. **配置启动**：在 `body.toml` 或独立后端 `backend.settings.json` 增加上面的 `[ardy] enabled=true` 段并重启后端。适合长期运行。
2. **环境变量启动**：启动进程前设置 `VRC_ARDY_ENABLED=1`（也可用 `true`/`yes`/`on`）；需要改地址时再设 `VRC_ARDY_URL=http://...`。仅设置环境变量不会热更新运行中的进程。
3. **运行中开关**：向后端 `POST /ardy/mode` 发送 `{"enabled": true}` 或 `{"enabled": false}`（带后端 token；插件侧封装见 `sdk/python/vrc_body_sdk.py` 的 `RemoteArdy.set_enabled`，`integrations/neko/vrc_body_sdk.py` 为副本）。开启会自动 `start()` 桥并启动根速度闭环线程；关闭会清掉 ARDY 分段、停止根速度驱动并发送移动轴归零。

运行中开启前同样必须先满足健康检查；开启 ARDY 不会自动启用身体输出或自主授权，仍需使用原有的 `body_enable` / 面板授权流程。

### 4.3 关闭与回退判据

- **显式关闭**：`/ardy/mode {"enabled": false}` 后 `state=disabled`、`enabled=false`，`latest_frame()` 返回 `None`，Composite 立即走 VMC 分支；切换瞬间按 `crossfade_ms` 融合。配置里设 `enabled=false` 则需重启才生效。
- **意外离线/加载/超时**：桥线程把状态置为 `offline` / `loading` / `error` / `stale`，并从 `latest_frame()` 返回 `None`；**不要求重启后端**，VMC 自动接管。桥后台会重试或等待下一段；恢复出帧后 Composite 会平滑切回 ARDY。
- **分段被看门狗拒绝**：`rejected_chunks` 增加、`last_reject_reason` 写明 `idle_crouch_drift(...)` / `hand_rot_jitter(...)` / `hand_pos_jitter(...)` 等；该段不会播出，桥重置当前链并要求重锚；期间由已有段/VMC 兜底。
- **`body` 不是 `idle`**：即使 ARDY 服务正常，`BodyScheduler._sample_idle_relay` 也不会应用 ARDY 帧；显式动作的状态机优先级不受影响。
- 没有独立的 `/ardy/stop` 或面板按钮：关闭走 `/ardy/mode`；清空当前分段重建会话走 `/ardy/reset`；紧急停止仍用原有身体急停/`body_stop` 流程，不能把 ARDY 当成安全急停入口。

### 4.4 `/ardy/*` 接口速查

所有接口走现有后端回环 HTTP、沿用 `X-Neko-Backend-Token` 鉴权（`backend/process.py`）。

| 方法与路径 | 请求体 | 作用 |
|---|---|---|
| `GET /ardy/status` | — | 返回 `ardy_status()`：桥快照 + `vel_drive` + 当次后端状态。 |
| `POST /ardy/mode` | `enabled` 布尔，或 `living_idle` 布尔（可同时带） | 运行中启停 ARDY 桥（关闭时清空轴）；仅带 `living_idle` 时只切换活人待机轮换；都不带按 `enabled=false` 处理。 |
| `POST /ardy/prompt` | `{"prompt": "英文动作短句", "duration_s": 4.0, "immediate": true}` | 设置限时显式提示词；`prompt` 为空/`null` 会清除提示词。`duration_s` 被钳制到 `0.5–60s`，默认 `4.0`；`immediate` 默认 `true`。 |
| `POST /ardy/reset` | `{}` | 丢弃当前/预取分段与显式提示词，生成新的 ARDY session_id 并请求重锚；不改 VMC 基准，也不替代身体 `body_reset`。 |

插件侧对应封装：`sdk/python/vrc_body_sdk.py::RemoteArdy.status()`、`set_enabled()`、`set_prompt()`、`reset()`（`integrations/neko/vrc_body_sdk.py` 为同名副本，`integrations/neko/body_client.py` 转出）。`GET /snapshot` 也返回顶层 `ardy`（完整 `ardy_status`）与 `idle_relay`（`CompositeIdleSource.snapshot()`）；`body_status(include=["body"])` 返回 `body.idle_relay`（调度器 `_idle_relay_snapshot()`：Composite 快照加上 `applied` 与可选 `frame_error`，没有 `body.awareness.idle_relay` 这一层）。

## 五、`body_express` 的 `motion_prompt` 路由

`integrations/neko/tool_defs.py::BODY_EXPRESS` 的 `motion_prompt` 是可选字符串（≤320 字符；建议 6–12 词、具体动词的英文全身动作短句，如 `A person raises both hands and waves enthusiastically.`）。`intent` 仍是 schema 必填项。

实际路由在 `backend/service.py::semantic_express`：

1. 若请求带非空 `motion_prompt`，且 `self.ardy` 存在、`snapshot.enabled` 与 `snapshot.service_ready` 都为真，则把提示词交给 `ardy_set_prompt(..., duration_s=..., immediate=True)`。`duration_s` 优先取请求的 `duration_s`；否则取 `duration_ms/1000`；都没有时用 `4.0` 秒。
2. 若 `ardy_set_prompt` 返回 `accepted=true`，工具返回 `accepted=true, source="ardy", intent=..., motion_prompt=..., duration_s=..., ardy=...`，**不再**走 VMD 选中或程序化表达。注意：`service_ready=true` 且 `enabled=true` 时即使当前还没进入 `active` 也会接收提示词，等待分段就绪后播放。
3. 若未提供 `motion_prompt`、ARDY 未启用、服务尚未就绪或设置失败，则回落到原有 `intent` 路由：`prefer_vmd_expressions` 开启时优先选 VMD 目录（`motions/catalog.json`），无匹配再回退程序化覆盖层（`resolve_expression` / `semantic_clip` / `express`）。

`body_express` 的 `duration_ms` 范围是 500–5000ms；ARDY 内部可将显式提示词保留至多 60s，但从工具入口进入时受该 schema 上限约束。用完或到期后 `compile_motion_directive` 自动回到移动/待机文本。

## 六、状态字段与常见故障

### 6.1 `GET /ardy/status` 关键字段

| 字段 | 含义 |
|---|---|
| `enabled` / `state` | 是否启用；`disabled` / `offline` / `loading` / `active` / `stale` / `error`。 |
| `drive_valid` | 当前播放段是否仍可提供根运动。末帧保持期间可同时出现 `state=active` 和 `drive_valid=false`。最终能否移动仍由控制器和安全检查决定。 |
| `service_url` / `service_ready` / `text_encoder_mode` | 外部服务地址、最近一次 `/health` 的可用性、服务自报文本编码模式。 |
| `rust_kernel` | 动作桥创建后显示模块加载状态。`ready` 已加载，`disabled` 手动关闭，`not_built` 缺少构建产物，`incompatible` 无法加载或接口版本不匹配。单段仍可独立回退。 |
| `hmd_stabilize` / `stabilize_mode` | 是否启用 HMD 稳像；当前段的 `walking` / `turning` / `idle` / `expressive` 模式。 |
| `active_prompt` / `explicit_prompt` | 当前播放段文本 / 仍有效的显式提示词（无则 `null`）。 |
| `chunks_generated` / `chain_len` / `reanchor_count` | 已生成段数、当前自回归链长、累计重锚次数。 |
| `rejected_chunks` / `last_reject_reason` | 看门狗拒收段数及最近原因。 |
| `last_generation_ms` / `buffer_remaining_s` | 最近段生成耗时（ms）/ 当前剩余缓冲秒数。 |
| `supply_p95_ms` / `prefetch_s` | 行走、转身、表演和待机各自最近 32 次成功续段的 P95 耗时（毫秒），以及当前段的基础预取窗口（秒）。从请求发出计到续段可用，包含重抽与重定向，排除首段和重置。临近转身结束和目标到达时，生产线程还会按导航状态调整窗口。 |
| `last_error` | 最近一次桥/HTTP/返回格式错误。 |
| `vel_drive`（仅 `ardy_status()` 顶层） | `enabled`、`active`、`intent_active`、`awaiting_walk_start`、`decel_tail_active`、`lead_ms`、`last_ardy_v_fwd_mps`、`last_ardy_v_right_mps`、`last_axis_vertical`、`last_axis_horizontal`、`vrc_fwd_max_mps`、`vrc_right_max_mps`。 |

`GET /snapshot` 的顶层 `idle_relay` 是 `CompositeIdleSource.snapshot()`：VMC 的监听/连接字段，加 `active_source`（`ardy` / `vmc` / `none`）和嵌套 `ardy`（同桥快照）。`body_status(include=["body"])` 里的 `body.idle_relay` 来自调度器 `_idle_relay_snapshot()`：在 Composite 快照上另加 `applied` 与可选 `frame_error`（`body` 是扁平对象，没有 `body.awareness` 嵌套）。

#### 区分动作断供和调度跳帧

在 `GET /snapshot` 中同时看 `ardy.buffer_remaining_s`、`ardy.drive_valid` 和 `body.metrics`。动作缓冲耗尽时，调度器仍能按时发送收脚或站定姿态。反过来，动作有余量时也可能因为调度延迟跳帧。

| `body.metrics` 字段 | 读法 |
|---|---|
| `actual_hz` / `skipped_frames` | 最近最多 120 个发送间隔估算的频率，以及累计跳过的调度槽位。后者按绝对截止时间计算，不代表网络丢包。 |
| `timing_ms` | 各阶段最近最多 240 次执行的 P95 和峰值，单位为毫秒。`lateness` 是调度开始相对计划时刻的延迟，`work` 是单拍处理耗时。120 Hz 下每拍预算约 8.33 ms。 |
| `gc` | 调度器运行期间进程内 Python 循环垃圾回收的累计次数、总耗时和峰值。`scheduler_count` 只统计在调度线程上触发的次数。`frozen_at_start` 是调度器初始化时永久代的对象数。`full_count`、`full_last_ms`、`full_max_ms`、`full_total_ms` 分别是第 2 代完整回收次数和最近、最大、累计耗时。 |
| `last_skip` | 尚未跳帧时为空。跳帧后保留最近一次跳过的槽位数、调度延迟、上一拍总耗时及最慢阶段、两次调度之间结束的垃圾回收次数和耗时。时间重叠只能作为排查线索。 |

若 `work` 超出预算，查看 `command`（命令）、`motion`（活动动作）、`relay`（ARDY/VMC 采样及校验）、`expression`（表情和输入叠加）、`yaw`（朝向）、`send`（编码与发送）及 `snapshot`（状态发布）。若上一拍耗时很短而下一拍严重迟到，优先核对同时段的线程调度、回环检索和垃圾回收。

独立后端在配置加载完成后、创建会话和播放线程前执行一次完整回收并冻结启动期对象。自动回收保持开启。仅导入模块或嵌入 `BackendService` 不会冻结宿主。启动前设置 `VRC_BODY_GC_FREEZE=0` 可关闭本进程的冻结。长期运行中若私有内存持续增长，可关闭后复测。

外部动作服务有独立的 `ARDY_GC_FREEZE=0` 回退开关。支持该功能的版本在 `GET /health` 的 `gc.service`、`gc.worker` 中分别返回主进程和推理进程的完整回收统计。结合 `/pcvr/step` 的 `generation_ms` 判断供给延迟，和播放端的 `body.metrics.gc` 分开看。

### 6.2 排查顺序

| 现象 | 先看什么 | 解读与处理 |
|---|---|---|
| 启用后仍走 VMC | `ardy.enabled`, `ardy.state`, `ardy.last_error`; `idle_relay.active_source` | `enabled=false` 先启用；`offline` 查服务/URL/端口；`loading` 等 `/health ready=true`；`error` 看 `last_error` 是否不支持 `/pcvr/step`。 |
| 服务在线但中途停住 | `state=stale?`、`buffer_remaining_s`、`last_generation_ms`、`chunks_generated` | 可能是生成/GPU 竞争导致分段供应慢于 `stale_after_s`；检查外部服务延迟与显存；调大 `prefetch_lead_s` 或 `stale_after_s` 前先确认不是服务变慢。 |
| 段被拒绝/反复重锚 | `rejected_chunks`、`last_reject_reason`、`reanchor_count` | `idle_crouch_drift` 是待机期间检测到低胯/弯腰漂移；`hand_rot_jitter` / `hand_pos_jitter` 是高抖动。查看外部模型输出、提示词与负载；连续复发时退回 VMC 并重启外部服务。 |
| 行走滑步、停不住或摇杆不归零 | `ardy.vel_drive.active`、`intent_active`、`last_axis_*`、`last_ardy_v_*`、`vrc_*_max_mps` | `vel_drive.active=false` 时没有根速度闭环（桥非 active 或禁用）；急停/停止应触发清轴。检查外部服务是否断流以及后端是否收到停止。 |
| 角色旋转过量/被掰回 | `idle_relay.active_source`、`body.idle_relay`、调度器状态 | 不要绕过 `BodyScheduler._sample_idle_relay` 的 `yaw_handoff_rad` 处理；切换源时等待 `crossfade_ms`；显式动作期间不会采样 ARDY。 |
| 提示词动作不出现 | 调用返回的 `source`、`ardy.explicit_prompt`、`ardy.active_prompt` | 返回不是 `source="ardy"` 说明走了 VMD/程序化；检查 ARDY 是否启用且 `service_ready=true`、提示词 ≤320 字符且非空、动作是否被更高优先级状态锁定。 |
| 后端正常但 VMC 也不动 | `idle_relay.connection`、`enabled`、VMC 监听状态与宿主输出 | ARDY 与 VMC 是两条独立链路；ARDY 失败不应影响 VMC，需分别排查宿主 VMC、端口和基准校准。 |

### 6.3 复位/重启选择

- **只重置 ARDY 生成链**：`POST /ardy/reset`；桥会换新 `session_id`，清空当前/预取段并重新生成。VMC 和身体调度器状态保留。
- **临时关闭并回退 VMC**：`POST /ardy/mode {"enabled": false}`；改配置 `enabled=false` 则要重启。
- **修改 `[ardy]` 连接参数或切换代码版本**：重启后端（或至少确认新进程已加载新配置）；不要只改 `backend.settings.json` 期望热生效，当前实现读取配置在服务启动时完成。
- **不要用 `/ardy/reset` 代替急停**：身体急停、`body_stop`、`body_reset` 有单独的锁存和面板/宿主语义。

## 七、测试与未覆盖项

- 相关测试：`tests/test_ardy_bridge.py`（`compile_motion_directive`、配置校验、服务接线与 `semantic_express` 路由、loopback HTTP 端到端、预取/过期回退、看门狗、启动预判、根速度闭环、偏航过户等）与 `tests/test_ardy_retarget.py`（CoreSkeleton27 FK、根锁定重定向、HMD 稳像包络、跨段插值/融合、根速度等）。它们主要用假服务/假时钟，不需要真实 GPU 或 `motion-service`。运行示例：`.venv\Scripts\python.exe -m pytest tests/test_ardy_bridge.py tests/test_ardy_retarget.py -q`。
- 本轮是文档审计，**未实际启动外部 `motion-service` 或实机 VRChat 验证**；不能把测试通过当作外部服务健康证明。
- 截至 HEAD，`integrations/neko/ui/panel.tsx` 没有 ARDY 专属控件，`integrations/neko/plugin.toml` 的能力入口也没有 ARDY 命令；现状只能通过 `[ardy]`/环境变量或后端 HTTP 控制，调试面板仍主要展示 VMC/身体状态。
- ARDY 服务源码、模型权重、版本兼容与模型许可不在本仓库/本文范围；请以实际部署的 `motion-service` 说明为准。
