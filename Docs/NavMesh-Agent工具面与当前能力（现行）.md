# NavMesh Agent 工具面与当前能力（现行）

> **状态：现行。** 复核日期：2026-12-22；基准 HEAD `1320cbe`（2026-12-22 01:15 +0800）；**2026-12-30 增补工具面补丁**（见下）。
> 范围：在线 NavMesh 的 Agent/LLM 工具面、只读查询、CLI、权限门与 11–12 月落地能力。
> 依据：直接核对当前工作树的 `integrations/neko/tool_defs.py`、`integrations/neko/__init__.py`、`integrations/neko/instructions.py`、`backend/service.py`、`backend/nav_online.py`、`backend/nav_memory.py`、`backend/vrchat_log.py`、`backend/standalone_ui/navmesh.*` 与 `research/tools/dsh_nav_ctl.py`。
> 语义 OBB 的配置/费用/隐私/持久化细节见 [在线3D语义OBB与云端VLM运维（现行）](在线3D语义OBB与云端VLM运维（现行）.md)。本文不把历史实验报告当现行契约。

> 📌 **2026-12-30 工具面补丁（与下方正文冲突时以本块为准）**：2026-12-23 `21c7717` 收口主对话工具面后，主 LLM 只保留 5 个 `@llm_tool`：`body_goal`、`body_stop`、`body_turn`、`body_look`、`body_chatbox`（`tests/test_smoke.py` 钉死）。在线 NavMesh 的主模型路径变为 **`body_goal(intent=…)` 委派中层大脑**（后端调 `/worldmodel/navmesh/*`）+ `body_look` 拉当前画面 + 每轮注入的 `live_state`。`vrc_nav_brief` / `vrc_nav_act` 的 HTTP 接口（`GET /worldmodel/navmesh/brief`、`POST /worldmodel/navmesh/act`）、`sdk/python/vrc_body_sdk.py` 封装、`integrations/neko/__init__.py` 方法体与 `research/tools/dsh_nav_ctl.py` CLI 仍在，但**不在 `@llm_tool`、`_DEBUG_COMMAND_NAMES`、`_PANEL_SWITCH_NAMES` 任何枚举里**（2026-12-30 复核，决定不加回 debug 枚举），主模型与 Agent 当前不能直接调它们。下文 §2/§3 保留为这两条底层方法/HTTP 接口的契约说明，不再是主模型工具 schema；§1 的入口口径以本块为准。

## 0. 一句话结论

在线 NavMesh 同时是**后端控制台面**和**中层大脑/CLI 的 HTTP 接口面**：底层用 `GET /worldmodel/navmesh/brief` 读一跳简报（可带 3D SoM 图），用 `POST /worldmodel/navmesh/act` 执行 `goto` / `find_and_goto` / `follow` / `approach_player` / `explore` / `cancel`；主模型经 `body_goal` 委派中层大脑使用，也可用纯标准库 CLI `research/tools/dsh_nav_ctl.py` 做同样的事（见顶部 2026-12-30 工具面补丁）。

**两个硬前提**：在线 NavMesh 会话已经启动；用户已在面板或 `POST /autonomy/arm` 手动授权。`brief` 是只读的，未授权也能读；`act` 的受理不等于已经移动，是否真正驱动由后端每一拍的 `drive_block` 决定。

## 1. 工具注册、权限与驾驶门

| 入口 | 类型 | 说明 |
|---|---|---|
| `vrc_nav_brief` | 底层方法 `integrations/neko/__init__.py` + HTTP `GET /worldmodel/navmesh/brief`（**当前未注册**：不在 `@llm_tool`/调试/面板枚举） | 只读一跳简报。可由中层大脑、CLI 或 HTTP 调用；可未授权调用 |
| `vrc_nav_act` | 底层方法 `integrations/neko/__init__.py` + HTTP `POST /worldmodel/navmesh/act`（**当前未注册**：同上） | 统一高层动作入口；仅做参数校验和转发，不绕过手动武装 |
| `research/tools/dsh_nav_ctl.py` | 纯标准库 CLI，HTTP IPC | 默认只连回环地址；凭据 `NEKO_BACKEND_URL` / `NEKO_BACKEND_TOKEN` 或 `--url` / `--token` / `--token-file`；不打印密钥 |
| `/navmesh` 页面 | 独立后端控制台 | 启动/停止会话、录制、语义 3D 开关、探索/取消、LAS2 重拉/加速包编译等 |

- `vrc_nav_brief` / `vrc_nav_act` 当前既不在 `@llm_tool`，也不在 `debug_command` / `panel_command` 枚举中，主模型与 Agent 都调不到（2026-12-30 决定不加回 debug 枚举）；在线建图时主模型走 `body_goal` 委派中层大脑，`body_look` 看画面，每轮另有 `live_state`。面板里还没有建图/驾驶界面（面板只管身体与视觉；地图页在独立后端 `/navmesh`、`/navmesh/memory`、`/coverage`）。
- 必须先显式启动在线 NavMesh 会话：`/navmesh` 页面的“启动”，或 `POST /worldmodel/navmesh/start`（`record`、`record_images`、`semantic` 是启动参数）。导航入口不会替你 `start`。
- 手动武装：在面板手动授权，或 `POST /autonomy/arm`（CLI：`dsh_nav_ctl.py arm --ttl 300`）。未武装时 `act` 可能先返回异步 `ok:true, async:true`，但随后控制拍会把 `drive_block` 置为 `autonomy_not_armed` 并停车；带 `wait_s>0` 的等待会返回 `ok:false`、`done_reason:"drive_blocked:autonomy_not_armed"`。
- **与旧自主入口的分工**：`vrc_autonomy_goal` / `vrc_wander_step` / `body_stop(scope="navigation")` 仍属于 `LocalNavigator` 的实体/局部导航面（经 `debug_command` 可调）；在线 NavMesh 的整图/语义导航面当前经 `body_goal` 委派中层大脑，或由 CLI/HTTP 直接调用。
- `Service._navmesh_drive_block()` 还要求**没有本地自主目标**：用 `vrc_autonomy_goal` 正在执行自主目标时 `drive_block="autonomy_goal_active"`，NavMesh 与 `LocalNavigator` 不能同时发轴。需要切换时先停另一个目标，再调用对应导航入口。
- 其他常见 `drive_block`：`stereo_stale`（双目断流/过旧）、`dashboard_visible`（SteamVR Dashboard 遮挡镜像眼）、`falling`、`respawn_relocalizing`、`respawn_reloc_failed`，以及 `backend_not_started`。先读 `brief`（HTTP/CLI）的 `available/running/armed`，或 `GET /worldmodel/navmesh` 的 `drive_block`，再决定是否重试。
- 返回中的 `ok:true` / `accepted` 只表示命令被受理或已发送；**不等于到达、不等于 VRChat 位置已被独立确认**。到达判断只看带 `wait_s>0` 的 `done_reason`、事件流或后续简报中的状态，并知道它来自航位推算/地图位姿。

## 2. `GET /worldmodel/navmesh/brief`（底层方法 `vrc_nav_brief`）：一跳决策包

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `with_image` | `"som"`（工具默认） | `none` / `som` / `overview` / `both`；附第一人称 3D SoM 图、标注俯视图，或两张都要 |
| `query` | 无 | 关键词（≤80 字符），检索当前语义地标与历史记忆（历史匹配来自 `semantic_obbs.json`；见语义运维文档） |
| `since_static_rev` | 无 | 上次 `cursors.static_rev`；与当前相同则 `static_unchanged:true` 且不重发 `static_text`，用于省 KV-Cache |
| `since_entity_seq` | 0 | 上次 `cursors.entity_seq`，返回新增地标等增量 |
| `since_event_seq` | 0 | 上次 `cursors.event_seq`，返回导航事件增量；下一次调用改用返回的 `cursors` |

返回的核心字段：`ok`、`available`、`running`、`mode`、`world`、`session`、`static_rev`、`static_unchanged`、`static_text`（被跳过的同 rev 为 `null`）、`dynamic_text`、`delta`（`new_landmarks/new_landmarks_total/events/latest_entity_seq/event_seq`）、`cursors`、`armed`、`players`、`interactive_landmarks`、`matched_landmarks`、`matched_history`、`recovery_options`、可选 `som_frame` / `overview`、`prompt_text`。

**3D SoM（第一人称）**

- 由 `nav_online.annotate_first_person_som` 生成：静态主地标按视野投影成 `#1`…`#k`（最多 10 个，仅 0.45–7.5 m、LOS 可达、非 overhead、非 prop），每个标号带标签、水平距离、至多 2 个 affordance；同时用绿色框标注可见真人 `P1`…、底栏显示左/中/右余隙和最近前沿方向。
- 返回的 `som_frame.marks[]` 给 `mark`、`entity_id`、`label`、`dist_m`、`affordances`、`px`、`pill_box`；`players[]` 为可见玩家，`clearance_m` 为 `[center,left,right]`（无数据时可为 `null`）。
- **标号是易失缓存**：每次生成 SoM 都替换 `_som_marks`；`act(mark="#1")` 只能解析最近一次 SoM 帧的标号，不能跨帧/跨会话保存。必须先看当前 SoM 图再选号；看不到标号就改用 `query`/`entity_id`/`zone`/`frontier`。画面超龄或不可用可返回 `no_recent_frame`。
- `overview` 是带标注的全局三态栅格俯视图（`grid_view(..., annotate=True)`，`png_base64`）；不是第一人称图。
- **实现注意（2026-12-22 核对）**：后端 `navmesh_som_frame` / `navmesh_brief` 把 SoM JPEG 放在 `som_frame.data_base64`；插件 `_push_nav_embedded_images` 当前取 `jpeg_base64` 再转 image part，因此工具层可能把 SoM base64 留在回包而不注入图片。`overview.png_base64` 的键名一致。依赖 SoM 图时优先用 `/worldmodel/navmesh/som` 或 `dsh_nav_ctl.py snap --annotate` 验证；这是实现注意，不是建议忽略。
- 图片会占用上下文：`with_image="both"` 一次最多追加两张图；Nav 图片不走 `vrc_vision_frame` 的 `frame_max_per_minute` 配额。优先使用文字/增量（`none`），仅在需要选标号/看俯视时带图，且不要每步 `both`。

## 3. `POST /worldmodel/navmesh/act`（底层方法 `vrc_nav_act`）：统一高层入口

### 3.1 参数（方法 schema）

| 参数 | 默认/范围 | 说明 |
|---|---|---|
| `action` | 必填：`goto` / `find_and_goto` / `follow` / `approach_player` / `explore` / `cancel` | 动作；后端另兼容 `stop` 作为取消、兼容 `follow_player` |
| `mark` | ≤16 字符 | 3D SoM 标号如 `#1`（旧 M1 也接受）；需当前 SoM 缓存 |
| `query` | ≤80 字符 | 地标搜索词（英文，如 `sofa` / `mirror`）；同时用于 `goto` 地标或 `find_and_goto` |
| `affordance` | 枚举字符串 | `sit` / `mirror` / `portal` / `door` / `screen` / `interact` |
| `category` | ≤32 字符 | 地标类别过滤（如 `furniture` / `prop` / `decor` / `mirror` / `doorway` / `hazard_zone`） |
| `entity_id` | ≤64 字符 | 精确地标 ID（推荐来自 `brief.matched_landmarks` 或 `landmarks`） |
| `zone` | ≤32 字符 | 区域/开放空间路点 ID，如 `origin`、`Z1` |
| `frontier` | ≤16 字符 | 前沿编号，如 `F1` |
| `direction` | ≤24 字符 | 相对方向（`front/left/right/back/...`）或罗盘（`N/NE/E/...`），仅在已知连通 FREE 内推进 |
| `bearing_deg` | -180..180 | 相对当前航向的方位角；**正值向左，负值向右**（+90=left，-90=right）；需有朝向 |
| `dist_m` | 0.4..12（工具）；默认 3 | 相对目标距离（世界米）；`goto_relative` 会按 FREE 中心区射线自动截短 |
| `player` | ≤64 字符 | 玩家名、`P1`/`P2`、实体/标签 id；留空=最近可见玩家 |
| `stop_dist_m` | 默认 1.6；0.9..4.0 | `follow` / `approach_player` 舒适停距 |
| `resume_dist_m` | 默认 `stop+0.6`；1.25..6.0 | 跟随时从 holding 恢复追近的滞回距离；代码强制 ≥`stop+0.35` |
| `max_lost_s` | 默认 12；4..45 | 玩家从视野消失后，追最后位置/扫视找回的最长宽限；超时发 `player_lost` |
| `wait_s` | 默认 0；0..60（后端允许 0..90） | 0=异步快返；>0=服务端事件驱动等待并带终态回执 |
| `with_image` | `"none"` | `none/som/overview/both`；仅在 `wait_s>0` 的回执中生效 |
| `auto_cancel` | `true` | `wait_s>0` 的结果不是成功（含 timeout、blocked、drive_blocked 等）时自动 `cancel` 当前目标；`false` 保留目标 |

工具 schema **不暴露**裸 `x/y` 坐标、`auto_explore`、`clamp`、`target`：这些是 HTTP `/worldmodel/navmesh/act` 与 `dsh_nav_ctl.py act/goto/goto-landmark/...` 的超集。LLM 应优先用 `mark`/`query`/`entity_id`/`zone`/`frontier`/`player`；裸坐标只给已经读图并确认坐标的 CLI/调试用法。所有字符串由插件截断到 schema 上限。

### 3.2 每个 action 做什么

- **`goto`**：按以下顺序取**第一个存在**的目标选择器：`player` → `mark` → `entity_id` → `zone` → `frontier` → `direction` / `bearing_deg` → 仅 `affordance`（此时只在当前语义地图找，不自动探索）→ `query`（地标名）。一个都没有则 `goto_target_required`。`mark`/`entity_id`/`query` 依赖当前语义层处于 active；否则 `semantic_inactive:<reason>`。`mark` 不存在则 `som_mark_not_found`，地标查不到则 `landmark_not_found`。`direction`/`bearing` 只在当前 NavGrid 已知连通 FREE 里截短前向目标，`NX` 处安全停止，不跨未知。
- **`find_and_goto`**：复合技能。先按 `query` / `affordance` / `category` 查当前语义图，命中则直接转入地标观赏点；没命中且 `auto_explore` 默认 true 时启动前沿探索，VLM 认出目标后**立即切换**到地标导航（事件 `target_found`）；前沿耗尽仍未找到则 `target_not_found`。若语义层未启用/缺 key，返回 `semantic_inactive:disabled` 或 `semantic_inactive:missing_vlm_api_key`；无任何检索条件返回 `query_affordance_or_category_required`。
- **`follow`**：10 Hz 本地社交跟随。`player` 省略时选最近可见玩家；空房且 VRChat 日志确认 `in_world_count==0` 时返回 `no_other_players_in_world`；仍有玩家但视野暂空时进入 `scanning` 找人。状态机：`chasing`（追到 `stop_dist_m` 外）→ `holding`（≤stop+0.15，停驻并面向玩家）→ 玩家走远超过 `resume_dist_m` 后回到 `chasing`；丢失时先 `seeking_last_known`（走到最后 3D 位置，0.7 m 站距），再沿离屏方向 `scanning` 最多 360°，`max_lost_s` 到或扫完发 `player_lost`。事件还有 `follow_started`、`player_reached`、`player_resumed`、`player_reacquired`。
- **`approach_player`**：等于 `follow` + `approach_once=True`。只执行“找到/走近并面向”一次，到达后发 `arrived`（reason `player_approached`）并清理 follow goal，不进入持续跟随；返回 `mode:"approach_player"`。
- **`explore`**：启动前沿探索；语义开启时也会积累地标并参与 `find_and_goto`。`wait_s>0` 可等 `explore_done`（reason 如 `no_frontier`）。
- **`cancel`**：立即取消当前导航/地标/寻找/跟随目标并停车，但**不停止 NavMesh 会话**；若要停止会话用 `/worldmodel/navmesh/stop`。`cancel` 自身不依赖 `auto_cancel`（该参数只属于带 `wait_s>0` 的等待返回）。

### 3.3 异步、等待、终态与失败

- `wait_s=0`：返回 `{ok:true, async:true, action, result, event_seq, est_dist_m, est_eta_s}`。这只是一次性受理；`est_dist_m`/`est_eta_s` 可能为 `null`。用 `event_seq` 配合 `GET /worldmodel/navmesh/events?since=…` 长轮询，或下一次 `brief(since_event_seq=…)` 收增量；不要高频轮询整张地图。
- `wait_s>0`（工具上限 60 s，CLI/HTTP 可达 90 s）：服务端事件驱动等待，返回 `ok`、`async:false`、`done_reason`、`elapsed_s`、`moved_m`、`result`、`receipt`。`receipt` 是当前简报（`dynamic_text`、`delta`、`cursors`、`recovery_options`、按 `with_image` 带的 SoM/overview）；`moved_m` 是起点到终点的地图坐标欧氏距离，不是路程。
- 成功 `done_reason` 例：`arrived`、`landmark_arrived` / `arrived_view`、`explore_done`、`player_reached`、`player_approached`。失败例：`timeout`、`blocked:<reason>`（连续 4 s 处于 blocked）、`drive_blocked:<drive_block>`、`target_not_found`、`player_lost`、`aborted:<reason>`、`cancelled`、`session_stopped`；`aborted`/`cancelled` 等也在等待循环的终态集合里。
- `ok:false` 且 `auto_cancel` 为 true：等待失败后目标已自动取消；若 `auto_cancel:false`，目标可能还在执行，需 `cancel` 或继续等待。`auto_cancel` 不会在 `ok:true` 的到达后触发取消。只有 `ok:true` 的终态回执才是到达语义；`arrived_view` 表示到了可看的站位但因驾驶门（例如 `autonomy_not_armed`/`stereo_stale`；事件里的 reason 可能是该门名）无法完成最终朝向，**不是完整到达**。
- 立即拒绝通常给 `ok:false, reason`（如 `navmesh_not_running`、`semantic_inactive:...`、`landmark_not_found`、`goto_target_required`、`no_other_players_in_world`），并尽量带 `recovery_options`；等待失败的回执里也会带 `recovery_options`（2–4 条可直接执行的脱困/改向建议）。把这些原因如实转告用户，不要自己改成“已到达”。

## 4. 其他只读接口、事件与图像

| 接口（均需后端 token） | 用途 |
|---|---|
| `GET /worldmodel/navmesh` | 完整状态/位姿/栅格；`?grid=1&layer=tristate&annotate=1` 取栅格 PNG |
| `GET /worldmodel/navmesh/context` | 宿主无关 L0 空间上下文：`static_text` / `dynamic_text` 分层、`armed`、`players`、`matched_history`、`text`；支持 `q`、`history`、`refresh`、`near_m`、`near_limit` |
| `GET /worldmodel/navmesh/events` | 事件长轮询：`since`、`wait_s`(0..30)、`kinds`；返回 `seq`、`events`、`timed_out` |
| `GET /worldmodel/navmesh/landmarks` | 语义地标列表/检索；`q`、`category`、`affordance`、`navigable_only`、`include_overhead`、`include_props` |
| `GET /worldmodel/navmesh/frontiers` / `zones` | 编号前沿 `F1…` / 开放空间区 `origin`、`Z1…`（`limit` 分别 1..16） |
| `GET /worldmodel/navmesh/som` | 仅取第一人称 3D SoM（`max_width` 240..1280、`max_age_ms` 250..30000、`quality` 50..95） |
| `GET /worldmodel/navmesh/recall_kf` | 按地标/query/frontier/zone/xy/kf 召回有缩略图的关键帧；`history=1` 时按 id/query 扫历史 `semantic_obbs.json` |
| `GET /worldmodel/navmesh/coverage` | 覆盖俯视/洞分类的只读快照（`/coverage` 页） |
| `/worldmodel/navmesh/memory*` | 世界/会话列表、更新标签/钉住、删除、配额清理、缩略图（`/navmesh/memory` 页） |

事件（`_emit_nav_event`）：`follow_started`、`player_reached`、`player_resumed`、`player_reacquired`、`player_lost`、`find_started`、`target_found`、`target_not_found`、`landmarks_updated`、`arrived`、`arrived_view`、`aborted`、`blocked`、`explore_done`、`cancelled`、`session_stopped`、`bump_barrier`。事件是导航层发出，不是 VRChat 的独立定位真值。

**`dsh_nav_ctl.py` 常用命令**：`status` / `brief` / `landmarks` / `frontiers` / `zones` / `context` / `events` / `recall-kf` / `start`（`--record`、`--no-images`、`--semantic`/`--no-semantic`）/ `stop-session` / `arm --ttl` / `disarm` / `goto-landmark` / `goto-zone` / `goto-frontier` / `goto-dir` / `goto x y` / `find-goto` / `follow` / `explore` / `act` / `wait` / `cancel` / `estop` / `snap --annotate` / `grid` / `overview`。

- `estop` = 取消 NavMesh 目标 + `/autonomy/stop` + `/osc/stop_movement`（加 `--disarm` 才解除武装）；它是导航/自主层的停车，不是 `body_stop(scope="freeze")` 的身体冻结。
- 默认拒绝非回环 URL（除非显式 `--allow-remote`）；`--token` 优先于环境变量；不要把 token 写进脚本/回包。

## 5. 当前能力与已落地默认（2026-12-22）

- **导航基线**：`world_scale=0.755` 基准并按本场眼高自动缩放（`config.py::NavmeshConfig`、`OnlineNavConfig`；`avatar_ref_eye_height_m` 参考值 1.2577 在运行配置中），`expected_baseline_m=0.126`；位姿 20 Hz 航位推算 + ORB/PnP 回环（只修平移，朝向 HMD），`loop_closure=true`、`xsession_world_tree=true`。
- **双目与安全**：`stereo_backend="las2"`（LAS2-M，XPU；缺少 `.venv_las`/torch/权重时退回 SGBM）；`stereo_subprocess=true`；部署 `[navmesh]`：`radius_m=0.32`、`stop_ahead_m=0.70`、`local_avoid=true`。`local_avoid` 开启时会按实测速度拉长动态急停距离（`max(stop_ahead_m, 0.45+0.30*v)`）并做近距渐变减速/绕行；盲走被双目失效、未定位、Dashboard 遮挡等门禁阻止。
- **语义 OBB**：`[navmesh.semantic].enabled=false` 默认关；开启后才有 3D 地标/affordance/room_zone 与 hazard/mirror 数据。`brief` 返回的 `som_frame.marks`/`matched_landmarks` 与 `act` 的 `goto(mark|query|entity_id)`、`find_and_goto` 依赖它；未开时仍可用坐标/区域/前沿/方向/玩家跟随。所有键、环境变量与费用/隐私见语义运维文档。
- **镜面防护屏障**：`5125df8` 落地。仅当语义 OBB 已认出 `mirror` 平面时才生效（`_mirror_planes_snap` 来自 `IncrementalSemanticMap.mirror_planes()`）：裁剪镜后虚像点、给镜面玻璃走廊余隙、在栅格中封堵/抹除幻影房、过滤镜中倒影的视觉人形，并把镜面地标的观赏站距保到 ≥1.85 m。语义关闭时该防护不激活，不能把“默认有镜面防护”当作事实。
- **社交跟随**：`follow_player` 10 Hz 本地闭环，`stop_dist_m` 默认 1.6，`resume_dist_m` 默认 stop+0.6，`max_lost_s` 默认 12；逻辑在 `backend/nav_online.py`，`nav_follow.py` 保留纯追逐/路径跟随组件。
- **日志权威名单**：`backend/vrchat_log.py` 读取 VRChat `output_log_*.txt`（默认 `%USERPROFILE%\AppData\LocalLow\VRChat\VRChat`，`VRC_LOG_DIR` 覆盖；非 dry-run 默认启动，`VRC_DISABLE_LOG_WATCHER=1` 关闭）。维护 `vrchat:player:*` 权威实体；`brief.players` 给 `in_world_count`、`roster`、`visible`、`vrchat_log_active`、`reflections_filtered` 等。日志确认空房时，纯视觉 person 误检被抑制；它不替代视觉测距/朝向。
- **其他 12 月新增**：`find_and_goto` 发现后无缝转导航；`recall_kf` 与 `brief.query` 的历史 `semantic_obbs.json` 标签/缩略图召回；`dsh_nav_ctl.py` 薄 CLI；L0 `context`；长轮询 `events`；`bump_barrier` 透明玻璃/空气墙碰壁后注入临时障碍；3D SoM 标注。以上均以当前代码为准，不把历史实验（如已证伪的离线 2.5D 路线）当现行能力。

## 6. 已知边界与排查顺序

- 坐标是**自建会话地图系**（世界米 = 追踪米×`world_scale`），不是 VRChat 世界坐标；会话之间不共享同一坐标系（跨会话检索/世界树是另一套机制）。`goto` 的 `x/y` 只供熟悉地图的 CLI/HTTP 使用。
- `brief` 的 `static_text`/`dynamic_text` 和 `moved_m` 都来自后端自身位姿与语义，不能独立证明 VRChat 里真的走到了；`arrived_view`、`player_reached` 等是导航层状态，不是游戏真值。
- `navmesh` 未运行 → `navmesh_not_running`；未武装 → `drive_block=autonomy_not_armed`；有自主目标 → `autonomy_goal_active`；双目/位姿过期 → `stereo_stale`/`not_localized`；SteamVR Dashboard → `dashboard_visible`。按这个顺序先排门禁，再调目标。
- 语义关闭或未配置 VLM Key：地标类 goto/find_and_goto 不可用（`semantic_inactive:...`），但地图/前沿/区域/相对方向盘/玩家跟随仍可用；配置与排障跳到语义运维文档。
- 长会话漂移与跨趟错位仍有已知局限：`world_scale` 缩放基准、漂移、回环覆盖等旧结论见 `Docs/FACTS.md` §二/§三/§七；不要在单次成功 `goto` 后声称“全局定位已解决”。
- 安全/护栏：不要并行使用 `vrc_autonomy_goal` 与在线 NavMesh 目标（`body_goal` 委派或 `/worldmodel/navmesh/*` 发起的导航）；急停用 `body_stop(scope="all")` 或面板急停（冻结语义不同）；`dsh_nav_ctl.py estop` 不等同于身体 freeze。

## 7. 相关文档（历史 vs 现行）

- 现行：本文；[在线3D语义OBB与云端VLM运维（现行）](在线3D语义OBB与云端VLM运维（现行）.md)；根 `README.md` 的在线建图章节；`backend/README.md` 的接口章节。
- 历史：`Docs/archive/slam-navigation/SLAM代码地图.md`（2026-10-09 代码地图，已过时）；`Docs/archive/slam-navigation/自动到达能力差距清单.md`（2026-10-09 历史清单，已被本工具面覆盖）；`Docs/FACTS.md` §五/§六（当前值优先；语义 OBB 条已同步修正，见语义文档说明）。
