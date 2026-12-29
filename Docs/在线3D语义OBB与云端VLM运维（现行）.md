# 在线 3D 语义 OBB 与云端 VLM 运维（现行）

> **状态：现行。** 复核日期：2026-12-22；基准 HEAD `1320cbe`（2026-12-22 01:15 +0800）。
> 范围：`[navmesh.semantic]` 的在线增量 3D 语义 OBB（`backend/nav_semantic.py`、`nav_obb.py`、`nav_semantic_vlm.py`）与它的 UI、配置、云端 VLM、费用/隐私、保存、危险区与故障边界。
> 配套：[NavMesh-Agent工具面与当前能力（现行）](NavMesh-Agent工具面与当前能力（现行）.md)。本文只按当前代码与配置写；不把 VLM 输出当独立真值。

## 0. 一句话结论

这是一层**默认关闭**、需要云端 VLM 的在线静态场景标注：从双目关键帧的 RGB + 深度生成/合并 3D OBB、房间分区、affordance 和危险区，供 NavMesh `brief` / `act` 接口（`GET /worldmodel/navmesh/brief`、`POST /worldmodel/navmesh/act`；主模型经 `body_goal` 委派中层大脑，2026-12-23 收口后 `vrc_nav_brief` / `vrc_nav_act` 不再注册为独立 LLM 工具）的地标 goto、`find_and_goto`、3D SoM 标注使用；它**不是**旧的 2D 人物语义识别，也不是离线 2.5D 建图。

**打开方式**：在 `/navmesh` 页面启动会话前勾选「语义 3D (VLM)」，或在 `plugin.toml` 的 `[navmesh.semantic]` 设 `enabled = true` 并启动会话。默认 `enabled=false`、`plugin.toml` 也不开启；会话运行中 UI 会锁定该勾选框，不能中途热开。

## 1. 与旧 2D 语义 / 离线语义的区别

| 维度 | 旧 2D 语义（`[vision]` 的 `semantic_backend` / `vrc_semantic_commit`） | 本层的在线 3D 语义 OBB |
|---|---|---|
| 对象 | 当前画面的检测实体/目标（常见是人物类别、NPC/物件标签） | 静态场景地标：家具、门/窗/镜/portal、画作、物体簇、危险地面 |
| 几何 | 2D 框/类别缓存，附在稳定视觉 `avatar:session:*` 上 | 跨关键帧融合的 3D OBB、占据脚印、房间分区、视角站距 |
| 存储 | 主体是内存态世界状态/语义候选，不写 3D 图 | 有记忆/录制且 `auto_save=true` 时，每场会话写 `semantic_obbs.json`（含 pose、observations、entities 等） |
| 触发 | 主 LLM 回合内提交，或独立 OpenAI-compatible worker | 在线关键帧覆盖门通过后异步调用云端 VLM |
| 用途 | 帮助 LLM 理解/选择当前可见目标 | `brief`/`act` 的地标检索、3D SoM、`find_and_goto`、危险区/镜面护栏 |

本层与「世界身份」（`backend/world_model.py`）、按世界分区的关键帧记忆（`nav_memory.py`）、离线 2.5D 流水线是**不同层**。不要用 `world_model` 这个词泛指本层。

## 2. 开关、启动与状态

1. **配置默认**：`plugin.toml` 的 `[navmesh.semantic] enabled = false`；`config.py` 的 `NAVMESH_SEMANTIC_KEYS` 允许这些键，`SemanticConfig.enabled` 也是 `False`。
2. **单次开启**：独立后端 `/navmesh` 页勾选「语义 3D (VLM)」后点「启动」。`navmesh.js` 把 `semantic: checkbox` 放进 `POST /worldmodel/navmesh/start`；`navmesh.start(semantic=...)` 只在启动时覆盖配置，**不是在运行中切换**。
3. **默认开启**：把 `[navmesh.semantic] enabled = true` 写入 `plugin.toml`（或其他后端实际加载的同名配置来源），下一次启动会话生效。
4. **验证是否生效**：看 `GET /worldmodel/navmesh` 返回的 `semantic.enabled/active/reason/vlm`，或 CLI `python research/tools/dsh_nav_ctl.py status`（紧凑字段）。UI 状态条会显示「缺少 VLM API Key」「已关闭（启动前勾选启用）」或实体/在途/完成/估算费用等。
5. **运行期关闭/退出**：停止 NavMesh 会话（`/navmesh` 的停止或 `POST /worldmodel/navmesh/stop`）即结束当前语义实例并尝试落盘；如需不再启动，务必把 `enabled=false` 或下次不勾选。

启动时的前置判定（`OnlineNavigator._begin_semantic`）：`enabled=false` → `reason="disabled"`；没有 RGB source → `no_rgb_source`；未配置 VLM base_url 或 api_key → `missing_vlm_api_key`（导航照常，但地标类工具返回 `semantic_inactive:...`）；初始化异常 → `init_error:<Exception>`。

## 3. `[navmesh.semantic]` 配置参考（18 个键）

`config.py::NAVMESH_SEMANTIC_KEYS` 是合法键白名单；其范围与 `backend/nav_semantic.py::SemanticConfig` 的代码默认值如下。`plugin.toml` 只显式写了 5 项；其余取代码默认。

| 键 | 代码默认 | `plugin.toml` 值 | 合法范围 | 作用 |
|---|---:|---:|---|---|
| `enabled` | `false` | `false` | bool | 是否启用本层 |
| `max_in_flight` | `6` | `6` | 1–10 | 同时最多在途的 VLM 请求/工作线程；达到上限时新请求不被受理（不排队） |
| `max_landmarks` | `15` | `15` | 1–30 | 每次 VLM 返回的地标上限（写入 prompt 与解析） |
| `dim_far` | `true` | `true` | bool | 把 `max_range_world_m` 之外的远景柔和压暗，引导模型看近/中景（仍保留封闭镜面空洞） |
| `min_luma` | `10.0` | 默认 | 0–255 | 过暗帧（均值亮度低于它）跳过，省配额 |
| `max_range_world_m` | `3.775` | 默认 | 1.5–10.0 | 语义距离上限，**世界米**；默认对齐 `MapperConfig.range_m=5.0` 追踪米 ×0.755；不得上抬上游 range 来匹配世界米（C41） |
| `min_dist_world_m` | `1.25` | 默认 | 0.2–10.0 | 入口覆盖距离门（世界米）：与已有观测的平面距离**低于它**且同时 `Δyaw<min_yaw_deg` 才判为已覆盖/跳过 |
| `min_yaw_deg` | `35.0` | 默认 | 5–180 | 与 `min_dist_world_m` 联合使用；yaw 差低于它且距离也低于门限时跳过 |
| `min_novel_ratio` | `0.22` | 默认 | 0–1 | 附近已有观测时，朝向视锥覆盖的新格占比低于它则跳过（首次无附近观测/复检不触发） |
| `revisit_ttl_s` | `300.0` | `0.0` | 0–86400 | 同一区域的低频复检 TTL；**0 = 禁用复检**（`plugin.toml` 部署为 0） |
| `max_revisits_per_min` | `1.0` | 默认 | 0–10 | 每分钟复检上限 |
| `stamp_hazards` | `true` | 默认 | bool | 是否把 `hazard_zone` 实体刷进 `NavGrid`（见 §5） |
| `hazard_min_kfs` | `2` | 默认 | 1–10 | 至少被 N 个独立关键帧看到的危险区才参与刷写 |
| `hazard_hard_block` | `false` | 默认 | bool | 是否允许危险区写硬 `OCC`/`PIT`；默认关，只写软代价 `WATER` |
| `hazard_hard_drop_m` | `0.35` | 默认 | 0–5.0 | 开启硬封堵时，实测最低点还须低于地面至少此值（米）才写硬障碍 |
| `enable_carve` | `true` | 默认 | bool | 对 `category="prop"` 的动态小道具做射线穿透清理（有宽限/漏检门槛） |
| `auto_save` | `true` | 默认 | bool | 是否自动/结束时落盘；关掉后所有保存被跳过 |
| `save_interval_s` | `30.0` | 默认 | 5–600 | 周期快照间隔（仅当 revision 变化时落盘） |

未暴露在这 18 个 allowlist 里的固定内部项（不是可写配置）：输入图 `720×405` RGB JPEG（q=88）；VLM `max_tokens=2800`、`temperature=0.0`、`response_format=json_object`，默认 `reasoning_effort=low`；入口要求至少 12,000 点且受 pitch/roll/yaw-rate 等姿态门过滤；这些在 `backend/nav_semantic_vlm.py` 与 `SemanticConfig` 内写死。

## 4. 云端 VLM：环境变量、优先级、费用与隐私

**凭据解析**（`backend/nav_semantic_vlm.py::resolve_vlm_config`，按优先级取第一个非空值）：

| 项 | 环境变量顺序 | 模型默认/说明 |
|---|---|---|
| base URL | `VRC_SEMANTIC_VLM_BASE_URL` → `G6_VLM_BASE_URL` → `OPENAI_BASE_URL` | 会自动在末尾补 `/chat/completions` |
| API key | `VRC_SEMANTIC_VLM_API_KEY` → `G6_VLM_API_KEY` → `OPENAI_API_KEY` | 只从环境变量/根 `.env` 读，不写入 `plugin.toml`/`backend.settings.json` |
| model | `VRC_SEMANTIC_VLM_MODEL` → `G6_VLM_MODEL` → 默认 `gpt-6.1-sol` | 没有 `OPENAI_MODEL` 回退项 |
| reasoning effort | 仅 `VRC_SEMANTIC_VLM_REASONING_EFFORT` → 默认 `low` | 空串则不发送该字段 |

- **环境变量 > 仓库根 `.env`**；`.env` 已被 `.gitignore` 忽略。`.env.example` 展示了 `G6_VLM_*` 名称；语义层另支持 `VRC_SEMANTIC_VLM_*`，base_url/api_key 还可回退到 `OPENAI_BASE_URL` / `OPENAI_API_KEY`（模型名没有通用回退）。
- API key **绝不**写入 `status()`、异常文本或日志；`_sanitize_error` 会把错误字符串中的 key 替换成 `***`。UI 只显示模型名、最近摘要、最后错误等。
- **发送内容**：每次请求把该关键帧的 RGB JPEG（720×405）转成 data URL，连同系统提示词与用户文本发给配置的 OpenAI 兼容 endpoint；API key 只放在 HTTP `Authorization` 头发给该 endpoint。深度点云用于本地投影/测距和远景压暗，不作为图片之外的云端数据上传；不发送音频、聊天内容或其他会话。请按 VLM 服务方的数据留存/隐私政策评估。
- **费用**：每个通过覆盖门的关键帧最多一次逻辑调用（内部最多 3 次 HTTP 尝试，合计受单次 25 s 超时约束）；单次最多 `max_landmarks` 个地标。`status().vlm.cost_rmb` 按代码内置参考单价（输入 ¥0.4、缓存输入 ¥0.04、输出 ¥2.0 / 1M tokens）估算，**不是账单**；最终以服务商计费为准。
- **并发与失败**：`max_in_flight` 个工作线程（硬上限 10）；在途数达到上限时 `submit` 返回 False 并释放票（不堆积队列）；连续 3 次调用失败会打开熔断（约 5 s 起指数退避，最长 120 s），期间的请求被拒绝并计数；接口失败/超时/解析失败/撤销会释放覆盖票，**不阻塞导航/建图线程**。

## 5. 入口门、配额与危险区护栏

- **派发前门**（`IncrementalSemanticMap.try_reserve_keyframe`）：只对关键帧，`refresh` 帧一律不送；固定姿态门（俯仰 ≤22°、滚转 ≤20°、yaw rate ≤40°/s，超门跳过），点数不足 12,000、左右眼撕裂、过暗帧（`min_luma`）跳过；只有与已有观测同时满足「平面距离 < `min_dist_world_m` 且 Δyaw < `min_yaw_deg`」时，才判为已覆盖而跳过（此时除非满足复检 TTL/限速，否则不发）；在附近已有观测（默认 6.5 m 内）且非复检时，还要求朝向新颖格占比达到 `min_novel_ratio`；`max_in_flight` 已达上限时新帧被拒绝；复检受 `revisit_ttl_s` 与 `max_revisits_per_min` 限制。
- **距离上限**：`max_range_world_m=3.775` 世界米（不是追踪米）；C41 的护栏是**下对齐**到 3.775，不改上游 `MapperConfig.range_m=5.0`（追踪米）。
- **危险区刷写**（`IncrementalSemanticMap.stamp_hard_hazards`，在 `grid.build` 前由 `nav_online` 的 `hazard_stamper` 触发）：
  - 只考虑 `category="hazard_zone"` 且 `blocks_nav`、非 overhead、至少 `hazard_min_kfs` 个独立关键帧确认的实体；
  - 玩家实际走过的轨迹（含当前点）落入危险区 footprint 时，**一票否决**并永久撤销该区域的 `blocks_nav`（`walked` 防误封）；
  - 默认 `hazard_hard_block=false`：写 `TerrainClass.WATER` 软代价（让 A* 尽量绕，但不写死墙）；
  - 只有 `hazard_hard_block=true` **且**实测 `min_height_m <= -hazard_hard_drop_m` 时才写硬 `OCC`/`PIT`；低于地面不足的仍只会走软代价或忽略；
  - 仅当危险区/镜面几何指纹变化时才请求重栅格化，避免每帧重写。
- **C41 四条护栏（2026-12-18 裁决，当前有效）**：① `_walked_cleared_obs` 保留 `any()`，不要改多数票；② `max_range_world_m` 保持 3.775 世界米；③ `merge_map_obbs` 漂移阈值不要压到 0.1 m（回环后同物残差仍可 0.34–1.14 m）；④ `fast_turn` 门控不得在 refresh/降级路径绕过。改变这些行为前先重读 `Docs/CONFLICTS.md` **C41**。

## 6. 产物、保存与跨会话边界（核对 FACTS 语义 OBB 条与 C41）

- **当前会话内存**：`IncrementalSemanticMap` 存关键帧局部观测、实体 3D OBB/别名/房间区/affordance/危险区与位姿；`status().semantic` 暴露实体数、revision、在途/完成/失败、`skip_counts`、`saved_path` 等。
- **保存路径**：`OnlineNavigator._semantic_target_path`：若在线关键帧记忆开启（默认 `[navmesh.memory].enabled=true`），写 `<state_dir>/navmesh_memory/<world>/<session>/semantic_obbs.json`；若仅录制而无记忆，写录制会话目录；两者都没有时不落盘。世界身份未设置时记忆不写盘。
- **自动保存**：`auto_save=true` 时，语义 revision 变化且距上次保存 ≥`save_interval_s` 会在后台线程原子落盘；会话结束/关闭时（`_end_semantic`）还会 `force=True` 再保存一次；`auto_save=false` 时这些保存都会被跳过。文件包含 `session_id/world_scale/poses/observations/entities/merged_into` 等，不含 API key。
- **跨会话**：每次 `start` 都新建空的 `IncrementalSemanticMap`，**不会**把旧会话的 `semantic_obbs.json` 加载为当前在线 OBB，也不直接复用旧 3D 几何；`from_dict/load` 目前只在离线工具/测试或旧代码路径可见，生产在线启动不调用。
- **但并非完全“只写”**：`backend/nav_memory.py` 的 `world_label_summary` 会读取前若干场 `semantic_obbs.json` 给 `navmesh_context`/NavMesh `brief` 接口做历史标签提示；`recall_semantic_keyframes` 在 `recall_kf --history` 或 `brief(query=…)` 的 `matched_history` 中按标签/实体 ID 查历史关键帧缩略图。它们只提供历史检索/提示，不会把旧 OBB 合并进当前地图或恢复几何。
- ✅ **FACTS 已同步修正**：`Docs/FACTS.md` 的「在线增量 3D 语义 OBB」条已更新，不再把 `semantic_obbs.json` 写成“只写无消费者”。当前行为是：**当前在线地图不加载旧 OBB，但历史标签与关键帧召回（`world_label_summary` / `recall_semantic_keyframes`）会读取历史文件**；以本节与代码为准。
- **清理**：关闭语义只影响后续建图，不自动删除已有 `semantic_obbs.json`；这些文件随会话记忆目录保留，按世界的配额清理或 `/navmesh/memory` 管理页删除会话/清理时才可能移除。不要删除正在运行会话的文件；要下线可先 `stop` 会话，再清理历史目录/记忆。

## 7. 镜面防护与语义层的耦合

- `nav_online` 的镜面防护（`_apply_live_mirror_guard`、`_clip_kf_points_for_mirrors`、`is_mirror_reflection`、`_pick_landmark_goal` 的镜面 1.85 m 观赏距离等，提交 `5125df8`）依赖 `IncrementalSemanticMap.mirror_planes()` 识别出的 `mirror` 实体平面。**语义层关闭时 `_mirror_planes_snap` 为空，镜面防护不会启用**；不要把它当成无条件的全局能力。
- 语义 VLM 提示词明确要求：把镜子本体标为 `category="mirror"`、`affordances=["mirror"]`，不要把镜中倒影当真实物体；但这是模型提示与后处理，并非独立真值。发现镜面识别错/漏时，先在 `/navmesh` 检查 `semantic` 实体和镜面占位，再决定是否清空当前语义会话重建。

## 8. 失败、降级与已知边界

- **缺 key / 缺 RGB / 关闭**：分别 `semantic_inactive:missing_vlm_api_key` / `semantic_inactive:no_rgb_source` / `semantic_inactive:disabled`（或 `semantic_inactive:<detail>`）。导航仍可做地图/前沿/区域/方向与玩家跟随；只是地标 goto、`find_and_goto`、3D SoM 标号不可用。
- **请求失败**：单次失败不会中断导航；失败票会被释放，可再次被覆盖门选中；连续失败触发熔断后，UI 状态与 `status().semantic.vlm.last_error`/`breaker_trips`/`breaker_retry_in_s` 可查。
- **不保证**：不是每个可见物体都会识别；`max_landmarks`、距离/姿态/新颖度门、云端超时、模型幻觉或标签不稳定都可能漏/错；`hazard_hard_block=false` 时危险区只绕行不封死，`walked` 会把已踩区域撤销；不要把它当安全认证。
- **不保证**：没有已验证的“检测率/召回率/米级精度”通用指标；不要引用历史单场或实验结论去承诺当前云端模型表现。镜面/危险区效果在本机亦需按场景检查。
- **高费用/隐私**：开启即持续产生云端调用；先在 `/navmesh` 查看首批结果与估算费用，确认 provider 的数据处理规则。`max_in_flight` 是并发上限不是费用上限；`revisit_ttl_s=0` 只停复检，仍会对新视点派发。
- **UI/调试**：`backend/standalone_ui/navmesh.html` 的「语义 3D (VLM)」勾选框只影响下一次启动；`navmesh.js` 的叠加层可看 OBB（默认勾选“叠加语义框”，但 OBB 本身要语义层开才有数据）。

## 9. 最小检查清单

1. `[navmesh.semantic]` 是否启用（`plugin.toml` 或启动时 UI 勾选）？
2. `.env` / 环境变量是否至少给了 base_url+api_key（`VRC_SEMANTIC_VLM_*` > `G6_VLM_*` > `OPENAI_*`；模型名仅前两组）？
3. `GET /worldmodel/navmesh` 的 `semantic.reason` 是否为空、`semantic.active=true`？
4. `vlm.max_workers/in_flight/calls_ok/calls_err/breaker_open/cost_rmb` 是否在预期内？
5. `stamp_hazards`/`hazard_hard_block` 是否按需设置？镜面防护是否因语义关闭而未生效？
6. 是否知道 `semantic_obbs.json` 会保留且历史召回会读它；关闭功能不删历史文件？
