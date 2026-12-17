# Qwen3.5-2B 零样本点定位最小验证定案（2026-12-16）

> **一句话定案**：按 G6 定案 §5.4 做的最小验证已跑完。**Qwen3.5-2B（Q4_K_M，未微调，A770 上 inferzero serverz.exe）在自家 0.8B 同架构基座上把「零样本 2D 像素点」从不可能变成可用**：单张 448×256 图像非思考模式端到端墙钟 **中位 ~260 ms**，25 个正样本「点落在目标框内」粗命中 **17/25 = 68.0%**（留出世界 8/10 = 80%，实拍内世界 9/15 = 60%），**但还不能直接接控制器**——无思考模式存在明显的坐标锚点坍缩（常落到图像左侧 x≈100/1000 或中心附近），负样本正确拒答仅 **5/8 = 62.5%**（3 个不存在的物体被误答 vis=true 并给出了锚点坐标）。
>
> **建议**：方向过线（延迟完全够高环、精度对「粗指路」够用），但**下一步不是直接上闭环**，而是先解决 ① 拒答/幻觉；② 锚点坍缩与细粒度定位（换更强 prompt / 自一致性 / 局部裁剪），或评估 4B；再谈 60Hz 控制器。

---

## 一、模型与运行环境

| 项 | 值 |
|---|---|
| 权重 | `unsloth/Qwen3.5-2B-GGUF` 的 `Qwen3.5-2B-Q4_K_M.gguf`（1,280,835,840 B，1.19 GiB，320 tensors，24 层，vocab 248320）+ `mmproj-F16.gguf`（668,227,264 B，637 MB，clip 331M，768 输入，24 层，256..2048 tokens/图） |
| 落地路径 | `tools/llama.cpp/gguf/qwen35-2b-Q4_K_M.gguf`、`tools/llama.cpp/gguf/qwen35-2b-mmproj-F16.gguf`（均在已 gitignore 的 tools/llama.cpp 下） |
| 下载 | 直连 huggingface.co 仅 ~5 KB/s；改用 `hf-mirror.com` + 16 路 Range 并行下载器 `tools/download_gguf_ranges.py`，70 s 完成；mmproj 直接 curl 镜像 |
| 服务端 | inferzero `serverz.exe`（2026.12.13.02-win64，与 G6-v1 同一个），`ARC_140T=0`，`--port 18110 --ctx 8192`（mmproj 由 `--mmproj` 显式传入），未加 `--image-min/max-tokens`（默认 256..2048；448×256 被切成 **286 vision tokens**，编码 ~100 ms） |
| GPU | Intel Arc A770 16GB：加载后 `GPU 3.21 GiB`（mmproj 编码在 GPU）；模型加载 6.1 s，首次 kernel warmup 29.7 s（一次性） |
| 文本能力抽检 | 常识/两数比较/2+2 正常；一步以上的心算会错（「20% 贵于 50 元 → 140」错，答案应为 60），说明 2B 无思考模式的算术/数感较弱，与坐标锚点行为一致 |

> 注：`G:\vrc_recording` 下有 10 个会话的原始 `L.mp4`（1080×606，30 fps，14k 帧）与数据集 `m0_policy_448_v11rpos_v2`；本次验证直接用数据集 448×256 原图。

---

## 二、评测集与口径

`tools/vla2b_probe_eval.py`（新增，纯标准库+Pillow，不改任何现有运行时）：

- **正样本 25 个**（人工目视在 448×256 原图上标框，见脚本 `EVAL_SET`，每张回绘图为 2x 原始图 + 绿框=GT + 红十字=预测点）：
  - `real_in_train` 15 个：源自 G6 真机截图 `.tmp/g6_*.jpg`（实拍 `wrld_paint` 8 个：木画架×2、长木桌×2、窗下木桌、大窗×2、蓝瓶、前景树干；实拍 `wrld_water` 7 个：帐篷×4[含暗光近距离、左缘截断、远处小帐篷]、篝火、白色投影幕、高草×2）。这两张图属于训练集内世界（见 G6 定案勘误）。
  - `heldout` 10 个：来自**零泄漏留出世界** `wrld_Soft_Sea`（165 帧黑告示屏、拱形门、壁挂小电视；423 帧环形沙发；471 帧海景）与 `wrld_paint_night`（169 帧金属架、藤蔓树干、暗门洞；649 帧砖墙；673 帧暗处木桌）。
- **负样本 8 个**：`red bus`、`wooden bookshelf`、`tripod`、`red car`、`round coffee table`、`computer monitor`、`floating platform`、`wooden pier` —— 均为该帧内目视不存在且 2B 自己答「不可见」的对象。
- **提示词**（默认 `vis`）：`Locate the {obj} in this image. Answer with a JSON object: {"vis": true, "p": [x, y]} if visible, where x,y are normalized integers 0-1000 (origin top-left, x right, y down); otherwise {"vis": false}.`
- **采样**：`max_tokens=96, temperature=0.0, presence/frequency=0.0, repeat=1.0, reasoning_effort=none`（非思考模式；见 §四 关于思考模式的实测）。
- **判据**：正样本 = `vis=true` 且预测像素点（归一化 × 图像宽高）落在人工标注框内；负样本 = `vis=false`（正确拒答）。单点不用 IoU。

---

## 三、实测结果（A770，Qwen3.5-2B Q4_K_M，非思考模式）

### 3.1 三种输出格式横向对比（同一 25 pos + 8 neg）

| 指标 | `vis`（默认） | `vis_close`（+close） | `point_2d` |
|---|---:|---:|---:|
| 正样本框内命中 | **17/25 = 68.0%** | 17/25 = 68.0% | 14/25 = 56.0% |
| 实拍内世界 15 pos | 9/15 = 60.0% | 9/15 = 60.0% | 8/15 = 53.3% |
| 留出世界 10 pos | **8/10 = 80.0%** | 8/10 = 80.0% | 6/10 = 60.0% |
| 负样本正确拒答 | **5/8 = 62.5%** | 3/8 = 37.5% | 0/8 = 0% |
| 端到端墙钟 中位 / 最大 | **263.1 / 418.7 ms** | 292.4 / 477.8 ms | 313.3 / 717.1 ms |
| server 纯生成 中位 | 171.9 ms（23 tokens @ ~140 t/s） | 203.6 ms | 229.6 ms |

结论：`vis` 格式同时拿到最好的点精度与拒答率，后面闭环若用 2B，应锁这套格式。

### 3.2 分世界命中

| 世界 | 类型 | 正样本命中 | 负样本拒答 |
|---|---|---:|---:|
| `wrld_paint`（明亮画室） | 实拍·训练集内 | 4/8 = 50.0% | 1/2 |
| `wrld_water`（暗夜海滩） | 实拍·训练集内 | 5/7 = 71.4% | 1/1 |
| `wrld_Soft_Sea` | 留出（零泄漏） | 4/5 = 80.0% | 1/2 |
| `wrld_paint_night` | 留出（零泄漏） | 4/5 = 80.0% | 2/3 |

值得注意的是：**留出世界命中率（80%）反而高于实拍亮画室（60%）** —— 后者目标更密、小物体（蓝瓶、树干、投影幕）多，说明难点在「密集场景里指准」，而不是「记不记得这张图」。

### 3.3 逐条明细（`vis` 格式）

| ID | 类型 | 物体 | 预测 px（448×256） | 命中 | 墙钟 ms |
|---|---|---|---|:---:|---:|
| P01 | 实拍画室 | wooden easel | [122,111] 偏左（离框 16px） | ✗ | 418.7 |
| P02 | 实拍画室 | wooden worktable | [346,136] | ✓ | 269.5 |
| P03 | 实拍画室 | large window | [373,85] | ✓ | 269.5 |
| P04 | 实拍画室 | wooden worktable（窗下桌） | [45,154] 打到左侧木柜 | ✗ | 252.0 |
| P05 | 实拍画室 | blue bottle | [391,136] 偏右 3px | ✗ | 243.3 |
| P06 | 实拍画室 | wooden easel（远处） | [328,123] | ✓ | 276.3 |
| P07 | 实拍画室 | large window | [373,85] | ✓ | 276.1 |
| P08 | 实拍画室 | tree trunk | [90,128] 偏左 38px | ✗ | 276.7 |
| P09 | 实拍海滩 | white tent（暗光近） | [140,131] | ✓ | 259.6 |
| P10 | 实拍海滩 | campfire | [211,148] 偏右 21px | ✗ | 266.2 |
| P11 | 实拍海滩 | white tent（左缘截断） | [4,59] | ✓ | 263.1 |
| P12 | 实拍海滩 | white tent（远处小） | [224,123] | ✓ | 244.2 |
| P13 | 实拍海滩 | white projection screen | [300,128] 点在幕右侧灯阵上，偏 17px | ✗ | 304.9 |
| P14 | 实拍海滩 | grass | [305,136] | ✓ | 268.4 |
| P15 | 实拍海滩 | grass | [170,154] | ✓ | 243.1 |
| P16 | 留出 Soft_Sea | black signboard | [45,110] | ✓ | 271.2 |
| P17 | 留出 Soft_Sea | arched doorway | [194,85] | ✓ | 261.1 |
| P18 | 留出 Soft_Sea | black television | [45,102] 落到左侧黑告示屏（锚点 x=100） | ✗ | 289.9 |
| P19 | 留出 Soft_Sea | sectional sofa | [149,162] | ✓ | 281.6 |
| P20 | 留出 Soft_Sea | ocean | [45,128] | ✓ | 257.6 |
| P21 | 留出 paint_night | metal shelving | [45,102] 锚点 x=100 | ✗ | 246.7 |
| P22 | 留出 paint_night | vine tree trunk | [263,123] | ✓ | 293.0 |
| P23 | 留出 paint_night | dark doorway | [410,136] | ✓ | 264.3 |
| P24 | 留出 paint_night | wooden worktable | [346,121] | ✓ | 250.2 |
| P25 | 留出 paint_night | brick wall | [45,102] | ✓ | 241.1 |

负样本 8 条（`vis` 格式）：`red bus` ✓拒答；`wooden bookshelf` ✗误答 vis=true p=[45,123]；`tripod` ✓拒答；`red car` ✓拒答；`round coffee table` ✓拒答；`computer monitor` ✗误答 p=[420,124]；`floating platform` ✗误答 p=[373,229]；`wooden pier` ✓拒答。

> 注：原 N04 用 `large window` 时模型有争议（点到了海景窗的边），且 2B 纯 QA 也答 visible；为保口径纯净已换成该帧确定性不存在的 `red car` 并重跑全部三种 prompt。

### 3.4 回绘红点核验

全部 33 张回绘叠加图在 `.tmp/vla2b_eval/overlays/{id}_{obj}.jpg`（2x 原图，绿=GT 框，红=预测），另有汇总 `sheet_pos_1..3.jpg`、`sheet_neg.jpg`。肉眼逐张核对后与脚本判据一致：17 个命中里 14 个是唯一且贴目标的精准点（画架、木桌多次命中、帐篷近/截断/远三种场景、拱门、沙发、藤蔓树干、暗门洞、暗木桌、海景、砖墙等），3 个是「大框+锚点碰巧在内」（P03/P07 大窗同点 [373,85]、P25 砖墙同点 [45,102]）。

---

## 四、发现的硬问题（必须写进下一阶段输入）

1. **锚点坍缩（anchor collapse）**：25 个正样本里归一化坐标 `[100,400]`（→[45,102]）出现 3 次、`[833,333]`（→[373,85]）2 次，其余大量是 `x=100`（左缘列 100/1000）或 `(773,533)`/`(733,480)` 这类整百整十的「档位」。无思考模式只吐 23 个 token 的固定模板，坐标倾向落到几个高频锚点；4 个正样本 miss 是直接落到 x=100 锚点（P04、P18、P21 等）。
2. **负样本拒答不可靠**：`vis` 格式 5/8 正确拒答，3 个误报；换 `point_2d` 格式 0/8 拒答（恒定吐 `[500,800]`/`[900,600]` 这类锚点）；`vis_close` 带 close 字段时拒答降到 3/8，且 4 个 `close=true` 里 2 个错（P04 打偏仍报 close=true；P22 树干报 close=true）。**不能把模型自报的 vis/close 当真值信任**。
3. **思考模式不可用**：`reasoning_effort!=none` 时 2B 在 900~1600 token 内反复循环「Let's try to be more precise / I see a hanging light fixture」，`finish_reason=length` 且 `content` 为空；11.4~11.8 s 仍出不来答案。`chat_template_kwargs.enable_thinking=true` 与 `reasoning_effort=none` 同传时被覆盖（输出仍为 35 token 非思考）。**只能走非思考模式**。
4. **小物体与密集场景漂**：蓝瓶差 3px、树干差 38px、画架差 16px、篝火差 21px、投影幕点在旁边灯阵上 17px —— 单点坐标粒度约 ±20~40px（448 宽下约 5~9% 画面宽度），用于「凑近几步再重定位」够用，用于「一步精准对准」不够。
5. **2B 文本算数弱**（一步心算错）：提示设计时避免让它做多步数值推理；坐标用 0-1000 归一化整数字面量输出，别再让它换算像素。
6. **坐标先验偏左/偏上**：大量预测落在 x≈45~140、y≈100~160（左中区域），与物体在画面中的真实分布相比明显左偏；镜像对称性未测（下一步应补左右镜像对，类似 G6 的 60 组 1:1 镜像测试）。
7. **分辨率不是瓶颈**：把留出图 448×256 放大到 896×512 / 1344×768 再问，预测归一化坐标变化很小（如沙发 [488,783]→[500,688]→[488,608]），输入 token 从 383 涨到 1105 但精度无实质改善，反而墙钟 0.59→0.95 s。原分辨率（286 tokens，~100 ms 编码）即可。

---

## 五、结论与下一步建议（决策用）

| 门槛 | 结果 | 判断 |
|---|---|---|
| A770 实时性（2~3 Hz 目标） | 中位 263 ms，最大 419 ms（448×256） | **过**（与 0.8B 端到端策略 228~333 ms 同档，且只需 12~23 输出 token） |
| 零样本粗定位（框内） | 68%（留出 80%） | **过线够「粗指路」，不够「一步到位」** |
| 拒答/不幻觉 | 62.5% | **不过**（3/8 负样本误报） |
| 精定位 / 稳定性 | ±20~40px，锚点坍缩 | **不过**（需后处理或多采样/裁剪） |

**建议路线（按性价比排序）**：
1. **拒答外包**：不要让 2B 自己判断可不可见；用另一轻量检测/云 VLM 或「多尺度+裁剪复核」做验证；控制器只接受「点 + 与当前画面主体的空间一致性」检查。
2. **点→方向**只需 x 坐标相对画面中心：2B 的粗点（±20~40px）已足以给出左右/居中；控制器用 FOV=102.45° 换算目标角并走小步闭环（每步转 5~15° 再重问），别指望一次到位。
3. **消除锚点**：对同一帧做左右镜像/轻微平移多次提问取一致性，或 5 样本 T=0.6 自洽投票（实测 easel 5 样本给出 [691,456]/[323,389]/[354,538]/[242,403]/[498,643]，方差很大 → 需要投票过滤而非单样本）；或换 4B（Qwen3.5-4B Q4_K_M 同 serverz 兼容，需再下 ~2.5GB）对比同为非思考模式的锚点率。
4. **接入顺序**：先做 `look_at(landmark)` 这类「只需要方向」的原子工具跑 10 次真机；过线后再碰 approach（需深度/框距）。

---

## 六、复现命令

```powershell
# 1) 拉起 Qwen3.5-2B（18110 端口，ARC_140T=0）：
$env:ARC_140T='0'
.tools\inferzero\2026.12.13.02-win64\bin\serverz.exe `
  -m tools\llama.cpp\gguf\qwen35-2b-Q4_K_M.gguf `
  --mmproj tools\llama.cpp\gguf\qwen35-2b-mmproj-F16.gguf --port 18110 --ctx 8192

# 2) 零样本点定位评测（33 项，约 10~15 s）：
.venv\Scripts\python.exe tools\vla2b_probe_eval.py --prompt vis --out .tmp\vla2b_eval
# 变体：--prompt vis_close / --prompt point_2d
# 产物：.tmp/vla2b_eval/results.json（summary+逐条）+ overlays/*.jpg（2x 回绘）+ sheet_*.jpg
```


> 下载脚本：`tools/download_gguf_ranges.py`（仅标准库，16 连接 Range；本次 70 s 下完 1.22GB）。
> 服务日志：`.tmp/qwen35_2b_server.err.log`（每条请求含 image token 数、编码耗时、prompt/gen 耗时）。

---

## 七、本次新增文件清单

| 文件 | 说明 |
|---|---|
| `tools/vla2b_probe_eval.py` | 2B 零样本点定位评测脚本（评测集定义 + 三种 prompt + 统计 + 2x 回绘） |
| `tools/download_gguf_ranges.py` | 多连接 HTTP Range GGUF 下载器 |
| `tools/llama.cpp/gguf/qwen35-2b-Q4_K_M.gguf`、`qwen35-2b-mmproj-F16.gguf` | Qwen3.5-2B Q4_K_M + mmproj-F16（已 gitignore） |
| `.tmp/vla2b_eval/`、`.tmp/vla2b_eval_close/`、`.tmp/vla2b_eval_p2d/` | 三次全量结果 + 回绘图（`overlays/` 33 张 + `sheet_*.jpg`） |
| `.tmp/vla2b_probe/` | 探针迭代过程（诊断画布、网格图、round1~3 prompt 对比、thinking 测试） |
| `Docs/Qwen3.5-2B零样本点定位最小验证定案（2026-12-16）.md` | 本文 |
