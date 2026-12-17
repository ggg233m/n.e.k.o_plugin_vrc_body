# Qwen3.5-0.8B 零样本接地补测（2026-12-16）

> **接续**：`Docs/Qwen3.5-2B零样本点定位最小验证定案（2026-12-16）.md`、`Docs/Qwen3.5-2B与4B零样本接地对比-bbox_2d增补（2026-12-16）.md`。
>
> **一句话结论**：0.8B 在这条零样本接地任务上**明显弱于 2B/4B，不建议作为主定位模型**。它能跑（墙钟中位 217~262ms、显存仅 1.45 GiB），但最好成绩只有 **bbox_native 16/25=64% 命中、IoU≥0.5 仅 10/25、mean IoU 0.398**，并且**所有 Grounding 格式的负样本拒答全部 0/8**，点格式还残留底边锚点（12 次落在画面底部中轴）。严格自定义 `vis` 长模板下更直接崩成 `[0,0]` 畸形输出（命中 20%）。**0.8B 对 prompt 措辞极度敏感**：换成 Qwen 官方短句原生机位（`Locate the {obj}, report the bbox coordinates in JSON format.`）从 64% 拉到与严格 bbox 相同，但仍救不了拒答。
>
> 顺带补做了 **2B/4B 同款原生短句 prompt 的公平复测**——见 §三 12 组总表。结论：短句原生不会让 2B/4B 变好（拒答全部掉到 0~25%），2B 严格 bbox 模板（84%/75%）与 4B 严格模板仍是各自最优。

---

## 一、模型与运行

| 项 | 0.8B | 2B（参照） | 4B（参照） |
|---|---|---|---|
| 权重 | `unsloth/Qwen3.5-0.8B-GGUF` `Q4_K_M` 532,517,120 B（507.8 MB）+ `mmproj-F16` 204,987,232 B（195.5 MB） | `Q4_K_M` 1.28 GB + `mmproj-F16` 668 MB | `Q4_K_M` 2.74 GB + `mmproj-F16` 672 MB |
| 本地路径 | `tools/llama.cpp/gguf/qwen35-08b-*.gguf` | `qwen35-2b-*.gguf` | `qwen35-4b-*.gguf` |
| 结构 | 24 层，embed 1024，vocab 248320；vision 12 层 mmproj | 24 层，embed 2048 | 32 层，embed 2560 |
| serverz 加载 | 3.5 s | 6.1 s | 5.6 s |
| 首次 kernel warmup | 29.6 s | 29.7 s | 37.4 s |
| GPU 驻留（serverz 自报） | **1.45 GiB**（W8 resident 0.48 + model 0.50） | 3.21 GiB | 7.31 GiB |
| 第一次视觉请求冷启动 | 2.70 s（warmup 后首次） | 31.1 s（严格 bbox_native 首请求，kernel 一次性） | 23.7 s（严格 bbox_native 首请求，kernel 一次性） |

全部同一个 `serverz.exe`（`ARC_140T=0 --port 18110 --ctx 8192`，448×256 图像 = 286 vision tokens，编码 ~100 ms）。

---

## 二、0.8B：4 种 prompt 的结果（25 正 + 8 负，T=0，`reasoning_effort=none`）

| 指标 | `vis` 严格长模板（上轮同款） | `point_native` 官方短句 | `bbox_2d` 严格长模板（上轮同款） | `bbox_native` 官方短句 |
|---|---:|---:|---:|---:|
| 正样本框内命中 | 5/25 = **20.0%** | 14/25 = **56.0%** | 16/25 = **64.0%** | 16/25 = **64.0%** |
| ↳ 实拍内世界 15 pos | 3/15 | 8/15 | 10/15 | 9/15 |
| ↳ 留出世界 10 pos | 2/10 | 6/10 | 6/10 | 7/10 |
| 负样本正确拒答 | **0/8 = 0%** | **0/8 = 0%** | **0/8 = 0%** | **0/8 = 0%** |
| IoU mean（25 pos） | — | — | 0.383 | **0.398** |
| IoU ≥ 0.5 | — | — | 7/25 = 28% | **10/25 = 40%** |
| IoU ≥ 0.3 | — | — | 14/25 | 16/25 |
| 侧向方向对（24 个清晰偏心目标） | 17/23 = 73.9% | 21/24 = **87.5%** | 19/23 = 82.6% | 21/24 = **87.5%** |
| 重复预测中心数（25 正） | 14 唯一 | 21 唯一 | 23 唯一 | 24 唯一 |
| 左缘锚点 x≤50px / x=0px | 15 / 13 | 3 / 0 | 0 | 0 |
| 端到端墙钟 中位 / p90 / p95 / 最大 | 222.1 / 282.6 / 543.2 / 2695.5 ms | 216.9 / 378.2 / 497.3 / 502.9 ms | 261.7 / 273.5 / 427.1 / 789.8 ms | 258.8 / 272.5 / 276.3 / 418.6 ms |
| 纯生成 中位（正样本） | 127.2 ms | 153.5 ms | 196.9 ms | 195.9 ms |
| 正样本中位数输出 token | 28 | 34 | 43 | 43 |
| 非 stop / 截断 | P15（length，96tok，p 数组刷屏） | P14/P15/P25（length，多框刷屏） | P22（length，160tok，自然语言跑飞无框） | 0 |

四个 prompt 的原文（`tools/vla2b_probe_eval.py` 的 `PROMPT_VIS` / `PROMPT_POINT_NATIVE` / `PROMPT_BBOX_2D` / `PROMPT_BBOX_NATIVE`）：

- `vis` 严格：`Locate the {obj} in this image. Answer with a JSON object: {"vis": true, "p": [x, y]} if visible, where x,y are normalized integers 0-1000 ...; otherwise {"vis": false}.`
- `point_native`：`Locate the {obj}. Output the point coordinates in JSON format.`
- `bbox_2d` 严格：`Locate the {obj} in the image and report its bbox coordinates in JSON format: {"bbox_2d": [x1, y1, x2, y2], "label": "{obj}"}. Coordinates are normalized integers 0-1000 ... If the {obj} is not visible, return [].`
- `bbox_native`：`Locate the {obj}, report the bbox coordinates in JSON format.`

### 2.1 0.8B 的问题细节（回绘图逐张看过）

1. **严格 `vis` 模板直接崩格式**：25 个正样本里 8 个精确预测为 `(0,0)`、15 个落在四角/左缘（(0,256)、(4,26)、(0,154)、(0,230) 等），仅 9 个是有意义的非退化点（`p=[0,0]` / `[0.99,0.99]` / `[0,1000]` / 4 元素数组 / 多元素数组刷屏），如画架 P01 输出 `p:[0,1000]` → `[0,256]`、大窗 P03 输出 `[0.99,0.99]` → 被当成像素归一化后 `[0,0]`；P25 砖墙的「命中」也是 `[0,0]` 落在 GT 框左上角，纯属巧合。**0.8B 根本不会遵循我们给 2B/4B 设计的 `{"vis":..., "p":[x,y]}` 格式**（它只会 `point_2d` 那种数组/对象输出）。
2. **原生短句才算能用**：`point_native` 下 0.8B 输出的 `{"point_2d":[x,y],"label":...}` 格式 100% 合法（21 个不同中心），命中 56%，方向 87.5%——但仍有**底边锚点**：12 次预测落在底部中轴（x∈[508,513] 归一化 ≈ 228~230px，y≈769~819 ≈ 197~210px），其中 7 个正样本里只有 P15/P19 靠大 GT 框碰巧命中，另外 5 个是负样本（N01/N02/N05/N06/N07）——**0.8B native point 命中 14/25 里有 2 个锚点假命中，真实定位约 12/25=48%**。
3. **原生 bbox 框偏大**：25 个正样本里 **6 个框面积 >40% 全画面**（P04 44.6%、P14 56.2%、P15 70.1%、P19 60.7%、P20 99.8%、P25 99.9%），还有 P04/P08/P19 等横跨整幅的退化框；`bbox_native` 的 16 个命中里 P14/P15 靠大框、P19 靠大框 × 方向；小物体 P01 画架（框到左边画板，IoU 0）、P05 蓝瓶（框到瓶左 30px，IoU 0）、P13 投影幕（框到右侧暗区，IoU 0.116）、P18 电视（框到左侧告示屏，IoU 0）都偏错。
4. **拒答能力不存在**：4 种格式负样本 **全部 0/8**——给 `red bus`/`tripod`/`floating platform` 这类明显不存在的对象，0.8B 全部画框/给点，包括 bbox_native 给 N01 red bus 框 `[350,133,450,350]`（框在左边画架上）。换「Is the {obj} visible in this image? Answer Yes or No」纯问答也只对 5/8，3 个误判 visible（bookshelf/floating platform/wooden pier）。若用 0.8B，拒答必须 100% 外部化。
5. **方向 QA / 通用视觉也弱**：12 条 `Where is ...?` 纯方向问答只对 4/12；bbox_native 的方向 87.5% 主要靠大框中心恰好在正确半边。

### 2.2 0.8B 分世界（bbox_native）

| 世界 | 正样本命中 | 负样本拒答 |
|---|---:|---:|
| `wrld_paint`（实拍亮画室） | 4/8 = 50.0% | 0/2 |
| `wrld_water`（实拍暗夜海滩） | 5/7 = 71.4% | 0/1 |
| `wrld_Soft_Sea`（留出） | 3/5 = 60.0% | 0/2 |
| `wrld_paint_night`（留出） | 4/5 = 80.0% | 0/3 |

暗夜海滩 5/7 是 0.8B 相对最好的一块，但负样本 0/1。

---

## 三、三档规模 × 两套模板：12 组全量表

### 3.1 官方短句原生模板（公平同 prompt）

| 指标 | **0.8B** | **2B** | **4B** |
|---|---:|---:|---:|
| `bbox_native` 正命中 | 16/25 = 64.0% | **19/25 = 76.0%** | **22/25 = 88.0%** |
| ↳ 实拍 / 留出 | 9/15 · 7/10 | 12/15 · 7/10 | 13/15 · 9/10 |
| bbox_native IoU mean | 0.398 | 0.384 | **0.508** |
| bbox_native IoU≥0.5 | 10/25 = 40% | 8/25 = 32% | **14/25 = 56%** |
| bbox_native 负样本拒答 | 0/8 | 0/8 | 2/8（N01/N04 回「There are none.」） |
| bbox_native 墙钟中位 / p95 / 最大（暖） | 258.8 / 276.3 / 418.6 ms | 414.6 / 490.9 / 492.1 ms（首条冷启动 31.1s） | 722.0 / 1089.7 / 1190.2 ms（首条冷启动 23.7s） |
| `point_native` 正命中 | 14/25 = 56.0% | 16/25 = 64.0% | **21/25 = 84.0%** |
| point_native 方向对（24 偏心） | 21/24 = 87.5% | 20/24 = 83.3% | **23/24 = 95.8%** |
| point_native 点中心距 GT 中心 ≤30px | 6/25 | — | — |
| point_native 负样本拒答 | 0/8 | 0/8 | 2/8（N01/N04 回自然语言） |
| point_native 墙钟中位 / p95 / 最大 | 216.9 / 497.3 / 502.9 ms | 313.0 / 475.6 / 739.3 ms | 564.9 / 739.2 / 848.3 ms |
| 左缘锚点 x≤50px（点） | 3 | 3 | 0 |

### 3.2 上一轮严格长模板（参照）

| 指标 | **0.8B** | **2B** | **4B** |
|---|---:|---:|---:|
| `vis` 点 正命中 | 5/25 = 20.0% | 17/25 = 68.0% | **23/25 = 92.0%** |
| `vis` 点 负拒答 | 0/8 | 5/8 = 62.5% | 3/8 = 37.5% |
| `vis` 点 墙钟中位 | 222.1 ms | 263.1 ms | 557.9 ms |
| `bbox_2d` 严格 正命中 | 16/25 = 64.0% | **21/25 = 84.0%** | 22/25 = 88.0% |
| `bbox_2d` 严格 IoU mean / IoU≥0.5 | 0.383 / 28% | 0.352 / 32% | **0.489 / 48%** |
| `bbox_2d` 严格 负拒答 | 0/8 | **6/8 = 75.0%** | 4/8 = 50.0% |
| `bbox_2d` 严格 墙钟中位 / p95 / 最大 | 261.7 / 427.1 / 789.8 ms | 380.8 / 567.2 / 1257.0 ms | 683.9 / 1120.5 / 1892.5 ms |

> 读法：**prompt 模板对 0.8B 的影响远大于模型差异本身**（vis 20% vs point_native 56%/bbox_native 64%）；对 2B/4B 严格模板反而更好或至少不差（2B bbox 严格 84% > 原生 76%；4B vis 严格 92% > 原生 84%）。0.8B 若要使用只考虑 `bbox_native` 或 `point_native`，不要喂 `vis` 长模板。

### 3.3 延迟与显存曲线（448×256，非思考，暖机后）

| | 0.8B | 2B | 4B |
|---|---:|---:|---:|
| GPU 驻留 | 1.45 GiB | 3.21 GiB | 7.31 GiB |
| 最佳可用格式 墙钟中位 / 最大 | 258.8 / 418.6 ms | 414.6 / 492.1 ms（bbox_native）或 380.8 / 1257 ms（bbox 严格） | 557.9 / 613.1 ms（vis 点）或 722.0 / 1190.2 ms（bbox_native） |
| 纯生成 中位 | 154~197 ms | 223~290 ms | 398~523 ms |
| 首次请求冷启动 | 2.70 s（warmup 后） | 31.1 s | 23.7 s |

---

## 四、结论与建议

1. **0.8B 不建议作主接地模型。** 最好成绩 64%（原生 bbox）即便比 2B 严格 bbox 84% 低 20 个点；IoU≥0.5 只有 40%，大框/锚点/拒答 0/8 三项都踩在「不能直接接控制器」的线上。它唯一优势是快（墙钟 217~262ms）和极小显存（1.45GiB），**若系统有硬性 <2GiB 或 <250ms 约束可当「粗方向提示」用**：只用 `point_native` 的 x 取左/右（方向 87.5%，且 12/24 次会落到中轴底部锚点，必须过滤 y>0.75H & |x−0.5W|<30px），bbox 只当参考不用于面积到达判据。
2. **2B 仍是性价比最高**：严格 bbox 模板 84% 命中/6-8 拒答/IoU50 32%；原生 bbox 76%/IoU50 32%/方向 95.8% 但拒答 0。若不想被严格模板的拒答句式绑架，可用原生 bbox 拿框，外置拒答（比如用 2B 的严格 `vis` 或纯 QA 再判一次）——两个 2B 都 3.21 GiB，显存只多一份 W8（约 1.4 GiB 权重共用？不能共载，需切换；更现实是用严格 bbox 一个模板兼顾命中 84% 与拒答 75%）。
3. **4B 精度最好但不实时**：严格 vis 点 92%，严格 bbox 88%·IoU50 48%，原生 bbox IoU mean 0.508 最高；但 bbox 墙钟 684~722ms，超 2Hz。若用 4B，优先严格 vis 点（557.9ms）+严格 bbox 做离线标注；实时环用 2B。
4. **拒答仍是全线短板**：所有原生短句模板拒答 0~25%，严格模板也只有 2B bbox 的 75% 最高。无论选哪个模型，可见性校验必须外置（几何一致性/深度/云 VLM 复核）。
5. **下一步**：0.8B 路线到此关闭；若继续，验证 (a) 2B 严格 bbox 接 `look_at` 小步闭环 10 次真机；(b) 4B 收紧 max_tokens/降低精度看能否进 600ms；(c) 外部拒答方案（多帧一致性/深度校验）。

---

## 五、新增文件与复现

```powershell
# 0.8B（18110 端口）：
$env:ARC_140T='0'
.tools\inferzero\2026.12.13.02-win64\bin\serverz.exe `
  -m tools\llama.cpp\gguf\qwen35-08b-Q4_K_M.gguf --mmproj tools\llama.cpp\gguf\qwen35-08b-mmproj-F16.gguf --port 18110 --ctx 8192
.venv\Scripts\python.exe tools\vla2b_probe_eval.py --prompt vis --model qwen35-08b-Q4_K_M --out .tmp\vla08b_eval_vis
.venv\Scripts\python.exe tools\vla2b_probe_eval.py --prompt bbox_2d --model qwen35-08b-Q4_K_M --out .tmp\vla08b_eval_bbox
.venv\Scripts\python.exe tools\vla2b_probe_eval.py --prompt bbox_native --model qwen35-08b-Q4_K_M --out .tmp\vla08b_eval_bbox_native
.venv\Scripts\python.exe tools\vla2b_probe_eval.py --prompt point_native --model qwen35-08b-Q4_K_M --out .tmp\vla08b_eval_point_native
# 2B/4B 原生短句复测：--model qwen35-2b-Q4_K_M / qwen35-4b-Q4_K_M --prompt bbox_native / point_native
```

| 新增文件 | 说明 |
|---|---|
| `tools/llama.cpp/gguf/qwen35-08b-Q4_K_M.gguf`、`qwen35-08b-mmproj-F16.gguf` | Qwen3.5-0.8B Q4_K_M（507.8MB）+ mmproj-F16（195.5MB），已 gitignore |
| `.tmp/vla08b_eval_vis/`、`.tmp/vla08b_eval_bbox/`、`.tmp/vla08b_eval_bbox_native/`、`.tmp/vla08b_eval_point_native/` | 0.8B 四次全量 + 33 张叠加图 + sheet 汇总 |
| `.tmp/vla2b_eval_bbox_native/`、`.tmp/vla2b_eval_point_native/`、`.tmp/vla4b_eval_bbox_native/`、`.tmp/vla4b_eval_point_native/` | 2B/4B 原生短句公平复测结果 + 叠加图 |
| `tools/vla2b_probe_eval.py` | 新增 `PROMPT_BBOX_NATIVE` / `PROMPT_POINT_NATIVE` 与 `--prompt bbox_native|point_native` |
| `Docs/Qwen3.5-0.8B零样本接地补测（2026-12-16）.md` | 本文 |

> 说明：原生短句模板的负样本拒答只统计**没吐任何 JSON 对象/框**；4B 的 `point_native`/`bbox_native` 显式回「There are none. / There are no objects ...」2 次已计入拒答；2B/0.8B 全部 8 个负样本都给了坐标/框，计 0/8。