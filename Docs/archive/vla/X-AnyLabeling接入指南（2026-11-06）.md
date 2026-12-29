# X-AnyLabeling 接入指南（2026-11-06）

> ⚠️ **历史快照（2026-12-30 归档）**：本文是 0.8B VLA 线可见区域人工标注的 X-AnyLabeling 4.3.1 接入指南；该路线已被 2026-12-16 G6 实测停止。以下原文原样保留，不得作为当前实现或路线引用；当前路线见 [VLA当前路线与G5运行时（2026-12-22）](../../VLA当前路线与G5运行时（2026-12-22）.md)。

> **状态**：转换链路完成，已用**官方发行版 4.3.1 的 exe** 实测（打开 / 渲染 / 保存 / 属性保留）。
> 发行版是冻结包（无 Python 环境），**不能 import `LabelFile`**；
> 格式依据来自同版本上游源码 + exe 行为验证。
> 300 帧工程在 `G:\vrc_annotation\xany`。
> **本文不声称视觉塔已具备语义**——它只说明标注怎么进、怎么出。

## 0. 为什么用 X-AnyLabeling

自带 Tk 界面（`gui` 子命令）能跑，但缺顶点拖拽、缩放导航与成熟的多边形管理。
X-AnyLabeling 的 JSON 在我们需要的三点上正好够用：**多边形 / 逐 shape 属性 / 三态完成标记**。
**Tk 界面保留**，作为无 Qt 依赖时的退路。

## 1. 官方发行版（本机已装）

| 项 | 值 |
|---|---|
| 可执行文件 | `F:\x-anylabeling\X-AnyLabeling.exe` |
| 版本 | **4.3.1**（`F:\x-anylabeling\4.3.1\build-info.json`） |
| 形态 | 冻结发行版，无 .py 源码、无 Python 环境 |
| 更新源 | `.../CVHub520/X-AnyLabeling/releases/latest/download/update-manifest.json` |

**不要自己 pip 装**：曾有临时 venv（`G:\vrc_annotation\tools\xany`），
发现官方发行版后已删除。

启动（`--labels` 让七类进下拉并按类别配色，**实测有效**）：

```powershell
F:\x-anylabeling\X-AnyLabeling.exe --filename "G:\vrc_annotation\xany\images" `
    --labels "G:\vrc_annotation\xany\classes.txt" --nodata
```

> `--nodata` = 不把图 base64 内嵌进 JSON。

## 2. 官方 JSON 格式

发行版冻结打包，格式依据来自**同版本 4.3.1 上游源码**：

| 事实 | 出处 |
|---|---|
| 顶层字段 | `schema.py::create_xlabel_template` → version/flags/checked/shapes/imagePath/imageData/imageHeight/imageWidth |
| `attributes` 是 **dict**（不是列表） | `shape.py` → `self.attributes = attributes`，默认 `{}` |
| `checked` 三态 | `label_file.py` → `"failed" if checked == "failed" else checked is True` |
| 属性配置格式 | `views/labeling/utils/upload.py::validate_shape_attributes_config` |
| `description` 逐 shape 保留 | 实测：写入后经 exe 保存仍原样保留 |

## 3. 工程结构（`G:\vrc_annotation\xany`）

```
xany/
  images/                 300 张 .jpg + 300 个同名 .json（标准 labelme 布局）
                          文件名 = <world>__<session>__<frame>__<hash8>
  classes.txt             七类标签（--labels 用）
  shape_attributes.json   属性配置（本发行版无 UI 入口，见 §4.2）
  xany_map.json           权威 sidecar：文件名 → sample_id/world/session/frame_i/t/原图/note
  project.json            计数与版本
```

> 文件名带 world 和 session：10 场录制几乎每场都有 `000759_L.jpg`，只靠 basename 必撞。
> **身份只认 sidecar。**

## 4. 启动与标注

### 4.1 一键启动

**双击** 仓库根目录的 `annotate-xany.cmd`。

或在 **PowerShell 7** 里：

```powershell
cd H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body
.\annotate-xany.ps1
```

**为什么用 ASCII 文件名**（踩过的坑）：本机 `cmd.exe` 跑在 GBK 代码页，
`%~dp0` 里带中文时会被转成乱码（`鍚姩...`），PowerShell 就找不到脚本。
中文名的启动器因此全部删除，只保留 `annotate-xany.cmd` / `annotate-xany.ps1`。

`.cmd` 自动找 `pwsh.exe`（找不到退回 Windows PowerShell 5.1）；实测本机 `pwsh` **7.6.9**。

### 4.2 object 属性：本发行版**没有** UI 入口

官方 4.3.1 发行版的 `上传` 菜单实测只有：图像标记 / 标签标记 / 标签类别 /
YOLO HBB·OBB·Seg·Pose / VOC 检测·分割 / COCO 检测·分割·关键点 / DOTA / MASK /
MOT / ODVG / MM-Grounding-DINO / PPOCR Rec·KIE / VLM-R1 OVD。
**没有「属性文件 / Shape Attributes」。**

上游源码有 `upload_shape_attrs_file`，但冻结发行版没把它暴露到菜单。

属性仍然**能读、能渲染、能保存**（配置 `show_attributes: true`，实测保留）。
改属性有两条路：

**路线 A（推荐，命令行）**

```powershell
# 列出可编辑的 object
.venv\Scripts\python.exe -X utf8 research\tools\annotate_regions.py xany-objects `
    --project "G:\vrc_annotation\xany"

# 加属性
.venv\Scripts\python.exe -X utf8 research\tools\annotate_regions.py xany-setattr `
    --project "G:\vrc_annotation\xany" --set "home/20261031_020757/000759#4=interactive"

# 清空（回到未确认）
... --set "home/20261031_020757/000759#4="
```

写盘前自动备份为 `<name>.json.bak`，支持 `--dry-run`。

**路线 B（GUI，手写描述）**

选中 object → 弹窗里的 **「标签描述」** 输入框 → 填属性名，多个用逗号或空格：

```
interactive
noncollidable
interactive, noncollidable
```

实测 `description` 经 exe 保存后原样保留；回收时 `parse_description_attributes()`
会把它读成属性。**只认 `interactive` / `noncollidable` 两个词**，其它文字忽略
（描述是自由文本，不是契约字段）。

> ⚠️ 两条通道**取并集**。导出时 description 一律留空，
> 所以清空 attributes 不会被描述「复活」。

### 4.3 标注操作

| 操作 | 做法 |
|---|---|
| 画多边形 | 工具栏多边形工具，左键加点，双击/回车闭合 |
| 选类别 | 画之前选 `floor`/`wall`/`object`/`unknown`/`ceiling`/`self_body`/`sky` |
| 编辑顶点 | 选中 shape 后拖顶点 |
| 改 object 属性 | 见 §4.2（无属性面板） |
| 标记完成 | 文件列表勾选框（`checked: true`，状态栏显示 `[合格]`） |
| 标记跳过 | JSON 里写成 `"failed"`（官方三态之一） |

保存是自动的（`auto_save: true`），写回**同目录同名** JSON。

## 5. 回收与导出

```powershell
# 回收（默认写新目录，不覆盖你的工作）
.venv\Scripts\python.exe -X utf8 research\tools\annotate_regions.py from-xany `
    --project "G:\vrc_annotation\xany" `
    --out "G:\vrc_annotation\labels_from_xany" --annotator "233"

# 校验
.venv\Scripts\python.exe -X utf8 research\tools\annotate_regions.py stats `
    --manifest "G:\vrc_annotation\manifest_300.jsonl" --out "G:\vrc_annotation\labels_from_xany"

# 导出 mask / patch_attributes（8x14 为 S3@448x256 实测，可覆盖）
.venv\Scripts\python.exe -X utf8 research\tools\annotate_regions.py export `
    --manifest "G:\vrc_annotation\manifest_300.jsonl" `
    --out "G:\vrc_annotation\labels_from_xany" `
    --export-dir "G:\vrc_annotation\export" --grid-h 8 --grid-w 14
```

回收会**严格校验**并在有问题时报错：未知类别、越界坐标、缺 JSON、**缺图像**、
尺寸/身份不符、**sidecar 内重复 sample_id**、未映射 JSON。加 `--partial` 只报告不中断。

## 6. 完成标记（`checked`）

| 官方 `checked` | 内部 `status` |
|---|---|
| `true` | `done`（**允许零多边形**） |
| `"failed"` | `skipped` |
| `false` / 缺省 | `unlabeled` |

「打开过」与「标完但空」都不是完成，只有 `checked: true` 才是 `done`。
在 GUI 里删光多边形后回收是空 done，**不会**找回旧多边形。

## 7. 属性面板会写 `unknown`（设计上已处理）

上游 `label_widget.update_attributes` 在 shape 尚无某属性值时，会自动选中
`options[0]` 并保存。因此 `options[0]` 固定为 `unknown`
（`xany.py::attributes_config`，有测试 `test_unknown_option_is_first_...` 钉住），
且导入端把 `unknown` 当未确认丢弃（`test_panel_written_unknown_...`）。

> 注：本发行版**没有**属性面板 UI，这条主要是防止将来换到有面板的版本时踩坑。

## 8. 已知限制

- `.ps1` 在本机**没有**脚本关联，双击无效；**请双击 `annotate-xany.cmd`** 或手动开 PowerShell 7。
- 启动器必须用 **ASCII 文件名**：`cmd.exe` 在本机是 GBK 代码页，
  `%~dp0` 带中文会乱码，PowerShell 找不到脚本。
- **Tk GUI 未保存的内存标注无法回收**：本工具只读已落盘文件。
- 200 万像素级的模型自动标注（SAM/ GroundingDINO）**未接入**：
  按任务书约束，模型输出不可当作人工语义真值。SAM 只能辅助描边、由人确认。
- 属性只有 `interactive` / `noncollidable`，且只对 object。
- 图像是**复制**进工程的 300 张；原图只读引用在 sidecar。
- 未做多标注者合并 / IAA。

## 9. 复现验证

```powershell
# 往返自检（临时目录，不碰真实工程）
.venv\Scripts\python.exe -X utf8 research\tools\annotate_regions.py xany-selftest

# 全部标注工具测试
.venv\Scripts\python.exe -m pytest tests\test_annotate_regions.py -q
```
