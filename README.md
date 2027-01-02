# VRChat Embody

**让 AI 看见周围、记住走过的路，用虚拟身体回应你。**

*An open-source runtime for spatial perception, navigation, and avatar control in VRChat.*

[启动教程](#启动教程) · [接入自己的 Agent](#接入自己的-agent) · [技术专题](#技术专题) · [路线图][roadmap]

> **开发中 · 非官方项目**
>
> 本项目由社区独立开发，与 VRChat Inc. 无隶属关系，未获其赞助或背书。
>
> This independent community project is not affiliated with, sponsored by, or endorsed by VRChat Inc.

## 「走到我旁边来」

假设你和 AI 站在一张桌子的两侧。要走到你身边，它得先找到你，判断桌子挡住了哪段路，再决定从哪边绕过去。如果你离开了它的视野，它还得知道什么时候该停。

VRChat Embody 把这些工作交给一个独立运行的本地服务。你的 Agent 理解对话、提出目标，服务根据最新观测规划移动、调度动作。你可以在 Web 控制台查看它看见了什么、准备往哪走，也可以随时叫停。

## 核心能力

| 能力 | 在场景中有什么用 |
| --- | --- |
| 双目视觉 | 从 OpenVR 画面估计深度，并持续跟踪视野中的目标。 |
| 建图与空间记忆 | 记录走过的区域、障碍和未知空间。在控制台「世界模型」页设置世界标识（`wrld_…`）后，重返同一世界且通过定位与对齐检查时，才会使用历史地图。 |
| 导航与跟随 | 获得用户授权后，规划路线并根据近处障碍调整移动。近距离跟随时，目标丢失或观测过期会触发停止。 |
| 全身动作 | 协调转身、视线、手势和待机姿态。可选接入 ARDY，根据文字描述生成动作。 |

## 工作原理

```mermaid
flowchart TB
    A["N.E.K.O 插件 · Python SDK · 其他客户端"]
    subgraph local["VRChat Embody · 本地服务"]
        B["目标与状态"]
        C["视觉感知与空间记忆"]
        D["导航与动作调度"]
        B -->|"已授权的目标"| D
        C -->|"目标位置与地图"| D
    end
    A -->|"HTTP · 目标与查询"| B
    B -->|"SSE · 状态与事件"| A
    E["VRChat"] -->|"OpenVR 双目画面"| C
    D -->|"OSC / AnyaDance"| E
```

视觉、建图和动作控制都在后端运行。连接独立服务时，重载插件不会关闭后端，客户端也无需安装视觉模型或设备驱动。

## 启动教程

下面按 Windows 上的 VR 模式演示。先启动独立服务，确认能读到 VRChat 画面，再按需连接 Agent、启用身体输出。只做画面检查和手动建图时，可以一直关闭身体输出。

> 启动前请阅读[使用边界](#使用边界)。服务会按本机配置连接设备。请在已获许可的环境中测试，并事先征得相关人员同意。

### 1. 准备环境

- 安装 [uv](https://docs.astral.sh/uv/)，在包含 `body.toml` 的仓库根目录打开 PowerShell。
- 首次安装时执行下面的命令（`uv.lock` 也兼容 3.11）。已有可用的 `.venv` 时跳过这一步，指定不同的 Python 版本可能会重建虚拟环境。

```powershell
uv sync --frozen --no-install-project --no-dev --python 3.12
# 准备必选的导航原生动态库（backend/_native/vrc_nav.dll，不进入 master 历史）：
# 无 Rust 工具链时直接从单提交产物分支 native-bin 浅拉取并校验 SHA-256；有 Rust 时也可改为 build 本地编译
.\.venv\Scripts\python.exe packaging/native_artifacts.py pull
```

> 导航建图与路径规划热路径依赖 Rust 原生库 `vrc_nav.dll`（`master` 只保存源码，编译产物放在独立单提交孤儿分支 `native-bin` 上动态覆写，不累计二进制历史；详见 [原生内核与产物分发][backend]）。
>
> `pyproject.toml` 不声明 `onnxruntime` 和 `openvino`，仅执行 `uv sync` 可启动服务与采集画面，但本地人物检测模型需要另配推理运行时（如 `onnxruntime` 或 OpenVINO）。双目深度默认优先使用 LAS2，缺少 `.venv_las`、GPU 或权重时自动回退 CPU SGBM。NVIDIA 显卡环境可直接运行 [setup_nvidia.ps1][nvidia-setup]，详见 [NVIDIA CUDA 移植][nvidia]。

启动 SteamVR，确认头显跟踪正常。以 **VR 模式**启动 VRChat 并进入世界。需要全身动作时，先确认 SteamVR 已加载 AnyaDance 驱动。需要 OSC 控制时，在 VRChat 的操作菜单中启用 OSC。

### 2. 启动后端和控制台

```powershell
.\.venv\Scripts\python.exe -m backend --open-ui
```

保持终端运行。看到 `"ready": true` 后，确认 `"mode": "standalone"` 和 `"offline": false`。浏览器会自动打开控制台，若没有打开，复制同一行的完整 `ui` 地址到浏览器。

在「总览」确认顶部显示「已连接」。首次启动时「身体输出」显示「已关闭」是正常的。**启动日志中的 `token` 和 `ui` 地址均含访问令牌，请勿公开分享日志或截图。**

还没打开 SteamVR 或 VRChat 时，可先运行 `.\.venv\Scripts\python.exe -m backend --offline --port 0 --open-ui`，在关闭采集与设备输出的情况下检查后端和控制台。

### 3. 确认画面，试着建图

1. 打开「视觉与语义」。如果采集尚未运行，点击「启动视觉」，再点「手动读取一帧」。在「当前视觉帧」里确认能看到所在世界。预览不会自动刷新。
2. 如需保存并跨会话复用地图，先在「世界模型」页填写当前世界的 ID（`wrld_…`），点击「保存世界标识」。如果已启动建图，请先在栅格页点击「停止」，再设置或更换世界标识。
3. 打开「世界模型」→「实时栅格 / 导航」，点击「启动」。若 SteamVR 仪表盘开着请先关闭，再手动操控角色在游戏中移动几步，观察栅格是否逐渐出现。
4. 如果没有画面，先确认 SteamVR 跟踪和 VRChat 的 VR 模式，再检查「配置」中的「启用视觉」。如果建图页状态栏错误区提示 `baseline_mismatch`，先对照 [body.toml][config] 中的 `expected_baseline_m` 核对驱动和双目基线（发行版 AnyaDance 驱动常见为 `0.063`，自编版为 `0.126`，设 `0` 可跳过自检），暂不授权自主移动。

### 4. 按需连接 Agent 和启用控制

使用 N.E.K.O 时，按[安装说明][install]导入轻量插件，将插件目录 `plugin.toml` 的 `[backend]` 设为以下配置，再启动插件（也可在启动宿主前设置环境变量 `NEKO_VRC_BODY_BACKEND_URL` 和 `NEKO_VRC_BODY_BACKEND_TOKEN`，或在导出轻量包时给 `packaging/sync_shell.py` 传入 `--url` / `--token`）。其他客户端见[接入自己的 Agent](#接入自己的-agent)。

```toml
[backend]
mode = "external"
url = "http://127.0.0.1:48912"
token = "替换为本次启动日志中的 token"
```

`url` 只填服务地址，不带 `#token=…`。若启动时指定了其他 `--host` 或 `--port`（如 `--port 0`），请使用日志中的实际地址和端口。默认令牌每次启动都会变化，重启后需同步更新客户端。

> **已有部署升级**：新默认值只接收 VMC，并关闭依赖客户端的视觉语义任务。若需继续由 N.E.K.O 自动开启 VMC 和 T Pose 校准，在 [body.toml][config] 设 `vmc_idle.manage_host_output = true`；若需由插件回传语义结果，在控制台「配置」页将语义后端选为「接入端多模态模型」（`main_llm`）。

确认设备和画面正常后，需要驱动角色时才在「总览」点击「启用身体输出」。需要自主移动时，再到「自主控制」点击「手动授权」。**两项开关相互独立。**

### 5. 停止与退出

- **需要立即停止动作时**，在「总览」点击「立即急停」。
- 正常结束时，先在「自主控制」解除授权，若已开启建图则在栅格页点击「停止」，再回到「总览」点击「平滑禁用」。最后点击「关停后端」，等待终端退出。仅关闭浏览器或插件会让独立服务继续运行。

## 接入自己的 Agent

| 接入方式 | 从哪里开始 |
| --- | --- |
| N.E.K.O | 按[安装说明][install]导入轻量插件，配置服务地址和令牌。 |
| Python | 参考[SDK 示例][sdk]读取身体状态、订阅事件。现有包名为 `vrc-body-sdk`，导入名为 `vrc_body_sdk`。 |
| 其他语言 | 通过[后端接口][backend]发送 HTTP 请求，订阅 `/events/stream` 获取 SSE 事件。 |

目前提供 N.E.K.O 插件和通用 Python SDK，其他宿主的专用适配器尚未发布。

## 技术专题

- **看见** · [采集环境与依赖][perception] · [如何在三维地图上标注物体][semantic]
- **记路** · [世界模型路线约束][world] · [在线建图与导航][nav]
- **行动** · [NavMesh 工具面与当前能力][goals] · [ARDY 动作生成与 VMC 回退][motion]
- **开发** · [后端运行与调试][backend] · [打包与验证][packaging] · [Docs 索引与权威性][docs]（多数文档为日期化实验记录，存在冲突时以索引和代码为准）

## 使用边界

连接真实设备前，请先熟悉手动授权和急停操作。采集画面或保存记录前，请征得相关人员同意，保护他人隐私。

[VRChat 服务条款](https://hello.vrchat.com/legal)第 13.2 节限制自动化访问与操作。使用 AI 自主控制角色可能带来账号风险。若无法确认具体用途是否获准，请保持离线测试，并向 [VRChat 支持团队](https://vrch.at/support)咨询。

## 致谢与许可

感谢 [LyaQanYi](https://github.com/LyaQanYi) 和 [Kivo-bash](https://github.com/Kivo-bash) 提供 Token 赞助，[Neilzzw](https://github.com/Neilzzw) 参与模型与地图制作，[miaoluoxue](https://github.com/miaoluoxue) 参与早期开发。

项目代码采用 [Apache License 2.0][license]。模型和第三方组件的许可见[第三方声明][notices]。

[roadmap]: ROADMAP.md
[config]: body.toml
[nvidia-setup]: setup_nvidia.ps1
[nvidia]: Docs/NVIDIA-CUDA移植（2026-12-24）.md
[install]: INSTALL.md
[sdk]: sdk/python/README.md
[backend]: backend/README.md
[perception]: backend/README.md#采集环境
[semantic]: Docs/在线3D语义OBB与云端VLM运维（现行）.md
[world]: Docs/世界模型路线约束（现行）.md
[nav]: backend/README.md#在线-navmeshworldmodelnavmesh
[goals]: Docs/NavMesh-Agent工具面与当前能力（现行）.md
[motion]: Docs/ARDY接入与VMC回退（现行）.md
[packaging]: packaging/README.md
[docs]: Docs/README.md
[license]: LICENSE
[notices]: THIRD_PARTY_NOTICES.md
