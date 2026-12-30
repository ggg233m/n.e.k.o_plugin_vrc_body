# NVIDIA CUDA 移植（2026-12-24）

> **状态**：双目与检测已在 RTX 3070 8 GB（Windows，驱动 621.24）上跑通，尚未连 VRChat 实机联调。数字与未测项见第 5 节。
> 基线提交 `db84e7d`。Intel XPU 路径保留，行为与包名不变。

## 1. 快速开始（Windows）

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_nvidia.ps1
.\.venv\Scripts\python.exe backend\process.py --standalone --open-ui
```

前提：NVIDIA 驱动 580+、已装 [uv](https://docs.astral.sh/uv/)。脚本建 `.venv`（onnxruntime-gpu）与 `.venv_las`（torch 2.14.1+cu130、triton-windows 3.8），
下载 `las_ckpt/LAS2_M.pth` 并按 `THIRD_PARTY_NOTICES.md` 里的 SHA-256 校验，最后跑自检。驱动暂时无法升级时可用 `-Cuda cu126`。GTX 10 系只能尝试 eager，SM 低于 7.0 时会跳过 Triton 编译，实际速度和兼容性未验证。

环境原来就有的话，依赖是**就地替换**的，装坏了不会自动复原。脚本改动前会把原清单存到 `build\venv-before-*.txt`、
`build\venv_las-before-*.txt`，并打印对应的恢复命令（`uv pip sync …`）。

## 2. 哪些部分和显卡有关

| 模块 | 原来 | 现在 |
|---|---|---|
| 双目视差 LAS2（`stereo_backend` / `stereo_worker`） | 只认 `torch.xpu` | CUDA 优先，其次 XPU，都没有才退 SGBM |
| LAS2 加速包 AOTI（`las2_aoti`） | oneAPI + `icx-cl` | 按设备分开存放；CUDA 用 CUDA Toolkit + `clang-cl`（实验） |
| 人物检测（`local_perception`） | 已有 CUDA 分支，但不预加载 DLL；`auto` 不区分 OpenVINO 独显与核显 | 建 Session 前调 `onnxruntime.preload_dlls()`；`auto` 区分 OpenVINO 独显/核显，N 卡+核显自动优先 CUDA 且 `plugin.toml` 保持 `auto` |
| 人物重识别 OSNet | CPU | 不变，本来就不用 GPU |
| ARDY 全身动作 | 外部 HTTP 服务 | 不变，见第 4 节 |
| G5 / SFT 训练与评测 | 写死 `xpu` | `--device` 默认自动选；CUDA 上默认不开编译加速 |
| `research/tools` 的 `probe_*` / `bench_*` / `graph_opt_*` | 针对 A770 驱动的一次性实验 | **未移植** |

设备判断集中在 `backend/torch_accel.py`，训练脚本用 `research/tools/gpu_accel.py`。

## 3. 移植时必须改的行为（不是换个设备名就行）

1. **显存上限改为绝对值**。原来是整卡的 25%：A770 上是 4.2 GB，8 GB 卡上只剩 2 GB，比 LAS2 自身约 2.3 GB 还小，必 OOM。现在默认 4.2 GB。
2. **缺 Triton 时直接走 eager**。Windows 的 CUDA 版 torch 不带 Triton，不拦会先空跑一遍图捕获再失败。
3. **预热后在主线程补跑一帧**。cuDNN 的执行计划缓存按线程存放，只在预热线程跑过的话，主线程首个真实帧会重新选卷积实现。
4. **致命错误识别加上 CUDA / cuDNN**。否则 CUDA 上下文坏掉后，子进程会一直占着显存。
5. **设备编号按 PCI 顺序**（`CUDA_DEVICE_ORDER=PCI_BUS_ID`），与 `nvidia-smi` 一致。

## 4. 配置

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `NEKO_LAS_DEVICE` | `auto` | `cuda` / `cuda:1` / `xpu` / `cpu`（仅测试）。写错会报错，不会悄悄换卡 |
| `NEKO_LAS_MEM_GB` | `4.2` | LAS2 子进程显存上限，`0` 不限 |
| `NEKO_LAS_COMPILE` | `1` | `0` 跳过 `torch.compile`，启动快、单帧慢一些 |
| `NEKO_LAS_AOTI` | `1` | `0` 不加载 `.pt2` |

检测器用哪块卡由 `[vision].onnxruntime_cuda_device_id` 决定。双卡时可以让 VRChat 与检测留在一块卡，双目放另一块。
**不要让双目和渲染类任务（UE 出片、Blender 渲染等）共用一块卡**：GPU 被占满时会成批丢帧，见第 5 节。

**编 `.pt2` 加速包（可选，实验）**：需要与 torch 同大版本的 CUDA Toolkit（cu130 → 13.x）、MSVC C++ Build Tools、clang-cl、triton-windows。加载时会在 clang-cl 所在目录查找 `libomp.dll`。
缺什么会写在按钮提示和 `stereo_backend.aoti.toolchain_missing` 里。不编包不影响使用。
`.pt2` 与 torch 版本及 GPU 架构（SM 版本）绑定：新包文件名含 SM 架构，不同架构的包可共存。换过 torch（例如 cu126 ↔ cu130）需要重编，缺失元数据或无法确认架构时不加载；
两者同名，重编会覆盖旧包，所以之后再退回原来的 torch 也要重编一次。XPU 的包单独命名，不受影响。

**ARDY**：本仓库只有 HTTP 桥（`/pcvr/step`），不含服务端，桥本身与显卡无关。把 `[ardy].service_url` 指向一个实现了
`GET /health` 与 `POST /pcvr/step`、`/pcvr/reset` 的服务即可。原作者的 `motion-service` 没有开源在这里，它的 N 卡版本需要另外取得。

**作为 N.E.K.O 插件运行时**：onnxruntime 由宿主提供，宿主装的是 CPU 版，检测仍会走 CPU。要用 N 卡需把宿主环境里的
`onnxruntime` 换成同版本的 `onnxruntime-gpu`，两者不能并存。

## 5. 验证边界

| 项 | 结果 |
|---|---|
| 真实 LAS2-M 网络 + 真子进程，eager / compile / AOTI 三种模式 | 在 CPU 上跑通（94×160，随机权重），与 eager 平均差 0.0075 px |
| 全量测试 | 与基线相比零新增失败 |
| 真机安装（RTX 3070 8 GB，功耗上限 120 W） | `setup_nvidia.ps1` 完整跑通，权重校验通过 |
| 真机双目精度（606×1080，真实权重） | 已知视差 24 px 测得 24.03 px；半精度与单精度平均差 0.003–0.006 px |
| 真机双目单帧（自检，进程内 50 帧） | `torch.compile` p50 31.8 / p90 37.4 ms；eager p50 80.6 / p90 92.0 ms |
| 真机双目子进程，满速 400 帧（卡空闲） | p50 24.6–25.6 / p90 ≤ 27.3 / 最慢 29.1 ms，0 丢帧 |
| 真机双目子进程，10 Hz × 300 帧（卡空闲） | p50 22.7–42.5 / 最慢 43.0 ms，0 丢帧；后段变慢时显卡已自动降频 |
| 真机双目子进程，同卡有 UE 命令行任务占满 GPU | ⚠️ p50 39.7 / p90 187 ms，300 次里 24 帧超过 500 ms；带缓存启动也要 214 s |
| 真机带缓存启动（进程内） | 11.8 s；子进程在空闲卡上的启动时间未单独测 |
| 真机人物检测 | CUDA 生效，含预处理 12.7–16.1 ms |
| 真机相关单元测试（4 个文件） | 133 通过，0 失败 |
| Windows + CUDA 编 AOTI 包 | ❌ 未测 |
| CUDA 上训练 G5 / SFT | ❌ 未测 |
| 连 VRChat / SteamVR 实机导航 | ❌ 未测 |

单独重跑自检：

```powershell
.\.venv_las\Scripts\python.exe -m backend.gpu_selfcheck stereo
.\.venv\Scripts\python.exe -m backend.gpu_selfcheck detector
```
