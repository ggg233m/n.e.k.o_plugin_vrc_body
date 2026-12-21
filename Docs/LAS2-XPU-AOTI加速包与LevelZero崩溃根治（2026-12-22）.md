# LAS2-M 在 Intel Arc A770（XPU）上的 AOTInductor 加速包与 Level-Zero 崩溃根治（2026-12-22）

> **状态**：✅ **现行实装与排障定案**（对应提交 `9fe932d`、`aa08239`、`9a783b7`，环境：Windows 11、Intel Arc A770 16 GB、`.venv_las` Python 3.14.9 + `torch 2.14.1+xpu` + `intel-sycl-rt 2026.1.0` + Intel oneAPI 2026.0）。
>
> 本文记录两项在同卡并发（VRChat + SteamVR + ARDY `motion-service` + LAS2）条件下完成的 XPU 工程落地与深层排障：
> 1. **启动与推理加速**：将 LAS2-M 从每次重启重新拉起 16 进程 `torch.compile`（126–292 s、峰值 ~6.9 GB 内存）升级为优先直载 **AOTInductor `.pt2`**（启动 ~60–69 s、零编译池内存峰、实机推理 `las2_launch p50 = 32–34 ms`）。
> 2. **随机崩溃根治**：定位并解决 PyTorch 2.14 XPU AOTI 在并发负载下每 68–622 帧随机触发 `UR_RESULT_ERROR_DEVICE_LOST (20)` / `UR_RESULT_ERROR_UNKNOWN (2147483646)` 的真正根因（`run_single_threaded=False` 每帧提交 `ext_oneapi_submit_barrier()` + `sycl::event`），修复后实测离线 4,500 帧 + 实机 7,200+ 帧零崩溃。
>
> 前置 XPU 文档：`Docs/archive/vla/XPU训练崩溃与16档编码（2026-11-23）.md`、`Docs/archive/vla/CPU派发开销剖析-2026-11-01.md`、`Docs/双目解耦线程与学习型立体取舍实测（2026-10-24）.md`。

---

## 0. 结论速查

| 方案 / 状态（Arc A770，`606×1080` → 补齐 `608×1088`） | 热启动耗时 | 额外编译内存峰 | 单帧推理（离线 / 实机 `disp p50`） | 精度（vs eager `mae`） | 并发稳定性 | 裁决 |
|---|---:|---:|---:|---:|---|---|
| `torch.compile` 热缓存（16 线程） | 126–292 s | ~6.9 GB（16 进程） | 58–68 ms / ~72 ms | 基准 | **2,000/2,000 帧零崩溃** | ✅ 保留为无 `.pt2` 时的自动回退 |
| OpenVINO 2026.4 GPU + `CACHE_DIR` | 6.7 s | 0 | 78.4–91.9 ms（慢于 SGBM 65 ms） | `0.010 → 0.638 px`（命中缓存后漂移） | — | ❌ **判否**（慢且缓存失真） |
| AOTInductor `.pt2`（`run_single_threaded=False`，旧） | 60–69 s | 0 | 44.3 ms / 44.7 ms | 0.00624 px | ❌ **7/8 次随机崩**（68–622 帧） | ❌ 已修复 |
| **AOTInductor `.pt2`（`aoti_spv_v1` + `run_single_threaded=True`，现行）** | **62–69 s**（热重载 62.9 s） | **0**（无 spawn 池） | **44.3 ms / `disp 47.6 ms`（`launch 34.2 ms`）** | **0.00624 px** | ✅ **离线 4,500 帧 + 实机 7,206+ 帧零崩溃** | ✅ **采纳上线**（`9a783b7`） |

---

## 1. 为什么 `torch.compile` 热缓存启动依然要 126–292 s

此前已配置 `TORCHINDUCTOR_CACHE_DIR=_tc_inductor_314` 与 `TRITON_CACHE_DIR=_tc_triton_314`，且实测 `fxgraph_cache_hit=1`、`autograd_cache_hit=1`（100% 命中磁盘缓存），但重启仍耗 2–5 分钟。拆解后有两个独立原因：

1. **Windows XPU 无法走 `StaticTritonLauncher`**：PyTorch 2.14.1 `torch/_inductor/utils.py` 在 Windows 上将 `XPU_KERNEL_FORMAT` 写死为 `"spv"`；热缓存加载阶段仍会按 `TORCHINDUCTOR_COMPILE_THREADS=16` 拉起 16 个 `spawn` 子进程（峰值约 6.9 GB 内存，在并发 VRChat 时易触发内存抖动），再逐个校验与载入 SPIR-V 内核。
2. **oneDNN v3.12.3 的 175 个卷积原语不在 `SYCL_CACHE_PERSISTENT=1` 盘缓存内**：LAS2-M 图内包含 175 个 `Conv2d` / `ConvTranspose2d`（由 `oneDNN jit:ir` 现场编译）。即使跳过全部 Python/Triton 阶段（包括对比实验 `.zebin` 原生二进制 vs `.spv` SPIR-V），首帧仍固定耗时 **~50–55 s**。
   - 结论：**.zebin 相比 .spv 既不缩短启动（60 s vs 62 s），也不提速推理（44 ms vs 44 ms）**，却依赖修改 `site-packages` 且强绑定驱动小版本；因此正式方案坚持标准 **`aoti_spv_v1`**，不修改任何 `site-packages` 文件。

---

## 2. 加速路线选型与 OpenVINO 判否证据

在 Arc A770 + `606×1080` 结构化双目图上对比三条路线：

1. **OpenVINO 2026.4 GPU + `CACHE_DIR`（判否）**：
   - 优点：命中 `CACHE_DIR` 后冷启加载仅 **6.7 s**。
   - 致命问题：① 稳态单帧 **78.4–91.9 ms**，反而慢于 CPU SGBM（~65 ms）与 PyTorch `torch.compile`（58–68 ms）；② 首次导出精度尚可（`mae = 0.010 px`），但开启 `CACHE_DIR` 重新加载后精度严重退化到 **`mae = 0.638 px`**（放大 60×）。直接判否。
2. **AOTInductor `.pt2` + UI 按钮按需后台编译（策略 1，采纳）**：
   - 运行时完全脱离编译器与 16 进程编译池：命中匹配补齐尺寸（32 倍数，`606×1080 → 608×1088`）的 `.pt2` 时连 `timm` 与 `.pth` 权重都跳过（权重已内嵌在 `.pt2` 中）；无包、PyTorch 版本变更、权重 SHA-256 变更或格式失配时无缝回退 `torch.compile`。
   - 构建只在用户在 WebUI 点击「编译加速包 / 重编加速包」（`POST /worldmodel/navmesh/las2/aoti/build`）时于低优先级子进程（`BELOW_NORMAL_PRIORITY_CLASS` + Job Object `KILL_ON_JOB_CLOSE`）后台执行，耗时约 10–14 min（并发负载下实测 `865.6 s`），先输出 `.tmp_<pid>.pt2` 并通过结构化双目精度自检（`mae < 0.5 px`，实测 `0.00624 px`）后 `os.replace` 原子落盘。

---

## 3. Windows + XPU 工具链与打包避坑清单（已固化在代码中）

| 问题 | 根因 | 已落地的修法（位置） |
|---|---|---|
| `_msvc_env()` 长期静默返回 `{}` | `subprocess.run(["cmd", "/c", 'call "..." && set'])` 会被 `list2cmdline` 把内部双引号转义成 `\"`，`cmd.exe` 不认反斜杠转义直接 rc=1 | `capture_bat_env()` 改传整串命令行字符串 `f'cmd /c "call "{bat}" >nul 2>&1 && set"'`，并用 `merge_env_case_insensitive()` 统一大写覆盖，防止出现 `Path` 与 `PATH` 双键（`backend/las2_aoti.py`、`backend/stereo_backend.py`） |
| AOTI `wrapper.cpp` 编译/链接失败 | MSVC `cl` 不认生成的 `__attribute__((noinline))`；`icx` 在 Windows 下要求改用 `icx-cl`；默认链接参数漏掉 `c10_xpu.lib`（缺 3 个 `c10::xpu::*` 符号） | 构建子进程加载 Intel oneAPI `setvars.bat`，设 `CXX=icx-cl`，并传官方配置 `inductor_configs={"aot_inductor.custom_op_libs": ["c10_xpu"]}`（零 `site-packages` 改动，`backend/las2_aoti.py`） |
| `aoti_load_package()` 报 `Loading outdated pt2 file` | `torch.export.pt2_archive._package.load_pt2` 在干净运行环境（无 `cl.exe`）下误判 | 直连 `torch._C._aoti.AOTIModelPackageLoader` + `AOTICompiledModel`，加载 ~1.5 s 且无编译器依赖（`backend/las2_aoti.py`） |
| AOTI 解包 `.pyd` 污染 C 盘临时目录且退出时因 DLL 锁定删除失败 | Windows 加载 `.pyd` 后进程内不可 unlink，默认落入 `C:\Users\...\Temp` | `_las2_env()` 与 `try_load_aoti_model()` 显式覆盖 `TMP`/`TEMP` 指向 `_tc_inductor_314/aoti/_tmp`，下次启动时由 `cleanup_aoti_tmp(max_age_s=30.0)` 清理历史目录 |
| Windows `CreateProcess` 找不到刚注入 `env["PATH"]` 的可执行文件 | `CreateProcess` 搜索调用方当前 `PATH` 而非子进程 `env["PATH"]` | 外部工具脚本或直接调用 `icx-cl` 时须用 `shutil.which("icx-cl", path=env["PATH"])` 解析绝对路径 |

---

## 4. 随机 `UR_RESULT_ERROR_DEVICE_LOST / UNKNOWN` 崩溃：完整排查与根治（`9a783b7`）

### 4.1 症状

启用 `.pt2` 加速包上线实跑后，LAS2 worker 连续两次在运行数分钟后无征兆崩溃并降级 SGBM：

```text
RuntimeError: level_zero backend failed with error: 2147483646 (UR_RESULT_ERROR_UNKNOWN)
  at stereo_backend.py: t = torch.from_numpy(np.ascontiguousarray(img)).to(self._dev)
```

独立复现探针（连续调用 `_LAS2Adapter.compute`）稳定复现同一类底层失败：

```text
RuntimeError: level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)
  at stereo_backend.py: out = d.float().cpu().numpy()
```

进程退出阶段稳定伴随原生异常终止栈：

```text
sycl9.dll!sycl::_V1::queue::throw_asynchronous
*.wrapper.pyd!AOTInductorModelContainerDelete
torch_python.dll!torch::inductor::AOTIModelContainerRunnerXpu::~AOTIModelContainerRunnerXpu
```

关键观测：**显存、私有内存、句柄数全程完全平坦**（`ws=755 MB, priv=1690 MB, handles=294, xpu_al=0.0 MB, res=134.2 MB, free=7.0–9.8 GB`），且 Windows System Event Log 中 **0 条显卡驱动 TDR（Event 4101）**。

### 4.2 受控消融矩阵（排除 4 条误判，锁定唯一根因）

| # | 实验组 | 并发状态 | 目标帧数 | 实测结果 | 排除/确立结论 |
|---|---|---|---:|---|---|
| 1 | AOTI `aoti_zebin_v1`（默认配置，`MEM_FRAC=0.25`） | VRChat | 600 | ❌ 第 ~220 帧 `DEVICE_LOST` | 复现；无显存泄漏 |
| 2 | AOTI `aoti_zebin_v1` + `NEKO_LAS_XPU_MEM_FRACTION=0` | VRChat | 500 | ❌ 第 278 帧 `DEVICE_LOST` | **排除**显存限额 / caching allocator 回收触发 |
| 3 | AOTI `aoti_zebin_v1`（默认配置，补齐句柄/内存采样） | VRChat | 350 | ❌ 第 68 帧 `DEVICE_LOST` | **排除**内存/句柄泄漏（全程 `handles=294` 恒定） |
| 4 | AOTI `aoti_zebin_v1` + `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0` | VRChat | 1,500 | ❌ 第 622 帧 `DEVICE_LOST`（前 500 帧曾侥幸通过） | **排除**立即命令列表独因（仅延后概率，不能根治） |
| 5 | 重编**标准 `aoti_spv_v1`**（默认配置，零 `site-packages` 修改） | VRChat + ARDY | 1,500 | ❌ 第 484 帧 `DEVICE_LOST` | **排除** `.zebin` 格式独因 |
| 6 | 改写 `wrapper.cpp` 全部 106 处 `launchKernel` 为类型安全变参模板 `launchKernelTyped` | VRChat + ARDY | 1,500 | ❌ 第 215 帧 `DEVICE_LOST` | **排除** `sycl_runtime_wrappers.h:177` 标量强转 `void*` 为本崩溃主因（注：该处确为 PyTorch 上游 C++ UB，见下） |
| 7 | 迷你网络标准 `aoti_spv_v1`（7 个 Triton 内核，同 `stereo_backend` 调用方式） | VRChat | 3,000 | ✅ **3,000/3,000 帧通过** | 说明问题随单帧提交规模/并发度放大 |
| 8 | **`torch.compile` 基线（`NEKO_LAS_AOTI=0`）** | VRChat / VRChat + ARDY | 500 + 1,500 | ✅ **2,000/2,000 帧零崩溃**（64–83 ms） | **坐实**问题 100% 隔离在 AOTI 运行时路径 |
| 9 | **标准 `aoti_spv_v1` + `run_single_threaded=True`**（初测） | VRChat + ARDY | 1,500 | ✅ **1,500/1,500 帧零崩溃**（42.8–63.4 ms） | **命中根因** |
| 10 | **实装代码 `backend/las2_aoti.py`（`9a783b7`）终验** | VRChat + ARDY | 3,000 | ✅ **3,000/3,000 帧零崩溃**（39.0–58.7 ms） | **定案**（连续 4,500 帧零崩溃，退出无 `AbortHandler`） |
| 11 | **实机热重载在线运行**（`POST /worldmodel/navmesh/las2/restart`） | VRChat + ARDY + DSH | 持续 | ✅ **7,206+ 帧、`timeouts=0`、`degraded=false`、`last_ms=32.8–45 ms`** | **生产验证通过** |

> ⚠️ **旁路发现（备忘，暂不改 `site-packages`）**：
> 1. `torch/include/torch/csrc/inductor/aoti_runtime/sycl_runtime_wrappers.h:177` 对所有 Triton 参数统一做 `cgh.set_arg(i, *(static_cast<void**>(params[i])))`，而 LAS2 每帧有 169 个 4 字节 `int32_t` 标量（`ynumel`/`xnumel`），在 `sycl/handler.hpp:528` 下会越界读 4 字节栈内存并命中 `kind_pointer`（USM 指针）分支；实验 #6 证明它不是本 `DEVICE_LOST` 的主因，但未来若 PyTorch 上游修复应留意。
> 2. `_tc_triton_314` 中有 2 个 LAS2 内核（`triton_poi_fused_add_convolution_mul_102`、`triton_poi_fused__native_batch_norm_legit_no_trainin_c1584c7b_103`）在 `torch.compile` 时触发了 Triton `driver.c` 的大寄存器溢出重试（`-cl-intel-256-GRF-per-thread`），而 AOTI 的 `sycl_runtime_wrappers.h:43` 将 `buildFlags` 写死为 `""`；当前精度与速度未见受此影响。

### 4.3 真正根因与修复机理

在 `torch/include/torch/csrc/inductor/aoti_runtime/model_base.h`（第 862–904 行）中：

- **`run_single_threaded=False`（原代码）**：
  - 每次 `AOTInductorModelBase::run()` 结束时，都会在 XPU 队列上提交一次异步栅栏并堆分配事件：
    ```cpp
    run_finished_ = std::make_optional<sycl::event*>(new sycl::event(
        static_cast<sycl::queue*>(stream)->ext_oneapi_submit_barrier()));
    ```
  - 下一帧进入 `reclaim_finished_models()` 与 `run()` 时，再调 `get_info<event::command_execution_status>()`、`wait_and_throw()` 与 `delete *run_finished_`。
  - 在 Intel Arc A770 Windows Level Zero 多进程并发（VRChat 渲染 + ARDY 推理 + LAS2 推理）下，高频每帧提交 `ext_oneapi_submit_barrier()` + 跨帧事件轮询/销毁会随机触发 Level Zero 设备丢失（`UR_RESULT_ERROR_DEVICE_LOST` / `UR_RESULT_ERROR_UNKNOWN`），且析构时在 `AOTInductorModelContainerDelete` 里再次抛出未捕获异步异常。
- **`run_single_threaded=True`（现行修复，`9a783b7`）**：
  - `model_base.h:890-904` 的 `run_single_threaded()` 跳过 `run_finished_` 与 `ext_oneapi_submit_barrier()`，直接调用 `model->run_impl(...)`，执行路径与 `torch.compile` 的按序入队 + 帧尾 `.cpu()` 同步完全一致。
  - 线程安全性由两层保证：`backend/stereo_backend.py` 中 `_LAS2Adapter.compute()` 以 `self._lock` 串行化，且生产 `backend/stereo_worker.py` 为严格单线程主循环。
  - 同时在 `inspect_aoti_package()` 补齐 `meta["format"] != AOTI_FORMAT_TAG` 校验，避免历史非标准格式（如 `aoti_zebin_v1`）被静默加载；单测 `LAS2AOTITest::test_aoti_loader_uses_run_single_threaded_true` 以 AST 锁死该参数防止回退。

---

## 5. 本仓库 Intel Arc A770（XPU）多进程并发工程守则汇总

综合 `2026-11-02`（§15.19）、`2026-11-23`（训练崩溃）与本次 `2026-12-21~22`（LAS2 AOTI + ARDY 并发）的实测结论，凡是在同一张 Arc A770 上与 VRChat / SteamVR / ARDY 并发跑 PyTorch XPU 推理或训练，必须遵守以下 6 条硬约束：

1. **隔离 Level-Zero V2 环境变量**：`SYCL_UR_USE_LEVEL_ZERO_V2`、`UR_LOADER_USE_LEVEL_ZERO_V2`、`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS`、`UR_L0_USE_RELAXED_ALLOCATION_LIMITS` 只能作用于启用 graph capture 的进程，严禁继承进 LAS2 / AOTI 子进程（`_XPU_POLICY_ONLY_ENV`，`backend/stereo_backend.py` & `backend/las2_aoti.py`）。
2. **限制单进程 XPU 缓存分配器上限**：推理子进程设 `torch.xpu.set_per_process_memory_fraction(0.25)`（`NEKO_LAS_XPU_MEM_FRACTION`），训练进程设 `0.9`，防止 `reserved` 无限膨胀溢出到共享内存。
3. **禁止在循环边界调用 `torch.xpu.empty_cache()`**：XPU caching allocator 归还块给 Level Zero 后极易在下一次推理/反向时触发原生崩溃或 `UR_RESULT_ERROR_DEVICE_LOST`。
4. **AOTInductor 在 XPU 上必须传 `run_single_threaded=True`**：跳过 `ext_oneapi_submit_barrier()` 每帧事件生命周期，由调用方锁或单线程 worker 保证串行化（`backend/las2_aoti.py`）。
5. **在途超时与崩溃隔离 + 不停机热重载（`9fe932d`）**：`stereo_worker` 推理走独立子进程 + 共享内存 + 命名信号量；单帧偶发慢帧不得误杀在途帧（`in-flight busy` 仅跳过新提交、连续 10 次才判定卡死关闭并自动降级 SGBM），恢复时通过 `POST /worldmodel/navmesh/las2/restart`（UI「重新拉起 LAS2」按钮）在 SGBM 保底的同时后台预热并热切回 LAS2，且新拉起的子进程自动加载最新 `backend/las2_aoti.py` 无需重启主后端。
6. **保留 `NEKO_LAS_AOTI=0` 一键回退开关**：任何时候若新驱动/新 PyTorch 导致 `.pt2` 异常，设 `NEKO_LAS_AOTI=0` 或删除 `.pt2` 即可无缝退回已验证 2,000+ 帧零崩溃的 `torch.compile`。

---

## 6. 运维速查（2026-12-22）

> 适用于 HEAD `1320cbe`；按钮与字段均以 `backend/standalone_ui/navmesh.html`、`backend/standalone_ui/navmesh.js`、`backend/nav_online.py::OnlineNavigator.stereo_backend_status`、`backend/las2_aoti.py::las2_aoti_status` 为准。

### 6.1 控制台操作步骤

1. 启动独立后端并打开 `/navmesh`（地址带 token）。在「导航状态」区域确认「双目后端 / 预热」显示的是 `las2`，并查看其状态后缀。
2. **首次编包**：点击「编译加速包」。浏览器调用 `POST /worldmodel/navmesh/las2/aoti/build`（首次 `force=false`；若已就绪再点则确认后 `force=true`），后台在低优先级子进程中运行，不阻塞当前导航。UI 状态会显示 `编包中:准备工具链/载入权重/导出计算图/编译打包/精度校验`；并发负载下报告耗时约 10–14 分钟（另有 865.6 s 实测）。
3. **等待落盘**：编包经过精度自检（`mae < 0.5 px`）后写入 `.pt2`；只有成功后才原子替换正式包。成功时 `aoti.state=ready`。不要把 `.tmp_*` 临时文件当作可用包。
4. **使新包生效**：两种方式任选其一——重启后端（下次启动自动优先加载），或在 `/navmesh` 点击「重新拉起 LAS2」。后者调用 `POST /worldmodel/navmesh/las2/restart`；若当前正在导航，**先由 SGBM 兜底**，新子进程预热就绪后自动热切回 LAS2，不需要重启主后端。
5. **看是否真的在用 AOTI**：不能只看按钮或 `.pt2` 存在。看 UI 状态后缀是否出现 `AOTI`（在 `accel_mode == "aoti"` 时才有），并核对下节状态字段。若看到「AOTI包已就绪」但没有 `AOTI` 后缀，表示包存在但当前 worker 尚未用它（常见于包生成后还没重新拉起）；点「重新拉起 LAS2」。

可用后端接口核对（带现有 token）：`GET /snapshot` 的 `stereo_backend` 字段，或 `GET /worldmodel/navmesh` 返回中的同一结构。`lastStereoBackend` 是前端 JS 中保存的最近一份 `s.stereo_backend`，不是后端字段名。

### 6.2 状态字段与判定

| 字段 | 取值/含义 |
|---|---|
| `stereo_backend.configured` | 配置的后端（应为 `las2`）。 |
| `stereo_backend.active` | 当前帧实际用的后端（`las2` 或 `sgbm`）；还没收到首帧时可为 `null`。 |
| `stereo_backend.accel_mode` | **实际生效模式**：`aoti` / `compile` / `eager` / `null`；由当前适配器或 `worker`/`prewarm` 上报。检查 AOTI 是否真正生效以它为准。 |
| `stereo_backend.prewarm.state` | `idle` / `loading` / `compiling` / `ready` / `eager` / `failed`；`prewarm.elapsed_s` 是耗时、`prewarm.error` 是失败原因。 |
| `stereo_backend.worker.state` | 子进程窗口：`loading` / `compiling` / `ready` / `eager` / `failed`；`worker.accel_mode` 同步显示 `aoti` / `compile` / `eager`。未启动过时 `worker=null`。 |
| `stereo_backend.worker.frames` / `timeouts` / `last_ms` | 累计帧数、超时计数、最近时序；用于确认是否真的在出帧。 |
| `stereo_backend.degraded` / `relaunching` / `can_relaunch` | 是否降级到 SGBM、是否正在后台重新拉起、当前配置是否允许重拉。 |
| `stereo_backend.aoti.ready` / `state` | 当前目标尺寸是否有**校验通过的包** / 管理状态 `idle`、`building`、`ready`、`failed`。 |
| `stereo_backend.aoti.shape` / `padded_shape` | 原始双目尺寸与补齐到 32 倍数后的包尺寸；不同尺寸的包不能互用。 |
| `stereo_backend.aoti.path` / `format` / `torch_version` / `mae` / `built_at` / `build_s` | 已校验包的位置、格式（应为 `aoti_spv_v1`）、PyTorch 版本、自检精度、构建时间与耗时。 |
| `stereo_backend.aoti.stage` / `elapsed_s` / `error` / `log` | 正在编包时的阶段和已用秒数；失败时的错误及最近日志（最多保留末尾若干行）。 |
| `stereo_backend.aoti.toolchain_available` / `can_build` | 当前环境能否找到 oneAPI 工具链 / 是否具备构建条件；缺工具链或缺权重时不能只靠点按钮解决。 |
| `stereo_backend.aoti.stale_reason` | 现有包不被采用的原因：`shape_mismatch(...)`、`torch_version_mismatch(...)`、`ckpt_changed`、`format_mismatch(...)`、`corrupt_metadata`、`empty_pt2_file` 等。 |

**快速判读**：`accel_mode == "aoti"` 且 `aoti.ready == true` → 已实际使用 AOTI；`aoti.ready == true` 但 `accel_mode != "aoti"` → 包在但没生效（重拉或检查 `NEKO_LAS_AOTI=0`）；`aoti.state == "building"` → 继续等；`aoti.state == "failed"` → 看 `error`/`log`；`stereo_backend.degraded == true` 或 `active == "sgbm"` → LAS2 当前不可用，系统在兜底，不是 AOTI 成功。

### 6.3 什么时候需要重编

- 修改双目采集尺寸/分辨率，导致 `aoti.shape` 变化（尺寸补齐后不同则不能用旧包）。
- 更换 LAS2 权重（`ckpt_changed`）、升级 PyTorch/XPU/oneAPI 工具链（`torch_version_mismatch`）。
- 包损坏（`empty_pt2_file` / `corrupt_metadata`）或格式不匹配（旧实验格式如 `aoti_zebin_v1` 会被判 `format_mismatch`）。
- 只改常规导航/安全参数不要求重编；若只是重启后没有自动用上，先判断是「没重拉」还是「`stale_reason` 失配」，后者才需要重编。

### 6.4 回退与常见故障

| 现象 | 检查 | 处理 |
|---|---|---|
| 按钮显示「AOTI包已就绪」，但状态无 `AOTI` 后缀 | `accel_mode`、`worker.accel_mode`、`prewarm.accel_mode` | 包已存在但当前 worker 未加载；点「重新拉起 LAS2」或重启后端。 |
| 想完全回退到 `torch.compile` | 环境变量是否传入后端进程 | 在后端启动环境中设 `NEKO_LAS_AOTI=0`（可同时删除 `.pt2`）再重启/重新拉起；`aoti.ready` 仍可能为 true（文件存在），以 `accel_mode == "compile"` 为准。 |
| 点击编包立即失败 | `aoti.error`、`toolchain_available`、`can_build`、`aoti.stage` | `oneapi_toolchain_missing`：安装/定位 Intel oneAPI（`setvars.bat`、`icx-cl`、LevelZeroSDK）；`ckpt_missing`：确认 `las_ckpt/LAS2_M.pth`；`las2_disabled`：检查 `NEKO_LAS_DISABLE=1`。 |
| 编包失败但曾有过可用包 | `aoti.error`、`aoti.stale_reason`、`state` | 看是否新分辨率/新版本导致失配；匹配到当前权重和版本后重编，或先用旧可用配置。不要手工删除/替换正式 `.pt2` 来“修”。 |
| 编包成功后实际仍是 SGBM 或卡在重拉 | `degraded`、`relaunching`、`worker.alive`、`worker.state`、`prewarm.state`、`aoti.ready` | 等后台预热完成；若 `worker.alive=false` 或 `prewarm.state=failed`，看 `worker.error`/`prewarm.error` 与 `worker.log`；必要时修复环境后重启后端。 |
| 主后端没装 oneAPI/没有 `.venv_las` | `prewarm.state=failed` / `worker=null` | 这是**运行环境限制**，不是 AOTI 包本身问题；独立后端/发行包会回退 SGBM。只在准备好的 A770 + `.venv_las` 开发机编包/验收。 |

> 说明：`NEKO_LAS_DISABLE=1` 是禁用整个 LAS2、退回 SGBM 的总闸，不是 AOTI 专用回退；只想回到 `torch.compile` 请用 `NEKO_LAS_AOTI=0`。重启/重拉涉及主进程与新子进程环境继承，改环境变量后请重启后端再操作。
