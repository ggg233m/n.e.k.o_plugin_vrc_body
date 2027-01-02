# N.E.K.O 一键安装包

## 轻量插件与独立服务（推荐）

1. 在 VRChat Embody 仓库根目录运行 `python -m backend --open-ui`，记录服务的地址和令牌。
2. 按[构建说明](packaging/README.md)生成轻量包，或在 N.E.K.O 插件管理面板直接导入已有的 `*-thin-shell.neko-plugin`。
3. 将插件的 `[backend]` 中的 `url` 和 `token` 设为服务的实际值，也可以在启动宿主前设置 `NEKO_VRC_BODY_BACKEND_URL` 和 `NEKO_VRC_BODY_BACKEND_TOKEN`。启动插件后从面板检查连接。

轻量插件只依赖宿主 SDK 和 Python 标准库。模型、驱动和运行配置均由[独立服务](backend/README.md)管理。停止插件会断开连接，服务继续运行。

## 兼容全量包

以下说明适用于 `*-windows-x64-py311-profile-safe.neko-plugin`。默认仍连接外部服务，沿用旧版托管方式时将插件的 `backend.mode` 设为 `managed`。

在目标电脑的 N.E.K.O 插件管理面板选择「导入」，选择发行的 `.neko-plugin` 文件，确认安装，然后启动插件。
不需要手动解压、运行 pip 或安装 Rust 工具链。包内带人物检测模型、原生导航动态库（`backend/_native/vrc_nav.dll`）和第三方 Python 依赖，不包含 API 密钥、本机设置或世界记忆。

本次二进制依赖针对 **Windows 10/11 x64、CPython 3.11** 构建；目标 N.E.K.O 宿主须使用 Python 3.11 和兼容 SDK（见 plugin.toml）。其他 Python 版本需要重新构建 vendor，不能直接复用本包中的 .pyd。

目标电脑仍需安装并配置 VRChat、SteamVR 和 AnyaDance 驱动，并启用 VRChat OSC。身体输出默认禁用，自主移动仍需面板手动授权。
允许与 `yui_npc_controller` 共存。不应同时启动另一份 AnyaDance 独立后端占用相同端口。

可选：ARDY 生成式全身动作是外部 `motion-service`（默认 `http://127.0.0.1:2346`），默认关闭，不在安装包内；启用后作为待机/行走/表达的主生成源，服务超时、断流或未启用时自动回退 VMC 待机中转。启用方式、配置键和排障见 [ARDY 接入与 VMC 回退（现行）](Docs/ARDY接入与VMC回退（现行）.md)。

视觉使用包内模型；**ONNX Runtime 不随包（不进 `vendor/`），由 N.E.K.O 宿主环境提供**（与宿主共用同一份，避免 DLL 冲突），不需要另装 CUDA。宿主已有兼容 OpenVINO/CUDA 运行库时仍使用项目原来的自动选择逻辑。不同设备上的捕获权限、多屏布局及推理速度需实际检查。
宿主主多模态 LLM 可继续处理语义识别；独立 VLM 接口及密钥需在目标电脑自行配置。
本仓库没有 `motions/` 预制素材，不包含额外 VMD/NYA 动作；程序化动作仍可使用。

包内 `DEPENDENCIES.json` 由发行构建生成，列出该安装包实际随包的依赖版本；各依赖的许可保留在 `vendor/*.dist-info/`。包外 `.sha256` 用于校验下载完整性。若它与当前 `pyproject.toml`/`vendor/` 不一致，应按 [发行包重建](packaging/README.md) 重新构建后再交付。
发行验证包含宿主包检查器、隔离目录安装、干净 Python 依赖导入、真实模型推理和后端 HTTP/UI 启动；不替代目标设备的 VRChat 实机联调。
