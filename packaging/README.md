# 发行包重建

## 轻量插件（推荐）

[integrations/neko/](../integrations/neko/) 是完整插件源码目录，可以直接交给宿主 SDK。以下命令在仓库根目录运行，打包时使用宿主 Python。导出默认会清空目标目录，请使用独立的输出目录。

连接与工具参数由 `plugin_config.py` 解析，`body_client.py` 适配旧版托管启动，HTTP 和 SSE 由 [Python SDK](../sdk/python/) 提供。导出的清单仅保留插件元数据和桥接配置。整个 `backend/`、`body.toml`、模型和运行依赖都留在服务侧。旧目录如果含有残留的 Python 模块，隔离校验会阻止打包。

插件内的 `vrc_body_sdk.py` 由 `sdk/python/vrc_body_sdk.py` 生成。修改 SDK 后，在仓库根目录运行 `python packaging/sync_shell.py --sync-sdk`，并将两份改动一起提交。仓库打包和测试会检测副本是否过期。直接用宿主 CLI 打包插件子目录时使用现有副本。

```powershell
# 导出到独立目录
python packaging/sync_shell.py --dest build/neko_anyadance_body_shell
# 用 N.E.K.O 官方打包器生成轻量安装包
python packaging/sync_shell.py --build --host <N.E.K.O源码根目录>
# 覆盖独立后端地址/令牌（写入导出外壳的 plugin.toml [backend]）
python packaging/sync_shell.py --dest build/neko_anyadance_body_shell --url http://127.0.0.1:48912 --token dev
```

产出 `dist/neko_anyadance_body-<版本>-thin-shell.neko-plugin`。外壳只负责插件侧交互与工具面，完整后端按[服务说明](../backend/README.md)单独部署与启动。

## 兼容全量包

`build.bat` 调用 `build_neko.py`。脚本在临时目录合并插件、后端、原生动态库（`backend/_native/vrc_nav.dll` 及可选 `vrc_ardy.dll`）、模型和依赖，生成兼容清单及 `DEPENDENCIES.json`。临时清单保留旧托管模式的 VMC 输出和语义回传默认值，独立服务的 `body.toml` 保持不变。

打包前需确保原生动态库就位：若本机安装了 Rust 工具链，`build_neko.py` 会自动调用 `packaging/native_artifacts.py` 按源码哈希增量编译并写入 `backend/_native/`；无 Rust 工具链的打包机请先执行 `python packaging/native_artifacts.py pull` 从单提交孤儿分支 `native-bin` 拉取预编译产物。

使用 Windows x64、Python 3.11 和可导入 N.E.K.O SDK 的宿主开发环境。
先将 `uv.lock` 中的依赖同步到本项目 `vendor/`（不要安装到共享宿主环境）：

```powershell
uv export --frozen --no-dev --no-emit-project --format requirements-txt --output-file build/dependencies.lock
uv pip install --python <Python3.11路径> --target vendor --require-hashes --only-binary :all: -r build/dependencies.lock
<宿主Python路径> packaging/build_neko.py --host <N.E.K.O源码根目录>
```

开始前创建 `build/`。更换 Python 小版本、依赖或平台时，使用新的暂存目录重建 vendor；不要混合不同 ABI 的 `.pyd` 文件。
构建使用宿主官方打包器、包检查器和安装器，测试安装目的地仅为本项目的 `build/安装验证 空格-*`。
`build_neko.py` 在**每次构建开始时**清理上一轮的 `安装验证 空格-*` / `profile-conflict-*` 残留
（每份都是一整份插件树加完整 `vendor/`，上白 MB，不清会无限累积）；
想留着上一轮现场用 `--keep-install` 跳过。
交付使用文件名带 `-profile-safe` 的包：移除打包器自动生成、无业务参数的默认 profile，并重新计算 payload 哈希，避免旧宿主同名 profile 归属不明时导入失败。插件代码、模型、vendor、元数据均保持不变，现有 profile 不被接管或覆盖。
可运行 `packaging/verify_profile_conflict.py --host <N.E.K.O源码根目录>`，复现旧包冲突并验证修订包安装后原有 profile 字节不变。
读取 `build/package-verification.json` 的 `installed_plugin`，再用无第三方库的 Python 3.11 验证安装结果：

```powershell
<干净Python路径> -I -S -B packaging/verify_runtime.py <installed_plugin路径> `
  --host-site-packages <宿主venv\Lib\site-packages>
```

> ⚠️ 该目录是**临时验证产物**：下一次运行 `build_neko.py` 会被自动清理
> （`package-verification.json` 里的 `install_dir_transient: true` 就是这个意思）。
> **`verify_runtime.py` 必须在本次构建之后、下次构建之前运行**，
> 否则 `installed_plugin` 指向的路径已经不存在。

`-I -S` 禁用用户目录和系统 site-packages；脚本随后只追加 `--host-site-packages` 指定的宿主目录。验证要求 numpy/PIL/cv2/dxcam/websocket/winrt 来自包内 `vendor/`、`backend.nav_native` 从包内 `backend/_native/` 正常加载并可执行，而 `onnxruntime` 必须来自宿主且不能出现在 vendor 中（两份 DLL 同时加载会冲突）。
该验证不启动屏幕捕获，不输出设备控制指令；完成后停止测试后端。
