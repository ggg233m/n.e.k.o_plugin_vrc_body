# VRChat Embody Python SDK

使用 Python 3.12（兼容 3.11+）访问已运行的 VRChat Embody 服务。运行时只使用标准库，可在任意 Python 工程中单独安装。SDK 不加载宿主插件，不启动或管理后端进程。

## 安装

在仓库根目录执行以下命令。开发时可把 `install` 换成 `install -e`。

```powershell
python -m pip install ./sdk/python
```

也可以使用 `uv build --wheel ./sdk/python` 生成 `vrc_body_sdk-*.whl`，交给其他工程安装。

## 读取状态

先在服务侧启动 `python -m backend --offline --port 0`。用启动日志中的实际地址和令牌设置示例进程的 `VRC_BODY_URL` 和 `VRC_BODY_TOKEN`。下面的环境变量由示例读取，SDK 只使用显式传入的参数。

```python
import os
from vrc_body_sdk import BackendClient

client = BackendClient(
    url=os.environ["VRC_BODY_URL"],
    token=os.environ["VRC_BODY_TOKEN"],
    source="my_app",
)
try:
    client.start()
    if client.connection_info()["reachable"]:
        print(client.scheduler.snapshot())
finally:
    client.stop()
```

构造客户端时不联网。`start()` 探测一次 `/health`，服务未就绪时仍可重试。`stop()` 释放本地连接，服务和其他客户端继续运行。`source` 是提交执行目标时使用的来源名称，默认值为 `python`。

## 订阅事件

用上例创建的 `client` 订阅 SSE。回调在后台线程中执行，应尽快返回。断线后订阅器按游标重连。结束时先停止订阅器，再释放客户端连接。

```python
from threading import Event
from vrc_body_sdk import BackendEventStream

received = Event()

def on_event(name, payload):
    print(name)
    received.set()

stream = BackendEventStream(client, on_event)
try:
    stream.start()
    if not received.wait(timeout=5):
        print(stream.snapshot())
finally:
    stream.stop()
    client.stop()
```

## 接口

| 接口 | 用途 |
| --- | --- |
| `client.request("GET", "/health")` | 调用 HTTP 接口。参数校验被拒绝时可能抛出 `BackendRejected`，连接异常抛出 `BackendUnavailable`。 |
| `client.fast_request(...)` | 复用持久连接发送控制请求。 |
| `client.scheduler`、`client.osc`、`client.controller_input` | 身体调度、OSC 和控制器输入 |
| `client.vision`、`client.navmesh`、`client.autonomy` | 感知、导航和自主行为 |
| `client.executive`、`client.ardy` | 执行目标、事件和生成式动作 |
| `client.driver_log`、`client.vmc_idle`、`client.host_vmc` | 驱动与 VMC 状态 |

设备输出、手动授权和急停由[后端](../../backend/README.md)管理。SDK 沿用服务端的 `X-Neko-Backend-Token` 认证头，调用方只需传入 `token`。

## 维护

`vrc_body_sdk.py` 是通用客户端的源码。修改后从仓库根目录运行 `python packaging/sync_shell.py --sync-sdk`，同步 N.E.K.O 插件所需的独立副本。宿主环境变量、插件清单和旧版托管进程逻辑留在 `integrations/neko/`。
