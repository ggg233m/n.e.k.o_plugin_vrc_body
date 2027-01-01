"""VRChat Embody 独立运行时，所有身体模块都在本包内，不依赖宿主 SDK。"""

import os as _os

# 必须在 numpy 首次导入前生效：Windows 上 numpy 2.5.3 自带的 scipy-openblas 0.3.34
# 在多个 Python 线程并发调用多线程 BLAS 时会在 cblas_sgemv 内部同步等待中永久卡死
# （建图线程因此停在 BowIndex._idf_norms 的 counts @ idf，整条建图/发布链冻结）。
# 单线程 BLAS 对本项目的矩阵规模无感；显式设置过该环境变量的用户仍可覆盖。
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__all__: list[str] = []
