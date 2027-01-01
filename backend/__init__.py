"""VRChat Embody 独立运行时，所有身体模块都在本包内，不依赖宿主 SDK。"""

import os as _os

# 必须在 numpy 首次导入前生效：Windows 上 numpy 2.5.3 自带的 scipy-openblas 0.3.34
# 在多个 Python 线程并发调用多线程 BLAS 时会在 cblas_sgemv 内部同步等待中永久卡死
# （建图线程因此停在 BowIndex._idf_norms 的 counts @ idf，整条建图/发布链冻结）。
# 单线程 BLAS 对本项目的矩阵规模无感；显式设置过该环境变量的用户仍可覆盖。
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# OpenMP 等待策略只约束之后新加载的 OpenMP 运行时；当前 numpy 的 scipy-openblas 是
# pthreads 构建，不受这个变量影响。不在包入口设 OMP_NUM_THREADS：它会被 LAS2 子进程
# 继承，并改变 detector_threads=0（基准不设上限）的语义；线程数由启动期
# cap_openmp_threads 只针对已加载运行时处理。
_os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

__all__: list[str] = []
