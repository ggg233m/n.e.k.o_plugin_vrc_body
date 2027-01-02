# -*- coding: utf-8 -*-
"""关键帧 → 三态栅格的**增量**建图（首访世界边走边建，navmesh 随之长大）。

与离线 ``.tmp/cloud_to_grid.py`` 是同一套判定，只是按关键帧累积：
* 每个关键帧存自己 base 系（x 前 y 左 z 上，追踪米）下的局部点，不存地图系坐标；
* 栅格化时用**当前**位姿把点投进地图系——回环后位姿变了，下一次栅格化自然跟着变，
  不会把旧位姿下的格子残留在图里；
* 高度相对**观测它的那个关键帧**：h = z_map − z_node + cam_h，头部俯仰、轨迹 z
  漂移都不进入判定（RTAB-Map 自带栅格在 base 系判高，run6 上 3 m 处障碍 39%）；
* 三态：free = 有地面点且非障碍；obstacle = 障碍点 ≥ min_pts 且 3×3 邻居支撑；其余 unknown。
  **不做自由空间射线追踪**（free 只来自看见的地面）；unknown 永不当 free。``ray_clear`` 看穿否决
  在 ``label_cells`` 之前把 ``n_o`` 置 0（不改 ``n_g``），并非「只压 OCC→UNK」：若该格已有
  ``n_g > 0.5``（哪怕只有单个远带地面点），``assemble_labels`` 会将其标为 ``FREE`` 而非留在 ``UNK``。
  是否改行为留待 ``ray_exempt_conn.py`` + ``nav_audit`` 审计并与 ``offline_fusion.py`` 同步后再定
  （GM-7 暂缓）；**切勿**直接将原始 ``veto`` 并入 ``rejected``（会压掉纯 ``FREE`` 格）。
* **障碍判定按观测距离分层**（``q_tiers``，2026-10-05）：视差深度误差 δz = z²/(fx·b)·δd
  随距离平方增长，fx 202.5 / 基线 0.126 下 3 m 是 0.35 m、5 m 是 0.98 m。⚠️ **但判障碍用的是
  离地高 h，不是深度** —— 要再乘 ``cam_h/r``：``Δh = cam_h·r·δd/(f·b)``，1 px 在 3 m 是
  0.207 m、5 m 是 0.344 m（5 m 时只有 δz 的 35%）。跨过 ``ground_tol_m=0.30`` 需 3 m 处
  1.45 px、5 m 处 0.87 px。⇒ **「1 px 就够」不成立**，真正把真地面抖进 1.7 m 宽带的是
  **2–4 px 的大误差尾**（实测 SGBM 亚像素偏置只有 0.274 px，单独够不着）。
  ⇒ min_pts / 3×3 多数 / occ_ground_ratio 只压密度、补不回那一层不存在的信息
  （"空地中间冒孤岛"的物理来源）。**分层规则本身的依据是三场实测的空间指纹**
  （关掉 q_tiers 后 OCC 占比随距离升到 1.6–10.8 倍），不是上面这个 1 px 论证。
  ⇒ 近带单帧定案、中带要 ≥q_mid_kf 个关键帧一致（或"票够密且不含远带成分"的单帧例外）、
  远带没有定案权，只用来**否证**。实测走廊障碍 1652→1104（044153，−33%）、5396→3695（045615，−32%），
  见 Docs/虚假障碍-根因与分层修复（2026-10-05）.md 与 research/tools/q_tier_ab.py（⚠️ 旧数 2168→502 已作废：那是朝向错的掩码量的，绝对值与相对值都不可引用）。

栅格原点对齐到分辨率整数倍，所以地图变大时已有格子的编号含义不变。
"""
from __future__ import annotations

import math
import time
from functools import lru_cache
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from . import nav_native
from .nav_grid import FREE, OCC, UNK, GridMeta, NavGrid, PathContract, pack_walked_xy


@dataclass
class MapperConfig:
    res_m: float = 0.10             # 追踪米；0.05 在 run6 上碎成很多小岛
    # 离观测关键帧的水平距离上限（追踪米）。相机平视、垂直视场 90°，地面要到 cam_h≈1.73 m 外才进画面，
    # 3 m 时每帧只有 1.3 m 深的一条带，要走遍才建得全。5 m（2026-09-30，run5/6/7 全因果回放）：
    # 已观测面积 ×1.5–1.8、可走面积 ×1.5–2.0，路径上障碍仍为 0，空地里的假障碍孤岛反被远处视线看穿清掉；
    # 基线 0.126 下 5 m 处视差约 5 px，地面高度误差约 0.1 m/像素，仍在 ground_tol 内。
    range_m: float = 5.0
    ground_tol_m: float = 0.30
    obst_top_m: float = 2.0
    min_pts: int = 3
    pad_m: float = 1.0
    cam_h_band: tuple[float, float] = (1.2, 2.6)   # 地面候选：相机下方这个范围
    cam_h_default: float = 1.73     # 候选太少时的回退值（run6 实测 1.728）
    world_scale: float = 0.755      # 由 OnlineNavConfig.world_scale 覆盖，别在这里改
    # 入图时按关键帧局部系体素化（带计数），栅格化只处理体素中心：run6 每帧约 1 万点 → 2.5 千体素。
    # xy 取栅格的一半，量化误差 ≤ 2.5 cm；z 2 cm，远小于 ground_tol。
    vox_xy_m: float = 0.05
    vox_z_m: float = 0.02
    # 增量栅格化：每个关键帧的格计数算一次，回环只按整格平移挪下标（见 _shift）。
    # cam_h 按 1 cm 直方图取中位，变化超过 cam_h_hyst_m 才换（换了要全部重分类）。
    #
    # ⚠️ 2026-10-05 调参：这两个值原来取错了量级，直接造成建图卡顿。cam_h 唯一的消费者是
    # 地面判定，而 ground_tol 就有 0.30 m —— **1~2 cm 的精度纯属浪费**，而 2 cm 的滞回带
    # 恰好卡死在直方图相邻两桶的抖动幅度上（0.02 的比较在浮点上还不严格）。实测 044153
    # 回放里 cam_h 在 1.745 / 1.765 之间来回翻了 9 次，每翻一次就是一次**全体关键帧重算**：
    # 末段单次 1.6 s，9 次合计占全程栅格化时间 31%（见 Docs/虚假障碍-根因与分层修复 §九）。
    # 滞回放宽到远大于桶噪声（6 cm），再按当前规模限流一次，末段重算从 1.6 s 降到不再发生。
    cam_h_hyst_m: float = 0.06
    # cam_h 的标定窗口（关键帧数）。超过就不再更新 —— 每改一次要全量重投，610 帧时单次要 30 s。
    # 依据：地面判定的容差 ground_tol_m 就有 0.30 m，中后期再纠 1~2 cm 没有收益。
    cam_h_freeze_n: int = 120
    # 单个关键帧的地面可能整体偏离全局 cam_h（低头/蹲下/HMD 高度抖、视差系统误差）：run6 有 5 帧偏 0.3–0.4 m，
    # 地面被整片判成障碍，正是"走过的地方变障碍、点了不动"的来源。按该帧 1.2 m 外地面的高度众数修正，
    # 限幅 ±ground_offset_max_m；众数不够突出（< 25% 点）就不修。
    ground_offset_max_m: float = 0.5
    ground_offset_min_range_m: float = 1.2
    # 常数偏移之外再拟合一个斜面：run6 另有 5 帧地面斜 12–20°（远处比近处高 0.3–0.4 m），常数修不掉，
    # 走过的路上 12 格假障碍里 8 格来自它们。坡度限幅 max_deg：拟合只取偏移众数 ±band 内的点，
    # 墙和箱子进不来；限幅防止少量点把平面掰到把墙根也吞进地面。
    ground_plane_max_deg: float = 15.0
    ground_plane_band_m: float = 0.12
    # 障碍点数还须 ≥ 地面点数 × 这个比例：单帧视差噪声打出的几个高点压不过几十帧看到的地面。
    occ_ground_ratio: float = 0.3   # run6：路径上的障碍格 25→12
    # ---- 观测质量分层（近/中/远）----
    # 视差深度误差 δz = z²/(fx·b)·δd。面板上的 fx 202.5、基线 0.126 ⇒ 1 像素视差 ≈ z²/25.5 m：
    # 1.5 m 处 9 cm、3 m 处 35 cm、5 m 处 98 cm。而障碍高度带 (ground_tol 0.3, obst_top 2.0)
    # 宽 1.7 m —— 1.5 m 以外"真地面"散进障碍带是必然的，不是阈值没调好，是信息压根不在那一层。
    # 所以扁平计数（min_pts / 3×3 多数 / occ_ground_ratio）只能压密度，补不回丢失的信息，
    # 这就是"空地中间冒孤岛"的来源。改成按观测距离分带定案：
    #   近带 <q_near_m：误差还在带边沿内，单帧即可定案，**故意不带**地面压制条件（否则 ratio 误杀真细障碍）；
    #   中带 q_near~q_mid：须 ≥q_mid_kf 个关键帧 + 地面压制，多帧一致性压住量化倾斜；
    #   远带 >q_mid：没有定案权，只有否证权——纯远场票的格降级成 FREE（有近/中距地面）或 UNK。
    # 口径与 Docs/archive/离线多视角融合v1-假障碍清除（2026-10-02）.md 一致：该录制上障碍占比
    # 31.4%→13.3%（R1.5）/ 11.1%（R3.0），机理与 ray_clear 正交，两者叠加。
    q_tiers: bool = True
    q_near_m: float = 1.5
    q_mid_m: float = 3.0
    q_mid_kf: int = 2
    # 近带的独立票数门槛，**0 = 不启用**（默认，保持历史行为逐格不变）。调到 1~min_pts
    # 才会让"近距票够、但被地面压制挡掉"的格独立定案。
    #
    # ⚠️ 实测（research/tools/q_near_pts_ab.py，044153，两把尺子同时看）：**开着是净亏，别开。**
    #   q_near_pts  OCC    尺子1 走过∩OCC   尺子2 漏放
    #        0     4057        1.35%          202      ← 基线
    #        2     4320        1.51%          201      交换率 −6.1×
    #        1     4414        1.84%          201      交换率 −2.0×
    # 202 个漏放格只回来 1 个。原因是 **ray_clear 的看穿清零在 ``_by_quality`` 上游**：
    # research/tools/low_ceiling_nav 量到 1368/1405 的 n_o 在进质量分层之前就已经被置 0，
    # 票压根没走到这一层，降门槛降的是空气。
    # 保留这个开关是因为它让"近带不带地面压制"这句文档从死代码变成真代码（单测覆盖），
    # 而且**一旦上游 veto 修好，它就是现成的近距通道**。在那之前保持 0。
    # ─────────────────────────────────────────────────────────────────────────
    # ⚠️ 想改"真结构被误清掉"？**不要在这里调票数**。往这边看：
    #
    #   1. 症状一般在**上游**，不在这一层。``ray_clear`` 的看穿清零在 ``_by_quality``
    #      之前就把 n_o 削了（research/tools/low_ceiling_nav.py 在 044153 上量到 1368/1405 个
    #      有票的格 n_o 被置 0）。票没走到这一层，这里怎么调都是调空气。
    #   2. 先量，再改。跑 ``python -m research.tools.nav_audit <录制>``——它给两把尺子：
    #        尺子 1  走过∩OCC 率        抓**路径上**的虚假障碍
    #        尺子 2  近距平面证据的漏放  抓**路径外**的真结构被清掉
    #      **只报尺子 1 会把人往反方向推**：放宽阈值总能降低尺子 1，而尺子 1 对
    #      "真结构被清掉"权重为零。044153 上单看尺子 1 会得出"别动 ray_clear"的结论，
    #      实际情况是它一次清掉 14210 格、其中有 200 来格是坐在沙发后面的真矮墙。
    #   3. 🎯 **票数门和几何门都试过，都净亏**（见 ``ray_near_exempt`` 处的实测表）。
    #      真要继续，判据不是"回收几格 / 封死几格"的比值，而是
    #      ``research/tools/ray_exempt_conn.py`` 的连通性——比值数的是格数，代价取决于位置。
    #
    # 本开关保留只为让"近带不带地面压制"这句文档从死代码变成真代码（单测覆盖），
    # 实测净亏，**保持 0**：
    #        q_near_pts  OCC    尺子1        尺子2 漏放
    #             0     4057    1.35%           202      ← 基线
    #             2     4320    1.51%           201      回收 1 格
    #             1     4414    1.84%           201      回收 1 格
    # ─────────────────────────────────────────────────────────────────────────
    q_near_pts: int = 0
    # 单帧例外：一堵墙如果只被一个关键帧看到（刚走近就看见了），单帧多帧确认会把它误杀成 unknown。
    # 放宽的条件是"这张票干净"：格内障碍点够多（≥q_solo_pts）**且**远带票占比 ≤q_far_tol。
    # 实测（research/tools/q_tier_why.py，20261001_044153）：被清掉的格远带票占比中位数是 1.00、障碍点中位数 14；
    # 留住的格是 0.15 / 149。远带票占比是这个场景里最能分开"真结构"与"量化倾斜"的一维。
    q_solo_pts: int = 15
    q_far_tol: float = 0.15
    # 降级判回**空地**要多大范围内的地面证据。默认 = q_near_m，只认 1.5 m 内看清的地面；
    # 调到 q_mid_m（3.0）就是 Docs/离线多视角融合v1 那一版的近+中距口径：判回空地的格多得多，
    # 图外可探索面积涨得快，但中距地面本身就是被抖出来的，等于拿噪声治噪声。实测两者对
    # "走廊上还有几个障碍"几乎没差别（见 research/tools/q_tier_ab.json），差别只在图外那圈——所以
    # 默认取保守的那个，不伪造 free。
    q_free_m: float = 1.5
    # 重访替换（repl）：一次**更晚的经过**（晚 ≥ repl_dt_s 秒）在某格近距（≤ repl_r_m）看到地面、
    # 且这一帧在该格没有任何障碍点 ⇒ 更早关键帧落在该格的障碍体素作废（只作废障碍票，地面票不动）。
    # 针对的是"障碍票只增不减"：跨经过错位时旧经过画下的墙没有机制清掉（假障碍的主因，见
    # Docs 10-09 §十一）。作废记在体素上（关键帧局部系），回环挪位跟着关键帧走、不随之恢复；
    # 重访替换失效旧帧 base 时会同步失效其射线缓存以对齐 cam_h 与 t0（看穿/打中计数仍含被作废的体素）。
    # 离线原型 .tmp/revisit_replace.py 的 repl,10,2：路上障碍 −9~−25%、路外 −1~−12%。
    repl_clear: bool = False
    repl_dt_s: float = 10.0
    repl_r_m: float = 2.0
    # 抗漂移护栏（0 = 关）。margin：新帧在否决格周围这么多格内见过障碍就不否决——后一次经过的
    # 位姿错位会把柱子的点挪到隔壁格，本格只剩柱脚地面，没有护栏就会把细柱、立牌清掉。
    # max_w：旧帧在该格的障碍点权重 ≥ 它就不否决（实物票多、鬼影票少）。
    repl_margin_cells: int = 0
    repl_max_w: float = 0.0
    # 射线清除：相机到每个观测点的视线穿过的障碍高度体素记一次"看穿"。一个体素被看穿的关键帧数
    # ≥ ray_beta × 被打中的关键帧数，就不再算障碍。没有它，障碍只增不减：定位误差、回环挪位每次
    # 都在旁边再画一份墙，旧的那份没有任何机制清掉（21 min 实测 150 块障碍里 94 块是空地中间的孤岛）。
    # 身体走过的中心线每格额外算 ray_walk_w 次看穿。run6：路径上假障碍 8→0，多帧障碍一格不丢。
    # β 2→1（2026-09-30）：21 min 录制（去掉静止重复帧后）路径上障碍格 195→23、可走 223→261 m²；
    # 代价是 run5 障碍格少 13%（665→581，路径上本来就是 0），run6 可走 +5 m²。
    ray_clear: bool = True
    ray_beta: float = 1.0
    ray_z_m: float = 0.10           # 障碍高度带 (ground_tol, obst_top) 的分层
    ray_step_m: float = 0.10        # 视线水平采样步长 = 一格；0.05 时 5 m 视距每帧多花 ~25 ms，结果几乎不变
    ray_stop_m: float = 0.20        # 离端点这么近就不算看穿（端点本身的深度噪声）
    ray_walk_w: float = 3.0
    # 近距票豁免看穿清零，**默认关，实测净亏**（几何门版，2026-10-04，044153 + 045615）。
    #
    # 🎯 **判据是 research/tools/ray_exempt_conn.py 的连通性，不是 research/tools/ray_exempt_ab.py 的交换比。**
    #   ab 报的是"回收的真结构格 / 新封死的路径格"，两段录制都 >1，看着像划算：
    #         044153   135/29 = 4.7:1        045615   47/33 = 1.4:1
    #   但连通性量下来两段都是亏的：
    #         044153   可达域 −1104 格、隔离出 1 块区域、4 对走过的路变得走不通、绕行 +13%
    #         045615   可达域 −954 格、隔离出 2 块区域、0 对断裂、绕行 +3%
    #   交换比与真实代价**反向**：赔率最好看的那段（4.7:1）损伤反而最重。因为代价不取决于
    #   格数，取决于那几格**卡在什么位置**——窄处一格就能掐断一条道，29 格可以是 3 条通路。
    #   ⚠️ 别拿 ab 的比值当定案依据，它只是"这一刀动了哪些格"的规模感。
    #
    # 门是"这里有没有一张连贯的近距水平面"（``_near_plane``），**不是**票数：按票数试过一次，
    # 045615 上回收 123 个真结构却封死 1155 个路径格，赔率 9:1。
    ray_near_exempt: bool = False
    # _near_plane 的门。三个变体在 044153 + 045615 上量过（research/tools/ray_exempt_ab.py，
    # 括号里是**票面**比值"回收的真结构格 / 新封死的路径格"——它不是判据，见上一条注释）：
    #   每格平均高度 + 邻居≥6   135/29 (4.7:1)   47/33  (1.4:1)   ← 三个里最不差，代码里留它
    #   众数层     + 邻居≥6      59/10 (5.9:1)   30/127 (0.2:1)   亏
    #   众数层     + 边缘感知      70/16 (4.4:1)   44/145 (0.3:1)   亏
    # ⚠️ "留它"≠"该打开"：三个变体**没有一个**在 research/tools/ray_exempt_conn.py 的连通性上翻正，
    #    开关保持 False。留着是因为它是几何门这个方向的现成实现（单测覆盖）。
    # 后两个都是"看见错杀就去修"，结果更差——flat 与 inside 是一对互相支撑的误杀集合。
    # **别再盲调这两个门**，细节见 ``_near_plane_parts`` 的注释。要继续先得第三段录制。
    ray_plane_pts: int = 20        # 原始点票数（噪声地板：1.5 m 外真地面散进障碍带是必然的）
    ray_plane_near: float = 0.5     # 近距票占障碍票的比例（1.5 m 处 δz 9 cm，地面抖不出 1 m）
    ray_plane_tol: float = 0.15     # 3×3 邻域每格平均高度极差（随机置换对照 16×/30× 信噪比）
    # 覆盖伴生网格（纯显示，不进三态判定）：观测点离该关键帧相机水平距离 ≤ cov_near_m 算"近看"。
    # 近看计数=0 的已观测格 = 只远看过的信息洞（走过去补扫）；近看点数再分稀疏/高质量（显示层阈值）。
    # 语义与上面 q_near_m/q_mid_m 无关（这里问"信息洞"，那里问"证据够不够定案"），改一个不会串到另一个。
    cov_near_m: float = 3.0

    # ---- 高度分带占用（多层 / 飞行；**旁路产物，不进地面层判定**）----
    # 现状：`obst_top_m = 2.0` 以上的点被**整段丢弃**。实测 044153 有 28.7% 的双目点落在头顶
    # 2 m 以上（2~3 m 占 7.0%、3~5 m 占 20.9%）——在 VRChat 里那正是二楼、阳台、天桥和
    # 下层的天花板。系统对多层建筑是**结构性失明**，不是精度不够。
    # 这里只做一件事：把被丢掉的高度**记下来**，按带存点计数。地面层的 `_acc_g`/`_acc_o`、
    # 质量分层规则、射线清除**一律不动**（导航行为零变化），带数据另开一条路给上层用。
    #
    # 带边界（h 的上界，追踪米）：(-inf, -ground_tol] / (obst_top_m, hi_band_m] /
    # (hi_band_m, hi_band_top_m] / (hi_band_top_m, +inf)。
    # h = rel_z + cam_h 是**离地高**而不是"离相机高"，所以跨关键帧可比，回环挪动时跟着关键帧走。
    #
    # 精度够用：墙面平面误差实测 0.06 m，avatar 半径 0.25 m，余量 4 倍。
    # 这次**不做**楼板/天花板识别（那要带内高度聚类，量过数据再定），只回答"这个高度有没有东西"。
    hi_bands: bool = True
    # 边界按 `research/tools/band_height_hist.py` 在 044153 上量到的自然峰设，不再是随手取的整数：
    # 头顶之上的点合并起来是 3.0~4.0 m 占 60.8%（壳厚约 1 m，见下），原来 3.5/6.0 的边界
    # **正好劈在那个面上**（lo 堆在自己上沿、mid 堆在自己下沿），两层都拿不到完整的一张面。
    hi_band_m: float = 3.0
    hi_band_top_m: float = 4.5
    # 悬崖/深坑落差阈值（追踪米）：仅统计低于地面 >= cliff_drop_m 的深落差点（远大于 ground_tol_m=0.30 与浅台阶），
    # 供 NavSession 封口悬崖边缘与抑制悬崖探索诱饵，不影响 Mapper.rasterize() 的基础三态栅格口径。
    cliff_drop_m: float = 0.55


def _voxelize(p: np.ndarray, xy_m: float, z_m: float) -> tuple[np.ndarray, np.ndarray]:
    """N×3 → (M×3 体素中心, M 点数)。键打包成 int64 再一维 unique，比 unique(axis=0) 快一个量级。"""
    if not len(p):
        return np.zeros((0, 3), np.float32), np.zeros(0, np.int32)
    finite = np.all(np.isfinite(p), axis=1)
    if not bool(finite.all()):
        p = p[finite]
        if not len(p):
            return np.zeros((0, 3), np.float32), np.zeros(0, np.int32)
    with np.errstate(over="ignore"):
        q = np.floor(p / np.array([xy_m, xy_m, z_m], np.float32))
    q = np.clip(q, -(1 << 20), (1 << 20) - 1).astype(np.int64) + (1 << 20)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    u, cnt = np.unique(key, return_counts=True)
    m = (1 << 21) - 1
    idx = np.column_stack([(u >> 42) & m, (u >> 21) & m, u & m]) - (1 << 20)
    centers = (idx.astype(np.float32) + 0.5) * np.array([xy_m, xy_m, z_m], np.float32)
    return centers, cnt.astype(np.int32)


def _ground_offset(h: np.ndarray, cnt: np.ndarray, rxy: np.ndarray, lim: float, min_r: float) -> float:
    """关键帧地面相对全局 cam_h 的偏移（追踪米）：±lim 内 2 cm 直方图、10 cm 平滑后的众数。"""
    finite = np.isfinite(h) & np.isfinite(cnt) & np.isfinite(rxy[:, 0]) & np.isfinite(rxy[:, 1])
    sel = finite & (np.abs(h) <= lim + 0.1) & (np.hypot(rxy[:, 0], rxy[:, 1]) >= min_r)
    tot = float(cnt[sel].sum())
    if tot < 300:
        return 0.0
    n = int((2 * lim + 0.2) / 0.02) + 1
    b = np.clip(((h[sel] + lim + 0.1) / 0.02).astype(np.int64), 0, n - 1)
    sm = np.convolve(np.bincount(b, cnt[sel], minlength=n), np.ones(5), "same")
    i = int(np.argmax(sm))
    if sm[i] < 0.25 * tot:
        return 0.0
    return float(np.clip((i + 0.5) * 0.02 - lim - 0.1, -lim, lim))


def _ground_correction(h: np.ndarray, cnt: np.ndarray, rxy: np.ndarray, lim: float, min_r: float,
                       max_deg: float, band: float) -> np.ndarray | float:
    """关键帧地面的逐点高度修正（追踪米）：先取常数偏移众数，再在它 ±band 内加权拟合 h = a + b·x + c·y，
    两轮剔除残差 > 6 cm 的点。点不够就只用常数偏移；坡度超过 max_deg 按比例压回；总修正限幅 ±lim。"""
    return _ground_model(h, cnt, rxy, lim, min_r, max_deg, band)[0]


def _ground_model(h: np.ndarray, cnt: np.ndarray, rxy: np.ndarray, lim: float, min_r: float,
                  max_deg: float, band: float) -> tuple[np.ndarray | float, float]:
    """(逐点修正, 关键帧正下方的修正)。后者给射线清除定相机离地高度。"""
    off = _ground_offset(h, cnt, rxy, lim, min_r)
    if max_deg <= 0.0:
        return off, off
    finite_xy = np.isfinite(rxy[:, 0]) & np.isfinite(rxy[:, 1])
    finite = finite_xy & np.isfinite(h) & np.isfinite(cnt)
    sel = np.flatnonzero(finite & (np.abs(h - off) <= band) & (np.hypot(rxy[:, 0], rxy[:, 1]) >= min_r))
    if float(cnt[sel].sum()) < 300:
        return off, off
    sol = None
    for _ in range(3):
        if len(sel) < 50:
            return off, off
        xy_sel = rxy[sel].astype(np.float64)
        w_cnt = cnt[sel].astype(np.float64)
        y_sel = h[sel] - off
        # 3×3 正规方程替代 N×3 SVD lstsq（同权重下数学等价且快约 10×）；条件差或非正权时回退 lstsq。
        sx = xy_sel[:, 0]
        sy = xy_sel[:, 1]
        wx = w_cnt * sx
        wy = w_cnt * sy
        G = np.array([
            [float(w_cnt.sum()), float(wx.sum()), float(wy.sum())],
            [0.0, float(np.dot(wx, sx)), float(np.dot(wx, sy))],
            [0.0, 0.0, float(np.dot(wy, sy))],
        ], dtype=np.float64)
        G[1, 0] = G[0, 1]
        G[2, 0] = G[0, 2]
        G[2, 1] = G[1, 2]
        rhs = np.array([
            float(np.dot(w_cnt, y_sel)),
            float(np.dot(wx, y_sel)),
            float(np.dot(wy, y_sel)),
        ], dtype=np.float64)
        sol = None
        if bool(np.all(w_cnt >= 0.0)) and bool(np.all(np.isfinite(G))) and bool(np.all(np.isfinite(rhs))):
            try:
                if abs(float(np.linalg.det(G))) > 1e-12:
                    sol = np.linalg.solve(G, rhs)
            except np.linalg.LinAlgError:
                sol = None
        if sol is None or not bool(np.all(np.isfinite(sol))):
            A = np.column_stack([np.ones(len(sel)), xy_sel])
            w = np.sqrt(w_cnt)
            sol = np.linalg.lstsq(A * w[:, None], y_sel * w, rcond=None)[0]
            if not bool(np.all(np.isfinite(sol))):
                return off, off
        resid = y_sel - (sol[0] + sol[1] * sx + sol[2] * sy)
        sel = sel[np.abs(resid) <= 0.06]
    grad = math.hypot(sol[1], sol[2])
    cap = math.tan(math.radians(max_deg))
    if grad > cap:
        sol[1:] *= cap / grad
    if bool(finite_xy.all()):
        corr = off + sol[0] + sol[1] * rxy[:, 0] + sol[2] * rxy[:, 1]
    else:
        rx = np.where(finite_xy, rxy[:, 0], 0.0)
        ry = np.where(finite_xy, rxy[:, 1], 0.0)
        corr = off + sol[0] + sol[1] * rx + sol[2] * ry
    return np.clip(corr, -lim, lim).astype(np.float32), float(np.clip(off + sol[0], -lim, lim))


def _ray_voxels(rxy: np.ndarray, h: np.ndarray, t: np.ndarray, cam_h: float, cfg: "MapperConfig"
                ) -> tuple[np.ndarray, np.ndarray]:
    """一个关键帧的 (打中, 看穿) 障碍高度体素，各为 K×3 (ix, iy, iz)，地图系按平移 t 定格，iz 从 ground_tol 起。

    看穿 = 相机（离地 cam_h）到每个端点的视线在障碍高度带内经过、且离端点 > ray_stop_m 的体素，
    扣掉本帧自己打中的。端点先按 10 cm 去重：同一方向的一簇点只追一条线。"""
    res, tol, top, zb = cfg.res_m, cfg.ground_tol_m, cfg.obst_top_m, cfg.ray_z_m
    empty = np.zeros((0, 3), np.int64)
    if not len(rxy) or not (_pose_xy_ok(t, res) and math.isfinite(cam_h)):
        return empty, empty
    finite = np.isfinite(rxy[:, 0]) & np.isfinite(rxy[:, 1]) & np.isfinite(h)
    if not bool(finite.all()):
        rxy, h = rxy[finite], h[finite]
        if not len(rxy):
            return empty, empty
    with np.errstate(over="ignore", invalid="ignore"):
        if not _xy_span_ok(float(rxy[:, 0].min()) + float(t[0]), float(rxy[:, 1].min()) + float(t[1]),
                           float(rxy[:, 0].max()) + float(t[0]), float(rxy[:, 1].max()) + float(t[1]), res):
            return empty, empty

    return nav_native.ray_voxels(
        rxy, h, float(t[0]), float(t[1]), float(cam_h),
        float(res), float(tol), float(top), float(zb),
        float(cfg.ray_step_m), float(cfg.ray_stop_m),
    )


def disparity_range_px(fx: float, *, base_fx: float = 202.5, base_px: int = 64) -> int:
    """按 fx 缩放的视差搜索范围（取 16 的倍数）。

    ``d = fx·B/Z`` ⇒ 同一深度下视差与 fx 成正比。换采集宽度（720→1440→2880，
    fx 202.5→405→810）时范围不跟着缩放，近场会被裁掉：64@fx202.5 覆盖到 Z≈0.40 m，
    仍用 64 的话边界退到 ≈0.80 / 1.60 m。默认参数下返回 64 —— 720×405 行为逐位不变。
    见 `Docs/全分辨率验证录制SOP（2026-10-05）.md`。

    **2026-10-19 实测钉死的两条**（`Docs/FACTS.md`「`nd` 调参三臂全量实测」）：
      * `nd` **直接买视野**：SGBM 只填 `u >= nd-1` 的列，`first_ok` 精确等于 `nd`。
        故 `nd/width` 恒为 8.89%（720/64、1440/128、2880/256）——**提分辨率的视野代价是中性的**，
        `z_min` 同时减半（0.405→0.201→0.100 追踪米），这条设计是对的，别为了"省 4 ms"砍 `nd`。
      * `nd` **不是近场精度的杠杆**：`near_obstacle` 的高度 `h` 满足 `abs(h-cam_h) <= z`，
        所以 z<=0.30 世界米处的命中是构造性必然、不是检测。想补近场只能改判据或加基线/加分辨率。
    """
    return max(16, int(16 * round(base_px * float(fx) / base_fx / 16.0)))


def make_sgbm(num_disparities: int = 64) -> Any:
    """SGBM 配置。**2026-10-19 全量实测：`nd=64` 是 720p/fx202.5 下的正确值，别改。**

    两条已钉死的实测（`Docs/FACTS.md`「`nd` 调参三臂全量实测」）：
      * `nd=32`：`z<0.8` 追踪米的点 **精确归零**（四场 76k/118k/24k/131k → 0），
        总点数 +5.3~6.0% 全来自远场，且**孤立率同时上升** ⇒ 近场全丢 + 远场变脏。
      * `nd=128`：与"`nd=64` 但丢掉 `u∈[64,128)` 列"的对照组统计上不可区分
        （IoU 0.7422 vs 0.7477）⇒ **质量贡献 0，只有 −17.78% 视野 + 延迟 p95 超 33.3 ms 帧预算**。
    另注 `nd=24` 在 OpenCV 4.13/4.14 实测不报错（与"16 的倍数"不符），但不建议用。
    """
    return cv2.StereoSGBM_create(minDisparity=0, numDisparities=int(num_disparities), blockSize=5,
                                 P1=8 * 25, P2=32 * 25, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def stereo_disparity(left_gray: np.ndarray, right_gray: np.ndarray, matcher: Any = None) -> np.ndarray:
    """左目视差（像素，float32）；无效处 ≤ 0。"""
    m = matcher if matcher is not None else make_sgbm()
    return m.compute(left_gray, right_gray).astype(np.float32) / 16.0


@lru_cache(maxsize=8)
def _stereo_grid(height: int, width: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    """只保存两条坐标轴，广播出的只读视图无需分配整幅网格。"""
    rows = np.arange(0, height, step)
    cols = np.arange(0, width, step)
    shape = (rows.size, cols.size)
    return np.broadcast_to(rows[:, None], shape), np.broadcast_to(cols, shape)


def stereo_points(left_gray: np.ndarray, right_gray: np.ndarray, *, fx: float, cx: float,
                  cy: float, baseline_m: float, max_range_m: float = 3.5,
                  min_range_m: float = 0.0, step: int = 2, matcher: Any = None,
                  disp: np.ndarray | None = None) -> np.ndarray:
    """校正好的双目 → base 系点（N×3，追踪米）。光学系 z 前 x 右 y 下 → base x 前 y 左 z 上。
    ``disp`` 给了就不再算一遍视差（回环检测要同一张视差图）。"""
    if not (math.isfinite(fx) and math.isfinite(cx) and math.isfinite(cy)
            and math.isfinite(baseline_m) and math.isfinite(max_range_m)
            and fx > 0.0 and baseline_m > 0.0 and max_range_m >= 0.0):
        return np.empty((0, 3), dtype=np.float32)
    if disp is None:
        disp = stereo_disparity(left_gray, right_gray, matcher)
    d = disp[::step, ::step]
    v, u = _stereo_grid(disp.shape[0], disp.shape[1], step)
    ok = np.isfinite(d) & (d > 1.0)
    # 无效视差用安全分母占位，仍由 ok 排除。合并距离筛选后只取一次坐标，
    # 保持原来的行序和投影精度，直接写入最终 float32 点云。
    z = fx * baseline_m / np.where(ok, d, 1)
    ok &= np.isfinite(z) & (z > 0.0) & (z > min_range_m) & (z <= max_range_m)
    z = z[ok]
    pts = np.empty((len(z), 3), dtype=np.float32)
    pts[:, 0] = z
    pts[:, 1] = -((u[ok] - cx) * z / fx)
    pts[:, 2] = -((v[ok] - cy) * z / fx)
    # 转成 float32 后仍可能溢出或下溢为零。逐列检查，避免按短行归约。
    valid = (np.isfinite(pts[:, 0]) & (pts[:, 0] > 0.0)
             & np.isfinite(pts[:, 1]) & np.isfinite(pts[:, 2]))
    return pts if bool(np.all(valid)) else pts[valid]


# ``_kf_base`` 返回元组的下标 → 累加器属性名。``_sync_acc``（写入）与 ``_grow_acc``（搬迁）都按
# 这张表驱动：加一个分带只要在 _kf_base 里多返回一段、这里多一行，不必改两处加法。
_ACC_SLOTS: tuple[tuple[int, str], ...] = (
    (2, "_acc_g"), (3, "_acc_o"), (6, "_acc_near"), (7, "_acc_far"),
    (8, "_acc_on"), (9, "_acc_om"), (10, "_acc_gn"), (11, "_acc_omk"),
    (12, "_acc_b0"), (13, "_acc_b1"), (14, "_acc_b2"), (15, "_acc_b3"),
    (16, "_acc_sb_n"), (17, "_acc_sb_h"), (18, "_acc_sb_h2"),
    (19, "_acc_ob_h"), (20, "_acc_ob_h2"),
    (22, "_acc_cliff"),
)
_ACC_NAMES: tuple[str, ...] = tuple(name for _slot, name in _ACC_SLOTS)
# 导航主链路每轮 rasterize 必须同步的槽（纯显示/旁路槽拆分到 _AUX_GROUPS 惰性同步）。
_NAV_ACC_SLOTS: tuple[tuple[int, str], ...] = (
    (2, "_acc_g"), (3, "_acc_o"),
    (8, "_acc_on"), (9, "_acc_om"), (10, "_acc_gn"), (11, "_acc_omk"),
    (19, "_acc_ob_h"), (20, "_acc_ob_h2"),
    (22, "_acc_cliff"),
)
_AUX_GROUPS: dict[str, tuple[tuple[int, str], ...]] = {
    "coverage": ((6, "_acc_near"), (7, "_acc_far")),
    "bands": ((12, "_acc_b0"), (13, "_acc_b1"), (14, "_acc_b2"), (15, "_acc_b3")),
    "surface": ((16, "_acc_sb_n"), (17, "_acc_sb_h")),
    "surface_h2": ((18, "_acc_sb_h2"),),
}
_AUX_NAME_TO_GROUP: dict[str, str] = {
    name: grp for grp, slots in _AUX_GROUPS.items() for _slot, name in slots
}
_NAV_ACC_NAMES: tuple[str, ...] = tuple(name for _slot, name in _NAV_ACC_SLOTS)
# 槽权重编码：0=无权 1.0（omk 复用 om 坐标），1=int32 整数计数，2=float64 高度矩。
_SLOT_VAL_KIND: dict[int, int] = {
    2: 1, 3: 1, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1, 11: 0,
    12: 1, 13: 1, 14: 1, 15: 1, 16: 1, 17: 2, 18: 2,
    19: 2, 20: 2, 22: 1,
}
_EMPTY_I32 = np.zeros(0, np.int32)
_EMPTY_F64 = np.zeros(0, np.float64)
_EMPTY_S_I32 = (_EMPTY_I32, _EMPTY_I32, _EMPTY_I32)
_EMPTY_S_F64 = (_EMPTY_I32, _EMPTY_I32, _EMPTY_F64)
_EMPTY_S_UNIT = (_EMPTY_I32, _EMPTY_I32, None)
_EMPTY_RV = (_EMPTY_I32, _EMPTY_I32)

# GM-9：稠密累加器与输出栅格的硬上限（272 B/格）。实测大图 539×429 ≈ 23.1 万格，
# 4096 边长 / 400 万格留有 >17× 余量，同时阻断异常极端位姿（如 1e5–1e20 m）触发 MemoryError 或整型溢出。
_MAX_GRID_SIDE: int = 4096
_MAX_GRID_CELLS: int = 4_000_000
# 单个格下标的绝对值上限（2^29 ≈ 5.37e8，res=0.10 m 下约 5.37e7 m）：保证两坐标之差与
# floor/int64/int32（含 NavGrid.walked_mask 与 cv2.polylines）均不溢出。
_MAX_CELL_COORD: int = 1 << 29
_ACC_MARGIN: int = 64


def _grid_shape_ok(w: int, h: int) -> bool:
    return 0 < w <= _MAX_GRID_SIDE and 0 < h <= _MAX_GRID_SIDE and w * h <= _MAX_GRID_CELLS


def _xy_coord_ok(x: float, y: float, res_m: float) -> bool:
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(res_m) and res_m > 0.0):
        return False
    limit_m = _MAX_CELL_COORD * res_m
    return abs(x) <= limit_m and abs(y) <= limit_m


def _pose_xy_ok(t: np.ndarray, res_m: float) -> bool:
    return _xy_coord_ok(float(t[0]), float(t[1]), res_m)


def _valid_xy_rows(xy: np.ndarray, res_m: float) -> np.ndarray:
    """与 _xy_coord_ok 相同的坐标上限，用于成批位姿和射线基准点。"""
    if not math.isfinite(res_m) or res_m <= 0:
        return np.zeros(len(xy), dtype=bool)
    return (np.isfinite(xy) & (np.abs(xy) <= _MAX_CELL_COORD * res_m)).all(axis=1)


def _xy_span_ok(lo_x: float, lo_y: float, hi_x: float, hi_y: float, res_m: float) -> bool:
    """在浮点米域先校验坐标有限性、格下标范围与跨度/格数上限，再允许做 floor / int 转换。"""
    if not (math.isfinite(lo_x) and math.isfinite(lo_y)
            and math.isfinite(hi_x) and math.isfinite(hi_y)
            and math.isfinite(res_m) and res_m > 0.0):
        return False
    if lo_x > hi_x or lo_y > hi_y:
        return False
    limit_m = _MAX_CELL_COORD * res_m
    if max(abs(lo_x), abs(hi_x), abs(lo_y), abs(hi_y)) > limit_m:
        return False
    span_x = hi_x - lo_x
    span_y = hi_y - lo_y
    max_span_m = _MAX_GRID_SIDE * res_m
    if not (math.isfinite(span_x) and math.isfinite(span_y)
            and span_x <= max_span_m and span_y <= max_span_m):
        return False
    return (math.ceil(span_x / res_m) + 1) * (math.ceil(span_y / res_m) + 1) <= _MAX_GRID_CELLS


def _grow_box(
    cur: tuple[int, int, int, int] | None,
    xmin: int, ymin: int, xmax: int, ymax: int,
) -> tuple[int, int, int, int] | None:
    """计算将 [xmin, xmax] × [ymin, ymax] 纳入累加器后的新半开范围 (x0, y0, x1, y1)；超限返回 None。"""
    if xmin > xmax or ymin > ymax:
        return None
    if (abs(xmin) > _MAX_CELL_COORD or abs(xmax) > _MAX_CELL_COORD
            or abs(ymin) > _MAX_CELL_COORD or abs(ymax) > _MAX_CELL_COORD):
        return None
    m = _ACC_MARGIN
    if cur is None:
        nx0, ny0 = xmin - m, ymin - m
        nx1, ny1 = xmax + 1 + m, ymax + 1 + m
        return (nx0, ny0, nx1, ny1) if _grid_shape_ok(nx1 - nx0, ny1 - ny0) else None
    x0, y0, x1, y1 = cur
    if xmin >= x0 and ymin >= y0 and xmax < x1 and ymax < y1:
        return cur
    nx0 = xmin - m if xmin < x0 else x0
    ny0 = ymin - m if ymin < y0 else y0
    nx1 = xmax + 1 + m if xmax >= x1 else x1
    ny1 = ymax + 1 + m if ymax >= y1 else y1
    return (nx0, ny0, nx1, ny1) if _grid_shape_ok(nx1 - nx0, ny1 - ny0) else None


def label_cells(cfg: "MapperConfig", base_occ: np.ndarray, n_g: np.ndarray, n_o: np.ndarray,
                o_n: np.ndarray, o_m: np.ndarray, g_n: np.ndarray, o_mk: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把"扁平计数判为障碍"的格按**观测距离**复核一遍。返回 (障碍, 降级回空地, 降级但无近距证据)。

    这是**唯一实现**：在线走 ``KeyframeGridMapper._by_quality``（薄壳），离线走
    ``research/tools/offline_fusion.classify``。抽出来的理由不是洁癖——2026-10-08 核查发现
    离线那一版是自己重写的一份，**漏了本函数的两处门**（``base_occ`` 前置门与 ``solo`` 单帧例外），
    在 044153 上量出"只在线有 580 格 / 只离线有 1229 格"、IoU 0.662。重写一份规则就等于
    埋一个必然漂移的分叉。

    为什么必须分层：视差深度误差 δz = z²/(fx·b)·δd，面板口径 fx 202.5 / 基线 0.126 下
    1 像素 ≈ z²/25.5 m（1.5 m→9 cm、3 m→35 cm、5 m→98 cm）。⚠️ **判障碍用的是离地高 h**，
    深度位移落到 h 上要乘 ``cam_h/r``：``Δh = cam_h·r·δd/(f·b)`` ⇒ 1 px 在 1.5 m 是 0.103 m、
    3 m 是 0.207 m、5 m 是 0.344 m；跨过 ``ground_tol_m=0.30`` 需 2.91 / 1.45 / 0.87 px。
    ⇒ **单靠亚像素偏置（实测 0.274 px）够不着**；把真地面抖进障碍带的是 2–4 px 的大误差尾。
    （注意 ``cam_h/r > 1`` 当 r < 1.76 m ⇒ **近场 Δh 反而比 Δz 大**。）
    min_pts、3×3 多数、occ_ground_ratio 都只压密度，补不回那一层不存在的信息。
    这就是"走过的空地中间冒出孤岛障碍"的物理来源。⚠️ **这套规则成立的依据是三场实测的
    空间指纹**（关掉 q_tiers 后 OCC 占比随距离升 1.6–10.8 倍），不是这个 1 px 论证。

    规则（口径取自 Docs/archive/离线多视角融合v1-假障碍清除（2026-10-02）.md，该录制障碍占比
    31.4%→13.3%；与 ``ray_clear`` 机理正交，可叠加）：
      * 近带 <q_near_m：误差还在带边沿内，单帧即定案；**故意不带**地面压制条件，
        否则 occ_ground_ratio 会把真细障碍（桌腿、栏杆）一起误杀；
      * 中带 q_near~q_mid：默认须 ≥q_mid_kf 个关键帧一致 + 地面压制，压住量化倾斜与单帧鬼影；
        但"只被一个关键帧看到"也是常态（刚走近就看见了），所以留了一条**单帧例外**：
        票够多（≥q_solo_pts）且远带票占比 ≤q_far_tol 时单帧即定案——近/中距的票本来就可信，
        远带票才是噪声来源，票里没有远带成分就没必要等第二个关键帧；
      * 远带 >q_mid：没有定案权。纯远场票的格降级——**近距**在同一格见过地面 ⇒ FREE，
        否则 ⇒ UNK（诚实降级，不伪造 free：见 nav_grid 的"unknown 永不当 free"）。

    ⚠️ ``base_occ`` 前置门不可省：``near``/``mid``/``solo`` 是**加分项**不是**定案项**，
    最终障碍 = ``base_occ & (near|mid|solo|near_only)``。少了 ``& base_occ`` 就变成
    "近带票单条即定罪"，绕过 min_pts / 3×3 / occ_ground_ratio 三道密度门
    （离线版原来正是这个错，044153 上多出 1229 个障碍格）。

    与离线那一版的一处收紧（**保留**）：降级判回 FREE 只认**近距**地面证据，不用中距。中距地面自己
    就是被抖出来的，拿它当"这格是地板"的证据，等于用噪声治噪声——实测会把只被一个关键帧
    看到的中距真墙判成 free（可走 ⇒ 规划直接穿墙）。近距地面才够格推翻一张障碍票。
    """
    if not cfg.q_tiers:
        z = np.zeros(base_occ.shape, bool)
        return base_occ, z, z
    c = cfg
    hi = c.min_pts - 0.5
    near = o_n > hi
    mid = (o_m > hi) & (o_mk >= c.q_mid_kf - 0.5) & (n_o >= c.occ_ground_ratio * n_g)
    # 单帧例外：票密集且不含远带成分 ⇒ 近/中距证据本身就够定案，不等第二个关键帧。
    far = np.maximum(n_o - o_n - o_m, 0.0)
    solo = (o_m > hi) & (n_o >= c.q_solo_pts) & (far <= c.q_far_tol * np.maximum(n_o, 1.0))
    # ``q_near_pts`` 把文档里那句"近带**故意不带**地面压制"真正接上。历史上它是死代码：
    # ``rasterize`` 的 base 规则先做了 (n_o > min_pts) & (n_o ≥ ratio·n_g)，而
    # ``occ = (base_occ > 0) & (...)`` 只能给已有障碍加分，救不回被地面压制杀掉的格。
    # 后果实测（research/tools/near_band_check.py，044153）：201 格票数是门槛 8 倍、99.5% 判成可走，
    # 而它们的形状（n_g 中位 130 / n_o 中位 26）正是文档点名要保护的细障碍——桌腿、栏杆、矮墙。
    # 0 = 关闭，此时 near_only 恒 False，**与改动前逐格相同**（见 tests 的 no-op 断言）。
    if c.q_near_pts > 0:
        near_pts = min(c.q_near_pts, c.min_pts) - 0.5
        near_only = (o_n > near_pts) & (n_o > near_pts)
    else:
        near_only = np.zeros_like(near)
    # base_occ > 0 而不是 base_occ：base_occ 是 uint8，& 出来的还是 uint8，而
    # (a) numpy 把 uint8 数组当**整数下标**不是布尔掩码——g[那个数组] 会去写第 0 行、第 1 行，
    #     一格都改不到还不报错；(b) uint8 上做 ~ 是按位取反（0→254），不是逻辑非。
    # 三个返回值一律真 bool，调用方拿它当掩码用才对。
    ok_rule = near | mid | solo | near_only
    occ = ((base_occ > 0) & ok_rule) | near_only
    rejected = (base_occ > 0) & ~ok_rule
    return occ, rejected & (g_n > 0.5), rejected


def assemble_labels(cfg: "MapperConfig", occ: np.ndarray, restored: np.ndarray,
                    rejected: np.ndarray, n_g: np.ndarray) -> np.ndarray:
    """复核后的 (障碍, 判回空地, 降级无近距证据) + 地面票 → **三态栅格**（``nav_grid`` 编码）。

    这是**唯一实现**：在线 ``rasterize`` 与离线 ``offline_fusion.classify`` 共用。
    抽出来的理由同上（见 ``label_cells``）：离线那一版只做了第 ④ 步，**漏了第 ⑦ 步**，
    044153 上 FREE 多出 7,106 格（占其 FREE 的 10.3%）。

    四步的顺序有讲究：
      ④ 有地面观测且非障碍 ⇒ FREE。**这一行是宽口径的**，它会顺手把降级格也填成 free；
      ⑤ ``restored``（远场票被否证、而近距在同一格见过地面）⇒ FREE（与④重复，语义自解释）；
      ⑥ 障碍 ⇒ OCC；
      ⑦ ``rejected & ~restored`` ⇒ 压回 UNK。**少了这一行，降级就等于清障，整个质量分层白做**——
        没有可信证据说它是地板，就不许当 free（``nav_grid`` 的红线"unknown 永不当 free"）。
    """
    g = np.full(occ.shape, UNK, np.uint8)
    g[(n_g > 0.5) & (occ == 0)] = FREE
    g[restored] = FREE
    g[occ == 1] = OCC
    g[rejected & ~restored] = UNK
    return g


def majority3(x: np.ndarray) -> np.ndarray:
    """3×3 多数（≥3 格）。``BORDER_CONSTANT``：默认的 reflect 会把图外沿的障碍格镜像回填，
    边缘一圈白送 3×3 支撑。在线与离线共用这一个，避免"两处各写一遍滤波边界"。"""
    return (cv2.filter2D(x.astype(np.uint8), -1, np.ones((3, 3), np.float32),
                         borderType=cv2.BORDER_CONSTANT) >= 3)


class KeyframeGridMapper:
    def __init__(self, cfg: MapperConfig | None = None) -> None:
        self.cfg = cfg or MapperConfig()
        self._pts: dict[int, np.ndarray] = {}       # 体素中心（关键帧 base 系，追踪米）
        self._cnt: dict[int, np.ndarray] = {}       # 每个体素里的原始点数
        self._pose: dict[int, np.ndarray] = {}
        # 与点云脏集分离：亚栅格回环和仅保留位姿的旧帧也要更新标注。
        self._world_poses: dict[int, tuple[float, float, float]] = {}
        self._world_dirty: dict[int, None] = {}
        self._world_invalid: set[int] = set()
        self._world_units: tuple[float, float] | None = None
        self._anchor_cache: tuple[int, float, frozenset[int], list[int], np.ndarray] | None = None
        self._osc: dict[int, float] = {}
        self._trail: dict[int, list[tuple[np.ndarray, np.ndarray, float | None]]] = {}
        self._trail_arr: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.cam_h = self.cfg.cam_h_default
        self._cam_h_at = 0            # 上次改 cam_h 时的关键帧数（_update_cam_h 的 len//8 限流用）
        # 缓存：_rot[k] = (R·p 的 xy, R·p 的 z = 相对关键帧的高度, 点数, 算它用的 R)；
        # 只改平移时高度不变，分类也不变。
        # _base[k] = 22 元组：(ix, iy, n_ground, n_obst, 算它用的 t_xy, cam_h, n_near, n_far, o_near,
        # o_mid, g_near_mid, o_mid_kf, 四高度带, 头顶矩 n/h/h2, 障碍带矩 h/h2, 重访替换否决格)——下标见 _ACC_SLOTS 与 :743。
        self._rot: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._base: dict[int, tuple[Any, ...]] = {}
        self._gcorr: dict[int, tuple[Any, float, np.ndarray | float, float]] = {}
        self._hist: dict[int, np.ndarray] = {}
        lo, hi = self.cfg.cam_h_band
        self._hist_sum = np.zeros(int(round((hi - lo) / 0.01)), np.int64)
        # 全局格计数累加器（[ix − lo_x, iy − lo_y]）。每个关键帧记下它当前加进去的 (base, 整格平移)，
        # 变了就先减旧的再加新的：新关键帧只算自己，回环只挪整格，不重投点。
        self._acc_g: np.ndarray | None = None
        self._acc_o: np.ndarray | None = None
        # 质量分层专用：障碍点按观测距离分带的票、近距地面证据、中距障碍的关键帧票数。
        # 与 _acc_g/_acc_o 同布局同记账（同样只在 (base, 整格平移) 变了时才动）。
        self._acc_on: np.ndarray | None = None      # 障碍点，观测距离 < q_near_m
        self._acc_om: np.ndarray | None = None      # 障碍点，q_near_m ≤ 距离 < q_mid_m
        self._acc_gn: np.ndarray | None = None      # 地面点，距离 < q_free_m（判回空地要的"这格是地板"证据）
        self._acc_omk: np.ndarray | None = None     # 有中距障碍票的关键帧数（本关键帧最多 +1）
        # 旁路显示累加器（near/far、b0..b3、sb_n/sb_h/sb_h2）延迟分配与惰性同步，
        # 通过同名属性按需追平，不在 rasterize 导航热路径上分配或散射。
        self._aux_arr: dict[str, np.ndarray | None] = {name: None for name in _AUX_NAME_TO_GROUP}
        # 障碍带（ground_tol, obst_top）内每格的 Σw·h / Σw·h²。给"这里有没有一张连贯的
        # 水平面"用（见 ``_near_plane`` 与 ``ray_near_exempt``）。**不是** n_o 的副本：n_o 会被
        # 看穿清零削掉，而这里要的恰恰是那些被清零之后**本该留住**的格。
        self._acc_ob_h: np.ndarray | None = None
        self._acc_ob_h2: np.ndarray | None = None
        self._acc_cliff: np.ndarray | None = None
        self._acc_lo = (0, 0)
        # 最近一次 rasterize 用的栅格↔累加器格偏移 (lx, ly)：栅格列 c ↔ 累加器 x = lx + c，
        # 栅格行 r ↔ 累加器 y = ly + (h-1-r)（栅格行 0 是最大 y）。离屏分析/工具要靠它把
        # 累加器里的分带票映射回栅格坐标，别在别处重推一遍 lo_i——推错一次整张分析就静默错位。
        self._grid_lo: tuple[int, int] | None = None
        self._last_grid: tuple[int, int] | None = None   # 上次 rasterize 的 (h, w)，供 band_grid 对齐
        self._acc_cam_h: float | None = None
        self._acc_ver: int = 0
        self._applied: dict[int, tuple[tuple, int, int]] = {}
        # 旁路显示组各自的同步水位（与 _applied 差分，只在消费方读取时惰性更新）。
        self._aux_applied: dict[str, dict[int, tuple[tuple, int, int]]] = {
            g: {} for g in _AUX_GROUPS
        }
        self._aux_ver: dict[str, int] = {g: -1 for g in _AUX_GROUPS}
        # 上次 rasterize 之后新增或换过位姿的关键帧；只有它们要重查缓存（1200 帧时逐帧查一遍要十几 ms）。
        self._dirty: set[int] = set()
        self._walked_cache: tuple[int, list[np.ndarray]] | None = None
        self._ver = 0                            # 关键帧/位姿/轨迹任一变了就 +1，walked() 按它缓存
        # 射线清除：[iz, iy − lo_y, ix − lo_x] 的打中/看穿关键帧数，与 _acc_* 同原点同大小。
        # _ray[k] = [算它用的 _rot 条目, t0, t0 下的格包围盒, 打中, 看穿, 编码布局, cam_h]：依赖朝向、
        # cam_h 与对应 _base[k] 的基准平移 t0；回环纯平移且 base 未重算时复用并按整格挪下标，
        # 朝向/cam_h 变更、_sync_acc 重建、_base[k] 重算（含 _repl_veto 弹出 _base[j]）或 drop_points 时失效。
        self._ray: dict[int, list] = {}
        self._ray_applied: dict[int, tuple[tuple, int, int]] = {}
        self._ray_hit: np.ndarray | None = None
        self._ray_mis: np.ndarray | None = None
        self.ray_cleared_cells = 0
        # 重访替换：关键帧时间戳（秒，add_keyframe 的 t_s；没给的帧不参与）、被作废的障碍体素（False = 作废）、
        # 已经拿去否决过旧帧的关键帧、_kf_base 顺手留下的障碍体素 (体素下标, ix, iy)（t0 下的格）。
        self._t: dict[int, float] = {}
        self._repl_keep: dict[int, np.ndarray] = {}
        self._repl_seen: set[int] = set()
        self._repl_vox: dict[int, tuple] = {}
        self.repl_dropped_vox = 0
        # GM-9：被跳过的非有限位姿计数、因超跨度/坐标上限未写入累加器的离群关键帧集合与计数。
        self._outlier_keys: set[int] = set()
        self.skipped_poses = 0
        self.skipped_outliers = 0

    def __len__(self) -> int:
        return len(self._pts)

    def _get_aux(self, name: str) -> np.ndarray | None:
        grp = _AUX_NAME_TO_GROUP[name]
        if grp != "coverage" and not self.cfg.hi_bands:
            return self._aux_arr[name]
        if self._acc_g is not None and (self._aux_arr[name] is None or self._aux_ver[grp] != self._acc_ver):
            self._sync_aux(grp)
        return self._aux_arr[name]

    def _set_aux(self, name: str, val: np.ndarray | None) -> None:
        self._aux_arr[name] = val

    _acc_near = property(lambda self: self._get_aux("_acc_near"), lambda self, v: self._set_aux("_acc_near", v))
    _acc_far = property(lambda self: self._get_aux("_acc_far"), lambda self, v: self._set_aux("_acc_far", v))
    _acc_b0 = property(lambda self: self._get_aux("_acc_b0"), lambda self, v: self._set_aux("_acc_b0", v))
    _acc_b1 = property(lambda self: self._get_aux("_acc_b1"), lambda self, v: self._set_aux("_acc_b1", v))
    _acc_b2 = property(lambda self: self._get_aux("_acc_b2"), lambda self, v: self._set_aux("_acc_b2", v))
    _acc_b3 = property(lambda self: self._get_aux("_acc_b3"), lambda self, v: self._set_aux("_acc_b3", v))
    _acc_sb_n = property(lambda self: self._get_aux("_acc_sb_n"), lambda self, v: self._set_aux("_acc_sb_n", v))
    _acc_sb_h = property(lambda self: self._get_aux("_acc_sb_h"), lambda self, v: self._set_aux("_acc_sb_h", v))
    _acc_sb_h2 = property(lambda self: self._get_aux("_acc_sb_h2"), lambda self, v: self._set_aux("_acc_sb_h2", v))

    def _acc_box(self) -> tuple[int, int, int, int] | None:
        if self._acc_g is None:
            return None
        (x0, y0), (H, W) = self._acc_lo, self._acc_g.shape
        return (x0, y0, x0 + W, y0 + H)

    def _pose_usable(self, k: int) -> bool:
        T = self._pose.get(k)
        return T is not None and bool(np.all(np.isfinite(T))) and _pose_xy_ok(T[:2, 3], self.cfg.res_m)

    def _pose_far_from_box(self, k: int, box: tuple[int, int, int, int]) -> bool:
        """保守判定：仅当 k 旋转后没有任何点可能落入 ``box`` 的栅格跨度上限内时返回 True。"""
        T = self._pose[k]
        tx, ty = float(T[0, 3]), float(T[1, 3])
        res = self.cfg.res_m
        x0, y0, x1, y1 = box
        limit = (_MAX_GRID_SIDE + _ACC_MARGIN) * res
        # 快速充分条件：只要位姿中心还落在 box 外扩 limit 的范围内，无论正的非负 reach
        # 多大都不可能让 dx/dy 超过 limit（dx 取 0 与两项的最大；tx 在区间内时两项均 ≤ limit）。
        # 正常地图几乎全部走这里，省去对每帧点云求 abs().max() 与旋转矩阵 max()。
        if (x0 * res - limit <= tx <= x1 * res + limit
                and y0 * res - limit <= ty <= y1 * res + limit):
            return False
        pts = self._pts.get(k)
        if pts is not None and len(pts):
            with np.errstate(over="ignore", invalid="ignore"):
                reach = 3.0 * float(np.abs(pts).max()) * float(np.abs(T[:3, :3]).max())
            if not math.isfinite(reach):
                return False
        else:
            reach = 0.0
        dx = max(0.0, x0 * res - (tx + reach), (tx - reach) - x1 * res)
        dy = max(0.0, y0 * res - (ty + reach), (ty - reach) - y1 * res)
        return dx > limit or dy > limit

    @staticmethod
    def _xy_near_box(x: float, y: float, box: tuple[int, int, int, int], res: float) -> bool:
        x0, y0, x1, y1 = box
        return _xy_span_ok(min(x, x0 * res), min(y, y0 * res),
                           max(x, x1 * res), max(y, y1 * res), res)

    def _empty_base(self, t: np.ndarray) -> tuple[Any, ...]:
        return (
            _EMPTY_I32, _EMPTY_I32,
            _EMPTY_S_I32, _EMPTY_S_I32,
            t, self.cam_h,
            _EMPTY_S_I32, _EMPTY_S_I32,
            _EMPTY_S_I32, _EMPTY_S_I32, _EMPTY_S_I32, _EMPTY_S_UNIT,
            _EMPTY_S_I32, _EMPTY_S_I32, _EMPTY_S_I32, _EMPTY_S_I32,
            _EMPTY_S_I32, _EMPTY_S_F64, _EMPTY_S_F64,
            _EMPTY_S_F64, _EMPTY_S_F64,
            _EMPTY_RV, _EMPTY_S_I32,
        )

    def add_keyframe(self, node_id: int, points_base: np.ndarray, pose_map_base: np.ndarray,
                     osc_dist_m: float | None = None, t_s: float | None = None) -> None:
        """``osc_dist_m``：该关键帧时刻的 OSC 累计路程（世界米）；给了才能门控走过的走廊。
        ``t_s``：关键帧时刻（秒，任意原点）；``repl_clear`` 只对给了时间的关键帧生效。"""
        k = int(node_id)
        if k in self._pts:
            # 与 LoopCloser.add_keyframe 同口径的廉价防御：重复 id 会静默覆盖点云与位姿。
            # drop_points(k) 之后再 add_keyframe(k) 不算重复（点云已摘掉），refresh 走的正是这条路。
            raise ValueError("关键帧 id 必须递增")
        T = np.array(pose_map_base, np.float64).reshape(4, 4)
        if not bool(np.all(np.isfinite(T))):
            self.skipped_poses += 1
            return
        raw = np.asarray(points_base)
        if raw.dtype == np.float32:
            p = raw.reshape(-1, 3)
        else:
            raw = raw.reshape(-1, 3)
            if np.issubdtype(raw.dtype, np.floating):
                fmax = np.finfo(np.float32).max
                ok = np.all(np.isfinite(raw) & (np.abs(raw) <= fmax), axis=1)
                if not bool(ok.all()):
                    raw = raw[ok]
            p = raw.astype(np.float32, copy=False)
        finite = np.all(np.isfinite(p), axis=1)
        if not bool(finite.all()):
            p = p[finite]
        p = p[np.hypot(p[:, 0], p[:, 1]) <= self.cfg.range_m]
        self._pts[k], self._cnt[k] = _voxelize(p, self.cfg.vox_xy_m, self.cfg.vox_z_m)
        self._pose[k] = T
        self._world_dirty[k] = None
        self._outlier_keys.discard(k)
        self._drop_cache(k)
        self._dirty.add(k)
        self._ver += 1
        if osc_dist_m is not None:
            self._osc[k] = float(osc_dist_m)
        if t_s is not None:
            self._t[k] = float(t_s)

    def drop_points(self, node_id: int) -> None:
        """去掉关键帧的点云贡献，保留位姿、OSC 路程和挂在它上面的轨迹：目标锚点照样能 resolve，
        走过的折线不变。用于原地不动时新帧替换上一帧（同一视角重复叠加只会放大深度噪声）。"""
        k = int(node_id)
        if self._pts.pop(k, None) is None:
            return
        self._cnt.pop(k, None)
        self._t.pop(k, None)
        self._repl_keep.pop(k, None)
        self._repl_seen.discard(k)
        # 把 cam_h 限流计数器夹回当前规模。背景（核查 issue #3-5 时实测澄清）：
        #   * 在线路径（nav_online.py:920-927）总是先 add_keyframe(k) 再 drop_points(k-1)，
        #     len(_pts) 单调不减，_cam_h_at <= len(_pts) 恒成立 ⇒ **线上不可达**，这里是 no-op；
        #   * 离线回放（research/tools/q_tier_ab.py:87-92）是「先摘 k-1、可能再摘 k、最后加 k」，
        #     len 反而会下降，此时 _cam_h_at 会越过 len(_pts)；
        #   * 越过之后的后果与外界报告**相反**：d = len - _cam_h_at 为负 ⇒ 恒 < 阈值 ⇒
        #     走 :478 的 return，cam_h **冻结不再更新**，而不是"更频繁地重算"。冻结会一直
        #     持续到 len 重新爬回 _cam_h_at + len//8，比设计值多等 (_cam_h_at - len) 帧。
        # 夹回之后等待帧数恢复成设计值。不改变 cam_h 的最终取值，只改变到达它的时机。
        self._cam_h_at = min(self._cam_h_at, len(self._pts))
        self._drop_cache(k)
        self._dirty.discard(k)
        self._ver += 1

    def _drop_cache(self, k: int) -> None:
        self._rot.pop(k, None)
        self._base.pop(k, None)
        self._gcorr.pop(k, None)
        self._ray.pop(k, None)
        self._repl_vox.pop(k, None)
        h = self._hist.pop(k, None)
        if h is not None:
            self._hist_sum -= h

    def _rotated(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        R = self._pose[k][:3, :3]
        c = self._rot.get(k)
        if c is not None and (c[3] is R or np.array_equal(c[3], R)):
            return c
        self._drop_cache(k)
        with np.errstate(over="ignore", invalid="ignore"):
            q = self._pts[k] @ R.T.astype(np.float32)
        c = (q[:, :2].copy(), q[:, 2].copy(), self._cnt[k], R.copy())
        self._rot[k] = c
        lo, hi = self.cfg.cam_h_band
        band = (c[1] < -lo) & (c[1] > -hi)
        finite = np.all(np.isfinite(q), axis=1) & np.isfinite(c[2])
        if not bool(finite.all()):
            band &= finite
        b = np.clip(((-c[1][band] - lo) / 0.01).astype(np.int64), 0, len(self._hist_sum) - 1)
        h = np.bincount(b, c[2][band], minlength=len(self._hist_sum)).astype(np.int64)
        self._hist[k] = h
        self._hist_sum += h
        return c

    def _update_cam_h(self) -> None:
        """按全带内点云的加权中位更新 ``cam_h``。有滞回 + 限流，见 ``MapperConfig`` 里的说明。"""
        tot = int(self._hist_sum.sum())
        if tot < 200:
            return
        # 先平滑再取中位：`_ground_offset` 用的就是同一套 ±2 桶平滑，这里保持一致。
        # 不平滑的话加权中位会在直方图相邻两桶之间跳，滞回带再窄也压不住。
        # 分位必须用**平滑后**自己的总量：5 桶卷积把总和放大了约 5 倍，拿原始 tot/2 去搜
        # 等于在采 10% 分位，中位会一路往下漂（踩过：1.756 → 1.465，还顺带改坏了地面判定）。
        sm = np.convolve(self._hist_sum.astype(np.float64), np.ones(5), "same")
        cw = np.cumsum(sm)
        if cw[-1] <= 0.0:
            return
        est = self.cfg.cam_h_band[0] + (int(np.searchsorted(cw, cw[-1] / 2.0)) + 0.5) * 0.01
        c = self.cfg
        if abs(est - self.cam_h) <= c.cam_h_hyst_m:
            return
        # ⚠️ 冻结边界：**超过 cam_h_freeze_n 帧之后不再更新 cam_h**。
        #
        # 为什么必须硬冻结（2026-10-26 实机）：cam_h 一变就要把**所有**关键帧重投一遍，
        # 单帧代价随关键帧数线性涨 —— 610 帧规模实测 **29.5 s**（面板「建图耗时 29551 ms」），
        # 期间建图线程被堵死、导航停摆。
        #
        # 原来的 1/8 限流（「距上次变更至少过了当前规模的 1/8」）只把**次数**压到 O(log N)，
        # 挡不住**单次**代价：610 帧时每 76 帧仍会撞上一次 30 s。而且 cam_h 的唯一消费者是
        # 地面判定（ground_tol 就有 0.30 m），中后期再纠那 1~2 cm 没有收益。
        #
        # 标定窗口取前 120 帧：低头的关键帧基本都在这段里，cam_h 已经收敛；之后冻结。
        # 想重新标定就新开一个会话（mapper 随之新建）。
        if len(self._pts) > c.cam_h_freeze_n:
            return
        # 窗口内仍按 1/8 限流：早期（几帧）几乎立刻就能跟上正确值，避免每帧都重算。
        # max(0, ...)：drop_points 已把 _cam_h_at 夹回当前规模，这里再加一层防御。
        # 注意方向：d 为负时是**不更新**（冻结 cam_h），不是"放行重算"——别照着
        # "负值 ⇒ 限流失效"的直觉改这里。
        if len(self._pts) - max(0, self._cam_h_at) < max(1, len(self._pts) // 8):
            return
        self.cam_h = est
        self._cam_h_at = len(self._pts)

    def _get_ground_model(self, k: int, rot: tuple[Any, ...], h: np.ndarray) -> tuple[np.ndarray | float, float]:
        """缓存同一 (rot, cam_h) 的地面拟合结果，避免 _kf_base 与 _kf_ray 各跑一次加权最小二乘。"""
        hit = self._gcorr.get(k)
        if hit is not None and hit[0] is rot and hit[1] == self.cam_h:
            return hit[2], hit[3]
        c = self.cfg
        rxy, _rel, cnt, _R = rot
        corr, under = _ground_model(h, cnt, rxy, c.ground_offset_max_m, c.ground_offset_min_range_m,
                                    c.ground_plane_max_deg, c.ground_plane_band_m)
        self._gcorr[k] = (rot, self.cam_h, corr, under)
        return corr, under

    def _kf_base(self, k: int) -> tuple[np.ndarray, ...]:
        """关键帧 k 在"算它那一刻的平移 t0"下的格计数
        (ix, iy, n_ground, n_obst, t0, cam_h, n_near, n_far, o_near, o_mid, g_near_mid, o_mid_kf,
         b_below, b_lo, b_mid, b_hi, s_n, s_h, s_h2)。

        朝向或 cam_h 变了才重算；只有平移变了就按整格平移复用（见 ``_shift``）。
        n_near/n_far：近/远看（观测距离 ≤ cov_near_m）的点数，与 n_ground/n_obst 同格同权重，纯显示用。
        o_near/o_mid/g_near_mid/o_mid_kf：质量分层的票——障碍点按观测距离落带、近中距地面证据、
        以及"有多少个关键帧给这个格投过中距障碍票"（每帧最多 +1，减帧精确回退）。
        b_*：高度分带的点计数（旁路，见 ``MapperConfig.hi_bands``）；s_n/s_h/s_h2 是头顶
        ``obst_top_m`` 之上的三个可加矩（见 ``surface_counts``）。**注意** ``n_ground``/
        ``n_obst``/``n_near``/``n_far`` 的口径完全没变——分带与矩只是把原本被丢掉的高度捡回来。"""
        c = self.cfg
        cached = self._base.get(k)
        if cached is not None and cached[5] == self.cam_h:
            return cached
        # _base[k] 重算会采用当前平移 t 与 cam_h，同步失效 _ray[k] 避免 t0/cam_h 失同步。
        self._ray.pop(k, None)
        t = self._pose[k][:2, 3].copy()
        if not (_pose_xy_ok(t, c.res_m) and math.isfinite(self.cam_h)):
            return self._empty_base(t)
        rot = self._rot[k]
        rxy, rel, cnt, _R = rot
        with np.errstate(over="ignore", invalid="ignore"):
            h = rel + np.float32(self.cam_h)
            corr, _under = self._get_ground_model(k, rot, h)
            h = h - np.float32(corr)
        g = np.abs(h) <= c.ground_tol_m
        o_all = (h > c.ground_tol_m) & (h < c.obst_top_m)
        # 重访替换作废的体素只去掉障碍票；sel 仍按未作废的口径取，没有作废时与改动前逐格相同。
        keep = self._repl_keep.get(k) if c.repl_clear else None
        o = o_all if keep is None else o_all & keep
        # 高度分带：把地面层判据之外的高度捡回来（-1 = 不属于任何带）。
        if c.hi_bands:
            hb = np.full(len(h), -1, np.int8)
            hb[h <= -c.ground_tol_m] = 0
            hb[h >= c.obst_top_m] = 1
            hb[h >= c.hi_band_m] = 2
            hb[h >= c.hi_band_top_m] = 3
        else:
            hb = np.full(len(h), -2, np.int8)
        sel = g | o_all | (hb >= 0)
        finite = np.isfinite(rxy[:, 0]) & np.isfinite(rxy[:, 1]) & np.isfinite(h) & np.isfinite(cnt)
        if not bool(finite.all()):
            sel &= finite
        if not sel.any():
            out = self._empty_base(t)
            if c.repl_clear:
                z = out[0]
                self._repl_vox[k] = (z, z, z, t, self.cam_h)
            self._base[k] = out
            return out
        with np.errstate(over="ignore", invalid="ignore"):
            xy = rxy[sel].astype(np.float64) + t
        if not bool(np.all(np.isfinite(xy))):
            return self._empty_base(t)
        if not _xy_span_ok(float(xy[:, 0].min()), float(xy[:, 1].min()),
                           float(xy[:, 0].max()), float(xy[:, 1].max()), c.res_m):
            return self._empty_base(t)
        ix = np.floor(xy[:, 0] / c.res_m).astype(np.int64)
        iy = np.floor(xy[:, 1] / c.res_m).astype(np.int64)
        # 关键帧只覆盖 range_m 半径的小方块：在局部稠密方块里 bincount 去重，比 np.unique（排序）快一个量级。
        x0, y0 = int(ix.min()), int(iy.min())
        bx = int(ix.max()) - x0 + 1
        bw = int(iy.max()) - y0 + 1
        if not _grid_shape_ok(bx, bw):
            return self._empty_base(t)
        flat = (ix - x0) * bw + (iy - y0)
        size = bx * bw
        w = cnt[sel]
        sg, so, shb = g[sel], o[sel], hb[sel]
        hh = h[sel].astype(np.float64)

        def _sparse_count(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if not mask.any():
                return _EMPTY_S_I32
            c_arr = np.bincount(flat[mask], w[mask])
            idx = np.flatnonzero(c_arr)
            if not idx.size:
                return _EMPTY_S_I32
            return (
                (idx // bw + x0).astype(np.int32),
                (idx % bw + y0).astype(np.int32),
                c_arr[idx].astype(np.int32),
            )

        # 按槽仅对非零掩码做 bincount 并稀疏存储，避免 75%–98% 零项在每次回环中被反复扫描与常驻内存。
        ng_s = _sparse_count(sg)
        no_s = _sparse_count(so)
        r = np.hypot(rxy[sel, 0], rxy[sel, 1])
        if c.repl_clear:
            # 本帧的否决格：近距（≤ repl_r_m）见过地面、且本帧（未作废口径）在该格没有障碍点。
            gr_mask = sg & (r <= c.repl_r_m)
            oa_sel = o_all[sel]
            gr = np.bincount(flat[gr_mask], w[gr_mask], minlength=size) if gr_mask.any() else np.zeros(size)
            na = np.bincount(flat[oa_sel], w[oa_sel], minlength=size) if oa_sel.any() else np.zeros(size)
            rv_idx = np.flatnonzero((gr > 0) & (na == 0))
            rv_s = (
                ((rv_idx // bw + x0).astype(np.int32), (rv_idx % bw + y0).astype(np.int32))
                if rv_idx.size else _EMPTY_RV
            )
            # 自带 t0/cam_h：否决后就地删掉命中项，不必为取下标重算整个 base。
            self._repl_vox[k] = (np.flatnonzero(sel)[so], ix[so], iy[so], t, self.cam_h)
        else:
            rv_s = _EMPTY_RV
        go = sg | so
        near = r <= c.cov_near_m
        nn_s = _sparse_count(go & near)
        nf_s = _sparse_count(go & ~near)
        if c.q_tiers:
            bn = r < c.q_near_m
            bm = ~bn & (r < c.q_mid_m)
            on_s = _sparse_count(so & bn)
            om_s = _sparse_count(so & bm)
            gn_s = _sparse_count(sg & (r < c.q_free_m))
            # omk 与 om 支撑集完全一致且格权恒为 1，直接共享坐标、零额外存储。
            omk_s = (om_s[0], om_s[1], None) if len(om_s[0]) else _EMPTY_S_UNIT
        else:
            on_s = om_s = gn_s = _EMPTY_S_I32
            omk_s = _EMPTY_S_UNIT
        if c.hi_bands:
            bands_s = tuple(_sparse_count(shb == b) for b in range(4))
            shb_hi = shb >= 1
            if shb_hi.any():
                f_hi = flat[shb_hi]
                w_hi = w[shb_hi]
                h_hi = hh[shb_hi]
                c_sbn = np.bincount(f_hi, w_hi)
                idx_sb = np.flatnonzero(c_sbn)
                if idx_sb.size:
                    sb_ix = (idx_sb // bw + x0).astype(np.int32)
                    sb_iy = (idx_sb % bw + y0).astype(np.int32)
                    sbn_s = (sb_ix, sb_iy, c_sbn[idx_sb].astype(np.int32))
                    wh = w_hi * h_hi
                    sbh_s = (sb_ix, sb_iy, np.bincount(f_hi, wh)[idx_sb])
                    sbh2_s = (sb_ix, sb_iy, np.bincount(f_hi, wh * h_hi)[idx_sb])
                else:
                    sbn_s = _EMPTY_S_I32
                    sbh_s = sbh2_s = _EMPTY_S_F64
            else:
                sbn_s = _EMPTY_S_I32
                sbh_s = sbh2_s = _EMPTY_S_F64
            cliff_s = _sparse_count(hh <= -c.cliff_drop_m)
        else:
            bands_s = (_EMPTY_S_I32, _EMPTY_S_I32, _EMPTY_S_I32, _EMPTY_S_I32)
            sbn_s = cliff_s = _EMPTY_S_I32
            sbh_s = sbh2_s = _EMPTY_S_F64
        if c.ray_near_exempt and so.any():
            f_ob = flat[so]
            w_ob = w[so]
            h_ob = hh[so]
            wh_ob = w_ob * h_ob
            c_obh = np.bincount(f_ob, wh_ob)
            c_obh2 = np.bincount(f_ob, wh_ob * h_ob)
            idx_ob = np.flatnonzero((c_obh != 0) | (c_obh2 != 0))
            if idx_ob.size:
                ob_ix = (idx_ob // bw + x0).astype(np.int32)
                ob_iy = (idx_ob % bw + y0).astype(np.int32)
                obh_s = (ob_ix, ob_iy, c_obh[idx_ob])
                obh2_s = (ob_ix, ob_iy, c_obh2[idx_ob])
            else:
                obh_s = obh2_s = _EMPTY_S_F64
        else:
            obh_s = obh2_s = _EMPTY_S_F64

        # 汇总与旧 nz 并集一致的紧凑格包围盒（仅存 2 个端值，_sync_acc 包围盒查询 O(1)）。
        kxmin = kymin = 1 << 30
        kxmax = kymax = -(1 << 30)
        any_cell = False
        for sp in (ng_s, no_s, bands_s[0], bands_s[1], bands_s[2], bands_s[3], sbn_s, cliff_s):
            sx_a, sy_a = sp[0], sp[1]
            if len(sx_a):
                any_cell = True
                x_lo, x_hi = int(sx_a[0]), int(sx_a[-1])  # idx 按 (ix*bw + iy) 升序，首尾即 ix 最小/最大
                if x_lo < kxmin:
                    kxmin = x_lo
                if x_hi > kxmax:
                    kxmax = x_hi
                y_lo, y_hi = int(sy_a.min()), int(sy_a.max())
                if y_lo < kymin:
                    kymin = y_lo
                if y_hi > kymax:
                    kymax = y_hi
        if any_cell:
            bx_lim = np.array([kxmin, kxmax], np.int32)
            by_lim = np.array([kymin, kymax], np.int32)
        else:
            bx_lim = by_lim = _EMPTY_I32
        out = (bx_lim, by_lim, ng_s, no_s, t, self.cam_h, nn_s, nf_s,
               on_s, om_s, gn_s, omk_s,
               bands_s[0], bands_s[1], bands_s[2], bands_s[3],
               sbn_s, sbh_s, sbh2_s,
               obh_s, obh2_s, rv_s, cliff_s)
        self._base[k] = out
        if not c.ray_clear:
            self._gcorr.pop(k, None)
        return out

    def _shift(self, k: int, base: tuple) -> tuple[int, int]:
        """当前平移相对 base 的 t0 挪了多少整格。整格平移与逐点重投最多差一格，而逐点重投本身
        也要量化到格；回环（853 帧全体平移）从逐帧重投 ~1 s 变成只挪下标。"""
        d = (self._pose[k][:2, 3] - base[4]) / self.cfg.res_m
        return int(round(float(d[0]))), int(round(float(d[1])))

    def _anchor_ref(
        self,
        usable: list[int],
        cur_box: tuple[int, int, int, int] | None,
        prev_center: tuple[float, float] | None,
    ) -> tuple[float, float]:
        if cur_box is not None:
            x0, y0, x1, y1 = cur_box
            return ((x0 + 0.5 * (x1 - x0)) * self.cfg.res_m, (y0 + 0.5 * (y1 - y0)) * self.cfg.res_m)
        if prev_center is not None:
            return prev_center
        if len(usable) >= 3:
            xs = [float(self._pose[k][0, 3]) for k in usable]
            ys = [float(self._pose[k][1, 3]) for k in usable]
            return (float(np.median(xs)), float(np.median(ys)))
        return (0.0, 0.0)

    def _plan_sync_acc_bounded(
        self,
        keys: set[int],
        cur_box: tuple[int, int, int, int] | None,
        prev_center: tuple[float, float] | None,
    ) -> tuple[list[tuple[tuple, int, int, float]], tuple[int, int, int, int] | None]:
        res = self.cfg.res_m
        usable: list[int] = []
        rejected: set[int] = set()
        for k in keys:
            if k not in self._pts:
                continue
            if not self._pose_usable(k):
                rejected.add(k)
            else:
                usable.append(k)
        if usable:
            ref = self._anchor_ref(usable, cur_box, prev_center)
            usable.sort(key=lambda k: (
                math.hypot(float(self._pose[k][0, 3]) - ref[0], float(self._pose[k][1, 3]) - ref[1]),
                k,
            ))
        raw_box: tuple[int, int, int, int] | None = None
        accepted: dict[int, tuple[tuple, int, int]] = {}
        for k in usable:
            eff_box = cur_box if raw_box is None else _grow_box(cur_box, *raw_box)
            if eff_box is not None and self._pose_far_from_box(k, eff_box):
                rejected.add(k)
                continue
            if k not in self._rot:
                self._rotated(k)
            base = self._kf_base(k)
            sx, sy = self._shift(k, base)
            if not len(base[0]):
                if eff_box is not None and not self._xy_near_box(
                    float(self._pose[k][0, 3]), float(self._pose[k][1, 3]), eff_box, res
                ):
                    rejected.add(k)
                else:
                    accepted[k] = (base, sx, sy)
                continue
            kxmin = int(base[0].min()) + sx
            kymin = int(base[1].min()) + sy
            kxmax = int(base[0].max()) + sx
            kymax = int(base[1].max()) + sy
            cand_raw = (kxmin, kymin, kxmax, kymax) if raw_box is None else (
                min(raw_box[0], kxmin), min(raw_box[1], kymin),
                max(raw_box[2], kxmax), max(raw_box[3], kymax),
            )
            if _grow_box(cur_box, *cand_raw) is None:
                rejected.add(k)
            else:
                raw_box = cand_raw
                accepted[k] = (base, sx, sy)
        work: list[tuple[tuple, int, int, float]] = []
        add_box: tuple[int, int, int, int] | None = None
        for k in sorted(accepted):
            base, sx, sy = accepted[k]
            prev = self._applied.get(k)
            self._outlier_keys.discard(k)
            if prev is not None and prev[0] is base and prev[1] == sx and prev[2] == sy:
                continue
            if prev is not None and len(prev[0][0]):
                work.append((*prev, -1.0))
            if len(base[0]):
                work.append((base, sx, sy, 1.0))
                kxmin = int(base[0].min()) + sx
                kymin = int(base[1].min()) + sy
                kxmax = int(base[0].max()) + sx
                kymax = int(base[1].max()) + sy
                add_box = (kxmin, kymin, kxmax, kymax) if add_box is None else (
                    min(add_box[0], kxmin), min(add_box[1], kymin),
                    max(add_box[2], kxmax), max(add_box[3], kymax),
                )
            self._applied[k] = (base, sx, sy)
        for k in sorted(rejected):
            prev = self._applied.pop(k, None)
            if prev is not None and len(prev[0][0]):
                work.append((*prev, -1.0))
            self._drop_cache(k)
            self._outlier_keys.add(k)
            self.skipped_outliers += 1
        for k in [k for k in self._applied if k not in self._pts]:
            prev = self._applied.pop(k)
            if len(prev[0][0]):
                work.append((*prev, -1.0))
        return work, add_box

    def _sync_acc(self, keys: set[int]) -> set[int]:
        """全局累加器只处理 (base, 整格平移) 变了的关键帧：旧贡献负权、新贡献正权，一次 bincount。
        ``keys``：要重查的关键帧；cam_h 变了会清空重建，此时改查全部。返回实际查过的集合（射线同用）。"""
        prev_outliers = set(self._outlier_keys)
        prev_center: tuple[float, float] | None = None
        if self._acc_cam_h != self.cam_h:
            # ⚠️ cam_h 一变，**所有**关键帧的高度判据都失效（地面/障碍的分界跟着动），
            # 必须全量重投。610 帧规模下这一遍实测 ~30 s（2026-10-26 实机：面板「建图耗时
            # 29551 ms」）。根治办法是让 cam_h **别在中后期再变**，见 _update_cam_h；
            # 这里保持一次性重投（试过分批搬，实测更慢：每批都有与图面积成正比的固定
            # 开销，4 批 20.0 s vs 1 批 16.7 s）。
            if self._acc_g is not None:
                (ax0, ay0), (aH, aW) = self._acc_lo, self._acc_g.shape
                prev_center = ((ax0 + 0.5 * aW) * self.cfg.res_m, (ay0 + 0.5 * aH) * self.cfg.res_m)
            for name in _NAV_ACC_NAMES:
                setattr(self, name, None)
            for name in _AUX_NAME_TO_GROUP:
                self._aux_arr[name] = None
            self._ray_hit = self._ray_mis = None
            self._applied.clear()
            for grp, aux_app in self._aux_applied.items():
                aux_app.clear()
                self._aux_ver[grp] = -1
            self._acc_ver += 1
            self._ray_applied.clear()
            self._ray.clear()
            self._outlier_keys.clear()
            self._acc_cam_h = self.cam_h
            keys = set(self._pts)
        res = self.cfg.res_m
        cur_box = self._acc_box()
        fast = True
        t_lo_x = t_lo_y = math.inf
        t_hi_x = t_hi_y = -math.inf
        for k in keys:
            if k not in self._pts or k not in self._rot or not self._pose_usable(k):
                fast = False
                break
            tx, ty = float(self._pose[k][0, 3]), float(self._pose[k][1, 3])
            if tx < t_lo_x:
                t_lo_x = tx
            if tx > t_hi_x:
                t_hi_x = tx
            if ty < t_lo_y:
                t_lo_y = ty
            if ty > t_hi_y:
                t_hi_y = ty
        if fast and keys and not _xy_span_ok(t_lo_x, t_lo_y, t_hi_x, t_hi_y, res):
            fast = False
        if fast and keys and cur_box is not None:
            bx0, by0, bx1, by1 = cur_box
            if not _xy_span_ok(min(t_lo_x, bx0 * res), min(t_lo_y, by0 * res),
                               max(t_hi_x, bx1 * res), max(t_hi_y, by1 * res), res):
                fast = False
        work: list[tuple[tuple, int, int, float]] = []
        add_box: tuple[int, int, int, int] | None = None
        if fast:
            pending: list[tuple[int, tuple, int, int]] = []
            for k in keys:
                base = self._kf_base(k)
                sx, sy = self._shift(k, base)
                prev = self._applied.get(k)
                if prev is not None and prev[0] is base and prev[1] == sx and prev[2] == sy:
                    self._outlier_keys.discard(k)
                    continue
                if prev is not None and len(prev[0][0]):
                    work.append((*prev, -1.0))
                if len(base[0]):
                    work.append((base, sx, sy, 1.0))
                    kxmin = int(base[0].min()) + sx
                    kymin = int(base[1].min()) + sy
                    kxmax = int(base[0].max()) + sx
                    kymax = int(base[1].max()) + sy
                    add_box = (kxmin, kymin, kxmax, kymax) if add_box is None else (
                        min(add_box[0], kxmin), min(add_box[1], kymin),
                        max(add_box[2], kxmax), max(add_box[3], kymax),
                    )
                pending.append((k, base, sx, sy))
            if add_box is not None and _grow_box(cur_box, *add_box) is None:
                fast = False
                work.clear()
                add_box = None
            if fast:
                for k, base, sx, sy in pending:
                    self._applied[k] = (base, sx, sy)
                    self._outlier_keys.discard(k)
                for k in [k for k in self._applied if k not in self._pts]:
                    prev = self._applied.pop(k)
                    if len(prev[0][0]):
                        work.append((*prev, -1.0))
        if not fast:
            work, add_box = self._plan_sync_acc_bounded(keys, cur_box, prev_center)
        if self._outlier_keys != prev_outliers:
            self._walked_cache = None
        if not work:
            return keys
        if add_box is not None and not self._grow_acc(*add_box):
            return keys
        self._acc_ver += 1
        cfg = self.cfg
        active_slots = tuple(
            (slot, name) for slot, name in _NAV_ACC_SLOTS
            if (cfg.q_tiers or slot not in (8, 9, 10, 11))
            and (cfg.hi_bands or slot != 22)
            and (cfg.ray_near_exempt or slot not in (19, 20))
        )
        if fast and len(work) > len(self._applied):
            # 超过半数关键帧整格挪动（大回环）：仅清零并单遍重建导航槽；旁路显示槽各自惰性同步。
            for _slot, name in active_slots:
                getattr(self, name)[...] = 0.0
            work = [(*v, 1.0) for v in self._applied.values() if len(v[0][0])]
            if not work:
                return keys
        for slot, name in active_slots:
            self._scatter_slot(getattr(self, name), slot, work)
        return keys

    def _scatter_slot(self, acc: np.ndarray, slot: int, work: list[tuple[tuple, int, int, float]]) -> None:
        """按槽稀疏散射（由必选 Rust 原地散射内核释放 GIL 执行）。"""
        vkind = _SLOT_VAL_KIND[slot]
        ix_list: list[np.ndarray] = []
        iy_list: list[np.ndarray] = []
        val_list: list[np.ndarray] = []
        sx_list: list[int] = []
        sy_list: list[int] = []
        signs: list[float] = []
        for b, sx, sy, sg in work:
            s_ix, s_iy, s_val = b[slot]
            if len(s_ix):
                ix_list.append(s_ix)
                iy_list.append(s_iy)
                if vkind != 0:
                    val_list.append(s_val)
                sx_list.append(sx)
                sy_list.append(sy)
                signs.append(sg)
        if not ix_list:
            return
        x0, y0 = self._acc_lo
        nav_native.scatter_acc(
            acc, x0, y0, ix_list, iy_list, val_list if vkind != 0 else None,
            sx_list, sy_list, signs, vkind,
        )

    def _sync_aux(self, group: str) -> None:
        """按需将旁路显示组（coverage/bands/surface/surface_h2）追平到当前 ``_applied`` 状态。"""
        if self._acc_g is None:
            return
        slots = _AUX_GROUPS[group]
        shape = self._acc_g.shape
        fresh = False
        for _slot, name in slots:
            if self._aux_arr[name] is None:
                self._aux_arr[name] = np.zeros(shape)
                fresh = True
        if not fresh and self._aux_ver[group] == self._acc_ver:
            return
        aux_app = self._aux_applied[group]
        work: list[tuple[tuple, int, int, float]] = []
        for k, cur in self._applied.items():
            prev = aux_app.get(k)
            if prev is not None and prev[0] is cur[0] and prev[1] == cur[1] and prev[2] == cur[2]:
                continue
            if prev is not None and len(prev[0][0]):
                work.append((*prev, -1.0))
            if len(cur[0][0]):
                work.append((*cur, 1.0))
            aux_app[k] = cur
        for k in [k for k in aux_app if k not in self._applied]:
            prev = aux_app.pop(k)
            if len(prev[0][0]):
                work.append((*prev, -1.0))
        self._aux_ver[group] = self._acc_ver
        if not work:
            return
        if len(work) > len(self._applied):
            for _slot, name in slots:
                self._aux_arr[name][...] = 0.0  # type: ignore[index]
            work = [(*v, 1.0) for v in self._applied.values() if len(v[0][0])]
            if not work:
                return
        for slot, name in slots:
            arr = self._aux_arr[name]
            assert arr is not None
            self._scatter_slot(arr, slot, work)

    def _ray_z(self) -> int:
        c = self.cfg
        return int(math.ceil((c.obst_top_m - c.ground_tol_m) / c.ray_z_m))

    def _grow_acc(self, xmin: int, ymin: int, xmax: int, ymax: int) -> bool:
        cur = self._acc_box()
        nxt = _grow_box(cur, xmin, ymin, xmax, ymax)
        if nxt is None:
            return False
        nx0, ny0, nx1, ny1 = nxt
        if cur is None:
            shape = (ny1 - ny0, nx1 - nx0)
            cfg = self.cfg
            # 仅初始化当前启用的导航槽；旁路显示槽按需在 _sync_aux 中延迟分配，大幅降低内存占用。
            for slot, name in _NAV_ACC_SLOTS:
                if ((cfg.q_tiers or slot not in (8, 9, 10, 11))
                        and (cfg.hi_bands or slot != 22)
                        and (cfg.ray_near_exempt or slot not in (19, 20))):
                    setattr(self, name, np.zeros(shape))
            self._acc_lo = (nx0, ny0)
            if self.cfg.ray_clear:
                self._ray_hit = np.zeros((self._ray_z(), *shape), np.int32)
                self._ray_mis = np.zeros((self._ray_z(), *shape), np.int32)
            return True
        if nxt == cur:
            return True
        x0, y0, x1, y1 = cur
        W, H = x1 - x0, y1 - y0
        for name in _NAV_ACC_NAMES + ("_ray_hit", "_ray_mis"):
            old = getattr(self, name)
            if old is None:
                continue
            new = np.zeros((*old.shape[:-2], ny1 - ny0, nx1 - nx0), old.dtype)
            new[..., y0 - ny0:y0 - ny0 + H, x0 - nx0:x0 - nx0 + W] = old
            setattr(self, name, new)
        for name, old in self._aux_arr.items():
            if old is None:
                continue
            new = np.zeros((ny1 - ny0, nx1 - nx0), old.dtype)
            new[y0 - ny0:y0 - ny0 + H, x0 - nx0:x0 - nx0 + W] = old
            self._aux_arr[name] = new
        self._acc_lo = (nx0, ny0)
        return True

    def _kf_ray(self, k: int) -> list:
        """关键帧 k 的射线体素；依赖 _rot 条目、cam_h 与对应 _base[k] 的 t0（回环纯平移且 base 未重算时复用）。
        新算的先存 K×3 原始体素（布局 None），累加器长够之后由 ``_encode_ray`` 换成一维下标。"""
        rot = self._rot[k]
        base = self._base.get(k)
        t_ref = base[4] if base is not None and base[5] == self.cam_h else None
        c = self._ray.get(k)
        if (c is not None and c[0] is rot and c[6] == self.cam_h
                and (t_ref is None or np.array_equal(c[1], t_ref))):
            return c
        cfg = self.cfg
        t = (self._pose[k][:2, 3] if t_ref is None else t_ref).copy()
        empty = np.zeros((0, 3), np.int64)
        if not (_pose_xy_ok(t, cfg.res_m) and math.isfinite(self.cam_h)):
            return [rot, t, None, empty, empty, None, self.cam_h]
        rxy, rel, cnt, _R = rot
        finite = np.isfinite(rxy[:, 0]) & np.isfinite(rxy[:, 1]) & np.isfinite(rel) & np.isfinite(cnt)
        all_finite = bool(finite.all())
        if not all_finite:
            rxy, rel, cnt = rxy[finite], rel[finite], cnt[finite]
        if not len(rxy):
            c = [rot, t, None, empty, empty, None, self.cam_h]
            self._ray[k] = c
            return c
        with np.errstate(over="ignore", invalid="ignore"):
            h = rel + np.float32(self.cam_h)
            if all_finite:
                corr, under = self._get_ground_model(k, rot, h)
            else:
                corr, under = _ground_model(h, cnt, rxy, cfg.ground_offset_max_m, cfg.ground_offset_min_range_m,
                                            cfg.ground_plane_max_deg, cfg.ground_plane_band_m)
            h = h - np.float32(corr)
        finite_h = np.isfinite(h)
        if not bool(finite_h.all()):
            rxy, h = rxy[finite_h], h[finite_h]
        if not len(rxy) or not math.isfinite(self.cam_h - under):
            c = [rot, t, None, empty, empty, None, self.cam_h]
            self._ray[k] = c
            return c
        with np.errstate(over="ignore", invalid="ignore"):
            if not _xy_span_ok(float(rxy[:, 0].min()) + float(t[0]), float(rxy[:, 1].min()) + float(t[1]),
                               float(rxy[:, 0].max()) + float(t[0]), float(rxy[:, 1].max()) + float(t[1]),
                               cfg.res_m):
                return [rot, t, None, empty, empty, None, self.cam_h]
        hits, miss = _ray_voxels(rxy, h, t, self.cam_h - under, cfg)
        Z = self._ray_z()
        hits = hits[(hits[:, 2] >= 0) & (hits[:, 2] < Z)]
        miss = miss[(miss[:, 2] >= 0) & (miss[:, 2] < Z)]
        both = np.vstack([hits, miss])
        box = (int(both[:, 0].min()), int(both[:, 1].min()), int(both[:, 0].max()), int(both[:, 1].max()))             if len(both) else None
        c = [rot, t, box, hits, miss, None, self.cam_h]
        self._ray[k] = c
        # _base[k] 与 _ray[k] 均已落缓存，释放地面逐点修正向量（约 12 KB/帧）。
        self._gcorr.pop(k, None)
        return c

    def _acc_layout(self) -> tuple[int, int, int, int]:
        (x0, y0), (H, W) = self._acc_lo, self._acc_g.shape
        return x0, y0, H, W

    def _encode_ray(self, c: list) -> None:
        """把射线体素存成当前累加器布局下、平移为 0 时的 int32 一维下标（4 B/体素），整格平移只是加常数。
        累加器长大换布局时按旧布局解码再编一次（很少发生）；_sync_ray 保证 t0 包围盒一直在累加器里，解码不越界。"""
        x0, y0, H, W = lay = self._acc_layout()
        if c[5] is None:
            for i in (3, 4):
                v = c[i]
                c[i] = ((v[:, 2] * H + v[:, 1] - y0) * W + v[:, 0] - x0).astype(np.int32)
            c[5] = lay
            return
        if c[5] == lay:
            return
        ox0, oy0, oH, oW = c[5]
        for i in (3, 4):
            f = c[i].astype(np.int64)
            iz, r = np.divmod(f, oH * oW)
            iy, ix = np.divmod(r, oW)
            c[i] = ((iz * H + iy + oy0 - y0) * W + ix + ox0 - x0).astype(np.int32)
        c[5] = lay

    def _sync_ray(self, keys: set[int]) -> None:
        """与 _sync_acc 同一套增量：只处理 (射线缓存, 整格平移) 变了的关键帧。必须在 _sync_acc 之后调，
        ``keys`` 用它的返回值（累加器重建过时是全部关键帧）。"""
        if not self.cfg.ray_clear or self._ray_hit is None:
            return
        res = self.cfg.res_m
        cur_box = self._acc_box()
        work: list[tuple[list, int, int, int]] = []
        pending_add: list[tuple[int, list, int, int, tuple[list, int, int] | None]] = []
        pending_del: list[tuple[int, tuple[list, int, int]]] = []
        for k in keys:
            if k not in self._pts or k in self._outlier_keys or k not in self._rot or not self._pose_usable(k):
                prev = self._ray_applied.get(k)
                if prev is not None:
                    pending_del.append((k, prev))
                continue
            ray = self._kf_ray(k)
            if not _pose_xy_ok(ray[1], res):
                prev = self._ray_applied.get(k)
                if prev is not None:
                    pending_del.append((k, prev))
                continue
            d = (self._pose[k][:2, 3] - ray[1]) / res
            sx, sy = int(round(float(d[0]))), int(round(float(d[1])))
            prev = self._ray_applied.get(k)
            if prev is not None and prev[0] is ray and prev[1] == sx and prev[2] == sy:
                continue
            pending_add.append((k, ray, sx, sy, prev))
        all_rboxes = [
            (r[2][0] + min(sx, 0), r[2][1] + min(sy, 0), r[2][2] + max(sx, 0), r[2][3] + max(sy, 0))
            for _k, r, sx, sy, _prev in pending_add if r[2] is not None
        ]
        fast = True
        if all_rboxes:
            if _grow_box(cur_box,
                         min(b[0] for b in all_rboxes), min(b[1] for b in all_rboxes),
                         max(b[2] for b in all_rboxes), max(b[3] for b in all_rboxes)) is None:
                fast = False
        for k, prev in pending_del:
            self._ray_applied.pop(k, None)
            work.append((*prev, -1))
        if fast:
            for k, ray, sx, sy, prev in pending_add:
                if prev is not None:
                    work.append((*prev, -1))
                work.append((ray, sx, sy, 1))
                self._ray_applied[k] = (ray, sx, sy)
        else:
            raw_box: tuple[int, int, int, int] | None = None
            for k, ray, sx, sy, prev in sorted(pending_add, key=lambda item: item[0]):
                rb = ray[2]
                if rb is None:
                    if prev is not None:
                        work.append((*prev, -1))
                    work.append((ray, sx, sy, 1))
                    self._ray_applied[k] = (ray, sx, sy)
                    continue
                b0, b1 = rb[0] + min(sx, 0), rb[1] + min(sy, 0)
                b2, b3 = rb[2] + max(sx, 0), rb[3] + max(sy, 0)
                cand_raw = (b0, b1, b2, b3) if raw_box is None else (
                    min(raw_box[0], b0), min(raw_box[1], b1),
                    max(raw_box[2], b2), max(raw_box[3], b3),
                )
                if _grow_box(cur_box, *cand_raw) is None:
                    if prev is not None:
                        self._ray_applied.pop(k, None)
                        work.append((*prev, -1))
                    self.skipped_outliers += 1
                else:
                    raw_box = cand_raw
                    if prev is not None:
                        work.append((*prev, -1))
                    work.append((ray, sx, sy, 1))
                    self._ray_applied[k] = (ray, sx, sy)
        for k in [k for k in self._ray_applied if k not in self._pts]:
            work.append((*self._ray_applied.pop(k), -1))
            self._ray.pop(k, None)
        if not work:
            return
        if fast and len(work) > len(self._ray_applied):
            # 大半关键帧都挪了（回环）：清零后只加一遍，比逐个"减旧加新"少一半写入。
            self._ray_hit[...] = 0
            self._ray_mis[...] = 0
            work = [(*v, 1) for v in self._ray_applied.values()]
        # 平移后的包围盒要装得下；t0 的也要（编码下标以 t0 为准，换布局解码要求它在累加器内）。
        boxes = np.array([(r[2][0] + min(sx, 0), r[2][1] + min(sy, 0), r[2][2] + max(sx, 0), r[2][3] + max(sy, 0))
                          for r, sx, sy, g in work if g > 0 and r[2] is not None], np.int64).reshape(-1, 4)
        if len(boxes) and not self._grow_acc(int(boxes[:, 0].min()), int(boxes[:, 1].min()),
                                             int(boxes[:, 2].max()), int(boxes[:, 3].max())):
            return
        W = self._acc_g.shape[1]
        for r, _sx, _sy, _g in work:
            self._encode_ray(r)
        for i, acc in ((3, self._ray_hit), (4, self._ray_mis)):
            arrays = []
            offsets = []
            signs = []
            for r, sx, sy, g in work:
                arr = r[i]
                if len(arr):
                    arrays.append(arr)
                    offsets.append(sy * W + sx)
                    signs.append(int(g))
            if not arrays:
                continue
            nav_native.scatter_ray(acc, arrays, offsets, signs)

    def _near_plane_parts(self) -> dict[str, np.ndarray]:
        """``_near_plane`` 的逐项判据（**累加器行序**）。返回各条的掩码，供归因用。"""
        c = self.cfg
        if self._acc_o is None or self._acc_ob_h is None:
            z = np.zeros((0, 0), bool)
            return {"pts": z, "near": z, "inside": z, "flat": z, "all": z}
        n_o = self._acc_o
        pts = n_o >= c.ray_plane_pts
        near = pts & (self._acc_on >= c.ray_plane_near * np.maximum(n_o, 1e-9))
        H, W = n_o.shape
        hi = np.full((H, W), -np.inf, np.float32)
        lo = np.full((H, W), np.inf, np.float32)
        cnt = np.zeros((H, W), np.int8)
        mean = np.where(pts, self._acc_ob_h / np.maximum(n_o, 1e-9), -np.inf)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ys0, ys1 = max(0, dy), H + min(0, dy)
                xs0, xs1 = max(0, dx), W + min(0, dx)
                s = mean[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
                v = pts[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
                np.fmax(hi[ys0:ys1, xs0:xs1], np.where(v, s, -np.inf), out=hi[ys0:ys1, xs0:xs1])
                np.fmin(lo[ys0:ys1, xs0:xs1], np.where(v, s, np.inf), out=lo[ys0:ys1, xs0:xs1])
                cnt[ys0:ys1, xs0:xs1] += v
        # 三个变体在 044153 + 045615 上量过的结果（research/tools/ray_exempt_ab.py，
        # 括号里是**票面**比值"回收的真结构格 / 新封死的路径格"——不是判据）：
        #
        #   每格平均高度 + 邻居≥6      135/29 (4.7:1)    47/33  (1.4:1)   ← 三个里最不差
        #   众数层     + 邻居≥6         59/10 (5.9:1)    30/127 (0.2:1)   亏
        #   众数层     + 边缘感知邻居     70/16 (4.4:1)    44/145 (0.3:1)   亏
        #
        # ⚠️ 三个变体在 research/tools/ray_exempt_conn.py 的连通性上**全部净亏**，开关保持 False：
        # 后两个都是在修真问题（均值被立面+顶面混拉散、邻居≥6 误杀 0.4 m 细墙），结果更差：
        #   * 换成 ``_ray_hit`` 的众数层（``ray_z_m=0.10`` 已经切好层，argmax 零额外成本）
        #     确实把"卡在平面这一项"的漏放从 60~78% 降到 36~55%，但**同时放进大量幻影**：
        #     045615 回收几乎没涨（44 vs 47），路径封死从 33 涨到 145。
        #   * 邻居≥6 改成"只看数组边缘"确实收回部分细墙，但也是往放幻影那一侧走，127→145。
        # ``flat`` 和 ``inside`` 是一对**互相支撑**的误杀集合：均值版里 ``flat`` 顺手拦掉的
        # 幻影，正是众数版放进来的那批。只放松一个，另一个就顶上。
        #
        # **这两个门在两段录制上调不出一个共同好的版本，别再盲调。** 要继续先得有第三段录制
        # ——现在是在两点之间过拟合，分不清哪个门真的更好。归因看 research/tools/plane_gate_why.py。
        inside = pts & (cnt >= 6)
        flat = inside & ((hi - lo) <= c.ray_plane_tol)
        return {"pts": pts, "near": near, "inside": inside, "flat": flat, "all": near & flat}

    def _near_plane(self) -> np.ndarray:
        """障碍带里"有一张连贯水平面"的格（**累加器行序**，可以直接喂给 ``_ray_veto``）。

        这是 ``ray_near_exempt`` 的门。用票数当门已经实测是净亏（research/tools/ray_exempt_ab.py：
        044153 回收 195 但封死 129 个路径格，045615 回收 123 封死 1155）——``_acc_on > min_pts``
        把"近距看过一次"和"近距看清一张面"混成了一件事。

        ⚠️ **换成这个几何门之后仍然是净亏**，只是亏的方式变了：票面比值变成 4.7:1 / 1.4:1
        看着划算，但 research/tools/ray_exempt_conn.py 量连通性——044153 可达域 −1104 格、隔离出 1 块
        区域、4 对走过的路变得走不通、绕行 +13%；045615 可达域 −954 格、+3%。
        **格数比值与真实代价反向**（赔率最好看的那段损伤最重），所以别拿 ab 的比值定案。

        判据三项（逐项掩码见 ``_near_plane_parts``）：

          票够    ``n_o >= ray_plane_pts``。远场真地面确实会被抖进 1.7 m 宽的障碍带
                  （靠 2–4 px 的大误差尾，不是亚像素偏置），所以票数先要压过噪声地板。
          近距    近距票占障碍票 ≥ ``ray_plane_near``。1.5 m 处 Δh 只有 0.103 m/px，地面抖不出 1 m，
                  所以近距离成片出现的面不可能是散点。
          平面    3×3 邻域**每格平均高度**的极差 ≤ ``ray_plane_tol``。同一张面在邻域里高度
                  应当基本一致；散点会摊开。随机置换对照里这个判据 16×/30× 信噪比。

        用每格**平均**高度而不是众数：矩可加、增量账（回环挪位/撤帧）能精确回退，众数不行——
        和 ``surface_counts`` 选矩不选众数是同一个理由。代价是单格内的双峰会拉高均值，
        所以平面这一项只是必要条件，单靠它不能定案。
        """
        return self._near_plane_parts()["all"]

    def _ray_veto(self, walked: list[np.ndarray] | None) -> np.ndarray | None:
        """累加器坐标下"障碍被看穿清掉"的格：至少有一层打中，且没有任何一层体素满足 看穿 < ray_beta × 打中。"""
        if not self.cfg.ray_clear or self._ray_hit is None:
            return None
        c = self.cfg
        (x0, y0), (H, W) = self._acc_lo, self._acc_g.shape
        line = None
        if walked:
            k = 1.0 / (c.world_scale * c.res_m)
            xy, cuts = pack_walked_xy(walked, cell_limit=(k, _MAX_CELL_COORD))
            if len(xy):
                line = np.zeros((H, W), np.uint8)
                # 批量换算后按原断点分开画，不能把跳变两端连成走过的路径。
                p = (np.floor(xy * k) - (x0, y0)).astype(np.int32)
                cv2.polylines(line, np.split(p.reshape(-1, 1, 2), cuts), False, 1, 1)
        veto = nav_native.ray_veto(
            self._acc_o, self._ray_hit, self._ray_mis, line,
            c.min_pts - 0.5, c.ray_beta, c.ray_walk_w,
        )
        if c.ray_near_exempt:
            veto &= ~self._near_plane()
        return veto

    def add_trail(self, node_id: int, pose_map_frame: np.ndarray, osc_dist_m: float | None = None) -> None:
        """关键帧之间的逐帧位姿（地图系，追踪米）挂到最近的前一个关键帧上，存成相对位姿，
        回环后跟着关键帧走。关键帧 1 Hz 时一跳可达 4 m，只靠关键帧连线门控会被尺度误差误断。"""
        k = int(node_id)
        if k not in self._pose or not self._pose_usable(k):
            return
        Tf = np.asarray(pose_map_frame, np.float64).reshape(4, 4)
        if not bool(np.all(np.isfinite(Tf))):
            self.skipped_poses += 1
            return
        try:
            rel = np.linalg.inv(self._pose[k]) @ Tf
        except np.linalg.LinAlgError:
            self.skipped_poses += 1
            return
        if not bool(np.all(np.isfinite(rel))):
            self.skipped_poses += 1
            return
        self._trail.setdefault(k, []).append((rel[:3, 3].copy(), rel[:2, :2].copy(),
                                              None if osc_dist_m is None else float(osc_dist_m)))
        self._trail_arr.pop(k, None)
        self._ver += 1

    def _trail_xy_d(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        c = self._trail_arr.get(k)
        if c is None:
            tr = self._trail.get(k, ())
            c = (np.array([t for t, _r, _d in tr], float).reshape(-1, 3),
                 np.array([np.nan if d is None else d for _t, _r, d in tr], float))
            self._trail_arr[k] = c
        return c

    def walked_readonly(self, *, gate_m: float = 0.15, gate_frac: float = 0.05,
                        max_hop_m: float = 1.5) -> list[np.ndarray]:
        """内部只读版本：复用缓存数组免逐段拷贝，调用方不得就地修改；实例覆写 walked 时透传。"""
        if "walked" in self.__dict__:
            return self.walked(gate_m=gate_m, gate_frac=gate_frac, max_hop_m=max_hop_m) if (
                gate_m != 0.15 or gate_frac != 0.05 or max_hop_m != 1.5
            ) else self.walked()
        key = (self._ver, gate_m, gate_frac, max_hop_m)
        if self._walked_cache is not None and self._walked_cache[0] == key:
            return self._walked_cache[1]
        out = self._walked(gate_m, gate_frac, max_hop_m)
        self._walked_cache = (key, out)
        return out

    def walked(self, *, gate_m: float = 0.15, gate_frac: float = 0.05,
               max_hop_m: float = 1.5) -> list[np.ndarray]:
        """关键帧 + 逐帧轨迹（按 id 顺序，当前位姿）→ 走过的折线，导航系世界米。

        双目看不到脚下 ~1.6 m 以内的地面，身体实际走过的地方只能靠这条链当通行证据。
        相邻两点的 SLAM 位移超过 OSC 位移 ×(1+gate_frac) + gate_m 就断开（位姿跳变不能画成走廊）；
        没有 OSC 路程时退回 max_hop_m（追踪米）硬门限。"""
        return [q.copy() for q in self.walked_readonly(gate_m=gate_m, gate_frac=gate_frac, max_hop_m=max_hop_m)]

    def _walked(self, gate_m: float, gate_frac: float, max_hop_m: float) -> list[np.ndarray]:
        s = self.cfg.world_scale
        res = self.cfg.res_m
        keys = sorted(self._pose)
        if not keys:
            return []
        # 每个关键帧先放自己，再放挂在它上面的轨迹点；位姿批量套，1200 帧时逐帧 Python 循环要 15 ms。
        cur_box = self._acc_box()
        Ts = np.array([self._pose[k] for k in keys])
        # 常规轨迹整体在合法范围内，一次检查联合包围盒即可。超限时仍按单帧判定并断开轨迹。
        all_ok = not self._outlier_keys and bool(np.isfinite(Ts).all())
        if all_ok:
            xy = Ts[:, :2, 3]
            x0, y0 = xy.min(axis=0)
            x1, y1 = xy.max(axis=0)
            if cur_box is not None:
                x0, y0 = min(x0, cur_box[0] * res), min(y0, cur_box[1] * res)
                x1, y1 = max(x1, cur_box[2] * res), max(y1, cur_box[3] * res)
            all_ok = _xy_span_ok(float(x0), float(y0), float(x1), float(y1), res)
        bad_set = set()
        if not all_ok:
            for i, k in enumerate(keys):
                if (k in self._outlier_keys or not self._pose_usable(k)
                        or (cur_box is not None and not self._xy_near_box(
                            float(Ts[i, 0, 3]), float(Ts[i, 1, 3]), cur_box, res))):
                    bad_set.add(k)
                    Ts[i] = np.eye(4)
        tr = [self._trail_xy_d(k) for k in keys]
        n = np.array([1 + len(t[0]) for t in tr])
        owner = np.repeat(np.arange(len(keys)), n)
        rel = np.zeros((len(owner), 3))
        d = np.empty(len(owner))
        head = np.cumsum(n) - n
        d[head] = [self._osc.get(k, np.nan) for k in keys]
        tail = np.ones(len(owner), bool)
        tail[head] = False
        if tail.any():
            rel[tail] = np.concatenate([t[0] for t in tr])
            d[tail] = np.concatenate([t[1] for t in tr])
        with np.errstate(over="ignore", invalid="ignore"):
            p_trk = Ts[owner, :2, 3] + np.einsum("nij,nj->ni", Ts[owner, :2, :3], rel)
            p = p_trk * s
        if bad_set:
            bad_owner = np.array([k in bad_set for k in keys], bool)
            p[bad_owner[owner]] = np.nan
        limit_m = _MAX_CELL_COORD * res
        valid_p = (np.isfinite(p_trk[:, 0]) & np.isfinite(p_trk[:, 1])
                   & (np.abs(p_trk[:, 0]) <= limit_m) & (np.abs(p_trk[:, 1]) <= limit_m)
                   & np.isfinite(p[:, 0]) & np.isfinite(p[:, 1]))
        if cur_box is not None:
            bx0, by0, bx1, by1 = cur_box
            max_span_m = _MAX_GRID_SIDE * res
            valid_p &= ((np.maximum(p_trk[:, 0], bx1 * res) - np.minimum(p_trk[:, 0], bx0 * res)) <= max_span_m)
            valid_p &= ((np.maximum(p_trk[:, 1], by1 * res) - np.minimum(p_trk[:, 1], by0 * res)) <= max_span_m)
        if not bool(valid_p.all()):
            p[~valid_p] = np.nan
        with np.errstate(over="ignore", invalid="ignore"):
            step = np.hypot(*(p[1:] - p[:-1]).T)
        dd = d[1:] - d[:-1]                        # 任一端没有 OSC 路程 → NaN → 退回硬门限
        limit = np.where(np.isnan(dd), max_hop_m * s, np.nan_to_num(dd) * (1 + gate_frac) + gate_m)
        cuts = np.flatnonzero(~(step <= limit)) + 1
        return [q for q in np.split(p, cuts) if len(q) >= 2]

    def update_poses(self, poses: dict[int, np.ndarray]) -> float:
        """回环优化后整体换位姿；返回关键帧的最大平移变化（追踪米），便于记录。"""
        keys = [k for k in poses if k in self._pose]
        moved = 0.0
        # 分块限制数组转换时持有 GIL 的时间，也避免缺少点云的历史帧留住整个大表。
        for start in range(0, len(keys), 512):
            ids = keys[start:start + 512]
            new = np.asarray([np.asarray(poses[k], float).reshape(4, 4) for k in ids])
            old = np.asarray([self._pose[k] for k in ids])
            finite = np.isfinite(new).all(axis=(1, 2))
            self.skipped_poses += len(ids) - int(finite.sum())
            changed = np.flatnonzero(finite & (new != old).any(axis=(1, 2)))
            if not changed.size:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                delta = new[changed, :3, 3] - old[changed, :3, 3]
                steps = np.linalg.norm(delta, axis=1)
            moved = max(moved, float(np.max(steps, where=np.isfinite(steps), initial=0.)))
            rotated = (new[:, :3, :3] != old[:, :3, :3]).any(axis=(1, 2))
            usable = _valid_xy_rows(new[:, :2, 3], self.cfg.res_m)
            check = []
            for i in changed.tolist():
                k = ids[i]
                self._pose[k] = new[i].copy()
                self._world_dirty[k] = None
                was_outlier = k in self._outlier_keys
                self._outlier_keys.discard(k)
                if k not in self._pts:
                    continue
                if was_outlier or rotated[i] or not usable[i]:
                    self._dirty.add(k)
                else:
                    check.append(i)
            self._ver += len(changed)
            self._check_shifts(ids, new, check, self._applied, 4)
            if self.cfg.ray_clear:
                self._check_shifts(ids, new, check, self._ray_applied, 1)
        return moved

    def _check_shifts(self, ids: list[int], poses: np.ndarray, check: list[int],
                      applied: dict[int, tuple], origin_slot: int) -> None:
        """点云与射线各有自己的投影原点。只在整格平移变化时重新栅格化。"""
        active, origins, shifts = [], [], []
        for i in check:
            k = ids[i]
            if k in self._dirty:
                continue
            prev = applied.get(k)
            if prev is None:
                self._dirty.add(k)
                continue
            active.append(i)
            origins.append(prev[0][origin_slot])
            shifts.append((prev[1], prev[2]))
        if not active:
            return
        res = self.cfg.res_m
        xy = np.asarray(origins, float)
        # rint 与原逐帧 round 都以偶数方向处理半格。
        with np.errstate(over="ignore", invalid="ignore"):
            delta = np.rint((poses[active, :2, 3] - xy) / res)
        changed = ~_valid_xy_rows(xy, res) | (delta != shifts).any(axis=1)
        self._dirty.update(ids[active[j]] for j in np.flatnonzero(changed))

    def pose(self, node_id: int) -> np.ndarray | None:
        """关键帧在**当前**地图系的位姿（回环修正后）；没有这个关键帧返回 None。

        跨会话 gauge 估计拿它当"新帧位姿"（``nav_prior``）：回环只改平移（朝向来自
        HMD，见 nav_online 模块 docstring），所以约束验证时的朝向与这里始终一致。
        """
        T = self._pose.get(int(node_id))
        return None if T is None else np.array(T, np.float64, copy=True)

    def _usable_pose_ids(self) -> list[int]:
        # 边界计算会就地排序，不能把索引中的编号列表交给调用者修改。
        return self._anchor_points()[0].copy()

    def _anchor_points(self) -> tuple[list[int], np.ndarray]:
        """按插入顺序缓存追踪米坐标。栅格化可能单独改变离群集合。"""
        # 数组运算可能释放 GIL，始终用读取前的版本标记，防止旧结果冒用新版本。
        version, res = self._ver, self.cfg.res_m
        cache = self._anchor_cache
        if cache is not None and cache[0] == version and cache[1] == res and cache[2] == self._outlier_keys:
            return cache[3], cache[4]
        outliers = frozenset(self._outlier_keys)
        ids = list(self._pose)
        if outliers:
            ids = [k for k in ids if k not in outliers]
        batch = np.asarray([self._pose[k] for k in ids], dtype=float).reshape(-1, 4, 4)
        xy = batch[:, :2, 3].copy()
        valid = np.isfinite(batch).all(axis=(1, 2)) & _valid_xy_rows(xy, res)
        if not valid.all():
            ids = [ids[i] for i in np.flatnonzero(valid)]
            xy = xy[valid]
        self._anchor_cache = version, res, outliers, ids, xy
        return ids, xy

    def keyframe_poses_world(self) -> dict[int, tuple[float, float, float]]:
        """导出与锚点选择口径一致的有效位姿，平移用世界米，朝向用弧度。"""
        scale = float(self.cfg.world_scale)
        units = (scale, float(self.cfg.res_m))
        if self._world_units != units:
            self._world_poses.clear()
            self._world_invalid.clear()
            self._world_dirty = dict.fromkeys(self._pose)
            self._world_units = units
        keys = self._world_dirty
        # 回环可能一次修正数千帧。批量检查有限性，角度仍使用原来的 math.atan2。
        if len(keys) >= 64:
            batch = np.asarray([self._pose[k] for k in keys])
            finite = np.isfinite(batch).all(axis=(1, 2))
            xy = batch[:, :2, 3].tolist()
            axes = batch[:, :2, 0].tolist()
            rows = ((k, x, y, c, s, ok and _xy_coord_ok(x, y, units[1]))
                    for k, (x, y), (c, s), ok in zip(keys, xy, axes, finite))
        else:
            rows = ((k, float(t[0, 3]), float(t[1, 3]), float(t[0, 0]), float(t[1, 0]), self._pose_usable(k))
                    for k in keys for t in (self._pose[k],))
        restored = False
        for k, x, y, c, s, ok in rows:
            if not ok:
                self._world_poses.pop(k, None)
                self._world_invalid.add(k)
                continue
            if k in self._world_invalid:
                self._world_invalid.remove(k)
                restored = True
            self._world_poses[k] = (x * scale, y * scale, math.atan2(s, c))
        if restored:
            # 最近锚点等距时以原插入顺序决胜。
            self._world_poses = {k: self._world_poses[k] for k in self._pose if k in self._world_poses}
        self._world_dirty.clear()
        # 离群集合随栅格化变化，与位姿修订无关。快照独享字典，只共享不可变元组。
        poses = self._world_poses.copy()
        for k in self._outlier_keys:
            poses.pop(k, None)
        return poses

    def anchor(self, xy_track: tuple[float, float]) -> tuple[int, tuple[float, float]] | None:
        """把地图系一点挂到最近的关键帧上（该关键帧水平系下的偏移）。回环后地图系会动，
        目标用 ``resolve`` 跟着关键帧走，而不是钉死在旧坐标上。"""
        if not self._pose:
            return None
        p = np.asarray(xy_track, float)
        if not bool(np.all(np.isfinite(p))):
            return None
        cands, xy = self._anchor_points()
        if not cands:
            return None
        px, py = float(p[0]), float(p[1])
        distances = np.hypot(xy[:, 0] - px, xy[:, 1] - py)
        # 极近或重合的候选沿用 math.hypot 和原顺序，保持等距决胜规则。
        nearest = distances.min()
        ties = np.flatnonzero(distances <= math.nextafter(nearest, math.inf))
        k = min((cands[i] for i in ties),
                key=lambda i: math.hypot(float(self._pose[i][0, 3]) - px, float(self._pose[i][1, 3]) - py))
        T = self._pose[k]
        yaw = math.atan2(T[1, 0], T[0, 0])
        d = p - T[:2, 3]
        c, s = math.cos(yaw), math.sin(yaw)
        return k, (c * d[0] + s * d[1], -s * d[0] + c * d[1])

    def resolve(self, anc: tuple[int, tuple[float, float]]) -> tuple[float, float] | None:
        k, (lx, ly) = anc
        T = self._pose.get(k)
        if T is None or not bool(np.all(np.isfinite(T))):
            return None
        yaw = math.atan2(T[1, 0], T[0, 0])
        c, s = math.cos(yaw), math.sin(yaw)
        return float(T[0, 3] + c * lx - s * ly), float(T[1, 3] + s * lx + c * ly)

    def _grid_dims(self, lo_x: float, lo_y: float, hi_x: float, hi_y: float,
                   *, pad_override: float | None = None
                   ) -> tuple[np.ndarray, np.ndarray, int, int] | None:
        c = self.cfg
        pad = float(c.pad_m if pad_override is None else pad_override)
        if not (math.isfinite(pad) and pad >= 0.0 and _xy_span_ok(lo_x, lo_y, hi_x, hi_y, c.res_m)):
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            p_lo_x, p_lo_y = lo_x - pad, lo_y - pad
            p_hi_x, p_hi_y = hi_x + pad, hi_y + pad
        if not _xy_span_ok(p_lo_x, p_lo_y, p_hi_x, p_hi_y, c.res_m):
            return None
        lo_i = np.floor(np.array([p_lo_x, p_lo_y], float) / c.res_m).astype(np.int64)
        lo = lo_i * c.res_m
        hi = np.array([p_hi_x, p_hi_y], float)
        wh = np.ceil((hi - lo) / c.res_m).astype(np.int64) + 1
        w, h = int(wh[0]), int(wh[1])
        return (lo_i, lo, w, h) if _grid_shape_ok(w, h) else None

    def _bounded_grid_frame(
        self,
        allxy: np.ndarray,
        seen_box: tuple[float, float, float, float] | None,
        extra_xy: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, int, int]:
        # 原点对齐到 res 整数倍：图长大时旧格子编号含义不变，调试时两帧可以直接逐格比。
        if bool(np.all(np.isfinite(allxy))):
            mn = allxy.min(axis=0)
            mx = allxy.max(axis=0)
            fast = self._grid_dims(float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1]))
            if fast is not None:
                return fast
        res = self.cfg.res_m
        cur: tuple[float, float, float, float] | None = None
        pad_override: float | None = None
        if seen_box is not None:
            if self._grid_dims(*seen_box) is not None:
                cur = seen_box
            elif self._grid_dims(*seen_box, pad_override=0.0) is not None:
                cur = seen_box
                pad_override = 0.0
        pose_keys = self._usable_pose_ids()
        if pose_keys:
            if cur is None:
                ref = self._anchor_ref(pose_keys, self._acc_box(), None)
                pose_keys.sort(key=lambda k: (
                    math.hypot(float(self._pose[k][0, 3]) - ref[0], float(self._pose[k][1, 3]) - ref[1]),
                    k,
                ))
            else:
                pose_keys.sort()
        cands: list[tuple[float, float]] = [
            (float(self._pose[k][0, 3]), float(self._pose[k][1, 3])) for k in pose_keys
        ]
        if extra_xy is not None:
            for row in np.asarray(extra_xy, float).reshape(-1, 2):
                cands.append((float(row[0]), float(row[1])))
        for ax, ay in cands:
            if not _xy_coord_ok(ax, ay, res):
                continue
            cand = (ax, ay, ax, ay) if cur is None else (
                min(cur[0], ax), min(cur[1], ay), max(cur[2], ax), max(cur[3], ay)
            )
            if self._grid_dims(*cand, pad_override=pad_override) is not None:
                cur = cand
        if cur is not None:
            dims = self._grid_dims(*cur, pad_override=pad_override)
            if dims is not None:
                return dims
        dims = self._grid_dims(0.0, 0.0, 0.0, 0.0)
        if dims is not None:
            return dims
        return np.zeros(2, np.int64), np.zeros(2, float), 1, 1

    def rasterize(self, extra_xy: np.ndarray | None = None) -> NavGrid:
        """当前全部关键帧 → NavGrid（未 build）。``extra_xy``：还要包进图里的点（追踪米，如当前位姿）。

        增量：全局累加器只更新变了的关键帧——新关键帧投一次；回环只改平移，按整格挪下标；
        朝向或 cam_h 变了才重投。输出只裁剪累加器，不再每次拼接全部关键帧的格。"""
        c = self.cfg
        dirty, self._dirty = {k for k in self._dirty if k in self._pts}, set()
        cur_box = self._acc_box()
        for k in dirty:
            if not self._pose_usable(k) or (cur_box is not None and self._pose_far_from_box(k, cur_box)):
                self._drop_cache(k)
                continue
            self._rotated(k)
        self._update_cam_h()
        if c.repl_clear:
            dirty |= self._repl_veto(dirty)
        self._sync_ray(self._sync_acc(dirty))
        veto = self._ray_veto(self.walked_readonly()) if self.cfg.ray_clear else None
        pts = []
        seen_box: tuple[float, float, float, float] | None = None
        if self._acc_g is not None:
            seen = (self._acc_g > 0.5) | (self._acc_o > 0.5)
            rows, cols = np.flatnonzero(seen.any(axis=1)), np.flatnonzero(seen.any(axis=0))
            if len(rows):
                x0, y0 = self._acc_lo
                sb = np.array([[x0 + cols[0], y0 + rows[0]], [x0 + cols[-1], y0 + rows[-1]]], float) \
                    * c.res_m + 0.5 * c.res_m
                pts.append(sb)
                seen_box = (float(sb[0, 0]), float(sb[0, 1]), float(sb[1, 0]), float(sb[1, 1]))
        anchors = [T[:2, 3] for k, T in self._pose.items() if k not in self._outlier_keys]
        if extra_xy is not None:
            anchors += list(np.asarray(extra_xy, float).reshape(-1, 2))
        if anchors:
            pts.append(np.array(anchors, float))
        allxy = np.vstack(pts) if pts else np.zeros((1, 2))
        lo_i, lo, w, h = self._bounded_grid_frame(allxy, seen_box, extra_xy)
        if self._acc_g is None:
            n_g, n_o, o_n, o_m, g_n, o_mk = (np.zeros((h, w)) for _ in range(6))
        else:
            (x0, y0), (H, W) = self._acc_lo, self._acc_g.shape
            lx, ly = int(lo_i[0]), int(lo_i[1])
            self._grid_lo = (lx, ly)
            ox0, oy0 = max(lx, x0), max(ly, y0)
            ox1, oy1 = min(lx + w, x0 + W), min(ly + h, y0 + H)
            dv = (slice(oy0 - ly, oy1 - ly), slice(ox0 - lx, ox1 - lx))
            sv = (slice(oy0 - y0, oy1 - y0), slice(ox0 - x0, ox1 - x0))
            sources = (self._acc_g, self._acc_o, self._acc_on, self._acc_om, self._acc_gn, self._acc_omk)
            overlap = ox1 > ox0 and oy1 > oy0
            if ox1 - ox0 == w and oy1 - oy0 == h:
                # 裁剪范围完全落在累加器里时直接读切片。只有看穿清障会改票数，必须单独复制。
                z_shared = None
                slices = []
                for src in sources:
                    if src is None:
                        if z_shared is None:
                            z_shared = np.zeros((h, w))
                        slices.append(z_shared)
                    else:
                        slices.append(src[sv])
                n_g, n_o, o_n, o_m, g_n, o_mk = slices
                if veto is not None:
                    n_o = n_o.copy()
            else:
                z_shared = None
                dsts = []
                for src in sources:
                    if src is None:
                        if z_shared is None:
                            z_shared = np.zeros((h, w))
                        dsts.append(z_shared)
                    else:
                        dst = np.zeros((h, w))
                        if overlap:
                            dst[dv] = src[sv]
                        dsts.append(dst)
                n_g, n_o, o_n, o_m, g_n, o_mk = dsts
            if veto is not None and overlap:
                v, view = veto[sv], n_o[dv]
                self.ray_cleared_cells = int((v & (view > c.min_pts - 0.5)).sum())
                view[v] = 0.0
        # 权重 = 原始点数，min_pts 语义不变；累加器是整数加减，用 ±0.5 比较免得 1e-12 级残差翻转。
        # 扁平口径（历史规则）：只数格内总票数，看不见"这些票是几米外打的"。
        occ = ((n_o > c.min_pts - 0.5) & (n_o >= c.occ_ground_ratio * n_g)).astype(np.uint8)
        # BORDER_CONSTANT：默认的 reflect 会把图外沿的障碍格镜像回填，边缘一圈白送 3×3 支撑。
        occ = majority3(occ).astype(np.uint8)
        occ, restored, rejected = self._by_quality(occ, n_g, n_o, o_n, o_m, g_n, o_mk)
        g = assemble_labels(c, occ, restored, rejected, n_g)
        self._last_grid = (h, w)
        return NavGrid(g[::-1].copy(), GridMeta(c.res_m, (float(lo[0]), float(lo[1])), c.world_scale), _validated=True)

    def _repl_veto(self, dirty: set[int]) -> set[int]:
        """重访替换（见 ``MapperConfig.repl_clear``）：新关键帧按时间序各否决一次旧帧的障碍体素。

        因果：只用新帧入图那一刻的位姿。返回被改了作废掩码的旧关键帧（要重算 base、重新入累加器）。"""
        c = self.cfg
        new = sorted((k for k in dirty if k in self._t and k in self._rot
                      and k not in self._repl_seen and k not in self._outlier_keys
                      and self._pose_usable(k)), key=lambda k: self._t[k])
        if not new:
            return set()
        ids = np.array([k for k in self._pts if k in self._t and k not in self._outlier_keys
                        and self._pose_usable(k)], np.int64)
        if not len(ids):
            return set()
        ts = np.array([self._t[k] for k in ids])
        xy = np.array([self._pose[k][:2, 3] for k in ids]).reshape(-1, 2)
        reach = c.range_m + c.repl_r_m + 2.0 * c.res_m
        changed: set[int] = set()
        for k in new:
            self._repl_seen.add(k)
            b = self._kf_base(k)
            ux_raw, uy_raw = b[21]
            if not len(ux_raw):
                continue
            sx, sy = self._shift(k, b)
            ux, uy = ux_raw.astype(np.int64) + sx, uy_raw.astype(np.int64) + sy
            mg = int(c.repl_margin_cells)
            bx, by = int(ux.min()) - mg, int(uy.min()) - mg
            mw, mh = int(ux.max()) - bx + 1 + mg, int(uy.max()) - by + 1 + mg
            if not _grid_shape_ok(mw, mh):
                continue
            mask = np.zeros((mw, mh), bool)
            mask[ux - bx, uy - by] = True
            if mg > 0:
                # 新帧自己的障碍格膨胀 mg 格，从否决格里扣掉（新帧还没被否决过，b[3] 就是全量口径）。
                ox_raw, oy_raw, _ow = b[3]
                ox, oy = ox_raw.astype(np.int64) + sx - bx, oy_raw.astype(np.int64) + sy - by
                inb = (ox >= 0) & (oy >= 0) & (ox < mask.shape[0]) & (oy < mask.shape[1])
                om = np.zeros_like(mask)
                om[ox[inb], oy[inb]] = True
                om = cv2.dilate(om.astype(np.uint8), np.ones((2 * mg + 1, 2 * mg + 1), np.uint8)) > 0
                mask &= ~om
                if not mask.any():
                    continue
            near = (ts <= self._t[k] - c.repl_dt_s) & (np.hypot(*(xy - self._pose[k][:2, 3]).T) <= reach)
            for j in ids[near]:
                j = int(j)
                vox = self._repl_vox.get(j)
                if vox is None or vox[4] != self.cam_h:
                    if j not in self._rot:
                        continue
                    self._kf_base(j)
                    vox = self._repl_vox.get(j)
                    if vox is None:
                        continue
                vi, vx, vy, t0, _h = vox
                if not len(vi) or not _pose_xy_ok(t0, c.res_m):
                    continue
                d = (self._pose[j][:2, 3] - t0) / c.res_m
                cx = vx + (int(round(float(d[0]))) - bx)
                cy = vy + (int(round(float(d[1]))) - by)
                inb = (cx >= 0) & (cy >= 0) & (cx < mask.shape[0]) & (cy < mask.shape[1])
                hit = np.zeros(len(vi), bool)
                hit[inb] = mask[cx[inb], cy[inb]]
                if hit.any() and c.repl_max_w > 0:
                    # 按格汇总旧帧在命中格的障碍点权重；票多的格当实物，不否决。
                    hx, hy = cx[hit], cy[hit]
                    key = hx * mask.shape[1] + hy
                    uk, inv = np.unique(key, return_inverse=True)
                    wsum = np.bincount(inv, self._cnt[j][vi[hit]].astype(np.float64))
                    hit[np.flatnonzero(hit)[wsum[inv] >= c.repl_max_w]] = False
                if not hit.any():
                    continue
                keep = self._repl_keep.get(j)
                if keep is None:
                    keep = self._repl_keep[j] = np.ones(len(self._pts[j]), bool)
                keep[vi[hit]] = False
                self.repl_dropped_vox += int(hit.sum())
                # 扔 base（同步累加器时按新掩码重算一次）并同步失效射线缓存（避免与重算后 base 的 t0 失同步）；
                # 体素表就地删掉命中项，与重算出来的逐项相同，同一轮里后面的新帧不必再重算 j。_rot 不动。
                self._base.pop(j, None)
                self._ray.pop(j, None)
                m = ~hit
                self._repl_vox[j] = (vi[m], vx[m], vy[m], t0, _h)
                changed.add(j)
        return changed

    def _by_quality(self, base_occ: np.ndarray, n_g: np.ndarray, n_o: np.ndarray,
                    o_n: np.ndarray, o_m: np.ndarray, g_n: np.ndarray, o_mk: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """薄壳：规则本体在模块级 ``label_cells``（离线 ``offline_fusion`` 也走那一份）。

        保留这个方法名，是因为 ``research/tools/`` 下三个探针（``nav_audit`` / ``low_ceiling_nav`` /
        ``near_band_check``）用**继承覆写**它来截取入参出参——那是它们看生产路径的唯一窗口。
        规则本体一旦在这里和离线各写一份，就会漂移；实测过（见 ``label_cells`` 的 docstring）。
        """
        # 未启用近距单独判障时，候选之外的三种输出必然全为 False。
        # 大幅稀疏的图只取候选票数，密集图和特殊配置仍走整图规则。
        if (self.cfg.q_tiers and self.cfg.q_near_pts == 0
                and np.count_nonzero(base_occ) * 4 < base_occ.size):
            idx = np.nonzero(base_occ)
            labels = label_cells(self.cfg, base_occ[idx], n_g[idx], n_o[idx],
                                 o_n[idx], o_m[idx], g_n[idx], o_mk[idx])
            occ, restored, rejected = (np.zeros(base_occ.shape, bool) for _ in range(3))
            for dst, values in zip((occ, restored, rejected), labels):
                dst[idx] = values
            return occ, restored, rejected
        return label_cells(self.cfg, base_occ, n_g, n_o, o_n, o_m, g_n, o_mk)

    def coverage_counts(self) -> dict[str, Any] | None:
        """覆盖伴生网格的只读快照（**仅建图线程可调**，HTTP 侧消费下游快照）。

        total = near + far > 0 即"已观测格"；near = 近看（≤ cov_near_m）点数。
        布局与 _acc_g 相同：原点 ``lo``（格下标）、分辨率 ``res_m``（追踪米）。
        数组是引用不拷贝——调用方不得持有多轮更新之间的引用做写比较。"""
        if self._acc_g is None:
            return None
        self._sync_aux("coverage")
        near, far = self._aux_arr["_acc_near"], self._aux_arr["_acc_far"]
        if near is None or far is None:
            return None
        return {"near": near, "far": far,
                "lo": self._acc_lo, "res_m": float(self.cfg.res_m),
                "cov_near_m": float(self.cfg.cov_near_m)}

    def _cut_acc_into(self, acc: np.ndarray, out: np.ndarray) -> None:
        assert self._last_grid is not None and self._grid_lo is not None
        h, w = self._last_grid
        (ax, ay) = self._acc_lo
        lx, ly = self._grid_lo
        dh, dw = ly - ay, lx - ax
        s_lo, s_hi = max(0, dh), min(acc.shape[0], h + dh)
        c_lo, c_hi = max(0, dw), min(acc.shape[1], w + dw)
        if s_hi > s_lo and c_hi > c_lo:
            sub = acc[s_lo:s_hi, c_lo:c_hi]
            r0 = h - s_hi + dh                 # sub[-1] 翻转后落到 NavGrid 行 h-1-(s_hi-1+dh)
            out[r0:r0 + sub.shape[0], c_lo - dw:c_lo - dw + sub.shape[1]] = sub[::-1]

    def _cut_acc(self, acc: np.ndarray) -> np.ndarray:
        """把一个累加器（无翻转行序）裁成 ``NavGrid`` 行序（行 0 = 最大 y）。

        换算照 ``rasterize`` 的切片式抄：``n_g[R] = acc[R + (ly - ay)]``，再 ``g[::-1]``
        ⇒ NavGrid 行 = ``h-1-R``。**漏掉这个翻转不会报错，只会让旁路数据上下镜像**，
        看着还挺像回事——本文件里已经栽过两次，抽出来是为了别有第三次。
        """
        if self._last_grid is None or self._grid_lo is None:
            return np.zeros((0, 0))
        h, w = self._last_grid
        out = np.zeros((h, w), acc.dtype)
        self._cut_acc_into(acc, out)
        return out

    def band_counts(self) -> dict[str, Any] | None:
        """高度分带占用的只读快照（**仅建图线程可调**；旁路产物，不喂导航）。"""
        if not self.cfg.hi_bands or self._acc_g is None:
            return None
        self._sync_aux("bands")
        b0, b1, b2, b3 = (self._aux_arr[k] for k in ("_acc_b0", "_acc_b1", "_acc_b2", "_acc_b3"))
        if b1 is None:
            return None
        c = self.cfg
        return {"below": b0, "lo": b1, "mid": b2, "hi": b3,
                "lo_xy": self._acc_lo, "res_m": float(c.res_m),
                "edges_m": [float(-c.ground_tol_m), float(c.obst_top_m),
                            float(c.hi_band_m), float(c.hi_band_top_m)]}

    def band_grid(self) -> np.ndarray | None:
        """把分带计数按 NavGrid 布局裁好（4, h, w）。调用方按 ``res_m`` 乘回世界米。"""
        if not self.cfg.hi_bands or self._acc_g is None:
            return None
        self._sync_aux("bands")
        b0, b1, b2, b3 = (self._aux_arr[k] for k in ("_acc_b0", "_acc_b1", "_acc_b2", "_acc_b3"))
        if b1 is None:
            return None
        if self._last_grid is None or self._grid_lo is None:
            return np.zeros((4, 0, 0), b1.dtype)
        h, w = self._last_grid
        out = np.zeros((4, h, w), b1.dtype)
        for i, a in enumerate((b0, b1, b2, b3)):
            assert a is not None
            self._cut_acc_into(a, out[i])
        return out

    def cliff_grid(self) -> np.ndarray | None:
        """把深落差点计数（``h <= -cliff_drop_m``）按 NavGrid 布局裁好（h, w）。"""
        if not self.cfg.hi_bands or self._acc_g is None or self._acc_cliff is None:
            return None
        return self._cut_acc(self._acc_cliff)

    def surface_counts(self, *, need_h2: bool = True) -> dict[str, Any] | None:
        """头顶 ``obst_top_m`` 之上那张面的三个**可加矩**（旁路，不喂导航）。"""
        if not self.cfg.hi_bands or self._acc_g is None:
            return None
        self._sync_aux("surface")
        if need_h2:
            self._sync_aux("surface_h2")
        sbn, sbh, sbh2 = (self._aux_arr["_acc_sb_n"], self._aux_arr["_acc_sb_h"], self._aux_arr["_acc_sb_h2"])
        if sbh is None:
            return None
        return {"n": sbn, "sum_h": sbh, "sum_h2": sbh2,
                "lo_xy": self._acc_lo, "res_m": float(self.cfg.res_m),
                "above_m": float(self.cfg.obst_top_m)}

    def surface_grid(self, *, mean_only: bool = False) -> dict[str, np.ndarray] | None:
        """按 NavGrid 布局裁出独立数组。显示快照只需权重和平均高度，跳过二阶矩和标准差。"""
        sc = self.surface_counts(need_h2=not mean_only)
        if sc is None:
            return None
        keys = ("n", "sum_h") if mean_only else ("n", "sum_h", "sum_h2")
        out = {k: self._cut_acc(sc[k]) for k in keys}
        nz = out["n"] > 0.5
        n = np.where(nz, out["n"], 1.0)
        out["mean_h"] = np.where(nz, out["sum_h"] / n, np.nan)
        if mean_only:
            return {"n": out["n"], "mean_h": out["mean_h"]}
        out["sd_h"] = np.where(nz, np.sqrt(np.maximum(out["sum_h2"] / n - out["mean_h"] ** 2, 0.0)),
                               np.nan)
        return out


@dataclass
class Frontier:
    goal_xy_m: tuple[float, float]      # 导航系世界米，保证是可走中心格、与起点同区
    path_dist_m: float                  # 起点沿中心区的测地距离
    size_m: float                       # 边界长度（格数 × 格宽）

    def to_dict(self) -> dict[str, Any]:
        return {"goal_xy_m": [round(self.goal_xy_m[0], 3), round(self.goal_xy_m[1], 3)],
                "path_dist_m": round(self.path_dist_m, 2), "size_m": round(self.size_m, 2)}


def _geodesic(mask: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """中心区上的 8 邻域 Dijkstra（格为单位，由必选 Rust 内核释放 GIL 求解）；不可达为 inf。"""
    return nav_native.grid_geodesic(mask, start)


@lru_cache(maxsize=8)
def _frontier_ellipse_offsets(k: int) -> tuple[np.ndarray, np.ndarray]:
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    kr_off, kc_off = np.nonzero(ker > 0)
    return (kr_off - k).astype(np.int32), (kc_off - k).astype(np.int32)


def frontiers(ng: NavGrid, start_xy: tuple[float, float], *, min_size_m: float = 0.5,
              chunk_m: float = 1.5, reach_m: float = 0.6, start_snap_m: float = 0.5,
              limit: int = 8) -> list[Frontier]:
    """探索目标：观测 free 里紧挨 unknown 的边界，目标格取**可走中心区**里离边界 ≤ reach_m、
    且与起点连通的格。目标本身永远不在 unknown 里——走过去以后前面的 unknown 才会被看清。

    视野扇形的边界通常整圈连成一个分量；按 chunk_m 的方块切段，每段各出一个目标，
    否则只剩离起点最近的那一段（往往是身后），前方的边界永远不会被选中。"""
    snapped = ng.snap_to_center(start_xy, start_snap_m)
    if snapped is None:
        return []
    s, _ = snapped
    cw = ng.meta.cell_world_m
    g = ng.grid
    H, W = g.shape
    unk = (g == UNK).astype(np.uint8)
    touch = cv2.dilate(unk, np.ones((3, 3), np.uint8)) > 0
    edge = (g == FREE) & touch
    # 紧贴已确认悬崖/陡降封口（<= 0.45 m）的 FREE|UNK 边缘不生成探索前沿，彻底破除悬崖磁铁效应。
    cliff_m = getattr(ng, "cliff_mask", None)
    if cliff_m is not None and cliff_m.shape == g.shape and bool(cliff_m.any()):
        kc = max(1, int(math.ceil(0.45 / max(cw, 1e-6))))
        c_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kc + 1, 2 * kc + 1))
        near_cliff = cv2.dilate(cliff_m.astype(np.uint8), c_ker) > 0
        edge &= ~near_cliff
    n, lab = cv2.connectedComponents(edge.astype(np.uint8), connectivity=8)
    rr_e, cc_e = np.nonzero(lab > 0)
    if rr_e.size == 0:
        return []
    sizes = np.bincount(lab.ravel(), minlength=n)
    lab_e = lab[rr_e, cc_e]
    keep_comp = sizes[lab_e] * cw >= min_size_m
    if not bool(keep_comp.all()):
        rr_e, cc_e, lab_e = rr_e[keep_comp], cc_e[keep_comp], lab_e[keep_comp]
        if rr_e.size == 0:
            return []
    lbl_s = int(ng.labels[s])
    reach = ng.center & (ng.labels == lbl_s)
    if not bool((reach & (g == FREE)).any()):
        return []
    geo = _geodesic(reach, s)
    k = max(1, int(math.ceil(reach_m / cw)))
    kr_off, kc_off = _frontier_ellipse_offsets(k)
    big = float(np.finfo(np.float32).max)
    # 段 = (分量, 方块)；太碎的段（方块切角剩下的几格）并不单独出目标。
    blk = max(1, int(round(chunk_m / cw)))
    keys = lab_e.astype(np.int64) * 1_000_000 + (rr_e // blk) * 1000 + (cc_e // blk)
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    rr_s = rr_e[order]
    cc_s = cc_e[order]
    # 直接在 Rust 端按 g == FREE 过滤并返回 (d_min, argmin_r, argmin_c)，免整图 geo_f 拷贝与窗口二次扫描。
    eroded_e, arg_r, arg_c = nav_native.frontier_erode(
        geo, rr_s, cc_s, kr_off, kc_off, big, grid=g, free_val=FREE,
    )
    uniq, starts_i, counts = np.unique(keys_s, return_index=True, return_counts=True)
    min_seg_m = min(min_size_m, chunk_m / 3)
    best: dict[tuple[int, int], Frontier] = {}
    for _key, st, cnt in zip(uniq, starts_i, counts):
        if cnt * cw < min_seg_m:
            continue
        ev = eroded_e[st:st + cnt]
        d_min = ev.min()
        if d_min >= big:
            continue
        hits = np.flatnonzero(ev == d_min)
        hr = arg_r[st:st + cnt][hits]
        hc = arg_c[st:st + cnt][hits]
        if len(hits) == 1:
            rc = (int(hr[0]), int(hc[0]))
        else:
            best_i = int(np.argmin(hr.astype(np.int64) * W + hc.astype(np.int64)))
            rc = (int(hr[best_i]), int(hc[best_i]))
        if rc[0] < 0:
            continue
        f = Frontier(ng.to_world(rc), float(geo[rc]) * cw, float(cnt) * cw)
        if rc not in best or f.size_m > best[rc].size_m:     # 两段落到同一个目标格只留一个
            best[rc] = f
    out = sorted(best.values(), key=lambda f: f.path_dist_m)
    return out[:limit]


def _frontier_unk_heading(
    ng: NavGrid,
    here_xy: tuple[float, float],
    *,
    max_range_m: float = 4.5,
    n_rays: int = 36,
    min_vis_m2: float = 0.08,
) -> float | None:
    """从当前位置做一次 2D 视线射线扫描（遇 OCC 截断），返回可见 UNK 扇区的世界系朝向（rad）。

    仅在到达探索前沿时对单个位置调用（< 0.3 ms）；注意 NavGrid 行序 ``row0 = max_y``，
    因此世界角 ``theta``（+x 逆时针）对应 ``dc = +cos(theta), dr = -sin(theta)``。
    周边无可见未知区（如全 FREE 合成图或被实墙围死）返回 ``None``。
    """
    rc = ng.to_cell(here_xy)
    if not ng.inside(rc):
        return None
    g = ng.grid
    if not bool((g == UNK).any()):
        return None
    h, w = g.shape
    cw = max(float(ng.meta.cell_world_m), 1e-6)
    max_cells = max(2, min(120, int(round(float(max_range_m) / cw))))
    angles = np.linspace(0.0, 2.0 * math.pi, int(n_rays), endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    steps = np.arange(1, max_cells + 1, dtype=np.float32)
    r0, c0 = int(rc[0]), int(rc[1])
    rr = np.rint(r0 - sin_a[:, None] * steps[None, :]).astype(np.int32)
    cc = np.rint(c0 + cos_a[:, None] * steps[None, :]).astype(np.int32)
    oob = (rr < 0) | (rr >= h) | (cc < 0) | (cc >= w)
    rr_c = np.clip(rr, 0, h - 1)
    cc_c = np.clip(cc, 0, w - 1)
    vals = np.where(oob, OCC, g[rr_c, cc_c])
    blocked = np.cumsum(vals == OCC, axis=1) > 0
    vis_unk = (vals == UNK) & (~blocked)
    if not bool(vis_unk.any()):
        return None
    vr = rr_c[vis_unk]
    vc = cc_c[vis_unk]
    uniq_cells = int(np.unique(vr.astype(np.int64) * w + vc.astype(np.int64)).size)
    if uniq_cells * cw * cw < float(min_vis_m2):
        return None
    ray_w = vis_unk.sum(axis=1).astype(np.float64)
    sx = float(np.dot(ray_w, cos_a))
    sy = float(np.dot(ray_w, sin_a))
    if sx * sx + sy * sy <= 1e-9:
        best_i = int(np.argmax(ray_w))
        return float(NavSession._wrap_rad(float(angles[best_i])))
    return float(math.atan2(sy, sx))


def _point_to_polyline_dist_m(pt: np.ndarray, poly: np.ndarray) -> float:
    """点到 2D 折线的最短欧氏距离（米）。"""
    if len(poly) == 0:
        return math.inf
    if len(poly) == 1:
        return float(math.hypot(float(pt[0] - poly[0, 0]), float(pt[1] - poly[0, 1])))
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ab_len2 = np.einsum("ij,ij->i", ab, ab)
    ap = pt - a
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ab_len2 > 1e-12, np.einsum("ij,ij->i", ap, ab) / ab_len2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    d2 = np.einsum("ij,ij->i", pt - proj, pt - proj)
    return float(math.sqrt(max(0.0, float(np.min(d2)))))


def _sample_follower_ahead(follower: Any, start_s: float, horizon_m: float, step_m: float = 0.25) -> list[np.ndarray]:
    """沿 PathFollower 从 start_s 起向前采样 horizon_m 内的 2D 点列。"""
    length = float(getattr(follower, "length_m", 0.0) or 0.0)
    point_at = getattr(follower, "_point_at", None)
    if not callable(point_at):
        return []
    s0 = max(0.0, min(length, float(start_s)))
    s1 = max(s0, min(length, s0 + max(0.25, float(horizon_m))))
    pts: list[np.ndarray] = [np.asarray(point_at(s0), dtype=float)]
    s = s0 + step_m
    while s < s1 - 1e-6:
        pts.append(np.asarray(point_at(s), dtype=float))
        s += step_m
    if s1 > s0 + 1e-6:
        pts.append(np.asarray(point_at(s1), dtype=float))
    return pts


def _project_point_arc_s(pt: np.ndarray, poly: np.ndarray) -> float:
    """将 2D 点投影到折线上并返回最近点对应的弧长 s（米）。"""
    if len(poly) <= 1:
        return 0.0
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    seg_len = np.linalg.norm(ab, axis=1)
    ab_len2 = seg_len * seg_len
    ap = pt - a
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ab_len2 > 1e-12, np.einsum("ij,ij->i", ap, ab) / ab_len2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    d2 = np.einsum("ij,ij->i", pt - proj, pt - proj)
    idx = int(np.argmin(d2))
    cum = float(np.sum(seg_len[:idx])) if idx > 0 else 0.0
    return cum + float(t[idx] * seg_len[idx])


def _paths_equivalent_ahead(
    prev_follower: Any,
    new_follower: Any,
    *,
    horizon_m: float = 3.6,
    tol_m: float = 0.28,
    check_goal_end: bool = True,
) -> bool:
    """判断常规地图刷新产生的新路径在未来 horizon_m 内是否仍与旧路径几何重合（<= tol_m）。

    仅比较前方视距内的对称折线距离（goto 模式额外校验终点重合，explore 模式允许前方推进的前沿终点延伸）：
    真正绕新障碍（侧移 > tol_m）或换方向时返回 False 让 ARDY 立刻换道；常规关键帧建图推进/微抖时返回 True
    以保持 path_id 稳定不断步。
    """
    prev_path = getattr(prev_follower, "path", None)
    new_path = getattr(new_follower, "path", None)
    if prev_path is None or new_path is None or len(prev_path) < 1 or len(new_path) < 1:
        return False
    prev_arr = np.asarray(prev_path, dtype=float).reshape(-1, 2)
    new_arr = np.asarray(new_path, dtype=float).reshape(-1, 2)
    if check_goal_end:
        if float(math.hypot(float(prev_arr[-1, 0] - new_arr[-1, 0]), float(prev_arr[-1, 1] - new_arr[-1, 1]))) > tol_m:
            return False
    prev_prog = float(getattr(prev_follower, "_progress", 0.0) or 0.0)
    prev_len = float(getattr(prev_follower, "length_m", 0.0) or 0.0)
    new_len = float(getattr(new_follower, "length_m", 0.0) or 0.0)
    if check_goal_end:
        prev_ahead_s = prev_prog
        eff_horizon = horizon_m
    else:
        # explore 后台重规划耗时期间角色可能已前进 0.3-0.5 m；将新路径起点投影回旧路径，
        # 只在双方共享的前方重叠走廊（>=0.45 m）内比对，避免旧起点滞后或前沿前移造成误判。
        prev_ahead_s = max(prev_prog, _project_point_arc_s(new_arr[0], prev_arr))
        eff_horizon = min(horizon_m, max(0.0, prev_len - prev_ahead_s), new_len)
        if eff_horizon < 0.45:
            return False
    prev_start_s = max(0.0, prev_ahead_s - 0.5)
    prev_rem_pts = _sample_follower_ahead(prev_follower, prev_start_s, max(eff_horizon + 1.0, prev_len - prev_start_s))
    prev_rem_poly = np.asarray(prev_rem_pts, dtype=float).reshape(-1, 2) if prev_rem_pts else prev_arr
    new_pts = _sample_follower_ahead(new_follower, 0.0, eff_horizon)
    if not new_pts:
        return False
    for pt in new_pts:
        if _point_to_polyline_dist_m(pt, prev_rem_poly) > tol_m:
            return False
    # 反向抽查旧路径前方是否被新路径绕开（防止新路径拐大弯而首尾恰好相近）
    prev_ahead_pts = _sample_follower_ahead(prev_follower, prev_ahead_s, eff_horizon)
    for pt in prev_ahead_pts:
        if _point_to_polyline_dist_m(pt, new_arr) > tol_m:
            return False
    return True


class NavSession:
    """增量地图上的"去某处 / 探索"会话：每次地图更新（新关键帧或回环）都重新栅格化、
    重新规划、换一个新的跟随器。

    * 目标挂在最近关键帧上（``KeyframeGridMapper.anchor``），回环挪动地图系后目标跟着走；
    * 探索模式下目标是 frontier，每次更新重选，但 ``keep_m`` 内还有 frontier 就不换，免得来回摆；
    * 估计位姿 ``est`` 与 ``PathFollower.step`` 同格式（导航系世界米），由调用方给——在线建图时
      就是 OSC 门控过的当前 SLAM 位姿，回环后它和地图一起跳。
    """

    # 卡住多久之后放弃「原地等」，改成原地扫描换视角。
    # 依据：三个停住状态（local_obstacle / blocked / wait_map）里 **只有 off_path 会触发重规划**，
    # 另三个只能等外部条件自己变好；而站着不动时补帧看到的是同一批几何，图不会变好。
    # 扫描能把前向近距锥（along < 0.927、|lat| < 0.331 追踪米，半角 19.7°）扫出去，
    # 且 kf_turn_deg = 25° ⇒ 扫 180° 约出 7 个新视角关键帧 ⇒ 图真的会变。
    STALL_S = 2.5               # s；scan_turn_rate 30°/s ⇒ 75°，足够把前向锥扫开
    STALL_SCAN_S = 6.0          # 一次扫描最多持续多久（30°/s ⇒ 180°）
    STALL_SCAN_TURNS = 3        # 扫满几轮还是同一个卡法就放弃（避免永久原地转圈）
    # 扫描 N 轮仍卡 ⇒ 把挡路的那块临时标成障碍，逼 A* 绕路。
    # 为什么需要它：扫描只换「观测」，不换「选项」。
    # 如果障碍真的在必经之路上，A* 转完回来还会规划同一条路，再停一次——
    # 只是从「静默卡死」变成「转几圈再卡死」。临时障碍改的是搜索空间本身。
    BLOCK_TTL_S = 30.0          # 临时障碍存活多久（秒）；过期自动消失，不留永久疤痕
    BLOCK_R_M = 0.45            # 标记半径（世界米）；比 radius_m 0.25 宽，留出贴边通过余量
    MIN_EXPLORE_DIST_M = 0.65   # 探索前沿最小路径距离（世界米），避免选到 0.18 m 贴脸点触发 arrived->replan 活锁
    PREF_EXPLORE_DIST_M = 1.40  # 优先选 >= 1.4 m 的远处/宽阔前沿（无远前沿时再回退到 MIN_EXPLORE_DIST_M），减少原地补小缝
    FRONTIER_BLACKLIST_R_M = 1.6      # 已到访/无进展/不可达前沿的局部冷却半径（世界米）
    FRONTIER_BLACKLIST_TTL_S = 90.0   # 前沿冷却时长（秒）；到期自动恢复，避免永久漏图
    FRONTIER_NEAR_VISITED_M = 1.05    # 接近当前目标该距离内若目标消失/缩至贴脸，记为已看过并冷却
    FRONTIER_STALE_S = 12.0           # 持续追同一前沿超过该时长且既未逼近也未增图，拉黑换目标
    FRONTIER_STALE_GAIN_M2 = 2.0      # 判定“正在增图”的最小 observed_free_m2 增量
    FRONTIER_STALE_CLOSE_M = 0.8      # 判定“正在逼近”的最小距离缩短量
    FRONTIER_LOCK_RATIO = 0.25        # 目标粘性：当前目标得分 >= 0.25 * best 时不中途换目标（新目标需 >=4× 更优）
    # 探索长尾收敛：已探面积达到下限后，若持续行走与计时均超阈且有效增图不足、
    # 且已有足够比例前沿被拉黑，则停止空转并报 done / explore_saturated。
    EXPLORE_SAT_MIN_FREE_M2 = 20.0
    EXPLORE_SAT_GAIN_M2 = 4.0
    EXPLORE_SAT_GAIN_FRAC = 0.02
    EXPLORE_SAT_DIST_M = 40.0
    EXPLORE_SAT_MIN_S = 45.0
    EXPLORE_SAT_MAX_EDGE_M = 3.5      # 用 FREE↔UNK 实际边界长（非含外墙外侧 UNK 的 box 面积）判是否仍有宽敞未知口
    EXPLORE_SAT_HARD_DIST_M = 60.0    # 兜底：即使仍有较长边界或密集家具小缝，走满 60 m / 70 s 无增图仍收敛
    EXPLORE_SAT_HARD_MIN_S = 70.0
    EXPLORE_SAT_MIN_BL = 3
    EXPLORE_SAT_MIN_BL_FRAC = 0.25
    EXPLORE_SAT_HARD_MIN_BL = 2
    LOCAL_TURN_ALIGN_RAD = math.radians(20.0)   # local_stop 下仍允许原地转向目标，直到落入前向近距锥（~20°）
    LOCAL_TURN_MAX_S = 4.0                      # 单次 local_stop 原地转向兜底上限（防冻结朝向桩无限转）
    STALL_DETOUR_TURNS = 2                      # 扫描预算耗尽后，原地最多允许向几个新绕行方向尝试转身（防 360° 死角抖动）
    BLOCKED_HEADING_RAD = math.radians(35.0)    # 刚被近距障碍堵死的方向扇区半角；扫开后禁止原地 turning 立刻折返
    CLIFF_MARGIN_M = 0.30                       # 悬崖/跌落危险区相对普通墙的额外护栏退让（总计 ~0.55 m）
    CLIFF_MIN_PTS = 8                           # 单格深落差点封口门槛（叠 3×3 多数滤波，避免零星噪点误封）
    VOID_BLACKLIST_R_M = 2.4                    # 实测陡降/虚空崖边的前沿排斥半径（世界米）
    VOID_BLACKLIST_TTL_S = 180.0                # 虚空崖边前沿排斥时长（秒）
    # 到达前沿后若当前面朝方向偏离可见 UNK 扇区 > 25°，先原地温和转向未知区看一眼（上限 2 s）
    # 再判定增图与黑名单，避免侧身掠过门洞时未看清房间就直接拉黑（实机回放探索覆盖 +5.7 pt）。
    FRONTIER_PEEK_MIN_ERR_RAD = math.radians(25.0)
    FRONTIER_PEEK_DONE_ERR_RAD = math.radians(18.0)
    FRONTIER_PEEK_MAX_S = 2.0
    FRONTIER_PEEK_MAX_RATE_RAD = math.radians(70.0)
    FRONTIER_PEEK_DRIFT_M = 0.65

    def __init__(self, mapper: KeyframeGridMapper, *, radius_m: float = 0.25,
                 keep_m: float = 1.8, follow_cfg: Any = None,
                 request_update: Callable[[], Any] | None = None,
                 prior: Callable[[], Any] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 explore_speed_scale: float = 1.0,
                 goto_speed_scale: float = 1.0,
                 explore_pause_s: float = 0.0) -> None:
        self.mapper = mapper
        self.radius_m = radius_m
        self.keep_m = keep_m
        self.follow_cfg = follow_cfg
        self.explore_speed_scale = float(explore_speed_scale)
        self.goto_speed_scale = float(goto_speed_scale)
        self.explore_pause_s = max(0.0, float(explore_pause_s))
        # 卡住检测用的时钟。注入是为了让测试不用真等 2.5 s。
        self._clock = clock
        self._stuck_since: float | None = None
        self._stuck_key: tuple[str, str] | None = None
        self._scan_turn_since: float | None = None
        self._scan_turn_accum_s: float = 0.0
        self._scan_budget = self.STALL_SCAN_TURNS
        # 临时障碍：[(x_world, y_world, expires_at), ...]，导航系世界米。
        # 只在「扫描也用完了还是卡」时才写，且带 TTL —— 不留永久疤痕。
        self._blocks: list[tuple[float, float, float]] = []
        self._block_meta: list[tuple[int, tuple[float, float, float]]] = []
        self._next_block_id = 1
        self._blocks_painted = 0      # 上一轮涂了几格（诊断用）
        self._block_marked_for: tuple[str, str] | None = None
        self._stuck_xy: tuple[float, float] | None = None
        self._stuck_fwd: tuple[float, float] | None = None
        self._blocked_fwd: tuple[float, float] | None = None
        self._blocked_xy: tuple[float, float] | None = None
        self._blocked_until: float = -math.inf
        self._local_turn_since: float | None = None
        self._local_turn_sign: float = 0.0
        self._detour_turns_left = self.STALL_DETOUR_TURNS
        self._detour_turn_th: float | None = None
        self._detour_turn_since: float | None = None
        self._exhausted_bl_done = False
        self._last_xy: tuple[float, float] | None = None
        self._last_fwd: tuple[float, float] | None = None
        # 跨会话世界先验（P0.3b）：callable 返回已投影到本会话帧的 ``nav_prior.PriorOverlay``，
        # 没有 gauge / 过不了质量闸时返回 None —— 先验一格不许用（见 backend/nav_prior.py）。
        self.prior = prior
        # 在线增量 3D 语义硬危险区刷写器：callable(ng) -> 刷入格数（在 ng.build 之前执行，不改 compute 签名）。
        self.hazard_stamper: Callable[[NavGrid], int] | None = None
        # 跌落/悬崖记录：[(x_world, y_world, radius_m), ...]，本会话内持久刷为 OCC 且不随临时块撤回，防再次掉同一处。
        self._fall_hazards: list[tuple[float, float, float]] = []
        # 物理碰壁/玻璃墙/空气墙记忆：[(x_world, y_world, radius_m, hits), ...]。
        # hits >= 2 时在本会话内持久刷为 OCC（不随临时块撤回）；若身体实际穿过去则自动清除。
        self._bump_barriers: list[tuple[float, float, float, int]] = []
        # 已到访/无进展/不可达前沿冷却表（explore_lite 风格黑名单）：[(anchor_or_None, fallback_xy, expires_at), ...]。
        # 挂关键帧锚点以便随回环平移，且跨连续 explore() 调用保留，防止在封不死的角落反复画圈。
        self._frontier_bl: list[tuple[Any, tuple[float, float], float]] = []
        # 悬崖/虚空边缘的大半径前沿排斥表：[(anchor_or_None, fallback_xy, expires_at, radius_m), ...]。
        self._void_bl: list[tuple[Any, tuple[float, float], float, float]] = []
        self._last_observed_free_m2: float = 0.0
        self._exp_target_since: float | None = None
        self._exp_target_free_m2: float | None = None
        self._exp_target_dist_m: float | None = None
        self._exp_sat_free_m2: float | None = None
        self._exp_sat_dist_m: float = 0.0
        self._exp_sat_s: float = 0.0
        self._exp_sat_step_xy: tuple[float, float] | None = None
        self._exp_sat_step_t: float | None = None
        self._pause_until: float = -math.inf
        self._peek_target_th: float | None = None
        self._peek_until: float = -math.inf
        self._peek_origin_xy: tuple[float, float] | None = None
        self._peek_goal_xy: tuple[float, float] | None = None
        self._peek_goal_anc: Any = None
        self._peek_start_free_m2: float | None = None
        self._peek_turn_sign: float = 0.0
        # 给了就异步：跟随器要重规划 / 到达 frontier 时只发请求，由建图线程去算；
        # 不给（离线回放、测试）就当场 on_map_update。
        self.request_update = request_update
        self.ng: NavGrid | None = None
        self.mode = "idle"          # idle / goto / explore / done
        self._anchor: tuple[int, tuple[float, float]] | None = None
        self._goal_req: tuple[float, float] | None = None   # goto 的原始目标，建图线程下次更新时挂锚
        self._route_anchors: list[Any] = []                 # 多航点路线的有序锚点链（含终点）
        self._route_req: list[tuple[float, float]] | None = None
        self._gen = 0               # 意图（goto/explore/cancel/到达）每变一次 +1；过期的规划结果丢弃
        self._applied_gen = -1      # 最近一次 apply 成功提交的意图代数，用于识别同目标常规刷新
        self._awaiting = False      # 已请求异步重规划、结果还没回来
        self._arriving = False      # 两阶段到达：已进入容差，等待停稳确认后再清目标
        self._turning_in_place = False  # 跨异步重规划保留原地转向滞回（即使 follower 暂置为 None）
        self.defer_goto_arrival = False  # 由在线层按需置位，保持 step(est, local_stop=...) 两参签名兼容测试桩
        self.dynamic_turn_in_place_rad: float | None = None  # 开阔巡航临时放宽中大弯原地转入门槛（None=默认 50°）
        self.follower: Any = None
        self.contract: Any = None
        self.last: dict[str, Any] = {}
        # 上一次 compute 的分段耗时（毫秒）。rasterize/build/plan/... 面板与诊断用。
        self.last_timing: dict[str, float] = {}

    @property
    def _s(self) -> float:
        return self.mapper.cfg.world_scale

    def _resolve(self, anchor: tuple[int, tuple[float, float]] | None) -> tuple[float, float] | None:
        if anchor is None:
            return None
        p = self.mapper.resolve(anchor)
        return None if p is None else (p[0] * self._s, p[1] * self._s)

    def goal_xy(self) -> tuple[float, float] | None:
        """当前目标（导航系世界米），已按最新关键帧位姿解析；goto 还没挂锚时返回原始目标。"""
        if self._anchor is None:
            return self._goal_req
        return self._resolve(self._anchor)

    def _anchor_of(self, xy_world: tuple[float, float]) -> tuple[int, tuple[float, float]] | None:
        return self.mapper.anchor((xy_world[0] / self._s, xy_world[1] / self._s))

    def _reset_stall(self, *, reset_budget: bool = True) -> None:
        self._stuck_since = None
        self._stuck_key = None
        self._stuck_fwd = None
        self._scan_turn_since = None
        self._scan_turn_accum_s = 0.0
        self._local_turn_since = None
        self._local_turn_sign = 0.0
        if reset_budget:
            self._scan_budget = self.STALL_SCAN_TURNS
            self._block_marked_for = None
            self._stuck_xy = None
            self._blocked_fwd = None
            self._blocked_xy = None
            self._blocked_until = -math.inf
            self._detour_turns_left = self.STALL_DETOUR_TURNS
            self._detour_turn_th = None
            self._detour_turn_since = None
            self._exhausted_bl_done = False

    def _intent(self, mode: str, anchor: Any = None, goal_req: tuple[float, float] | None = None) -> None:
        self.mode, self._anchor, self._goal_req, self.follower = mode, anchor, goal_req, None
        self._route_anchors = []
        self._route_req = None
        self._gen += 1
        self._awaiting = mode in ("goto", "explore")
        self._arriving = False
        self._turning_in_place = False
        self._reset_stall(reset_budget=True)
        self._set_blocks([])
        self._exp_target_since = None
        self._exp_target_free_m2 = None
        self._exp_target_dist_m = None
        self._pause_until = -math.inf
        self._clear_frontier_peek()

    def _clear_frontier_peek(self) -> None:
        self._peek_target_th = None
        self._peek_until = -math.inf
        self._peek_origin_xy = None
        self._peek_goal_xy = None
        self._peek_goal_anc = None
        self._peek_start_free_m2 = None
        self._peek_turn_sign = 0.0

    def _reset_explore_sat(self) -> None:
        self._exp_sat_free_m2 = None
        self._exp_sat_dist_m = 0.0
        self._exp_sat_s = 0.0
        self._exp_sat_step_xy = None
        self._exp_sat_step_t = None

    def goto(self, xy_world: tuple[float, float]) -> None:
        self._reset_explore_sat()
        self._intent("goto", goal_req=(float(xy_world[0]), float(xy_world[1])))

    def goto_route(self, waypoints_world: Sequence[Sequence[float]]) -> None:
        """多航点自主轨迹：按序经由 2..8 个途经锚点，由底层 A* 胶合为单条连续平滑路径。"""
        pts: list[tuple[float, float]] = []
        for raw in waypoints_world:
            if not isinstance(raw, (list, tuple)) or len(raw) < 2:
                continue
            x, y = float(raw[0]), float(raw[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            if pts and math.hypot(x - pts[-1][0], y - pts[-1][1]) < 0.35:
                continue
            pts.append((x, y))
            if len(pts) >= 8:
                break
        if not pts:
            raise ValueError("waypoints_empty")
        if len(pts) == 1:
            self.goto(pts[0])
            return
        self._reset_explore_sat()
        self._intent("goto", goal_req=pts[-1])
        self._route_req = pts

    def explore(self) -> None:
        if self.mode == "done":
            self._reset_explore_sat()
        self._intent("explore")

    def cancel(self) -> None:
        self._exp_sat_step_xy = None
        self._exp_sat_step_t = None
        self._intent("idle")

    def clear_frontier_blacklist(self) -> None:
        """清空探索前沿冷却表（如手动重扫或切新区域时调用）。"""
        self._frontier_bl.clear()
        self._void_bl.clear()
        self._reset_explore_sat()

    def blacklist_void_edge(
        self,
        xy: tuple[float, float],
        *,
        radius_m: float | None = None,
        ttl_s: float | None = None,
        now: float | None = None,
    ) -> None:
        """将实测陡降/虚空崖边加入大半径探索前沿排斥表，防止探索器沿悬崖横向一步步擦边。"""
        x, y = float(xy[0]), float(xy[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        t_now = float(self._clock()) if now is None else float(now)
        r = max(0.8, float(self.VOID_BLACKLIST_R_M if radius_m is None else radius_m))
        exp = t_now + max(10.0, float(self.VOID_BLACKLIST_TTL_S if ttl_s is None else ttl_s))
        if self._void_bl:
            self._void_bl = [e for e in self._void_bl if e[2] > t_now]
        for i, (anc, fb, old_exp, old_r) in enumerate(self._void_bl):
            px, py = (self._resolve(anc) or fb) if anc is not None else fb
            if math.hypot(px - x, py - y) <= 0.8:
                self._void_bl[i] = (anc, (x, y), max(old_exp, exp), max(old_r, r))
                return
        self._void_bl.append((self._anchor_of((x, y)), (x, y), exp, r))
        if len(self._void_bl) > 32:
            self._void_bl = self._void_bl[-32:]

    def _resolved_void_bl(self, now: float) -> list[tuple[float, float, float]]:
        out: list[tuple[float, float, float]] = []
        for anc, fb, exp, r in self._void_bl:
            if exp <= now:
                continue
            p = self._resolve(anc) if anc is not None else None
            px, py = fb if p is None else p
            out.append((float(px), float(py), float(r)))
        return out

    def _prune_frontier_bl(self, now: float) -> None:
        if self._frontier_bl:
            self._frontier_bl = [e for e in self._frontier_bl if e[2] > now]

    def _blacklist_frontier(self, xy: tuple[float, float], now: float, *,
                            ttl_s: float | None = None, anchor: Any = None) -> None:
        x, y = float(xy[0]), float(xy[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        self._prune_frontier_bl(now)
        exp = float(now) + (float(self.FRONTIER_BLACKLIST_TTL_S) if ttl_s is None else float(ttl_s))
        for i, (anc, fb, old_exp) in enumerate(self._frontier_bl):
            px, py = (self._resolve(anc) or fb) if anc is not None else fb
            if math.hypot(px - x, py - y) <= 0.6:
                self._frontier_bl[i] = (anc, (x, y), max(old_exp, exp))
                return
        anc_new = anchor if anchor is not None else self._anchor_of((x, y))
        self._frontier_bl.append((anc_new, (x, y), exp))
        if len(self._frontier_bl) > 64:
            self._frontier_bl = self._frontier_bl[-64:]

    def _resolved_frontier_bl(self, now: float) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for anc, fb, exp in self._frontier_bl:
            if exp <= now:
                continue
            p = self._resolve(anc) if anc is not None else None
            out.append(fb if p is None else p)
        return out

    @staticmethod
    def _frontier_score(f: Frontier, lu: float, le: float, cl: float,
                        here: tuple[float, float], cur_th: float | None, min_d: float) -> float:
        """统一的前沿价值打分（explore 选点与 major_frontiers 共享）。"""
        sz = max(0.2, min(float(f.size_m), 4.0))
        eff_sz = max(sz, min(le * 0.65, 5.0))
        dm = max(min_d, float(f.path_dist_m))
        turn_pen = 1.0
        if cur_th is not None:
            dx = float(f.goal_xy_m[0]) - float(here[0])
            dy = float(f.goal_xy_m[1]) - float(here[1])
            if dx * dx + dy * dy > 1e-6:
                ang = abs(NavSession._wrap_rad(math.atan2(dy, dx) - cur_th))
                turn_pen = 1.0 + 0.5 * (ang / math.pi)
        # 合成全 FREE 单测中 lu=0，退化为纯 size/dist/turn；实图里大块 UNK 门口显著优于角落小缝。
        unk_gain = 1.0 if lu <= 1e-6 else (0.5 + min(lu, 10.0)) ** 0.55
        if cl <= 0.0:
            clr_gain = 1.0
        elif cl < 0.42:
            # 强抑制窄缝死角（通道宽 < 0.84 m，如桌椅腿缝），避免探索主动钻进难转身的小空间。
            clr_gain = 0.12 + 0.58 * ((cl / 0.42) ** 2)
        else:
            clr_gain = 0.7 + 0.3 * min(cl / 0.8, 1.5)
        return (eff_sz ** 1.15) * unk_gain * clr_gain / ((dm + 5.0) * turn_pen)

    @staticmethod
    def _frontier_metrics(ng: NavGrid, fs: Sequence[Frontier]) -> list[tuple[float, float, float]]:
        """批量计算每个前沿邻域（±1.6 m 窗口）的 (local_unk_m2, local_edge_m, clearance_m)。

        只做两次整图 cv2.boxFilter（< 1 ms），避免受 1.5 m chunk 切片边界和整图外围同一块 UNK 连通域干扰。
        """
        if not fs:
            return []
        g = ng.grid
        cw = max(float(ng.meta.cell_world_m), 1e-6)
        kr = max(1, min(64, int(round(1.6 / cw))))
        ksize = (2 * kr + 1, 2 * kr + 1)
        unk_u8 = (g == UNK).astype(np.uint8)
        edge_u8 = ((g == FREE) & (cv2.dilate(unk_u8, np.ones((3, 3), np.uint8)) > 0)).astype(np.uint8)
        unk_sum = cv2.boxFilter(unk_u8, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        edge_sum = cv2.boxFilter(edge_u8, cv2.CV_32F, ksize, normalize=False, borderType=cv2.BORDER_CONSTANT)
        clr_arr = getattr(ng, "clearance", None)
        cw2 = cw * cw
        out: list[tuple[float, float, float]] = []
        for f in fs:
            rc = ng.to_cell(f.goal_xy_m)
            if not ng.inside(rc):
                out.append((0.0, 0.0, 0.0))
                continue
            r, c = int(rc[0]), int(rc[1])
            lu = float(unk_sum[r, c]) * cw2
            le = float(edge_sum[r, c]) * cw
            cl = float(clr_arr[r, c]) if (clr_arr is not None and math.isfinite(float(clr_arr[r, c]))) else 0.0
            out.append((lu, le, cl))
        return out

    def add_fall_hazard(self, x_world: float, y_world: float, radius_m: float = 0.55) -> None:
        """记录跌落前的悬崖/边缘圆盘（世界米），后续规划不再走回同一落点（上限 16 个）。"""
        if not (math.isfinite(x_world) and math.isfinite(y_world) and math.isfinite(radius_m) and radius_m > 0.05):
            return
        pt = (float(x_world), float(y_world), float(radius_m))
        for ox, oy, _ in self._fall_hazards:
            if math.hypot(ox - pt[0], oy - pt[1]) < 0.35:
                return
        self._fall_hazards.append(pt)
        if len(self._fall_hazards) > 16:
            self._fall_hazards = self._fall_hazards[-16:]

    def _stamp_cliff_drops(
        self,
        ng: NavGrid,
        cliff_grid: np.ndarray | None,
        here: tuple[float, float] | None,
        cliff_mask: np.ndarray,
    ) -> int:
        """将建图累计观测到的深落差（``h <= -cliff_drop_m``）未知格封口为悬崖 OCC，并写入 cliff_mask。

        仅封口 ``ng.grid == UNK`` 格（绝不覆写已观测平地 FREE）且施加 3×3 多数滤波，排除零星噪点。
        """
        if cliff_grid is None or cliff_grid.shape != ng.grid.shape:
            return 0
        thr = max(float(self.CLIFF_MIN_PTS), float(self.mapper.cfg.min_pts)) - 0.5
        raw = (cliff_grid >= thr) & (ng.grid == UNK)
        if not bool(raw.any()):
            return 0
        sealed = majority3(raw) & (ng.grid == UNK)
        if here is not None and bool(sealed.any()):
            rc = ng.to_cell(here)
            if ng.inside(rc):
                cw = max(float(ng.meta.cell_world_m), 1e-6)
                k = max(1, int(math.ceil((float(self.radius_m) + 0.10) / cw)))
                r0, r1 = max(0, rc[0] - k), min(ng.grid.shape[0], rc[0] + k + 1)
                c0, c1 = max(0, rc[1] - k), min(ng.grid.shape[1], rc[1] + k + 1)
                sealed[r0:r1, c0:c1] = False
        cnt = int(np.count_nonzero(sealed))
        if cnt > 0:
            ng.grid[sealed] = OCC
            cliff_mask |= sealed
        return cnt

    def _stamp_fall_hazards(self, ng: NavGrid, here: tuple[float, float] | None,
                            hazards: Sequence[tuple[float, float, float]],
                            *, cliff_mask: np.ndarray | None = None) -> int:
        if not hazards:
            return 0
        cw = ng.meta.cell_world_m
        hx_cur = float(here[0]) if here is not None else 0.0
        hy_cur = float(here[1]) if here is not None else 0.0
        painted = 0
        for x, y, r in hazards:
            # 绝不盖住当前身体脚下（防止把刚重生的出生点锁死）
            if here is not None and math.hypot(x - hx_cur, y - hy_cur) <= r + self.radius_m + 0.05:
                continue
            rc = ng.to_cell((x, y))
            if not ng.inside(rc):
                continue
            k = max(1, int(math.ceil(r / max(cw, 1e-6))))
            r0, c0 = max(0, rc[0] - k), max(0, rc[1] - k)
            r1 = min(ng.grid.shape[0], rc[0] + k + 1)
            c1 = min(ng.grid.shape[1], rc[1] + k + 1)
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    wx, wy = ng.to_world((rr, cc))
                    if math.hypot(wx - x, wy - y) <= r:
                        if cliff_mask is not None:
                            cliff_mask[rr, cc] = True
                        if ng.grid[rr, cc] != OCC:
                            ng.grid[rr, cc] = OCC
                            painted += 1
        return painted

    def note_physical_bump(
        self,
        x_world: float,
        y_world: float,
        *,
        radius_m: float = 0.35,
        promote_hits: int = 2,
    ) -> bool:
        """记录物理碰壁点（空气墙/玻璃/细栏杆）；同位置累计命中或 promote_hits<=1 时升级为会话级持久 OCC。

        返回当前该碰壁点是否已激活（``hits >= 2``）。上限 24 个。
        """
        if not (math.isfinite(x_world) and math.isfinite(y_world)
                and math.isfinite(radius_m) and radius_m > 0.05):
            return False
        x, y = float(x_world), float(y_world)
        r = min(max(float(radius_m), 0.15), 0.85)
        immediate = int(promote_hits) <= 1
        for i, (ox, oy, orad, hits) in enumerate(self._bump_barriers):
            if math.hypot(ox - x, oy - y) <= 0.45:
                nhits = max(int(hits) + 1, 2 if immediate else int(hits) + 1)
                self._bump_barriers[i] = (ox, oy, max(float(orad), r), min(nhits, 8))
                return nhits >= 2
        init_hits = 2 if immediate else 1
        self._bump_barriers.append((x, y, r, init_hits))
        if len(self._bump_barriers) > 24:
            self._bump_barriers = self._bump_barriers[-24:]
        return init_hits >= 2

    def _stamp_bump_barriers(
        self,
        ng: NavGrid,
        here: tuple[float, float] | None,
        barriers: Sequence[tuple[float, float, float, int]],
        cleared_coords: list[tuple[float, float]] | None = None,
    ) -> tuple[int, int]:
        """将已激活（``hits >= 2``）的物理碰壁障碍刷为 OCC；若身体已穿过其核心则记入 ``cleared_coords``。

        返回 ``(active_count, painted_cells)``。不覆盖 ``here`` 脚下安全半径内格子以免自锁。
        """
        if not barriers:
            return 0, 0
        cw = ng.meta.cell_world_m
        hx_cur = float(here[0]) if here is not None else 0.0
        hy_cur = float(here[1]) if here is not None else 0.0
        safe_r = float(self.radius_m) + 0.05
        active = 0
        painted = 0
        for x, y, r, hits in barriers:
            if int(hits) < 2:
                continue
            # 身体实际走入该碰壁圆心核心区 -> 证伪（门开了/误判），交由 apply() 清除
            if here is not None and math.hypot(x - hx_cur, y - hy_cur) <= max(0.22, float(r) * 0.8):
                if cleared_coords is not None:
                    cleared_coords.append((float(x), float(y)))
                continue
            active += 1
            rc = ng.to_cell((x, y))
            if not ng.inside(rc):
                continue
            k = max(1, int(math.ceil(r / max(cw, 1e-6))))
            r0, c0 = max(0, rc[0] - k), max(0, rc[1] - k)
            r1 = min(ng.grid.shape[0], rc[0] + k + 1)
            c1 = min(ng.grid.shape[1], rc[1] + k + 1)
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    if ng.grid[rr, cc] == OCC:
                        continue
                    wx, wy = ng.to_world((rr, cc))
                    if math.hypot(wx - x, wy - y) > r:
                        continue
                    if here is not None and math.hypot(wx - hx_cur, wy - hy_cur) <= safe_r:
                        continue
                    ng.grid[rr, cc] = OCC
                    painted += 1
        return active, painted

    @staticmethod
    def _prune_route_start_index(
        here: tuple[float, float],
        route_pts: Sequence[tuple[float, float]],
    ) -> int:
        """返回尚未走过的首个路线锚点下标（至少保留终点），防止重规划时回头折返旧途经点。"""
        n = len(route_pts)
        if n <= 1:
            return 0
        hx, hy = float(here[0]), float(here[1])
        start = 0
        # 1) 若当前位置已经进入任一中间途经点 1.25 m 内，直接跳过到该点之后（支持绕障直抵后段途经点）。
        for idx in range(n - 1):
            wx, wy = float(route_pts[idx][0]), float(route_pts[idx][1])
            if math.hypot(wx - hx, wy - hy) <= 1.25:
                start = idx + 1
        # 2) 从当前首个未过锚点开始顺序检查：若已沿当前段推进超过 20% 且处于走廊内并更接近下一点，也永久跳过。
        while start < n - 1:
            wx, wy = float(route_pts[start][0]), float(route_pts[start][1])
            nx, ny = float(route_pts[start + 1][0]), float(route_pts[start + 1][1])
            vx, vy = nx - wx, ny - wy
            seg_len = math.hypot(vx, vy)
            if seg_len <= 0.35:
                start += 1
                continue
            dx, dy = hx - wx, hy - wy
            proj = (dx * vx + dy * vy) / (seg_len * seg_len)
            perp = abs(dx * vy - dy * vx) / seg_len
            if (
                proj > 0.20
                and perp <= max(2.5, 0.55 * seg_len)
                and math.hypot(nx - hx, ny - hy) < seg_len
            ):
                start += 1
                continue
            break
        return min(start, n - 1)

    @staticmethod
    def _plan_stitched_route(
        ng: NavGrid,
        here: tuple[float, float],
        route_pts: Sequence[tuple[float, float]],
    ) -> PathContract:
        """将模型给出的 2..8 个高阶途经锚点逐段用 A* 安全胶合为一条零急刹、零撞墙的连续路径。"""
        pts = list(route_pts)
        if len(pts) <= 1:
            return ng.plan(here, pts[0]) if pts else PathContract(False, "empty_route")

        # 重规划时自动跳过已经走过或贴身（<= 1.25 m）的中间途经点，绝不回头折返。
        hx, hy = float(here[0]), float(here[1])
        start_idx = NavSession._prune_route_start_index(here, pts)
        pruned = pts[start_idx:]

        if len(pruned) <= 1:
            return ng.plan(here, pruned[-1], start_snap_m=0.6, goal_snap_m=1.0)

        stitched: list[list[float]] = []
        total_len = 0.0
        min_corridor = float("inf")
        start_snapped = 0.0
        seg_start = (hx, hy)

        for idx, wp in enumerate(pruned):
            is_last = (idx == len(pruned) - 1)
            target = wp
            kind = ng.classify(target)
            if kind != "free_center":
                sn = ng.snap_to_center(target, 1.4 if not is_last else 1.0)
                if sn is not None:
                    target = ng.to_world(sn[0])
            c_seg = ng.plan(seg_start, target, start_snap_m=0.6, goal_snap_m=1.0)
            if not c_seg.accepted or not c_seg.waypoints_xy_m:
                if not is_last:
                    # 单个中间途经点落在不可达家具上时优雅跳过，继续直连下一途经点，不炸掉整条游览路线。
                    continue
                if stitched:
                    # 前半段已经接通，尽量走到最靠近终点的可达途经点或回落直达终点。
                    c_direct = ng.plan(here, target, start_snap_m=0.6, goal_snap_m=1.0)
                    if c_direct.accepted:
                        return c_direct
                    return PathContract(
                        True,
                        "route_partial",
                        waypoints_xy_m=stitched,
                        length_m=total_len,
                        corridor_half_width_m=(0.0 if not math.isfinite(min_corridor) else min_corridor),
                        start_snapped_m=start_snapped,
                    )
                return c_seg
            if not stitched:
                start_snapped = float(c_seg.start_snapped_m)
                stitched.extend(c_seg.waypoints_xy_m)
            else:
                for p in c_seg.waypoints_xy_m:
                    if math.hypot(float(p[0]) - float(stitched[-1][0]), float(p[1]) - float(stitched[-1][1])) >= 0.15:
                        stitched.append(p)
            total_len += float(c_seg.length_m)
            if float(c_seg.corridor_half_width_m) > 0.0:
                min_corridor = min(min_corridor, float(c_seg.corridor_half_width_m))
            seg_start = (float(stitched[-1][0]), float(stitched[-1][1]))

        if len(stitched) < 2:
            return ng.plan(here, pruned[-1], start_snap_m=0.6, goal_snap_m=1.0)
        return PathContract(
            True,
            "route_ok",
            waypoints_xy_m=stitched,
            length_m=total_len,
            corridor_half_width_m=(0.0 if not math.isfinite(min_corridor) else min_corridor),
            start_snapped_m=start_snapped,
        )

    def snapshot(self) -> dict[str, Any]:
        """``compute`` 需要的会话意图。调用方在锁里取，``compute`` 在锁外跑。"""
        self._sync_block_ids()
        now = float(self._clock())
        return {
            "gen": self._gen,
            "mode": self.mode,
            "anchor": self._anchor,
            "goal_req": self._goal_req,
            "route_anchors": list(self._route_anchors),
            "route_req": list(self._route_req) if self._route_req else None,
            "blocks": [b for _, b in self._block_meta],
            "block_ids": [bid for bid, _ in self._block_meta],
            "fall_hazards": list(self._fall_hazards),
            "bump_barriers": list(self._bump_barriers),
            "frontier_blacklist": self._resolved_frontier_bl(now),
            "void_blacklist": self._resolved_void_bl(now),
            "exp_now": now,
            "exp_target_since": self._exp_target_since,
            "exp_target_free_m2": self._exp_target_free_m2,
            "exp_target_dist_m": self._exp_target_dist_m,
            "exp_sat_free_m2": self._exp_sat_free_m2,
            "exp_sat_dist_m": self._exp_sat_dist_m,
            "exp_sat_s": self._exp_sat_s,
        }

    def compute(self, est: dict[str, Any], snap: dict[str, Any]) -> dict[str, Any]:
        """重的那半：栅格化 + build + frontier/规划。不改会话字段（mapper 缓存除外），
        返回交给 ``apply``。mapper 同一时刻只能有一个线程在写/算。

        分段计时写到 ``self.last_timing``（毫秒）。⚠️ 不用额外参数传：``compute`` 会被
        测试/诊断代码整体替换（``mock.patch.object(NavSession, "compute", ...)``），
        签名一改那些替换就 TypeError。状态挂在实例上最省事。
        """
        from dataclasses import replace as _dc_replace
        from .nav_follow import FollowConfig, PathFollower

        _timing: dict[str, float] = {}
        self.last_timing = _timing

        def _t(name: str, t0: float) -> None:
            _timing[name] = _timing.get(name, 0.0) + (time.perf_counter() - t0) * 1000.0

        def _tc(name: str, c0: float | None) -> None:
            if c0 is None:
                return
            getter = getattr(time, "thread_time", None)
            if not callable(getter):
                return
            try:
                delta = (float(getter()) - c0) * 1000.0
            except Exception:
                return
            _timing[name] = _timing.get(name, 0.0) + max(0.0, delta)


        mode, anchor = snap["mode"], snap["anchor"]
        here = est.get("xy") if est.get("state") == "localized" else None
        extra = None if here is None else np.array([[here[0] / self._s, here[1] / self._s]])
        # 先验视图（已投影到会话帧）：过了质量闸才有；四角并进裁剪范围，先验覆盖区
        # （本场还没走到的部分）也要在图里，goto 才可能规划到那儿。
        ovl = None if self.prior is None else self.prior()
        if ovl is not None:
            extra = ovl.corners if extra is None else np.vstack([extra, ovl.corners])
        _t0 = time.perf_counter()
        _cpu_getter = getattr(time, "thread_time", None)
        try:
            _c0 = float(_cpu_getter()) if callable(_cpu_getter) else None
        except Exception:
            _c0 = None
        ng = self.mapper.rasterize(extra)
        _t("rasterize", _t0)
        _tc("rasterize_cpu", _c0)
        walked = self.mapper.walked_readonly()
        # 脚下 ~1.6 m 双目看不到，身体走过的走廊（OSC 门控）是当前位置可走的唯一证据。
        # 先验必须在 build 之前叠：可走区/中心区都从三态图算，晚一步等于没叠。
        # 叠层顺序固定为 ovl.apply_into → hazard_stamper → _stamp_blocks → ng.build，
        # 避免临时障碍抢占 live==UNK 导致撤块后在先验层留 UNK 洞，也不抹掉先验/危险区 OCC。
        _t0 = time.perf_counter()
        prior_info = None if ovl is None else ovl.apply_into(ng, walked)
        _t("prior", _t0)
        haz_n = 0
        if self.hazard_stamper is not None:
            _t0 = time.perf_counter()
            try:
                haz_n = int(self.hazard_stamper(ng) or 0)
            except Exception:  # noqa: BLE001 - 语义危险区刷写失败不拖垮建图
                haz_n = 0
            _t("semantic_hazards", _t0)
        _t0 = time.perf_counter()
        cliff_mask = np.zeros(ng.grid.shape, dtype=bool)
        cliff_sealed = self._stamp_cliff_drops(ng, self.mapper.cliff_grid(), here, cliff_mask)
        fall_hz = snap.get("fall_hazards") or ()
        if fall_hz:
            self._stamp_fall_hazards(ng, here, fall_hz, cliff_mask=cliff_mask)
        eff_cliff_mask = cliff_mask if bool(cliff_mask.any()) else None
        bump_cleared: list[tuple[float, float]] = []
        bump_active, _bump_cells = self._stamp_bump_barriers(
            ng, here, snap.get("bump_barriers") or (), cleared_coords=bump_cleared
        )
        # 临时障碍在锁外仅操作 snap 副本，不直接改写 self._blocks；删块由 apply() 在锁内按 gen+ID 合并。
        # 若当前位姿已走进某个临时障碍（或膨胀圈），说明该块已被身体证伪，标记待删避免自锁。
        snap_blocks: list[tuple[float, float, float]] = list(snap.get("blocks") or ())
        snap_ids: list[int] = list(snap.get("block_ids") or ())
        has_ids = len(snap_ids) == len(snap_blocks)
        removed_idx: list[int] = []
        saved = self._stamp_blocks(ng, here=here, blocks=snap_blocks, removed_indices=removed_idx)
        removed_ids: set[int] = {snap_ids[i] for i in removed_idx} if has_ids else set()
        _t("stamp", _t0)
        _t0 = time.perf_counter()
        stats = ng.build(
            radius_m=self.radius_m,
            walked=walked,
            cliff_mask=eff_cliff_mask,
            cliff_margin_m=self.CLIFF_MARGIN_M,
        )
        _t("build", _t0)
        res: dict[str, Any] = {
            "gen": snap["gen"], "ng": ng, "mode": mode, "anchor": anchor,
            "contract": None, "follower": None,
            "blocks_removed": frozenset(removed_ids),
            "blocks_painted": len(saved),
            "blocks_retracted": False,
            "bump_barriers_cleared": tuple(bump_cleared),
            "observed_free_m2": float((stats or {}).get("observed_free_m2") or 0.0),
        }
        info: dict[str, Any] = {"mode": mode, "grid": stats,
                                "blocks": len(snap_blocks) - len(removed_idx)}
        if cliff_sealed > 0:
            info["cliff_cells_sealed"] = cliff_sealed
        if bump_active > 0:
            info["bump_barriers"] = bump_active
        if prior_info is not None:
            info["prior"] = prior_info
        if haz_n > 0:
            info["semantic_hazard_cells"] = haz_n
        res["info"] = info
        if mode in ("idle", "done") or here is None:
            info["reason"] = "not_localized" if here is None else mode
            return res
        if mode == "goto" and anchor is None and snap["goal_req"] is not None:
            anchor = res["anchor"] = self._anchor_of(snap["goal_req"])
        route_anchors = list(snap.get("route_anchors") or ())
        if mode == "goto" and not route_anchors and snap.get("route_req"):
            route_anchors = [self._anchor_of(pt) for pt in snap["route_req"]]
            route_anchors = [a for a in route_anchors if a is not None]
        if route_anchors:
            res["route_anchors"] = route_anchors
        def _retract_blocks() -> None:
            nonlocal saved, stats
            for rr, cc, old_v in saved:
                ng.grid[rr, cc] = old_v
            saved = []
            # 整批清掉本次快照中的块：同一轮标的多半是同一个死结；
            # 实际删除延迟到 apply() 锁内按 gen+ID 合并，保留并发期间新追加的块。
            if has_ids:
                removed_ids.update(snap_ids)
            res["blocks_removed"] = frozenset(removed_ids)
            res["blocks_painted"] = 0
            res["blocks_retracted"] = True
            stats = ng.build(
                radius_m=self.radius_m,
                walked=walked,
                cliff_mask=eff_cliff_mask,
                cliff_margin_m=self.CLIFF_MARGIN_M,
            )
            info["grid"] = stats
            info["blocks"] = 0
            info["blocks_retracted"] = True

        bl_add: list[tuple[float, float]] = []
        if mode == "explore":
            _t0 = time.perf_counter()
            fs = frontiers(ng, here, limit=500)
            _t("frontiers", _t0)

            def _is_unk_island() -> tuple[Any, bool]:
                sn_cur = ng.snap_to_center(here, 0.5)
                if sn_cur is None:
                    return None, False
                lbl_cur = int(ng.labels[sn_cur[0]])
                if lbl_cur <= 0:
                    return sn_cur, True
                comp_free = int(((ng.labels == lbl_cur) & (ng.grid == FREE)).sum())
                if comp_free == 0:
                    return sn_cur, True
                cw2 = float(ng.meta.cell_world_m) ** 2
                if comp_free * cw2 < 0.25:
                    tot_free = int((ng.grid == FREE).sum())
                    if tot_free * cw2 >= 2.0 and comp_free * 20 < tot_free:
                        return sn_cur, True
                return sn_cur, False

            sn, in_unk_island = _is_unk_island()
            if (not fs or in_unk_island) and saved:
                _t0 = time.perf_counter()
                _retract_blocks()
                _t("build", _t0)
                _t0 = time.perf_counter()
                fs = frontiers(ng, here, limit=500)
                _t("frontiers", _t0)
                sn, in_unk_island = _is_unk_island()
            if sn is None or in_unk_island:
                # 起点不在已观测可走中心区，或连通分量仅含 walked 踩出的 UNK 细条（0 格或 < 0.25 m²
                # 且远小于外部主 FREE 区）：保持 explore 并报 start_unknown / start_<kind>，
                # 既不误报 no_frontier，也不让跨 UNK 沟壑的残留前沿触发 frontier_too_close 中断脱盲。
                res["anchor"] = None
                info["frontiers"] = 0
                info["accepted"] = False
                info["reason"] = "start_unknown" if in_unk_island else f"start_{ng.classify(here)}"
                return res
            info["frontiers"] = len(fs)
            if not fs:
                if _is_isolated_pocket(ng, int(ng.labels[sn[0]])):
                    res["anchor"] = None
                    info["accepted"] = False
                    info["reason"] = "start_isolated_pocket"
                    return res
                res["mode"], res["anchor"] = "done", None
                info["reason"] = "no_frontier"
                return res
            exp_now = float(snap.get("exp_now", self._clock()))
            bl_pts = list(snap.get("frontier_blacklist") or ())
            bl_r = float(self.FRONTIER_BLACKLIST_R_M)
            cur = self._resolve(anchor)
            cur_free_m2 = float((stats or {}).get("observed_free_m2") or 0.0)
            t_since = snap.get("exp_target_since")
            t_free = snap.get("exp_target_free_m2")
            t_dist = snap.get("exp_target_dist_m")
            if cur is not None:
                cur_d = math.hypot(cur[0] - float(here[0]), cur[1] - float(here[1]))
                if t_since is not None and (exp_now - float(t_since)) >= float(self.FRONTIER_STALE_S):
                    gained_m2 = cur_free_m2 - float(t_free or 0.0)
                    closed_m = (float(t_dist) - cur_d) if t_dist is not None else 0.0
                    if (gained_m2 < float(self.FRONTIER_STALE_GAIN_M2)
                            and closed_m < float(self.FRONTIER_STALE_CLOSE_M)):
                        bl_pts.append(cur)
                        bl_add.append(cur)
                        cur = None
                        info["frontier_stale_blacklisted"] = True

            void_bl = list(snap.get("void_blacklist") or ())

            def _is_bl(f: Frontier) -> bool:
                fx, fy = float(f.goal_xy_m[0]), float(f.goal_xy_m[1])
                if any(math.hypot(fx - bx, fy - by) <= bl_r for bx, by in bl_pts):
                    return True
                return any(math.hypot(fx - vx, fy - vy) <= vr for vx, vy, vr in void_bl)

            unbl_all = [f for f in fs if not _is_bl(f)]
            info["frontiers_blacklisted"] = len(fs) - len(unbl_all)
            min_d = float(self.MIN_EXPLORE_DIST_M)
            pref_d = float(self.PREF_EXPLORE_DIST_M)
            cur_kept_close: Frontier | None = None
            if cur is not None:
                near_any = [
                    f for f in unbl_all
                    if math.hypot(f.goal_xy_m[0] - cur[0], f.goal_xy_m[1] - cur[1]) <= self.keep_m
                ]
                has_near_far = any(float(f.path_dist_m) >= min_d for f in near_any)
                if near_any and not has_near_far:
                    # 逼近当前目标至 (goal_tol, min_d) 时继续走完触发 arrived，避免提前放弃在角落折返。
                    close_ok = [f for f in near_any if float(f.path_dist_m) > 0.35]
                    if close_ok:
                        cur_kept_close = min(close_ok, key=lambda f: f.path_dist_m)
                if not has_near_far and cur_kept_close is None:
                    if math.hypot(cur[0] - float(here[0]), cur[1] - float(here[1])) <= float(self.FRONTIER_NEAR_VISITED_M):
                        bl_pts.append(cur)
                        bl_add.append(cur)
                        unbl_all = [f for f in unbl_all if not _is_bl(f)]
                        info["frontiers_blacklisted"] = len(fs) - len(unbl_all)
                    cur = None
            far = [f for f in unbl_all if float(f.path_dist_m) >= min_d]
            if cur_kept_close is not None and not _is_bl(cur_kept_close) and cur_kept_close not in far:
                far.append(cur_kept_close)
            if not far:
                if bl_add:
                    res["frontier_blacklist_add"] = bl_add
                if info["frontiers_blacklisted"] > 0 and not unbl_all:
                    if _is_isolated_pocket(ng, int(ng.labels[sn[0]])):
                        res["anchor"] = None
                        info["accepted"] = False
                        info["reason"] = "start_isolated_pocket"
                        info["all_frontiers_blacklisted"] = True
                        return res
                    res["mode"], res["anchor"] = "done", None
                    info["reason"] = "no_frontier"
                    info["all_frontiers_blacklisted"] = True
                    return res
                # 所有前沿都在贴脸到点容差附近：不发极短瞬到路径（避免 arrived -> replan 零速活锁），
                # 交由 step() 中的 _stall_scan 原地转头换视角。
                res["anchor"] = None
                info["accepted"] = False
                info["reason"] = "frontier_too_close"
                return res
            _t0 = time.perf_counter()
            metrics = self._frontier_metrics(ng, far)
            _t("frontier_metrics", _t0)
            sat_free = snap.get("exp_sat_free_m2")
            gain_thr = max(
                float(self.EXPLORE_SAT_GAIN_M2),
                float(self.EXPLORE_SAT_GAIN_FRAC) * float(sat_free or 0.0),
            )
            if sat_free is None or (cur_free_m2 - float(sat_free)) >= gain_thr:
                res["exp_sat_reset"] = True
                res["exp_sat_free_m2"] = cur_free_m2
                sat_dist = 0.0
                sat_s = 0.0
                sat_gain = 0.0
            else:
                sat_dist = float(snap.get("exp_sat_dist_m") or 0.0)
                sat_s = float(snap.get("exp_sat_s") or 0.0)
                sat_gain = cur_free_m2 - float(sat_free)
            max_edge_m = max((float(le) for _lu, le, _cl in metrics), default=0.0)
            bl_cnt = int(info["frontiers_blacklisted"])
            info["explore_sat"] = {
                "dist_m": round(sat_dist, 1),
                "s": round(sat_s, 1),
                "gain_m2": round(sat_gain, 1),
                "max_edge_m": round(max_edge_m, 2),
            }
            bl_ok = (
                bl_cnt >= int(self.EXPLORE_SAT_MIN_BL)
                and bl_cnt >= float(self.EXPLORE_SAT_MIN_BL_FRAC) * len(fs)
            )
            soft_sat = (
                bl_ok
                and sat_dist >= float(self.EXPLORE_SAT_DIST_M)
                and sat_s >= float(self.EXPLORE_SAT_MIN_S)
                and max_edge_m <= float(self.EXPLORE_SAT_MAX_EDGE_M)
            )
            # 密集家具房间前沿碎片多（几十条家具背缝），硬阈值不卡黑名单占比，
            # 只要持续空走 >=60 m / >=70 s 无净增图且已有 >=2 处冷却前沿即收敛。
            hard_sat = (
                bl_cnt >= int(self.EXPLORE_SAT_HARD_MIN_BL)
                and sat_dist >= float(self.EXPLORE_SAT_HARD_DIST_M)
                and sat_s >= float(self.EXPLORE_SAT_HARD_MIN_S)
            )
            if (cur_free_m2 >= float(self.EXPLORE_SAT_MIN_FREE_M2)
                    and not res.get("exp_sat_reset")
                    and not _is_isolated_pocket(ng, int(ng.labels[sn[0]]))
                    and (soft_sat or hard_sat)):
                if bl_add:
                    res["frontier_blacklist_add"] = bl_add
                res["mode"], res["anchor"] = "done", None
                info["reason"] = "explore_saturated"
                info["explore_saturated"] = True
                return res
            th_raw = est.get("theta")
            cur_th = float(th_raw) if (th_raw is not None and math.isfinite(float(th_raw))) else None
            here_xy = (float(here[0]), float(here[1]))
            scores: dict[int, float] = {
                id(f): self._frontier_score(f, lu, le, cl, here_xy, cur_th, min_d)
                for f, (lu, le, cl) in zip(far, metrics)
            }
            if eff_cliff_mask is not None:
                cw_c = max(float(ng.meta.cell_world_m), 1e-6)
                kr_c = max(1, min(64, int(round(1.8 / cw_c))))
                c_sum = cv2.boxFilter(
                    eff_cliff_mask.astype(np.uint8),
                    cv2.CV_32F,
                    (2 * kr_c + 1, 2 * kr_c + 1),
                    normalize=False,
                    borderType=cv2.BORDER_CONSTANT,
                )
                cw2_c = cw_c * cw_c
                for f in far:
                    rc_f = ng.to_cell(f.goal_xy_m)
                    if ng.inside(rc_f):
                        cm2 = float(c_sum[rc_f[0], rc_f[1]]) * cw2_c
                        if cm2 > 0.0:
                            scores[id(f)] /= (1.0 + 5.0 * cm2)
            has_clr_info = any(cl > 0.0 for _lu, _le, cl in metrics)
            wide_far = [f for f, (_lu, _le, cl) in zip(far, metrics) if cl >= 0.42] if has_clr_info else []
            wide_pool = [f for f in wide_far if float(f.path_dist_m) >= pref_d] or wide_far
            pool = wide_pool or [f for f in far if float(f.path_dist_m) >= pref_d] or far
            pick = max(pool, key=lambda f: scores[id(f)])
            best_score = scores[id(pick)]
            if cur is not None:
                # 在全量 far（含 0.65..1.4 m 与 cur_kept_close）里找原目标，防止走到 1.35 m 时被 pool 踢掉而中途折返。
                near = [f for f in far if math.hypot(f.goal_xy_m[0] - cur[0], f.goal_xy_m[1] - cur[1]) <= self.keep_m]
                if near:
                    best_near = max(near, key=lambda f: scores[id(f)])
                    if scores[id(best_near)] >= float(self.FRONTIER_LOCK_RATIO) * best_score:
                        pick = best_near
            pick_xy = (float(pick.goal_xy_m[0]), float(pick.goal_xy_m[1]))
            switched = (cur is None) or (math.hypot(pick_xy[0] - cur[0], pick_xy[1] - cur[1]) > self.keep_m)
            pick_dist = math.hypot(pick_xy[0] - float(here[0]), pick_xy[1] - float(here[1]))
            progressed = False
            if not switched and t_since is not None:
                if ((cur_free_m2 - float(t_free or 0.0)) >= float(self.FRONTIER_STALE_GAIN_M2)
                        or (t_dist is not None and (float(t_dist) - pick_dist) >= float(self.FRONTIER_STALE_CLOSE_M))):
                    progressed = True
            res["exp_target_reset"] = bool(switched or progressed or t_since is None)
            res["exp_free_m2"] = cur_free_m2
            res["exp_dist_m"] = pick_dist
            anchor = res["anchor"] = self._anchor_of(pick_xy)
        goal = self._resolve(anchor)
        if goal is None:
            res["mode"] = "idle"
            info["reason"] = "goal_anchor_lost"
            return res
        route_pairs: list[tuple[Any, tuple[float, float]]] = []
        if mode == "goto" and route_anchors:
            for ra in route_anchors:
                rp = self._resolve(ra)
                if rp is not None:
                    route_pairs.append((ra, rp))
        if len(route_pairs) >= 2:
            _prune_i = self._prune_route_start_index(here, [rp for _, rp in route_pairs])
            if _prune_i > 0:
                route_pairs = route_pairs[_prune_i:]
                res["route_anchors"] = [ra for ra, _ in route_pairs]
        route_pts = [rp for _, rp in route_pairs]
        _t0 = time.perf_counter()
        c = self._plan_stitched_route(ng, here, route_pts) if len(route_pts) >= 2 else ng.plan(here, goal)
        _t("plan", _t0)
        # 临时障碍把起点/终点/通道切断（含 too_narrow 膨胀圈覆盖）⇒ 撤销它重试一次。
        if (not c.accepted) and saved and c.reason in (
            "goal_disconnected", "no_path",
            "start_obstacle", "start_too_narrow", "start_unknown",
            "goal_obstacle", "goal_too_narrow",
        ):
            _t0 = time.perf_counter()
            _retract_blocks()
            _t("build", _t0)
            _t0 = time.perf_counter()
            c = self._plan_stitched_route(ng, here, route_pts) if len(route_pts) >= 2 else ng.plan(here, goal)
            _t("plan", _t0)
        res["contract"] = c
        info.update(c.to_dict())
        if (not c.accepted) and mode == "explore" and goal is not None and not str(c.reason).startswith("start_"):
            bl_add.append(goal)
            res["anchor"] = None
        if bl_add:
            res["frontier_blacklist_add"] = bl_add
        if c.accepted:
            fcfg = self.follow_cfg
            if mode == "explore" and abs(self.explore_speed_scale - 1.0) > 1e-6:
                fcfg = _dc_replace(fcfg or FollowConfig(), speed_scale=self.explore_speed_scale)
            elif mode == "goto":
                base_cfg = fcfg or FollowConfig()
                # P0: 将 0.28 最低前进轴限制在巡航段（remain > 0.80 m），抵近终点段允许提前平稳制动。
                repl: dict[str, Any] = {}
                if abs(self.goto_speed_scale - 1.0) > 1e-6:
                    repl["speed_scale"] = self.goto_speed_scale
                if float(getattr(base_cfg, "approach_floor_remain_m", 0.0) or 0.0) <= 0.0:
                    repl["approach_floor_remain_m"] = 0.80
                fcfg = _dc_replace(base_cfg, **repl) if repl else base_cfg
            res["follower"] = PathFollower(c.waypoints_xy_m, fcfg)
        return res

    def apply(self, res: dict[str, Any]) -> dict[str, Any]:
        """轻的那半：换上新栅格；意图没被改过才换规划（算的时候用户又 goto/cancel 了就只换栅格）。"""
        self.ng = res["ng"]
        info = res["info"]
        self._awaiting = res["gen"] != self._gen
        if res["gen"] != self._gen:
            info = {**info, "reason": "superseded"}
            self.last = info
            return info
        removed = res.get("blocks_removed")
        if removed:
            self._sync_block_ids()
            kept = [e for e in self._block_meta if e[0] not in removed]
            if len(kept) != len(self._block_meta):
                self._set_blocks(kept)
        if "blocks_painted" in res:
            self._blocks_painted = int(res["blocks_painted"])
        if res.get("blocks_retracted"):
            self._blocks_dropped = int(getattr(self, "_blocks_dropped", 0)) + 1
        cleared_bumps = res.get("bump_barriers_cleared")
        if cleared_bumps and self._bump_barriers:
            self._bump_barriers = [
                b for b in self._bump_barriers
                if not any(math.hypot(b[0] - cx, b[1] - cy) <= 0.15 for cx, cy in cleared_bumps)
            ]
        bl_add = res.get("frontier_blacklist_add")
        if bl_add:
            now_bl = float(self._clock())
            for pt in bl_add:
                self._blacklist_frontier(pt, now_bl)
        prev_mode = self.mode
        prev_follower = self.follower
        new_follower = res["follower"]
        # 同一 goto / explore 会话在常规关键帧建图刷新时，若新旧 A* 路径在前方视距内仍几何重合，
        # 沿用原 path_id（仍换上最新路点几何），避免每 0.4 s 误触发 ARDY path_replanned 步中强切导致一瘸一拐。
        if (
            int(res["gen"]) == self._applied_gen
            and prev_follower is not None
            and new_follower is not None
        ):
            if (
                prev_mode == "goto"
                and res["mode"] == "goto"
                and _paths_equivalent_ahead(prev_follower, new_follower, horizon_m=3.6, tol_m=0.28, check_goal_end=True)
            ):
                new_follower.path_id = prev_follower.path_id
            elif (
                prev_mode == "explore"
                and res["mode"] == "explore"
                and _paths_equivalent_ahead(prev_follower, new_follower, horizon_m=2.6, tol_m=0.35, check_goal_end=False)
            ):
                new_follower.path_id = prev_follower.path_id
        self._applied_gen = int(res["gen"])
        # 同一目标重规划（gen 未变，含异步重规划期间 follower 暂为 None）重建跟随器时保留原地转向滞回状态，
        # 避免 53°→49°→45° 重规划瞬间清掉 _turning_in_place 导致未对正就误起步。
        was_turning_in_place = bool(
            self._turning_in_place
            or (prev_follower is not None and bool(getattr(prev_follower, "_turning_in_place", False)))
        )
        if (
            prev_mode == res["mode"]
            and res["mode"] in ("goto", "explore")
            and new_follower is not None
            and was_turning_in_place
        ):
            new_follower._turning_in_place = True
            self._turning_in_place = True
        elif res["mode"] not in ("goto", "explore"):
            self._turning_in_place = False
        self.mode, self._anchor, self.follower = res["mode"], res["anchor"], new_follower
        if self.mode != "explore":
            self._clear_frontier_peek()
        if "observed_free_m2" in res:
            self._last_observed_free_m2 = float(res["observed_free_m2"] or 0.0)
        if res["mode"] == "explore" and res["anchor"] is not None:
            if res.get("exp_target_reset"):
                self._exp_target_since = max(float(self._clock()), self._pause_until)
                self._exp_target_free_m2 = float(res.get("exp_free_m2") or 0.0)
                self._exp_target_dist_m = float(res.get("exp_dist_m") or 0.0)
        else:
            self._exp_target_since = None
            self._exp_target_free_m2 = None
            self._exp_target_dist_m = None
        if info.get("explore_saturated"):
            self._reset_explore_sat()
        elif res.get("exp_sat_reset"):
            self._exp_sat_free_m2 = float(res.get("exp_sat_free_m2") or 0.0)
            self._exp_sat_dist_m = 0.0
            self._exp_sat_s = 0.0
        if res["anchor"] is not None:
            self._goal_req = None
        if res.get("route_anchors"):
            self._route_anchors = list(res["route_anchors"])
            self._route_req = None
        elif res["mode"] != "goto":
            self._route_anchors = []
            self._route_req = None
        if res["contract"] is not None:
            self.contract = res["contract"]
        self.last = info
        return info

    def on_map_update(self, est: dict[str, Any]) -> dict[str, Any]:
        """新关键帧 / 回环之后调用（同步版）。返回本次规划结果（给日志和 LLM 看）。"""
        return self.apply(self.compute(est, self.snapshot()))

    def add_transient_detour_block(
        self,
        xy_world: tuple[float, float],
        *,
        radius_m: float = 0.35,
        ttl_s: float = 8.0,
    ) -> None:
        """为中距预测绕障添加一块短命临时障碍（不触发卡死扫描，到期自动消失）。"""
        x, y = float(xy_world[0]), float(xy_world[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        now = float(self._clock())
        self._prune_blocks(now)
        exp = now + max(1.0, float(ttl_s))
        self._sync_block_ids()
        for i, (bid, (bx, by, old_exp)) in enumerate(self._block_meta):
            if math.hypot(bx - x, by - y) <= max(0.30, float(radius_m)):
                self._block_meta[i] = (bid, (x, y, max(old_exp, exp)))
                self._blocks = [b for _, b in self._block_meta]
                return
        self._block_meta.append((self._alloc_block_id(), (x, y, exp)))
        if len(self._block_meta) > 16:
            self._block_meta = self._block_meta[-16:]
        self._blocks = [b for _, b in self._block_meta]

    def _make_follow_cfg(self, mode: str) -> Any:
        from dataclasses import replace as _dc_replace
        from .nav_follow import FollowConfig

        fcfg = self.follow_cfg
        if mode == "explore" and abs(self.explore_speed_scale - 1.0) > 1e-6:
            return _dc_replace(fcfg or FollowConfig(), speed_scale=self.explore_speed_scale)
        if mode == "goto":
            base_cfg = fcfg or FollowConfig()
            repl: dict[str, Any] = {}
            if abs(self.goto_speed_scale - 1.0) > 1e-6:
                repl["speed_scale"] = self.goto_speed_scale
            if float(getattr(base_cfg, "approach_floor_remain_m", 0.0) or 0.0) <= 0.0:
                repl["approach_floor_remain_m"] = 0.80
            return _dc_replace(base_cfg, **repl) if repl else base_cfg
        return fcfg

    def replan_on_current_grid(
        self,
        est: dict[str, Any],
        *,
        extra_block: tuple[tuple[float, float], float] | None = None,
        max_detour_err_rad: float | None = None,
    ) -> bool:
        """复用已建好的 ``self.ng`` 在 ~2–8 ms 内直接跑 A* 热重规划，跳过全图 rasterize 与节流等待。

        * 换目标（``extra_block is None``）：零栅格重建，立即产出新 ``PathFollower`` 消除 ``wait_map`` 空窗；
        * 中距绕障（``extra_block=(obs_xy, r_m)``）：仅在 ``ng.grid`` 浅拷贝上临时盖障并生成平滑绕行曲线；
        * 若当前无图、未定位或新路径不可达，保持原状态返回 ``False``，平滑回落到后台建图线程。
        """
        from .nav_follow import PathFollower

        ng = self.ng
        if ng is None or est.get("state") != "localized" or est.get("xy") is None:
            return False
        mode = self.mode
        if mode not in ("goto", "explore"):
            return False
        here = (float(est["xy"][0]), float(est["xy"][1]))
        if not (math.isfinite(here[0]) and math.isfinite(here[1])):
            return False
        ng_work = ng
        if extra_block is not None:
            obs_xy, obs_r = extra_block
            ox, oy = float(obs_xy[0]), float(obs_xy[1])
            rr_m = max(0.18, float(obs_r))
            if not (math.isfinite(ox) and math.isfinite(oy)):
                return False
            if math.hypot(ox - here[0], oy - here[1]) <= rr_m + self.radius_m + 0.15:
                return False
            ng_work = NavGrid(ng.grid.copy(), ng.meta)
            cw = max(float(ng_work.meta.cell_world_m), 1e-6)
            rc = ng_work.to_cell((ox, oy))
            if not ng_work.inside(rc):
                return False
            k = max(1, int(math.ceil(rr_m / cw)))
            r0, c0 = max(0, rc[0] - k), max(0, rc[1] - k)
            r1 = min(ng_work.grid.shape[0], rc[0] + k + 1)
            c1 = min(ng_work.grid.shape[1], rc[1] + k + 1)
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    wx, wy = ng_work.to_world((rr, cc))
                    if math.hypot(wx - ox, wy - oy) <= rr_m:
                        ng_work.grid[rr, cc] = OCC
            ng_work.build(
                radius_m=self.radius_m,
                walked=self.mapper.walked(),
                cliff_mask=getattr(ng, "cliff_mask", None),
                cliff_margin_m=self.CLIFF_MARGIN_M,
            )

        anchor = self._anchor
        route_anchors = list(self._route_anchors)
        if mode == "goto":
            if anchor is None and self._goal_req is not None:
                anchor = self._anchor_of(self._goal_req)
            if not route_anchors and self._route_req:
                route_anchors = [a for a in (self._anchor_of(pt) for pt in self._route_req) if a is not None]
            goal = self._resolve(anchor) if anchor is not None else self._goal_req
            if goal is None:
                return False
            route_pairs: list[tuple[Any, tuple[float, float]]] = []
            if route_anchors:
                for ra in route_anchors:
                    rp = self._resolve(ra)
                    if rp is not None:
                        route_pairs.append((ra, rp))
            if len(route_pairs) >= 2:
                prune_i = self._prune_route_start_index(here, [rp for _, rp in route_pairs])
                if prune_i > 0:
                    route_pairs = route_pairs[prune_i:]
                    route_anchors = [ra for ra, _ in route_pairs]
            route_pts = [rp for _, rp in route_pairs]
            c = self._plan_stitched_route(ng_work, here, route_pts) if len(route_pts) >= 2 else ng_work.plan(here, goal)
        else:
            now_e = float(self._clock())
            fs = frontiers(ng_work, here, limit=500)
            if not fs:
                return False
            bl_pts = self._resolved_frontier_bl(now_e)
            void_bl = self._resolved_void_bl(now_e)
            bl_r = float(self.FRONTIER_BLACKLIST_R_M)
            unbl = [
                f for f in fs
                if not any(math.hypot(f.goal_xy_m[0] - bx, f.goal_xy_m[1] - by) <= bl_r for bx, by in bl_pts)
                and not any(math.hypot(f.goal_xy_m[0] - vx, f.goal_xy_m[1] - vy) <= vr for vx, vy, vr in void_bl)
            ]
            min_d = float(self.MIN_EXPLORE_DIST_M)
            pref_d = float(self.PREF_EXPLORE_DIST_M)
            far = [f for f in unbl if float(f.path_dist_m) >= min_d]
            if not far:
                return False
            metrics = self._frontier_metrics(ng_work, far)
            th_raw = est.get("theta")
            cur_th = float(th_raw) if (th_raw is not None and math.isfinite(float(th_raw))) else None
            scores = {
                id(f): self._frontier_score(f, lu, le, cl, here, cur_th, min_d)
                for f, (lu, le, cl) in zip(far, metrics)
            }
            has_clr_info = any(cl > 0.0 for _lu, _le, cl in metrics)
            wide_far = [f for f, (_lu, _le, cl) in zip(far, metrics) if cl >= 0.42] if has_clr_info else []
            wide_pool = [f for f in wide_far if float(f.path_dist_m) >= pref_d] or wide_far
            pool = wide_pool or [f for f in far if float(f.path_dist_m) >= pref_d] or far
            pick = max(pool, key=lambda f: scores[id(f)])
            pick_xy = (float(pick.goal_xy_m[0]), float(pick.goal_xy_m[1]))
            anchor = self._anchor_of(pick_xy)
            goal = self._resolve(anchor) if anchor is not None else pick_xy
            c = ng_work.plan(here, goal)

        if not c.accepted or not c.waypoints_xy_m:
            return False
        new_follower = PathFollower(c.waypoints_xy_m, self._make_follow_cfg(mode))
        if max_detour_err_rad is not None:
            th_raw = est.get("theta")
            if th_raw is not None and math.isfinite(float(th_raw)):
                try:
                    snap_chk = new_follower.ardy_chase_snapshot(here, float(th_raw), horizon_m=2.5)
                    err_chk = snap_chk.get("lookahead_err_rad")
                    if err_chk is not None and abs(float(err_chk)) > float(max_detour_err_rad):
                        return False
                except Exception:
                    return False
        self.follower = new_follower
        self.contract = c
        self._anchor = anchor
        if anchor is not None:
            self._goal_req = None
        if mode == "goto" and route_anchors:
            self._route_anchors = route_anchors
            self._route_req = None
        self._awaiting = False
        self._applied_gen = self._gen
        info = {"mode": mode, **c.to_dict(), "fast_replan": True}
        self.last = info
        return True

    def _need_update(self, est: dict[str, Any]) -> None:
        if self.request_update is None:
            self.on_map_update(est)
        else:
            self.follower, self._awaiting = None, True
            self.request_update()

    # ---- 临时障碍（卡住自救的第二半）----
    def _alloc_block_id(self) -> int:
        bid = self._next_block_id
        self._next_block_id += 1
        return bid

    def _set_blocks(self, entries: list[tuple[int, tuple[float, float, float]]]) -> None:
        self._block_meta = entries
        self._blocks = [b for _, b in entries]

    def _sync_block_ids(self) -> None:
        """对齐平行块 ID，同时保持 ``self._blocks`` 对外为 3 元组列表（兼容直接改写）。"""
        cur, old = self._blocks, self._block_meta
        if len(cur) == len(old) and all(b == v for b, (_, v) in zip(cur, old)):
            return
        self._block_meta = [
            old[i] if (i < len(old) and old[i][1] == b) else (self._alloc_block_id(), b)
            for i, b in enumerate(cur)
        ]

    def _prune_blocks(self, now: float) -> None:
        """丢掉过期的临时障碍。过期就自动消失 —— 不留永久疤痕。"""
        if self._blocks:
            self._sync_block_ids()
            kept = [e for e in self._block_meta if e[1][2] > now]
            if len(kept) != len(self._block_meta):
                self._set_blocks(kept)

    def _mark_blocked(self, here: tuple[float, float],
                      forward_xy: tuple[float, float] | None = None) -> None:
        """在 here 前方标一块临时障碍，逼下一轮 A* 绕路。

        标的是【当前位置正前方一个半径】，不是【挡住的那个点】——我们不知道障碍在哪
        （正是不知道才卡住的）。取当前位置 + 前向 R 与半径 R 的圆盘，等价于把
        【我现在过不去】翻译成【这块地此刻不可走】。
        """
        now = self._clock()
        self._prune_blocks(now)
        self._sync_block_ids()
        fx, fy = forward_xy if forward_xy is not None else (0.0, 0.0)
        n = math.hypot(fx, fy)
        if n > 1e-6:
            fx, fy = fx / n, fy / n
        else:
            fx, fy = 1.0, 0.0        # 朝向未知：按 +x 标，至少能让 A* 换个方向试
        r = self.BLOCK_R_M
        # 必须标在【自己身体之外】：标在脚下会把起点盖成障碍，规划直接 start_obstacle，
        # 于是从「卡住」变成「连起点都不可走」。offset = 块半径 + 身体半径 + 0.15 余量。
        off = r + self.radius_m + 0.15
        entries = list(self._block_meta)
        entries.append((self._alloc_block_id(), (here[0] + fx * off, here[1] + fy * off, now + self.BLOCK_TTL_S)))
        if len(entries) > 16:           # 有界：最老的最先丢
            entries = entries[-16:]
        self._set_blocks(entries)

    def _stamp_blocks(
        self,
        ng: NavGrid,
        here: tuple[float, float] | None = None,
        *,
        blocks: list[tuple[float, float, float]] | None = None,
        removed_indices: list[int] | None = None,
    ) -> list[tuple[int, int, int]]:
        """把未过期的临时障碍以欧氏圆盘画进三态图（OCC）。返回 [(row, col, 原值), ...] 以便撤销。

        **必须在 build() 之前、先验/危险区之后调**：可走区/中心区都是从三态图算的，
        且仅记录原非 ``OCC`` 格，撤块时不会抹掉先验或危险区 ``OCC``。
        若传入 ``here`` 且当前位姿与块心的欧氏距离 ``<= clear_r``，判定该块已被身体证伪并移除。
        传入 ``blocks`` 时仅读取该副本（不改写 ``self._blocks``，也不修改调用方列表），
        被过滤项的下标追加到 ``removed_indices``；未传时直接更新 ``self._blocks``。
        """
        now = self._clock()
        if blocks is None:
            self._sync_block_ids()
            src = self._blocks
        else:
            src = blocks
        hx = float(here[0]) if here is not None else 0.0
        hy = float(here[1]) if here is not None else 0.0
        clear_r = self.BLOCK_R_M + self.radius_m + 0.05
        kept_idx: list[int] = []
        for i, b in enumerate(src):
            if b[2] <= now or (here is not None and math.hypot(b[0] - hx, b[1] - hy) <= clear_r):
                if removed_indices is not None:
                    removed_indices.append(i)
            else:
                kept_idx.append(i)
        if blocks is None:
            if len(kept_idx) != len(src):
                self._set_blocks([self._block_meta[i] for i in kept_idx])
            active = self._blocks
        else:
            active = [src[i] for i in kept_idx]
        if not active:
            return []
        r = self.BLOCK_R_M
        cw = ng.meta.cell_world_m
        k = max(1, int(math.ceil(r / cw)))
        saved: list[tuple[int, int, int]] = []
        for x, y, _exp in active:
            rc = ng.to_cell((x, y))
            if not ng.inside(rc):
                continue        # 图还没长到那儿：不扩图
            r0, c0 = max(0, rc[0] - k), max(0, rc[1] - k)
            r1 = min(ng.grid.shape[0], rc[0] + k + 1)
            c1 = min(ng.grid.shape[1], rc[1] + k + 1)
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    if ng.grid[rr, cc] == OCC:
                        continue
                    wx, wy = ng.to_world((rr, cc))
                    if math.hypot(wx - x, wy - y) <= r:
                        saved.append((rr, cc, int(ng.grid[rr, cc])))
                        ng.grid[rr, cc] = OCC
        return saved

    def blocks_status(self) -> list[dict[str, float]]:
        """当前生效的临时障碍（给 status / 日志看）。"""
        now = self._clock()
        return [{"x": round(x, 3), "y": round(y, 3), "left_s": round(t - now, 1)}
                for x, y, t in self._blocks if t > now]

    @staticmethod
    def _wrap_rad(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _follower_goal_err(self, xy: tuple[float, float], theta: float) -> tuple[float, float] | None:
        """返回 (相对当前朝向的误差 err_rad, 目标世界朝向 goal_th_rad)；无 local_goal 或已在终点容差内时返回 None。"""
        fol = self.follower
        fn = getattr(fol, "local_goal", None)
        if not callable(fn):
            return None
        path = getattr(fol, "path", None)
        if path is not None and len(path):
            tol = float(getattr(getattr(fol, "cfg", None), "goal_tol_m", 0.3))
            if math.hypot(float(path[-1][0]) - xy[0], float(path[-1][1]) - xy[1]) <= tol:
                return None
        dx_r, dz_f = fn(xy, theta)
        if not (math.isfinite(dx_r) and math.isfinite(dz_f)) or math.hypot(dx_r, dz_f) <= 1e-4:
            return None
        err = math.atan2(-float(dx_r), float(dz_f))
        return err, self._wrap_rad(theta + err)

    def _is_heading_in_blocked_sector(self, here: tuple[float, float] | None,
                                      goal_th: float) -> bool:
        """判断 ``goal_th`` 是否落入最近一次标堵的受阻扇区（不含 TTL 过期判定，供预算耗尽后门控）。"""
        if here is None or self._blocked_fwd is None or self._blocked_xy is None:
            return False
        if math.hypot(here[0] - self._blocked_xy[0], here[1] - self._blocked_xy[1]) >= 0.35:
            return False
        blk_th = math.atan2(self._blocked_fwd[1], self._blocked_fwd[0])
        return abs(self._wrap_rad(goal_th - blk_th)) <= self.BLOCKED_HEADING_RAD

    def _is_heading_blocked(self, here: tuple[float, float] | None,
                            goal_th: float, now: float) -> bool:
        if now >= self._blocked_until:
            return False
        return self._is_heading_in_blocked_sector(here, goal_th)

    def _allow_exhausted_local_turn(self, here: tuple[float, float],
                                    goal_th: float, now: float) -> bool:
        """扫描预算耗尽后，仅对偏离受阻扇区的新绕行方向放行有界（``STALL_DETOUR_TURNS`` 次）原地转身。"""
        if self._blocked_fwd is None or self._blocked_xy is None:
            return False
        if self._is_heading_in_blocked_sector(here, goal_th):
            return False
        if (self._detour_turn_th is not None
                and abs(self._wrap_rad(goal_th - self._detour_turn_th)) <= self.BLOCKED_HEADING_RAD):
            return self._detour_turn_since is not None and (now - self._detour_turn_since) <= self.LOCAL_TURN_MAX_S
        if self._detour_turns_left <= 0:
            return False
        self._detour_turns_left -= 1
        self._detour_turn_th = float(goal_th)
        self._detour_turn_since = now
        self._local_turn_since = now
        self._local_turn_sign = 0.0
        return True

    def _blacklist_current_explore_frontier(self, now: float) -> None:
        if self.mode == "explore" and self._anchor is not None:
            g_xy = self.goal_xy()
            if g_xy is not None:
                self._blacklist_frontier(g_xy, now, anchor=self._anchor)
            self._anchor = None

    def _record_local_block(self, here: tuple[float, float], fwd: tuple[float, float] | None,
                            key: tuple[str, str], now: float) -> None:
        """在受阻方向拍临时障碍并记住受阻朝向（跨越异步 replan 的 wait_map 窗口不丢失）。"""
        use_fwd = fwd or self._last_fwd
        self._mark_blocked(here, use_fwd)
        self._block_marked_for = key
        self._stuck_xy = here
        if use_fwd is not None and math.hypot(use_fwd[0], use_fwd[1]) > 1e-6:
            fn = math.hypot(use_fwd[0], use_fwd[1])
            fx, fy = float(use_fwd[0]) / fn, float(use_fwd[1]) / fn
            self._blocked_fwd = (float(use_fwd[0]), float(use_fwd[1]))
            self._blocked_xy = (float(here[0]), float(here[1]))
            self._blocked_until = now + self.BLOCK_TTL_S
            off = self.BLOCK_R_M + self.radius_m + 0.15
            self.note_physical_bump(
                float(here[0]) + fx * off,
                float(here[1]) + fy * off,
                radius_m=self.BLOCK_R_M,
                promote_hits=2,
            )

    def _stall_scan(self, est: dict[str, Any], state: str, reason: str,
                    idle: dict[str, float]) -> dict[str, Any] | None:
        """卡住超过 STALL_S 就原地扫一圈，返回扫描指令；还不到时候 / 额度用完返回 None。

        为什么是扫描而不是重规划：local_obstacle 与 blocked 都不是"路径不好"，
        而是"看不到 / 过不去"。同一个视角重规划会得到同一条路（或同一个拒绝理由），
        再停一次 —— 死循环。扫描换的是【观测】：前向近距锥半角只有 19.7 度
        （框边 atan(0.331 / 0.927)），扫 75 度就把挡在前面的东西移出判定区；同时
        kf_turn_deg = 25 度 会产出新视角关键帧，于是下一轮 on_map_update 看到的是
        【新的几何】，而不是同一批点重算一遍。

        额度：扫满 STALL_SCAN_S 还是同一个卡法就扣一次，扣完 STALL_SCAN_TURNS 次
        仍卡 ⇒ 放弃（交给上层 LLM / 用户），不再原地转圈。
        """
        key = (state, reason)
        now = self._clock()
        if self._stuck_key != key:
            # 换了停住的原因 ⇒ 重新计时，但保留本轮已扫过的累计时长，
            # 防止 start_obstacle / start_too_narrow / wait_map 交替抖动无限刷新 STALL_SCAN_S。
            if self._scan_turn_since is not None:
                self._scan_turn_accum_s += max(0.0, now - self._scan_turn_since)
                while self._scan_turn_accum_s >= self.STALL_SCAN_S and self._scan_budget > 0:
                    self._scan_turn_accum_s -= self.STALL_SCAN_S
                    self._scan_budget -= 1
            self._stuck_key, self._stuck_since = key, now
            self._stuck_fwd = self._last_fwd
            if self._stuck_xy is None:
                self._stuck_xy = self._last_xy
            self._scan_turn_since = None
            return None
        if self._stuck_since is None:
            self._stuck_since = now
            return None
        if now - self._stuck_since < self.STALL_S:
            return None
        if self._scan_budget <= 0:
            # 仅在确实因物理近距障碍（stopped/local_obstacle）卡死时才标临时障碍，
            # 不在 wait_map / goal_unreachable 时往空地上拍假黑块。
            if state == "stopped" and self._block_marked_for != key:
                here = self._last_xy
                if here is not None:
                    self._record_local_block(here, self._stuck_fwd, key, now)
                    self._blacklist_current_explore_frontier(now)
                    self._exhausted_bl_done = True
                    self._need_update(est)
            elif (state == "stopped" and not self._exhausted_bl_done
                  and self.mode == "explore" and self._anchor is not None):
                # 扫开折返阶段可能已提前置 _block_marked_for；若撤块后仍持续指向受阻扇区直至
                # 预算耗尽，仍需把该卡死前沿拉黑一次并触发重规划，交由绕行转身脱困。
                here = self._last_xy
                th = est.get("theta")
                ge = self._follower_goal_err(here, float(th)) if (here is not None and th is not None) else None
                if ge is None or self._is_heading_in_blocked_sector(here, ge[1]):
                    self._blacklist_current_explore_frontier(now)
                    self._exhausted_bl_done = True
                    self._need_update(est)
            return None
        if self._scan_turn_since is None:
            self._scan_turn_since = now
        elif self._scan_turn_accum_s + (now - self._scan_turn_since) >= self.STALL_SCAN_S:
            # 扫满还是同一个卡法 ⇒ 扣一次额度、重新计时
            self._scan_budget -= 1
            self._scan_turn_accum_s = 0.0
            self._stuck_since, self._scan_turn_since = now, None
            return None
        return {"state": "stalled_scan", "reason": "stall_" + str(reason),
                "forward": 0.0, "turn_rate": self._scan_rate(),
                "stuck_for_s": round(now - self._stuck_since, 2)}

    def _scan_rate(self) -> float:
        rate = getattr(self.follow_cfg, "scan_turn_rate", None)
        return float(rate) if rate else math.radians(30.0)

    def confirm_arrival(self) -> None:
        """两阶段到达确认停稳后清空目标并切回 idle。"""
        self._arriving = False
        if self.mode == "goto":
            self._intent("idle")

    def abort_unconfirmed_arrival(self) -> None:
        """到达停稳确认超时后保持停止并清空当前目标（不发 arrived）。"""
        self._arriving = False
        if self.mode == "goto":
            self._intent("idle")

    def verify_short_path(
        self,
        here_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        *,
        max_dist_m: float = 0.75,
        min_clearance_m: float = 0.22,
    ) -> tuple[bool, str | None]:
        """验证距终点极近（如 0.325 m 避障后短步）时是否存在已建图确认安全的短直达走廊。"""
        ng = self.ng
        if ng is None:
            return False, "no_map_grid"
        dx = float(goal_xy[0]) - float(here_xy[0])
        dy = float(goal_xy[1]) - float(here_xy[1])
        dist = math.hypot(dx, dy)
        if not math.isfinite(dist) or dist > max_dist_m:
            return False, "short_path_too_long"
        if dist <= 1e-4:
            return True, None
        step = max(0.03, float(ng.meta.cell_world_m) * 0.45)
        n_steps = max(2, int(math.ceil(dist / step)))
        clr = getattr(ng, "clearance", None)
        center = getattr(ng, "center", None)
        for i in range(1, n_steps + 1):
            u = i / n_steps
            pt = (float(here_xy[0]) + dx * u, float(here_xy[1]) + dy * u)
            rc = ng.to_cell(pt)
            if not ng.inside(rc):
                return False, "short_path_outside_grid"
            cell_v = int(ng.grid[rc])
            if cell_v == OCC:
                return False, "short_path_obstacle"
            if cell_v != FREE:
                if center is None or not bool(center[rc]):
                    return False, "short_path_unknown"
            if clr is not None and float(clr[rc]) < min_clearance_m:
                return False, "short_path_too_narrow"
        return True, None

    def step(
        self,
        est: dict[str, Any],
        *,
        local_stop: bool = False,
        defer_arrival: bool = False,
    ) -> dict[str, Any]:
        idle = {"forward": 0.0, "turn_rate": 0.0}
        # 记下这次的位置与朝向：卡住时 _mark_blocked 要把"过不去"落到具体格上。
        xy = est.get("xy")
        if est.get("state") == "localized" and xy is not None:
            self._last_xy = (float(xy[0]), float(xy[1]))
            th = est.get("theta")
            if th is not None:
                self._last_fwd = (math.cos(float(th)), math.sin(float(th)))
        if self.mode == "idle":
            self._exp_sat_step_xy = None
            self._exp_sat_step_t = None
            return {"state": "idle", "reason": "no_goal", **idle}
        if self.mode == "done":
            self._exp_sat_step_xy = None
            self._exp_sat_step_t = None
            why = str(self.last.get("reason") or "no_frontier")
            return {"state": "explore_done", "reason": why, **idle}
        if self.mode == "explore":
            now_p = float(self._clock())
            if now_p < self._pause_until:
                self._exp_sat_step_xy = None
                self._exp_sat_step_t = None
                return {"state": "wait_map", "reason": "frontier_pause",
                        "pause_left_s": round(self._pause_until - now_p, 2), **idle}
            if self._peek_target_th is not None:
                loc_pk = (est.get("state") == "localized" and self._last_xy is not None and est.get("theta") is not None)
                drifted = (
                    self._peek_origin_xy is not None and self._last_xy is not None
                    and math.hypot(self._last_xy[0] - self._peek_origin_xy[0],
                                   self._last_xy[1] - self._peek_origin_xy[1]) > self.FRONTIER_PEEK_DRIFT_M
                )
                err_pk = self._wrap_rad(self._peek_target_th - float(est["theta"])) if loc_pk else 0.0
                if (not loc_pk) or now_p >= self._peek_until or drifted or abs(err_pk) <= self.FRONTIER_PEEK_DONE_ERR_RAD:
                    return self._finish_explore_frontier(
                        est, now_p,
                        self._peek_goal_xy, self._peek_goal_anc, self._peek_start_free_m2,
                        {"forward": 0.0, "turn_rate": 0.0, "reason": "frontier_peek_done"},
                    )
                if abs(err_pk) > math.radians(165.0) and self._peek_turn_sign != 0.0:
                    sign = self._peek_turn_sign
                else:
                    sign = 1.0 if err_pk >= 0.0 else -1.0
                    self._peek_turn_sign = sign
                max_tr = min(
                    float(self.FRONTIER_PEEK_MAX_RATE_RAD),
                    float(getattr(getattr(self.follower, "cfg", None), "max_turn_rate", self.FRONTIER_PEEK_MAX_RATE_RAD)),
                )
                rate = min(max_tr, max(math.radians(22.0), 1.8 * abs(err_pk)))
                return {"state": "turning", "forward": 0.0,
                        "turn_rate": sign * rate, "reason": "frontier_peek"}
        if self.follower is None:
            self._exp_sat_step_xy = None
            self._exp_sat_step_t = None
            if self._awaiting and self.ng is not None:
                return self._stall_scan(est, "wait_map", "replanning", idle) or {
                    "state": "wait_map", "reason": "replanning", **idle}
            if self.ng is None or est.get("state") != "localized":
                why = str(self.last.get("reason", "no_map"))
                return self._stall_scan(est, "wait_map", why, idle) or {
                    "state": "wait_map", "reason": why, **idle}
            # 规划被拒（目标在 unknown / 不连通……）：等下一次地图更新，不猜。
            why = str(self.last.get("reason", "no_plan"))
            return self._stall_scan(est, "blocked", why, idle) or {
                "state": "blocked", "reason": why, **idle}
        dyn_turn_rad = self.dynamic_turn_in_place_rad
        try:
            out = self.follower.step(est, local_stop=local_stop, turn_in_place_rad=dyn_turn_rad)
        except TypeError:
            out = self.follower.step(est, local_stop=local_stop)
        self._turning_in_place = bool(getattr(self.follower, "_turning_in_place", False))
        if out["state"] == "replan":
            self._local_turn_since = None
            self._local_turn_sign = 0.0
            self._need_update(est)
            return {**out, "forward": 0.0, "turn_rate": 0.0}
        now = self._clock()
        loc_ok = (est.get("state") == "localized" and self._last_xy is not None and est.get("theta") is not None)
        if self.mode == "explore" and loc_ok and self._last_xy is not None and out.get("state") in ("following", "turning", "arrived"):
            now_s = float(now)
            if self._exp_sat_step_t is not None and self._exp_sat_step_xy is not None:
                dt_s = now_s - self._exp_sat_step_t
                if 0.0 < dt_s <= 2.0:
                    self._exp_sat_s += dt_s
                sd = math.hypot(self._last_xy[0] - self._exp_sat_step_xy[0],
                                self._last_xy[1] - self._exp_sat_step_xy[1])
                if sd <= 1.5:
                    self._exp_sat_dist_m += sd
            self._exp_sat_step_xy = self._last_xy
            self._exp_sat_step_t = now_s
        else:
            self._exp_sat_step_xy = None
            self._exp_sat_step_t = None
        cur_th = float(est["theta"]) if loc_ok else 0.0
        if out["state"] == "stopped":
            reason = str(out.get("reason", "stopped"))
            # 仅当目标已落入前向近距锥（|err| <= 20°）时，近距障碍才应截停；若目标在锥外、
            # 未处于扫视中且非刚标堵朝向，允许保持 forward=0 继续原地转向目标，避免在角落
            # 转身掠过墙角时被 local_stop 截停 → _stall_scan 反向扫回 → 无限左右摆动。
            stop_sig = float(getattr(getattr(self.follower, "cfg", None), "stop_sigma_m", 0.9))
            if (reason == "local_obstacle" and self._scan_turn_since is None
                    and (self._scan_budget > 0 or self._detour_turns_left > 0 or self._detour_turn_th is not None)
                    and loc_ok and self._last_xy is not None
                    and float(est.get("sigma_m", 0.0)) <= stop_sig):
                ge = self._follower_goal_err(self._last_xy, cur_th)
                if ge is not None:
                    err, goal_th = ge
                    if (abs(err) > self.LOCAL_TURN_ALIGN_RAD
                            and not self._is_heading_blocked(self._last_xy, goal_th, now)
                            and (self._scan_budget > 0
                                 or self._allow_exhausted_local_turn(self._last_xy, goal_th, now))):
                        if self._local_turn_since is None:
                            self._local_turn_since = now
                        if (now - self._local_turn_since) <= self.LOCAL_TURN_MAX_S:
                            if abs(err) > math.radians(165.0) and self._local_turn_sign != 0.0:
                                sign = self._local_turn_sign
                            else:
                                sign = 1.0 if err > 0.0 else -1.0
                                self._local_turn_sign = sign
                            max_tr = float(getattr(
                                getattr(self.follower, "cfg", None), "max_turn_rate", math.radians(90.0),
                            ))
                            return {"state": "turning", "forward": 0.0,
                                    "turn_rate": sign * max_tr, "reason": "local_obstacle_turn"}
            # local_obstacle 原本唯一出口是"障碍物自己离开"，现在多一条"扫一圈换视角"。
            scanned = self._stall_scan(est, "stopped", reason, idle)
            if scanned is not None:
                return scanned
            return out
        self._local_turn_since = None
        self._local_turn_sign = 0.0
        if out["state"] in ("turning", "following") and loc_ok and self._last_xy is not None:
            # _stall_scan 把障碍刚转出前向锥后，PathFollower 若想立刻折回刚被堵死的方向扇区（±35°）——
            # 无论返回 turning 还是夹角 < turn_in_place 时的带转向 following——都禁止直接甩头撞回：
            # 对 following 仅在机身已转离受阻朝向 >=10° 时拦截（避免误伤"障碍自己走开"的直行通过）；
            # 首次折返立即拍临时障碍并触发重规划，若重规划仍指向同一受阻方向则继续单向扫视直至停稳。
            ge = self._follower_goal_err(self._last_xy, cur_th)
            if ge is not None:
                _err, goal_th = ge
                key_obs = ("stopped", "local_obstacle")
                in_obs_scan = (
                    self._stuck_key == key_obs
                    and self._scan_turn_since is not None
                    and self._stuck_fwd is not None
                    and (self._stuck_xy is None
                         or math.hypot(self._last_xy[0] - self._stuck_xy[0],
                                       self._last_xy[1] - self._stuck_xy[1]) < 0.25)
                )
                aims_stuck = False
                turned_away_from_stuck = False
                if in_obs_scan and self._stuck_fwd is not None:
                    st_th = math.atan2(self._stuck_fwd[1], self._stuck_fwd[0])
                    aims_stuck = abs(self._wrap_rad(goal_th - st_th)) <= self.BLOCKED_HEADING_RAD
                    turned_away_from_stuck = abs(self._wrap_rad(cur_th - st_th)) >= math.radians(10.0)
                heading_blocked = self._is_heading_blocked(self._last_xy, goal_th, now)
                turned_away_from_blk = False
                if heading_blocked and self._blocked_fwd is not None:
                    blk_th = math.atan2(self._blocked_fwd[1], self._blocked_fwd[0])
                    turned_away_from_blk = abs(self._wrap_rad(cur_th - blk_th)) >= math.radians(10.0)
                should_block = (
                    (aims_stuck or heading_blocked)
                    if out["state"] == "turning"
                    else ((aims_stuck and turned_away_from_stuck) or (heading_blocked and turned_away_from_blk))
                )
                if should_block:
                    if self._block_marked_for != key_obs:
                        self._record_local_block(self._last_xy, self._stuck_fwd, key_obs, now)
                        self._need_update(est)
                        return {"state": "wait_map", "reason": "replan_after_local_block", **idle}
                    if self.last.get("blocks_retracted") and self._scan_budget > 1:
                        self._scan_budget = 1
                    scanned = self._stall_scan(est, "stopped", "local_obstacle", idle)
                    if scanned is not None:
                        return scanned
                    return {"state": "stopped", "reason": "local_obstacle", **idle}
        if out["state"] == "following":
            # 只有真正前进移动 >=0.20 m 才清卡住计时；原地 turning 或 1 拍抖动不清计时，
            # 防止 stopped ↔ turning 原地拉锯导致 _stall_scan 永远凑不满 STALL_S。
            dist_stuck = (
                math.inf if (self._stuck_xy is None or self._last_xy is None)
                else math.hypot(self._last_xy[0] - self._stuck_xy[0], self._last_xy[1] - self._stuck_xy[1])
            )
            if dist_stuck >= 0.20 and (self._stuck_key is not None or (dist_stuck >= 0.5 and self._scan_budget < self.STALL_SCAN_TURNS)):
                self._reset_stall(reset_budget=bool(dist_stuck >= 0.5))
        if out["state"] == "arrived":
            if self.mode == "explore":
                reached_xy = self.goal_xy()
                reached_anc = self._anchor
                start_free_m2 = self._exp_target_free_m2
                if loc_ok and self.ng is not None and self._last_xy is not None:
                    unk_th = _frontier_unk_heading(self.ng, self._last_xy)
                    if unk_th is not None:
                        err_pk = self._wrap_rad(unk_th - cur_th)
                        if abs(err_pk) > self.FRONTIER_PEEK_MIN_ERR_RAD:
                            self._peek_target_th = float(unk_th)
                            self._peek_until = float(now) + float(self.FRONTIER_PEEK_MAX_S)
                            self._peek_origin_xy = self._last_xy
                            self._peek_goal_xy = reached_xy
                            self._peek_goal_anc = reached_anc
                            self._peek_start_free_m2 = start_free_m2
                            self._peek_turn_sign = 1.0 if err_pk >= 0.0 else -1.0
                            max_tr = min(
                                float(self.FRONTIER_PEEK_MAX_RATE_RAD),
                                float(getattr(getattr(self.follower, "cfg", None), "max_turn_rate",
                                              self.FRONTIER_PEEK_MAX_RATE_RAD)),
                            )
                            rate = min(max_tr, max(math.radians(22.0), 1.8 * abs(err_pk)))
                            return {"state": "turning", "forward": 0.0,
                                    "turn_rate": self._peek_turn_sign * rate,
                                    "reason": "frontier_peek"}
                return self._finish_explore_frontier(est, now, reached_xy, reached_anc, start_free_m2, out)
            if (defer_arrival or self.defer_goto_arrival) and self.mode == "goto":
                # P0 两阶段到达：先保留目标并进入收步，等待停稳确认后再清目标并发 arrived。
                self._arriving = True
                return {
                    **out,
                    "state": "arriving",
                    "forward": 0.0,
                    "turn_rate": 0.0,
                    "reason": "entering_goal_tol",
                }
            self._intent("idle")
        elif self._arriving and self.mode == "goto":
            # 离开目标容差时先重新验证短路径，避免反复盲目补步。
            self._arriving = False
            self._need_update(est)
            return {
                "state": "wait_map",
                "reason": "replan_after_leave_tol",
                "forward": 0.0,
                "turn_rate": 0.0,
            }
        return out

    def _finish_explore_frontier(
        self,
        est: dict[str, Any],
        now: float,
        reached_xy: tuple[float, float] | None,
        reached_anc: Any,
        start_free_m2: float | None,
        base_out: dict[str, Any],
    ) -> dict[str, Any]:
        gained_free_m2 = (
            (self._last_observed_free_m2 - float(start_free_m2))
            if start_free_m2 is not None
            else math.inf
        )
        self._intent("explore")     # 到了就当看过，下一次更新选新的 frontier
        if reached_xy is not None:
            self._blacklist_frontier(reached_xy, now, anchor=reached_anc)
            if gained_free_m2 < 0.35:
                # 走到前沿后周边平地面积几乎未增长（常见于悬崖/栏杆/玻璃外虚空边），
                # 扩大排斥半径防止探索器沿同一悬崖边缘横向一步步贴边走（与常规前沿黑名单同 TTL 到期恢复）。
                self.blacklist_void_edge(
                    reached_xy,
                    radius_m=self.VOID_BLACKLIST_R_M,
                    ttl_s=self.FRONTIER_BLACKLIST_TTL_S,
                    now=now,
                )
        if self.explore_pause_s > 0.0:
            self._pause_until = now + float(self.explore_pause_s)
        self._need_update(est)
        return {**base_out, "state": "frontier_reached"}


def _is_isolated_pocket(ng: NavGrid, lbl: int) -> bool:
    """判断 ``lbl`` 是否是被 1–2 格窄颈临时掐断的极小可走死角（而非真正探完的全图）。"""
    if lbl <= 0 or ng.labels is None:
        return True
    cw2 = float(ng.meta.cell_world_m) ** 2
    free_mask = ng.grid == FREE
    tot_free = int(free_mask.sum())
    if tot_free * cw2 < 15.0:
        return False
    comp_free = int(((ng.labels == lbl) & free_mask).sum())
    return (comp_free * cw2 < 1.5) and (comp_free < 0.02 * tot_free)


def _overview_component_anchor(
    ng: NavGrid,
    start_xy: tuple[float, float],
    start_snap_m: float = 0.5,
) -> tuple[int, tuple[float, float]] | None:
    """为总览类查询（``major_frontiers`` / ``open_zones``）选定连通分量与参考锚点。

    若起点落入被窄颈临时掐断的极小死角（或已在 ``>= 15 m²`` 大图中短暂落出 ``center``），
    回退到最大 ``FREE`` 连通分量内距起点最近的 ``center`` 格，避免俯视图隐藏全图 ``F#`` / ``Z#``。
    底层 ``frontiers()`` 与路径规划不调用此回退。
    """
    if ng.labels is None or ng.center is None:
        return None
    s_xy = (float(start_xy[0]), float(start_xy[1]))
    snapped = ng.snap_to_center(start_xy, start_snap_m)
    fallback_res: tuple[int, tuple[float, float]] | None = None
    if snapped is not None:
        lbl = int(ng.labels[snapped[0]])
        if lbl > 0 and not _is_isolated_pocket(ng, lbl):
            return lbl, s_xy
        if lbl > 0:
            fallback_res = (lbl, s_xy)
    else:
        cw2 = float(ng.meta.cell_world_m) ** 2
        if int((ng.grid == FREE).sum()) * cw2 < 15.0:
            return None
    free_lbls = ng.labels[ng.grid == FREE]
    if free_lbls.size == 0:
        return fallback_res
    counts = np.bincount(free_lbls)
    if counts.size <= 1:
        return fallback_res
    counts[0] = 0
    main_lbl = int(np.argmax(counts))
    if main_lbl <= 0 or int(counts[main_lbl]) <= 0:
        return fallback_res
    mr, mc = np.nonzero(ng.labels == main_lbl)
    if mr.size == 0:
        return fallback_res
    m = ng.meta
    cw = max(float(m.cell_world_m), 1e-6)
    ws = float(m.world_scale)
    sf_c = (s_xy[0] - float(m.origin_xy_m[0]) * ws) / cw - 0.5
    sf_r = float(ng.grid.shape[0]) - (s_xy[1] - float(m.origin_xy_m[1]) * ws) / cw - 0.5
    best = int(np.argmin((mr.astype(np.float64) - sf_r) ** 2 + (mc.astype(np.float64) - sf_c) ** 2))
    rw = ng.to_world((int(mr[best]), int(mc[best])))
    return main_lbl, (float(rw[0]), float(rw[1]))


def major_frontiers(
    ng: NavGrid,
    start_xy: tuple[float, float],
    *,
    theta: float | None = None,
    blacklist: Sequence[tuple[float, float]] = (),
    blacklist_r_m: float = NavSession.FRONTIER_BLACKLIST_R_M,
    limit: int = 8,
    min_sep_m: float = 2.8,
    min_dist_m: float = NavSession.MIN_EXPLORE_DIST_M,
) -> tuple[list[tuple[Frontier, float, float, float, float]], int, int]:
    """返回全局去重、避开冷却黑名单的 Top ``limit`` 代表性大前沿。

    与 ``NavSession.compute`` 共用 ``_frontier_metrics`` 与 ``_frontier_score``，按空间 NMS
    （``min_sep_m``）去重，供多模态标注俯视图与高层 LLM 做 ``F1..Fk`` 单选题。
    返回 ``([(Frontier, local_unk_m2, local_edge_m, clearance_m, score), ...], total_raw, blacklisted)``。
    """
    lim = max(1, int(limit))
    anc = _overview_component_anchor(ng, start_xy)
    ref_xy = anc[1] if anc is not None else start_xy
    # 测地距离只依赖吸附后的起点格。黑名单、朝向、距离评分和编号仍按请求计算。
    snapped = ng.snap_to_center(ref_xy, 0.5)
    if snapped is None:
        return [], 0, 0
    cached = ng._overview_frontiers
    if cached is not None and cached[0] == snapped[0]:
        fs = [Frontier(*row) for row in cached[1]]
    else:
        fs = frontiers(ng, ref_xy, limit=500)
        ng._overview_frontiers = snapped[0], tuple((f.goal_xy_m, f.path_dist_m, f.size_m) for f in fs)
    total_raw = len(fs)
    if not fs:
        return [], 0, 0
    bl = [(float(bx), float(by)) for bx, by in blacklist if math.isfinite(float(bx)) and math.isfinite(float(by))]
    bl_r = float(blacklist_r_m)
    unbl = [
        f for f in fs
        if not any(math.hypot(float(f.goal_xy_m[0]) - bx, float(f.goal_xy_m[1]) - by) <= bl_r for bx, by in bl)
    ]
    blacklisted = total_raw - len(unbl)
    if not unbl:
        return [], total_raw, blacklisted
    far = [f for f in unbl if float(f.path_dist_m) >= float(min_dist_m)]
    cands = far if far else unbl
    metrics = NavSession._frontier_metrics(ng, cands)
    cur_th = float(theta) if (theta is not None and math.isfinite(float(theta))) else None
    here = (float(start_xy[0]), float(start_xy[1]))
    ranked = sorted(
        (
            (f, lu, le, cl, NavSession._frontier_score(f, lu, le, cl, here, cur_th, float(min_dist_m)))
            for f, (lu, le, cl) in zip(cands, metrics)
        ),
        key=lambda item: item[4],
        reverse=True,
    )
    sep = max(0.0, float(min_sep_m))
    picked: list[tuple[Frontier, float, float, float, float]] = []
    for item in ranked:
        gx, gy = float(item[0].goal_xy_m[0]), float(item[0].goal_xy_m[1])
        if sep > 0.0 and any(math.hypot(gx - float(p[0].goal_xy_m[0]), gy - float(p[0].goal_xy_m[1])) < sep for p in picked):
            continue
        picked.append(item)
        if len(picked) >= lim:
            break
    return picked, total_raw, blacklisted


def open_zones(
    ng: NavGrid,
    start_xy: tuple[float, float],
    *,
    limit: int = 6,
    min_sep_m: float = 4.0,
    min_clearance_m: float = 0.85,
    exclude_xy: Sequence[tuple[float, float]] = (),
    start_snap_m: float = 0.5,
) -> list[tuple[tuple[float, float], float]]:
    """基于已有 ``ng.clearance`` 提取与起点连通的已探空旷区中心 ``[(xy_world, clearance_m), ...]``。

    不额外跑 ``distanceTransform``，按空间 NMS（``min_sep_m``）去重并避开 ``exclude_xy``
    （如出生点与 ``F1..Fk`` 前沿），供无地标房间/大厅的场景导航与标注俯视图使用。
    """
    lim = max(1, int(limit))
    if ng.clearance is None or ng.center is None:
        return []
    anc = _overview_component_anchor(ng, start_xy, start_snap_m=start_snap_m)
    if anc is None:
        return []
    lbl_s = anc[0]
    # 同一连通分量的净空峰值排序与观察者位置无关，排除点变化时重新选取。
    excl = tuple((float(ex), float(ey)) for ex, ey in exclude_xy if math.isfinite(float(ex)) and math.isfinite(float(ey)))
    key = (lbl_s, lim, float(min_sep_m), float(min_clearance_m), excl)
    cached = ng._overview_zones
    if cached is not None and cached[0] == key:
        return list(cached[1])
    cw = max(float(ng.meta.cell_world_m), 1e-6)
    reach = ng.center & (ng.labels == lbl_s) & (ng.grid == FREE)
    if not bool(reach.any()):
        return []
    cl = np.where(reach, np.asarray(ng.clearance, np.float32), np.float32(-1.0))
    # 局部极大值：半径 ~0.9 m 矩形核（OpenCV 可分离膨胀，~1.5 ms）
    rad_c = max(2, int(round(0.9 / cw)))
    ker = np.ones((2 * rad_c + 1, 2 * rad_c + 1), np.uint8)
    local_max = cv2.dilate(cl, ker, borderType=cv2.BORDER_CONSTANT, borderValue=-1.0)
    peaks = reach & (cl >= float(min_clearance_m)) & (cl >= local_max - 1e-6)
    pr, pc = np.nonzero(peaks)
    if pr.size == 0:
        return []
    pvals = cl[pr, pc]
    # 按净空降序、行列升序保证确定性
    order = np.lexsort((pc, pr, -np.round(pvals.astype(np.float64), 3)))
    excl_r = max(1.8, float(min_sep_m) * 0.55)
    sep = max(0.0, float(min_sep_m))
    picked: list[tuple[tuple[float, float], float]] = []
    for idx in order:
        r_i, c_i = int(pr[idx]), int(pc[idx])
        xy = ng.to_world((r_i, c_i))
        wx, wy = float(xy[0]), float(xy[1])
        if any(math.hypot(wx - ex, wy - ey) < excl_r for ex, ey in excl):
            continue
        if sep > 0.0 and any(math.hypot(wx - px, wy - py) < sep for (px, py), _ in picked):
            continue
        picked.append(((wx, wy), float(pvals[idx])))
        if len(picked) >= lim:
            break
    ng._overview_zones = key, tuple(picked)
    return picked


def clamp_ray_to_center(
    ng: NavGrid,
    start_xy: tuple[float, float],
    target_xy: tuple[float, float],
    *,
    stop_on_gap: bool = True,
    min_step_m: float = 0.35,
    start_snap_m: float = 0.5,
) -> tuple[tuple[float, float], float, bool, str] | None:
    """将从 ``start_xy`` 指向 ``target_xy`` 的射线裁剪到已知连通可走中心区。

    * ``stop_on_gap=True``（用于 ``goto_relative``）：从起点沿射线前向步进，遇首个非中心/``UNK``/``OCC``
      即停在边界前最后一个安全格，绝不绕去别的房间。
    * ``stop_on_gap=False``（用于 ``goto --clamp``）：从终点向起点回退，取射线上离终点最近的连通 ``FREE``
      中心格，允许 A* 绕过拐角抵达目标边界。

    返回 ``(clamped_xy, dist_from_start_m, clamped, reason)``；若无距起点 ``>= min_step_m`` 的安全格返回 ``None``。
    """
    snapped = ng.snap_to_center(start_xy, start_snap_m)
    if snapped is None or ng.center is None:
        return None
    s_rc, _ = snapped
    lbl_s = int(ng.labels[s_rc])
    if lbl_s <= 0:
        return None
    sx, sy = float(ng.to_world(s_rc)[0]), float(ng.to_world(s_rc)[1])
    tx, ty = float(target_xy[0]), float(target_xy[1])
    if not (math.isfinite(tx) and math.isfinite(ty)):
        return None
    dx, dy = tx - sx, ty - sy
    total_d = math.hypot(dx, dy)
    t_rc = ng.to_cell((tx, ty))
    if (not stop_on_gap) and ng.inside(t_rc) and bool(ng.center[t_rc]) and int(ng.labels[t_rc]) == lbl_s and int(ng.grid[t_rc]) == FREE:
        return (tx, ty), total_d, False, "exact"
    if total_d < max(1e-6, float(min_step_m)):
        return None
    cw = max(float(ng.meta.cell_world_m), 1e-6)
    step = max(0.02, 0.5 * cw)
    n_steps = max(1, int(math.ceil(total_d / step)))
    if stop_on_gap:
        last_xy: tuple[float, float] | None = None
        last_d = 0.0
        why = "exact"
        for i in range(1, n_steps + 1):
            frac = min(1.0, i / n_steps)
            px, py = sx + dx * frac, sy + dy * frac
            rc = ng.to_cell((px, py))
            if not ng.inside(rc):
                why = "clamped_outside"
                break
            v = int(ng.grid[rc])
            if not (bool(ng.center[rc]) and int(ng.labels[rc]) == lbl_s and v == FREE):
                why = "clamped_obstacle" if v == OCC else ("clamped_unknown" if v == UNK else "clamped_narrow")
                break
            last_xy = (px, py)
            last_d = total_d * frac
        if why == "exact":
            return (tx, ty), total_d, False, "exact"
        if last_xy is None or last_d < float(min_step_m):
            return None
        return last_xy, last_d, True, why
    for i in range(n_steps, 0, -1):
        frac = i / n_steps
        d_cur = total_d * frac
        if d_cur < float(min_step_m):
            break
        px, py = sx + dx * frac, sy + dy * frac
        rc = ng.to_cell((px, py))
        if ng.inside(rc) and bool(ng.center[rc]) and int(ng.labels[rc]) == lbl_s and int(ng.grid[rc]) == FREE:
            return (px, py), d_cur, True, "clamped_to_known"
    return None
