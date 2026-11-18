# -*- coding: utf-8 -*-
"""可见区域人工标注工具（离线，仅标准库 + Pillow）。

本包只服务于**人工语义标注**：把 VRChat 录制帧里肉眼可见的区域标成
floor / wall / object / unknown / ceiling / self_body / sky，供后续冻结视觉塔的跨世界 probe 使用。

明确不做的事（写死在这里，防止后来者顺手扩权）：

* 不把 "object" 改名成 "obstacle"。仓库没有 Unity 碰撞体或可通行性真值，
  把"看起来像障碍物"当成"不能走"是没有真值支撑的推断。
* ceiling 仅表示可见的建筑顶面；开放天空标为 sky；录制者自己的手臂标为 self_body。
* object 属性只记录有证据的正例；无碰撞必须实测，未标属性导出为未知而非负例。
* 不读 SGBM / traversability.jsonl / 模型预测 / 已有动作标签来预填类别。
  这些都是模型或几何派生物，拿来当真值等于自己证明自己。
* 不改写任何源录制、checkpoint 或正式评测数据集。标注只写用户指定的输出目录。

入口见 research/tools/annotate_regions.py，
文档见 Docs/人工标注-可见区域标注工具（2026-11-06）.md。
"""

__all__ = ["__version__"]
__version__ = "1.0.0"
