# -*- coding: utf-8 -*-
"""生成需求点名的往返报告（写进工程目录同级的 ROUNDTRIP.md）。"""
import json, hashlib, collections
from pathlib import Path

A = Path(r"G:\vrc_annotation\labels\labels.jsonl")
B = Path(r"G:\vrc_annotation\labels_from_xany\labels.jsonl")
PROJ = Path(r"G:\vrc_annotation\xany")
OUT = Path(r"G:\vrc_annotation\ROUNDTRIP.md")

def load(p):
    d = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line: continue
        o = json.loads(line); d[o["sample_id"]] = o
    return d

a = load(A); b = load(B)
side = json.loads((PROJ / "xany_map.json").read_text(encoding="utf-8"))

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

lines = []
def w(s=""): lines.append(s)

w("# X-AnyLabeling 往返校验报告");
w("");
w("由 `research/tools/_roundtrip_report.py` 生成，可重复运行。");
w("");
w("## 1. 计数");
w("");
w("| 项 | 值 |");
w("|---|---|");
w("| manifest 样本 | 300 |")
w("| 工程图像 | %d |" % len(list((PROJ/"images").glob("*.jpg"))))
w("| 工程 JSON | %d |" % len(list((PROJ/"images").glob("*.json"))))
w("| sidecar 条目 | %d |" % len(side["images"]))
w("| 原始 labels | %d |" % len(a))
w("| 回收 labels | %d |" % len(b))
w("| 原始 labels sha | `%s` |" % sha(A))
w("| 回收 labels sha | `%s` |" % sha(B))

ca = collections.Counter(p["category"] for v in a.values() for p in v["polygons"])
cb = collections.Counter(p["category"] for v in b.values() for p in v["polygons"])
aa = collections.Counter(x for v in a.values() for p in v["polygons"] for x in p.get("attributes", []))
ab = collections.Counter(x for v in b.values() for p in v["polygons"] for x in p.get("attributes", []))
w("");
w("## 2. 分类与属性");
w("");
w("| 类别 | 原始 | 回收 |");
w("|---|---|---|");
for k in sorted(set(ca) | set(cb)):
    w("| %s | %d | %d |" % (k, ca.get(k, 0), cb.get(k, 0)))
w("")
w("| 属性 | 原始 | 回收 |");
w("|---|---|---|");
for k in sorted(set(aa) | set(ab)):
    w("| %s | %d | %d |" % (k, aa.get(k, 0), ab.get(k, 0)))

same_status = sum(1 for k in a if k in b and a[k]["status"] == b[k]["status"])
same_count = sum(1 for k in a if k in b and len(a[k]["polygons"]) == len(b[k]["polygons"]))
coord_ok = coord_bad = 0
for k in a:
    if k not in b: continue
    for p1, p2 in zip(a[k]["polygons"], b[k]["polygons"]):
        if p1["category"] != p2["category"]: continue
        for q1, q2 in zip(p1["points"], p2["points"]):
            if abs(q1[0]-q2[0]) < 1e-9 and abs(q1[1]-q2[1]) < 1e-9: coord_ok += 1
            else: coord_bad += 1
w("");
w("## 3. 逐项一致性");
w("");
w("| 检查 | 结果 |");
w("|---|---|");
w("| sample_id 集合相同 | %s |" % ("是" if set(a)==set(b) else "否"))
w("| status 相同 | %d / %d |" % (same_status, len(a)))
w("| 多边形数相同 | %d / %d |" % (same_count, len(a)))
w("| 坐标逐位一致 | %d 处，不一致 %d 处 |" % (coord_ok, coord_bad))
w("| 类别计数相同 | %s |" % ("是" if ca == cb else "否"))
w("| 属性计数相同 | %s |" % ("是" if aa == ab else "否"))

w("");
w("## 4. 结论");
w("");
零差异 = (set(a)==set(b) and same_status==len(a) and same_count==len(a)
           and coord_bad==0 and dict(ca)==dict(cb) and dict(aa)==dict(ab))
w("**往返零差异：%s**" % ("是" if 零差异 else "否"))
w("")
w("> 注意：本报告校验的是「导出→回收」这条链路自身的保真度，")
w("> **不是**人工标注质量，也不代表视觉塔已具备语义。")

OUT.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
print(chr(10).join(lines[-10:]))
print("written:", OUT)