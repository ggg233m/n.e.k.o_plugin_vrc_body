# -*- coding: utf-8 -*-
"""2B 零样本点定位最小验证（G6 定案 §5.4）。

在 A770 上用 inferzero serverz.exe 跑未微调的 Qwen3.5-2B-GGUF（Q4_K_M + mmproj-F16），
对 25 个正样本（15 张硬核实拍帧上的 15 个目标 + 2 个留出世界 10 个目标）和 8 个负样本做零样本 2D 点定位：
  * 归一化 0-1000 坐标；回绘红点到 2x 原图（out/overlays/）供人工核验；
  * 命中判据：预测点落在人工标注的目标框内（box IoU 不适用单点）；
  * 记录端到端墙钟、server timings（predicted_ms = 纯生成）、tokens；
  * 支持三种输出格式：vis（默认）/ vis_close（带 close 判断）/ point_2d。

用法：
  .venv\\Scripts\\python.exe tools\\vla2b_probe_eval.py --out .tmp\\vla2b_eval
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
DATASET = Path(r'G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos_v2')
SERVER = 'http://127.0.0.1:18110'

# ---- 评测集：人工目视标注（448x256 像素坐标 [x0,y0,x1,y1]；负样本 box=None）
#    来源：.tmp/g6_*.jpg（实拍 wrld_paint / wrld_water） + 留出世界 wrld_Soft_Sea / wrld_paint_night 数据集原图
EVAL_SET = [
    # --- 硬核实拍：亮画室 wrld_paint（训练集内世界） ---
    dict(id='P01', split='real_in_train', world='wrld_paint', img='.tmp/g6_m5_start.jpg', obj='wooden easel', box=[138, 78, 204, 210], note='左前木画架'),
    dict(id='P02', split='real_in_train', world='wrld_paint', img='.tmp/g6_map2_goto_table_s3.jpg', obj='wooden worktable', box=[310, 128, 435, 200], note='右侧长木桌'),
    dict(id='P03', split='real_in_train', world='wrld_paint', img='.tmp/g6_m5_goto_mid.jpg', obj='large window', box=[224, 0, 442, 147], note='右侧大窗'),
    dict(id='P04', split='real_in_train', world='wrld_paint', img='.tmp/g6_m5_goto_mid.jpg', obj='wooden worktable', box=[267, 133, 442, 186], note='窗下木桌'),
    dict(id='P05', split='real_in_train', world='wrld_paint', img='.tmp/g6_m5_goto_end.jpg', obj='blue bottle', box=[352, 118, 388, 168], note='桌上蓝瓶'),
    dict(id='P06', split='real_in_train', world='wrld_paint', img='.tmp/g6_m5_goto_start.jpg', obj='wooden easel', box=[311, 86, 348, 146], note='远处白画板画架'),
    dict(id='P07', split='real_in_train', world='wrld_paint', img='.tmp/g6_m5_goto_start.jpg', obj='large window', box=[285, 25, 410, 120], note='白墙大窗'),
    dict(id='P08', split='real_in_train', world='wrld_paint', img='.tmp/g6_m5_goto_start.jpg', obj='tree trunk', box=[128, 0, 178, 250], note='前景深色树干'),
    # --- 硬核实拍：暗夜海滩 wrld_water（训练集内世界） ---
    dict(id='P09', split='real_in_train', world='wrld_water', img='.tmp/g6_m5_sea_lookat_left2_end.jpg', obj='white tent', box=[101, 90, 229, 156], note='暗光帐篷居中'),
    dict(id='P10', split='real_in_train', world='wrld_water', img='.tmp/g6_m5_sea_lookat_left2_end.jpg', obj='campfire', box=[150, 140, 190, 190], note='火堆火苗'),
    dict(id='P11', split='real_in_train', world='wrld_water', img='.tmp/g6_m5_sea_lookat_left2_start.jpg', obj='white tent', box=[0, 55, 80, 150], note='左缘截断的帐篷'),
    dict(id='P12', split='real_in_train', world='wrld_water', img='.tmp/g6_m5_sea_lookat_left_start.jpg', obj='white tent', box=[220, 118, 260, 136], note='远处小帐篷'),
    dict(id='P13', split='real_in_train', world='wrld_water', img='.tmp/g6_m5_sea_lookat_rightprep3.jpg', obj='white projection screen', box=[238, 72, 283, 165], note='白色投影幕'),
    dict(id='P14', split='real_in_train', world='wrld_water', img='.tmp/g6_m5_sea_goto_s4.jpg', obj='grass', box=[220, 25, 448, 190], note='右侧高草'),
    dict(id='P15', split='real_in_train', world='wrld_water', img='.tmp/g6_m5_sea_goto_s8.jpg', obj='grass', box=[120, 30, 448, 250], note='中右侧高草'),
    # --- 留出世界 wrld_Soft_Sea（零泄漏评估集） ---
    dict(id='P16', split='heldout', world='wrld_Soft_Sea', img=str(DATASET / '20261031_034606/images/000165_L.jpg'), obj='black signboard', box=[23, 66, 126, 194], note='左侧 VIP Room 黑色告示屏'),
    dict(id='P17', split='heldout', world='wrld_Soft_Sea', img=str(DATASET / '20261031_034606/images/000165_L.jpg'), obj='arched doorway', box=[132, 12, 251, 180], note='拱形门'),
    dict(id='P18', split='heldout', world='wrld_Soft_Sea', img=str(DATASET / '20261031_034606/images/000165_L.jpg'), obj='black television', box=[262, 66, 310, 110], note='壁挂小电视'),
    dict(id='P19', split='heldout', world='wrld_Soft_Sea', img=str(DATASET / '20261031_034606/images/000423_L.jpg'), obj='sectional sofa', box=[100, 130, 390, 256], note='环形沙发整体'),
    dict(id='P20', split='heldout', world='wrld_Soft_Sea', img=str(DATASET / '20261031_034606/images/000471_L.jpg'), obj='ocean', box=[0, 25, 120, 200], note='左侧窗外海景'),
    # --- 留出世界 wrld_paint_night（零泄漏评估集） ---
    dict(id='P21', split='heldout', world='wrld_paint_night', img=str(DATASET / '20261031_024251/images/000169_L.jpg'), obj='metal shelving', box=[109, 92, 168, 140], note='暗光金属架'),
    dict(id='P22', split='heldout', world='wrld_paint_night', img=str(DATASET / '20261031_024251/images/000169_L.jpg'), obj='vine tree trunk', box=[200, 10, 290, 160], note='藤蔓树干'),
    dict(id='P23', split='heldout', world='wrld_paint_night', img=str(DATASET / '20261031_024251/images/000169_L.jpg'), obj='dark doorway', box=[386, 70, 448, 200], note='右侧暗门洞'),
    dict(id='P24', split='heldout', world='wrld_paint_night', img=str(DATASET / '20261031_024251/images/000673_L.jpg'), obj='wooden worktable', box=[300, 110, 390, 190], note='暗处木桌'),
    dict(id='P25', split='heldout', world='wrld_paint_night', img=str(DATASET / '20261031_024251/images/000649_L.jpg'), obj='brick wall', box=[0, 0, 150, 200], note='左侧砖墙'),
]
# 负样本（对象在帧内确实不存在）
NEGATIVES = [
    dict(id='N01', split='real_in_train', world='wrld_paint', img='.tmp/g6_m5_start.jpg', obj='red bus'),
    dict(id='N02', split='real_in_train', world='wrld_paint', img='.tmp/g6_m5_start.jpg', obj='wooden bookshelf'),
    dict(id='N03', split='heldout', world='wrld_Soft_Sea', img=str(DATASET / '20261031_034606/images/000165_L.jpg'), obj='tripod'),
    dict(id='N04', split='heldout', world='wrld_Soft_Sea', img=str(DATASET / '20261031_034606/images/000471_L.jpg'), obj='red car'),
    dict(id='N05', split='heldout', world='wrld_paint_night', img=str(DATASET / '20261031_024251/images/000649_L.jpg'), obj='round coffee table'),
    dict(id='N06', split='heldout', world='wrld_paint_night', img=str(DATASET / '20261031_024251/images/000673_L.jpg'), obj='computer monitor'),
    dict(id='N07', split='heldout', world='wrld_paint_night', img=str(DATASET / '20261031_024251/images/000649_L.jpg'), obj='floating platform'),
    dict(id='N08', split='real_in_train', world='wrld_water', img='.tmp/g6_m5_sea_lookat_left2_end.jpg', obj='wooden pier'),
]

PROMPT_VIS = ('Locate the {obj} in this image. Answer with a JSON object: {{"vis": true, "p": [x, y]}} if visible, '
              'where x,y are normalized integers 0-1000 (origin top-left, x right, y down); otherwise {{"vis": false}}.')
PROMPT_VIS_CLOSE = ('Locate the {obj} in this image. Answer ONLY JSON: {{"vis": true, "p": [x, y], "close": false}} if visible, '
                    'where x,y are normalized integers 0-1000 (origin top-left, x right, y down); "close" is true if it is within 1 metre. Otherwise {{"vis": false}}.')
PROMPT_POINT2D = ('Find the {obj} in this image. Output ONLY JSON in the form {{"point_2d": [x, y], "label": "{obj}"}}. '
                   'Coordinates are normalized integers from 0 to 1000 (origin top-left, x right, y down). '
                   'If the {obj} is not visible, output {{"point_2d": [], "label": "{obj}"}}.')
# Qwen3-VL / Qwen3.5 官方 2d_grounding cookbook 的原生措辞（bbox_2d: 0-1000 归一化 [x1,y1,x2,y2]）。
# 官方示例: 'Locate the top right brown cake, output its bbox coordinates using JSON format.'
# 负样本靠“模型不输出该类别”表达（官方：negative categories are supported and will be skipped during generation）。
PROMPT_BBOX_2D = ('Locate the {obj} in the image and report its bbox coordinates in JSON format: '
                   '{{"bbox_2d": [x1, y1, x2, y2], "label": "{obj}"}}. '
                   'Coordinates are normalized integers 0-1000 (origin top-left, x right, y down). '
                   'If the {obj} is not visible, return [].')
# 官方 cookbook 极简原生措辞（0.8B 对冗长格式模板会吐出 [0,1000]/[0,0] 这类畸形值，但对短句输出正常）。
PROMPT_BBOX_NATIVE = 'Locate the {obj}, report the bbox coordinates in JSON format.'
PROMPT_POINT_NATIVE = 'Locate the {obj}. Output the point coordinates in JSON format.'


def parse_json_list(s: str):
    """把模型输出解析成对象列表（兼容 ```json 围栏、多对象、空列表）。"""
    s = (s or '').strip()
    s = re.sub(r'^```(?:json)?\s*', '', s)
    s = re.sub(r'\s*```$', '', s)
    try:
        o = json.loads(s)
    except Exception:
        m = re.search(r'\[.*?\]', s, re.S)
        o = None
        if m:
            try: o = json.loads(m.group(0))
            except Exception: o = None
        if o is None:
            m = re.search(r'\{.*?\}', s, re.S)
            if m:
                try: o = json.loads(m.group(0))
                except Exception: o = None
    if isinstance(o, dict): return [o]
    if isinstance(o, list): return [x for x in o if isinstance(x, dict)]
    return []


def parse_json_obj(s: str):
    lst = parse_json_list(s)
    return lst[0] if lst else None


def iou(a, b):
    if not a or not b: return 0.0
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1]) + max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def draw_overlay(src, pred_px, box, out_path, title, pred_box_px=None):
    im = Image.open(src).convert('RGB'); W, H = im.size
    big = im.resize((W * 2, H * 2), Image.LANCZOS); d = ImageDraw.Draw(big)
    if box:
        d.rectangle([box[0]*2, box[1]*2, box[2]*2, box[3]*2], outline=(0, 220, 90), width=3)
    if pred_box_px:
        x1, y1, x2, y2 = [v * 2 for v in pred_box_px]
        d.rectangle([x1, y1, x2, y2], outline=(255, 170, 0), width=4)
    if pred_px:
        cx, cy = pred_px[0] * 2, pred_px[1] * 2; r = 16
        d.ellipse([cx-r, cy-r, cx+r, cy+r], outline=(255, 30, 30), width=5)
        d.line([cx-r-12, cy, cx+r+12, cy], fill=(255, 30, 30), width=4)
        d.line([cx, cy-r-12, cx, cy+r+12], fill=(255, 30, 30), width=4)
    d.rectangle([0, 0, W*2, 22], fill=(0, 0, 0))
    d.text((5, 4), title.encode('ascii', 'replace').decode(), fill=(255, 255, 0))
    big.save(out_path, quality=90)


def ask(server, img_bytes, prompt, max_tokens=None, temperature=0.0, model='qwen35-2b-Q4_K_M'):
    b64 = base64.b64encode(img_bytes).decode('ascii')
    body = {'model': model,
            'messages': [{'role': 'user', 'content': [
                {'type': 'text', 'text': prompt},
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}}]}],
            'max_tokens': max_tokens, 'temperature': temperature, 'presence_penalty': 0.0,
            'frequency_penalty': 0.0, 'repeat_penalty': 1.0, 'stream': False, 'reasoning_effort': 'none', 'cache_prompt': True}
    req = urllib.request.Request(server.rstrip('/') + '/v1/chat/completions', data=json.dumps(body).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    r = json.loads(urllib.request.urlopen(req, timeout=180).read().decode('utf-8'))
    dt = time.perf_counter() - t0
    return r, dt


def in_box(x, y, box):
    return box is not None and box[0] <= x <= box[2] and box[1] <= y <= box[3]


def box_dist(x, y, box):
    dx = max(box[0] - x, 0, x - box[2]); dy = max(box[1] - y, 0, y - box[3])
    return (dx * dx + dy * dy) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='.tmp/vla2b_eval')
    ap.add_argument('--server', default=SERVER)
    ap.add_argument('--prompt', default='vis', choices=['vis', 'vis_close', 'point_2d', 'bbox_2d', 'bbox_native', 'point_native'])
    ap.add_argument('--model', default='qwen35-2b-Q4_K_M', help='serverz loaded model id (sent in body.model)')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    out_dir = REPO / a.out if not os.path.isabs(a.out) else Path(a.out)
    ov_dir = out_dir / 'overlays'; ov_dir.mkdir(parents=True, exist_ok=True)
    template = {'vis': PROMPT_VIS, 'vis_close': PROMPT_VIS_CLOSE, 'point_2d': PROMPT_POINT2D, 'bbox_2d': PROMPT_BBOX_2D,
                'bbox_native': PROMPT_BBOX_NATIVE, 'point_native': PROMPT_POINT_NATIVE}[a.prompt]
    bbox_mode = a.prompt in ('bbox_2d', 'bbox_native')
    max_tokens = 160 if bbox_mode else 96
    positives = [c for c in EVAL_SET if c.get('box')]
    negatives = list(NEGATIVES)
    items = [dict(kind='pos', **c) for c in positives] + [dict(kind='neg', **c) for c in negatives]
    if a.limit: items = items[:a.limit]
    results = []
    t_start = time.time()
    for i, it in enumerate(items):
        p = Path(it['img']); p = p if p.is_absolute() else REPO / p
        raw = p.read_bytes()
        W, H = Image.open(io.BytesIO(raw)).size
        prompt = template.format(obj=it['obj'])
        try:
            r, dt = ask(a.server, raw, prompt, max_tokens=max_tokens, model=a.model)
            msg = (r.get('choices') or [{}])[0].get('message') or {}
            content = msg.get('content') or ''
            timings = r.get('timings') or {}; usage = r.get('usage') or {}
            finish = (r.get('choices') or [{}])[0].get('finish_reason')
            objs = parse_json_list(content)
            vis = None; p_norm = None; pred_px = None; pred_norm = None; valid = False
            pred_box_norm = None; pred_box_px = None; best_iou = None; hit = None; dist = None; box_found = None
            if bbox_mode:
                boxes = []
                for o in objs:
                    bb = o.get('bbox_2d') if isinstance(o, dict) else None
                    if isinstance(bb, list) and len(bb) == 4:
                        try:
                            x1, y1, x2, y2 = [float(v) for v in bb]
                            x1, x2 = sorted([x1, x2]); y1, y2 = sorted([y1, y2])
                            # 兼容 0-1 归一化（个别输出）：若全部 <= 1 则放大到 0-1000
                            if max(x1, x2, y1, y2) <= 1.0:
                                x1, x2, y1, y2 = x1*1000, x2*1000, y1*1000, y2*1000
                            boxes.append((x1, y1, x2, y2, str(o.get('label', ''))))
                        except Exception: pass
                boxes_n = [dict(x1=round(b[0],1), y1=round(b[1],1), x2=round(b[2],1), y2=round(b[3],1), label=b[4]) for b in boxes]
                box_found = len(boxes) > 0
                if it['kind'] == 'pos' and boxes:
                    g = it['box']; g_n = [g[0]/W*1000, g[1]/H*1000, g[2]/W*1000, g[3]/H*1000]
                    ious = [iou([b[0], b[1], b[2], b[3]], g_n) for b in boxes]
                    k = max(range(len(boxes)), key=lambda j: ious[j])
                    bx = boxes[k]; best_iou = round(ious[k], 3)
                    cx_n, cy_n = (bx[0]+bx[2])/2, (bx[1]+bx[3])/2
                    pred_box_norm = [bx[0], bx[1], bx[2], bx[3]]
                    pred_norm = [cx_n, cy_n]
                    pred_box_px = [round(bx[0]/1000*W), round(bx[1]/1000*H), round(bx[2]/1000*W), round(bx[3]/1000*H)]
                    pred_px = [round(cx_n/1000*W), round(cy_n/1000*H)]
                    valid = True; vis = True
                    hit = bool(in_box(pred_px[0], pred_px[1], g))
                    dist = round(box_dist(pred_px[0], pred_px[1], g), 1)
                elif it['kind'] == 'pos' and not boxes:
                    vis = False
                elif it['kind'] == 'neg':
                    vis = bool(boxes); box_found = bool(boxes)
                    if boxes:
                        bx = boxes[0]; pred_box_norm = [bx[0], bx[1], bx[2], bx[3]]
                        pred_box_px = [round(bx[0]/1000*W), round(bx[1]/1000*H), round(bx[2]/1000*W), round(bx[3]/1000*H)]
                        pred_px = [round((bx[0]+bx[2])/2/1000*W), round((bx[1]+bx[3])/2/1000*H)]
                    hit = (not boxes)  # 负样本：不输出任何框 = 正确拒答
            else:
                obj = parse_json_obj(content)
                if obj is not None and 'vis' not in obj and 'point_2d' in obj:
                    p2 = obj.get('point_2d')
                    obj = dict(obj, vis=bool(isinstance(p2, list) and len(p2) >= 2), p=p2)
                vis = bool(obj.get('vis')) if obj is not None else None
                p_norm = obj.get('p') if obj else None
                if vis and isinstance(p_norm, list) and len(p_norm) >= 2:
                    try:
                        nx, ny = float(p_norm[0]), float(p_norm[1]); valid = True
                        pred_norm = [nx, ny]; pred_px = [round(nx / 1000 * W), round(ny / 1000 * H)]
                    except Exception: pass
                if it['kind'] == 'pos':
                    hit = bool(valid and in_box(pred_px[0], pred_px[1], it['box']))
                    if valid: dist = round(box_dist(pred_px[0], pred_px[1], it['box']), 1)
                else:
                    hit = (vis is False)
            delta_cx = None
            if it['kind'] == 'pos' and pred_px and it.get('box'):
                gcx, gcy = (it['box'][0]+it['box'][2])/2, (it['box'][1]+it['box'][3])/2
                delta_cx = round(pred_px[0] - gcx, 1)
            ov = None
            if i < 100:
                ov = (ov_dir / ('%s_%s.jpg' % (it['id'], it['obj'].replace(' ', '_')))).relative_to(out_dir).as_posix()
                if bbox_mode:
                    label = '%s %s | boxes=%d c=%s IoU=%.2f | %s' % (it['id'], it['obj'], len(objs) if isinstance(objs, list) else 0, pred_px, (best_iou or 0.0), 'HIT' if hit else 'MISS')
                else:
                    label = '%s %s | vis=%s p=%s | %s' % (it['id'], it['obj'], vis, pred_px, 'HIT' if hit else 'MISS')
                try: draw_overlay(p, (pred_px if (vis and (bbox_mode or vis is True)) else None), it.get('box'), out_dir / ov, label, pred_box_px=pred_box_px if bbox_mode else None)
                except Exception as e: ov = None
            rec = dict(kind=it['kind'], id=it['id'], split=it['split'], world=it['world'], img=str(p),
                       obj=it['obj'], box=it.get('box'), note=it.get('note'), vis=vis, p_norm=pred_norm,
                       p_px=pred_px, hit=hit, dist_px=dist, content=content, finish_reason=finish,
                       wall_ms=round(dt * 1000, 1), predicted_ms=timings.get('predicted_ms'),
                       prompt_ms=timings.get('prompt_ms'), cache_n=timings.get('cache_n'),
                       predicted_n=timings.get('predicted_n'), total_tokens=usage.get('total_tokens'),
                       overlay=ov, bbox_2d=pred_box_norm, bbox_px=pred_box_px, box_iou=best_iou,
                       delta_center_x_px=delta_cx, n_boxes=len(objs), prompt_name=a.prompt, model=a.model)
            results.append(rec)
            if bbox_mode:
                print('%s %-4s %-18s boxes=%d c=%s IoU=%s %s wall=%.2fs gen=%.0fms' % (
                    it['id'], it['kind'], it['obj'][:18], len(objs), str(pred_px), best_iou, ('HIT' if hit else 'MISS'), dt, timings.get('predicted_ms') or 0), flush=True)
            else:
                print('%s %-4s %-18s vis=%-5s p_px=%-12s %s wall=%.2fs gen=%.0fms' % (
                    it['id'], it['kind'], it['obj'][:18], vis, str(pred_px), ('HIT' if hit else 'MISS'), dt, timings.get('predicted_ms') or 0), flush=True)
        except Exception as e:
            rec = dict(kind=it['kind'], id=it['id'], split=it['split'], world=it['world'], img=str(p), obj=it['obj'],
                       box=it.get('box'), error='%s: %s' % (type(e).__name__, str(e)[:200]))
            results.append(rec); print(it['id'], 'ERROR', rec['error'], flush=True)
    # ---- 统计
    def block(rs):
        pos = [r for r in rs if r['kind'] == 'pos' and 'error' not in r]
        neg = [r for r in rs if r['kind'] == 'neg' and 'error' not in r]
        vis_true = [r for r in pos if r['vis'] is True]
        ok = [r for r in pos if r['hit']]
        rej = [r for r in neg if r['hit']]
        walls = sorted(r['wall_ms'] for r in rs if 'wall_ms' in r)
        gens = sorted(r['predicted_ms'] for r in rs if r.get('predicted_ms') is not None)
        pct = lambda k, n: (round(100.0 * k / n, 1) if n else None)
        out = dict(n_pos=len(pos), hit=len(ok), hit_rate_pct=pct(len(ok), len(pos)),
                   reported_vis=len(vis_true), vis_rate_pct=pct(len(vis_true), len(pos)),
                   n_neg=len(neg), correctly_refused=len(rej), refusal_rate_pct=pct(len(rej), len(neg)),
                   wall_median_ms=(round(walls[len(walls)//2], 1) if walls else None),
                   wall_max_ms=(walls[-1] if walls else None),
                   gen_median_ms=(round(gens[len(gens)//2], 1) if gens else None))
        if bbox_mode:
            ious = [r['box_iou'] for r in pos if r.get('box_iou') is not None]
            out['n_with_box'] = len(ious)
            out['mean_iou'] = round(sum(ious)/len(ious), 3) if ious else None
            out['iou50'] = sum(1 for v in ious if v >= 0.5)
            out['iou50_rate_pct'] = pct(out['iou50'], len(pos))
            out['iou30'] = sum(1 for v in ious if v >= 0.3)
            out['iou30_rate_pct'] = pct(out['iou30'], len(pos))
            out['gen_tokens_median'] = sorted(r.get('predicted_n') or 0 for r in rs)[len(rs)//2] if rs else None
        return out
    summary = dict(server=a.server, model=a.model, prompt=a.prompt, n_items=len(results), elapsed_s=round(time.time()-t_start, 1),
                   overall=block(results),
                   by_split={sp: block([r for r in results if r['split'] == sp]) for sp in ('real_in_train', 'heldout')},
                   by_world={w: block([r for r in results if r['world'] == w]) for w in sorted(set(r['world'] for r in results))})
    (out_dir / 'results.json').write_text(json.dumps(dict(summary=summary, results=results), ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'results.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in results), encoding='utf-8')
    print('\n==== SUMMARY ===='); print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
