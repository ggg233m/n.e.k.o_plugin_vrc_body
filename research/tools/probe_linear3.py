"""探针 v3：修正 id 映射 + 绝对值特征 + 非线性模型（2026-11-26）。

修的三个问题：
  1. **id 映射**：cache 文件名是原始样本 id（%06d.npy），不是 tr 的位置。
     旧代码用 files[k] 配 tr[k]，4999/5000 全错 -> 之前所有探针结果作废。
  2. **绝对值特征**：「转不转」和幅度只与 |last_x|/|omega| 有关，带符号会被抵消。
  3. **非线性**：线性模型抓不到 |x| 这种结构，加 GBDT 对照。

另外：索引相邻样本相隔 0.6s（帧号差 18），不是 0.2s；
真正的 0.2s 惯性信号要看 hist[-1] 的 last_x（corr=0.646）。
"""
import sys, argparse
sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")
from pathlib import Path
import numpy as np
import action_text as AT
from sft_corpus import attach_pitch_delta, attach_history, attach_intent, build_messages
import train_policy_lora as T

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_score, cross_val_predict
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="sft_N2")
ap.add_argument("--pca", type=int, default=64)
ap.add_argument("--grid", type=int, default=3)
args = ap.parse_args()

ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
samples = T.build_index(ds, None)
attach_pitch_delta(samples)
attach_history(samples, 20)
attach_intent(samples)
sp = np.load(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_world.npz")
tr = [int(x) for x in sp["train"]]
CACHE = Path(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.venv_xpu\runs") / args.run / "vision_cache"

def X(i):
    tgt = build_messages(samples[i], n_history=0)[1]
    return AT.parse_x_token(tgt[len(AT.ACTION_START):].replace(AT.ACTION_END,"").strip().split(" ")[0])

def lastx(i):
    h = samples[i].get("hist") or []
    if not h: return 0
    t = (h[-1] or {}).get("act_text") or ""
    v = AT.parse_x_token(t.replace("<|action_start|>","").strip().split(" ")[0])
    return 0 if v is None else v

def numf(i):
    s = samples[i]
    b = s.get("body") or [0.0, 0.0]
    lx = float(lastx(i))
    om = float(s.get("body_omega") or 0.0)
    it = s.get("intent") or "STRAIGHT"
    iv = -1.0 if it == "LEFT" else (1.0 if it == "RIGHT" else 0.0)
    return [lx, abs(lx), om, abs(om), float(b[1]), iv,
            float(s.get("pitch_now") or 0.0), float((s.get("wp") or [0,0])[0])]

# 只用 cache 里实际存在的样本
avail = [i for i in tr if (CACHE / ("%06d.npy" % i)).exists()]
print("RESULT 可用样本 %d / tr %d" % (len(avail), len(tr)), flush=True)

print("RESULT 拟合 PCA(%d) ..." % args.pca, flush=True)
sub = []
for k in range(0, len(avail), max(1, len(avail) // 300)):
    sub.append(np.load(CACHE / ("%06d.npy" % avail[k])).astype(np.float32))
    if len(sub) >= 300: break
sub = np.concatenate(sub, 0)
pca = PCA(n_components=args.pca, random_state=0).fit(sub)
print("RESULT PCA 解释方差 = %.3f" % pca.explained_variance_ratio_.sum(), flush=True)
del sub

H, W = 16, 28
def pool9(arr):
    z = pca.transform(arr).reshape(H, W, -1)
    g = args.grid
    out = []
    for hh in np.array_split(np.arange(H), g):
        for ww in np.array_split(np.arange(W), g):
            out.append(z[hh][:, ww].mean(axis=(0, 1)))
    return np.concatenate(out)

print("RESULT 提取特征（按 id 正确映射）...", flush=True)
Fc, Fp, Fn, y, grp, idx_ok = [], [], [], [], [], []
for k, i in enumerate(avail):
    x = X(i)
    if x is None: continue
    cur = pool9(np.load(CACHE / ("%06d.npy" % i)).astype(np.float32))
    # 前一帧 = 同一 session、t 最接近 i.t - 0.2 的样本
    pv = np.zeros_like(cur)
    tgt_t = float(samples[i]["t"]) - 0.2
    best, bd = None, 1e9
    for j in range(max(0, i - 8), min(len(samples), i + 8)):
        if samples[j]["sid"] != samples[i]["sid"]: continue
        d = abs(float(samples[j]["t"]) - tgt_t)
        if d < bd: bd, best = d, j
    if best is not None and bd < 0.05 and (CACHE / ("%06d.npy" % best)).exists():
        pv = pool9(np.load(CACHE / ("%06d.npy" % best)).astype(np.float32))
    Fc.append(cur); Fp.append(pv); Fn.append(numf(i)); y.append(x); grp.append(samples[i]["sid"])
    if (k+1) % 1000 == 0:
        print("RESULT   %d/%d" % (k+1, len(avail)), flush=True)
Fc=np.array(Fc,np.float32); Fp=np.array(Fp,np.float32); Fn=np.array(Fn,np.float32)
y=np.array(y); grp=np.array(grp)
print("RESULT 特征 cur=%s prev=%s num=%s  groups=%d" % (Fc.shape, Fp.shape, Fn.shape, len(set(grp))))

Fvis = np.hstack([Fc, Fc - Fp])
Fmix = np.hstack([Fc, Fc - Fp, Fn])
gkf = GroupKFold(n_splits=4)

def evl(name, Xf, yb):
    best = None
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=C))
        try:
            a = cross_val_score(p, Xf, yb, cv=gkf, groups=grp, scoring="balanced_accuracy")
            f = cross_val_score(p, Xf, yb, cv=gkf, groups=grp, scoring="f1")
        except Exception: continue
        if best is None or a.mean() > best[0]: best = (a.mean(), a.std(), f.mean(), C)
    if best: print("RESULT   %-18s LR   bal=%.3f±%.3f F1=%.3f (C=%g)" % (name, *best))

def evg(name, Xf, yb):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_depth=4,
                                       class_weight="balanced", random_state=0)
    a = cross_val_score(m, Xf, yb, cv=gkf, groups=grp, scoring="balanced_accuracy")
    f = cross_val_score(m, Xf, yb, cv=gkf, groups=grp, scoring="f1")
    print("RESULT   %-18s GBDT bal=%.3f±%.3f F1=%.3f" % (name, a.mean(), a.std(), f.mean()))

yb = (y != 0).astype(int)
print()
print("RESULT === T1 转不转（正类 %.0f%%）===" % (100*yb.mean()))
print("RESULT   全猜0: bal=0.500 F1=0.000")
evl("视觉(分区+帧差)", Fvis, yb); evg("视觉(分区+帧差)", Fvis, yb)
evl("数值(含绝对值)", Fn, yb); evg("数值(含绝对值)", Fn, yb)
evl("视觉+数值", Fmix, yb); evg("视觉+数值", Fmix, yb)

nz = y != 0
print()
print("RESULT === T2 方向（非零 %d 条）===" % nz.sum())
g2 = grp[nz]
gkf2 = GroupKFold(n_splits=4)
def evl2(name, Xf, yb2):
    best = None
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=C))
        try:
            a = cross_val_score(p, Xf, yb2, cv=gkf2, groups=g2, scoring="balanced_accuracy")
        except Exception: continue
        if best is None or a.mean() > best[0]: best = (a.mean(), a.std(), C)
    if best: print("RESULT   %-18s LR   bal=%.3f±%.3f (C=%g)" % (name, *best))
ys = (y[nz] > 0).astype(int)
evl2("视觉(分区+帧差)", Fvis[nz], ys)
evl2("数值(含绝对值)", Fn[nz], ys)
evl2("视觉+数值", Fmix[nz], ys)

print()
print("RESULT === T3 幅度 |X| 回归 ===")
ym = np.abs(y).astype(np.float32)
base_mae = mean_absolute_error(ym, np.full_like(ym, ym.mean()))
def evr(name, Xf):
    best = None
    for al in (1.0, 10.0, 100.0, 1000.0):
        p = make_pipeline(StandardScaler(), Ridge(alpha=al))
        try: pr = cross_val_predict(p, Xf, ym, cv=gkf, groups=grp)
        except Exception: continue
        mae = mean_absolute_error(ym, pr)
        if best is None or mae < best[0]: best = (mae, float(np.corrcoef(ym, pr)[0,1]), al)
    if best: print("RESULT   %-18s Ridge MAE=%.3f 相关=%+.3f (a=%g)" % (name, *best))
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_depth=4, random_state=0)
    pr = cross_val_predict(m, Xf, ym, cv=gkf, groups=grp)
    print("RESULT   %-18s GBDT  MAE=%.3f 相关=%+.3f" % (
        name, mean_absolute_error(ym, pr), float(np.corrcoef(ym, pr)[0,1])))
print("RESULT   基线 MAE = %.3f" % base_mae)
evr("视觉(分区+帧差)", Fvis)
evr("数值(含绝对值)", Fn)
evr("视觉+数值", Fmix)