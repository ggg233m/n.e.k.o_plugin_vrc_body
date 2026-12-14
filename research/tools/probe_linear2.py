"""线性探针 v2：修过拟合 + 空间分区池化 + 帧差（2026-11-26）。

用户指出的两个毛病：
  1. 过拟合：2048 维 vs 5000 样本。视觉+数值(0.496) 比只用数值(0.538) 还差，
     幅度 MAE 比猜均值差一倍 —— 正常线性探针不会这样。
     -> 扫正则强度 + PCA 降维到 64/128/256 + 按 session 分组 CV
  2. 整图平均池化把左右信息抹掉了，方向当然只有 0.507。
     -> 3x3 分区池化 + 前一帧特征 + 帧差

patch 网格：448x256 图 / patch16 / merge2 = 28 x 16 = 448 patch，每 patch 1024 维。
"""
import sys, json, argparse
sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")
from pathlib import Path
import numpy as np
import action_text as AT
from sft_corpus import attach_pitch_delta, attach_history, attach_intent, build_messages
import train_policy_lora as T

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, cross_val_score, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="sft_N2")
ap.add_argument("--pca", type=int, default=64)
ap.add_argument("--grid", type=int, default=3)
ap.add_argument("--max-n", type=int, default=5000)
args = ap.parse_args()

ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
samples = T.build_index(ds, None)
attach_pitch_delta(samples)
attach_history(samples, 20)
attach_intent(samples)
sp = np.load(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_world.npz")
tr = [int(x) for x in sp["train"]]
CACHE = Path(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.venv_xpu\runs") / args.run / "vision_cache"
files = sorted(CACHE.glob("*.npy"))
n = min(len(files), len(tr), args.max_n)
print("RESULT cache=%d tr=%d 用 %d 条" % (len(files), len(tr), n), flush=True)

def X(i):
    tgt = build_messages(samples[i], n_history=0)[1]
    return AT.parse_x_token(tgt[len(AT.ACTION_START):].replace(AT.ACTION_END,"").strip().split(" ")[0])

def numf(i):
    s = samples[i]
    b = s.get("body") or [0.0, 0.0]
    lx = 0.0
    h = s.get("hist") or []
    if h:
        t = (h[-1] or {}).get("act_text") or ""
        v = AT.parse_x_token(t.replace("<|action_start|>", "").strip().split(" ")[0])
        lx = float(v) if v is not None else 0.0
    it = s.get("intent") or "STRAIGHT"
    iv = -1.0 if it == "LEFT" else (1.0 if it == "RIGHT" else 0.0)
    return [lx, float(b[1]), float(s.get("body_omega") or 0.0), iv,
            float(s.get("pitch_now") or 0.0), float((s.get("wp") or [0,0])[0])]

# 先在小样本上拟合 PCA（patch 级）
print("RESULT 拟合 PCA(%d) ..." % args.pca, flush=True)
sub = []
for k in range(0, n, max(1, n // 300)):
    a = np.load(files[k]).astype(np.float32)
    sub.append(a)
    if len(sub) >= 300: break
sub = np.concatenate(sub, 0)
pca = PCA(n_components=args.pca, random_state=0).fit(sub)
print("RESULT PCA 解释方差 = %.3f" % pca.explained_variance_ratio_.sum(), flush=True)
del sub

H, W = 16, 28   # patch 网格
def pool9(patches):
    """patches (448,1024) -> PCA -> (grid*grid, pca) 分区均值"""
    z = pca.transform(patches).reshape(H, W, -1)
    g = args.grid
    hs = np.array_split(np.arange(H), g)
    ws = np.array_split(np.arange(W), g)
    out = []
    for hh in hs:
        for ww in ws:
        
            out.append(z[hh][:, ww].mean(axis=(0, 1)))
    return np.concatenate(out)

# 建索引：样本 idx -> cache 位置
pos_of = {tr[k]: k for k in range(n)}

print("RESULT 提取特征 ...", flush=True)
Fc, Fp, Fn, y, grp = [], [], [], [], []
for k in range(n):
    i = tr[k]
    x = X(i)
    if x is None: continue
    cur = np.load(files[k]).astype(np.float32)
    c = pool9(cur)
    # 前一帧：同 session 的 i-1，且它在 tr 里
    pv = np.zeros_like(c)
    if i - 1 >= 0 and samples[i-1]["sid"] == samples[i]["sid"] and (i-1) in pos_of:
        pv = pool9(np.load(files[pos_of[i-1]]).astype(np.float32))
    Fc.append(c); Fp.append(pv); Fn.append(numf(i)); y.append(x); grp.append(samples[i]["sid"])
    if (k+1) % 1000 == 0:
        print("RESULT   %d/%d" % (k+1, n), flush=True)
Fc = np.array(Fc, np.float32); Fp = np.array(Fp, np.float32)
Fn = np.array(Fn, np.float32); y = np.array(y); grp = np.array(grp)
print("RESULT 特征: cur=%s prev=%s num=%s y=%s groups=%d" % (
    Fc.shape, Fp.shape, Fn.shape, y.shape, len(set(grp))))

Fvis = np.hstack([Fc, Fc - Fp])        # 当前 + 帧差
Fmix = np.hstack([Fc, Fc - Fp, Fn])

gkf = GroupKFold(n_splits=4)
def ev(name, Xf, yb, task="clf"):
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=C))
        try:
            a = cross_val_score(pipe, Xf, yb, cv=gkf, groups=grp, scoring="balanced_accuracy")
            f = cross_val_score(pipe, Xf, yb, cv=gkf, groups=grp, scoring="f1")
        except Exception:
            continue
        if best is None or a.mean() > best[0]:
            best = (a.mean(), a.std(), f.mean(), C)
    if best:
        print("RESULT %-16s bal_acc=%.3f±%.3f F1=%.3f (C=%g)" % (name, best[0], best[1], best[2], best[3]))
    return best

yb = (y != 0).astype(int)
print()
print("RESULT === T1 转不转（正类 %.0f%%，按 session 分组 CV）===" % (100*yb.mean()))
print("RESULT   全猜 0: bal_acc=0.500 F1=0.000")
ev("视觉(分区+帧差)", Fvis, yb)
ev("数值(6维)", Fn, yb)
ev("视觉+数值", Fmix, yb)

nz = y != 0
print()
print("RESULT === T2 方向（仅非零 %d 条，正类右转 %.0f%%）===" % (nz.sum(), 100*(y[nz]>0).mean()))
ys = (y[nz] > 0).astype(int)
g2 = grp[nz]
gkf2 = GroupKFold(n_splits=4)
def ev2(name, Xf, yb2, g):
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=C))
        try:
            a = cross_val_score(pipe, Xf, yb2, cv=gkf2, groups=g, scoring="balanced_accuracy")
            f = cross_val_score(pipe, Xf, yb2, cv=gkf2, groups=g, scoring="f1")
        except Exception:
            continue
        if best is None or a.mean() > best[0]:
            best = (a.mean(), a.std(), f.mean(), C)
    if best:
        print("RESULT %-16s bal_acc=%.3f±%.3f F1=%.3f (C=%g)" % (name, best[0], best[1], best[2], best[3]))
ev2("视觉(分区+帧差)", Fvis[nz], ys, g2)
ev2("数值(6维)", Fn[nz], ys, g2)
ev2("视觉+数值", Fmix[nz], ys, g2)

print()
print("RESULT === T3 幅度 |X| 回归（扫 alpha，按 session 分组）===")
ym = np.abs(y).astype(np.float32)
def evr(name, Xf):
    best = None
    for al in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=al))
        try:
            pr = cross_val_predict(pipe, Xf, ym, cv=gkf, groups=grp)
        except Exception:
            continue
        mae = mean_absolute_error(ym, pr)
        if best is None or mae < best[0]:
            best = (mae, float(np.corrcoef(ym, pr)[0,1]), al)
    if best:
        print("RESULT %-16s MAE=%.3f 相关=%+.3f (alpha=%g)  基线MAE=%.3f" % (
            name, best[0], best[1], best[2], mean_absolute_error(ym, np.full_like(ym, ym.mean()))))
evr("视觉(分区+帧差)", Fvis)
evr("数值(6维)", Fn)
evr("视觉+数值", Fmix)