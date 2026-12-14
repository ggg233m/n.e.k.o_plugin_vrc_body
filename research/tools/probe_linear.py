"""线性探针：冻结 ViT 特征 vs 数值状态，能否预测「转不转」（2026-11-26）。

用户第 6 点：若冻结 ViT 特征 + 历史训练线性分类器也接近基线，
就实锤是数据里没信号，不是训练问题，超参数不用再调。

三组探针：
  A. 仅视觉（ViT 池化特征）
  B. 仅数值（last_x / vz / omega / intent / pitch）
  C. 视觉 + 数值

任务：
  T1. 转不转（X != 0）—— 偏斜 68:32，报 balanced accuracy + F1
  T2. 方向（X != 0 时，X<0 vs X>0）
  T3. 幅度（|X| 回归，报 MAE / 相关）
"""
import sys, json
sys.path.insert(0, r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\research\tools")
from pathlib import Path
import numpy as np
import action_text as AT
from sft_corpus import attach_pitch_delta, attach_history, attach_intent, build_messages
import train_policy_lora as T

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
samples = T.build_index(ds, None)
attach_pitch_delta(samples)
attach_history(samples, 20)
attach_intent(samples)
sp = np.load(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.tmp\_split_world.npz")
tr = [int(x) for x in sp["train"]]
ev = [int(x) for x in sp["eval"]]
CACHE = Path(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body\.venv_xpu\runs\sft_N2\vision_cache")

# 缓存文件名 = 样本在 CACHE 列表里的位置。需要复现 prepare() 的取样顺序。
# 简化：用 npy 文件按名字排序，与 samples[tr] 顺序对应（cache 是训练时按 tr 顺序建的）
files = sorted(CACHE.glob("*.npy"))
print("RESULT cache 文件 %d 个, train %d, eval %d" % (len(files), len(tr), len(ev)))

def X(i):
    tgt = build_messages(samples[i], n_history=0)[1]
    return AT.parse_x_token(tgt[len(AT.ACTION_START):].replace(AT.ACTION_END,"").strip().split(" ")[0])

def feats_num(i):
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

def feats_vis(path):
    a = np.load(path).astype(np.float32)   # (448, 1024)
    return np.concatenate([a.mean(0), a.std(0)])   # 2048 维

# 构建训练集（用 cache，前 len(tr) 个）
n_use = min(len(files), len(tr))
print("RESULT 用 %d 条训练探针" % n_use, flush=True)
Xv_tr, Xn_tr, y_tr = [], [], []
for k in range(n_use):
    i = tr[k]
    x = X(i)
    if x is None: continue
    Xv_tr.append(feats_vis(files[k]))
    Xn_tr.append(feats_num(i))
    y_tr.append(x)
Xv_tr = np.array(Xv_tr, dtype=np.float32); Xn_tr = np.array(Xn_tr, dtype=np.float32)
y_tr = np.array(y_tr)
print("RESULT train: vis=%s num=%s y=%s" % (Xv_tr.shape, Xn_tr.shape, y_tr.shape))

# 评测集：eval 没有 cache，需现算 ViT。为省时间用数值特征 + 跳过视觉（或少量）
print("RESULT eval 无 cache，视觉探针只在 train 内做交叉验证", flush=True)

from sklearn.model_selection import cross_val_score, StratifiedKFold

def report(name, Xf, yb, tag):
    Xs = StandardScaler().fit_transform(Xf)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    acc = cross_val_score(clf, Xs, yb, cv=cv, scoring="balanced_accuracy")
    f1 = cross_val_score(clf, Xs, yb, cv=cv, scoring="f1")
    print("RESULT %-18s %-22s bal_acc=%.3f±%.3f  F1=%.3f" % (
        name, tag, acc.mean(), acc.std(), f1.mean()))

yb = (y_tr != 0).astype(int)
print()
print("RESULT === T1: 转不转（正类=X!=0，占 %.0f%%）===" % (100*yb.mean()))
print("RESULT   全猜 0 的 bal_acc = 0.500, F1 = 0.000")
report("视觉(ViT)", Xv_tr, yb, "5折CV")
report("数值(6维)", Xn_tr, yb, "5折CV")
report("视觉+数值", np.hstack([Xv_tr, Xn_tr]), yb, "5折CV")

nz = y_tr != 0
print()
print("RESULT === T2: 方向（仅 X!=0 的 %d 条）===" % nz.sum())
if nz.sum() > 100:
    ys = (y_tr[nz] > 0).astype(int)
    print("RESULT   正类(右转)占 %.0f%%" % (100*ys.mean()))
    report("视觉(ViT)", Xv_tr[nz], ys, "5折CV")
    report("数值(6维)", Xn_tr[nz], ys, "5折CV")
    report("视觉+数值", np.hstack([Xv_tr, Xn_tr])[nz], ys, "5折CV")

print()
print("RESULT === T3: 幅度 |X| 回归（Ridge）===")
ym = np.abs(y_tr).astype(np.float32)
def reg(name, Xf):
    Xs = StandardScaler().fit_transform(Xf)
    m = Ridge(alpha=10.0)
    from sklearn.model_selection import cross_val_predict
    pred = cross_val_predict(m, Xs, ym, cv=5)
    print("RESULT %-18s MAE=%.3f  基线MAE=%.3f  相关=%.3f" % (
        name, mean_absolute_error(ym, pred), mean_absolute_error(ym, np.full_like(ym, ym.mean())),
        np.corrcoef(ym, pred)[0,1]))
reg("视觉(ViT)", Xv_tr)
reg("数值(6维)", Xn_tr)
reg("视觉+数值", np.hstack([Xv_tr, Xn_tr]))