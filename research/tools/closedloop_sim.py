# -*- coding: utf-8 -*-
"""最小闭环评测（2026-11-20）。

为什么不在离线 R² 上继续调：
  * 人类探索录像本身没有明确目标，同一画面左转右转都合理；
  * hindsight 路点是从**实际走过的路径**上取的，方位角里已经编码了绕障答案
    ⇒ 离线结构上测不出视觉价值；
  * 真正要的是**到达率 / 碰撞次数 / 用时**。

本仿真器用一个保守代理，只依赖已有数据，不需要重建 SLAM/占据栅格：

  走廊模型（corridor）
    - 人类走过的 DR 轨迹 = **已知可走走廊**（人真的走过去了）
    - 离开走廊中心线超过 CORRIDOR_M 米 ⇒ 视为**碰撞**
      （保守：人类没走过的格子一律不假设可走，与 nav_grid 的
        "unknown 永不当 free" 红线同一立场）
    - 目标 = 走廊上前方 GOAL_M 米处的一个点，保证**沿走廊一定可达**

  画面
    - 把智能体位置投影到走廊折线上得到「虚拟时刻 t」，取该时刻最近的
      真实录制帧作为观测。**不渲染新视角**。

  任务分型（关键）
    - 从起点到目标连直线，沿线采样检查是否始终在走廊内：
        straight  : 直线可达（空地对空点）
        obstacle  : 直线会离开走廊 ⇒ **必须拐弯绕行**（「路点在墙后」的代理）
      obstacle 型是唯一能拉开「朝路点转再前进」与「会看画面」差距的设定。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\closedloop_sim.py \\
        --episodes 40 --out .venv_xpu\\runs\\closedloop\\heuristic.json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

K_STEPS = 12
STEP_S = 0.1
EXEC_STEPS = 2          # 与部署一致：1.2 s 的块只执行前 200 ms
CORRIDOR_M = 1.0        # 走廊半宽
GOAL_M = 10.0           # 目标沿走廊的推进距离
GOAL_TOL_M = 1.0        # 到达判定
MAX_DECISIONS = 150     # 150 x 0.2 s = 30 s


# ------------------------------------------------------------------ 走廊
@dataclass
class Corridor:
    """DR 折线 + 弧长索引。提供：投影、距离、按弧长取点。"""

    p: np.ndarray           # (N,2) 世界坐标
    s: np.ndarray           # (N,) 弧长
    t: np.ndarray           # (N,) 时刻

    def project(self, xy: np.ndarray, s_hint: float | None = None,
                window_m: float = 12.0) -> tuple[float, float]:
        """返回 (最近弧长 s*, 到折线的最近距离)。

        ⚠️ 2026-11-20：必须支持 ``s_hint`` 局部窗口。VRChat 世界里走廊会**自交**
        （逛一圈回到同一处），全局最近点会跳到别的分支上，导致「进度」出现负数、
        甚至把「走到另一条路上的同一点」误判成到达。给一个沿弧长的窗口即可单调推进。
        """
        a = self.p[:-1]
        b = self.p[1:]
        ab = b - a
        ap = xy[None, :] - a
        den = (ab ** 2).sum(1) + 1e-12
        u = np.clip((ap * ab).sum(1) / den, 0.0, 1.0)
        proj = a + u[:, None] * ab
        d = np.linalg.norm(xy[None, :] - proj, axis=1)
        if s_hint is not None:
            s_seg = self.s[:-1] + u * (self.s[1:] - self.s[:-1])
            mask = np.abs(s_seg - float(s_hint)) <= float(window_m)
            if mask.any():
                d = np.where(mask, d, np.inf)
        k = int(np.argmin(d))
        s_star = float(self.s[k] + u[k] * (self.s[k + 1] - self.s[k]))
        return s_star, float(d[k])

    def at_s(self, sq: float) -> tuple[np.ndarray, float]:
        """按弧长取点，返回 (xy, t)。"""
        sq = float(np.clip(sq, self.s[0], self.s[-1]))
        k = int(np.searchsorted(self.s, sq, side="right") - 1)
        k = max(0, min(k, len(self.s) - 2))
        ds = self.s[k + 1] - self.s[k]
        f = 0.0 if ds <= 1e-9 else (sq - self.s[k]) / ds
        xy = self.p[k] + f * (self.p[k + 1] - self.p[k])
        tt = self.t[k] + f * (self.t[k + 1] - self.t[k])
        return xy, float(tt)

    def heading_at(self, sq: float) -> np.ndarray:
        e = 0.25
        a, _ = self.at_s(sq - e)
        b, _ = self.at_s(sq + e)
        d = b - a
        n = float(np.hypot(*d))
        return d / n if n > 1e-9 else np.array([1.0, 0.0])

    def chord_in_corridor(self, s0: float, s1: float, samples: int = 24) -> bool:
        """弦是否**全程**留在走廊内。

        ⚠️ 必须用**渐进 s_hint**：走廊自交时，全局最近点会把弦上的点匹配到
        别的分支上，于是「绕一大圈」被判成「直线可达」（实测弧长 10m 弦长 5.4m
        的 U 形弯被判成 straight，理想弦最大偏差 2.40m > 走廊半宽 1.0m）。
        """
        a, _ = self.at_s(s0)
        b, _ = self.at_s(s1)
        for i in range(samples + 1):
            f = i / samples
            xy = a + f * (b - a)
            _, d = self.project(xy, s_hint=s0 + f * (s1 - s0),
                                window_m=max(4.0, 0.35 * abs(s1 - s0)))
            if d > CORRIDOR_M:
                return False
        return True


# ------------------------------------------------------------------ 数值输入
def numeric_vec(wp_body, topo, body_v, omega):
    return np.array([wp_body[0], wp_body[1], topo[0], topo[1], topo[2],
                     body_v[0], body_v[1], omega], dtype=np.float32)

# ------------------------------------------------------------------ 智能体
@dataclass
class Agent:
    xy: np.ndarray
    fwd: np.ndarray          # 单位向量 (fx, fz)

    def right(self) -> np.ndarray:
        return np.array([self.fwd[1], -self.fwd[0]])

    def step(self, act: np.ndarray, dt: float = STEP_S) -> None:
        """act = (vx 右正, vz 前正, omega **右转正**)，施加 dt 秒。

        ⚠️ 2026-11-21 最终约定：全系统 omega>0 = 右转。
        历史：11-20 曾根据「corr(AngularY, h=atan2(fx,fz))=-0.4571」判定标签是左正，
        并据此把仿真器改成左正 —— 但根因是 build_policy_dataset.yaw_from_quat
        当时用了 atan2(fx,-fz)（左正），HMD 源的 omega 才反号。
        现已把 yaw 改成 atan2(fx,fz)，两条路径都是右正，仿真器同步改回。
        """
        vx, vz, om = float(act[0]), float(act[1]), float(act[2])
        # 与 build_dr_path 同一约定：前向 (fx,fz)，右向 (fz,-fx)
        wx = vx * self.fwd[1] + vz * self.fwd[0]
        wz = -vx * self.fwd[0] + vz * self.fwd[1]
        self.xy = self.xy + dt * np.array([wx, wz])
        # 右转 dθ：f' = f*cos + right*sin
        dth = om * dt
        c, s = np.cos(dth), np.sin(dth)
        r = self.right()
        self.fwd = c * self.fwd + s * r
        n = float(np.hypot(*self.fwd))
        if n > 1e-9:
            self.fwd = self.fwd / n


# ------------------------------------------------------------------ 控制器
class HeuristicController:
    """零学习基线：朝路点转，然后前进。空地上就够用。"""

    name = "heuristic"

    def __init__(self, turn_gain: float = 1.6, v_far: float = 1.4,
                 v_near: float = 0.35):
        self.k = float(turn_gain)
        self.v_far = float(v_far)
        self.v_near = float(v_near)

    def act(self, wp_body: np.ndarray, **kw) -> np.ndarray:
        dx, dz = float(wp_body[0]), float(wp_body[1])
        ang = float(np.arctan2(dx, max(dz, 1e-6)))
        # omega 是**右转正**（见 Agent.step）：目标在左(dx<0) => ang<0 => omega<0
        om = float(np.clip(self.k * ang, -3.0, 3.0))
        v = self.v_far if abs(ang) < 0.5 else self.v_near
        a = np.zeros((K_STEPS, 3), dtype=np.float32)
        a[:, 0] = 0.0
        a[:, 1] = v
        a[:, 2] = om
        return a


class ModelController:
    """训练好的读出模型（numeric 或 vision_query）。"""

    def __init__(self, ckpt: str, kind: str, act_norm: dict, num_mu: np.ndarray,
                 num_sd: np.ndarray, device: str = "cpu",
                 vis_lookup=None):
        import torch
        import train_readout_s2 as S
        self.torch = torch
        self.kind = kind
        self.name = kind
        self.act_norm = act_norm
        self.num_mu = np.asarray(num_mu, np.float32)
        self.num_sd = np.asarray(num_sd, np.float32)
        self.vis_lookup = vis_lookup
        self.device = device

        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = ck["cfg"]
        self.models = []
        for fold_ck in ck.get("_per_fold", [ck]):
            pass
        m = S.ArmModel(cfg.get("kind", kind), num_dim=int(cfg["num_dim"]),
                       q_dim=int(cfg["q_dim"]), n_query=int(cfg["n_query"]),
                       stop_hidden=int(cfg["stop_hidden"]), use_stop=bool(cfg["use_stop"]),
                       pos_emb=bool(cfg.get("pos_emb", False)))
        m.load_state_dict(ck["state_dict"])
        m.eval()
        self.model = m

    def act(self, wp_body: np.ndarray, topo=None, body=None, omega=0.0,
            vis_row=None, **kw) -> np.ndarray:
        torch = self.torch
        num = numeric_vec(wp_body, topo, body, omega)
        z = (num - self.num_mu) / self.num_sd
        nt = torch.from_numpy(z[None, :].astype(np.float32))
        if self.kind == "numeric":
            vt = torch.zeros(1, 1, 1)
        else:
            if vis_row is None:
                return np.zeros((K_STEPS, 3), dtype=np.float32)
            vt = torch.from_numpy(np.asarray(vis_row, np.float32)[None, :, :])
        with torch.no_grad():
            pred, _ = self.model(vt, nt)
        p = pred[0].numpy()
        mu = np.array(self.act_norm["mu"], np.float32)
        sd = np.array(self.act_norm["sd"], np.float32)
        return (p * sd + mu).astype(np.float32)


# ------------------------------------------------------------------ 数据
def load_world(sess: Path, ds_dir: Path | None = None):
    import build_policy_dataset as B
    st = B.load_streams(sess)
    st["fwd"] = B.hmd_forward(st["quat"])
    path = B.build_dr_path(st)
    cor = Corridor(p=path["p"], s=path["s"], t=path["t"])
    rows = []
    obs = (ds_dir or sess) / "policy_obs.jsonl"
    if obs.exists():
        with obs.open(encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                rows.append((float(d["t"]), int(d["i"])))
        rows.sort()
    return dict(st=st, path=path, cor=cor, frames=rows, sid=sess.name)


class VisLookup:
    """按时刻取最近的缓存视觉 token。"""

    def __init__(self, times: np.ndarray, rows: np.ndarray):
        self.t = np.asarray(times, np.float64)
        self.rows = rows
        order = np.argsort(self.t)
        self.t = self.t[order]
        self.order = order

    def at(self, tq: float, first_only: bool = True):
        j = int(np.searchsorted(self.t, tq))
        j = max(0, min(j, len(self.t) - 1))
        if j > 0 and (tq - self.t[j - 1]) <= (self.t[j] - tq):
            j -= 1
        idx = int(self.order[j])
        return self.rows[idx]


# ------------------------------------------------------------------ 回合
def run_episode(ctrl, world, s0: float, goal_s: float, task_type: str,
                max_decisions: int = MAX_DECISIONS):
    import build_policy_dataset as B
    cor = world["cor"]
    xy0, _ = cor.at_s(s0)
    goal_xy, _ = cor.at_s(goal_s)
    ag = Agent(xy=np.asarray(xy0, np.float64).copy(), fwd=cor.heading_at(s0))

    body_v = np.zeros(2, np.float32)
    omega_prev = 0.0
    collided = reached = False
    dev_max = 0.0
    steps = 0
    it = 0
    s_track = float(s0)          # 单调跟踪的弧长（自交世界必须局部搜索）
    for it in range(max_decisions):
        s_now, dev = cor.project(ag.xy, s_hint=s_track)
        s_track = s_now
        dev_max = max(dev_max, dev)
        if dev > CORRIDOR_M:
            collided = True
            break
        if float(np.hypot(*(ag.xy - goal_xy))) < GOAL_TOL_M:
            reached = True
            break
        _, t_virt = cor.at_s(s_now)
        d = goal_xy - ag.xy
        dx = float(d[0] * ag.fwd[1] + d[1] * -ag.fwd[0])
        dz = float(d[0] * ag.fwd[0] + d[1] * ag.fwd[1])
        wp_body = np.array([dx, dz], np.float32)
        try:
            topo = B.causal_topo(t_virt, world["path"], ag.fwd)
        except Exception:
            topo = (0.0, 0.0, 0.0)
        vis_row = None
        kind = getattr(ctrl, "kind", "heuristic")
        if kind not in ("numeric", "heuristic") and world.get("vis") is not None:
            vis_row = world["vis"].at(t_virt)
        blk = ctrl.act(wp_body=wp_body, topo=topo, body=body_v,
                       omega=omega_prev, vis_row=vis_row)
        for k in range(EXEC_STEPS):
            ag.step(blk[k])
            steps += 1
        body_v = np.array([blk[0][0], blk[0][1]], np.float32)
        omega_prev = float(blk[0][2])

    s_end, _ = cor.project(ag.xy, s_hint=s_track)
    return dict(task=task_type, reached=bool(reached), collided=bool(collided),
                decisions=int(it + 1), steps=int(steps), dev_max=float(dev_max),
                progress_m=float(s_end - s0),
                final_goal_dist=float(np.hypot(*(ag.xy - goal_xy))))


# ------------------------------------------------------------------ 任务生成
def make_tasks(cor, n: int, seed: int = 0, goal_m: float = GOAL_M,
               min_len_m: float = 14.0):
    """沿走廊取起点，目标 = 起点前 goal_m 米；按弦是否出走廊分型。"""
    rng = np.random.default_rng(seed)
    s_max = float(cor.s[-1])
    lo, hi = 1.0, s_max - goal_m - 1.0
    if hi <= lo:
        return []
    cand = np.linspace(lo, hi, num=200)
    rng.shuffle(cand)
    tasks = []
    for s0 in cand:
        if len(tasks) >= n:
            break
        gs = float(s0 + goal_m)
        xy0, _ = cor.at_s(s0)
        xyg, _ = cor.at_s(gs)
        if float(np.hypot(*(xyg - xy0))) < min_len_m * 0.35:
            continue
        # 弦长必须接近弧长（<20% 差），否则是 U 形弯，不是「直线可达」
        if float(np.hypot(*(xyg - xy0))) < 0.8 * goal_m:
            continue
        straight = cor.chord_in_corridor(float(s0), gs)
        tasks.append(dict(s0=float(s0), goal_s=gs,
                          task="straight" if straight else "obstacle"))
    return tasks


def _agg(sub):
    n = len(sub)
    return dict(
        n=n,
        arrival=float(sum(r["reached"] for r in sub) / n),
        collision=float(sum(r["collided"] for r in sub) / n),
        timeout=float(sum((not r["reached"] and not r["collided"]) for r in sub) / n),
        decisions_mean=float(np.mean([r["decisions"] for r in sub])),
        progress_mean=float(np.mean([r["progress_m"] for r in sub])),
        dev_max_mean=float(np.mean([r["dev_max"] for r in sub])))


def summarize(results):
    out = {}
    for t in ("straight", "obstacle"):
        sub = [r for r in results if r["task"] == t]
        if sub:
            out[t] = _agg(sub)
    if results:
        out["all"] = _agg(results)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"G:\vrc_recording")
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v9wp")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-decisions", type=int, default=MAX_DECISIONS)
    ap.add_argument("--sessions", default="")
    ap.add_argument("--out", default=r".venv_xpu\runs\closedloop\heuristic.json")
    a = ap.parse_args(argv)

    root = Path(a.root)
    ds = Path(a.dataset)
    if a.sessions.strip():
        sids = [x.strip() for x in a.sessions.split(",") if x.strip()]
    else:
        sids = sorted(p.name for p in root.iterdir()
                      if p.is_dir() and p.name.startswith("2026"))
    print("[start] sessions=%d episodes/session=%d" % (len(sids), a.episodes), flush=True)

    ctrl = HeuristicController()
    all_res = []
    for sid in sids:
        sess = root / sid
        if not (sess / "meta.json").exists():
            print("  skip %s (no meta)" % sid, flush=True)
            continue
        try:
            world = load_world(sess, ds / sid)
        except Exception as e:
            print("  skip %s: %s" % (sid, e), flush=True)
            continue
        cor = world["cor"]
        tasks = make_tasks(cor, a.episodes, seed=a.seed)
        ns = sum(1 for t in tasks if t["task"] == "straight")
        no = sum(1 for t in tasks if t["task"] == "obstacle")
        print("[%s] len=%.1fm tasks=%d straight=%d obstacle=%d"
              % (sid, cor.s[-1], len(tasks), ns, no), flush=True)
        for t in tasks:
            r = run_episode(ctrl, world, t["s0"], t["goal_s"], t["task"], a.max_decisions)
            r["sid"] = sid
            all_res.append(r)

    s = summarize(all_res)
    print()
    print("=== baseline: turn-to-waypoint-then-go ===")
    print("%-10s %5s %9s %9s %9s %9s %9s" % ("task", "n", "arrival", "collision",
                                              "timeout", "decisions", "progress_m"))
    for k in ("straight", "obstacle", "all"):
        if k not in s:
            continue
        v = s[k]
        print("%-10s %5d %8.1f%% %8.1f%% %8.1f%% %9.1f %9.2f"
              % (k, v["n"], 100 * v["arrival"], 100 * v["collision"],
                 100 * v["timeout"], v["decisions_mean"], v["progress_mean"]))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(summary=s, episodes=all_res,
                                        config=dict(sessions=sids, episodes=a.episodes,
                                                    corridor_m=CORRIDOR_M, goal_m=GOAL_M,
                                                    tol_m=GOAL_TOL_M)),
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print("[done] %s" % a.out)


if __name__ == "__main__":
    main()
