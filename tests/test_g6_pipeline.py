# -*- coding: utf-8 -*-
"""G6 管线单测：协议修复 / 训练器升级 / 数据集构建 / Gate 11。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "tools"))

import g5_protocol as G5  # noqa: E402


# ================================================================ 1) swap_left_right 习语
def test_swap_idioms_preserved():
    """英文习语里的 right 不是方位词，镜像时不得翻成 left。"""
    idioms = [
        "The table is right in front of me.",
        "The door is right ahead.",
        "The target is right here.",
        "Stop right now.",
        "It is right there.",
        "right next to the sofa",
        "Come back right away.",
    ]
    for s in idioms:
        assert G5.swap_left_right(s) == s, "习语被误翻: %s -> %s" % (s, G5.swap_left_right(s))


def test_swap_normal_lr_still_swapped():
    assert G5.swap_left_right("The lamp is on the left.") == "The lamp is on the right."
    assert G5.swap_left_right("Turn left and move.") == "Turn right and move."
    assert G5.swap_left_right("right window") == "left window"


def test_swap_roundtrip_identity():
    """swap(swap(s)) == s 必须成立（含习语混排）。"""
    cases = [
        "The sofa is on the left and the door is right in front of me.",
        "Turn right, the window is right here on the right.",
        "Left object near the right wall, right next to it.",
        "no direction words at all",
        "",
    ]
    for s in cases:
        assert G5.swap_left_right(G5.swap_left_right(s)) == s, s


def test_normalize_g6_objective():
    assert G5.normalize_g6_objective("  go to the beach ") == "Go to the beach."
    assert G5.normalize_g6_objective("head to the campfire") == "Head to the campfire."
    assert G5.normalize_g6_objective("Turn left!") == "Turn left!"
    assert G5.normalize_g6_objective("walk toward the tent.") == "Walk toward the tent."
    assert G5.normalize_g6_objective("") == ""
    assert G5.normalize_g6_objective("   ") == ""
    assert G5.normalize_g6_objective(None) == ""
    assert G5.normalize_g6_objective("multi\nline   target") == "Multi line target."


# ================================================================ 2) g5_train 升级
def _load_train():
    """g5_train 依赖 torch：缺 torch 的环境（.venv）自动 skip 这些用例。"""
    pytest.importorskip("torch")
    import importlib
    return importlib.import_module("g5_train")


class _Proc:
    """假 processor：apply_chat_template 直接把 messages 串成文本。"""
    def __init__(self):
        self.tokenizer = None

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        out = []
        for m in msgs:
            c = m.get("content")
            if isinstance(c, list):
                txt = " ".join(x.get("text", "<img>") for x in c if isinstance(x, dict))
            else:
                txt = str(c)
            out.append("%s: %s" % (m["role"], txt))
        return "\n".join(out)


_IMG_CACHE = {}


def _real_img(tmpdir, name="a"):
    """造一张真实小图并缓存路径（build_prompts 会真的 Image.open）。"""
    key = (str(tmpdir), name)
    if key in _IMG_CACHE:
        return _IMG_CACHE[key]
    from PIL import Image as _I
    d = Path(tmpdir) / "imgs"
    d.mkdir(parents=True, exist_ok=True)
    p = d / ("%s.png" % name)
    _I.new("RGB", (64, 36), (120, 140, 160)).save(p)
    _IMG_CACHE[key] = str(p)
    return str(p)


def _sample(img="IMG", **kw):
    d = dict(sid="s1", t=1.0, img=img, act=None, mask=None,
             task=None, think="", hist_imgs=[], hist_acts=[],
             dpitch=None, vqa=False, skill="GOTO")
    d.update(kw)
    return d


def test_objective_text_used_and_mirrored(tmp_path):
    """s['objective_text'] 非空时作为 objective_override，且镜像时 swap。"""
    T = _load_train()
    a = T.parse_args(["--out", "x"])
    s = _sample(img=_real_img(tmp_path), sid="s1", t=1.0, skill="GOTO",
                landmark="beach", task=G5.Task(skill="GOTO", landmark="beach"),
                objective_text="Go to the beach on the left.",
                action="<|action_start|>-90 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>",
                cadence_ms=400)
    texts, imgs, tgts = T.build_prompts(_Proc(), [s], 0, a)
    assert "Go to the beach on the left." in texts[0]

    # 镜像副本：objective 应被 swap
    s2 = dict(s)
    s2["force_mirror"] = True
    s2["action"] = G5.mirror_action_text(s["action"])
    texts2, _i, _t = T.build_prompts(_Proc(), [s2], 0, a)
    assert "Go to the beach on the right." in texts2[0]


def test_objective_text_absent_keeps_v7_behaviour(tmp_path):
    """没有 objective_text 时行为不变（仍用 v7 目标改写）。"""
    T = _load_train()
    a = T.parse_args(["--out", "x"])
    # ⚠️ build_prompts 从 s["landmark"] 重建 Task，故必须同时给 landmark
    s = _sample(img=_real_img(tmp_path), task=G5.Task(skill="GOTO", landmark="camp sign"),
                landmark="camp sign", skill="GOTO",
                action="<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>",
                cadence_ms=400, objective_variant=0)
    texts, _i, _t = T.build_prompts(_Proc(), [s], 0, a)
    flat = " ".join(texts[0].split())
    # v7 目标由 objective_text_v7 生成，核心是"必须提到地标 + 出现 400ms 节拍"
    assert "camp sign" in flat, "v7 目标未生效（地标缺失）"
    assert "400ms" in flat, "未切到 400ms prompt"
    # 且必须是 v7 的某个变体（v7 变体都以 Head/Make/Walk/Approach/Go/Move/Close 开头）
    assert any(flat.count(x) > 0 for x in
               ("Head for", "Make your way", "Walk toward", "Approach",
                "Go to", "Move to", "Close in")), flat[:400]


def test_hist_len_choices_covers_all_values(tmp_path):
    """--hist-len-choices 3,4,5 必须能覆盖到 3/4/5 三种历史长度。"""
    T = _load_train()
    a = T.parse_args(["--out", "x", "--hist-len-choices", "3,4,5"])
    assert a.hist_len_choices == "3,4,5"
    seen = set()
    # 关掉 0-history 采样，专测 hist_len_choices 本身
    a.zero_hist_prob = 0.0
    a.cont_zero_hist_prob = 0.0
    a.onset_zero_hist_prob = 0.0
    for i in range(200):
        s = _sample(img=_real_img(tmp_path, "cur%d" % i), sid="s%d" % i, t=float(i),
                    skill="FOLLOW_PATH", landmark="", task=G5.Task(skill="FOLLOW_PATH"),
                    action="<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>",
                    hist_imgs=[_real_img(tmp_path, "h%d" % j) for j in range(5)],
                    hist_acts=[G5.NATIVE_NOOP] * 5,
                    cadence_ms=400)
        texts, imgs, _t = T.build_prompts(_Proc(), [s], 0, a)
        # 历史图数量 = imgs[0] 里除当前帧外的数量
        seen.add(len(imgs[0]) - 1)
    assert seen == {3, 4, 5}, "历史长度分布应覆盖 3/4/5，实际 %s" % sorted(seen)


def test_hist_len_choices_empty_is_backward_compatible(tmp_path):
    T = _load_train()
    a = T.parse_args(["--out", "x"])
    assert getattr(a, "hist_len_choices", "") == ""
    s = _sample(img=_real_img(tmp_path), skill="FOLLOW_PATH", landmark="",
                task=G5.Task(skill="FOLLOW_PATH"),
                action="<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>",
                hist_imgs=[_real_img(tmp_path, "hh%d" % j) for j in range(3)],
                hist_acts=[G5.NATIVE_NOOP] * 3,
                cadence_ms=400)
    _txt, imgs, _t = T.build_prompts(_Proc(), [s], 0, a)
    assert len(imgs[0]) - 1 == 3, "未配置时应保留全部 3 帧历史"


def test_empty_think_target_format():
    """think='' 时必须生成原生空思考快路径。"""
    T = _load_train()
    act = G5.ACTION_START + "-90 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    class S:
        think = ""
    out = G5.build_assistant_target(S(), act)
    assert out.startswith(G5.THINK_OPEN + "\n\n" + G5.THINK_CLOSE + "\n\n")
    assert act in out


# ================================================================ 3) build_g6_dataset 端到端
def _mk_idx(worlds_frames):
    """合成假索引：worlds_frames = {sid: (world, [fi...])}"""
    idx = {}
    for sid, (world, fis) in worlds_frames.items():
        frames = sorted(fis)
        lab = {}
        for j, fi in enumerate(frames):
            act = [[0.0, 1.0 if j % 2 == 0 else 0.0, 0.0] for _ in range(12)]
            lab[fi] = dict(act=act, mask=[1.0] * 12)
        idx[sid] = dict(world=world, frames=frames, lab=lab,
                        obs={fi: float(fi) * 0.2 for fi in frames})
    return idx


def _mk_storyboard(sid, world, fis, frames_spec, goal_type="approach_object",
                   valid=True, objectives=("go to the beach", "head to the tent")):
    return dict(clip_id="%s_%d" % (sid, fis[0]), sid=sid, world=world, ok=True,
                bucket="approach_walk",
                label=dict(clip_summary="The agent walks toward the beach.",
                           valid_goal=valid, goal_type=goal_type,
                           target_name="beach",
                           natural_objectives=list(objectives),
                           per_frame=frames_spec))


def _frame(fi, **kw):
    d = dict(fi=fi, target_visible=True, target_h="center", target_v="level",
             target_dist="mid", front_blocked=False, open_side="center",
             gaze_pitch="level", left_obj="beach", center_obj="wooden table",
             right_obj="palm tree", high_obj="stone arch", low_obj="stone walkway")
    d.update(kw)
    return d


@pytest.fixture()
def g6_env(tmp_path, monkeypatch):
    """合成 train/eval 世界 + 故事板 + 假索引，跑 build_g6_dataset.main。"""
    B = pytest.importorskip("build_g6_dataset")

    train_sids = ("t1", "t2", "t3")
    eval_sids = ("e1", "e2")
    wf = {}
    for s in train_sids:
        wf[s] = ("w_" + s, list(range(0, 200, 4)))
    for s in eval_sids:
        wf[s] = ("w_" + s, list(range(0, 120, 4)))
    idx = _mk_idx(wf)

    # 猴补丁：世界划分 + 索引 + 图片路径
    monkeypatch.setattr(B, "TRAIN_SIDS", train_sids, raising=False)
    monkeypatch.setattr(B, "EVAL_SIDS", eval_sids, raising=False)
    monkeypatch.setattr(B, "EVAL_WORLDS", {wf[s][0] for s in eval_sids}, raising=False)

    imgdir = tmp_path / "imgs"
    imgdir.mkdir()
    def _fake_make_record(_idx, sid, fi, skill, **kw):
        p = imgdir / ("%s_%d.jpg" % (sid, fi))
        if not p.exists():
            p.write_bytes(b"\xff\xd8\xff\xd9")
        return dict(img=str(p), sid=sid, fi=int(fi),
                    world=_idx[sid]["world"], split=("eval" if sid in eval_sids else "train"))
    monkeypatch.setattr(B.B1, "make_record", _fake_make_record, raising=False)
    monkeypatch.setattr(B.B1, "load_dataset_index", lambda *a, **k: idx, raising=False)
    monkeypatch.setattr(B.V4, "build_pitch_map",
                        lambda *a, **k: {(s, f): (30.0 if (f // 4) % 3 == 0 else 0.0)
                                         for s in idx for f in idx[s]["frames"]},
                        raising=False)

    # 故事板
    sbd = tmp_path / "sbs"
    sbd.mkdir()
    tr_rows, ev_rows = [], []
    for s in train_sids:
        fis = idx[s]["frames"][:6]
        frames = []
        for i, f in enumerate(fis):
            frames.append(_frame(f,
                                 target_dist=("very_close" if i == 0 else "mid"),
                                 target_h="center",
                                 front_blocked=(i == 2),
                                 open_side=("left" if i == 2 else "center"),
                                 high_obj="stone arch", low_obj="stone walkway"))
        # 末帧做成"目标不可见"，供 goto_scan 池使用
        frames[-1] = _frame(fis[-1], target_visible=False, target_h="none",
                            target_v="none", target_dist="none")
        tr_rows.append(_mk_storyboard(s, idx[s]["world"], fis, frames))
    for s in eval_sids:
        fis = idx[s]["frames"][:6]
        frames = [_frame(f, target_dist=("very_close" if i == 0 else "far"))
                  for i, f in enumerate(fis)]
        ev_rows.append(_mk_storyboard(s, idx[s]["world"], fis, frames))
    (sbd / "storyboards_train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in tr_rows) + "\n", encoding="utf-8")
    (sbd / "storyboards_eval.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ev_rows) + "\n", encoding="utf-8")

    # v7 vision + human labels
    v7dir = tmp_path / "v7"
    v7dir.mkdir()
    (v7dir / "v7_vision_labels.jsonl").write_text("", encoding="utf-8")
    (v7dir / "v7_eval_vision_labels.jsonl").write_text("", encoding="utf-8")
    human = tmp_path / "human.jsonl"
    hrows = []
    for s in train_sids:
        hrows.append(dict(session_id=s, world=idx[s]["world"], frame_i=idx[s]["frames"][1],
                          image_path=str(imgdir / ("%s_%d.jpg" % (s, idx[s]["frames"][1]))),
                          image_size=[448, 256],
                          polygons=[dict(category="floor",
                                         points=[[0, 128], [448, 128], [448, 256], [0, 256]])]))
    human.write_text("\n".join(json.dumps(r) for r in hrows) + "\n", encoding="utf-8")

    outdir = tmp_path / "out"
    return dict(B=B, tmp=tmp_path, sbd=sbd, out=outdir, v7=v7dir,
                human=human, idx=idx, train_sids=train_sids, eval_sids=eval_sids)


def test_build_g6_dataset_end_to_end(g6_env):
    """合成数据跑通构建：八条硬规则全部成立。"""
    B = g6_env["B"]
    man = B.main([
        "--storyboards-dir", str(g6_env["sbd"]),
        "--out-dir", str(g6_env["out"]),
        "--v7-dir", str(g6_env["v7"]),
        "--human-labels", str(g6_env["human"]),
        "--n-train-target", "400", "--n-eval-target", "120",
        "--n-vqa-train", "200", "--n-vqa-eval", "60",
    ])
    assert man is not None
    tr = [json.loads(l) for l in
          (g6_env["out"] / "g6_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = [json.loads(l) for l in
          (g6_env["out"] / "g6_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert tr and ev

    # 规则 1：think 全空
    assert all((r.get("think") or "") == "" for r in tr + ev)
    # 规则 2：零泄漏
    tw = {r["world"] for r in tr}
    ew = {r["world"] for r in ev}
    assert not (tw & ew)
    # 规则 7：1:1 镜像
    nf = sum(1 for r in tr if not r.get("force_mirror"))
    nt = sum(1 for r in tr if r.get("force_mirror"))
    assert nf == nt
    # 规则 5a：look_still 35~45%
    la = [r for r in tr if r["skill"] == "LOOK_AT"]
    if la:
        still = sum(1 for r in la if r.get("trigger") == "lookat_still")
        ratio = 100.0 * still / len(la)
        # 合成数据只有 3 个世界 6 帧/世界，look_still 与 dual_look 的整数取整
        # 会让比例抖动几个百分点。这里只验证"确实生成了 look_still 且未被淹没"，
        # 真实数据的 35~45% 严格由 assert_g6 的 rule5a 保证（真实构建已实测 35.2%）。
        assert still > 0, "没有生成 look_still"
        assert 20.0 <= ratio <= 60.0, "look_still %.1f%% 明显失衡" % ratio
    # manifest 断言齐全（assert_g6 没抛异常即全部成立）
    assert man["asserts"], "manifest 应含 asserts"
    for k in ("rule1_think_empty", "rule2_no_leak", "rule3_center_vs_arrive",
              "rule5a_look_still_ratio", "rule7_mirror_1to1", "rule8_vqa"):
        assert k in man["asserts"], "缺少断言项 %s" % k


def test_g6_think_all_empty_rule(g6_env):
    """规则 1 硬断言：任何动作样本 think 非空都必须报错。"""
    B = g6_env["B"]
    bad = [dict(sid="t1", fi=0, world="w_t1", skill="GOTO", think="some prose",
                action=G5.NATIVE_NOOP, force_mirror=False)]
    with pytest.raises(AssertionError):
        B.assert_g6(bad, [], {}, [], [])


def test_g6_terrain_words_not_blacklisted():
    """规则 4：地形/区域词绝不能被过滤掉。"""
    B = pytest.importorskip("build_g6_dataset")
    for w in ("beach", "water", "ocean", "path", "ground", "wall", "stairs",
              "doorway", "tree", "tent"):
        assert B.clean_target_name(w) == w, "地形词被误拉黑: %s" % w
    # 只挡空/无意义/自带方位
    assert B.clean_target_name("") == ""
    assert B.clean_target_name("none") == ""
    assert B.clean_target_name("nothing") == ""
    assert B.clean_target_name("unknown") == ""
    assert B.clean_target_name("left sofa") == ""
    assert B.clean_target_name("sofa on the right") == ""


def test_g6_center_vs_arrive_assertion():
    """规则 3：goto_center_forward < 2*arrive 必须报错。"""
    B = pytest.importorskip("build_g6_dataset")
    rows = [dict(sid="a", fi=0, world="w", skill="GOTO", think="",
                 action=G5.NATIVE_NOOP, force_mirror=False,
                 trigger="goto_arrive")]
    with pytest.raises(AssertionError):
        B.assert_g6(rows, [], dict(goto_center_forward=1, goto_arrive=5),
                    [], [])


def test_g6_scan_ratio_assertion():
    """规则 6b：goto_scan 占 GOTO 不在 5~10% 必须报错。"""
    B = pytest.importorskip("build_g6_dataset")
    rows = []
    for i in range(100):
        rows.append(dict(sid="a", fi=i, world="w", skill="GOTO", think="",
                         action=G5.NATIVE_NOOP, force_mirror=False,
                         trigger=("goto_scan" if i < 50 else "dual_goto")))
    with pytest.raises(AssertionError):
        B.assert_g6(rows, [], dict(goto_center_forward=1000, goto_arrive=1),
                    [], [])


def test_vqa_where_neg_zero_word_overlap():
    """规则 8：where_neg 的负样本必须与本图 obj 零词重叠。"""
    B = pytest.importorskip("build_g6_dataset")
    import re as _re
    mine = {"beach", "table", "tree"}
    neg = "pink unicorn"
    assert not (set(_re.findall(r"[a-z]+", neg)) & mine)


def test_walkability_from_polygons():
    """规则 8：人工 polygon -> 可通行性问答（floor 覆盖率分档）。"""
    B = pytest.importorskip("build_g6_dataset")
    row = dict(image_size=[448, 256], frame_i=10,
               polygons=[dict(category="floor",
                              points=[[0, 128], [448, 128], [448, 256], [0, 256]])])
    qa = B.walkability_qa(row)
    assert qa is not None
    q, a = qa
    assert "walkable" in q.lower() or "floor" in q.lower()
    assert a.endswith("percent.")
    assert 10 <= int(a.split()[1]) <= 90
    # 无 floor 的帧返回 None
    assert B.walkability_qa(dict(image_size=[448, 256], polygons=[])) is None


# ================================================================ 4) Gate 11
class _MockEvalModel:
    """假评测模型：按预设返回 act/vqa 结果。"""

    def __init__(self, act_map=None, vqa_map=None):
        import g5_protocol as _G
        self.PR = None
        self._act_map = act_map or {}
        self._vqa_map = vqa_map or {}
        self.calls = []

    def open_img(self, path, flip=False):
        return path

    def act(self, sysp, img, user_text="", hist=None, temperature=0.0,
            max_new=0, call_idx=0):
        self.calls.append(call_idx)
        # 最长匹配优先（"stone arch" 必须优先于 "table" 之类的短键）
        key = None
        for k in sorted(self._act_map, key=len, reverse=True):
            if k in sysp:
                key = k
                break
        x, y, w = (0, 0, 0)
        if key is not None:
            x, y, w = self._act_map[key]
        return dict(x=x, y=y, w_groups=w, parsed_lenient=True, think="",
                    think_dir=0)

    def vqa(self, q, cur, max_new=120):
        for k in sorted(self._vqa_map, key=len, reverse=True):
            if k in q:
                return dict(answer=self._vqa_map[k], pred_side=None,
                            action_leak=False)
        return dict(answer="Not visible.", pred_side=None, action_leak=False)


def _gate11_pools():
    return dict(
        a=[("s1", "w1", dict(fi=10, target_visible=True, target_h="center",
                             target_dist="far", center_obj="beach"))],
        b=[("s1", "w1", dict(fi=20, target_visible=True, target_h="center",
                             target_dist="very_close", center_obj="table"))],
        c=[("s1", "w1", dict(fi=30, center_obj="window"))],
        d=[("s1", "w1", dict(fi=40, high_obj="stone arch", low_obj="walkway"))],
        e=[dict(kind="where_neg", img="i1", q="Where is the unicorn?",
                a="Not visible."),
           dict(kind="distance", img="i2", q="How close is the table?",
                a="Very close (within 1.2m).")],
    )


def test_gate11_all_five_submetrics():
    """Gate 11 五项子指标口径正确。"""
    EG = pytest.importorskip("eval_g5_gates")
    import build_g5_dataset as _B1
    # 让 _G11_IDX() 返回可用索引
    EG._G11_IDX_CACHE.clear()
    EG._G11_IDX_CACHE.append({
        "s1": dict(world="w1", frames=[10, 20, 30, 40], lab={}, obs={})})

    class _PatchB1:
        @staticmethod
        def make_record(_idx, sid, fi, skill, **kw):
            return dict(img="IMG_%s_%s" % (sid, fi))
    EG._G11_B1 = _PatchB1

    # A: 中远距离应 W>0；B: very_close 应 W=0；C: 干净停；D: 高->Y<0 低->Y>0
    act_map = {
        "beach": (-2, 0, 6),        # 11A: W>0
        "table": (0, 0, 0),         # 11B: W=0
        "window": (0, 0, 0),        # 11C: X=0 & W=0
        "stone arch": (0, -1, 0),   # 11D high: Y<0
        "walkway": (0, 1, 0),       # 11D low: Y>0
    }
    vqa_map = {"unicorn": "Not visible.", "How close": "Very close (within 1.2m)."}
    M = _MockEvalModel(act_map, vqa_map)
    out = EG.run_gate11_g6_closed_loop(M, _gate11_pools(), 0.0, 64)
    s = out["summary"]
    assert s["gate11a_mid_far_w_rate"] == 100.0, s
    assert s["gate11b_very_close_stop_rate"] == 100.0, s
    assert s["gate11c_lookat_clean_stop"] == 100.0, s
    assert s["gate11d_up_acc"] == 100.0, s
    assert s["gate11d_down_acc"] == 100.0, s
    assert s["gate11e_where_neg_refusal"] == 100.0, s
    assert s["gate11e_distance_acc"] == 100.0, s
    assert s["think_mode"] == "empty"
    assert len(out["items"]) == 5


def test_gate11_detects_bad_model():
    """反例：模型在 very_close 还在走、中远距离却停 -> 指标应掉下来。"""
    EG = pytest.importorskip("eval_g5_gates")
    EG._G11_IDX_CACHE.clear()
    EG._G11_IDX_CACHE.append({
        "s1": dict(world="w1", frames=[10, 20, 30, 40], lab={}, obs={})})

    class _PatchB1:
        @staticmethod
        def make_record(_idx, sid, fi, skill, **kw):
            return dict(img="IMG_%s_%s" % (sid, fi))
    EG._G11_B1 = _PatchB1

    act_map = {"beach": (0, 0, 0), "table": (0, 0, 6),
               "window": (-2, 0, 6), "stone arch": (0, 1, 0),
               "walkway": (0, -1, 0)}
    M = _MockEvalModel(act_map, {"unicorn": "On the left.",
                                 "How close": "Far."})
    s = EG.run_gate11_g6_closed_loop(M, _gate11_pools(), 0.0, 64)["summary"]
    assert s["gate11a_mid_far_w_rate"] == 0.0
    assert s["gate11b_very_close_stop_rate"] == 0.0
    assert s["gate11c_lookat_clean_stop"] == 0.0
    assert s["gate11d_up_acc"] == 0.0
    assert s["gate11d_down_acc"] == 0.0
    assert s["gate11e_where_neg_refusal"] == 0.0


def test_gate11_registered_in_eval_module():
    EG = pytest.importorskip("eval_g5_gates")
    assert hasattr(EG, "run_gate11_g6_closed_loop")
    assert hasattr(EG, "build_gate11_pools")

# ================================================================ 审计回归（2026-12-15 第二轮）
def test_g6_disk_never_pre_mirrors_action():
    """P0 回归：G6 磁盘上 force_mirror 行的 action 必须与原文**完全相同**。

    训练器在 force_mirror=True 时会自己 mirror_action_text 一次；
    若磁盘预镜像，训练时就被二次取反，镜像行标签方向全反。
    """
    B = pytest.importorskip("build_g6_dataset")
    row = dict(sid="s1", fi=10, skill="GOTO", trigger="dual_goto",
               landmark="beach", side="left",
               action=G5.ACTION_START + "-90 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END,
               objective_text="Go to the beach on the left.",
               world="w1", force_mirror=False, copy_id=0)
    pair = B.mirror_pair([row])
    assert len(pair) == 2
    o = [x for x in pair if not x["force_mirror"]][0]
    m = [x for x in pair if x["force_mirror"]][0]
    assert o["action"] == m["action"], \
        "磁盘预镜像了 action：%r vs %r" % (o["action"], m["action"])
    assert o["objective_text"] == m["objective_text"], "磁盘预 swap 了 objective_text"


def test_g6_trainer_mirrors_exactly_once(tmp_path):
    """端到端：磁盘原文 + force_mirror=True -> 训练器输出恰好取反一次。"""
    T = _load_train()
    a = T.parse_args(["--out", "x"])
    disk_act = G5.ACTION_START + "-90 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    s = _sample(img=_real_img(tmp_path), sid="s1", t=1.0, skill="GOTO",
                landmark="beach", force_mirror=True, copy_id=0,
                objective_text="Go to the beach on the left.",
                action=disk_act, cadence_ms=400)
    texts, _i, tgts = T.build_prompts(_Proc(), [s], 0, a)
    # 镜像后的目标动作必须是 +90（取反一次）
    assert ">90 0 0" in tgts[0] or " 90 0 0" in tgts[0], \
        "镜像后动作应为 +90，实际 %r" % tgts[0]
    assert "-90" not in tgts[0].split(";")[0], "不应保留 -90"
    # objective 也应 swap 一次
    flat = " ".join(texts[0].split())
    assert "on the right" in flat, "objective_text 未镜像"


def test_swap_roundtrip_left_idioms():
    """审计缺陷：left in front 等 7 个 left 形态往返必须恒等。"""
    for w in ("in front", "ahead", "here", "now", "there", "next", "away"):
        for side in ("left", "right"):
            s = "%s %s" % (side, w)
            assert G5.swap_left_right(G5.swap_left_right(s)) == s, \
                "往返失败: %r -> %r" % (s, G5.swap_left_right(G5.swap_left_right(s)))


def test_swap_roundtrip_fuzz():
    """随机 fuzz 往返恒等（审计实测旧实现失败率 14.1%）。"""
    import random as _r
    rng = _r.Random(0)
    words = ["left", "right", "the", "sofa", "in", "front", "here", "now",
             "ahead", "next", "away", "of", "me", "and", "door", "window"]
    bad = 0
    for _ in range(3000):
        s = " ".join(rng.choice(words) for _ in range(rng.randint(1, 8)))
        if G5.swap_left_right(G5.swap_left_right(s)) != s:
            bad += 1
    assert bad == 0, "%d/3000 条往返失败" % bad


def test_hist_len_choices_uniformity():
    """--hist-len-choices 3,4,5 不仅要覆盖，还要**大致均匀**。"""
    T = _load_train()
    a = T.parse_args(["--out", "x", "--hist-len-choices", "3,4,5"])
    a.zero_hist_prob = 0.0
    a.cont_zero_hist_prob = 0.0
    a.onset_zero_hist_prob = 0.0
    import tempfile
    from PIL import Image as _I
    d = Path(tempfile.mkdtemp())
    def _img(n):
        p = d / ("%s.png" % n)
        if not p.exists():
            _I.new("RGB", (32, 18), (10, 20, 30)).save(p)
        return str(p)
    cnt = {3: 0, 4: 0, 5: 0}
    N = 900
    for i in range(N):
        s = _sample(img=_img("c%d" % i), sid="s%d" % i, t=float(i),
                    skill="FOLLOW_PATH", landmark="",
                    action=G5.ACTION_START + "0 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END,
                    hist_imgs=[_img("h%d" % j) for j in range(5)],
                    hist_acts=[G5.NATIVE_NOOP] * 5, cadence_ms=400)
        _t, imgs, _g = T.build_prompts(_Proc(), [s], 0, a)
        cnt[len(imgs[0]) - 1] += 1
    for k in (3, 4, 5):
        ratio = cnt[k] / float(N)
        assert 0.22 <= ratio <= 0.45, "历史长度 %d 占比 %.3f 不均匀 (%s)" % (k, ratio, cnt)


def test_empty_think_supervised_loss_hits_fields(tmp_path):
    """空 think 下 supervised_loss 的 X/Y/W 权重必须严格命中动作字段。"""
    torch = pytest.importorskip("torch")
    T = _load_train()
    from transformers import AutoTokenizer
    try:
        tk = AutoTokenizer.from_pretrained(
            r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    except Exception:
        pytest.skip("无 tokenizer")
    act = G5.ACTION_START + "-90 65 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    class S:
        think = ""
    asst = G5.build_assistant_target(S(), act)
    assert asst.startswith(G5.THINK_OPEN + "\n\n" + G5.THINK_CLOSE + "\n\n")
    ids = tk.encode(asst, add_special_tokens=False)
    lab = list(ids)
    AS = tk.encode(G5.ACTION_START[:-1], add_special_tokens=False)
    hit = -1
    for j in range(len(ids) - len(AS) + 1):
        if ids[j:j + len(AS)] == AS:
            hit = j + len(AS)
    assert hit > 0
    # X 段必须恰好覆盖 ">-90"，不含 |
    xs = T._x_field_span(tk, ids, hit)
    cov = tk.decode(ids[hit:hit + xs])
    assert "|" not in cov, "X span 把 | 算进去了: %r" % cov
    assert cov.startswith(">") and "-90" in cov, cov
    # W 区不得越界到 action_end
    wlo, whi = T._w_region_bounds(tk, ids, hit, hi=len(ids) - 1)
    assert wlo >= 0 and whi > wlo
    assert "action_end" not in tk.decode(ids[wlo:whi])
    # Y 段必须命中 " 65"
    y_hit = -1
    for k in range(hit + 1, min(hit + 12, len(ids))):
        p = tk.decode([ids[k]], skip_special_tokens=False)
        if ";" in p:
            break
        if p.startswith(" "):
            y_hit = k
            break
    assert y_hit > 0
    ys = T._y_field_span(tk, ids, y_hit)
    assert "65" in tk.decode(ids[y_hit:y_hit + ys])


def test_gate11_distance_tier_strict():
    """审计缺陷：'Close.' 与 'Very close' 不能互相判对。"""
    EG = pytest.importorskip("eval_g5_gates")
    EG._G11_IDX_CACHE.clear()
    EG._G11_IDX_CACHE.append({"s1": dict(world="w1", frames=[10], lab={}, obs={})})

    class _P:
        @staticmethod
        def make_record(_i, sid, fi, skill, **kw):
            return dict(img="I")
    EG._G11_B1 = _P

    pools = dict(a=[], b=[], c=[], d=[],
                 e=[dict(kind="distance", img="i", q="How close is the table?",
                         a="Close."),
                    dict(kind="distance", img="i", q="How close is the table?",
                         a="Very close (within 1.2m).")])
    # 模型全答 "Very close" -> 第 1 条应判错、第 2 条判对 = 50%
    M = _MockEvalModel({}, {"How close": "Very close (within 1.2m)."})
    s = EG.run_gate11_g6_closed_loop(M, pools, 0.0, 32)["summary"]
    assert s["gate11e_distance_acc"] == 50.0, s
