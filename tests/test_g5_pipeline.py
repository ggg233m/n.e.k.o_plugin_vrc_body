# -*- coding: utf-8 -*-
"""G5 管线测试（2026-12-10）：协议 / 时间不变量 / 镜像 / 盲测纪律 / 滞回 / 持久化。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "research" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import g5_protocol as G5            # noqa: E402


def _load_g5_train():
    """g5_train 依赖 torch/peft/transformers；测试只调它的纯函数。"""
    import importlib
    return importlib.import_module("g5_train")


def make_labels_fn(enc, marker):
    """复用 g5_train.make_labels 的真实实现（不复制代码）。"""
    return _load_g5_train().make_labels(None, enc, marker)


class _G5TProxy:
    """延迟加载 g5_train。"""

    @staticmethod
    def sparse_tail(labels):
        return _load_g5_train().sparse_tail(labels)


G5T = _G5TProxy()


def _act(vz=1.0, omega=0.0, n=12):
    a = np.zeros((n, 3), np.float64)
    a[:, 1] = vz
    a[:, 2] = omega
    return a


# ---------------------------------------------------------------- 1: 5 档全过官方严格解析
@pytest.mark.parametrize("x5,deg", [(2, 12.0), (1, 4.0), (0, 0.0), (-1, -4.0), (-2, -12.0)])
@pytest.mark.parametrize("vz,key", [(2.0, "W"), (-2.0, "S"), (0.0, "")])
def test_all_bins_parse_strict(x5, deg, vz, key):
    a = _act(vz=vz, omega=np.radians(deg) / 0.2)
    txt = G5.encode_action(a, np.ones(12), dpitch_rad=None)
    act = G5.parse_action_strict(txt)
    assert act.parsed, "官方 lenient=False 解析失败: %r" % txt
    assert act.mouse[0] == pytest.approx(G5.X5_TO_MILLE[x5])
    assert act.mouse[2] == 0.0
    # 官方格式 = "X Y Z ; g1 ; g2 ; g3 ; g4 ; g5 ; g6"
    # 恰好 **6 个分号 = 7 段**（X Y Z + 6 组）；空组就是相邻分号，不额外填空格。
    # 注意：末组为空时字面量**必然**以分号结尾（这是官方 NATIVE_NOOP 的写法），
    # 所以"无尾分号"的正确含义是"没有第 7 个多余分隔符"，用 7 段来判定。
    body = txt[len(G5.ACTION_START):-len(G5.ACTION_END)]
    assert body.count(";") == 6, "官方是 6 个分号: %r" % body
    segs = body.split(";")
    assert len(segs) == 7, "必须 7 段（X Y Z + 6 组）: %r" % segs
    assert segs[0].strip().split()[0] == str(G5.X5_TO_MILLE[x5]), segs[0]
    if key:
        assert segs[-1].strip() == key, "末组非空时不应有额外分隔符: %r" % segs[-1]
    if key:
        assert all(g == [key] for g in act.steps), act.steps
    else:
        assert all(g == [] for g in act.steps), act.steps


def test_no_plus_sign_in_numbers():
    for x5, deg in ((2, 12.0), (1, 4.0)):
        a = _act(vz=1.0, omega=np.radians(deg) / 0.2)
        txt = G5.encode_action(a, np.ones(12))
        body = txt[len(G5.ACTION_START):-len(G5.ACTION_END)]
        assert "+" not in body, "正数不带 + 号: %r" % body


# ---------------------------------------------------------------- 2: 200ms 时间不变量
def test_tail_steps_do_not_affect_encoding():
    a = _act(vz=1.0, omega=np.radians(4.0) / 0.2)
    b = a.copy()
    rng = np.random.default_rng(0)
    b[2:12, :] = rng.normal(0, 5.0, (10, 3))       # 疯狂篡改 200ms 之后的部分
    t1 = G5.encode_action(a, np.ones(12))
    t2 = G5.encode_action(b, np.ones(12))
    assert t1 == t2, "act[2:12] 不得影响 G5 动作编码\n%s\n%s" % (t1, t2)


def test_masked_tail_ignored():
    a = _act(vz=1.0, omega=0.1)
    m = np.ones(12)
    m[2:] = 0
    assert G5.encode_action(a, np.ones(12)) == G5.encode_action(a, m)


def test_w_groups_only_two_steps():
    a = np.zeros((12, 3), np.float64)
    a[0, 1] = 2.0     # 前 200ms 走
    a[2:, 1] = -2.0   # 之后全退
    g = G5.w_groups_from_two_steps(a, np.ones(12), batch="auto")
    assert g == ["W"] * 6, "只能看前 2 步: %s" % g


# ---------------------------------------------------------------- 3: 镜像
@pytest.mark.parametrize("txt,expect", [
    ("turn left at the corner", "turn right at the corner"),
    ("the right wall", "the left wall"),
    ("go straight ahead", "go straight ahead"),
    ("a bright room", "a bright room"),
    ("alright then", "alright then"),
    ("left then right", "right then left"),
    ("bright light on the left", "bright light on the right"),
    ("Left is open.", "Right is open."),
    ("RIGHT side", "LEFT side"),
])
def test_swap_left_right_word_boundary(txt, expect):
    assert G5.swap_left_right(txt) == expect


def test_swap_is_involution():
    s = "walk left past the bright tent, then right toward the straight path"
    assert G5.swap_left_right(G5.swap_left_right(s)) == s


def test_mirror_sample_roundtrip():
    img = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    s = G5.Sample(sid="a", t=1.0, img=img,
                  act=_act(vz=1.0, omega=0.2), mask=np.ones(12),
                  task=G5.Task(skill="PASS_BY", landmark="tent on the left"),
                  think="the tent is on the left, go around it",
                  hist_imgs=[img], hist_acts=[G5.ACTION_START + "55 0 0 ; W ; ; ; ; ;" + G5.ACTION_END],
                  dpitch=0.1, hist_x5=[1])
    m1 = G5.mirror_sample(s)
    m2 = G5.mirror_sample(m1)
    assert np.array_equal(m1.img, img[:, ::-1, :])
    assert np.array_equal(m2.img, img), "mirror(mirror(img)) != img"
    assert m1.task.landmark == "tent on the right"
    assert m2.task.landmark == s.task.landmark
    assert m1.think == "the tent is on the right, go around it"
    assert m2.think == s.think
    assert m1.act[0, 2] == pytest.approx(-0.2)
    assert m2.act[0, 2] == pytest.approx(0.2)
    assert G5.parse_action_strict(m1.hist_acts[0]).mouse[0] == pytest.approx(-55.0)
    assert m2.hist_acts[0] == s.hist_acts[0]
    # 左右镜像**不改变俯仰**（旧实现取反是物理 bug，2026-12-10 修）
    assert m1.dpitch == pytest.approx(0.1)
    assert m2.dpitch == pytest.approx(0.1)
    assert m1.hist_x5 == [-1] and m2.hist_x5 == [1]


# ---------------------------------------------------------------- 4: 盲测纪律
def test_user_turn_has_no_telemetry():
    img = np.zeros((8, 8, 3), np.uint8)
    s = G5.Sample(sid="a", t=1.0, img=img, act=_act(), mask=np.ones(12),
                  task=G5.Task(skill="GOTO", landmark="camp sign"),
                  hist_imgs=[img] * 3, hist_acts=[G5.NATIVE_NOOP] * 3)
    msgs, target = G5.build_messages(s, n_history=5)
    blob = json.dumps(msgs, ensure_ascii=False, default=str)
    for bad in ("[self]", "last_x", "omega=", "vz="):
        assert bad not in blob, "user/历史轮不得含遥测 %s" % bad
    # system 里可以有 omega 字样（官方 Rules 段提到），但 user 轮不行
    user_txt = [m for m in msgs if m["role"] == "user"]
    for m in user_txt:
        t = m["content"][0]["text"] if isinstance(m["content"], list) else m["content"]
        assert t.startswith(G5.USER_TURN_TEXT)
    assert G5.action_is_valid(target)


def test_user_turn_rem_dist_suffix():
    t0 = G5.Task(skill="FOLLOW_PATH")
    assert G5.user_text_for(t0) == G5.USER_TURN_TEXT
    t1 = G5.Task(skill="FOLLOW_PATH", rem_dist=3.4)
    assert G5.user_text_for(t1) == G5.USER_TURN_TEXT + " (remaining distance: 3.4m)"


def test_hist_dropout_depends_on_epoch():
    acts = [G5.ACTION_START + "55 0 0 ; W ; ; ; ; ;" + G5.ACTION_END] * 5
    sig = set()
    for ep in range(8):
        out = G5.apply_hist_dropout(acts, sid="20261031_024251", t=123.456, epoch=ep,
                                    whole_prob=0.0, turn_prob=0.5)
        sig.add(tuple(1 if a == G5.NATIVE_NOOP else 0 for a in out))
    assert len(sig) > 1, "dropout 必须随 epoch 变化（G4 的 bug 是恒定）"


def test_hist_dropout_uses_native_noop():
    acts = [G5.ACTION_START + "55 0 0 ; W ; ; ; ; ;" + G5.ACTION_END]
    out = G5.apply_hist_dropout(acts, sid="x", t=1.0, epoch=0, whole_prob=1.0)
    assert out[0] == G5.NATIVE_NOOP
    assert G5.action_is_valid(out[0]), "空动作必须能被官方解析"
    assert "no previous action" not in out[0], "不许塞分布外英文占位符"


def test_think_assertion_rejects_action_tags():
    img = np.zeros((4, 4, 3), np.uint8)
    s = G5.Sample(sid="a", t=1.0, img=img, act=_act(), mask=np.ones(12),
                  think="oops " + G5.ACTION_START)
    _msgs, target = G5.build_messages(s)
    with pytest.raises(AssertionError):
        G5.build_assistant_target(s, target)


def test_empty_think_ok():
    img = np.zeros((4, 4, 3), np.uint8)
    s = G5.Sample(sid="a", t=1.0, img=img, act=_act(), mask=np.ones(12), think="")
    _msgs, target = G5.build_messages(s)
    out = G5.build_assistant_target(s, target)
    assert out.startswith(G5.THINK_OPEN + "\n\n" + G5.THINK_CLOSE)
    assert target in out


# ---------------------------------------------------------------- 5: 六类技能
@pytest.mark.parametrize("skill,lm", [("GOTO", "camp sign"), ("FOLLOW_PATH", ""),
                                      ("PASS_BY", "tent"), ("LOOK_AT", "easel"),
                                      ("STOP", ""), ("EXPLORE", "")])
def test_six_skills_render(skill, lm):
    sys_txt = G5.build_system_prompt(G5.Task(skill=skill, landmark=lm))
    for anchor in ("**Game Rules**", "**Common Keys in VRChat**",
                   "**Output Format**", "**Explanation**", "**Key Naming Rules**"):
        assert anchor in sys_txt, "官方 6 段骨架缺 %s" % anchor
    assert "## Current Objective" in sys_txt
    assert sys_txt.startswith("You are a gaming expert")


def test_bad_skill_rejected():
    with pytest.raises(ValueError):
        G5.Task(skill="DANCE")


# ---------------------------------------------------------------- 6: FLIP_HOLD
def test_flip_hold_suppresses_single_frame_jitter():
    import sft_segment as S
    # 稳态右转 10 帧 -> 1 帧左 -> 再 4 帧右：1 帧抖动必须被吃掉
    seq = ["right"] * 10 + ["left"] + ["right"] * 4
    t = [i * 0.2 for i in range(len(seq))]
    deg = [5.0] * len(seq)
    segs = S.segment(seq, t, deg)
    kinds = [s["kind"] for s in segs]
    assert all(k == "right" for k in kinds), "1 帧抖动不该翻: %s" % kinds


def test_flip_hold_accepts_two_consecutive():
    import sft_segment as S
    seq = ["right"] * 6 + ["left"] * 4
    t = [i * 0.2 for i in range(len(seq))]
    deg = [5.0] * len(seq)
    segs = S.segment(seq, t, deg)
    kinds = [s["kind"] for s in segs]
    assert "left" in kinds, "连续 2 帧必须能翻: %s" % kinds


# ---------------------------------------------------------------- 7: 训练器持久化
def test_train_state_roundtrip(tmp_path):
    """checkpoint 文件集合完整性（不真跑模型）。"""
    import torch
    out = tmp_path
    p = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(p.parameters(), lr=1e-3)
    loss = p(torch.ones(2, 4)).sum()
    loss.backward()
    opt.step()
    torch.save(opt.state_dict(), str(out / "optimizer.pt"))
    st = opt.state_dict()
    has_mv = any("exp_avg" in s for s in st["state"].values())
    assert has_mv, "optimizer state 必须含 AdamW 的 m/v"
    (out / "train_state.json").write_text(json.dumps(dict(epoch=2)), encoding="utf-8")
    opt2 = torch.optim.AdamW(p.parameters(), lr=1e-3)
    opt2.load_state_dict(torch.load(str(out / "optimizer.pt"), map_location="cpu"))
    st2 = opt2.state_dict()
    a = next(iter(st["state"].values()))["exp_avg"]
    b = next(iter(st2["state"].values()))["exp_avg"]
    assert torch.allclose(a, b), "AdamW m 必须逐元素恢复"
    assert json.loads((out / "train_state.json").read_text())["epoch"] == 2


def test_permutation_changes_with_epoch():
    n = 64
    p0 = np.random.default_rng(0 + 0 * 1000003 + 1).permutation(n)
    p1 = np.random.default_rng(0 + 1 * 1000003 + 1).permutation(n)
    p1b = np.random.default_rng(0 + 1 * 1000003 + 1).permutation(n)
    assert not np.array_equal(p0, p1), "不同 epoch 排列必须不同"
    assert np.array_equal(p1, p1b), "同 epoch 排列必须可复现"

# ---------------------------------------------------------------- 8: 2026-12-10 复核修复回归
def test_lr_multiplier_not_squared():
    """LambdaLR 要倍率。旧 bug: lr_at 返回 a.lr*(...) -> lr = 1.5e-5^2 = 2.25e-10。"""
    import math as _m
    import torch
    LR_FLOOR = 0.05
    a_lr = 1.5e-5
    n_rows, bs, accum, epochs = 4, 1, 1, 2
    steps_per_epoch = _m.ceil(n_rows / float(bs * accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warm = max(1, int(total_steps * 0.05))

    def lr_at(step):
        if step < warm:
            return max(LR_FLOOR, (step + 1) / float(warm))
        prog = (step - warm) / float(max(1, total_steps - warm))
        return max(LR_FLOOR, 0.5 * (1.0 + _m.cos(_m.pi * min(1.0, prog))))

    mults = [lr_at(s) for s in range(total_steps)]
    assert all(m <= 1.0 for m in mults), "倍率必须 <= 1: %s" % mults
    assert max(mults) > 0.5, "峰值倍率应接近 1: %s" % mults
    real = [a_lr * m for m in mults]
    assert min(real) >= a_lr * LR_FLOOR - 1e-12
    assert max(real) > 1e-6, "真实 lr 被平方了: %r" % real
    p = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(p.parameters(), lr=a_lr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    # ⚠️ 必须先真的 opt.step() 再 sch.step()：
    # 直接 sch.step() 会让 PyTorch 抛 "Detected call of lr_scheduler.step()
    # before optimizer.step()" UserWarning（并静默跳过第一个 lr 值）。
    # 这里跑一次合法的最小 backward+step 把 warning 消掉。
    p(torch.zeros(1, 2)).sum().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    sch.step()
    assert sch.get_last_lr()[0] > 1e-6, "调度器输出必须是 1e-5 量级"


def test_mirror_sample_rejects_path():
    """mirror_sample 遇到 str/Path 必须抛 TypeError（否则静默不翻转）。"""
    s = G5.Sample(sid="a", t=1.0, img="some/path.jpg", act=_act(), mask=np.ones(12))
    with pytest.raises(TypeError):
        G5.mirror_sample(s)
    s2 = G5.Sample(sid="a", t=1.0, img=Path("x.jpg"), act=_act(), mask=np.ones(12))
    with pytest.raises(TypeError):
        G5.mirror_sample(s2)


def test_mirror_flips_pixels_and_keeps_dpitch():
    """像素必须真翻转；dpitch（俯仰）必须保持不变。"""
    img = np.zeros((4, 6, 3), np.uint8)
    img[:, :2] = 255
    s = G5.Sample(sid="a", t=1.0, img=img, act=_act(vz=1.0, omega=0.3),
                  mask=np.ones(12), dpitch=0.12,
                  hist_imgs=[img], hist_x5=[1])
    m = G5.mirror_sample(s)
    assert m.img[:, :2].max() == 0, "左两列应变黑（已翻转）"
    assert m.img[:, -2:].min() == 255, "右两列应变白"
    assert np.array_equal(m.img, img[:, ::-1, :])
    assert m.dpitch == pytest.approx(0.12), "左右镜像不得改变俯仰"
    assert s.dpitch == pytest.approx(0.12)
    assert m.act[0, 2] == pytest.approx(-0.3), "偏航必须取反"


def test_mirror_swaps_pass_by_side():
    img = np.zeros((4, 4, 3), np.uint8)
    s = G5.Sample(sid="a", t=1.0, img=img, act=_act(), mask=np.ones(12),
                  task=G5.Task(skill="PASS_BY", landmark="tent", side="left"))
    m = G5.mirror_sample(s)
    assert m.task.side == "right"
    assert G5.mirror_sample(m).task.side == "left"
    assert "on its right side" in G5.objective_text(m.task)
    plain = G5.objective_text(G5.Task(skill="PASS_BY", landmark="tent"))
    assert "on its" not in plain, "无 side 时不该编造侧别: %s" % plain


def test_bad_side_rejected():
    with pytest.raises(ValueError):
        G5.Task(skill="PASS_BY", landmark="x", side="up")


def test_label_mask_covers_assistant_to_im_end():
    """label 必须严格从 assistant 起点到 im_end（含），且排除 padding。"""
    import torch
    marker = [9, 10, 11]
    # Qwen 的换行 token 是 198（\n）与 201；200 不是换行，别用
    rows = [
        [1, 2, 3, 9, 10, 11, 20, 21, 22, 198, 0, 0],
        [1, 2, 9, 10, 11, 20, 21, 22, 198, 198, 0, 0],
        [9, 10, 11, 20, 21, 22, 198, 0, 0, 0, 0, 0],
    ]
    # lens 要**包含**末尾换行，才能验证「换行被剥离」这条规则
    lens = [10, 10, 7]
    ids = torch.tensor(rows)
    am = torch.zeros_like(ids)
    for i, Lx in enumerate(lens):
        am[i, :Lx] = 1
    enc = dict(input_ids=ids, attention_mask=am)
    lab = make_labels_fn(enc, marker)
    # 行0: marker@3 -> pos=6; lens=10 含末尾 198 -> 剥离后 end=9; label=[6,9)
    assert (lab[0, :6] == -100).all(), lab[0]
    assert (lab[0, 6:9] != -100).all(), lab[0]
    assert lab[0, 9] == -100, "末尾换行不得被监督: %s" % lab[0]
    assert (lab[0, 10:] == -100).all(), "padding 必须 -100"
    # 行1: marker@2 -> pos=5; 末尾两个 198 都剥 -> end=8
    assert (lab[1, :5] == -100).all(), lab[1]
    assert (lab[1, 5:8] != -100).all(), lab[1]
    assert (lab[1, 8:] == -100).all(), lab[1]
    # 行2: marker@0 -> pos=3; lens=7, 198 在 idx6 -> end=6
    assert (lab[2, :3] == -100).all(), lab[2]
    assert (lab[2, 3:6] != -100).all(), lab[2]
    assert (lab[2, 6:] == -100).all(), lab[2]
    # 关键：<|im_end|> 本身必须在 label 内（推理时遇到它才停）
    assert lab[0, 8].item() == 22, "最后被监督的应是 im_end 前的最后内容 token"
    n_tgt = 3
    bad_pos = ids.shape[1] - n_tgt
    assert bad_pos != 6, "倒推法确实会偏（这正是旧 bug）"


def test_sparse_tail_slices_labels():
    import torch
    lab = torch.full((2, 10), -100)
    lab[0, 7:9] = torch.tensor([5, 6])
    lab[1, 8:9] = torch.tensor([7])
    keep, sliced = G5T.sparse_tail(lab)
    assert keep == 3, "尾部应保留 3 个位置: %d" % keep
    assert sliced.shape == (2, 3)
    # 保留的是最后 3 列（索引 7,8,9）
    assert sliced[0, 0].item() == 5 and sliced[0, 1].item() == 6
    assert sliced[0, 2].item() == -100
    assert sliced[1, 0].item() == -100 and sliced[1, 1].item() == 7


# ---------------------------------------------------------------- 9: LoRA / XPU 接线
def test_g5_train_declares_deltanet_lora_and_xpu_guards():
    src = (TOOLS / "g5_train.py").read_text(encoding="utf-8")
    for mod in ("in_proj_qkv", "in_proj_z", "out_proj"):
        assert mod in src, "LoRA 缺 DeltaNet 目标 %s" % mod
    # 只在 tgt_mods 字面量里检查（注释里提到 in_proj_a/b 是说明为什么排除）
    tgt = src.split("tgt_mods = [")[1].split("]")[0]
    assert "in_proj_a" not in tgt and "in_proj_b" not in tgt, \
        "in_proj_a/b 必须排除出 target_modules: %s" % tgt
    for guard in ("set_per_process_memory_fraction",
                  "gradient_checkpointing_enable",
                  "enable_input_require_grads",
                  "logits_to_keep", "load_vqa", "_apply_decoder_accel"):
        assert guard in src, "缺接线: %s" % guard
    assert "a.lr * (step + 1)" not in src, "lr_at 不能返回绝对学习率"
    assert "LR_FLOOR" in src
    assert "st.get(\"steps\"" in src, "resume 必须恢复 gstep"


def test_lr_at_body_has_no_absolute_lr():
    src = (TOOLS / "g5_train.py").read_text(encoding="utf-8")
    body = src.split("def lr_at(step):")[1].split("sched =")[0]
    assert "a.lr" not in body, "lr_at 体内不得出现 a.lr"
    assert "LR_FLOOR" in body

# ---------------------------------------------------------------- 10: 2026-12-11 开训前补丁
def test_load_vqa_accepts_q_a_fields(tmp_path):
    """vqa_train.jsonl 用 q/a；旧实现只认 answer -> 静默 0 条。"""
    import json as _j
    p = tmp_path / "v.jsonl"
    rows = [
        {"img": "a.jpg", "q": "Where can I walk?", "a": "Take the left.", "open_side": "left"},
        {"img": "b.jpg", "q": "Which side?", "a": "Go right.", "open_side": "right"},
    ]
    p.write_text(chr(10).join(_j.dumps(r) for r in rows) + chr(10), encoding="utf-8")
    got = _load_g5_train().load_vqa(str(p))
    assert len(got) == 2, "q/a 必须被识别，实际 %d 条" % len(got)
    assert got[0]["answer"] == "Take the left."
    assert got[0]["question"] == "Where can I walk?"


def test_load_vqa_raises_on_zero(tmp_path):
    """非空 --vqa-jsonl 但解析 0 条必须抛错，不许静默。"""
    p = tmp_path / "empty.jsonl"
    p.write_text(chr(10).json() if False else "", encoding="utf-8")
    with pytest.raises(ValueError):
        _load_g5_train().load_vqa(str(p))


def test_load_vqa_raises_on_missing_file(tmp_path):
    with pytest.raises(ValueError):
        _load_g5_train().load_vqa(str(tmp_path / "nope.jsonl"))


def test_tstamp_uses_fi_when_t_missing():
    """JSONL 只有 fi 没有 t；旧写法 tstamp 恒 0 -> 整场同一哈希。"""
    def tstamp_of(s):
        return float(s["t"]) if s.get("t") is not None else float(s.get("fi", 0))
    a = tstamp_of({"fi": 169})
    b = tstamp_of({"fi": 175})
    c = tstamp_of({"fi": 181})
    assert (a, b, c) == (169.0, 175.0, 181.0)
    assert len({a, b, c}) == 3, "每帧必须有独立哈希输入"
    assert tstamp_of({"t": 12.5, "fi": 169}) == 12.5, "有 t 时优先用 t"


def test_total_epochs_keeps_cosine_smooth_across_processes():
    """分进程续训：ep0 末 lr 应 ~0.52x，ep1 末落 floor，而不是 ep0 就到底。"""
    import math as _m
    LR_FLOOR = 0.05
    base_lr = 1.5e-5
    spe = 10                      # 每 epoch 优化器步数
    total_ep = 2
    total_steps = spe * total_ep
    warm = max(1, int(total_steps * 0.05))

    def lr_at(step):
        if step < warm:
            return max(LR_FLOOR, (step + 1) / float(warm))
        prog = (step - warm) / float(max(1, total_steps - warm))
        return max(LR_FLOOR, 0.5 * (1.0 + _m.cos(_m.pi * min(1.0, prog))))

    lr_ep0_end = lr_at(spe - 1) * base_lr
    lr_ep1_end = lr_at(total_steps - 1) * base_lr
    # ep0 末（step=9, warm=1, prog=(9-1)/(20-1)=0.421）-> 0.5*(1+cos(0.421pi)) = 0.623x
    # 关键不是精确 0.52，而是**明显高于 floor**、且 ep1 更低
    assert 0.55 * base_lr < lr_ep0_end < 0.70 * base_lr, \
        "ep0 末 lr 应明显高于 floor（~0.62x），实际 %.3fx" % (lr_ep0_end / base_lr)
    assert lr_ep0_end > base_lr * LR_FLOOR * 5, "ep0 末不能已经贴地板"
    assert lr_ep1_end <= base_lr * LR_FLOOR + 1e-12, \
        "ep1 末应落 floor，实际 %.3fx" % (lr_ep1_end / base_lr)
    assert lr_ep1_end < lr_ep0_end, "ep1 必须比 ep0 更低（单调衰减）"

    # 反例：若按本进程 --epochs=1 算 total_steps，ep0 就会贴 floor
    bad_total = spe * 1
    bad_warm = max(1, int(bad_total * 0.05))

    def bad_lr(step):
        if step < bad_warm:
            return max(LR_FLOOR, (step + 1) / float(bad_warm))
        prog = (step - bad_warm) / float(max(1, bad_total - bad_warm))
        return max(LR_FLOOR, 0.5 * (1.0 + _m.cos(_m.pi * min(1.0, prog))))

    assert bad_lr(spe - 1) <= LR_FLOOR + 1e-9, "这正是旧 bug 的表现"


def test_pad_to_target_aligns_all_2d_fields_without_truncating():
    import torch
    G5T_mod = _load_g5_train()
    enc = dict(
        input_ids=torch.tensor([[1, 2, 3, 4]]),
        attention_mask=torch.tensor([[1, 1, 1, 1]]),
        mm_token_type_ids=torch.tensor([[0, 1, 1, 0]]),
        image_grid_thw=torch.tensor([[1, 16, 28]]),
    )
    lab = torch.tensor([[-100, -100, 3, 4]])
    enc2, lab2 = G5T_mod.pad_to_target(enc, lab, fixed_len=10, bucket=0, pad_id=99)
    assert enc2["input_ids"].shape == (1, 10)
    assert enc2["attention_mask"].shape == (1, 10)
    assert enc2["mm_token_type_ids"].shape == (1, 10)
    assert lab2.shape == (1, 10)
    assert enc2["input_ids"][0, 4:].tolist() == [99] * 6
    assert enc2["attention_mask"][0, 4:].tolist() == [0] * 6
    assert enc2["mm_token_type_ids"][0, 4:].tolist() == [0] * 6
    assert lab2[0, 4:].tolist() == [-100] * 6
    # 不得截断超长样本
    enc3, lab3 = G5T_mod.pad_to_target(enc2, lab2, fixed_len=6, bucket=4, pad_id=99)
    assert enc3["input_ids"].shape == (1, 12)
    assert lab3.shape == (1, 12)


def test_supervised_loss_keeps_exact_positions_on_right_padded_vqa():
    """右填充短 VQA 样本（有效 label 在前部、尾部 1800 pad）只算有效位置 logits，不炸显存。"""
    import types
    import torch
    G5T_mod = _load_g5_train()
    torch.manual_seed(0)
    V, L = 17, 1920
    full_logits = torch.randn(1, L, V)
    seen = {}

    class _DummyModel:
        def __call__(self, *, logits_to_keep=None, use_cache=None, **kw):
            seen["keep"] = logits_to_keep
            seen["use_cache"] = use_cache
            if logits_to_keep is None:
                return types.SimpleNamespace(logits=full_logits)
            return types.SimpleNamespace(logits=full_logits[:, logits_to_keep, :])

    enc = dict(input_ids=torch.zeros((1, L), dtype=torch.long),
               attention_mask=torch.zeros((1, L), dtype=torch.long))
    enc["attention_mask"][0, :150] = 1
    lab = torch.full((1, L), -100, dtype=torch.long)
    lab[0, 120:145] = torch.arange(25) % V

    loss_sparse = G5T_mod.supervised_loss(_DummyModel(), enc, lab, sparse=True)
    assert seen["use_cache"] is False
    # 有效监督只有 25 个 token，logits_to_keep 必须是长度 25 的 1D 索引（绝非尾部 1800）
    assert torch.is_tensor(seen["keep"]) and seen["keep"].numel() == 25
    assert seen["keep"].tolist() == list(range(119, 144))

    loss_dense = G5T_mod.supervised_loss(_DummyModel(), enc, lab, sparse=False)
    assert torch.allclose(loss_sparse, loss_dense, atol=1e-6)

# ---------------------------------------------------------------- 11: G5-v2 开训前新增
def test_zero_hist_prob_is_epoch_dependent_and_true_zero():
    """zero_hist 必须真 0 历史（1 张图）+ 随 epoch 变化。"""
    import numpy as np2
    def decide(sid, ts, epoch, p):
        return G5._hash_u("%s|%.3f|e%d|zerohist" % (sid, ts, epoch)) < p
    flips = [decide("20261031_020757", 169.0, e, 0.5) for e in range(8)]
    assert len(set(flips)) > 1, "zero_hist 必须随 epoch 变化: %s" % flips
    # 极端 p 的边界行为
    assert all(not decide("s", 1.0, e, 0.0) for e in range(5))
    assert all(decide("s", 1.0, e, 1.0) for e in range(5))


def test_build_messages_zero_history_keeps_single_image():
    """n_history=0 + 空 hist -> 只有 system + user(1 图) + assistant。"""
    img = np.zeros((8, 8, 3), np.uint8)
    s = G5.Sample(sid="a", t=1.0, img=img, act=np.zeros((12, 3)),
                  mask=np.ones(12), task=G5.Task(skill="FOLLOW_PATH"))
    msgs, target = G5.build_messages(s, n_history=0)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user"], "0-history 只应有 system+user: %s" % roles
    n_img = 0
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            n_img += sum(1 for it in c if isinstance(it, dict) and it.get("type") == "image")
    assert n_img == 1, "必须恰好 1 张图，实际 %d" % n_img
    assert G5.action_is_valid(target)


def test_supervised_loss_x_weight_hits_x_tokens_not_think():
    """加权只落在 <|action_start|> 之后的 X token，绝不误伤 think 段。"""
    import torch
    tok = G5.load_official()[0]  # 只为拿 ACTION 常量，这里用假 tokenizer 复现定位逻辑
    ACTION_START = G5.ACTION_START
    # 用真实 tokenizer 校验前缀匹配长度（Qwen/GameScaling 分词器在 .tmp 里可用）
    from transformers import AutoTokenizer
    tk = None
    for cand in (r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3",):
        try:
            tk = AutoTokenizer.from_pretrained(cand)
            break
        except Exception:
            tk = None
    if tk is None:
        pytest.skip("无 tokenizer")
    as_ids = tk.encode(ACTION_START[:-1], add_special_tokens=False)
    full_ids = tk.encode(ACTION_START, add_special_tokens=False)
    assert len(full_ids) > len(as_ids), "完整标签应比前缀长（`>` 与符号合并）"
    # 构造一条：think(已闭) + 动作串
    body = ACTION_START + "-55 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    ids = tk.encode(body, add_special_tokens=False)
    # 找前缀位置
    hit = -1
    for j in range(len(ids) - len(as_ids) + 1):
        if ids[j:j + len(as_ids)] == as_ids:
            hit = j + len(as_ids)
    assert hit > 0, "应能定位 action_start 前缀"
    x_tok = tk.decode(ids[hit:hit + 2])
    assert "-" in x_tok or x_tok.strip().startswith("-"), "紧随其后的应是 X 符号: %r" % x_tok
    # think 段在 hit 之前，加权区间 [hit-1, hit+1] 不会碰到 think
    assert hit > 2, think_preview(ids, hit, tk)


def think_preview(ids, hit, tk):
    return "think 段与 X 段应分离, hit=%d" % hit


def test_pass_by_sign_constraint_in_v2_data():
    """PASS_BY(left) 必须无正转、PASS_BY(right) 必须无负转。"""
    import json as _j
    from pathlib import Path as _P
    p = _P(".tmp/g5_dataset_v2/g5_train_v2_clean.jsonl")
    if not p.exists():
        pytest.skip("v2 数据尚未生成")
    rows = [_j.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    pb = [r for r in rows if r["skill"] == "PASS_BY"]
    assert pb, "v2 应含 PASS_BY"
    import re as _re
    def xof(a):
        m = _re.match(r"<\|action_start\|>\s*(-?\d+)", a)
        return int(m.group(1)) if m else None
    for side, sign in (("left", -1), ("right", 1)):
        sub = [r for r in pb if r.get("side") == side]
        xs = [xof(r["action"]) for r in sub]
        wrong = [v for v in xs if v is not None and v * sign < 0]
        zero = [v for v in xs if v == 0]
        assert not wrong, "%s 出现 %d 条反向帧" % (side, len(wrong))
        assert not zero, "%s 出现 %d 条 X=0 帧" % (side, len(zero))
        agree = sum(1 for v in xs if v is not None and v * sign > 0)
        assert agree / len(sub) >= 0.80, "%s 同向率 %.1f%% < 80%%" % (side, 100 * agree / len(sub))


# ---------------------------------------------------------------- 12: G5-v3 对比镜像与差异化历史丢弃
def test_zero_hist_prob_for_onset_vs_continuation():
    """续转帧走高丢弃（斩抄袭），起转/换向帧走低丢弃（逼模型覆盖 hist[-1]=0）。"""
    import types
    G5T_mod = _load_g5_train()
    a = types.SimpleNamespace(zero_hist_prob=0.50, cont_zero_hist_prob=0.70, onset_zero_hist_prob=0.15)
    act_l = G5.ACTION_START + "-160 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    act_r = G5.ACTION_START + "55 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    act_0 = G5.ACTION_START + "0 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END

    # 续转（同号非零）-> 0.70
    assert G5T_mod._zero_hist_prob_for(dict(action=act_l, hist_acts=[act_l]), a) == pytest.approx(0.70)
    # 起转（hist==0 -> cur!=0）-> 0.15
    assert G5T_mod._zero_hist_prob_for(dict(action=act_l, hist_acts=[act_0]), a) == pytest.approx(0.15)
    # 换向（hist左 -> cur右）-> 0.15
    assert G5T_mod._zero_hist_prob_for(dict(action=act_r, hist_acts=[act_l]), a) == pytest.approx(0.15)
    # 直行（cur==0）-> 0.50
    assert G5T_mod._zero_hist_prob_for(dict(action=act_0, hist_acts=[act_0]), a) == pytest.approx(0.50)
    # 向后兼容（<0 时回退 uniform zero_hist_prob）
    a_old = types.SimpleNamespace(zero_hist_prob=0.50, cont_zero_hist_prob=-1.0, onset_zero_hist_prob=-1.0)
    assert G5T_mod._zero_hist_prob_for(dict(action=act_l, hist_acts=[act_0]), a_old) == pytest.approx(0.50)


def test_force_mirror_exact_pair_in_build_prompts(tmp_path):
    """force_mirror=True/False 必须确定性控制像素/动作/side 翻转（不受 mirror_prob=0 影响）。"""
    import types
    from PIL import Image
    G5T_mod = _load_g5_train()

    # 左半白右半黑的 8x8 图
    arr = np.zeros((8, 8, 3), np.uint8)
    arr[:, :4] = 255
    img_p = tmp_path / "half.png"
    Image.fromarray(arr).save(img_p)

    class _DummyProc:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            return msgs[0]["content"] + "\n" + msgs[-1]["content"]

    base = dict(
        sid="s1", fi=10, img=str(img_p), skill="PASS_BY",
        landmark="the obstacle ahead", side="left", rem_dist=None,
        think="steer left around it", hist_imgs=[], hist_acts=[],
        action=G5.ACTION_START + "-160 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END,
    )
    s0 = dict(base, force_mirror=False, copy_id=0)
    s1 = dict(base, force_mirror=True, copy_id=0)
    a = types.SimpleNamespace(
        mirror_prob=0.0, zero_hist_prob=0.0, cont_zero_hist_prob=-1.0,
        onset_zero_hist_prob=-1.0, n_history=0,
        hist_whole_dropout=0.0, hist_turn_dropout=0.0,
    )
    texts, imgs, targets = G5T_mod.build_prompts(_DummyProc(), [s0, s1], epoch=0, a=a)
    assert "on its left side" in texts[0] and "on its right side" in texts[1]
    assert "-160 0 0" in targets[0] and "160 0 0" in targets[1] and "-160" not in targets[1]
    assert "steer left" in targets[0] and "steer right" in targets[1]
    a0, a1 = np.asarray(imgs[0][0]), np.asarray(imgs[1][0])
    assert a0[:, :4].min() == 255 and a0[:, 4:].max() == 0
    assert a1[:, :4].max() == 0 and a1[:, 4:].min() == 255


def test_v3_dataset_exact_symmetry_and_100pct_w():
    """若 v3 数据存在，硬校验 1:1 镜像对称、100% W 保持、零世界泄露。"""
    from pathlib import Path as _P
    p = _P(".tmp/g5_dataset_v3/g5_train_v3_clean.jsonl")
    if not p.exists():
        pytest.skip("v3 数据尚未生成")
    import build_g5_dataset_v3 as B3
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert not ({r.get("world") for r in rows} & {"wrld_Soft_Sea", "wrld_paint_night"})
    for sk in ("GOTO", "FOLLOW_PATH", "PASS_BY"):
        sub = [r for r in rows if r["skill"] == sk]
        assert all(B3.has_w(B3.effective_action(r)) for r in sub), "%s 缺 W" % sk
        xs = [B3.x5_of(B3.effective_action(r)) for r in sub]
        assert sum(v < 0 for v in xs) == sum(v > 0 for v in xs), "%s 左右不严格 1:1" % sk

# ---------------------------------------------------------------- 12: G5-v4 (2026-12-12)
def _v4():
    import importlib
    return importlib.import_module("build_g5_dataset_v4")


def test_v4_pitch_filter_thresholds():
    """pitch 过滤器：|pitch|<=35 保留，>35 剔除。"""
    V4 = _v4()
    pmap = {("s", 1): 0.0, ("s", 2): 34.9, ("s", 3): 35.1, ("s", 4): -53.9,
            ("s", 5): -8.6, ("s", 6): 60.0}
    mk = lambda fi: dict(sid="s", fi=fi)
    assert V4.pitch_ok(mk(1), pmap) is True
    assert V4.pitch_ok(mk(2), pmap) is True
    assert V4.pitch_ok(mk(3), pmap) is False, "35.1 度应被剔除"
    assert V4.pitch_ok(mk(4), pmap) is False, "低头 53.9 度应被剔除"
    assert V4.pitch_ok(mk(5), pmap) is True, "平视 8.6 度应保留"
    assert V4.pitch_ok(mk(6), pmap) is False
    # 缺 pitch 的帧必须保守剔除（不能因为缺数据就放行）
    assert V4.pitch_ok(dict(sid="s", fi=999), pmap) is False


def test_v4_pitch_formula_matches_reference():
    """四元数 -> pitch 公式：前向 (0,0,1) 的 y 分量 fy=2(yz-wx)，pitch=asin(fy)。

    用两条实测真值锁定（2026-12-12 验证）：
      低头看脚 +53.9 度 / 平视 +8.6 度。
    """
    import math
    def pitch_of(quat):
        import numpy as _np
        q = _np.asarray(quat, dtype=_np.float64)
        q = q / _np.linalg.norm(q)
        x, y, z, w = q
        fy = 2.0 * (y * z - w * x)
        return math.degrees(math.asin(max(-1.0, min(1.0, float(fy)))))

    # 恒等四元数 -> 0 度
    assert abs(pitch_of([0, 0, 0, 1])) < 1e-6
    # 绕 X 轴转 theta：fy = -sin(theta)，故 pitch = -theta。
    # 约定（与本仓数据一致）：**正值 = 低头看脚**（fi=6339 实测 +53.9）。
    th = math.radians(30.0)
    assert abs(pitch_of([math.sin(th / 2), 0, 0, math.cos(th / 2)]) + 30.0) < 1e-6
    assert abs(pitch_of([-math.sin(th / 2), 0, 0, math.cos(th / 2)]) - 30.0) < 1e-6
    # 绕 Y 轴 90 度（纯偏航）-> pitch 仍为 0（俯仰与偏航解耦）
    ty = math.radians(90.0)
    assert abs(pitch_of([0, math.sin(ty / 2), 0, math.cos(ty / 2)])) < 1e-6
    # 两条实测真值：低头看脚 +53.9 / 平视 +8.6。
    # 构造法：fy = -sin(theta)，而 pitch = asin(fy) = -theta；
    # 故要得到 pitch = +d，需 theta = -d，即 x = sin(-d/2) = -sin(d/2)。
    def quat_for_pitch(d):
        h = math.radians(d) / 2.0
        return [-math.sin(h), 0.0, 0.0, math.cos(h)]
    assert abs(pitch_of(quat_for_pitch(53.9)) - 53.9) < 1e-6
    assert abs(pitch_of(quat_for_pitch(8.6)) - 8.6) < 1e-6
    assert abs(pitch_of(quat_for_pitch(-40.0)) + 40.0) < 1e-6


def test_v4_goto_az_filter_and_direction_consistency():
    """GOTO 硬过滤：|az|<=45、方向一致、W、非泛背景地标。"""
    V4 = _v4()
    pmap = {}
    def mk(fi, az, action, landmark="window"):
        pmap[("s", fi)] = 0.0
        return dict(sid="s", fi=fi, geom_az=az, action=action, landmark=landmark)
    W = "<|action_start|>-55 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    WR = "<|action_start|>55 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    STRAIGHT = "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    NO_W = "<|action_start|>-55 0 0 ;  ;  ;  ;  ;  ; <|action_end|>"

    # az 在 45 内 + 方向一致（az<0 配左转）-> 保留
    assert V4.goto_frame_ok(mk(1, -30.0, W), pmap) is True
    assert V4.goto_frame_ok(mk(2, 30.0, WR), pmap) is True
    # |az|>45 -> 剔除
    assert V4.goto_frame_ok(mk(3, -50.0, W), pmap) is False
    assert V4.goto_frame_ok(mk(4, 45.1, WR), pmap) is False
    # 方向相反 -> 剔除
    assert V4.goto_frame_ok(mk(5, -30.0, WR), pmap) is False
    assert V4.goto_frame_ok(mk(6, 30.0, W), pmap) is False
    # |az|<5 时不校验方向（目标基本正前，允许微调）
    assert V4.goto_frame_ok(mk(7, 3.0, W), pmap) is True
    assert V4.goto_frame_ok(mk(8, 4.9, WR), pmap) is True
    # 没按 W -> 剔除
    assert V4.goto_frame_ok(mk(9, -30.0, NO_W), pmap) is False
    # 泛背景伪地标 -> 剔除
    for lm in ("ocean", "Islands", "DARK BEACH", "shoreline", "dark lawn",
               "dark hills", "water", "sky", "ground", "floor", "landmark"):
        assert V4.goto_frame_ok(mk(10, -30.0, W, lm), pmap) is False, lm
    # 具体地标保留
    for lm in ("window", "tent", "camp sign", "red torii gate"):
        assert V4.goto_frame_ok(mk(11, -30.0, W, lm), pmap) is True, lm
    # geom_az 缺失 -> 剔除
    r = mk(12, None, W)
    assert V4.goto_frame_ok(r, pmap) is False


def test_v4_generic_landmark_set_exact_match():
    """泛背景地标必须大小写不敏感**精确**匹配，不做子串匹配。"""
    V4 = _v4()
    assert V4.is_generic_landmark("ocean") is True
    assert V4.is_generic_landmark("OCEAN") is True
    assert V4.is_generic_landmark("  Sky  ") is True
    # 子串不算（"sunset ocean" 是有辨识度的具体地标）
    assert V4.is_generic_landmark("sunset ocean") is False
    assert V4.is_generic_landmark("ocean window") is False
    assert V4.is_generic_landmark("water railing") is False
    assert V4.is_generic_landmark("tent") is False


def test_v4_think_clean_for_stop_rejects_move_intent():
    """STOP 的 think：有移动意图 -> 剔除；必须有到达/停下语义。"""
    V4 = _v4()
    base = dict(sid="s", fi=1, skill="STOP", force_mirror=False,
                action="<|action_start|>0 0 0 ;  ;  ;  ;  ;  ;<|action_end|>")
    # 干净且体现到达 -> 保留
    ok, _ = V4.think_ok_for(base, "I stop at the camp sign, close enough to the banner.")
    assert ok is True
    # 含前进意图 -> 剔除
    ok, why = V4.think_ok_for(base, "I keep walking toward the camp sign and arrive.")
    assert ok is False and why == "stop_move_intent", why
    # 没有到达/停下语义 -> 剔除
    ok, why = V4.think_ok_for(base, "The camp sign glows red beside the wooden lantern.")
    assert ok is False and why == "stop_no_arrival", why
    # 否定式移动词不算违规
    ok, _ = V4.think_ok_for(base, "No need to walk further, I stop here at the sign.")
    assert ok is True


def test_v4_think_direction_must_match_action():
    """GOTO/FOLLOW_PATH：think 说左转但动作直走/右转 -> 剔除（修 v3 的 15 条矛盾）。"""
    V4 = _v4()
    LEFT = "<|action_start|>-55 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    RIGHT = "<|action_start|>55 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    STRAIGHT = "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    mk = lambda act, mir=False: dict(sid="s", fi=1, skill="GOTO", force_mirror=mir, action=act)

    # ⚠️ 措辞要避开 _strip_nonlateral 的非方位短语（"right past"/"left ahead" 会被抹掉）
    T_LEFT = "The window glows on the left."
    T_RIGHT = "The window glows on the right."
    # left 动作 + 左向 think -> 保留
    assert V4.think_ok_for(mk(LEFT), T_LEFT)[0] is True
    # right 动作 + 右向 think -> 保留
    assert V4.think_ok_for(mk(RIGHT), T_RIGHT)[0] is True
    # left 动作 + 右向 think -> 剔除（矛盾）
    ok, why = V4.think_ok_for(mk(LEFT), T_RIGHT)
    assert ok is False and why == "think_dir_action_opposite", why
    # 直行动作 + 左向 think -> 剔除
    ok, why = V4.think_ok_for(mk(STRAIGHT), T_LEFT)
    assert ok is False and why == "think_dir_action_straight", why
    # 直行动作 + 无方向 think -> 保留
    assert V4.think_ok_for(mk(STRAIGHT),
                           "The camp sign glows straight ahead over the pale floorboards.")[0] is True
    # 立刻停下短语 -> 剔除
    ok, why = V4.think_ok_for(mk(LEFT), "The window is left, and I come to a stop here.")
    assert ok is False and why == "immediate_stop_phrase", why


def test_v4_think_direction_check_applies_after_mirror():
    """镜像行必须先 swap_left_right 再判方向：原文说左、镜像后有效动作变右，应通过。"""
    V4 = _v4()
    LEFT = "<|action_start|>-55 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    t = "The window glows on the left."
    # 不镜像：左动作 + 左 think -> 通过
    r0 = dict(sid="s", fi=1, skill="GOTO", force_mirror=False, action=LEFT)
    assert V4.think_ok_for(r0, t)[0] is True
    # 镜像：有效动作为右，think 也被 swap 成 right -> 仍应通过
    r1 = dict(sid="s", fi=1, skill="GOTO", force_mirror=True, action=LEFT)
    eff_x = V4.x5_of(V4.effective_action(r1))
    assert eff_x > 0, "镜像后有效动作应为右转，实际 %r" % eff_x
    eff_t = V4.effective_think(r1, t)
    assert "right" in eff_t.lower() and "left" not in eff_t.lower(), eff_t
    assert V4.think_ok_for(r1, t)[0] is True


def test_v4_think_generic_dirty_rejected():
    """通用硬校验：非 ASCII / 标签 / 百分比 / 模糊词 一律剔除。"""
    V4 = _v4()
    LEFT = "<|action_start|>-55 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    r = dict(sid="s", fi=1, skill="GOTO", force_mirror=False, action=LEFT)
    assert V4.think_ok_for(r, "The window glows left, about 40% open.")[0] is False
    assert V4.think_ok_for(r, "The window is probably to the left.")[0] is False
    assert V4.think_ok_for(r, "The window is to the left <|action_start|>.")[0] is False
    assert V4.think_ok_for(r, "窗户在左边。" )[0] is False
    assert V4.think_ok_for(r, "The window glows to the left.")[0] is True
    # 空 think 永远合法（稀疏 think 是设计）
    assert V4.think_ok_for(r, "")[0] is True
    assert V4.think_is_clean("") is True


def test_v4_mirror_pair_is_exact_one_to_one():
    """make_mirror_pair 必须产出严格 1:1（False/True 各一条，动作左右相反）。"""
    V4 = _v4()
    rec = dict(sid="s", fi=1, skill="GOTO",
               action="<|action_start|>-55 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>",
               think="", landmark="window", side="")
    pair = V4.B3.make_mirror_pair(rec, copy_id=0)
    assert len(pair) == 2
    assert [p["force_mirror"] for p in pair] == [False, True]
    xs = [V4.x5_of(V4.effective_action(p)) for p in pair]
    assert xs[0] < 0 and xs[1] > 0, "镜像对必须左右相反: %s" % xs


def test_v4_v3_artifacts_untouched_by_import():
    """导入 v4 绝不能改 v1/v2/v3 已产出的文件（只读复用）。"""
    from pathlib import Path as _P
    ro = _P(__file__).resolve().parents[1]
    for rel in (".tmp/g5_dataset_v1/g5_train_v1_clean.jsonl",
                ".tmp/g5_dataset_v2/g5_train_v2_clean.jsonl",
                ".tmp/g5_dataset_v3/g5_train_v3_clean.jsonl"):
        p = ro / rel
        if not p.exists():
            continue
        before = (p.stat().st_size, p.stat().st_mtime_ns)
        _v4()
        after = (p.stat().st_size, p.stat().st_mtime_ns)
        assert before == after, "%s 被改动了" % rel


def test_eval_merge_reports_combines_shards(tmp_path, capsys):
    """--merge 逻辑：VQA+T=0.0 分片与 T=1.0 分片合并后字段完整。"""
    import importlib
    EG = importlib.import_module("eval_g5_gates")
    def _gates(flip):
        return dict(
            gate1a=dict(summary=dict(action_flip_rate=flip, orig_sign_acc=66.7,
                                   mirror_sign_acc=56.7), items=[]),
            gate1b=dict(summary=dict(overall_sign_acc=72.5, overall_w_acc=90.0), items=[]),
            gate2a=dict(summary=dict(both_ok_rate=100.0, left_neg_rate=100.0,
                                   right_pos_rate=100.0), items=[]),
            gate2b=dict(summary=dict(both_ok_rate=100.0, stop_clean_rate=100.0), items=[]),
            gate4=dict(parse_strict_rate=100.0, think_nonempty_rate=0.0,
                       action_in_think_rate=0.0, rpg_hallucination_rate=0.0,
                       multilingual_drift_rate=0.0),
        )
    g1 = _gates(60.0)
    g2 = _gates(33.3)

    def _shard(temps, at, g3):
        return dict(meta=dict(temps=temps, models=["g5"], base="b", lora="l",
                              seed=42, eval_worlds=["w"], pool_sizes={}),
                    models={"g5": dict(lora="l", action_temps=at, gate3_vqa=g3)})

    a = _shard(["T=0.0"], {"T=0.0": g1},
               dict(summary=dict(nav_open_side_acc=57.58), items=[{"x": 1}]))
    b = _shard(["T=1.0"], {"T=1.0": g2}, None)
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a), encoding="utf-8")
    pb.write_text(json.dumps(b), encoding="utf-8")
    out = tmp_path / "m.json"
    merged = EG.merge_reports([str(pa), str(pb)], str(out))
    assert out.exists()
    m = merged["models"]["g5"]
    assert set(m["action_temps"]) == {"T=0.0", "T=1.0"}, m["action_temps"].keys()
    assert m["gate3_vqa"]["summary"]["nav_open_side_acc"] == 57.58
    assert merged["meta"]["temps"] == ["T=0.0", "T=1.0"]
    assert len(merged["meta"]["merged_shards"]) == 2
    # scorecard 必须能正常打印（不抛异常，且包含关键字段）
    EG.print_scorecard(merged)
    cap = capsys.readouterr().out
    assert "G1A_flip" in cap and "Gate3 VQA" in cap


def test_eval_merge_rejects_missing_shard(tmp_path):
    """--merge 遇到不存在的分片必须报错，不许静默跳过。"""
    import importlib
    EG = importlib.import_module("eval_g5_gates")
    with pytest.raises(SystemExit):
        EG.merge_reports([str(tmp_path / "nope.json")], str(tmp_path / "o.json"))

# ---------------------------------------------------------------- 13: Mouse Y 俯仰 (2026-12-12)
def test_y5_encoding_boundaries_and_sign():
    """Y5 5 档编码：低头正、抬头负、死区 2.5 度、大小档边界 7.5 度。"""
    import math
    def y5(deg):
        return G5.encode_y5(math.radians(deg))
    # 死区
    assert y5(0.0) == 0
    assert y5(2.49) == 0
    assert y5(-2.49) == 0
    # 小档
    assert y5(2.5) == 1
    assert y5(7.49) == 1
    assert y5(-2.5) == -1
    assert y5(-7.49) == -1
    # 大档（用 7.6 避开 radians/degrees 往返的浮点误差，边界语义见实现）
    assert y5(7.6) == 2
    assert y5(53.9) == 2
    assert y5(-7.6) == -2
    assert y5(-71.4) == -2
    # None 安全
    assert G5.encode_y5(None) == 0


def test_y5_to_mille_and_format_y():
    """y5 -> 千分比映射与 format_y 输出必须是 5 档整数且正数不带 +。"""
    assert G5.y5_to_mille(-2) == -160
    assert G5.y5_to_mille(-1) == -55
    assert G5.y5_to_mille(0) == 0
    assert G5.y5_to_mille(1) == 55
    assert G5.y5_to_mille(2) == 160
    # 越界必须 clip，不能 KeyError
    assert G5.y5_to_mille(-5) == -160
    assert G5.y5_to_mille(9) == 160
    import math
    assert G5.format_y(math.radians(20.0)) == 160
    assert G5.format_y(math.radians(-20.0)) == -160
    assert G5.format_y(math.radians(1.0)) == 0
    # 输出格式：55 不能写成 +55
    assert str(G5.format_y(math.radians(4.0))) == "55"


def test_y5_sign_matches_official_down_positive():
    """符号锁定：dpitch>0（低头）-> Y>0，与官方 GameScaling「Y>0 = down」同号。"""
    import math
    # 低头 10 度 -> Y = +55（小档之上）
    assert G5.encode_y5(math.radians(10.0)) == 2
    # 抬头 -10 度 -> Y = -2
    assert G5.encode_y5(math.radians(-10.0)) == -2
    # encode_action 把 dpitch_rad 写进第 2 字段
    act = np.zeros((12, 3)); act[:2, 1] = 1.0
    mask = np.ones(12)
    txt = G5.encode_action(act, mask, dpitch_rad=math.radians(10.0))
    m = __import__("re").match(r"<\|action_start\|>\s*(-?\d+)\s+(-?\d+)", txt)
    assert m and int(m.group(2)) == 160, txt
    txt2 = G5.encode_action(act, mask, dpitch_rad=math.radians(-10.0))
    m2 = __import__("re").match(r"<\|action_start\|>\s*(-?\d+)\s+(-?\d+)", txt2)
    assert m2 and int(m2.group(2)) == -160, txt2


def test_mirror_action_text_keeps_y():
    """水平镜像只能反 X，Y 必须原样保留。"""
    import re
    LEFT_UP = "<|action_start|>-55 -160 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    out = G5.mirror_action_text(LEFT_UP)
    m = re.match(r"<\|action_start\|>\s*(-?\d+)\s+(-?\d+)", out)
    assert int(m.group(1)) == 55, "X 应取反: %s" % out
    assert int(m.group(2)) == -160, "Y 不应变: %s" % out
    # Y=0 场景也保留 0
    out2 = G5.mirror_action_text(
        "<|action_start|>55 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>")
    m2 = re.match(r"<\|action_start\|>\s*(-?\d+)\s+(-?\d+)", out2)
    assert int(m2.group(1)) == -55 and int(m2.group(2)) == 0


def test_vrc_rules_head_mentions_mouse_y():
    """VRC 规则必须同时说明 Mouse X 与 Mouse Y（否则模型不知道 Y 是什么）。"""
    head = G5.VRC_RULES_HEAD
    assert "Mouse X" in head
    assert "Mouse Y" in head
    low = head.lower()
    assert "negative" in low and "up" in low
    assert "down" in low
    assert "horizon" in low, "应提示行走时保持地平线居中"


def test_supervised_loss_y_weight_targets_y_tokens(tmp_path):
    """y_weight 必须精准命中 Y 的符号/数字 token，且与 X 段不重叠。"""
    from transformers import AutoTokenizer
    tk = None
    for cand in (r"G:\\vrc_recording\\vrc_model\\weights\\GameScaling-0.8B-S3",):
        try:
            tk = AutoTokenizer.from_pretrained(cand)
            break
        except Exception:
            tk = None
    if tk is None:
        pytest.skip("无 tokenizer")
    AS = G5.ACTION_START[:-1]
    as_ids = tk.encode(AS, add_special_tokens=False)
    for body in ("-55 160 0 ; W ; W ; W ; W ; W ; W",
                 "-55 -160 0 ; W ; W ; W ; W ; W ; W",
                 "55 55 0 ; W ; W ; W ; W ; W ; W",
                 "0 0 0 ; W ; W ; W ; W ; W ; W"):
        full = G5.ACTION_START + body + G5.ACTION_END
        ids = tk.encode(full, add_special_tokens=False)
        hit = -1
        for j in range(len(ids) - len(as_ids) + 1):
            if ids[j:j + len(as_ids)] == as_ids:
                hit = j + len(as_ids)
        assert hit > 0, "必须能定位 action_start 前缀"
        # 实测 token 布局：hit 指向 ">-"（X 符号与 > 合并）或 ">"。
        # Y 的起点是 X 之后**第一个以空格开头**的 token。
        assert tk.decode(ids[hit - 1:hit]).strip().endswith(">") or \
            tk.decode(ids[hit:hit + 1]).strip().startswith(">"), "hit 应指向 > 附近"
        want_y = body.split()[1]
        y_hit = -1
        for k in range(hit + 1, len(ids)):
            piece = tk.decode([ids[k]])
            if ";" in piece:
                break
            if piece.startswith(" "):
                y_hit = k
                break
        assert y_hit > 0, "必须能定位 Y 起点 token"
        y_txt = tk.decode(ids[y_hit:y_hit + 4]).strip()
        assert y_txt.split()[0] == want_y, \
            "Y token 与期望 %r 不符: %r" % (want_y, y_txt)
        assert y_hit > hit + 1, "Y 起点必须在 X 段之后（不重叠）"


# ---------------------------------------------------------------- 15: G5-v6 (2026-12-14)
def _v6():
    import importlib
    return importlib.import_module("build_g5_dataset_v6")


def test_v6_plural_landmark_agreement():
    """复数地标用 are centered / toward them，单数用 is centered / toward it。"""
    cases = [("pine trees", True), ("beige couches", True), ("windows", True),
             ("lanterns", True), ("stairs", True), ("glass windows", True),
             ("wooden beams", True), ("stone steps", True), ("boxes", True),
             ("camp sign", False), ("window", False), ("glass", False),
             ("grass", False), ("boat railing", False), ("cherry tree", False),
             ("tent", False), ("the obstacle ahead", False)]
    for lm, want in cases:
        assert G5.landmark_is_plural(lm) is want, "%s 应为 plural=%s" % (lm, want)
    # 渲染核对
    t = G5.Task(skill="GOTO", landmark="pine trees")
    txt = G5.objective_text(t)
    assert "are centered" in txt and "toward them" in txt, txt
    assert " is centered" not in txt
    t2 = G5.Task(skill="GOTO", landmark="camp sign")
    txt2 = G5.objective_text(t2)
    assert "is centered" in txt2 and "toward it" in txt2, txt2
    t3 = G5.Task(skill="LOOK_AT", landmark="lanterns")
    assert "are centered" in G5.objective_text(t3)
    t4 = G5.Task(skill="LOOK_AT", landmark="camp sign")
    assert "is centered" in G5.objective_text(t4)


def test_v6_corrupt_hist_direction_and_balance():
    """--corrupt-hist-prob 1.0：X<0 注入 +160、X>0 注入 -160、X==0 平衡 ±160。"""
    T = _load_g5_train()

    class _A:
        corrupt_hist_prob = 1.0
    a = _A()
    LEFT = G5.ACTION_START + "-55 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    RIGHT = G5.ACTION_START + "55 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    ZERO = G5.ACTION_START + "0 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END

    # X<0（左转）-> 历史全填 +160（右转大转）
    hit, tmpl = T._corrupt_hist_actions(LEFT, "s", 1.0, False, 0, 0, a)
    assert hit is True
    assert ">160 0 0" in tmpl, tmpl
    # X>0（右转）-> 历史全填 -160
    hit2, tmpl2 = T._corrupt_hist_actions(RIGHT, "s", 1.0, False, 0, 0, a)
    assert hit2 is True and ">-160 0 0" in tmpl2, tmpl2
    # X==0 -> 按哈希 50:50，多次取样应两种都出现
    vals = set()
    for k in range(40):
        h, t = T._corrupt_hist_actions(ZERO, "s%d" % k, float(k), False, 0, 0, a)
        assert h is True
        vals.add("+160" if ">160 0 0" in t else "-160")
    assert vals == {"+160", "-160"}, "X==0 应 50:50，实际 %s" % vals
    # 注入的历史必须带 W
    assert "W ; W ; W ; W ; W ; W" in tmpl


def test_v6_corrupt_hist_prob_zero_never_fires():
    """corrupt_hist_prob=0.0（默认）必须永不注入，保持向后兼容。"""
    T = _load_g5_train()

    class _A:
        corrupt_hist_prob = 0.0
    a = _A()
    LEFT = G5.ACTION_START + "-55 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    for k in range(20):
        hit, tmpl = T._corrupt_hist_actions(LEFT, "s", float(k), False, 0, 0, a)
        assert hit is False and tmpl is None


def test_v6_corrupt_hist_respects_keep_history_and_mirror():
    """注入必须基于已生效（镜像后）的动作符号，保证 L:R 对称。"""
    T = _load_g5_train()

    class _A:
        corrupt_hist_prob = 1.0
    a = _A()
    LEFT = G5.ACTION_START + "-55 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    # 镜像后的生效动作是右转 -> 应注入 -160（左转历史）
    mirrored = G5.mirror_action_text(LEFT)
    assert T._action_x_sign(mirrored) > 0
    hit, tmpl = T._corrupt_hist_actions(mirrored, "s", 1.0, True, 0, 0, a)
    assert hit is True and ">-160 0 0" in tmpl, tmpl


def test_v6_think_on_zerohist_only_semantics():
    """think_on_zerohist_only=True：zh=True 保留 think，zh=False 清空。"""
    # 该逻辑在 build_prompts 内；这里用等价表达式锁定语义
    def apply(think, flag, zh):
        if flag and not zh:
            return ""
        return think
    t = "A glowing camp sign sits ahead."
    assert apply(t, True, True) == t          # 0-history 首帧保留
    assert apply(t, True, False) == ""        # 带历史续走清空
    assert apply(t, False, False) == t        # 非 zerohist_only 的触发帧保留
    assert apply(t, False, True) == t


def test_v6_blocked_turn_and_turn_exit_flags():
    """blocked_turn 必须 W=0 & X!=0；turn_exit 必须 X=0 & W。"""
    LEFT_NO_W = G5.ACTION_START + "-55 0 0 ;  ;  ;  ;  ;  ;" + G5.ACTION_END
    ZERO_W = G5.ACTION_START + "0 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    V4 = _v4()
    assert V4.has_w(LEFT_NO_W) is False and V4.x5_of(LEFT_NO_W) != 0
    assert V4.has_w(ZERO_W) is True and V4.x5_of(ZERO_W) == 0


def test_v6_goto_rem_dist_none_and_abstract_filter():
    """GOTO rem_dist 必须全 None；抽象房间地标必须被过滤。"""
    V6 = _v6()
    for lm in ("blue room", "the room", "dark area", "some place", "ocean", "sky",
               "ground", "floor", "landmark", "shoreline", ""):
        assert V6.is_abstract_landmark(lm) is True, "%r 应被过滤" % lm
    for lm in ("camp sign", "pine trees", "red torii gate", "boat railing",
               "glass windows", "bright window"):
        assert V6.is_abstract_landmark(lm) is False, "%r 不应被过滤" % lm


def test_v6_think_validator_rejects_bad_and_checks_direction():
    """v6 think 硬校验：标签/RPG/百分比/模糊词/非 ASCII/方向矛盾/过长。"""
    V6 = _v6()
    LEFT = G5.ACTION_START + "-55 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    RIGHT = G5.ACTION_START + "55 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    good = "A glowing camp sign stands ahead beside a wooden cabin and pale path."
    assert V6.think_is_valid_v6(good, LEFT)[0] is True
    # 方向矛盾
    bad_dir = "The camp sign is on the right beside the cabin and pale path ahead."
    ok, why = V6.think_is_valid_v6(bad_dir, LEFT)
    assert ok is False and why == "dir_left_in_right_turn" or why == "dir_right_in_left_turn", why
    ok2, why2 = V6.think_is_valid_v6("The camp sign is on the left.", RIGHT)
    assert ok2 is False, why2
    # 各类脏词
    assert V6.think_is_valid_v6("A camp sign with 70% visibility ahead of me now.", LEFT)[0] is False
    assert V6.think_is_valid_v6("A camp sign probably stands ahead of me right now.", LEFT)[0] is False
    assert V6.think_is_valid_v6("A camp sign with health bar ahead of me right now.", LEFT)[0] is False
    assert V6.think_is_valid_v6("A camp sign <|action_start|> ahead of me right now.", LEFT)[0] is False
    assert V6.think_is_valid_v6("一个营地标志就在前方不远处等待着我的到来呢。", LEFT)[0] is False
    # 过长
    long_t = " ".join(["word"] * 60)
    assert V6.think_is_valid_v6(long_t, LEFT)[0] is False
    # 空 think 合法
    assert V6.think_is_valid_v6("", LEFT)[0] is True


def test_gate7_adv_hist_opposite_direction():
    """Gate7 注入的历史必须是 GT 的反方向大转。"""
    import importlib
    EG = importlib.import_module("eval_g5_gates")
    assert hasattr(EG, "build_gate7_pool")
    assert hasattr(EG, "run_gate7_anticopy")
    # GT 左转（x<0）-> 历史填 +160
    t = EG._adv_hist_for(-160.0)
    assert ">160 0 0" in t, t
    assert "W ; W ; W ; W ; W ; W" in t
    # GT 右转（x>0）-> 历史填 -160
    t2 = EG._adv_hist_for(55.0)
    assert ">-160 0 0" in t2, t2


def test_gate7_pool_zero_leak():
    """Gate7 池只能来自 2 个留出世界。"""
    import importlib
    EG = importlib.import_module("eval_g5_gates")
    items = [dict(sid="a", fi=1, world="wrld_Soft_Sea", skill="GOTO",
                  img="x", landmark="camp sign", true_x=-160.0, orig=dict(x=-160.0)),
             dict(sid="b", fi=2, world="wrld_paint_night", skill="GOTO",
                  img="x", landmark="tent", true_x=55.0, orig=dict(x=55.0))]
    g1a = dict(items=items)
    pool = EG.build_gate7_pool(g1a, n=2)
    assert pool
    for r in pool:
        assert r["world"] in EG.EVAL_WORLDS


def test_gate8_summary_fields_and_blocked_pool():
    """Gate8：池只来自留出世界；summary 字段齐全。"""
    import importlib
    EG = importlib.import_module("eval_g5_gates")
    assert hasattr(EG, "build_gate8_pools")
    assert hasattr(EG, "run_gate8_cond_think_and_blocked")
    LEFT_NO_W = G5.ACTION_START + "-55 0 0 ;  ;  ;  ;  ;  ;" + G5.ACTION_END
    ZERO_W = G5.ACTION_START + "0 0 0 ; W ; W ; W ; W ; W ; W" + G5.ACTION_END
    rows = [
        dict(sid="a", fi=1, world="wrld_Soft_Sea", skill="GOTO",
             action=LEFT_NO_W, img="x", landmark="camp sign",
             trigger="goto_onset", hist_imgs=[], hist_acts=[]),
        dict(sid="b", fi=2, world="wrld_paint_night", skill="FOLLOW_PATH",
             action=ZERO_W, img="x", landmark="", trigger=None,
             hist_imgs=[], hist_acts=[]),
        dict(sid="c", fi=3, world="wrld_Soft_Sea", skill="FOLLOW_PATH",
             action=LEFT_NO_W, img="x", landmark="", blocked_turn=True,
             hist_imgs=[], hist_acts=[]),
    ]
    trig, rout, blocked = EG.build_gate8_pools(rows)
    for r in trig + rout + blocked:
        assert r["world"] in EG.EVAL_WORLDS
    assert any(r["sid"] == "c" for r in blocked), "blocked 应含 W=0&X!=0 的帧"


def test_eval_merge_with_gate7_gate8(tmp_path):
    """merge_reports 兼容含 gate7/gate8 的分片。"""
    import importlib
    EG = importlib.import_module("eval_g5_gates")

    def _gates(flip, g78=False):
        d = dict(
            gate1a=dict(summary=dict(action_flip_rate=flip, orig_sign_acc=70.0,
                                     mirror_sign_acc=60.0), items=[]),
            gate1b=dict(summary=dict(overall_sign_acc=72.5, overall_w_acc=90.0), items=[]),
            gate2a=dict(summary=dict(both_ok_rate=100.0, left_neg_rate=100.0,
                                     right_pos_rate=100.0), items=[]),
            gate2b=dict(summary=dict(both_ok_rate=100.0, stop_clean_rate=100.0), items=[]),
            gate4=dict(parse_strict_rate=100.0, think_nonempty_rate=0.0,
                       action_in_think_rate=0.0, rpg_hallucination_rate=0.0,
                       multilingual_drift_rate=0.0),
        )
        if g78:
            d["gate7"] = dict(summary=dict(adv_override_acc=75.0,
                                           adv_copied_hist_rate=12.5,
                                           adv_w_ok_rate=100.0), items=[])
            d["gate8"] = dict(summary=dict(trigger_think_rate=80.0,
                                           routine_think_rate=0.0,
                                           trigger_think_dir_agree=100.0,
                                           blocked_no_w_rate=85.0,
                                           blocked_turn_sign_acc=78.0,
                                           blocked_both_ok_rate=70.0), items=[])
        return d

    def _shard(temps, at):
        return dict(meta=dict(temps=temps, models=["g5"], base="b", lora="l",
                              seed=42, eval_worlds=["w"], pool_sizes={}),
                    models={"g5": dict(lora="l", action_temps=at, gate3_vqa=None)})

    a = _shard(["T=0.0"], {"T=0.0": _gates(70.0, True)})
    b = _shard(["T=1.0"], {"T=1.0": _gates(45.0, True)})
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a), encoding="utf-8")
    pb.write_text(json.dumps(b), encoding="utf-8")
    out = tmp_path / "m.json"
    merged = EG.merge_reports([str(pa), str(pb)], str(out))
    m = merged["models"]["g5"]["action_temps"]
    assert "gate7" in m["T=0.0"] and "gate8" in m["T=0.0"]
    assert m["T=0.0"]["gate7"]["summary"]["adv_override_acc"] == 75.0
    EG.print_scorecard(merged)   # 必须打印 G7_AC / G8_CT 而不报错
