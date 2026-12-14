# -*- coding: utf-8 -*-
"""omega sign consistency audit (2026-11-20)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v9wp")
    ap.add_argument("--out", default=r".venv_xpu\runs\omega_sign_audit")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from probe_s1_baselines import numeric7
    import policy_executor as E

    ds = Path(a.dataset)
    samples = T.build_index(ds, None)
    num = np.array([numeric7(s) for s in samples], dtype=np.float32)
    act = np.stack([s["act"] for s in samples]).astype(np.float32)
    dx, dz, w0 = num[:, 0], num[:, 1], act[:, 0, 2]

    print("=" * 72)
    print("(1) label semantics: where is the goal => sign of omega")
    print("=" * 72)
    for lo, hi, lab in ((-99.0, -2.0, "goal far left dx<-2"), (-2.0, -0.5, "goal left"),
                        (-0.5, 0.5, "goal ahead"), (0.5, 2.0, "goal right"),
                        (2.0, 99.0, "goal far right dx>2")):
        m = (dx > lo) & (dx <= hi) & (dz > 0.3)
        if int(m.sum()) < 20:
            continue
        print("  %-20s n=%5d  omega mean=%+.3f  neg=%.2f  pos=%.2f"
              % (lab, int(m.sum()), w0[m].mean(), (w0[m] < 0).mean(), (w0[m] > 0).mean()))
    c = float(np.corrcoef(w0, dx)[0, 1])
    left_mean = float(w0[dx < -2].mean())
    LABEL_LEFT_POSITIVE = bool(left_mean > 0)
    print()
    print("  corr(omega, wp_dx) = %+.4f" % c)
    print("  => when goal is on the left, omega mean = %+.3f" % left_mean)
    print("  => LABEL: omega positive == %s turn" % ("LEFT" if LABEL_LEFT_POSITIVE else "RIGHT"))

    print()
    print("=" * 72)
    print("(2) executor conversion omega -> delta_deg")
    print("=" * 72)
    w_max = 1.57
    for w in (1.0, -1.0):
        turn = E.omega_to_turn(w, w_max)
        deg = E.omega_to_delta_deg(w, w_max, 100)
        print("  omega=%+.1f -> omega_to_turn=%+.4f  delta_deg=%+.4f" % (w, turn, deg))
    d_pos = float(E.omega_to_delta_deg(1.0, w_max, 100))
    print("  => omega>0 gives delta_deg %s" % ("NEGATIVE" if d_pos < 0 else "POSITIVE"))

    print()
    print("=" * 72)
    print("(3) consistency verdict")
    print("=" * 72)
    # service convention: delta_deg > 0 == LEFT turn (per deploy config)
    service_turns_left = (d_pos > 0)
    consistent = bool(LABEL_LEFT_POSITIVE == service_turns_left)
    print("  label    : omega positive == %s" % ("LEFT" if LABEL_LEFT_POSITIVE else "RIGHT"))
    print("  executor : omega positive -> delta_deg %s" % ("positive" if d_pos > 0 else "negative"))
    print("  service  : delta_deg positive == LEFT (per deploy config)")
    print("  => omega positive reaches service as %s turn" % ("LEFT" if service_turns_left else "RIGHT"))
    print()
    if consistent:
        print("  >>> CONSISTENT: label / input / executor / service all agree")
    else:
        print("  >>> INCONSISTENT: execution direction is opposite to the label")

    res = dict(label_left_positive=LABEL_LEFT_POSITIVE,
               corr_omega_wpdx=c,
               left_goal_mean_omega=left_mean,
               omega_to_turn_pos=float(E.omega_to_turn(1.0, w_max)),
               omega_to_delta_deg_pos=d_pos,
               service_turns_left=service_turns_left,
               consistent=consistent)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "audit.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print()
    print("[done] %s" % (Path(a.out) / "audit.json"))


if __name__ == "__main__":
    main()