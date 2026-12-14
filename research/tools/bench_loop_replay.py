"""Closed loop replay with correct multi-turn structure (2026-11-26)."""
import sys, json, time
from pathlib import Path
_ROOT = Path(r"H:\AI\neko-music\vrc\pc-vr\n.e.k.o_plugin_vrc_body")
sys.path.insert(0, str(_ROOT / "research" / "tools"))


def main():
    from closed_loop_llama import LlamaPolicy, ClosedLoop
    from vla_llm_board import IntentBoard
    from loop_metrics import MetricsRecorder
    from sft_corpus import attach_pitch_delta, attach_history, attach_intent, build_messages
    import train_policy_lora as T
    import numpy as np
    import action_text as AT

    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
    samples = T.build_index(ds, None)
    attach_pitch_delta(samples)
    attach_history(samples, 5)
    attach_intent(samples)

    board = IntentBoard(fallback="STRAIGHT")
    board.put("STRAIGHT", ttl=99999)
    pol = LlamaPolicy(port=18100, n_predict=45)
    met = MetricsRecorder()
    loop = ClosedLoop(board_read=board.get, policy=pol, metrics=met)

    N = 8
    print("RESULT === replay %d samples ===" % N, flush=True)
    for k in range(N):
        msgs, tgt = build_messages(samples[k], n_history=5)
        r = loop.step(msgs)
        print("RESULT  #%-2d vla_x=%+d applied=%+d turn=%+6.1f vz=%.2f nW=%.1f %5.0fms" % (
            k, r.get("vla_x", 0), r.get("applied_x", 0), r.get("turn_deg", 0),
            r.get("vz", 0), r.get("n_forward", 0), r.get("dt", 0)*1000), flush=True)
        print("RESULT       gen=%r" % r.get("raw", "")[:45], flush=True)
        print("RESULT       tgt=%r" % tgt[:45], flush=True)

    print()
    print("RESULT === summary ===")
    for k2, v in loop.summary().items():
        print("RESULT   %-18s = %s" % (k2, v))
    print("RESULT   calls            = %d" % pol.calls)
    print("RESULT   errors           = %d" % pol.errors)
    print("RESULT   timings          = %s" % json.dumps(pol.last_timings)[:150])


if __name__ == "__main__":
    main()