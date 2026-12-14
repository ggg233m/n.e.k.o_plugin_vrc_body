# -*- coding: utf-8 -*-
r"""将 G5 LoRA 权重合并并导出为 inferzero / llama.cpp 可用的 GGUF 套装。

默认产出（对应 G5-v5，不触碰任何 G4 文件）：
  tools/llama.cpp/merged_g5v5/
  tools/llama.cpp/gguf/g5v5-f16.gguf
  tools/llama.cpp/gguf/g5v5-pure-q4k.gguf     (--pure Q4_K，A770 inferzero 主力)
  tools/llama.cpp/gguf/g5v5-q4k-outq8.gguf    (--pure --token-embedding-type q8_0 Q4_K)
  tools/llama.cpp/gguf/g5v5-q8_0.gguf         (--pure Q8_0，高保真对照)
  tools/llama.cpp/gguf/g5v5-mmproj-q8.gguf    (--mmproj --outtype q8_0)
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_DEFAULT = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"
LORA_DEFAULT = ROOT / ".venv_xpu" / "runs" / "g5_v5" / "lora_ep1"
LLAMA_ROOT = ROOT / "tools" / "llama.cpp"
LLAMA_SRC = LLAMA_ROOT / "src" / "llama.cpp-b12728"
CONVERT_PY = LLAMA_ROOT / "convert_hf_to_gguf.py"
QUANT_EXE = LLAMA_ROOT / "b12927-sycl" / "llama-quantize.exe"
GGUF_DIR = LLAMA_ROOT / "gguf"

COPY_META_FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "video_preprocessor_config.json",
)

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
    13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 30: "BF16",
}
GGUF_SCALAR_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def inspect_gguf_tensors(path: Path) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """纯 stdlib 快速读取 GGUF 头部张量类型分布（<50ms）。"""
    def _skip(f, t: int):
        if t == 8:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et in GGUF_SCALAR_SZ:
                f.seek(GGUF_SCALAR_SZ[et] * n, 1)
            else:
                for _ in range(n):
                    _skip(f, et)
        else:
            f.seek(GGUF_SCALAR_SZ[t], 1)

    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"非合法 GGUF 文件: {path}")
        _ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        for _ in range(nkv):
            kl = struct.unpack("<Q", f.read(8))[0]
            f.seek(kl, 1)
            vt = struct.unpack("<I", f.read(4))[0]
            _skip(f, vt)
        counts: Counter[str] = Counter()
        special: list[tuple[str, str]] = []
        for _ in range(nt):
            nl = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nl).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            f.seek(8 * nd, 1)
            tt, _off = struct.unpack("<IQ", f.read(12))
            tn = GGML_TYPES.get(tt, str(tt))
            counts[tn] += 1
            if "embd" in name or "output" in name:
                special.append((name, tn))
    return dict(counts), special


def merge_lora(base_dir: Path, lora_dir: Path, out_dir: Path) -> None:
    """在 CPU float32 精度合并 LoRA 再转 bfloat16 落盘，零量化/bf16 累加误差。"""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    print(f"[merge] base={base_dir}", flush=True)
    print(f"[merge] lora={lora_dir}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForImageTextToText.from_pretrained(
        str(base_dir), dtype=torch.float32, low_cpu_mem_usage=True
    )
    peft_model = PeftModel.from_pretrained(model, str(lora_dir), is_trainable=False)
    merged = peft_model.merge_and_unload()
    merged = merged.to(dtype=torch.bfloat16)
    merged.save_pretrained(str(out_dir), safe_serialization=True)

    for fname in COPY_META_FILES:
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    print(f"[merge] done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None, tag: str = "") -> None:
    t0 = time.time()
    print(f"[{tag}] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)
    print(f"[{tag}] ok in {time.time() - t0:.1f}s", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_DEFAULT)
    ap.add_argument("--lora", default=str(LORA_DEFAULT))
    ap.add_argument("--name", default="g5v5", help="输出前缀（如 g5v5）")
    ap.add_argument("--merged-dir", default="")
    ap.add_argument("--gguf-dir", default=str(GGUF_DIR))
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--skip-mmproj", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)

    base_dir = Path(a.base)
    lora_dir = Path(a.lora)
    merged_dir = Path(a.merged_dir) if a.merged_dir else (LLAMA_ROOT / f"merged_{a.name}")
    gguf_dir = Path(a.gguf_dir)
    gguf_dir.mkdir(parents=True, exist_ok=True)

    if not a.skip_merge:
        if not lora_dir.exists():
            raise SystemExit(f"LoRA 目录不存在: {lora_dir}")
        merge_lora(base_dir, lora_dir, merged_dir)
    elif not (merged_dir / "model.safetensors").exists():
        raise SystemExit(f"--skip-merge 但未找到合并权重: {merged_dir}")

    env = dict(os.environ)
    pp = [str(LLAMA_SRC), str(LLAMA_SRC / "gguf-py")]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)

    f16_path = gguf_dir / f"{a.name}-f16.gguf"
    mmproj_q8_path = gguf_dir / f"{a.name}-mmproj-q8.gguf"
    pure_q4k_path = gguf_dir / f"{a.name}-pure-q4k.gguf"
    q4k_outq8_path = gguf_dir / f"{a.name}-q4k-outq8.gguf"
    q8_path = gguf_dir / f"{a.name}-q8_0.gguf"

    # 1. HF -> F16 GGUF (LLM)
    run_cmd([
        sys.executable, str(CONVERT_PY),
        "--outfile", str(f16_path),
        "--outtype", "f16",
        str(merged_dir),
    ], env=env, tag="convert-llm-f16")

    # 2. HF -> Q8_0 mmproj GGUF
    if not a.skip_mmproj:
        run_cmd([
            sys.executable, str(CONVERT_PY),
            "--mmproj",
            "--outfile", str(mmproj_q8_path),
            "--outtype", "q8_0",
            str(merged_dir),
        ], env=env, tag="convert-mmproj-q8")

    # 3. Quantize variants matching verified A770 inferzero recipes
    if not QUANT_EXE.exists():
        raise SystemExit(f"llama-quantize.exe 不存在: {QUANT_EXE}")

    run_cmd([
        str(QUANT_EXE), "--pure",
        str(f16_path), str(pure_q4k_path), "Q4_K", str(a.threads),
    ], tag="quant-pure-q4k")

    run_cmd([
        str(QUANT_EXE), "--pure", "--token-embedding-type", "q8_0",
        str(f16_path), str(q4k_outq8_path), "Q4_K", str(a.threads),
    ], tag="quant-q4k-outq8")

    run_cmd([
        str(QUANT_EXE), "--pure",
        str(f16_path), str(q8_path), "Q8_0", str(a.threads),
    ], tag="quant-q8_0")

    print("\n=== GGUF Export Summary ===", flush=True)
    for p in (f16_path, pure_q4k_path, q4k_outq8_path, q8_path, mmproj_q8_path):
        if p.exists():
            counts, spec = inspect_gguf_tensors(p)
            mb = p.stat().st_size / (1024 * 1024)
            print(f"  {p.name:28s}  {mb:7.1f} MB  types={counts}  emb={spec[:3]}", flush=True)


if __name__ == "__main__":
    main()
