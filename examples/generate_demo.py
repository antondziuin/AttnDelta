#!/usr/bin/env python3
"""
Turnkey text-generation demo for AttnDelta-125M.

Loads a pickle-free BF16 `safetensors` checkpoint from Hugging Face
(`AntonDziuin/AttnDelta-125M` by default, or a local directory via `--checkpoint-dir`),
encodes a prompt with the exact GPT-2 BPE tokenizer used during training (`tiktoken`),
and generates tokens via `AttnDeltaModel.generate()` using the hybrid KDA + KV cache.

Example:
    python examples/generate_demo.py --prompt "In mathematics, a prime number is" --max-new-tokens 64
    python examples/generate_demo.py --do-sample --temperature 0.8 --top-p 0.9 --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import torch
from safetensors.torch import load_model

from attndelta import AttnDeltaConfig, AttnDeltaModel


def resolve_checkpoint_files(
    repo_id: str,
    arm_subpath: str,
    checkpoint_dir: Path | None,
) -> Tuple[Path, Path]:
    if checkpoint_dir is not None:
        return checkpoint_dir / "config.json", checkpoint_dir / "model.safetensors"

    from huggingface_hub import hf_hub_download

    prefix = f"{arm_subpath.strip('/')}/" if arm_subpath.strip("/") else ""
    cfg_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{prefix}config.json"))
    wt_path = Path(hf_hub_download(repo_id=repo_id, filename=f"{prefix}model.safetensors"))
    return cfg_path, wt_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text with AttnDelta-125M")
    p.add_argument("--repo-id", type=str, default="AntonDziuin/AttnDelta-125M")
    p.add_argument(
        "--arm-subpath",
        type=str,
        default="",
        help="Optional HF checkpoint subfolder (e.g. checkpoints/static4hc_kda_seed42); empty loads root flagship seed43",
    )
    p.add_argument("--checkpoint-dir", type=Path, default=None, help="Optional local folder with config.json + model.safetensors")
    p.add_argument("--prompt", type=str, default="In physics, the conservation of energy states that")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--do-sample", action="store_true", help="Enable stochastic sampling instead of greedy decoding")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import tiktoken

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cfg_path, wt_path = resolve_checkpoint_files(args.repo_id, args.arm_subpath, args.checkpoint_dir)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = AttnDeltaConfig.from_dict(json.load(f))

    model = AttnDeltaModel(cfg).to(dtype=dtype, device=device).eval()
    load_model(model, str(wt_path), strict=True, device=str(device))

    enc = tiktoken.get_encoding("gpt2")
    prompt_ids = enc.encode_ordinary(args.prompt)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    out_ids = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        do_sample=args.do_sample,
        eos_token_id=enc.eot_token,
        generator=gen,
    )
    # Clamp any padded vocab IDs (>=50257) before GPT-2 BPE decode
    valid_ids = [t for t in out_ids[0].tolist() if t < enc.n_vocab]
    print(f"[AttnDelta-125M | device={device} | dtype={dtype} | prompt_toks={len(prompt_ids)} | new_toks={out_ids.size(1) - len(prompt_ids)}]")
    print("-" * 72)
    print(enc.decode(valid_ids))
    print("-" * 72)


if __name__ == "__main__":
    main()
