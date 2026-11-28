# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a tiny MiniMax-H3 bundle with RANDOM weights and few layers, for runtime bring-up.

Same plans/sections/runtime.json as ``trtmc minimax_h3 build`` but the text encoder, AdaLN
precompute, DiT and VAE decoder are built with ``--layers`` blocks and random weights, so the
whole C++ runtime (tokenizer -> text encoder -> AdaLN -> 50 denoising steps -> tile-parallel VAE)
runs on small GPUs. Output is noise; it validates plumbing, collectives and timing only.

    python make_tiny_bundle.py OUT.bundle --tokenizer tokenizer.json --layers 2 --cp 2
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

import ml_dtypes
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [REPO, os.path.join(REPO, "core", "builder")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--tokenizer", required=True, help="a byte-level BPE tokenizer.json")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--cp", type=int, default=2)
    ap.add_argument("--workspace-gb", type=int, default=8)
    args = ap.parse_args()

    from families.minimax_h3 import adaln_builder, dit_builder as db, text_encoder_builder as te, vae_builder as vb
    from families.minimax_h3.config import SOL_ENGINE_1344X768_124F as P
    from families.minimax_h3.tests.test_context_parallel import _vae_weights
    from families.minimax_h3.tests.test_trt_builders import _weights
    from tensorrt_model_connect.bundle_writer import BundleWriter

    te.NUM_LAYERS = args.layers
    vb.LAYERS = args.layers
    prof = replace(P, num_layers=args.layers, context_parallel_size=args.cp)
    ws = args.workspace_gb << 30
    rng = np.random.default_rng(5)

    def w(*shape, scale=0.02):
        return rng.normal(0.0, scale, shape).astype(ml_dtypes.bfloat16)

    H, HD = te.HIDDEN_SIZE, te.HEAD_DIM
    text = {"model.language_model.embed_tokens.weight": w(te.VOCAB_SIZE, H)}
    for i in range(args.layers):
        p = f"model.language_model.layers.{i}"
        text[f"{p}.input_layernorm.weight"] = np.ones(H, np.float32)
        text[f"{p}.post_attention_layernorm.weight"] = np.ones(H, np.float32)
        text[f"{p}.self_attn.q_proj.weight"] = w(te.NUM_HEADS * HD, H)
        text[f"{p}.self_attn.k_proj.weight"] = w(te.NUM_KV_HEADS * HD, H)
        text[f"{p}.self_attn.v_proj.weight"] = w(te.NUM_KV_HEADS * HD, H)
        text[f"{p}.self_attn.o_proj.weight"] = w(H, te.NUM_HEADS * HD)
        text[f"{p}.self_attn.q_norm.weight"] = np.ones(HD, np.float32)
        text[f"{p}.self_attn.k_norm.weight"] = np.ones(HD, np.float32)
        text[f"{p}.mlp.gate_proj.weight"] = w(te.INTERMEDIATE_SIZE, H)
        text[f"{p}.mlp.up_proj.weight"] = w(te.INTERMEDIATE_SIZE, H)
        text[f"{p}.mlp.down_proj.weight"] = w(H, te.INTERMEDIATE_SIZE)
    assert set(text) == set(te.checkpoint_keys()), "text-encoder key mismatch"

    dit_all = _weights(prof)
    adaln_keys, dit_keys = set(adaln_builder.checkpoint_keys(prof)), set(db.checkpoint_keys(prof))
    print("building text encoder", flush=True)
    text_plan = te.build_text_encoder_engine(text, sequence_length=prof.text_rows, workspace_bytes=ws)
    print("building adaln", flush=True)
    adaln_plan = adaln_builder.build_adaln_precompute_engine(
        {k: v for k, v in dit_all.items() if k in adaln_keys}, prof, workspace_bytes=ws)
    print(f"building denoiser cp={args.cp}", flush=True)
    dit_plan = db.build_dit_engine({k: v for k, v in dit_all.items() if k in dit_keys}, prof, workspace_bytes=ws)
    print("building vae", flush=True)
    vae_plan = vb.build_vae_tile_decoder_engine(_vae_weights(vb, args.layers), workspace_bytes=ws, cp_size=args.cp)

    writer = BundleWriter(args.out)
    writer.set_header(family="minimax_h3", task="image_generation", backend="trt_rtx")
    writer.add_bytes("text_encoder.plan", text_plan)
    writer.add_bytes("adaln.plan", adaln_plan)
    writer.add_bytes("denoiser.plan", dit_plan)
    writer.add_bytes("vae.plan", vae_plan)
    with open(args.tokenizer, "rb") as f:
        writer.add_bytes("tokenizer.json", f.read())
    writer.add_json("runtime.json", {
        "height": 768, "width": 1344, "num_frames": 124, "fps": 24, "num_inference_steps": 50, "seed": 0,
        "first_block_cache": False, "denoiser_cache_mode": "monolithic", "first_block_cache_threshold": 0.025,
        "text_rows": prof.text_rows, "text_rows_min": prof.min_text_rows, "text_rows_opt": prof.opt_text_rows,
        "text_rows_max": prof.text_rows, "audio_rows": prof.audio_rows, "video_rows": prof.video_rows,
        "padded_sequence_length": prof.padded_sequence_length, "max_timestep_count": prof.max_timestep_count,
        "context_parallel_size": prof.context_parallel_size, "vae_tile_batch": 28,
        "vae_cp_size": prof.context_parallel_size, "vae_tile_size": 256, "vae_tile_overlap": 64,
    })
    writer.finish()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
