# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from tensorrt_model_connect.bundle_writer import BundleWriter

writer = BundleWriter(sys.argv[1])
writer.set_header(family="cosmos3", task="text_to_video", backend="trt")
for section in ("denoiser.plan", "vae.plan", "vae.first_frame.plan"):
    writer.add_bytes(section, b"fixture")
writer.add_json("runtime.json", {
    "negative_prompt": "blurry, distorted", "num_inference_steps": 35, "guidance_scale": 6.0,
    "flow_shift": 10.0, "seed": 42, "video_height": 720, "video_width": 1280,
    "video_num_frames": 189, "frame_rate": 24, "text_seq_len": 4096, "context_parallel_size": 1,
})
writer.add_json("tokenizer_config.json", {})
writer.add_json("tokenizer.json", {
    "model": {"type": "BPE", "merges": [], "vocab": {"a": 0}},
    "added_tokens": [{"content": token, "id": index, "special": True}
                     for token, index in (("<|im_start|>", 151644), ("<|im_end|>", 151645),
                                          ("<|vision_start|>", 151652))],
})
writer.finish()
