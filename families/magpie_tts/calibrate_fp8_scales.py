# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for MagpieTTS.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.magpie_tts.calibrate_fp8_scales fetch --out sentences.txt
    python -m families.magpie_tts.calibrate_fp8_scales calibrate \
        --model-dir <directory with the .nemo checkpoint> --sentences sentences.txt

``fetch`` writes LibriSpeech validation transcripts (one sentence per line). ``calibrate``
builds the fp32 encoder and decoder with one extra output per projection (the maximum
absolute value of that projection's input), synthesizes the sentences with the same loop as
the native runtime (classifier-free guidance, attention prior, greedy codes), and stores
``max(abs(input)) / 448`` per projection under the model-config key (see
``quantization.scale_key``). The NeMo checkpoint has no HuggingFace or ModelOpt reference
model here, so the engines themselves are the reference. ``calibrate`` needs a GPU and NeMo's
IPA tokenizer (the same dependency as the bundle build).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projection_names, scale_key

_DATASET = "openslr/librispeech_asr"
# Dataset revision the committed scales were calibrated with.
_DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
_SPLITS = {"clean": "clean/validation/0000.parquet", "other": "other/validation/0000.parquet"}

BOS_TOKEN = 2016
EOS_TOKEN = 2017
AUDIO_RANGE = 2016
SPECIAL_START, SPECIAL_END = 2016, 2024
MIN_FRAMES = 4
MASKED = -1.0e4
LOOKAHEAD = 5
CFG_SCALE = 2.5


class CalibrationContext:
    """Quantization-context stand-in: plain matmuls plus one ``amax`` output per projection."""

    has_fp8_weights = False  # the engines stay unquantized; only the build options differ

    def __init__(self, graph_ops):
        self.graph_ops = graph_ops
        self.outputs: dict[str, str] = {}  # weight name -> output tensor name

    def maybe_quantized_matmul(
        self, network, lhs, lhs_width, rhs_width, rhs_weights, weight_name, dtype=np.float32
    ):
        """Regular matmul; also mark ``max(abs(lhs))`` as an engine output."""
        import tensorrt as trt

        rank = len(tuple(lhs.shape))
        absolute = network.add_unary(lhs, trt.UnaryOperation.ABS).get_output(0)
        reduced = network.add_reduce(
            absolute, trt.ReduceOperation.MAX, (1 << rank) - 1, True
        ).get_output(0)
        reduced.name = "amax_" + weight_name.replace(".", "_")
        network.mark_output(reduced)
        self.outputs[weight_name] = reduced.name
        return self.graph_ops.add_matmul_rhs_constant(
            network, lhs, lhs_width, rhs_width, rhs_weights, dtype=dtype
        )


def fetch_sentences(out: Path, count: int) -> None:
    """Write ``count`` LibriSpeech validation sentences of 6 to 22 words, one per line."""
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    sentences: list[str] = []
    per_split = count // len(_SPLITS) + 1
    for parquet_path in _SPLITS.values():
        local = hf_hub_download(
            _DATASET, parquet_path, repo_type="dataset", revision=_DATASET_REVISION
        )
        rows = parquet.read_table(local, columns=["text"]).to_pylist()
        kept = [r["text"].lower().strip() for r in rows if 6 <= len(r["text"].split()) <= 22]
        sentences += [text[0].upper() + text[1:] + "." for text in kept[:per_split]]
    out.write_text("\n".join(sentences[:count]) + "\n", encoding="utf-8")
    print(f"wrote {min(count, len(sentences))} sentences to {out}")


class _Engine:
    """One deserialized TensorRT engine driven with torch tensors."""

    _DTYPES: dict[Any, Any] = {}

    def __init__(self, plan: bytes):
        import tensorrt as trt
        import torch

        self.torch = torch
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.outputs = [
            n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT
        ]
        self.dtypes = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
        }
        self.buffers: dict[str, Any] = {}

    def dtype(self, name: str):
        """Torch dtype of a tensor of this engine."""
        return self.dtypes[self.engine.get_tensor_dtype(name)]

    def run(self, feeds: dict[str, Any]) -> dict[str, Any]:
        """Execute once and return the output tensors (valid until the next call)."""
        for name, tensor in feeds.items():
            if self.engine.get_tensor_mode(name).name == "INPUT":
                self.context.set_input_shape(name, tuple(tensor.shape))
                self.context.set_tensor_address(name, tensor.data_ptr())
        for name in self.outputs:
            shape = tuple(self.context.get_tensor_shape(name))
            buffer = self.buffers.get(name)
            if buffer is None or tuple(buffer.shape) != shape:
                buffer = self.torch.empty(shape, dtype=self.dtype(name), device="cuda")
                self.buffers[name] = buffer
            self.context.set_tensor_address(name, buffer.data_ptr())
        self.context.execute_async_v3(self.torch.cuda.current_stream().cuda_stream)
        self.torch.cuda.synchronize()
        return self.buffers


class Synth:
    """Synthesizes with the encoder and decoder engines the way the native runtime does."""

    def __init__(self, encoder_plan: bytes, decoder_plan: bytes, weights, tokenizer_eos: int):
        import torch

        self.torch = torch
        self.encoder = _Engine(encoder_plan)
        self.decoder = _Engine(decoder_plan)
        self.hidden = int(weights["_hidden_size"])
        self.layers = int(weights["_dec_layers"])
        self.num_cb = int(weights["_num_codebooks"])
        self.cb_size = int(weights["_codebook_size"])
        self.max_src = int(weights["_max_source_positions"])
        self.cache_len = int(self.decoder.engine.get_tensor_shape("cache_k_0")[0])
        self.eos_text = tokenizer_eos
        self.audio_embed = torch.tensor(
            np.stack([weights[f"audio_embedding_{i}"] for i in range(self.num_cb)]),
            device="cuda",
        )
        self.context = torch.tensor(weights["baked_context_embedding"], device="cuda")
        self.context_lengths = [int(v) for v in np.asarray(weights["baked_context_lengths"])]
        self.speakers = len(self.context_lengths)

    def encode(self, ids: list[int]):
        """Encoder output ``[max_src, hidden]`` with the padded rows zeroed."""
        torch = self.torch
        padded = torch.zeros(self.max_src, dtype=torch.int32)
        padded[: len(ids)] = torch.tensor(ids, dtype=torch.int32)
        out = self.encoder.run({"input_ids": padded.cuda()})["encoder_output"].clone()
        out[len(ids) :] = 0
        return out

    def new_stream(self, memory):
        """Decoder state (caches and cross memory) for one pass."""
        torch = self.torch
        cdt = self.decoder.dtype("cache_k_0")
        feeds: dict[str, Any] = {}
        for i in range(self.layers):
            feeds[f"cache_k_{i}"] = torch.zeros(
                self.cache_len, self.hidden, dtype=cdt, device="cuda"
            )
            feeds[f"cache_v_{i}"] = torch.zeros(
                self.cache_len, self.hidden, dtype=cdt, device="cuda"
            )
            feeds[f"cross_k_{i}"] = memory
            feeds[f"cross_v_{i}"] = memory
        return {"feeds": feeds, "pos": 0}

    def step(self, stream, embed, prior):
        """One decoder step; returns ``(logits, alignment weights)``."""
        torch = self.torch
        pos = stream["pos"]
        mask = torch.full((1, 1, self.cache_len + 1), MASKED)
        mask[..., :pos] = 0
        mask[..., self.cache_len] = 0
        feeds = dict(stream["feeds"])
        feeds["input_embed"] = embed.reshape(1, self.hidden).float().contiguous()
        feeds["position_id"] = torch.tensor([pos], dtype=torch.int32, device="cuda")
        feeds["attention_mask"] = mask.cuda()
        feeds["cross_attn_prior"] = prior.reshape(1, 1, self.max_src).float().cuda()
        out = self.decoder.run(feeds)
        for i in range(self.layers):
            feeds[f"cache_k_{i}"][pos] = out[f"present_k_{i}"].reshape(-1)
            feeds[f"cache_v_{i}"][pos] = out[f"present_v_{i}"].reshape(-1)
        stream["pos"] = pos + 1
        return out["logits"].reshape(-1).float().clone(), out["alignment_weights"].reshape(
            -1
        ).clone()

    def generate(self, ids, speaker=0, max_frames=300, observe=None):
        """Greedy synthesis with classifier-free guidance; returns the codes ``[frames, cb]``.

        ``observe(engine_outputs)`` is called after every decoder step, so a caller can read
        extra outputs of the decoder engine (the calibration amax tensors).
        """
        torch = self.torch
        ids = list(ids) + [self.eos_text]
        text_len = len(ids)
        cond = self.new_stream(self.encode(ids))
        uncond = self.new_stream(self.encode([]))
        ones = torch.ones(self.max_src)
        frames = self.context_lengths[speaker]
        context = self.context[speaker].reshape(-1, self.hidden)[:frames]
        for position in range(frames):
            self.step(cond, context[position], ones)
            self._observe(observe)
            self.step(uncond, context[position], ones)
            self._observe(observe)

        prior = ones.clone()
        counts = np.zeros(self.max_src, dtype=np.int64)
        last_pos, past_text = 0, 0
        prev = torch.full((self.num_cb,), BOS_TOKEN, dtype=torch.long, device="cuda")
        codes: list[np.ndarray] = []
        for frame in range(max_frames):
            embed = self.audio_embed[torch.arange(self.num_cb), prev].mean(0)
            cond_logits, align = self.step(cond, embed, prior)
            self._observe(observe)
            uncond_logits, _ = self.step(uncond, embed, prior)
            self._observe(observe)
            logits = uncond_logits + CFG_SCALE * (cond_logits - uncond_logits)
            near_end = last_pos >= text_len - 2
            forbid_eos = last_pos < text_len - 3
            force_eos = near_end and past_text > 5
            frame_codes, eos = self._sample(logits, forbid_eos, force_eos)
            if eos and frame >= MIN_FRAMES:
                break
            codes.append(frame_codes)
            prev = torch.tensor(frame_codes, dtype=torch.long, device="cuda")
            last_pos, prior = self._update_prior(align.cpu().numpy(), counts, last_pos, text_len)
            if last_pos >= text_len - 2:
                past_text += 1
        return np.asarray(codes, dtype=np.int32).reshape(-1, self.num_cb)

    def _observe(self, observe) -> None:
        if observe is not None:
            observe(self.decoder.buffers)

    def _sample(self, logits, forbid_eos: bool, force_eos: bool):
        """Greedy codes of one frame and whether EOS was chosen (mirrors the runtime policy)."""
        if force_eos:
            return np.zeros(self.num_cb, dtype=np.int32), True
        torch = self.torch
        grid = logits.reshape(self.num_cb, self.cb_size).clone()
        for token in range(SPECIAL_START, min(self.cb_size, SPECIAL_END)):
            if token == EOS_TOKEN and not forbid_eos:
                continue
            grid[:, token] = -1e9
        eos = bool((grid.argmax(1) == EOS_TOKEN).any())
        codes = grid[:, :AUDIO_RANGE].argmax(1)
        return codes.to(torch.int32).cpu().numpy(), eos

    def _update_prior(self, align, counts, last_pos, text_len):
        """Monotonic-alignment prior update (NeMo ``construct_inference_prior``)."""
        torch = self.torch
        prior = np.ones(self.max_src, dtype=np.float32)
        if text_len <= 1:
            return last_pos, torch.tensor(prior)
        start = last_pos
        if counts[start] >= 8:
            start = min(start + 1, text_len - 1)
        window_end = min(start + LOOKAHEAD, text_len - 3)
        if window_end <= start:
            best = text_len - 1
        else:
            best = start + int(np.argmax(align[start:window_end]))
        counts[best] += 1
        if text_len > 5:
            prior[:] = 0.1
            if best > 0:
                prior[best - 1] = 1.0
            prior[best] = 1.0
            for step in range(1, LOOKAHEAD + 1):
                prior[min(best + step, text_len - 1)] = 1.0
            for position in range(text_len):
                if counts[position] >= 10:
                    prior[: position + 1] = 0.1
        return best, torch.tensor(prior)


def load_text_ids(nemo_path: Path, sentences: list[str]):
    """Token ids of each sentence with NeMo's IPA tokenizer, and the EOS id the runtime appends."""
    from . import magpie_tokenizer

    tokenizer, vocab_size = magpie_tokenizer.load_tokenizer(nemo_path)
    return [list(tokenizer.encode(text)) for text in sentences], vocab_size + 1


def calibrate(model_dir: Path, sentences_file: Path, max_frames: int) -> None:
    """Synthesize the sentences and store the projection input scales under the shape key."""
    import torch

    from . import graph_ops
    from .config import ModelConfig
    from .model import _MagpieTTSModel

    sentences = [s for s in sentences_file.read_text(encoding="utf-8").splitlines() if s.strip()]
    config = ModelConfig(model_type="magpie_tts")
    config.raw["_fp32_layers"] = ()
    model = _MagpieTTSModel()
    weights = model.load_weights(str(model_dir), config)
    key = scale_key(weights)

    encoder_context = CalibrationContext(graph_ops)
    decoder_context = CalibrationContext(graph_ops)
    cache_length = 512
    encoder_plan = model.build_vision_engine(
        str(model_dir), config, weights, precision="fp32", quant_ctx=encoder_context
    )
    decoder_plan = model.build_engine(
        config, weights, cache_length, precision="fp32", quant_ctx=decoder_context
    )
    nemo_files = sorted(Path(model_dir).glob("*.nemo")) if Path(model_dir).is_dir() else []
    nemo_path = nemo_files[0] if nemo_files else Path(model_dir)
    ids, eos = load_text_ids(nemo_path, sentences)
    synth = Synth(encoder_plan, decoder_plan, weights, eos)

    amax: dict[str, float] = {}

    def record(context, buffers):
        for name, tensor_name in context.outputs.items():
            value = float(buffers[tensor_name].max())
            amax[name] = max(amax.get(name, 0.0), value)

    def observe(buffers):
        record(decoder_context, buffers)

    for index, text_ids in enumerate(ids):
        speaker = index % synth.speakers
        # The encoder runs on the padded text of each request, with and without text.
        for tokens in (text_ids + [eos], []):
            padded = torch.zeros(synth.max_src, dtype=torch.int32)
            padded[: len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
            synth.encoder.run({"input_ids": padded.cuda()})
            record(encoder_context, synth.encoder.buffers)
        codes = synth.generate(text_ids, speaker=speaker, max_frames=max_frames, observe=observe)
        print(f"[{index + 1}/{len(ids)}] speaker {speaker}: {codes.shape[0]} frames", flush=True)

    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items() if value > 0}
    missing = [n for n in projection_names(weights) if n not in scales and not n.endswith(".w_o")]
    if missing:
        raise RuntimeError(
            f"no calibrated input range for {len(missing)} projections: {missing[:4]}"
        )
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=64)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--sentences", type=Path, required=True)
    run.add_argument("--max-frames", type=int, default=300)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_sentences(args.out, args.count)
    else:
        calibrate(args.model_dir, args.sentences, args.max_frames)


if __name__ == "__main__":
    main()
