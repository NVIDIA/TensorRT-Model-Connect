# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for an M2M-100 / NLLB checkpoint.

Not used when building an engine. Calibrate each supported checkpoint and commit the updated
``fp8_activation_scales.json``::

    python -m families.m2m_100.calibrate_fp8_scales fetch --out sentences.jsonl
    python -m families.m2m_100.calibrate_fp8_scales calibrate \
        --model-dir <original NLLB checkpoint> --sentences sentences.jsonl

``fetch`` writes source sentences of the WMT16 validation splits (Czech, German, Finnish,
Romanian, Russian and Turkish paired with English, both directions) as JSONL rows with the
NLLB source and target language codes. ``calibrate`` loads the model in PyTorch (fp32), runs
ModelOpt ``FP8_DEFAULT_CFG`` while the model greedily translates every sentence (up to
``--max-new-tokens`` tokens, forced target-language token as in NLLB generation), so the decoder
sees real decode-time activations and the encoder output that feeds the cross-attention, and
stores ``input_quantizer.amax / 448`` for every quantized encoder and decoder projection under
the checkpoint key (see ``quantization.scale_key``). ``fetch`` needs network access;
``calibrate`` needs a GPU.

A projection whose input has a massive activation (scale more than 20 times the median of the
same projection in the other layers) is not quantized: its entry is stored as ``null``, so the
build leaves it unquantized on purpose, while a projection that is missing from the file is an
error.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    projection_names,
    scale_key,
)

_DATASET = "wmt/wmt16"
# WMT16 language -> NLLB-200 language code; every pair is ``<language>-en``.
NLLB_CODES = {
    "cs": "ces_Latn",
    "de": "deu_Latn",
    "fi": "fin_Latn",
    "ro": "ron_Latn",
    "ru": "rus_Cyrl",
    "tr": "tur_Latn",
    "en": "eng_Latn",
}
# Source length of the encoder engine (``model.py`` builds it for 128 tokens).
_MAX_SOURCE_TOKENS = 128
_OUTLIER_RATIO = 20.0
_ATTENTION_STEM = {"q_proj": "q", "k_proj": "k", "v_proj": "v"}
_PROJECTION_NAME = re.compile(
    r"(?:^|\.)(?P<side>encoder|decoder)\.layers\.(?P<layer>\d+)\."
    r"(?:(?P<attn>self_attn|encoder_attn)\.(?P<proj>q_proj|k_proj|v_proj)|(?P<mlp>fc1|fc2))$"
)


def weight_name(module_name: str) -> str | None:
    """Internal weight name of an HF module path, or None when it is not a quantized projection."""
    match = _PROJECTION_NAME.search(module_name)
    if match is None:
        return None
    layer = match.group("layer")
    if match.group("mlp"):
        stem = f"w_{match.group('mlp')}"
    else:
        stem = f"w_{_ATTENTION_STEM[match.group('proj')]}"
        if match.group("attn") == "encoder_attn":
            stem = f"cross_{stem}"
    prefix = "enc_layer" if match.group("side") == "encoder" else "layer"
    return f"{prefix}.{layer}.{stem}"


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Split off projections whose input scale is far above the median of the same projection.

    The kind is the side (encoder or decoder) plus the stem. Returns the kept scales and the
    sorted names of the projections left unquantized.
    """

    def kind(name: str) -> str:
        side, _, stem = name.split(".", 2)
        return f"{side}.{stem}"

    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(kind(name), []).append(value)
    median = {key: statistics.median(values) for key, values in by_kind.items()}
    kept, excluded = {}, []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[kind(name)]:
            excluded.append(name)
        else:
            kept[name] = value
    return kept, sorted(excluded)


def sentence_rows(pairs: list[dict], language: str, count: int) -> list[dict]:
    """Return ``count`` translation rows ``language -> en`` and ``count`` rows ``en -> language``."""
    rows = []
    for source, target in ((language, "en"), ("en", language)):
        for pair in pairs[:count]:
            rows.append(
                {
                    "text": pair[source],
                    "src_lang": NLLB_CODES[source],
                    "tgt_lang": NLLB_CODES[target],
                }
            )
    return rows


def fetch_sentences(out: Path, count: int) -> None:
    """Write ``count`` WMT16 validation sentences per direction as JSONL."""
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    rows = []
    for language in sorted(set(NLLB_CODES) - {"en"}):
        local = hf_hub_download(
            _DATASET, f"{language}-en/validation-00000-of-00001.parquet", repo_type="dataset"
        )
        pairs = [row["translation"] for row in parquet.read_table(local).to_pylist()]
        rows += sentence_rows(pairs, language, count)
    out.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} sentences to {out}")


def calibrate(model_dir: Path, sentences: Path, max_new_tokens: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the checkpoint key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from .config import ModelConfig
    from .model import _M2M100Model

    config = ModelConfig.from_dir(model_dir)
    key = scale_key(config, _M2M100Model().load_weights(str(model_dir), config))

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    rows = [json.loads(line) for line in sentences.read_text(encoding="utf-8").splitlines() if line]
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, dtype=torch.float32).cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Translate every sentence greedily once."""
        with torch.no_grad():
            for row in rows:
                tokenizer.src_lang = row["src_lang"]
                ids = tokenizer(
                    row["text"], return_tensors="pt", truncation=True, max_length=_MAX_SOURCE_TOKENS
                ).input_ids.cuda()
                calibration_model.generate(
                    ids,
                    forced_bos_token_id=tokenizer.convert_tokens_to_ids(row["tgt_lang"]),
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                )

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        internal = weight_name(name)
        if internal is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None or not float(amax) > 0:
            raise RuntimeError(f"{name} has no calibrated activation amax")
        scales[internal] = float(amax) / FP8_E4M3_MAX
    missing = sorted(set(projection_names(config)) - set(scales))
    if missing:
        raise RuntimeError(f"no calibrated scale for {len(missing)} projections, e.g. {missing[0]}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} unquantized: input scale {scales[name]:.4g} is a massive activation")
    table[key] = dict(sorted({**kept, **dict.fromkeys(excluded)}.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(kept)} scales and {len(excluded)} left out for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=48)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--sentences", type=Path, required=True)
    run.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_sentences(args.out, args.count)
    else:
        calibrate(args.model_dir, args.sentences, args.max_new_tokens)


if __name__ == "__main__":
    main()
