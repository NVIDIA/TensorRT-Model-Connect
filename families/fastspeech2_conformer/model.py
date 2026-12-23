# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the acoustic model, publisher-recommended vocoder and bounded English frontend."""

import json
import re
import tempfile
import zipfile
from pathlib import Path


def build(request, writer):
    if request.task != "text_to_speech":
        raise ValueError("fastspeech2_conformer supports text_to_speech")
    precision = str(request.precision).lower()
    if request.backend != "trt" or precision not in ("fp16", "fp32"):
        raise NotImplementedError(
            "fastspeech2_conformer builds backend=trt with precision fp16 or fp32"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("fastspeech2_conformer does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("fastspeech2_conformer builds one utterance on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("fastspeech2_conformer builds unquantized FP32")
    if (
        request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.image_height is not None
        or request.image_width is not None
    ):
        raise NotImplementedError("fastspeech2_conformer accepts speech generation requests")
    if request.max_sequence_length not in (None, 128):
        raise NotImplementedError("fastspeech2_conformer builds at most 128 phoneme tokens")
    directory = Path(request.model_dir)
    config = json.loads((directory / "config.json").read_text())
    if config.get("architectures") != ["FastSpeech2ConformerModel"]:
        raise ValueError("fastspeech2_conformer requires FastSpeech2ConformerModel")
    if (
        config["hidden_size"] != 384
        or config["num_mel_bins"] != 80
        or config["vocab_size"] != 78
        or config["reduction_factor"] != 1
        or config["speaking_speed"] != 1
        or config["num_speakers"] is not None
        or config["num_languages"] is not None
        or config["speaker_embed_dim"] is not None
    ):
        raise NotImplementedError(
            "fastspeech2_conformer requires the published single-speaker acoustic profile"
        )
    vocoder_config = json.loads((directory / "vocoder/config.json").read_text())
    if (
        vocoder_config.get("architectures") != ["FastSpeech2ConformerHifiGan"]
        or vocoder_config["normalize_before"]
        or vocoder_config["sampling_rate"] != 22050
        or vocoder_config["model_in_dim"] != 80
        or vocoder_config["upsample_rates"] != [8, 8, 2, 2]
    ):
        raise NotImplementedError(
            "fastspeech2_conformer requires the published unnormalized 22050 Hz HiFi-GAN"
        )
    import torch
    import nltk
    from transformers import (
        FastSpeech2ConformerModel,
        FastSpeech2ConformerHifiGan,
        FastSpeech2ConformerTokenizer,
    )
    from . import graph

    # g2p-en imports can download missing data. Prefer provisioned NLTK resources; if absent and
    # external_files staged <model_dir>/nltk_data, unpack into a runner-owned temp dir so read-only
    # checkpoints are never modified and scope nltk.data.path strictly to tokenizer initialization.
    required_resources = (
        "corpora/cmudict.zip",
        "taggers/averaged_perceptron_tagger.zip",
        "taggers/averaged_perceptron_tagger_eng",
    )

    def _missing_resources() -> list[str]:
        missing = []
        for resource in required_resources:
            try:
                nltk.data.find(resource)
            except LookupError:
                missing.append(resource)
        return missing

    staged_nltk = directory / "nltk_data"
    with tempfile.TemporaryDirectory(prefix="trtmc-fs2-nltk-") as nltk_tmp:
        added_nltk_path = False
        if _missing_resources() and staged_nltk.is_dir():
            tmp_root = Path(nltk_tmp)
            for rel in ("corpora/cmudict.zip", "taggers/averaged_perceptron_tagger.zip"):
                src = staged_nltk / rel
                if src.is_file():
                    dst = tmp_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.symlink_to(src.resolve())
            tagger_src = staged_nltk / "taggers" / "averaged_perceptron_tagger_eng"
            tagger_zip = staged_nltk / "taggers" / "averaged_perceptron_tagger_eng.zip"
            tagger_root = (tmp_root / "taggers").resolve()
            tagger_root.mkdir(parents=True, exist_ok=True)
            if tagger_src.is_dir():
                (tagger_root / "averaged_perceptron_tagger_eng").symlink_to(
                    tagger_src.resolve(), target_is_directory=True
                )
            elif tagger_zip.is_file():
                with zipfile.ZipFile(tagger_zip) as archive:
                    names = [m.filename for m in archive.infolist() if m.filename]
                    has_prefix = all(
                        n == "averaged_perceptron_tagger_eng"
                        or n.startswith("averaged_perceptron_tagger_eng/")
                        for n in names
                    )
                    extract_root = (
                        tagger_root
                        if has_prefix
                        else (tagger_root / "averaged_perceptron_tagger_eng")
                    )
                    extract_root.mkdir(parents=True, exist_ok=True)
                    resolved_extract = extract_root.resolve()
                    for member in archive.infolist():
                        target = (resolved_extract / member.filename).resolve()
                        if not target.is_relative_to(resolved_extract):
                            raise ValueError(f"unsafe NLTK archive entry: {member.filename}")
                    archive.extractall(resolved_extract)
            nltk.data.path.insert(0, str(tmp_root))
            added_nltk_path = True
        try:
            for resource in required_resources:
                nltk.data.find(resource)
            tokenizer = FastSpeech2ConformerTokenizer.from_pretrained(
                directory, local_files_only=True
            )
            if not tokenizer.should_strip_spaces:
                raise NotImplementedError(
                    "fastspeech2_conformer requires the publisher's space-stripping tokenizer"
                )
            vocab = tokenizer.get_vocab()
            lexicon = {
                word: [vocab[phoneme] for phoneme in pronunciations[0]]
                for word, pronunciations in tokenizer.g2p.cmu.items()
                if re.fullmatch("[a-z]+(?:'[a-z]+)*", word)
                and word not in tokenizer.g2p.homograph2features
                and all(phoneme in vocab for phoneme in pronunciations[0])
            }
        finally:
            if added_nltk_path:
                nltk.data.path.remove(str(tmp_root))
    model, info = FastSpeech2ConformerModel.from_pretrained(
        directory, local_files_only=True, output_loading_info=True
    )
    if info["missing_keys"] or info["unexpected_keys"]:
        raise ValueError("fastspeech2_conformer acoustic checkpoint is incomplete")
    vocoder, info = FastSpeech2ConformerHifiGan.from_pretrained(
        directory / "vocoder", local_files_only=True, output_loading_info=True
    )
    # These normalization buffers are unused with the checkpoint's normalize_before=false.
    if set(info["missing_keys"]) - {"mean", "scale"} or info["unexpected_keys"]:
        raise ValueError("fastspeech2_conformer vocoder checkpoint is incomplete")
    model = model.float().eval()
    vocoder = vocoder.float().eval()
    # The acoustic model (durations) stays fp32; fp16 covers the decoder and vocoder.
    decoder_graph = graph.DecoderGraph(model)
    device = "cpu"
    if precision == "fp16":
        decoder_graph, vocoder = graph.Fp16Graph(decoder_graph), graph.Fp16Graph(vocoder)
        device = "cuda"
    writer.set_header(family="fastspeech2_conformer", task=request.task, backend=request.backend)
    with tempfile.TemporaryDirectory(prefix="fastspeech2-conformer-") as temporary:
        root = Path(temporary)
        writer.add_bytes(
            "acoustic.plan",
            graph.export_plan(
                graph.AcousticGraph(model),
                (torch.ones((1, 32), dtype=torch.int32),),
                ("input_ids",),
                ("hidden", "durations"),
                root / "acoustic",
                128,
                verbose=bool(request.verbose),
            ),
        )
        writer.add_bytes(
            "decoder.plan",
            graph.export_plan(
                decoder_graph,
                (torch.zeros((1, 192, 384)),),
                ("hidden",),
                ("spectrogram",),
                root / "decoder",
                4096,
                verbose=bool(request.verbose),
                device=device,
            ),
        )
        writer.add_bytes(
            "vocoder.plan",
            graph.export_plan(
                vocoder,
                (torch.zeros((1, 192, 80)),),
                ("spectrogram",),
                ("audio",),
                root / "vocoder",
                4096,
                verbose=bool(request.verbose),
                device=device,
            ),
        )
    writer.add_json(
        "runtime.json",
        {
            "lexicon": lexicon,
            "eos_token_id": vocab["<sos/eos>"],
            "punctuation": {char: vocab[char] for char in ",.?!"},
            "max_tokens": 128,
            "max_frames": 4096,
            "sample_rate": 22050,
        },
    )
