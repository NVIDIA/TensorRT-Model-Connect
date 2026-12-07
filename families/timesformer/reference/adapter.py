# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transformers reference for the ordered-frame video classification Task."""

from contextlib import contextmanager, nullcontext
from os import fspath


@contextmanager
def fp32_cuda():
    import torch

    matmul_precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


class Adapter:
    def __init__(self, spec, host):
        from transformers import TimesformerForVideoClassification, VideoMAEImageProcessor

        self.spec = spec
        self.host = host
        self.processor = VideoMAEImageProcessor.from_pretrained(
            spec.model, **spec.pretrained_kwargs()
        )
        model = TimesformerForVideoClassification.from_pretrained(
            spec.model, **{**spec.model_kwargs(), "use_safetensors": False}
        )
        self.model = host.maybe_compile(model.to(spec.device, spec.dtype).eval(), spec)

    def invoke(self, request, artifact_base):
        import torch
        from PIL.Image import DecompressionBombError

        paths = self.host.required(request, "frame_paths")
        error_message = "timesformer requires eight frame paths as nonempty text paths"
        if not isinstance(paths, (list, tuple)) or len(paths) != 8:
            raise self.host.Error(error_message)
        try:
            paths = [fspath(path) for path in paths]
        except TypeError as error:
            raise self.host.Error(error_message) from error
        if any(not isinstance(path, str) or not path for path in paths):
            raise self.host.Error(error_message)
        frames = []
        for index, path in enumerate(paths, start=1):
            try:
                frames.append(self.host.load_image(path).convert("RGB"))
            except (OSError, SyntaxError, ValueError, DecompressionBombError) as error:
                raise self.host.Error(f"timesformer unable to decode frame {index}") from error
        pixels = self.processor(frames, return_tensors="pt").pixel_values.to(
            self.spec.device, self.spec.dtype
        )
        precision = (
            fp32_cuda()
            if self.spec.dtype == torch.float32 and torch.device(self.spec.device).type == "cuda"
            else nullcontext()
        )
        with precision, torch.inference_mode():
            logits, elapsed = self.host.timed(lambda: self.model(pixels).logits[0].float())
        index = int(logits.argmax())
        values = {
            "classified_videos": 1,
            "top_class": index,
            "top_score": float(logits.softmax(-1)[index]),
        }
        return self.host.invocation(
            self.host.deferred_values(values, {"logits": logits.cpu().numpy()}), elapsed
        )
