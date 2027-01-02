# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in observation of the original LTX-2 reference; no model math changes."""

import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch


class ReferenceTrace:
    def __init__(self, pipeline, directory, steps, guidance_scale):
        self.pipeline = pipeline
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.steps = steps
        self.guidance_scale = guidance_scale
        self.handles = []
        self.text_calls = 0
        self.joint_calls = 0
        self.metadata = {
            "source": "Original Diffusers 0.37.0 LTX2Pipeline and component forward hooks",
            "status": "collecting",
            "tensors": {},
            "scheduler_steps": {},
        }

    def flush(self):
        temporary = self.directory / "trace.json.tmp"
        temporary.write_text(json.dumps(self.metadata, indent=2) + "\n")
        temporary.replace(self.directory / "trace.json")

    def save(self, name, tensor):
        if isinstance(tensor, torch.Tensor):
            original_dtype = str(tensor.dtype)
            tensor = tensor.detach().cpu()
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.float()
            array = tensor.numpy()
        else:
            array = np.asarray(tensor)
            original_dtype = str(array.dtype)
        filename = name + ".npy"
        with (self.directory / filename).open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
        self.metadata["tensors"][name] = {
            "file": filename,
            "shape": list(array.shape),
            "dtype": original_dtype,
            "stored_dtype": str(array.dtype),
        }
        self.flush()

    @staticmethod
    def argument(args, kwargs, index, name):
        return kwargs[name] if name in kwargs else args[index]

    def text_input(self, module, args, kwargs):
        if self.text_calls >= 2:
            raise RuntimeError("unexpected extra text encoder call in the selected reference case")
        self.text_tag = "positive" if self.text_calls == 0 else "negative"
        self.save(self.text_tag + "_input_ids", self.argument(args, kwargs, 0, "input_ids"))
        self.save(
            self.text_tag + "_attention_mask", self.argument(args, kwargs, 1, "attention_mask")
        )

    def text_output(self, module, args, kwargs, output):
        self.save(self.text_tag + "_text_hidden_states", torch.stack(output.hidden_states, dim=-1))
        self.text_calls += 1

    def connector_input(self, module, args, kwargs):
        features = self.argument(args, kwargs, 0, "text_encoder_hidden_states")
        mask = self.argument(args, kwargs, 1, "attention_mask")
        if features.shape[0] != 2:
            raise RuntimeError("the selected CFG reference requires negative/positive batch order")
        for index, tag in enumerate(("negative", "positive")):
            self.save(tag + "_prompt_embeds", features[index : index + 1])
            self.save(tag + "_connector_additive_attention_mask", mask[index : index + 1])

    def connector_output(self, module, args, kwargs, output):
        video, audio, mask = output
        for index, tag in enumerate(("negative", "positive")):
            self.save(tag + "_video_context", video[index : index + 1])
            self.save(tag + "_audio_context", audio[index : index + 1])
            self.save(tag + "_text_mask", mask[index : index + 1])

    def joint_input(self, module, args, kwargs):
        if self.joint_calls:
            return
        video = self.argument(args, kwargs, 0, "hidden_states")
        audio = self.argument(args, kwargs, 1, "audio_hidden_states")
        timestep = self.argument(args, kwargs, 4, "timestep")
        self.save("first_timestep", timestep[:1])
        for index, tag in enumerate(("negative", "positive")):
            self.save("first_" + tag + "_video_input", video[index : index + 1])
            self.save("first_" + tag + "_audio_input", audio[index : index + 1])
        for name in ("video_coords", "audio_coords"):
            if kwargs.get(name) is not None:
                self.save("first_" + name, kwargs[name][:1])

    def joint_output(self, module, args, kwargs, output):
        if self.joint_calls == 0:
            video, audio = output
            for index, tag in enumerate(("negative", "positive")):
                self.save("first_" + tag + "_video_velocity", video[index : index + 1])
                self.save("first_" + tag + "_audio_velocity", audio[index : index + 1])
            for name, value in (("video", video.float()), ("audio", audio.float())):
                guided = value[:1] + self.guidance_scale * (value[1:2] - value[:1])
                self.save("first_guided_" + name + "_velocity", guided)
        self.joint_calls += 1

    def observe_scheduler(self, scheduler, *args, **kwargs):
        # Call the unbound original method on the actual receiving instance.
        # The pipeline deep-copies this bound observer into its independent
        # audio scheduler, so neither instance's state is routed to the other.
        result = self.original_scheduler_step(scheduler, *args, **kwargs)
        tag = "video" if scheduler is self.pipeline.scheduler else "audio"
        step_index = scheduler.step_index - 1
        self.metadata["scheduler_steps"][tag] = step_index + 1
        value = result[0] if isinstance(result, tuple) else result.prev_sample
        if step_index == 0:
            self.save("first_" + tag + "_latents", value)
        if step_index == self.steps - 1:
            self.save("final_" + tag + "_latents", value)
        return result

    def __enter__(self):
        self.handles.extend(
            [
                self.pipeline.text_encoder.register_forward_pre_hook(
                    self.text_input, with_kwargs=True
                ),
                self.pipeline.text_encoder.register_forward_hook(
                    self.text_output, with_kwargs=True
                ),
                self.pipeline.connectors.register_forward_pre_hook(
                    self.connector_input, with_kwargs=True
                ),
                self.pipeline.connectors.register_forward_hook(
                    self.connector_output, with_kwargs=True
                ),
                self.pipeline.transformer.register_forward_pre_hook(
                    self.joint_input, with_kwargs=True
                ),
                self.pipeline.transformer.register_forward_hook(
                    self.joint_output, with_kwargs=True
                ),
            ]
        )
        scheduler = self.pipeline.scheduler
        self.original_scheduler_step = type(scheduler).step
        self.had_instance_step = "step" in scheduler.__dict__
        self.previous_instance_step = scheduler.__dict__.get("step")

        def observe(scheduler, *args, **kwargs):
            return self.observe_scheduler(scheduler, *args, **kwargs)

        scheduler.step = MethodType(observe, scheduler)
        self.flush()
        return self

    def __exit__(self, exception_type, exception, traceback):
        for handle in self.handles:
            handle.remove()
        if self.had_instance_step:
            self.pipeline.scheduler.step = self.previous_instance_step
        else:
            del self.pipeline.scheduler.step
        self.metadata["text_calls"] = self.text_calls
        self.metadata["joint_calls"] = self.joint_calls
        self.metadata["status"] = "completed" if exception is None else "failed"
        if exception is not None:
            self.metadata["error"] = str(exception)
        self.flush()
