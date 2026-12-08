# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from tensorrt_model_connect.family_cli import load_family_cli


def test_video_cli_declares_ordered_frame_inputs():
    declaration = load_family_cli("ernie4_5_vl_moe")
    (command,) = declaration["commands"]
    assert command["name"] == "video-to-text"
    assert command["handler"] == "video_to_text"
    assert command["executor"] == "native"
    frame = next(arg for arg in command["arguments"] if arg["name"] == "frames")
    assert frame["flags"] == ["--frame"]
    assert frame["type"] == "path"
    assert frame["action"] == "append" and frame["required"]
