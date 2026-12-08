# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from ..prompt import render_recipe


def test_template_preserves_system_and_user_whitespace():
    assistant = {
        "prefix": "<assistant><think></think>",
        "suffix": "</assistant>",
        "include_reasoning": False,
    }
    recipe = {
        "default_prefix": "<default>",
        "system": {"prefix": "<system>", "suffix": "</system>"},
        "empty_system_prefix": "<system></system>",
        "user": {"prefix": "<user>", "suffix": "</user>"},
        "assistant_history": assistant,
        "assistant_recent": assistant,
        "parse_assistant_thinking": False,
        "generation": "<assistant>",
    }
    rendered = render_recipe(
        recipe,
        [
            {"role": "system", "content": "  system\u2003"},
            {"role": "user", "content": "\nquery  "},
            {"role": "assistant", "content": "  visible  "},
        ],
    )
    assert (
        rendered
        == "<system>  system\u2003</system><user>\nquery  </user><assistant><think></think>visible</assistant><assistant>"
    )
