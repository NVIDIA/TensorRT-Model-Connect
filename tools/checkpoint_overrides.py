# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

def checkpoint_override_names(family: str) -> tuple[str, ...]:
    normalized = family.upper()
    names = [f"TRTMC_{normalized}_MODEL_DIR"]
    namespace, separator, _ = normalized.partition("_")
    if separator:
        names.append(f"TRTMC_{namespace}_{normalized}_MODEL_DIR")
    return tuple(names)
