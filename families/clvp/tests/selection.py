# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path


def selectors(config):
    def values(option):
        return {
            item.strip()
            for argument in config.getoption(option)
            for item in argument.split(",")
            if item.strip()
        }

    models = values("--e2e-model")
    if path := config.getoption("--e2e-models-file"):
        models.update(
            line.strip()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return models, values("--e2e-testcase")
