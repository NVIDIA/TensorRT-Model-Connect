# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize DeepSeek V2 family plans directly into bundle sections."""

from typing import BinaryIO

import tensorrt as trt


class PlanWriter(trt.IStreamWriter):
    def __init__(self, output: BinaryIO) -> None:
        super().__init__()
        self.output = output

    def write(self, data: bytes) -> int:
        return self.output.write(data)
