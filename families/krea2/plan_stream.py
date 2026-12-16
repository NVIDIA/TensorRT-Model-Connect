# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize Krea 2 TensorRT plans directly into bundle sections."""

import tensorrt as trt


class PlanWriter(trt.IStreamWriter):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def write(self, data):
        return self.output.write(data)
