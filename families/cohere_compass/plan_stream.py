# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stream serialized TensorRT plans into the build artifact."""

import tensorrt as trt


class StreamWriter(trt.IStreamWriter):
    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def write(self, data):
        return self.stream.write(data)
