# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Format-aware exact projection reductions with an FP32 fallback.

Integer reductions retain the quantized operand values and make the final
FP32-to-BF16 rounding independent of floating-point GEMM summation order.
Bounds and lossless encoding checks select ordinary FP32 multiplication when
the exact representation cannot safely cover a wider input range.
"""

import math
import numpy as np
import tensorrt as trt


class ProjectionMath:
    def exact_projection(self, x, name, n, k, kind, output_scale=None):
        return (
            self.nv_projection(x, name, n, k, output_scale)
            if kind == "nv"
            else self.mx_projection(x, name, n, k)
        )

    def integer(self, value):
        return self.constant(value, np.int64)

    def divide(self, a, b):
        return self.op(a, b, trt.ElementWiseOperation.FLOOR_DIV)

    def cast(self, value, dtype):
        return self.net.add_cast(value, dtype).get_output(0)

    def choose(self, condition, yes, no):
        return self.net.add_select(condition, yes, no).get_output(0)

    def either(self, a, b):
        return self.op(a, b, trt.ElementWiseOperation.OR)

    def both(self, a, b):
        return self.op(a, b, trt.ElementWiseOperation.AND)

    def floor_power(self, value):
        # Correct a logarithm estimate with exact integer comparisons, including
        # integer values rounded up to a power of two by their FP32 conversion.
        estimate = self.net.add_unary(
            self.scale(
                self.net.add_unary(
                    self.cast(value, trt.float32), trt.UnaryOperation.LOG
                ).get_output(0),
                1 / math.log(2),
            ),
            trt.UnaryOperation.FLOOR,
        ).get_output(0)
        power = self.op(self.constant([[2.0]]), estimate, trt.ElementWiseOperation.POW)
        power = self.op(power, self.constant([[2.0**62]]), trt.ElementWiseOperation.MIN)
        for _ in range(2):
            below = self.op(value, self.cast(power, trt.int64), trt.ElementWiseOperation.LESS)
            power = self.choose(below, self.scale(power, 0.5), power)
            divisor = self.op(
                self.cast(power, trt.int64), self.integer([[1]]), trt.ElementWiseOperation.MAX
            )
            above = self.op(
                self.divide(value, divisor), self.integer([[1]]), trt.ElementWiseOperation.GREATER
            )
            power = self.choose(above, self.scale(power, 2), power)
        return power

    def rounded_pair(self, high, low, low_bits=32):
        # Exact signed value is high + low / 2**low_bits, with nonnegative low.
        zero = self.integer([[0]])
        base = self.integer([[1 << low_bits]])
        negative = self.op(high, zero, trt.ElementWiseOperation.LESS)
        nonzero = self.op(low, zero, trt.ElementWiseOperation.GREATER)
        correction = self.cast(nonzero, trt.int64)
        absolute_high = self.choose(
            negative,
            self.op(
                self.product(high, self.integer([[-1]])), correction, trt.ElementWiseOperation.SUB
            ),
            high,
        )
        absolute_low = self.choose(
            self.both(negative, nonzero), self.op(base, low, trt.ElementWiseOperation.SUB), low
        )
        safe_high = self.op(absolute_high, self.integer([[1]]), trt.ElementWiseOperation.MAX)
        power = self.floor_power(safe_high)
        divisor = self.op(
            self.cast(self.scale(power, 2.0**-23), trt.int64),
            self.integer([[2]]),
            trt.ElementWiseOperation.MAX,
        )
        quotient = self.divide(absolute_high, divisor)
        remainder = self.op(
            absolute_high, self.product(quotient, divisor), trt.ElementWiseOperation.SUB
        )
        half = self.divide(divisor, self.integer([[2]]))
        odd = self.op(
            quotient,
            self.product(self.divide(quotient, self.integer([[2]])), self.integer([[2]])),
            trt.ElementWiseOperation.SUB,
        )
        sticky = self.either(
            self.op(absolute_low, zero, trt.ElementWiseOperation.GREATER),
            self.op(odd, zero, trt.ElementWiseOperation.GREATER),
        )
        increment = self.either(
            self.op(remainder, half, trt.ElementWiseOperation.GREATER),
            self.both(self.op(remainder, half, trt.ElementWiseOperation.EQUAL), sticky),
        )
        large = self.product(
            self.cast(self.op(quotient, self.cast(increment, trt.int64)), trt.float32),
            self.cast(divisor, trt.float32),
        )
        small_high = self.op(
            absolute_high, self.integer([[(1 << 24) - 1]]), trt.ElementWiseOperation.MIN
        )
        small = self.scale(
            self.cast(self.op(self.product(small_high, base), absolute_low), trt.float32),
            2.0**-low_bits,
        )
        magnitude = self.choose(
            self.op(absolute_high, self.integer([[1 << 24]]), trt.ElementWiseOperation.LESS),
            small,
            large,
        )
        return self.choose(negative, self.scale(magnitude, -1), magnitude)

    def encoding(self, value, bits, low_bits=16):
        maximum = self.net.add_reduce(
            self.net.add_unary(value, trt.UnaryOperation.ABS).get_output(0),
            trt.ReduceOperation.MAX,
            1 << 1,
            True,
        ).get_output(0)
        maximum = self.op(maximum, self.constant([[2.0**-60]]), trt.ElementWiseOperation.MAX)
        exponent = self.net.add_unary(
            self.scale(
                self.net.add_unary(maximum, trt.UnaryOperation.LOG).get_output(0), 1 / math.log(2)
            ),
            trt.UnaryOperation.FLOOR,
        ).get_output(0)
        power = self.op(self.constant([[2.0]]), exponent, trt.ElementWiseOperation.POW)
        for _ in range(2):
            power = self.choose(
                self.op(maximum, power, trt.ElementWiseOperation.GREATER),
                self.scale(power, 2),
                power,
            )
            power = self.choose(
                self.either(
                    self.op(maximum, self.scale(power, 0.5), trt.ElementWiseOperation.LESS),
                    self.op(maximum, self.scale(power, 0.5), trt.ElementWiseOperation.EQUAL),
                ),
                self.scale(power, 0.5),
                power,
            )
        scale = self.scale(power, 2.0**-bits)
        high = self.cast(self.op(value, scale, trt.ElementWiseOperation.DIV), trt.int64)
        residual = self.op(
            value, self.product(self.cast(high, trt.float32), scale), trt.ElementWiseOperation.SUB
        )
        low_scale = self.scale(scale, 2.0**-low_bits)
        low = self.cast(self.op(residual, low_scale, trt.ElementWiseOperation.DIV), trt.int64)
        exact = self.op(
            residual,
            self.product(self.cast(low, trt.float32), low_scale),
            trt.ElementWiseOperation.EQUAL,
        )
        exact = self.net.add_reduce(
            self.cast(exact, trt.int32), trt.ReduceOperation.MIN, 1 << 1, True
        ).get_output(0)
        return (
            high,
            low,
            scale,
            self.op(exact, self.constant([[1]], np.int32), trt.ElementWiseOperation.EQUAL),
        )

    def check(self, valid):
        if not hasattr(self, "precision_checks"):
            self.precision_checks = []
        self.precision_checks.append(
            self.net.add_reduce(
                self.cast(valid, trt.int32), trt.ReduceOperation.MIN, 3, False
            ).get_output(0)
        )

    def finish(self, valid, exact, x, w, output_scale=None):
        selected = self.choose(valid, exact, self.mm(x, w))
        if output_scale is not None:
            selected = self.product(selected, output_scale)
        return self.round(selected)

    def mx_codes(self, value, rows, k):
        grouped = self.reshape(value, (rows, k // 32, 32))
        absolute = self.net.add_unary(grouped, trt.UnaryOperation.ABS).get_output(0)
        maximum = self.net.add_reduce(absolute, trt.ReduceOperation.MAX, 1 << 2, True).get_output(0)
        maximum = self.op(maximum, self.constant([[[2.0**-60]]]), trt.ElementWiseOperation.MAX)
        normalized = self.op(maximum, self.constant([[[448.0]]]), trt.ElementWiseOperation.DIV)
        exponent = self.net.add_unary(
            self.scale(
                self.net.add_unary(normalized, trt.UnaryOperation.LOG).get_output(0), 1 / np.log(2)
            ),
            trt.UnaryOperation.FLOOR,
        ).get_output(0)
        power = self.op(self.constant([[[2.0]]]), exponent, trt.ElementWiseOperation.POW)
        for _ in range(2):
            power = self.choose(
                self.op(normalized, power, trt.ElementWiseOperation.GREATER),
                self.scale(power, 2),
                power,
            )
            half = self.scale(power, 0.5)
            power = self.choose(
                self.either(
                    self.op(normalized, half, trt.ElementWiseOperation.LESS),
                    self.op(normalized, half, trt.ElementWiseOperation.EQUAL),
                ),
                half,
                power,
            )
        quantum = self.scale(power, 2.0**-9)
        codes = self.cast(self.op(grouped, quantum, trt.ElementWiseOperation.DIV), trt.int64)
        valid = self.op(
            grouped,
            self.product(self.cast(codes, trt.float32), quantum),
            trt.ElementWiseOperation.EQUAL,
        )
        valid = self.net.add_reduce(
            self.cast(valid, trt.int32), trt.ReduceOperation.MIN, 1 << 2, False
        ).get_output(0)
        return (
            codes,
            self.reshape(quantum, (rows, k // 32)),
            self.op(valid, self.constant([[1]], np.int32), trt.ElementWiseOperation.EQUAL),
        )

    def mx_projection(self, x, name, n, k):
        w = self.input(name, (n, k))
        xi, xs, xv = self.mx_codes(x, -1, k)
        wi, ws, wv = self.mx_codes(w, n, k)
        # Source MXFP8 codes have magnitude <= 448 * 512. For k <= 12288,
        # summing blocks of 32 with scale ratios <= 8192 stays below 2**63:
        # 12288 * (448 * 512)**2 * 8192 < 2**63.
        product = self.product(
            self.reshape(xi, (-1, 1, k // 32, 32)), self.reshape(wi, (1, n, k // 32, 32))
        )
        sums = self.net.add_reduce(product, trt.ReduceOperation.SUM, 1 << 3, False).get_output(0)
        scale = self.product(self.reshape(xs, (-1, 1, k // 32)), self.reshape(ws, (1, n, k // 32)))
        zero = self.constant([[[0]]], np.int64)
        nonzero = self.either(
            self.op(sums, zero, trt.ElementWiseOperation.GREATER),
            self.op(sums, zero, trt.ElementWiseOperation.LESS),
        )
        active = self.net.add_reduce(
            self.cast(nonzero, trt.int32), trt.ReduceOperation.MAX, 1 << 2, True
        ).get_output(0)
        active = self.op(active, self.constant([[[0]]], np.int32), trt.ElementWiseOperation.GREATER)
        chosen = self.choose(nonzero, scale, self.constant([[[2.0**120]]]))
        quantum = self.net.add_reduce(chosen, trt.ReduceOperation.MIN, 1 << 2, True).get_output(0)
        quantum = self.choose(active, quantum, self.constant([[[1.0]]]))
        quantum = self.op(quantum, self.constant([[[2.0**-120]]]), trt.ElementWiseOperation.MAX)
        ratios = self.op(scale, quantum, trt.ElementWiseOperation.DIV)
        bound = self.op(ratios, self.constant([[[8192.0]]]), trt.ElementWiseOperation.GREATER)
        bad_scale = self.either(
            self.op(scale, self.constant([[[2.0**-120]]]), trt.ElementWiseOperation.LESS),
            self.op(scale, self.constant([[[2.0**120]]]), trt.ElementWiseOperation.GREATER),
        )
        unsafe = self.both(nonzero, self.either(bound, bad_scale))
        unsafe = self.net.add_reduce(
            self.cast(unsafe, trt.int32), trt.ReduceOperation.MAX, 1 << 2, False
        ).get_output(0)
        ratios = self.op(ratios, self.constant([[[8192.0]]]), trt.ElementWiseOperation.MIN)
        integers = self.cast(ratios, trt.int64)
        total = self.net.add_reduce(
            self.product(sums, integers), trt.ReduceOperation.SUM, 1 << 2, False
        ).get_output(0)
        exact = self.product(self.cast(total, trt.float32), self.reshape(quantum, (-1, n)))
        pair = self.both(self.reshape(xv, (-1, 1, k // 32)), self.reshape(wv, (1, n, k // 32)))
        pair = self.net.add_reduce(
            self.cast(pair, trt.int32), trt.ReduceOperation.MIN, 1 << 2, False
        ).get_output(0)
        valid = self.both(
            self.op(pair, self.constant([[1]], np.int32), trt.ElementWiseOperation.EQUAL),
            self.op(unsafe, self.constant([[0]], np.int32), trt.ElementWiseOperation.EQUAL),
        )
        self.check(valid)
        return self.finish(valid, exact, x, w)

    def nv_projection(self, x, name, n, k, output_scale=None):
        w = self.input(name, (n, k))
        xi = self.cast(self.scale(x, 1024), trt.int64)
        xv = self.op(
            x, self.scale(self.cast(xi, trt.float32), 2.0**-10), trt.ElementWiseOperation.EQUAL
        )
        in_range = self.op(
            self.net.add_unary(xi, trt.UnaryOperation.ABS).get_output(0),
            self.integer([[1 << 22]]),
            trt.ElementWiseOperation.LESS,
        )
        xv = self.both(xv, in_range)
        xv = self.net.add_reduce(
            self.cast(xv, trt.int32), trt.ReduceOperation.MIN, 1 << 1, True
        ).get_output(0)
        # xi < 2**22, |wh| <= 2**28, k <= 6144: each integer dot fits
        # signed INT64. The smaller 18-bit residual dot also fits.
        wh, wl, ws, wv = self.encoding(w, 28, 18)

        def dot(weight):
            values = self.product(self.reshape(xi, (-1, 1, k)), self.reshape(weight, (1, n, k)))
            return self.net.add_reduce(values, trt.ReduceOperation.SUM, 1 << 2, False).get_output(0)

        high, low = dot(wh), dot(wl)
        base = self.integer([[1 << 18]])
        carry = self.divide(low, base)
        low = self.op(low, self.product(carry, base), trt.ElementWiseOperation.SUB)
        high = self.op(high, carry)
        exact = self.product(
            self.scale(self.rounded_pair(high, low, 18), 2.0**-10), self.reshape(ws, (1, n))
        )
        valid = self.both(
            self.op(xv, self.constant([[1]], np.int32), trt.ElementWiseOperation.EQUAL),
            self.reshape(wv, (1, n)),
        )
        self.check(valid)
        return self.finish(valid, exact, x, w, output_scale)
