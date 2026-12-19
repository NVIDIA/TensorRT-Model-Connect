/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "precision_tensor.h"

#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>
#include <cmath>
#include <stdexcept>
#include <tvm/ffi/function.h>

namespace {
using PyTorchMemEffAttention::attention_kernel_batched_impl;
using PyTorchMemEffAttention::AttentionKernel;
using trtmc::joy_echo::check_cuda;
using trtmc::joy_echo::fp32_volume;
using trtmc::joy_echo::require_same_shape;
using trtmc::joy_echo::stream_for_device;
using trtmc::joy_echo::Tensor;

// Match the reference's FP32 memory-efficient attention tiles and output layout.
template <int Width, int QueryTile = 64, int KeyTile = Width, int MaxK = Width>
void attention(Tensor query, Tensor key, Tensor value, Tensor mask, Tensor output, float scale,
               cudaStream_t stream) {
    using Kernel =
        AttentionKernel<float, cutlass::arch::Sm80, true, QueryTile, KeyTile, MaxK, true, true>;
    static_assert(!Kernel::kNeedsOutputAccumulatorBuffer);
    typename Kernel::Params p{};
    p.query_ptr = static_cast<const float*>(query.data_ptr());
    p.key_ptr = static_cast<const float*>(key.data_ptr());
    p.value_ptr = static_cast<const float*>(value.data_ptr());
    p.output_ptr = static_cast<float*>(output.data_ptr());
    p.scale = scale;
    p.num_batches = query.shape()[0];
    p.num_heads = query.shape()[1];
    p.num_queries = query.shape()[2];
    p.num_keys = key.shape()[2];
    p.head_dim = p.head_dim_value = Width;
    p.q_strideM = p.k_strideM = p.v_strideM = Width;
    p.q_strideH = p.num_queries * Width;
    p.k_strideH = p.v_strideH = p.num_keys * Width;
    p.q_strideB = p.num_heads * p.q_strideH;
    p.k_strideB = p.v_strideB = p.num_heads * p.k_strideH;
    p.o_strideM = p.num_heads * Width;
    if (mask.shape()[3] != 1) {
        p.attn_bias_ptr = static_cast<const float*>(mask.data_ptr());
        p.bias_strideM = mask.shape()[2] == 1 ? 0 : mask.shape()[3];
        p.bias_strideH = mask.shape()[1] == 1 ? 0 : mask.shape()[2] * mask.shape()[3];
        p.bias_strideB =
            mask.shape()[0] == 1 ? 0 : mask.shape()[1] * mask.shape()[2] * mask.shape()[3];
    }
    constexpr int bytes = sizeof(typename Kernel::SharedStorage);
    if constexpr (bytes > 48 * 1024)
        check_cuda(cudaFuncSetAttribute(attention_kernel_batched_impl<Kernel>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    attention_kernel_batched_impl<Kernel>
        <<<p.getBlocksGrid(), p.getThreadsGrid(), bytes, stream>>>(p);
    check_cuda(cudaGetLastError());
}

void launch(Tensor query, Tensor key, Tensor value, Tensor mask, Tensor output, double scale) {
    require_same_shape(key, value);
    fp32_volume(query);
    fp32_volume(mask);
    fp32_volume(output);
    if (query.ndim() != 4 || key.ndim() != 4 || mask.ndim() != 4 || output.ndim() != 4 ||
        query.shape()[0] != key.shape()[0] || query.shape()[1] != key.shape()[1] ||
        query.shape()[3] != key.shape()[3] || output.shape()[0] != query.shape()[0] ||
        output.shape()[1] != query.shape()[2] || output.shape()[2] != query.shape()[1] ||
        output.shape()[3] != query.shape()[3] || !std::isfinite(scale) || scale <= 0)
        throw std::invalid_argument("Joy Echo attention shapes or scale are invalid");
    for (int axis = 0; axis < 4; ++axis)
        if (mask.shape()[axis] != 1 &&
            mask.shape()[axis] != (axis == 3 ? key.shape()[2] : query.shape()[axis]))
            throw std::invalid_argument("Joy Echo attention mask cannot broadcast");
    const auto stream = stream_for_device(query.device().device_id);
    switch (query.shape()[3]) {
    case 64:
        return attention<64>(query, key, value, mask, output, static_cast<float>(scale), stream);
    case 128:
        return attention<128>(query, key, value, mask, output, static_cast<float>(scale), stream);
    case 256:
        return attention<256, 32, 128, 65536>(query, key, value, mask, output,
                                              static_cast<float>(scale), stream);
    default:
        throw std::invalid_argument("Unsupported attention head width for Joy Echo");
    }
}
} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(joy_echo_attention_fp32, launch);
