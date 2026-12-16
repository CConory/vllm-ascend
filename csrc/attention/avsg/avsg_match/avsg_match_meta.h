/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <ATen/ATen.h>
#include <optional>

namespace vllm_ascend::avsg {

using MatchOutputs = std::tuple<at::Tensor, at::Tensor, at::Tensor>;
using FunctionalMatchOutputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

// The NPU and Meta kernels share the shape contract with AvsgMatch InferShape.
inline MatchOutputs allocate_match_outputs(const at::Tensor& indices, const at::Tensor& kv_seq)
{
    constexpr int64_t alignment = 4;
    const auto topk = indices.sym_size(-1);
    const auto count_shape = indices.sym_sizes().slice(0, indices.dim() - 1);
    c10::SymDimVector mapping_shape(count_shape.begin(), count_shape.end());
    mapping_shape.push_back((topk + alignment - 1) / alignment * alignment);
    mapping_shape.push_back(2);
    return {at::empty_symint(kv_seq.sym_sizes(), indices.options()),
            at::empty_symint(mapping_shape, indices.options()),
            at::empty_symint(count_shape, indices.options())};
}

inline MatchOutputs match_meta(const at::Tensor&, const at::Tensor&, const at::Tensor& indices,
    const at::Tensor&, const at::Tensor& kv_seq, const at::Tensor&, int64_t, int64_t,
    const std::optional<at::Tensor>&)
{
    return allocate_match_outputs(indices, kv_seq);
}

inline FunctionalMatchOutputs match_functional_meta(const at::Tensor& table, const at::Tensor& status,
    const at::Tensor& indices, const at::Tensor&, const at::Tensor& kv_seq, const at::Tensor&, int64_t, int64_t,
    const std::optional<at::Tensor>&)
{
    return std::tuple_cat(allocate_match_outputs(indices, kv_seq),
        std::make_tuple(at::empty_like(table), at::empty_like(status), at::empty_like(indices)));
}

} // namespace vllm_ascend::avsg
