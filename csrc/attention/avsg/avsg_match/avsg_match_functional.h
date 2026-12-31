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

#include "../avsg_functional.h"
#include "avsg_match_torch_adpt.h"

namespace vllm_ascend::avsg {

inline MatchOutputs functionalize_match(c10::DispatchKeySet, const at::Tensor& table,
    const at::Tensor& status, const at::Tensor& indices, const at::Tensor& full_table,
    const at::Tensor& kv_seq, const at::Tensor& q_seq, int64_t selection_topk_block_size, int64_t kv_block_size,
    const std::optional<at::Tensor>& resident_table)
{
    using namespace at::functionalization::impl;
    TORCH_CHECK(isFunctionalTensor(table) && isFunctionalTensor(status) && isFunctionalTensor(indices),
        "npu_avsg_match requires functionalized table, status and indices when functionalizing mutations");
    static const auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("_C_ascend::npu_avsg_match_functional", "")
        .typed<decltype(match_functional)>();
    FunctionalMatchOutputs outputs;
    {
        at::AutoDispatchSkipFunctionalize guard;
        outputs = op.call(unwrap(table), unwrap(status), unwrap(indices), unwrap(full_table),
            unwrap(kv_seq), unwrap(q_seq), selection_topk_block_size, kv_block_size,
            resident_table ? std::make_optional(unwrap(*resident_table)) : std::nullopt);
    }
    auto& [seq, mapping, count, next_table, next_status, next_indices] = outputs;
    commit(table, next_table);
    commit(status, next_status);
    commit(indices, next_indices);
    return {to_functional_tensor(seq), to_functional_tensor(mapping), to_functional_tensor(count)};
}

} // namespace vllm_ascend::avsg
