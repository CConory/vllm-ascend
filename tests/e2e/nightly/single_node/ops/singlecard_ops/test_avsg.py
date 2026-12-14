# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.

"""Exercise the AVSG C++ extension with a CPU reference for paged KV and RoPE."""

import numpy as np
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import get_ascend_device_type  # noqa: E402
from vllm_ascend.device.hardware import AscendDeviceType  # noqa: E402
from vllm_ascend.utils import enable_custom_op  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def avsg_extension():
    if not torch.npu.is_available() or get_ascend_device_type() == AscendDeviceType._310P:
        pytest.skip("AVSG requires A2, A3 or A5")
    assert enable_custom_op(), "AVSG requires the compiled Ascend extension"


STEPS = 128
BLOCK_SIZE = 128
TOPK = 512
STATE_SIZE = 4096
KV_DIM = 512
ROPE_DIM = 64
SEED = 42


def random_step_indices(rng, initial_kv_lengths, q_lengths, steps=STEPS):
    """Generate all steps up front; -1 denotes unused topk positions."""
    cumulative_q = np.cumsum(q_lengths, dtype=np.int32)
    indices = np.full((steps, int(cumulative_q[-1]), 1, TOPK), -1, dtype=np.int32)
    kv_lengths = initial_kv_lengths[None, :] + np.arange(steps, dtype=np.int32)[:, None]
    for step in range(steps):
        row = 0
        for batch, q_length in enumerate(q_lengths):
            for query in range(int(q_length)):
                # Earlier queries in an MTP group cannot see later KV tokens.
                visible_kv = int(kv_lengths[step, batch] - q_length + query + 1)
                count = min(TOPK - (step + row) % 5, visible_kv)
                indices[step, row, 0, :count] = rng.choice(visible_kv, count, replace=False)
                row += 1
    return indices, kv_lengths, cumulative_q


def gather_paged_kv(cache, block_table, indices, q_lengths, valid_mask):
    """Gather in original TND/topk order, independently of match's hash state."""
    block_size = cache.shape[1]
    token_ids = indices[:, 0, :].astype(np.int64)
    mask = valid_mask[:, 0, :]
    batch_ids = np.repeat(np.arange(len(q_lengths)), q_lengths)
    rows = np.broadcast_to(batch_ids[:, None], token_ids.shape)[mask]
    tokens = token_ids[mask]
    block_ids = block_table[rows, tokens // block_size].astype(np.int64)
    physical_tokens = block_ids * block_size + tokens % block_size
    return cache.reshape(-1, cache.shape[-1])[physical_tokens].copy()


def to_npu(array, dtype=None, swapped=False):
    tensor = torch.from_numpy(array.copy()).to(device="npu", dtype=dtype)
    if not swapped:
        return tensor
    offloaded = torch_npu.empty_with_swapped_memory(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    offloaded.copy_(tensor)
    return offloaded


def _match_copy(rope, cache, table, status, indices, full_rope, full_cache, full_table, kv_seq, q_seq):
    seq, mapping, count = torch.ops._C_ascend.npu_avsg_match(
        table,
        status,
        indices,
        full_table,
        kv_seq,
        q_seq,
        selection_topk_block_size=1,
        kv_block_size=full_cache.shape[1],
    )
    torch.ops._C_ascend.npu_avsg_copy(rope, cache, full_rope, full_cache, q_seq, mapping, count)
    return seq, count


@pytest.mark.parametrize("shape", [(3, 1, 31), (2, 2, 1, 32)])
def test_avsg_meta(shape):
    ops = torch.ops._C_ascend
    with torch.device("meta"):
        table = torch.empty((2, 32), dtype=torch.int32)
        status = torch.empty((2, STATE_SIZE * 2), dtype=torch.int32)
        indices = torch.empty(shape, dtype=torch.int32)
        seq = torch.empty(2, dtype=torch.int32)
        args = (table, status, indices, table, seq, seq)
        outputs = ops.npu_avsg_match(*args)
        assert [t.shape for t in outputs] == [(2,), (*shape[:-1], 32, 2), shape[:-1]]
        functional = ops.npu_avsg_match_functional(*args)
        assert [t.shape for t in functional] == [t.shape for t in (*outputs, *args[:3])]
        assert all(t.is_meta and t.dtype == torch.int32 for t in (*outputs, *functional))
        rope = torch.empty((64, BLOCK_SIZE, ROPE_DIM), dtype=torch.bfloat16)
        cache = torch.empty((64, BLOCK_SIZE, KV_DIM), dtype=torch.bfloat16)
        copy_args = (rope, cache, rope, cache, seq, *outputs[1:])
        assert ops.npu_avsg_copy(*copy_args) is None
        new_rope, new_cache = ops.npu_avsg_copy_functional(*copy_args)
        assert new_rope.shape == rope.shape and new_cache.shape == cache.shape
        assert new_rope.dtype == new_cache.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "dtype,block_size,max_seq_len,mode,offload",
    [
        (torch.float16, 47, 8192, "eager", False),
        (torch.bfloat16, 48, 8192, "eager", False),
        (torch.float16, 128, 8192, "eager", False),
        (torch.float16, 256, 8192, "eager", True),
        (torch.float16, 768, 8192, "eager", True),
        (torch.bfloat16, 1536, 8192, "functional", False),
        (torch.float16, 128, 16384, "eager", True),
        (torch.bfloat16, 128, 8192, "functionalize", False),
        (torch.bfloat16, 128, 8192, "functional", True),
    ],
)
@torch.no_grad()
def test_avsg_multistep(dtype, block_size, max_seq_len, mode, offload):
    if offload and not hasattr(torch_npu, "empty_with_swapped_memory"):
        pytest.skip("torch_npu does not provide swapped memory")
    rng = np.random.default_rng(SEED)
    q_lengths = np.array([1, 2], dtype=np.int32)
    batch = len(q_lengths)
    initial_lengths = np.full(batch, max_seq_len - STEPS, dtype=np.int32)
    all_indices, kv_lengths, cumulative_q = random_step_indices(rng, initial_lengths, q_lengths)
    # The second step must reuse the first request's cached tokens.
    all_indices[1, 0] = all_indices[0, 0]
    full_blocks = batch * ((max_seq_len + block_size - 1) // block_size)
    selected_blocks = batch * ((STATE_SIZE + block_size - 1) // block_size)
    full_table = rng.permutation(full_blocks).astype(np.int32).reshape(batch, -1)
    full_table_npu = to_npu(full_table)
    table = to_npu(rng.permutation(selected_blocks).astype(np.int32).reshape(batch, -1))
    status = torch.full((batch, STATE_SIZE * 2), -1, dtype=torch.int32, device="npu")
    q_seq = to_npu(cumulative_q)

    # These values are represented exactly in both FP16 and BF16.
    full_kv = rng.integers(-128, 128, (full_blocks, block_size, KV_DIM), dtype=np.int16).astype(np.float16) / 16
    full_rope = rng.integers(-128, 128, (full_blocks, block_size, ROPE_DIM), dtype=np.int16).astype(np.float16) / 16
    full_kv_npu = to_npu(full_kv, dtype, swapped=offload)
    full_rope_npu = to_npu(full_rope, dtype, swapped=offload)
    cache = torch.zeros((selected_blocks, block_size, KV_DIM), dtype=dtype, device="npu")
    rope = torch.zeros((selected_blocks, block_size, ROPE_DIM), dtype=dtype, device="npu")
    run = torch.func.functionalize(_match_copy) if mode == "functionalize" else _match_copy
    ops = torch.ops._C_ascend

    for step, (original, lengths) in enumerate(zip(all_indices, kv_lengths)):
        indices = to_npu(original)
        kv_seq = to_npu(lengths)
        if mode == "functional":
            if step == 0:
                inputs = (table, status, indices, rope, cache)
                before = [t.clone() for t in inputs]
            seq, mapping, count, table, status, indices = ops.npu_avsg_match_functional(
                table,
                status,
                indices,
                full_table_npu,
                kv_seq,
                q_seq,
                selection_topk_block_size=1,
                kv_block_size=block_size,
            )
            rope, cache = ops.npu_avsg_copy_functional(rope, cache, full_rope_npu, full_kv_npu, q_seq, mapping, count)
            if step == 0:
                for old, snapshot, new in zip(inputs, before, (table, status, indices, rope, cache)):
                    torch.testing.assert_close(old, snapshot, rtol=0, atol=0)
                    assert old.data_ptr() != new.data_ptr()
        else:
            seq, count = run(
                rope, cache, table, status, indices, full_rope_npu, full_kv_npu, full_table_npu, kv_seq, q_seq
            )

        slots = indices.cpu().numpy()
        physical_table = table.cpu().numpy()
        valid = original >= 0
        misses = count.cpu().numpy().reshape(-1)
        hits = seq.cpu().numpy()
        copies_per_batch = np.add.reduceat(misses, [0, q_lengths[0]])
        valid_per_batch = np.add.reduceat(valid.sum(axis=(1, 2)), [0, q_lengths[0]])
        np.testing.assert_array_equal(hits + copies_per_batch, valid_per_batch)
        if step == 1:
            assert hits[0] > 0
        assert np.all((slots[valid] >= 0) & (slots[valid] < STATE_SIZE)), step
        assert np.all(slots[~valid] == -1), step
        assert np.all((physical_table >= 0) & (physical_table < selected_blocks)), step
        # Compare immediately, before the next call can evict or reuse these slots.
        for name, selected, full in (("KV", cache, full_kv), ("RoPE", rope, full_rope)):
            actual = gather_paged_kv(selected.cpu().float().numpy(), physical_table, slots, q_lengths, valid)
            expected = gather_paged_kv(full, full_table, original, q_lengths, valid)
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name} mismatch at step {step}")

    # The final physical page may have rows outside the logical hash table.
    tail = STATE_SIZE % block_size
    if tail:
        for selected in (cache, rope):
            padding = selected.cpu().float().numpy()[physical_table[:, -1], tail:]
            np.testing.assert_array_equal(padding, 0)
