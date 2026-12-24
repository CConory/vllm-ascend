# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.

"""Exercise the AVSG C++ extension with a CPU reference for paged KV and RoPE."""

import numpy as np
import pytest
import torch

from .avsg_utils import BLOCK_SIZE, KV_DIM, ROPE_DIM, SEED, make_caches, make_selection, match_copy

torch_npu = pytest.importorskip("torch_npu")
pytestmark = pytest.mark.usefixtures("avsg_extension")

STEPS = 128
TOPK = 512
STATE_SIZE = 4096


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


def test_avsg_resident_meta():
    with torch.device("meta"):
        table = torch.empty((2, 4), dtype=torch.int32)
        status = torch.empty((2, 1024), dtype=torch.int32)
        indices = torch.empty((8, 1, 128), dtype=torch.int32)
        seq = torch.empty(2, dtype=torch.int32)
        args = (table, status, indices, table, seq, seq)
        kwargs = dict(selection_topk_block_size=1, kv_block_size=128, resident_table=table)
        outputs = torch.ops._C_ascend.npu_avsg_match(*args, **kwargs)
        assert [t.shape for t in outputs] == [(2,), (8, 1, 128, 2), (8, 1)]
        functional = torch.ops._C_ascend.npu_avsg_match_functional(*args, **kwargs)
        assert [t.shape for t in functional] == [t.shape for t in (*outputs, *args[:3])]


@pytest.mark.parametrize("mode", ["eager", "functional", "functionalize"])
def test_avsg_resident_hot_page_zero(mode):
    opts = {"dtype": torch.int32, "device": "npu"}
    hot = torch.tensor([[0]], **opts)
    status = torch.full((1, 256), -1, **opts)
    indices = torch.full((1, 1, 64), -1, **opts)
    indices[0, 0, :3] = torch.tensor([0, 7, 127], **opts)
    original = indices.clone()
    source = torch.tensor([[1]], **opts)
    resident = torch.zeros_like(source)
    length, end = torch.tensor([128], **opts), torch.tensor([1], **opts)
    ops = torch.ops._C_ascend

    def match(table, state, topk, pages):
        op = ops.npu_avsg_match_functional if mode == "functional" else ops.npu_avsg_match
        return op(table, state, topk, source, length, end, selection_topk_block_size=1, resident_table=pages)

    run = torch.func.functionalize(match) if mode == "functionalize" else match
    for step, page in enumerate((0, 0, 2)):
        resident.fill_(page)
        indices.copy_(original)
        result = run(hot, status, indices, resident)
        if mode == "functional":
            assert torch.equal(indices, original)
            hot, status, indices = result[3:]
        reuse, mapping, count = result[:3]
        assert (reuse.item(), count.item()) == [(0, 3), (3, 0), (0, 0)][step]
        assert indices[0, 0, :3].tolist() == [page * 128 + i for i in (0, 7, 127)]
        assert indices[0, 0, 3:].eq(-1).all()
        if not step:
            assert mapping[0, 0, :3].tolist() == [[128, 0], [135, 7], [255, 127]]


@pytest.mark.parametrize("mode", ["eager", "functional", "functionalize"])
@pytest.mark.parametrize(
    "resident_rows,status_shape,topk,error",
    [
        (1, (2, 256), 64, "resident_table"),
        (2, (1, 256), 64, "selection_kv_block_status"),
        (2, (2, 257), 64, "selection_kv_block_status"),
        (2, (2, 256), 32, "Invalid Resident Match geometry"),
    ],
)
def test_avsg_resident_rejects_invalid_tables(resident_rows, status_shape, topk, error, mode):
    table = torch.ones((2, 1), dtype=torch.int32, device="npu")
    ops = torch.ops._C_ascend
    match = ops.npu_avsg_match_functional if mode == "functional" else ops.npu_avsg_match
    if mode == "functionalize":
        match = torch.func.functionalize(match)
    with pytest.raises(RuntimeError, match=error):
        match(
            table,
            table.new_full(status_shape, -1),
            table.new_full((2, 1, topk), -1),
            table,
            table.new_tensor([128, 128]),
            table.new_tensor([1, 2]),
            selection_topk_block_size=1,
            resident_table=table[:resident_rows],
        )


@pytest.mark.parametrize("resident_cols", [1, 2])
@pytest.mark.parametrize("pages", [4, 64])
def test_avsg_resident_overrides_warm_hot(pages, resident_cols):
    # Both tokens are Hot. The middle step also has a Resident copy of the first page.
    opts = {"dtype": torch.int32, "device": "npu"}
    hot = torch.arange(pages, **opts).view(1, pages)
    source = torch.tensor([[1, 2]], **opts)
    resident = torch.zeros((1, resident_cols), **opts)
    status = torch.full((1, 2 * pages * 128), -1, **opts)
    logical = torch.full((1, 1, 64), -1, **opts)
    logical[0, 0, :5] = torch.tensor([7, -1, 129, -1, 130], **opts)
    lengths, ends = hot.new_tensor([130]), hot.new_tensor([1])
    slots = []
    for page, hits, misses in ((0, 0, 2), (pages + 1, 1, 0), (0, 2, 0)):
        resident[0, 0] = page
        selected = logical.clone()
        reuse, _, count = torch.ops._C_ascend.npu_avsg_match(
            hot, status, selected, source, lengths, ends, selection_topk_block_size=1, resident_table=resident
        )
        assert (reuse.item(), count.item()) == (hits, misses)
        if misses:
            slots = selected[0, 0, :2].tolist()
            assert len(set(slots)) == 2 and all(0 <= slot < pages * 128 for slot in slots)
        assert selected[0, 0, :2].tolist() == [page * 128 + 7 if page else slots[0], slots[1]]
        assert selected[0, 0, 2:].eq(-1).all()
        if page:
            # Only the Hot hit renews its lifetime.
            lifetimes = status[0, ::2] >> 24
            assert lifetimes[slots[0]].item() < lifetimes[slots[1]].item()


@pytest.mark.parametrize("pages", [4, 64])
@pytest.mark.parametrize("resident_cols", [3, 5])
def test_avsg_resident_mtp_replay(pages, resident_cols):
    block, topk = 128, 64
    opts = {"dtype": torch.int32, "device": "npu"}
    # Resident rows may be narrower or wider than the source table.
    start = 4 * pages
    hot = torch.arange(start, **opts).view(4, pages)
    source = torch.arange(1, 17, **opts).view(4, 4)
    resident = torch.zeros((4, resident_cols), **opts)
    resident[0, :3] = torch.arange(start, start + 3, **opts)
    resident[1, 0] = start + 3
    status = torch.full((4, 2 * pages * block), -1, **opts)
    ends = torch.tensor([4, 8, 12, 16], **opts)
    lengths = torch.full((4,), 260, **opts)
    logical = torch.full((16, 1, topk), -1, **opts)
    logical[:, 0, :7] = torch.tensor([7, -1, 129, 256, 257, 258, 259], **opts)
    selected = torch.empty_like(logical)
    full = torch.randint(
        -110, 110, (17, block, 656), generator=torch.Generator().manual_seed(SEED), dtype=torch.int8
    ).npu()
    cache = torch.full((start + 4, block, 656), 125, device="npu", dtype=torch.int8)
    cache[start : start + 3].copy_(full[1:4])
    cache[start + 3].copy_(full[5])

    def step():
        selected.copy_(logical)
        reuse, mapping, counts = torch.ops._C_ascend.npu_avsg_match(
            hot, status, selected, source, lengths, ends, selection_topk_block_size=1, resident_table=resident
        )
        torch.ops._C_ascend.npu_avsg_copy(cache[:, :, :0], cache, full[:, :, :0], full, ends, mapping, counts)
        return reuse, mapping, counts

    step()
    graph = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(graph):
        reuse, mapping, counts = step()
    status.fill_(-1)
    graph.replay()
    assert counts[12:].sum().item() > 0

    # Drop the fourth request without changing the graph or clearing its old copy plan.
    ends[-1] = 12
    lengths[-1] = 0
    status.fill_(-1)
    cache[3 * pages : start].fill_(125)
    for value in (117, 118):
        # Reject the three draft positions and reuse them with different payloads.
        full[11, 1:4].fill_(value)
        graph.replay()
        assert reuse[0].item() == reuse[-1].item() == 0
        assert counts[:4].sum().item() == 0
        assert torch.all(mapping[12:] == -1).item()
        assert torch.equal(selected[12:], logical[12:])
        assert torch.all(cache[3 * pages : start] == 125).item()
        assert torch.all(status[-1] == -1).item()
        actual, reference = cache.cpu().flatten(0, 1), full.cpu().flatten(0, 1)
        for row, output in enumerate(selected.cpu()[:12, 0]):
            b, q = divmod(row, 4)
            tokens = [7, 129, 256, 257, 258, 259][: 3 + q]
            for token, dst in zip(tokens, output.tolist()):
                page, offset = divmod(token, block)
                if resident[b, page].item() > 0:
                    assert dst == resident[b, page].item() * block + offset
                else:
                    assert dst // block in hot[b].tolist()
                assert torch.equal(actual[dst], reference[source[b, page].item() * block + offset])
            assert output[len(tokens) :].eq(-1).all()

    # No live queries, even for the three requests with nonzero KV lengths.
    ends.zero_()
    previous_status, previous_cache = status.clone(), cache.clone()
    graph.replay()
    assert torch.all(reuse == 0).item()
    assert torch.all(mapping == -1).item()
    assert torch.equal(selected, logical)
    assert torch.equal(status, previous_status)
    assert torch.equal(cache, previous_cache)


@pytest.mark.parametrize(
    "dtype,block_size,max_seq_len,mode,offload",
    [
        (torch.float16, 128, 8192, "eager", False),
        (torch.float16, 256, 8192, "eager", True),
        (torch.float16, 128, 16384, "eager", True),
        (torch.bfloat16, 128, 8192, "functionalize", False),
        (torch.bfloat16, 128, 8192, "functional", True),
    ],
)
def test_avsg_multistep(dtype, block_size, max_seq_len, mode, offload):
    _check_multistep(dtype, block_size, max_seq_len, mode, offload)


@pytest.mark.parametrize("pad_t", [False, True])
def test_avsg_tnd_multistep(pad_t):
    _check_multistep(torch.bfloat16, BLOCK_SIZE, 8192, "eager", False, pad_t=pad_t)


@torch.no_grad()
def _check_multistep(dtype, block_size, max_seq_len, mode, offload, pad_t=False):
    if offload and not hasattr(torch_npu, "empty_with_swapped_memory"):
        pytest.skip("torch_npu does not provide swapped memory")
    rng = np.random.default_rng(SEED)
    q_lengths = np.array([1, 2], dtype=np.int32)
    batch = len(q_lengths)
    initial_lengths = np.full(batch, max_seq_len - STEPS, dtype=np.int32)
    all_indices, kv_lengths, cumulative_q = random_step_indices(rng, initial_lengths, q_lengths)
    # The second step must reuse the first request's cached tokens.
    all_indices[1, 0] = all_indices[0, 0]
    full_blocks = batch * max_seq_len // block_size
    selected_blocks = batch * STATE_SIZE // block_size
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
    run = torch.func.functionalize(match_copy) if mode == "functionalize" else match_copy
    ops = torch.ops._C_ascend

    for step, (original, lengths) in enumerate(zip(all_indices, kv_lengths)):
        # Only the first cumulative_q[-1] rows are active, even with a padded T dimension.
        padded = np.pad(original, ((0, step % 11), (0, 0), (0, 0)), constant_values=-1) if pad_t else original
        indices = to_npu(padded)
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

        slots = indices.cpu().numpy()[: len(original)]
        physical_table = table.cpu().numpy()
        valid = original >= 0
        misses = count.cpu().numpy()[: len(original)].reshape(-1)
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


def test_avsg_zero_query_lengths():
    """Padded rows must not schedule copies when all requests have zero queries."""
    batch = 8
    rope, cache, table, status = make_selection(batch, STATE_SIZE, rope_dim=1)
    full_rope, full_cache = make_caches(batch, rope_dim=1)
    full_table = torch.arange(batch, dtype=torch.int32, device="npu").view(batch, 1)
    lengths = torch.zeros(batch, dtype=torch.int32, device="npu")
    indices = torch.zeros((batch * 2, 1, 2048), dtype=torch.int32, device="npu")
    hits, _ = match_copy(rope, cache, table, status, indices, full_rope, full_cache, full_table, lengths, lengths)
    assert hits.cpu().tolist() == [0] * batch
    assert (status.cpu() == -1).all()
    assert torch.count_nonzero(cache.cpu()) == torch.count_nonzero(rope.cpu()) == 0


@pytest.mark.parametrize("rope_dim", [ROPE_DIM, 1], ids=["separate-rope", "kv-only"])
def test_avsg_mtp_rejected_token(rope_dim):
    """A rejected draft token is rewritten at the same position on the next step."""
    rope, cache, table, status = make_selection(1, STATE_SIZE, rope_dim=rope_dim)
    full_rope, full_cache = make_caches(2, rope_dim=rope_dim)
    # The Copy schema requires tensors even for models with no separate RoPE.
    if rope_dim == 1:
        full_rope.zero_()
    full_table = torch.tensor([[1, 0]], dtype=torch.int32, device="npu")
    q_seq = torch.tensor([2], dtype=torch.int32, device="npu")
    for step in range(2):
        if step:
            # Logical token 128 belongs to physical block 0.
            full_cache[0, 0].add_(1)
            if rope_dim > 1:
                full_rope[0, 0].add_(1)
        kv_seq = torch.tensor([129 + step], dtype=torch.int32, device="npu")
        ids = torch.full((2, 1, 2048), -1, dtype=torch.int32)
        ids[0, 0, :2] = torch.tensor([127, 126 + 2 * step])
        ids[1, 0, :2] = torch.tensor([127, 128 + step])
        indices = ids.to("npu")
        match_copy(rope, cache, table, status, indices, full_rope, full_cache, full_table, kv_seq, q_seq)
        slots = indices.cpu()[:, 0, :2].long()
        tokens = ids[:, 0, :2].long()
        blocks = full_table.cpu()[0, tokens // BLOCK_SIZE]
        for selected, full in ((cache, full_cache), (rope, full_rope)):
            expected = full.cpu()[blocks, tokens % BLOCK_SIZE]
            torch.testing.assert_close(selected.cpu().flatten(0, 1)[slots], expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch,slots", [(1, 8192), (32, 8192), (1, 16384), (1, 32768)])
def test_avsg_reuse_after_topk_permutation(batch, slots):
    """A fitting working set must survive collisions and changes in TopK order."""
    block, topk, queries, cols = 128, 2048, 4, 1024
    rows, pages = batch * queries, slots // block
    opts = {"device": "npu", "dtype": torch.int32}
    source = torch.arange(1, batch * cols + 1, **opts).view(batch, cols)
    hot = torch.arange(1, batch * pages + 1, **opts).view(batch, pages)
    resident = torch.zeros_like(source)
    status = torch.full((batch, 2 * slots), -1, **opts)
    ends = torch.arange(queries, rows + 1, queries, **opts)
    lengths = torch.full_like(ends, cols * block)
    if batch == 1:
        # Four disjoint queries fill 8K and can overflow a single shard.
        order = torch.randperm(cols * block - queries, generator=torch.Generator().manual_seed(SEED))
        tokens = order[: rows * topk].view(rows, topk)
    else:
        # Sixteen distinct tokens share each of the original low-bit bucket indices.
        i = torch.arange(topk)
        tokens = (i % block + (i // block) * slots).repeat(rows, 1)
    cache = torch.full(((batch * pages + 1) * block,), -1, dtype=torch.int64)
    for step in range(3 if batch == 1 else 2):
        logical = tokens.roll(step * 17, dims=1)
        if step == 2:
            # Place a new miss before hits in later queries, even when all 8192 slots are occupied.
            logical[0, 0] = order[rows * topk]
        selected = logical.to(**opts).view(rows, 1, topk)
        reuse, pairs, counts = torch.ops._C_ascend.npu_avsg_match(
            hot, status, selected, source, lengths, ends, selection_topk_block_size=1, resident_table=resident
        )
        assert torch.equal(reuse.view(-1) + counts.view(batch, -1).sum(1), torch.full_like(ends, queries * topk))
        valid = torch.arange(topk) < counts.cpu().view(rows, 1)
        src, dst = pairs.cpu().view(rows, topk, 2)[valid].long().unbind(1)
        assert counts.sum().item() == len(dst) == (batch * tokens.unique().numel(), 0, 1)[step]
        assert dst.unique().numel() == len(dst) and (dst >= block).all()
        cache[dst] = src
        expected = logical + (torch.arange(rows)[:, None] // queries * cols + 1) * block
        positions = selected.cpu().view(rows, topk).long()
        assert (positions >= block).all()
        assert torch.equal(cache[positions], expected)


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize(
    "tokens,expected_counts",
    [([0, 128], [0, 1]), ([128, 0], [1, 0]), ([0, 129, 129, 0], [0, 1, 0, 0]), ([129, 0, 129, 0], [1, 0, 0, 0])],
)
def test_avsg_full_hot_reuse(resident, tokens, expected_counts):
    # Only slots 0 and 1 are cold. Token 0 must survive the step, even when
    # the miss comes first. Token 129 aliases 1 and must be copied only once.
    hot = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    table = torch.arange(3, dtype=torch.int32, device="npu").view(1, 3)
    status = hot.new_full((1, 256), -1)
    full = torch.randint(
        -128, 128, (3, 128, 656), dtype=torch.int8, generator=torch.Generator().manual_seed(SEED)
    ).npu()
    cache = torch.zeros_like(full[:2])
    cache[1].copy_(full[2])
    resident_table = hot.new_tensor([[0, 0, 1]]) if resident else None

    def step(indices, length):
        ends = hot.new_tensor([indices.size(0)])
        reuse, mapping, counts = torch.ops._C_ascend.npu_avsg_match(
            hot,
            status,
            indices,
            table,
            hot.new_tensor([length]),
            ends,
            selection_topk_block_size=1,
            resident_table=resident_table,
        )
        torch.ops._C_ascend.npu_avsg_copy(cache[:, :, :0], cache, full[:, :, :0], full, ends, mapping, counts)
        return reuse, counts

    warm = torch.arange(128, dtype=torch.int32, device="npu").view(1, 1, 128)
    step(warm.clone(), 128)
    warm[0, 0, :2] = -1
    for length in range(129, 137):
        step(warm.clone(), length)

    indices = hot.new_full((len(tokens), 1, 64), -1)
    indices[:, 0, 0] = hot.new_tensor(tokens)
    if resident:
        # Token 257 aliases the eviction candidate modulo 128 but lives on a Resident page.
        indices[:, 0, 1] = 257
    reuse, counts = step(indices, 257 + len(tokens))
    assert reuse.item() == len(tokens) - 1
    assert counts.flatten().tolist() == expected_counts
    rows = indices[:, 0, 0].cpu().long()
    assert rows.tolist() == [int(token != 0) for token in tokens]
    assert torch.equal(cache.cpu().flatten(0, 1)[rows], full.cpu().flatten(0, 1)[tokens])
    if resident:
        assert indices[:, 0, 1].tolist() == [129] * len(tokens)
    width = 2 if resident else 1
    assert indices[:, 0, width:].eq(-1).all().item()


@pytest.mark.parametrize(
    "dtype,kv_width,rope_width,src_kv,src_rope,dst_kv,dst_rope",
    [
        (torch.bfloat16, KV_DIM, ROPE_DIM, 128, 128, 256, 536),
        (torch.bfloat16, KV_DIM, ROPE_DIM, 384, 512, 256, 536),
        (torch.int8, 656, 0, 128, 128, 256, 256),
    ],
)
def test_avsg_copy_strided_destinations(dtype, kv_width, rope_width, src_kv, src_rope, dst_kv, dst_rope):
    src = torch.tensor([0, 128, 511, 258, 129])
    dst = torch.tensor([511, 127, 128, 384, 256])
    generator = torch.Generator().manual_seed(SEED)

    def make_cache(width, src_pitch, dst_pitch):
        # Use distinct offsets and retain the neighboring layer's data in the gaps.
        full = torch.randint(-100, 100, (3 + 4 * src_pitch, width), dtype=dtype, generator=generator)
        expected = torch.randint(-100, 100, (5 + 4 * dst_pitch + 7, width), dtype=dtype, generator=generator)
        shape = (4, BLOCK_SIZE, width)
        source = full.npu().as_strided(shape, (src_pitch * width, width, 1), 3 * width)
        slab = expected.npu()
        view = slab.as_strided(shape, (dst_pitch * width, width, 1), 5 * width)
        expected[5 + (dst // BLOCK_SIZE) * dst_pitch + dst % BLOCK_SIZE] = full[
            3 + (src // BLOCK_SIZE) * src_pitch + src % BLOCK_SIZE
        ]
        return view, source, slab, expected

    cache, full_cache, kv_slab, expected_kv = make_cache(kv_width, src_kv, dst_kv)
    if rope_width:
        rope, full_rope, rope_slab, expected_rope = make_cache(rope_width, src_rope, dst_rope)
    else:
        rope, full_rope = cache[:, :, :0], full_cache[:, :, :0]
    pairs = torch.stack((src, dst), dim=1).int().view(1, 1, -1, 2).npu()
    ends = torch.ones(1, device="npu", dtype=torch.int32)
    counts = torch.full((1, 1), src.numel(), device="npu", dtype=torch.int32)
    torch.ops._C_ascend.npu_avsg_copy(rope, cache, full_rope, full_cache, ends, pairs, counts)
    if rope_width:
        assert torch.equal(rope_slab.cpu(), expected_rope)
    assert torch.equal(kv_slab.cpu(), expected_kv)


@pytest.mark.parametrize("component", ["kv", "rope"])
@pytest.mark.parametrize("layout", ["broadcast", "overlapping_pages", "unpacked_rows", "unpacked_channels"])
def test_avsg_copy_rejects_invalid_destination(component, layout):
    def destination(name, width):
        shape = (2, BLOCK_SIZE, width)
        if name != component:
            return torch.empty(shape, dtype=torch.bfloat16, device="npu")
        buf = torch.empty((2, BLOCK_SIZE, width * 2), dtype=torch.bfloat16, device="npu")
        if layout == "broadcast":
            return buf.flatten()[:1].expand(shape)
        if layout == "overlapping_pages":
            return buf.as_strided(shape, ((BLOCK_SIZE - 1) * width, width, 1))
        if layout == "unpacked_channels":
            return buf[:, :, ::2]
        return buf[:, :, :width]

    rope = destination("rope", ROPE_DIM)
    cache = destination("kv", KV_DIM)
    ends = torch.ones(1, device="npu", dtype=torch.int32)
    mapping = ends.new_zeros((1, 1, 1, 2))
    counts = ends.new_zeros((1, 1))
    full_rope, full_cache = rope.new_empty(rope.shape), cache.new_empty(cache.shape)
    with pytest.raises(RuntimeError, match="Hot pages require packed rows and non-overlapping page strides"):
        torch.ops._C_ascend.npu_avsg_copy(rope, cache, full_rope, full_cache, ends, mapping, counts)
