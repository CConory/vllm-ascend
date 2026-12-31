# AVSG cache matching and copying

AVSG uses a smaller selection cache to serve sparse attention from a full paged KV cache.
`npu_avsg_match` looks up selected tokens and produces a copy plan for cache misses.
`npu_avsg_copy` applies that plan to both KV and RoPE. Keep the selection cache, block
table and status together across steps. Reset status to `-1` when starting a fresh cache.

## Build and load

The standard vLLM Ascend build includes both operators on A2, A3 and A5.
To build just the CANN operator package, run the following from the repository root
in a configured CANN environment. Replace `ascend910b` with `ascend910_93` or
`ascend950` for A3 or A5. Either operator can also be selected individually.

```bash
cd csrc
bash build.sh --pkg --ops=avsg_match,avsg_copy --soc=ascend910b
```

The PyTorch entry points require the matching `vllm_ascend_C` extension and the installed
custom operator package. Use the standard vLLM Ascend build for end-to-end testing.
No separate `custom_ops` Python package is required.

## PyTorch interface

The following example selects individual tokens with 128-token KV blocks on the NPU.
It assumes that request 0's logical page 1 is already in physical page 5 of the
selection cache. Reserve that page outside the Hot pages used for refills.

```python
import torch

from vllm_ascend.utils import enable_custom_op

if not enable_custom_op():
    raise RuntimeError("The Ascend extension is unavailable")

ops = torch.ops._C_ascend
resident_table = torch.zeros_like(full_kv_block_table)
resident_table[0, 1] = 5
selection_kv_actual_seq, mapping, count = ops.npu_avsg_match(
    selection_kv_block_table,
    selection_kv_block_status,
    selection_topk_indices,
    full_kv_block_table,
    full_kv_actual_seq,
    full_q_actual_seq,
    selection_topk_block_size=1,
    kv_block_size=128,
    resident_table=resident_table,
)
ops.npu_avsg_copy(
    selection_k_rope,
    selection_kv_cache,
    full_k_rope,
    full_kv_cache,
    full_q_actual_seq,
    mapping,
    count,
)
```

### Match

All tensor inputs and outputs are `int32`. The first three inputs are mutable.

| Input | Shape and meaning |
| --- | --- |
| `selection_kv_block_table` | `[B, S]` selection block IDs for each request |
| `selection_kv_block_status` | `[B, 2 * capacity]` persistent state, where `capacity = S * kv_block_size` is a power of two |
| `selection_topk_indices` | `[T, 1, K]` or `[B, Q, 1, K]` logical indices rewritten as selection slots by default, or physical KV row indices in Resident mode |
| `full_kv_block_table` | `[B, F]` full-cache block IDs |
| `full_kv_actual_seq` | `[B]` per-request KV lengths |
| `full_q_actual_seq` | `[B]` cumulative query lengths, for example `[1, 3]` for two requests with one and two queries |
| `resident_table` | Optional keyword, default `None`. Contiguous `int32` tensor of shape `[B, R]` in request order. Each positive entry is a physical page ID. Zero means the page is absent. |

Keyword-only arguments default to `selection_topk_block_size=64` and `kv_block_size=128`.
The KV block size must be a power of two and a multiple of the selection block size.
For `K > 32`, set `selection_topk_block_size=1`. The maximum K is 2048.

Omit `resident_table` or pass `None` for Hot-only matching. Passing a table, even an
all-zero table, enables Resident mode. Its width `R > 0` may differ from `F`.
Match looks up missing pages in Hot and plans copies only for Hot misses.
Use contiguous page tables and a common cache layout with `kv_block_size` rows
between consecutive physical pages. In the example, token 130 maps to row
`5 * 128 + 2 = 642`. Hot page 0 remains valid.

Resident mode requires `selection_topk_block_size=1`, a capacity of at most 8192
slots and a positive `K` divisible by 64 that divides the capacity. Within each
active query, Match preserves the order of valid indices and pads with `-1`.
Pass the same cumulative query lengths to Match and Copy. With `[4, 8, 12, 12]`
in a 16-row graph, only the first 12 rows have valid results.

Match returns the per-request reuse counts, the copy mapping and the number of valid
mapping entries per query and head. For indices shaped `[..., K]`, the mapping has
shape `[..., ceil(K / 4) * 4, 2]` and the count has shape `[...]`. Pass both directly
to Copy. Only the first `count` pairs of each row are valid.

### Copy and functional variants

Copy updates `selection_k_rope` and `selection_kv_cache` in place and returns `None`.
Caches use `[blocks, kv_block_size, channels]` and a common FP16, BF16 or INT8 dtype.
Full and selection caches must agree on block size and on each corresponding channel
width. RoPE supports up to 64 channels and KV up to 1024.

- `npu_avsg_match_functional` returns the three Match results followed by updated
  copies of the table, status and indices in that order.
- `npu_avsg_copy_functional` returns updated RoPE and KV cache copies in that order.

Both functional variants leave the original tensors unchanged. All four operators
provide Meta kernels. The two mutable operators support PyTorch Functionalize.

## Validation

Run the [single-card tests](../../../tests/e2e/nightly/single_node/ops/singlecard_ops/test_avsg.py)
from the repository root on a supported NPU.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_avsg.py
```

## Profile Match and Copy

After installing the operators, make sure CANN's `msprof` is on your `PATH`.
Run the [AVSG benchmark](../../../benchmarks/benchmark_avsg.py) from the repository
root on a single NPU. The workload uses 8 requests, 4 query
tokens per request, 2,048 indices per query and 8,192 selection slots per request.
The full KV length is 16,384 with 128 tokens per block.

```bash
python benchmarks/benchmark_avsg.py --reuse-rate 0.6
python benchmarks/benchmark_avsg.py --match-only
```

The default run keeps the BF16 KV cache on the NPU. Use `--device cpu` for
host-backed full KV storage. The selection cache stays on the NPU across steps.
The benchmark generates logical indices before profiling. The default
`--reuse-rate 0.6` retains 60% of the previous query's IDs across steps,
rounded down to 1,228 IDs. Other sampled IDs can also hit the persistent cache.
The measured reuse rate is the sum of Match hits divided by the total number
of requested IDs during the measured iterations. For fresh queries with 50%
pairwise overlap within each request, use `--cross-seq-ratio 0.5` in place of
`--reuse-rate`.

The profiler records 100 iterations after 10 warmup iterations. Adjust these with
`--loop-times` and `--warmup`. Each run creates a new directory under
`benchmarks/results/avsg/` or the path supplied to `--profiling-dir`. Its
`summary.json` records the operator commit, environment, input settings including
`config.reuse_rate`, and measured `actual_reuse_rate`. For each operator it includes
the mean, population standard deviation, p50 and p95 of `Task Duration(us)` from
the `msprof` export `op_summary_*.csv`. Each sample covers one invocation over the
entire batch.

The script automatically writes `avsg_performance.md` in the new run directory
and prints its path. The first table shows the workload and number of runs.
The second lists one row per commit with Match and Copy durations in µs
(mean ± population standard deviation) and the measured reuse percentage.
Match-only runs are grouped separately and show `—` for Copy.

### Compare commits

Build and load each revision's operators, then run the same benchmark on an idle
NPU with a shared `--profiling-dir`. The commit ID defaults to the checkout's
`HEAD`. For an exported build or an operator built from another checkout,
pass its Git revision explicitly with `--commit-id`.

```bash
python benchmarks/benchmark_avsg.py --commit-id "$(git rev-parse HEAD)" \
    --reuse-rate 0.6 --profiling-dir /tmp/avsg-comparison
```

The latest report includes all runs with matching settings under the same
`--profiling-dir`. For example, running each commit three times with the defaults
gives 300 measured calls per operator per commit. The report pools all calls
across those runs. For older summaries without a standard deviation, the script
recovers it from the original `op_summary*.csv` when available.

Each paired run also writes `comparison.csv` and `comparison.svg` in its own
run directory. The CSV indexes mean Match duration (µs), mean Copy duration (µs)
and observed reuse (%) by commit ID. The chart uses commit IDs on the horizontal
axis.
