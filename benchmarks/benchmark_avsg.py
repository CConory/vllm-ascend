# SPDX-License-Identifier: Apache-2.0
"""Profile AVSG Match and Copy on a single Ascend NPU with a persistent selection cache.

Use --resident-tokens 0 128 256 1024 4096 8192 16384 to sweep resident tail sizes.
The zero point uses the original operator signature. Positive sizes require the Resident binding.
"""

import argparse
import csv
import json
import socket
import subprocess
import tempfile
from collections import defaultdict
from datetime import date
from functools import partial
from html import escape
from math import sqrt
from pathlib import Path
from statistics import fmean
from string import hexdigits

import numpy as np
import torch
import torch_npu
from torch_npu import profiler

from vllm_ascend.utils import enable_custom_op

BATCH_SIZE = 8
SEQ_LEN = 4
TOPK = 2048
STATE_SIZE = 8192
KV_LEN = 16384
BLOCK_SIZE = 128
HOT_BLOCKS = BATCH_SIZE * STATE_SIZE // BLOCK_SIZE
KV_DIM = 512
ROPE_DIM = 64
SEED = 42
DEFAULT_REUSE_RATE = 0.6


def make_indices(steps: int, reuse_rate: float, cross_seq_ratio: float | None) -> torch.Tensor:
    """Generate logical IDs up front. Match rewrites each step's input with slot IDs."""
    rng = np.random.default_rng(SEED)
    visible = KV_LEN - SEQ_LEN + 1
    indices = np.empty((steps, BATCH_SIZE, SEQ_LEN, 1, TOPK), dtype=np.int32)
    if cross_seq_ratio is not None:
        shared = round(TOPK * cross_seq_ratio)
        union = shared + SEQ_LEN * (TOPK - shared)
        for step in indices:
            for request in step:
                ids = rng.choice(visible, union, replace=False)
                request[:, 0, :shared] = ids[:shared]
                request[:, 0, shared:] = ids[shared:].reshape(SEQ_LEN, -1)
                for row in request:
                    rng.shuffle(row[0])
    else:
        # Sampling controls how many IDs we retain. Other IDs may also hit the persistent cache.
        keep = int(TOPK * reuse_rate)
        previous = np.tile(rng.choice(visible, TOPK, replace=False), (SEQ_LEN, 1))
        available = np.empty(visible, dtype=bool)
        for step in indices:
            current = step[0, :, 0]
            for query, row in enumerate(current):
                row[:keep] = rng.choice(previous[query - 1], keep, replace=False)
                available.fill(True)
                available[row[:keep]] = False
                row[keep:] = rng.choice(np.flatnonzero(available), TOPK - keep, replace=False)
                rng.shuffle(row)
            step[1:] = step[0]
            previous = current
    return torch.from_numpy(indices)


def make_caches(device: str, resident_sources: torch.Tensor | None = None):
    # All requests read the same full pages and own separate selection pages.
    full = torch.empty(KV_LEN // BLOCK_SIZE, BLOCK_SIZE, KV_DIM).uniform_(-5, 10).to(device="npu", dtype=torch.bfloat16)
    full_rope = full[..., :ROPE_DIM].contiguous()
    # Resident pages follow all Hot pages. Populate both buffers before profiling or offloading the source.
    shape = (HOT_BLOCKS + (resident_sources.numel() if resident_sources is not None else 0), BLOCK_SIZE)
    cache = full.new_zeros((*shape, KV_DIM))
    rope = full_rope.new_zeros((*shape, ROPE_DIM))
    if resident_sources is not None:
        pages = resident_sources.long().npu()
        cache[HOT_BLOCKS:].copy_(full.index_select(0, pages))
        rope[HOT_BLOCKS:].copy_(full_rope.index_select(0, pages))
    if device == "cpu":
        swapped = torch_npu.empty_with_swapped_memory(full.shape, dtype=full.dtype, device=full.device)
        swapped.copy_(full)
        full = swapped
    return rope, cache, full_rope, full


def profile_avsg(args, output: Path, resident_tokens: int) -> tuple[float, float, float]:
    """Keep cache state across warmup and measurement, collecting only measured iterations."""
    ops = torch.ops._C_ascend
    logical = make_indices(args.warmup + args.loop_times, args.reuse_rate, args.cross_seq_ratio)
    indices = logical.npu().unbind()
    table = torch.arange(HOT_BLOCKS, dtype=torch.int32, device="npu").view(BATCH_SIZE, -1)
    status = torch.full((BATCH_SIZE, 2 * STATE_SIZE), -1, dtype=torch.int32, device="npu")
    full_table = torch.randperm(KV_LEN // BLOCK_SIZE, dtype=torch.int32).repeat(BATCH_SIZE, 1)
    match = ops.npu_avsg_match
    resident_sources = None
    direct = None
    if resident_tokens:
        # Keep the logical table width fixed. Page 0 denotes absence only in the Resident table.
        blocks = resident_tokens // BLOCK_SIZE
        resident = torch.zeros_like(full_table)
        pages = torch.arange(BATCH_SIZE * blocks, dtype=torch.int32).view(BATCH_SIZE, blocks)
        resident[:, -blocks:] = HOT_BLOCKS + pages
        resident_sources = full_table[:, -blocks:].flatten()
        match = partial(match, resident_table=resident.npu())
        # Match counts only Hot hits and overwrites its input. Count direct hits on the original IDs.
        direct = (logical[args.warmup :] >= KV_LEN - resident_tokens).flatten(2).sum(-1)
    full_table = full_table.npu()
    kv_seq = torch.full((BATCH_SIZE,), KV_LEN, dtype=torch.int32, device="npu")
    q_seq = torch.arange(1, BATCH_SIZE + 1, dtype=torch.int32, device="npu") * SEQ_LEN
    caches = None if args.match_only else make_caches(args.device, resident_sources)

    def run_step(ids):
        hits, mapping, count = match(
            table, status, ids, full_table, kv_seq, q_seq, selection_topk_block_size=1, kv_block_size=BLOCK_SIZE
        )
        if caches is not None:
            ops.npu_avsg_copy(*caches, q_seq, mapping, count)
        return hits, count

    torch.npu.synchronize()
    config = profiler._ExperimentalConfig(
        export_type=profiler.ExportType.Text,
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
        experimental_config=config,
        on_trace_ready=profiler.tensorboard_trace_handler(str(output), analyse_flag=False),
    ) as prof:
        # Group the iterations into two profiler steps so step markers do not interrupt the kernels.
        for ids in indices[: args.warmup]:
            run_step(ids)
        torch.npu.synchronize()
        prof.step()
        results = [run_step(ids) for ids in indices[args.warmup :]]
        torch.npu.synchronize()
        prof.step()

    hits, counts = (torch.stack(values).cpu() for values in zip(*results))
    covered = hits + counts.flatten(2).sum(-1)
    if direct is not None:
        covered = covered + direct
    if not torch.all(covered == SEQ_LEN * TOPK):
        raise RuntimeError("Resident hits, Hot hits and copies must cover every requested token")
    total = args.loop_times * BATCH_SIZE * SEQ_LEN * TOPK
    direct_rate = float(direct.sum()) / total if direct is not None else 0.0
    return float(hits.sum()) / total, direct_rate, float(counts.sum()) / total


def export_profile(output: Path) -> Path:
    """Export CANN task durations directly, independent of host-to-device event correlation."""
    traces = list(output.glob("*_ascend_pt/PROF_*"))
    if len(traces) != 1:
        raise RuntimeError(f"Expected one CANN profile under {output}, found {len(traces)}")
    trace = traces[0]
    subprocess.run(["msprof", "--export=on", f"--output={trace}", "--type=text"], check=True)
    reports = list(trace.glob("mindstudio_profiler_output/op_summary_*.csv"))
    if len(reports) != 1:
        raise RuntimeError(f"Expected one op_summary CSV under {trace}, found {len(reports)}")
    print(f"Device tasks: {reports[0]}")
    return reports[0]


def read_durations(path: Path, iterations: int, match_only: bool) -> tuple[dict, str]:
    names = ["AvsgMatch"] if match_only else ["AvsgMatch", "AvsgCopy"]
    samples = {name: [] for name in names}
    device = "未知"
    with path.open(encoding="utf-8-sig", newline="") as report:
        reader = csv.DictReader(report)
        if not {"OP Type", "Task Duration(us)"}.issubset(reader.fieldnames or []):
            raise RuntimeError(f"Missing OP Type or Task Duration(us) in {path}")
        for row in reader:
            name = row["OP Type"].split("_", 1)[0]
            if name in samples:
                device = row.get("Device_id", device)
                samples[name].append(float(row["Task Duration(us)"]))
    stats = {}
    for name, values in samples.items():
        if len(values) != iterations:
            raise RuntimeError(f"Expected {iterations} {name} durations in {path}, found {len(values)}")
        if not np.isfinite(values).all() or min(values) <= 0:
            raise RuntimeError(f"Invalid {name} duration in {path}")
        stats[name] = {
            "calls": len(values),
            # Preserve full precision when combining multiple runs of the same commit.
            "mean_us": float(np.mean(values)),
            "std_us": float(np.std(values, ddof=0)),
            "p50_us": round(float(np.median(values)), 3),
            "p95_us": round(float(np.percentile(values, 95)), 3),
        }
    return stats, device


def resolve_commit(commit_id: str | None) -> str:
    """Allow an explicit operator revision when running from an exported build."""
    if not commit_id:
        commit_id = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True, stderr=subprocess.DEVNULL
        ).strip()
    if not 7 <= len(commit_id) <= 40 or any(c not in hexdigits for c in commit_id):
        raise ValueError("Expected a Git commit ID with 7 to 40 hexadecimal characters")
    return commit_id.lower()


def write_chart(path: Path, config: dict, rows: dict[str, list[float]]) -> None:
    """Draw one panel per metric with commit IDs on each horizontal axis."""
    panel = max(400, 108 * len(rows) + 40)
    width = 3 * panel + 32
    sampling = (
        f"Input reuse {config['reuse_rate']:.1%}"
        if config["reuse_rate"] is not None
        else f"Query overlap {config['cross_seq_ratio']:.1%}"
    )
    subtitle = (
        f"{config['npu']}   ·   {config['kv_device'].upper()} KV   ·   BS {BATCH_SIZE}   ·   Seq {SEQ_LEN}"
        f"   ·   TopK {TOPK}   ·   State {STATE_SIZE}   ·   {sampling}   ·   {config['iterations']} steps per run"
    )
    if config.get("resident_tokens"):
        subtitle += f"   ·   Resident {config['resident_tokens']} tokens/request"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="400" font-family="Arial, sans-serif"'
        f' fill="#193049"><rect width="100%" height="100%" fill="#f3f6fa"/>',
        '<text x="32" y="42" font-size="24" font-weight="bold">AVSG performance by commit</text>',
        f'<text x="32" y="70" font-size="15" fill="#47617a">{escape(subtitle)}</text>',
    ]
    reuse_label = "Hot hits / TopK (%)" if config.get("resident_tokens") else "Actual reuse (%)"
    metrics = [("Match mean (µs)", "#2464b4"), ("Copy mean (µs)", "#087f7a"), (reuse_label, "#8055b9")]
    for i, (label, color) in enumerate(metrics):
        limit = 100 if i == 2 else max(values[i] for values in rows.values())
        step = (panel - 56) / len(rows)
        svg.extend(
            [
                f'<g transform="translate({i * panel + 24},94)">',
                f'<rect width="{panel - 16}" height="282" rx="10" fill="white"/>',
                f'<text x="20" y="33" font-size="18" font-weight="bold">{label}</text>',
                f'<path d="M20 238 H{panel - 36}" stroke="#ced9e4"/>',
            ]
        )
        for j, (commit, values) in enumerate(rows.items()):
            x = 20 + (j + 0.5) * step
            height = 158 * values[i] / limit
            value = f"{values[i]:.3f}" + ("%" if i == 2 else "")
            svg.append(
                f'<g text-anchor="middle" font-size="14"><title>{escape(commit)} · {label} · {value}</title>'
                f'<rect x="{x - 29}" y="{238 - height}" width="58" height="{height}" fill="{color}" rx="3"/>'
                f'<text x="{x}" y="{228 - height}" font-weight="bold">{value}</text>'
                f'<text x="{x}" y="262" font-family="monospace">{escape(commit[:9])}</text></g>'
            )
        svg.append("</g>")
    path.write_text("\n".join([*svg, "</svg>"]), encoding="utf-8")


def collect_runs(output: Path, config: dict) -> dict[str, list[dict]]:
    """Read runs with the same inputs and recover dispersion from older profiler exports."""
    runs = defaultdict(list)
    match_only = config["kv_device"] is None
    expected_ops = {"AvsgMatch"} if match_only else {"AvsgMatch", "AvsgCopy"}
    for path in sorted(output.parent.glob("avsg_*/summary.json"), key=lambda p: p.stat().st_mtime_ns):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("config") != config or run["duration"].keys() != expected_ops:
            continue
        if any("std_us" not in stats for stats in run["duration"].values()):
            reports = list(path.parent.rglob("op_summary*.csv"))
            if len(reports) == 1:
                run["duration"], _ = read_durations(reports[0], config["iterations"], match_only)
        runs[run["commit_id"]].append(run)
    return runs


def pooled_duration(runs: list[dict], operator: str) -> tuple[float, float | None]:
    """Pool the within-run and between-run variances for equal-length runs."""
    stats = [run["duration"][operator] for run in runs]
    mean = fmean(item["mean_us"] for item in stats)
    if any("std_us" not in item for item in stats):
        return mean, None
    variance = fmean(item["std_us"] ** 2 + (item["mean_us"] - mean) ** 2 for item in stats)
    return mean, sqrt(variance)


def format_duration(mean: float, std: float | None) -> str:
    return f"{mean:.3f} ± {std:.3f}" if std is not None else f"{mean:.3f}（缺少标准差）"


def write_markdown(path: Path, config: dict, environment: dict, counts: dict[str, int], results: list[str]) -> None:
    shape = config["shape"]
    iterations = config["iterations"]
    if len(set(counts.values())) == 1:
        rounds = next(iter(counts.values()))
        schedule = f"{rounds} × {iterations}"
        coverage = f"每个提交测 {rounds} 轮"
        samples = f"每个提交、每个算子的 {rounds * iterations} 次调用"
    else:
        schedule = f"{min(counts.values())}–{max(counts.values())} × {iterations}"
        coverage = "、".join(f"`{commit[:9]}` 测 {n} 轮" for commit, n in counts.items())
        samples = "各提交、各算子在所有测量轮次中的全部调用"

    rate = config["reuse_rate"]
    if rate is None:
        label = "查询间重叠率"
        rate = config["cross_seq_ratio"]
        sampling = f"同一请求的任意两个查询共享 {round(shape['topk'] * rate):,} 个 TopK 索引。"
    else:
        label = "配置复用率"
        sampling = f"每步保留 {int(shape['topk'] * rate):,} 个 TopK 索引，其余随机采样。"
    storage = {"npu": "NPU", "cpu": "主机"}.get(config["kv_device"])
    cache = f"BF16 全量 KV 缓存驻留在 {storage} 上" if storage else "仅测试 Match，未执行 Copy"
    if tokens := config.get("resident_tokens"):
        cache += f"。每请求尾部驻留 {tokens:,} 个 token，实际复用率只计 Hot 命中，不含 Resident 直接命中"
    table = "\n".join(results)
    report = f"""# AVSG Match 与 Copy 性能对比

## 测试配置

| statesize | seqlen | topk | bs | {label} | 测试轮数 |
|---:|---:|---:|---:|---:|---:|
| {shape["statesize"]} | {shape["seqlen"]} | {shape["topk"]} | {shape["bs"]} | {rate * 100:g}% | {schedule} |

{coverage}，每轮预热 {config["warmup"]} 次后采集 {iterations} 次。

## 测试结果

| Commit ID | Match 耗时（μs） | Copy 耗时（μs） | 实际复用率 |
|---|---:|---:|---:|
{table}

耗时为 **均值 ± 总体标准差**，按{samples}计算。
数据取自 `msprof` 导出的 `op_summary_*.csv` 中的 `Task Duration(us)`，每次调用覆盖整个批次，预热数据不参与统计。

实际复用率为采集期间 Match 的累计命中数除以请求的 TopK 索引总数。随机采样的索引也可能命中缓存。

<details>
<summary>测试环境与输入细节</summary>

{environment["date"]} 在 `{environment["host"]}` 上采集数据，
使用 {config["npu"]} 物理卡 {environment["device"]}（逻辑卡 {config["device_id"]}）。
运行环境为 CANN {environment["cann"]}、PyTorch {environment["torch"]} 和 torch_npu {environment["torch_npu"]}。

{cache}，全量 KV 长度为 {config["kv_length"]:,}，块大小为 {BLOCK_SIZE}。随机种子为 {config["seed"]}，{sampling}

</details>
"""
    path.write_text(report, encoding="utf-8")
    print(f"Markdown report: {path}")


def write_comparison(output: Path, config: dict, environment: dict) -> None:
    runs = collect_runs(output, config)
    rows = {}
    results = []
    for commit, group in runs.items():
        match = pooled_duration(group, "AvsgMatch")
        reuse = fmean(run["actual_reuse_rate"] for run in group)
        copy_text = "—"
        if config["kv_device"] is not None:
            copy = pooled_duration(group, "AvsgCopy")
            copy_text = format_duration(*copy)
            rows[commit] = [match[0], copy[0], 100 * reuse]
        results.append(f"| `{commit[:9]}` | {format_duration(*match)} | {copy_text} | {reuse:.3%} |")
    counts = {commit: len(group) for commit, group in runs.items()}
    write_markdown(output / "avsg_performance.md", config, environment, counts, results)
    if not rows:
        return
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as report:
        writer = csv.writer(report)
        writer.writerow(["commit_id", "match_mean_us", "copy_mean_us", "actual_reuse_rate_pct"])
        for commit, values in rows.items():
            writer.writerow([commit, *(f"{value:.3f}" for value in values)])
    write_chart(output / "comparison.svg", config, rows)


def write_sweep(output: Path, summaries: list[dict]) -> None:
    """Compare only the points from this invocation, in the order requested."""
    path = output / "resident_sweep.csv"
    rows = []
    for run in summaries:
        stats = run["duration"]
        rows.append(
            {
                "commit_id": run["commit_id"],
                "resident_tokens": run["config"].get("resident_tokens", 0),
                "resident_hit_pct": 100 * run["resident_hit_rate"],
                "hot_hit_pct": 100 * run["actual_reuse_rate"],
                "copy_needed_pct": 100 * run["copy_rate"],
                "match_mean_us": stats["AvsgMatch"]["mean_us"],
                "copy_mean_us": stats.get("AvsgCopy", {}).get("mean_us"),
            }
        )
    with path.open("w", encoding="utf-8", newline="") as report:
        writer = csv.DictWriter(report, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Resident sweep: {path}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=10, help="Unprofiled iterations")
    parser.add_argument("--loop-times", type=int, default=100, help="Profiled iterations")
    parser.add_argument("--match-only", action="store_true", help="Skip AvsgCopy")
    parser.add_argument("--device", choices=("npu", "cpu"), default="npu", help="Full KV storage location")
    parser.add_argument("--device-id", type=int, default=0, help="Logical NPU index")
    parser.add_argument(
        "--resident-tokens",
        type=int,
        nargs="+",
        default=[0],
        metavar="N",
        help=f"Resident tail tokens per request (0..{KV_LEN}, step {BLOCK_SIZE}). "
        "Zero omits resident_table. Pass multiple sizes to sweep the same inputs.",
    )
    parser.add_argument("--commit-id", help="Commit used to build the operators (defaults to the checkout HEAD)")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument(
        "--reuse-rate", type=float, default=DEFAULT_REUSE_RATE, help="Fraction of IDs retained per step"
    )
    sampling.add_argument(
        "--cross-seq-ratio", type=float, help="Pairwise TopK overlap within each request, from 0 to 1"
    )
    parser.add_argument("--profiling-dir", type=Path, default=Path("benchmarks/results/avsg"))
    args = parser.parse_args()
    if any(not 0 <= n <= KV_LEN or n % BLOCK_SIZE for n in args.resident_tokens):
        parser.error(f"--resident-tokens must be multiples of {BLOCK_SIZE} in [0, {KV_LEN}]")
    if args.warmup < 0 or args.loop_times < 1:
        parser.error("--warmup must be non-negative and --loop-times must be positive")
    if not 0 <= args.reuse_rate <= 1:
        parser.error("--reuse-rate must be in [0, 1]")
    if args.cross_seq_ratio is not None and not 0 <= args.cross_seq_ratio <= 1:
        parser.error("--cross-seq-ratio must be in [0, 1]")
    try:
        commit_id = resolve_commit(args.commit_id)
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        parser.error(f"Provide the operator build revision with --commit-id ({error})")

    torch.npu.set_device(args.device_id)
    if not enable_custom_op():
        raise RuntimeError("Build and install the vLLM Ascend extension with AVSG operators first")
    summaries = []
    for tokens in args.resident_tokens:
        output, summary = run_benchmark(args, commit_id, tokens)
        summaries.append(summary)
    if len(summaries) > 1:
        write_sweep(output, summaries)


def run_benchmark(args, commit_id: str, resident_tokens: int) -> tuple[Path, dict]:
    # Reset the full page permutation and KV data along with the persistent Hot state.
    torch.manual_seed(SEED)
    args.profiling_dir.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="avsg_", dir=args.profiling_dir)).resolve()
    print(f"Profiling in {output}", flush=True)
    config = {
        "npu": torch.npu.get_device_name(args.device_id),
        "device_id": args.device_id,
        "shape": {"statesize": STATE_SIZE, "seqlen": SEQ_LEN, "topk": TOPK, "bs": BATCH_SIZE},
        "kv_length": KV_LEN,
        "kv_device": None if args.match_only else args.device,
        "seed": SEED,
        "warmup": args.warmup,
        "iterations": args.loop_times,
        "reuse_rate": args.reuse_rate if args.cross_seq_ratio is None else None,
        "cross_seq_ratio": args.cross_seq_ratio,
    }
    if resident_tokens:
        config["resident_tokens"] = resident_tokens
    print(f"Operator commit {commit_id}  {json.dumps(config)}", flush=True)
    actual_reuse_rate, resident_hit_rate, copy_rate = profile_avsg(args, output, resident_tokens)
    report = export_profile(output)
    durations, device = read_durations(report, args.loop_times, args.match_only)
    info_path = report.parents[2] / "profiler_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    environment = {
        "date": date.today().isoformat(),
        "host": socket.gethostname(),
        "device": device,
        "cann": info.get("cann_version", "未知"),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
    }
    summary = {
        "commit_id": commit_id,
        "config": config,
        "environment": environment,
        "actual_reuse_rate": actual_reuse_rate,
        "resident_hit_rate": resident_hit_rate,
        "copy_rate": copy_rate,
        "duration": durations,
    }
    result = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(result + "\n", encoding="utf-8")
    write_comparison(output, config, environment)
    print(result)
    return output, summary


if __name__ == "__main__":
    main()
