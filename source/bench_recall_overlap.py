import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass

import torch

from freekv.infer_state import InferState


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def parse_dtype(name: str) -> torch.dtype:
    table = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = name.lower()
    if key not in table:
        raise ValueError(f"Unsupported dtype: {name}")
    return table[key]


@dataclass
class BenchContext:
    state: InferState
    layer_idx: int
    batch_size: int
    eids: torch.Tensor
    rids: torch.Tensor
    device: torch.device
    transfer_pages: int
    transfer_bytes: int
    compute_input: torch.Tensor
    compute_weight: torch.Tensor
    compute_repeats: int


def build_state(args) -> BenchContext:
    device = torch.device(args.device)
    dtype = parse_dtype(args.dtype)

    if args.page_size <= 0:
        raise ValueError("--page-size must be positive")
    if args.prefill_tokens <= args.page_size:
        raise ValueError("--prefill-tokens must be larger than --page-size")
    if args.budget_tokens % args.page_size != 0:
        raise ValueError("--budget-tokens must be divisible by --page-size")
    if args.sink_tokens % args.page_size != 0:
        raise ValueError("--sink-tokens must be divisible by --page-size")
    if args.recent_tokens % args.page_size != 0:
        raise ValueError("--recent-tokens must be divisible by --page-size")

    page_budget = args.budget_tokens // args.page_size
    n_sink_pages = args.sink_tokens // args.page_size
    n_win_pages = args.recent_tokens // args.page_size
    if page_budget <= n_sink_pages + n_win_pages + 1:
        raise ValueError(
            "--budget-tokens must leave at least one retrieved page beyond sink/recent"
        )

    prefill_pages = ceil_div(args.prefill_tokens, args.page_size)
    if prefill_pages <= page_budget:
        raise ValueError(
            "--prefill-tokens must exceed the GPU budget so recall can happen"
        )

    # One extra decode page may be allocated when the last prefill page is full.
    decode_extra_pages = 1 if args.prefill_tokens % args.page_size == 0 else 0
    dg_tokens = prefill_pages - 1
    dg_pages = ceil_div(dg_tokens, args.page_size)
    n_max_pages = prefill_pages + dg_pages + decode_extra_pages + 8
    n_max_cpu_pages = prefill_pages + decode_extra_pages + 8

    state = InferState(
        n_layers=1,
        n_qo_heads=args.n_qo_heads,
        n_kv_heads=args.n_kv_heads,
        head_dim=args.head_dim,
        page_size=args.page_size,
        dtype=dtype,
        device=device,
        page_budgets=page_budget,
        page_topks=page_budget - 1,
        n_max_pages=n_max_pages,
        n_max_cpu_pages=n_max_cpu_pages,
        n_sink_pages=n_sink_pages,
        n_win_pages=n_win_pages,
        group_size=1,
        cpu_layout="HND",
        spec_ret=True,
        thread_pool_size=args.thread_pool,
        n_recall_stream=args.n_recall_stream,
        recall_impl="cuda_cpy",
    )

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    layer_idx = 0
    bsz = args.batch_size

    prefill_q = torch.randn(
        bsz,
        args.prefill_tokens,
        args.n_qo_heads,
        args.head_dim,
        device=device,
        dtype=dtype,
    )
    prefill_k = torch.randn(
        bsz,
        args.prefill_tokens,
        args.n_kv_heads,
        args.head_dim,
        device=device,
        dtype=dtype,
    )
    prefill_v = torch.randn_like(prefill_k)

    state.begin_forward(bsz, args.prefill_tokens)
    state.kv_caches[layer_idx].prefill_alloc_n_tokens(args.prefill_tokens, state.alloc_page)
    state.append_paged_kv_cache(layer_idx, prefill_k, prefill_v)
    state.prefill_backup_pages(layer_idx)
    torch.cuda.synchronize(device)
    state.prefill_save_digests(layer_idx, prefill_k)
    state.prefill_evict_extra_pages(
        layer_idx, prefill_q[:, -1:, ...].contiguous()
    )
    state.end_forward(bsz, args.prefill_tokens)

    decode_q = torch.randn(
        bsz,
        1,
        args.n_qo_heads,
        args.head_dim,
        device=device,
        dtype=dtype,
    )
    decode_k = torch.randn(
        bsz,
        1,
        args.n_kv_heads,
        args.head_dim,
        device=device,
        dtype=dtype,
    )
    decode_v = torch.randn_like(decode_k)

    state.begin_forward(bsz, 1)
    state.append_paged_kv_cache(layer_idx, decode_k, decode_v)

    eids, rids = state.estimate_select(layer_idx, decode_q)
    eids = eids.contiguous().clone()
    rids = rids.contiguous().clone()

    rids_view = rids.view(bsz, state.n_groups, -1)
    transfer_pages = int(rids_view[..., 0].sum().item())
    bytes_per_page = 2 * args.page_size * state.group_size * args.head_dim * torch.tensor(
        [], dtype=dtype
    ).element_size()
    transfer_bytes = transfer_pages * bytes_per_page

    torch.cuda.synchronize(device)

    return BenchContext(
        state=state,
        layer_idx=layer_idx,
        batch_size=bsz,
        eids=eids,
        rids=rids,
        device=device,
        transfer_pages=transfer_pages,
        transfer_bytes=transfer_bytes,
        compute_input=torch.randn(
            bsz,
            1,
            args.n_qo_heads * args.head_dim,
            device=device,
            dtype=dtype,
        ),
        compute_weight=torch.randn(
            args.n_qo_heads * args.head_dim,
            args.n_qo_heads * args.head_dim,
            device=device,
            dtype=dtype,
        ),
        compute_repeats=args.compute_repeats,
    )


def make_recall_events(device: torch.device):
    e1 = torch.cuda.Event()
    e2 = torch.cuda.Event()
    e1.record()
    e2.record()
    return e1, e2


def launch_async_recall(ctx: BenchContext, evt1: torch.cuda.Event, evt2: torch.cuda.Event):
    # Use FreeKV's real async path: the C++ thread pool enqueues recall work
    # while the caller thread can immediately continue to launch compute.
    ctx.state.recall(
        ctx.layer_idx,
        ctx.eids,
        ctx.rids,
        blocking=False,
        recall_evt1=evt1,
        recall_evt2=evt2,
        need_recall_corr=torch.Tensor(),
    )


def launch_transfer_only(ctx: BenchContext):
    evt1, evt2 = make_recall_events(ctx.device)
    launch_async_recall(ctx, evt1, evt2)
    return [evt1, evt2], lambda: (evt1.synchronize(), evt2.synchronize())


def launch_compute_only(ctx: BenchContext):
    done = torch.cuda.Event()
    torch.cuda.nvtx.range_push("bench.compute")
    with torch.cuda.stream(ctx.state.compute_stream):
        x = ctx.compute_input
        for _ in range(ctx.compute_repeats):
            x = torch.matmul(x, ctx.compute_weight)
        done.record(ctx.state.compute_stream)
    def sync():
        done.synchronize()
        torch.cuda.nvtx.range_pop()
    return [done], sync


def launch_serial(ctx: BenchContext):
    evt1, evt2 = make_recall_events(ctx.device)
    launch_async_recall(ctx, evt1, evt2)
    evt1.synchronize()
    evt2.synchronize()

    done = torch.cuda.Event()
    torch.cuda.nvtx.range_push("bench.compute")
    with torch.cuda.stream(ctx.state.compute_stream):
        x = ctx.compute_input
        for _ in range(ctx.compute_repeats):
            x = torch.matmul(x, ctx.compute_weight)
        done.record(ctx.state.compute_stream)
    def sync():
        done.synchronize()
        torch.cuda.nvtx.range_pop()
    return [done], sync


def launch_overlap(ctx: BenchContext):
    evt1, evt2 = make_recall_events(ctx.device)
    launch_async_recall(ctx, evt1, evt2)

    done = torch.cuda.Event()
    torch.cuda.nvtx.range_push("bench.compute")
    with torch.cuda.stream(ctx.state.compute_stream):
        x = ctx.compute_input
        for _ in range(ctx.compute_repeats):
            x = torch.matmul(x, ctx.compute_weight)
        done.record(ctx.state.compute_stream)

    def sync():
        done.synchronize()
        torch.cuda.nvtx.range_pop()
        evt1.synchronize()
        evt2.synchronize()

    return [evt1, evt2, done], sync


def measure_case(ctx: BenchContext, name: str, launcher, warmup: int, iters: int):
    for _ in range(warmup):
        torch.cuda.synchronize(ctx.device)
        _, sync_fn = launcher(ctx)
        sync_fn()
    torch.cuda.synchronize(ctx.device)

    wall_ms = []
    gpu_ms = []

    for _ in range(iters):
        torch.cuda.synchronize(ctx.device)
        join_stream = torch.cuda.Stream(ctx.device)
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        start_evt.record(join_stream)

        st = time.perf_counter()
        done_events, sync_fn = launcher(ctx)
        with torch.cuda.stream(join_stream):
            for evt in done_events:
                join_stream.wait_event(evt)
            end_evt.record(join_stream)
        sync_fn()
        end_evt.synchronize()
        ed = time.perf_counter()

        wall_ms.append((ed - st) * 1000.0)
        gpu_ms.append(start_evt.elapsed_time(end_evt))

    wall_mean, wall_std = mean_std(wall_ms)
    gpu_mean, gpu_std = mean_std(gpu_ms)
    return {
        "name": name,
        "wall_ms_mean": wall_mean,
        "wall_ms_std": wall_std,
        "gpu_ms_mean": gpu_mean,
        "gpu_ms_std": gpu_std,
    }


def format_ms(mean: float, std: float) -> str:
    return f"{mean:8.3f} +- {std:6.3f}"


def mean_std(values):
    mean = sum(values) / len(values)
    var = sum((x - mean) * (x - mean) for x in values) / len(values)
    return mean, var ** 0.5


def render_summary(args, ctx: BenchContext, results) -> str:
    page_budget = args.budget_tokens // args.page_size
    lines = []
    lines.append("== FreeKV Recall/Compute Overlap Benchmark ==")
    lines.append(f"device          : {torch.cuda.get_device_name(ctx.device)}")
    lines.append(f"dtype           : {args.dtype}")
    lines.append(f"batch_size      : {args.batch_size}")
    lines.append(
        f"heads           : qo={args.n_qo_heads}, kv={args.n_kv_heads}, head_dim={args.head_dim}"
    )
    lines.append(
        f"tokens/pages    : prefill={args.prefill_tokens}, page_size={args.page_size}, page_budget={page_budget}"
    )
    lines.append(
        f"sink/recent     : sink={args.sink_tokens}, recent={args.recent_tokens}"
    )
    lines.append(
        f"recall workload : pages={ctx.transfer_pages}, bytes={ctx.transfer_bytes / (1 << 20):.3f} MiB"
    )
    lines.append(
        f"compute workload: o_proj_like matmul x {ctx.compute_repeats}"
    )
    lines.append(f"iters           : warmup={args.warmup}, measure={args.iters}")
    lines.append("")
    lines.append(
        f"{'case':20s} {'wall_ms(mean+-std)':>24s} {'gpu_ms(mean+-std)':>24s}"
    )
    lines.append("-" * 72)
    for item in results:
        lines.append(
            f"{item['name']:20s} "
            f"{format_ms(item['wall_ms_mean'], item['wall_ms_std']):>24s} "
            f"{format_ms(item['gpu_ms_mean'], item['gpu_ms_std']):>24s}"
        )

    indexed = {item["name"]: item for item in results}
    serial = indexed["serial"]
    overlap = indexed["overlap"]
    wall_saved = serial["wall_ms_mean"] - overlap["wall_ms_mean"]
    gpu_saved = serial["gpu_ms_mean"] - overlap["gpu_ms_mean"]
    wall_speedup = serial["wall_ms_mean"] / overlap["wall_ms_mean"]
    gpu_speedup = serial["gpu_ms_mean"] / overlap["gpu_ms_mean"]

    lines.append("")
    lines.append("== Delta ==")
    lines.append(
        f"serial -> overlap wall_ms saved: {wall_saved:.3f} ms, speedup: {wall_speedup:.3f}x"
    )
    lines.append(
        f"serial -> overlap gpu_ms  saved: {gpu_saved:.3f} ms, speedup: {gpu_speedup:.3f}x"
    )
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark FreeKV recall/layout-conversion overlap with decode compute."
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prefill-tokens", type=int, default=4096)
    parser.add_argument("--budget-tokens", type=int, default=2048)
    parser.add_argument("--sink-tokens", type=int, default=512)
    parser.add_argument("--recent-tokens", type=int, default=512)
    parser.add_argument("--page-size", type=int, default=32)

    parser.add_argument("--n-qo-heads", type=int, default=28)
    parser.add_argument("--n-kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)

    parser.add_argument("--thread-pool", type=int, default=2)
    parser.add_argument("--n-recall-stream", type=int, default=2)
    parser.add_argument("--compute-repeats", type=int, default=8)
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        choices=["transfer_only", "compute_only", "serial", "overlap"],
    )
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def args_to_cli(args, case_name=None, json_mode=False):
    cli = [
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--seed",
        str(args.seed),
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--batch-size",
        str(args.batch_size),
        "--prefill-tokens",
        str(args.prefill_tokens),
        "--budget-tokens",
        str(args.budget_tokens),
        "--sink-tokens",
        str(args.sink_tokens),
        "--recent-tokens",
        str(args.recent_tokens),
        "--page-size",
        str(args.page_size),
        "--n-qo-heads",
        str(args.n_qo_heads),
        "--n-kv-heads",
        str(args.n_kv_heads),
        "--head-dim",
        str(args.head_dim),
        "--thread-pool",
        str(args.thread_pool),
        "--n-recall-stream",
        str(args.n_recall_stream),
        "--compute-repeats",
        str(args.compute_repeats),
    ]
    if case_name is not None:
        cli.extend(["--case", case_name])
    if json_mode:
        cli.append("--json")
    return cli


def run_worker(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    launchers = {
        "transfer_only": launch_transfer_only,
        "compute_only": launch_compute_only,
        "serial": launch_serial,
        "overlap": launch_overlap,
    }
    ctx = build_state(args)
    result = measure_case(
        ctx,
        args.case,
        launchers[args.case],
        args.warmup,
        args.iters,
    )
    payload = {
        "device": torch.cuda.get_device_name(ctx.device),
        "dtype": args.dtype,
        "transfer_pages": ctx.transfer_pages,
        "transfer_bytes": ctx.transfer_bytes,
        "result": result,
    }
    print(json.dumps(payload), flush=True)
    sys.stderr.flush()
    if os.environ.get("FREEKV_BENCH_SOFT_EXIT") == "1":
        return
    os._exit(0)


def run_driver(args):
    cases = ["transfer_only", "compute_only", "serial", "overlap"]
    results = []
    summary_meta = None
    for case_name in cases:
        wall_samples = []
        gpu_samples = []
        for _ in range(args.iters):
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                *args_to_cli(args, case_name, True),
                "--iters",
                "1",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                if proc.stdout:
                    sys.stdout.write(proc.stdout)
                if proc.stderr:
                    sys.stderr.write(proc.stderr)
                raise RuntimeError(
                    f"worker failed for case={case_name} with code {proc.returncode}"
                )
            stdout = proc.stdout.strip()
            if not stdout:
                raise RuntimeError(f"worker produced empty stdout for case={case_name}")
            payload = json.loads(stdout.splitlines()[-1])
            if summary_meta is None:
                summary_meta = payload
            wall_samples.append(payload["result"]["wall_ms_mean"])
            gpu_samples.append(payload["result"]["gpu_ms_mean"])

        wall_mean, wall_std = mean_std(wall_samples)
        gpu_mean, gpu_std = mean_std(gpu_samples)
        results.append(
            {
                "name": case_name,
                "wall_ms_mean": wall_mean,
                "wall_ms_std": wall_std,
                "gpu_ms_mean": gpu_mean,
                "gpu_ms_std": gpu_std,
            }
        )

    if args.json:
        payload = json.dumps(
            {
                "device": summary_meta["device"],
                "dtype": summary_meta["dtype"],
                "transfer_pages": summary_meta["transfer_pages"],
                "transfer_bytes": summary_meta["transfer_bytes"],
                "results": results,
            },
            indent=2,
        )
        print(payload)
    else:
        class SummaryCtx:
            pass

        summary_ctx = SummaryCtx()
        summary_ctx.device = torch.device(args.device)
        summary_ctx.transfer_pages = summary_meta["transfer_pages"]
        summary_ctx.transfer_bytes = summary_meta["transfer_bytes"]
        summary_ctx.compute_repeats = args.compute_repeats
        print(render_summary(args, summary_ctx, results), end="")


def main():
    args = parse_args()
    try:
        if args.case is not None:
            run_worker(args)
        else:
            run_driver(args)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
