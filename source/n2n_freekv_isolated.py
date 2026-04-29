#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
CHILD_SCRIPT = THIS_DIR / "n2n_freekv.py"


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FreeKV benchmark in isolated subprocesses and aggregate results."
    )
    parser.add_argument("--model", type=str, required=True, help="Model key or local/HF path.")
    parser.add_argument("--config_file", type=str, default=None)
    parser.add_argument(
        "--data",
        type=str,
        default="/jhe/sglang/test/litecache/speedup/data/RULER-Qwen2.5-14B-Instruct-1M-8K.jsonl",
    )
    parser.add_argument("--num_decode_steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_seq_len", type=int, default=131072)
    parser.add_argument("--method", type=str, default="freekv")
    parser.add_argument("--topk", type=float, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--sink", type=int, default=None)
    parser.add_argument("--recent", type=int, default=None)
    parser.add_argument("--corr", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--cuda-visible-devices", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--page_size", type=int, default=32)
    parser.add_argument("--cpu_layout", type=str, default="HND", choices=["NHD", "HND"])
    parser.add_argument("--recall_impl", type=str, default="cuda_cpy")
    parser.add_argument("--thread_pool", type=int, default=None)
    parser.add_argument("--n_recall_stream", type=int, default=2)
    parser.add_argument("--spec_ret", action="store_true")
    parser.add_argument("--chunk_prefill_size", type=int, default=None)
    parser.add_argument("--drop_first_decode_steps", type=int, default=10)
    parser.add_argument("--gpu-memory-budget-gb", type=float, default=None)
    parser.add_argument("--record-transfer-stats", action="store_true")
    parser.add_argument("--print-output", action="store_true")
    parser.add_argument("--result-json", type=str, default=None)
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Retry count for a failed child run of a single warmup/epoch iteration.",
    )
    parser.add_argument(
        "--post-write-exit-timeout-s",
        type=float,
        default=20.0,
        help=(
            "If child has already written a valid result JSON but does not exit within this "
            "many seconds, force-terminate child and continue with the written result."
        ),
    )
    parser.add_argument(
        "--child-timeout-s",
        type=float,
        default=0.0,
        help=(
            "Hard timeout per child run. 0 disables. If timeout is hit and no valid result JSON "
            "exists, the attempt fails and can be retried."
        ),
    )
    parser.add_argument(
        "--child-poll-interval-s",
        type=float,
        default=0.2,
        help="Polling interval when supervising child process.",
    )
    return parser.parse_args()


def build_child_cmd(args: argparse.Namespace, result_json: str, print_output: bool) -> list[str]:
    cmd = [
        sys.executable,
        str(CHILD_SCRIPT),
        "--model",
        args.model,
        "--data",
        args.data,
        "--num_decode_steps",
        str(args.num_decode_steps),
        "--warmup",
        "0",
        "--epoch",
        "1",
        "--batch_size",
        str(args.batch_size),
        "--max_seq_len",
        str(args.max_seq_len),
        "--method",
        args.method,
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--page_size",
        str(args.page_size),
        "--cpu_layout",
        args.cpu_layout,
        "--recall_impl",
        args.recall_impl,
        "--n_recall_stream",
        str(args.n_recall_stream),
        "--drop_first_decode_steps",
        str(args.drop_first_decode_steps),
        "--result-json",
        result_json,
    ]
    if args.config_file is not None:
        cmd.extend(["--config_file", args.config_file])
    if args.topk is not None:
        cmd.extend(["--topk", str(args.topk)])
    if args.budget is not None:
        cmd.extend(["--budget", str(args.budget)])
    if args.sink is not None:
        cmd.extend(["--sink", str(args.sink)])
    if args.recent is not None:
        cmd.extend(["--recent", str(args.recent)])
    if args.corr is not None:
        cmd.extend(["--corr", str(args.corr)])
    if args.cuda_visible_devices is not None:
        cmd.extend(["--cuda-visible-devices", str(args.cuda_visible_devices)])
    if args.thread_pool is not None:
        cmd.extend(["--thread_pool", str(args.thread_pool)])
    if args.chunk_prefill_size is not None:
        cmd.extend(["--chunk_prefill_size", str(args.chunk_prefill_size)])
    if args.gpu_memory_budget_gb is not None:
        cmd.extend(["--gpu-memory-budget-gb", str(args.gpu_memory_budget_gb)])
    if args.spec_ret:
        cmd.append("--spec_ret")
    if args.record_transfer_stats:
        cmd.append("--record-transfer-stats")
    if print_output:
        cmd.append("--print-output")
    return cmd


def run_child(
    cmd: list[str],
    result_path: Path,
    env: dict[str, str],
    phase: str,
    phase_idx: int,
    phase_total: int,
    max_retries: int,
    post_write_exit_timeout_s: float,
    child_timeout_s: float,
    child_poll_interval_s: float,
) -> dict:
    def try_read_result() -> dict | None:
        if not result_path.exists():
            return None
        try:
            return json.loads(result_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def terminate_child(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
            return
        except subprocess.TimeoutExpired:
            pass
        proc.kill()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass

    for attempt in range(max_retries + 1):
        if attempt > 0:
            log(
                f"[RETRY] phase={phase} iter={phase_idx}/{phase_total} attempt={attempt + 1}/{max_retries + 1}"
            )
        try:
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_path.unlink(missing_ok=True)

            proc = subprocess.Popen(cmd, env=env)
            start_ts = time.monotonic()
            result_ready_ts: float | None = None
            cached_result: dict | None = None

            while True:
                now = time.monotonic()

                parsed = try_read_result()
                if parsed is not None:
                    cached_result = parsed
                    if result_ready_ts is None:
                        result_ready_ts = now

                rc = proc.poll()
                if rc is not None:
                    if rc == 0:
                        if cached_result is not None:
                            return cached_result
                        parsed_on_exit = try_read_result()
                        if parsed_on_exit is not None:
                            return parsed_on_exit
                        raise RuntimeError(
                            f"Child exited successfully but result json missing/invalid: {result_path}"
                        )

                    if cached_result is not None:
                        log(
                            f"[WARN] child exited non-zero after writing result for "
                            f"phase={phase} iter={phase_idx}/{phase_total}; "
                            f"returncode={rc}. Using written result."
                        )
                        return cached_result
                    raise subprocess.CalledProcessError(rc, cmd)

                if (
                    cached_result is not None
                    and result_ready_ts is not None
                    and post_write_exit_timeout_s > 0.0
                    and now - result_ready_ts >= post_write_exit_timeout_s
                ):
                    log(
                        f"[WARN] child did not exit {post_write_exit_timeout_s:.1f}s after "
                        f"writing result for phase={phase} iter={phase_idx}/{phase_total}. "
                        "Force-terminating child and continuing."
                    )
                    terminate_child(proc)
                    return cached_result

                if child_timeout_s > 0.0 and now - start_ts >= child_timeout_s:
                    terminate_child(proc)
                    if cached_result is not None:
                        log(
                            f"[WARN] child hit timeout ({child_timeout_s:.1f}s) after writing "
                            f"result for phase={phase} iter={phase_idx}/{phase_total}. "
                            "Using written result."
                        )
                        return cached_result
                    raise TimeoutError(
                        f"Child timeout for phase={phase} iter={phase_idx}/{phase_total}: "
                        f"exceeded {child_timeout_s:.1f}s"
                    )

                time.sleep(child_poll_interval_s)

        except (subprocess.CalledProcessError, TimeoutError, RuntimeError) as exc:
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Child benchmark failed for phase={phase} iter={phase_idx}/{phase_total} "
                    f"after {max_retries + 1} attempt(s)."
                ) from exc
            if isinstance(exc, subprocess.CalledProcessError):
                detail = f"returncode={exc.returncode}"
            else:
                detail = str(exc)
            log(
                f"[WARN] child run failed for phase={phase} iter={phase_idx}/{phase_total}; "
                f"will retry. {detail}"
            )
    raise AssertionError("unreachable")


def resolve_output_path(path_value: str) -> Path:
    p = Path(path_value)
    if p.is_absolute():
        return p
    return (Path.cwd() / p).resolve()


def aggregate_results(args: argparse.Namespace, epoch_results: list[dict], runtime_meta: dict) -> dict:
    epoch_elapsed_s = [float(x["avg_elapsed_s"]) for x in epoch_results]
    epoch_tokens_per_s = [float(x["avg_tokens_per_s"]) for x in epoch_results]
    epoch_e2e_tokens_per_s = [
        float(x.get("avg_e2e_tokens_per_s", x["avg_tokens_per_s"])) for x in epoch_results
    ]
    epoch_prefill = [float(x["avg_prefill_latency_s"]) for x in epoch_results]
    epoch_decode_ms = [float(x["avg_decode_latency_ms_per_step"]) for x in epoch_results]
    epoch_decode_tps = [float(x["avg_decode_tokens_per_s"]) for x in epoch_results]
    epoch_litecache_tps = [
        float(x.get("Litecache_throughput", x.get("avg_decode_tokens_per_s", 0.0)))
        for x in epoch_results
    ]
    epoch_completion_tokens: list[float] = []
    epoch_prompt_tokens: list[float] = []
    epoch_e2e_total_tokens: list[float] = []
    for x in epoch_results:
        completion_tokens = x.get("avg_completion_tokens")
        if completion_tokens is None:
            completion_tokens = args.batch_size * (args.num_decode_steps + 1)
        prompt_tokens = x.get("avg_prompt_tokens")
        if prompt_tokens is None:
            input_tokens = x.get("input_tokens")
            prompt_tokens = (
                args.batch_size * int(input_tokens) if input_tokens is not None else 0
            )
        e2e_total_tokens = x.get("avg_e2e_total_tokens")
        if e2e_total_tokens is None:
            e2e_total_tokens = float(prompt_tokens) + float(completion_tokens)
        epoch_completion_tokens.append(float(completion_tokens))
        epoch_prompt_tokens.append(float(prompt_tokens))
        epoch_e2e_total_tokens.append(float(e2e_total_tokens))
    epoch_transfer_stats: list[dict] = []
    for x in epoch_results:
        ts_list = x.get("epoch_decode_transfer_stats")
        if isinstance(ts_list, list) and ts_list:
            ts0 = ts_list[0]
            if isinstance(ts0, dict):
                epoch_transfer_stats.append(ts0)

    total_time = sum(epoch_elapsed_s)
    total_tokens = sum(epoch_completion_tokens)
    total_e2e_tokens = sum(epoch_e2e_total_tokens)
    overall_tps = total_tokens / total_time if total_time > 0 else float("inf")
    overall_e2e_tps = total_e2e_tokens / total_time if total_time > 0 else float("inf")

    exemplar = epoch_results[-1]
    result = {
        "status": "ok",
        "method": args.method,
        "config_file": exemplar.get("config_file"),
        "data": exemplar.get("data"),
        "batch_size": args.batch_size,
        "max_seq_len": args.max_seq_len,
        "warmup": args.warmup,
        "epoch": args.epoch,
        "input_tokens": exemplar.get("input_tokens"),
        "avg_elapsed_s": statistics.mean(epoch_elapsed_s),
        "p50_elapsed_s": statistics.median(epoch_elapsed_s),
        "avg_tokens_per_s": statistics.mean(epoch_tokens_per_s),
        "overall_tokens_per_s": overall_tps,
        "avg_output_tokens_per_s": statistics.mean(epoch_tokens_per_s),
        "overall_output_tokens_per_s": overall_tps,
        "avg_e2e_tokens_per_s": statistics.mean(epoch_e2e_tokens_per_s),
        "overall_e2e_tokens_per_s": overall_e2e_tps,
        "e2e_tokens_per_s_definition": "(prompt_tokens + completion_tokens) / elapsed_s",
        "avg_prompt_tokens": statistics.mean(epoch_prompt_tokens),
        "avg_completion_tokens": statistics.mean(epoch_completion_tokens),
        "avg_e2e_total_tokens": statistics.mean(epoch_e2e_total_tokens),
        "epoch_elapsed_s": epoch_elapsed_s,
        "epoch_tokens_per_s": epoch_tokens_per_s,
        "epoch_output_tokens_per_s": epoch_tokens_per_s,
        "epoch_e2e_tokens_per_s": epoch_e2e_tokens_per_s,
        "epoch_prompt_tokens": epoch_prompt_tokens,
        "epoch_completion_tokens": epoch_completion_tokens,
        "epoch_e2e_total_tokens": epoch_e2e_total_tokens,
        "avg_prefill_latency_s": statistics.mean(epoch_prefill),
        "avg_decode_latency_ms_per_step": statistics.mean(epoch_decode_ms),
        "avg_decode_tokens_per_s": statistics.mean(epoch_decode_tps),
        "Litecache_throughput": statistics.mean(epoch_litecache_tps),
        "Litecache_throughput_definition": (
            "batch_size * used_decode_steps / sum(used_decode_step_latency_ms) * 1000"
        ),
        "Litecache_throughput_drop_first_decode_steps": int(args.drop_first_decode_steps),
        "epoch_prefill_latency_s": epoch_prefill,
        "epoch_decode_latency_ms_per_step": epoch_decode_ms,
        "epoch_decode_tokens_per_s": epoch_decode_tps,
        "epoch_Litecache_throughput": epoch_litecache_tps,
        "runtime_meta": runtime_meta,
    }
    if epoch_transfer_stats:
        total_selected_pages = int(
            sum(int(ts.get("total_selected_pages", 0)) for ts in epoch_transfer_stats)
        )
        total_hit_pages = int(
            sum(int(ts.get("total_hit_pages", 0)) for ts in epoch_transfer_stats)
        )
        result["epoch_decode_transfer_stats"] = epoch_transfer_stats
        result["avg_transfer_total_bytes"] = float(
            statistics.mean(float(ts.get("total_bytes", 0)) for ts in epoch_transfer_stats)
        )
        result["avg_transfer_avg_bytes_per_step"] = float(
            statistics.mean(float(ts.get("avg_bytes_per_step", 0.0)) for ts in epoch_transfer_stats)
        )
        result["overall_hit_rate"] = float(
            (total_hit_pages / total_selected_pages) if total_selected_pages > 0 else 0.0
        )
    return result


def main() -> int:
    args = parse_args()
    if args.epoch <= 0:
        raise ValueError(f"epoch must be > 0, got {args.epoch}.")
    if args.warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {args.warmup}.")
    if args.max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {args.max_retries}.")
    if args.post_write_exit_timeout_s < 0:
        raise ValueError(
            f"post_write_exit_timeout_s must be >= 0, got {args.post_write_exit_timeout_s}."
        )
    if args.child_timeout_s < 0:
        raise ValueError(f"child_timeout_s must be >= 0, got {args.child_timeout_s}.")
    if args.child_poll_interval_s <= 0:
        raise ValueError(
            f"child_poll_interval_s must be > 0, got {args.child_poll_interval_s}."
        )

    env = os.environ.copy()
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
        log(f"[CUDA] CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}")

    epoch_results: list[dict] = []
    runtime_meta: dict | None = None
    total_iters = args.warmup + args.epoch

    with tempfile.TemporaryDirectory(prefix="freekv_n2n_") as tmpdir:
        tmpdir_path = Path(tmpdir)
        for i in range(total_iters):
            phase = "warmup" if i < args.warmup else "epoch"
            phase_idx = i + 1 if phase == "warmup" else i - args.warmup + 1
            phase_total = args.warmup if phase == "warmup" else args.epoch
            tmp_json = tmpdir_path / f"{phase}_{phase_idx}.json"
            cmd = build_child_cmd(
                args,
                result_json=str(tmp_json),
                print_output=bool(args.print_output and phase == "epoch"),
            )
            log(f"[RUN] phase={phase} iter={phase_idx}/{phase_total}")
            result = run_child(
                cmd,
                result_path=tmp_json,
                env=env,
                phase=phase,
                phase_idx=phase_idx,
                phase_total=phase_total,
                max_retries=args.max_retries,
                post_write_exit_timeout_s=float(args.post_write_exit_timeout_s),
                child_timeout_s=float(args.child_timeout_s),
                child_poll_interval_s=float(args.child_poll_interval_s),
            )
            if phase == "epoch":
                epoch_results.append(result)
                runtime_meta = dict(result.get("runtime_meta") or {})

    if not epoch_results:
        raise RuntimeError("No epoch runs completed.")

    final_result = aggregate_results(args, epoch_results, runtime_meta or {})
    log(
        f"[SUMMARY] method={args.method} batch_size={args.batch_size} seq={args.max_seq_len} "
        f"avg_elapsed_s={final_result['avg_elapsed_s']:.4f} "
        f"avg_prefill_s={final_result['avg_prefill_latency_s']:.4f} "
        f"avg_decode_ms={final_result['avg_decode_latency_ms_per_step']:.4f} "
        f"avg_decode_tps={final_result['avg_decode_tokens_per_s']:.4f} "
        f"avg_e2e_tps={final_result['avg_e2e_tokens_per_s']:.4f}"
    )
    print(json.dumps(final_result, ensure_ascii=False), flush=True)

    if args.result_json:
        out_path = resolve_output_path(args.result_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(final_result, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"[WRITE] result_json={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
