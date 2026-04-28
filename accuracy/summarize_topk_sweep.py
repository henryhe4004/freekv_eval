#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        required=True,
        help="Sweep root directory produced by run_topk_tier.sh",
    )
    parser.add_argument(
        "--litecache-accuracy",
        default="/jhe/sglang/test/litecache/preds/offloading-hash/Qwen2.5-14B-Instruct-1M-longbench-top0.10/result.json",
    )
    parser.add_argument(
        "--litecache-speed",
        default=None,
        help="Optional LiteCache speed result json from the same sweep.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_mean(values: list[float]) -> float | None:
    clean = [float(v) for v in values if isinstance(v, (int, float)) and not math.isnan(v)]
    if not clean:
        return None
    return sum(clean) / len(clean)


def parse_topk(tag: str) -> float:
    return float(tag.replace("topk", "").replace("p", ".", 1))


def transfer_summary(result: dict | None) -> dict[str, float | int | None]:
    if not result:
        return {}
    stats_list = result.get("epoch_decode_transfer_stats") or []
    if not stats_list:
        return {}
    stats = stats_list[0]
    total = stats.get("per_step_total_bytes") or []
    h2d = stats.get("per_step_h2d_bytes") or []
    d2h = stats.get("per_step_d2h_bytes") or []
    steady_total = safe_mean(total[1:]) if len(total) > 1 else safe_mean(total)
    steady_h2d = safe_mean(h2d[1:]) if len(h2d) > 1 else safe_mean(h2d)
    steady_d2h = safe_mean(d2h[1:]) if len(d2h) > 1 else safe_mean(d2h)
    return {
        "decode_steps": stats.get("decode_steps"),
        "avg_bytes_per_step": stats.get("avg_bytes_per_step"),
        "steady_avg_bytes_per_step": steady_total,
        "steady_avg_h2d_bytes_per_step": steady_h2d,
        "steady_avg_d2h_bytes_per_step": steady_d2h,
        "total_bytes": stats.get("total_bytes"),
        "total_h2d_bytes": stats.get("total_h2d_bytes"),
        "total_d2h_bytes": stats.get("total_d2h_bytes"),
    }


def accuracy_summary(result: dict | None) -> dict[str, float | int | None]:
    if not result:
        return {}
    numeric_scores = [
        float(v)
        for v in result.values()
        if isinstance(v, (int, float)) and not math.isnan(v)
    ]
    return {
        "task_count": len(numeric_scores),
        "avg_score": safe_mean(numeric_scores),
    }


def main() -> int:
    args = parse_args()
    root = Path(args.root).resolve()
    speed_dir = root / "speed"
    accuracy_dir = root / "accuracy"

    litecache_accuracy = load_json(Path(args.litecache_accuracy).resolve())
    litecache_speed = load_json(Path(args.litecache_speed).resolve()) if args.litecache_speed else None

    rows: list[dict] = []
    for speed_path in sorted(speed_dir.glob("freekv_topk*.json")):
        speed_result = load_json(speed_path)
        if not speed_result:
            continue
        tag = speed_path.stem.replace("freekv_", "")
        topk = parse_topk(tag)
        acc_result = load_json(accuracy_dir / tag / "freekv" / f"qwen-2.5-chat-14b-longbench-top{topk:.2f}" / "result.json")
        runtime_meta = speed_result.get("runtime_meta", {})
        input_tokens = speed_result.get("input_tokens")
        budget_tokens = runtime_meta.get("budget_tokens")
        kept_ratio = (budget_tokens / input_tokens) if input_tokens and budget_tokens else None
        row = {
            "topk": topk,
            "speed_result": str(speed_path),
            "accuracy_result": (
                str(accuracy_dir / tag / "freekv" / f"qwen-2.5-chat-14b-longbench-top{topk:.2f}" / "result.json")
                if acc_result
                else None
            ),
            "input_tokens": input_tokens,
            "budget_tokens": budget_tokens,
            "page_budget": runtime_meta.get("page_budget"),
            "effective_kept_ratio": kept_ratio,
            "effective_sparsity": (1.0 - kept_ratio) if kept_ratio is not None else None,
            "avg_prefill_latency_s": speed_result.get("avg_prefill_latency_s"),
            "avg_decode_latency_ms_per_step": speed_result.get("avg_decode_latency_ms_per_step"),
            "avg_decode_tokens_per_s": speed_result.get("avg_decode_tokens_per_s"),
        }
        row.update(transfer_summary(speed_result))
        row.update(accuracy_summary(acc_result))
        if litecache_accuracy and acc_result:
            lite_vals = [
                float(v)
                for v in litecache_accuracy.values()
                if isinstance(v, (int, float)) and not math.isnan(v)
            ]
            row["litecache_avg_score"] = safe_mean(lite_vals)
            if row.get("avg_score") is not None and row.get("litecache_avg_score") is not None:
                row["avg_score_drop_vs_litecache"] = row["litecache_avg_score"] - row["avg_score"]
        if litecache_speed:
            lite_decode = litecache_speed.get("avg_decode_latency_ms_per_step")
            if lite_decode and row.get("avg_decode_latency_ms_per_step"):
                row["decode_ratio_vs_litecache"] = row["avg_decode_latency_ms_per_step"] / lite_decode
            lite_transfer = transfer_summary(litecache_speed)
            if lite_transfer.get("steady_avg_bytes_per_step") and row.get("steady_avg_bytes_per_step"):
                row["steady_transfer_ratio_vs_litecache"] = (
                    row["steady_avg_bytes_per_step"] / lite_transfer["steady_avg_bytes_per_step"]
                )
        rows.append(row)

    baseline = next((r for r in rows if abs(r["topk"] - 0.10) < 1e-9), None)
    if baseline:
        for row in rows:
            decode = row.get("avg_decode_latency_ms_per_step")
            base_decode = baseline.get("avg_decode_latency_ms_per_step")
            if decode and base_decode:
                row["decode_speedup_vs_topk0.10"] = base_decode / decode
            steady = row.get("steady_avg_bytes_per_step")
            base_steady = baseline.get("steady_avg_bytes_per_step")
            if steady and base_steady:
                row["steady_transfer_ratio_vs_topk0.10"] = steady / base_steady

    summary = {
        "root": str(root),
        "rows": rows,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
