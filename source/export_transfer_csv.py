#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _as_list(values: Any, n: int) -> list[Any]:
    if not isinstance(values, list):
        return [0] * n
    if len(values) >= n:
        return values[:n]
    return values + [0] * (n - len(values))


def _infer_page_bytes(
    *,
    step_obj: dict[str, Any],
    layer_h2d_bytes: list[Any],
    layer_recalled_pages: list[Any],
) -> int:
    # Prefer layer-level ratio because it is usually exact and integer.
    for b, p in zip(layer_h2d_bytes, layer_recalled_pages):
        bi = int(b)
        pi = int(p)
        if bi > 0 and pi > 0:
            return bi // pi
    step_h2d = int(step_obj.get("h2d_bytes", 0))
    step_recalled = int(step_obj.get("recalled_pages", 0))
    if step_h2d > 0 and step_recalled > 0:
        return step_h2d // step_recalled
    return 0


def _infer_page_bytes_from_epoch_stats(epoch_stats: list[Any]) -> int:
    # For legacy result JSONs (without explicit prefetch_h2d fields), infer
    # the recall unit size from a robust gcd over all positive layer_h2d bytes.
    # This avoids bias from paths where recalled_pages and h2d_bytes are not
    # strictly 1:1 in the same step bucket (e.g., async/spec-ret correlation paths).
    g = 0
    for transfer_stats in epoch_stats:
        if not isinstance(transfer_stats, dict):
            continue
        steps = transfer_stats.get("steps")
        if not isinstance(steps, list):
            continue
        for step_obj in steps:
            if not isinstance(step_obj, dict):
                continue
            layer_h2d_bytes = step_obj.get("layer_h2d_bytes")
            if not isinstance(layer_h2d_bytes, list):
                continue
            for value in layer_h2d_bytes:
                v = int(value)
                if v > 0:
                    g = v if g == 0 else math.gcd(g, v)
    return int(g)


def export_transfer_csv(result_json: Path, out_prefix: Path) -> tuple[Path, Path]:
    data = json.loads(result_json.read_text(encoding="utf-8"))
    epoch_stats = data.get("epoch_decode_transfer_stats")
    if not isinstance(epoch_stats, list) or not epoch_stats:
        raise ValueError(
            f"No epoch_decode_transfer_stats found in {result_json}."
        )

    step_rows: list[dict[str, Any]] = []
    layer_rows: list[dict[str, Any]] = []
    default_page_bytes = _infer_page_bytes_from_epoch_stats(epoch_stats)

    for epoch_idx, transfer_stats in enumerate(epoch_stats, start=1):
        if not isinstance(transfer_stats, dict):
            continue
        steps = transfer_stats.get("steps")
        if not isinstance(steps, list):
            continue
        for step_obj in steps:
            if not isinstance(step_obj, dict):
                continue
            step_id = int(step_obj.get("step", 0))

            step_row = {
                "epoch": epoch_idx,
                "step": step_id,
                "h2d_bytes": int(step_obj.get("h2d_bytes", 0)),
                "d2h_bytes": int(step_obj.get("d2h_bytes", 0)),
                "total_bytes": int(step_obj.get("total_bytes", 0)),
                "h2d_pages": int(step_obj.get("h2d_pages", 0)),
                "d2h_pages": int(step_obj.get("d2h_pages", 0)),
                "total_pages": int(step_obj.get("total_pages", 0)),
                "selected_pages": int(step_obj.get("selected_pages", 0)),
                "recalled_pages": int(step_obj.get("recalled_pages", 0)),
                "hit_pages": int(step_obj.get("hit_pages", 0)),
                "hit_rate": float(step_obj.get("hit_rate", 0.0)),
            }

            layer_h2d_bytes = step_obj.get("layer_h2d_bytes", [])
            n_layers = len(layer_h2d_bytes) if isinstance(layer_h2d_bytes, list) else 0
            layer_d2h_bytes = _as_list(step_obj.get("layer_d2h_bytes", []), n_layers)
            layer_h2d_pages = _as_list(step_obj.get("layer_h2d_pages", []), n_layers)
            layer_d2h_pages = _as_list(step_obj.get("layer_d2h_pages", []), n_layers)
            layer_selected_pages = _as_list(step_obj.get("layer_selected_pages", []), n_layers)
            layer_recalled_pages = _as_list(step_obj.get("layer_recalled_pages", []), n_layers)
            layer_hit_pages = _as_list(step_obj.get("layer_hit_pages", []), n_layers)
            layer_hit_rates = _as_list(step_obj.get("layer_hit_rates", []), n_layers)
            layer_correction_recall_h2d_bytes = _as_list(
                step_obj.get("layer_correction_recall_h2d_bytes", []), n_layers
            )
            layer_correction_recall_h2d_pages = _as_list(
                step_obj.get("layer_correction_recall_h2d_pages", []), n_layers
            )
            has_layer_correction_recall_h2d_bytes = isinstance(
                step_obj.get("layer_correction_recall_h2d_bytes"), list
            ) and len(step_obj.get("layer_correction_recall_h2d_bytes")) > 0
            has_layer_correction_recall_h2d_pages = isinstance(
                step_obj.get("layer_correction_recall_h2d_pages"), list
            ) and len(step_obj.get("layer_correction_recall_h2d_pages")) > 0
            page_bytes = int(default_page_bytes)
            if page_bytes <= 0:
                page_bytes = _infer_page_bytes(
                    step_obj=step_obj,
                    layer_h2d_bytes=layer_h2d_bytes if isinstance(layer_h2d_bytes, list) else [],
                    layer_recalled_pages=layer_recalled_pages,
                )
            step_prefetch_pages = int(
                step_obj.get("prefetch_h2d_pages", step_row["selected_pages"])
            )
            step_prefetch_bytes = int(
                step_obj.get("prefetch_h2d_bytes", step_prefetch_pages * page_bytes)
            )
            step_recall_pages = int(
                step_obj.get(
                    "correction_recall_h2d_pages",
                    # Legacy fallback: use all h2d pages when split is unavailable.
                    step_row["h2d_pages"],
                )
            )
            step_recall_bytes = int(
                step_obj.get(
                    "correction_recall_h2d_bytes",
                    # Legacy fallback: use all h2d bytes when split is unavailable.
                    step_row["h2d_bytes"],
                )
            )
            step_row["prefetch_h2d_pages"] = step_prefetch_pages
            step_row["prefetch_h2d_bytes"] = step_prefetch_bytes
            step_row["recall_h2d_pages"] = step_recall_pages
            step_row["recall_h2d_bytes"] = step_recall_bytes
            step_rows.append(step_row)

            layer_prefetch_h2d_bytes = _as_list(
                step_obj.get("layer_prefetch_h2d_bytes", []), n_layers
            )
            layer_prefetch_h2d_pages = _as_list(
                step_obj.get("layer_prefetch_h2d_pages", []), n_layers
            )
            has_layer_prefetch_h2d_bytes = isinstance(
                step_obj.get("layer_prefetch_h2d_bytes"), list
            ) and len(step_obj.get("layer_prefetch_h2d_bytes")) > 0
            has_layer_prefetch_h2d_pages = isinstance(
                step_obj.get("layer_prefetch_h2d_pages"), list
            ) and len(step_obj.get("layer_prefetch_h2d_pages")) > 0

            for layer_idx in range(n_layers):
                selected_pages = int(layer_selected_pages[layer_idx])
                prefetch_pages = int(
                    layer_prefetch_h2d_pages[layer_idx]
                    if has_layer_prefetch_h2d_pages
                    else selected_pages
                )
                prefetch_bytes = int(
                    layer_prefetch_h2d_bytes[layer_idx]
                    if has_layer_prefetch_h2d_bytes
                    else selected_pages * page_bytes
                )
                recall_pages = int(
                    layer_correction_recall_h2d_pages[layer_idx]
                    if has_layer_correction_recall_h2d_pages
                    else int(layer_h2d_pages[layer_idx])
                )
                recall_bytes = int(
                    layer_correction_recall_h2d_bytes[layer_idx]
                    if has_layer_correction_recall_h2d_bytes
                    else int(layer_h2d_bytes[layer_idx])
                )
                layer_rows.append(
                    {
                        "epoch": epoch_idx,
                        "step": step_id,
                        "layer": layer_idx,
                        # New split:
                        # - prefetch_h2d_* from estimate_select_recall(_pool)
                        # - recall_h2d_* from correction recall
                        # Legacy fallback keeps previous behavior.
                        "recall_h2d_bytes": recall_bytes,
                        "recall_h2d_pages": recall_pages,
                        "prefetch_h2d_bytes": prefetch_bytes,
                        "backup_d2h_bytes": int(layer_d2h_bytes[layer_idx]),
                        "h2d_bytes": int(layer_h2d_bytes[layer_idx]),
                        "d2h_bytes": int(layer_d2h_bytes[layer_idx]),
                        "h2d_pages": int(layer_h2d_pages[layer_idx]),
                        "d2h_pages": int(layer_d2h_pages[layer_idx]),
                        "prefetch_h2d_pages": prefetch_pages,
                        "selected_pages": selected_pages,
                        "recalled_pages": int(layer_recalled_pages[layer_idx]),
                        "hit_pages": int(layer_hit_pages[layer_idx]),
                        "hit_rate": float(layer_hit_rates[layer_idx]),
                    }
                )

    if not step_rows:
        raise ValueError(f"No transfer steps found in {result_json}.")

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    # Avoid Path.with_suffix() here: prefixes like `...topk0.10` would lose `.10`.
    step_csv = Path(f"{out_prefix}.per_step.csv")
    layer_csv = Path(f"{out_prefix}.per_layer_per_step.csv")

    with step_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
        writer.writeheader()
        writer.writerows(step_rows)

    with layer_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
        writer.writeheader()
        writer.writerows(layer_rows)

    return step_csv, layer_csv


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export FreeKV transfer stats into CSV (per-step and per-layer-per-step)."
    )
    parser.add_argument("--result-json", type=str, required=True)
    parser.add_argument(
        "--out-prefix",
        type=str,
        default=None,
        help="Output prefix path. Defaults to result_json path without suffix.",
    )
    args = parser.parse_args()

    result_json = Path(args.result_json).resolve()
    if args.out_prefix:
        out_prefix = Path(args.out_prefix).resolve()
    else:
        out_prefix = result_json.with_suffix("")

    step_csv, layer_csv = export_transfer_csv(result_json, out_prefix)
    print(f"[CSV] per_step={step_csv}")
    print(f"[CSV] per_layer_per_step={layer_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
