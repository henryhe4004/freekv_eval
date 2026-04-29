#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import importlib.util
import json
import math
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from freekv import adapter


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def resolve_cli_path(raw_path: str, extra_roots: list[Path] | None = None) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)

    candidates: list[Path] = [Path.cwd() / p, THIS_DIR / p, REPO_ROOT / p]
    if extra_roots:
        for root in extra_roots:
            candidates.append(root / p)
    for cand in candidates:
        if cand.exists():
            return str(cand.resolve())
    return str((Path.cwd() / p).resolve())


def load_config_file(config_file: str) -> Any:
    with open(config_file, "r", encoding="utf-8") as f:
        text = f.read()

    suffix = Path(config_file).suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    if suffix == ".json":
        return json.loads(text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return yaml.safe_load(text)


def yaml_cfg_to_runtime(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    km = raw_cfg.get("kvcache_manager", {}) if isinstance(raw_cfg, dict) else {}
    sparse = raw_cfg.get("sparse_attention", {}) if isinstance(raw_cfg, dict) else {}
    offload = raw_cfg.get("offload", {}) if isinstance(raw_cfg, dict) else {}

    cfg: dict[str, Any] = {}

    def set_if(key: str, value: Any) -> None:
        if value is not None:
            cfg[key] = value

    set_if("max_num_tokens", km.get("max_tokens"))
    set_if("max_batch_size", km.get("max_batch_size"))
    set_if("gpu_memory_budget", km.get("gpu_memory_budget"))
    set_if("topk", sparse.get("token_budget"))
    set_if("sink_budget", sparse.get("sink_budget"))
    set_if("recent_budget", sparse.get("recent_budget"))
    set_if("reuse_threshold_upper", offload.get("reuse_threshold_upper"))
    set_if("num_omp_threads", offload.get("num_omp_threads"))
    set_if("num_overlapped_heads", offload.get("num_overlapped_heads"))
    set_if("num_skip_layers", offload.get("num_skip_layers"))
    set_if("chunk_prefill_size", raw_cfg.get("chunk_prefill_size"))
    set_if("enable_cuda_graph", raw_cfg.get("enable_cuda_graph"))
    return cfg


def load_method_cfg(config_file: str | None, topk_override: float | None) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if config_file:
        raw_cfg = load_config_file(config_file)
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"config_file={config_file} should contain a mapping object.")
        cfg = yaml_cfg_to_runtime(raw_cfg)
    if topk_override is not None:
        cfg["topk"] = topk_override
    return cfg


def resolve_model_path(model_spec: str) -> tuple[str, str]:
    model_path = model_spec
    if not Path(model_spec).exists():
        model2path_path = REPO_ROOT / "config" / "model2path.json"
        if model2path_path.exists():
            model2path = json.loads(model2path_path.read_text(encoding="utf-8"))
            model_path = model2path.get(model_spec, model_spec)
    label = model_spec if model_path != model_spec else Path(model_path).name or model_spec
    return model_path, label


def load_first_prompt(data_file: str) -> str:
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompt = obj.get("input") or obj.get("prompt") or obj.get("text")
            if prompt:
                return str(prompt)
    raise ValueError(f"No usable prompt found in data file: {data_file}")


def infer_dtype(name: str) -> torch.dtype:
    table = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }
    key = name.strip().lower()
    if key not in table:
        raise ValueError(f"Unsupported dtype: {name}")
    return table[key]


def load_model_and_tokenizer(model_path: str, dtype: torch.dtype, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=False
    )
    generation_config = GenerationConfig.from_pretrained(model_path)
    eos_token_ids = generation_config.eos_token_id
    if not isinstance(eos_token_ids, list):
        eos_token_ids = [eos_token_ids]

    model_kwargs = {"torch_dtype": dtype}
    if importlib.util.find_spec("accelerate") is not None:
        model_kwargs["device_map"] = device
        model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs).eval()
    else:
        model = (
            AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
            .to(device)
            .eval()
        )
    return model, tokenizer, eos_token_ids


def derive_budget_tokens(
    input_tokens: int,
    explicit_budget: int | None,
    topk: float | None,
    sink: int,
    recent: int,
) -> int:
    if explicit_budget is not None:
        return max(int(explicit_budget), 0)
    if topk is None:
        return 0
    if 0.0 < topk < 1.0:
        dynamic_tokens = int(math.ceil(input_tokens * topk))
    else:
        dynamic_tokens = int(math.ceil(topk))
    return max(dynamic_tokens + sink + recent, 0)


def normalize_chunk_prefill_size(raw_size: int | None) -> int | None:
    if raw_size is None:
        return None
    size = int(raw_size)
    if size <= 0:
        return None
    if size < 2:
        raise ValueError(
            f"chunk_prefill_size must be >= 2 when enabled, got {size}."
        )
    return size


def build_prefill_chunk_lengths(total_tokens: int, chunk_size: int | None) -> list[int]:
    if chunk_size is None or total_tokens <= chunk_size:
        return [total_tokens]

    lengths: list[int] = []
    remaining = total_tokens
    while remaining > 0:
        take = min(chunk_size, remaining)
        lengths.append(take)
        remaining -= take

    if len(lengths) > 1 and lengths[-1] == 1:
        donor = len(lengths) - 2
        while donor >= 0 and lengths[donor] <= 2:
            donor -= 1
        if donor < 0:
            return [total_tokens]
        lengths[donor] -= 1
        lengths[-1] += 1

    return lengths


def estimate_pool_pages(
    *,
    n_layers: int,
    input_tokens: int,
    total_tokens: int,
    batch_size: int,
    page_size: int,
    page_budget: int | None,
    chunked_prefill: bool = False,
) -> tuple[int, int]:
    input_pages = ceil_div(input_tokens, page_size)
    total_pages = ceil_div(total_tokens, page_size)

    if page_budget is None:
        gpu_pages = batch_size * n_layers * total_pages + 8
        cpu_pages = 1
        return gpu_pages, cpu_pages

    kept_pages = min(page_budget, total_pages)
    dg_tokens = max(input_pages - 1, 0)
    dg_pages = ceil_div(dg_tokens, page_size) if dg_tokens > 0 else 0

    if chunked_prefill:
        # During chunked prefill we must keep the full prompt KV for every layer
        # until the final prefill chunk finishes and eviction can happen.
        gpu_pages = batch_size * n_layers * (input_pages + dg_pages)
        gpu_pages += batch_size * (n_layers + 8)
        cpu_pages = batch_size * n_layers * total_pages + batch_size * n_layers
        return gpu_pages, cpu_pages

    gpu_pages = batch_size * (
        input_pages + (n_layers - 1) * kept_pages + n_layers * dg_pages
    )
    gpu_pages += batch_size * (n_layers + 8)
    cpu_pages = batch_size * n_layers * total_pages + batch_size * n_layers
    return gpu_pages, cpu_pages


def estimate_page_bytes(
    *,
    model_cfg,
    page_size: int,
    dtype: torch.dtype,
) -> int:
    n_kv_heads = int(model_cfg.num_key_value_heads)
    head_dim = int(model_cfg.hidden_size // model_cfg.num_attention_heads)
    return 2 * page_size * n_kv_heads * head_dim * int(dtype.itemsize)


def enable_freekv(
    model,
    model_cfg,
    dtype: torch.dtype,
    device: torch.device,
    *,
    batch_size: int,
    input_tokens: int,
    total_tokens: int,
    page_size: int,
    budget_tokens: int,
    sink_tokens: int,
    recent_tokens: int,
    spec_ret: bool,
    recall_impl: str,
    cpu_layout: str,
    corr: float | None,
    thread_pool: int,
    n_recall_stream: int,
    chunked_prefill: bool,
    gpu_memory_budget_gb: float | None,
):
    page_budget = ceil_div(budget_tokens, page_size) if budget_tokens > 0 else None
    if page_budget is not None:
        n_sink_pages = ceil_div(max(sink_tokens, 0), page_size) if sink_tokens > 0 else 0
        n_win_pages = max(2, ceil_div(max(recent_tokens, 0), page_size))
        min_budget = n_sink_pages + n_win_pages + 1
        page_budget = max(page_budget, min_budget)
        page_topk = page_budget - 1
    else:
        n_sink_pages = 0
        n_win_pages = 2
        page_topk = None

    gpu_pages_required, cpu_pages = estimate_pool_pages(
        n_layers=int(model_cfg.num_hidden_layers),
        input_tokens=input_tokens,
        total_tokens=total_tokens,
        batch_size=batch_size,
        page_size=page_size,
        page_budget=page_budget,
        chunked_prefill=chunked_prefill and page_budget is not None,
    )
    gpu_pages = int(gpu_pages_required)
    page_bytes = estimate_page_bytes(model_cfg=model_cfg, page_size=page_size, dtype=dtype)
    if gpu_memory_budget_gb is not None:
        if float(gpu_memory_budget_gb) <= 0.0:
            raise ValueError(
                f"gpu_memory_budget_gb must be > 0 when set, got {gpu_memory_budget_gb}."
            )
        budget_pages = int((float(gpu_memory_budget_gb) * (1 << 30)) // page_bytes)
        if budget_pages <= 0:
            raise ValueError(
                f"gpu_memory_budget_gb={gpu_memory_budget_gb} is too small for page_size={page_size}."
            )
        # Treat yaml/CLI gpu_memory_budget as an upper bound on the GPU KV pool.
        # Using max(required, budget) forced a ~40GiB pool whenever the yaml said
        # gpu_memory_budget: 40, which OOMs on single-GPU runs with weights already
        # resident. Cap instead; fail clearly if the workload needs more than budget.
        capped = min(gpu_pages, budget_pages)
        if capped < gpu_pages_required:
            need_gb = float(gpu_pages_required * page_bytes / (1024**3))
            cap_gb = float(gpu_memory_budget_gb)
            raise ValueError(
                "GPU KV pool from workload exceeds gpu_memory_budget_gb cap: "
                f"required_pages={gpu_pages_required} (~{need_gb:.2f} GiB at this page_size), "
                f"budget_pages={budget_pages} (cap ~{cap_gb} GiB). "
                "Raise gpu_memory_budget in yaml, pass a larger --gpu-memory-budget-gb, "
                "or reduce seq_len / disable chunked prefill."
            )
        gpu_pages = capped

    infer_state = adapter.enable_offload(
        model,
        dtype=dtype,
        device=device,
        page_size=page_size,
        page_budgets=page_budget,
        page_topks=page_topk,
        n_max_pages=gpu_pages,
        n_max_cpu_pages=cpu_pages,
        n_sink_pages=n_sink_pages,
        n_win_pages=n_win_pages,
        group_size=1,
        cpu_layout=cpu_layout,
        spec_ret=bool(spec_ret and page_budget is not None),
        thread_pool_size=thread_pool,
        n_recall_stream=n_recall_stream,
        recall_impl=recall_impl if page_budget is not None else None,
        corr=corr if page_budget is not None else None,
    )

    runtime_meta = {
        "page_size": page_size,
        "budget_tokens": budget_tokens,
        "page_budget": page_budget,
        "sink_tokens": sink_tokens,
        "sink_pages": n_sink_pages,
        "recent_tokens": recent_tokens,
        "recent_pages": n_win_pages,
        "page_topk": page_topk,
        "gpu_pool_pages": gpu_pages,
        "gpu_pool_pages_required": int(gpu_pages_required),
        "gpu_page_bytes": int(page_bytes),
        "gpu_pool_bytes": int(gpu_pages * page_bytes),
        "gpu_pool_gb": float(gpu_pages * page_bytes / (1024**3)),
        "gpu_memory_budget_gb": (
            float(gpu_memory_budget_gb) if gpu_memory_budget_gb is not None else None
        ),
        "cpu_pool_pages": cpu_pages,
        "spec_ret": bool(spec_ret and page_budget is not None),
        "recall_impl": recall_impl if page_budget is not None else None,
        "corr": corr if page_budget is not None else None,
        "cpu_layout": cpu_layout,
        "mode": "freekv" if page_budget is not None else "full_attention",
    }
    return infer_state, runtime_meta


def model_forward_with_optional_logits_to_keep(model, **kwargs):
    supports = getattr(model, "_supports_logits_to_keep", None)
    if supports is None:
        try:
            sig = inspect.signature(model.forward)
            supports = "logits_to_keep" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            supports = True
        setattr(model, "_supports_logits_to_keep", supports)

    if supports:
        try:
            return model(**kwargs, logits_to_keep=1)
        except TypeError as exc:
            if "logits_to_keep" not in str(exc):
                raise
            setattr(model, "_supports_logits_to_keep", False)
    return model(**kwargs)


def generate_with_chunked_prefill(
    model,
    infer_state,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_new_tokens: int,
    chunk_lengths: list[int],
) -> tuple[torch.Tensor, int, list[int]]:
    start = 0
    last_outputs = None
    for idx, chunk_len in enumerate(chunk_lengths):
        end = start + chunk_len
        infer_state.set_prefill_chunk(is_last_chunk=(idx == len(chunk_lengths) - 1))
        last_outputs = model_forward_with_optional_logits_to_keep(
            model,
            input_ids=input_ids[:, start:end].contiguous(),
            attention_mask=attention_mask[:, start:end].contiguous(),
            past_key_values=None,
            use_cache=False,
            return_dict=True,
        )
        start = end

    infer_state.set_prefill_chunk(True)
    assert last_outputs is not None

    generated_chunks: list[torch.Tensor] = []
    next_tokens = torch.argmax(last_outputs.logits[:, -1, :], dim=-1).to(
        dtype=input_ids.dtype
    )
    current_tokens = next_tokens[:, None]
    generated_chunks.append(current_tokens)

    for _ in range(max_new_tokens - 1):
        outputs = model_forward_with_optional_logits_to_keep(
            model,
            input_ids=current_tokens,
            attention_mask=torch.ones_like(current_tokens),
            past_key_values=None,
            use_cache=False,
            return_dict=True,
        )
        next_tokens = torch.argmax(outputs.logits[:, -1, :], dim=-1).to(
            dtype=input_ids.dtype
        )
        current_tokens = next_tokens[:, None]
        generated_chunks.append(current_tokens)

    return torch.cat([input_ids, *generated_chunks], dim=-1), len(chunk_lengths), chunk_lengths


def generate_once(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_ids: list[int],
    pad_token_id: int,
    infer_state=None,
    chunk_prefill_size: int | None = None,
):
    chunk_lengths = build_prefill_chunk_lengths(
        int(input_ids.shape[-1]), chunk_prefill_size
    )
    if infer_state is not None and len(chunk_lengths) > 1:
        return generate_with_chunked_prefill(
            model,
            infer_state,
            input_ids,
            attention_mask,
            max_new_tokens=max_new_tokens,
            chunk_lengths=chunk_lengths,
        )

    return model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        min_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=eos_token_ids,
        pad_token_id=pad_token_id,
        past_key_values=None,
    ), 1, chunk_lengths


def run_one_epoch(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_ids: list[int],
    pad_token_id: int,
    batch_size: int,
    drop_first_decode_steps: int,
    infer_state=None,
    chunk_prefill_size: int | None = None,
) -> tuple[torch.Tensor, float, int, float, float, float, dict | None]:
    model.tbt_stat_ms.clear()
    if infer_state is not None:
        infer_state.reset_transfer_stats()
    output, prefill_steps, _prefill_chunk_lengths = generate_once(
        model,
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
        pad_token_id=pad_token_id,
        infer_state=infer_state,
        chunk_prefill_size=chunk_prefill_size,
    )

    step_lat_ms = list(model.tbt_stat_ms)
    if not step_lat_ms or len(step_lat_ms) < prefill_steps:
        raise RuntimeError("FreeKV timing hook did not record any step latencies.")

    completion_tokens = int((output.shape[-1] - input_ids.shape[-1]) * batch_size)
    prefill_latency_s = sum(step_lat_ms[:prefill_steps]) / 1000.0

    decode_step_lat_ms = step_lat_ms[prefill_steps:]
    if len(decode_step_lat_ms) > drop_first_decode_steps:
        used_decode_lat_ms = decode_step_lat_ms[drop_first_decode_steps:]
    else:
        used_decode_lat_ms = decode_step_lat_ms

    decode_latency_ms_per_step = (
        statistics.mean(used_decode_lat_ms) if used_decode_lat_ms else 0.0
    )
    total_decode_ms = sum(used_decode_lat_ms)
    decode_tokens_per_s = (
        batch_size * len(used_decode_lat_ms) / total_decode_ms * 1000.0
        if total_decode_ms > 0.0
        else 0.0
    )
    internal_elapsed_s = sum(step_lat_ms) / 1000.0
    transfer_stats = (
        infer_state.export_transfer_stats() if infer_state is not None else None
    )
    return (
        output,
        internal_elapsed_s,
        completion_tokens,
        prefill_latency_s,
        decode_latency_ms_per_step,
        decode_tokens_per_s,
        transfer_stats,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FreeKV n2n benchmark aligned with SGLang LiteCache speedup outputs."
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
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)
        log(f"[CUDA] CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")

    if args.batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {args.batch_size}.")
    if args.epoch <= 0:
        raise ValueError(f"epoch must be > 0, got {args.epoch}.")
    if args.warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {args.warmup}.")
    if args.page_size <= 0:
        raise ValueError(f"page_size must be > 0, got {args.page_size}.")

    args.data = resolve_cli_path(args.data)
    if args.config_file:
        args.config_file = resolve_cli_path(args.config_file, extra_roots=[THIS_DIR.parent])

    cfg = load_method_cfg(args.config_file, args.topk)
    model_path, model_label = resolve_model_path(args.model)
    dtype = infer_dtype(args.dtype)
    device = torch.device(args.device)

    log(f"[MODEL] loading model={args.model} resolved_path={model_path}")
    model, tokenizer, eos_token_ids = load_model_and_tokenizer(model_path, dtype, device)
    model_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

    prompt = load_first_prompt(args.data)
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    input_tokens = int(prompt_ids.shape[-1])
    expected_total_tokens = input_tokens + args.num_decode_steps + 1
    log(
        f"[DATA] prompt_tokens={input_tokens} expected_total_tokens={expected_total_tokens} "
        f"max_seq_len={args.max_seq_len}"
    )
    if expected_total_tokens > args.max_seq_len:
        log(
            f"[WARN] expected_total_tokens={expected_total_tokens} exceeds "
            f"max_seq_len={args.max_seq_len}. FreeKV will still run the prompt as-is."
        )

    topk = cfg.get("topk")
    sink = int(cfg.get("sink_budget", 4) if args.sink is None else args.sink)
    recent = int(cfg.get("recent_budget", 64) if args.recent is None else args.recent)
    corr = cfg.get("reuse_threshold_upper") if args.corr is None else args.corr
    thread_pool = int(cfg.get("num_omp_threads", 2) if args.thread_pool is None else args.thread_pool)
    chunk_prefill_size = normalize_chunk_prefill_size(
        cfg.get("chunk_prefill_size")
        if args.chunk_prefill_size is None
        else args.chunk_prefill_size
    )
    gpu_memory_budget_gb = (
        float(args.gpu_memory_budget_gb)
        if args.gpu_memory_budget_gb is not None
        else (
            float(cfg.get("gpu_memory_budget"))
            if cfg.get("gpu_memory_budget") is not None
            else None
        )
    )
    prefill_chunk_lengths = build_prefill_chunk_lengths(input_tokens, chunk_prefill_size)
    budget_tokens = derive_budget_tokens(
        input_tokens=input_tokens,
        explicit_budget=args.budget,
        topk=topk,
        sink=sink,
        recent=recent,
    )

    infer_state, runtime_meta = enable_freekv(
        model,
        model_cfg,
        dtype,
        device,
        batch_size=args.batch_size,
        input_tokens=input_tokens,
        total_tokens=expected_total_tokens,
        page_size=args.page_size,
        budget_tokens=budget_tokens,
        sink_tokens=sink,
        recent_tokens=recent,
        spec_ret=args.spec_ret,
        recall_impl=args.recall_impl,
        cpu_layout=args.cpu_layout,
        corr=float(corr) if corr is not None else None,
        thread_pool=thread_pool,
        n_recall_stream=args.n_recall_stream,
        chunked_prefill=len(prefill_chunk_lengths) > 1,
        gpu_memory_budget_gb=gpu_memory_budget_gb,
    )

    log(
        f"[FreeKV] mode={runtime_meta['mode']} topk={topk} budget_tokens={budget_tokens} "
        f"page_budget={runtime_meta['page_budget']} sink={sink} recent={recent} "
        f"spec_ret={runtime_meta['spec_ret']} corr={runtime_meta['corr']} "
        f"gpu_mem_budget_gb={runtime_meta['gpu_memory_budget_gb']} "
        f"gpu_pool_gb={runtime_meta['gpu_pool_gb']:.2f} "
        f"chunk_prefill_size={chunk_prefill_size} "
        f"chunked_prefill={'yes' if len(prefill_chunk_lengths) > 1 else 'no'}"
    )
    infer_state.set_transfer_stats_enabled(args.record_transfer_stats)
    runtime_meta["chunk_prefill_size"] = chunk_prefill_size
    runtime_meta["prefill_chunk_lengths"] = prefill_chunk_lengths
    runtime_meta["chunked_prefill_enabled"] = len(prefill_chunk_lengths) > 1
    runtime_meta["transfer_stats_enabled"] = bool(args.record_transfer_stats)

    input_ids = prompt_ids.to(device)
    if args.batch_size > 1:
        input_ids = input_ids.repeat(args.batch_size, 1)
    attention_mask = torch.ones_like(input_ids, device=device)

    max_new_tokens = args.num_decode_steps + 1
    total_iters = args.warmup + args.epoch
    epoch_latencies: list[float] = []
    epoch_tps: list[float] = []
    epoch_tokens: list[int] = []
    epoch_prompt_tokens: list[int] = []
    epoch_e2e_tokens: list[int] = []
    epoch_e2e_tps: list[float] = []
    epoch_prefill_latencies: list[float] = []
    epoch_decode_latencies_ms: list[float] = []
    epoch_decode_tps: list[float] = []
    epoch_transfer_stats: list[dict] = []
    last_output = None

    with torch.no_grad():
        for i in range(total_iters):
            phase = "warmup" if i < args.warmup else "epoch"
            phase_idx = i + 1 if phase == "warmup" else i - args.warmup + 1
            phase_total = args.warmup if phase == "warmup" else args.epoch
            (
                out,
                elapsed_s,
                completion_tokens,
                prefill_latency_s,
                decode_latency_ms_per_step,
                decode_tokens_per_s,
                transfer_stats,
            ) = run_one_epoch(
                model,
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_token_ids,
                pad_token_id=(
                    tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else eos_token_ids[0]
                ),
                batch_size=args.batch_size,
                drop_first_decode_steps=args.drop_first_decode_steps,
                infer_state=infer_state,
                chunk_prefill_size=chunk_prefill_size,
            )
            last_output = out
            tok_per_s = completion_tokens / elapsed_s if elapsed_s > 0.0 else float("inf")
            prompt_tokens = int(args.batch_size * input_tokens)
            e2e_total_tokens = int(prompt_tokens + completion_tokens)
            e2e_tok_per_s = (
                e2e_total_tokens / elapsed_s if elapsed_s > 0.0 else float("inf")
            )
            print(f"Prefilling latency: {prefill_latency_s:.3f} s", flush=True)
            print(
                f"Decoding latency: {decode_latency_ms_per_step:.3f} ms/step, "
                f"Throughput: {decode_tokens_per_s:.3f} tokens/s",
                flush=True,
            )
            print(
                "End-to-end throughput: "
                f"{e2e_tok_per_s:.3f} tokens/s "
                "(formula: (prompt_tokens + completion_tokens) / elapsed_s)",
                flush=True,
            )
            log(
                f"[BENCH] phase={phase} iter={phase_idx}/{phase_total} elapsed_s={elapsed_s:.4f} "
                f"prompt_tokens={prompt_tokens} completion_tokens={completion_tokens} "
                f"tok_per_s={tok_per_s:.2f} e2e_tok_per_s={e2e_tok_per_s:.2f}"
            )
            if args.record_transfer_stats and transfer_stats is not None:
                log(
                    f"[TRANSFER] phase={phase} iter={phase_idx}/{phase_total} "
                    f"decode_steps={transfer_stats['decode_steps']} "
                    f"total_bytes={transfer_stats['total_bytes']} "
                    f"avg_bytes_per_step={transfer_stats['avg_bytes_per_step']:.1f}"
                )
                log(
                    f"[HIT] phase={phase} iter={phase_idx}/{phase_total} "
                    f"selected_pages={transfer_stats.get('total_selected_pages', 0)} "
                    f"recalled_pages={transfer_stats.get('total_recalled_pages', 0)} "
                    f"hit_rate={transfer_stats.get('overall_hit_rate', 0.0):.4f}"
                )

            if phase == "epoch":
                epoch_latencies.append(elapsed_s)
                epoch_tps.append(tok_per_s)
                epoch_tokens.append(completion_tokens)
                epoch_prompt_tokens.append(prompt_tokens)
                epoch_e2e_tokens.append(e2e_total_tokens)
                epoch_e2e_tps.append(e2e_tok_per_s)
                epoch_prefill_latencies.append(prefill_latency_s)
                epoch_decode_latencies_ms.append(decode_latency_ms_per_step)
                epoch_decode_tps.append(decode_tokens_per_s)
                if transfer_stats is not None:
                    epoch_transfer_stats.append(transfer_stats)

    if not epoch_latencies:
        raise RuntimeError("No epoch runs completed. Please set --epoch >= 1.")

    avg_latency = statistics.mean(epoch_latencies)
    p50_latency = statistics.median(epoch_latencies)
    avg_tps = statistics.mean(epoch_tps)
    total_tokens = sum(epoch_tokens)
    total_time = sum(epoch_latencies)
    overall_tps = total_tokens / total_time if total_time > 0 else float("inf")
    avg_e2e_tps = statistics.mean(epoch_e2e_tps)
    total_e2e_tokens = sum(epoch_e2e_tokens)
    overall_e2e_tps = total_e2e_tokens / total_time if total_time > 0 else float("inf")
    avg_prefill_latency = statistics.mean(epoch_prefill_latencies)
    avg_decode_latency_ms = statistics.mean(epoch_decode_latencies_ms)
    avg_decode_tps = statistics.mean(epoch_decode_tps)

    runtime_meta.update(
        {
            "model_label": model_label,
            "model_path": model_path,
            "topk": topk,
            "drop_first_decode_steps": args.drop_first_decode_steps,
            "thread_pool": thread_pool,
            "num_hidden_layers": int(model_cfg.num_hidden_layers),
            "num_attention_heads": int(model_cfg.num_attention_heads),
            "num_key_value_heads": int(model_cfg.num_key_value_heads),
        }
    )

    result = {
        "status": "ok",
        "method": args.method,
        "config_file": args.config_file,
        "data": args.data,
        "batch_size": args.batch_size,
        "max_seq_len": args.max_seq_len,
        "warmup": args.warmup,
        "epoch": args.epoch,
        "input_tokens": input_tokens,
        "avg_elapsed_s": avg_latency,
        "p50_elapsed_s": p50_latency,
        "avg_tokens_per_s": avg_tps,
        "overall_tokens_per_s": overall_tps,
        "avg_output_tokens_per_s": avg_tps,
        "overall_output_tokens_per_s": overall_tps,
        "avg_e2e_tokens_per_s": avg_e2e_tps,
        "overall_e2e_tokens_per_s": overall_e2e_tps,
        "e2e_tokens_per_s_definition": "(prompt_tokens + completion_tokens) / elapsed_s",
        "avg_prompt_tokens": statistics.mean(epoch_prompt_tokens),
        "avg_completion_tokens": statistics.mean(epoch_tokens),
        "avg_e2e_total_tokens": statistics.mean(epoch_e2e_tokens),
        "epoch_elapsed_s": epoch_latencies,
        "epoch_tokens_per_s": epoch_tps,
        "epoch_output_tokens_per_s": epoch_tps,
        "epoch_e2e_tokens_per_s": epoch_e2e_tps,
        "epoch_prompt_tokens": epoch_prompt_tokens,
        "epoch_completion_tokens": epoch_tokens,
        "epoch_e2e_total_tokens": epoch_e2e_tokens,
        "avg_prefill_latency_s": avg_prefill_latency,
        "avg_decode_latency_ms_per_step": avg_decode_latency_ms,
        "avg_decode_tokens_per_s": avg_decode_tps,
        # Match myTransformer/LiteCache speedup throughput definition:
        # drop first N decode steps, then tokens/s over remaining decode steps only.
        "Litecache_throughput": avg_decode_tps,
        "Litecache_throughput_definition": (
            "batch_size * used_decode_steps / sum(used_decode_step_latency_ms) * 1000"
        ),
        "Litecache_throughput_drop_first_decode_steps": int(args.drop_first_decode_steps),
        "epoch_prefill_latency_s": epoch_prefill_latencies,
        "epoch_decode_latency_ms_per_step": epoch_decode_latencies_ms,
        "epoch_decode_tokens_per_s": epoch_decode_tps,
        "epoch_Litecache_throughput": epoch_decode_tps,
        "runtime_meta": runtime_meta,
    }
    if args.record_transfer_stats:
        result["epoch_decode_transfer_stats"] = epoch_transfer_stats

    log(
        f"[SUMMARY] method={args.method} batch_size={args.batch_size} seq={args.max_seq_len} "
        f"avg_elapsed_s={avg_latency:.4f} p50_elapsed_s={p50_latency:.4f} "
        f"avg_tok_per_s={avg_tps:.2f} overall_tok_per_s={overall_tps:.2f} "
        f"avg_e2e_tok_per_s={avg_e2e_tps:.2f} overall_e2e_tok_per_s={overall_e2e_tps:.2f}"
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)

    if args.print_output and last_output is not None:
        decoded = tokenizer.decode(last_output[0], skip_special_tokens=False)
        print(decoded, flush=True)

    if args.result_json:
        out_path = Path(resolve_cli_path(args.result_json))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"[WRITE] result_json={out_path}")

    try:
        infer_state.close()
    except Exception as e:
        log(f"[CLEANUP_WARN] infer_state.close failed: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
