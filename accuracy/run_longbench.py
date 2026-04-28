#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import random
import sys
import threading
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
FREEKV_SOURCE_DIR = REPO_ROOT / "source"

from dataloader import LongBenchManager
from n2n_freekv import (
    derive_budget_tokens,
    enable_freekv,
    infer_dtype,
    load_method_cfg,
    load_model_and_tokenizer,
    normalize_chunk_prefill_size,
    resolve_cli_path,
    resolve_model_path,
)


QA_NEWLINE_STOP_TASKS = {
    "2wikimqa",
    "hotpotqa",
    "musique",
    "multifieldqa_en",
    "narrativeqa",
    "qasper",
    "samsum",
}


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def load_eval_tokenizer_settings(tokenizer):
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    def apply_chat_template(prompt: str, tok):
        messages = [{"role": "user", "content": prompt}]
        if hasattr(tok, "apply_chat_template"):
            prompt_text = tok.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
            return tok(prompt_text)
        return tok(prompt)

    return tokenizer, apply_chat_template


def get_dataset(args):
    if args.dataset_name != "longbench":
        raise ValueError(f"Unsupported dataset_name: {args.dataset_name}")
    dataset_manager = LongBenchManager(
        args.dataset_path,
        args.dataset_path,
        "test",
        args.e,
    )
    tasks = (
        dataset_manager.get_dataset_names(with_e=args.e)
        if args.tasks is None
        else args.tasks.split(",")
    )
    log(f"Datasets: {tasks}")
    return dataset_manager, tasks


def build_runtime_cfg(args):
    cfg = {}
    if args.config_file:
        cfg = load_method_cfg(args.config_file, args.topk)

    topk = cfg.get("topk")
    if args.topk is not None:
        topk = args.topk

    sink = int(args.sink if args.sink is not None else cfg.get("sink_budget", 4))
    recent = int(
        args.recent if args.recent is not None else cfg.get("recent_budget", 64)
    )
    chunk_prefill_size = normalize_chunk_prefill_size(
        args.chunk_prefill_size
        if args.chunk_prefill_size is not None
        else cfg.get("chunk_prefill_size")
    )

    return {
        "topk": topk,
        "sink": sink,
        "recent": recent,
        "chunk_prefill_size": chunk_prefill_size,
    }


def build_generate_eos_token_ids(
    base_eos_token_ids: list[int],
    tokenizer,
    dataset_name: str,
    dataset_category,
) -> list[int]:
    eos_ids = list(base_eos_token_ids)
    task_name = dataset_name[:-2] if dataset_name.endswith("_e") else dataset_name
    if task_name in QA_NEWLINE_STOP_TASKS and dataset_category and "QA" in dataset_category:
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        if newline_ids:
            newline_id = int(newline_ids[-1])
            if newline_id not in eos_ids:
                eos_ids.append(newline_id)
    return eos_ids


def greedy_generate_with_chunked_prefill(
    model,
    infer_state,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_ids: list[int] | None,
    chunk_prefill_size: int | None,
    min_new_tokens: int = 0,
    ignore_eos: bool = False,
) -> torch.Tensor:
    from n2n_freekv import build_prefill_chunk_lengths

    chunk_lengths = build_prefill_chunk_lengths(
        int(input_ids.shape[-1]), chunk_prefill_size
    )
    if len(chunk_lengths) <= 1:
        generate_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=model.generation_config.pad_token_id,
            past_key_values=None,
        )
        if eos_token_ids and not ignore_eos:
            generate_kwargs["eos_token_id"] = eos_token_ids
        if min_new_tokens > 0:
            generate_kwargs["min_new_tokens"] = min_new_tokens
        return model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generate_kwargs,
        )

    if input_ids.shape[0] != 1:
        raise ValueError("chunked prefill greedy generation currently supports batch_size=1 only")

    eos_token_set = set(int(x) for x in (eos_token_ids or []))
    start = 0
    last_outputs = None
    for idx, chunk_len in enumerate(chunk_lengths):
        end = start + chunk_len
        infer_state.set_prefill_chunk(is_last_chunk=(idx == len(chunk_lengths) - 1))
        last_outputs = model(
            input_ids=input_ids[:, start:end].contiguous(),
            attention_mask=attention_mask[:, start:end].contiguous(),
            past_key_values=None,
            use_cache=False,
            return_dict=True,
            logits_to_keep=1,
        )
        start = end

    infer_state.set_prefill_chunk(True)
    assert last_outputs is not None

    generated_chunks = []
    current_tokens = torch.argmax(last_outputs.logits[:, -1, :], dim=-1).to(
        dtype=input_ids.dtype
    )[:, None]
    generated_chunks.append(current_tokens)

    if (
        not ignore_eos
        and eos_token_set
        and max_new_tokens <= 1
        and int(current_tokens[0, 0].item()) in eos_token_set
    ):
        return torch.cat([input_ids, *generated_chunks], dim=-1)

    for step_idx in range(1, max_new_tokens):
        outputs = model(
            input_ids=current_tokens,
            attention_mask=torch.ones_like(current_tokens),
            past_key_values=None,
            use_cache=False,
            return_dict=True,
            logits_to_keep=1,
        )
        next_tokens = torch.argmax(outputs.logits[:, -1, :], dim=-1).to(
            dtype=input_ids.dtype
        )[:, None]
        generated_chunks.append(next_tokens)
        current_tokens = next_tokens

        if ignore_eos or not eos_token_set:
            continue
        if step_idx + 1 < max(min_new_tokens, 1):
            continue
        if int(current_tokens[0, 0].item()) in eos_token_set:
            break

    return torch.cat([input_ids, *generated_chunks], dim=-1)


def heartbeat_loop(stop_event, dataset_name, sample_id, input_len, heartbeat_sec, start_t):
    while not stop_event.wait(timeout=heartbeat_sec):
        elapsed = time.time() - start_t
        log(
            f"[HEARTBEAT] dataset={dataset_name} sample={sample_id} "
            f"elapsed={elapsed:.1f}s input_tokens={input_len}"
        )


def run_dataset(
    args,
    dataset_manager,
    tokenizer,
    apply_chat_template,
    model,
    infer_state,
    runtime_cfg,
    base_eos_token_ids,
    device,
    dataset_name,
):
    out_file = Path(args.output_dir) / f"{dataset_name}.jsonl"
    raw_data = dataset_manager.get_data(dataset_name)
    dataset_offset = max(int(args.dataset_offset), 0)

    if args.resume_existing and out_file.exists():
        existing_rows = sum(1 for _ in out_file.open("r", encoding="utf-8"))
        if dataset_offset == 0:
            dataset_offset = existing_rows
        elif existing_rows != dataset_offset:
            raise ValueError(
                f"resume_existing mismatch for {dataset_name}: "
                f"existing_rows={existing_rows} dataset_offset={dataset_offset}"
            )

    if dataset_offset > 0:
        if dataset_offset >= len(raw_data):
            log(
                f"[RESUME] dataset={dataset_name} existing_rows={dataset_offset} "
                f"total_rows={len(raw_data)} skip=yes"
            )
            return
        log(
            f"[RESUME] dataset={dataset_name} existing_rows={dataset_offset} "
            f"total_rows={len(raw_data)} skip=no"
        )
        raw_data = raw_data.select(range(dataset_offset, len(raw_data)))

    if args.dataset_limit > 0:
        raw_data = raw_data.select(range(min(args.dataset_limit, len(raw_data))))

    _, dataset_maxlen, dataset_category = dataset_manager.get_dataset_info(dataset_name)
    log(
        f"[DATASET] {dataset_name} samples={len(raw_data)} "
        f"max_new_tokens={dataset_maxlen} max_seq_len={args.max_seq_len}"
    )

    process_fn = partial(
        dataset_manager.process_raw_data,
        tokenizer=tokenizer,
        apply_chat_template=apply_chat_template,
        task=dataset_name,
        max_length=args.max_seq_len - dataset_maxlen,
        truncate_from_middle=True,
    )

    remove_columns = []
    for key in raw_data[0]:
        if key not in ["length", "all_classes", "answers"]:
            remove_columns.append(key)

    encoded_data = raw_data.map(
        process_fn,
        batched=True,
        num_proc=1,
        batch_size=10,
        with_indices=True,
        remove_columns=remove_columns,
    )

    if out_file.exists() and dataset_offset == 0:
        out_file.unlink()

    eos_token_ids = build_generate_eos_token_ids(
        base_eos_token_ids,
        tokenizer,
        dataset_name,
        dataset_category,
    )
    task_name = dataset_name[:-2] if dataset_name.endswith("_e") else dataset_name
    is_code_completion_task = task_name in {"lcc", "repobench-p"}

    limit = args.dataset_limit if args.dataset_limit > 0 else len(encoded_data)
    for i in range(min(limit, len(encoded_data))):
        row = encoded_data[i]
        global_index = dataset_offset + i
        input_ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
        attention_mask = torch.tensor(
            [row["attention_mask"]], dtype=torch.long, device=device
        )
        input_len = int(input_ids.shape[-1])
        sample_id = global_index

        log(
            f"[SAMPLE-START] dataset={dataset_name} sample={sample_id} "
            f"input_tokens={input_len} max_new_tokens={dataset_maxlen}"
        )

        start_t = time.time()
        stop_event = threading.Event()
        hb_thread = threading.Thread(
            target=heartbeat_loop,
            args=(
                stop_event,
                dataset_name,
                sample_id,
                input_len,
                max(1, int(args.heartbeat_sec)),
                start_t,
            ),
            daemon=True,
        )
        hb_thread.start()

        try:
            with torch.no_grad():
                output = greedy_generate_with_chunked_prefill(
                    model,
                    infer_state,
                    input_ids,
                    attention_mask,
                    max_new_tokens=dataset_maxlen,
                    eos_token_ids=eos_token_ids,
                    chunk_prefill_size=runtime_cfg["chunk_prefill_size"],
                )
        finally:
            stop_event.set()
            hb_thread.join(timeout=1)

        pred = tokenizer.decode(output[0, input_len:], skip_special_tokens=True)
        completion_tokens = int(output.shape[-1] - input_len)

        retry_reason = None
        if is_code_completion_task:
            if not pred.strip():
                retry_reason = "empty_pred"
            elif completion_tokens <= 1:
                retry_reason = f"completion_tokens={completion_tokens}"

        if retry_reason is not None:
            log(
                f"[RETRY] dataset={dataset_name} sample={sample_id} "
                f"reason={retry_reason}"
            )
            with torch.no_grad():
                retry_output = greedy_generate_with_chunked_prefill(
                    model,
                    infer_state,
                    input_ids,
                    attention_mask,
                    max_new_tokens=dataset_maxlen,
                    eos_token_ids=eos_token_ids,
                    chunk_prefill_size=runtime_cfg["chunk_prefill_size"],
                    min_new_tokens=min(16, dataset_maxlen),
                    ignore_eos=True,
                )
            retry_pred = tokenizer.decode(
                retry_output[0, input_len:],
                skip_special_tokens=True,
            )
            if retry_pred.strip():
                output = retry_output
                pred = retry_pred
                completion_tokens = int(output.shape[-1] - input_len)

        elapsed = time.time() - start_t
        pred_preview = pred.replace("\n", "\\n")[:120]
        log(
            f"[SAMPLE-END] dataset={dataset_name} sample={sample_id} "
            f"elapsed={elapsed:.2f}s completion_tokens={completion_tokens} "
            f"pred_chars={len(pred)} pred_preview='{pred_preview}'"
        )

        out_info = {}
        for k, v in row.items():
            if k in ["input_ids", "attention_mask"]:
                continue
            out_info[k] = [v]
        out_info["index"] = [global_index]

        dataset_manager.write_one_result_v3(
            args.output_dir,
            pred,
            0,
            out_info,
            dataset_name,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, default="longbench")
    parser.add_argument("--e", action="store_true", help="Evaluate on LongBench-E")
    parser.add_argument("--tasks", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config_file", type=str, default=None)
    parser.add_argument("--max_seq_len", type=int, default=131072)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--dataset_limit", type=int, default=0)
    parser.add_argument("--dataset_offset", type=int, default=0)
    parser.add_argument("--resume-existing", action="store_true", default=False)
    parser.add_argument("--dtype", type=str, default="bf16")
    parser.add_argument("--topk", type=float, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--sink", type=int, default=None)
    parser.add_argument("--recent", type=int, default=None)
    parser.add_argument("--page_size", type=int, default=32)
    parser.add_argument("--cpu_layout", type=str, default="HND", choices=["NHD", "HND"])
    parser.add_argument("--spec-ret", action="store_true", default=False)
    parser.add_argument(
        "--recall_impl",
        type=str,
        default="cuda_cpy",
        choices=["arkvale", "torch_cpy", "cuda_cpy"],
    )
    parser.add_argument("--corr", type=float, default=0.8)
    parser.add_argument("--thread_pool", type=int, default=16)
    parser.add_argument("--n_recall_stream", type=int, default=2)
    parser.add_argument("--chunk_prefill_size", type=int, default=None)
    parser.add_argument("--gpu_memory_budget_gb", type=float, default=None)
    parser.add_argument("--heartbeat-sec", type=int, default=30)
    args = parser.parse_args()

    if args.batch_size != 1:
        raise ValueError("FreeKV LongBench runner currently supports batch_size=1 only.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if args.config_file:
        args.config_file = resolve_cli_path(args.config_file)
    args.dataset_path = resolve_cli_path(args.dataset_path)
    os.makedirs(args.output_dir, exist_ok=True)

    log(f"Args: {args}")
    seed_everything(args.seed)

    dataset_manager, tasks = get_dataset(args)
    runtime_cfg = build_runtime_cfg(args)

    topk = runtime_cfg["topk"]
    sink = int(runtime_cfg["sink"])
    recent = int(runtime_cfg["recent"])
    if topk is None and args.budget is None:
        raise ValueError("Please provide --topk/--config_file or explicit --budget.")

    model_path, model_label = resolve_model_path(args.model)
    log(f"[MODEL] loading model={model_label} resolved_path={model_path}")

    device = torch.device("cuda:0")
    dtype = infer_dtype(args.dtype)
    model, tokenizer, eos_token_ids = load_model_and_tokenizer(model_path, dtype, device)
    tokenizer, apply_chat_template = load_eval_tokenizer_settings(tokenizer)

    dataset_maxlens = [
        dataset_manager.get_dataset_info(task)[1]
        for task in tasks
    ]
    max_new_tokens = max(dataset_maxlens) if dataset_maxlens else 0
    max_prompt_tokens = max(args.max_seq_len - max_new_tokens, 1)
    budget_tokens = derive_budget_tokens(
        max_prompt_tokens,
        args.budget,
        topk,
        sink,
        recent,
    )

    infer_state, freekv_meta = enable_freekv(
        model,
        model.config,
        dtype=dtype,
        device=device,
        batch_size=args.batch_size,
        input_tokens=max_prompt_tokens,
        total_tokens=args.max_seq_len,
        page_size=args.page_size,
        budget_tokens=budget_tokens,
        sink_tokens=sink,
        recent_tokens=recent,
        spec_ret=args.spec_ret,
        recall_impl=args.recall_impl,
        cpu_layout=args.cpu_layout,
        corr=args.corr if args.spec_ret else None,
        thread_pool=args.thread_pool,
        n_recall_stream=args.n_recall_stream,
        chunked_prefill=runtime_cfg["chunk_prefill_size"] is not None,
        gpu_memory_budget_gb=args.gpu_memory_budget_gb,
    )

    log(
        "[FreeKV] "
        f"mode={freekv_meta['mode']} topk={topk} budget_tokens={budget_tokens} "
        f"page_budget={freekv_meta['page_budget']} sink={sink} recent={recent} "
        f"chunk_prefill_size={runtime_cfg['chunk_prefill_size']} spec_ret={args.spec_ret}"
    )

    for dataset_name in tasks:
        run_dataset(
            args,
            dataset_manager,
            tokenizer,
            apply_chat_template,
            model,
            infer_state,
            runtime_cfg,
            eos_token_ids,
            device,
            dataset_name,
        )


if __name__ == "__main__":
    main()
