from typing import List, Union, Dict, Tuple, Optional
from collections import defaultdict
from contextlib import contextmanager
import os
import statistics

import torch
from torch import Tensor

from .kv_cache import KvPool, KvCache
from . import kernels
from . import utils
import atexit

Digest = Tuple[Tensor, Tensor]


@contextmanager
def _nvtx_range(label: str):
    torch.cuda.nvtx.range_push(label)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


class InferState:
    def __init__(
        self,
        n_layers,
        n_qo_heads,
        n_kv_heads,
        head_dim,
        page_size,
        dtype: torch.dtype,
        device: torch.device,
        page_budgets: Union[int, List[int]] = None,
        n_max_pages=None,
        n_unlimited_layers=None,
        n_max_bytes=None,
        page_topks: Union[int, List[int]] = None,
        n_max_cpu_pages=None,
        n_max_cpu_bytes=None,
        n_sink_pages=2,
        n_win_pages=2,
        use_sparse_attn=False,
        group_size=None,
        n_groups=None,
        cpu_layout="NHD",
        spec_ret=False,
        thread_pool_size=2,
        n_recall_stream=2,
        recall_impl=None,
        corr=None,
        corr_impl=None,
        corr_max_batch=16,
        **kwargs,
    ) -> None:
        self.n_layers = n_layers
        self.n_qo_heads = n_qo_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim

        self.dtype = dtype
        self.device = device

        if n_max_pages is None:
            assert n_max_bytes is not None
            n_max_pages = n_max_bytes // (
                2 * page_size * n_kv_heads * head_dim * dtype.itemsize
            )
        if n_max_cpu_pages is None:
            assert n_max_cpu_bytes is not None
            n_max_cpu_pages = n_max_cpu_bytes // (
                2 * page_size * n_kv_heads * head_dim * dtype.itemsize
            )
        if n_unlimited_layers is None:
            n_unlimited_layers = 0
        if not isinstance(page_budgets, (list, tuple)):
            page_budgets = [None] * n_unlimited_layers + [page_budgets] * (
                n_layers - n_unlimited_layers
            )
        full_attn_layers_env = os.getenv("FULLKV_LAYERS")
        if full_attn_layers_env:
            full_attn_layers = [
                int(x.strip()) for x in full_attn_layers_env.split(",") if x.strip()
            ]
            for layer_idx in full_attn_layers:
                assert 0 <= layer_idx < n_layers, (
                    f"FULL_ATTN_LAYERS has out-of-range layer index {layer_idx}, "
                    f"valid range is [0, {n_layers - 1}]"
                )
                page_budgets[layer_idx] = None
        if page_topks is None:
            page_topks = [b and b // 2 for b in page_budgets]
        elif not isinstance(page_topks, (list, tuple)):
            page_topks = [None] * n_unlimited_layers + [page_topks] * (
                n_layers - n_unlimited_layers
            )

        self.page_size = page_size
        self.n_max_pages = n_max_pages
        self.layer2budget = page_budgets
        self.budget2layers = defaultdict(list)
        for i, b in enumerate(page_budgets):
            self.budget2layers[b].append(i)
        self.layer2topk = page_topks
        self.n_sink_pages = n_sink_pages
        self.n_win_pages = n_win_pages
        assert n_win_pages >= 2
        self.use_sparse_attn = use_sparse_attn

        for i in range(n_layers):
            b = self.layer2budget[i]
            k = self.layer2topk[i]
            if b is not None:
                assert k is not None and k < b
                k = k - n_sink_pages - (n_win_pages - 1)
                assert k > 0
                self.layer2topk[i] = k

        self.layout = "NHD"
        self._i32 = dict(dtype=torch.int32, device=self.device)
        self._u8 = dict(dtype=torch.uint8, device=self.device)
        self._fp = dict(dtype=self.dtype, device=self.device)
        self._bool = dict(dtype=torch.bool, device=self.device)
        self._cpu_bool = dict(dtype=torch.bool, device=torch.device("cpu"))

        self._pool = KvPool(n_max_pages, page_size, n_kv_heads, head_dim, dtype, device)
        self.kv_caches: List[KvCache] = [None] * self.n_layers
        self.dg_caches: List[KvCache] = [None] * self.n_layers
        self._cpu_pool = KvPool(
            n_max_cpu_pages, page_size, n_kv_heads, head_dim, dtype, 
            torch.device("cpu"), layout=cpu_layout
        )
        self.cpu_kv_caches: List[KvCache] = [None] * self.n_layers
        self.topk_dout: Tensor = None
        self.topk_iout: Tensor = None
        self.topk_newi: Tensor = None
        self.topk_rids: Tensor = None
        self.topk_buff: Tensor = None

        self.kv_last_page_len = 0
        self.kv_last_page_lens: Tensor = None
        self.kv_indptrs_tab: Dict[int, Tensor] = {b: None for b in self.budget2layers}
        self.kv_decode_indptrs_tab: Dict[int, Tensor] = {
            b: None for b in self.budget2layers
        }

        self.dg_last_page_len = 0
        self.dg_last_page_lens: Tensor = None
        self.dg_indptrs: Tensor = None

        # maybe larger for larger batch
        wbufs = [torch.empty(64 * 1024 * 1024, **self._u8) for _ in self.budget2layers]
        self.prefill_handler = kernels.BatchPrefillWithPagedKVCacheWrapper(
            wbufs[0], self.layout
        )
        self.prefill_handler_tab = {
            b: kernels.BatchPrefillWithPagedKVCacheWrapper(w, self.layout)
            for b, w in zip(self.budget2layers, wbufs)
        }
        self.decode_handler_tab = {
            b: kernels.BatchDecodeWithPagedKVCacheWrapper(w, self.layout)
            for b, w in zip(self.budget2layers, wbufs)
        }

        self.default_stream = torch.cuda.default_stream(self.device)
        self.prefill_backup_stream = torch.cuda.Stream(self.device)
        self.prefill_backup_events = [None] * self.n_layers
        self.prefill_evicted_pages = [None] * self.n_layers
        self.decode_backup_stream = torch.cuda.Stream(self.device)

        # kv heads within the same group have common selection indices
        assert group_size is None or n_groups is None
        if group_size is None and n_groups is None:
            n_groups = 1
            group_size = n_kv_heads
        elif group_size is None:
            assert n_kv_heads % n_groups == 0
            group_size = n_kv_heads // n_groups
        else:
            assert n_kv_heads % group_size == 0
            n_groups = n_kv_heads // group_size
        self.group_size = group_size
        self.n_groups = n_groups
        
        needs_recall = any(b is not None for b in page_budgets)
        if needs_recall:
            assert recall_impl in ("arkvale", "torch_cpy", "cuda_cpy"), (
                f"Unknown recall_impl: {recall_impl}"
            )
        self.recall_impl = recall_impl
        self.recall_buf1 = torch.empty((0), **self._fp)
        self.recall_buf2 = torch.empty((0), **self._fp)
        if page_budgets[-1] is not None and cpu_layout == "HND":
            self.recall_buf1 = torch.empty((page_budgets[-1], group_size, 2, page_size, head_dim), 
                                           **self._fp)
            self.recall_buf2 = torch.empty((page_budgets[-1], group_size, 2, page_size, head_dim), 
                                           **self._fp)
        
        assert n_recall_stream % 2 == 0
        self.n_recall_stream = n_recall_stream
        self.recall_streams = [torch.cuda.Stream(self.device) 
                                for _ in range(n_recall_stream)]

        self.spec_ret = spec_ret
        self.corr_impl = corr_impl or os.getenv("CORR_IMPL", "managed_cuda")
        assert self.corr_impl in ("torch", "managed_cuda")
        self.corr_max_batch = corr_max_batch
        assert self.corr_max_batch > 0
        self.to_corr_gpu = torch.empty((self.corr_max_batch, self.n_kv_heads), **self._bool)
        self.need_corr_gpu = torch.empty((1,), **self._bool)
        self.to_corr_cpu_pinned = torch.empty(
            (self.corr_max_batch, self.n_kv_heads), pin_memory=True, **self._cpu_bool
        )
        self.need_corr_cpu_pinned = torch.empty((1,), pin_memory=True, **self._cpu_bool)
        self.to_corr_managed = None
        if self.corr_impl == "managed_cuda":
            self.to_corr_managed = kernels.alloc_managed_bool(
                self.corr_max_batch, self.n_kv_heads
            )
        if spec_ret:
            assert self.recall_impl == "cuda_cpy" and cpu_layout == "HND", f"{self.recall_impl=} {cpu_layout=}"
            self.compute_stream = torch.cuda.Stream(self.device) 
            self.spec_ret_recall_status = [None] * n_layers
            self.spec_ret_recall_events = [
                (torch.cuda.Event(), torch.cuda.Event()) for _ in range(n_layers)
            ]
            for e1, e2 in self.spec_ret_recall_events:
                # init to be a valid event...
                e1.record()
                e2.record()
            try:
                kernels.init_recall_thread_pool(thread_pool_size)
                self._cpp_pool_initialized = True
                self._cpp_pool_shutdown = False
                atexit.register(self._shutdown_cpp_pool)
            except Exception as e:
                raise RuntimeError("cannot initialize thread pool") from e
            self.corr = corr
            self.last_step_q = [None] * n_layers
        else:
            self.compute_stream = self.default_stream
            self._cpp_pool_initialized = False
            self._cpp_pool_shutdown = True

        self.recall_stat_ms = []
        self.sel_stat_ms = []
        self.corr_checks = [0] * n_layers
        self.corr_triggers = [0] * n_layers
        self.mode = "idle"
        self.prefill_is_last_chunk = True
        self.chunk_start_seq_len = 0
        self.chunk_start_n_pages = 0
        self.chunk_end_seq_len = 0
        self.chunk_end_n_pages = 0
        self.transfer_stats_enabled = False
        self._decode_transfer_steps: list[dict] = []
        self._active_decode_transfer_step: dict | None = None
        self._decode_step_index = 0
        self._pending_async_recall_stats: list[dict | None] = [None] * self.n_layers

    def _ensure_corr_capacity(self, bsz: int) -> None:
        if bsz <= self.corr_max_batch:
            return
        new_cap = max(int(bsz), int(self.corr_max_batch) * 2)
        self.to_corr_gpu = torch.empty((new_cap, self.n_kv_heads), **self._bool)
        self.to_corr_cpu_pinned = torch.empty(
            (new_cap, self.n_kv_heads), pin_memory=True, **self._cpu_bool
        )
        if self.corr_impl == "managed_cuda":
            self.to_corr_managed = kernels.alloc_managed_bool(new_cap, self.n_kv_heads)
        self.corr_max_batch = new_cap
    
    def _shutdown_cpp_pool(self):
        if not getattr(self, "_cpp_pool_initialized", False):
            return
        if getattr(self, "_cpp_pool_shutdown", False):
            return
        try:
            kernels.shutdown_recall_thread_pool()
            self._cpp_pool_shutdown = True
        except Exception as e:
            raise RuntimeError("cannot shutdown thread pool") from e

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            self.flush_pending_async_recall_stats(wait=True)
        except Exception:
            # Best effort: pending stats should not block process cleanup.
            pass
        try:
            torch.cuda.synchronize(self.device)
        except Exception:
            # Best effort: avoid cleanup deadlock during interpreter teardown.
            pass
        self._shutdown_cpp_pool()


    def get_corr_trigger_stats(self):
        total_checks = sum(self.corr_checks)
        total_triggers = sum(self.corr_triggers)
        total_rate = (total_triggers / total_checks) if total_checks > 0 else 0.0
        return {
            "total_checks": total_checks,
            "total_triggers": total_triggers,
            "total_rate": total_rate,
            "layer_checks": self.corr_checks,
            "layer_triggers": self.corr_triggers,
        }

    @property
    def recall_page_bytes(self) -> int:
        return (
            2
            * self.page_size
            * self.group_size
            * self.head_dim
            * self.dtype.itemsize
        )

    @property
    def backup_page_bytes(self) -> int:
        return (
            2
            * self.page_size
            * self.n_kv_heads
            * self.head_dim
            * self.dtype.itemsize
        )

    def set_transfer_stats_enabled(self, enabled: bool) -> None:
        self.transfer_stats_enabled = bool(enabled)
        if not self.transfer_stats_enabled:
            self.reset_transfer_stats()

    def reset_transfer_stats(self) -> None:
        self._decode_transfer_steps = []
        self._active_decode_transfer_step = None
        self._decode_step_index = 0
        self._pending_async_recall_stats = [None] * self.n_layers

    def _get_decode_step_bucket(self, step_idx: int | None = None) -> dict | None:
        if not self.transfer_stats_enabled:
            return None
        if step_idx is None:
            return self._active_decode_transfer_step
        idx = int(step_idx)
        if idx <= 0 or idx > len(self._decode_transfer_steps):
            return None
        return self._decode_transfer_steps[idx - 1]

    def _begin_decode_transfer_step(self) -> None:
        if not self.transfer_stats_enabled:
            return
        self._decode_step_index += 1
        self._active_decode_transfer_step = {
            "step": int(self._decode_step_index),
            "h2d_bytes": 0,
            "d2h_bytes": 0,
            "h2d_pages": 0,
            "d2h_pages": 0,
            # Split H2D into:
            # - prefetch_h2d_*: estimate_select_recall(_pool) traffic.
            # - correction_recall_h2d_*: correction recall traffic.
            "prefetch_h2d_bytes": 0,
            "prefetch_h2d_pages": 0,
            "correction_recall_h2d_bytes": 0,
            "correction_recall_h2d_pages": 0,
            "selected_pages": 0,
            "recalled_pages": 0,
            "layer_h2d_bytes": [0] * self.n_layers,
            "layer_d2h_bytes": [0] * self.n_layers,
            "layer_h2d_pages": [0] * self.n_layers,
            "layer_d2h_pages": [0] * self.n_layers,
            "layer_prefetch_h2d_bytes": [0] * self.n_layers,
            "layer_prefetch_h2d_pages": [0] * self.n_layers,
            "layer_correction_recall_h2d_bytes": [0] * self.n_layers,
            "layer_correction_recall_h2d_pages": [0] * self.n_layers,
            "layer_selected_pages": [0] * self.n_layers,
            "layer_recalled_pages": [0] * self.n_layers,
        }
        self._decode_transfer_steps.append(self._active_decode_transfer_step)

    def _record_decode_selection(
        self,
        *,
        layer_idx: int,
        selected_pages: int,
        recalled_pages: int | None = None,
        step_idx: int | None = None,
    ) -> None:
        if not self.transfer_stats_enabled:
            return
        step = self._get_decode_step_bucket(step_idx)
        if step is None:
            return
        selected_pages = max(int(selected_pages), 0)
        step["selected_pages"] += selected_pages
        step["layer_selected_pages"][layer_idx] += selected_pages
        if recalled_pages is not None:
            recalled_pages = max(int(recalled_pages), 0)
            step["recalled_pages"] += recalled_pages
            step["layer_recalled_pages"][layer_idx] += recalled_pages

    def _record_decode_transfer(
        self,
        *,
        layer_idx: int,
        direction: str,
        bytes_count: int,
        pages: int = 0,
        h2d_role: str | None = None,
        step_idx: int | None = None,
    ) -> None:
        if not self.transfer_stats_enabled:
            return
        if bytes_count <= 0 and pages <= 0:
            return
        step = self._get_decode_step_bucket(step_idx)
        if step is None:
            return
        bytes_count = int(bytes_count)
        pages = int(pages)
        if direction == "h2d":
            step["h2d_bytes"] += bytes_count
            step["h2d_pages"] += pages
            step["layer_h2d_bytes"][layer_idx] += bytes_count
            step["layer_h2d_pages"][layer_idx] += pages
            if h2d_role == "prefetch":
                step["prefetch_h2d_bytes"] += bytes_count
                step["prefetch_h2d_pages"] += pages
                step["layer_prefetch_h2d_bytes"][layer_idx] += bytes_count
                step["layer_prefetch_h2d_pages"][layer_idx] += pages
            elif h2d_role == "correction_recall":
                step["correction_recall_h2d_bytes"] += bytes_count
                step["correction_recall_h2d_pages"] += pages
                step["layer_correction_recall_h2d_bytes"][layer_idx] += bytes_count
                step["layer_correction_recall_h2d_pages"][layer_idx] += pages
            return
        if direction == "d2h":
            step["d2h_bytes"] += bytes_count
            step["d2h_pages"] += pages
            step["layer_d2h_bytes"][layer_idx] += bytes_count
            step["layer_d2h_pages"][layer_idx] += pages
            return
        raise ValueError(f"Unknown transfer direction: {direction}")

    def _count_recall_pages(
        self,
        rids: Tensor,
        need_recall_corr: Tensor | None = None,
    ) -> int:
        if not self.transfer_stats_enabled:
            return 0
        recall_pages = rids[..., 0]
        if need_recall_corr is not None and need_recall_corr.dim() > 1:
            corr_mask = need_recall_corr.reshape(self.batch_size, self.n_groups).to(
                device=recall_pages.device
            )
            recall_pages = recall_pages.masked_fill(corr_mask, 0)
        return int(recall_pages.sum().item())

    def finalize_async_recall_stats(self, layer_idx: int, *, wait: bool = False) -> None:
        if not self.transfer_stats_enabled:
            return
        pending = self._pending_async_recall_stats[layer_idx]
        if pending is None:
            return
        evt1 = pending["event1"]
        evt2 = pending["event2"]
        if wait:
            with _nvtx_range(f"freekv.finalize_async_recall.wait_sync.layer{layer_idx}"):
                evt1.synchronize()
                evt2.synchronize()
        elif not (evt1.query() and evt2.query()):
            return
        step_idx = int(pending["step"])
        selected_pages = int(pending["selected_pages"])
        rids = pending["rids"]
        recall_pages = self._count_recall_pages(rids)
        self._record_decode_selection(
            layer_idx=layer_idx,
            selected_pages=selected_pages,
            recalled_pages=recall_pages,
            step_idx=step_idx,
        )
        self._record_decode_transfer(
            layer_idx=layer_idx,
            direction="h2d",
            bytes_count=recall_pages * self.recall_page_bytes,
            pages=recall_pages,
            h2d_role="prefetch",
            step_idx=step_idx,
        )
        self._pending_async_recall_stats[layer_idx] = None

    def flush_pending_async_recall_stats(self, *, wait: bool = False) -> None:
        for layer_idx in range(self.n_layers):
            self.finalize_async_recall_stats(layer_idx, wait=wait)

    def export_transfer_stats(self) -> dict:
        self.flush_pending_async_recall_stats(wait=True)
        steps: list[dict] = []
        for raw_step in self._decode_transfer_steps:
            selected_pages = int(raw_step.get("selected_pages", 0))
            recalled_pages = int(raw_step.get("recalled_pages", 0))
            hit_pages = max(selected_pages - recalled_pages, 0)
            hit_rate = (hit_pages / selected_pages) if selected_pages > 0 else 0.0
            layer_selected_pages = [int(v) for v in raw_step.get("layer_selected_pages", [])]
            layer_recalled_pages = [int(v) for v in raw_step.get("layer_recalled_pages", [])]
            layer_hit_pages = [
                max(s - r, 0) for s, r in zip(layer_selected_pages, layer_recalled_pages)
            ]
            layer_hit_rates = [
                (hp / s) if s > 0 else 0.0 for hp, s in zip(layer_hit_pages, layer_selected_pages)
            ]
            step = {
                "step": int(raw_step["step"]),
                "h2d_bytes": int(raw_step["h2d_bytes"]),
                "d2h_bytes": int(raw_step["d2h_bytes"]),
                "total_bytes": int(raw_step["h2d_bytes"] + raw_step["d2h_bytes"]),
                "h2d_pages": int(raw_step["h2d_pages"]),
                "d2h_pages": int(raw_step["d2h_pages"]),
                "total_pages": int(raw_step["h2d_pages"] + raw_step["d2h_pages"]),
                "prefetch_h2d_bytes": int(raw_step.get("prefetch_h2d_bytes", 0)),
                "prefetch_h2d_pages": int(raw_step.get("prefetch_h2d_pages", 0)),
                "correction_recall_h2d_bytes": int(
                    raw_step.get("correction_recall_h2d_bytes", 0)
                ),
                "correction_recall_h2d_pages": int(
                    raw_step.get("correction_recall_h2d_pages", 0)
                ),
                "selected_pages": selected_pages,
                "recalled_pages": recalled_pages,
                "hit_pages": int(hit_pages),
                "hit_rate": float(hit_rate),
                "layer_h2d_bytes": [int(v) for v in raw_step["layer_h2d_bytes"]],
                "layer_d2h_bytes": [int(v) for v in raw_step["layer_d2h_bytes"]],
                "layer_h2d_pages": [int(v) for v in raw_step["layer_h2d_pages"]],
                "layer_d2h_pages": [int(v) for v in raw_step["layer_d2h_pages"]],
                "layer_prefetch_h2d_bytes": [
                    int(v) for v in raw_step.get("layer_prefetch_h2d_bytes", [0] * self.n_layers)
                ],
                "layer_prefetch_h2d_pages": [
                    int(v) for v in raw_step.get("layer_prefetch_h2d_pages", [0] * self.n_layers)
                ],
                "layer_correction_recall_h2d_bytes": [
                    int(v)
                    for v in raw_step.get(
                        "layer_correction_recall_h2d_bytes", [0] * self.n_layers
                    )
                ],
                "layer_correction_recall_h2d_pages": [
                    int(v)
                    for v in raw_step.get(
                        "layer_correction_recall_h2d_pages", [0] * self.n_layers
                    )
                ],
                "layer_selected_pages": layer_selected_pages,
                "layer_recalled_pages": layer_recalled_pages,
                "layer_hit_pages": [int(v) for v in layer_hit_pages],
                "layer_hit_rates": [float(v) for v in layer_hit_rates],
            }
            steps.append(step)

        total_bytes_per_step = [step["total_bytes"] for step in steps]
        h2d_bytes_per_step = [step["h2d_bytes"] for step in steps]
        d2h_bytes_per_step = [step["d2h_bytes"] for step in steps]
        total_pages_per_step = [step["total_pages"] for step in steps]
        h2d_pages_per_step = [step["h2d_pages"] for step in steps]
        d2h_pages_per_step = [step["d2h_pages"] for step in steps]
        selected_pages_per_step = [step["selected_pages"] for step in steps]
        recalled_pages_per_step = [step["recalled_pages"] for step in steps]
        hit_pages_per_step = [step["hit_pages"] for step in steps]
        hit_rate_per_step = [step["hit_rate"] for step in steps]
        prefetch_h2d_bytes_per_step = [step["prefetch_h2d_bytes"] for step in steps]
        prefetch_h2d_pages_per_step = [step["prefetch_h2d_pages"] for step in steps]
        correction_recall_h2d_bytes_per_step = [
            step["correction_recall_h2d_bytes"] for step in steps
        ]
        correction_recall_h2d_pages_per_step = [
            step["correction_recall_h2d_pages"] for step in steps
        ]

        if total_bytes_per_step:
            avg_total_bytes = statistics.mean(total_bytes_per_step)
            p50_total_bytes = statistics.median(total_bytes_per_step)
            max_total_bytes = max(total_bytes_per_step)
            min_total_bytes = min(total_bytes_per_step)
        else:
            avg_total_bytes = 0.0
            p50_total_bytes = 0.0
            max_total_bytes = 0
            min_total_bytes = 0

        return {
            "enabled": bool(self.transfer_stats_enabled),
            "decode_steps": len(steps),
            "total_bytes": int(sum(total_bytes_per_step)),
            "total_h2d_bytes": int(sum(h2d_bytes_per_step)),
            "total_d2h_bytes": int(sum(d2h_bytes_per_step)),
            "total_pages": int(sum(total_pages_per_step)),
            "total_h2d_pages": int(sum(h2d_pages_per_step)),
            "total_d2h_pages": int(sum(d2h_pages_per_step)),
            "total_prefetch_h2d_bytes": int(sum(prefetch_h2d_bytes_per_step)),
            "total_prefetch_h2d_pages": int(sum(prefetch_h2d_pages_per_step)),
            "total_correction_recall_h2d_bytes": int(
                sum(correction_recall_h2d_bytes_per_step)
            ),
            "total_correction_recall_h2d_pages": int(
                sum(correction_recall_h2d_pages_per_step)
            ),
            "total_selected_pages": int(sum(selected_pages_per_step)),
            "total_recalled_pages": int(sum(recalled_pages_per_step)),
            "total_hit_pages": int(sum(hit_pages_per_step)),
            "overall_hit_rate": float(
                (sum(hit_pages_per_step) / sum(selected_pages_per_step))
                if sum(selected_pages_per_step) > 0
                else 0.0
            ),
            "avg_bytes_per_step": float(avg_total_bytes),
            "p50_bytes_per_step": float(p50_total_bytes),
            "max_bytes_per_step": int(max_total_bytes),
            "min_bytes_per_step": int(min_total_bytes),
            "per_step_total_bytes": [int(v) for v in total_bytes_per_step],
            "per_step_h2d_bytes": [int(v) for v in h2d_bytes_per_step],
            "per_step_d2h_bytes": [int(v) for v in d2h_bytes_per_step],
            "per_step_total_pages": [int(v) for v in total_pages_per_step],
            "per_step_h2d_pages": [int(v) for v in h2d_pages_per_step],
            "per_step_d2h_pages": [int(v) for v in d2h_pages_per_step],
            "per_step_prefetch_h2d_bytes": [int(v) for v in prefetch_h2d_bytes_per_step],
            "per_step_prefetch_h2d_pages": [int(v) for v in prefetch_h2d_pages_per_step],
            "per_step_correction_recall_h2d_bytes": [
                int(v) for v in correction_recall_h2d_bytes_per_step
            ],
            "per_step_correction_recall_h2d_pages": [
                int(v) for v in correction_recall_h2d_pages_per_step
            ],
            "per_step_selected_pages": [int(v) for v in selected_pages_per_step],
            "per_step_recalled_pages": [int(v) for v in recalled_pages_per_step],
            "per_step_hit_pages": [int(v) for v in hit_pages_per_step],
            "per_step_hit_rates": [float(v) for v in hit_rate_per_step],
            "steps": steps,
        }

    @property
    def seq_len(self):
        return self.kv_caches[0].seq_len

    @property
    def n_pages(self):
        return self.kv_caches[0].n_pages

    @property
    def batch_size(self):
        return self.kv_caches[0].batch_size

    def set_prefill_chunk(self, is_last_chunk: bool = True):
        self.prefill_is_last_chunk = bool(is_last_chunk)

    def _reset_prefill_session(self, bsz):
        self._pool.clear()
        self.kv_caches = [
            KvCache(
                self._pool,
                bsz,
                self.layer2budget[i],
                self.n_sink_pages,
                self.n_win_pages,
                n_groups=self.n_groups,
            )
            for i in range(self.n_layers)
        ]
        self.dg_caches = [
            self.layer2budget[i] and KvCache(self._pool, bsz)
            for i in range(self.n_layers)
        ]
        self._cpu_pool.clear()
        self.cpu_kv_caches = [
            self.layer2budget[i] and KvCache(self._cpu_pool, bsz)
            for i in range(self.n_layers)
        ]

        max_topk = max([k for k in self.layer2topk if k] + [0])
        max_cap = max([b for b in self.layer2budget if b] + [0])
        bsz1 = bsz * self.n_groups
        self.topk_dout = torch.empty([self.n_layers, bsz1 * max_cap], **self._fp)
        self.topk_iout = torch.empty(
            [self.n_layers, bsz1 * (max_topk + self.n_sink_pages + self.n_win_pages)], **self._i32
        )
        self.topk_newi = torch.empty([self.n_layers, bsz1 * max_cap], **self._fp)
        self.topk_rids = torch.empty([self.n_layers, bsz1 * (max_topk + 1)], **self._i32)

        self.topk_buff = torch.empty([self.n_layers, bsz1 * (1 << 10)], **self._u8)
        self.kv_last_page_len = 0
        self.kv_last_page_lens = None
        for b in self.kv_indptrs_tab:
            self.kv_indptrs_tab[b] = None
            self.kv_decode_indptrs_tab[b] = None
        self.dg_last_page_len = 0
        self.dg_last_page_lens = None
        self.dg_indptrs = None
        self.prefill_backup_events = [None] * self.n_layers
        self.prefill_evicted_pages = [None] * self.n_layers
        self._pending_async_recall_stats = [None] * self.n_layers
        if self.spec_ret:
            self.spec_ret_recall_status = [None] * self.n_layers
            self.last_step_q = [None] * self.n_layers

    def _prepare_prefill(self, bsz, q_len):
        if self.mode != "prefill":
            self._reset_prefill_session(bsz)
            old_seq_len = 0
            old_n_pages = 0
        else:
            assert self.batch_size == bsz, (
                f"chunked prefill does not support changing batch size mid-session: "
                f"{self.batch_size=} {bsz=}"
            )
            old_seq_len = self.seq_len
            old_n_pages = self.n_pages

        self.chunk_start_seq_len = old_seq_len
        self.chunk_start_n_pages = old_n_pages

        # CPU KV and digest caches grow incrementally with each prefill chunk.
        [kvc.prefill_alloc_n_tokens(q_len) for kvc in self.cpu_kv_caches if kvc]
        total_seq_len = old_seq_len + q_len
        n_kv_pages = (total_seq_len + self.page_size - 1) // self.page_size
        self.chunk_end_seq_len = total_seq_len
        self.chunk_end_n_pages = n_kv_pages
        self.kv_last_page_len = (total_seq_len - 1) % self.page_size + 1
        self.kv_last_page_lens = torch.tensor(
            [self.kv_last_page_len] * bsz, **self._i32
        )
        for b in self.kv_indptrs_tab:
            self.kv_indptrs_tab[b] = kv_indptr = torch.arange(
                0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32
            )

        old_filled_kv_pages = max(old_n_pages - 1, 0)
        n_filled_kv_pages = max(n_kv_pages - 1, 0)
        n_new_dg_tokens = max(n_filled_kv_pages - old_filled_kv_pages, 0)
        if n_new_dg_tokens > 0:
            [
                dgc.prefill_alloc_n_tokens(n_new_dg_tokens, self.alloc_page)
                for dgc in self.dg_caches
                if dgc
            ]
        if n_filled_kv_pages > 0:
            n_dg_pages = (n_filled_kv_pages + self.page_size - 1) // self.page_size
            self.dg_last_page_len = (n_filled_kv_pages - 1) % self.page_size + 1
            self.dg_last_page_lens = torch.tensor(
                [self.dg_last_page_len] * bsz, **self._i32
            )
            self.dg_indptrs = torch.arange(
                0, bsz * n_dg_pages + 1, n_dg_pages, **self._i32
            )
        else:
            self.dg_last_page_len = 0
            self.dg_last_page_lens = None
            self.dg_indptrs = None

        self.rope_indptr = torch.arange(0, (bsz+1)*q_len, q_len, **self._i32)
        self.rope_offsets = torch.full((bsz,), old_seq_len, **self._i32)

        qo_indptr = torch.arange(0, bsz * q_len + 1, q_len, **self._i32)
        self.prefill_handler.begin_forward(
            qo_indptr,
            kv_indptr,
            self.kv_last_page_lens,
            self.n_qo_heads,
            self.n_kv_heads,
            self.head_dim,
            self.page_size,
            self.dtype,
        )

    def _finish_prefill(self, bsz, q_len):
        for b, ls in self.budget2layers.items():
            n_kv_pages = utils.all_eq(self.kv_caches[l].n_real_pages for l in ls)
            self.kv_decode_indptrs_tab[b] = self.kv_indptrs_tab[b] = torch.arange(
                0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32
            )
            if b is not None and self.use_sparse_attn:
                topk = utils.all_eq(self.layer2topk[l] for l in ls)
                n_kv_pages = min(
                    self.n_sink_pages + topk + self.n_win_pages, n_kv_pages
                )
                self.kv_decode_indptrs_tab[b] = torch.arange(
                    0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32
                )
        self.prefill_handler.end_forward()

    def _prepare_decode(self, bsz):
        if self.kv_last_page_len + 1 >= self.page_size:
            self.default_stream.wait_stream(self.decode_backup_stream)
        pre = [kvc.n_real_pages for kvc in self.kv_caches]
        n_new_kv_pages = utils.all_eq(
            kvc.decode_alloc_1_token(self.alloc_page) for kvc in self.kv_caches
        )
        self.kv_last_page_len = utils.all_eq(
            kvc.last_page_len for kvc in self.kv_caches
        )
        self.kv_last_page_lens = torch.tensor(
            [self.kv_last_page_len] * bsz, **self._i32
        )
        [kvc.decode_alloc_1_token() for kvc in self.cpu_kv_caches if kvc]

        if n_new_kv_pages > 0:
            assert n_new_kv_pages == 1

            cur = [kvc.n_real_pages for kvc in self.kv_caches]
            for b, ls in self.budget2layers.items():
                n_new_kv_real_pages = utils.all_eq(cur[l] - pre[l] for l in ls)
                if n_new_kv_real_pages > 0:
                    n_kv_pages = self.kv_caches[ls[0]].n_real_pages
                    self.kv_decode_indptrs_tab[b] = self.kv_indptrs_tab[b] = (
                        torch.arange(0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32)
                    )
                    if b is not None and self.use_sparse_attn:
                        topk = utils.all_eq(self.layer2topk[l] for l in ls)
                        n_kv_pages = min(
                            self.n_sink_pages + topk + self.n_win_pages, n_kv_pages
                        )
                        self.kv_decode_indptrs_tab[b] = torch.arange(
                            0, bsz * n_kv_pages + 1, n_kv_pages, **self._i32
                        )

            dg_caches = [dgc for dgc in self.dg_caches if dgc]
            if len(dg_caches) > 0:
                n_new_dg_pages = utils.all_eq(
                    dgc.decode_alloc_1_token(self.alloc_page) for dgc in dg_caches
                )
                self.dg_last_page_len = utils.all_eq(
                    dgc.last_page_len for dgc in dg_caches
                )
                self.dg_last_page_lens = torch.tensor(
                    [self.dg_last_page_len] * bsz, **self._i32
                )
                if n_new_dg_pages > 0:
                    assert n_new_dg_pages == 1
                    n_dg_pages = utils.all_eq(dgc.n_real_pages for dgc in dg_caches)
                    self.dg_indptrs = torch.arange(
                        0, bsz * n_dg_pages + 1, n_dg_pages, **self._i32
                    )

                with torch.cuda.stream(self.decode_backup_stream):
                    [self.decode_backup_1_page(l) for l in range(self.n_layers)]
                [self.decode_save_1_digest(l) for l in range(self.n_layers)]

        self.rope_indptr = torch.arange(0, bsz+1, 1, **self._i32)
        self.rope_offsets = torch.full((bsz,), self.seq_len, **self._i32)

        for b, h in self.decode_handler_tab.items():
            h.begin_forward(
                self.kv_decode_indptrs_tab[b],
                self.kv_last_page_lens,
                self.n_qo_heads,
                self.n_kv_heads,
                self.head_dim,
                self.page_size,
                data_type=self.dtype,
            )

    def _finish_decode(self, bsz):
        for handler in self.decode_handler_tab.values():
            handler.end_forward()

    def begin_forward(self, bsz, q_len):
        self._ensure_corr_capacity(bsz)
        if q_len > 1:
            self._prepare_prefill(bsz, q_len)
            self.mode = "prefill"
        else:
            assert self.mode != "idle", "decode forward called before any prefill state was initialized"
            self._begin_decode_transfer_step()
            self._prepare_decode(bsz)
            self.mode = "decode"

    def end_forward(self, bsz, q_len):
        if q_len > 1:
            self._finish_prefill(bsz, q_len)
        else:
            self._finish_decode(bsz)

    def append_paged_kv_cache(self, layer_idx: int, keys: Tensor, vals: Tensor):
        kvc = self.kv_caches[layer_idx]
        kernels.append_paged_kv_cache(
            keys,
            vals,
            kvc.buffer,
            kvc.c2p,
            self.kv_indptrs_tab[self.layer2budget[layer_idx]],
            self.kv_last_page_lens,
            self.layout,
        )

    def save_digests(self, layer_idx: int, digest: Digest):
        dgc = self.dg_caches[layer_idx]
        kernels.append_paged_kv_cache(
            *digest,
            dgc.buffer,
            dgc.c2p,
            self.dg_indptrs,
            self.dg_last_page_lens,
            self.layout,
        )

    def estimate_scores(
        self, layer_idx: int, query_states: Tensor, n_groups: int = None
    ):
        if n_groups is None:
            n_groups = self.n_groups
        dgc = self.dg_caches[layer_idx]
        return kernels.estimate_scores(
            query_states,
            dgc.buffer,
            dgc.c2p,
            self.dg_indptrs,
            self.dg_last_page_lens,
            dgc.seq_len,
            self.layout,
            n_groups,
        )

    def select_topk(self, layer_idx: int, scores: Tensor):
        nvtx_prefix = f"freekv.select_topk.layer{layer_idx}"
        with _nvtx_range(f"{nvtx_prefix}.prepare"):
            bsz = self.batch_size * self.n_groups
            budget = self.layer2budget[layer_idx]
            topk = self.layer2topk[layer_idx]
            kvc = self.kv_caches[layer_idx]
            ns = self.n_sink_pages
            nw = self.n_win_pages
            eids_range = topk + ns + nw
            dout = self.topk_dout[layer_idx, : bsz * topk].view(bsz, topk)
            eids = self.topk_iout[layer_idx, : bsz * eids_range].view(bsz, eids_range)
            newi = self.topk_newi[layer_idx, : bsz * budget].view(bsz, budget)
            rids = self.topk_rids[layer_idx, : bsz * (topk + 1)].view(bsz, topk + 1)
            buff = self.topk_buff[layer_idx]
            scores = scores.reshape(bsz, -1)
            cc2gp = kvc.cc2gp.reshape(bsz, -1)
            gc2cc = kvc.gc2cc.reshape(bsz, -1)
        with _nvtx_range(f"{nvtx_prefix}.kernel_call"):
            kernels.select_topk(
                scores, dout, eids, newi, cc2gp, gc2cc, rids, buff, topk, ns, nw
            )
        if self.transfer_stats_enabled:
            selected_pages = int(bsz * topk)
            recall_pages = int(rids[:, 0].sum().item())
            self._record_decode_selection(
                layer_idx=layer_idx,
                selected_pages=selected_pages,
                recalled_pages=recall_pages,
            )
        return eids, rids

    def recall(self, layer_idx: int, 
               eids: Tensor, rids: Tensor, 
               blocking=True,
               recall_evt1=None, 
               recall_evt2=None,
               need_recall_corr=None,):
        nw = self.n_win_pages
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        bsz = kvc.batch_size
        gs = self.group_size
        ng = self.n_groups
        eids = eids.reshape(bsz, ng, -1)
        rids = rids.reshape(bsz, ng, -1)
        impl = self.recall_impl
        recall_pages = self._count_recall_pages(rids, need_recall_corr)
        is_correction_recall = (
            need_recall_corr is not None
            and isinstance(need_recall_corr, Tensor)
            and need_recall_corr.dim() > 1
        )
        nvtx_prefix = (
            f"freekv.recall.layer{layer_idx}."
            f"{'corr' if is_correction_recall else 'prefetch'}."
            f"{'blocking' if blocking else 'async'}"
        )
        self._record_decode_transfer(
            layer_idx=layer_idx,
            direction="h2d",
            bytes_count=recall_pages * self.recall_page_bytes,
            pages=recall_pages,
            h2d_role="correction_recall" if is_correction_recall else "prefetch",
        )

        if impl == "arkvale":
            with _nvtx_range(f"{nvtx_prefix}.arkvale_copy"):
                for i in range(kvc.batch_size):
                    for j in range(self.n_groups):
                        nr = rids[i, j, 0]
                        if nr == 0:
                            continue
                        heads = slice(j * gs, (j + 1) * gs)
                        if cpu_kvc.layout == "NHD":
                            for ei, ri in zip(eids[i, j, -(nr + nw) : -nw], rids[i, j, 1 : nr + 1]):
                                kvc.pool[ei][..., heads, :].copy_(
                                    cpu_kvc[i, ri][..., heads, :], non_blocking=True
                                )
                        else:
                            for ei, ri in zip(eids[i, j, -(nr + nw) : -nw], rids[i, j, 1 : nr + 1]):
                                kvc.pool[ei][..., heads, :].copy_(
                                    cpu_kvc[i, ri][heads, ...].view(2, self.page_size, gs, -1), 
                                    non_blocking=True
                                )
            with _nvtx_range(f"{nvtx_prefix}.arkvale_sync"):
                torch.cuda.synchronize(self.device)
        else:
            if impl == "cuda_cpy" and cpu_kvc.layout == "HND":
                # NOTE: need_recall only valid here
                rs_group = layer_idx % (self.n_recall_stream // 2)
                recall_stream1 = self.recall_streams[rs_group*2]
                recall_stream2 = self.recall_streams[rs_group*2 + 1]
                if blocking:
                    with _nvtx_range(f"{nvtx_prefix}.cuda_cpy_cpuhnd_2buf.host_call"):
                        kernels.recall_cuda_cpy_cpuhnd_2buf(
                            rids, eids, cpu_kvc.c2p, cpu_kvc.buffer, kvc.buffer, 
                            ng, gs, nw, self.recall_buf1, self.recall_buf2,
                            recall_stream1.cuda_stream, recall_stream2.cuda_stream,
                            need_recall_corr
                        )
                else:
                    # non-blocking double buffer
                    with _nvtx_range(f"{nvtx_prefix}.cuda_cpy_cpuhnd_2buf_pool.host_call"):
                        kernels.recall_cuda_cpy_cpuhnd_2buf_pool(
                            rids, eids, cpu_kvc.c2p, cpu_kvc.buffer, kvc.buffer, 
                            ng, gs, nw, self.recall_buf1, self.recall_buf2,
                            recall_stream1.cuda_stream,
                            recall_stream2.cuda_stream,
                            recall_evt1.cuda_event,
                            recall_evt2.cuda_event,
                            need_recall_corr
                        )
            else:
                with _nvtx_range(f"{nvtx_prefix}.kernels_recall.impl_{impl}.layout_{cpu_kvc.layout}.host_call"):
                    kernels.recall(
                        rids, eids, cpu_kvc.c2p, cpu_kvc.buffer, kvc.buffer,
                        ng, gs, nw, impl, cpu_kvc.layout, self.recall_buf1
                    )

    def estimate_select_recall(self, layer_idx: int, q: Tensor):
        scores = self.estimate_scores(layer_idx, q)
        eids, rids = self.select_topk(layer_idx, scores)

        self.recall(layer_idx, eids, rids, blocking=True, need_recall_corr=torch.Tensor())

    def estimate_select(self, layer_idx: int, q: Tensor):
        scores = self.estimate_scores(layer_idx, q)
        eids, rids = self.select_topk(layer_idx, scores)
        return eids, rids

    def estimate_select_recall_pool(self, layer_idx: int, q: Tensor, 
                                    recall_evt1: torch.cuda.Event, 
                                    recall_evt2: torch.cuda.Event):
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        dgc = self.dg_caches[layer_idx]
        bsz = self.batch_size * self.n_groups
        budget = self.layer2budget[layer_idx]
        topk = self.layer2topk[layer_idx]
        ng = self.n_groups
        gs = self.group_size
        ns = self.n_sink_pages
        nw = self.n_win_pages
        eids_range = topk + ns + nw
        dout = self.topk_dout[layer_idx, : bsz * topk].view(bsz, topk)
        eids = self.topk_iout[layer_idx, : bsz * eids_range].view(bsz, eids_range)
        newi = self.topk_newi[layer_idx, : bsz * budget].view(bsz, budget)
        rids = self.topk_rids[layer_idx, : bsz * (topk + 1)].view(bsz, topk + 1)
        buff = self.topk_buff[layer_idx]
        cc2gp = kvc.cc2gp.reshape(bsz, -1)
        gc2cc = kvc.gc2cc.reshape(bsz, -1)

        rs_group = layer_idx % (self.n_recall_stream // 2)
        recall_stream1 = self.recall_streams[rs_group*2]
        recall_stream2 = self.recall_streams[rs_group*2 + 1]
        with _nvtx_range(f"freekv.estimate_select_recall_pool.layer{layer_idx}.kernel_call"):
            kernels.estimate_select_recall_pool(
                # for estimate
                q, dgc.buffer, dgc.c2p, dgc.seq_len,
                self.dg_indptrs, self.dg_last_page_lens,
                # for topk
                dout, eids, rids, newi, buff,
                cc2gp, gc2cc, topk,
                # for recall
                cpu_kvc.c2p, cpu_kvc.buffer,
                kvc.buffer,
                ng, gs, ns, nw, 
                self.recall_buf1, self.recall_buf2,
                recall_stream1.cuda_stream, recall_stream2.cuda_stream,
                recall_evt1.cuda_event, recall_evt2.cuda_event
            )
        if self.transfer_stats_enabled:
            selected_pages = int(bsz * topk)
            self._pending_async_recall_stats[layer_idx] = {
                "step": int(self._decode_step_index),
                "selected_pages": selected_pages,
                "rids": rids.reshape(self.batch_size, self.n_groups, -1),
                "event1": recall_evt1,
                "event2": recall_evt2,
            }

    def prefill_backup_pages(self, layer_idx: int):
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        if kvc.budget is None:
            return
        page_begin = max(self.chunk_start_n_pages - 1, 0)
        page_end = self.chunk_end_n_pages
        if page_begin >= page_end:
            return
        cpu_page_ids = cpu_kvc.c2p[:, page_begin:page_end].reshape(-1)
        gpu_page_ids = kvc.c2p[:, page_begin:page_end].reshape(-1)
        for ci, gi in zip(cpu_page_ids, gpu_page_ids):
            if cpu_kvc.layout == "HND":
                # [2, page_size, n_kv_heads, head_dim] => [n_kv_heads, 2, page_size, head_dim]
                cpu_kvc.buffer[ci].copy_(kvc.buffer[gi].permute(2, 0, 1, 3).contiguous(),
                                         non_blocking=True)
            else:
                cpu_kvc.buffer[ci].copy_(kvc.buffer[gi], non_blocking=True)

    def decode_backup_1_page(self, layer_idx: int):
        kvc = self.kv_caches[layer_idx]
        cpu_kvc = self.cpu_kv_caches[layer_idx]
        if kvc.budget is None:
            return
        self._record_decode_transfer(
            layer_idx=layer_idx,
            direction="d2h",
            bytes_count=self.backup_page_bytes,
            pages=1,
        )
        for i in range(kvc.batch_size):
            if cpu_kvc.layout == "HND":
                cpu_kvc[i, -2].copy_(kvc[i, kvc.evict_idx].permute(2, 0, 1, 3).contiguous(), 
                                     non_blocking=True)
            else:
                cpu_kvc[i, -2].copy_(kvc[i, kvc.evict_idx], non_blocking=True)

    def _summarize_keys(self, filled_keys: Tensor) -> Digest:
        maxs = filled_keys.max(dim=2).values
        mins = filled_keys.min(dim=2).values
        centers = (maxs + mins) / 2
        dists = (
            (
                centers.reshape(*filled_keys.shape[:2], 1, -1, self.head_dim)
                - filled_keys
            )
            .abs()
            .mean(dim=2)
        )
        mins = centers - dists
        maxs = centers + dists
        return maxs, mins

    def prefill_save_digests(self, layer_idx: int):
        if self.layer2budget[layer_idx] is None:
            return
        start_page = max(self.chunk_start_n_pages - 1, 0)
        end_page = max(self.chunk_end_n_pages - 1, 0)
        if end_page <= start_page:
            return
        kvc = self.kv_caches[layer_idx]
        page_ids = kvc.c2p[:, start_page:end_page]
        filled_keys = kvc.buffer[page_ids][:, :, 0, ...].contiguous()
        self.save_digests(layer_idx, self._summarize_keys(filled_keys))

    def decode_save_1_digest(self, layer_idx: int):
        kvc = self.kv_caches[layer_idx]
        if kvc.budget is None:
            return
        filled_keys = torch.cat(
            [kvc[i, kvc.evict_idx][:1][None, ...] for i in range(self.batch_size)],
            dim=0,
        )
        self.save_digests(layer_idx, self._summarize_keys(filled_keys))

    def prefill_evict_extra_pages(self, layer_idx: int, query_states: Tensor):
        kvc = self.kv_caches[layer_idx]
        bsz = kvc.batch_size
        ng = self.n_groups
        if kvc.budget is None:
            return
        if not self.prefill_is_last_chunk:
            return
        if kvc.n_real_pages > kvc.budget:
            ns = max(2, kvc.n_sink_pages)
            nw = kvc.n_win_pages
            assert ns + nw <= kvc.budget
            topk = kvc.budget - ns - nw
            kvc.c2p = torch.empty([bsz, kvc.budget], **kvc._i32)
            kvc.gc2cc = torch.empty([bsz, kvc.budget], **kvc._i32)
            ev_gpi = kvc.cc2gp.clone()
            kvc.cc2gp.fill_(-1)
            dout = self.topk_dout[layer_idx, : bsz * topk].view(bsz, topk)
            buff = self.topk_buff[layer_idx]
            scores = self.estimate_scores(layer_idx, query_states, n_groups=1)
            scores = scores.reshape(bsz, -1)
            with _nvtx_range(f"freekv.prefill_select_topk.layer{layer_idx}.kernel_call"):
                kernels.prefill_select_topk(
                    scores, dout, kvc.c2p, kvc.cc2gp, ev_gpi, kvc.gc2cc, buff, topk, ns, nw
                )
            self.prefill_evicted_pages[layer_idx] = ev_gpi
        kvc.cc2gp = (
            kvc.cc2gp.reshape(bsz, 1, -1)
            .expand(bsz, ng, kvc.cc2gp.shape[-1])
            .contiguous()
        )
        kvc.gc2cc = (
            kvc.gc2cc.reshape(bsz, 1, -1)
            .expand(bsz, ng, kvc.gc2cc.shape[-1])
            .contiguous()
        )

    def alloc_page(self):
        if len(self._pool._free_ids) <= 0:
            for i in range(self.n_layers):
                kvc = self.kv_caches[i]
                evt = self.prefill_backup_events[i]
                ev_gpi = self.prefill_evicted_pages[i]
                if ev_gpi is None:
                    continue
                assert evt is not None
                self.default_stream.wait_event(evt)
                [
                    kvc.pool.free_page(pid)
                    for pid in ev_gpi.reshape(-1).tolist()
                    if pid >= 0
                ]
                self.prefill_backup_events[i] = None
                self.prefill_evicted_pages[i] = None
                break
        return self._pool.alloc_page()

    def prefill_sdpa(self, layer_idx: int, q: Tensor, page_ids: Tensor = None):
        kvc = self.kv_caches[layer_idx]
        if page_ids is None:
            page_ids = kvc.c2p
        with _nvtx_range(f"freekv.sdpa.prefill.layer{layer_idx}"):
            return self.prefill_handler.forward(q, kvc.buffer, page_ids)

    def decode_sdpa(self, layer_idx: int, q: Tensor, page_ids: Tensor = None):
        kvc = self.kv_caches[layer_idx]
        if page_ids is None:
            page_ids = kvc.c2p
        with _nvtx_range(f"freekv.sdpa.decode.layer{layer_idx}.budget{kvc.budget}"):
            return self.decode_handler_tab[kvc.budget].forward(q, kvc.buffer, page_ids)
