from contextlib import contextmanager
from functools import wraps
import inspect
from typing import Optional, Tuple, get_args

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from transformers.cache_utils import Cache

# use these classes just for hint
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaForCausalLM,
    LlamaRMSNorm,
)

from freekv.infer_state import InferState
from freekv import kernels
from flashinfer import apply_rope_inplace, apply_llama31_rope_inplace

import time
import os

FORCE_CORR_RATE = os.getenv("FORCE_CORR_RATE")
if FORCE_CORR_RATE is not None:
    rate = float(FORCE_CORR_RATE)
    _force_to_corr = None
else:
    rate = None
    _force_to_corr = None


def _ensure_force_to_corr(bsz: int, num_kv_heads: int, device: torch.device) -> torch.Tensor:
    global _force_to_corr
    assert FORCE_CORR_RATE is not None and rate is not None
    if (
        _force_to_corr is None
        or _force_to_corr.size(0) < bsz
        or _force_to_corr.size(1) < num_kv_heads
        or _force_to_corr.device != device
    ):
        rate_tensor = torch.full((bsz, num_kv_heads), rate, device=device)
        _force_to_corr = torch.bernoulli(rate_tensor).bool()
    return _force_to_corr[:bsz, :num_kv_heads]

NO_SPEC_RET_LAYER_SET = set()
no_spec_ret_layer_env = os.getenv("NO_SPEC_RET_LAYER")
if no_spec_ret_layer_env:
    NO_SPEC_RET_LAYER_SET = {
        int(x.strip()) for x in no_spec_ret_layer_env.split(",") if x.strip()
    }

ALWAYS_CORR_LAYER_SET = set()
always_corr_layer_env = os.getenv("ALWAYS_CORR_LAYER")
if always_corr_layer_env:
    ALWAYS_CORR_LAYER_SET = {
        int(x.strip()) for x in always_corr_layer_env.split(",") if x.strip()
    }

@torch.compile(mode="reduce-overhead", fullgraph=True)
def get_corr_torch_compile(
    query_states: torch.Tensor,
    last_step_q: torch.Tensor,
    n_kv_heads: int,
    corr: float,
):
    # [bsz, q_len, num_heads]
    sim = F.cosine_similarity(last_step_q, query_states, dim=-1)
    # [bsz, num_kv_heads]
    bsz = query_states.shape[0]
    sim = sim.view(bsz, n_kv_heads, -1).mean(dim=-1)
    to_corr = torch.lt(sim, corr)
    need_corr = torch.any(to_corr)
    return to_corr, need_corr


def _infer_stage_from_tensor(tensor: Optional[torch.Tensor]) -> str:
    if isinstance(tensor, torch.Tensor) and tensor.dim() >= 2:
        return "decode" if tensor.shape[1] == 1 else "prefill"
    return "runtime"


def _first_tensor_arg(args, kwargs) -> Optional[torch.Tensor]:
    for arg in args:
        if isinstance(arg, torch.Tensor):
            return arg
    for value in kwargs.values():
        if isinstance(value, torch.Tensor):
            return value
    return None


def _module_nvtx_name(module, fallback: str) -> str:
    return getattr(module, "_freekv_nvtx_name", fallback)


@contextmanager
def _nvtx_range(label: str):
    torch.cuda.nvtx.range_push(label)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def _module_forward_streamed(self, original_fwd, infer_state: InferState, *args, **kwargs):
    stage = _infer_stage_from_tensor(_first_tensor_arg(args, kwargs))
    label = f"{stage}.{_module_nvtx_name(self, self.__class__.__name__)}"
    with torch.cuda.stream(infer_state.compute_stream):
        with _nvtx_range(label):
            output = original_fwd(*args, **kwargs)
    return output

def _freekv_rms_norm_forward_streamed(self: LlamaRMSNorm, hidden_states, infer_state: InferState):
    stage = _infer_stage_from_tensor(hidden_states)
    label = f"{stage}.{_module_nvtx_name(self, self.__class__.__name__)}"
    with torch.cuda.stream(infer_state.compute_stream):
        with _nvtx_range(label):
            output = kernels.rms_norm(hidden_states, self.weight, self.variance_epsilon)
    return output

def _mlp_forward_streamed(self, original_fwd, hidden_states, infer_state: InferState):
    stage = _infer_stage_from_tensor(hidden_states)
    label = f"{stage}.{_module_nvtx_name(self, self.__class__.__name__)}"
    with torch.cuda.stream(infer_state.compute_stream):
        with _nvtx_range(label):
            output = original_fwd(hidden_states)
    return output

def _lm_head_forward_streamed(self, x, original_lm_head_forward, infer_state: InferState):
    stage = _infer_stage_from_tensor(x)
    label = f"{stage}.{_module_nvtx_name(self, 'lm_head')}"
    with torch.cuda.stream(infer_state.compute_stream):
        with _nvtx_range(label):
            logits = original_lm_head_forward(x[:, -1:, :])
    return logits

def _freekv_attn_forward(
    self: LlamaAttention,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    infer_state: InferState = None,
    return_past_key_value: bool = False,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()
    cur_id: int = self.layer_idx
    state = infer_state
    n_layers = state.n_layers
    num_qo_heads = getattr(self, "num_heads", self.config.num_attention_heads)
    num_kv_heads = getattr(
        self, "num_key_value_heads", self.config.num_key_value_heads
    )
    hidden_size = getattr(self, "hidden_size", self.config.hidden_size)
    stage = "decode" if q_len == 1 else "prefill"
    attn_label = f"{stage}.{_module_nvtx_name(self, f'layer_{cur_id}.self_attn')}"
    with torch.cuda.stream(state.compute_stream):
        with _nvtx_range(attn_label):
            if cur_id == 0:
                state.begin_forward(bsz, q_len)

            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

            query_states = query_states.view(bsz, q_len, num_qo_heads, self.head_dim)
            key_states = key_states.view(bsz, q_len, num_kv_heads, self.head_dim)
            value_states = value_states.view(
                bsz, q_len, num_kv_heads, self.head_dim
            )

            kvc = state.kv_caches[cur_id]
            budget = state.layer2budget[cur_id]

            with _nvtx_range(f"{attn_label}.rope"):
                if self.config.rope_scaling is not None:
                    assert self.config.rope_scaling["rope_type"] == "llama3"
                    apply_llama31_rope_inplace(
                        query_states.view(bsz*q_len, num_qo_heads, self.head_dim),
                        key_states.view(bsz*q_len, num_kv_heads, self.head_dim),
                        state.rope_indptr,
                        state.rope_offsets,
                        rope_scale=self.config.rope_scaling["factor"],
                        rope_theta=self.config.rope_theta,
                        low_freq_factor=self.config.rope_scaling["low_freq_factor"],
                        high_freq_factor=self.config.rope_scaling["high_freq_factor"],
                    )
                else:
                    apply_rope_inplace(
                        query_states.view(bsz*q_len, num_qo_heads, self.head_dim),
                        key_states.view(bsz*q_len, num_kv_heads, self.head_dim),
                        state.rope_indptr,
                        state.rope_offsets,
                        rope_scale=1.0,
                        rope_theta=self.config.rope_theta,
                    )

            if q_len > 1:
                with _nvtx_range(f"{attn_label}.prefill_alloc_n_tokens"):
                    kvc.prefill_alloc_n_tokens(q_len, state.alloc_page)

            with _nvtx_range(f"{attn_label}.append_paged_kv_cache"):
                state.append_paged_kv_cache(cur_id, key_states, value_states)

            if q_len > 1:
                if budget is not None:
                    with torch.cuda.stream(state.prefill_backup_stream):
                        # `kvc.c2p` and KV pages are produced on `compute_stream`.
                        # Make backup stream wait to avoid reading uninitialized page ids.
                        state.prefill_backup_stream.wait_stream(state.compute_stream)
                        with _nvtx_range(f"{attn_label}.prefill_backup_pages"):
                            state.prefill_backup_pages(cur_id)
                        evt = torch.cuda.Event()
                        evt.record(state.prefill_backup_stream)
                        state.prefill_backup_events[cur_id] = evt
                    with _nvtx_range(f"{attn_label}.prefill_save_digests"):
                        state.prefill_save_digests(cur_id)
                with _nvtx_range(f"{attn_label}.prefill_sdpa"):
                    attn_output = state.prefill_sdpa(cur_id, query_states)
                with _nvtx_range(f"{attn_label}.prefill_evict_extra_pages"):
                    infer_state.prefill_evict_extra_pages(
                        cur_id, query_states[:, -1:, ...].contiguous()
                    )
            else:
                attn_page_ids = kvc.c2p
                if budget is not None and kvc.n_pages > budget:
                    if state.spec_ret and cur_id not in NO_SPEC_RET_LAYER_SET:
                        pending_events = state.spec_ret_recall_status[cur_id]
                        if pending_events is not None:
                            evt1, evt2 = pending_events
                            with _nvtx_range(f"{attn_label}.wait_pending_recall_events"):
                                state.compute_stream.wait_event(evt1)
                                state.compute_stream.wait_event(evt2)
                            with _nvtx_range(f"{attn_label}.wait_pending_recall_finalize"):
                                state.finalize_async_recall_stats(cur_id)
                        else:
                            with _nvtx_range(f"{attn_label}.estimate_select_recall_first"):
                                state.estimate_select_recall(cur_id, query_states)

                        to_corr = None
                        if state.corr is not None and state.last_step_q[cur_id] is not None:
                            with _nvtx_range(f"{attn_label}.corr_cosine"):
                                if FORCE_CORR_RATE is not None:
                                    to_corr_src = _ensure_force_to_corr(
                                        bsz, num_kv_heads, query_states.device
                                    )
                                    to_corr_gpu = state.to_corr_gpu[:bsz]
                                    to_corr_gpu.copy_(to_corr_src, non_blocking=False)
                                    state.need_corr_gpu.copy_(torch.any(to_corr_gpu))
                                    need_corr = bool(state.need_corr_gpu.item())
                                    if need_corr:
                                        to_corr = state.to_corr_cpu_pinned[:bsz]
                                        to_corr.copy_(to_corr_gpu, non_blocking=False)
                                else:
                                    if cur_id in ALWAYS_CORR_LAYER_SET:
                                        need_corr = True
                                        to_corr = state.to_corr_cpu_pinned[:bsz]
                                        to_corr.fill_(True)
                                    elif state.corr_impl == "managed_cuda":
                                        to_corr = state.to_corr_managed[:bsz]
                                        need_corr = kernels.get_corr_managed_cuda(
                                            query_states,
                                            state.last_step_q[cur_id],
                                            num_kv_heads,
                                            state.corr,
                                            to_corr,
                                        )
                                    else:
                                        to_corr_res, need_corr_res = get_corr_torch_compile(
                                            query_states,
                                            state.last_step_q[cur_id],
                                            num_kv_heads,
                                            state.corr,
                                        )
                                        need_corr = bool(need_corr_res.item())
                                        if need_corr:
                                            to_corr = state.to_corr_cpu_pinned[:bsz]
                                            to_corr.copy_(to_corr_res, non_blocking=False)
                            state.corr_checks[cur_id] += 1
                            if need_corr:
                                state.corr_triggers[cur_id] += 1
                                with _nvtx_range(f"{attn_label}.estimate_select_corr"):
                                    eids, rids = state.estimate_select(cur_id, query_states)
                                with _nvtx_range(f"{attn_label}.recall_corr_blocking"):
                                    state.recall(
                                        cur_id,
                                        eids,
                                        rids,
                                        blocking=True,
                                        need_recall_corr=to_corr,
                                    )
                            else:
                                to_corr = None

                        with _nvtx_range(f"{attn_label}.decode_sdpa"):
                            attn_output = state.decode_sdpa(cur_id, query_states, attn_page_ids)
                        recall_evt1, recall_evt2 = state.spec_ret_recall_events[cur_id]
                        state.spec_ret_recall_status[cur_id] = (recall_evt1, recall_evt2)
                        if state.corr is None or to_corr is None:
                            with _nvtx_range(f"{attn_label}.estimate_select_recall_pool"):
                                state.estimate_select_recall_pool(
                                    cur_id,
                                    query_states,
                                    recall_evt1,
                                    recall_evt2,
                                )
                        else:
                            with _nvtx_range(f"{attn_label}.recall_launch_async"):
                                state.recall(
                                    cur_id,
                                    eids,
                                    rids,
                                    blocking=False,
                                    recall_evt1=recall_evt1,
                                    recall_evt2=recall_evt2,
                                    need_recall_corr=to_corr,
                                )

                        if state.corr is not None:
                            state.last_step_q[cur_id] = query_states
                    else:
                        with _nvtx_range(f"{attn_label}.estimate_select_recall"):
                            state.estimate_select_recall(cur_id, query_states)
                        with _nvtx_range(f"{attn_label}.decode_sdpa"):
                            attn_output = state.decode_sdpa(cur_id, query_states, attn_page_ids)
                else:
                    with _nvtx_range(f"{attn_label}.decode_sdpa"):
                        attn_output = state.decode_sdpa(cur_id, query_states, attn_page_ids)

            attn_output = attn_output.reshape(bsz, q_len, hidden_size)
            attn_output = self.o_proj(attn_output)

            if not output_attentions:
                attn_weights = None

            if cur_id == n_layers - 1:
                state.end_forward(bsz, q_len)
    
    if return_past_key_value:
        return attn_output, attn_weights, past_key_value
    return attn_output, attn_weights


def _make_attention_forward(mod, infer_state: InferState):
    return_past_key_value = False
    try:
        ret_args = get_args(inspect.signature(mod.forward).return_annotation)
        if len(ret_args) >= 3:
            return_past_key_value = True
    except Exception:
        # Keep modern Transformers behavior (2-tuple) as safe default.
        return_past_key_value = False

    return lambda *args, **kwargs: _freekv_attn_forward(
        mod,
        *args,
        infer_state=infer_state,
        return_past_key_value=return_past_key_value,
        **kwargs,
    )


def _make_rms_norm_forward(mod, infer_state: InferState):
    return lambda hidden_states: _freekv_rms_norm_forward_streamed(
        mod, hidden_states, infer_state=infer_state
    )


def _make_mlp_forward(mod, original_fwd, infer_state: InferState):
    return lambda hidden_states: _mlp_forward_streamed(
        mod, original_fwd, hidden_states, infer_state=infer_state
    )


def _make_decoder_layer_forward(mod, original_fwd, infer_state: InferState):
    def _wrapped(*args, **kwargs):
        stage = _infer_stage_from_tensor(_first_tensor_arg(args, kwargs))
        layer_idx = getattr(mod, "layer_idx", None)
        if layer_idx is None:
            label = f"{stage}.{_module_nvtx_name(mod, mod.__class__.__name__)}"
        elif stage == "decode":
            label = f"decode_layer_{layer_idx}"
        elif stage == "prefill":
            label = f"prefill_layer_{layer_idx}"
        else:
            label = f"{stage}_layer_{layer_idx}"

        with torch.cuda.stream(infer_state.compute_stream):
            with _nvtx_range(label):
                return original_fwd(*args, **kwargs)

    return _wrapped


def _make_streamed_module_forward(mod, original_fwd, infer_state: InferState):
    return lambda *args, **kwargs: _module_forward_streamed(
        mod, original_fwd, infer_state, *args, **kwargs
    )


def enable_offload(
    self: LlamaForCausalLM,
    dtype: torch.dtype,
    device: torch.device,
    page_size=32,
    infer_state: InferState = None,
    **kwargs,
):
    if infer_state is None:
        config = self.model.config
        infer_state = InferState(
            n_layers=config.num_hidden_layers,
            n_qo_heads=config.num_attention_heads,
            n_kv_heads=config.num_key_value_heads,
            head_dim=config.hidden_size // config.num_attention_heads,
            page_size=page_size,
            dtype=dtype,
            device=device,
            **kwargs,
        )

    if hasattr(self, "lm_head"):
        _lm_head_forward = self.lm_head.forward
        self.lm_head.forward = lambda x: _lm_head_forward_streamed(
            self.lm_head,
            x,
            _lm_head_forward,
            infer_state=infer_state,
        )

    profiled_linear_names = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }

    for name, mod in self.named_modules():
        mod._freekv_nvtx_name = name or mod.__class__.__name__
        mod_cls = str(mod.__class__)
        if "DecoderLayer" in mod_cls:
            _old_forward = mod.forward
            mod.forward = _make_decoder_layer_forward(mod, _old_forward, infer_state)
        elif "Attention" in mod_cls:
            mod.forward = _make_attention_forward(mod, infer_state)
        elif "RMSNorm" in mod_cls:
            mod.forward = _make_rms_norm_forward(mod, infer_state)
        elif "MLP" in mod_cls:
            _old_mlp_forward = mod.forward
            mod.forward = _make_mlp_forward(mod, _old_mlp_forward, infer_state)
        elif name.split(".")[-1] in profiled_linear_names:
            _old_forward = mod.forward
            mod.forward = _make_streamed_module_forward(mod, _old_forward, infer_state)

    _old_self_prepare_inputs_for_generation = self.prepare_inputs_for_generation
    _old_self_forward = self.forward

    @wraps(_old_self_prepare_inputs_for_generation)
    def _new_self_prepare_inputs_for_generation(input_ids, *args, **kwargs):
        kwargs["use_cache"] = False
        past_kv = kwargs.get("past_key_values", None)
        if past_kv is not None:
            kwargs["past_key_values"] = None
            if past_kv == "dummy":  # not first prepare, decoding
                input_ids = input_ids[:, -1:]
        return _old_self_prepare_inputs_for_generation(input_ids, *args, **kwargs)

    @wraps(_old_self_forward)
    def _new_self_forward(*args, **kwargs):
        st = time.perf_counter()
        stage = _infer_stage_from_tensor(_first_tensor_arg(args, kwargs))
        with torch.cuda.stream(infer_state.compute_stream):
            with _nvtx_range(f"{stage}.model.forward"):
                ret = _old_self_forward(*args, **kwargs)
        infer_state.compute_stream.synchronize()
        ret["past_key_values"] = "dummy"
        ed = time.perf_counter()
        self.tbt_stat_ms.append((ed-st)*1000)
        return ret

    self.tbt_stat_ms = []
    self._freekv_infer_state = infer_state
    self.prepare_inputs_for_generation = _new_self_prepare_inputs_for_generation
    self.forward = _new_self_forward

    return infer_state
