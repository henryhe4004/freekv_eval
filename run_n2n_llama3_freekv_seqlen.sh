#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
#模型路径
MODEL="${MODEL:-/data3/llama3}"
MODEL_TAG="${MODEL_TAG:-llama3-8b-gradient-1048k}"
#数据路径
DATA_ROOT="${DATA_ROOT:-/jhe/freekv_eval/ruler}"
DATASET_STEM="${DATASET_STEM:-Llama-3-8B-Instruct-Gradient-1048k}"
RULER_TASK="${RULER_TASK:-niah_single_1}"


SEQ_LIST="${SEQ_LIST:-4,8,16,32,64,128,256}"
BSZ="${BSZ:-1}"
TOPK="${TOPK:-0.10}"
DECODE_STEPS="${DECODE_STEPS:-50}"
WARMUP="${WARMUP:-1}"
EPOCH="${EPOCH:-1}"
CPUSET="${CPUSET:-}"
MONITOR_CPUSET="${MONITOR_CPUSET:-${CPUSET}}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
PAGE_SIZE="${PAGE_SIZE:-32}"
CPU_LAYOUT="${CPU_LAYOUT:-HND}"
RECALL_IMPL="${RECALL_IMPL:-cuda_cpy}"
THREAD_POOL="${THREAD_POOL:-16}"
N_RECALL_STREAM="${N_RECALL_STREAM:-2}"
DROP_FIRST_DECODE_STEPS="${DROP_FIRST_DECODE_STEPS:-10}"
SPEC_RET="${SPEC_RET:-1}"
CHUNK_PREFILL_SIZE="${CHUNK_PREFILL_SIZE:-4096}"
GPU_MEMORY_BUDGET_GB="${GPU_MEMORY_BUDGET_GB:-}"
RECORD_TRANSFER_STATS="${RECORD_TRANSFER_STATS:-0}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
PYTORCH_ALLOC_CONF_VALUE="${PYTORCH_ALLOC_CONF_VALUE:-}"
RECORD_MAX_GPU_MEMORY="${RECORD_MAX_GPU_MEMORY:-1}"
GPU_MEM_MONITOR_INTERVAL_SEC="${GPU_MEM_MONITOR_INTERVAL_SEC:-0.2}"
EXPORT_TRANSFER_CSV="${EXPORT_TRANSFER_CSV:-0}"
CORR="${CORR:-0.80}"
EXPORT_THROUGHPUT_SUMMARY="${EXPORT_THROUGHPUT_SUMMARY:-1}"
# 开启nsys，和不开启nsys
NSYS_PROFILE="${NSYS_PROFILE:-1}"
NSYS_BIN="${NSYS_BIN:-}"
NSYS_TRACE="${NSYS_TRACE:-cuda,nvtx,osrt,cublas,cudnn}"
NSYS_EXPORT="${NSYS_EXPORT:-sqlite}"
NSYS_SAMPLE="${NSYS_SAMPLE:-none}"
NSYS_CPUCTXSW="${NSYS_CPUCTXSW:-none}"
NSYS_CUDA_TRACE_SCOPE="${NSYS_CUDA_TRACE_SCOPE:-process-tree}"
NSYS_FORCE_OVERWRITE="${NSYS_FORCE_OVERWRITE:-true}"
NSYS_EXTRA_ARGS="${NSYS_EXTRA_ARGS:-}"

LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/llama-throughput-logs-freekv-memory-${CORR}-page${PAGE_SIZE}-nsys${NSYS_PROFILE}-new}"
THROUGHPUT_SUMMARY_CSV="${THROUGHPUT_SUMMARY_CSV:-${LOG_DIR}/throughput_summary.csv}"
SYNTHETIC_DATA_DIR="${SYNTHETIC_DATA_DIR:-${LOG_DIR}/synthetic_data}"
NSYS_OUTPUT_DIR="${NSYS_OUTPUT_DIR:-${LOG_DIR}/nsys}"

is_truthy() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

resolve_nsys_bin() {
  if [[ -n "${NSYS_BIN}" ]]; then
    if [[ -x "${NSYS_BIN}" ]]; then
      echo "${NSYS_BIN}"
      return 0
    fi
    echo "[ERROR] NSYS_BIN is set but not executable: ${NSYS_BIN}" >&2
    return 1
  fi

  if command -v nsys >/dev/null 2>&1; then
    command -v nsys
    return 0
  fi

  local candidate
  for candidate in \
    /opt/nvidia/nsight-systems/*/bin/nsys \
    /opt/nvidia/nsight-systems/*/target-linux-x64/nsys \
    /usr/local/cuda/bin/nsys; do
    if [[ -x "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  done

  echo "[ERROR] nsys not found. Set NSYS_BIN=/path/to/nsys or add nsys to PATH." >&2
  return 1
}

start_gpu_mem_monitor() {
  local gpu_ids_csv="$1"
  local out_json="$2"
  local interval_sec="$3"
  local stop_flag="$4"
  local monitor_cpuset="${5:-}"
  local monitor_cmd=("${PYTHON_BIN}")
  if [[ -n "${monitor_cpuset}" ]]; then
    monitor_cmd=(taskset -c "${monitor_cpuset}" "${PYTHON_BIN}")
  fi
  "${monitor_cmd[@]}" - "${gpu_ids_csv}" "${out_json}" "${interval_sec}" "${stop_flag}" <<'PY' &
import json
import os
import subprocess
import sys
import time
from pathlib import Path

gpu_csv = sys.argv[1]
out_path = Path(sys.argv[2])
interval_sec = float(sys.argv[3])
stop_flag = Path(sys.argv[4])

gpu_ids = [x.strip() for x in gpu_csv.split(",") if x.strip()]
peak_by_gpu = {gpu_id: 0 for gpu_id in gpu_ids}

def sample_once() -> None:
    if not gpu_ids:
        return
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return

    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        idx, used = parts
        if idx not in peak_by_gpu:
            continue
        try:
            used_mb = int(float(used))
        except Exception:
            continue
        if used_mb > peak_by_gpu[idx]:
            peak_by_gpu[idx] = used_mb

while not stop_flag.exists():
    sample_once()
    time.sleep(interval_sec)
sample_once()

peak_used_mb = max(peak_by_gpu.values()) if peak_by_gpu else 0
payload = {
    "gpu_ids": gpu_ids,
    "peak_used_mb": int(peak_used_mb),
    "peak_used_mb_by_gpu": {k: int(v) for k, v in peak_by_gpu.items()},
    "poll_interval_sec": float(interval_sec),
}
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
PY
  MONITOR_PID=$!
}

merge_peak_memory_into_result() {
  local mem_json="$1"
  local result_json="$2"
  "${PYTHON_BIN}" - "${mem_json}" "${result_json}" <<'PY'
import json
import sys
from pathlib import Path

mem_path = Path(sys.argv[1])
result_path = Path(sys.argv[2])

if not mem_path.exists():
    print("[MEM] monitor output missing")
    raise SystemExit(0)

mem = json.loads(mem_path.read_text(encoding="utf-8"))
peak_mb = int(mem.get("peak_used_mb", 0))
peak_gb = float(peak_mb / 1024.0)
by_gpu = mem.get("peak_used_mb_by_gpu", {})

if result_path.exists():
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["peak_gpu_memory_used_mb"] = peak_mb
    result["peak_gpu_memory_used_gb"] = peak_gb
    result["peak_gpu_memory_by_gpu_mb"] = by_gpu
    runtime_meta = result.get("runtime_meta")
    if isinstance(runtime_meta, dict):
        runtime_meta["peak_gpu_memory_used_mb"] = peak_mb
        runtime_meta["peak_gpu_memory_used_gb"] = peak_gb
        runtime_meta["peak_gpu_memory_by_gpu_mb"] = by_gpu
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

print(
    "[MEM] peak_gpu_memory_used_mb="
    f"{peak_mb} peak_gpu_memory_used_gb={peak_gb:.2f} by_gpu_mb={by_gpu}"
)
PY
}

append_throughput_summary_row() {
  local result_json="$1"
  local summary_csv="$2"
  local run_name="$3"
  local seq_tokens="$4"
  local batch_size="$5"
  "${PYTHON_BIN}" - "${result_json}" "${summary_csv}" "${run_name}" "${seq_tokens}" "${batch_size}" <<'PY'
import csv
import json
import sys
from pathlib import Path

result_path = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
run_name = sys.argv[3]
seq_tokens = int(sys.argv[4])
batch_size = int(sys.argv[5])

if not result_path.exists():
    print(f"[THROUGHPUT] missing result json: {result_path}")
    raise SystemExit(0)

result = json.loads(result_path.read_text(encoding="utf-8"))

def as_float(key: str, default: float = 0.0) -> float:
    try:
        value = result.get(key, default)
        if value is None:
            return float(default)
        return float(value)
    except Exception:
        return float(default)

avg_elapsed_s = as_float("avg_elapsed_s")
p50_elapsed_s = as_float("p50_elapsed_s")
avg_tokens_per_s = as_float("avg_tokens_per_s")
overall_tokens_per_s = as_float("overall_tokens_per_s")
avg_e2e_tokens_per_s = as_float("avg_e2e_tokens_per_s")
overall_e2e_tokens_per_s = as_float("overall_e2e_tokens_per_s")
avg_decode_tokens_per_s = as_float("avg_decode_tokens_per_s")
litecache_throughput = as_float("Litecache_throughput", avg_decode_tokens_per_s)
avg_prefill_latency_s = as_float("avg_prefill_latency_s")
avg_decode_latency_ms_per_step = as_float("avg_decode_latency_ms_per_step")
avg_completion_tokens = as_float("avg_completion_tokens")
avg_prompt_tokens = as_float("avg_prompt_tokens")
avg_e2e_total_tokens = as_float("avg_e2e_total_tokens")

sec_per_output_token = (1.0 / avg_tokens_per_s) if avg_tokens_per_s > 0 else float("inf")
sec_per_e2e_token = (1.0 / avg_e2e_tokens_per_s) if avg_e2e_tokens_per_s > 0 else float("inf")

header = [
    "run_name",
    "seq_tokens",
    "batch_size",
    "avg_elapsed_s",
    "p50_elapsed_s",
    "avg_tokens_per_s",
    "overall_tokens_per_s",
    "avg_e2e_tokens_per_s",
    "overall_e2e_tokens_per_s",
    "avg_decode_tokens_per_s",
    "Litecache_throughput",
    "sec_per_output_token",
    "sec_per_e2e_token",
    "avg_prefill_latency_s",
    "avg_decode_latency_ms_per_step",
    "avg_prompt_tokens",
    "avg_completion_tokens",
    "avg_e2e_total_tokens",
]

row = [
    run_name,
    seq_tokens,
    batch_size,
    avg_elapsed_s,
    p50_elapsed_s,
    avg_tokens_per_s,
    overall_tokens_per_s,
    avg_e2e_tokens_per_s,
    overall_e2e_tokens_per_s,
    avg_decode_tokens_per_s,
    litecache_throughput,
    sec_per_output_token,
    sec_per_e2e_token,
    avg_prefill_latency_s,
    avg_decode_latency_ms_per_step,
    avg_prompt_tokens,
    avg_completion_tokens,
    avg_e2e_total_tokens,
]

summary_path.parent.mkdir(parents=True, exist_ok=True)
file_exists = summary_path.exists()
with summary_path.open("a", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(header)
    writer.writerow(row)

print(
    "[THROUGHPUT] "
    f"run={run_name} avg_tokens_per_s={avg_tokens_per_s:.4f} "
    f"avg_e2e_tokens_per_s={avg_e2e_tokens_per_s:.4f} "
    f"Litecache_throughput={litecache_throughput:.4f} "
    f"sec_per_output_token={sec_per_output_token:.6f} "
    f"sec_per_e2e_token={sec_per_e2e_token:.6f} "
    f"summary_csv={summary_path}"
)
PY
}

make_synthetic_data_file() {
  local out_file="$1"
  local model_spec="$2"
  local seq_tokens="$3"
  mkdir -p "$(dirname "${out_file}")"
  "${PYTHON_BIN}" - "${out_file}" "${model_spec}" "${seq_tokens}" "${SCRIPT_DIR}" <<'PY'
import json
import sys
from pathlib import Path

out_file = Path(sys.argv[1])
model_spec = sys.argv[2]
target_tokens = int(sys.argv[3])
script_dir = Path(sys.argv[4])

def resolve_model_path(spec: str) -> str:
    p = Path(spec)
    if p.exists():
        return str(p)
    model2path = script_dir / "config" / "model2path.json"
    if model2path.exists():
        try:
            data = json.loads(model2path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and spec in data:
                return str(data[spec])
        except Exception:
            pass
    return spec

text = None
try:
    from transformers import AutoTokenizer  # type: ignore
    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_path(model_spec), trust_remote_code=True, use_fast=False
    )
    piece = " hello"
    piece_ids = tokenizer(piece, add_special_tokens=False).input_ids
    if not piece_ids:
        piece_ids = tokenizer("a", add_special_tokens=False).input_ids
    if piece_ids:
        repeat = max(1, target_tokens // len(piece_ids))
        ids = piece_ids * repeat
        if len(ids) < target_tokens:
            need = target_tokens - len(ids)
            ids.extend(piece_ids[:need])
        ids = ids[:target_tokens]
        text = tokenizer.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
except Exception:
    text = None

if not text:
    # Fallback when tokenizer cannot be loaded.
    text = ("hello " * max(target_tokens, 1)).strip()

out_file.parent.mkdir(parents=True, exist_ok=True)
out_file.write_text(
    json.dumps({"input": text}, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(f"[DATA] synthetic data written: {out_file}")
PY
}

resolve_data_file() {
  local seq_in_k="$1"
  local seq_tokens="$2"
  local direct="${DATA_ROOT}/RULER-${DATASET_STEM}-${seq_in_k}K.jsonl"
  if [[ -f "${direct}" ]]; then
    echo "${direct}"
    return 0
  fi

  local any_match=""
  if [[ -d "${DATA_ROOT}" ]]; then
    any_match="$(find "${DATA_ROOT}" -maxdepth 1 -type f -name "RULER-*-${seq_in_k}K.jsonl" | head -n 1 || true)"
  fi
  if [[ -n "${any_match}" ]]; then
    echo "${any_match}"
    return 0
  fi

  # RULER directory layout:
  #   ${DATA_ROOT}/${seq_in_k}K/<task>/validation.jsonl
  local task_file="${DATA_ROOT}/${seq_in_k}K/${RULER_TASK}/validation.jsonl"
  if [[ -f "${task_file}" ]]; then
    echo "${task_file}"
    return 0
  fi

  local any_task_file=""
  if [[ -d "${DATA_ROOT}/${seq_in_k}K" ]]; then
    any_task_file="$(find "${DATA_ROOT}/${seq_in_k}K" -mindepth 2 -maxdepth 2 -type f -name "validation.jsonl" | head -n 1 || true)"
  fi
  if [[ -n "${any_task_file}" ]]; then
    echo "${any_task_file}"
    return 0
  fi


  return 1
}

mkdir -p "${LOG_DIR}"
SEQ_LIST="${SEQ_LIST//,/ }"
RESOLVED_NSYS_BIN=""
if is_truthy "${NSYS_PROFILE}"; then
  RESOLVED_NSYS_BIN="$(resolve_nsys_bin)"
  mkdir -p "${NSYS_OUTPUT_DIR}"
  echo "[NSYS] enabled bin=${RESOLVED_NSYS_BIN} output_dir=${NSYS_OUTPUT_DIR} trace=${NSYS_TRACE} export=${NSYS_EXPORT}"
fi

for seq in ${SEQ_LIST}; do
  # Accept both:
  #   SEQ_LIST="4000 8000 16000 ..."  (tokens)
  #   SEQ_LIST="4 8 16 ..."           (K-tokens)
  if (( seq >= 1000 )); then
    seq_tokens="${seq}"
    seq_in_k=$((seq / 1000))
  else
    seq_in_k="${seq}"
    seq_tokens=$((seq * 1000))
  fi

  data_file="$(resolve_data_file "${seq_in_k}" "${seq_tokens}" || true)"
  run_name="${MODEL_TAG}-freekv-bsz${BSZ}-seq${seq_in_k}K-topk${TOPK}-corr${CORR}-RECORD_TRANSFER_STATS${RECORD_TRANSFER_STATS}"
  if [[ -n "${RUN_SUFFIX}" ]]; then
    run_name="${run_name}-${RUN_SUFFIX}"
  fi
  log_file="${LOG_DIR}/${run_name}.log"
  result_json="${LOG_DIR}/${run_name}.json"
  mem_json="${LOG_DIR}/${run_name}.mem.json"
  csv_prefix="${LOG_DIR}/${run_name}-corr${CORR}-transfer"
  if [[ -z "${data_file}" || ! -f "${data_file}" ]]; then
    echo "[WARN] no usable data file for seq=${seq_in_k}K (seq_tokens=${seq_tokens}) under DATA_ROOT=${DATA_ROOT}, skip"
    continue
  fi
  echo "[RUN_CTX] batch_size=${BSZ} seq=${seq_in_k}K seq_tokens=${seq_tokens} data_file=${data_file} cuda_device=${CUDA_DEVICE} cpuset=${CPUSET:-all} monitor_cpuset=${MONITOR_CPUSET:-auto}" | tee -a "${log_file}"

  cmd=(
    "${PYTHON_BIN}" "${SCRIPT_DIR}/source/n2n_freekv_isolated.py"
    --model "${MODEL}"
    --data "${data_file}"
    --num_decode_steps "${DECODE_STEPS}"
    --warmup "${WARMUP}"
    --epoch "${EPOCH}"
    --method "freekv"
    --topk "${TOPK}"
    --batch_size "${BSZ}"
    --max_seq_len "${seq_tokens}"
    --page_size "${PAGE_SIZE}"
    --cpu_layout "${CPU_LAYOUT}"
    --recall_impl "${RECALL_IMPL}"
    --thread_pool "${THREAD_POOL}"
    --n_recall_stream "${N_RECALL_STREAM}"
    --drop_first_decode_steps "${DROP_FIRST_DECODE_STEPS}"
    --result-json "${result_json}"
    --corr "${CORR}"
  )

  if [[ "${SPEC_RET}" == "1" ]]; then
    cmd+=(--spec_ret)
  fi
  if [[ -n "${CHUNK_PREFILL_SIZE}" ]]; then
    cmd+=(--chunk_prefill_size "${CHUNK_PREFILL_SIZE}")
  fi
  if [[ -n "${GPU_MEMORY_BUDGET_GB}" ]]; then
    cmd+=(--gpu-memory-budget-gb "${GPU_MEMORY_BUDGET_GB}")
  fi
  if [[ "${RECORD_TRANSFER_STATS}" == "1" ]]; then
    cmd+=(--record-transfer-stats)
  fi

  run_cmd=("${cmd[@]}")
  if is_truthy "${NSYS_PROFILE}"; then
    nsys_output="${NSYS_OUTPUT_DIR}/${run_name}"
    nsys_cmd=(
      "${RESOLVED_NSYS_BIN}" profile
      "--trace=${NSYS_TRACE}"
      "--sample=${NSYS_SAMPLE}"
      "--cpuctxsw=${NSYS_CPUCTXSW}"
      "--cuda-trace-scope=${NSYS_CUDA_TRACE_SCOPE}"
      "--force-overwrite=${NSYS_FORCE_OVERWRITE}"
      "-o" "${nsys_output}"
    )
    if [[ -n "${NSYS_EXPORT}" ]]; then
      nsys_cmd+=("--export=${NSYS_EXPORT}")
    fi
    if [[ -n "${NSYS_EXTRA_ARGS}" ]]; then
      # Split extra nsys switches the same way a shell would split simple words.
      read -r -a nsys_extra_args <<< "${NSYS_EXTRA_ARGS}"
      nsys_cmd+=("${nsys_extra_args[@]}")
    fi
    nsys_cmd+=("${cmd[@]}")
    run_cmd=("${nsys_cmd[@]}")
    echo "[NSYS] ${run_name} -> ${nsys_output}.nsys-rep" | tee -a "${log_file}"
  fi

  echo "[RUN] ${run_name}"
  env_cmd=()
  if [[ -n "${PYTORCH_ALLOC_CONF_VALUE}" ]]; then
    env_cmd+=(PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF_VALUE}")
  fi
  if [[ "${RECORD_MAX_GPU_MEMORY}" == "1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    stop_flag="$(mktemp "${LOG_DIR}/.mem_stop_${run_name}_XXXXXX")"
    rm -f "${stop_flag}"
    start_gpu_mem_monitor "${CUDA_DEVICE}" "${mem_json}" "${GPU_MEM_MONITOR_INTERVAL_SEC}" "${stop_flag}" "${MONITOR_CPUSET}"
    monitor_pid="${MONITOR_PID:-}"

    set +e
    if [[ -n "${CPUSET}" ]]; then
      env "${env_cmd[@]}" CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" taskset -c "${CPUSET}" "${run_cmd[@]}" 2>&1 | tee "${log_file}"
    else
      env "${env_cmd[@]}" CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${run_cmd[@]}" 2>&1 | tee "${log_file}"
    fi
    run_status=${PIPESTATUS[0]}
    set -e
    touch "${stop_flag}" || true
    if [[ -n "${monitor_pid}" ]]; then
      wait "${monitor_pid}" || true
    fi
    rm -f "${stop_flag}" || true

    if [[ "${run_status}" -ne 0 ]]; then
      exit "${run_status}"
    fi

    merge_peak_memory_into_result "${mem_json}" "${result_json}" | tee -a "${log_file}"
  else
    if [[ "${RECORD_MAX_GPU_MEMORY}" == "1" ]]; then
      echo "[WARN] nvidia-smi not found; skip peak GPU memory monitor" | tee -a "${log_file}"
    fi
    if [[ -n "${CPUSET}" ]]; then
      env "${env_cmd[@]}" CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" taskset -c "${CPUSET}" "${run_cmd[@]}" 2>&1 | tee "${log_file}"
    else
      env "${env_cmd[@]}" CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${run_cmd[@]}" 2>&1 | tee "${log_file}"
    fi
  fi

  if [[ "${RECORD_TRANSFER_STATS}" == "1" && "${EXPORT_TRANSFER_CSV}" == "1" ]]; then
    set +e
    "${PYTHON_BIN}" "${SCRIPT_DIR}/source/export_transfer_csv.py" \
      --result-json "${result_json}" \
      --out-prefix "${csv_prefix}-transfer" \
  | tee -a "${log_file}"
    csv_status=$?
    set -e
    if [[ "${csv_status}" -ne 0 ]]; then
      echo "[WARN] failed to export transfer CSV for ${result_json}" | tee -a "${log_file}"
    fi
  fi

  if [[ "${EXPORT_THROUGHPUT_SUMMARY}" == "1" ]]; then
    append_throughput_summary_row \
      "${result_json}" \
      "${THROUGHPUT_SUMMARY_CSV}" \
      "${run_name}" \
      "${seq}" \
      "${BSZ}" \
      | tee -a "${log_file}"
  fi
done
