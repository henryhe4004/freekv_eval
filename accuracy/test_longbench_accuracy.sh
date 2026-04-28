#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MYTRANSFORMER_ACC_DIR="${ROOT_DIR}/myTransformer/accuracy"
SGLANG_LITECACHE_DIR="${ROOT_DIR}/sglang/test/litecache"

log_info() {
    echo "[INFO] $*"
}

die() {
    echo "[ERROR] $*" >&2
    exit 1
}

is_longbench_e_task_list() {
    local tasks_csv="$1"
    local task
    IFS=',' read -r -a _tasks <<< "${tasks_csv}"
    for task in "${_tasks[@]}"; do
        [[ "${task}" == *_e ]] || return 1
    done
    return 0
}

expected_task_rows_from_dataset() {
    local task="$1"
    local task_no_e="${task%_e}"
    local candidate
    local -a candidates=(
        "${DATASET_PATH}/data/${task}.jsonl"
        "${DATASET_PATH}/data/${task_no_e}.jsonl"
        "${DATASET_PATH}/${task}.jsonl"
        "${DATASET_PATH}/${task_no_e}.jsonl"
    )

    for candidate in "${candidates[@]}"; do
        if [[ -f "${candidate}" ]]; then
            wc -l < "${candidate}"
            return 0
        fi
    done
    return 1
}

build_incomplete_tasks_csv() {
    local tasks_csv="$1"
    local output_dir="$2"
    local task expected rows
    local -a pending_tasks=()
    local -a _tasks=()

    IFS=',' read -r -a _tasks <<< "${tasks_csv}"
    for task in "${_tasks[@]}"; do
        task="${task//[[:space:]]/}"
        [[ -n "${task}" ]] || continue

        rows=0
        if [[ -f "${output_dir}/${task}.jsonl" ]]; then
            rows="$(wc -l < "${output_dir}/${task}.jsonl")"
        fi

        if expected="$(expected_task_rows_from_dataset "${task}" 2>/dev/null)"; then
            if (( rows >= expected )); then
                log_info "resume probe: ${task} ${rows}/${expected} -> complete" >&2
                continue
            fi
            log_info "resume probe: ${task} ${rows}/${expected} -> pending" >&2
            pending_tasks+=("${task}")
            continue
        fi

        if (( rows > 0 )); then
            log_info "resume probe: ${task} ${rows}/? -> pending (unknown expected rows)" >&2
        else
            log_info "resume probe: ${task} 0/? -> pending" >&2
        fi
        pending_tasks+=("${task}")
    done

    local IFS=','
    echo "${pending_tasks[*]}"
}

pick_cuda_visible_devices() {
    local min_free_mb="$1"
    local picked=""

    command -v nvidia-smi >/dev/null 2>&1 || return 1

    picked="$(
        nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
            | awk -F',' -v min_free_mb="${min_free_mb}" '
                {
                    gsub(/ /, "", $1);
                    gsub(/ /, "", $2);
                    if (($2 + 0) >= min_free_mb) {
                        print $1 "," $2;
                    }
                }
            ' \
            | sort -t',' -k2,2nr -k1,1n \
            | head -n1 \
            | cut -d',' -f1
    )"

    [[ -n "${picked}" ]] || return 1
    echo "${picked}"
}

RUN_PRED_PY="${RUN_PRED_PY:-${SCRIPT_DIR}/run_longbench.py}"
EVAL_PY="${EVAL_PY:-${MYTRANSFORMER_ACC_DIR}/eval_longbench_infinitebench.py}"
SUMMARIZE_PY="${SUMMARIZE_PY:-${SCRIPT_DIR}/summarize_accuracy.py}"

MODEL="${MODEL:-qwen-2.5-chat-14b}"
MODEL_TAG="${MODEL_TAG:-${MODEL##*/}}"
DATASET_PATH="${DATASET_PATH:-/jhe/LongBench}"
if [[ ! -d "${DATASET_PATH}" && -d "/jhe/dataset/LongBench" ]]; then
    DATASET_PATH="/jhe/dataset/LongBench"
fi

TASKS="${TASKS:-lcc_e,repobench-p_e,qasper_e,multifieldqa_en_e,hotpotqa_e,2wikimqa_e,trec_e,triviaqa_e,samsum_e,passage_count_e,passage_retrieval_en_e,gov_report_e,multi_news_e}"

TOPK="${TOPK:-0.10}"
BUDGET="${BUDGET:-}"
SINK="${SINK:-4}"
RECENT="${RECENT:-64}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-131072}"
BATCH_SIZE="${BATCH_SIZE:-1}"
PAGE_SIZE="${PAGE_SIZE:-32}"
CPU_LAYOUT="${CPU_LAYOUT:-HND}"
SPEC_RET="${SPEC_RET:-1}"
RECALL_IMPL="${RECALL_IMPL:-cuda_cpy}"
CORR="${CORR:-0.8}"
THREAD_POOL="${THREAD_POOL:-16}"
N_RECALL_STREAM="${N_RECALL_STREAM:-2}"
CONFIG_FILE="${CONFIG_FILE:-}"
CHUNK_PREFILL_SIZE="${CHUNK_PREFILL_SIZE:-}"
GPU_MEMORY_BUDGET_GB="${GPU_MEMORY_BUDGET_GB:-}"
DATASET_LIMIT="${DATASET_LIMIT:-0}"
DATASET_OFFSET="${DATASET_OFFSET:-0}"
RESUME_EXISTING="${RESUME_EXISTING:-1}"
ONLY_INCOMPLETE_TASKS="${ONLY_INCOMPLETE_TASKS:-1}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
AUTO_SELECT_GPUS="${AUTO_SELECT_GPUS:-1}"
MIN_FREE_GPU_MEMORY_MB="${MIN_FREE_GPU_MEMORY_MB:-20000}"

HEARTBEAT_SEC="${HEARTBEAT_SEC:-30}"
PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/preds}"
RUN_TAG="${RUN_TAG:-${MODEL_TAG}-longbench-top${TOPK}}"
OUTPUT_DIR="${OUTPUT_ROOT}/freekv/${RUN_TAG}"

DRY_RUN="${DRY_RUN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
BASELINE_RESULT="${BASELINE_RESULT:-}"
MAX_AVG_DROP="${MAX_AVG_DROP:-3.0}"
MAX_SINGLE_DROP="${MAX_SINGLE_DROP:-8.0}"

[[ -f "${RUN_PRED_PY}" ]] || die "missing ${RUN_PRED_PY}"
[[ -f "${EVAL_PY}" ]] || die "missing ${EVAL_PY}"
[[ -f "${SUMMARIZE_PY}" ]] || die "missing ${SUMMARIZE_PY}"
[[ -d "${DATASET_PATH}" ]] || die "missing dataset dir: ${DATASET_PATH}"
[[ "${BATCH_SIZE}" == "1" ]] || die "FreeKV LongBench runner currently requires BATCH_SIZE=1."

if [[ -z "${CUDA_VISIBLE_DEVICES}" && "${AUTO_SELECT_GPUS}" == "1" ]]; then
    CUDA_VISIBLE_DEVICES="$(pick_cuda_visible_devices "${MIN_FREE_GPU_MEMORY_MB}")" \
        || die "failed to auto-select one GPU with at least ${MIN_FREE_GPU_MEMORY_MB} MiB free"
fi

if [[ -z "${CUDA_VISIBLE_DEVICES}" ]]; then
    CUDA_VISIBLE_DEVICES="0"
fi

mkdir -p "${OUTPUT_DIR}"

SKIP_RUN="0"
if [[ "${RESUME_EXISTING}" == "1" \
      && "${ONLY_INCOMPLETE_TASKS}" == "1" \
      && "${DATASET_LIMIT}" == "0" \
      && "${DATASET_OFFSET}" == "0" ]]; then
    FILTERED_TASKS="$(build_incomplete_tasks_csv "${TASKS}" "${OUTPUT_DIR}")"
    if [[ -n "${FILTERED_TASKS}" ]]; then
        TASKS="${FILTERED_TASKS}"
        log_info "filtered tasks for resume: ${TASKS}"
    else
        SKIP_RUN="1"
        log_info "all requested tasks already complete; skip generation stage"
    fi
fi

RUN_CMD=(
    python3 "${RUN_PRED_PY}"
    --model "${MODEL}"
    --dataset_name longbench
    --e
    --dataset_path "${DATASET_PATH}"
    --tasks "${TASKS}"
    --output_dir "${OUTPUT_DIR}"
    --max_seq_len "${MAX_SEQ_LEN}"
    --batch_size "${BATCH_SIZE}"
    --topk "${TOPK}"
    --sink "${SINK}"
    --recent "${RECENT}"
    --page_size "${PAGE_SIZE}"
    --cpu_layout "${CPU_LAYOUT}"
    --recall_impl "${RECALL_IMPL}"
    --corr "${CORR}"
    --thread_pool "${THREAD_POOL}"
    --n_recall_stream "${N_RECALL_STREAM}"
    --heartbeat-sec "${HEARTBEAT_SEC}"
)

if [[ "${SPEC_RET}" == "1" ]]; then
    RUN_CMD+=(--spec-ret)
fi
if [[ -n "${CONFIG_FILE}" ]]; then
    RUN_CMD+=(--config_file "${CONFIG_FILE}")
fi
if [[ -n "${CHUNK_PREFILL_SIZE}" ]]; then
    RUN_CMD+=(--chunk_prefill_size "${CHUNK_PREFILL_SIZE}")
fi
if [[ -n "${GPU_MEMORY_BUDGET_GB}" ]]; then
    RUN_CMD+=(--gpu_memory_budget_gb "${GPU_MEMORY_BUDGET_GB}")
fi
if [[ -n "${BUDGET}" ]]; then
    RUN_CMD+=(--budget "${BUDGET}")
fi
if [[ "${DATASET_LIMIT}" != "0" ]]; then
    RUN_CMD+=(--dataset_limit "${DATASET_LIMIT}")
fi
if [[ "${DATASET_OFFSET}" != "0" ]]; then
    RUN_CMD+=(--dataset_offset "${DATASET_OFFSET}")
fi
if [[ "${RESUME_EXISTING}" == "1" ]]; then
    RUN_CMD+=(--resume-existing)
fi

EVAL_CMD=(python3 "${EVAL_PY}" --model "${OUTPUT_DIR}")
if is_longbench_e_task_list "${TASKS}"; then
    EVAL_CMD+=(--e)
fi

log_info "output_dir=${OUTPUT_DIR}"
log_info "model=${MODEL} topk=${TOPK} sink=${SINK} recent=${RECENT}"
log_info "dataset_path=${DATASET_PATH} gpu=${CUDA_VISIBLE_DEVICES}"
if [[ -n "${CONFIG_FILE}" ]]; then
    log_info "config_file=${CONFIG_FILE}"
fi
log_info "resume_existing=${RESUME_EXISTING} only_incomplete_tasks=${ONLY_INCOMPLETE_TASKS}"
log_info "tasks=${TASKS}"

if [[ "${DRY_RUN}" == "1" ]]; then
    if [[ "${SKIP_RUN}" == "1" ]]; then
        echo "[DRY_RUN] skip generation stage (all tasks complete)"
    else
        echo "[DRY_RUN] ${RUN_CMD[*]}"
    fi
    echo "[DRY_RUN] ${EVAL_CMD[*]}"
    exit 0
fi

if [[ "${SKIP_RUN}" == "1" ]]; then
    log_info "skip generation because no pending tasks"
else
    PYTHONUNBUFFERED="${PYTHONUNBUFFERED}" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
        "${RUN_CMD[@]}" | tee -a "${OUTPUT_DIR}/run.log"
fi

if [[ "${SKIP_EVAL}" == "1" ]]; then
    log_info "skip eval because SKIP_EVAL=1"
    exit 0
fi

"${EVAL_CMD[@]}" | tee -a "${OUTPUT_DIR}/eval.log"

RESULT_JSON="${OUTPUT_DIR}/result.json"
[[ -f "${RESULT_JSON}" ]] || die "missing result json: ${RESULT_JSON}"

python3 "${SUMMARIZE_PY}" \
    "${RESULT_JSON}" \
    "${BASELINE_RESULT}" \
    "${MAX_AVG_DROP}" \
    "${MAX_SINGLE_DROP}"
