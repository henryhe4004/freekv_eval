#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

BASE_RUNNER="${BASE_RUNNER:-${SCRIPT_DIR}/test_longbench_accuracy.sh}"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MYTRANSFORMER_ACC_DIR="${MYTRANSFORMER_ACC_DIR:-/jhe/myTransformer/accuracy}"
EVAL_PY="${EVAL_PY:-${MYTRANSFORMER_ACC_DIR}/eval_longbench_infinitebench.py}"
SUMMARIZE_PY="${SUMMARIZE_PY:-${SCRIPT_DIR}/summarize_accuracy.py}"
FREEKV_SOURCE_DIR="${FREEKV_SOURCE_DIR:-${ROOT_DIR}/FreeKV/source}"
EXTRA_PYTHONPATH="${EXTRA_PYTHONPATH:-${MYTRANSFORMER_ACC_DIR}:${FREEKV_SOURCE_DIR}}"

[[ -x "${BASE_RUNNER}" ]] || { echo "[ERROR] missing executable runner: ${BASE_RUNNER}" >&2; exit 1; }
[[ -f "${EVAL_PY}" ]] || { echo "[ERROR] missing eval script: ${EVAL_PY}" >&2; exit 1; }
[[ -f "${SUMMARIZE_PY}" ]] || { echo "[ERROR] missing summarize script: ${SUMMARIZE_PY}" >&2; exit 1; }

DATASET_PATH="${DATASET_PATH:-/jhe/LongBench}"
if [[ ! -d "${DATASET_PATH}" && -d "/jhe/dataset/LongBench" ]]; then
    DATASET_PATH="/jhe/dataset/LongBench"
fi

resolve_multinews_jsonl() {
    local base="${1:-}"
    local -a candidates=(
        "${base}/data/multi_news_e.jsonl"
        "${base}/data/multi_news.jsonl"
        "${base}/multi_news_e.jsonl"
        "${base}/multi_news.jsonl"
    )
    local c
    for c in "${candidates[@]}"; do
        if [[ -f "${c}" ]]; then
            echo "${c}"
            return 0
        fi
    done
    echo "[ERROR] cannot find multi_news jsonl under DATASET_PATH=${base}" >&2
    exit 1
}

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
N_WAY="${N_WAY:-}"
DRY_RUN="${DRY_RUN:-0}"

MODEL="${MODEL:-qwen-2.5-chat-14b}"
MODEL_TAG="${MODEL_TAG:-${MODEL##*/}}"
TOPK="${TOPK:-0.10}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/preds_nway}"
WORKER_ROOT="${OUTPUT_ROOT}/workers"
RUN_TAG_BASE="${RUN_TAG_BASE:-${MODEL_TAG}-longbench-multinews-top${TOPK}-nway}"
FINAL_OUTPUT_DIR="${OUTPUT_ROOT}/freekv/${RUN_TAG_BASE}"

BASELINE_RESULT="${BASELINE_RESULT:-}"
MAX_AVG_DROP="${MAX_AVG_DROP:-3.0}"
MAX_SINGLE_DROP="${MAX_SINGLE_DROP:-8.0}"

SOURCE_JSONL="$(resolve_multinews_jsonl "${DATASET_PATH}")"
TOTAL_ROWS="$(wc -l < "${SOURCE_JSONL}")"
if (( TOTAL_ROWS <= 0 )); then
    echo "[ERROR] empty dataset file: ${SOURCE_JSONL}" >&2
    exit 1
fi

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
GPU_COUNT="${#GPUS[@]}"
if (( GPU_COUNT <= 0 )); then
    echo "[ERROR] no GPUs parsed from CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
    exit 1
fi

if [[ -z "${N_WAY}" ]]; then
    N_WAY="${GPU_COUNT}"
fi
if ! [[ "${N_WAY}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] N_WAY must be a positive integer, got: ${N_WAY}" >&2
    exit 1
fi
if (( N_WAY > GPU_COUNT )); then
    echo "[ERROR] N_WAY=${N_WAY} exceeds visible GPU count=${GPU_COUNT}" >&2
    exit 1
fi
if (( N_WAY > TOTAL_ROWS )); then
    echo "[ERROR] N_WAY=${N_WAY} exceeds dataset rows=${TOTAL_ROWS}" >&2
    exit 1
fi

echo "[INFO] Start ${N_WAY}-way FreeKV MultiNews run"
echo "[INFO] source_jsonl=${SOURCE_JSONL} total_rows=${TOTAL_ROWS}"

declare -a SHARD_COUNTS=()
declare -a SHARD_OFFSETS=()

base="$(( TOTAL_ROWS / N_WAY ))"
extra="$(( TOTAL_ROWS % N_WAY ))"
offset=0
for ((i=0; i<N_WAY; i++)); do
    sz="${base}"
    if (( i < extra )); then
        sz="$(( sz + 1 ))"
    fi
    SHARD_COUNTS+=("${sz}")
    SHARD_OFFSETS+=("${offset}")
    offset="$(( offset + sz ))"
done

echo -n "[INFO] shard layout:"
for ((i=0; i<N_WAY; i++)); do
    echo -n " ${i}:${SHARD_OFFSETS[$i]}+${SHARD_COUNTS[$i]}"
done
echo

declare -a PIDS=()
declare -a WORKER_PRED_FILES=()

for ((i=0; i<N_WAY; i++)); do
    gpu="${GPUS[$i]}"
    shard_offset="${SHARD_OFFSETS[$i]}"
    shard_count="${SHARD_COUNTS[$i]}"
    worker_tag="${RUN_TAG_BASE}-w$(printf "%02d" "${i}")"
    worker_log="${WORKER_ROOT}/${worker_tag}.log"
    worker_out_dir="${WORKER_ROOT}/freekv/${worker_tag}"
    worker_pred_file="${worker_out_dir}/multi_news_e.jsonl"
    WORKER_PRED_FILES+=("${worker_pred_file}")

    mkdir -p "${WORKER_ROOT}"

    echo "[INFO] worker=${i} gpu=${gpu} offset=${shard_offset} limit=${shard_count} output=${worker_out_dir}"

    if [[ "${DRY_RUN}" == "1" ]]; then
        AUTO_SELECT_GPUS=0 \
        CUDA_VISIBLE_DEVICES="${gpu}" \
        PYTHONPATH="${EXTRA_PYTHONPATH}:${PYTHONPATH:-}" \
        MODEL="${MODEL}" \
        MODEL_TAG="${MODEL_TAG}" \
        DATASET_PATH="${DATASET_PATH}" \
        TASKS="multi_news_e" \
        OUTPUT_ROOT="${WORKER_ROOT}" \
        RUN_TAG="${worker_tag}" \
        DATASET_OFFSET="${shard_offset}" \
        DATASET_LIMIT="${shard_count}" \
        ONLY_INCOMPLETE_TASKS=0 \
        DRY_RUN=1 \
            "${BASE_RUNNER}"
    else
        (
            AUTO_SELECT_GPUS=0 \
            CUDA_VISIBLE_DEVICES="${gpu}" \
            PYTHONPATH="${EXTRA_PYTHONPATH}:${PYTHONPATH:-}" \
            MODEL="${MODEL}" \
            MODEL_TAG="${MODEL_TAG}" \
            DATASET_PATH="${DATASET_PATH}" \
            TASKS="multi_news_e" \
            OUTPUT_ROOT="${WORKER_ROOT}" \
            RUN_TAG="${worker_tag}" \
            DATASET_OFFSET="${shard_offset}" \
            DATASET_LIMIT="${shard_count}" \
            ONLY_INCOMPLETE_TASKS=0 \
            DRY_RUN=0 \
                "${BASE_RUNNER}" > "${worker_log}" 2>&1
        ) &
        PIDS+=("$!")
    fi
done

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN] would merge into ${FINAL_OUTPUT_DIR}/multi_news_e.jsonl"
    echo "[DRY_RUN] would run: python3 ${EVAL_PY} --model ${FINAL_OUTPUT_DIR} --e"
    echo "[DRY_RUN] would run summarize against ${FINAL_OUTPUT_DIR}/result.json"
    exit 0
fi

FAIL=0
for pid in "${PIDS[@]}"; do
    if ! wait "${pid}"; then
        FAIL=1
    fi
done
if (( FAIL != 0 )); then
    echo "[ERROR] one or more workers failed; check logs under ${WORKER_ROOT}/*.log" >&2
    exit 1
fi

mkdir -p "${FINAL_OUTPUT_DIR}"
MERGED_JSONL="${FINAL_OUTPUT_DIR}/multi_news_e.jsonl"
: > "${MERGED_JSONL}"
for f in "${WORKER_PRED_FILES[@]}"; do
    [[ -f "${f}" ]] || { echo "[ERROR] missing worker prediction: ${f}" >&2; exit 1; }
    cat "${f}" >> "${MERGED_JSONL}"
done

python3 "${EVAL_PY}" --model "${FINAL_OUTPUT_DIR}" --e | tee -a "${FINAL_OUTPUT_DIR}/eval.log"
RESULT_JSON="${FINAL_OUTPUT_DIR}/result.json"
[[ -f "${RESULT_JSON}" ]] || { echo "[ERROR] missing merged result json: ${RESULT_JSON}" >&2; exit 1; }

python3 "${SUMMARIZE_PY}" \
    "${RESULT_JSON}" \
    "${BASELINE_RESULT}" \
    "${MAX_AVG_DROP}" \
    "${MAX_SINGLE_DROP}"

echo "[DONE] ${N_WAY}-way FreeKV MultiNews run finished. result=${RESULT_JSON}"
