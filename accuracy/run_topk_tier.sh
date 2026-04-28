#!/usr/bin/env bash

set -euo pipefail

PHASE="${PHASE:-}"
TOPK="${TOPK:-}"
GPU="${GPU:-0}"
ROOT_DIR="${ROOT_DIR:-/jhe/FreeKV/accuracy/sweeps/qwen2.5-14b-topk-sweep-20260403}"

MODEL="${MODEL:-qwen-2.5-chat-14b}"
MODEL_PATH="${MODEL_PATH:-/jhe/Qwen2.5-14B-Instruct-1M}"

ACC_CONFIG="${ACC_CONFIG:-/jhe/myTransformer/config/hata_offloading/Qwen2.5-14B-Instruct-1M-64K.yaml}"
SPEED_CONFIG="${SPEED_CONFIG:-/jhe/myTransformer/config/hata_offloading/Qwen2.5-14B-Instruct-1M-32K.yaml}"
LONG_DATASET_PATH="${LONG_DATASET_PATH:-/jhe/LongBench}"
SPEED_DATA="${SPEED_DATA:-/jhe/sglang/test/litecache/speedup/data/RULER-Qwen2.5-14B-Instruct-1M-32K.jsonl}"

NUM_DECODE_STEPS="${NUM_DECODE_STEPS:-50}"
WARMUP="${WARMUP:-1}"
EPOCH="${EPOCH:-1}"
MAX_SEQ_LEN_SPEED="${MAX_SEQ_LEN_SPEED:-32000}"
MAX_SEQ_LEN_ACC="${MAX_SEQ_LEN_ACC:-65536}"

SINK="${SINK:-4}"
RECENT="${RECENT:-64}"
PAGE_SIZE="${PAGE_SIZE:-32}"
CPU_LAYOUT="${CPU_LAYOUT:-HND}"
RECALL_IMPL="${RECALL_IMPL:-cuda_cpy}"
THREAD_POOL="${THREAD_POOL:-16}"
N_RECALL_STREAM="${N_RECALL_STREAM:-2}"
SPEC_RET="${SPEC_RET:-1}"

LITECACHE_MEM_FRACTION_STATIC="${LITECACHE_MEM_FRACTION_STATIC:-0.92}"
LITECACHE_MAX_RUNNING_REQUESTS="${LITECACHE_MAX_RUNNING_REQUESTS:-1}"

die() {
    echo "[ERROR] $*" >&2
    exit 1
}

[[ -n "${PHASE}" ]] || die "PHASE is required: freekv-speed | freekv-accuracy | litecache-speed"

format_topk_tag() {
    local value="$1"
    printf "%s" "${value}" | tr '.' 'p'
}

TOPK_TAG=""
if [[ -n "${TOPK}" ]]; then
    TOPK_TAG="topk$(format_topk_tag "${TOPK}")"
fi

mkdir -p "${ROOT_DIR}/logs" "${ROOT_DIR}/speed" "${ROOT_DIR}/accuracy"

case "${PHASE}" in
    freekv-speed)
        [[ -n "${TOPK}" ]] || die "TOPK is required for freekv-speed"
        LOG_PATH="${ROOT_DIR}/logs/freekv_speed_${TOPK_TAG}.log"
        RESULT_JSON="${ROOT_DIR}/speed/freekv_${TOPK_TAG}.json"
        CUDA_VISIBLE_DEVICES="${GPU}" \
        python3 /jhe/FreeKV/source/n2n_freekv.py \
            --model "${MODEL}" \
            --config_file "${SPEED_CONFIG}" \
            --data "${SPEED_DATA}" \
            --num_decode_steps "${NUM_DECODE_STEPS}" \
            --warmup "${WARMUP}" \
            --epoch "${EPOCH}" \
            --method freekv \
            --topk "${TOPK}" \
            --batch_size 1 \
            --max_seq_len "${MAX_SEQ_LEN_SPEED}" \
            --page_size "${PAGE_SIZE}" \
            --cpu_layout "${CPU_LAYOUT}" \
            --recall_impl "${RECALL_IMPL}" \
            --thread_pool "${THREAD_POOL}" \
            --n_recall_stream "${N_RECALL_STREAM}" \
            --drop_first_decode_steps 10 \
            --record-transfer-stats \
            --result-json "${RESULT_JSON}" \
            $( [[ "${SPEC_RET}" == "1" ]] && printf '%s' "--spec_ret" ) \
            | tee "${LOG_PATH}"
        ;;
    freekv-accuracy)
        [[ -n "${TOPK}" ]] || die "TOPK is required for freekv-accuracy"
        OUT_ROOT="${ROOT_DIR}/accuracy/${TOPK_TAG}"
        LOG_PATH="${ROOT_DIR}/logs/freekv_accuracy_${TOPK_TAG}.log"
        CUDA_VISIBLE_DEVICES="${GPU}" \
        MODEL="${MODEL}" \
        TOPK="${TOPK}" \
        CONFIG_FILE="${ACC_CONFIG}" \
        MAX_SEQ_LEN="${MAX_SEQ_LEN_ACC}" \
        OUTPUT_ROOT="${OUT_ROOT}" \
        DATASET_PATH="${LONG_DATASET_PATH}" \
        SINK="${SINK}" \
        RECENT="${RECENT}" \
        PAGE_SIZE="${PAGE_SIZE}" \
        CPU_LAYOUT="${CPU_LAYOUT}" \
        RECALL_IMPL="${RECALL_IMPL}" \
        THREAD_POOL="${THREAD_POOL}" \
        N_RECALL_STREAM="${N_RECALL_STREAM}" \
        SPEC_RET="${SPEC_RET}" \
        /jhe/FreeKV/accuracy/test_longbench_accuracy.sh \
            | tee "${LOG_PATH}"
        ;;
    litecache-speed)
        LOG_PATH="${ROOT_DIR}/logs/litecache_speed_topk0p10.log"
        RESULT_JSON="${ROOT_DIR}/speed/litecache_topk0p10.json"
        python3 /jhe/sglang/test/litecache/speedup/n2n_offloading.py \
            --cuda-visible-devices "${GPU}" \
            --model "${MODEL_PATH}" \
            --config_file "${SPEED_CONFIG}" \
            --data "${SPEED_DATA}" \
            --num_decode_steps "${NUM_DECODE_STEPS}" \
            --warmup "${WARMUP}" \
            --epoch "${EPOCH}" \
            --method offloading \
            --topk 0.10 \
            --batch_size 1 \
            --max_seq_len "${MAX_SEQ_LEN_SPEED}" \
            --max-running-requests "${LITECACHE_MAX_RUNNING_REQUESTS}" \
            --mem-fraction-static "${LITECACHE_MEM_FRACTION_STATIC}" \
            --sglang-log-level warning \
            --disable-sglang-batch-log \
            --disable-cuda-graph \
            --litecache-enable-cuda-graph \
            --record-transfer-stats \
            --result-json "${RESULT_JSON}" \
            | tee "${LOG_PATH}"
        ;;
    *)
        die "Unsupported PHASE=${PHASE}"
        ;;
esac
