#!/usr/bin/env bash

set -euo pipefail

ROOT="${ROOT:-/jhe/FreeKV/accuracy/preds_shards}"
SHARD1_PID="${SHARD1_PID:-1051657}"
SHARD3_PID="${SHARD3_PID:-1051669}"
MODEL="${MODEL:-qwen-2.5-chat-14b}"
CONFIG_FILE="${CONFIG_FILE:-/jhe/myTransformer/config/hata_offloading/Qwen2.5-14B-Instruct-1M-64K.yaml}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-65536}"
GOV_TOTAL="${GOV_TOTAL:-300}"
MULTI_TOTAL="${MULTI_TOTAL:-294}"

BASE_OUT="${ROOT}/shard3/freekv/qwen-2.5-chat-14b-longbench-top0.10"
GOV_FILE="${BASE_OUT}/gov_report_e.jsonl"
MULTI_FILE="${BASE_OUT}/multi_news_e.jsonl"

while kill -0 "${SHARD1_PID}" 2>/dev/null; do
    sleep 30
done

gov_done=0
multi_done=0

if [[ -f "${GOV_FILE}" ]]; then
    gov_done="$(wc -l < "${GOV_FILE}")"
fi
if [[ -f "${MULTI_FILE}" ]]; then
    multi_done="$(wc -l < "${MULTI_FILE}")"
fi

echo "triggered_at=$(date -u +%Y-%m-%dT%H:%M:%SZ) gov_done=${gov_done} multi_done=${multi_done}"

kill "${SHARD3_PID}" 2>/dev/null || true
sleep 5

if [[ "${gov_done}" -lt "${GOV_TOTAL}" ]]; then
    CUDA_VISIBLE_DEVICES=3 \
    MODEL="${MODEL}" \
    CONFIG_FILE="${CONFIG_FILE}" \
    TASKS=gov_report_e \
    DATASET_OFFSET="${gov_done}" \
    MAX_SEQ_LEN="${MAX_SEQ_LEN}" \
    OUTPUT_ROOT="${ROOT}/shard3_gov_tail" \
    /jhe/FreeKV/accuracy/test_longbench_accuracy.sh \
        > "${ROOT}/shard3_gov_tail.launch.log" 2>&1 &
    echo "started gov tail on gpu3 with offset ${gov_done}"
fi

if [[ "${multi_done}" -lt "${MULTI_TOTAL}" ]]; then
    CUDA_VISIBLE_DEVICES=1 \
    MODEL="${MODEL}" \
    CONFIG_FILE="${CONFIG_FILE}" \
    TASKS=multi_news_e \
    DATASET_OFFSET="${multi_done}" \
    MAX_SEQ_LEN="${MAX_SEQ_LEN}" \
    OUTPUT_ROOT="${ROOT}/shard3_multi" \
    /jhe/FreeKV/accuracy/test_longbench_accuracy.sh \
        > "${ROOT}/shard3_multi.launch.log" 2>&1 &
    echo "started multi tail on gpu1 with offset ${multi_done}"
fi
