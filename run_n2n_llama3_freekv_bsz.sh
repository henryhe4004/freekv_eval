#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SCRIPT="${BASE_SCRIPT:-${SCRIPT_DIR}/run_n2n_llama3_freekv_seqlen.sh}"

SEQ_LIST_FIXED="${SEQ_LIST_FIXED:-8}"
BSZ_LIST="${BSZ_LIST:-1 2 4 8 16 32 64}"
#数据集
DATA_ROOT="${DATA_ROOT:-/jhe/freekv_eval/ruler}"
RULER_TASK="${RULER_TASK:-niah_single_1}"

if [[ ! -f "${BASE_SCRIPT}" ]]; then
  echo "[ERR] base script not found: ${BASE_SCRIPT}" >&2
  exit 1
fi

BSZ_LIST="${BSZ_LIST//,/ }"

for bsz in ${BSZ_LIST}; do
  echo "[BSZ-SWEEP][LLAMA] seq=${SEQ_LIST_FIXED}K bsz=${bsz} task=${RULER_TASK}"
  SEQ_LIST="${SEQ_LIST_FIXED}" \
  BSZ="${bsz}" \
  DATA_ROOT="${DATA_ROOT}" \
  RULER_TASK="${RULER_TASK}" \
  bash "${BASE_SCRIPT}"
done

echo "[DONE][LLAMA] bsz sweep finished: ${BSZ_LIST}"
