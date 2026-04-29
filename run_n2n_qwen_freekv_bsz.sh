#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_SCRIPT="${BASE_SCRIPT:-${SCRIPT_DIR}/run_n2n_qwen_freekv_seqlen.sh}"
#  
SEQ_LIST_FIXED="${SEQ_LIST_FIXED:-8}"
BSZ_LIST="${BSZ_LIST:-1 2 4 8 16 32 64}"
#数据集
DATA_ROOT="${DATA_ROOT:-/jhe/freekv_eval/ruler}"
RULER_TASK="${RULER_TASK:-niah_single_1}"
CUDA_DEVICE="${CUDA_DEVICE:-}"
CPUSET="${CPUSET:-}"
MONITOR_CPUSET="${MONITOR_CPUSET:-}"

if [[ ! -f "${BASE_SCRIPT}" ]]; then
  echo "[ERR] base script not found: ${BASE_SCRIPT}" >&2
  exit 1
fi

detect_cpuset_from_gpu() {
  local gpu_id="$1"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 1
  fi
  nvidia-smi topo -m 2>/dev/null | awk -v g="GPU${gpu_id}" '
    $1 == g {
      # Row format tail is usually: CPU_AFFINITY NUMA_AFFINITY GPU_NUMA_ID
      # CPU affinity is the third field from the end.
      print $(NF-2)
      exit
    }
  '
}

if [[ -z "${CPUSET}" ]]; then
  auto_cpuset="$(detect_cpuset_from_gpu "${CUDA_DEVICE}" || true)"
  if [[ -n "${auto_cpuset}" ]]; then
    CPUSET="${auto_cpuset}"
  fi
fi
if [[ -z "${MONITOR_CPUSET}" ]]; then
  MONITOR_CPUSET="${CPUSET}"
fi

BSZ_LIST="${BSZ_LIST//,/ }"
echo "[BSZ-SWEEP][QWEN] CUDA_DEVICE=${CUDA_DEVICE} CPUSET=${CPUSET:-<none>} MONITOR_CPUSET=${MONITOR_CPUSET:-<none>} seq=${SEQ_LIST_FIXED}K"

for bsz in ${BSZ_LIST}; do
  echo "[BSZ-SWEEP][QWEN] seq=${SEQ_LIST_FIXED}K bsz=${bsz} task=${RULER_TASK}"
  SEQ_LIST="${SEQ_LIST_FIXED}" \
  BSZ="${bsz}" \
  DATA_ROOT="${DATA_ROOT}" \
  RULER_TASK="${RULER_TASK}" \
  CUDA_DEVICE="${CUDA_DEVICE}" \
  CPUSET="${CPUSET}" \
  MONITOR_CPUSET="${MONITOR_CPUSET}" \
  bash "${BASE_SCRIPT}"
done

echo "[DONE][QWEN] bsz sweep finished: ${BSZ_LIST}"
