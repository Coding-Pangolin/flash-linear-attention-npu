#!/usr/bin/env bash
set -Eeo pipefail

# Unified ATK verification runner for flash_kda_cp_fwd (ABI v6, 23-Key, Native GVA).
# Zero legacy scheduling env vars; explicit session arguments only; awk-based cleanup.
#
# Scopes:
#   mss          : 23/23 TilingKeys [0..22] MSS CPU dual-benchmark + FLA_NPU_KCP_TRACE_KEY=1 proof
#   double_bm    : Full frozen accuracy matrix CPU dual-benchmark (5.0 / 1.5 / 1.5 + det==0)
#   gpu_pack     : 10-case GPU Triton + FP64 reference double-benchmark
#   negative     : Deprecated modes {1,3,4} & illegal GVA rejection + zero cluster poisoning
#   hbm_stress   : 80-round dynamic-bounds / GVA / protocol-switch HBM leak & stability stress
#   perf_sweep   : Full 23-Key 63-case boundary perf sweep + automated R1-R5 anomaly grading
#   atk_mss      : Official ATK CLI over atk_flash_kda_cp_fwd_mss.json (when atk CLI is installed)
#   atk_accuracy : Official ATK CLI over atk_flash_kda_cp_fwd.json (when atk CLI is installed)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BUILD_DIR="${INST:-}"
CARDS="0,1,2,3"
CARDS_EXPLICIT="0"
SCOPE="mss"
CASE_START=""
CASE_END=""
CASE_NAME=""
JSONL=""
JSON_OUT=""
MD_OUT=""
ITERS=""
STANDARD="cv_fused_double_benchmark"
GPU_PACK="${GPU_PACK:-${SCRIPT_DIR}/golden_pack/kda_cp_gpu_ref_compact.pt}"
TRACE_KEY="1"
ROUNDS="80"
RESUME="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --cards) CARDS="$2"; CARDS_EXPLICIT="1"; shift 2 ;;
    --scope) SCOPE="$2"; shift 2 ;;
    --start) CASE_START="$2"; shift 2 ;;
    --end) CASE_END="$2"; shift 2 ;;
    --case) CASE_NAME="$2"; shift 2 ;;
    --jsonl) JSONL="$2"; shift 2 ;;
    --json-out) JSON_OUT="$2"; shift 2 ;;
    --md-out) MD_OUT="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --standard) STANDARD="$2"; shift 2 ;;
    --gpu-pack) GPU_PACK="$2"; shift 2 ;;
    --trace-key) TRACE_KEY="$2"; shift 2 ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    --resume) RESUME="1"; shift 1 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ "${SCOPE}" == "perf_sweep" && "${CARDS_EXPLICIT}" == "0" ]]; then
  CARDS="0,1,2,3,4,5,6,7"
fi

# Source standard Ascend CANN environment scripts if present.
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true
if [[ -f /usr/local/Ascend/cann-9.3.0/set_env.sh ]]; then
  source /usr/local/Ascend/cann-9.3.0/set_env.sh
fi

export TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "${TMPDIR}"

# Explicit session arguments only; FLA_NPU_KCP_TRACE_KEY is the sole KCP runtime env var.
if [[ -n "${BUILD_DIR}" ]]; then
  if [[ ! -d "${BUILD_DIR}" ]]; then
    echo "Build/install directory not found: ${BUILD_DIR}" >&2
    exit 1
  fi
  export LD_LIBRARY_PATH="${BUILD_DIR}/fla_npu:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="${BUILD_DIR}:${PYTHONPATH:-}"
  export ASCEND_CUSTOM_OPP_PATH="${BUILD_DIR}/fla_npu/opp/vendors/fla_npu_transformer"
  export FLA_NPU_OP_API_LIBS="${BUILD_DIR}/fla_npu/opp/vendors/fla_npu_transformer/op_api/lib/libcust_opapi.so"
fi
if [[ -n "${SHMEM_ROOT:-}" ]]; then
  export LD_LIBRARY_PATH="${SHMEM_ROOT}/kcp-build/lib:${SHMEM_ROOT}/lib:${LD_LIBRARY_PATH:-}"
fi
if [[ -n "${GLOO_SOCKET_IFNAME:-}" ]]; then
  export GLOO_SOCKET_IFNAME
fi

export KCP_ATK_CARDS="${CARDS}"
export KCP_ATK_OWNER_PID="$$"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export ASCEND_RT_VISIBLE_DEVICES="${CARDS}"

cleanup_pool() {
  local pids
  pids="$(ps -eo pid=,args= | awk -v owner="${KCP_ATK_OWNER_PID}" '/npu_pool_worker\.py/ && $0 ~ ("--owner-pid " owner "($| )") {print $1}')"
  if [[ -n "${pids}" ]]; then
    kill ${pids} 2>/dev/null || true
    sleep 1
    pids="$(ps -eo pid=,args= | awk -v owner="${KCP_ATK_OWNER_PID}" '/npu_pool_worker\.py/ && $0 ~ ("--owner-pid " owner "($| )") {print $1}')"
    [[ -n "${pids}" ]] && kill -9 ${pids} 2>/dev/null || true
  fi
}
trap cleanup_pool EXIT

IFS=',' read -r -a CARD_ARR <<< "${CARDS}"
FIRST_CARD="${CARD_ARR[0]}"
OUT_ROOT="${SCRIPT_DIR}/atk_output/${SCOPE}"
mkdir -p "${OUT_ROOT}"

[[ -z "${JSONL}" || "${JSONL}" == /* ]] || JSONL="${PWD}/${JSONL}"
[[ -z "${JSON_OUT}" || "${JSON_OUT}" == /* ]] || JSON_OUT="${PWD}/${JSON_OUT}"
[[ -z "${MD_OUT}" || "${MD_OUT}" == /* ]] || MD_OUT="${PWD}/${MD_OUT}"
cd "${SCRIPT_DIR}"
python3 gen_flash_kda_cp_fwd.py --standard "${STANDARD}"

if [[ "${SCOPE}" == "perf_sweep" ]]; then
  P_ARG=(--cases ./atk_flash_kda_cp_fwd_perf_sweep.json --cards "${CARDS}" --build-dir "${BUILD_DIR}")
  [[ -n "${CASE_START}" ]] && P_ARG+=(--start "${CASE_START}")
  [[ -n "${CASE_END}" ]] && P_ARG+=(--end "${CASE_END}")
  [[ -n "${CASE_NAME}" ]] && P_ARG+=(--case "${CASE_NAME}")
  [[ -n "${JSONL}" ]] && P_ARG+=(--jsonl "${JSONL}")
  [[ -n "${JSON_OUT}" ]] && P_ARG+=(--json-out "${JSON_OUT}")
  [[ -n "${MD_OUT}" ]] && P_ARG+=(--md-out "${MD_OUT}")
  [[ -n "${ITERS}" ]] && P_ARG+=(--iters "${ITERS}")
  [[ "${RESUME}" == "1" ]] && P_ARG+=(--resume)
  echo "=== Running 63-case 23-Key perf_sweep on cards ${CARDS} (build=${BUILD_DIR:-env}) ==="
  python3 verify_atk_perf_sweep.py "${P_ARG[@]}"
  exit $?
fi

if [[ "${SCOPE}" == "gpu_pack" ]]; then
  if [[ ! -f "${GPU_PACK}" ]]; then
    echo "GPU pack not found: ${GPU_PACK}" >&2
    exit 1
  fi
  echo "=== Running 10-case GPU Triton + FP64 pack double-benchmark on cards ${CARD_ARR[*]} ==="
  torchrun --nproc_per_node="${#CARD_ARR[@]}" --master_port=29631 \
    verify_gpu_pack_on_npu.py --pack "${GPU_PACK}" --cards "${CARD_ARR[@]}"
  exit 0
fi

if [[ "${SCOPE}" == "mss" || "${SCOPE}" == "double_bm" ]]; then
  SUITE_JSON="./atk_flash_kda_cp_fwd_mss.json"
  [[ "${SCOPE}" == "double_bm" ]] && SUITE_JSON="./atk_flash_kda_cp_fwd.json"
  S_ARG=()
  [[ -n "${CASE_START}" ]] && S_ARG+=(--start "${CASE_START}")
  [[ -n "${CASE_END}" ]] && S_ARG+=(--end "${CASE_END}")
  [[ -n "${CASE_NAME}" ]] && S_ARG+=(--case "${CASE_NAME}")
  [[ -n "${JSONL}" ]] && S_ARG+=(--jsonl "${JSONL}")
  [[ "${TRACE_KEY}" == "1" ]] && S_ARG+=(--trace-key)
  [[ "${RESUME}" == "1" ]] && S_ARG+=(--resume)
  echo "=== Running CPU dual-benchmark (${SCOPE}: ${SUITE_JSON}) on cards ${CARDS} ==="
  python3 verify_atk_double_benchmark.py --cases "${SUITE_JSON}" --cards "${CARDS}" "${S_ARG[@]}"
  exit 0
fi

if [[ "${SCOPE}" == "negative" ]]; then
  N_ARG=()
  [[ -n "${JSONL}" ]] && N_ARG+=(--jsonl "${JSONL}")
  echo "=== Running negative rejection & zero-cluster-poisoning suite on cards ${CARDS} ==="
  torchrun --nproc_per_node="${#CARD_ARR[@]}" --master_port=29641 \
    verify_negative_rejection.py "${N_ARG[@]}"
  exit 0
fi

if [[ "${SCOPE}" == "hbm_stress" ]]; then
  H_ARG=(--rounds "${ROUNDS}")
  [[ -n "${JSONL}" ]] && H_ARG+=(--jsonl "${JSONL}")
  echo "=== Running ${ROUNDS}-round HBM leak & stability stress on cards ${CARDS} ==="
  torchrun --nproc_per_node="${#CARD_ARR[@]}" --master_port=29651 \
    verify_hbm_leak_stress.py "${H_ARG[@]}"
  exit 0
fi

if ! command -v atk >/dev/null 2>&1; then
  echo "Official 'atk' CLI not installed in current environment." >&2
  exit 127
fi

RANGE_ARGS=()
[[ -n "${CASE_START}" ]] && RANGE_ARGS+=(-s "${CASE_START}")
[[ -n "${CASE_END}" ]] && RANGE_ARGS+=(-e "${CASE_END}")

COMPARE_FLAGS=()
if [[ "${STANDARD}" == "cv_fused_double_benchmark" ]]; then
  COMPARE_FLAGS=(--is_compare true)
fi

if [[ "${SCOPE}" == "atk_accuracy" || "${SCOPE}" == "accuracy" ]]; then
  atk node --name npu_dut --backend npu --devices "${FIRST_CARD}" --output_path "${OUT_ROOT}" \
    node --name cpu_golden --backend cpu "${COMPARE_FLAGS[@]}" --output_path "${OUT_ROOT}" \
    task -c ./atk_flash_kda_cp_fwd.json --task accuracy --bm_device cpu \
         -p ./executor_flash_kda_cp_fwd.py -mt 1 -to 3600 "${RANGE_ARGS[@]}"
elif [[ "${SCOPE}" == "atk_mss" ]]; then
  atk node --name npu_dut --backend npu --devices "${FIRST_CARD}" --output_path "${OUT_ROOT}" \
    node --name cpu_golden --backend cpu "${COMPARE_FLAGS[@]}" --output_path "${OUT_ROOT}" \
    task -c ./atk_flash_kda_cp_fwd_mss.json --task accuracy --bm_device cpu \
         -p ./executor_flash_kda_cp_fwd.py -mt 1 -to 1800 "${RANGE_ARGS[@]}"
else
  echo "Unsupported scope: ${SCOPE}" >&2
  exit 2
fi
