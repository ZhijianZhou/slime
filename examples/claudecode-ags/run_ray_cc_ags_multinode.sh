#!/bin/bash
# =============================================================================
# claudecode-ags x slime multinode Ray launcher for Kubeflow PyTorchJob.
#
# Run the same command in every pod. PyTorchJob injects RANK/WORLD_SIZE and
# MASTER_ADDR; rank 0 starts the Ray head and submits training, other ranks join
# as Ray workers and heartbeat until the head exits.
# =============================================================================
set -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLIME_ROOT="${SLIME_ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/Reasearch/Youtu-Training/Merge/slime}"
cd "${SLIME_ROOT}"

MASTER_PORT="${MASTER_PORT:-6379}"
SUBMIT_PORT="${SUBMIT_PORT:-8265}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NODE_RANK="${RANK:-0}"
CC_PROJECT="${CC_PROJECT:-cc-ags}"
CC_EXPERIMENT="${CC_EXPERIMENT:-${EXP_TAG:-claudecode_ags_4nodes}}"
LOG_DIR="${LOG_DIR:-/mnt/fsx-c/youtu-agent/zhijianzhou/checkpoints/${CC_PROJECT}/${CC_EXPERIMENT}}"
mkdir -p "${LOG_DIR}/launcher_logs"
exec > >(tee -a "${LOG_DIR}/launcher_logs/rank_${NODE_RANK}_launcher.log") 2>&1

if [[ -z "${NNODES:-}" ]]; then
    if [[ -n "${WORLD_SIZE:-}" && "${GPUS_PER_NODE}" -gt 0 && $(( WORLD_SIZE % GPUS_PER_NODE )) -eq 0 ]]; then
        NNODES=$(( WORLD_SIZE / GPUS_PER_NODE ))
    else
        NNODES=4
    fi
fi

echo "=== claudecode-ags Ray launcher: RANK=${NODE_RANK} NNODES=${NNODES} GPUS_PER_NODE=${GPUS_PER_NODE} ==="
hostname -I || true

ray stop --force 2>/dev/null || true
pkill -9 -f sglang 2>/dev/null || true
sleep 2

if [[ "${SLIME_SKIP_AWS_EFA_FIX:-0}" != "1" ]]; then
    source /etc/profile.d/efa.sh 2>/dev/null || true
    source /etc/profile.d/zippy_efa.sh 2>/dev/null || true
    for stale in \
        /usr/local/lib/python3.10/dist-packages/tilearn/llm/nccl_plugins/libnccl-net.so \
        /usr/local/lib/python3.12/dist-packages/tilearn/llm/nccl_plugins/libnccl-net.so \
        /usr/local/lib/libnccl-net.so \
        /usr/local/lib/libnccl-net.so.1 \
        /usr/local/lib/libnccl-net.so.1.0.4 ; do
        if [[ -f "${stale}" && ! -f "${stale}.slimebak" ]]; then
            mv "${stale}" "${stale}.slimebak" 2>/dev/null && echo "[aws-efa-fix] moved ${stale}"
        fi
    done
    ldconfig 2>/dev/null || true
	unset NCCL_MAX_NCHANNELS NCCL_MIN_NCHANNELS NCCL_WORK_FIFO_DEPTH \
          NCCL_CROSS_NIC NCCL_ALGO NCCL_NVLS_ENABLE \
          NCCL_NET_GDR_LEVEL NCCL_PROTO FI_EFA_DEF_AV_SIZE 2>/dev/null || true
    P5EN_EFA_ENV_FILE="${P5EN_EFA_ENV_FILE:-${HERE}/p5en_efa.env}"
    if [[ -f "${P5EN_EFA_ENV_FILE}" ]]; then
        set -a
        # shellcheck disable=SC1090
        source "${P5EN_EFA_ENV_FILE}"
        set +a
    else
        export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-ofi}"
        export FI_PROVIDER="${FI_PROVIDER:-efa}"
        export FI_EFA_USE_DEVICE_RDMA="${FI_EFA_USE_DEVICE_RDMA:-1}"
        export FI_EFA_FORK_SAFE="${FI_EFA_FORK_SAFE:-1}"
        export MOONCAKE_PROTOCOL="${MOONCAKE_PROTOCOL:-efa}"
        export SLIME_SGLANG_FLUSH_CACHE_RETRIES="${SLIME_SGLANG_FLUSH_CACHE_RETRIES:-180}"
    fi
	unset PYTORCH_CUDA_ALLOC_CONF
	export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-^docker,lo,veth}"
	export LD_LIBRARY_PATH="/opt/amazon/openmpi/lib:/opt/nccl/build/lib:/opt/amazon/efa/lib:/opt/amazon/ofi-nccl/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:/usr/local/lib:/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
fi

stage_model_to_nvme() {
    local fsx_hf="${STAGE_HF_SRC:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model/Qwen/${STAGE_MODEL_NAME:-Qwen3.5-35B-A3B}}"
    local fsx_dist="${STAGE_DIST_SRC:-/mnt/fsx-c/youtu-agent/zhijianzhou/Model_Megatron/Qwen/${STAGE_DIST_NAME:-Qwen3.5-35B-A3B}}"
    local nvme_hf="${STAGE_HF_DST:-/opt/dlami/nvme/preload/Model/Qwen/${STAGE_MODEL_NAME:-Qwen3.5-35B-A3B}}"
    local nvme_dist="${STAGE_DIST_DST:-/opt/dlami/nvme/preload/Model_Megatron/Qwen/${STAGE_DIST_NAME:-Qwen3.5-35B-A3B}}"

    mkdir -p "$(dirname "${nvme_hf}")" "$(dirname "${nvme_dist}")" 2>/dev/null || true
    if [[ -f "${fsx_hf}/config.json" ]]; then
        echo "[nvme-stage] HF ${fsx_hf} -> ${nvme_hf}"
        mkdir -p "${nvme_hf}"
        rsync -a "${fsx_hf}/" "${nvme_hf}/" || echo "[nvme-stage] WARN: HF rsync failed"
    else
        echo "[nvme-stage] WARN: HF source missing: ${fsx_hf}"
    fi

    if [[ "${SLIME_STAGE_DIST_MODEL:-1}" == "0" ]]; then
        echo "[nvme-stage] skip torch_dist staging because SLIME_STAGE_DIST_MODEL=0"
    elif [[ -d "${fsx_dist}/release" ]]; then
        echo "[nvme-stage] torch_dist ${fsx_dist} -> ${nvme_dist}"
        mkdir -p "${nvme_dist}"
        rsync -a "${fsx_dist}/" "${nvme_dist}/" || echo "[nvme-stage] WARN: torch_dist rsync failed"
    else
        echo "[nvme-stage] WARN: torch_dist source missing: ${fsx_dist}"
    fi
}

if [[ "${SLIME_SKIP_NVME_STAGE:-0}" != "1" ]]; then
    stage_model_to_nvme
fi

install_swebench_editable() {
    if [[ "${SLIME_SKIP_SWEBENCH_INSTALL:-0}" == "1" ]]; then
        echo "[swebench-install] skip because SLIME_SKIP_SWEBENCH_INSTALL=1"
        return 0
    fi

    local swebench_root="${SWE_BENCH_ROOT:-/mnt/fsx-c/youtu-agent/zhijianzhou/sandbox/SWE-bench}"
    if [[ ! -d "${swebench_root}" ]]; then
        echo "[swebench-install] FATAL: missing SWE-bench repo: ${swebench_root}" >&2
        return 1
    fi

    echo "[swebench-install] installing editable SWE-bench from ${swebench_root}"
    cd "${swebench_root}"
    python3 -m pip install -e .
    cd "${SLIME_ROOT}"
}

install_swebench_editable || exit 1

export RAY_enable_open_telemetry=0
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
if [[ "${MASTER_ADDR}" != *.* ]]; then
    resolved_ip=$(getent hosts "${MASTER_ADDR}" | awk '{print $1; exit}')
    if [[ -n "${resolved_ip}" ]]; then
        echo "Resolved MASTER_ADDR ${MASTER_ADDR} -> ${resolved_ip}"
        MASTER_ADDR="${resolved_ip}"
    fi
fi
export MASTER_ADDR MASTER_PORT

if [[ "${NODE_RANK}" != "0" ]]; then
    echo "[worker rank ${NODE_RANK}] joining Ray head ${MASTER_ADDR}:${MASTER_PORT}"
    ray start --address="${MASTER_ADDR}:${MASTER_PORT}" --num-gpus="${GPUS_PER_NODE}"
    sleep 5
else
    echo "[head rank 0] starting Ray head ${MASTER_ADDR}:${MASTER_PORT}"
    ray start --head --node-ip-address="${MASTER_ADDR}" --port="${MASTER_PORT}" \
        --dashboard-host=0.0.0.0 --dashboard-port="${SUBMIT_PORT}" \
        --num-gpus="${GPUS_PER_NODE}" --disable-usage-stats
    sleep 5
fi

if [[ "${NODE_RANK}" == "0" ]]; then
    max_wait_time="${RAY_CLUSTER_MAX_WAIT_SEC:-900}"
    wait_interval=10
    elapsed=0
    node_count=0
    while [[ "${elapsed}" -lt "${max_wait_time}" ]]; do
        node_count=$(ray status --address="${MASTER_ADDR}:${MASTER_PORT}" 2>/dev/null | grep -c 'node_')
        if [[ "${node_count}" -eq "${NNODES}" ]]; then
            echo "Ray cluster ready with ${node_count} node(s)."
            break
        fi
        echo "Waiting for Ray cluster... current=${node_count} want=${NNODES} elapsed=${elapsed}s"
        sleep "${wait_interval}"
        elapsed=$((elapsed + wait_interval))
    done
    if [[ "${node_count}" -ne "${NNODES}" ]]; then
        echo "FATAL: Ray cluster did not reach ${NNODES} node(s) within ${max_wait_time}s; current=${node_count}" >&2
        ray status --address="${MASTER_ADDR}:${MASTER_PORT}" || true
        ray stop --force 2>/dev/null || true
        exit 1
    fi
fi

if [[ "${NODE_RANK}" == "0" ]]; then
    sleep 15
    CC_TRAIN_SCRIPT="${CC_TRAIN_SCRIPT:-run_qwen36_35b_a3b_swe_4nodes_ags.sh}"
    echo "[head rank 0] launching ${CC_TRAIN_SCRIPT} with USE_EXTERNAL_RAY=1"
    USE_EXTERNAL_RAY=1 \
    ACTOR_NUM_NODES="${NNODES}" \
    ACTOR_NUM_GPUS_PER_NODE="${GPUS_PER_NODE}" \
        bash "${HERE}/${CC_TRAIN_SCRIPT}"
    ec=$?
    ray stop --force 2>/dev/null || true
    exit "${ec}"
else
    echo "[worker rank ${NODE_RANK}] up; heartbeating master ${MASTER_ADDR}:${MASTER_PORT}"
    heartbeat_interval=30
    heartbeat_fail_threshold=6
    fail=0
    while true; do
        if timeout 5 bash -c "echo > /dev/tcp/${MASTER_ADDR}/${MASTER_PORT}" 2>/dev/null; then
            fail=0
        else
            fail=$((fail + 1))
            echo "[worker] master heartbeat failed (${fail}/${heartbeat_fail_threshold})"
        fi
        if ! pgrep -f raylet >/dev/null 2>&1; then
            echo "[worker] local raylet gone"
            fail="${heartbeat_fail_threshold}"
        fi
        if [[ "${fail}" -ge "${heartbeat_fail_threshold}" ]]; then
            ray stop --force 2>/dev/null || true
            exit 0
        fi
        sleep "${heartbeat_interval}"
    done
fi
