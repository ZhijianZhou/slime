#!/usr/bin/env bash
# Host-side runner: validate the final mooncake image's official patches +
# mooncake EFA adaptation + slime v0.3.0 imports.
#
# Two modes:
#   1) Against a running container:
#        CONTAINER_ID=<id> bash scripts/docker/validate-mooncake-image.sh
#   2) Against the committed image (spins a throwaway EFA container, validates, removes):
#        IMAGE_TAG=085995317762.dkr.ecr.ap-southeast-3.amazonaws.com/youtu-agent:slime-nightly-dev-20260530a-efa-swe-mooncake \
#          bash scripts/docker/validate-mooncake-image.sh
#
# RUN_EFA_RUNTIME=1 (default) exercises a real EFA TransferEngine init; set 0 on non-EFA hosts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VALIDATE_SCRIPT="${SCRIPT_DIR}/in-container-mooncake-image-validate.sh"
CONTAINER_ID="${CONTAINER_ID:-}"
IMAGE_TAG="${IMAGE_TAG:-}"
RUN_EFA_RUNTIME="${RUN_EFA_RUNTIME:-1}"

docker_cmd() { sudo docker "$@"; }

run_in() { # <container-id>
    local cid="$1"
    docker_cmd cp "${VALIDATE_SCRIPT}" "${cid}:/tmp/in-container-mooncake-image-validate.sh"
    docker_cmd exec -e RUN_EFA_RUNTIME="${RUN_EFA_RUNTIME}" "${cid}" \
        bash /tmp/in-container-mooncake-image-validate.sh
}

if [ -n "${CONTAINER_ID}" ]; then
    docker_cmd inspect "${CONTAINER_ID}" >/dev/null 2>&1 || { echo "ERROR: container ${CONTAINER_ID} not found" >&2; exit 1; }
    run_in "${CONTAINER_ID}"
    exit $?
fi

if [ -z "${IMAGE_TAG}" ]; then
    echo "ERROR: set CONTAINER_ID=<id> or IMAGE_TAG=<image>" >&2
    exit 1
fi

# Throwaway container with EFA passthrough (mirrors gpu_debug.sh device flags).
EFA_DEVICE_ARGS=()
for dev in /dev/infiniband/uverbs* /dev/infiniband/rdma_cm; do
    [[ -e "$dev" ]] && EFA_DEVICE_ARGS+=( --device="${dev}:${dev}" )
done
TMP_NAME="mooncake-image-validate-$$"
echo "==> Spawning throwaway container ${TMP_NAME} from ${IMAGE_TAG}"
docker_cmd run -d --rm --name "${TMP_NAME}" \
    --gpus all --ipc=host --shm-size=16g \
    --cap-add=IPC_LOCK --ulimit memlock=-1:-1 \
    "${EFA_DEVICE_ARGS[@]}" \
    $( [ -d /opt/amazon ] && echo "--volume=/opt/amazon:/opt/amazon:ro" ) \
    --entrypoint /bin/bash "${IMAGE_TAG}" -c "sleep infinity" >/dev/null
cleanup() { docker_cmd rm -f "${TMP_NAME}" >/dev/null 2>&1 || true; }
trap cleanup EXIT
run_in "${TMP_NAME}"
