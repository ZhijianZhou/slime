#!/usr/bin/env bash
# Commit a running container (with sglang 0.5.12.post1 + patched mooncake EFA +
# sglang_router fork + Megatron 1dcf0dafa) to ECR.
#
# Prereq: on the build host, container already has (via in-container-pd-v2-mooncake-build.sh):
#   - pip uninstall -y sgl-kernel; pip install --no-deps sglang==0.5.12.post1
#     sglang-kernel==0.4.1 sgl-deep-gemm==0.1.0 (cu129 index; torch 2.9.1 conservative pin)
#   - sglang_router fork v0.3.2-5f8d397 ('slime' in __version__)
#   - mooncake built from source USE_EFA=ON (sglang-bundled wheel removed) + PR #25083 patch
#   - Megatron-LM checked out at 1dcf0dafa884ad52ffb243625717a3471643e087
#
# A NEW tag (-sgl0512.post1) is used so the previous -sgl0510 image stays available for rollback.
#
# Usage:
#   CONTAINER_ID=<id> bash scripts/docker/commit-pd-v2-mooncake-image.sh
#   # On hosts that require sudo for docker:
#   CONTAINER_ID=<id> sudo -E bash scripts/docker/commit-pd-v2-mooncake-image.sh
#   # then push:
#   aws ecr get-login-password --region ap-southeast-3 \
#     | sudo docker login --username AWS --password-stdin 085995317762.dkr.ecr.ap-southeast-3.amazonaws.com
#   sudo docker push "${IMAGE_TAG}"

set -euo pipefail

CONTAINER_ID="${CONTAINER_ID:-4815f49ee995}"
IMAGE_TAG="${IMAGE_TAG:-085995317762.dkr.ecr.ap-southeast-3.amazonaws.com/youtu-agent:slime0401.h200.sweagent.efa1.48.0-pd-v2-mooncake-sgl0512.post1}"


docker_cmd() {
    if docker "$@" 2>/dev/null; then
        return 0
    fi
    sudo docker "$@"
}

if ! docker_cmd inspect "${CONTAINER_ID}" >/dev/null 2>&1; then
    echo "ERROR: container ${CONTAINER_ID} not found on this host." >&2
    exit 1
fi

echo "Committing ${CONTAINER_ID} -> ${IMAGE_TAG}"
if docker inspect "${CONTAINER_ID}" >/dev/null 2>&1; then
    docker commit "${CONTAINER_ID}" "${IMAGE_TAG}"
    docker images "${IMAGE_TAG}"
else
    sudo docker commit "${CONTAINER_ID}" "${IMAGE_TAG}"
    sudo docker images "${IMAGE_TAG}"
fi
echo "Done. Push with: sudo docker push ${IMAGE_TAG}"
