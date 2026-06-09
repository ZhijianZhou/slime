#!/usr/bin/env bash
# Build mooncake EFA + SGLang 0.5.12.post1 + sglang_router fork + Megatron 1dcf0dafa
# + PR #25083 (MOONCAKE_PROTOCOL) inside a running slime PD-v2 container.
#
# Usage:
#   CONTAINER_ID=41c4361d960a bash scripts/docker/build-pd-v2-mooncake-in-container.sh
#   CONTAINER_ID=41c4361d960a bash scripts/docker/commit-pd-v2-mooncake-image.sh

set -euo pipefail

CONTAINER_ID="${CONTAINER_ID:-41c4361d960a}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PATCH_DIR="${SCRIPT_DIR}/phase-c-mooncake-reproduction/sglang-patches"

if ! sudo docker inspect "${CONTAINER_ID}" >/dev/null 2>&1; then
    echo "ERROR: container ${CONTAINER_ID} not found" >&2
    exit 1
fi

echo "==> Stage patches + build script into container"
sudo docker exec "${CONTAINER_ID}" mkdir -p /tmp/sglang-patches
sudo docker cp "${PATCH_DIR}/mooncake_transfer_engine.py" \
    "${CONTAINER_ID}:/tmp/sglang-patches/mooncake_transfer_engine.py"
sudo docker cp "${PATCH_DIR}/model_runner.py" \
    "${CONTAINER_ID}:/tmp/sglang-patches/model_runner.py"
sudo docker cp "${SCRIPT_DIR}/in-container-pd-v2-mooncake-build.sh" \
    "${CONTAINER_ID}:/tmp/in-container-pd-v2-mooncake-build.sh"

echo "==> Run in-container build (15-40 min)"
sudo docker exec "${CONTAINER_ID}" bash /tmp/in-container-pd-v2-mooncake-build.sh 2>&1 | tee "/tmp/pd-v2-mooncake-build-${CONTAINER_ID}.log"

echo "==> Done. Verify with:  CONTAINER_ID=${CONTAINER_ID} bash ${SCRIPT_DIR}/verify-pd-v2-mooncake-in-container.sh"
echo "==> Then commit:       CONTAINER_ID=${CONTAINER_ID} bash ${SCRIPT_DIR}/commit-pd-v2-mooncake-image.sh"
