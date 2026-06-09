#!/usr/bin/env bash
# Run PD-v2 mooncake verification inside a running slime PD-v2 container.
#
# Usage:
#   CONTAINER_ID=736b11a44f09 bash scripts/docker/verify-pd-v2-mooncake-in-container.sh
#   CONTAINER_ID=736b11a44f09 bash scripts/docker/verify-pd-v2-mooncake-in-container.sh | tee /tmp/pd-v2-mooncake-verify-${CONTAINER_ID}.log

set -euo pipefail

CONTAINER_ID="${CONTAINER_ID:-}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VERIFY_SCRIPT="${SCRIPT_DIR}/in-container-pd-v2-mooncake-verify.sh"

if [ -z "${CONTAINER_ID}" ]; then
    echo "ERROR: set CONTAINER_ID=<running-container-id>" >&2
    exit 1
fi

if [ ! -f "${VERIFY_SCRIPT}" ]; then
    echo "ERROR: missing ${VERIFY_SCRIPT}" >&2
    exit 1
fi

if ! sudo docker inspect "${CONTAINER_ID}" >/dev/null 2>&1; then
    echo "ERROR: container ${CONTAINER_ID} not found" >&2
    exit 1
fi

echo "==> Copy verify script into container ${CONTAINER_ID}"
sudo docker cp "${VERIFY_SCRIPT}" "${CONTAINER_ID}:/tmp/in-container-pd-v2-mooncake-verify.sh"

echo "==> Run verification"
sudo docker exec "${CONTAINER_ID}" bash /tmp/in-container-pd-v2-mooncake-verify.sh
