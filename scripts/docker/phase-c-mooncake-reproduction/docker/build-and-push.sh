#!/usr/bin/env bash
# build-and-push.sh — build the GLM-5.1 Phase C PD-disagg image from scratch
# and push it to ECR.
#
# Reproduces:
#   559050239029.dkr.ecr.us-east-2.amazonaws.com/glm51-pd:deepep-uccl-mooncake-latest
#   @ sha256:d66e1d8696773b6a60d030ca85ac4856c0b0f20444fc6401be927a02812f3337
# (W30 verified, 12-run pilot bench TPOT 28-40ms peak 984 tok/s)
#
# Usage:
#   bash build-and-push.sh                     # build + push to default ECR
#   bash build-and-push.sh --build-only        # local build, skip push
#   bash build-and-push.sh --skip-build        # only push an already-built local tag
#
# Env overrides:
#   AWS_REGION       (default us-east-2)
#   ECR_REGISTRY     (default 559050239029.dkr.ecr.us-east-2.amazonaws.com)
#   ECR_REPO         (default glm51-pd)
#   TAG              (default deepep-uccl-mooncake-latest)
#   PUSH_LATEST      (default 1)
#   SGLANG_BASE / SGLANG_BASE_DIGEST / EFA_VERSION / AWS_OFI_NCCL_VERSION /
#   UCCL_COMMIT / NIXL_VERSION / MOONCAKE_REF / GO_VERSION
set -euo pipefail
cd "$(dirname "$0")"

# ---------------------------------------------------------------------------
# Pinned versions — defaults reproduce the W30-verified ECR image.
# ---------------------------------------------------------------------------
SGLANG_BASE="${SGLANG_BASE:-lmsysorg/sglang:v0.5.12.post1-cu130}"
SGLANG_BASE_DIGEST="${SGLANG_BASE_DIGEST:-sha256:ceaf8b16e02d165143633ac228bbb994a05fe77d7e0526cf035ae4bbf4eacc36}"
EFA_VERSION="${EFA_VERSION:-1.48.0}"
AWS_OFI_NCCL_VERSION="${AWS_OFI_NCCL_VERSION:-1.19.2}"
UCCL_COMMIT="${UCCL_COMMIT:-cc5cedd0662c7edae66502405159ce58a0db8c1d}"
NIXL_VERSION="${NIXL_VERSION:-1.2.0}"
MOONCAKE_REF="${MOONCAKE_REF:-de19e8fbdf408d1aaf4d4d2a715538ce6658c835}"
GO_VERSION="${GO_VERSION:-1.23.4}"

# ---------------------------------------------------------------------------
# Image / registry config
# ---------------------------------------------------------------------------
AWS_REGION="${AWS_REGION:-us-east-2}"
ECR_REGISTRY="${ECR_REGISTRY:-559050239029.dkr.ecr.us-east-2.amazonaws.com}"
ECR_REPO="${ECR_REPO:-glm51-pd}"
TAG="${TAG:-deepep-uccl-mooncake-latest}"
IMAGE_LOCAL="${IMAGE_LOCAL:-glm51-pd:phase-c-mooncake}"
PUSH_LATEST="${PUSH_LATEST:-1}"

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
BUILD=1; PUSH=1
for arg in "$@"; do
  case "$arg" in
    --build-only)  PUSH=0 ;;
    --skip-build)  BUILD=0 ;;
    --help|-h)
      sed -n '1,30p' "$0"
      exit 0 ;;
    *) echo "Unknown arg: $arg"; exit 2 ;;
  esac
done

ECR_IMAGE="${ECR_REGISTRY}/${ECR_REPO}:${TAG}"

cat <<EOF
=== glm51-pd phase-c build-and-push ===
SGLANG_BASE          : ${SGLANG_BASE}
SGLANG_BASE_DIGEST   : ${SGLANG_BASE_DIGEST}
EFA_VERSION          : ${EFA_VERSION}
AWS_OFI_NCCL_VERSION : ${AWS_OFI_NCCL_VERSION}
UCCL_COMMIT          : ${UCCL_COMMIT}
NIXL_VERSION         : ${NIXL_VERSION}
MOONCAKE_REF         : ${MOONCAKE_REF}
GO_VERSION           : ${GO_VERSION}
local tag            : ${IMAGE_LOCAL}
ECR target           : ${ECR_IMAGE}
build/push           : ${BUILD}/${PUSH}
EOF

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
if [ "${BUILD}" = "1" ]; then
  # Sanity: pull the digest-pinned base first so a stale local cache cannot
  # silently substitute a different SGLang version.
  echo "[build] resolving SGLang base digest..."
  docker pull "${SGLANG_BASE}@${SGLANG_BASE_DIGEST}"

  echo "[build] docker build ${IMAGE_LOCAL}"
  DOCKER_BUILDKIT=1 docker build \
    --progress=plain \
    --build-arg "SGLANG_BASE=${SGLANG_BASE}" \
    --build-arg "SGLANG_BASE_DIGEST=${SGLANG_BASE_DIGEST}" \
    --build-arg "EFA_VERSION=${EFA_VERSION}" \
    --build-arg "AWS_OFI_NCCL_VERSION=${AWS_OFI_NCCL_VERSION}" \
    --build-arg "UCCL_COMMIT=${UCCL_COMMIT}" \
    --build-arg "NIXL_VERSION=${NIXL_VERSION}" \
    --build-arg "MOONCAKE_REF=${MOONCAKE_REF}" \
    --build-arg "GO_VERSION=${GO_VERSION}" \
    -t "${IMAGE_LOCAL}" \
    -f Dockerfile \
    . 2>&1 | tee build.log
fi

# ---------------------------------------------------------------------------
# Push
# ---------------------------------------------------------------------------
if [ "${PUSH}" = "1" ]; then
  echo "[push] aws ecr get-login-password --region ${AWS_REGION}"
  aws ecr get-login-password --region "${AWS_REGION}" \
    | docker login --username AWS --password-stdin "${ECR_REGISTRY}"

  echo "[push] tag ${IMAGE_LOCAL} -> ${ECR_IMAGE}"
  docker tag "${IMAGE_LOCAL}" "${ECR_IMAGE}"
  docker push "${ECR_IMAGE}" 2>&1 | tee -a push.log

  PUSHED_DIGEST=$(docker inspect --format='{{index .RepoDigests 0}}' "${ECR_IMAGE}" 2>/dev/null || true)
  echo "[push] pushed: ${PUSHED_DIGEST}"

  if [ "${PUSH_LATEST}" = "1" ] && [ "${TAG}" != "latest" ]; then
    LATEST_IMAGE="${ECR_REGISTRY}/${ECR_REPO}:latest"
    docker tag "${IMAGE_LOCAL}" "${LATEST_IMAGE}"
    docker push "${LATEST_IMAGE}" 2>&1 | tee -a push.log
    echo "[push] also tagged + pushed :latest"
  fi
fi

echo "=== done ==="
