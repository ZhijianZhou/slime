# syntax=docker/dockerfile:1.7
#
# GLM-5.1 Phase C PD-disagg image — single-file reproducible build.
# 4× p5en.48xlarge, cu13.0, mooncake EFA path.
#
# Merges the two-stage build that produced
#   559050239029.dkr.ecr.us-east-2.amazonaws.com/glm51-pd:deepep-uccl-mooncake-latest
#   @ sha256:d66e1d8696773b6a60d030ca85ac4856c0b0f20444fc6401be927a02812f3337
# (W30 verified, 12-run pilot bench TPOT 28-40ms, peak 984 tok/s @ BSZ=64 CTX=1024)
# from two separate Dockerfiles into one. Layers:
#
#   Stage 1 (env): EFA stack + UCCL-EP + nixl_cu13 (was docker/Dockerfile)
#   Stage 2 (KV ): mooncake-transfer-engine USE_EFA=ON + USE_CUDA=ON
#                  (was manifests/Dockerfile.mooncake-patch)
#
# Why one file: the patch stage's ARG BASE_IMAGE pointed at an internal ECR
# tag (deepep-uccl-latest) with no recipe in this folder, so the build chain
# was not self-contained. Inlining stage 1 closes that gap; everything
# needed to rebuild from a public lmsysorg/sglang base lives here.
#
# Reproducibility notes:
#   - All upstream sources are pinned (git SHA / version tag / digest).
#   - SGLang base is digest-pinned (build.sh enforces).
#   - Mooncake commit is pinned to the SHA that produced the verified image
#     (see ai.amazon.glm51-pd.mooncake.commit label below).
#   - `dependencies.sh -y` inside Mooncake is the only step that may pull
#     transitive apt/pip versions un-pinned at build time; if you need 100%
#     bit-reproducibility, build behind an apt mirror snapshot.
#
# Hard requirements at runtime (not in this image — set via K8s ConfigMap):
#   - FI_HMEM_CUDA_USE_DMABUF=1  (peermem is optional, dmabuf is the path)
#   - FI_HMEM=cuda
#   - PYTORCH_CUDA_ALLOC_CONF=""  (DO NOT set expandable_segments:True)
#   - KV_BACKEND=mooncake / MOONCAKE_PROTOCOL=efa
#   - + PR #25083 hot-patch from ../sglang-patches/ via FSx mount.
# See ../README.md, ../TROUBLESHOOTING.md, ../sglang-patches/README.md.

# ---------------------------------------------------------------------------
# Build args (override via --build-arg). Defaults reproduce the ECR image
# 559050239029.dkr.ecr.us-east-2.amazonaws.com/glm51-pd:deepep-uccl-mooncake-latest
# @ sha256:d66e1d8696773b6a60d030ca85ac4856c0b0f20444fc6401be927a02812f3337.
# ---------------------------------------------------------------------------
ARG SGLANG_BASE=lmsysorg/sglang:v0.5.12.post1-cu130
ARG SGLANG_BASE_DIGEST=sha256:ceaf8b16e02d165143633ac228bbb994a05fe77d7e0526cf035ae4bbf4eacc36

FROM ${SGLANG_BASE}

ARG AWS_OFI_NCCL_VERSION=1.19.2
ARG EFA_VERSION=1.48.0
ARG UCCL_COMMIT=cc5cedd0662c7edae66502405159ce58a0db8c1d
ARG NIXL_VERSION=1.2.0
ARG MOONCAKE_REF=de19e8fbdf408d1aaf4d4d2a715538ce6658c835
ARG GO_VERSION=1.23.4
ARG SGLANG_BASE_DIGEST

# OCI labels (queryable via docker inspect)
LABEL org.opencontainers.image.source="https://github.com/sgl-project/sglang" \
      org.opencontainers.image.description="GLM-5.1 Phase C PD-disagg env image (env only, no launch scripts)" \
      ai.amazon.glm51-pd.flavor="env-only" \
      ai.amazon.glm51-pd.base="lmsysorg/sglang:v0.5.12.post1-cu130" \
      ai.amazon.glm51-pd.sglang.digest="${SGLANG_BASE_DIGEST}" \
      ai.amazon.glm51-pd.uccl.commit="${UCCL_COMMIT}" \
      ai.amazon.glm51-pd.nixl.version="${NIXL_VERSION}" \
      ai.amazon.glm51-pd.ofi-nccl.version="${AWS_OFI_NCCL_VERSION}" \
      ai.amazon.glm51-pd.efa-installer="${EFA_VERSION}" \
      ai.amazon.glm51-pd.mooncake.commit="${MOONCAKE_REF}" \
      ai.amazon.glm51-pd.mooncake.te="enabled (USE_EFA=ON, USE_CUDA=ON)" \
      ai.amazon.glm51-pd.mooncake.ep="DISABLED (EFA NO-GO per memory note)"

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# ===========================================================================
# Stage 1 — EFA + UCCL-EP + nixl_cu13  (was docker/Dockerfile)
# ===========================================================================

# ---------------------------------------------------------------------------
# 1a. Build deps + EFA-installer prereqs
# Installer (1b) calls apt-get install but does NOT apt-get update first, so
# we must keep the apt cache populated until 1c finishes.
# ---------------------------------------------------------------------------
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        wget curl tar ca-certificates build-essential autoconf automake libtool \
        pkg-config libhwloc-dev kmod git python3 \
        pciutils environment-modules tcl \
        libnl-3-200 libnl-3-dev libnl-route-3-200 libnl-route-3-dev \
        cmake ninja-build

# ---------------------------------------------------------------------------
# 1b. aws-efa-installer (standard install, host AMI provides kernel module)
# Flags rationale: see docker/Dockerfile (parent project) — `--disable-build-ngc`
# is critical because SGLang base inherits NGC entrypoint shim and the installer
# would otherwise short-circuit the rdma-core upgrade.
# ---------------------------------------------------------------------------
RUN cd /tmp \
 && curl -fL --retry 5 --retry-delay 3 -o "aws-efa-installer-${EFA_VERSION}.tar.gz" \
        "https://efa-installer.amazonaws.com/aws-efa-installer-${EFA_VERSION}.tar.gz" \
 && tar -xf "aws-efa-installer-${EFA_VERSION}.tar.gz" \
 && cd aws-efa-installer \
 && ./efa_installer.sh -y -k -n -g --disable-build-ngc 2>&1 | tee /opt/efa-installer.log \
 && cd /tmp && rm -rf aws-efa-installer "aws-efa-installer-${EFA_VERSION}.tar.gz"

# Build-time gate: ibverbs-providers must be >= 59 + EFA provider registered.
RUN VER=$(dpkg-query -W -f='${Version}' ibverbs-providers) \
 && echo "[efa-check] ibverbs-providers=${VER}" \
 && python3 -c "v='${VER}'; maj=int(v.split(':')[-1].split('.')[0].split('-')[0]); assert maj >= 59, f'FATAL: ibverbs-providers {v} < 59 — installer did not upgrade rdma-core'; print(f'[efa-check] ibverbs-providers={v} OK')" \
 && /opt/amazon/efa/bin/fi_info --version 2>&1 | tee /opt/efa-build-check.log \
 && /opt/amazon/efa/bin/fi_info --list 2>&1 | tee -a /opt/efa-build-check.log \
 && /opt/amazon/efa/bin/fi_info --list 2>&1 | grep -qi efa \
 || (echo "FATAL: efa provider not registered in libfabric build" >&2; cat /opt/efa-build-check.log; exit 97)

# ---------------------------------------------------------------------------
# 1c. aws-ofi-nccl against the EFA libfabric we just installed
# ---------------------------------------------------------------------------
RUN cd /tmp \
 && curl -fL --retry 5 --retry-delay 3 -o "aws-ofi-nccl-${AWS_OFI_NCCL_VERSION}.tar.gz" \
        "https://github.com/aws/aws-ofi-nccl/releases/download/v${AWS_OFI_NCCL_VERSION}/aws-ofi-nccl-${AWS_OFI_NCCL_VERSION}.tar.gz" \
 && tar -xf "aws-ofi-nccl-${AWS_OFI_NCCL_VERSION}.tar.gz" \
 && cd "aws-ofi-nccl-${AWS_OFI_NCCL_VERSION}" \
 && ./configure \
        --with-libfabric=/opt/amazon/efa \
        --with-cuda=/usr/local/cuda \
        --prefix=/opt/amazon/ofi-nccl \
        --disable-tests \
        2>&1 | tee /opt/ofi-nccl-configure.log \
 && grep -i "platform.*aws" /opt/ofi-nccl-configure.log \
 && make -j"$(nproc)" \
 && make install \
 && cd /tmp && rm -rf "aws-ofi-nccl-${AWS_OFI_NCCL_VERSION}" "aws-ofi-nccl-${AWS_OFI_NCCL_VERSION}.tar.gz" \
 && ls -1 /opt/amazon/ofi-nccl/lib/libnccl-net*.so* | tee /opt/amazon/ofi-nccl/INSTALLED.list \
 && rm -rf /var/lib/apt/lists/*

# Prepend our ofi-nccl + EFA libfabric so runtime finds them first.
ENV LD_LIBRARY_PATH=/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:${LD_LIBRARY_PATH}
ENV PATH=/opt/amazon/efa/bin:/opt/amazon/openmpi/bin:${PATH}
ENV NCCL_NET_PLUGIN="AWS Libfabric"
ENV FI_PROVIDER=efa
ENV FI_EFA_USE_DEVICE_RDMA=1
ENV FI_EFA_FORK_SAFE=1

# ---------------------------------------------------------------------------
# 1d. UCCL-EP (USE_DMABUF=1, PR #903 gated)
# Pinned commit must contain PR #903 (__nanosleep CPU-throttle in
# ep/src/internode.cu). Build with USE_DMABUF=1 — without it, ibv_reg_mr_iova2
# returns ENOTSUP under EFAv3 and training hangs.
# ---------------------------------------------------------------------------
RUN pip install --no-cache-dir nanobind \
 && cd /opt \
 && git clone https://github.com/uccl-project/uccl.git \
 && cd /opt/uccl \
 && git checkout "${UCCL_COMMIT}" \
 && echo "[uccl] HEAD = $(git rev-parse HEAD)" \
 && cd /opt/uccl/ep \
 && N=$(grep -c "__nanosleep" src/internode.cu || true) \
 && echo "[uccl-build] PR#903 gate: __nanosleep occurrences = ${N}" | tee /opt/uccl_pr903_check.log \
 && if [ "${N}" -lt 2 ]; then \
        echo "FATAL: PR #903 not present in UCCL_COMMIT=${UCCL_COMMIT}" >&2 ; \
        echo "       (need >=2 __nanosleep in ep/src/internode.cu, found ${N})" >&2 ; \
        exit 99 ; \
    fi \
 && grep -n "__nanosleep" src/internode.cu | tee -a /opt/uccl_pr903_check.log \
 && USE_DMABUF=1 python3 setup.py install 2>&1 | tee /opt/uccl_build.log | tail -30 \
 && python3 -c "import torch, uccl.ep; print('uccl.ep OK; torch', torch.__version__, 'cuda', torch.version.cuda)" \
 && echo "USE_DMABUF=1" > /opt/uccl_build_flags.env \
 && grep -E "USE_DMABUF|dmabuf" /opt/uccl_build.log | head -20 >> /opt/uccl_build_flags.env || true \
 && echo "UCCL_COMMIT=${UCCL_COMMIT}" >> /opt/uccl_build_flags.env

# ---------------------------------------------------------------------------
# 1e. nixl_cu13 + module-name symlink
# nixl-cu13 PyPI package installs as `nixl_cu13`, but SGLang code does
# `from nixl._api import nixl_agent`. Add a sibling symlink.
# ---------------------------------------------------------------------------
RUN pip install --no-cache-dir "nixl-cu13==${NIXL_VERSION}" \
 && SITE=$(python3 -c "import site; print(site.getsitepackages()[0])") \
 && echo "[nixl] site-packages: ${SITE}" \
 && if [ -d "${SITE}/nixl_cu13" ] && [ ! -e "${SITE}/nixl" ]; then \
        ln -sf "${SITE}/nixl_cu13" "${SITE}/nixl" ; \
        echo "[nixl] symlinked ${SITE}/nixl -> nixl_cu13" ; \
    fi \
 && python3 -c "from nixl._api import nixl_agent; print('nixl import OK')"

# ===========================================================================
# Stage 2 — Mooncake transfer engine (was manifests/Dockerfile.mooncake-patch)
# ===========================================================================

# Go (mooncake build dep). dependencies.sh inside Mooncake also tries to fetch
# Go but pinning the version here keeps builds deterministic.
RUN curl -fsSL https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz | tar -C /usr/local -xz
ENV PATH=/usr/local/go/bin:/root/go/bin:$PATH
ENV GOPATH=/root/go

# Clone + dependencies + build mooncake.
# USE_EFA=ON: libfabric EFA transport (the whole point — 48.8 GB/s on g7e Tokyo).
# USE_CUDA=ON: GPU memory transfer.
# NO -DWITH_EP: EP module is EFA NO-GO (cap by fi_mr_reg, hardcoded mlx5/IBGDA).
RUN git clone https://github.com/kvcache-ai/Mooncake.git /opt/Mooncake \
 && cd /opt/Mooncake \
 && git checkout "${MOONCAKE_REF}" \
 && echo "[mooncake] HEAD = $(git rev-parse HEAD)" \
 && bash dependencies.sh -y \
 && mkdir -p build && cd build \
 && cmake .. \
        -DUSE_EFA=ON \
        -DUSE_CUDA=ON \
        -DCMAKE_BUILD_TYPE=RelWithDebInfo \
 && make -j"$(nproc)"

# CRITICAL: purge stale stock pip wheel from base image BEFORE installing our
# EFA-enabled local build. Stock wheel ships a 3.8 MB engine.so without EFA
# support; if it stays on sys.path, Python loads it instead of our 64 MB EFA
# build, silently falling back to RdmaTransport which fails fi_mr_reg on EFA.
# (See W19 root-cause memo / nixl-efa-p5en-cross-node-findings memory note.)
RUN pip3 uninstall -y mooncake_transfer_engine_cuda13 mooncake_transfer_engine || true \
 && rm -rf /usr/local/lib/python3.12/dist-packages/mooncake \
           /usr/local/lib/python3.12/dist-packages/mooncake_transfer_engine_cuda13* \
           /usr/local/lib/python3.12/dist-packages/mooncake_transfer_engine-*.dist-info \
           /usr/local/lib/python3.12/dist-packages/__editable__.mooncake_transfer_engine*.pth

# Install Python bindings per official docs (manual copy + editable install).
RUN cd /opt/Mooncake/build \
 && cp mooncake-integration/engine.cpython-*.so ../mooncake-wheel/mooncake/ \
 && cp mooncake-integration/store.cpython-*.so  ../mooncake-wheel/mooncake/ \
 && cp mooncake-common/libasio.so               ../mooncake-wheel/mooncake/ \
 && cd .. && pip3 install -e ./mooncake-wheel --no-build-isolation

# Convenience: bench binary on PATH
ENV PATH=/opt/Mooncake/build/mooncake-transfer-engine/example:$PATH

# Static sanity gate (no Python import — docker build has no libcuda.so.1).
# Verifies the EFA-enabled engine.so is in place; catches shadowing regressions.
RUN bash -e -c '\
    SO=$(ls /opt/Mooncake/mooncake-wheel/mooncake/engine.cpython-*.so 2>/dev/null | head -1); \
    [ -n "$SO" ] && [ -f "$SO" ] || { echo "FATAL: engine.so missing"; exit 1; }; \
    SIZE=$(stat -c%s "$SO"); \
    echo "engine.so: $SO ($SIZE bytes)"; \
    [ "$SIZE" -gt 30000000 ] || { echo "FATAL: engine.so $SIZE < 30MB --> NOT EFA build (stale wheel?)"; exit 1; }; \
    EFA_SYMS=$(nm -D "$SO" 2>/dev/null | grep -c -i efa || true); \
    [ "$EFA_SYMS" -ge 50 ] || { echo "FATAL: EFA syms $EFA_SYMS < 50 --> not USE_EFA=ON build"; exit 1; }; \
    EFA_CTX=$(nm -D "$SO" 2>/dev/null | grep -c EfaContext || true); \
    [ "$EFA_CTX" -ge 20 ] || { echo "FATAL: EfaContext $EFA_CTX < 20"; exit 1; }; \
    EFA_TR=$(nm -D "$SO" 2>/dev/null | grep -c EfaTransport || true); \
    [ "$EFA_TR" -ge 5 ] || { echo "FATAL: EfaTransport syms $EFA_TR < 5"; exit 1; }; \
    strings "$SO" 2>/dev/null | grep -q "EfaTransport: Initialized EFA device" \
        || { echo "FATAL: EfaTransport runtime init string missing"; exit 1; }; \
    echo "=== EFA-enabled engine.so VERIFIED (size=$SIZE EFA_syms=$EFA_SYMS EfaContext=$EFA_CTX EfaTransport=$EFA_TR) ===" \
'

# Verify Python's import system resolves mooncake.engine to OUR build.
RUN python3 -c "import importlib.util; spec = importlib.util.find_spec('mooncake.engine'); assert spec is not None and '/opt/Mooncake' in (spec.origin or ''), f'WRONG path: {spec.origin}'; print(f'mooncake.engine resolves to: {spec.origin}')"

# Verify NO stale stock mooncake artifacts shadow our /opt/Mooncake build.
RUN bash -e -c '\
    DP=/usr/local/lib/python3.12/dist-packages; \
    if compgen -G "$DP/mooncake_transfer_engine_cuda13*" >/dev/null; then echo "FATAL: stale stock cuda13 wheel still present"; exit 1; fi; \
    [ ! -f "$DP/mooncake/engine.cpython-312-x86_64-linux-gnu.so" ] || { echo "FATAL: stale engine.so still in $DP/mooncake/"; exit 1; }; \
    if [ -d "$DP/mooncake" ] && [ ! -L "$DP/mooncake" ]; then \
        ENGINE_FILES=$(find "$DP/mooncake" -name "engine.cpython-*.so" 2>/dev/null); \
        [ -z "$ENGINE_FILES" ] || { echo "FATAL: stale engine.so under $DP/mooncake: $ENGINE_FILES"; exit 1; }; \
    fi; \
    echo "no stale stock mooncake wheels shadowing /opt/Mooncake build" \
'

# ===========================================================================
# Final smoke (build-time fail-fast)
# ===========================================================================
RUN python3 -c "\
import torch, sglang, uccl.ep; \
from nixl._api import nixl_agent; \
import importlib.util; \
mooncake_spec = importlib.util.find_spec('mooncake.engine'); \
print('=== glm51-pd phase-c image smoke OK ==='); \
print('torch        :', torch.__version__); \
print('cuda         :', torch.version.cuda); \
print('sglang       :', getattr(sglang, '__version__', 'unknown')); \
print('nccl         :', torch.cuda.nccl.version()); \
print('mooncake.eng :', mooncake_spec.origin); \
print('flavor       : env-only (no scripts baked in; runtime envs from K8s ConfigMap)'); \
"

WORKDIR /workspace
