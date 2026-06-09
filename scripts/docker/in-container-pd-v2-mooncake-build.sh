#!/usr/bin/env bash
# Runs inside the build container (invoked by build-pd-v2-mooncake-in-container.sh).
#
# Upgrades an existing slime PD-v2 container to the v0.3.0 stack:
#   - SGLang        0.5.10        -> 0.5.12.post1   (+ sglang-kernel 0.4.1*, sgl-deep-gemm 0.1.0)
#     *slime base image ships torch 2.9.1+cu129; sglang-kernel 0.4.2.post2 needs torch>=2.11 ABI.
#   - sglang_router stock         -> zhuzilin/sgl-router v0.3.2-5f8d397 (slime fork; carries the
#                                    PD Content-Length / dead-worker fixes that replaced SlimeRouter)
#   - Megatron-LM                 -> commit 1dcf0dafa884ad52ffb243625717a3471643e087
#   - Mooncake transfer engine    -> rebuilt USE_EFA=ON (purges stock RDMA-only wheel)
#   - PR #25083 (MOONCAKE_PROTOCOL) backport patch (still UNMERGED upstream as of 0.5.12.post1,
#     so the two hard-coded "rdma" call sites are patched here to honour MOONCAKE_PROTOCOL=efa).
#
# All versions are overridable via env vars.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

log() { echo "[pd-v2-mooncake-build] $*"; }

# Mooncake's dependencies.sh only recognises Ubuntu/Debian and RHEL-like distros;
# Amazon Linux 2023 reports ID=amzn and lacks glog-devel, so install deps here.
install_mooncake_dependencies_amzn() {
    local repo_root="$1"
    log "Amazon Linux detected — installing Mooncake deps via dnf (upstream dependencies.sh lacks amzn support)"

    dnf makecache -y
    dnf groupinstall -y "Development Tools"
    dnf install -y cmake git wget unzip ninja-build patchelf \
        rdma-core-devel gtest-devel jsoncpp-devel libunwind-devel \
        numactl-devel python3-devel boost-devel openssl-devel \
        grpc-devel protobuf-devel yaml-cpp-devel grpc-plugins \
        libcurl-devel hiredis-devel liburing-devel jemalloc-devel \
        pkgconf-pkg-config elfutils-libelf-devel xxhash-devel \
        libbsd-devel gflags-devel

    # glog-devel is not packaged on AL2023; build a system-wide install if missing.
    if ! pkg-config --exists libglog 2>/dev/null \
        && [ ! -f /usr/local/lib64/libglog.so ] \
        && [ ! -f /usr/lib64/libglog.so ]; then
        log "Building glog from source (no glog-devel on Amazon Linux)"
        local glog_src=/tmp/glog-0.7.1
        rm -rf "${glog_src}"
        curl -fsSL https://github.com/google/glog/archive/refs/tags/v0.7.1.tar.gz \
            | tar -xz -C /tmp
        cmake -S "${glog_src}" -B "${glog_src}/build" \
            -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
        cmake --build "${glog_src}/build" -j"$(nproc)"
        cmake --install "${glog_src}/build"
    fi

    cd "${repo_root}"
    git submodule sync --recursive
    git submodule update --init --recursive

    cd "${repo_root}/extern/yalantinglibs"
    mkdir -p build && cd build
    cmake .. -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF -DBUILD_UNIT_TESTS=OFF
    cmake --build . -j"$(nproc)"
    cmake --install .
}

install_mooncake_dependencies() {
    local repo_root="$1"
    if [ -f /etc/os-release ]; then
        # shellcheck disable=SC1091
        . /etc/os-release
        if [ "${ID}" = "amzn" ]; then
            install_mooncake_dependencies_amzn "${repo_root}"
            return
        fi
    fi
    bash dependencies.sh -y
}

MOONCAKE_REF="${MOONCAKE_REF:-de19e8fbdf408d1aaf4d4d2a715538ce6658c835}"
GO_VERSION="${GO_VERSION:-1.23.4}"
SGLANG_VERSION="${SGLANG_VERSION:-0.5.12.post1}"
SGL_DEEP_GEMM_VERSION="${SGL_DEEP_GEMM_VERSION:-0.1.0}"
# Conservative default for slime base image (torch 2.9.1+cu129). Override to 0.4.2.post2 only
# after upgrading torch to >=2.11 in the same container.
if [ -z "${SGLANG_KERNEL_VERSION:-}" ]; then
    _torch_ver=$(python3 -c "import torch; print(torch.__version__.split('+')[0])" 2>/dev/null || true)
    case "${_torch_ver}" in
        2.11.*|2.12.*)
            SGLANG_KERNEL_VERSION="0.4.2.post2"
            log "torch=${_torch_ver} -> sglang-kernel ${SGLANG_KERNEL_VERSION}"
            ;;
        *)
            SGLANG_KERNEL_VERSION="0.4.1"
            log "torch=${_torch_ver:-unknown} -> sglang-kernel ${SGLANG_KERNEL_VERSION} (conservative pin for torch<2.11)"
            ;;
    esac
fi
# Auto-detect CUDA major version from the container's libcudart to pick matching wheels.
# Override via SGL_WHL_INDEX_URL env if auto-detection fails.
if [ -z "${SGL_WHL_INDEX_URL:-}" ]; then
    _cuda_major=$(python3 -c "
import torch, re
m = re.match(r'(\d+)\.\d+', torch.version.cuda or '')
print(m.group(1) if m else '')
" 2>/dev/null || true)
    case "${_cuda_major}" in
        13) SGL_WHL_INDEX_URL="https://docs.sglang.ai/whl/cu130/" ;;
        12) SGL_WHL_INDEX_URL="https://docs.sglang.ai/whl/cu129/" ;;
        *)  SGL_WHL_INDEX_URL="https://docs.sglang.ai/whl/cu129/"
            log "WARN: could not detect CUDA major (got '${_cuda_major}'); defaulting to cu129 wheel index" ;;
    esac
    log "Auto-detected CUDA major=${_cuda_major} -> SGL_WHL_INDEX_URL=${SGL_WHL_INDEX_URL}"
fi
# slime's sglang_router fork (asserts 'slime' in __version__). This is what carries the
# PD routing fixes; the in-tree SlimeRouter was removed in v0.3.0.
SGLANG_ROUTER_WHL="${SGLANG_ROUTER_WHL:-https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-5f8d397/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl}"
MEGATRON_COMMIT="${MEGATRON_COMMIT:-1dcf0dafa884ad52ffb243625717a3471643e087}"
# Set MEGATRON_UPGRADE=0 to skip the Megatron checkout (e.g. inference-only images).
MEGATRON_UPGRADE="${MEGATRON_UPGRADE:-1}"

# ---------------------------------------------------------------------------
# Go (mooncake build dep)
# ---------------------------------------------------------------------------
if ! command -v go >/dev/null 2>&1; then
    log "Installing Go ${GO_VERSION}"
    curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" | tar -C /usr/local -xz
fi
export PATH=/usr/local/go/bin:/root/go/bin:${PATH}
export GOPATH=/root/go
go version

# ---------------------------------------------------------------------------
# 1. Mooncake transfer engine — USE_EFA=ON (NO -DWITH_EP; p5en EFA NO-GO)
# ---------------------------------------------------------------------------
if [ ! -d /opt/Mooncake/.git ]; then
    log "Cloning Mooncake"
    git clone https://github.com/kvcache-ai/Mooncake.git /opt/Mooncake
fi
cd /opt/Mooncake
git fetch origin
git checkout "${MOONCAKE_REF}"
log "Mooncake HEAD=$(git rev-parse HEAD)"
install_mooncake_dependencies /opt/Mooncake
mkdir -p build && cd build
cmake .. -DUSE_EFA=ON -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
make -j"$(nproc)"

log "Purging stale mooncake wheels (stock ~3.8MB RDMA-only engine.so shadows EFA build)"
pip3 uninstall -y mooncake_transfer_engine_cuda13 mooncake_transfer_engine mooncake-transfer-engine || true
rm -rf /usr/local/lib/python3.12/dist-packages/mooncake \
       /usr/local/lib/python3.12/dist-packages/mooncake_transfer_engine_cuda13* \
       /usr/local/lib/python3.12/dist-packages/mooncake_transfer_engine-*.dist-info \
       /usr/local/lib/python3.12/dist-packages/__editable__.mooncake_transfer_engine*.pth \
       /usr/local/lib/python3.12/dist-packages/mooncake_transfer_engine*

cd /opt/Mooncake/build
cp mooncake-integration/engine.cpython-*.so ../mooncake-wheel/mooncake/
cp mooncake-integration/store.cpython-*.so  ../mooncake-wheel/mooncake/
cp mooncake-common/libasio.so               ../mooncake-wheel/mooncake/
cd /opt/Mooncake
pip3 install -e ./mooncake-wheel --no-build-isolation

SO=$(ls /opt/Mooncake/mooncake-wheel/mooncake/engine.cpython-*.so 2>/dev/null | head -1)
SIZE=$(stat -c%s "$SO")
EFA_SYMS=$(nm -D "$SO" 2>/dev/null | grep -ci efa || true)
EFA_TR=$(nm -D "$SO" 2>/dev/null | grep -c EfaTransport || true)
log "engine.so: $SO size=$SIZE EFA_syms=$EFA_SYMS EfaTransport=$EFA_TR"
[ "$SIZE" -gt 30000000 ] || { echo "FATAL: engine.so < 30MB (stale RDMA wheel?)"; exit 1; }
[ "$EFA_SYMS" -ge 50 ] || { echo "FATAL: EFA syms < 50 (not USE_EFA=ON build)"; exit 1; }
[ "$EFA_TR" -ge 5 ] || { echo "FATAL: EfaTransport < 5"; exit 1; }
# grep -q + pipefail -> SIGPIPE(141); use process substitution instead
if ! grep -Fq "EfaTransport: Initialized EFA device" < <(strings "$SO" 2>/dev/null); then
    echo "FATAL: EfaTransport init string missing"; exit 1
fi
python3 -c "import importlib.util; s=importlib.util.find_spec('mooncake.engine'); assert s and '/opt/Mooncake' in (s.origin or ''), s; print('mooncake.engine ->', s.origin)"

# ---------------------------------------------------------------------------
# 2. SGLang 0.5.12.post1 (+ kernel, deep-gemm). --no-deps keeps EFA/UCCL/nixl
#    stack from the base image untouched.
# ---------------------------------------------------------------------------
log "Installing sglang==${SGLANG_VERSION} (kernel ${SGLANG_KERNEL_VERSION})"
pip3 install --no-deps "sglang==${SGLANG_VERSION}"
# Legacy sgl-kernel (pre-rename) shadows sglang-kernel's sgl_kernel package.
pip3 uninstall -y sgl-kernel 2>/dev/null || true
# Kernel from the matching CUDA wheel index. sgl-deep-gemm links against the
# specific libcudart for its CUDA variant (e.g. cu130 wheel needs libcudart.so.13).
pip3 install --no-deps --force-reinstall "sglang-kernel==${SGLANG_KERNEL_VERSION}" \
    --index-url "${SGL_WHL_INDEX_URL}" \
    || { echo "FATAL: sglang-kernel install from ${SGL_WHL_INDEX_URL} failed"; exit 1; }
python3 - <<'PYEOF'
import subprocess, sys
import torch

torch_ver = torch.__version__.split("+")[0]
if pip_show := subprocess.run(["pip3", "show", "sgl-kernel"], capture_output=True, text=True).returncode == 0:
    print("FATAL: legacy sgl-kernel still installed; conflicts with sglang-kernel", file=sys.stderr)
    sys.exit(1)
try:
    import sgl_kernel  # noqa: F401
    print(f"sgl_kernel import OK (torch={torch_ver})")
except Exception as e:
    print(f"FATAL: sgl_kernel import failed (torch={torch_ver}): {e}", file=sys.stderr)
    sys.exit(1)
PYEOF
# Only install deep-gemm if the matching CUDA variant is available and compatible.
if pip3 install --no-deps "sgl-deep-gemm==${SGL_DEEP_GEMM_VERSION}" \
    --index-url "${SGL_WHL_INDEX_URL}" 2>/dev/null; then
    log "sgl-deep-gemm ${SGL_DEEP_GEMM_VERSION} installed from ${SGL_WHL_INDEX_URL}"
    python3 - <<'PYEOF'
import re, subprocess, sys
import torch

torch_cuda = torch.version.cuda or ""
major = re.match(r"(\d+)", torch_cuda)
expected_tag = "cu130" if major and major.group(1) == "13" else "cu129"
out = subprocess.check_output(["pip3", "show", "sgl-deep-gemm"], text=True, stderr=subprocess.STDOUT)
m = re.search(r"^Version:\s*(.+)$", out, re.M)
version = (m.group(1).strip() if m else "")
if expected_tag not in version:
    print(f"FATAL: sgl-deep-gemm {version} does not match torch.cuda={torch_cuda} (expected +{expected_tag})", file=sys.stderr)
    sys.exit(1)
try:
    import deep_gemm  # noqa: F401
    print(f"deep_gemm import OK (torch.cuda={torch_cuda}, wheel={version})")
except Exception as e:
    print(f"FATAL: deep_gemm import failed after install: {e}", file=sys.stderr)
    sys.exit(1)
PYEOF
else
    log "WARN: sgl-deep-gemm install skipped (CUDA variant mismatch or unavailable); JIT deep_gemm will be disabled at runtime"
fi

# ---------------------------------------------------------------------------
# 3. slime's sglang_router fork (PD fixes; replaces removed SlimeRouter)
# ---------------------------------------------------------------------------
log "Installing slime sglang_router fork"
pip3 install "${SGLANG_ROUTER_WHL}" --force-reinstall
python3 -c "import sglang_router; v=sglang_router.__version__; print('sglang_router', v); assert 'slime' in v, f'expected slime fork, got {v}'"

# ---------------------------------------------------------------------------
# 4. PR #25083 backport — honour MOONCAKE_PROTOCOL at the two hard-coded
#    "rdma" call sites. Idempotent; handles both same-line and multi-line forms.
#    PR #25083 is still UNMERGED upstream as of sglang 0.5.12.post1.
# ---------------------------------------------------------------------------
patch_mooncake_protocol() {
    local pyfile="$1"
    [ -f "$pyfile" ] || { log "skip (missing): $pyfile"; return 0; }
    python3 - "$pyfile" <<'PYEOF'
import re, sys
path = sys.argv[1]
src = open(path, encoding="utf-8").read()
if 'os.environ.get("MOONCAKE_PROTOCOL"' in src or "os.environ.get('MOONCAKE_PROTOCOL'" in src:
    print(f"[mooncake-protocol] already patched: {path}")
    sys.exit(0)
# Replace the P2PHANDSHAKE positional value "rdma" (same-line OR next-line) with the env lookup.
new, n = re.subn(
    r'("P2PHANDSHAKE",\s*)"rdma"',
    r'\1os.environ.get("MOONCAKE_PROTOCOL", "rdma")',
    src,
)
if n == 0:
    print(f"[mooncake-protocol] WARN: P2PHANDSHAKE/rdma pattern not found in {path}; "
          "upstream layout changed — inspect manually.", file=sys.stderr)
    sys.exit(0)
if "import os" not in new:
    new = "import os\n" + new
open(path, "w", encoding="utf-8").write(new)
print(f"[mooncake-protocol] patched {n} site(s): {path}")
PYEOF
}

SGLANG_PKG=$(python3 -c "import sglang, os; print(os.path.dirname(sglang.__file__))")
log "sglang package dir: ${SGLANG_PKG}"
patch_mooncake_protocol "${SGLANG_PKG}/srt/distributed/device_communicators/mooncake_transfer_engine.py"
patch_mooncake_protocol "${SGLANG_PKG}/srt/model_executor/model_runner.py"
grep -q 'MOONCAKE_PROTOCOL' "${SGLANG_PKG}/srt/distributed/device_communicators/mooncake_transfer_engine.py"
grep -q 'MOONCAKE_PROTOCOL' "${SGLANG_PKG}/srt/model_executor/model_runner.py"
# Validate ModelRunner import on GPU nodes. Fail on sgl_kernel / deep_gemm ABI issues;
# only skip when libcuda is unavailable (CPU-only build host).
python3 - <<'PYEOF'
import sys

try:
    from sglang.srt.model_executor.model_runner import ModelRunner
    print("ModelRunner import OK")
except (RuntimeError, ImportError, OSError) as e:
    err = str(e)
    if any(x in err for x in ("sgl_kernel", "common_ops", "c10_cuda_check", "deep_gemm", "libcudart")):
        print(f"FATAL: ModelRunner import failed: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
    if "libcuda" in err:
        print(f"ModelRunner import skipped (no GPU driver): {type(e).__name__}: {e}")
    else:
        raise
PYEOF

# Also patch the editable git checkout if present (some scripts cd into it).
if [ -d /sgl-workspace/sglang/python/sglang ]; then
    patch_mooncake_protocol /sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
    patch_mooncake_protocol /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py
    log "Also patched /sgl-workspace/sglang"
fi
python3 -c "import sglang; print('sglang', sglang.__version__)"

# ---------------------------------------------------------------------------
# 5. Megatron-LM -> 1dcf0dafa (training side; skip with MEGATRON_UPGRADE=0)
# ---------------------------------------------------------------------------
if [ "${MEGATRON_UPGRADE}" = "1" ]; then
    MEGATRON_DIR="${MEGATRON_DIR:-}"
    if [ -z "${MEGATRON_DIR}" ]; then
        # Locate the editable Megatron-LM checkout from the installed package.
        MEGATRON_DIR=$(python3 - <<'PYEOF'
import os
try:
    import megatron.core as mc
    # editable installs put the repo root two levels above megatron/core
    p = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(mc.__file__))))
    print(p if os.path.isdir(os.path.join(p, ".git")) else "")
except Exception:
    print("")
PYEOF
)
    fi
    # Fallbacks to common clone locations.
    for cand in "${MEGATRON_DIR}" /root/Megatron-LM /opt/Megatron-LM /workspace/Megatron-LM /sgl-workspace/Megatron-LM; do
        if [ -n "${cand}" ] && [ -d "${cand}/.git" ]; then MEGATRON_DIR="${cand}"; break; fi
    done
    if [ -n "${MEGATRON_DIR}" ] && [ -d "${MEGATRON_DIR}/.git" ]; then
        log "Upgrading Megatron-LM at ${MEGATRON_DIR} -> ${MEGATRON_COMMIT}"
        cd "${MEGATRON_DIR}"
        git fetch origin
        if [ -n "$(git status --porcelain)" ]; then
            log "WARN: discarding local Megatron-LM modifications (pinned upgrade to ${MEGATRON_COMMIT})"
        fi
        git checkout -f "${MEGATRON_COMMIT}"
        git submodule update --init --recursive || true
        pip3 install -e . --no-build-isolation
        python3 -c "import megatron.core; print('megatron.core OK', getattr(megatron.core, '__version__', 'n/a'))"
        log "Megatron HEAD=$(git rev-parse HEAD)"
    else
        echo "WARN: Megatron-LM git checkout not found; set MEGATRON_DIR=/path/to/Megatron-LM and re-run, or MEGATRON_UPGRADE=0 to skip." >&2
    fi
else
    log "MEGATRON_UPGRADE=0 -> skipping Megatron upgrade"
fi

log "=== BUILD OK (sglang ${SGLANG_VERSION}, mooncake EFA, sglang_router fork, megatron ${MEGATRON_COMMIT}) ==="
