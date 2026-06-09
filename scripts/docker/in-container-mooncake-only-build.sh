#!/usr/bin/env bash
# Mooncake-EFA-only build for the slime-nightly-dev-20260530a-efa-swe base image.
#
# Unlike in-container-pd-v2-mooncake-build.sh (which also (re)installs sglang /
# sglang-kernel / sgl-deep-gemm / sglang_router / Megatron), this script ONLY:
#   1. Builds the Mooncake transfer engine USE_EFA=ON and replaces the stock
#      ~3.8MB RDMA-only wheel shipped in the base image.
#   2. Backports SGLang PR #25083 (MOONCAKE_PROTOCOL env) into the two hard-coded
#      "rdma" call sites.
#
# Rationale: the 20260530a-efa-swe image already ships the exact target versions
#   - sglang 0.5.12.post1, sglang-kernel 0.4.2.post2+cu129, sgl-deep-gemm 0.1.0+cu129
#   - sglang_router 0.3.2+slime, Megatron 1dcf0dafa, torch 2.11.0+cu129 (cuda 12.9)
# so per the operator's instruction we MUST NOT touch cuda / sglang / slime deps.
# Only mooncake (stock = RDMA-only) and the protocol patch are missing.
#
# Differences vs the AL2023 reference (phase-c) that this script accounts for:
#   - Base OS is Ubuntu 24.04 (not Amazon Linux 2023) -> use upstream dependencies.sh.
#   - sglang is an EDITABLE checkout at /sgl-workspace/sglang/python/sglang
#     (not pip dist-packages) -> patch path resolved dynamically via `import sglang`.
#   - stock mooncake lives at /usr/local/lib/python3.12/dist-packages/mooncake/engine.so
#     (named engine.so, not engine.cpython-*.so).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

log() { echo "[mooncake-only-build] $*"; }

MOONCAKE_REF="${MOONCAKE_REF:-de19e8fbdf408d1aaf4d4d2a715538ce6658c835}"  # W30 verified pin
GO_VERSION="${GO_VERSION:-1.23.4}"

# ---------------------------------------------------------------------------
# Dependencies (Ubuntu 24.04 -> upstream dependencies.sh supports apt path)
# ---------------------------------------------------------------------------
install_mooncake_dependencies() {
    local repo_root="$1"
    if [ -f /etc/os-release ]; then
        # shellcheck disable=SC1091
        . /etc/os-release
        if [ "${ID:-}" = "amzn" ]; then
            log "Amazon Linux path not expected on this image; aborting (expected Ubuntu)"
            exit 1
        fi
    fi
    log "Ubuntu detected — running Mooncake dependencies.sh -y"
    cd "${repo_root}"
    bash dependencies.sh -y
}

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
cd /opt/Mooncake
mkdir -p build && cd build
cmake .. -DUSE_EFA=ON -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
make -j"$(nproc)"

log "Purging stock mooncake wheel (~3.8MB RDMA-only engine.so shadows EFA build)"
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
EFA_TR=$(nm -D "$SO" 2>/dev/null | grep -c EfaTransport || true)
log "engine.so: $SO size=$SIZE EfaTransport=$EFA_TR"
[ "$SIZE" -gt 30000000 ] || { echo "FATAL: engine.so < 30MB (stale RDMA wheel?)"; exit 1; }
[ "$EFA_TR" -ge 5 ] || { echo "FATAL: EfaTransport < 5 (not USE_EFA=ON build)"; exit 1; }
# grep -q + pipefail -> SIGPIPE(141); use process substitution instead
if ! grep -Fq "EfaTransport: Initialized EFA device" < <(strings "$SO" 2>/dev/null); then
    echo "FATAL: EfaTransport init string missing"; exit 1
fi
python3 -c "import importlib.util; s=importlib.util.find_spec('mooncake.engine'); assert s and '/opt/Mooncake' in (s.origin or ''), s; print('mooncake.engine ->', s.origin)"

# ---------------------------------------------------------------------------
# 2. PR #25083 backport — honour MOONCAKE_PROTOCOL at the two hard-coded
#    "rdma" call sites. Idempotent; handles both same-line and multi-line forms.
#    Targets the EDITABLE checkout resolved via `import sglang`.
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

python3 -c "import sglang; print('sglang', sglang.__version__)"
log "=== BUILD OK (mooncake EFA + MOONCAKE_PROTOCOL patch; sglang/kernel/router/megatron untouched) ==="
