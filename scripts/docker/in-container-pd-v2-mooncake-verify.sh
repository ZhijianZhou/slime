#!/usr/bin/env bash
# Verify PD-v2 mooncake stack inside a build container (post in-container-pd-v2-mooncake-build.sh).
#
# Usage (inside container):
#   bash /tmp/in-container-pd-v2-mooncake-verify.sh
#
# From host:
#   CONTAINER_ID=<id> bash scripts/docker/verify-pd-v2-mooncake-in-container.sh
#
# Exit 0 = all required checks passed; non-zero = at least one required check failed.
set -euo pipefail

log() { echo "[pd-v2-mooncake-verify] $*"; }

SGLANG_VERSION="${SGLANG_VERSION:-0.5.12.post1}"
if [ -z "${SGLANG_KERNEL_VERSION:-}" ]; then
    _torch_ver=$(python3 -c "import torch; print(torch.__version__.split('+')[0])" 2>/dev/null || true)
    case "${_torch_ver}" in
        2.11.*|2.12.*)
            SGLANG_KERNEL_VERSION="0.4.2.post2"
            ;;
        *)
            SGLANG_KERNEL_VERSION="0.4.1"
            ;;
    esac
fi
SGL_DEEP_GEMM_VERSION="${SGL_DEEP_GEMM_VERSION:-0.1.0}"
MOONCAKE_REF="${MOONCAKE_REF:-de19e8fbdf408d1aaf4d4d2a715538ce6658c835}"
MEGATRON_COMMIT="${MEGATRON_COMMIT:-1dcf0dafa884ad52ffb243625717a3471643e087}"
MEGATRON_VERIFY="${MEGATRON_VERIFY:-1}"
ENGINE_SO_MIN_BYTES="${ENGINE_SO_MIN_BYTES:-30000000}"
ENGINE_SO_EFA_SYMS_MIN="${ENGINE_SO_EFA_SYMS_MIN:-50}"
ENGINE_SO_EFA_TRANSPORT_MIN="${ENGINE_SO_EFA_TRANSPORT_MIN:-5}"

PASS=0
FAIL=0
WARN=0

pass() { PASS=$((PASS + 1)); log "PASS: $*"; }
fail() { FAIL=$((FAIL + 1)); log "FAIL: $*" >&2; }
warn() { WARN=$((WARN + 1)); log "WARN: $*"; }

pip_pkg_version() {
    local name="$1"
    pip3 show "$name" 2>/dev/null | awk -F': ' '/^Version:/{print $2; exit}'
}

# CUDA wheel builds append local tags like +cu130; compare the base pin only.
normalize_pkg_version() {
    local ver="$1"
    ver="${ver%%+*}"
    echo "${ver}"
}

version_matches() {
    local actual="$1"
    local expected="$2"
    [ "$(normalize_pkg_version "${actual}")" = "$(normalize_pkg_version "${expected}")" ]
}

# ---------------------------------------------------------------------------
# 1. SGLang / kernel / deep-gemm / router
# ---------------------------------------------------------------------------
verify_sglang_stack() {
    log "=== SGLang stack ==="

    local sglang_ver
    sglang_ver=$(python3 -c "import sglang; print(sglang.__version__)")
    if [ "${sglang_ver}" = "${SGLANG_VERSION}" ]; then
        pass "sglang version ${sglang_ver}"
    else
        fail "sglang version ${sglang_ver} (expected ${SGLANG_VERSION})"
    fi

    if pip_pkg_version sgl-kernel >/dev/null 2>&1; then
        fail "legacy sgl-kernel still installed (conflicts with sglang-kernel; pip uninstall -y sgl-kernel)"
    else
        pass "no legacy sgl-kernel package"
    fi

    local kernel_ver torch_cuda expected_tag
    kernel_ver=$(pip_pkg_version sglang-kernel || true)
    torch_cuda=$(python3 -c "import torch; print(torch.version.cuda or '')")
    case "${torch_cuda}" in
        13.*) expected_tag="cu130" ;;
        12.*) expected_tag="cu129" ;;
        *)    expected_tag="cu129" ;;
    esac
    if [ -z "${kernel_ver}" ]; then
        fail "sglang-kernel not installed"
    elif ! version_matches "${kernel_ver}" "${SGLANG_KERNEL_VERSION}"; then
        fail "sglang-kernel ${kernel_ver} (expected ${SGLANG_KERNEL_VERSION})"
    elif [[ "${kernel_ver}" == *"+"* ]]; then
        # Newer wheels (e.g. 0.4.2.post2+cu129) embed the CUDA variant in pip metadata.
        if [[ "${kernel_ver}" == *"${expected_tag}"* ]]; then
            pass "sglang-kernel ${kernel_ver} matches torch.cuda=${torch_cuda}"
        else
            fail "sglang-kernel ${kernel_ver} mismatches torch.cuda=${torch_cuda} (expected +${expected_tag})"
        fi
    else
        # 0.4.1 from cu129 index ships as plain "0.4.1" (no +cu129 suffix); rely on import test below.
        pass "sglang-kernel ${kernel_ver} (no +cu tag in metadata; torch.cuda=${torch_cuda})"
    fi
    if python3 -c "import sgl_kernel" >/dev/null 2>&1; then
        pass "import sgl_kernel OK"
    else
        fail "import sgl_kernel failed (torch/kernel ABI mismatch? try sglang-kernel==0.4.1 on torch 2.9.x)"
    fi
    if python3 -c "from sglang.srt.model_executor.model_runner import ModelRunner" >/dev/null 2>&1; then
        pass "ModelRunner import OK"
    else
        fail "ModelRunner import failed (run on a GPU container to validate full stack)"
    fi

    local deep_gemm_ver
    deep_gemm_ver=$(pip_pkg_version sgl-deep-gemm || true)
    if [ -z "${deep_gemm_ver}" ]; then
        warn "sgl-deep-gemm not installed (JIT deep_gemm disabled at runtime)"
    elif ! version_matches "${deep_gemm_ver}" "${SGL_DEEP_GEMM_VERSION}"; then
        fail "sgl-deep-gemm ${deep_gemm_ver} (expected ${SGL_DEEP_GEMM_VERSION})"
    else
        local torch_cuda expected_tag
        torch_cuda=$(python3 -c "import torch; print(torch.version.cuda or '')")
        case "${torch_cuda}" in
            13.*) expected_tag="cu130" ;;
            12.*) expected_tag="cu129" ;;
            *)    expected_tag="cu129" ;;
        esac
        if [[ "${deep_gemm_ver}" == *"${expected_tag}"* ]]; then
            pass "sgl-deep-gemm ${deep_gemm_ver} matches torch.cuda=${torch_cuda}"
        else
            fail "sgl-deep-gemm ${deep_gemm_ver} mismatches torch.cuda=${torch_cuda} (expected +${expected_tag})"
        fi
        if python3 -c "import deep_gemm" >/dev/null 2>&1; then
            pass "import deep_gemm OK"
        else
            fail "import deep_gemm failed (check libcudart vs wheel CUDA tag, e.g. cu130 needs libcudart.so.13)"
        fi
    fi

    local router_ver
    router_ver=$(python3 -c "import sglang_router; print(sglang_router.__version__)")
    if [[ "${router_ver}" == *slime* ]]; then
        pass "sglang_router ${router_ver} (slime fork)"
    else
        fail "sglang_router ${router_ver} (expected slime fork in __version__)"
    fi
}

# ---------------------------------------------------------------------------
# 2. Mooncake EFA transfer engine
# ---------------------------------------------------------------------------
verify_mooncake_efa() {
    log "=== Mooncake EFA engine ==="

    if [ ! -d /opt/Mooncake/.git ]; then
        fail "Mooncake source missing at /opt/Mooncake"
        return
    fi

    local mooncake_head
    mooncake_head=$(git -C /opt/Mooncake rev-parse HEAD 2>/dev/null || true)
    if [ "${mooncake_head}" = "${MOONCAKE_REF}" ]; then
        pass "Mooncake HEAD ${mooncake_head}"
    else
        fail "Mooncake HEAD ${mooncake_head} (expected ${MOONCAKE_REF})"
    fi

    local so
    so=$(ls /opt/Mooncake/mooncake-wheel/mooncake/engine.cpython-*.so 2>/dev/null | head -1 || true)
    if [ -z "${so}" ]; then
        fail "engine.cpython-*.so not found under /opt/Mooncake/mooncake-wheel/mooncake/"
        return
    fi
    pass "engine.so path ${so}"

    local size efa_syms efa_tr
    size=$(stat -c%s "${so}")
    efa_syms=$(nm -D "${so}" 2>/dev/null | grep -ci efa || true)
    efa_tr=$(nm -D "${so}" 2>/dev/null | grep -c EfaTransport || true)
    log "engine.so metrics: size=${size} EFA_syms=${efa_syms} EfaTransport=${efa_tr}"

    if [ "${size}" -gt "${ENGINE_SO_MIN_BYTES}" ]; then
        pass "engine.so size ${size} > ${ENGINE_SO_MIN_BYTES}"
    else
        fail "engine.so size ${size} <= ${ENGINE_SO_MIN_BYTES} (stale RDMA wheel?)"
    fi

    if [ "${efa_syms}" -ge "${ENGINE_SO_EFA_SYMS_MIN}" ]; then
        pass "engine.so EFA symbols ${efa_syms} >= ${ENGINE_SO_EFA_SYMS_MIN}"
    else
        fail "engine.so EFA symbols ${efa_syms} < ${ENGINE_SO_EFA_SYMS_MIN}"
    fi

    if [ "${efa_tr}" -ge "${ENGINE_SO_EFA_TRANSPORT_MIN}" ]; then
        pass "engine.so EfaTransport refs ${efa_tr} >= ${ENGINE_SO_EFA_TRANSPORT_MIN}"
    else
        fail "engine.so EfaTransport refs ${efa_tr} < ${ENGINE_SO_EFA_TRANSPORT_MIN}"
    fi

    if grep -Fq "EfaTransport: Initialized EFA device" < <(strings "${so}" 2>/dev/null); then
        pass "engine.so contains EfaTransport init string"
    else
        fail "engine.so missing EfaTransport init string"
    fi

    local origin
    origin=$(python3 -c "
import importlib.util
s = importlib.util.find_spec('mooncake.engine')
print((s.origin or '') if s else '')
")
    if [[ "${origin}" == *"/opt/Mooncake"* ]]; then
        pass "mooncake.engine import -> ${origin}"
    else
        fail "mooncake.engine import -> ${origin:-<missing>} (expected /opt/Mooncake)"
    fi

    if pip_pkg_version mooncake-transfer-engine >/dev/null 2>&1 \
        || pip_pkg_version mooncake_transfer_engine >/dev/null 2>&1; then
        pass "mooncake-transfer-engine pip package present (editable build)"
    else
        fail "mooncake-transfer-engine pip package not found"
    fi

    # Stock RDMA-only wheel is ~3.8MB and shadows the EFA build if left on sys.path.
    local stale
    stale=$(find /usr/local/lib/python3.12/dist-packages -maxdepth 1 \
        -name 'engine.cpython-*.so' -size -10M 2>/dev/null | head -1 || true)
    if [ -n "${stale}" ]; then
        fail "stale small engine.so on sys.path: ${stale}"
    else
        pass "no stale <10MB engine.so under dist-packages"
    fi
}

# ---------------------------------------------------------------------------
# 3. MOONCAKE_PROTOCOL patch (PR #25083 backport)
# ---------------------------------------------------------------------------
verify_mooncake_protocol_patch() {
    log "=== MOONCAKE_PROTOCOL patch ==="

    local sglang_pkg
    sglang_pkg=$(python3 -c "import sglang, os; print(os.path.dirname(sglang.__file__))")
    pass "sglang package dir ${sglang_pkg}"

    local te_py="${sglang_pkg}/srt/distributed/device_communicators/mooncake_transfer_engine.py"
    local mr_py="${sglang_pkg}/srt/model_executor/model_runner.py"

    if [ -f "${te_py}" ] && grep -q 'MOONCAKE_PROTOCOL' "${te_py}"; then
        pass "MOONCAKE_PROTOCOL in mooncake_transfer_engine.py"
    else
        fail "MOONCAKE_PROTOCOL missing in ${te_py}"
    fi

    if [ -f "${mr_py}" ] && grep -q 'MOONCAKE_PROTOCOL' "${mr_py}"; then
        pass "MOONCAKE_PROTOCOL in model_runner.py"
    else
        fail "MOONCAKE_PROTOCOL missing in ${mr_py}"
    fi

    if [ -d /sgl-workspace/sglang/python/sglang ]; then
        local ws_te="/sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py"
        local ws_mr="/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py"
        if grep -q 'MOONCAKE_PROTOCOL' "${ws_te}" 2>/dev/null; then
            pass "MOONCAKE_PROTOCOL in /sgl-workspace/sglang mooncake_transfer_engine.py"
        else
            warn "MOONCAKE_PROTOCOL missing in ${ws_te} (optional git checkout)"
        fi
        if grep -q 'MOONCAKE_PROTOCOL' "${ws_mr}" 2>/dev/null; then
            pass "MOONCAKE_PROTOCOL in /sgl-workspace/sglang model_runner.py"
        else
            warn "MOONCAKE_PROTOCOL missing in ${ws_mr} (optional git checkout)"
        fi
    fi
}

# ---------------------------------------------------------------------------
# 4. Megatron-LM (training side)
# ---------------------------------------------------------------------------
verify_megatron() {
    if [ "${MEGATRON_VERIFY}" != "1" ]; then
        log "=== Megatron (skipped: MEGATRON_VERIFY=0) ==="
        return
    fi

    log "=== Megatron-LM ==="

    local megatron_dir=""
    megatron_dir=$(python3 - <<'PYEOF' || true
import os
try:
    import megatron.core as mc
    p = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(mc.__file__))))
    print(p if os.path.isdir(os.path.join(p, ".git")) else "")
except Exception:
    print("")
PYEOF
)
    for cand in "${megatron_dir}" /root/Megatron-LM /opt/Megatron-LM /workspace/Megatron-LM /sgl-workspace/Megatron-LM; do
        if [ -n "${cand}" ] && [ -d "${cand}/.git" ]; then
            megatron_dir="${cand}"
            break
        fi
    done

    if [ -z "${megatron_dir}" ] || [ ! -d "${megatron_dir}/.git" ]; then
        warn "Megatron-LM git checkout not found (set MEGATRON_VERIFY=0 to silence)"
        return
    fi

    local head
    head=$(git -C "${megatron_dir}" rev-parse HEAD)
    if [ "${head}" = "${MEGATRON_COMMIT}" ]; then
        pass "Megatron HEAD ${head}"
    else
        fail "Megatron HEAD ${head} (expected ${MEGATRON_COMMIT})"
    fi

    if python3 -c "import megatron.core" >/dev/null 2>&1; then
        local mc_ver
        mc_ver=$(python3 -c "import megatron.core; print(getattr(megatron.core, '__version__', 'n/a'))")
        pass "megatron.core import OK (${mc_ver})"
    else
        fail "megatron.core import failed"
    fi
}

# ---------------------------------------------------------------------------
main() {
    log "Starting verification"
    verify_sglang_stack
    verify_mooncake_efa
    verify_mooncake_protocol_patch
    verify_megatron

    echo
    log "=== Summary: ${PASS} passed, ${FAIL} failed, ${WARN} warnings ==="
    if [ "${FAIL}" -eq 0 ]; then
        log "VERIFY OK"
        exit 0
    fi
    log "VERIFY FAILED (${FAIL} required check(s))"
    exit 1
}

main "$@"
