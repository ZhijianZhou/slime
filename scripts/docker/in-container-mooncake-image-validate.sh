#!/usr/bin/env bash
# Validate the final slime PD-v2 mooncake image (commit target:
#   085995317762.dkr.ecr.ap-southeast-3.amazonaws.com/youtu-agent:slime-nightly-dev-20260530a-efa-swe-mooncake
# ).
#
# Runs INSIDE the container. Three concerns (per operator request):
#
#   A. The OFFICIAL slime v0.3.0 patches (docker/patch/latest/{megatron,sglang}.patch,
#      applied by the upstream nightly Dockerfile) are still present in the image.
#   B. The mooncake EFA adaptation from BUILD-PD-V2-MOONCAKE-SOP.md /
#      phase-c-mooncake-reproduction (EFA engine.so + MOONCAKE_PROTOCOL backport)
#      coexists with the official patches WITHOUT conflict (same files stay valid
#      Python, both sets of markers present, EFA engine initialises on hardware).
#   C. Every import package slime v0.3.0 depends on (requirements.txt + the native
#      training/serving stack) loads cleanly.
#
# Exit 0 = all required checks pass; non-zero = at least one required check failed.
#
# Env overrides:
#   MOONCAKE_REF, MEGATRON_COMMIT, SGLANG_VERSION, RUN_EFA_RUNTIME (default 1)
set -uo pipefail

log()  { echo "[validate] $*"; }
PASS=0; FAIL=0; WARN=0
pass() { PASS=$((PASS+1)); echo "[validate] PASS: $*"; }
fail() { FAIL=$((FAIL+1)); echo "[validate] FAIL: $*" >&2; }
warn() { WARN=$((WARN+1)); echo "[validate] WARN: $*"; }

MEGATRON_COMMIT="${MEGATRON_COMMIT:-1dcf0dafa884ad52ffb243625717a3471643e087}"
SGLANG_VERSION="${SGLANG_VERSION:-0.5.12.post1}"
MOONCAKE_REF="${MOONCAKE_REF:-de19e8fbdf408d1aaf4d4d2a715538ce6658c835}"
RUN_EFA_RUNTIME="${RUN_EFA_RUNTIME:-1}"

# Resolve the (editable) sglang + megatron source trees actually loaded at runtime.
SGLANG_PKG=$(python3 -c "import sglang, os; print(os.path.dirname(sglang.__file__))" 2>/dev/null || true)
MEGATRON_DIR=$(python3 - <<'PYEOF' 2>/dev/null || true
import os
try:
    import megatron.core as mc
    p = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(mc.__file__))))
    print(p if os.path.isdir(os.path.join(p, ".git")) else "")
except Exception:
    print("")
PYEOF
)
for cand in "${MEGATRON_DIR}" /root/Megatron-LM /opt/Megatron-LM /workspace/Megatron-LM /sgl-workspace/Megatron-LM; do
    if [ -n "${cand}" ] && [ -d "${cand}" ]; then MEGATRON_DIR="${cand}"; break; fi
done

# grep helper: marker present in file -> pass, else fail
need_in() { # <label> <file> <grep-pattern>
    local label="$1" file="$2" pat="$3"
    if [ -f "$file" ] && grep -qF -- "$pat" "$file"; then
        pass "${label}"
    else
        fail "${label} (missing '${pat}' in ${file})"
    fi
}

# ===========================================================================
# A. OFFICIAL MEGATRON PATCH (docker/patch/latest/megatron.patch markers)
# ===========================================================================
validate_megatron_patch() {
    log "=== A. Official Megatron patch ==="
    if [ -z "${MEGATRON_DIR}" ] || [ ! -d "${MEGATRON_DIR}" ]; then
        fail "Megatron-LM source dir not found"; return
    fi
    pass "Megatron-LM source dir ${MEGATRON_DIR}"

    local head; head=$(git -C "${MEGATRON_DIR}" rev-parse HEAD 2>/dev/null || true)
    if [ "${head}" = "${MEGATRON_COMMIT}" ]; then pass "Megatron HEAD ${head}";
    else fail "Megatron HEAD ${head} (expected ${MEGATRON_COMMIT})"; fi

    # distributed_data_parallel CPU-backup knobs (patch-only symbol)
    need_in "megatron: disable_grad_buffers_cpu_backup" \
        "${MEGATRON_DIR}/megatron/core/distributed/distributed_data_parallel.py" \
        "disable_grad_buffers_cpu_backup"
    # post_self/mlp layernorm submodules (patch-only)
    need_in "megatron: post_self_attn_layernorm in transformer_layer" \
        "${MEGATRON_DIR}/megatron/core/transformer/transformer_layer.py" \
        "post_self_attn_layernorm"
    need_in "megatron: post_mlp_layernorm in transformer_config" \
        "${MEGATRON_DIR}/megatron/core/transformer/transformer_config.py" \
        "post_mlp_layernorm"
    # slime routing-replay hook injected into mcore router (patch-only cross-import)
    need_in "megatron: slime.utils.routing_replay in moe_utils" \
        "${MEGATRON_DIR}/megatron/core/transformer/moe/moe_utils.py" \
        "slime.utils.routing_replay"
    need_in "megatron: register_routing_replay in router" \
        "${MEGATRON_DIR}/megatron/core/transformer/moe/router.py" \
        "register_routing_replay"
    # checkpoint load tolerance (patch-only weights_only=False)
    need_in "megatron: weights_only=False in dist_checkpointing common" \
        "${MEGATRON_DIR}/megatron/core/dist_checkpointing/strategies/common.py" \
        "weights_only=False"
}

# ===========================================================================
# B. OFFICIAL SGLANG PATCH (docker/patch/latest/sglang.patch markers)
#    Notably the Option-B mooncake MR re-register (release/resume) lives HERE.
# ===========================================================================
validate_sglang_patch() {
    log "=== B. Official SGLang patch ==="
    if [ -z "${SGLANG_PKG}" ]; then fail "sglang package dir not resolved"; return; fi
    pass "sglang package dir ${SGLANG_PKG}"

    local ver; ver=$(python3 -c "import sglang; print(sglang.__version__)" 2>/dev/null || true)
    if [ "${ver}" = "${SGLANG_VERSION}" ]; then pass "sglang version ${ver}";
    else fail "sglang version ${ver} (expected ${SGLANG_VERSION})"; fi

    # mooncake MR re-register (Option B) — the L0-root fix baked into the patch
    need_in "sglang: deregister_buffer_to_engine in mooncake/conn.py" \
        "${SGLANG_PKG}/srt/disaggregation/mooncake/conn.py" \
        "deregister_buffer_to_engine"
    need_in "sglang: release_memory_occupation in disaggregation/decode.py" \
        "${SGLANG_PKG}/srt/disaggregation/decode.py" \
        "release_memory_occupation"
    need_in "sglang: resume_memory_occupation in disaggregation/prefill.py" \
        "${SGLANG_PKG}/srt/disaggregation/prefill.py" \
        "resume_memory_occupation"
    # delta-weight update path added by the patch to model_runner.py
    need_in "sglang: _apply_delta in model_runner.py" \
        "${SGLANG_PKG}/srt/model_executor/model_runner.py" \
        "_apply_delta"
    need_in "sglang: DeltaSpec import in model_runner.py" \
        "${SGLANG_PKG}/srt/model_executor/model_runner.py" \
        "DeltaSpec"
}

# ===========================================================================
# C. MOONCAKE EFA ADAPTATION + COEXISTENCE (SOP / phase-c)
# ===========================================================================
validate_mooncake_adaptation() {
    log "=== C. Mooncake EFA adaptation + coexistence ==="

    # C1. EFA-built engine.so (not the 3.8MB stock RDMA wheel)
    local so; so=$(ls /opt/Mooncake/mooncake-wheel/mooncake/engine.cpython-*.so 2>/dev/null | head -1 || true)
    if [ -z "${so}" ]; then
        fail "mooncake engine.cpython-*.so not found under /opt/Mooncake"
    else
        local size tr; size=$(stat -c%s "${so}")
        tr=$(nm -D "${so}" 2>/dev/null | grep -c EfaTransport || true)
        if [ "${size}" -gt 30000000 ]; then pass "mooncake engine.so ${size}B > 30MB (EFA build)";
        else fail "mooncake engine.so ${size}B <= 30MB (stale RDMA wheel?)"; fi
        if [ "${tr}" -ge 5 ]; then pass "mooncake engine.so EfaTransport refs ${tr} >= 5";
        else fail "mooncake engine.so EfaTransport refs ${tr} < 5"; fi
        if grep -Fq "EfaTransport: Initialized EFA device" < <(strings "${so}" 2>/dev/null); then
            pass "mooncake engine.so has EfaTransport init string"
        else
            fail "mooncake engine.so missing EfaTransport init string"
        fi
    fi
    local origin; origin=$(python3 -c "import importlib.util; s=importlib.util.find_spec('mooncake.engine'); print((s.origin or '') if s else '')" 2>/dev/null || true)
    if [[ "${origin}" == *"/opt/Mooncake"* ]]; then pass "mooncake.engine -> ${origin}";
    else fail "mooncake.engine -> ${origin:-<missing>} (expected /opt/Mooncake EFA build)"; fi
    # no stale <10MB engine.so shadowing on sys.path
    local stale; stale=$(find /usr/local/lib/python3.12/dist-packages -maxdepth 2 -name 'engine*.so' -size -10M 2>/dev/null | head -1 || true)
    if [ -z "${stale}" ]; then pass "no stale <10MB engine.so under dist-packages";
    else fail "stale small engine.so on sys.path: ${stale}"; fi

    # C2. MOONCAKE_PROTOCOL backport (PR #25083) present in BOTH files
    need_in "mooncake-patch: MOONCAKE_PROTOCOL in mooncake_transfer_engine.py" \
        "${SGLANG_PKG}/srt/distributed/device_communicators/mooncake_transfer_engine.py" \
        "MOONCAKE_PROTOCOL"
    need_in "mooncake-patch: MOONCAKE_PROTOCOL in model_runner.py" \
        "${SGLANG_PKG}/srt/model_executor/model_runner.py" \
        "MOONCAKE_PROTOCOL"

    # C3. COEXISTENCE: model_runner.py carries BOTH the official patch (_apply_delta)
    #     AND the mooncake protocol patch (MOONCAKE_PROTOCOL) in one valid file.
    local mr="${SGLANG_PKG}/srt/model_executor/model_runner.py"
    if [ -f "${mr}" ] && grep -qF "_apply_delta" "${mr}" && grep -qF "MOONCAKE_PROTOCOL" "${mr}"; then
        pass "coexistence: model_runner.py has BOTH official (_apply_delta) and mooncake (MOONCAKE_PROTOCOL) edits"
    else
        fail "coexistence: model_runner.py missing one of {_apply_delta, MOONCAKE_PROTOCOL}"
    fi
    # No leftover merge-conflict markers anywhere in the two patched trees.
    local conflicts=0
    for d in "${SGLANG_PKG}" "${MEGATRON_DIR}"; do
        [ -n "${d}" ] && [ -d "${d}" ] || continue
        if grep -RIlq -e '^<<<<<<< ' -e '^>>>>>>> ' "${d}" 2>/dev/null; then conflicts=1; fi
    done
    if [ "${conflicts}" -eq 0 ]; then pass "no merge-conflict markers in sglang/megatron trees";
    else fail "merge-conflict markers found in patched trees"; fi

    # C4. The patched files compile as valid Python (no syntax breakage from stacking edits).
    python3 - <<PYEOF
import py_compile, sys
pkg = r"${SGLANG_PKG}"
files = [
    pkg + "/srt/model_executor/model_runner.py",
    pkg + "/srt/distributed/device_communicators/mooncake_transfer_engine.py",
    pkg + "/srt/disaggregation/mooncake/conn.py",
    pkg + "/srt/disaggregation/decode.py",
    pkg + "/srt/disaggregation/prefill.py",
]
bad = []
for f in files:
    try:
        py_compile.compile(f, doraise=True)
    except Exception as e:
        bad.append(f"{f}: {e}")
if bad:
    print("PYCOMPILE_FAIL")
    for b in bad: print("  ", b)
    sys.exit(1)
print("PYCOMPILE_OK")
PYEOF
    if [ $? -eq 0 ]; then pass "patched sglang files py_compile OK";
    else fail "patched sglang files failed py_compile (stacked edits broke syntax)"; fi

    # C5. import the patched mooncake transfer-engine wrapper (proves edit + deps load)
    if python3 -c "from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import MooncakeTransferEngine; print('ok')" >/dev/null 2>&1; then
        pass "import MooncakeTransferEngine wrapper OK"
    else
        fail "import MooncakeTransferEngine wrapper failed"
    fi

    # C6. ModelRunner imports (proves official + mooncake edits + full kernel stack load together)
    if python3 -c "from sglang.srt.model_executor.model_runner import ModelRunner; print('ok')" >/dev/null 2>&1; then
        pass "import ModelRunner OK (official + mooncake patches load together)"
    else
        fail "import ModelRunner failed (patch/kernel/dep regression)"
    fi

    # C7. Mooncake HEAD pin
    local mh; mh=$(git -C /opt/Mooncake rev-parse HEAD 2>/dev/null || true)
    if [ "${mh}" = "${MOONCAKE_REF}" ]; then pass "Mooncake HEAD ${mh}";
    else warn "Mooncake HEAD ${mh:-<none>} (expected ${MOONCAKE_REF})"; fi

    # C8. Runtime EFA init (only meaningful on EFA hardware; warn if no devices)
    if [ "${RUN_EFA_RUNTIME}" = "1" ]; then
        EFA_LIB=/opt/amazon/efa/lib64; [ -e "$EFA_LIB/libfabric.so.1" ] || EFA_LIB=/opt/amazon/efa/lib
        out=$(LD_LIBRARY_PATH="${EFA_LIB}:${LD_LIBRARY_PATH:-}" MOONCAKE_PROTOCOL=efa \
              FI_HMEM_CUDA_USE_DMABUF=1 FI_HMEM=cuda python3 - <<'PYEOF' 2>&1
import os
try:
    from mooncake.engine import TransferEngine
    e = TransferEngine()
    rc = e.initialize(os.environ.get("HOSTNAME","127.0.0.1"), "P2PHANDSHAKE",
                      os.environ.get("MOONCAKE_PROTOCOL","rdma"), "")
    print("INIT_RC", rc)
except Exception as ex:
    print("INIT_EXC", repr(ex))
PYEOF
)
        if echo "${out}" | grep -q "EfaTransport: Initialized EFA device" && echo "${out}" | grep -q "INIT_RC 0"; then
            pass "runtime: mooncake EFA TransferEngine initialised (rc=0)"
        elif echo "${out}" | grep -q "INIT_RC 0"; then
            warn "runtime: mooncake initialised rc=0 but no EFA-device line (non-EFA host?)"
        else
            warn "runtime: mooncake EFA init not confirmed on this host (no EFA devices?): $(echo "${out}" | tail -1)"
        fi
    else
        log "RUN_EFA_RUNTIME=0 -> skipping runtime EFA init check"
    fi
}

# ===========================================================================
# D. SLIME v0.3.0 IMPORTS (requirements.txt + native stack)
# ===========================================================================
validate_slime_imports() {
    log "=== D. slime v0.3.0 imports ==="
    python3 - <<'PYEOF'
import importlib, sys

# requirements.txt package -> import name (where they differ)
req_imports = {
    "slime": "slime",
    "accelerate": "accelerate",
    "anthropic": "anthropic",
    "blobfile": "blobfile",
    "datasets": "datasets",
    "e2b": "e2b",
    "fasttext": "fasttext",          # fasttext-wheel
    "httpx": "httpx",
    "aiohttp": "aiohttp",
    "mcp": "mcp",
    "memray": "memray",
    "numba": "numba",
    "omegaconf": "omegaconf",
    "openai": "openai",
    "agents": "agents",             # openai-agents
    "PIL": "PIL",                    # pillow
    "pylatexenc": "pylatexenc",
    "yaml": "yaml",                  # pyyaml
    "qwen_vl_utils": "qwen_vl_utils",
    "ray": "ray",
    "ring_flash_attn": "ring_flash_attn",
    "safetensors": "safetensors",
    "sglang_router": "sglang_router",
    "swebench": "swebench",
    "tensorboard": "tensorboard",
    "transformers": "transformers",
    "wandb": "wandb",
}
# native training/serving stack (slime v0.3.0 backends)
native_imports = {
    "torch": "torch",
    "sglang": "sglang",
    "sgl_kernel": "sgl_kernel",
    "deep_gemm": "deep_gemm",
    "megatron.core": "megatron.core",
    "mooncake.engine": "mooncake.engine",
    "transformer_engine": "transformer_engine",
    "flash_attn": "flash_attn",
    "torch_memory_saver": "torch_memory_saver",
    "numpy": "numpy",
    "apex": "apex",
}

failures = []
def check(group, mapping):
    print(f"  -- {group} --")
    for label, mod in mapping.items():
        try:
            importlib.import_module(mod)
            print(f"    OK   {label}")
        except Exception as e:
            print(f"    FAIL {label}: {type(e).__name__}: {e}")
            failures.append(label)

check("requirements.txt", req_imports)
check("native stack", native_imports)

# numpy must be 1.x for megatron
try:
    import numpy as np
    if int(np.__version__.split(".")[0]) >= 2:
        print(f"    FAIL numpy<2: got {np.__version__}")
        failures.append("numpy<2")
    else:
        print(f"    OK   numpy<2 ({np.__version__})")
except Exception as e:
    print(f"    FAIL numpy<2 check: {e}")
    failures.append("numpy<2")

if failures:
    print("IMPORT_FAILURES:", ",".join(failures))
    sys.exit(1)
print("ALL_IMPORTS_OK")
PYEOF
    if [ $? -eq 0 ]; then pass "all slime v0.3.0 imports load";
    else fail "one or more slime v0.3.0 imports failed (see FAIL lines above)"; fi
}

main() {
    log "Starting final-image validation"
    validate_megatron_patch
    validate_sglang_patch
    validate_mooncake_adaptation
    validate_slime_imports
    echo
    log "=== Summary: ${PASS} passed, ${FAIL} failed, ${WARN} warnings ==="
    if [ "${FAIL}" -eq 0 ]; then log "VALIDATE OK"; exit 0; fi
    log "VALIDATE FAILED (${FAIL} required check(s))"; exit 1
}
main "$@"
