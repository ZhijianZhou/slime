#!/usr/bin/env bash
# Apply SGLang PR #25083 patches only (mooncake already built in /opt/Mooncake).
set -euo pipefail

SGLANG_PKG=$(python3 -c "import sglang, os; print(os.path.dirname(sglang.__file__))")
cp /tmp/sglang-patches/mooncake_transfer_engine.py \
   "${SGLANG_PKG}/srt/distributed/device_communicators/mooncake_transfer_engine.py"
cp /tmp/sglang-patches/model_runner.py \
   "${SGLANG_PKG}/srt/model_executor/model_runner.py"

if [ -d /sgl-workspace/sglang/python/sglang ]; then
    cp /tmp/sglang-patches/mooncake_transfer_engine.py \
       /sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
    cp /tmp/sglang-patches/model_runner.py \
       /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py
fi

grep -q MOONCAKE_PROTOCOL "${SGLANG_PKG}/srt/distributed/device_communicators/mooncake_transfer_engine.py"
python3 -c "import importlib.util; s=importlib.util.find_spec('mooncake.engine'); print('mooncake', s.origin)"
python3 -c "import sglang; print('sglang', sglang.__version__)"
echo "PATCH OK"
