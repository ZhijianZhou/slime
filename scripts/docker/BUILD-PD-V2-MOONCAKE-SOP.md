# PD-v2 Mooncake 镜像：基于现有 slime 容器的升级 SOP（v0.3.0 stack）

在 **不重建** 基础镜像（已含 EFA 1.48、UCCL-EP、nixl）的前提下，在运行中的容器内：

1. 编译 **Mooncake EFA Transfer Engine**（`USE_EFA=ON`，purge stock RDMA-only wheel）
2. 升级 **SGLang 0.5.10 → 0.5.12.post1**（+ `sglang-kernel 0.4.1`、`sgl-deep-gemm 0.1.0`；保守 pin，见下）
3. 安装 **slime sglang_router fork**（`zhuzilin/sgl-router v0.3.2-5f8d397`，承载 v0.3.0 移除 SlimeRouter 后的 PD 路由修复）
4. 升级 **Megatron-LM → `1dcf0dafa`**
5. 打入 **PR [#25083](https://github.com/sgl-project/sglang/pull/25083)** 补丁（`MOONCAKE_PROTOCOL`；**该 PR 截至 0.5.12.post1 仍未合并上游**，故必须 patch）
6. `docker commit` 推送到 ECR（**新 tag**，保留旧 `sgl0510` 可回滚）

参考实现：`scripts/docker/phase-c-mooncake-reproduction/`（Phase C 在 p5en 上已跑通的 mooncake PD 方案）。

> 版本来源：SGLang `v0.5.12.post1`、Megatron `1dcf0dafa`、sglang_router `v0.3.2-5f8d397`。
> **保守 pin**：slime 基础镜像 `torch 2.9.1+cu129` 使用 `sglang-kernel 0.4.1` + `cu129` wheels；
> `0.4.2.post2` 需 `torch>=2.11`，与当前训练镜像不兼容。

---

## 1. 目标镜像

| 项 | 值 |
|---|---|
| **基础镜像** | `085995317762.dkr.ecr.ap-southeast-3.amazonaws.com/youtu-agent:slime0401.h200.sweagent.efa1.48.0-pd-v2-mooncake-sgl0510` |
| **产出镜像** | `085995317762.dkr.ecr.ap-southeast-3.amazonaws.com/youtu-agent:slime0401.h200.sweagent.efa1.48.0-pd-v2-mooncake-sgl0512.post1` |
| **构建容器** | 由 `CONTAINER_ID` 指定（`sudo docker exec -ti <id> /bin/bash`） |

基础镜像已具备（对应 `phase-c` Dockerfile Stage 1）：

- `/opt/amazon/efa` + `aws-ofi-nccl`
- UCCL-EP（`USE_DMABUF=1`）
- `nixl-cu13`

本 SOP 在其上升级：Mooncake `USE_EFA=ON` + SGLang 0.5.12.post1 + sglang_router fork + Megatron + 协议补丁。

> CUDA / kernel 变体（保守方案，**不要手动覆盖**除非你知道后果）：
> - `torch.cuda=12.9` → wheel index `cu129`（`sglang-kernel` + `sgl-deep-gemm`）
> - `torch 2.9.x` → `sglang-kernel==0.4.1`（`0.4.2.post2` 与 torch 2.9 ABI 不兼容）
> - build 前会 `pip uninstall -y sgl-kernel`（旧包与 `sglang-kernel` 冲突）
> - commit 前必须 `import deep_gemm`、`import sgl_kernel`、`ModelRunner` 均成功（在 GPU 容器里 verify）

---

## 2. 与 phase-c-mooncake-reproduction 的对应关系

| phase-c 组件 | 本方案做法 |
|---|---|
| `docker/Dockerfile` Mooncake 段 | 容器内 `in-container-pd-v2-mooncake-build.sh`（同源 cmake 参数） |
| `sglang-patches/` PR #25083 | `cp` 到 **pip 安装的** `sglang` 路径（见下） |
| `manifests/configmap-phase-C-*.yaml` | K8s 部署时设置 env/启动参数（不在镜像内 bake） |

### 2.1 Mooncake 编译要点（来自 `Dockerfile` / `Dockerfile.mooncake-patch`）

```bash
MOONCAKE_REF=de19e8fbdf408d1aaf4d4d2a715538ce6658c835  # W30 verified pin
cmake .. -DUSE_EFA=ON -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
# 不要 -DWITH_EP（p5en EFA NO-GO）
```

**必须** 在安装自编译 wheel 之前 purge 基础镜像里的 stock mooncake（约 3.8MB `engine.so`，走 RDMA 而非 EFA）：

```bash
pip3 uninstall -y mooncake_transfer_engine_cuda13 mooncake_transfer_engine mooncake-transfer-engine
rm -rf /usr/local/lib/python3.12/dist-packages/mooncake ...
pip3 install -e /opt/Mooncake/mooncake-wheel --no-build-isolation
```

**验收**（build 时无 GPU，用静态检查）：

- `engine.cpython-*.so` **> 30MB**（EFA build 约 64MB）
- `nm -D engine.so | grep -ci efa` **≥ 50**
- `nm -D engine.so | grep -c EfaTransport` **≥ 5**
- `grep -Fq "EfaTransport: Initialized EFA device" < <(strings engine.so)`（勿用 `strings | grep -q` + `set -o pipefail`，会 SIGPIPE 误报失败）
- `importlib.util.find_spec('mooncake.engine').origin` 路径含 `/opt/Mooncake`

### 2.2 SGLang PR #25083 补丁

上游在 `mooncake_transfer_engine.py` 硬编码 `protocol="rdma"`；EFA 部署需 `MOONCAKE_PROTOCOL=efa`。

补丁文件：

- `phase-c-mooncake-reproduction/sglang-patches/mooncake_transfer_engine.py`
- `phase-c-mooncake-reproduction/sglang-patches/model_runner.py`

**slime 镜像使用 pip 安装的 sglang 0.5.12.post1**，目标路径为：

```text
/usr/local/lib/python3.12/dist-packages/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
/usr/local/lib/python3.12/dist-packages/sglang/srt/model_executor/model_runner.py
```

若存在 `/sgl-workspace/sglang`，建议 **同时** patch（部分脚本 `cd` 到该目录）。

验证：

```bash
grep MOONCAKE_PROTOCOL .../mooncake_transfer_engine.py
grep MOONCAKE_PROTOCOL .../model_runner.py
```

### 2.3 SGLang / router / Megatron 版本

```bash
# SGLang + kernel + deep-gemm（torch 2.9.1 → cu129 + kernel 0.4.1）
pip uninstall -y sgl-kernel
pip install --no-deps sglang==0.5.12.post1
pip install --no-deps --force-reinstall sglang-kernel==0.4.1 sgl-deep-gemm==0.1.0 \
  --index-url https://docs.sglang.ai/whl/cu129/
python3 -c "import deep_gemm; import sgl_kernel"
python3 -c "from sglang.srt.model_executor.model_runner import ModelRunner"  # GPU 容器必过

# slime sglang_router fork（PD 修复；替代已移除的 SlimeRouter）
pip install --force-reinstall \
  https://github.com/zhuzilin/sgl-router/releases/download/v0.3.2-5f8d397/sglang_router-0.3.2-cp38-abi3-manylinux_2_28_x86_64.whl
python -c "import sglang_router; assert 'slime' in sglang_router.__version__"

# Megatron-LM
cd <Megatron-LM> && git fetch origin && \
  git checkout 1dcf0dafa884ad52ffb243625717a3471643e087 && \
  pip install -e . --no-build-isolation
```

与 slime v0.3.0 (`build_conda.sh`) pin 一致。**PR #25083 截至 0.5.12.post1 仍未合并上游**
（已核实），故 `mooncake_transfer_engine.py` / `model_runner.py` 两处 `"rdma"` 仍需 patch；
`in-container-pd-v2-mooncake-build.sh` 内置幂等 patcher（支持单行/跨行写法）。

---

## 3. 一键构建（推荐）

在 **宿主机**（容器所在机器，需 docker + ECR 访问；本步骤无法在无 docker 的开发环境执行）：

```bash
cd /mnt/sn-007/dexterzhou/slime

export CONTAINER_ID=<running-container-id>     # sudo docker ps 查
# cu129 容器需: export SGL_WHL_INDEX_URL=https://docs.sglang.ai/whl/cu129/

# 1) 确认容器
sudo docker ps --filter id=${CONTAINER_ID}

# 2) 容器内升级（约 20–50 分钟；日志 /tmp/pd-v2-mooncake-build-${CONTAINER_ID}.log）
#    自动: mooncake EFA 重编 + sglang 0.5.12.post1 + sglang_router fork
#         + PR#25083 patch + Megatron 1dcf0dafa
bash scripts/docker/build-pd-v2-mooncake-in-container.sh

# 3) 提交镜像（新 tag -sgl0512.post1）
sudo -E bash scripts/docker/commit-pd-v2-mooncake-image.sh

# 4) 推送 ECR
aws ecr get-login-password --region ap-southeast-3 \
  | sudo docker login --username AWS --password-stdin 085995317762.dkr.ecr.ap-southeast-3.amazonaws.com
sudo docker push 085995317762.dkr.ecr.ap-southeast-3.amazonaws.com/youtu-agent:slime0401.h200.sweagent.efa1.48.0-pd-v2-mooncake-sgl0512.post1
```

`commit-pd-v2-mooncake-image.sh` 默认目标 tag 为 `-sgl0512.post1`；旧 `-sgl0510` 保留以便回滚。

---

## 4. 手动步骤（与脚本等价）

```bash
sudo docker exec -ti 41c4361d960a /bin/bash
# 在容器内：
bash /tmp/in-container-pd-v2-mooncake-build.sh
```

或分步执行 `phase-c-mooncake-reproduction/docker/Dockerfile` 中 Stage 2 段落。

---

## 5. PD 分离运行时配置（manifests，非镜像内）

部署 PD prefill/decode 时，从 `phase-c-mooncake-reproduction/manifests/` 借鉴（按 slime 集群改 namespace/镜像/模型路径）：

| 变量 | 值 | 说明 |
|---|---|---|
| `KV_BACKEND` | `mooncake` | 不用 nixl 做 KV 传输 |
| `MOONCAKE_PROTOCOL` | `efa` | 需 PR #25083 补丁才生效 |
| `PYTORCH_CUDA_ALLOC_CONF` | `""` | **覆盖** `expandable_segments:True`，否则 `fi_mr_regattr Bad address` |
| `FI_HMEM_CUDA_USE_DMABUF` | `1` | EFA 注册 GPU memory |
| `FI_HMEM` | `cuda` | |
| `--disaggregation-transfer-backend` | `${KV_BACKEND}` | prefill/decode args |
| `--disaggregation-mode` | `prefill` / `decode` | 分角色 |

启动参数详见：

- `configmap-phase-C-prefill.yaml`
- `configmap-phase-C-decode.yaml`
- `configmap-phase-C-router.yaml`

**注意**：prefill `curl :30082/health` 可能 **503**，属正常；以 router/decode health 为准（见 `TROUBLESHOOTING.md`）。

---

## 6. 常见失败模式

| 现象 | 原因 | 处理 |
|---|---|---|
| `engine.so` ~3.8MB | stock `mooncake-transfer-engine` pip 未 purge | 重新跑 purge + `pip install -e /opt/Mooncake/mooncake-wheel` |
| log `protocol: rdma` | 未打 PR #25083 | 检查 dist-packages 下两文件含 `MOONCAKE_PROTOCOL` |
| 无 `EfaTransport: Initialized` | 非 EFA build | 确认 `cmake -DUSE_EFA=ON` 与 engine.so 大小 |
| `fi_mr_regattr Bad address` | `expandable_segments:True` | ConfigMap 设 `PYTORCH_CUDA_ALLOC_CONF=""` |

完整说明：`phase-c-mooncake-reproduction/TROUBLESHOOTING.md`。

---

## 7. 文件清单

```text
scripts/docker/
├── BUILD-PD-V2-MOONCAKE-SOP.md          # 本文
├── build-pd-v2-mooncake-in-container.sh # 宿主机入口
├── in-container-pd-v2-mooncake-build.sh # 容器内编译
├── commit-pd-v2-mooncake-image.sh       # docker commit
└── phase-c-mooncake-reproduction/       # 参考 SOP / patches / manifests
```
