# Phase C PD 分离 + Mooncake EFA KV Transfer 完整复现文档

**版本**: v1.0  
**日期**: 2026-06-03  
**集群**: 4× p5en.48xlarge (32 GPU / 64 EFA rails)  
**模型**: GLM-5.1-FP8 (744B MoE)  
**状态**: ✅ 跑通 (12-run pilot bench 0 failures, smoke `/generate "Paris"` 成功返回 token)

---

## 一、这是干啥的

这是 **GLM-5.1 Prefill-Decode (PD) 分离架构** 在 AWS p5en EKS 上的完整部署文档。关键特性:

- **PD 分离拓扑**: Prefill (2 节点 × 8 GPU, TP=8 PP=2) + Decode (2 节点 × 8 GPU, TP=16 DP=16)
- **KV cache 跨节点传输**: ~~Nixl (LIBFABRIC backend)~~ **Mooncake Transfer Engine (EFA protocol)**
  - 注: 原计划 nixl,实际切到 mooncake (nixl 在 p5en 上 0.33 tok/s,mooncake 在 g7e Tokyo 实测 48.8 GB/s = 97% 线速)
- **通信后端**: DeepEP (UCCL) for MoE alltoall (prefill=normal mode, decode=low_latency mode)
- **精度**: FP8 (GLM-5.1-FP8 checkpoint)
- **性能**: TPOT 28-38 ms (BSZ 1-64), throughput 峰值 980 tok/s (BSZ=64 CTX=1024)

**目标读者**: 下次有人 (你自己 / 老板 / 客户) 需要从零部署相同配置时,只看这个目录就能跑通,不用翻 8 小时调试历史。

---

## 二、前提条件 (Prerequisites)

### 2.1 集群

- **EKS 版本**: 1.30+
- **节点**: 4× `p5en.48xlarge` (每节点 8× H200 + 16× EFA)
- **AMI**: AL2023 EKS-optimized AMI with GPU support (建议预装 `efa-nv-peermem-1.2.3` kernel module 作为 belt-and-suspenders;**不强制** — 见 §2.1 W30 review 第 1 条)
- **网络**: VPC CNI 插件,hostNetwork=true (EFA over HostDevice)
- **EFA device plugin**: `vpc.amazonaws.com/efa` resource (16 per node)

#### 补充 (2026-06-03 W30 review)

跨节点 EFA + GPU memory register 还有几条**节点级硬性前提**,原稿没列,新人在别 region 重建时容易踩:

1. **peermem 模块**: ⚠️ **2026-06-03 W30 实测: peermem 不是 hard requirement**。EFA 走 `FI_HMEM_CUDA_USE_DMABUF=1` 的 dmabuf path 注册 GPU memory,不需要 peermem。在 4× p5en 上 `rmmod efa_nv_peermem` 后重 deploy + 12-run pilot bench 全过(TPOT 28-40ms,峰值 984 tok/s,详见 [TROUBLESHOOTING.md 坑 #4 W30 review](TROUBLESHOOTING.md))。
   - 仍**保留** `daemonset-peermem-loader.yaml` 作为 belt-and-suspenders(以防有人误删 dmabuf env 走回老路径)
   - **若**装 peermem,模块名必须是 **`efa_nv_peermem`**(AWS 自家),不是 `nvidia_peermem`(nvidia-open driver 自带,跟 580 闭源驱动不兼容,modprobe 上去了 register 也会失败)。`daemonset-peermem-loader.yaml` 里硬编码的就是 `efa_nv_peermem`,不要改。
   - **deploy.sh 跳过 peermem 步骤**: `bash deploy.sh --skip-peermem` (实测可行)

2. **`nvidia-fabricmanager.service` 必须 active**(p5/p5en NVSwitch 拓扑必需):
   ```bash
   # 任一节点上执行(可以从 peermem-loader pod 通过 nsenter 进 host)
   kubectl exec -n glm51-pd ds/peermem-loader -- nsenter -t 1 -m -n -p -i -- systemctl is-active nvidia-fabricmanager
   # 期望: active
   kubectl exec -n glm51-pd ds/peermem-loader -- nsenter -t 1 -m -n -p -i -- nvidia-smi nvlink -s | head -8
   # 期望: 全 Active(若全 Inactive → fabricmanager 死了,TP 同节点 NVLink allreduce 跑成 PCIe,~10× 慢)
   ```

3. **`/dev/gdrdrv` 不需要**: Phase C 走 EFA dmabuf path(`FI_HMEM_CUDA_USE_DMABUF=1`,见 base configmap),**不走 gdrcopy**。base configmap 里 `FI_HMEM_CUDA_USE_GDRCOPY=0` 显式关掉了。如果照搬其他 EKS GPU 教程 mount `/dev/gdrdrv`,会引入冗余而不是解决问题。

4. **EFA per-node count = 16**: p5en.48xlarge 物理 EFA 是 16 个 (不是 32)。Launch Template 配 16 efa-only 网络接口或者 1 ENI + 16 efa,不要按某些"2× rail" 教程配 32(见 memory note `p5en-eks-launch-template-efa-trap.md`)。

### 2.2 镜像

**主镜像** (prefill / decode / router 共用):
```
559050239029.dkr.ecr.us-east-2.amazonaws.com/glm51-pd:deepep-uccl-mooncake-latest
SHA256: d66e1d8696773b6a60d030ca85ac4856c0b0f20444fc6401be927a02812f3337
```

**镜像内容**:
- SGLang 0.5.12.post1 + Sharon 修 deep_ep_wrapper (UCCL PR #903 patch,修了 p5en deepep SEGV bug)
- UCCL-EP (Megatron compatible alltoall)
- **Mooncake Transfer Engine** (从源码编译,`USE_EFA=ON USE_CUDA=ON`,64 MB engine.so,409 EFA syms)
- nixl_cu13 (LIBFABRIC backend) — Phase C 实际未用 (切到 mooncake),但镜像里有

**关键镜像构建细节**:
- **必须 purge stale `mooncake_transfer_engine_cuda13` wheel** (base image 预装的 3.8 MB stub,否则 Python 加载错的 .so → 走 RDMA 不是 EFA)
- sanity check 用 `nm -D` / `strings` 验证 EFA syms (不能在 docker build 时 import,libcuda 不可用)

**从零 build (一把梭)**:
```bash
cd /home/ubuntu/fsx/glm51_sglang/docs/phase-c-mooncake-reproduction/docker
bash build-and-push.sh           # build + push 到 ECR
# 或: bash build-and-push.sh --build-only  # 只本地 build 不 push
```
该单文件 Dockerfile 自包含,FROM `lmsysorg/sglang:v0.5.12.post1-cu130@sha256:ceaf8b...` (公网可拉),不依赖任何内部 ECR base。所有版本 pin 死,build-time gate 自动验证 PR #903 / EFA syms / 无 stale wheel。详见 [`docker/README.md`](docker/README.md)。

> 历史:`manifests/Dockerfile.mooncake-patch` 是旧版 patch-only Dockerfile (FROM 内部 ECR base),仅作历史 reference。新部署都走 `docker/Dockerfile` (single-file)。

### 2.3 FSx Lustre

- **挂载点**: `/fsx` (PV/PVC: `glm51-pd-fsx`)
- **用途**:
  - `/fsx/sglang-patches/` — SGLang PR #25083 backport (mooncake protocol 参数化)
  - `/fsx/results/` — benchmark 结果 CSV + logs
- **容量**: 至少 100 GB (模型权重存在 node-local `/mnt/local-models`,FSx 只存 patches + results)

### 2.4 Node-local 存储

每个 p5en 节点需预部署:
- `/mnt/local-models/GLM-5.1-FP8/` — FP8 checkpoint (共 ~1.4 TB,从 S3 预下载到每节点 local NVMe)
- `/mnt/local-data/sglang/deep_gemm/` — DeepGEMM JIT cache (避免重复编译)
- `/mnt/local-data/sglang/logs/` — crash dump (可选)

### 2.5 K8s RBAC

需要 ServiceAccount `glm51-pd` (namespace `glm51-pd`) 有以下权限:
- `get/list` pods/services (StatefulSet 内部 DNS 发现)
- 参考: `manifests/rbac.yaml`

---

## 三、5 步部署流程

### Step 0: 确认 namespace 存在
```bash
kubectl create namespace glm51-pd || true
kubectl apply -f manifests/rbac.yaml
kubectl apply -f manifests/pv-pvc-fsx.yaml
```

### Step 1: 加载 EFA peermem 模块 (DaemonSet) — **可选,belt-and-suspenders**

**状态 (2026-06-03 W30 实测)**: ⚠️ **不是必需**。EFA path 走 `FI_HMEM_CUDA_USE_DMABUF=1` 的 dmabuf 注册 GPU memory,不依赖 peermem。在 4× p5en 实测 `rmmod efa_nv_peermem` 后跑通 12-run pilot bench(TPOT 28-40ms,峰值 984 tok/s)。详见 [TROUBLESHOOTING.md 坑 #4](TROUBLESHOOTING.md)。

**为什么仍然推荐部署**: belt-and-suspenders。万一有人误删 phase-C configmap 里的 `FI_HMEM_CUDA_USE_DMABUF=1`,peermem 可作为兜底路径(老的 NVIDIA peer memory driver),避免 GPU memory register fail。

```bash
kubectl apply -f manifests/daemonset-peermem-loader.yaml
# 或跳过(实测可行,部署脚本支持 --skip-peermem):
# bash scripts/deploy.sh --skip-peermem
```

**验证**:
```bash
kubectl wait --for=condition=ready pod -l app=peermem-loader -n glm51-pd --timeout=60s
kubectl logs -n glm51-pd -l app=peermem-loader --tail=20
# 期望看到: "Successfully loaded efa_nv_peermem" 或 "already loaded"
```

### Step 2: 部署 ConfigMaps (环境变量 + 启动参数)

```bash
kubectl apply -f manifests/configmap-env-efa-base.yaml
kubectl apply -f manifests/configmap-env-uccl-coexist.yaml
kubectl apply -f manifests/configmap-phase-C-prefill.yaml
kubectl apply -f manifests/configmap-phase-C-decode.yaml
kubectl apply -f manifests/configmap-phase-C-router.yaml
```

**关键 env 检查点** (从 configmap-phase-C-prefill/decode.yaml):
- `KV_BACKEND: "mooncake"` (不是 nixl)
- `MOONCAKE_PROTOCOL: "efa"` (不是 rdma)
- `PYTORCH_CUDA_ALLOC_CONF: ""` — **必须覆盖 base 的 expandable_segments** (真根因修复)
- `FI_HMEM_CUDA_USE_DMABUF: "1"` + `FI_HMEM: "cuda"` (EFA dmabuf path)
- `NIXL_PLUGIN_DIR: "/usr/local/lib/python3.12/dist-packages/nixl_cu13.libs/nixl"` (虽然不用 nixl,但镜像内置路径错,覆盖避免后续困惑)

### Step 3: 部署 Prefill + Decode StatefulSets

```bash
kubectl apply -f manifests/statefulset-phase-C-prefill.yaml
kubectl apply -f manifests/statefulset-phase-C-decode.yaml
```

**预期时间线**:
- Pod 启动: 15 秒 (镜像已 prepull)
- DeepGEMM JIT precompile: 2-5 分钟 (首次,后续走 cache)
- Bootstrap + KV handshake: 30-60 秒
- 总计: 3-7 分钟到 Ready

**验证**:
```bash
kubectl get pods -n glm51-pd -l glm51.phase=C -o wide
# 期望: 4 个 pod 全 Running,分布在 4 个不同节点上 (podAntiAffinity)
```

### Step 4: 部署 Router

```bash
kubectl apply -f manifests/deployment-phase-C-router.yaml
```

**Router 作用**: PD mini-LB,fronting prefill (port 30082) + decode (port 30081),对外暴露统一 `/v1/*` 和 `/generate` 接口 (port 8000)。

**验证**:
```bash
kubectl wait --for=condition=ready pod -l app=glm51-pd-router -n glm51-pd --timeout=180s
kubectl exec -n glm51-pd deploy/glm51-pd-router -- curl -s http://localhost:8000/v1/models
# 期望: JSON 返回 model list
```

### Step 5: Smoke Test

```bash
# 从集群内任意 pod (或用 kubectl port-forward)
curl http://glm51-pd-router.glm51-pd.svc.cluster.local:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "Paris", "sampling_params": {"max_new_tokens": 16, "temperature": 0}}'
```

**期望输出**:
```json
{"text": "Paris is the capital of France..."}
```

**若失败**, 参考 [TROUBLESHOOTING.md](TROUBLESHOOTING.md) § "prefill /health=503" / "decode /health=503" / "router timeout"。

#### 补充 (2026-06-03 W30 review): Smoke 严格验收 — 不能只看 HTTP 200

W22 撞过雷:HTTP 200 + 响应里有 `"text"` 字段,但 `text` 内容是 garbage tokens,Mean TPOT=0.00,retokenized=0,bench 12 run 全"通过",**实际服务不可用**。所以 smoke 验收必须满足下面 **全部** 条件,不能仅看 HTTP code:

**Smoke 严格验收 (W30 patch)**:

```bash
# (1) 用真问题(不是 "Paris" 这种本身就是答案的 token,模型 echo 都能命中)
RESP=$(kubectl exec -n glm51-pd deploy/glm51-pd-router -- \
  curl -sf -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"What is the capital of France?","sampling_params":{"max_new_tokens":16,"temperature":0}}')

# (2) 响应必须包含真实答案子串
echo "$RESP" | grep -qi "paris" && echo "smoke OK: text contains Paris" \
  || { echo "FAIL: smoke 响应无 paris,可能 garbage token"; echo "$RESP"; exit 1; }

# (3) 跑一轮 mini bench (BSZ=1, num-prompts=4) 检查 metrics 不是 0
kubectl exec -n glm51-pd deploy/glm51-pd-router -- python3 -m sglang.bench_serving \
  --backend sglang --base-url http://localhost:8000 \
  --model glm51-pd --tokenizer /mnt/local-models/GLM-5.1-FP8 \
  --dataset-name random --random-input-len 1024 --random-output-len 64 \
  --num-prompts 4 --max-concurrency 1 --request-rate inf 2>&1 | tee /tmp/smoke_bench.log

# 必须满足以下任意一条 fail 都说明问题:
grep -q "Successful requests:.*4"      /tmp/smoke_bench.log || { echo "FAIL: not all 4 succeeded"; exit 1; }
grep -E "Mean TTFT.*[1-9]"              /tmp/smoke_bench.log || { echo "FAIL: TTFT == 0 → garbage"; exit 1; }
grep -E "Mean TPOT.*[1-9]"              /tmp/smoke_bench.log || { echo "FAIL: TPOT == 0 → garbage"; exit 1; }
grep -E "Output token throughput.*[1-9]" /tmp/smoke_bench.log || { echo "FAIL: throughput == 0"; exit 1; }
grep -E "retokenized.*[1-9]"             /tmp/smoke_bench.log || { echo "FAIL: retokenized == 0 → tokenizer 走 garbage path"; exit 1; }

echo "=== smoke ALL PASS ==="
```

**为什么这么严**: TPOT/TTFT==0 说明 sglang 的 server-side timing 出错或者 token 根本没真生成,只是 stream 给了 EOS。这个 mode 在 W22 触发过,bench 数字"看起来"正常但模型实际崩了。一定要看到 retokenized 行 > 0(说明 tokenizer 真把 ID decode 回了字符串,有真实输出)。

---

## 四、健康检查清单

| 检查项 | 命令 | 期望值 | 说明 |
|-------|------|--------|------|
| peermem 模块加载 (可选) | `kubectl exec -n glm51-pd ds/peermem-loader -- nsenter -t 1 -m -n -p -i -- lsmod \| grep efa_nv_peermem` | 有输出(若部署了 DS)/无输出(若 `--skip-peermem`,W30 实测可行) | belt-and-suspenders,**不强制**;真正 hard requirement 是 `FI_HMEM_CUDA_USE_DMABUF=1` |
| dmabuf env (hard requirement) | `kubectl exec -n glm51-pd glm51-pd-prefill-0 -- env \| grep FI_HMEM_CUDA_USE_DMABUF` | `FI_HMEM_CUDA_USE_DMABUF=1` | 没这个,EFA 注册 GPU memory 必失败 |
| Prefill pods Ready | `kubectl get pods -n glm51-pd -l glm51.role=prefill` | 2/2 Running | - |
| Decode pods Ready | `kubectl get pods -n glm51-pd -l glm51.role=decode` | 2/2 Running | - |
| Router /health | `kubectl exec -n glm51-pd deploy/glm51-pd-router -- curl -sf http://localhost:8000/health` | 200 | prefill /health=503 是正常! |
| Decode /health | `kubectl exec -n glm51-pd glm51-pd-decode-0 -- curl -sf http://localhost:30081/health` | 200 | - |
| Mooncake EFA init | `kubectl logs -n glm51-pd glm51-pd-prefill-0 \| grep "EfaTransport: Initialized EFA device"` | 16 条 (每 rank 16 EFA) | 没有就是镜像 stale wheel shadowing |
| KV bootstrap | `kubectl logs -n glm51-pd glm51-pd-prefill-0 \| grep "disaggregation.*ready"` | 有输出 | prefill ↔ decode handshake 成功 |
| `/generate` smoke | `curl .../generate -d '{"text":"Paris",...}'` | 返回 token | 真实 end-to-end |

---

## 五、已知坑 (5 个关键雷点)

详见 [TROUBLESHOOTING.md](TROUBLESHOOTING.md),这里简述:

1. **`expandable_segments:True` 雷** ⚠️⚠️⚠️ **最狠的坑**
   - 症状: `fi_mr_regattr Bad address` × 几千次,pod log 爆炸
   - 根因: PyTorch VMM API 低位 VA,EFA peermem 不认
   - 来源: 机械抄 UCCL Megatron training config (训练需要,serving 不需要)
   - Fix: `configmap-phase-C-{prefill,decode}.yaml` 里 `PYTORCH_CUDA_ALLOC_CONF: ""` 覆盖 base
   - 参考: [EXPANDABLE_SEGMENTS_TRACE.md](/home/ubuntu/fsx/glm51_sglang/manifests/EXPANDABLE_SEGMENTS_TRACE.md)

2. **Mooncake 镜像 stale wheel shadowing** 🐛
   - 症状: log 里 `Using default malloc/free for protocol: rdma` (不是 efa),或根本没 EfaTransport init log
   - 根因: base image 预装的 3.8 MB `mooncake_transfer_engine_cuda13` stub,Python 加载错的 .so
   - Fix: `Dockerfile.mooncake-patch` 里 `pip uninstall -y` + `rm -rf` stale wheel (L44-48)
   - 验证: `nm -D engine.so | grep -c -i efa` ≥ 50 (409 in final image)

3. **SGLang protocol 硬编码**
   - 症状: 即使设了 `MOONCAKE_PROTOCOL=efa`,mooncake log 仍显示 `protocol=rdma`
   - 根因: 上游 SGLang `mooncake_transfer_engine.py:195` 硬编码 `protocol="rdma"`
   - Fix: PR #25083 patch (改 2 个文件:`mooncake_transfer_engine.py` + `model_runner.py`),entrypoint 脚本从 `/fsx/sglang-patches/` hot-patch
   - 状态: 客户已 merge 到上游 SGLang main,未来镜像新版不用 patch

4. **`efa_nv_peermem` 不 autoload**
   - 症状: `lsmod` 没有 efa_nv_peermem,GPU memory register 可能间歇失败
   - 根因: AL2023 AMI 有模块但不自动加载
   - Fix: `daemonset-peermem-loader.yaml` (Step 1)

5. **Prefill /health=503 是正常** (不是 bug!)
   - 症状: `curl prefill:30082/health` → 503
   - 根因: SGLang PD 模式下 prefill 没有独立 scheduler,/health 试图 fake bootstrap 会 fail
   - **正确做法**: 检查 **router /health** (200) 或 **decode /health** (200)

---

## 六、性能数字验证范围

以下是 Phase C Pilot Bench (12-run sweep,2026-06-03 07:21-07:30 UTC) 的真实数字,用于对照:

| 指标 | 范围 (BSZ=1-64, CTX=1024-32768) | 说明 |
|------|--------------------------------|------|
| **TPOT mean** | 28.08 - 38.18 ms | 低延时场景 <30 ms,高 throughput ~38 ms |
| **TPOT p99** | 28.22 - 44.45 ms | - |
| **TTFT** | 468 - 13,418 ms | 随 BSZ × CTX 增长 (prefill 耗时) |
| **Output throughput** | 32 - 981 tok/s | 峰值 980 tok/s @ BSZ=64 CTX=1024 |
| **Request throughput** | 0.17 - 7.48 req/s | - |

**参考基线** (Phase A BF16 单引擎):
- BSZ=8, CTX=8192: TPOT ~30 ms
- Phase C (FP8 PD 分离) 达到相似或更好的 decode latency,同时 throughput 可 scale 到更高 BSZ

**若你的数字偏离很大** (e.g. TPOT >50 ms,或 throughput <500 tok/s @ BSZ=64):
- 检查是否触发 5 个坑之一 (尤其 expandable_segments / stale wheel)
- 检查 DeepGEMM JIT cache 是否命中 (`/mnt/local-data/sglang/deep_gemm/`)
- 检查 EFA 拓扑 (`fi_info -p efa` 应该列出 16 个 rdmap*s0 devices)

#### 补充 (2026-06-03 W30 review): TPOT/TTFT == 0 是 garbage signal,不是好事

很多人看到 `Mean TPOT: 0.00 ms` 会以为"超快",**这是 W22 撞过的雷,实际是 garbage**:
- TPOT=0 说明 server-side 没真测到 inter-token 间隔(可能模型直接 EOS 或者 stream 返空)
- 配合 `retokenized: 0` 进一步确认 → tokenizer 没真把 token decode 回字符串
- 此时 `Successful requests` 可能仍然是 N/N,bench job 不会 fail

**判断 bench 数据是否真实有效**:
- TPOT 必须在 5-200 ms 区间(超出可能是 hung / garbage)
- TTFT 必须 > 100 ms(单 token 生成至少需要一次 forward pass)
- retokenized 行 > 0
- `Output token throughput` 与 `BSZ × (1000/Mean TPOT)` 数量级一致(e.g. BSZ=64, TPOT=38ms → 期望 ~1684 tok/s,实测 980 是 batch overhead 后的真实值;如果 TPOT=38 但 throughput=0 → 矛盾,数据假)

任何一条不满足就当数据可疑,先去 [TROUBLESHOOTING.md](TROUBLESHOOTING.md) 5 个坑里找,不要发 report。

---

## 七、Benchmark 怎么跑

### 7.1 参考 job

```bash
kubectl apply -f manifests/job-bench-phase-c-pilot.yaml
```

**测试矩阵**: BSZ {1,4,16,64} × CTX {1024,8192,32768} × 1 replica = 12 runs

**输出**: `/fsx/results/phase-c-pd-pilot-<timestamp>/phase-c-pd-pilot.csv`

### 7.2 自定义 bench

修改 `job-bench-phase-c-pilot.yaml` 的 `LABEL_PREFIX` / BSZ / CTX 范围,或参考 `job-bench-phase-a-*.yaml` 模板。

**关键参数**:
- `--backend sglang --base-url http://glm51-pd-router.glm51-pd.svc.cluster.local:8000`
- `--model glm51-pd --tokenizer /mnt/local-models/GLM-5.1-FP8`
- `--dataset-name random --random-input-len <CTX> --random-output-len 256`
- `--num-prompts <BSZ × 4> --max-concurrency <BSZ> --request-rate inf`

### 7.3 结果解读

CSV columns:
- `mean_tpot_ms` — **最关键**: decode per-token latency (目标 <40 ms)
- `output_tok_throughput` — throughput (目标 >800 tok/s @ BSZ=64)
- `mean_ttft_ms` — prefill latency (随 BSZ × CTX 变化,informational)

---

## 八、故障排查速查 (Troubleshooting Cheatsheet)

| 症状 | 可能原因 | 定位命令 | 修复 |
|------|---------|---------|------|
| prefill pod CrashLoopBackOff | expandable_segments / stale wheel / missing model | `kubectl logs -n glm51-pd glm51-pd-prefill-0 --tail=100` | 检查 PYTORCH_CUDA_ALLOC_CONF / engine.so EFA syms / /mnt/local-models 存在 |
| `fi_mr_regattr Bad address` × 千次 | expandable_segments=True | `kubectl logs ... \| grep "fi_mr_regattr"` | configmap override `PYTORCH_CUDA_ALLOC_CONF: ""` |
| log 无 "EfaTransport: Initialized" | stale mooncake wheel shadowing | `kubectl exec ... -- pip show mooncake_transfer_engine_cuda13` | 重新 build 镜像,purge stale wheel |
| `protocol=rdma` in log (不是 efa) | 缺 PR #25083 patch | `kubectl logs ... \| grep "protocol"` | 确认 `/fsx/sglang-patches/*.py` 存在 + entrypoint `cp` 成功 |
| decode /health = 503 | bootstrap timeout / prefill 没 ready | `kubectl logs -n glm51-pd glm51-pd-decode-0 \| grep bootstrap` | 等 prefill log 看到 "disaggregation ready" |
| router /generate timeout | decode 没 ready / network policy | `kubectl exec -n glm51-pd deploy/glm51-pd-router -- curl http://glm51-pd-decode-0.glm51-pd-decode.glm51-pd.svc.cluster.local:30081/health` | 检查 decode /health 200 |
| TPOT >100 ms (异常慢) | DeepGEMM cache miss / CPU throttle / EFA 没用上 | `kubectl top pods` + `kubectl exec ... -- nvidia-smi` + check EFA device count | 预编译 DeepGEMM / 检查 CPU limits / `fi_info -p efa` |

**完整故障排查**: 见 [TROUBLESHOOTING.md](TROUBLESHOOTING.md) (每个坑一节,含 symptom / root cause / fix / prevention)。

---

## 九、文档结构

```
phase-c-mooncake-reproduction/
├── README.md                          # 本文件 (主文档,5 步部署 + 速查)
├── DESIGN.md                          # 设计决策 (为啥 mooncake 不 nixl,为啥 PD 1P:1D,为啥 mem-frac 0.65)
├── TROUBLESHOOTING.md                 # 5 个坑详解 + 故障排查 playbook
├── CHANGELOG.md                       # 时间线 (W3-W31 关键步骤 + commit/PR 链接)
├── QUICKSTART.md                      # 5 分钟速查卡
├── REMEDIATION.md                     # 验收 + 修复工单 (W31 review)
├── scripts/
│   └── deploy.sh                      # 可执行 K8s 部署脚本 (5 步自动化)
├── docker/                            # ⭐ 镜像 build (single-file, FROM 公网 lmsysorg base)
│   ├── README.md                      # build/push 用法 + 升级 pin 流程
│   ├── Dockerfile                     # 合并版 (env base + mooncake EFA layer)
│   └── build-and-push.sh              # docker build + ECR login + push 一把梭
├── sglang-patches/                    # PR #25083 hot-patch 文件 (entrypoint 从 /fsx 读)
│   ├── README.md
│   ├── mooncake_transfer_engine.py
│   └── model_runner.py
└── manifests/                         # 所有 K8s manifests
    ├── daemonset-peermem-loader.yaml
    ├── configmap-env-efa-base.yaml
    ├── configmap-env-uccl-coexist.yaml
    ├── configmap-phase-C-prefill.yaml
    ├── configmap-phase-C-decode.yaml
    ├── configmap-phase-C-router.yaml
    ├── statefulset-phase-C-prefill.yaml
    ├── statefulset-phase-C-decode.yaml
    ├── deployment-phase-C-router.yaml
    ├── job-bench-phase-c-pilot.yaml
    ├── rbac.yaml
    ├── pv-pvc-fsx.yaml
    └── Dockerfile.mooncake-patch        # 历史 reference (旧版 patch-only,FROM 内部 ECR base)
                                         # 新部署用 docker/Dockerfile (single-file)
```

---

## 十、下一步 / TODO

- [ ] **Nixl 0.33 tok/s 慢问题**: W30 sub-agent 正在调 (mooncake 已证明 EFA path 可达 48.8 GB/s,nixl 理论上也应该能跑快,需 root-cause)
- [ ] **FP8 TP=32 block_n mismatch**: Phase C 目前 TP=8 (prefill) / TP=16 (decode) 可跑,但 TP=32 会触发 `fp8.py:378 ValueError` (shared_experts shard=64<128),需修 FP8 kernel 或拆 PD
- [ ] **扩展到 4-node PD**: 当前 2P:2D (4 nodes),可尝试 2P:4D / 4P:2D 找最优 prefill/decode 比例
- [ ] **EAGLE speculative decoding**: Phase C decode configmap 有 `ENABLE_EAGLE=1` flag,未测试 (需独立 sub-experiment)
- [ ] **成本/token vs Phase A**: 收集 4-node PD vs 2-node monolithic 的实际 $/token (含网络 / 节点空闲率)

---

## 十一、联系

- **项目路径**: `/home/ubuntu/fsx/glm51_sglang/`
- **Manifests**: `/home/ubuntu/fsx/glm51_sglang/manifests/`
- **调试 logs**: `/home/ubuntu/fsx/glm51_sglang/logs/`
- **Benchmark 结果**: `/fsx/results/phase-c-pd-pilot-20260603T072153Z/` (示例)
- **Memory notes**: `/home/ubuntu/.claude/projects/-home-ubuntu-fsx-glm51-sglang/memory/*.md`

**作者**: W31 Sub-Agent (2026-06-03)  
**Based on**: W3-W30 sub-agents 8+ 小时调试 + 客户协作找到真根因 (expandable_segments)
