# Phase C 故障排查手册 (Troubleshooting Playbook)

**版本**: v1.0  
**日期**: 2026-06-03

本文档详细记录 Phase C 部署过程中踩过的 **5 个关键坑**,以及每个故障的完整排查流程。

---

## 坑 #1: `expandable_segments:True` — 最狠的雷 ⚠️⚠️⚠️

### 症状 (Symptom)

1. **Pod log 爆炸**: `kubectl logs glm51-pd-prefill-0` 看到 **几千行** 重复错误:
   ```
   fi_mr_regattr: Bad address
   Failed to register GPU memory region
   ```

2. **Pod 卡在 init**: 永远不到 Ready 状态,CPU 100% (陷入 retry loop)

3. **Mooncake/nixl 报错**: 
   ```
   [mooncake-transfer-engine] Registering GPU memory region 0xab12345678...
   RuntimeError: Failed to register GPU memory for RDMA transfer
   ```

### 根因 (Root Cause)

**`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** 让 PyTorch 用 CUDA VMM API (`cuMemCreate` / `cuMemMap`) 分配 GPU memory。

**问题链**:
1. VMM API 分配的 GPU memory 使用 **低位虚拟地址** (0xab... / 0xac... / 0xad...)
2. EFA peermem / dmabuf 只能 register **cudaMalloc 的高位 VA** (0x7fxx...)
3. `fi_mr_regattr` 看到低位 VA → 返回 **EFAULT (Bad address)**
4. Mooncake/nixl 尝试 register KV cache memory 失败 → 死循环重试 → pod log 爆炸

**来源追溯** (详见 `/home/ubuntu/fsx/glm51_sglang/manifests/EXPANDABLE_SEGMENTS_TRACE.md`):
- **来源**: UCCL Megatron 官方 training benchmark 推荐配置
- **用途**: 训练场景下减少 GPU memory 碎片化 (optimizer state 频繁 alloc/free)
- **我们为啥设**: 机械照抄 UCCL 官方配置全集到 `configmap-env-efa-base.yaml`,**没有区分训练 vs serving 差异**
- **客户是否用**: **没有!** 客户 launch.env 明确避免 expandable_segments,用 `max_split_size_mb:512,garbage_collection_threshold:0.9`
- **Sharon 671B 2P2D 是否用**: **没有!** (搜 Sharon reference 无结果)

### 定位方法 (How to Diagnose)

1. **检查 log 是否有 `fi_mr_regattr` / `Bad address`**:
   ```bash
   kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep -i "bad address" | wc -l
   # 若 >100 行 → 99% 是 expandable_segments 问题
   ```

2. **检查 PyTorch allocator 分配的 VA 范围**:
   ```bash
   kubectl exec -n glm51-pd glm51-pd-prefill-0 -- python3 -c "
   import torch
   t = torch.randn(1000, 1000, device='cuda:0')
   print(f'GPU tensor data_ptr: {hex(t.data_ptr())}')
   "
   # 若输出 0xab... / 0xac... → expandable_segments=True (VMM API)
   # 若输出 0x7fxx... → 正常 (cudaMalloc)
   ```

3. **检查 configmap 是否设了 expandable_segments**:
   ```bash
   kubectl get cm -n glm51-pd glm51-pd-env-efa-base -o yaml | grep PYTORCH_CUDA_ALLOC_CONF
   # 若看到 "expandable_segments:True" → 有毒
   ```

### 修复方法 (Fix)

**方法 1 (推荐): 在 Phase C configmap 里覆盖 base**

编辑 `configmap-phase-C-prefill.yaml` 和 `configmap-phase-C-decode.yaml`,添加:
```yaml
data:
  PYTORCH_CUDA_ALLOC_CONF: ""  # 空字符串覆盖 base 的设置
```

**原理**: K8s envFrom 顺序:
```yaml
envFrom:
  - configMapRef: { name: glm51-pd-env-efa-base }       # 先加载 base (有 expandable_segments:True)
  - configMapRef: { name: glm51-pd-env-uccl-coexist }   # 再加载 uccl (无此 key)
  - configMapRef: { name: glm51-pd-phase-c-prefill }    # 最后加载 phase-c (PYTORCH_CUDA_ALLOC_CONF: "")
```
后加载的 configmap 会覆盖先加载的同名 key → Phase C 最终生效 `PYTORCH_CUDA_ALLOC_CONF=""`。

**方法 2 (彻底根治): 从 base configmap 删除 expandable_segments)**

编辑 `configmap-env-efa-base.yaml`:
```yaml
data:
  # PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"  # 注释掉或删除
```

**优点**: 
- Phase A / Phase B 也不会再触发这个问题
- 与客户原配置对齐 (客户也不用 expandable_segments)

**缺点**: 
- 若某个 workload 确实需要 expandable_segments (e.g. 超长 context OOM),需要在该 phase configmap 里单独设

#### 补充 (2026-06-03 W30 review): 当前状态 — 已彻底根治

**截至 2026-06-03 09:00 UTC**:
- ✅ `manifests/configmap-env-efa-base.yaml:62` 已删 `PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True`,只留 NOTE 注释 (方法 2 已执行)
- ✅ `manifests/configmap-phase-C-{prefill,decode}.yaml` 仍保留 `PYTORCH_CUDA_ALLOC_CONF: ""` 作为冗余防御 (belt-and-suspenders,即便未来误把 base 改回设了 expandable_segments,phase-C 也能覆盖)
- ✅ `configmap-env-efa.yaml:59` 同样删了 (其他 phase A/B 也用)

**新人注意**: **不要把 `PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True` 加回 base configmap**。即便看到某条 UCCL Megatron training plan / 训练 cookbook 推荐这个,**那是训练负载用的,serving 不需要,加上去会撞死 EFA**。Serving 用 SGLang PagedAttention 自管 KV pool,本来就没有碎片化问题。

**为什么 phase-C 还要冗余防御**: 万一新人按某个旧 plan 把它加回 base,phase-C 还能保住自己。但 phase-C 的空串覆盖**不要去掉**。

### 验证修复

```bash
# 1. 重启 pod 让新 configmap 生效
kubectl rollout restart statefulset -n glm51-pd glm51-pd-prefill
kubectl rollout restart statefulset -n glm51-pd glm51-pd-decode

# 2. 等 pod Running
kubectl wait --for=condition=ready pod -n glm51-pd -l glm51.role=prefill --timeout=300s

# 3. 检查 log 无 "Bad address"
kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep -i "bad address" | wc -l
# 期望: 0

# 4. 检查 VA 范围
kubectl exec -n glm51-pd glm51-pd-prefill-0 -- python3 -c "
import torch
t = torch.randn(1000, 1000, device='cuda:0')
assert t.data_ptr() > 0x7f0000000000, f'Bad VA: {hex(t.data_ptr())}'
print(f'OK: cudaMalloc VA {hex(t.data_ptr())}')
"
# 期望: OK: cudaMalloc VA 0x7fXXXXXXXXXX
```

### 预防措施 (Prevention)

1. **Code review checklist**: 任何从上游 (UCCL / Megatron / DeepSpeed) 抄配置时,**必须评估训练 vs serving 差异**
2. **Documentation**: 在 base configmap 注释里明确说明:
   ```yaml
   # DO NOT set expandable_segments:True — it conflicts with EFA peermem/dmabuf
   # (required for RDMA-based KV transfer). SGLang serving uses PagedAttention
   # memory pool, fragmentation is not a primary concern.
   ```
3. **CI test**: 部署后自动检查 `PYTORCH_CUDA_ALLOC_CONF` 是否包含 expandable_segments (若有 → 报警)

---

## 坑 #2: Mooncake 镜像 Stale Wheel Shadowing 🐛

### 症状 (Symptom)

1. **Log 显示 RDMA protocol (不是 EFA)**:
   ```
   [mooncake] Using default malloc/free for protocol: rdma
   ```
   即使设了 `MOONCAKE_PROTOCOL=efa`

2. **没有 EfaTransport init log**:
   ```bash
   kubectl logs glm51-pd-prefill-0 | grep "EfaTransport: Initialized EFA device"
   # 无输出 (期望 16 行)
   ```

3. **或直接报错**:
   ```
   ModuleNotFoundError: No module named 'mooncake.engine'
   ```

### 根因 (Root Cause)

**Base image 预装的 stale mooncake wheel** 没有被清理干净:
- Base image (deepep-uccl-latest) 包含 `pip install mooncake_transfer_engine_cuda13` (stock PyPI wheel)
- Stock wheel 是 **3.8 MB stub**,只有 RDMA transport,没有 EFA transport
- 我们在 `Dockerfile.mooncake-patch` 里从源码编译 mooncake (64 MB engine.so,409 EFA syms)
- 但若没有 **purge stale wheel**,Python 加载时优先找到 stock 3.8 MB 的 .so (在 sys.path 前面)

**Python import 优先级**:
1. `/usr/local/lib/python3.12/dist-packages/mooncake_transfer_engine_cuda13/` (stock wheel,若残留)
2. `/opt/Mooncake/mooncake-wheel/mooncake/` (我们编译的 EFA build)

若 1 存在 → Python 加载 stock .so → 走 RDMA path → EFA NO-GO。

### 定位方法 (How to Diagnose)

1. **检查 log protocol 是否是 efa**:
   ```bash
   kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep "protocol:"
   # 期望: "protocol: efa"
   # 若看到 "protocol: rdma" → 有问题
   ```

2. **检查 EfaTransport init log 数量**:
   ```bash
   kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep -c "EfaTransport: Initialized EFA device"
   # 期望: 16 (每 rank 16 EFA devices)
   # 若 0 → engine.so 不是 EFA build
   ```

3. **检查 engine.so 大小和 EFA syms**:
   ```bash
   kubectl exec -n glm51-pd glm51-pd-prefill-0 -- bash -c '
   SO=$(find /opt/Mooncake/mooncake-wheel/mooncake -name "engine.cpython-*.so" 2>/dev/null | head -1)
   if [ -z "$SO" ]; then echo "engine.so not found!"; exit 1; fi
   SIZE=$(stat -c%s "$SO")
   EFA_SYMS=$(nm -D "$SO" 2>/dev/null | grep -c -i efa || true)
   echo "engine.so: $SIZE bytes, $EFA_SYMS EFA symbols"
   if [ "$SIZE" -lt 30000000 ]; then echo "ERROR: too small (<30MB)"; fi
   if [ "$EFA_SYMS" -lt 50 ]; then echo "ERROR: too few EFA syms (<50)"; fi
   '
   # 期望: "64000000+ bytes, 400+ EFA symbols"
   ```

4. **检查是否有 stale stock wheel 残留**:
   ```bash
   kubectl exec -n glm51-pd glm51-pd-prefill-0 -- bash -c '
   pip show mooncake_transfer_engine_cuda13 2>/dev/null
   '
   # 期望: "WARNING: Package(s) not found"
   # 若有输出 (显示 Location) → stale wheel 还在
   ```

### 修复方法 (Fix)

**Rebuild 镜像时必须 purge stale wheel**

编辑 `Dockerfile.mooncake-patch` (已在当前镜像里修复,这里给参考):

```dockerfile
# CRITICAL: Purge stale stock pip mooncake wheel from base image before installing
# our EFA-enabled local build. Stock wheel ships a 3.8 MB engine.so without EFA
# support; if it stays on sys.path Python loads it instead of our 64 MB EFA build.
RUN pip3 uninstall -y mooncake_transfer_engine_cuda13 mooncake_transfer_engine || true && \
    rm -rf /usr/local/lib/python3.12/dist-packages/mooncake \
           /usr/local/lib/python3.12/dist-packages/mooncake_transfer_engine_cuda13* \
           /usr/local/lib/python3.12/dist-packages/mooncake_transfer_engine-*.dist-info \
           /usr/local/lib/python3.12/dist-packages/__editable__.mooncake_transfer_engine*.pth
```

**关键点**:
- `pip uninstall` 清理 pip 记录
- `rm -rf` 手动删除残留文件 (editable install 可能有 .pth 残留)
- 必须在 `pip install -e ./mooncake-wheel` **之前** 执行

**验证 build 结果**:
```dockerfile
# Dockerfile 末尾加 sanity check (已在当前 Dockerfile.mooncake-patch 里)
RUN bash -e -c '\
    SO=$(ls /opt/Mooncake/mooncake-wheel/mooncake/engine.cpython-*.so | head -1); \
    SIZE=$(stat -c%s "$SO"); \
    if [ "$SIZE" -le 30000000 ]; then echo "FATAL: engine.so too small"; exit 1; fi; \
    EFA_SYMS=$(nm -D "$SO" | grep -c -i efa || true); \
    if [ "$EFA_SYMS" -lt 50 ]; then echo "FATAL: too few EFA syms"; exit 1; fi; \
    echo "=== EFA-enabled engine.so VERIFIED ===" \
'
```

### 验证修复

```bash
# 1. 检查镜像 SHA256 是否是修复后的
kubectl get pods -n glm51-pd glm51-pd-prefill-0 -o jsonpath='{.status.containerStatuses[0].imageID}'
# 期望: sha256:d66e1d8696773b6a60d030ca85ac4856c0b0f20444fc6401be927a02812f3337

# 2. 启动 pod,检查 protocol
kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep "protocol:"
# 期望: "protocol: efa"

# 3. 检查 EFA init log
kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep "EfaTransport: Initialized EFA device" | wc -l
# 期望: 16
```

### 预防措施 (Prevention)

1. **Docker build 时必须 sanity check**: 用 `nm -D` / `strings` 验证 EFA syms (不能用 `import` — libcuda 不可用)
2. **CI/CD**: Build 镜像后自动 run `nm -D engine.so | grep -c -i efa`,若 <50 → fail build
3. **Deployment 时验证**: Pod startup probe 检查 log 是否有 "EfaTransport: Initialized",若无 → restart

---

## 坑 #3: SGLang Protocol 硬编码

### 症状 (Symptom)

即使设了 `MOONCAKE_PROTOCOL=efa`,mooncake log 仍显示:
```
[mooncake] protocol: rdma
```

或 Mooncake C++ init 报错:
```
RdmaTransport: mlx5 device not found
```

### 根因 (Root Cause)

**上游 SGLang 硬编码 `protocol="rdma"`**:
- File: `sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py:195`
- Code:
  ```python
  self.engine = mooncake.TransferEngine(
      protocol="rdma",  # ← 硬编码!
      ...
  )
  ```
- 即使设 `MOONCAKE_PROTOCOL=efa` env,代码不读这个 env → 永远用 rdma

**为什么上游这么写**:
- Mooncake 早期只支持 RDMA (InfiniBand mlx5)
- EFA protocol 是后来加的 (2025 Q4),SGLang 代码没更新

### 定位方法 (How to Diagnose)

1. **检查 env 是否设了 `MOONCAKE_PROTOCOL=efa`**:
   ```bash
   kubectl exec -n glm51-pd glm51-pd-prefill-0 -- env | grep MOONCAKE_PROTOCOL
   # 期望: MOONCAKE_PROTOCOL=efa
   ```

2. **检查 log 实际用的 protocol**:
   ```bash
   kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep "protocol:"
   # 若看到 "rdma" (不是 "efa") → 代码硬编码问题
   ```

3. **检查 SGLang 代码是否有 patch**:
   ```bash
   kubectl exec -n glm51-pd glm51-pd-prefill-0 -- grep -n 'protocol=' /sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
   # 期望看到: protocol=os.environ.get("MOONCAKE_PROTOCOL", "rdma")
   # 若看到: protocol="rdma" → 未 patch
   ```

### 修复方法 (Fix)

**方法 1 (当前): PR #25083 Hot Patch**

在 pod entrypoint 脚本里,从 `/fsx/sglang-patches/` 复制修改后的文件:

`statefulset-phase-C-prefill.yaml` (L138-148):
```bash
if [ -f /fsx/sglang-patches/mooncake_transfer_engine.py ]; then
  cp /fsx/sglang-patches/mooncake_transfer_engine.py \
     /sgl-workspace/sglang/python/sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py
  echo "[entrypoint] applied PR #25083 mooncake_transfer_engine.py patch"
fi
if [ -f /fsx/sglang-patches/model_runner.py ]; then
  cp /fsx/sglang-patches/model_runner.py \
     /sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py
  echo "[entrypoint] applied PR #25083 model_runner.py patch"
fi
```

**Patch 内容** (2 个文件):

1. `mooncake_transfer_engine.py:195`:
   ```python
   # 改前:
   protocol="rdma",
   
   # 改后:
   protocol=os.environ.get("MOONCAKE_PROTOCOL", "rdma"),
   ```

2. `model_runner.py:926` (同样改法,让 protocol 可配置)

**方法 2 (未来): 等上游 merge**

客户已把 PR #25083 merge 到上游 SGLang main (2026-06-03)。未来镜像用新版 SGLang 就不需要 hot patch。

### 验证修复

```bash
# 1. 检查 entrypoint log 是否显示 "applied PR #25083 patch"
kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep "applied PR #25083"
# 期望: "applied PR #25083 mooncake_transfer_engine.py patch"

# 2. 检查 protocol
kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep "protocol:" | head -1
# 期望: "protocol: efa"

# 3. 检查 EFA init
kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep "EfaTransport: Initialized"
# 期望: 有输出 (16 lines)
```

### 预防措施 (Prevention)

1. **FSx patch 文件版本控制**: `/fsx/sglang-patches/` 下每个文件加 header 注释说明来源 PR + 上游状态
2. **镜像 build 时检查**: 若 SGLang 版本 ≥ 0.6.0 (PR merged 后),Dockerfile 里可以跳过 patch 步骤
3. **Startup probe**: Pod 启动后检查 log 是否有 `protocol: efa`,若无 → 报警

---

## 坑 #4: `efa_nv_peermem` 不 Autoload (实测可选 — 见下方 2026-06-03 W30 review)

> ⚠️ **状态更新 (2026-06-03 W30 实测验证)**: `efa_nv_peermem` **不是 mooncake EFA path 的 hard requirement**。在 `FI_HMEM_CUDA_USE_DMABUF=1` 配置下(本目录所有 phase-C configmap 都设了),EFA NIC 通过 **CUDA dmabuf** 注册 GPU memory,不需要 peermem。
>
> **实测结果**: 在 4× p5en 上 `rmmod efa_nv_peermem` 后重新 deploy + 12-run pilot bench:
> - `fi_mr_regattr Bad address` 计数 = 0
> - TPOT 28.24-39.51 ms,p99 28.34-45.22 ms (与含 peermem 同分布)
> - **峰值 throughput 984.82 tok/s @ BSZ=64 CTX=1024** (略好于含 peermem 的 897.95)
> - 12 runs 0 failures
>
> **结论**: peermem-loader DaemonSet 仍**保留**作为 belt-and-suspenders(以防有人误删 `FI_HMEM_CUDA_USE_DMABUF` env 走回老路径),但 **`--skip-peermem` 模式跑得起来,数字不打折**。
>
> 下面这一节是历史记录(W25 当时怀疑 peermem 是 root cause,后来 W26 确认真根因是 expandable_segments;W30 进一步证实 peermem 也只是冗余防御)。

### 症状 (Symptom)

1. **`lsmod` 没有 efa_nv_peermem**:
   ```bash
   kubectl exec -n glm51-pd ds/peermem-loader -- nsenter -t 1 -m -n -p -i -- lsmod | grep efa
   # 只看到 efa (主模块),没有 efa_nv_peermem
   ```

2. **GPU memory register 间歇失败** (理论上,实测未触发):
   ```
   fi_mr_regattr: Operation not supported
   ```
   注: W30 实测在 dmabuf path 下 rmmod peermem 不会触发这个错误。

3. **或 mooncake init 时报错** (理论上,实测未触发):
   ```
   EfaTransport: Failed to register memory (addr 0x... length ...)
   ```

### 根因 (Root Cause)

**AL2023 EKS-optimized AMI 有 `efa-nv-peermem-1.2.3` 装着,但 boot 时不自动 modprobe**:
- Module 文件存在: `/lib/modules/.../extra/efa_nv_peermem.ko`
- 但 `/etc/modules-load.d/` 没有配置 autoload
- 结果: kernel 不知道需要加载这个模块

**为什么需要这个模块**:
- EFA RDMA 要 register GPU memory 到 NIC (zero-copy DMA)
- `efa_nv_peermem` 是 NVIDIA peer memory driver,告诉 kernel 哪些 GPU VA 可以给 EFA NIC 访问
- 没有它,`fi_mr_regattr` 可能 fallback 到 CPU bounce buffer (慢) 或直接失败

#### 补充 (2026-06-03 W30 review): 模块名是 `efa_nv_peermem`,**不是** `nvidia_peermem`

很多 NV 官方 / Mellanox 教程教的是 `modprobe nvidia_peermem` 或 `modprobe nv_peer_mem`。**那两个在 p5en EKS AL2023 上都是错的**:

| 模块名 | 来源 | p5en EFA 上能用? |
|--------|------|------------------|
| **`efa_nv_peermem`** | AWS 自家,跟 efa-installer 配套 | ✅ **唯一正确** |
| `nvidia_peermem` | nvidia-open driver 自带 | ❌ 跟 580 闭源 driver 不兼容,modprobe 可能成功但 register 仍失败 |
| `nv_peer_mem` | Mellanox/ConnectX legacy 名字 | ❌ p5en 用 EFA 不是 mlx5,模块根本不在 |

**症状**(用错了模块名):
- daemonset / userdata 跑 `modprobe nvidia_peermem` 报 `Module not found` (好情况)
- 或者 modprobe 看似成功但 `lsmod | grep peermem` 显示 `nvidia_peermem` 在,**fi_mr_regattr 仍然 EFAULT** → 跟 expandable_segments 撞同一个症状,排错方向跑偏 (坏情况)

**修复**: `daemonset-peermem-loader.yaml` 写的是 `efa_nv_peermem` 不要改。如果你看到别人的 manifest 写 `nvidia_peermem`,那是 H100 / DGX (mlx5 InfiniBand) 教程,p5en EFA 不能用。

### 定位方法 (How to Diagnose)

1. **检查 module 是否加载**:
   ```bash
   kubectl exec -n glm51-pd ds/peermem-loader -- nsenter -t 1 -m -n -p -i -- lsmod | grep efa_nv_peermem
   # 若无输出 → 未加载
   ```

2. **检查 module 文件是否存在**:
   ```bash
   kubectl exec -n glm51-pd ds/peermem-loader -- nsenter -t 1 -m -n -p -i -- find /lib/modules -name "efa_nv_peermem.ko"
   # 期望有输出 (module 文件路径)
   ```

3. **尝试手动 modprobe**:
   ```bash
   kubectl exec -n glm51-pd ds/peermem-loader -- nsenter -t 1 -m -n -p -i -- modprobe efa_nv_peermem
   kubectl exec -n glm51-pd ds/peermem-loader -- nsenter -t 1 -m -n -p -i -- lsmod | grep efa_nv_peermem
   # 若成功 → 说明 module 可用,只是没 autoload
   ```

### 修复方法 (Fix)

**部署 DaemonSet 自动加载 module**:

`daemonset-peermem-loader.yaml`:
```yaml
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: peermem-loader
  namespace: glm51-pd
spec:
  selector:
    matchLabels:
      app: peermem-loader
  template:
    metadata:
      labels:
        app: peermem-loader
    spec:
      nodeSelector:
        node.kubernetes.io/instance-type: p5en.48xlarge
      hostPID: true
      hostNetwork: true
      containers:
      - name: peermem-loader
        image: alpine:3.19
        command: ["/bin/sh", "-c"]
        args:
        - |
          apk add util-linux
          if nsenter -t 1 -m -n -p -i -- lsmod | grep -q efa_nv_peermem; then
            echo "efa_nv_peermem already loaded"
          else
            echo "Loading efa_nv_peermem module..."
            nsenter -t 1 -m -n -p -i -- modprobe efa_nv_peermem
            echo "efa_nv_peermem loaded successfully"
          fi
          while true; do sleep 3600; done
        securityContext:
          privileged: true
```

**原理**:
- `hostPID: true` + `nsenter -t 1` → 进入 host namespace (不是 pod namespace)
- `modprobe efa_nv_peermem` → 在 host kernel 加载 module
- DaemonSet → 自动在所有 p5en.48xlarge 节点上运行

### 验证修复

```bash
# 1. 检查 DaemonSet 是否 Running
kubectl get ds -n glm51-pd peermem-loader
# 期望: DESIRED=4, CURRENT=4, READY=4 (4 节点)

# 2. 检查 log
kubectl logs -n glm51-pd -l app=peermem-loader --tail=10
# 期望: "efa_nv_peermem loaded successfully" 或 "already loaded"

# 3. 检查每个节点
kubectl get pods -n glm51-pd -l app=peermem-loader -o wide
for pod in $(kubectl get pods -n glm51-pd -l app=peermem-loader -o name); do
  echo "=== $pod ==="
  kubectl exec -n glm51-pd $pod -- nsenter -t 1 -m -n -p -i -- lsmod | grep efa_nv_peermem
done
# 期望: 每个 pod 都输出 efa_nv_peermem 行
```

### 预防措施 (Prevention)

1. **AMI bake**: 在自定义 AMI 里预配置 `/etc/modules-load.d/efa-nv-peermem.conf`:
   ```
   efa_nv_peermem
   ```
   → 避免每次都需要 DaemonSet

2. **Node bootstrap script**: EC2 launch template 的 UserData 里加:
   ```bash
   modprobe efa_nv_peermem
   ```

3. **Health check**: Node 加入 EKS 后自动检查 `lsmod | grep efa_nv_peermem`,若无 → 报警

> **(2026-06-03 W30 review)**: 上面 3 条预防措施 (AMI bake / UserData modprobe / health check) 仍可做,但 **不是必需**。Hard requirement 是 phase-C configmap 里的 `FI_HMEM_CUDA_USE_DMABUF: "1"` 和 `FI_HMEM: "cuda"`。若 dmabuf env 错(被覆盖成空 / 或镜像内 libfabric 不支持 cuda dmabuf),才需要 peermem 兜底 — 这种情况下走的是老 NVIDIA peer memory driver path。**永远先确保 dmabuf env 正确,再考虑 peermem**。

---

## 坑 #5: Prefill /health=503 是正常 (不是 Bug!)

### 症状 (Symptom)

```bash
curl http://glm51-pd-prefill-0.glm51-pd-prefill.glm51-pd.svc.cluster.local:30082/health
# 返回: 503 Service Unavailable
```

即使 prefill pod 已 Running,log 看起来也正常 (DeepGEMM JIT 完成,bootstrap 成功)。

### 根因 (Root Cause)

**SGLang PD 模式下 prefill 没有独立 scheduler**:
- Prefill 只负责 chunked prefill computation,生成 KV cache 后立即传给 decode
- Prefill **不持有 request queue / scheduler** (那些在 decode 侧)
- `/health` endpoint 需要查询 scheduler 状态 → prefill 没有 → 试图 fake bootstrap → 失败 → 返回 503

**这是 design quirk,不是 bug!**

### 定位方法 (How to Diagnose)

1. **检查是否是 prefill pod**:
   ```bash
   kubectl get pods -n glm51-pd -l glm51.role=prefill
   ```

2. **检查 decode /health**:
   ```bash
   curl http://glm51-pd-decode-0.glm51-pd-decode.glm51-pd.svc.cluster.local:30081/health
   # 期望: 200 OK
   ```

3. **检查 router /health** (推荐):
   ```bash
   curl http://glm51-pd-router.glm51-pd.svc.cluster.local:8000/health
   # 期望: 200 OK
   ```

### 正确做法 (Correct Approach)

**不要用 prefill /health 判断集群健康!**

**正确检查顺序**:
1. **Router /health** (最佳) — router 会聚合 prefill + decode 状态
2. **Decode /health** — decode 有 scheduler,/health 有意义
3. **Prefill log** — 检查是否有 "disaggregation ready" / "bootstrap complete"

```bash
# 推荐 health check
curl -sf http://glm51-pd-router.glm51-pd.svc.cluster.local:8000/health || echo "FAIL"
```

### 验证集群真正健康的方法

```bash
# 1. Router /health 200
curl -sf http://glm51-pd-router.glm51-pd.svc.cluster.local:8000/health

# 2. Decode /health 200
curl -sf http://glm51-pd-decode-0.glm51-pd-decode.glm51-pd.svc.cluster.local:30081/health

# 3. Prefill log 有 bootstrap 成功
kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep -i "disaggregation.*ready"

# 4. 真实 /generate smoke
curl http://glm51-pd-router.glm51-pd.svc.cluster.local:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "Paris", "sampling_params": {"max_new_tokens": 16}}'
# 期望: 返回 token (不是 timeout / error)
```

### 预防措施 (Prevention)

1. **文档明确说明**: README / 部署 checklist 里写清楚 "prefill /health=503 是正常"
2. **K8s readiness probe**: 只在 **decode** 和 **router** pod 上配置 `/health` probe,**prefill 不配置**
3. **监控**: Prometheus alert 只看 router/decode /health,不看 prefill

---

## 额外坑: FP8 TP=32 block_n Mismatch (Phase C 未触发,但需知道)

### 症状 (Symptom)

若尝试 **Decode TP=32** (当前 Phase C 是 TP=16):
```
ValueError: fp8.py:378: block_n=128 but shared_experts shard size=64
```

### 根因 (Root Cause)

**GLM-5.1-FP8 shared_experts 权重** 在 TP=32 下:
- 原始 shared_experts size: 2048 (假设)
- TP=32 shard: 2048 ÷ 32 = **64**
- FP8 kernel 要求 `block_n=128` (硬编码)
- 64 < 128 → ValueError

**为什么 TP=16 没问题**:
- TP=16 shard: 2048 ÷ 16 = **128** → 刚好满足 block_n=128

### 修复方法 (Fix)

**短期**: 不用 TP=32,保持 TP=16 (当前 Phase C 已这么做)

**长期**:
1. **修 FP8 kernel**: 让 block_n 动态适配 shard size (需改 CUDA kernel)
2. **或拆 PD**: Decode 用 TP=16 × 2 nodes (32 GPU) + DP=32 (而不是 TP=32 DP=32)

### 当前状态

Phase C **不受影响** (TP=16 可用)。若未来需要 TP=32 (e.g. 6-node / 8-node 集群),需先修 FP8 kernel。

---

## 额外坑: Nixl 0.33 tok/s 慢 (Phase C 已切到 Mooncake,但需知道)

### 症状 (Symptom)

若用 `KV_BACKEND=nixl` + `SGLANG_DISAGGREGATION_NIXL_BACKEND=LIBFABRIC`:
- Decode throughput: ~0.33 tok/s (Phase A monolithic 是 ~30 tok/s)
- TPOT: ~3000 ms (100× 慢)

### 根因 (Root Cause)

**W30 正在调**,当前假设:
1. **NIXL_PLUGIN_DIR 路径错**: 镜像内置 `/opt/nixl-xqun3/...`,但实际 nixl_cu13 安装在 `/usr/local/lib/python3.12/dist-packages/nixl_cu13.libs/nixl`
2. **Module name mismatch**: Python 需 `import nixl`,但 pip 装的是 `nixl_cu13` → 需 symlink
3. **未启用 dmabuf**: 同 mooncake 早期问题,需 `FI_HMEM_CUDA_USE_DMABUF=1`
4. **LIBFABRIC fi_mr_reg cap**: p5en EFA 单次 GPU register 上限 ~16-32 MB/rail,nixl 可能未做 chunking

### 当前状态

Phase C **已切到 Mooncake** (48.8 GB/s EFA path 已验证)。Nixl 作为备选,W30 继续 root-cause。

---

## 故障排查总 Flowchart

```
Pod CrashLoopBackOff?
├─ Log 有 "Bad address" × 千次?
│  └─ YES → 坑 #1 (expandable_segments)
├─ Log 有 "mlx5 device not found"?
│  └─ YES → 坑 #3 (protocol hardcoded to rdma)
├─ Log 无 "EfaTransport: Initialized"?
│  └─ YES → 坑 #2 (stale wheel shadowing)
└─ Log 有 "Operation not supported" (fi_mr_regattr)?
   └─ YES → 坑 #4 (efa_nv_peermem 未加载)

Prefill /health=503?
└─ 检查 decode /health 和 router /health → 若都 200 → 坑 #5 (正常,不是 bug)

Decode throughput <10 tok/s?
├─ KV_BACKEND=nixl?
│  └─ YES → 额外坑 (nixl 0.33 tok/s 慢,切 mooncake)
└─ KV_BACKEND=mooncake → 检查 protocol 是否 efa (不是 rdma)
```

---

## 联系

完整故障案例 logs / 调试历史:
- `/home/ubuntu/fsx/glm51_sglang/logs/`
- `/home/ubuntu/fsx/glm51_sglang/manifests/*.md` (EXPANDABLE_SEGMENTS_TRACE / PHASE_C_SMOKE_REPORT / etc.)

W31 Sub-Agent (2026-06-03)
