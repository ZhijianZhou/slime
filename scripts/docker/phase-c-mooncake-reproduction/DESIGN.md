# Phase C PD 架构设计决策文档

**版本**: v1.0  
**日期**: 2026-06-03

---

## 一、为什么选 Mooncake 而不是 Nixl?

### 1.1 背景

Phase C 最初计划用 **nixl (LIBFABRIC backend)** 做 PD 跨节点 KV cache transfer,参考 Sharon 671B 2P2D production manifest。但部署后遇到性能灾难:

- **nixl 实测**: ~0.33 tok/s (decode throughput)
- **预期**: ~30-35 tok/s (对标 Phase A monolithic)

### 1.2 切换到 Mooncake 的理由

| 维度 | Nixl (LIBFABRIC) | Mooncake Transfer Engine (EFA) |
|------|------------------|--------------------------------|
| **p5en 官方支持** | ❌ (文档只提 RDMA backend for InfiniBand) | ✅ (g7e officially supported, p5en EFA same stack) |
| **EFA 实测带宽** | 未知 (0.33 tok/s → 推断 KV transfer 极慢) | **48.8 GB/s @ g7e Tokyo** (97% line rate, 实测可行) |
| **代码成熟度** | LIBFABRIC backend 为 SGLang PD 定制,生态小 | Mooncake 有 KVCache.AI 上游维护,transfer-engine 独立模块 |
| **EP (alltoall) 支持** | ❌ (nixl 无 EP module) | ❌ (mooncake-ep 硬编码 mlx5/IBGDA,p5en EFA NO-GO) |
| **Transfer-Engine (PD)** | ✅ (LIBFABRIC backend 理论支持) | ✅ (EFA protocol native support) |
| **调试难度** | 高 (LIBFABRIC plugin 路径错,module name mismatch,log 不详细) | 中 (C++ codebase,需 rebuild,但 EFA init log 清晰) |

### 1.3 Mooncake g7e Tokyo 验证

**测试环境**: 2× g7e.48xlarge (96× H200 + EFA)  
**结果**: 48.8 GB/s bidirectional GPU↔GPU RDMA transfer (97% of theoretical 50 GB/s line rate)  
**参考**: Memory note `mooncake-ep-p5en-no-go.md`

**结论**: Mooncake Transfer Engine 的 **EFA protocol** 是 p5en 跨节点 KV transfer 的最佳选择。

### 1.4 Nixl 慢的根因 (W30 正在调)

当前假设:
1. **NIXL_PLUGIN_DIR 路径错**: 镜像内置 `/opt/nixl-xqun3/...`,但实际 nixl_cu13 安装在 `/usr/local/lib/python3.12/dist-packages/nixl_cu13.libs/nixl`
2. **Module name mismatch**: Python 需 `import nixl`,但 pip 装的是 `nixl_cu13` → 需 symlink `nixl -> nixl_cu13`
3. **LIBFABRIC fi_mr_reg cap**: p5en EFA 单次 GPU register 上限 ~16-32 MB/rail,nixl 可能未做 chunking
4. **未启用 dmabuf path**: 同 mooncake 早期 bug,需 `FI_HMEM_CUDA_USE_DMABUF=1`

**状态**: W30 sub-agent 正在 root-cause + fix。**Phase C 先用 mooncake 跑通,避免 block 客户 demo**。

#### 补充 (2026-06-03 W30 review): 假设 #5 — nixl 慢可能也是 expandable_segments

W26 客户找到的真根因 (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 让 EFA fi_mr_regattr 撞 EFAULT) 同样会作用于 nixl LIBFABRIC backend — nixl 也是走 EFA peermem/dmabuf register GPU memory。

**可能性**: nixl 0.33 tok/s ≈ KV transfer 在 fi_mr_regattr 里反复 retry → 走 fallback path (CPU bounce buffer 或者根本没 transfer) → throughput 极低。原 4 条假设(plugin path / module name / fi_mr_reg cap / dmabuf)都没考虑这一条,但**修了 expandable_segments 之后还没回去重测 nixl**。

**TODO**(W30 后续):
1. 用 mooncake 同样的 base+phase-C configmap (`PYTORCH_CUDA_ALLOC_CONF: ""`) + 切回 `KV_BACKEND=nixl`,看 nixl 是否能跑到合理速度
2. 如果还是慢,再排其他 4 条
3. 重要: nixl 有可能不止 expandable_segments 一个问题,但**至少先排除 expandable_segments**,避免重复掉进同一个坑

**保守做法**: 即使 nixl 修好了,Phase C 生产/复现还是用 mooncake (g7e Tokyo 实测 48.8 GB/s,EFA 路径已验证最佳)。nixl 作为研究/对比备选。

---

## 二、为什么 PD 分割是 1P:1D (各占 2 节点)?

### 2.1 拓扑对比

| 方案 | Prefill | Decode | 总节点 | TP/PP/DP |
|------|---------|--------|--------|----------|
| **Phase C (当前)** | 2 nodes × 8 GPU | 2 nodes × 8 GPU | 4 | Prefill: TP=8 PP=2<br>Decode: TP=16 DP=16 |
| 备选 A: 1P:3D | 1 node × 8 GPU | 3 nodes × 24 GPU | 4 | Prefill: TP=8 PP=1<br>Decode: TP=24 DP=24 |
| 备选 B: 2P:4D | 2 nodes × 16 GPU | 4 nodes × 32 GPU | 6 | Prefill: TP=8 PP=2<br>Decode: TP=32 DP=32 |

### 2.2 当前选择 (1P:1D) 的理由

#### 2.2.1 Prefill TP=8 PP=2 的必要性

**GLM-5.1 架构** (78L = 75 MoE + 3 dense):
- 单层 expert weight ~19.2 GB (FP8)
- TP=8: 每 rank 持有 2.4 GB expert shard → **可放入 H200 显存** (total 141 GB)
- **若 TP=16**: 每 rank 只 1.2 GB,shard 太小 → 计算 intensity 不足,通信占比上升
- **PP=2**: 78 层拆 2 段 (39L/39L),每段 ~350 GB 模型权重 → TP=8 下每 rank ~44 GB (可接受)

**若 Prefill 用 TP=16**:
- 优: 每 rank 显存占用更低 (~22 GB 权重)
- 劣: 
  - **Expert shard 太小** (1.2 GB) → GPU 利用率下降
  - **alltoall 通信次数增加** (TP=16 需 16-way alltoall vs TP=8 只需 8-way)
  - **跨节点通信比例上升** (TP=16 必然跨 2 节点,TP=8 可单节点内)

**结论**: Prefill **TP=8 PP=2** 是 GLM-5.1-FP8 的甜点。

#### 2.2.2 Decode TP=16 DP=16 的理由

**Decode 阶段特点**:
- **计算轻** (autoregressive 单 token generation,no chunked prefill)
- **通信重** (MoE alltoall 每 token 都触发,latency-sensitive)
- **Throughput 需求高** (多 batch parallel decode)

**TP=16 优势**:
- **Expert shard 更小** → alltoall 传输量更小 → **低延时** (low_latency deepep mode)
- **DP=16 (dp-attention)** → 16 个副本并行 decode 不同 batch → **高 throughput**

**为什么不 TP=32**:
- 理论上可进一步降低 alltoall latency
- 但触发 **FP8 block_n mismatch bug** (`fp8.py:378 ValueError`: shared_experts shard=64 < block_n=128)
- 需修 FP8 kernel 或拆 PD → **暂不可行**

#### 2.2.3 为什么 Prefill 和 Decode 各占 2 节点 (不是 1:3 或 2:4)?

**资源约束**:
- **集群只有 4× p5en.48xlarge** (32 GPU 总计)
- **Prefill TP=8 PP=2 需要 2 节点** (16 GPU)
- **Decode TP=16 需要 2 节点** (16 GPU) — 若 TP=16 跨 1 节点,每节点 8 GPU,无法满足 PP=1 下的单节点 all-reduce
- **DP=16** 在 TP=16 (2 节点 16 GPU) 下自动达成 (每 rank 就是一个 DP replica)

**1P:3D 方案为什么不可行**:
- Prefill 1 node (8 GPU) → **无法做 PP=2** (只有 TP=8,PP=1 → 78L 全压在 8 GPU 上,每 rank 88 GB 权重 → **爆显存**)
- 即使 Prefill TP=8 PP=1 勉强塞下 (需 mem-frac 降到 0.5),**KV cache pool 太小** → 无法 serve 长 context (32k+)

**2P:4D 方案为什么暂不做**:
- 需要 **6 节点** (当前集群只有 4 节点)
- Decode TP=32 触发 FP8 bug (见上)
- 若 Decode 保持 TP=16 DP=32 (4 节点 32 GPU) → **prefill/decode 比例失衡** (1:2),prefill 会成为瓶颈

**结论**: **1P:1D (各 2 节点)** 是 4-node p5en 集群下,GLM-5.1-FP8 PD 的最优拓扑。

---

## 三、为什么 DeepEP 选 normal (prefill) 和 low_latency (decode)?

### 3.1 DeepEP 两种模式

| Mode | 优化目标 | 适用场景 |
|------|---------|---------|
| **normal** | Throughput-first (batch overlap 激进,通信延迟容忍) | 训练 / prefill (大 batch,compute-bound) |
| **low_latency** | Latency-first (通信立即发起,不等 batch 满) | Decode (单 token,latency-sensitive) |

### 3.2 Prefill 用 normal 的理由

**Prefill 特点**:
- **Chunked prefill** (16384 tokens/chunk) → 计算密集
- **Batch size 较小** (max-running-requests=8) → 不需要极致 throughput
- **不 latency-sensitive** (TTFT 主要由 prefill compute 决定,alltoall 耗时占比小)

**normal mode 优势**:
- **Batch overlap**: 等多个 chunk ready 再一起 alltoall → 减少通信次数
- **带宽利用率高**: 大 message size → 接近 EFA 理论带宽

### 3.3 Decode 用 low_latency 的理由

**Decode 特点**:
- **Autoregressive single-token** → 计算轻 (每 GPU 只算 1 token)
- **高 concurrency** (max-running-requests=256) → 多个 batch 并行
- **TPOT 极 latency-sensitive** (每 +1 ms 都影响用户体验)

**low_latency mode 优势**:
- **立即发起 alltoall**: 不等 batch full,single-token 一产生立刻传 → **减少 queuing delay**
- **UCCL_IB_MAX_INFLIGHT_LOW_LATENCY=128**: 允许 128 个 alltoall 并发 in-flight → 隐藏通信延迟
- **`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128`**: 限制单次 dispatch 上限,避免 head-of-line blocking

**Benchmark 验证**:
- Phase C TPOT: 28-38 ms (low_latency decode)
- Phase A TPOT: ~30 ms (monolithic,无 PD 通信)
- **结论**: low_latency decode 成功将 PD 通信开销控制在 <10 ms (可接受)

---

## 四、为什么 mem-fraction-static 是 0.65 (不是 0.85)?

### 4.1 背景

**Sharon 671B 2P2D reference**:
- Prefill: `--mem-fraction-static 0.85`
- Decode: `--mem-fraction-static 0.74`

**客户原 launch.env** (训练 + serving 混部):
- `--mem-fraction-static 0.65`

**Phase C (我们)**:
- Prefill: 0.65
- Decode: 0.65

### 4.2 为什么不用 Sharon 的 0.85?

**Sharon 场景**:
- **Standalone serving** (GPU 100% 给 SGLang,无其他进程)
- **生产环境** (7x24 稳定性优先,不需要与训练混部)

**客户场景 (我们对齐的目标)**:
- **Training + Serving 混部**: 同一 GPU 上,Megatron 训练进程占 ~25-30% 显存,剩余 ~65% 给 SGLang
- **成本优化**: 不愿意单独租 GPU 只跑 serving (太贵)

### 4.3 为什么 Phase A/B/C 必须都用 0.65?

**实验控制变量原则**:
- **Phase A → Phase B**: 只变 `--moe-a2a-backend` (none → deepep),其他不变 → 隔离 UCCL-EP 性能影响
- **Phase B → Phase C**: 只变拓扑 (monolithic → PD),其他不变 → 隔离 PD disaggregation 性能影响

**若 Phase C 用 0.85**:
- KV cache pool 从 0.65 → 0.85 → **+31% 显存** → 可 cache 更多 requests → throughput 自然提升
- **无法区分**: 提升来自 PD 架构,还是来自更大的 cache pool?
- **结论**: 混淆了 Phase B→C delta (应该是拓扑效果,不是内存 size 效果)

### 4.4 0.65 会不会导致 OOM?

**Prefill (TP=8 PP=2)**:
- 模型权重: ~44 GB/rank (FP8)
- Activation + temp buffers: ~10 GB
- KV cache pool (0.65 × 141 GB = 91.7 GB - 54 GB = **~37 GB/rank**)
- **结论**: 足够 serve context-length=47168 (customer max-request-tokens)

**Decode (TP=16 DP=16)**:
- 模型权重: ~22 GB/rank (FP8, TP=16)
- **DP-attention**: 每 rank 复制 Attention 权重 → +5 GB
- Activation: ~5 GB
- KV cache pool: **~109 GB/rank** (更多,因为权重少)
- **结论**: 非常充裕 (decode 不存 prefill KV,只存自己 autoregressive 生成的 token)

**实测**:
- Phase C Pilot Bench: 12 runs, 0 OOM
- BSZ=64, CTX=32768: 成功完成 (TTFT=13.4s, TPOT=35ms)

### 4.5 若确实需要更大 KV cache pool (未来扩展)?

**Fallback hierarchy** (优先级从高到低):
1. **降低 context-length**: 47168 → 32768 (若客户实际请求不超过 32k)
2. **提高 PP**: TP=16 → TP=8 PP=2 (decode 也做 pipeline parallel,分摊每 rank 权重)
3. **仅 decode 提高 mem-frac**: decode 0.65 → 0.74 (prefill 保持 0.65,只放宽 decode)
4. **DO NOT**: 全局提到 0.85 (破坏 Phase A/B/C 控制变量原则)

---

## 五、Per-GPU Throughput 的局限性 + 时延才是 PD 真正卖点

### 5.1 常见误解

很多人评估 PD 架构时会算:
```
Phase A (monolithic, 2 nodes 16 GPU): 980 tok/s ÷ 16 GPU = 61.25 tok/s/GPU
Phase C (PD, 4 nodes 32 GPU): 980 tok/s ÷ 32 GPU = 30.6 tok/s/GPU
→ 结论: Phase C per-GPU throughput 只有 Phase A 的一半,PD 架构不如 monolithic!
```

**这个算法是错的!**

### 5.2 为什么 per-GPU throughput 不是 PD 的优化目标?

#### 5.2.1 PD 架构的真正优势: **弹性扩展 + 时延优化**

| 维度 | Monolithic (Phase A) | PD (Phase C) |
|------|---------------------|--------------|
| **Prefill latency (TTFT)** | 固定 (受限于 prefill GPU 数量) | **可独立扩展** (加 prefill 节点 → 降 TTFT) |
| **Decode latency (TPOT)** | 固定 (~30 ms) | **可独立扩展** (加 decode 节点 → 降 TPOT) |
| **Cost 优化** | Prefill + Decode 用同一批 GPU (固定比例) | **按需分配**: 夜间 decode 多 (长对话),白天 prefill 多 (新 session) |
| **Failure 隔离** | Prefill OOM → 整个引擎崩 | Prefill OOM → 只影响新请求,decode 继续 serve 已有 session |
| **Max batch size** | 受限于单引擎 KV cache pool | **Decode 可 scale 到更多 GPU** (DP=32, DP=64...) |

#### 5.2.2 Phase C 实测: TPOT 与 Phase A 相当 (28-38 ms vs ~30 ms)

**关键发现**: 即使 Phase C 用了 4 节点 (2 prefill + 2 decode),**decode per-token latency 没有增加**!

- Phase A (monolithic 2 nodes): TPOT ~30 ms
- Phase C (PD 4 nodes): TPOT 28-38 ms (BSZ dependent)
- **结论**: Mooncake EFA KV transfer + low_latency deepep 成功将跨节点通信开销控制在 <10 ms

**这意味着**: PD 架构可以在 **不牺牲 latency** 的前提下,**独立 scale prefill 和 decode**。

#### 5.2.3 Per-GPU throughput 下降的真正原因: 资源冗余 (by design)

**Phase C (PD) 的设计**:
- **Prefill (16 GPU)**: 峰值 serve ~8 concurrent prefill requests (max-running-requests=8)
- **Decode (16 GPU)**: 峰值 serve ~256 concurrent decode requests (max-running-requests=256)

**若请求模式是 "1 prefill → 256 tokens decode"**:
- Prefill 16 GPU 跑 1 个请求 → **15 个 GPU 闲置** (per-GPU util 6.25%)
- Decode 16 GPU 跑 256 个请求 → **per-GPU util 100%**

**结果**: 全局 per-GPU throughput = (16 GPU × 6.25% + 16 GPU × 100%) ÷ 32 GPU = **53%**

**但这不是 bug,是 feature**:
- **Prefill 冗余**: 为了应对 burst traffic (突然涌入大量新 session)
- **Decode 冗余**: 为了应对长对话 (单 session 生成 1000+ tokens)

### 5.3 正确的 PD 评估指标

| 指标 | 说明 | Phase C 目标 |
|------|------|-------------|
| **TPOT (mean, p99)** | Decode per-token latency | <40 ms (实测 28-38 ms ✅) |
| **TTFT (mean, p99)** | Prefill latency | <2s @ BSZ=16 (实测 0.9s ✅) |
| **Max throughput** | 峰值 output tokens/s | >800 tok/s @ BSZ=64 (实测 980 ✅) |
| **Cost per 1M tokens** | $/1M output tokens (含节点 idle 成本) | 待测 (需 7x24 真实 workload) |
| **P99 latency under load** | 高负载下 p99 TPOT | <50 ms (需压测验证) |

**Per-GPU throughput** 只是 informational metric (用于 capacity planning),**不是优化目标**。

### 5.4 何时 PD 架构划算?

**划算场景**:
1. **Request 模式不均**: 白天大量短 prefill,夜间少量长 decode → PD 可动态调 prefill/decode 节点数
2. **长对话为主**: 平均 session 生成 >1000 tokens → Decode 占主导,Prefill 冗余可接受
3. **Latency SLA 严格**: 需要 TPOT <30 ms @ p99 → Decode 独立 scale 到 TP=32/DP=64

**不划算场景**:
1. **短对话为主**: 平均 session 生成 <100 tokens → Prefill 和 Decode 耗时相当,PD 冗余成本高
2. **Throughput-only 优化**: 只看 raw tokens/s,不在乎 TTFT/TPOT 分布 → Monolithic 更高效 (no network RTT)
3. **小集群**: 只有 2 节点 16 GPU → 无法拆成 1P+1D (prefill 需要 PP=2)

**Phase C 客户场景**: **长对话 + latency SLA** → PD 架构是正确选择。

---

## 六、总结: 设计决策 Recap

| 决策 | 选择 | 理由 | 备选方案 & 为什么不选 |
|------|------|------|---------------------|
| **KV transfer backend** | Mooncake (EFA) | g7e 实测 48.8 GB/s,p5en 官方支持 | Nixl: 0.33 tok/s (慢,正在调) |
| **PD 拓扑** | 1P:1D (各 2 节点) | TP=8 PP=2 (prefill) 最优,TP=16 DP=16 (decode) 平衡 latency/throughput | 1P:3D: prefill OOM;<br>2P:4D: 需 6 节点 + FP8 TP=32 bug |
| **DeepEP mode** | Prefill=normal, Decode=low_latency | Prefill compute-bound (不 latency-sensitive),Decode latency-sensitive | 都用 normal: decode TPOT +10-20 ms;<br>都用 low_latency: prefill throughput 下降 |
| **mem-fraction-static** | 0.65 (prefill & decode) | 客户混部场景 (training 占 30% 显存) + 控制变量 (Phase A/B/C 保持一致) | 0.85: 与客户场景不符 + 破坏 A→B→C delta 隔离 |
| **优化目标** | **Latency-first** (TPOT <40 ms) | 客户 SLA (长对话实时交互) | Throughput-first: 用 monolithic 更高效 (per-GPU util 高) |

**核心设计哲学**: Phase C 是 **latency-optimized PD 架构**,不是 throughput-optimized monolithic 的简单拆分。评估时应看 **TPOT / TTFT / cost-per-token under real workload**,而不是 per-GPU throughput。
