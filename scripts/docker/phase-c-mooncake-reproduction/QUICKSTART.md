# Phase C 快速上手 (5 分钟速查卡)

**一句话**: GLM-5.1 FP8 PD 分离架构,Mooncake EFA KV transfer,4× p5en (32 GPU)

---

## 🚀 5 步部署 (10 分钟)

```bash
cd /home/ubuntu/fsx/glm51_sglang/docs/phase-c-mooncake-reproduction/scripts
bash deploy.sh
```

**或手动**:
```bash
kubectl apply -f manifests/daemonset-peermem-loader.yaml
kubectl apply -f manifests/configmap-*.yaml
kubectl apply -f manifests/statefulset-phase-C-*.yaml
kubectl apply -f manifests/deployment-phase-C-router.yaml

# Smoke test (用真问题,不是 "Paris" — Paris 是答案,模型 echo 都能命中)
kubectl exec -n glm51-pd deploy/glm51-pd-router -- \
  curl http://localhost:8000/generate \
    -H "Content-Type: application/json" \
    -d '{"text":"What is the capital of France?","sampling_params":{"max_new_tokens":16}}' \
  | grep -qi "paris" && echo "smoke OK" || echo "FAIL: 响应不含 paris,可能 garbage token"
```

**注**(2026-06-03 W30 review): 仅检查 HTTP 200 + `"text"` 字段是不够的(W22 撞过雷,服务返 garbage 但结构 OK)。完整 smoke 验收看 [README §3 Step 5 补充](README.md#step-5-smoke-test) 的 5 条 assert。

---

## ⚠️ 5 个必知的坑

| # | 坑 | 症状 | 修复 |
|---|-----|------|------|
| 1 | **expandable_segments** | `fi_mr_regattr Bad address` × 千次 | configmap 设 `PYTORCH_CUDA_ALLOC_CONF: ""` |
| 2 | Stale mooncake wheel | log 无 "EfaTransport: Initialized" | 重新 build 镜像,purge stale wheel |
| 3 | Protocol 硬编码 | `protocol: rdma` (不是 efa) | 应用 PR #25083 patch (hot-patch entrypoint) |
| 4 | peermem 不 autoload | `lsmod` 无 efa_nv_peermem | 部署 DaemonSet |
| 5 | prefill /health=503 | curl prefill /health → 503 | **正常!** 用 router /health |

详见 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

---

## 📊 性能基线 (验证范围)

| 指标 | 期望值 | 说明 |
|------|--------|------|
| TPOT | 28-40 ms | BSZ=1: ~28ms, BSZ=64: ~38ms |
| Throughput | >800 tok/s @ BSZ=64 | 峰值 980 tok/s (Phase C pilot bench) |
| TTFT | 0.5-15s | 随 BSZ × CTX 变化 (prefill compute) |

**若偏离**: 检查是否触发 5 个坑 → [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

---

## 🔍 健康检查 (3 条命令)

```bash
# 1. Router /health (最重要!)
kubectl exec -n glm51-pd deploy/glm51-pd-router -- curl -sf http://localhost:8000/health
# 期望: 200 OK

# 2. Mooncake EFA init (验证不是 stale wheel)
kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep "EfaTransport: Initialized" | wc -l
# 期望: 16 (每 rank 16 EFA devices)

# 3. expandable_segments 未触发
kubectl logs -n glm51-pd glm51-pd-prefill-0 | grep -c "Bad address"
# 期望: 0
```

---

## 🛠️ 关键配置速查

```yaml
# Phase C prefill/decode configmap (关键 env)
KV_BACKEND: "mooncake"                   # 不是 nixl (nixl 0.33 tok/s 慢)
MOONCAKE_PROTOCOL: "efa"                 # 不是 rdma
PYTORCH_CUDA_ALLOC_CONF: ""              # 覆盖 base 的 expandable_segments ⚠️
FI_HMEM_CUDA_USE_DMABUF: "1"             # EFA dmabuf path
FI_HMEM: "cuda"

# Prefill
TP: 8, PP: 2, mem-frac: 0.65, deepep: normal

# Decode
TP: 16, DP: 16, mem-frac: 0.65, deepep: low_latency, dp-attention
```

---

## 📁 文档结构

```
phase-c-mooncake-reproduction/
├── README.md                # 主文档 (5 步部署 + 验证)
├── DESIGN.md                # 设计决策 (为啥这么做)
├── TROUBLESHOOTING.md       # 5 个坑详解 + 排查 playbook
├── CHANGELOG.md             # W3-W31 时间线
├── QUICKSTART.md            # 本文件 (5 分钟速查)
├── scripts/deploy.sh        # 自动化部署脚本
└── manifests/               # 13 个 K8s manifests (symlinks)
```

**读完 README.md (16 KB, ~5 min) 就能从零部署!**

**(2026-06-03 W30 review)** 注: 文档里的 manifests 是真实文件副本(不是 symlinks)。manifests 数量含 Dockerfile 是 13 个。

---

## 🆘 故障速查

| 看到这个... | 原因 | 去哪儿看 |
|------------|------|---------|
| Pod CrashLoopBackOff | 5 个坑之一 | TROUBLESHOOTING.md § 对应坑 |
| TPOT >100 ms | DeepGEMM cache miss / CPU throttle | TROUBLESHOOTING.md § "故障排查总 Flowchart" |
| Throughput <500 tok/s | Stale wheel / protocol 错 | TROUBLESHOOTING.md § 坑 #2/#3 |
| "为啥不用 nixl?" | 设计决策 | DESIGN.md § 一 |
| "为啥 mem-frac 0.65 不是 0.85?" | 控制变量 + 客户对齐 | DESIGN.md § 四 |

---

## 📞 联系

- **完整文档**: `/home/ubuntu/fsx/glm51_sglang/docs/phase-c-mooncake-reproduction/`
- **Manifests 源**: `/home/ubuntu/fsx/glm51_sglang/manifests/`
- **Memory notes**: `~/.claude/projects/.../memory/*.md`

**作者**: W31 Sub-Agent (2026-06-03) — 基于 W3-W30 调试历史
