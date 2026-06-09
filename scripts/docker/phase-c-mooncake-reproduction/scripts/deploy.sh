#!/usr/bin/env bash
#
# Phase C PD 分离 + Mooncake EFA 自动化部署脚本
#
# 用法:
#   bash deploy.sh                    # 完整 5 步部署
#   bash deploy.sh --skip-peermem     # 跳过 Step 1 (peermem DaemonSet 已部署过)
#   bash deploy.sh --verify-only      # 只做验证 (不 kubectl apply)
#
# 前提:
#   - kubectl 已配置,指向正确的 EKS 集群
#   - 当前目录: /home/ubuntu/fsx/glm51_sglang/docs/phase-c-mooncake-reproduction/scripts/
#   - manifests 在 ../manifests/ (或通过 $MANIFESTS_DIR 自定义)
#
# 作者: W31 Sub-Agent (2026-06-03)

set -euo pipefail

# ==================== 配置区 ====================

NAMESPACE="${NAMESPACE:-glm51-pd}"
MANIFESTS_DIR="${MANIFESTS_DIR:-../manifests}"
SKIP_PEERMEM="${SKIP_PEERMEM:-false}"
VERIFY_ONLY="${VERIFY_ONLY:-false}"
ROUTER_SVC="glm51-pd-router.${NAMESPACE}.svc.cluster.local:8000"

# 解析命令行参数
for arg in "$@"; do
  case $arg in
    --skip-peermem)
      SKIP_PEERMEM=true
      shift
      ;;
    --verify-only)
      VERIFY_ONLY=true
      shift
      ;;
    --help|-h)
      echo "用法: bash deploy.sh [--skip-peermem] [--verify-only]"
      echo "  --skip-peermem    跳过 Step 1 (peermem DaemonSet 已部署)"
      echo "  --verify-only     只验证,不实际 kubectl apply"
      exit 0
      ;;
  esac
done

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

info() {
  echo -e "${GREEN}[INFO]${NC} $*"
}

warn() {
  echo -e "${YELLOW}[WARN]${NC} $*"
}

error() {
  echo -e "${RED}[ERROR]${NC} $*"
}

# ==================== Step 0: 前置检查 ====================

step0_preflight() {
  info "Step 0: 前置检查 (Preflight Checks)"

  # 检查 kubectl 可用
  if ! command -v kubectl &>/dev/null; then
    error "kubectl not found in PATH"
    exit 1
  fi
  info "  kubectl: $(kubectl version --client --short 2>&1 | head -1)"

  # 检查集群连通性
  if ! kubectl cluster-info &>/dev/null; then
    error "kubectl cluster-info failed — 集群不可达"
    exit 1
  fi
  info "  Cluster: $(kubectl config current-context)"

  # 检查 namespace 存在
  if ! kubectl get namespace "$NAMESPACE" &>/dev/null; then
    warn "  Namespace $NAMESPACE 不存在,尝试创建..."
    if [ "$VERIFY_ONLY" = "false" ]; then
      kubectl create namespace "$NAMESPACE"
      info "  Namespace $NAMESPACE 已创建"
    else
      warn "  (VERIFY_ONLY 模式,跳过创建)"
    fi
  else
    info "  Namespace: $NAMESPACE 存在"
  fi

  # 检查 manifests 目录
  if [ ! -d "$MANIFESTS_DIR" ]; then
    error "Manifests 目录不存在: $MANIFESTS_DIR"
    exit 1
  fi
  info "  Manifests 目录: $MANIFESTS_DIR"

  # 检查关键 manifest 文件
  local required_files=(
    "daemonset-peermem-loader.yaml"
    "configmap-env-efa-base.yaml"
    "configmap-phase-C-prefill.yaml"
    "configmap-phase-C-decode.yaml"
    "statefulset-phase-C-prefill.yaml"
    "statefulset-phase-C-decode.yaml"
    "deployment-phase-C-router.yaml"
  )
  for file in "${required_files[@]}"; do
    if [ ! -f "$MANIFESTS_DIR/$file" ]; then
      error "  缺少必需文件: $file"
      exit 1
    fi
  done
  info "  所有必需 manifests 文件存在 ✓"

  # 检查 RBAC / PV-PVC (可选,若不存在给警告)
  if [ -f "$MANIFESTS_DIR/rbac.yaml" ]; then
    info "  发现 rbac.yaml (推荐先 apply)"
  fi
  if [ -f "$MANIFESTS_DIR/pv-pvc-fsx.yaml" ]; then
    info "  发现 pv-pvc-fsx.yaml (推荐先 apply)"
  fi

  echo ""
}

# ==================== Step 1: EFA peermem DaemonSet ====================

step1_peermem() {
  if [ "$SKIP_PEERMEM" = "true" ]; then
    warn "Step 1: EFA peermem DaemonSet (SKIPPED via --skip-peermem)"
    echo ""
    return
  fi

  info "Step 1: 部署 EFA peermem DaemonSet"

  if [ "$VERIFY_ONLY" = "false" ]; then
    kubectl apply -f "$MANIFESTS_DIR/daemonset-peermem-loader.yaml"

    # 等待 DaemonSet Ready
    info "  等待 DaemonSet pods Ready (最多 60s)..."
    if kubectl wait --for=condition=ready pod \
        -l app=peermem-loader \
        -n "$NAMESPACE" \
        --timeout=60s &>/dev/null; then
      info "  DaemonSet Ready ✓"
    else
      warn "  DaemonSet pods 未在 60s 内 Ready (继续,但需手动检查)"
    fi

    # 检查 log
    info "  检查 peermem 加载状态..."
    local pod
    pod=$(kubectl get pods -n "$NAMESPACE" -l app=peermem-loader -o name | head -1)
    if [ -n "$pod" ]; then
      kubectl logs -n "$NAMESPACE" "$pod" --tail=5 | grep -i "efa_nv_peermem" || true
    fi
  else
    info "  (VERIFY_ONLY 模式,跳过 apply)"
  fi

  echo ""
}

# ==================== Step 2: ConfigMaps ====================

step2_configmaps() {
  info "Step 2: 部署 ConfigMaps (环境变量 + 启动参数)"

  local cm_files=(
    "configmap-env-efa-base.yaml"
    "configmap-env-uccl-coexist.yaml"
    "configmap-phase-C-prefill.yaml"
    "configmap-phase-C-decode.yaml"
    "configmap-phase-C-router.yaml"
  )

  if [ "$VERIFY_ONLY" = "false" ]; then
    for file in "${cm_files[@]}"; do
      info "  Applying $file..."
      kubectl apply -f "$MANIFESTS_DIR/$file"
    done

    # 验证关键 env 设置
    info "  验证关键 env 设置..."
    local prefill_cm="glm51-pd-phase-c-prefill"
    local kv_backend
    kv_backend=$(kubectl get cm -n "$NAMESPACE" "$prefill_cm" -o jsonpath='{.data.KV_BACKEND}' 2>/dev/null || echo "")
    local protocol
    protocol=$(kubectl get cm -n "$NAMESPACE" "$prefill_cm" -o jsonpath='{.data.MOONCAKE_PROTOCOL}' 2>/dev/null || echo "")
    local alloc_conf
    alloc_conf=$(kubectl get cm -n "$NAMESPACE" "$prefill_cm" -o jsonpath='{.data.PYTORCH_CUDA_ALLOC_CONF}' 2>/dev/null || echo "NOT_SET")

    info "    KV_BACKEND: ${kv_backend:-NOT_SET}"
    info "    MOONCAKE_PROTOCOL: ${protocol:-NOT_SET}"
    info "    PYTORCH_CUDA_ALLOC_CONF: '${alloc_conf}' (期望空字符串,覆盖 base 的 expandable_segments)"

    if [ "$kv_backend" != "mooncake" ]; then
      warn "    KV_BACKEND 不是 mooncake,可能用 nixl (慢!)"
    fi
    if [ "$protocol" != "efa" ]; then
      warn "    MOONCAKE_PROTOCOL 不是 efa,可能用 rdma (不支持 p5en EFA)"
    fi
    if [ "$alloc_conf" != "" ]; then
      warn "    PYTORCH_CUDA_ALLOC_CONF 非空 (若是 expandable_segments:True → 会触发 Bad address 坑!)"
    fi
  else
    info "  (VERIFY_ONLY 模式,跳过 apply)"
  fi

  echo ""
}

# ==================== Step 3: StatefulSets (Prefill + Decode) ====================

step3_statefulsets() {
  info "Step 3: 部署 Prefill + Decode StatefulSets"

  if [ "$VERIFY_ONLY" = "false" ]; then
    info "  Applying statefulset-phase-C-prefill.yaml..."
    kubectl apply -f "$MANIFESTS_DIR/statefulset-phase-C-prefill.yaml"

    info "  Applying statefulset-phase-C-decode.yaml..."
    kubectl apply -f "$MANIFESTS_DIR/statefulset-phase-C-decode.yaml"

    # 等待 pods Running (不等 Ready,因为 DeepGEMM JIT 可能需要 3-5 分钟)
    info "  等待 pods Running (最多 120s)..."
    if kubectl wait --for=jsonpath='{.status.phase}'=Running pod \
        -l glm51.phase=C,glm51.role=prefill \
        -n "$NAMESPACE" \
        --timeout=120s &>/dev/null; then
      info "  Prefill pods Running ✓"
    else
      warn "  Prefill pods 未在 120s 内 Running (可能镜像拉取慢,手动检查)"
    fi

    if kubectl wait --for=jsonpath='{.status.phase}'=Running pod \
        -l glm51.phase=C,glm51.role=decode \
        -n "$NAMESPACE" \
        --timeout=120s &>/dev/null; then
      info "  Decode pods Running ✓"
    else
      warn "  Decode pods 未在 120s 内 Running (可能镜像拉取慢,手动检查)"
    fi

    # 显示 pod 分布 (验证 anti-affinity)
    info "  Pod 分布 (验证 podAntiAffinity):"
    kubectl get pods -n "$NAMESPACE" -l glm51.phase=C -o wide | awk 'NR==1 || /prefill|decode/' || true
  else
    info "  (VERIFY_ONLY 模式,跳过 apply)"
  fi

  echo ""
}

# ==================== Step 4: Router Deployment ====================

step4_router() {
  info "Step 4: 部署 Router Deployment"

  if [ "$VERIFY_ONLY" = "false" ]; then
    kubectl apply -f "$MANIFESTS_DIR/deployment-phase-C-router.yaml"

    # 等待 router Running
    info "  等待 router pod Ready (最多 180s,含 pip install sglang-router)..."
    if kubectl wait --for=condition=ready pod \
        -l app=glm51-pd-router,glm51.phase=C \
        -n "$NAMESPACE" \
        --timeout=180s &>/dev/null; then
      info "  Router Ready ✓"
    else
      warn "  Router 未在 180s 内 Ready (pip install 可能慢,手动检查)"
    fi
  else
    info "  (VERIFY_ONLY 模式,跳过 apply)"
  fi

  echo ""
}

# ==================== Step 5: Smoke Test ====================

step5_smoke() {
  info "Step 5: Smoke Test (健康检查 + /generate)"

  if [ "$VERIFY_ONLY" = "true" ]; then
    info "  (VERIFY_ONLY 模式,跳过 smoke test)"
    echo ""
    return
  fi

  # 5.1 检查 router /health
  info "  [5.1] 检查 router /health (最多 10 次 × 30s = 5min)..."
  local attempt=0
  local max_attempts=10
  local router_healthy=false

  while [ $attempt -lt $max_attempts ]; do
    attempt=$((attempt + 1))
    local http_code
    http_code=$(kubectl exec -n "$NAMESPACE" deploy/glm51-pd-router -- \
      curl -sf -o /dev/null -w '%{http_code}' "http://localhost:8000/v1/models" 2>/dev/null || echo "000")

    if [ "$http_code" = "200" ]; then
      info "    Router /health: 200 OK ✓"
      router_healthy=true
      break
    else
      warn "    Attempt $attempt/$max_attempts: HTTP $http_code (等待 30s...)"
      sleep 30
    fi
  done

  if [ "$router_healthy" = "false" ]; then
    error "  Router /health 未在 5min 内返回 200 — 部署可能失败"
    warn "  手动检查: kubectl logs -n $NAMESPACE deploy/glm51-pd-router"
    echo ""
    exit 1
  fi

  # 5.2 检查 decode /health (optional,router OK 就够了)
  info "  [5.2] 检查 decode /health..."
  local decode_pod="glm51-pd-decode-0"
  if kubectl get pod -n "$NAMESPACE" "$decode_pod" &>/dev/null; then
    local decode_http
    decode_http=$(kubectl exec -n "$NAMESPACE" "$decode_pod" -- \
      curl -sf -o /dev/null -w '%{http_code}' "http://localhost:30081/health" 2>/dev/null || echo "000")
    if [ "$decode_http" = "200" ]; then
      info "    Decode /health: 200 OK ✓"
    else
      warn "    Decode /health: HTTP $decode_http (可能还在 warmup,router OK 就够了)"
    fi
  fi

  # 5.3 真实 /generate smoke (P0-4 W30 严格验收)
  #
  # W22 教训: HTTP 200 + "text" 字段 + Successful 4/4 都满足,但 text 是 garbage
  # tokens (TTFT=0/TPOT=0/retokenized=0)。所以**只看 HTTP 200 不够**:
  #  (a) prompt 不能用 "Paris" — "Paris" 本身是答案,模型 echo 都能命中
  #  (b) text 必须 **包含** "Paris" 子串(content match 不是 structure match)
  info "  [5.3] /generate smoke (P0-4 严格验收)..."
  local smoke_result
  smoke_result=$(kubectl exec -n "$NAMESPACE" deploy/glm51-pd-router -- \
    curl -sf -X POST "http://localhost:8000/generate" \
      -H "Content-Type: application/json" \
      -d '{"text":"What is the capital of France? Answer in one word.","sampling_params":{"max_new_tokens":20,"temperature":0}}' \
    2>/dev/null || echo "FAIL")

  # 抠 text 字段
  local smoke_text
  smoke_text=$(echo "$smoke_result" | python3 -c "import sys,json
try: print(json.loads(sys.stdin.read()).get('text',''))
except: pass" 2>/dev/null || echo "")

  if [ -z "$smoke_text" ]; then
    error "  /generate 没返回 text — raw: ${smoke_result:0:200}"
    warn "  排查:"
    warn "    - Prefill/Decode bootstrap (kubectl logs ...prefill-0 | grep 'disaggregation ready')"
    warn "    - mooncake EFA 注册失败 (kubectl logs ... | grep -c 'fi_mr_regattr failed' 必须 = 0)"
    warn "    - expandable_segments 没修 (configmap-env-efa-base.yaml 不能有 PYTORCH_CUDA_ALLOC_CONF=expandable_segments)"
    warn "    - Mooncake stale wheel (kubectl logs ... | grep 'EfaTransport: Initialized' 必须有 16 行)"
    exit 1
  fi

  # (b) text 必须含 "Paris"
  if echo "$smoke_text" | grep -qi "paris"; then
    info "    /generate 返回有意义的 text ✓ (含 'Paris')"
    info "    Text: ${smoke_text:0:120}"
  else
    error "  /generate 返回 garbage — text 不含 'Paris': ${smoke_text:0:200}"
    warn "  这是 W22 garbage token 雷 — HTTP 200 但模型 output 没意义"
    warn "  必须查: 模型权重加载 / DP rank 路由 / decode 是否真在 forward"
    exit 1
  fi

  echo ""
  warn "  P0-4 提示: 这只是 1 次单流 smoke,生产前还要跑 mini bench 验 TPOT/retokenized > 0"
  warn "  详见 README §3 Step 5 + bench job manifest 注释"
  echo ""
}

# ==================== 主流程 ====================

main() {
  echo "========================================"
  echo "Phase C PD 分离 + Mooncake EFA 部署脚本"
  echo "========================================"
  echo ""

  step0_preflight
  step1_peermem
  step2_configmaps
  step3_statefulsets
  step4_router
  step5_smoke

  echo "========================================"
  info "部署完成 ✅"
  echo "========================================"
  echo ""
  info "下一步:"
  info "  1. 检查 pods 状态: kubectl get pods -n $NAMESPACE -l glm51.phase=C -o wide"
  info "  2. 检查 log: kubectl logs -n $NAMESPACE glm51-pd-prefill-0 --tail=50"
  info "  3. 运行 benchmark: kubectl apply -f $MANIFESTS_DIR/job-bench-phase-c-pilot.yaml"
  info "  4. 若遇到问题,参考: ../TROUBLESHOOTING.md"
  echo ""
}

main "$@"
