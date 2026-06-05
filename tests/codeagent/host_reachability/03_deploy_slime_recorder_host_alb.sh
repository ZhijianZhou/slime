#!/usr/bin/env bash
# Deploy and verify the local-Docker reachability ALB path:
#
#   AGS -> public ALB -> EKS nginx proxy -> host docker-proxy :9002 -> container
#
# This wraps the existing slime_recorder_host assets. Run it from an environment
# that has kubectl access to the EKS cluster and AWS elbv2 permissions. Direct
# access from this machine to the host ENI is useful but not required; the
# in-cluster nginx readiness and curl checks are authoritative.

set -euo pipefail

REGION="${REGION:-eu-north-1}"
NAMESPACE="${NAMESPACE:-ray-system}"
PORT="${PORT:-9002}"
PROXY_DIR="${PROXY_DIR:-/mnt/fsx/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/slime_recorder_host}"
NGINX_PROXY_YAML="${NGINX_PROXY_YAML:-${PROXY_DIR}/nginx-proxy.yaml}"
INGRESS_YAML="${INGRESS_YAML:-${PROXY_DIR}/ingress.yaml}"
INGRESS_NAME="${INGRESS_NAME:-slime-recorder-host}"
REQUIRE_HOST_PREFLIGHT="${REQUIRE_HOST_PREFLIGHT:-0}"
TARGET_WAIT_ATTEMPTS="${TARGET_WAIT_ATTEMPTS:-90}"
TARGET_WAIT_SLEEP_SEC="${TARGET_WAIT_SLEEP_SEC:-5}"

section() {
  printf '\n=== %s ===\n' "$*"
}

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

host_ip_from_proxy_yaml() {
  python3 - "$NGINX_PROXY_YAML" "$PORT" <<'PY'
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
port = sys.argv[2]
text = path.read_text(encoding="utf-8")
match = re.search(r"server\s+([0-9]+(?:\.[0-9]+){3}):" + re.escape(port) + r"\b", text)
if not match:
    raise SystemExit(f"could not find upstream host IP for port {port} in {path}")
print(match.group(1))
PY
}

wait_for_ingress_address() {
  local dns=""
  for _ in $(seq 1 60); do
    dns="$(kubectl get ingress "$INGRESS_NAME" -n "$NAMESPACE" -o jsonpath='{.status.loadBalancer.ingress[0].hostname}' 2>/dev/null || true)"
    if [[ -n "$dns" ]]; then
      printf '%s\n' "$dns"
      return 0
    fi
    sleep 5
  done
  return 1
}

target_groups_for_alb() {
  local alb_arn="$1"
  aws elbv2 describe-target-groups --region "$REGION" \
    --load-balancer-arn "$alb_arn" \
    --query 'TargetGroups[*].TargetGroupArn' \
    --output text
}

target_health_json() {
  local tg_arn="$1"
  aws elbv2 describe-target-health --region "$REGION" --target-group-arn "$tg_arn" \
    --query 'TargetHealthDescriptions[*].{IP:Target.Id,Port:Target.Port,State:TargetHealth.State,Reason:TargetHealth.Reason,Description:TargetHealth.Description}' \
    --output json
}

print_target_health() {
  local tg_arn="$1"
  aws elbv2 describe-target-health --region "$REGION" --target-group-arn "$tg_arn" \
    --query 'TargetHealthDescriptions[*].{IP:Target.Id,Port:Target.Port,State:TargetHealth.State,Reason:TargetHealth.Reason,Description:TargetHealth.Description}' \
    --output table || true
}

count_healthy_targets() {
  python3 -c 'import json,sys; print(sum(1 for x in json.load(sys.stdin) if x.get("State") == "healthy"))'
}

summarize_targets() {
  python3 -c '
import json, sys
d = json.load(sys.stdin)
if not d:
    print("(empty)")
else:
    print(",".join(
        "{}:{}={}({})".format(
            x.get("IP", "?"),
            x.get("Port", "?"),
            x.get("State", "?"),
            x.get("Reason", "-"),
        )
        for x in d
    ))
'
}

ensure_legacy_endpoints() {
  # HyperPod's bundled ALB controller still reconciles targets from the legacy
  # v1 Endpoints object. Kubernetes 1.33+ warns that Endpoints is deprecated and
  # exposes EndpointSlice, but this controller logs BackendNotFound when the v1
  # Endpoints object is absent. Mirror the ready nginx pod endpoint explicitly.
  local endpoint
  local pod_name
  pod_name="$(
    kubectl get pods -n "$NAMESPACE" -l app=slime-recorder-proxy \
      -o jsonpath='{range .items[?(@.status.phase=="Running")]}{.metadata.name}{"\n"}{end}' \
      | head -n 1
  )"
  endpoint="$(
    kubectl get pods -n "$NAMESPACE" -l app=slime-recorder-proxy \
      -o jsonpath='{range .items[?(@.status.phase=="Running")]}{.status.podIP}{"\n"}{end}' \
      | head -n 1
  )"
  if [[ -z "$endpoint" ]]; then
    endpoint="$(
      kubectl get endpointslices -n "$NAMESPACE" \
        -l kubernetes.io/service-name=slime-recorder-host \
        -o jsonpath='{range .items[*]}{range .endpoints[*].addresses[*]}{.}{"\n"}{end}{end}' \
        | head -n 1
    )"
  fi
  [[ -n "$endpoint" ]] || fail "no nginx pod IP or EndpointSlice address found for slime-recorder-host"
  [[ -n "$pod_name" ]] || fail "no running nginx pod name found for slime-recorder-host"
  printf 'Mirroring nginx pod into v1 Endpoints: %s=%s:%s\n' "$pod_name" "$endpoint" "$PORT"
  cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: Endpoints
metadata:
  name: slime-recorder-host
  namespace: ${NAMESPACE}
  labels:
    app: slime-recorder-host
subsets:
  - addresses:
      - ip: ${endpoint}
        targetRef:
          apiVersion: v1
          kind: Pod
          name: ${pod_name}
          namespace: ${NAMESPACE}
    ports:
      - name: http
        port: ${PORT}
        protocol: TCP
EOF
  kubectl get endpoints slime-recorder-host -n "$NAMESPACE" -o wide
}

print_alb_controller_diagnostics() {
  printf '\n--- Ingress ---\n'
  kubectl describe ingress "$INGRESS_NAME" -n "$NAMESPACE" || true

  printf '\n--- Ingress events ---\n'
  kubectl get events -n "$NAMESPACE" \
    --field-selector "involvedObject.kind=Ingress,involvedObject.name=${INGRESS_NAME}" \
    --sort-by=.lastTimestamp || true

  printf '\n--- Service ---\n'
  kubectl get svc slime-recorder-host -n "$NAMESPACE" -o wide || true
  kubectl describe svc slime-recorder-host -n "$NAMESPACE" || true

  printf '\n--- EndpointSlices ---\n'
  kubectl get endpointslices -n "$NAMESPACE" \
    -l kubernetes.io/service-name=slime-recorder-host \
    -o custom-columns=NAME:.metadata.name,ADDRESSES:.endpoints[*].addresses,READY:.endpoints[*].conditions.ready,PORTS:.ports[*].port || true

  printf '\n--- TargetGroupBindings ---\n'
  kubectl get targetgroupbindings.elbv2.k8s.aws -A -o wide \
    || kubectl get targetgroupbindings -A -o wide \
    || true
  kubectl get targetgroupbindings.elbv2.k8s.aws -n "$NAMESPACE" -o yaml \
    || kubectl get targetgroupbindings -n "$NAMESPACE" -o yaml \
    || true

  printf '\n--- ALB/controller pods ---\n'
  kubectl get pods -A | grep -Ei 'load-balancer|alb|hyperpod|controller' || true

  printf '\n--- common ALB controller logs ---\n'
  kubectl logs -n kube-system deploy/aws-load-balancer-controller --tail=120 || true
  kubectl logs -n kube-system deploy/hyperpod-inference-alb-controller --tail=120 || true
  kubectl logs -n hyperpod-inference-system deploy/hyperpod-inference-alb-controller --tail=120 || true
  kubectl logs -n hyperpod-inference-system deploy/hyperpod-inference-alb --tail=200 || true
  kubectl logs -n hyperpod-inference-system -l app=hyperpod-inference-alb --tail=200 || true

  printf '\n--- nginx logs ---\n'
  kubectl logs -n "$NAMESPACE" -l app=slime-recorder-proxy --tail=100 || true
}

section "Inputs"
printf 'REGION=%s\n' "$REGION"
printf 'NAMESPACE=%s\n' "$NAMESPACE"
printf 'PROXY_DIR=%s\n' "$PROXY_DIR"
printf 'NGINX_PROXY_YAML=%s\n' "$NGINX_PROXY_YAML"
printf 'INGRESS_YAML=%s\n' "$INGRESS_YAML"

command -v kubectl >/dev/null || fail "kubectl is not available"
command -v aws >/dev/null || fail "aws CLI is not available"
[[ -f "$NGINX_PROXY_YAML" ]] || fail "missing file: $NGINX_PROXY_YAML"
[[ -f "$INGRESS_YAML" ]] || fail "missing file: $INGRESS_YAML"

section "Preflight: host docker health"
HOST_IP="${HOST_IP:-$(host_ip_from_proxy_yaml)}"
printf 'HOST_IP=%s\n' "$HOST_IP"
if curl -fsS --max-time 5 "http://${HOST_IP}:${PORT}/health" > /tmp/slime-host-health.$$; then
  printf 'OK: http://%s:%s/health\n' "$HOST_IP" "$PORT"
  rm -f /tmp/slime-host-health.$$
else
  rm -f /tmp/slime-host-health.$$
  if [[ "$REQUIRE_HOST_PREFLIGHT" == "1" ]]; then
    cat >&2 <<EOF

Host health check failed:

  curl http://${HOST_IP}:${PORT}/health

Start the adapter/recorder inside the Docker container and make sure Docker was
started with host port ${PORT}:${PORT} before deploying ALB.

EOF
    exit 2
  fi
  cat >&2 <<EOF

WARN: local host health check failed from this machine:

  curl http://${HOST_IP}:${PORT}/health

Continuing because this script may be running from a K8s admin machine that
cannot directly reach the host ENI. The authoritative check is the in-cluster
nginx readiness plus slime_recorder_host/test.sh. To make this a hard failure,
set REQUIRE_HOST_PREFLIGHT=1.

EOF
fi

section "Apply nginx proxy and ALB ingress"
cd "$PROXY_DIR"
kubectl apply -f "$NGINX_PROXY_YAML"
kubectl apply -f "$INGRESS_YAML"

section "Wait for nginx proxy readiness"
kubectl rollout status deployment/slime-recorder-proxy -n "$NAMESPACE" --timeout=120s
kubectl wait --for=condition=Ready pod -l app=slime-recorder-proxy \
  -n "$NAMESPACE" --timeout=120s

printf '\n--- nginx pod status ---\n'
kubectl get pods -n "$NAMESPACE" -l app=slime-recorder-proxy \
  -o custom-columns=NAME:.metadata.name,READY:.status.containerStatuses[*].ready,IP:.status.podIP,NODE:.spec.nodeName

printf '\n--- EndpointSlices ---\n'
kubectl get endpointslices -n "$NAMESPACE" \
  -l kubernetes.io/service-name=slime-recorder-host \
  -o custom-columns=NAME:.metadata.name,ADDRESSES:.endpoints[*].addresses,READY:.endpoints[*].conditions.ready,PORTS:.ports[*].port

section "Ensure legacy v1 Endpoints for HyperPod ALB"
ensure_legacy_endpoints

section "In-cluster Service curl"
kubectl run -i --rm "curl-test-$RANDOM" --image=curlimages/curl -n "$NAMESPACE" --restart=Never -- \
  sh -c 'curl -sf --max-time 5 http://slime-recorder-host:9002/health && echo " OK"' \
  2>&1 | tail -10

section "Wait for Ingress ADDRESS"
ALB_DNS="$(wait_for_ingress_address)" || fail "Ingress ${INGRESS_NAME} did not get an ALB hostname within 5 minutes"
printf 'ALB_DNS=%s\n' "$ALB_DNS"

section "Wait for ALB target healthy"
ALB_ARN="$(aws elbv2 describe-load-balancers --region "$REGION" \
  --query 'LoadBalancers[?DNSName==`'"$ALB_DNS"'`].LoadBalancerArn | [0]' \
  --output text)"
[[ -n "$ALB_ARN" && "$ALB_ARN" != "None" ]] || fail "could not resolve ALB ARN for $ALB_DNS"

HEALTHY_TG=""
for i in $(seq 1 "$TARGET_WAIT_ATTEMPTS"); do
  any_healthy=0
  for tg_arn in $(target_groups_for_alb "$ALB_ARN"); do
    health="$(target_health_json "$tg_arn")"
    n_healthy="$(printf '%s' "$health" | count_healthy_targets)"
    states="$(printf '%s' "$health" | summarize_targets)"
    printf '  %d*5s (~%ds): tg=%s n_healthy=%s %s\n' "$i" "$((i * 5))" "$(basename "$tg_arn")" "$n_healthy" "$states"
    if [[ "$n_healthy" -ge 1 ]]; then
      any_healthy=1
      HEALTHY_TG="$tg_arn"
    fi
  done
  if [[ "$any_healthy" -eq 1 ]]; then
    break
  fi
  sleep "$TARGET_WAIT_SLEEP_SEC"
done

if [[ -z "$HEALTHY_TG" ]]; then
  section "Diagnostics: ALB target did not become healthy"
  for tg_arn in $(target_groups_for_alb "$ALB_ARN"); do
    printf '\n--- Target health: %s ---\n' "$(basename "$tg_arn")"
    print_target_health "$tg_arn"
  done
  print_alb_controller_diagnostics
  exit 1
fi

section "Final public health check"
curl -fsS --max-time 10 "http://${ALB_DNS}/health" > /tmp/slime-alb-health.$$
printf 'OK: http://%s/health\n' "$ALB_DNS"
printf '%s\n' '--- response body ---'
head -20 /tmp/slime-alb-health.$$
rm -f /tmp/slime-alb-health.$$

section "Export for AGS/Claude Code smoke"
printf 'export SLIME_ADAPTER_PUBLIC_URL=http://%s\n' "$ALB_DNS"
printf 'export ANTHROPIC_BASE_URL=http://%s\n' "$ALB_DNS"
