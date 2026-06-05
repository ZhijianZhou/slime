#!/usr/bin/env bash
# Fix and verify the HyperPod ALB target registration for:
#
#   AGS -> public ALB -> nginx proxy pod :9002 -> host docker-proxy :9002
#
# Why this exists:
#   This HyperPod ALB controller version still reconciles targets from legacy
#   v1 Endpoints. On Kubernetes 1.33+ EndpointSlice exists, but the controller
#   can log BackendNotFound for v1 Endpoints or compute an empty target hash.
#
# What this script does:
#   1. Ensures nginx proxy Deployment/Service exist and are ready.
#   2. Mirrors the nginx pod into v1 Endpoints with targetRef.
#   3. Applies the Ingress and checks the current TargetGroup.
#   4. If the TargetGroup is still empty, rebuilds the Ingress/TGB once.
#   5. Waits for an ALB target to become healthy and curls public /health.

set -euo pipefail

REGION="${REGION:-eu-north-1}"
NAMESPACE="${NAMESPACE:-ray-system}"
PORT="${PORT:-9002}"
INGRESS_NAME="${INGRESS_NAME:-slime-recorder-host}"
SERVICE_NAME="${SERVICE_NAME:-slime-recorder-host}"
PROXY_APP_LABEL="${PROXY_APP_LABEL:-slime-recorder-proxy}"
AUTO_RECREATE="${AUTO_RECREATE:-1}"
WAIT_ATTEMPTS="${WAIT_ATTEMPTS:-36}"
WAIT_SLEEP_SEC="${WAIT_SLEEP_SEC:-5}"

if [[ -z "${PROXY_DIR:-}" ]]; then
  if [[ -d /mnt/fsx/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/slime_recorder_host ]]; then
    PROXY_DIR="/mnt/fsx/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/slime_recorder_host"
  else
    PROXY_DIR="/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/slime_recorder_host"
  fi
fi
NGINX_PROXY_YAML="${NGINX_PROXY_YAML:-${PROXY_DIR}/nginx-proxy.yaml}"
INGRESS_YAML="${INGRESS_YAML:-${PROXY_DIR}/ingress.yaml}"

section() {
  printf '\n=== %s ===\n' "$*"
}

fail() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

need() {
  command -v "$1" >/dev/null || fail "$1 is not available"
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

alb_arn_for_dns() {
  local dns="$1"
  aws elbv2 describe-load-balancers --region "$REGION" \
    --query 'LoadBalancers[?DNSName==`'"$dns"'`].LoadBalancerArn | [0]' \
    --output text
}

tg_arns_for_alb() {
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

count_targets() {
  python3 -c 'import json,sys; print(len(json.load(sys.stdin)))'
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

current_tgb_names() {
  kubectl get targetgroupbindings.elbv2.k8s.aws -n "$NAMESPACE" \
    -l "ingress.k8s.aws/stack-name=${INGRESS_NAME}" \
    -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}' 2>/dev/null || true
}

ensure_proxy_ready() {
  section "Apply nginx proxy and wait"
  kubectl apply -f "$NGINX_PROXY_YAML"
  kubectl rollout status "deployment/${PROXY_APP_LABEL}" -n "$NAMESPACE" --timeout=120s
  kubectl wait --for=condition=Ready pod -l "app=${PROXY_APP_LABEL}" -n "$NAMESPACE" --timeout=120s
  kubectl get pods -n "$NAMESPACE" -l "app=${PROXY_APP_LABEL}" \
    -o custom-columns=NAME:.metadata.name,READY:.status.containerStatuses[*].ready,IP:.status.podIP,NODE:.spec.nodeName
}

ensure_legacy_endpoints_with_target_ref() {
  section "Ensure v1 Endpoints with targetRef"
  local pod_name pod_ip pod_uid
  pod_name="$(
    kubectl get pods -n "$NAMESPACE" -l "app=${PROXY_APP_LABEL}" \
      -o jsonpath='{range .items[?(@.status.phase=="Running")]}{.metadata.name}{"\n"}{end}' \
      | head -n 1
  )"
  [[ -n "$pod_name" ]] || fail "no running ${PROXY_APP_LABEL} pod found"

  pod_ip="$(kubectl get pod "$pod_name" -n "$NAMESPACE" -o jsonpath='{.status.podIP}')"
  pod_uid="$(kubectl get pod "$pod_name" -n "$NAMESPACE" -o jsonpath='{.metadata.uid}')"
  [[ -n "$pod_ip" ]] || fail "pod ${pod_name} has no podIP"
  [[ -n "$pod_uid" ]] || fail "pod ${pod_name} has no uid"

  printf 'Writing Endpoints %s -> %s=%s:%s\n' "$SERVICE_NAME" "$pod_name" "$pod_ip" "$PORT"
  cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: Endpoints
metadata:
  name: ${SERVICE_NAME}
  namespace: ${NAMESPACE}
  labels:
    app: ${SERVICE_NAME}
subsets:
  - addresses:
      - ip: ${pod_ip}
        targetRef:
          apiVersion: v1
          kind: Pod
          name: ${pod_name}
          namespace: ${NAMESPACE}
          uid: ${pod_uid}
    ports:
      - name: http
        port: ${PORT}
        protocol: TCP
EOF
  kubectl get endpoints "$SERVICE_NAME" -n "$NAMESPACE" -o wide
}

apply_ingress() {
  section "Apply Ingress"
  kubectl apply -f "$INGRESS_YAML"
  local dns
  dns="$(wait_for_ingress_address)" || fail "Ingress ${INGRESS_NAME} did not get an ALB hostname"
  printf 'ALB_DNS=%s\n' "$dns"
}

recreate_ingress_and_tgb() {
  section "Recreate Ingress/TGB"
  printf 'AUTO_RECREATE=%s; deleting Ingress and managed TGBs for stack %s\n' "$AUTO_RECREATE" "$INGRESS_NAME"
  kubectl delete ingress "$INGRESS_NAME" -n "$NAMESPACE" --ignore-not-found
  for tgb in $(current_tgb_names); do
    kubectl delete targetgroupbinding "$tgb" -n "$NAMESPACE" --ignore-not-found
  done
  sleep 10
  ensure_legacy_endpoints_with_target_ref
  kubectl apply -f "$INGRESS_YAML"
  local dns
  dns="$(wait_for_ingress_address)" || fail "recreated Ingress ${INGRESS_NAME} did not get an ALB hostname"
  printf 'NEW_ALB_DNS=%s\n' "$dns"
}

print_controller_logs() {
  section "Recent HyperPod ALB controller logs"
  kubectl logs -n hyperpod-inference-system deploy/hyperpod-inference-alb --since=10m \
    | grep -Ei 'slime-recorder|slimerec|register|deregister|BackendNotFound|error|Skipping|Successful reconcile' \
    || true
}

wait_for_healthy_target() {
  section "Wait for ALB target healthy"
  local dns alb_arn tg_arn health n_targets n_healthy states
  dns="$(wait_for_ingress_address)" || fail "Ingress ${INGRESS_NAME} has no ALB hostname"
  alb_arn="$(alb_arn_for_dns "$dns")"
  [[ -n "$alb_arn" && "$alb_arn" != "None" ]] || fail "could not resolve ALB ARN for ${dns}"
  printf 'ALB_DNS=%s\nALB_ARN=%s\n' "$dns" "$alb_arn"

  for i in $(seq 1 "$WAIT_ATTEMPTS"); do
    for tg_arn in $(tg_arns_for_alb "$alb_arn"); do
      health="$(target_health_json "$tg_arn")"
      n_targets="$(printf '%s' "$health" | count_targets)"
      n_healthy="$(printf '%s' "$health" | count_healthy_targets)"
      states="$(printf '%s' "$health" | summarize_targets)"
      printf '  %d/%d tg=%s targets=%s healthy=%s %s\n' \
        "$i" "$WAIT_ATTEMPTS" "$(basename "$tg_arn")" "$n_targets" "$n_healthy" "$states"
      if [[ "$n_healthy" -ge 1 ]]; then
        printf 'HEALTHY_TG_ARN=%s\n' "$tg_arn"
        return 0
      fi
    done
    sleep "$WAIT_SLEEP_SEC"
  done
  return 1
}

curl_public_health() {
  section "Public ALB /health"
  local dns
  dns="$(wait_for_ingress_address)" || fail "Ingress ${INGRESS_NAME} has no ALB hostname"
  curl -fsS --max-time 10 "http://${dns}/health"
  printf '\nOK: http://%s/health\n' "$dns"
  printf 'export SLIME_ADAPTER_PUBLIC_URL=http://%s\n' "$dns"
  printf 'export ANTHROPIC_BASE_URL=http://%s\n' "$dns"
}

section "Inputs"
printf 'REGION=%s\nNAMESPACE=%s\nPORT=%s\nPROXY_DIR=%s\nAUTO_RECREATE=%s\n' \
  "$REGION" "$NAMESPACE" "$PORT" "$PROXY_DIR" "$AUTO_RECREATE"
printf 'NGINX_PROXY_YAML=%s\nINGRESS_YAML=%s\n' "$NGINX_PROXY_YAML" "$INGRESS_YAML"

need kubectl
need aws
need curl
need python3
[[ -f "$NGINX_PROXY_YAML" ]] || fail "missing file: $NGINX_PROXY_YAML"
[[ -f "$INGRESS_YAML" ]] || fail "missing file: $INGRESS_YAML"

ensure_proxy_ready
ensure_legacy_endpoints_with_target_ref
apply_ingress

if ! wait_for_healthy_target; then
  print_controller_logs
  if [[ "$AUTO_RECREATE" == "1" ]]; then
    recreate_ingress_and_tgb
    if ! wait_for_healthy_target; then
      print_controller_logs
      fail "ALB target did not become healthy after recreate"
    fi
  else
    fail "ALB target did not become healthy; rerun with AUTO_RECREATE=1 to rebuild Ingress/TGB"
  fi
fi

print_controller_logs
curl_public_health
