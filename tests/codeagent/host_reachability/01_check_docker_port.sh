#!/usr/bin/env bash
# Check whether the local Docker container is ready to receive ALB/nginx
# traffic on host port 9002.
#
# This script is intentionally non-mutating: it does not restart Docker, start
# listeners, or change Kubernetes/AWS resources. If the container was not
# started with -p 9002:9002, it prints the restart action to run manually.

set -euo pipefail

CONTAINER="${CONTAINER:-qy-dexterzhou-gpu0_1_2_3_4_5_6_7}"
PORT="${PORT:-9002}"
PROXY_DIR="${PROXY_DIR:-/mnt/fsx-c/youtu-agent/zhijianzhou/kubeflow_examples/ray-job/slime_recorder_host}"
NGINX_PROXY_YAML="${NGINX_PROXY_YAML:-${PROXY_DIR}/nginx-proxy.yaml}"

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

section "Inputs"
printf 'CONTAINER=%s\n' "$CONTAINER"
printf 'PORT=%s\n' "$PORT"
printf 'NGINX_PROXY_YAML=%s\n' "$NGINX_PROXY_YAML"

command -v sudo >/dev/null || fail "sudo is not available"
sudo docker inspect "$CONTAINER" >/dev/null 2>&1 || fail "docker container not found: $CONTAINER"

RUNNING="$(sudo docker inspect -f '{{.State.Running}}' "$CONTAINER")"
if [[ "$RUNNING" != "true" ]]; then
  fail "docker container exists but is not running: $CONTAINER"
fi

section "Docker port publishing"
sudo docker ps --filter "name=^/${CONTAINER}$" --format 'name={{.Names}} ports={{.Ports}}'

PUBLISHED="$(sudo docker port "$CONTAINER" "${PORT}/tcp" 2>/dev/null || true)"
if [[ -z "$PUBLISHED" ]]; then
  cat >&2 <<EOF

Container is running, but Docker does not publish ${PORT}/tcp to the host.

Restart/recreate the container with your existing qy-docker run flow and add:

  QY_DOCKER_EXTRA_PORTS="${PORT}:${PORT}" qy-docker run ...

Expected after restart:

  sudo docker ps --format '{{.Names}}: {{.Ports}}' | grep '${PORT}->${PORT}/tcp'

EOF
  exit 2
fi
printf '%s\n' "$PUBLISHED"

if ! grep -Eq "(0\.0\.0\.0|\[::\]|::):${PORT}\b" <<<"$PUBLISHED"; then
  cat >&2 <<EOF

Port ${PORT}/tcp is published, but it does not appear to bind all host
interfaces. K8s nginx proxy needs to reach the node ENI IP, not only localhost.

docker port output:
$PUBLISHED

EOF
  exit 3
fi

section "Host IP expected by nginx proxy"
HOST_IP="${HOST_IP:-$(host_ip_from_proxy_yaml)}"
printf 'HOST_IP=%s\n' "$HOST_IP"

section "Container-side listener check"
if sudo docker exec "$CONTAINER" /bin/bash -lc "command -v ss >/dev/null && ss -ltn | grep -E '(^|[[:space:]]):${PORT}[[:space:]]'"; then
  printf 'container has a process listening on %s/tcp\n' "$PORT"
else
  cat <<EOF
No listener was found inside the container on ${PORT}/tcp.
This is OK if you have not started the dummy adapter/recorder yet, but ALB
health checks will fail until something listens on 0.0.0.0:${PORT}.
EOF
fi

section "Host health probe"
if curl -fsS --max-time 3 "http://${HOST_IP}:${PORT}/health" > /tmp/slime-host-health.$$; then
  printf 'OK: http://%s:%s/health\n' "$HOST_IP" "$PORT"
  printf '%s\n' '--- response body ---'
  head -20 /tmp/slime-host-health.$$
  rm -f /tmp/slime-host-health.$$
else
  rm -f /tmp/slime-host-health.$$
  cat <<EOF
Host port is published, but http://${HOST_IP}:${PORT}/health is not healthy yet.
Start the adapter/recorder in the container with bind host 0.0.0.0 before
deploying the ALB proxy.
EOF
fi

section "Summary"
printf 'Docker publish check passed for %s on host port %s.\n' "$CONTAINER" "$PORT"
