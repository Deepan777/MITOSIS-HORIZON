#!/usr/bin/env bash
# Renders infra/k8s/m0-job.yaml.tmpl for one tier and applies it (M0 sec 0.7).
#
# Per-tier sizing is not cosmetic. The tier pools differ in vCPU and RAM, and
# llama.cpp thread count and context size have to match the machine or the Job
# either OOMs or leaves most of the node idle. Those values live here, next to
# the machine types they belong to, rather than being retyped by hand at each
# invocation.
#
#   scripts/run_m0_tier.sh edge   ${GCP_PROJECT} m0-20260825 120
#   scripts/run_m0_tier.sh regional ${GCP_PROJECT} m0-20260825 120
set -euo pipefail

TIER="${1:?tier: edge|regional|cloud}"
PROJECT="${2:?project id}"
RUN_NAME="${3:?run name, e.g. m0-20260825}"
LIMIT="${4:-120}"
TAG="${5:-latest}"

REGION=us-central1
BUCKET="${PROJECT}-artifacts"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/mitosis/m0-runner:${TAG}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "$TIER" in
  edge)     MACHINE=e2-medium;     CPU_REQ=1500m; MEM_REQ=3Gi;  MEM_LIM=3.5Gi; CTX=2048; THREADS=2 ;;
  regional) MACHINE=e2-standard-4; CPU_REQ=3500m; MEM_REQ=12Gi; MEM_LIM=14Gi;  CTX=4096; THREADS=4 ;;
  cloud)    MACHINE=e2-standard-8; CPU_REQ=7000m; MEM_REQ=24Gi; MEM_LIM=28Gi;  CTX=4096; THREADS=8 ;;
  *) echo "unknown tier: $TIER" >&2; exit 2 ;;
esac

JOB_NAME="m0-${TIER}-$(date +%H%M%S)"
OUT="/tmp/${JOB_NAME}.yaml"

sed -e "s|__JOB_NAME__|${JOB_NAME}|g" \
    -e "s|__TIER__|${TIER}|g" \
    -e "s|__IMAGE__|${IMAGE}|g" \
    -e "s|__BUCKET__|${BUCKET}|g" \
    -e "s|__MACHINE_TYPE__|${MACHINE}|g" \
    -e "s|__RUN_NAME__|${RUN_NAME}/${TIER}|g" \
    -e "s|__LIMIT__|${LIMIT}|g" \
    -e "s|__CTX__|${CTX}|g" \
    -e "s|__THREADS__|${THREADS}|g" \
    -e "s|__CPU_REQUEST__|${CPU_REQ}|g" \
    -e "s|__MEM_REQUEST__|${MEM_REQ}|g" \
    -e "s|__MEM_LIMIT__|${MEM_LIM}|g" \
    "${HERE}/infra/k8s/m0-job.yaml.tmpl" > "$OUT"

echo "--- rendered manifest ($OUT) ---"
cat "$OUT"
kubectl apply -f "$OUT"
echo ""
echo "Job ${JOB_NAME} submitted on tier ${TIER} (${MACHINE})."
echo "The pool scales 0 -> 1 to admit it; that takes a few minutes."
echo "  kubectl get pods -l app=mitosis-m0 -w"
echo "  kubectl logs -f job/${JOB_NAME}"
