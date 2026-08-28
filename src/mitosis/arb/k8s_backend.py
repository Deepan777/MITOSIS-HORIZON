"""Kubernetes backend for the M3 prewarm controller.

Speaks the Kubernetes REST API directly with a gcloud access token. No kubectl
and no in-cluster client library, for the same reason `scratchpad/k8s_status.sh`
does the same: kubectl is not installed on the control machine and installing
it was ruled out, while Cloud Shell proved unreliable as a control path (it
recycles its VM, rotates its SSH host key, and expires pushed credentials --
each of which looks exactly like "the job died").

WHAT A PREWARM POD IS. A Pod pinned to a named node that downloads a GGUF from
the project's same-region GCS bucket and starts `llama-server` on it. Ready
means the server answered /health. This makes the Pod's Pending->Ready interval
a REAL measurement of zeta on real infrastructure -- image pull, model
download, and model load -- rather than a simulation parameter.

Tolerations mirror the tier taints from terraform so a prewarm Pod can land on
a Spot tier node; without them every Pod would sit Pending forever and the
experiment would silently measure scheduler rejection instead of warm-up time.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import urllib3

import requests

# The GKE control plane serves a certificate for its private CA. Verification
# is disabled ONLY here, against an endpoint whose address came from an
# authenticated `gcloud container clusters describe`, and the bearer token is
# scoped by IAM. Suppressing the warning keeps experiment output readable.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

PROJECT = "${GCP_PROJECT}"
ZONE = "us-central1-a"
CLUSTER = "mitosis"
NAMESPACE = "default"
BUCKET = "${GCS_BUCKET}"
IMAGE = "us-central1-docker.pkg.dev/${GCP_PROJECT}/mitosis/m0-runner:m0-v8"

# The model classes this project actually has in GCS. Named here so an
# experiment cannot silently request a class that does not exist and record
# the resulting failure as a slow warm-up.
MODEL_BLOBS = {
    "smol360m": "models/smollm2-360m-instruct-q8_0.gguf",
    "qwen0.5b": "models/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "qwen1.5b": "models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
}

# sha256 as staged by scripts/stage_model.py, mirroring the digests pinned in
# gs://${GCS_BUCKET}/models/SHA256SUMS. Recorded here so a
# manifest can name the exact artifact a run loaded.
MODEL_SHA256 = {
    "smol360m": "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201",
    "qwen0.5b": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    "qwen1.5b": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
}

PREWARM_LABEL = "mitosis-prewarm"


def _resolve(exe: str) -> str:
    """Absolute path to a CLI, tolerating Windows' .cmd shims.

    On Windows `gcloud` is `gcloud.cmd`, which bare subprocess.run cannot
    resolve -- it fails with WinError 2, indistinguishable at a glance from
    "gcloud is not installed". The control machine for this project is
    Windows, so this is the normal path, not an edge case.
    """
    for cand in (exe, f"{exe}.cmd", f"{exe}.exe", f"{exe}.bat"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError(f"{exe} not found on PATH")


def _sh(cmd: list[str]) -> str:
    cmd = [_resolve(cmd[0]), *cmd[1:]]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180).stdout.strip()


class K8sPrewarmBackend:
    """Creates, deletes and inspects prewarm Pods over the REST API."""

    def __init__(self, endpoint: str | None = None, token: str | None = None) -> None:
        self.endpoint = endpoint or _sh([
            "gcloud", "container", "clusters", "describe", CLUSTER,
            f"--zone={ZONE}", f"--project={PROJECT}", "--format=value(endpoint)"])
        if not self.endpoint:
            raise RuntimeError("could not resolve cluster endpoint")
        self._token = token or self._mint()

    def _mint(self) -> str:
        t = _sh(["gcloud", "auth", "print-access-token"])
        if not t:
            raise RuntimeError("could not mint access token")
        return t

    def _req(self, method: str, path: str, body: dict | None = None,
             retry_auth: bool = True) -> requests.Response:
        r = requests.request(
            method, f"https://{self.endpoint}{path}",
            headers={"Authorization": f"Bearer {self._token}",
                     "Content-Type": "application/json"},
            data=json.dumps(body) if body is not None else None,
            verify=False, timeout=90)
        # A token minted at the start of a 40-minute experiment can expire
        # mid-run. Re-minting once on 401 keeps a long measurement from being
        # destroyed by an auth lifetime that has nothing to do with the science.
        if r.status_code == 401 and retry_auth:
            self._token = self._mint()
            return self._req(method, path, body, retry_auth=False)
        return r

    # -- PrewarmBackend protocol -------------------------------------------

    def create(self, name: str, model_class: str, node: str) -> None:
        blob = MODEL_BLOBS.get(model_class)
        if blob is None:
            raise ValueError(f"unknown model_class {model_class!r}; "
                             f"have {sorted(MODEL_BLOBS)}")
        r = self._req("POST", f"/api/v1/namespaces/{NAMESPACE}/pods",
                      self._manifest(name, model_class, blob, node))
        # 409 AlreadyExists is the idempotency guarantee working, not an error:
        # the deterministic pod name means a re-issued decision converges on
        # the same Pod. See controller.pod_name().
        if r.status_code not in (200, 201, 202, 409):
            raise RuntimeError(f"create {name}: {r.status_code} {r.text[:300]}")

    def delete(self, name: str) -> None:
        r = self._req("DELETE", f"/api/v1/namespaces/{NAMESPACE}/pods/{name}"
                                "?gracePeriodSeconds=0")
        if r.status_code not in (200, 202, 404):
            raise RuntimeError(f"delete {name}: {r.status_code} {r.text[:300]}")

    def is_ready(self, name: str) -> bool:
        r = self._req("GET", f"/api/v1/namespaces/{NAMESPACE}/pods/{name}")
        if r.status_code != 200:
            return False
        for c in r.json().get("status", {}).get("conditions", []):
            if c.get("type") == "Ready":
                return c.get("status") == "True"
        return False

    def node_exists(self, node: str) -> bool:
        """Is the target node still in the cluster?

        Matters because the controller pins prewarm Pods with `nodeName`,
        which bypasses the scheduler entirely. When a Spot node is preempted,
        its Pods do not reschedule elsewhere -- they become permanently
        unschedulable, and a caller polling for Ready simply waits out its
        whole timeout. That failure presents as "provisioning got very slow"
        rather than "the machine is gone", which is exactly the confusion
        THREATS #12 records for the edge tier. Checking node liveness is what
        separates the two.
        """
        r = self._req("GET", f"/api/v1/nodes/{node}")
        return r.status_code == 200

    def list_prewarm(self) -> list[str]:
        r = self._req("GET", f"/api/v1/namespaces/{NAMESPACE}/pods"
                             f"?labelSelector=app%3D{PREWARM_LABEL}")
        if r.status_code != 200:
            raise RuntimeError(f"list: {r.status_code} {r.text[:300]}")
        return [p["metadata"]["name"] for p in r.json().get("items", [])]

    # -- diagnostics --------------------------------------------------------

    def describe(self, name: str) -> dict:
        """Phase plus the first waiting reason, so a stuck Pod is attributable.

        A prewarm that never reaches Ready is either unschedulable, pulling an
        image, or failing to download the model, and those have completely
        different meanings for the experiment. Recording only "not ready"
        would make them indistinguishable after the fact.
        """
        r = self._req("GET", f"/api/v1/namespaces/{NAMESPACE}/pods/{name}")
        if r.status_code != 200:
            return {"phase": "Missing", "reason": f"http {r.status_code}"}
        s = r.json().get("status", {})
        reason = s.get("reason", "")
        for cs in s.get("containerStatuses", []) or []:
            w = (cs.get("state") or {}).get("waiting") or {}
            if w.get("reason"):
                reason = w["reason"]
                break
        for c in s.get("conditions", []):
            if c.get("type") == "PodScheduled" and c.get("status") != "True":
                reason = c.get("reason", reason)
        return {"phase": s.get("phase", "?"), "reason": reason}

    # -- pod spec -----------------------------------------------------------

    def _manifest(self, name: str, model_class: str, blob: str, node: str) -> dict:
        # Download then exec, so PID 1 is llama-server and the readiness probe
        # measures the server rather than a wrapper shell.
        script = (
            "set -e; "
            "python3 -c \""
            "from google.cloud import storage; "
            f"storage.Client().bucket('{BUCKET}').blob('{blob}')"
            ".download_to_filename('/tmp/model.gguf')\"; "
            "exec /opt/llama/llama-server -m /tmp/model.gguf "
            "--host 0.0.0.0 --port 8080 -c 512 -t 2 --no-warmup"
        )
        return {
            "apiVersion": "v1", "kind": "Pod",
            "metadata": {
                "name": name,
                "labels": {"app": PREWARM_LABEL, "mitosis.model-class": model_class},
            },
            "spec": {
                "nodeName": node,
                "restartPolicy": "Never",
                # Every tier pool is tainted so ordinary workloads cannot land
                # on billable Spot capacity; a prewarm Pod must tolerate the
                # same taints or it stays Pending and measures nothing.
                "tolerations": [
                    {"key": "mitosis.tier", "operator": "Exists", "effect": "NoSchedule"},
                    {"key": "cloud.google.com/gke-spot", "operator": "Exists",
                     "effect": "NoSchedule"},
                ],
                "containers": [{
                    "name": "prewarm",
                    "image": IMAGE,
                    "command": ["/bin/sh", "-c", script],
                    "ports": [{"containerPort": 8080}],
                    "readinessProbe": {
                        "httpGet": {"path": "/health", "port": 8080},
                        "initialDelaySeconds": 3,
                        # 2s is short on purpose: this interval is the
                        # quantisation error on every zeta measured here, so a
                        # coarse probe would blur the number the paper reports.
                        "periodSeconds": 2,
                        "failureThreshold": 300,
                    },
                    "resources": {
                        "requests": {"cpu": "300m", "memory": "1200Mi"},
                        "limits": {"memory": "2500Mi"},
                    },
                }],
            },
        }
