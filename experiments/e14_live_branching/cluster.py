#!/usr/bin/env python3
"""Deploy, watch and collect the live experiment through the Kubernetes REST API.

kubectl is not installed on the control machine, so this talks to the API with a
gcloud token. Usage: cluster.py up CONFIG | status | fetch DIR | restart CONFIG
                    | add-7b | families | fetch-families DIR | stop NAME
"""
import base64
import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1] / "src/mitosis/sim/residency_engine.py"
PROJECT = os.environ["PROJECT"]
IMAGE = "ghcr.io/ggml-org/llama.cpp@sha256:f023d5250214d4f28efa3edba6d095d8fe60cd8717d18f195135bf51827c4170"
MODELS = {  # file: (repository, sha256)
    "smollm2-360m-instruct-q8_0.gguf": ("HuggingFaceTB/SmolLM2-360M-Instruct-GGUF", "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201"),
    "qwen2.5-0.5b-instruct-q4_k_m.gguf": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
    "qwen2.5-1.5b-instruct-q4_k_m.gguf": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
}


def gcloud(*a):
    return subprocess.run([shutil.which("gcloud"), *a, f"--project={PROJECT}"], capture_output=True, text=True, check=True).stdout.strip()


class Api:
    def __init__(self):
        d = json.loads(gcloud("container", "clusters", "describe", "array-r1", "--zone=us-central1-a",
                              "--format=json(endpoint,masterAuth.clusterCaCertificate)"))
        self.base = "https://" + d["endpoint"]
        ca = base64.b64decode(d["masterAuth"]["clusterCaCertificate"]).decode()
        self.ctx = ssl.create_default_context(cadata=ca)
        self.token = subprocess.run([shutil.which("gcloud"), "auth", "print-access-token"],
                                    capture_output=True, text=True, check=True).stdout.strip()

    def __call__(self, method, path, body=None, raw=False):
        r = urllib.request.Request(self.base + path, method=method, data=json.dumps(body).encode() if body else None,
                                   headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"})
        try:
            data = urllib.request.urlopen(r, context=self.ctx, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise SystemExit(f"{method} {path}: {e.code} {e.read()[:400]}")
        return data if raw else json.loads(data)

    def put(self, coll, obj):
        """Create, or delete and create again."""
        name = obj["metadata"]["name"]
        if self("GET", f"{coll}/{name}"):
            self("DELETE", f"{coll}/{name}?gracePeriodSeconds=0&propagationPolicy=Foreground")
            while self("GET", f"{coll}/{name}"):
                pass
        self("POST", coll, obj)
        print("applied", obj["kind"], name)


CORE, APPS, RBAC = "/api/v1/namespaces/default", "/apis/apps/v1/namespaces/default", "/apis/rbac.authorization.k8s.io/v1"


def deploy(kind, name, pod, **spec):
    lab = {"app": name}
    return {"apiVersion": "apps/v1", "kind": kind, "metadata": {"name": name},
            "spec": {"selector": {"matchLabels": lab}, "template": {"metadata": {"labels": lab}, "spec": pod}, **spec}}


def driver(api, config):
    cm = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "code"}, "data": {
        "driver.py": (HERE / "driver.py").read_text(encoding="utf-8"),
        "residency_engine.py": ENGINE.read_text(encoding="utf-8"),
        "workloads.json": (HERE / "workloads.json").read_text(encoding="utf-8"),
        "config.json": json.dumps(json.loads(Path(config).read_text(encoding="utf-8")) | {"image": IMAGE})}}
    api.put(f"{CORE}/configmaps", cm)
    api.put(f"{APPS}/deployments", deploy("Deployment", "driver", {
        "serviceAccountName": "driver", "nodeSelector": {"role": "system"}, "terminationGracePeriodSeconds": 0,
        "containers": [{"name": "d", "image": "python:3.11-slim", "command": ["python", "-u", "/code/driver.py"],
                        "volumeMounts": [{"name": "code", "mountPath": "/code"}, {"name": "data", "mountPath": "/data"}]}],
        "volumes": [{"name": "code", "configMap": {"name": "code"}},
                    {"name": "data", "hostPath": {"path": "/var/lib/array", "type": "DirectoryOrCreate"}}]},
        replicas=1, strategy={"type": "Recreate"}))


def up(config):
    api = Api()
    api.put(f"{CORE}/serviceaccounts", {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": {"name": "driver"}})
    api.put(f"{RBAC}/clusterroles", {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "ClusterRole", "metadata": {"name": "array-driver"},
                                     "rules": [{"apiGroups": [""], "resources": ["pods"], "verbs": ["get", "list", "create", "delete", "deletecollection"]},
                                               {"apiGroups": [""], "resources": ["nodes"], "verbs": ["get", "list"]}]})
    api.put(f"{RBAC}/clusterrolebindings", {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "ClusterRoleBinding", "metadata": {"name": "array-driver"},
                                            "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "ClusterRole", "name": "array-driver"},
                                            "subjects": [{"kind": "ServiceAccount", "name": "driver", "namespace": "default"}]})
    api.put(f"{APPS}/daemonsets", deploy("DaemonSet", "prepull", {
        "nodeSelector": {"role": "worker"}, "tolerations": [{"operator": "Exists"}], "terminationGracePeriodSeconds": 0,
        "containers": [{"name": "p", "image": IMAGE, "command": ["sleep", "infinity"]}]}))
    fetch = " && ".join(f"([ -f {f} ] || curl -sfL -o {f} https://huggingface.co/{r}/resolve/main/{f}) && echo '{h}  {f}' | sha256sum -c"
                        for f, (r, h) in MODELS.items())
    vol = [{"name": "data", "mountPath": "/usr/share/nginx/html"}]
    api.put(f"{APPS}/deployments", deploy("Deployment", "store", {
        "nodeSelector": {"role": "system"}, "terminationGracePeriodSeconds": 0,
        "initContainers": [{"name": "get", "image": "nginx:1.27-alpine", "volumeMounts": vol,
                            "command": ["sh", "-c", f"mkdir -p /usr/share/nginx/html/models && cd /usr/share/nginx/html/models && {fetch}"]}],
        "containers": [{"name": "s", "image": "nginx:1.27-alpine", "volumeMounts": vol,
                        "readinessProbe": {"httpGet": {"path": "/models/" + next(iter(MODELS)), "port": 80}}}],
        "volumes": [{"name": "data", "hostPath": {"path": "/var/lib/array", "type": "DirectoryOrCreate"}}]},
        replicas=1, strategy={"type": "Recreate"}))
    api.put(f"{CORE}/services", {"apiVersion": "v1", "kind": "Service", "metadata": {"name": "store"},
                                 "spec": {"selector": {"app": "store"}, "ports": [{"port": 80}]}})
    driver(api, config)


def add_7b():
    """Download the 7B model of the `large` stage into the store."""
    repo, f = "bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    info = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main", timeout=60).read())
    sha = next(x["lfs"]["oid"] for x in info if x["path"] == f)
    print(f, sha)
    vol = [{"name": "data", "mountPath": "/data"}]
    Api().put(f"{APPS}/deployments", deploy("Deployment", "get7b", {
        "nodeSelector": {"role": "system"}, "terminationGracePeriodSeconds": 0,
        "containers": [{"name": "g", "image": IMAGE, "volumeMounts": vol, "command": ["sh", "-c",
            f"cd /data/models && ([ -f {f} ] || curl -sfL -o {f} https://huggingface.co/{repo}/resolve/main/{f}) && "
            f"echo '{sha}  {f}' | sha256sum -c && sleep infinity"]}],
        "volumes": [{"name": "data", "hostPath": {"path": "/var/lib/array", "type": "DirectoryOrCreate"}}]}, replicas=1))


def families():
    """Three agent pods, one per worker node, each with its three models resident (e17)."""
    api = Api()
    api.put(f"{CORE}/configmaps", {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "agent"}, "data": {
        "agent.py": (HERE.parent / "e17_families/agent.py").read_text(encoding="utf-8")}})
    nodes = sorted(i["metadata"]["name"] for i in api("GET", "/api/v1/nodes?labelSelector=role%3Dworker")["items"])
    for k, node in enumerate(nodes):
        servers = [{"name": n, "image": IMAGE, "volumeMounts": [{"name": "m", "mountPath": "/m"}], "command": ["/bin/sh", "-c",
                    f"curl -sf -o /m/{n}.gguf http://store/models/{f} && exec /app/llama-server -m /m/{n}.gguf --host 0.0.0.0 --port {port} -c 2048 -np 1 -t 1 -tb 1"]}
                   for (f, n, port) in zip(MODELS, ("small", "medium", "large"), (8083, 8082, 8081))]
        agent = {"name": "agent", "image": "python:3.11-slim", "volumeMounts": [{"name": "code", "mountPath": "/code"}, {"name": "out", "mountPath": "/out"}],
                 "command": ["python", "-u", "/code/agent.py", str(k), str(len(nodes)), "/out"]}
        api.put(f"{APPS}/deployments", deploy("Deployment", f"agent-{k}", {
            "nodeName": node, "tolerations": [{"operator": "Exists"}], "terminationGracePeriodSeconds": 0, "automountServiceAccountToken": False,
            "containers": [agent, *servers],
            "volumes": [{"name": "m", "emptyDir": {"medium": "Memory", "sizeLimit": "3Gi"}}, {"name": "code", "configMap": {"name": "agent"}},
                        {"name": "out", "hostPath": {"path": "/var/lib/agent", "type": "DirectoryOrCreate"}}]}, replicas=1, strategy={"type": "Recreate"}))


def fetch_families(outdir):
    """Results are read from the agents' own logs directory through a small web server on each pod's port 8000."""
    api, out = Api(), Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(3):
        pod = next(p["metadata"]["name"] for p in api("GET", f"{CORE}/pods?labelSelector=app%3Dagent-{k}")["items"])
        d = api("GET", f"{CORE}/pods/{pod}:8000/proxy/families-{k}.jsonl", raw=True)
        if d:
            (out / f"families-{k}.jsonl").write_bytes(d)
            print(k, d.count(b"\n"), "workflows")


def stop(name):
    Api()("DELETE", f"{APPS}/deployments/{name}?propagationPolicy=Foreground")
    print("deleted deployment", name)


def status():
    api = Api()
    for p in api("GET", f"{CORE}/pods")["items"]:
        s = p["status"]
        cs = (s.get("containerStatuses") or s.get("initContainerStatuses") or [{}])[0]
        print(p["metadata"]["name"], s["phase"], "ready" if cs.get("ready") else cs.get("state"), "restarts", cs.get("restartCount"))
        if p["metadata"]["labels"].get("app") == "driver" and s["phase"] == "Running":
            print(api("GET", f"{CORE}/pods/{p['metadata']['name']}/log?tailLines=25", raw=True).decode())


def fetch(outdir):
    api, out = Api(), Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(api("GET", f"{CORE}/configmaps/code")["data"]["config.json"])
    for f in ["calibration.json", "calibration_runs.jsonl"] + [s["name"] + ".jsonl" for s in cfg["stages"]]:
        d = api("GET", f"{CORE}/services/store:80/proxy/out/{cfg['out']}/{f}", raw=True)
        if d:
            (out / f).write_bytes(d)
            print(f, d.count(b"\n"), "lines")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"up": up, "status": status, "fetch": fetch, "restart": lambda c: driver(Api(), c),
     "add-7b": add_7b, "families": families, "fetch-families": fetch_families, "stop": stop}[cmd](*a)
