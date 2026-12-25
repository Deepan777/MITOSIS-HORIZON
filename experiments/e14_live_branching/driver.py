#!/usr/bin/env python3
"""Live branching workflows on Kubernetes (X8, X13; concurrency for X9).

The scheduling rules are those of `residency_engine.Simulator`, unchanged: this
class only replaces simulated loading and serving with real ones. A model copy
is one Pod that downloads the weights and starts llama-server; a task is one
completion of a fixed number of tokens. Runs inside the cluster, standard
library only, and resumes after a restart by skipping finished runs.
"""
import http.client
import json
import os
import queue
import random
import ssl
import sys
import threading
import time
import traceback
from dataclasses import asdict

import residency_engine as re_

NS = "default"
SA = "/var/run/secrets/kubernetes.io/serviceaccount"
CFG = json.load(open("/code/config.json"))
OUT = "/data/out/" + CFG["out"]
BLOB = CFG["models"]                      # class -> file name on the store
ALIAS = CFG.get("alias", {})              # further classes that use the same files but never share a copy
LOAD_TIMEOUT_S, SERVE_TIMEOUT_S, RUN_TIMEOUT_S = CFG.get("load_timeout", 180), 600, 3600


# -- Kubernetes --------------------------------------------------------------

def api(method, path, body=None):
    for attempt in range(4):
        try:
            c = http.client.HTTPSConnection(os.environ["KUBERNETES_SERVICE_HOST"],
                                            context=ssl.create_default_context(cafile=SA + "/ca.crt"), timeout=30)
            c.request(method, f"/api/v1{path}", json.dumps(body) if body else None,
                      {"Authorization": "Bearer " + open(SA + "/token").read(), "Content-Type": "application/json"})
            r = c.getresponse()
            data = r.read()
            c.close()
            if r.status < 500 and r.status != 429:
                return r.status, json.loads(data or b"{}")
        except OSError:
            pass
        time.sleep(0.5 * 2 ** attempt)
    raise RuntimeError(f"{method} {path} failed four times")


def manifest(name, node, m):
    script = (f"curl -sf -o /m/w.gguf http://{CFG['store']}/models/{BLOB[ALIAS.get(m, m)]} && "
              "exec /app/llama-server -m /m/w.gguf --host 0.0.0.0 --port 8080 -c 1024 -np 1 -t 1 -tb 1" + CFG.get("server_args", ""))
    return {"apiVersion": "v1", "kind": "Pod",
            "metadata": {"name": name, "labels": {"app": "model"}},
            "spec": {"nodeName": node, "restartPolicy": "Never", "terminationGracePeriodSeconds": 0,
                     "automountServiceAccountToken": False,
                     "tolerations": [{"operator": "Exists"}],
                     "containers": [{"name": "s", "image": CFG["image"], "imagePullPolicy": "IfNotPresent",
                                     "command": ["/bin/sh", "-c", script],
                                     "volumeMounts": [{"name": "m", "mountPath": "/m"}]}],
                     "volumes": [{"name": "m", "emptyDir": {"medium": "Memory", "sizeLimit": CFG.get("model_volume", "2Gi")}}]}}


def model_pods():
    return [p["metadata"]["name"] for p in api("GET", f"/namespaces/{NS}/pods?labelSelector=app%3Dmodel")[1]["items"]]


def clear_models():
    api("DELETE", f"/namespaces/{NS}/pods?labelSelector=app%3Dmodel&gracePeriodSeconds=0")
    t0 = time.monotonic()
    while model_pods():
        if time.monotonic() - t0 > 120:
            raise RuntimeError("old model pods did not go away")
        time.sleep(0.3)


class Pod:
    """One real load. Recorded exactly once, whether or not a task ever used it."""
    _n = 0

    def __init__(self, node, m):
        Pod._n += 1
        self.name = f"m-{int(time.time())}-{Pod._n}"
        self.node, self.m, self.ip, self.dead = node, m, None, False
        self.t_create, self.t_ready, self.t_delete = time.monotonic(), None, None
        code, r = api("POST", f"/namespaces/{NS}/pods", manifest(self.name, node, m))
        if code not in (200, 201):
            raise RuntimeError(f"create {code} {r.get('message')}")

    def wait(self):
        looked = 0.0
        while not self.dead:
            if time.monotonic() - self.t_create > LOAD_TIMEOUT_S:
                raise RuntimeError(f"load of {self.m} on {self.node} timed out")
            if self.ip is None or time.monotonic() - looked > 2:
                looked = time.monotonic()
                code, r = api("GET", f"/namespaces/{NS}/pods/{self.name}")
                st = r.get("status", {}) if code == 200 else {}      # 404: cancelled while this request was under way
                if st.get("phase") == "Failed":
                    raise RuntimeError(f"pod {self.name} failed")
                self.ip = st.get("podIP")
            if self.ip:
                try:
                    c = http.client.HTTPConnection(self.ip, 8080, timeout=2)
                    c.request("GET", "/health")
                    if c.getresponse().status == 200:
                        self.t_ready = time.monotonic()
                        return True
                except OSError:
                    pass
            time.sleep(0.1)
        return False

    def complete(self, n):
        c = http.client.HTTPConnection(self.ip, 8080, timeout=SERVE_TIMEOUT_S)
        c.request("POST", "/completion", json.dumps({
            "prompt": "Go",      # one word, so that short tasks are possible on the largest model
            "n_predict": n, "ignore_eos": True, "temperature": 0, "cache_prompt": False}),
            {"Content-Type": "application/json"})
        r = json.loads(c.getresponse().read())
        if r["tokens_predicted"] != n:
            raise RuntimeError(f"asked for {n} tokens, got {r['tokens_predicted']}")

    def delete(self):
        self.dead, self.t_delete = True, time.monotonic()
        api("DELETE", f"/namespaces/{NS}/pods/{self.name}?gracePeriodSeconds=0")


# -- live executor -------------------------------------------------------------

class Live(re_.Simulator):
    def __init__(self, tasks, nodes, tokens, **kw):
        super().__init__(tasks, n_nodes=len(nodes), **kw)
        self.names, self.tokens = nodes, tokens
        self.q, self.t0 = queue.Queue(), None
        self.pods, self.by_copy, self.waiting = [], {}, {}
        self.log = {}

    def _clock(self):
        return time.monotonic() - self.t0

    def _bg(self, fn, *args):
        def go():
            try:
                fn(*args)
            except Exception as e:                  # surfaces in the main loop, run marked invalid
                self.q.put(("error", f"{type(e).__name__}: {e}"))
        threading.Thread(target=go, daemon=True).start()

    # hooks
    def _load_started(self, n, m, c):
        def go():
            p = Pod(self.names[n], m)
            p.spec, p.n, p.copy = c.speculative, n, c
            self.pods.append(p)
            self.by_copy[id(c)] = p
            if p.wait():
                self.q.put(("ready", c))
        c.ready, c.gone = False, False
        self._bg(go)

    def _dropped(self, n, m, c):
        def go():
            while id(c) not in self.by_copy:
                time.sleep(0.02)
            self.by_copy[id(c)].delete()
        self._bg(go)

    def _when_loaded(self, t, n, tid, c):
        if c.ready:
            self._serve(t, n, tid, c)
        else:
            self.waiting.setdefault(id(c), []).append((t, n, tid, c))

    def _run_service(self, t, n, tid, c):
        self.log[tid] = {"node": n, "start": t}

        def go():
            if c is None:
                time.sleep(self.tasks[tid].service_s)
            else:
                self.by_copy[id(c)].complete(self.tokens[tid])
            self.q.put(("done", n, tid, c))
        self._bg(go)

    def run(self):
        self.t0 = time.monotonic()
        for tid in sorted(self.tasks):
            if self.tasks[tid].parent is None:
                self._materialise(0.0, tid)
        if self.warm:
            self._warm_pool(0.0)
        while len(self.finish) < len(self.tasks):
            now = self._clock()
            if now > RUN_TIMEOUT_S:
                raise RuntimeError("run timed out")
            while self.heap and self.heap[0][0] <= now:      # reservation expiries
                _, _, fn, args = re_.heapq.heappop(self.heap)
                self.now = now
                fn(now, *args)
            wait = min(1.0, max(0.0, self.heap[0][0] - now)) if self.heap else 1.0
            try:
                ev = self.q.get(timeout=wait + 0.001)
            except queue.Empty:
                continue
            t = self.now = self._clock()
            if ev[0] == "error":
                raise RuntimeError(ev[1])
            if ev[0] == "ready":
                ev[1].ready, ev[1].ready_at = True, t
                for asked, n, tid, c in self.waiting.pop(id(ev[1]), []):
                    self.m.setup_exposed_s += t - asked
                    self._serve(t, n, tid, c)
            else:
                _, n, tid, c = ev
                self.log[tid]["end"] = t
                self._complete(t, n, tid, c)
        for node in self.nodes:
            for m, c in node.copies.items():
                self._retire(m, c)
        self.m.makespan = max(self.finish.values())
        return self.m


# -- experiment ------------------------------------------------------------------

def worker_nodes():
    items = api("GET", "/nodes?labelSelector=role%3Dworker")[1]["items"]
    return sorted(i["metadata"]["name"] for i in items)


def emit(name, row):
    with open(f"{OUT}/{name}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def done(name):
    """key -> list of errors, one entry per attempt (None = clean run)."""
    out = {}
    try:
        for l in open(f"{OUT}/{name}.jsonl"):
            r = json.loads(l)
            out.setdefault(r["key"], []).append(r["error"])
    except FileNotFoundError:
        pass
    return out


def calibrate(nodes):
    """Setup time and token rate per class, before any policy is run."""
    path = f"{OUT}/calibration.json"
    if os.path.exists(path):
        return json.load(open(path))
    rows = []
    for rep in range(4):
        for k, node in enumerate(nodes):
            for m in random.Random(rep * 10 + k).sample(sorted(BLOB), len(BLOB)):
                clear_models()
                p = Pod(node, m)
                p.wait()
                row = {"rep": rep, "node": k, "m": m, "zeta": p.t_ready - p.t_create}
                p.complete(8)
                for n in (8, 40):
                    t = time.monotonic()
                    p.complete(n)
                    row[f"t{n}"] = time.monotonic() - t
                rows.append(row)
                emit("calibration_runs", row)
    med = lambda v: sorted(v)[len(v) // 2]
    out = {"rows": rows, "classes": {}}
    for m in BLOB:
        r = [x for x in rows if x["m"] == m]
        per = med([(x["t40"] - x["t8"]) / 32 for x in r])
        out["classes"][m] = {"zeta": med([x["zeta"] for x in r]), "s_per_token": per,
                             "fixed": max(0.0, med([x["t8"] for x in r]) - 8 * per)}
    json.dump(out, open(path, "w"))
    return out


def scaled(wf, rho, cal):
    """Tasks at the requested rho: service times keep their recorded proportions."""
    zbar = sum(c["zeta"] for c in cal.values()) / len(cal)
    model = [t for t in wf["tasks"] if t["m"] != "none"]
    mean = sum(t["s"] for t in model) / len(model)
    f = zbar / rho / mean
    tasks, tokens = {}, {}
    for t in wf["tasks"]:
        s = t["s"] * f
        if t["m"] != "none":
            c = cal[t["m"]]
            tokens[t["id"]] = n = max(1, min(600, round((s - c["fixed"]) / c["s_per_token"])))
            s = c["fixed"] + n * c["s_per_token"]
        kids = tuple(x["id"] for x in wf["tasks"] if x["p"] == t["id"])
        tasks[t["id"]] = re_.Task(t["id"], t["p"], t["m"], s, kids)
    served = [tasks[t["id"]].service_s for t in model]
    return tasks, tokens, sum(served) / len(served)      # whole tokens: close to zbar / rho, not equal


def cost_test(lam, p_bar, ttl, share):
    """Eq. (8), window unknown: the hidden setup is taken as min(zeta, mean service)."""
    def admit(sim, v, m, q, n, victim):
        node, z = sim.nodes[n], sim._zeta(m)
        mu = sum(c.pins > 0 for c in node.copies.values()) / sim.R
        lost = share.get(victim, 0.0) * sim._zeta(victim) if victim is not None else 0.0
        return q * min(z, p_bar) > lam * ((1 - q) * z + mu * ttl + lost)
    return admit


def run_one(key, wf, rho, policy, nodes, cal, name):
    tasks, tokens, p_bar = scaled(wf, rho, cal)
    zeta = {m: c["zeta"] for m, c in cal.items()} | {"none": 0.0}
    zbar = sum(c["zeta"] for c in cal.values()) / len(cal)
    kw = dict(zeta=zeta, residency=CFG["residency"], slots=CFG["slots"], p_bar=p_bar,
              placement="eft" if policy.endswith("eft") else "round_robin")
    if policy.startswith("horizon"):
        kw |= dict(gamma=CFG["gamma"], ttl=2 * (zbar + p_bar),
                   predictions={int(k): tuple(v) for k, v in wf["pred"].items()})
    if policy == "warm_eft":
        kw |= dict(warm=tuple(wf["warm"]))
    if policy == "cost_eft":
        ttl = 2 * (zbar + p_bar)
        kw |= dict(gamma=1.0, ttl=ttl, admit=cost_test(CFG["lambda"], p_bar, ttl, wf["share"]),
                   predictions={int(k): tuple(map(tuple, v)) for k, v in wf["q"].items()})
    if policy == "declared2_eft":                 # the next two levels are known in advance, no cap
        kids = {i: tuple(tasks[c].model_class for c in t.children if tasks[c].model_class != "none") for i, t in tasks.items()}
        kw |= dict(gamma=1.0, ttl=2 * (zbar + p_bar), predictions=kids,
                   far={i: tuple(dict.fromkeys(m for c in t.children for m in kids[c])) for i, t in tasks.items()})
    sim = re_.Simulator(tasks, n_nodes=len(nodes), **kw).run()
    clear_models()
    live, err = Live(tasks, nodes, tokens, **kw), None
    try:
        live.run()
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    end = live._clock()
    rel = lambda x: None if x is None else round(x - live.t0, 3)
    loads = [{"m": p.m, "node": p.n, "spec": p.spec, "used": p.copy.used, "create": rel(p.t_create),
              "ready": rel(p.t_ready), "deleted": rel(p.t_delete)} for p in live.pods]
    emit(name, {"key": key, "wf": wf["name"], "kind": wf["kind"], "rho": rho, "rho_realised": zbar / p_bar, "policy": policy, "error": err,
                "unix": time.time(), "end": end, "measured": asdict(live.m), "predicted": asdict(sim),
                "target_service": {i: t.service_s for i, t in tasks.items()},
                "tasks": live.log, "loads": loads})
    print(key, "measured", round(live.m.makespan, 1), "predicted", round(sim.makespan, 1), err or "", flush=True)


def merged(wfs, level, draw):
    """`level` different workflows submitted together, drawn by seed from the 24 of the main stage."""
    pool = sorted(w for w in wfs if w[0] in "RG")
    out = {"name": f"K{level:02d}{'abcdef'[draw]}", "kind": "concurrent", "tasks": [], "pred": {}, "q": {}}
    out["members"] = random.Random(f"{level}|{draw}").sample(pool, level)
    for i, name in enumerate(out["members"]):
        off = 1000 * i
        out["tasks"] += [t | {"id": t["id"] + off, "p": None if t["p"] is None else t["p"] + off} for t in wfs[name]["tasks"]]
        for part in ("pred", "q"):
            out[part] |= {int(k) + off: v for k, v in wfs[name][part].items()}
    shares = [wfs[n]["share"] for n in out["members"]]
    out["share"] = {m: sum(s.get(m, 0) for s in shares) / level for m in {m for s in shares for m in s}}
    out["warm"] = sorted(out["share"], key=lambda m: (-out["share"][m], m))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    nodes = worker_nodes()
    if len(nodes) != 3:
        raise SystemExit(f"expected 3 workers, found {nodes}")
    wfs = {w["name"]: w for w in json.load(open("/code/workloads.json"))}
    names = CFG.get("rename", {})                 # other models for the same roles
    for w in wfs.values():
        for t in w["tasks"]:
            t["m"] = names.get(t["m"], t["m"])
        w["pred"] = {k: [names.get(m, m) for m in v] for k, v in w["pred"].items()}
        w["q"] = {k: [(names.get(m, m), q) for m, q in v] for k, v in w["q"].items()}
        w["share"] = {names.get(m, m): x for m, x in w["share"].items()}
        w["warm"] = [names.get(m, m) for m in w["warm"]]
    cal = calibrate(nodes)["classes"]
    cal |= {a: cal[m] for a, m in ALIAS.items()}
    print("calibration", json.dumps(cal), flush=True)
    for stage in CFG["stages"]:
        for level in stage.get("levels", ()):
            for draw in range(stage["draws"]):
                w = merged({k: v for k, v in wfs.items() if k[0] in "RG"}, level, draw)
                wfs[w["name"]] = w
                stage.setdefault("workflows", []).append(w["name"])
        plan = []
        for rep in range(stage["reps"]):
            for wname in stage["workflows"]:
                for rho in stage["rhos"]:
                    order = list(stage["policies"])
                    random.Random(f"{wname}|{rho}|{rep}").shuffle(order)
                    plan += [(f"{wname}|{rho}|{pol}|{rep}", wname, rho, pol) for pol in order]
        for attempt in (0, 1):                        # failed runs are repeated once, at the end
            tried = done(stage["name"])
            for key, wname, rho, pol in plan:
                past = tried.get(key, [])
                if len(past) <= attempt and None not in past:
                    run_one(key, wfs[wname], rho, pol, nodes, cal, stage["name"])
        print("STAGE DONE", stage["name"], flush=True)
    clear_models()
    print("ALL DONE", flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    sys.exit(main())
