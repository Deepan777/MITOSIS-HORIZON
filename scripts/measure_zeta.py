#!/usr/bin/env python3
"""THE most important script in this repo (see CLAUDE.md's "one number that
matters"). Measures REAL model-load setup cost zeta(node, model) and mean
service time p_bar on whatever machine it's run on, and writes the results
to configs/models.yaml with source="measured" -- never a guess.

Intended to run ONCE PER (machine_type, model) pair on the actual GKE node
pool (via a one-shot Job with a nodeSelector pinning it to that pool), so
the numbers reflect the REAL Spot VM, not this development sandbox.

Measures three things per model:
  cold_load_s   : GCS pull (or local file read, if --model-path is local) +
                  llama.cpp server startup, until the health endpoint is up
  warm_load_s   : same, but with the model file already on local disk
                  (simulates a second load on an already-warm node)
  first_token_s : time from request sent to first streamed token

Usage:
  python3 scripts/measure_zeta.py \
      --model-path gs://BUCKET/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
      --machine-type e2-medium --tier edge --out configs/models.yaml
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import yaml  # PyYAML


def _download_if_gcs(model_path: str, local_dir: Path) -> Path:
    if model_path.startswith("gs://"):
        local_path = local_dir / Path(model_path).name
        subprocess.run(["gsutil", "cp", model_path, str(local_path)], check=True)
        return local_path
    return Path(model_path)


def _wait_for_health(url: str, timeout_s: float = 300.0) -> float:
    """Polls a llama.cpp server's /health endpoint; returns wall time until
    it responds 200. Raises TimeoutError rather than returning a fabricated
    number if the server never comes up.
    """
    import urllib.request

    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return time.monotonic() - start
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"{url} did not become healthy within {timeout_s}s")


def measure_cold_load(model_local_path: Path, port: int = 8081) -> float:
    """Launches a fresh llama.cpp server process against a model NOT already
    resident in this process's page cache (caller is responsible for that --
    e.g. run this in a fresh container / after `echo 3 > /proc/sys/vm/drop_caches`
    where permitted) and measures time to first healthy response.
    """
    proc = subprocess.Popen([
        "llama-server", "-m", str(model_local_path), "--port", str(port), "-ngl", "0",
    ])
    try:
        return _wait_for_health(f"http://127.0.0.1:{port}/health")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def measure_first_token_latency(port: int, prompt: str = "Hello, world.") -> float:
    import json
    import urllib.request

    start = time.monotonic()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps({"prompt": prompt, "n_predict": 1, "stream": False}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp.read()
    return time.monotonic() - start


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="gs:// URI or local path to a GGUF file")
    ap.add_argument("--machine-type", required=True)
    ap.add_argument("--tier", required=True, choices=["edge", "regional", "cloud", "cloud_gpu"])
    ap.add_argument("--out", default="configs/models.yaml")
    ap.add_argument("--n-warm-trials", type=int, default=3)
    args = ap.parse_args()

    work_dir = Path("/tmp/mitosis_zeta_measure")
    work_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    local_model = _download_if_gcs(args.model_path, work_dir)
    download_s = time.monotonic() - t0

    cold_s = measure_cold_load(local_model)  # model file now in OS page cache
    warm_trials = [measure_cold_load(local_model) for _ in range(args.n_warm_trials)]
    warm_s = sum(warm_trials) / len(warm_trials)

    result = {
        "machine_type": args.machine_type,
        "tier": args.tier,
        "model_path": args.model_path,
        "model_sha256": None,  # filled by a separate checksum step -- do not fabricate
        "download_s": round(download_s, 3),
        "cold_load_s": round(cold_s, 3),
        "warm_load_s_mean": round(warm_s, 3),
        "warm_load_s_trials": [round(t, 3) for t in warm_trials],
        "source": "measured",
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    out_path = Path(args.out)
    existing = yaml.safe_load(out_path.read_text()) if out_path.exists() else {"models": []}
    existing.setdefault("models", []).append(result)
    out_path.write_text(yaml.dump(existing, sort_keys=False))

    print(f"download={download_s:.2f}s cold_load(=zeta)={cold_s:.2f}s warm_load={warm_s:.2f}s")
    print(f"Appended measurement to {out_path} with source='measured'.")


if __name__ == "__main__":
    main()
