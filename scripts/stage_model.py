"""Stage a GGUF into the project's GCS bucket. Runs INSIDE the cluster.

Runs in a Pod, never on the control machine: the laptop is for Claude Code
only, and same-region ingress to GCS is free while a laptop round-trip is
neither free nor reproducible.

Resolves the filename through the HuggingFace API rather than hard-coding a
guess, because a wrong guess produces a 404 whose body is HTML -- which then
gets uploaded as a "model" and fails much later as a corrupt GGUF. Prints the
sha256 so the digest this project pins is recorded at staging time rather than
trusted after the fact.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import requests
from google.cloud import storage

BUCKET = "${GCS_BUCKET}"


def pick_file(repo: str, want: str) -> str:
    r = requests.get(f"https://huggingface.co/api/models/{repo}", timeout=60)
    r.raise_for_status()
    files = [s["rfilename"] for s in r.json().get("siblings", [])
             if s["rfilename"].lower().endswith(".gguf")]
    exact = [f for f in files if want.lower() in f.lower()]
    if not exact:
        raise SystemExit(f"no GGUF matching {want!r} in {repo}; have {files}")
    # Smallest match: these repos often ship several shards or sizes and the
    # experiment wants one self-contained file.
    return sorted(exact, key=len)[0]


def main() -> None:
    repo, want, dest_name = sys.argv[1], sys.argv[2], sys.argv[3]
    fname = pick_file(repo, want)
    url = f"https://huggingface.co/{repo}/resolve/main/{fname}"

    local = Path("/tmp") / dest_name
    h = hashlib.sha256()
    n = 0
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "html" in ctype.lower():
            raise SystemExit(f"got HTML, not a model, from {url}")
        with local.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                h.update(chunk)
                n += len(chunk)

    digest = h.hexdigest()
    blob_path = f"models/{dest_name}"
    storage.Client().bucket(BUCKET).blob(blob_path).upload_from_filename(str(local))

    print(json.dumps({"repo": repo, "hf_file": fname, "url": url,
                      "blob": blob_path, "bytes": n, "sha256": digest}))


if __name__ == "__main__":
    main()
