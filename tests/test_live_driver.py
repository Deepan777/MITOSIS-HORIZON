"""The live driver's load loop when a load is cancelled while its status request is under way (e14)."""
import builtins
import importlib.util
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E14 = ROOT / "experiments" / "e14_live_branching"


def _driver(monkeypatch):
    real = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: io.StringIO(real(E14 / "main.json").read()) if f == "/code/config.json" else real(f, *a, **k))
    monkeypatch.syspath_prepend(str(ROOT / "src" / "mitosis" / "sim"))
    spec = importlib.util.spec_from_file_location("e14driver", E14 / "driver.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cancelled_load_does_not_fail_the_run(monkeypatch):
    d = _driver(monkeypatch)
    monkeypatch.setitem(d.CFG, "image", "x")
    pod = None

    def api(method, path, body=None):
        if method == "POST":
            return 201, {}
        if method == "GET":                       # deleted between the check of `dead` and this answer
            pod.dead = True
            return 404, {"kind": "Status", "status": "Failure", "message": "not found"}
        return 200, {}

    monkeypatch.setattr(d, "api", api)
    pod = d.Pod("n0", "qwen0.5b")
    assert pod.wait() is False
