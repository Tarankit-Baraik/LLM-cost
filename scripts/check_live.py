# /// script
# requires-python = ">=3.12"
# dependencies = ["pyyaml"]
# ///
"""Checks the live API and dashboard: up, closed to strangers, fast, free of errors, no large drift. Exit code 1 if anything is wrong.

Run: uv run scripts/check_live.py    With the API key in LIVE_API_KEY it also tests a real answer and reads /metrics.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

M = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text())["monitor"]
KEY, ASK = os.environ.get("LIVE_API_KEY", ""), {"prompt": "Write a Python function that merges two sorted lists.", "pool": "2026"}
problems = []


def call(url, body=None, key="", timeout=60):
    """(status, text, seconds). Status 0 means no answer."""
    headers = {"content-type": "application/json", "user-agent": "llm-cost-monitor"} | ({"X-API-Key": key} if key else {})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode() if body else None, headers), timeout=timeout) as r:  # nosec B310: the address comes from config.yaml
            return r.status, r.read().decode(), time.monotonic() - start
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace"), time.monotonic() - start
    except OSError as e:
        return 0, str(e), time.monotonic() - start


def expect(ok, text):
    print(("ok       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)


end, code = time.monotonic() + M["wake_seconds"], 0
while code != 200 and time.monotonic() < end:
    code, text, took = call(M["api"] + "/health")
    if code != 200:
        time.sleep(5)
expect(code == 200, f"API health: status {code}, {took:.1f} s")
code, _, _ = call(M["api"] + "/recommend", ASK)
expect(code == 401, f"API refuses calls without a key: status {code}, expected 401")
if KEY:
    took = []
    for _ in range(3):
        code, text, t = call(M["api"] + "/recommend", ASK, KEY)
        took.append(t)
    expect(code == 200, f"API answers with a key: status {code}")
    expect(sorted(took)[1] <= M["max_seconds"], f"Middle of 3 answers took {sorted(took)[1]:.1f} s, limit {M['max_seconds']} s")
    code, text, _ = call(M["api"] + "/metrics", key=KEY)
    expect(code == 200, f"API metrics: status {code}")
    if code == 200:
        m = json.loads(text)
        expect(m["server_errors"] == 0, f"Server errors since {m['since']}: {m['server_errors']}")
        for name, d in m["drift"].items() if isinstance(m["drift"], dict) else []:
            expect(d["level"] != "large", f"Drift of {name} over the last {m['prompts']} prompts: {d['level']} (PSI {d['psi']:.2f})")
else:
    print("skipped  answers, speed, errors and drift: LIVE_API_KEY is not set")
code, text, _ = call(M["dashboard"] + "/~/+/_stcore/health")
expect(code == 200 and text.strip() == "ok", f"Dashboard health: status {code}")
sys.exit(1 if problems else 0)
