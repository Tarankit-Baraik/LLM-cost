"""Login, rate limit and counters. All of it lives in memory, and no prompt text is kept."""
import hashlib
import os
import time
from collections import Counter, defaultdict, deque
from secrets import compare_digest
from threading import Lock

import numpy as np
from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from src import traffic
from src.config import CFG

G = CFG["api"]


class Limiter:
    """At most `limits[s]` calls in any `s` seconds, per caller."""
    # shortcut: counts per process and forgets on restart; use Redis when more than one instance runs.

    def __init__(self, limits):
        self.limits, self.calls, self.lock = limits, defaultdict(deque), Lock()

    def wait(self, who, now=None):
        """0 and counts the call if it is allowed, else the seconds until the next one is."""
        now = time.monotonic() if now is None else now
        with self.lock:
            q = self.calls[who]
            while q and q[0] <= now - max(self.limits):
                q.popleft()
            waits = [q[-n] + s - now for s, n in self.limits.items() if len(q) >= n]
            if waits and max(waits) > 0:
                return max(waits)
            q.append(now)
            return 0


class Stats:
    """Counts since the process started."""

    def __init__(self):
        self.since, self.codes, self.lock = time.time(), Counter(), Lock()
        self.seconds, self.facts = defaultdict(lambda: deque(maxlen=G["window"])), deque(maxlen=G["window"])

    def request(self, path, code, seconds):
        with self.lock:
            self.codes[path, code] += 1
            if code < 400:
                self.seconds[path].append(seconds)

    def prompt(self, *facts):
        with self.lock:
            self.facts.append(traffic.describe(*facts))

    def report(self):
        with self.lock:
            codes, seconds, facts = dict(self.codes), {k: list(v) for k, v in self.seconds.items()}, list(self.facts)
        enough = len(facts) >= G["drift_min_prompts"]
        return {"since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.since)), "requests": {f"{p} {c}": n for (p, c), n in sorted(codes.items())},
                "server_errors": sum(n for (_, c), n in codes.items() if c >= 500),
                "seconds": {p: {"median": float(np.median(s)), "p95": float(np.quantile(s, 0.95))} for p, s in seconds.items()},
                "prompts": len(facts), "drift": traffic.drift(facts) if enough else f"needs {G['drift_min_prompts']} prompts"}


limiter = Limiter({60: G["per_minute"], 86400: G["per_day"]})
stats = Stats()


def login(key=Security(APIKeyHeader(name="X-API-Key", auto_error=False, description="A key from the API_KEYS setting of the server"))):
    """Refuses everyone when no key is set, so a forgotten setting never leaves the API open."""
    keys = [k.strip().encode() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()]
    if not keys:
        raise HTTPException(503, "No API key is set on the server. Set the API_KEYS environment variable.")
    given = (key or "").encode()
    if not any([compare_digest(given, k) for k in keys]):  # a list, so every key is compared and timing says nothing
        raise HTTPException(401, "Missing or wrong API key. Send it in the X-API-Key header.", {"WWW-Authenticate": "ApiKey"})
    wait = limiter.wait(hashlib.sha256(given).hexdigest())
    if wait:
        raise HTTPException(429, f"Too many requests. The limit is {G['per_minute']} per minute and {G['per_day']:,} per day.", {"Retry-After": str(int(wait) + 1)})
