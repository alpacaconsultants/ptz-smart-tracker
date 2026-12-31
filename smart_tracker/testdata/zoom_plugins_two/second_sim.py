"""Test zoom plugin: a thin HTTP client of the relay zoom endpoints (the Panasonic bridge's
contract, SMART-TRACKER-PLAN.md section 8), pointed at the simulated relay (smart_tracker/simrelay.py).
Base URL: $SIM_RELAY_URL (default http://127.0.0.1:8091)."""

import os

import httpx

BASE = os.environ.get("SIM_RELAY_URL", "http://127.0.0.1:8091").rstrip("/")


class Zoom:
    name = "Second sim camera (relay 2)"

    def __init__(self):
        self.c = httpx.Client(timeout=httpx.Timeout(0.5, connect=0.3))

    def rate(self, v: float) -> None:
        self.c.post(BASE + "/zoom/rate", json={"v": max(-1.0, min(1.0, float(v)))}).raise_for_status()

    def stop(self) -> None:
        self.c.post(BASE + "/zoom/stop").raise_for_status()

    def status(self) -> dict:
        r = self.c.get(BASE + "/zoom")
        r.raise_for_status()
        if "json" not in r.headers.get("content-type", ""):
            raise ValueError(f"{BASE}/zoom is not the zoom endpoint ({r.headers.get('content-type')})")
        return r.json()

    def close(self) -> None:
        self.c.close()
