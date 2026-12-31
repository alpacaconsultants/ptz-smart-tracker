"""Debug "marks": pad Y / page MARK button / `POST /mark` saves the moment
something looked wrong, to explain it later.

    logs/marks/<YYYYmmdd-HHMMSS-mmm>-<N>/
        state.json    everything /state returns + "internal" (lock-on tracker
                      internals, the track loop's live vars, goal, full head status)
        frame.jpg     the annotated frame (video + overlay, = /frame.jpg), full res
        raw.jpg       the raw camera frame (= /raw.jpg), full res
        recent.jsonl  the last RECENT_S of per-frame records, oldest first:
                      "frame" (vision loop: lock box/pred/score/state, head air
                      rate, telemetry, stick) and "track" (track loop: framing
                      error, velocity estimate, predicted error, wanted deg/s,
                      joystick command, what went on air)

logs/ is gitignored: marks stay local. Self-test: python -m smart_tracker.marks
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

MARKS_DIR = Path(__file__).resolve().parent.parent / "logs" / "marks"
RECENT_S = 5.0     # dumped into recent.jsonl
KEEP_S = 10.0      # kept in the ring buffer


class Recent:
    """Thread-safe time-bounded ring buffer of per-frame dicts (each gets "t")."""

    def __init__(self, keep_s: float = KEEP_S, maxlen: int = 2000):
        self.keep_s = keep_s
        self._q: deque[dict] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def add(self, k: str, /, **rec) -> None:
        """k = record type ("frame" / "track"); rec may hold any field, "kind" too."""
        t = time.time()
        with self._lock:
            self._q.append({"t": round(t, 3), "k": k, **rec})
            while self._q and t - self._q[0]["t"] > self.keep_s:
                self._q.popleft()

    def last(self, seconds: float = RECENT_S) -> list[dict]:
        now = time.time()
        with self._lock:
            return [r for r in self._q if now - r["t"] <= seconds]


class Marks:
    def __init__(self, root: Path = MARKS_DIR):
        self.root = Path(root)
        self.n = 0
        self._lock = threading.Lock()

    def write(self, state: dict, recent: list[dict], frame_jpeg: bytes, raw_jpeg: bytes | None,
              via: str = "") -> tuple[int, Path]:
        with self._lock:
            self.n += 1
            n = self.n
        t = time.time()
        d = self.root / f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(t))}-{int(t * 1000) % 1000:03d}-{n}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "state.json").write_text(json.dumps({"mark": n, "via": via, "t": round(t, 3),
                                                  "time": time.strftime("%H:%M:%S", time.localtime(t)),
                                                  "recent_s": RECENT_S, **state},
                                                 indent=1, default=_jsonable))
        with open(d / "recent.jsonl", "w") as f:
            for r in recent:
                f.write(json.dumps(r, default=_jsonable) + "\n")
        if frame_jpeg:
            (d / "frame.jpg").write_bytes(frame_jpeg)
        if raw_jpeg:
            (d / "raw.jpg").write_bytes(raw_jpeg)
        return n, d


def _jsonable(o):
    """numpy scalars/arrays, tuples of them, dataclasses, anything else -> str."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "__dataclass_fields__"):
        return {k: getattr(o, k) for k in o.__dataclass_fields__}
    return str(o)


def _selftest() -> None:
    import tempfile

    import numpy as np

    r = Recent(keep_s=0.2)
    r.add("frame", x=1)
    time.sleep(0.25)
    r.add("frame", x=2)
    r.add("track", kind="ok", ex=np.float32(0.5), cmd=(np.float64(0.25), 0.0))
    assert [x.get("x") for x in r.last()] == [2, None], r.last()   # older than keep_s pruned
    with tempfile.TemporaryDirectory() as tmp:
        m = Marks(Path(tmp) / "marks")
        n1, d1 = m.write({"state": "locked", "internal": {"box": np.array([1, 2, 3, 4])}}, r.last(),
                         b"\xff\xd8annotated", b"\xff\xd8raw", via="Y")
        n2, d2 = m.write({"state": "idle"}, [], b"\xff\xd8a", None, via="page")
        assert (n1, n2) == (1, 2) and d1 != d2 and d1.name.endswith("-1") and d2.name.endswith("-2")
        s = json.loads((d1 / "state.json").read_text())
        assert s["mark"] == 1 and s["via"] == "Y" and s["state"] == "locked" and s["internal"]["box"] == [1, 2, 3, 4]
        lines = [json.loads(x) for x in (d1 / "recent.jsonl").read_text().splitlines()]
        assert lines[1] == {"t": lines[1]["t"], "k": "track", "kind": "ok", "ex": 0.5, "cmd": [0.25, 0.0]}, lines
        assert (d1 / "frame.jpg").read_bytes() == b"\xff\xd8annotated" and (d1 / "raw.jpg").read_bytes() == b"\xff\xd8raw"
        assert not (d2 / "raw.jpg").exists() and (d2 / "recent.jsonl").read_text() == ""
    print("ring buffer + mark dir ok")
    print("ALL OK")


if __name__ == "__main__":
    _selftest()
