"""Frame statistics shared by the video inputs.

What the numbers mean (GET /state `camera`, the page's camera line):

- `fps`: frames decoded on the laptop per second (last 10 s).
- `age_ms` (phone only): phone CAPTURE -> detection on the laptop. Capture time
  is the frame's RTP timestamp mapped to the phone's wall clock with the RTCP
  sender report (lip-sync method), then to the laptop clock with a ping over
  the data channel (offset from the lowest-RTT ping, error <= RTT/2). Excludes
  only what happens in the phone before the browser timestamps the frame.
- `transport_ms` (phone only): phone capture -> decoded on the laptop
  (encode + Wi-Fi + jitter buffer + decode).
- `queue_ms`: decoded on the laptop -> picked up by the vision loop and
  detected. For an input whose pictures carry no capture time this is the
  only latency we can see (its `age_ms` is null, not zero).
- `missing` (phone only): frames that never reached the decoder, from gaps in
  the RTP timestamps (> 1.5 frame intervals; the phone's camera/encoder
  skipped them, or the network lost them for good).
- `late`: gaps between decoded frames on the laptop longer than 2 nominal
  frame intervals (missing frames OR arrival jitter: frames that came late and
  then in a burst). `late_ms_lost` = the time those gaps lasted beyond one
  interval. Without capture times this is the only drop signal.
- `skipped`: frames decoded but never processed because a newer one arrived
  first (the vision loop keeps only the newest frame).
"""

from __future__ import annotations

import threading
import time
from collections import deque


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(p * len(s)))], 1)


class FrameStats:
    WINDOW_S = 10.0

    def __init__(self, source: str, nominal_fps: float = 30.0):
        self.source = source
        self.nominal = 1.0 / nominal_fps
        self._lock = threading.Lock()
        self._frames: dict[int, tuple[float, float | None]] = {}  # seq -> (decoded t, capture t on laptop clock)
        self._arrivals: deque[float] = deque()
        self._used: deque[tuple[float, float | None, float, float | None]] = deque()  # (t, age, queue, transport)
        self._late: deque[tuple[float, float]] = deque()  # (t, lost s)
        self._skipped: deque[tuple[float, int]] = deque()
        self._missing: deque[tuple[float, int]] = deque()
        self._last_src: float | None = None
        self._last_arrival: float | None = None
        self._last_used_seq = 0
        self.total = {"frames": 0, "late": 0, "skipped": 0, "missing": 0}

    def reset_gap(self) -> None:
        """A new stream started: don't count the pause before it as a late frame."""
        with self._lock:
            self._last_arrival = None
            self._last_src = None

    def on_frame(self, seq: int, decoded_t: float, capture_t: float | None = None,
                 src_t: float | None = None) -> None:
        with self._lock:
            if src_t is not None:
                if self._last_src is not None:
                    n = int(round((src_t - self._last_src) / self.nominal)) - 1
                    if (src_t - self._last_src) > 1.5 * self.nominal and n > 0:
                        self._missing.append((decoded_t, n))
                        self.total["missing"] += n
                self._last_src = src_t
            self._frames[seq] = (decoded_t, capture_t)
            if len(self._frames) > 300:
                for k in sorted(self._frames)[:100]:
                    del self._frames[k]
            self._arrivals.append(decoded_t)
            self.total["frames"] += 1
            if self._last_arrival is not None:
                gap = decoded_t - self._last_arrival
                if gap > 2 * self.nominal:
                    self._late.append((decoded_t, gap - self.nominal))
                    self.total["late"] += 1
            self._last_arrival = decoded_t
            self._trim(decoded_t)

    def on_used(self, seq: int, t: float) -> None:
        """The vision loop finished with frame `seq` at time `t`."""
        with self._lock:
            f = self._frames.get(seq)
            if self._last_used_seq and seq > self._last_used_seq + 1:
                n = seq - self._last_used_seq - 1
                self._skipped.append((t, n))
                self.total["skipped"] += n
            self._last_used_seq = seq
            if f is None:
                return
            dec, cap = f
            self._used.append((t, (t - cap) * 1000 if cap else None, (t - dec) * 1000,
                               (dec - cap) * 1000 if cap else None))
            self._trim(t)

    def _trim(self, now: float) -> None:
        lo = now - self.WINDOW_S
        for d in (self._arrivals,):
            while d and d[0] < lo:
                d.popleft()
        for d in (self._used, self._late, self._skipped, self._missing):
            while d and d[0][0] < lo:
                d.popleft()

    def view(self) -> dict:
        now = time.time()
        with self._lock:
            self._trim(now)
            span = min(self.WINDOW_S, now - self._arrivals[0]) if self._arrivals else 0
            ages = [u[1] for u in self._used if u[1] is not None]
            queue = [u[2] for u in self._used]
            trans = [u[3] for u in self._used if u[3] is not None]
            return {
                "source": self.source,
                "fps": round(len(self._arrivals) / span, 1) if span > 0.5 else 0.0,
                "age_ms": {"p50": _pct(ages, 0.5), "p90": _pct(ages, 0.9)},
                "transport_ms": {"p50": _pct(trans, 0.5), "p90": _pct(trans, 0.9)},
                "queue_ms": {"p50": _pct(queue, 0.5), "p90": _pct(queue, 0.9)},
                "late": len(self._late),
                "late_ms_lost": int(sum(x[1] for x in self._late) * 1000),
                "skipped": sum(x[1] for x in self._skipped),
                "missing": sum(x[1] for x in self._missing) if self.source == "web" else None,
                "window_s": self.WINDOW_S,
                "total": dict(self.total),
                "last_frame_age_ms": int((now - self._last_arrival) * 1000) if self._last_arrival else None,
            }
