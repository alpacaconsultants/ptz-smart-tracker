"""Stream-URL input test (no hardware): python -m smart_tracker.streamtest [URL]

Without URL: against the sim relay (smart_tracker/simrelay.py) on port 8094: fps, a relay that sends
every frame 3 times (the duplicates must be dropped), and recovery when the relay restarts.
With URL (e.g. http://127.0.0.1:8081/, the Panasonic relay): read it for 10 s and report fps,
frame size and duplicates dropped (GET only)."""

from __future__ import annotations

import sys
import time

from . import simrelay
from .streamcam import StreamCamera, probe


def watch(cam: StreamCamera, secs: float) -> tuple[float, int]:
    n0, d0, t0 = cam.decoded, cam.dups, time.time()
    time.sleep(secs)
    return (cam.decoded - n0) / (time.time() - t0), cam.dups - d0


def live(url: str) -> None:
    print("probe:", probe(url, secs=3.0))
    logs: list[str] = []
    cam = StreamCamera(url, log=lambda m: (logs.append(m), print("  log:", m)))
    cam.start()
    time.sleep(2.0)
    fps, dups = watch(cam, 10.0)
    print(f"{url}: {fps:.1f} new frames/s, {dups} duplicates dropped in 10 s, source {cam.src_size}, "
          f"working {cam.w}x{cam.h}, connected {cam.connected}, error {cam.error}")
    cam.close()


def main() -> None:
    if len(sys.argv) > 1:
        return live(sys.argv[1])
    r, head, sz, scam = simrelay.make(port=8094, dup=3, start_pan_off=0.0)  # the moving dot in view: every frame differs
    print("probe:", probe(r.url))
    logs: list[str] = []
    cam = StreamCamera(r.url, log=logs.append)
    cam.start()
    time.sleep(1.0)
    fps, dups = watch(cam, 5.0)
    print(f"relay sending each frame 3x: {fps:.1f} new frames/s kept, {dups} duplicates dropped in 5 s "
          f"(relay sent {r.served} parts), size {cam.src_size}")
    assert 27 <= fps <= 32 and dups >= 2 * 5 * 27, (fps, dups)
    r.close()
    t_down = time.time()
    time.sleep(3.0)
    assert not cam.connected and any("stream lost" in m for m in logs), logs
    r2 = simrelay.SimRelay(scam, sz, port=8094).start()
    t_up = time.time()
    while not cam.connected and time.time() - t_up < 5:
        time.sleep(0.02)
    back = time.time() - t_up
    fps2, _ = watch(cam, 3.0)
    print(f"relay stopped 3.0 s, restarted: frames back {back:.2f} s after the restart, {fps2:.1f} fps; log: {logs}")
    assert cam.connected and back < 1.6 and fps2 > 27
    cam.close()
    r2.close()
    scam.close()
    print("ALL OK")


if __name__ == "__main__":
    main()
