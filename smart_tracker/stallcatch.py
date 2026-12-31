"""A stall catcher for a loop: every thread's stack, written down only when one step overruns.

    python -m smart_tracker.stallcatch          (self-test, ~2 s, no hardware)

Why (ANALYSIS-2.md 5b, 2026-12-03 06:10:02): the tracking loop stopped for 1.28 s while frames kept coming,
so the head's watchdog stopped it, and nothing said why. The loop arms this at the start of each step and
disarms it at the end:

    stall = StallCatcher("track")
    while ...:
        stall.done()                  # the step before is over
        frame = wait_for_the_next()
        stall.arm()                   # a step starts
        ...

Method: the standard library's faulthandler.dump_traceback_later(STALL_S) (the Python docs, "faulthandler:
Dumping the tracebacks after a timeout"): a watchdog thread in C writes every thread's stack to a file STALL_S
after the arm unless it is cancelled first. It writes without the GIL and without any Python lock, so it also
catches a stall that holds the GIL or a lock. Arm + cancel cost about 30 us (measured on this Mac), nothing
is written when steps finish in time, and nothing here ever raises (a failure disables the catcher).

The stacks go to logs/stalls.log (appended, one file for all runs); after the overrunning step one line under
them says which loop, when and how long, and one line in the app log points there:

    [stall] track step at 06:10:02.050 took 1.28 s: every thread's stack in logs/stalls.log

faulthandler has ONE such timer per process: two loops armed at the same time would cancel each other (only
the tracking loop uses it today).
"""

from __future__ import annotations

import faulthandler
import os
import time

STALL_S = 0.3   # a step longer than this is a stall (the head's watchdog stops it after 0.5 s without a command)
STALL_FILE = os.path.join("logs", "stalls.log")

_file = None  # the open stalls.log, shared by every catcher (faulthandler needs a real file descriptor)


def _open():
    global _file
    if _file is None:
        os.makedirs(os.path.dirname(STALL_FILE) or ".", exist_ok=True)
        _file = open(STALL_FILE, "a", buffering=1)
    return _file


class StallCatcher:
    def __init__(self, name: str, stall_s: float = STALL_S, log=None):
        """name: the loop's name in the lines; log: where the pointer line goes (default print: the app log)."""
        self.name, self.stall_s = name, stall_s
        self.log = log or (lambda m: print(m, flush=True))
        self.t0: float | None = None
        self.caught = 0
        self.off = False
        try:
            self.f = _open()
        except Exception:  # noqa: BLE001 - never raises: no catcher then
            self.off = True

    def arm(self) -> None:
        """A step starts: the stacks are written if done() does not follow within stall_s."""
        if self.off:
            return
        try:
            faulthandler.dump_traceback_later(self.stall_s, repeat=False, file=self.f, exit=False)
            self.t0 = time.time()
        except Exception:  # noqa: BLE001
            self.off = True

    def done(self) -> None:
        """The step is over: cancel; after an overrun, the line under the stacks and the pointer line."""
        if self.t0 is None:
            return
        t0, self.t0 = self.t0, None
        try:
            faulthandler.cancel_dump_traceback_later()
            took = time.time() - t0
            if took <= self.stall_s:
                return
            self.caught += 1
            at = time.strftime("%H:%M:%S", time.localtime(t0)) + f".{int(t0 % 1 * 1000):03d}"
            self.f.write(f"^ [stall] {self.name} step at {at} took {took:.2f} s (stacks written "
                         f"{self.stall_s:g} s into it)\n\n")
            self.f.flush()
            self.log(f"[stall] {self.name} step at {at} took {took:.2f} s: every thread's stack in {STALL_FILE}")
        except Exception:  # noqa: BLE001
            self.off = True


# -- self-test ---------------------------------------------------------------------------------------
def _selftest() -> None:
    import tempfile
    import threading
    global STALL_FILE, _file
    d = tempfile.mkdtemp(prefix="stallcatch-")
    STALL_FILE, _file = os.path.join(d, "logs", "stalls.log"), None
    lines: list[str] = []
    fails: list[str] = []
    s = StallCatcher("test", log=lines.append)

    t = time.perf_counter()  # 1. normal steps: nothing written, cheap
    for _ in range(500):
        s.arm()
        s.done()
    us = (time.perf_counter() - t) / 500 * 1e6
    time.sleep(0.4)
    if os.path.getsize(STALL_FILE) or lines:
        fails.append("normal steps wrote something")
    print(f"ok   normal steps: nothing written, arm + done {us:.0f} us a step" if not fails else "FAIL normal steps")

    gate = threading.Event()  # 2. a step blocked on a lock another thread holds: both stacks are in the file

    def holder():
        gate.wait(2.0)

    th = threading.Thread(target=holder, name="holder", daemon=True)
    th.start()
    s.arm()
    time.sleep(0.5)  # the "stall"
    s.done()
    gate.set()
    txt = open(STALL_FILE).read()
    ok = ("_selftest" in txt and "holder" in txt and "[stall] test step at" in txt and "took 0.5" in txt
          and len(lines) == 1 and STALL_FILE in lines[0])
    if not ok or s.caught != 1:
        fails.append("the stall was not written down")
    print("ok   a 0.5 s step: every thread's stack (this one and the other) + the line under them + one log line"
          if ok else "FAIL stall dump")
    print("     " + lines[0] if lines else "")

    s2 = StallCatcher("x")  # 3. never raises: done() without arm, a broken file
    s2.done()
    s2.f = open(os.path.join(d, "closed.log"), "a")
    s2.f.close()  # a file that can no longer be written
    s2.arm()
    s2.done()
    print("ok   never raises (done without arm, a broken file: the catcher turns itself off)" if s2.off
          else "FAIL never raises")
    if not s2.off:
        fails.append("broken file did not turn the catcher off")
    print("ALL OK" if not fails else "FAILED: " + "; ".join(fails))
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    _selftest()
