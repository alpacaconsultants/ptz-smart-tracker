"""All the tests, one after another, on the simulator (no hardware, no browser, no OpenAI key used).

    .venv/bin/python -m smart_tracker.tests [SUITE ...]      (all: about 15 minutes)

Prints one line per suite (ok / FAIL and its seconds) and exits 1 if any failed. Each suite runs in its own scratch
folder with its own settings and saved file (smart_tracker/testrun.py), its output in SUITE.log there; the last line
checks that the folder's settings.json and smart-tracker.json are as they were before.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from smart_tracker.testrun import ROOT, command, env_for

# (name, module, what it checks), fastest first
SUITES = [
    ("stick", "smart_tracker.stick", "the controller's stick: shaping, invert Y, the max speeds, the deadman"),
    ("lockon", "smart_tracker.lockon", "which boxes become a lockable track (lockMinConf), which words are looked for as faces"),
    ("optics", "smart_tracker.optics", "picture position <-> angle conversion"),
    ("follow", "smart_tracker.follow", "the classic follow's estimator: edges, coast, rewind"),
    ("follow3", "smart_tracker.follow3", "v3plain's head angle and closed loop"),
    ("headtest", "smart_tracker.headtest", "the head interface: simulated heads, the head driver loader"),
    ("calibroomtest", "smart_tracker.calibroomtest", "the calibration's room to move: the check, the move, the way back"),
    ("edelkronetest", "smart_tracker.edelkronetest", "the edelkrone driver on a fake SDK"),
    ("zoomtest", "smart_tracker.zoomtest", "zoom plugins: loading, the zoom thread, the check command"),
    ("streamtest", "smart_tracker.streamtest", "the stream input: pictures, repeats dropped, reconnect"),
    ("commandtest", "smart_tracker.commandtest", "every command carried out on the simulator (no OpenAI)"),
    ("safezonepredict", "smart_tracker.safezonepredict", "the safe zone's stopping point on a modelled edelkrone"),
    ("safezonetest", "smart_tracker.safezonetest", "Stop and the safe zone, for every motion source"),
    ("calibtest", "smart_tracker.calibtest", "calibration: scale, direction and picture delay recovered"),
    ("enginetest", "smart_tracker.enginetest", "the first-time setup through the API to a lock, then a restart"),
    ("clitest", "smart_tracker.clitest", "every ./smart-tracker command once"),
]
TIMEOUT_S = 1200  # a suite still running after this is stopped and counts as failed (a hang, not a slow pass)
WATCHED = ("settings.json", "smart-tracker.json")  # the folder's own files no suite may touch


def _sums() -> dict:
    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() if (ROOT / n).exists() else None for n in WATCHED}


def _env(scratch: Path) -> dict:
    """The caller's environment without Smart Tracker's settings, an OpenAI key or a head link, with this folder's
    code first and the scratch files (smart_tracker/testrun.py)."""
    drop = ("SMART_TRACKER", "SIM_RELAY_URL", "OPENAI_API_KEY", "EDELKRONE_TRANSPORT", "SPIKE_SIM_HEAD")
    e = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    e["PYTHONPATH"] = str(ROOT)
    e["PYTHONUNBUFFERED"] = "1"
    return env_for(scratch, e)


def main() -> None:
    only = sys.argv[1:]
    unknown = [n for n in only if n not in {s[0] for s in SUITES}]
    if unknown:
        sys.exit(f"unknown suite {', '.join(unknown)}; the suites: {', '.join(s[0] for s in SUITES)}")
    out = Path(tempfile.mkdtemp(prefix="smart-tracker-tests-"))
    print(f"logs in {out}", flush=True)
    before, failed, t_all = _sums(), [], time.time()
    for name, module, what in SUITES:
        if only and name not in only:
            continue
        scratch = out / name
        scratch.mkdir()
        t0 = time.time()
        with open(out / f"{name}.log", "w") as log:
            try:
                code = subprocess.run(command(module), cwd=scratch, env=_env(scratch), stdout=log,
                                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=TIMEOUT_S).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        ok = code == 0
        failed += [] if ok else [name]
        print(f"{'ok  ' if ok else 'FAIL'} {name:16s} {time.time() - t0:5.0f} s   {what}"
              + ("" if ok else f"  (exit {code}; {out / name}.log)"), flush=True)
    same = _sums() == before
    print(f"{'ok  ' if same else 'FAIL'} {'isolation':16s}         the folder's {' and '.join(WATCHED)} untouched")
    failed += [] if same else ["isolation"]
    print(f"{'ALL OK' if not failed else 'FAILED: ' + ', '.join(failed)} ({time.time() - t_all:.0f} s)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
