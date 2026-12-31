"""Calibration in the simulator (no hardware): does it recover the sim's true picture scale, the camera's direction
and the picture delay, and refuse a scene it cannot measure?

    .venv/bin/python -m smart_tracker.tests calibtest       (~5 min)
    .venv/bin/python -m smart_tracker.calibtest [case ...]   (some cases, by a word of their names)

The sim camera here is a true pinhole turning about its centre (SimScene.render_pinhole) in a finely textured room,
so the rotation model's f is exactly the sim's; the head is the simulator's live head (smart_tracker/sim.py: the
edelkrone's measured dynamics, readings while it moves, the picture LIVE_PICTURE_S behind it per axis).

Cases: the camera upright at 1x; upside down and mirrored left-right (the sim's pictures turned: the direction must
be the mount's); Smart Tracker controlling the zoom from 3.4x (it zooms out to 1x first); a blank scene, which must
be refused as "too little detail" before the head moves at all, with nothing passed. Every accepted case must pass
all three results (direction, scale, delay: `Result.passed`) with f within TOL of the truth and the picture delay
(the shift the follow uses) within SHIFT_TOL_S of the sim's (between its pan and its tilt delay: one number is fitted
to both axes' moves). Exit 1 if a case misses.
"""

from __future__ import annotations

import math
import sys
import time

from .calibrate import SETTLE_S, Calibrator
from .sim import KX, KY, LIVE_PICTURE_S, SimCamera, SimHead, SimScene, SimZoom
from .zoom import ZoomControl

TOL = 0.03          # f within 3 % of the truth (picked with the first version, 2026-11-24)
SHIFT_TOL_S = 0.07  # the picture delay within 0.07 s of the truth (picked 2026-12-01, with the shift)


def case(name: str, x0: float = 1.0, controlled: bool = False, blank: bool = False,
         mount: tuple[bool, bool] = (False, False), expect: str | None = None) -> dict:
    head = SimHead()
    head.off = [10.0, 0.0]  # sweeps go left: the pinhole room stays in front of the camera
    sz = SimZoom(x0=x0, max_x=10.0)
    cam = SimCamera(SimScene(seed=3, still=True, blank=blank, texture=True), head, zoom=sz, pinhole=True)
    cam.flip = mount  # stands in for the mount: the calibration sees the pictures turned this way
    cam.start()
    zc = None
    if controlled:
        zc = ZoomControl(sz, sz.name, "sim", log=lambda m: None)
        zc.start()
    time.sleep(0.5)
    lines = []
    cal = Calibrator(cam, head, zoom=zc, log=lambda m: lines.append(m), fixed_x=None if controlled else x0,
                     settle_s=SETTLE_S)
    steps = []
    res = cal.run(on_step=lambda s: steps.append(s))
    cam.close()
    if zc:
        zc.close()
    x_true = sz.x_true()
    true = (KX * 180 / math.pi * x_true, KY * 180 / math.pi * x_true)
    out = {"case": name, "ok": res.ok, "reason": res.reason, "detail": res.detail, "expect": expect, "mount": list(mount),
           "secs": round(res.secs, 1), "head_calls": head.calls, "frame": list(res.frame), "size": [cam.w, cam.h],
           "x_at": round(res.at_x, 3), "x_true": round(x_true, 3), "true_f": [round(v, 1) for v in true],
           "shift_s": res.picture_shift_s and round(res.picture_shift_s, 3), "true_shift_s": list(LIVE_PICTURE_S),
           "passed": res.passed(), "direction": list(res.orient.flip) if res.orient and res.orient.ok else None,
           "orientation": res.orient.msg.split(" [")[0] if res.orient else None,
           "steps": [f"{'ok' if s.ok else '?'} {s.what.rstrip('…')}: {s.result}" for s in steps],
           "log": [m for m in lines if m.startswith(("calibration: detail", "calibration: sweep", "calibration: delay",
                                                     "calibration: f_x", "calibration: took", "calibration: test move",
                                                     "calibration: WARNING"))]}
    if res.ok:
        got = (res.f_px[0] / res.at_x * x_true, res.f_px[1] / res.at_x * x_true)
        out["f"] = [round(v, 1) for v in res.f_px]
        out["err_pct"] = [round(100 * (g / t - 1), 2) for g, t in zip(got, true)]
    return out


def bad(r: dict) -> list[str]:
    if r["expect"] == "detail":
        why = [] if (not r["ok"] and r["detail"] and "detail" in r["reason"]) else ["not refused as too little detail"]
        if r["head_calls"]:
            why.append(f"the head moved ({r['head_calls']} commands)")
        if any(r["passed"].values()):
            why.append(f"results {r['passed']}: something passed on a blank scene")
        return why
    if not r["ok"]:
        return [f"rejected: {r['reason']}"]
    why = []
    if r["passed"] != {"direction": True, "scale": True, "delay": True}:
        why.append(f"results {r['passed']}, expected all three passed")
    if max(abs(e) for e in r["err_pct"]) > TOL * 100:
        why.append(f"f off by {r['err_pct']} %")
    lo, hi = min(r["true_shift_s"]), max(r["true_shift_s"])
    if r["shift_s"] is None or not lo - SHIFT_TOL_S <= r["shift_s"] <= hi + SHIFT_TOL_S:
        why.append(f"picture delay {r['shift_s']} s, the sim's {lo}-{hi} s")
    if r["frame"] != r["size"]:
        why.append(f"measured for a {r['frame'][0]} x {r['frame'][1]} picture, the pictures are {r['size'][0]} x {r['size'][1]}")
    if r["direction"] != r["mount"]:
        why.append(f"direction {r['direction']} ({r['orientation']}), the mount is {r['mount']}")
    return why


CASES = [
    dict(name="upright, fixed zoom 1x"),
    dict(name="camera upside down (pictures turned 180 deg)", mount=(True, True)),
    dict(name="camera mirrored left-right", mount=(True, False)),
    dict(name="controlled zoom from 3.4x (zooms out first)", x0=3.4, controlled=True),
    dict(name="blank scene (must refuse: too little detail, no motion)", blank=True, expect="detail"),
]


def main() -> None:
    cases = CASES
    if len(sys.argv) > 1:
        cases = [c for c in cases if any(a in c["name"] for a in sys.argv[1:])]
    fails = 0
    for c in cases:
        r = case(**c)
        for s in r.pop("steps"):
            print("    " + s)
        for m in r.pop("log"):
            print("      " + m)
        why = bad(r)
        print(("  FAIL " if why else "  ok   ") + str(r) + (f"  <- {'; '.join(why)}" if why else ""), flush=True)
        fails += bool(why)
    print("ALL OK" if not fails else f"{fails} case(s) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
