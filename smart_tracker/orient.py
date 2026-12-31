"""The camera's direction: does its picture move the way the tracking loop assumes?

The loop assumes "camera turns RIGHT -> scene moves LEFT in the image" and
"camera turns UP -> scene moves DOWN". A phone mounted upside down (180 deg)
or seen through a mirrored stream inverts one or both, and the closed loop
then drives the object OUT of the frame and sweeps forever (2026-11-19 20:32:
"centre the lamp" swept 2 1/4 min with the phone upside down).

The calibration (smart_tracker/calibrate.py) measures it from its own moves: `classify`
takes the picture's shift on the first pan step and the first tilt step, then

- pan moves the image mostly vertically (or tilt horizontally): the camera is
  mounted sideways (not ok);
- a shift too small / ambiguous (featureless view, head did not move): can't
  tell (not ok);
- otherwise each axis sign is right or inverted: inverted pan = mirror the
  frame left-right, inverted tilt = flip it top-bottom, both = upside down.

The engine (smart_tracker/engine.py) saves the answer with the camera's calibration as
its direction and applies that flip to every frame (FrameSource.flip), so the
detector, the overlay and the loop all see the corrected image. Nothing here
moves the head.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MIN_SHIFT_PX = 6.0         # on the moved axis (640x360 frame, ~9 px/deg)
DOMINANCE = 2.0            # moved axis must beat the other axis by this


@dataclass
class OrientResult:
    ok: bool
    flip: tuple[bool, bool]  # (mirror left-right, flip top-bottom) to apply
    msg: str
    pan_shift: tuple[float, float] = (0.0, 0.0)
    tilt_shift: tuple[float, float] = (0.0, 0.0)


def _gray(f: np.ndarray) -> np.ndarray:
    g = np.float32(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return g


def image_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """(dx, dy, response): how far the scene CONTENT moved from a to b, px."""
    ga, gb = _gray(a), _gray(b)
    win = cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ga, gb, win)
    return dx, dy, resp


def flip_name(flip: tuple[bool, bool]) -> str:
    """The direction in words (what smart-tracker.json saves as the direction's "name")."""
    return {(False, False): "normal", (True, False): "mirrored left-right",
            (False, True): "flipped top-bottom", (True, True): "upside down"}[tuple(flip)]


def classify(pan_shift: tuple[float, float], pan_dir: int,
             tilt_shift: tuple[float, float], tilt_dir: int) -> OrientResult:
    """pan_dir/tilt_dir: +1 = the move turned the camera right / up.
    Expected (correct mount): pan right -> dx < 0, tilt up -> dy > 0."""
    (pdx, pdy), (tdx, tdy) = pan_shift, tilt_shift
    if abs(pdy) > DOMINANCE * max(abs(pdx), 1.0) and abs(pdy) >= MIN_SHIFT_PX \
            or abs(tdx) > DOMINANCE * max(abs(tdy), 1.0) and abs(tdx) >= MIN_SHIFT_PX:
        return OrientResult(False, (False, False),
                            f"camera looks mounted SIDEWAYS: pan move shifted the image ({pdx:+.0f},{pdy:+.0f}) px, "
                            f"tilt move ({tdx:+.0f},{tdy:+.0f}) px",
                            pan_shift, tilt_shift)
    bad = []
    if abs(pdx) < MIN_SHIFT_PX or abs(pdx) < DOMINANCE * abs(pdy):
        bad.append(f"pan move shift ({pdx:+.1f},{pdy:+.1f}) px")
    if abs(tdy) < MIN_SHIFT_PX or abs(tdy) < DOMINANCE * abs(tdx):
        bad.append(f"tilt move shift ({tdx:+.1f},{tdy:+.1f}) px")
    if bad:
        return OrientResult(False, (False, False),
                            "orientation UNKNOWN: " + ", ".join(bad) + " too small/ambiguous (featureless view? "
                            "head did not move?)",
                            pan_shift, tilt_shift)
    mirror = (pdx * pan_dir) > 0    # correct: camera right -> content left (dx < 0)
    vflip = (tdy * tilt_dir) < 0    # correct: camera up -> content down (dy > 0)
    flip = (mirror, vflip)
    msg = ("orientation OK (camera right -> image left, camera up -> image down)" if flip == (False, False)
           else f"orientation INVERTED: '{flip_name(flip)}'")
    return OrientResult(True, flip, msg + f" [pan move ({pdx:+.0f},{pdy:+.0f}) px, tilt move ({tdx:+.0f},{tdy:+.0f}) px]",
                        pan_shift, tilt_shift)
