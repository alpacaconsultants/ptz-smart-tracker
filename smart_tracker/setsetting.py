"""Set one key of settings.json, atomically, printing only that key's old and new value.

    .venv/bin/python -m smart_tracker.setsetting KEY VALUE [--file PATH]

For changing a setting while Smart Tracker runs (the tracking loop reads some of them again within a second:
followVersion, followSmooth, followDeadZonePan, followDeadZoneTilt, followSpeedDeadZonePan, followSpeedDeadZoneTilt,
lockCatchScale, lockLookFor, lockMinConf, lockOutlineFallback, stickyZoomOn,
stickyZoomMarginPct, maxPictureRate; zoomOutOn at the next lock; lockModel and lockPictureSize at the next start:
./smart-tracker lock-model and the page's Settings are better, they reload the lock), without anyone reading or printing the
whole file. VALUE is read as JSON when it parses (0.03, true, "classic") and as a
plain string otherwise (classic). Only the keys Smart Tracker knows (smart_tracker/stick.py DEFAULT_SETTINGS) with a value of
their type are written: anything else would be ignored by load_settings, so it is refused (exit 1) instead. The
other keys in the file stay as they are; the file is replaced in one rename (a reader sees the old file or the new
one, never half of one). Exit 0 on success, 1 refused, 2 usage. The follow's picture delay (followDelayS)
is the camera's, not a setting: refused, with the command that sets it instead.
The stick's one max speed for both axes (stickMaxDps) is per axis now: refused, naming stickMaxPanDps and
stickMaxTiltDps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from . import lockmodel
from .stick import CAMERA_DELAY_KEYS, DEFAULT_SETTINGS, MAX_VALUE, OLD_STICK_MAX_KEY, SETTINGS_PATH, STICK_MAX_KEYS, _ok

CHOICES = {"followVersion": ("classic", "v3plain"),
           "lockModel": ("heavy", "light")}  # string settings with a fixed set of values


def parse_value(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def set_key(path: Path, key: str, value) -> tuple[object, object]:
    """-> (old value, or None when the key was not in the file; new value). Raises ValueError when refused."""
    if key in CAMERA_DELAY_KEYS:
        raise ValueError(f"{key} is no longer a setting: each camera has its own, set it with "
                         f"./smart-tracker camera set NAME {key} VALUE")
    if key == OLD_STICK_MAX_KEY:
        raise ValueError(f"{key} is no longer a setting: the stick's max speed is per axis, set "
                         f"{' and '.join(k for _, k in STICK_MAX_KEYS)} instead")
    if key not in DEFAULT_SETTINGS:
        raise ValueError(f"{key} is not a Smart Tracker setting")
    if not _ok(DEFAULT_SETTINGS[key], value):
        raise ValueError(f"{key} takes a {type(DEFAULT_SETTINGS[key]).__name__}"
                         + (" of 0 or more" if isinstance(DEFAULT_SETTINGS[key], float) else "")
                         + f", not {json.dumps(value)}")
    if key in MAX_VALUE and value > MAX_VALUE[key]:
        raise ValueError(f"{key} is a number from 0 to {MAX_VALUE[key]:g}, not {json.dumps(value)}")
    if key in CHOICES and value not in CHOICES[key]:
        raise ValueError(f"{key} is one of {', '.join(CHOICES[key])}, not {json.dumps(value)}")
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        data = {}
    except ValueError as e:
        raise ValueError(f"{path.name} is not valid JSON, not changed ({e.msg})") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} is not a JSON object, not changed")
    if key == "lockPictureSize" and value:
        model = data.get("lockModel", DEFAULT_SETTINGS["lockModel"])
        if value not in lockmodel.sizes(model):
            raise ValueError(f"{key} is {' or '.join(map(str, lockmodel.sizes(model)))} for the {model} lock on this Mac "
                             f"(0 = its default), not {value}")
    old = data.get(key)
    data[key] = value
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(data, indent=2) + "\n")
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return old, value


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m smart_tracker.setsetting", description=__doc__.split("\n\n")[0],
                                 epilog="example: python -m smart_tracker.setsetting followVersion classic")
    ap.add_argument("key")
    ap.add_argument("value")
    ap.add_argument("--file", type=Path, default=SETTINGS_PATH, help="settings file (default: Smart Tracker's)")
    a = ap.parse_args(argv)
    try:
        old, new = set_key(a.file, a.key, parse_value(a.value))
    except (ValueError, OSError) as e:
        print(f"not set: {e}", file=sys.stderr)
        return 1
    print(f"{a.key}: {json.dumps(old) if old is not None else '(not set: default ' + json.dumps(DEFAULT_SETTINGS[a.key]) + ')'}"
          f" -> {json.dumps(new)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
