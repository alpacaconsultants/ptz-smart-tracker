"""Smart Tracker's engine: the setup logic and what is open right now (UI-OVERHAUL-PLAN.md 4.2).

No terminal and no HTML in here. The pieces that do the work (input checks, capture device
listing, zoom plugin listing and connecting, name suggestion and validation, the head lookup, the
calibration run, the saved file), what is open now (World, W), and the Engine: the one object in
the server process that owns setup (the tasks: first run, add a camera, a camera new on this head,
change / remove the safe zone, calibrate again; switch, rename, delete; one task at a time), the
camera in use and the tracking controller on it, Stop and the safe zone (smart_tracker/safezone.py).
GET /state is Engine.state(); POST /setup/<action> runs Engine.ACTIONS; run_program() starts it
all (./smart-tracker start, smart_tracker/smart_tracker.py; or python -m smart_tracker.engine for tests).
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path

from . import ai
from . import heads as heads_mod
from . import optics as optics_mod
from . import zoom as zoom_mod
from .head import HeadDriver, HeadNotFound
from .safezone import pan_span
from .stick import CAMERA_DELAY_KEYS

HERE = Path(__file__).resolve().parent.parent  # the project folder
STATE_FILE = Path(os.environ.get("SMART_TRACKER_CONFIG") or HERE / "smart-tracker.json")
CMD = "smart-tracker"
SIM = os.environ.get("SMART_TRACKER_SIM") == "1"
SIM_PORT = int(os.environ.get("SMART_TRACKER_SIM_PORT", "8091"))
if SIM and not os.environ.get("SMART_TRACKER_PLUGINS"):
    os.environ["SMART_TRACKER_PLUGINS"] = str(Path(__file__).resolve().parent / "testdata" / "zoom_plugins")
if SIM:
    os.environ.setdefault("SIM_RELAY_URL", f"http://127.0.0.1:{SIM_PORT}")
PAGE_PORT = int(os.environ.get("SMART_TRACKER_PORT", "8765"))
PAGE_URL = f"http://127.0.0.1:{PAGE_PORT}"
# EXPERIMENT (2026-11-25; dev only, no user wording): how the calibration chooses when to take
# the rest picture after a stop: "pause" (a set pause, the plan's default) or "still" (until the
# picture has stopped moving). See smart_tracker/calibrate.py STILL_RUN.
CAL_SETTLE = os.environ.get("SMART_TRACKER_CAL_SETTLE", "pause")
DEFAULT_HEAD = heads_mod.DEFAULT  # the head when smart-tracker.json and --head name none
DEFAULT_STREAM_URL = f"http://127.0.0.1:{SIM_PORT}/" if SIM else "http://127.0.0.1:8081/"
PLUGIN_FOLDER = "smart_tracker/zoom_plugins/"
PHONE_WAIT_S = 30.0
HEAD_POSE_WAIT_S = 4.0


# ---- log file (everything the screen doesn't show) ---------------------------------

class _Log:
    def __init__(self):
        self.f = None

    def open(self) -> None:
        (HERE / "logs").mkdir(exist_ok=True)
        self.path = HERE / "logs" / time.strftime("smart-tracker-%Y%m%d-%H%M%S.log")
        self.f = open(self.path, "a", buffering=1)

    def __call__(self, msg: str) -> None:
        if self.f is None:
            self.open()
        self.f.write(time.strftime("%H:%M:%S ") + str(msg).rstrip("\n") + "\n")

    def write(self, s: str) -> int:  # so it can stand in for sys.stdout while running
        if self.f is None:
            self.open()
        return self.f.write(s)

    def flush(self) -> None:
        if self.f is not None:
            self.f.flush()

    def isatty(self) -> bool:
        return False


flog = _Log()


# ---- what is open right now ---------------------------------------------------------

class World:
    """The real things this run has open: the head, the video input, the zoom thread."""
    head = None
    cam = None          # FrameSource
    cam_inp: dict | None = None
    cam_desc = ""       # "640x360, 30 fps"
    zoom = None         # smart_tracker.zoom.ZoomControl
    zoom_key: str | None = None
    sim = None          # (relay, head, zoom, cam) with SMART_TRACKER_SIM
    sim_no_head = int(os.environ.get("SMART_TRACKER_SIM_NO_HEAD", "0"))
    sim_zoom_down = int(os.environ.get("SMART_TRACKER_SIM_ZOOM_DOWN", "0"))
    sim_stream_down = int(os.environ.get("SMART_TRACKER_SIM_STREAM_DOWN", "0"))
    sim_no_devices = int(os.environ.get("SMART_TRACKER_SIM_NO_DEVICES", "0"))
    sim_device_gone = int(os.environ.get("SMART_TRACKER_SIM_DEVICE_GONE", "0"))
    sim_link_down = os.environ.get("SMART_TRACKER_SIM_LINK_DOWN") == "1"  # the sim head's radio link is down
    # a file path: while that file exists the sim head is unplugged (its driver reports lost, and it can't be
    # found until the file is gone again); a test creates and removes it
    sim_head_gone = os.environ.get("SMART_TRACKER_SIM_HEAD_GONE") or None
    head_key = DEFAULT_HEAD             # the head driver: smart-tracker.json "head", --head, "sim"
    head_saved: dict = {}               # smart-tracker.json "heads": what each driver remembered
    head_drv = None                     # the driver of the last look (opened or not): its texts
    head_why = ""                       # why the chosen driver did not load
    head_job = None                     # the background open started by preopen_head()
    head_opened_t = 0.0
    head_grace_s = 0.0                  # the driver's input_grace_s
    zoom_log = staticmethod(flog)       # where the zoom thread's lines go
    say_log = staticmethod(flog)        # where the tracking controller's lines go


W = World()


_SIM_LOCK = threading.Lock()  # the head lookup and the camera opener may both start the sim at once


def sim_world():
    with _SIM_LOCK:
        return _sim_world()


def _sim_world():
    if W.sim is None:
        from . import simrelay
        # a detailed room seen by a true pinhole camera (what the calibration expects of a real one),
        # turned right of the room's centre so the calibration's sweeps to the left stay on the room
        head = None
        up = os.environ.get("SMART_TRACKER_SIM_TILT_UP_LONG") == "1"  # up/down does not repeat (a test)
        left = os.environ.get("SMART_TRACKER_SIM_PAN_LEFT_LONG") == "1"  # sideways does not repeat (a test)
        if up or left:
            from .sim import long_reading_head
            head = long_reading_head(up=up, left=left)
            head.off = [30.0, 0.0]
        W.sim = simrelay.make(head=head, port=SIM_PORT, blank=os.environ.get("SMART_TRACKER_SIM_BLANK") == "1", x0=3.4,
                              texture=True, pinhole=True, start_pan_off=30.0)
    return W.sim


def close_cam() -> None:
    if W.cam is not None:
        try:
            W.cam.close()
        except Exception:  # noqa: BLE001
            pass
    W.cam, W.cam_inp, W.cam_desc = None, None, ""


def close_zoom() -> None:
    if W.zoom is not None:
        try:
            W.zoom.close()
        except Exception:  # noqa: BLE001
            pass
    W.zoom, W.zoom_key = None, None


# ---- state file (smart-tracker.json, UI-OVERHAUL-PLAN.md section 5) -----------------
#
#   {"version": 2, "head": "<driver>", "heads": {"<driver>": <what its remember() returned>},
#    "last_used": "<camera>",
#    "cameras": {"<camera>": {"input": {...}, "zoom": {"plugin": ...} | null,
#                             "heads": {"<driver>": {"calibration": {...} | {"default": true},
#                                                    "safe_zone": {"tilt": [lo, hi], "pan": [lo, hi],
#                                                                  "set": "<date>"} | null,
#                                                    "followDelayS": s}}}}}
#
# A camera's heads.<driver> is missing until it has been set up on that head; safe_zone null =
# no limits (skipped), calibration {"default": true} = skipped (average values). A measured
# calibration carries the camera's direction, "direction": {"flip": [mirror, flip], "name": "normal" |
# "mirrored left-right" | "flipped top-bottom" | "upside down"}; a calibration without it (skipped, or
# saved before 2026-11-27) is normal (direction_of). A calibration holds only the parts its run
# measured (CALIBRATION-RESULTS-PLAN.md): the scale (f_px, at_x, frame, f_spread_pct), the delay
# (picture_delay_s, picture_lag_s, picture_delay_spread_s, picture_shift_s: the follow's; command_delay_s [pan, tilt]: command ->
# picture per axis, a head that keeps sent() only, null = an axis not measured, used by follow v3plain; "scale": "rough" when it was taken from one
# sweep for both directions), the direction, with "measured" (date);
# each reader takes each part on its own, and `calibration_kind` says full / partly / none. An entry with
# calibration null = its safe zone step is done (saved at once), its calibration not yet. A file without
# "version": 2 is copied to smart-tracker.json.bak-<date> and a fresh one is started, keeping only
# "head" and "heads" (decision 6: old saved cameras are not converted).
#
# followDelayS (CAMERA-DELAY-PLAN.md, 2026-12-03): the follow's picture delay for this camera on this head, in s
# (classic's; v3plain's only on a head that keeps no sent commands, else it uses command_delay_s). There only when set
# (./smart-tracker camera set NAME followDelayS VALUE); missing = the default (camera_delays_view): the calibration's
# delay (picture_delay_of), else the head's own. A calibration that measured a delay removes it (the new measurement is
# used). Read live by the tracking controller (Spike.camera_delays). Files written before this key load unchanged.

VERSION = 2
CAMERA_DELAY_MAX_S = 0.5  # camera set: a picture delay or smoothing above this is refused (s)
BACKED_UP: Path | None = None  # where load_state() put an old file this run (None: it didn't)


class ConfigBroken(Exception):
    """smart-tracker.json can't be read: (title, body) for the error box."""

    def __init__(self, title: str, body: str):
        super().__init__(body)
        self.title, self.body = title, body


def _backup_path() -> Path:
    base = STATE_FILE.with_name(f"{STATE_FILE.name}.bak-{time.strftime('%Y-%m-%d')}")
    p, n = base, 2
    while p.exists():
        p, n = base.with_name(f"{base.name}-{n}"), n + 1
    return p


def _write(state: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=STATE_FILE.parent, prefix=".smart-tracker.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(state, f, indent=2)
        f.write("\n")
    os.replace(tmp, STATE_FILE)  # atomic


def load_state() -> dict | None:
    global BACKED_UP
    if not STATE_FILE.exists():
        return None
    try:
        data = json.loads(STATE_FILE.read_text())
    except json.JSONDecodeError as e:
        raise ConfigBroken("Config file is broken",
                           f"{STATE_FILE}\nline {e.lineno}, column {e.colno}: {e.msg}\n\n"
                           "Fix the file by hand, or delete it to start over.") from None
    if not isinstance(data, dict):
        raise ConfigBroken("Config file is broken", f"{STATE_FILE}\nexpected a 'cameras' object.\n\n"
                           "Fix the file by hand, or delete it to start over.")
    if data.get("version") != VERSION:  # an older file: kept as a backup, a fresh one started
        heads_mod.migrate_legacy(data)  # a driver's settings saved the old way (before the head drivers)
        bak = _backup_path()
        bak.write_bytes(STATE_FILE.read_bytes())
        fresh = empty_state()
        if isinstance(data.get("head"), str):
            fresh["head"] = data["head"]
        if isinstance(data.get("heads"), dict):
            fresh["heads"] = data["heads"]
        _write(fresh)
        BACKED_UP = bak
        flog(f"smart-tracker.json was an older version: copied to {bak.name} and started a fresh one "
             "(the head is kept, the cameras are set up again)")
        return fresh
    if not isinstance(data.get("cameras"), dict):
        raise ConfigBroken("Config file is broken", f"{STATE_FILE}\nexpected a 'cameras' object.\n\n"
                           "Fix the file by hand, or delete it to start over.")
    for c in data["cameras"].values():
        if isinstance(c, dict):
            c.setdefault("heads", {})
    return data


def save_state(state: dict) -> None:
    if W.head is not None and not SIM:
        state["head"] = W.head_key  # the driver, and what it wants to remember (e.g. a serial port, a pair of units)
        state.setdefault("heads", {})[W.head_key] = W.head_saved[W.head_key] = W.head.remember()
    _write({"version": VERSION, **{k: v for k, v in state.items() if k != "version"}})


def empty_state() -> dict:
    return {"version": VERSION, "last_used": None, "cameras": {}}


def ordered_names(state: dict) -> list[str]:
    names = sorted(state["cameras"])
    last = state.get("last_used")
    if last in state["cameras"]:
        names.remove(last)
        names.insert(0, last)
    return names


def head_entry(camera: dict, head_key: str) -> dict | None:
    """The camera's calibration and safe zone on this head, None when not set up on it yet (no entry,
    or only its safe zone answered so far: calibration None)."""
    e = (camera.get("heads") or {}).get(head_key)
    return e if isinstance(e, dict) and e.get("calibration") is not None else None


def on_head(camera: dict | None, head_key: str) -> dict:
    """The camera's setup on this head, the one description the page and the commands read:
    set_up (both steps done), zone_done (its safe zone step done, also before the calibration),
    safe_zone (the zone, None = no limits or not answered), calibration (None = not done yet)."""
    if camera is None:
        return {"set_up": False, "zone_done": False, "safe_zone": None, "calibration": None}
    e = head_entry(camera, head_key)
    if e is not None:
        return {"set_up": True, "zone_done": True, "safe_zone": e.get("safe_zone"), "calibration": e.get("calibration")}
    done, z = answered_zone(camera, head_key)
    return {"set_up": False, "zone_done": done, "safe_zone": z, "calibration": None}


def answered_zone(camera: dict, head_key: str) -> tuple[bool, dict | None]:
    """(True, the zone) when the safe zone step was done on this head but the setup not finished
    (saved at once, plan section 5: a reload goes on at the calibration step); else (False, None)."""
    e = (camera.get("heads") or {}).get(head_key)
    if isinstance(e, dict) and e.get("calibration") is None and "safe_zone" in e:
        return True, e["safe_zone"]
    return False, None


def calibration_on(camera: dict, head_key: str) -> dict | None:
    e = head_entry(camera, head_key)
    return e.get("calibration") if e else None


def camera_delays_on(camera: dict | None, head_key: str) -> dict:
    """The follow's picture delays set for this camera on this head: {key: s, or None = not set (the default)} for
    each of CAMERA_DELAY_KEYS (smart_tracker/stick.py). Never raises: a missing camera, entry or a bad value = not set."""
    e = ((camera or {}).get("heads") or {}).get(head_key) if isinstance(camera, dict) else None
    out = {}
    for k in CAMERA_DELAY_KEYS:
        v = e.get(k) if isinstance(e, dict) else None
        out[k] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v <= CAMERA_DELAY_MAX_S else None
    return out


def camera_delays_view(camera: dict | None, head_key: str, head_default_s: float | None) -> dict:
    """Each of CAMERA_DELAY_KEYS for this camera on this head: {"value" (s, None = the head's own default, unknown
    while that head is not open), "set" (bool), "default" (s or None), "default_source" ("calibration" | "head
    default")}. The defaults as the tracking controller takes them (smart_tracker/controller.py _track)."""
    base = picture_delay_of(calibration_on(camera, head_key) if camera is not None else None)
    base_src = "calibration" if base is not None else "head default"
    if base is None:
        base = head_default_s
    out = {}
    for k, v in camera_delays_on(camera, head_key).items():
        out[k] = {"value": v if v is not None else base, "set": v is not None, "default": base,
                  "default_source": base_src}
    return out


def set_calibration(camera: dict, head_key: str, cal: dict) -> None:
    """The camera's calibration on this head (its entry made with no safe zone if it has none yet)."""
    camera.setdefault("heads", {}).setdefault(head_key, {"calibration": None, "safe_zone": None})["calibration"] = cal


# ---- describing a camera --------------------------------------------------------


def describe_input(inp: dict) -> str:
    if inp["kind"] == "phone":
        return f"Phone: {inp['model']}"
    if inp["kind"] == "device":
        return f"Capture device: {inp['name']}"
    return f"Stream: {inp['url']}"


def plugin_name(key: str, zoom: dict | None = None) -> str:
    info = zoom_mod.find(key)
    if info is not None and info.cls is not None:
        return info.name
    return (zoom or {}).get("name") or key


def describe_zoom(camera: dict) -> str:
    zoom = camera.get("zoom")
    if not zoom:
        return "Fixed"
    info = plugin_info(zoom["plugin"], camera["input"])
    name = info.name if info is not None and info.cls is not None else (zoom.get("name") or zoom["plugin"])
    name = name.removeprefix("the ")  # a table cell: "the phone's own zoom" -> "Phone's own zoom"
    return name[:1].upper() + name[1:]


def is_measured(cal: dict | None) -> bool:
    """The calibration's scale part is there (f_px): the optics come from it. With rule A of
    CALIBRATION-RESULTS-PLAN.md this is also "fully measured" (`calibration_kind`)."""
    return bool(cal and not cal.get("default") and cal.get("f_px"))


def calibration_kind(cal: dict | None) -> str:
    """THE one rule for how much of a saved calibration was measured, for every label and choice:
    "full" = it has the scale (f_px), as today: old files (saved before the direction was) read
    exactly as before; "partly" = no scale, but a direction and/or a picture delay; "none" = average
    values (skipped, nothing measured, or not done: {"default": true} / None). Each part is read on
    its own elsewhere (`optics_for`, `picture_delay_of`, `direction_of`)."""
    if is_measured(cal):
        return "full"
    if cal and not cal.get("default") and (isinstance(cal.get("direction"), dict) or cal.get("picture_delay_s") is not None):
        return "partly"
    return "none"


def picture_delay_of(cal: dict | None) -> float | None:
    """The follow's picture delay (how late the picture shows the head's angle): the measured shift
    (picture_shift_s, calibrations from 2026-12-01 on); a calibration saved before it had only the dead time,
    read as before; None = the head's fixed LAT_S (smart_tracker/controller.py)."""
    if not cal or cal.get("default") or cal.get("picture_delay_s") is None:
        return None
    if cal.get("picture_shift_s") is not None:
        return float(cal["picture_shift_s"])
    return float(cal["picture_delay_s"])


def command_delay_of(cal: dict | None) -> tuple[float | None, float | None] | None:
    """The calibration's command -> picture delay per axis (pan, tilt), s (None = that axis not measured), for follow
    v3plain (smart_tracker/follow3.py); None = not measured (a head without sent(), a calibration from before 2026-12-05)."""
    d = (cal or {}).get("command_delay_s") if cal and not cal.get("default") else None
    if not isinstance(d, (list, tuple)) or len(d) != 2:
        return None
    return tuple(float(x) if isinstance(x, (int, float)) else None for x in d)  # type: ignore[return-value]


def cal_delays_of(cal: dict | None) -> dict | None:
    """The calibration's own delay values, as each tracking run records them (Spike._record_run):
    dead_s (dead time), lag_s, shift_s (the follow's, picture_delay_of), spread_s, measured (its date);
    None = no measured delay."""
    if not cal or cal.get("default") or cal.get("picture_delay_s") is None:
        return None
    return {"dead_s": cal.get("picture_delay_s"), "lag_s": cal.get("picture_lag_s"),
            "shift_s": cal.get("picture_shift_s"), "spread_s": cal.get("picture_delay_spread_s"),
            "measured": cal.get("measured")}


def direction_of(cal: dict | None) -> tuple[bool, bool]:
    """The camera's direction on this head: the flip (mirror left-right, flip top-bottom) its pictures
    get so that they move the way the tracking loop assumes (smart_tracker/orient.py). From the calibration's
    "direction" field; none (skipped, or saved before it was measured) = normal, no flip."""
    d = (cal or {}).get("direction")
    f = d.get("flip") if isinstance(d, dict) else None
    if isinstance(f, list) and len(f) == 2:
        return bool(f[0]), bool(f[1])
    return False, False


def describe_calibration(cal: dict | None, hint: bool = True, fixed: bool = False) -> str:
    kind = calibration_kind(cal)
    if kind == "partly":
        d = cal.get("direction")
        name = d.get("name") if isinstance(d, dict) else None  # said only when the camera is not mounted normally
        return f"partly measured {cal.get('measured')}" + (f", {name}" if name and name != "normal" else "")
    if kind == "none":
        return "default, not measured yet" + (f" (run ./{CMD} calibrate)" if hint else "")
    fx = cal["f_px"][0]
    return f"measured {cal['measured']}: {fx * math.pi / 180:.1f} px per degree " + \
        ("at the fixed zoom" if fixed else "at widest zoom")


# ---- video input ----------------------------------------------------------------


def open_phone():
    from .browsercam import WebCamera
    if W.cam is not None and W.cam_inp and W.cam_inp["kind"] == "phone":
        return W.cam
    close_cam()
    cam = WebCamera(None)
    cam.say = lambda m: flog(f"[browsercam] {m}")
    cam.start()
    W.cam, W.cam_inp = cam, {"kind": "phone"}
    return cam


def phone_model(cam) -> str:
    """'Pixel 8 (Chrome)' from the page's user agent (smart_tracker/browsercam.py stats message)."""
    ua = (cam.phone or {}).get("ua") or ""
    model = None
    m = re.search(r"Android [\d.]+; ([^;)]+?)(?: Build/[^;)]*)?\)", ua)
    if m and m.group(1).strip() not in ("K", "wv"):
        model = m.group(1).strip()
    elif "iPhone" in ua:
        model = "iPhone"
    elif "Android" in ua:
        model = "Android phone"
    browser = ("Samsung Internet" if "SamsungBrowser" in ua else "Firefox" if "Firefox" in ua
               else "Chrome" if "Chrome" in ua or "CriOS" in ua else "Safari" if "Safari" in ua else None)
    return f"{model or 'Phone'}" + (f" ({browser})" if browser else "")


def phone_ready(cam) -> bool:
    """The phone is connected and its first picture has arrived."""
    return cam.state == "connected" and cam.latest()[0] is not None


def wait_phone(cam, secs: float, cancel=lambda: False) -> bool:
    t0 = time.time()
    while time.time() - t0 < secs and not cancel():
        if phone_ready(cam):
            t1 = time.time()  # the page's first stats message carries the user agent
            while not (cam.phone or {}).get("ua") and time.time() - t1 < 3.0:
                time.sleep(0.1)
            return True
        time.sleep(0.1)
    return False


def list_devices() -> list[str]:
    if SIM:
        if W.sim_no_devices > 0:
            W.sim_no_devices -= 1
            return []
        return [d for d in os.environ.get("SMART_TRACKER_SIM_DEVICES", "").split(",") if d]
    from .capturecam import list_devices as ffmpeg_devices
    return ffmpeg_devices()


def open_device(name: str) -> tuple[bool, str]:
    """Open a capture device by name: -> (True, "1280x720, 30 fps") or (False, why)."""
    close_cam()
    if SIM:  # the sim camera stands in for any listed device
        _, _, _, scam = sim_world()
        W.cam, W.cam_inp, W.cam_desc = scam, {"kind": "device", "name": name}, "640x360, 30 fps"
        return True, W.cam_desc
    from .capturecam import CaptureCamera
    cam = CaptureCamera(name, log=flog)
    cam.start()
    if not cam.opened.wait(10.0):
        why = cam.error or "no pictures within 10 s"
        cam.close()
        return False, why
    W.cam, W.cam_inp, W.cam_desc = cam, {"kind": "device", "name": name}, cam.mode or f"{cam.w}x{cam.h}"
    return True, W.cam_desc


def open_stream(url: str) -> tuple[bool, str]:
    """Open the stream URL as this run's video input: -> (True, "640x360, 30 fps") or (False, why)."""
    from .streamcam import StreamCamera
    if SIM:
        if W.sim_stream_down > 0:
            W.sim_stream_down -= 1  # the relay is not up yet: connection refused
        else:
            sim_world()
    close_cam()
    cam = StreamCamera(url, log=flog)
    cam.start()
    t0 = time.time()
    while cam.decoded == 0 and time.time() - t0 < max(4.0, grace_left()):
        if grace_left() == 0 and cam.error and ("refused" in cam.error or "HTTP" in cam.error
                                                or "not an MJPEG" in cam.error):
            break  # (within the grace after opening the head port, keep waiting: the relay may be restarting)
        time.sleep(0.02)
    if cam.decoded == 0:
        why = cam.error or "no pictures within 4 s"
        cam.close()
        return False, why
    time.sleep(0.3)
    n0, t1 = cam.decoded + cam.dups, time.time()  # pictures arriving (a still scene's repeats count here)
    time.sleep(1.2)
    fps = (cam.decoded + cam.dups - n0) / (time.time() - t1)
    flog(f"stream {url}: {fps:.1f} pictures/s arriving, {cam.dups} duplicates dropped so far")
    w, h = cam.src_size or (cam.w, cam.h)
    W.cam, W.cam_inp, W.cam_desc = cam, {"kind": "stream", "url": url}, f"{w}x{h}, {fps:.0f} fps"
    return True, W.cam_desc


# ---- zoom -----------------------------------------------------------------------


def installed_plugins() -> list[zoom_mod.PluginInfo]:
    return zoom_mod.installed()


def input_class(kind: str):
    """The FrameSource class behind a video input kind."""
    if kind == "phone":
        from .browsercam import WebCamera
        return WebCamera
    if kind == "device":
        from .capturecam import CaptureCamera
        return CaptureCamera
    from .streamcam import StreamCamera
    return StreamCamera


def own_key(inp: dict) -> str | None:
    """The key of the zoom plugin this kind of input brings itself (FrameSource.ZOOM_PLUGIN), if any."""
    own = input_class(inp["kind"]).ZOOM_PLUGIN
    return own.stem if own is not None else None


def plugin_info(key: str, inp: dict) -> zoom_mod.PluginInfo | None:
    """A camera's zoom plugin by its saved key: the input's own, or one installed in the plugins folder."""
    if key == own_key(inp):
        return zoom_mod.load(input_class(inp["kind"]).ZOOM_PLUGIN)
    return zoom_mod.find(key)


def probe_plugin(info: zoom_mod.PluginInfo) -> tuple[dict | None, str | None]:
    if SIM and W.sim_zoom_down > 0:
        relay = sim_world()[0]
        W.sim_zoom_down -= 1
        relay.zoom_down = True
        try:
            return zoom_mod.probe(info, timeout=2.0)
        finally:
            relay.zoom_down = False
    if SIM:
        sim_world()
    while True:  # within the grace after opening the head port the zoom status may be gone for a moment
        st, why = zoom_mod.probe(info, timeout=2.0)
        if st is not None or grace_left() == 0:
            return st, why
        time.sleep(0.5)


def own_zoom_probe() -> tuple[zoom_mod.PluginInfo | None, dict | None, str | None]:
    """Rule 1 of the zoom (PHONE-ZOOM-PLUGIN-PLAN.md section 3): the open video input's own zoom
    plugin, loaded and asked once. -> (None, None, None) when the input has none, else (info,
    status or None, why it failed or None)."""
    path = W.cam.own_zoom_plugin() if W.cam is not None else None
    if path is None:
        return None, None, None
    info = zoom_mod.load(path)
    st, why = zoom_mod.probe(info) if info.cls is not None else (None, info.error)
    return info, st, why


def ensure_zoom(zoom: dict | None, inp: dict):
    """The zoom thread for this camera's zoom (opened once, kept for the run). None = fixed."""
    if not zoom:
        close_zoom()
        return None
    key = zoom["plugin"]
    if W.zoom is not None and W.zoom_key == key:
        return W.zoom
    close_zoom()
    info = plugin_info(key, inp)
    assert info is not None and info.cls is not None, info
    W.zoom = zoom_mod.open_plugin(info, log=W.zoom_log)
    W.zoom_key = key
    t0 = time.time()
    while W.zoom.x_now() is None and time.time() - t0 < 2.0:
        time.sleep(0.05)
    return W.zoom


# ---- naming ---------------------------------------------------------------------


def suggest_name(inp: dict, zoom: dict | None, taken: set[str]) -> str:
    if inp["kind"] == "phone":
        base = inp["model"].split(" (")[0]
    elif zoom:
        base = plugin_name(zoom["plugin"], zoom).split(" (")[0]
    elif inp["kind"] == "device":
        base = inp["name"].split(" (")[0]
    else:
        host = inp["url"].split("//", 1)[-1].split("/", 1)[0]
        base = f"Stream {host}"
    name, n = base, 2
    while name in taken:
        name, n = f"{base} {n}", n + 1
    return name


def name_problem(s: str, taken: set[str]) -> str | None:
    """None when s is a good new name, else the sentence that says why not."""
    s = s.strip()
    if not s:
        return "Give it a name"
    if s in taken:
        return f'There is already one called "{s}"'
    return None


# ---- head ---------------------------------------------------------------------


def new_head() -> HeadDriver | None:
    """The chosen head driver, constructed (no I/O). None when it can't be loaded (W.head_why says why)."""
    info = heads_mod.find(W.head_key)
    if info.cls is None:
        W.head_drv, W.head_why = None, info.error or "it doesn't load"
        flog(f"head: driver {W.head_key!r} not loaded ({W.head_why})")
        return None
    W.head_drv = info.cls(W.head_saved.get(W.head_key), log=lambda m: flog(m))
    return W.head_drv


def open_head(head: HeadDriver | None = None):
    """-> (head, None, None) or (None, where it looked, why)."""
    if W.head is not None:
        return W.head, None, None
    if SIM:
        if W.sim_no_head > 0:
            W.sim_no_head -= 1
            time.sleep(0.3)
            return None, "sim", "the sim head is switched off"
        relay, head, _, _ = sim_world()
        if W.sim_head_gone is not None:
            if os.path.exists(W.sim_head_gone):
                time.sleep(0.3)
                return None, "sim", "the sim head is unplugged"
            head.lost = None  # plugged (back) in: a fresh connection
            if not getattr(head, "_unplug_watch", False):  # the cable can be pulled from now on
                head._unplug_watch = True

                def watch(h=head, path=W.sim_head_gone):
                    while True:
                        if h.lost is None and os.path.exists(path):
                            h.lost = "sim: unplugged (SMART_TRACKER_SIM_HEAD_GONE)"
                        time.sleep(0.2)
                threading.Thread(target=watch, daemon=True, name="sim-unplug").start()
        if W.sim_link_down:  # the sim's switch: its fault LINK DOWN, motion refused, no pose
            head.link_down = "sim: radio link switched off (SMART_TRACKER_SIM_LINK_DOWN)"
        W.head = head
        return head, None, None
    if head is None:
        head = new_head()
        if head is None:
            return None, "this Mac", W.head_why
    try:
        head.open()
    except HeadNotFound as e:
        return None, e.where, e.why
    W.head_opened_t, W.head_grace_s = time.time(), head.input_grace_s
    if head.wait_rest(HEAD_POSE_WAIT_S) is None:  # the head itself must report where it is
        try:
            head.close()
        except Exception:  # noqa: BLE001
            pass
        e = head.no_pose(HEAD_POSE_WAIT_S)
        return None, e.where, e.why
    W.head = head
    return head, None, None


def preopen_head() -> None:
    """Open the head FIRST, before the input and zoom checks, on a background thread and without
    printing: if opening it resets a board (the S3 rig: feed and zoom gone ~5 s), that happens
    before the checks, which then wait up to the driver's input_grace_s for pictures and zoom
    status. The visible "Looking for the head…" step uses this attempt's result."""
    if SIM or W.head is not None or W.head_job is not None:
        return
    head = new_head()
    if head is None:
        return  # the visible step says why
    box: dict = {}

    def go():
        try:
            box["r"] = open_head(head)
        except Exception as e:  # noqa: BLE001
            box["r"] = (None, "this Mac", f"{type(e).__name__}: {e}")
    th = threading.Thread(target=go, daemon=True, name="head-open")
    W.head_job = (th, box)
    W.head_opened_t, W.head_grace_s = time.time(), head.input_grace_s
    th.start()


def look_for_head():
    job, W.head_job = W.head_job, None
    if job is not None:
        th, box = job
        th.join()
        if box["r"][0] is not None:
            return box["r"]
    return open_head()


def grace_left() -> float:
    """Seconds left of the wait after opening the head (0 when none was opened)."""
    return max(0.0, W.head_opened_t + W.head_grace_s - time.time()) if W.head_opened_t else 0.0


def head_desc() -> str:
    return W.head.describe() if W.head is not None else head_texts()[0]


def head_texts() -> tuple[str, str]:
    """(label, not_found_hint) of the chosen head, for the "No head found" box."""
    if SIM:
        from .sim import SimHead
        return SimHead.label, SimHead.not_found_hint
    if W.head_drv is not None:
        return W.head_drv.label, W.head_drv.not_found_hint
    return f"{W.head_key} head", HeadDriver.not_found_hint


def no_head_text(why: str) -> str:
    """"No head found." and the driver's own reason (Engine.head_why, /state head.why), as sentences."""
    why = (why or "").strip()
    if not why:
        return "No head found. Check that it is switched on."
    return f"No head found. {why[0].upper()}{why[1:]}" + ("" if why[-1] in ".!?…" else ".")


# ---- calibration ----------------------------------------------------------------


def calibrator(inp: dict, zc, cancel=lambda: False, head=None):
    """The calibration (smart_tracker/calibrate.py) for this camera on the open head (or `head`, the safe
    zone's SafeHead around it) and video input."""
    from .calibrate import PHONE_SETTLE_S, SETTLE_S, Calibrator
    phone = inp["kind"] == "phone"  # its stabilisation drifts after a stop: wait longer
    return Calibrator(W.cam, head if head is not None else W.head, zoom=zc, log=flog, cancel=cancel,
                      settle_s=PHONE_SETTLE_S if phone else SETTLE_S, settle=CAL_SETTLE,
                      save_dir=str(flog.path).replace(".log", time.strftime("-calib-%H%M%S"))
                      if getattr(flog, "path", None) else None)


def log_calibration(res) -> None:
    flog("calibration result: " + json.dumps({"ok": res.ok, "reason": res.reason, "f_px": res.f_px,
                                              "at_x": res.at_x, "picture_delay_s": res.picture_delay_s,
                                              "picture_lag_s": res.picture_lag_s,
                                              "picture_shift_s": res.picture_shift_s,
                                              "picture_delay_spread_s": res.delay_spread_s,
                                              "command_delay_s": res.command_delay_s,
                                              "f_spread_pct": res.f_spread_pct, "slack_deg": res.slack_deg,
                                              "scale_rough_from": res.rough,
                                              "secs": round(res.secs, 1), "settle": CAL_SETTLE,
                                              "settle_times_s": [round(v, 3) for v in res.settle_times]}))
    if res.picture_delay_s is not None:
        flog(f"calibration: picture delay {res.picture_delay_s:.3f} s dead time + {res.picture_lag_s:.2f} s "
             f"smoothing lag (command -> picture); the follow's: the picture shows the head "
             f"{res.picture_shift_s:.3f} s late (shift)")
    if res.picture_delay_s is not None and res.command_delay_s is not None:
        flog("calibration: command -> picture delay " + command_delay_text(res.command_delay_s))


def command_delay_text(d) -> str:
    """The calibration's command -> picture delay [pan, tilt] (s, None = not measured): "pan 0.170 s, tilt 0.250 s"."""
    return ", ".join(f"{a} " + (f"{v:.3f} s" if v is not None else "not measured") for a, v in zip(("pan", "tilt"), d))


SHAPE_NOTE = "the picture changed shape since it was measured: calibrate again"

# the line under a calibration run's three results (CALIBRATION-RESULTS-PLAN.md decision 4), and its tip
CAL_LINE_ALL = "Calibrated."
CAL_LINE_ROUGH = "Calibrated. The picture scale could only be measured roughly."  # all three, the scale amber
CAL_LINE_SOME = "Partly calibrated: {n} of 3 measured. Smart Tracker uses average values for the rest."
CAL_LINE_NONE = "Nothing could be measured. Smart Tracker can use average values."
CAL_TIP = "Point the camera at something detailed and far away to measure everything."


def shape_note(cal: dict | None) -> str | None:
    """SHAPE_NOTE when the camera's measured calibration was made on a picture of another shape than
    the input's pictures now (a phone turned, another phone): the tracking then uses the standard
    optics for the picture's shape (smart_tracker/optics.py `Optics.for_size`), nothing is refused. None
    otherwise; the saved calibration stays as it is."""
    fr = (cal or {}).get("frame")
    if not is_measured(cal) or W.cam is None or W.cam.latest()[0] is None or not fr:
        return None
    return None if optics_mod.same_shape(tuple(fr), (W.cam.w, W.cam.h)) else SHAPE_NOTE


def optics_for(cal: dict | None, zc) -> optics_mod.Optics:
    cam = W.cam
    if is_measured(cal):
        fr = tuple(cal.get("frame") or (cam.w, cam.h))
        return optics_mod.Optics(tuple(cal["f_px"]), float(cal.get("at_x", 1.0)), fr,
                                 zc.x_at if zc is not None else None, source="measured")
    f = optics_mod.default_f(cam.w, cam.h)
    return optics_mod.Optics((f, f), 1.0, (cam.w, cam.h), zc.x_at if zc is not None else None, source="default")


def cal_note(cal: dict | None, note: str | None, fixed: bool) -> dict:
    txt = describe_calibration(cal, fixed=fixed) + (f" {note}" if note else "")
    return {"text": txt, "warn": calibration_kind(cal) != "full" or bool(note)}


# ---- the engine: one object in the server process (UI-OVERHAUL-PLAN.md 4.2) -------------------


def today() -> str:
    from datetime import date
    return date.today().isoformat()


def head_refusing(h):
    """The head's fault while it refuses motion (HeadDriver.fault, kind "refusing"), else None."""
    f = getattr(h, "fault", None) if h is not None else None
    return f if f is not None and f.kind == "refusing" else None


def head_fault(h) -> str | None:
    """What stops the head from moving, in the driver's own plain sentence (HeadDriver.fault); None when nothing
    does."""
    f = head_refusing(h)
    return f.sentence if f is not None else None


def plain_reason(raw: str) -> str:
    """Why the head won't follow, in one plain phrase (the technical text stays in the log)."""
    r = raw.removeprefix("refused:").strip()
    f = head_refusing(W.head)
    if f is not None and r.startswith(f.label):
        return f.plain
    return r


def plain_lock_answer(raw: str) -> str:
    """Click-to-lock's answer in one plain sentence."""
    if raw.startswith(("nothing to lock on here", "no box here")):
        return "Nothing to lock on there: it is too small, zoom in." if "too small" in raw else "Nothing to lock on there."
    if raw.startswith("no camera frame yet"):
        return "No picture yet."
    if raw.startswith("refused"):
        return f"Can't lock on now: {plain_reason(raw)}."
    return raw


# the tracking controller runs and the detector still loads (ONE-MODEL-PLAN.md decision 6): lock-on and the
# commands do nothing; the page shows only its "Loading the tracker…" line, the API answers this (409)
LOADING = "The tracker is still loading."


class Refused(Exception):
    """An action that can't be done now: the plain sentence that says why (HTTP 4xx on the API)."""


class Engine:
    """Owns the saved cameras, the head lookup, the camera that runs and the tracking controller
    (smart_tracker/controller.py Spike) on it. The server (smart_tracker/server.py) is a thin view of it: GET /state
    is `state()`. The open things themselves live in W (the head, the video input, the zoom
    thread), so the terminal questionnaire and the engine share them."""

    CONTRACT = 1  # GET /state "version"

    def __init__(self, saved: dict | None = None):
        self.lock = threading.RLock()
        self.saved = saved or empty_state()
        self.head_state = "idle"        # idle (not looked for yet) | looking | found | not found
        self.head_where = self.head_why = ""
        self.name: str | None = None    # the camera in use (its saved name)
        self.live = False               # pictures are arriving from it
        self.connecting: dict | None = None  # {"kind", "text"} while its input is being opened
        self.cam_error: str | None = None    # why the input does not give pictures (shown under the wait text)
        self.zoom_fault: str | None = None   # why the camera's zoom is not available this run
        self.cal_extra: str | None = None    # "(this run only)" and the like, after the calibration's words
        self.spike = None                    # the tracking controller while a camera runs with a head
        # the one YOLO-World (COCO-80) and the pick rule with its MobileSAM: loaded once at program start
        # (load_tracker), kept across cameras; _det is None until both are ready (ONE-MODEL-PLAN.md)
        self._det = None
        self._picker = None
        self._gen = 0                        # camera generation: a switch makes older openers give up
        self._jpeg = (0, b"")                # the raw picture as JPEG (no tracking controller yet)
        self._sim_settings = False
        self._open_lock = threading.Lock()   # one input opener at a time (they replace W.cam)
        self.safe = None                     # smart_tracker/safezone.py SafeHead around W.head: every motion goes through it
        self._safe_for = None                # the driver it wraps
        self.moving_by_itself: str | None = None  # "calibrating" / ... while the engine itself drives the head
        self._stop_evt = threading.Event()   # set by stop(): an engine job that moves the head ends
        self.stopped_t = 0.0
        self.task: dict | None = None        # what is being set up (see the tasks section)
        self.open = False                    # the left panel is open (the Setup or the Cameras face)
        self.last_cmd: dict | None = None    # the last typed / spoken command
        self.pending: dict | None = None     # a sentence at OpenAI: {"text", "heard", "t"} (the line says so)
        self._showing_draft = False          # the picture is the camera being added, not the one in use
        self.lost_reason: str | None = None  # the head driver lost its connection for good: why (reconnecting)
        self._last_look = 0.0
        self._losing = False
        threading.Thread(target=self._watch_head, daemon=True, name="head-watch").start()

    # -- saved file -------------------------------------------------------------------
    def save(self) -> None:
        with self.lock:
            save_state(self.saved)

    def camera(self, name: str | None = None) -> dict | None:
        return self.saved["cameras"].get(name if name is not None else self.name or "")

    # -- the head ----------------------------------------------------------------------
    def look_for_head(self, wait: bool = False) -> None:
        """Look for the head on its own thread (the state says looking / found / not found)."""
        with self.lock:
            if self.head_state in ("looking", "found"):
                return
            self.head_state = "looking"
        th = threading.Thread(target=self._look, daemon=True, name="head-look")
        th.start()
        if wait:
            th.join()

    def _look(self) -> None:
        try:
            head, where, why = look_for_head()
        except Exception as e:  # noqa: BLE001
            head, where, why = None, "this Mac", f"{type(e).__name__}: {e}"
        with self.lock:
            if head is None:
                self.head_state, self.head_where, self.head_why = "not found", where or "", why or ""
                flog(f"head: not found on {where} ({why})")
                self._last_look = time.time()  # the next look by itself LOOK_AGAIN_S from now (_watch_head)
                return
            self.head_state, self.head_where, self.head_why = "found", "", ""
            if self.lost_reason:
                flog(f"head: back after the loss ({self.lost_reason})")
            self.lost_reason = None
            flog(f"head: found: {head.describe()}")
            self.adopt_head()
            if not SIM and head.remember() != W.head_saved.get(W.head_key):
                # what the driver remembers changed (e.g. the units a head joined on its first connect):
                # saved now, so the next driver (after a loss, or the next start) opens the same head
                self.save()

    def adopt_head(self) -> None:
        """W.head is open (found here or by the terminal questions): use it, through the safe zone."""
        from .safezone import SafeHead
        with self.lock:
            self.head_state = "found"
            if self._safe_for is not W.head:
                from .stick import SETTINGS_PATH, load_settings  # the margin: settings.json safeZoneMarginDeg
                self.safe, self._safe_for = SafeHead(W.head, log=flog,
                                                     margin_deg=load_settings(SETTINGS_PATH)["safeZoneMarginDeg"]), W.head
            if self.task is None and self.name is not None and head_entry(self.camera(), W.head_key) is None:
                self.task = self._new_task("newhead", "zone")  # the camera is new on this head: its steps
                self.open = True
                self._resume()
            self.apply_task_zone()
            self._zone_too_small()  # a resumed calibration step: the head is there now too
            self._head_step_found()
            if self.live and self.spike is None:
                threading.Thread(target=self._make_spike, args=(self._gen,), daemon=True, name="spike").start()

    @property
    def head(self):
        """The head every motion goes through: the safe zone's SafeHead around the driver (None: not found)."""
        if W.head is None:
            return None
        if self._safe_for is not W.head:
            self.adopt_head()
        return self.safe

    def active_zone(self) -> dict | None:
        """The safe zone that limits the head right now (smart_tracker/safezone.py)."""
        c = self.camera()
        e = head_entry(c, W.head_key) if c is not None else None
        return e.get("safe_zone") if e else None

    def apply_zone(self) -> None:
        if self.safe is not None:
            z = self.active_zone()
            if z != self.safe.zone:
                flog(f"safe zone in force: {z}")
            self.safe.zone = z

    # -- stop: works in every state (plan section 6) ------------------------------------
    def stop(self, why: str = "Stop") -> bool:
        """Head and zoom stop, any automatic motion ends (follow, lock, jog, calibration), the stick
        lets go. -> True when something was moving."""
        self._stop_evt.set()
        moving = bool(self.moving_by_itself)
        sp = self.spike
        if sp is not None:
            moving = moving or not sp.resting() or sp.lock is not None
            try:
                sp.zoom_stop()
                sp.cancel(why)
            except Exception as e:  # noqa: BLE001
                flog(f"stop: tracking controller: {e!r}")
        h = W.head
        if h is not None:
            try:
                moving = moving or h.air_rate() != (0.0, 0.0)
                (self.safe or h).stop()
            except Exception as e:  # noqa: BLE001
                flog(f"stop: head: {e!r}")
        if W.zoom is not None:
            try:
                moving = moving or W.zoom.moving
                W.zoom.stop()
            except Exception as e:  # noqa: BLE001
                flog(f"stop: zoom: {e!r}")
        self.stopped_t = time.time()
        flog(f"STOP ({why}){' while moving' if moving else ''}")
        return moving

    def picking_allowed(self) -> bool:
        """Target picking (boxes, crosshair, lock-on) is off while the safe zone or the calibration is set up."""
        t = self.task
        return t is None or t["step"] not in ("zone", "cal")

    def hold_reason(self) -> str | None:
        """Why the stick, the commands and the jogs may not drive the head now (None: they may)."""
        return f"{self.moving_by_itself} is moving the head" if self.moving_by_itself else None

    def head_view(self) -> dict:
        h = W.head
        label, hint = head_texts()
        v = {"state": self.head_state, "key": W.head_key, "label": label, "not_found_hint": hint,
             "where": self.head_where, "why": self.head_why, "describe": h.describe() if h is not None else None,
             "pose": None, "moving": False, "tilt_range": None, "fault": None, "fault_word": None, "fault_hint": None,
             "lost": self.lost_reason}  # the driver lost its connection: looking for the head again
        if h is not None:
            p = h.wait_rest(0)
            # moving = a motion command in force (air_rate); no pose alone is not motion
            v.update(pose=[round(p[0], 1), round(p[1], 1)] if p is not None else None,
                     moving=h.air_rate() != (0.0, 0.0),
                     tilt_range=list(h.limits.tilt_range) if h.limits.tilt_range else None,
                     fault=head_fault(h), fault_word=(f := head_refusing(h)) and f.word, fault_hint=f and f.hint)
        return v

    # -- the camera --------------------------------------------------------------------
    def adopt_camera(self, name: str, cal: dict | None, note: str | None = None) -> None:
        """The terminal questions opened W.cam (and W.zoom) for this camera: run it."""
        with self.lock:
            self._gen += 1
            self.name, self.live, self.connecting, self.cam_error = name, True, None, None
            self.cal_extra = note
        self._make_spike(self._gen, cal)

    def drop_camera(self) -> None:
        """Stop the camera in use: its tracking controller, its zoom thread, its input."""
        with self.lock:
            self._gen += 1
            sp, self.spike = self.spike, None
            self.live, self.connecting, self.cam_error, self.zoom_fault = False, None, None, None
            self.last_cmd = None
        if sp is not None:
            try:
                sp.close()
            except Exception as e:  # noqa: BLE001
                flog(f"tracking controller close: {e!r}")
        close_zoom()
        close_cam()

    def calibration_in_use(self) -> dict | None:
        c = self.camera()
        return calibration_on(c, W.head_key) if c is not None else None

    def load_tracker(self) -> None:
        """Build the one detector in the background (program start, alongside the head and the camera):
        YOLO-World with COCO-80 and one warm-up detect, then MobileSAM warmed. The tracking controller
        runs meanwhile without it (Spike.loading); it is handed over when both are ready."""
        from .lockon import Picker
        self._picker = Picker()  # every controller gets this one; its MobileSAM loads and warms below
        threading.Thread(target=self._load_tracker, daemon=True, name="tracker-load").start()

    def _load_tracker(self) -> None:
        t0 = time.time()
        try:
            from .detector import tidy
            from .detector_coreml import make as make_detector  # on Core ML, else the PyTorch one
            from .lockon import COCO80
            delay = float(os.environ.get("SMART_TRACKER_SIM_LOAD_DELAY_S", "0") or 0) if SIM else 0.0
            if delay:  # tests: a longer load, to see the controls and the line while it loads
                time.sleep(delay)
            det = make_detector(COCO80, say=W.say_log)
            if not tidy():  # tidy: MobileSAM is loaded at its first use instead (smart_tracker/detector.py)
                self._picker.warm()
        except Exception as e:  # noqa: BLE001
            flog(f"tracker: loading failed: {e!r}")
            return
        with self.lock:
            self._det = det
            sp = self.spike
            if sp is not None:
                sp.attach(det)
        flog(f"tracker: loaded (YOLO-World + MobileSAM, {time.time() - t0:.1f} s)")

    def _make_spike(self, gen: int, cal: dict | None = None) -> None:
        """The tracking controller on the camera in use, once there is a head (smart_tracker/controller.py)."""
        from .controller import Spike
        if W.head is None or W.cam is None:
            return
        if SIM and not self._sim_settings:  # the sim must not write the operator's settings.json
            import shutil

            from . import controller
            from .stick import SETTINGS_PATH
            sim_settings = Path(tempfile.gettempdir()) / f"smart-tracker-sim-settings-{os.getpid()}.json"
            if SETTINGS_PATH.exists():
                shutil.copy(SETTINGS_PATH, sim_settings)
            controller.SETTINGS_PATH = sim_settings
            # nor read or write the operator's object memory (logs/memory.json): its own, empty at start
            controller.MEMORY_FILE = str(Path(tempfile.gettempdir()) / f"smart-tracker-sim-memory-{os.getpid()}.json")
            self._sim_settings = True
        with self.lock:
            if gen != self._gen or self.spike is not None:
                return
            if cal is None:
                cal = self.calibration_in_use()
            zc = W.zoom
            # the detector may still be loading (None): the controller runs without it until load_tracker
            # hands it over (the same lock: no controller misses it)
            sp = Spike(W.cam, self._det, self.head, optics=optics_for(cal, zc), zoom=zc,
                       picker=self._picker)
            sp.hold = self.hold_reason
            sp.picking = self.picking_allowed

            def say(msg: str) -> None:
                sp.log.append(time.strftime("%H:%M:%S ") + msg)
                W.say_log(msg)
            sp.say = say
            sp.stick.log = say
            sp.cal_note = cal_note(cal, self.cal_extra, fixed=zc is None)
            # the follow's picture delay: the measured one (picture_delay_of), else the head's fixed LAT_S
            sp.picture_delay_s = picture_delay_of(cal)
            sp.command_delay_s = command_delay_of(cal)  # follow v3plain's, per axis
            sp.cal_delays, sp.camera_name = cal_delays_of(cal), self.name
            sp.camera_delays = lambda: camera_delays_on(self.camera(), W.head_key)  # read live while tracking
            self._apply_direction(sp, cal)
            self.spike = sp
            flog(f"tracking controller on {self.name!r}")

    def jpeg(self, debug: bool = False) -> bytes:
        """The picture for /video.mjpg: the tracking controller's (with its boxes; debug: and its readout,
        UI-OVERHAUL-PLAN.md 4.4 ?debug=1), else the raw one."""
        sp = self.spike
        if sp is not None and debug:
            return sp.debug_jpeg()
        if sp is not None and sp.jpeg:
            return sp.jpeg
        cam = W.cam
        if cam is None:
            return b""
        f, _, seq = cam.latest()
        if f is None:
            return b""
        if seq != self._jpeg[0]:
            import cv2
            ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                self._jpeg = (seq, buf.tobytes())
        return self._jpeg[1]

    # -- tasks: what is being set up (UI-OVERHAUL-PLAN.md 4.2; the mock's S.task) ---------------
    #
    # task None, or {"kind", "step", "sub", "draft", "back", ...}:
    #   kind  first | new | newhead (setting up: the Setup face) · redo-zone | redo-cal (one step)
    #   step  head | controller | camera | zone | cal | saved
    #         (head: "Connect your … head", first in a first run always, in an added camera's only when the
    #         head is not there as it starts; it moves on by itself once the head is found, HEAD-STEP-PLAN.md)
    #   sub   the step's own state (see _sub)
    #   draft {"input", "zoom", "name"}: the camera being set up
    #   "zone" / "cal" present = answered in this task (None / {"default": true} = skipped)
    #   back  True when it was started from the Cameras face, which it returns to when done
    #   prev  (kind new, from Add a camera) the camera in use before: in use again if the new one is not kept
    # Only one task at a time: the Cameras face's actions are refused while one is open.

    SETUP_KINDS = ("first", "new", "newhead")

    def is_setup(self) -> bool:
        return self.task is not None and self.task["kind"] in self.SETUP_KINDS

    def _sub(self, step: str) -> dict:
        return {"phase": "ask"} if step in ("zone", "cal") else {}

    def _new_task(self, kind: str, step: str, **extra) -> dict:
        c = self.camera()
        t = {"kind": kind, "step": step, "sub": self._sub(step), "back": False,
             "draft": {"input": c["input"], "zoom": c.get("zoom"), "name": self.name} if c else {}}
        t.update(extra)
        if kind == "newhead" and step == "zone" and c is not None:
            done, z = answered_zone(c, W.head_key)
            if done:  # its safe zone was answered before a restart: on at the calibration step
                t["zone"] = z
                t["resume_cal"] = True
            if not any(head_entry(c, hk) for hk in (c.get("heads") or {})):
                # never finished on any head: an interrupted first run (its only camera) or an added camera
                t["kind"] = "first" if len(self.saved["cameras"]) == 1 else "new"
        return t

    def _refuse_if_task(self) -> None:
        self._end_if_saved()
        if self.task is not None:
            raise Refused("Finish or cancel what is being set up first.")

    def _end_if_saved(self) -> None:
        """A task showing its "saved" message is done: another action may end it at once."""
        if self.task is not None and self.task["step"] == "saved":
            self.end_task()

    def _need_live(self) -> None:
        if not self.live:
            raise Refused("Waiting for the picture…")

    def _need_head(self) -> None:
        if W.head is None:
            raise Refused("This step needs the head. " + no_head_text(self.head_why))

    HEAD_TICK_S = 1.5  # the head step shows "<label> found ✓" this long, then moves on by itself

    def _head_step_found(self) -> None:
        """The head step with the head there: it says so (sub "found", the tick) and moves on by itself
        HEAD_TICK_S later (first run: the controller step; an added camera: the camera step)."""
        t = self.task
        if t is None or t["step"] != "head" or W.head is None or t["sub"].get("found"):
            return
        t["sub"]["found"] = True
        self._later(self.HEAD_TICK_S, t, lambda: self._on_from_head(t))

    def _on_from_head(self, t: dict) -> None:
        if t["step"] != "head":
            return
        if W.head is None:  # gone again during the tick: the step waits for it again
            t["sub"].pop("found", None)
            return
        self.go_step("controller" if t["kind"] == "first" else "camera")

    def _resume(self) -> None:
        """A newhead task whose safe zone was saved earlier starts at its calibration step."""
        t = self.task
        if t is not None and t.pop("resume_cal", False):
            t["resumed"] = True  # the page says only what is missing
            self.go_step("cal")

    def go_step(self, step: str) -> None:
        t = self.task
        t["step"], t["sub"] = step, self._sub(step)
        if step == "cal":
            self._zone_too_small()
        self.apply_task_zone()

    def _zone_too_small(self) -> bool:
        """THE check that the calibration's room (the margins the head is stopped at included) fits the safe
        zone (every way into a calibration comes here: entering the step, the camera coming back on a resumed step, Start / calibrate / Run again).
        Too small -> the step shows "Safe zone too small" (True). It needs the picture's size: without a
        camera yet it can't tell (False), and Start can't run then either (it needs the picture)."""
        t = self.task
        if t is None or t["step"] != "cal" or t["sub"].get("phase") == "run":
            return False
        z = self.cal_zone()
        if z is None or W.cam is None or W.head is None:
            return False
        need = self._room_needed()
        if pan_span(z) < need[0] or z["tilt"][1] - z["tilt"][0] < need[1]:
            # the need rounded up, the zone down: never "needs 40, is 40"
            t["sub"] = {"phase": "small", "need": [math.ceil(need[0]), math.ceil(need[1])],
                        "have": [math.floor(pan_span(z)), math.floor(z["tilt"][1] - z["tilt"][0])]}
            return True
        return False

    def _room_needed(self) -> tuple[float, float]:
        cal = calibrator((self.task or {}).get("draft", {}).get("input") or {"kind": "stream"}, None, head=self.head)
        return cal.room_needed()

    def cal_zone(self) -> dict | None:
        """The zone the calibration runs in: this task's answer, else the saved one."""
        t = self.task
        if t is not None and "zone" in t:
            return t["zone"]
        return self.active_zone()

    def apply_task_zone(self) -> None:
        """The zone in force: none while the user drives to set a new one (the old one must not
        stop them), the task's zone once answered, else the saved one."""
        if self.safe is None:
            return
        t = self.task
        if t is not None and t["step"] == "zone" and t["sub"].get("phase") == "drive":
            z = None
        elif t is not None and "zone" in t:
            z = t["zone"]
        else:
            z = self.active_zone()
        if z != self.safe.zone:
            flog(f"safe zone in force: {z}")
        self.safe.zone = z

    def home(self, camera_flag: str | None = None) -> None:
        """Start: no cameras = the first run's setup; else the camera used last (or --camera) straight
        to the picture, the panel folded (decision 4)."""
        with self.lock:
            self.drop_camera()
            self.task, self.name = None, None
            names = ordered_names(self.saved)
            if not names:
                self.open = True
                self.task = {"kind": "first", "step": "head", "sub": {}, "draft": {}, "back": False}
                self._head_step_found()  # found before the page asked: the tick, then on by itself
                return
            self.open = False
            last = self.saved.get("last_used")
            self.use_camera(camera_flag or (last if last in self.saved["cameras"] else names[0]))

    def use_camera(self, name: str, keep_panel: bool = False, back: bool = False, open_panel: bool = False) -> None:
        """Use a saved camera; if it has never been used on the head plugged in now, open its two
        missing steps (the mock's startCamera)."""
        with self.lock:
            if name not in self.saved["cameras"]:
                raise Refused(f'There is no camera called "{name}".')
            self.stop("switching camera")
            if name != self.name or not (self.live or self.connecting):
                self.drop_camera()
                self.name = name
                self._open_saved(name)
            self.name = name
            self.saved["last_used"] = name
            self.cal_extra = None
            if W.head is not None and head_entry(self.camera(), W.head_key) is None:
                self.task = self._new_task("newhead", "zone", back=back)
                self.open = True
                self._resume()
            elif not keep_panel:
                self.task = None
                self.open = open_panel
            self.apply_task_zone()
            self.save()

    def _open_saved(self, name: str) -> None:
        """Open a saved camera's input on its own thread; the picture shows as soon as it gives pictures."""
        inp = dict(self.saved["cameras"][name]["input"])
        self._gen += 1
        gen = self._gen
        self.live, self.cam_error = False, None
        self.connecting = self._connecting_for(inp)
        threading.Thread(target=self._open_input, args=(gen, inp, None), daemon=True, name="camera-open").start()

    @staticmethod
    def _connecting_for(inp: dict) -> dict:
        if inp["kind"] == "phone":
            return {"kind": "phone", "text": "Waiting for the phone…"}
        if inp["kind"] == "stream":
            return {"kind": "stream", "text": f"Checking the stream at {inp['url']}…"}
        return {"kind": "device", "text": f"Opening {inp['name']}…"}

    def _current(self, gen: int) -> bool:
        return gen == self._gen

    def _open_input(self, gen: int, inp: dict, on_live) -> None:  # noqa: C901
        """Keep trying to open the input until it gives pictures (or another camera is chosen). One
        opener at a time (_open_lock): the input helpers replace W.cam."""
        while True:
            with self._open_lock:
                if not self._current(gen):
                    return
                if inp["kind"] == "phone":
                    cam = open_phone()
                    good = wait_phone(cam, 0.5)
                    if good:
                        inp = {"kind": "phone", "model": phone_model(cam)}
                        W.cam_inp, W.cam_desc = inp, f"{cam.w}x{cam.h}"
                    what = ""
                elif inp["kind"] == "stream":
                    try:
                        good, what = open_stream(inp["url"])
                    except Exception as e:  # noqa: BLE001 - keep trying, say why
                        good, what = False, f"{type(e).__name__}: {e}"
                else:
                    listed = list_devices()
                    if SIM and W.sim_device_gone > 0:  # the sim's "unplugged"
                        W.sim_device_gone -= 1
                        listed = [d for d in listed if d != inp["name"]]
                    good, what = open_device(inp["name"]) if inp["name"] in listed else (False, "not listed")
                if good and not self._current(gen):
                    close_cam()  # opened for a camera that is no longer wanted
                    return
            if good:
                break
            if inp["kind"] == "phone":
                continue
            with self.lock:
                if not self._current(gen):
                    return
                self.cam_error = what
            flog(f"camera: {inp} not giving pictures yet ({what})")
            time.sleep(2.0)
        self._went_live(gen, inp, on_live)

    def _went_live(self, gen: int, inp: dict, on_live) -> None:
        with self.lock:
            if not self._current(gen):
                return
            self.connecting, self.cam_error, self.live = None, None, True
            self._zone_too_small()  # a resumed calibration step: now the picture's size is known
        if on_live is not None:
            on_live(inp)
            return
        c = self.camera()
        if c is not None and inp["kind"] == "phone" and inp.get("model") and c["input"].get("model") != inp["model"]:
            flog(f"camera {self.name!r}: a different phone this time: {inp['model']} (saved: {c['input'].get('model')})")
            c["input"]["model"] = inp["model"]
            self.save()
        self._start_zoom(gen)
        self._make_spike(gen)

    def _start_zoom(self, gen: int) -> None:
        """The camera's zoom thread: the input's own plugin (the phone), or its saved plugin."""
        c = self.camera()
        self.zoom_fault = None
        if c is None:
            return
        z = c.get("zoom")
        inp = c["input"]
        if inp["kind"] == "phone":  # rule 1: the phone's own zoom when its browser can zoom
            info, st, why = own_zoom_probe()
            z = {"plugin": info.key} if info is not None and st is not None else None
            if info is not None and st is None:
                self.zoom_fault = f"The phone's zoom didn't answer ({why})."
            if z != c.get("zoom"):
                c["zoom"] = z
                self.save()
        if not z:
            close_zoom()
            return
        info = plugin_info(z["plugin"], inp)
        if info is None or info.cls is None:
            self.zoom_fault = (f"This camera zooms with the {plugin_name(z['plugin'], z)} plugin, but it isn't in the "
                               f"plugins folder ({PLUGIN_FOLDER}).")
            close_zoom()
            return
        if inp["kind"] != "phone":
            st, why = probe_plugin(info)
            if st is None:
                self.zoom_fault = (f"The {info.name} plugin loaded, but the camera didn't answer ({why}). "
                                   "Is the camera on and the relay running?")
                close_zoom()
                return
        if self._current(gen):
            ensure_zoom(z, inp)

    # -- the camera step ----------------------------------------------------------------
    def _task_step(self, step: str) -> dict:
        t = self.task
        if t is None or t["step"] != step:
            raise Refused("That is not the step being set up now.")
        return t

    def a_pad(self, connected: bool = False) -> None:
        t = self._task_step("controller")
        t["pad"] = bool(connected)
        self.go_step("camera")

    def a_input(self, kind: str, name: str = "") -> None:
        """Choose the camera step's input. name (the commands' --name; the phone has no name field on
        the page): the phone is saved under it instead of the suggested one."""
        t = self._task_step("camera")
        if kind not in ("phone", "stream", "device"):
            raise Refused("Choose Phone, Stream address or Capture device.")
        if t["sub"].get("busy"):
            raise Refused("Connecting…")
        if kind == "phone" and name.strip():
            problem = name_problem(name, set(self.saved["cameras"]))
            if problem:
                raise Refused(problem)
        if kind == "phone":
            self.drop_camera()
            self._showing_draft = True
            t["draft"], t["sub"] = {}, {"pick": "phone", "name": name.strip()}
            self._gen += 1
            gen = self._gen
            self.connecting = {"kind": "phone", "text": "Waiting for the phone…"}
            threading.Thread(target=self._open_input, args=(gen, {"kind": "phone"}, self._phone_joined),
                             daemon=True, name="phone-wait").start()
        else:
            t["sub"] = {"pick": kind, "url": DEFAULT_STREAM_URL, "zoom": "none"}
            if kind == "device":
                t["sub"]["devices"] = list_devices()

    def a_devices(self) -> None:
        t = self._task_step("camera")
        if t["sub"].get("pick") == "device" and not t["sub"].get("busy"):
            t["sub"]["devices"] = list_devices()

    def _phone_joined(self, inp: dict) -> None:
        """The phone of the camera step connected: save the camera at once (a reload half way reopens
        the missing steps), its own zoom, then on to the safe zone."""
        with self.lock:
            t = self.task
            if t is None or t["step"] != "camera" or t["sub"].get("pick") != "phone":
                return
            info, st, why = own_zoom_probe()
            zoom = {"plugin": info.key} if info is not None and st is not None else None
            wanted = t["sub"].get("name") or ""
            name = wanted if wanted and not name_problem(wanted, set(self.saved["cameras"])) \
                else suggest_name(inp, zoom, set(self.saved["cameras"]))
            t["draft"] = {"input": inp, "zoom": zoom, "name": name}
            t["sub"]["msg"] = f"Phone connected: {inp['model']}"
            self._save_draft()
            gen = self._gen
        self._later(0.9, t, lambda: self._on_to_zone(t))
        self._start_zoom(gen)
        self._make_spike(gen)

    def _later(self, secs: float, t: dict, fn) -> None:
        def go():
            time.sleep(secs)
            with self.lock:
                if self.task is t:
                    fn()
        threading.Thread(target=go, daemon=True, name="later").start()

    def _on_to_zone(self, t: dict) -> None:
        """The camera step's input connected and was saved: on to the safe zone (still at that step)."""
        if t["step"] == "camera":
            self.go_step("zone")

    def _draft_saved(self, t: dict) -> bool:
        """The camera being set up in this task connected and is saved (it is in the saved file)."""
        return bool(t["draft"].get("name")) and t["draft"]["name"] in self.saved["cameras"]

    def _save_draft(self) -> None:
        """The camera step is done: the camera is saved (no heads yet) and in use."""
        d = self.task["draft"]
        self.saved["cameras"][d["name"]] = {"input": d["input"], "zoom": d["zoom"], "heads": {}}
        self.saved["last_used"] = d["name"]
        self.name = d["name"]
        self._showing_draft = False
        self.save()

    def a_connect(self, kind: str, url: str = "", device: str = "", zoom: str = "none", name: str = "",
                  name_given: bool = True) -> None:
        """Connect the stream / capture device of the camera step's form."""
        t = self._task_step("camera")
        sub = t["sub"]
        if sub.get("busy"):
            raise Refused("Connecting…")
        sub.update(pick=kind, url=url or sub.get("url", ""), device=device, zoom=zoom or "none", name=name)
        sub["error"] = ""
        if kind == "stream" and not url.strip().startswith(("http://", "https://")):
            sub["error"] = "Start with http:// or https://"
            raise Refused(sub["error"])
        if kind == "device" and not device:
            sub["error"] = "Choose a device."
            raise Refused(sub["error"])
        plugin = None
        if zoom and zoom != "none":
            plugin = zoom_mod.find(zoom)
            if plugin is None or plugin.cls is None:
                sub["error"] = f"The {zoom} zoom plugin isn't in the plugins folder ({PLUGIN_FOLDER})."
                raise Refused(sub["error"])
        inp = {"kind": "stream", "url": url.strip()} if kind == "stream" else {"kind": "device", "name": device}
        if not name.strip() and name_given is False:  # the commands: no --name = the suggested one
            name = suggest_name(inp, {"plugin": plugin.key, "name": plugin.name} if plugin else None,
                                set(self.saved["cameras"]))
            sub["name"] = name
        problem = name_problem(name, set(self.saved["cameras"]))
        if problem:
            sub["error"] = problem
            raise Refused(problem)
        t["draft"] = {"input": inp, "zoom": {"plugin": plugin.key, "name": plugin.name} if plugin else None,
                      "name": name.strip()}
        sub["busy"] = True
        sub["msg"] = self._connecting_for(inp)["text"]
        self.drop_camera()
        self._showing_draft = True
        self._gen += 1
        gen = self._gen
        self.connecting = self._connecting_for(inp)
        threading.Thread(target=self._connect_form, args=(gen, t, inp, plugin), daemon=True,
                         name="camera-connect").start()

    def _connect_form(self, gen: int, t: dict, inp: dict, plugin) -> None:
        sub = t["sub"]
        with self._open_lock:
            if not self._current(gen):
                return
            if inp["kind"] == "stream":
                good, what = open_stream(inp["url"])
                fail = (f"Can't reach the stream: nothing answered at {inp['url']} ({what}). "
                        "Is the camera relay running, and is the address right?")
            else:
                good, what = open_device(inp["name"])
                fail = f'"{inp["name"]}" is listed but didn\'t give pictures ({what}).'
            if good and not self._current(gen):
                close_cam()
                return
        with self.lock:
            if not self._current(gen) or self.task is not t:
                return
            if not good:
                sub.update(busy=False, msg="", error=fail)
                self.connecting = None
                return
            self.connecting, self.live = None, True
            sub["msg"] = f"Getting pictures: {what}" if inp["kind"] == "stream" else f"{inp['name']}: {what}"
        if plugin is not None:
            with self.lock:
                sub["msg"] = f"Connecting to the camera through the {plugin.name} plugin…"
            st, why = probe_plugin(plugin)
            with self.lock:
                if self.task is not t:
                    return
                if st is None:
                    sub.update(busy=False, msg="", error=f"The {plugin.name} plugin loaded, but the camera didn't "
                                                         f"answer ({why}). Is the camera on and the relay running?")
                    return
                sub["msg"] = f"{plugin.name} · zoom {st['min_x']:.1f}x–{st['max_x']:.1f}x, now at {st['x']:.1f}x"
        with self.lock:
            if self.task is not t:
                return
            sub["busy"] = False
            self._save_draft()
        self._later(0.9, t, lambda: self._on_to_zone(t))
        self._start_zoom(gen)
        self._make_spike(gen)

    def a_input_back(self) -> None:
        t = self._task_step("camera")
        if t["sub"].get("busy"):
            raise Refused("Connecting…")
        if self._showing_draft:  # the picture was the new input's: it goes
            self.drop_camera()
            self._showing_draft = False
        t["draft"], t["sub"] = {}, {}

    def a_back(self) -> None:
        """The setup's back arrow (kinds first / new / newhead), one step back, never asked:
        calibration -> the safe zone (asking; a zone set in this task is kept until it is set again or
        skipped); the safe zone -> the camera being set up is removed (saved file too) and the camera step's
        list of inputs shows (newhead: leaves to the Cameras list, nothing removed); a QR code or an input's
        form -> the list of inputs; the list of inputs -> the Cameras list (new) / the controller step (first).
        The head step: back from the controller step (first) / the camera step's list (new) goes to it only
        when the head is not there now; the head step itself is a first step (new: the Cameras list)."""
        with self.lock:
            t = self.task
            if t is None or t["kind"] not in self.SETUP_KINDS or t["step"] == "saved":
                raise Refused("There is no step to go back to.")
            sub, step = t["sub"], t["step"]
            if step == "head":
                if t["kind"] == "first":
                    raise Refused("There is no step to go back to.")
                self.a_cameras()
                return
            if step == "controller":
                if W.head is not None:
                    raise Refused("There is no step to go back to.")
                self.go_step("head")
                return
            if step == "camera":
                if sub.get("busy") or self._draft_saved(t):
                    raise Refused("Connecting…")
                if sub.get("pick"):
                    self.a_input_back()
                elif t["kind"] == "first":
                    self.go_step("controller")
                elif t["kind"] == "new" and W.head is None:
                    self.go_step("head")
                else:
                    self.a_cameras()
                return
            if step == "zone":
                if sub.get("phase") == "drive":
                    raise Refused("Moving…")
                if t["kind"] == "newhead":
                    self.a_cameras()
                    return
                self._remove_draft(t)
                for k in ("zone", "cal", "calPending", "calAfterZone", "resumed", "resume_cal"):
                    t.pop(k, None)
                t["draft"] = {}
                self.go_step("camera")
                return
            # the calibration step
            if sub.get("phase") == "run":
                raise Refused("Measuring…")
            if sub.get("phase") == "result":
                raise Refused("There is no step to go back to.")
            t.pop("calAfterZone", None)
            t.pop("calPending", None)
            self.go_step("zone")

    def _remove_draft(self, t: dict) -> None:
        """The camera being set up in this task goes: from the saved file (its safe zones with it), and its
        picture; no camera is in use then (_restore_prev puts the one before the setup back)."""
        name = t["draft"].get("name")
        self.stop("the camera being set up removed")
        self.drop_camera()
        self._showing_draft = False
        if name in self.saved["cameras"]:
            del self.saved["cameras"][name]
            flog(f"camera {name!r} removed: it was not set up yet")
        if self.name == name:
            self.name = None
        if self.saved.get("last_used") == name:
            self.saved["last_used"] = None
        self.save()

    def _restore_prev(self, t: dict) -> None:
        """Leaving an unfinished new camera: the camera in use before the setup is in use again (none if there
        was none; a setup resumed after a restart does not know it: the first saved camera)."""
        if "prev" in t:
            prev = t["prev"] if t["prev"] in self.saved["cameras"] else None
        else:
            prev = next(iter(ordered_names(self.saved)), None)
        if prev is not None and self.name == prev and (self.live or self.connecting) and not self._showing_draft:
            return  # still in use: nothing replaced it
        self.drop_camera()
        self._showing_draft = False
        self.name = prev
        if prev is not None:
            self.saved["last_used"] = prev
            self.save()
            self._open_saved(prev)

    def a_to_zone(self) -> None:
        self._task_step("camera")
        if not self.live:
            raise Refused("Waiting for the phone…")
        self.go_step("zone")

    # -- the safe zone step ---------------------------------------------------------------
    EDGES = (("top", 1), ("bottom", 1), ("left", 0), ("right", 0))

    def a_zone_go(self) -> None:
        t = self._task_step("zone")
        self._need_head()
        self._need_live()
        self.stop("setting the safe zone")
        self._stop_evt.clear()
        t["sub"] = {"phase": "drive", "i": 0, "got": {}}
        self.apply_task_zone()

    def a_zone_skip(self) -> None:
        t = self._task_step("zone")
        if not self.is_setup():
            raise Refused("Cancel instead: this camera keeps its safe zone.")
        t["zone"] = None
        self._after_zone()

    def a_edge(self) -> None:
        t = self._task_step("zone")
        sub = t["sub"]
        if sub.get("phase") != "drive":
            raise Refused("Start setting the safe zone first.")
        self._need_head()
        h = self.head
        p = h.wait_rest(0)
        if h.air_rate() != (0.0, 0.0) or self.head_view()["moving"]:
            raise Refused("Moving…")
        if p is None:
            raise Refused("The head has not said where it is yet.")
        key, axis = self.EDGES[sub["i"]]
        sub["got"][key] = round(p[axis], 1)
        sub["i"] += 1
        if sub["i"] < len(self.EDGES):
            return
        g = sub["got"]
        t["zone"] = {"tilt": [min(g["bottom"], g["top"]), max(g["bottom"], g["top"])],
                     "pan": [g["right"], g["left"]], "set": today()}
        self._after_zone()

    def a_zone_cancel(self) -> None:
        t = self._task_step("zone")
        self.stop("safe zone cancelled")
        t["sub"] = {"phase": "ask"}
        if t.get("calAfterZone"):
            self.go_step("cal")
        self.apply_task_zone()

    def a_zone_remove(self) -> None:
        t = self._task_step("zone")
        if t["kind"] != "redo-zone":
            raise Refused("Skip it instead.")
        t["zone"] = None
        t["zoneMsg"] = "Safe zone removed: the head may point anywhere."
        self._finish()

    def _after_zone(self) -> None:
        t = self.task
        c = self.camera()
        if c is not None and "zone" in t:  # saved at once: quitting before the calibration keeps it
            e = c.setdefault("heads", {}).setdefault(W.head_key, {"calibration": None, "safe_zone": None})
            e["safe_zone"] = t["zone"]
            self.save()
        self.apply_task_zone()
        if t["kind"] == "redo-zone" and not t.get("calAfterZone"):
            self._finish()
            return
        self.go_step("cal")

    # -- the calibration step ---------------------------------------------------------------
    def a_cal_go(self) -> None:
        t = self._task_step("cal")
        if t["sub"].get("phase") == "run":
            raise Refused("Measuring…")
        if t["sub"].get("phase") == "small":
            raise Refused("Safe zone too small")
        self._need_head()
        self._need_live()
        c = self.camera()
        if c is None:
            raise Refused("No camera yet.")
        if self._zone_too_small():
            raise Refused("Safe zone too small")
        self.stop("calibration")
        self._stop_evt.clear()
        zc = W.zoom if c.get("zoom") else None
        cal = calibrator(c["input"], zc, cancel=self._stop_evt.is_set, head=self.head)
        names = [s.rstrip("…") for s in cal.steps()]
        t["sub"] = {"phase": "run", "all": names, "done": [], "total": len(names)}
        t.pop("calPending", None)
        self.apply_task_zone()
        self.moving_by_itself = "the calibration"
        threading.Thread(target=self._calibrate, args=(t, c, cal, W.cam.flip), daemon=True, name="calibrate").start()

    def _calibrate(self, t: dict, c: dict, cal, flip0: tuple[bool, bool]) -> None:
        """`flip0`: the flip on the pictures while it measures (the direction in force)."""
        sub = t["sub"]

        def begin(what: str) -> None:
            with self.lock:
                i = len(sub["done"])
                if i < len(sub["all"]):
                    sub["all"][i] = what.rstrip("…")

        def step(s) -> None:
            with self.lock:
                sub["done"].append(s.result)
        try:
            res = cal.run(on_begin=begin, on_step=step)
        except KeyboardInterrupt:
            res = None
        except Exception as e:  # noqa: BLE001
            flog(f"calibration: {e!r}")
            res = None
            with self.lock:
                sub["reason"] = str(e)
        finally:
            self.moving_by_itself = None
            try:
                self.head.stop()
            except Exception:  # noqa: BLE001
                pass
        if self._stop_evt.is_set():
            res = None  # Stop came while it ran: whatever it returned, nothing was measured
            sub.pop("reason", None)
        with self.lock:
            if self.task is not t:
                return
            if res is None and not sub.get("reason"):
                sub["phase"] = "stopped"
                return
            # the three results (CALIBRATION-RESULTS-PLAN.md): what passed is kept, the rest uses the
            # average values; the reason a part failed stays in the log only
            if res is not None:
                log_calibration(res)
                direction = self._direction(res, flip0)
                out = res.calibration(direction)
                passed = res.passed()
            else:  # it could not run at all (the head lost, no pictures): nothing passed
                direction, out, passed = None, {"default": True}, {"direction": False, "scale": False, "delay": False}
            if not out.get("default") and c["input"]["kind"] == "phone" and c["input"].get("model"):
                out["phone"] = c["input"]["model"]
            results = [
                {"what": "Camera direction", "ok": passed["direction"], "value": direction["name"] if direction else ""},
                {"what": "Picture scale", "ok": passed["scale"], "value": "",
                 "rough": bool(passed["scale"] and res is not None and res.rough)},  # amber: a dot, not a tick
                {"what": "Picture delay", "ok": passed["delay"],
                 "value": f"{res.picture_shift_s:.2f} s" if passed["delay"] else ""}]
            n = sum(passed.values())
            flog("calibration: results " + json.dumps(passed) + f" ({n} of 3)"
                 + (f"; the scale rough, from the {res.rough} sweep" if res is not None and res.rough else ""))
            if n == 3:
                t["cal"], t["calResults"] = out, results
                t["calMsg"] = CAL_LINE_ROUGH if res.rough else CAL_LINE_ALL
                self._finish()
                return
            prev = calibration_kind(calibration_on(c, W.head_key)) != "none"
            sub.pop("reason", None)
            sub.update({"phase": "result", "results": results, "passed": n, "prev": prev,
                        "line": CAL_LINE_SOME.format(n=n) if n else CAL_LINE_NONE, "tip": CAL_TIP})
            t["calPending"] = out

    @staticmethod
    def _direction(res, flip0: tuple[bool, bool]) -> dict | None:
        """The calibration's "direction" field, None when the run could not tell it (sideways, or not
        measured): then it is not saved (normal). The run measured the pictures as they were shown (with
        `flip0`), so the camera's own direction is flip0 plus what the run found."""
        from .orient import flip_name
        o = res.orient
        if o is None or not o.ok:
            flog(f"calibration: direction not measured by this run ({o.msg if o else 'not measured'})")
            return None
        flip = (flip0[0] != o.flip[0], flip0[1] != o.flip[1])
        flog(f"calibration: direction {flip_name(flip)} (pictures shown with {flip_name(flip0)}; {o.msg})")
        return {"flip": list(flip), "name": flip_name(flip)}

    def a_cal_continue(self) -> None:
        """Continue after a run that measured less than all three: keep what passed, the rest average
        values (first setup: finishes it; later: closes the step). Not offered when the camera already
        has a calibration on this head (rule 6: Keep the previous calibration instead)."""
        t = self._task_step("cal")
        sub = t["sub"]
        if sub.get("phase") != "result":
            raise Refused("Run the calibration first.")
        if sub.get("prev"):
            raise Refused("Start again, or keep the previous calibration.")
        t["cal"] = t.pop("calPending", {"default": True})
        t["calMsg"], t["calResults"] = sub["line"], sub["results"]
        self._finish()

    def a_cal_keep(self) -> None:
        """Keep the previous calibration after a run that measured less than all three: the saved file is
        not touched, the step closes."""
        t = self._task_step("cal")
        sub = t["sub"]
        if sub.get("phase") != "result":
            raise Refused("Run the calibration first.")
        if not sub.get("prev"):
            raise Refused("There is no previous calibration to keep.")
        t.pop("calPending", None)
        flog("calibration: the previous calibration kept")
        self.end_task()

    def a_cal_skip(self) -> None:
        t = self._task_step("cal")
        if not self.is_setup():
            raise Refused("Cancel instead: this camera keeps its calibration.")
        if t["sub"].get("phase") == "run":
            raise Refused("Measuring…")
        t["cal"] = {"default": True}
        t["calMsg"] = "Skipped. Using average values for now."
        self._finish()

    def a_zone_again(self) -> None:
        t = self._task_step("cal")
        t["calAfterZone"] = True
        t["step"] = "zone"
        t["sub"] = {"phase": "ask"}
        self.a_zone_go()

    def a_look_again(self) -> None:
        if W.head is not None and (f := W.head.fault) is not None and f.kind == "lost":
            self._head_lost(f.reason)  # a driver that lost its connection: closed, and a new look at once
        if self.head_state != "found":
            with self.lock:
                self.head_state = "idle"
            self.look_for_head()

    # -- a head driver that lost its connection for good (HeadDriver.lost) --------------------
    LOOK_AGAIN_S = 5.0  # how often to look for a lost head again (calm: each look opens the driver anew)

    def _watch_head(self) -> None:
        """Notice a driver whose connection is gone for good and close it; whenever there is no head (never
        found, not found again, or lost) look for it again (through the loader: a new driver) every
        LOOK_AGAIN_S until it is found. No motion is sent: the
        head comes back stopped, nothing resumes, the safe zone applies again (adopt_head)."""
        while True:
            time.sleep(1.0)
            try:
                h = W.head
                if h is not None and (f := h.fault) is not None and f.kind == "lost":
                    self._head_lost(f.reason)
                elif (W.head is None and self.head_state == "not found"  # any reason: never found, lost, ...
                      and time.time() - self._last_look >= self.LOOK_AGAIN_S):  # (not while a look runs)
                    self._last_look = time.time()
                    with self.lock:
                        self.head_state = "idle"
                    self.look_for_head()
            except Exception as e:  # noqa: BLE001
                flog(f"head watch: {e!r}")

    def _head_lost(self, why: str) -> None:
        with self.lock:
            h = W.head
            if h is None or self._losing:  # the watcher and "Look again" may both get here
                return
            self._losing, self.lost_reason = True, why
        flog(f"head: connection lost for good ({why}): closing the driver, looking for it again")
        if not SIM:
            try:
                W.head_saved[W.head_key] = h.remember()  # the new driver re-opens the same head (e.g. the stored units)
            except Exception as e:  # noqa: BLE001
                flog(f"head remember after the loss: {e!r}")
        self.stop("the head's connection was lost")  # any follow, jog, zone drive or calibration ends here
        with self.lock:
            sp, self.spike = self.spike, None
            W.head, self.safe, self._safe_for = None, None, None
            self.head_state, self.head_where, self.head_why = "not found", "", why
            self._last_look = time.time()
        if sp is not None:
            try:
                sp.close()  # every goal, the lock and the stick end with it: nothing resumes
            except Exception as e:  # noqa: BLE001
                flog(f"tracking controller close: {e!r}")
        try:
            h.close()
        except Exception as e:  # noqa: BLE001
            flog(f"head close after the loss: {e!r}")
        finally:
            self._losing = False

    # -- finishing a task ---------------------------------------------------------------
    def _finish(self) -> None:
        t = self.task
        c = self.camera()
        if c is None:
            return
        hk = W.head_key
        if self.is_setup():
            was = (c.get("heads") or {}).get(hk)
            keep = {k: was[k] for k in CAMERA_DELAY_KEYS if k in was} if isinstance(was, dict) else {}
            c.setdefault("heads", {})[hk] = {"calibration": t.get("cal", {"default": True}),
                                             "safe_zone": t.get("zone"), **keep}
            label = head_texts()[0]
            msg = f'Saved "{self.name}" for the {label}.' if t["kind"] == "newhead" else f'Saved as "{self.name}".'
        else:
            e = c.setdefault("heads", {}).setdefault(hk, {"calibration": {"default": True}, "safe_zone": None})
            if "zone" in t:
                e["safe_zone"] = t["zone"]
            if "cal" in t:
                e["calibration"] = t["cal"]
            msg = "Safe zone saved." if t["kind"] == "redo-zone" else "Saved."
        new = picture_delay_of(t.get("cal"))
        if new is not None:  # a measured delay becomes classic's (CAMERA-DELAY-PLAN.md point 4), also over a hand-set one
            old = c["heads"][hk].pop("followDelayS", None)
            if old is not None:
                flog(f'calibration: "{self.name}" followDelayS {float(old):.3f} s removed: classic now uses the '
                     f"calibration's {new:.3f} s")
        self.saved["last_used"] = self.name
        self.save()
        t["step"], t["sub"] = "saved", {}
        t["msg"] = " ".join(m for m in (t.get("calMsg"), t.get("zoneMsg"), msg) if m)
        self.apply_task_zone()
        self._apply_calibration()
        self._later(1.6, t, self.end_task)

    def _apply_calibration(self) -> None:
        """The tracking controller uses the camera's calibration on this head (after it changed)."""
        sp = self.spike
        if sp is None:
            return
        cal = self.calibration_in_use()
        sp.optics = optics_for(cal, sp.zoom)
        sp.cal_note = cal_note(cal, self.cal_extra, fixed=sp.zoom is None)
        sp.picture_delay_s = picture_delay_of(cal)
        sp.command_delay_s = command_delay_of(cal)
        sp.cal_delays = cal_delays_of(cal)
        self._apply_direction(sp, cal)

    @staticmethod
    def _apply_direction(sp, cal: dict | None) -> None:
        """The camera's pictures get the direction saved with its calibration on this head."""
        flip = direction_of(cal)
        if sp.cam.flip != flip:
            from .orient import flip_name
            flog(f"camera direction: {flip_name(flip)} (from its calibration)")
        sp.cam.flip = flip

    def end_task(self) -> None:
        """A task is over: back to the Cameras face if it came from there (or was a single redo step),
        else fold the panel away."""
        with self.lock:
            t = self.task
            if t is not None and t["step"] in ("zone", "cal") and (t["sub"].get("phase") in ("drive", "run")):
                self.stop("task closed")
            self.task = None
            self.open = bool(t and (t.get("back") or t["kind"] not in self.SETUP_KINDS))
            self.apply_task_zone()

    def a_close_task(self) -> None:
        t = self.task
        if t is not None and t["kind"] in self.SETUP_KINDS and t["step"] != "saved":
            raise Refused("Finish the steps first.")
        self.end_task()

    def a_cameras(self) -> None:
        """The "‹ Cameras" link (adding a camera, setting one up for this head): leave the task. Adding a
        camera that has connected (and so is saved) but is not set up yet: it is removed (the page asks first),
        and the camera in use before the setup is in use again."""
        with self.lock:
            t = self.task
            if t is not None and t["kind"] == "first":
                raise Refused("Finish the steps first.")
            self.stop("back to the cameras")
            if t is not None and t["kind"] == "new" and t["step"] != "saved":
                if self._draft_saved(t):
                    self._remove_draft(t)
                self._restore_prev(t)  # leaving an unfinished new camera: back to the one in use before
            self.task = None
            self.open = True
            self.apply_task_zone()

    # -- the Cameras face ---------------------------------------------------------------
    def a_expand(self) -> None:
        self.open = True

    def a_collapse(self) -> None:
        self.open = False

    def a_lock_model(self, model: str) -> None:
        """The lock's model, "heavy" or "light" (the page's first-start dialog and Settings; ./smart-tracker
        lock-model): written to settings.json lockModel with its default frame size (the first time also the default
        pictures per second), the lock's worker started with it. A change stops whatever is going on, as Stop does (the
        lock is dropped), and reloads the worker; the same model: nothing."""
        from . import lockmodel
        if model not in lockmodel.MODELS:
            raise Refused(f'The lock model is "heavy" or "light", not "{model}".')
        if lockmodel.chosen() and lockmodel.settings_choice()[0] == model:
            return
        new = {"lockModel": model, "lockPictureSize": lockmodel.sizes(model)[0]}
        if not lockmodel.chosen():
            from .stick import SETTINGS_PATH, load_settings
            rate = load_settings(SETTINGS_PATH)["maxPictureRate"]  # the default, or the file's own
            new["maxPictureRate"] = int(rate) if rate == int(rate) else rate
        else:
            self.stop("changing the lock model")
        self._use_lock(new, "The lock model")

    def a_frame_size(self, size: int) -> None:
        """The lock model's frame size (the page's Advanced options): settings.json lockPictureSize, one the model in
        use has on this Mac. A change stops whatever is going on and reloads the worker, as a change of model does."""
        from . import lockmodel
        model, now, _ = lockmodel.settings_choice()
        offered = lockmodel.sizes(model)
        if isinstance(size, bool) or size not in offered:
            raise Refused(f"The {model} lock's frame size is {' or '.join(map(str, offered))} on this Mac, not {size}.")
        if not lockmodel.chosen():
            raise Refused("Choose the lock model first.")
        if size == now:
            return
        self.stop("changing the frame size")
        self._use_lock({"lockPictureSize": int(size)}, "The frame size")

    def _use_lock(self, new: dict, what: str) -> None:
        """Settings of the lock's worker written to settings.json, the worker (re)started with them."""
        from . import lock_dam_live
        from .setsetting import set_key
        from .stick import SETTINGS_PATH
        try:
            for k, v in new.items():
                set_key(SETTINGS_PATH, k, v)
        except (ValueError, OSError) as e:
            raise Refused(f"{what} could not be saved: {e}.") from None
        flog("lock: " + ", ".join(f"{k} {v}" for k, v in new.items()))
        lock_dam_live.use_model(log=flog)

    def a_picture_rate(self, rate: int) -> None:
        """Pictures per second while a lock runs (the page's Advanced options): settings.json maxPictureRate, one of
        those this Mac offers. The tracker reads it within a second."""
        from . import controller, lockmodel
        from .setsetting import set_key
        if isinstance(rate, bool) or rate not in lockmodel.rates():
            raise Refused(f"Pictures per second is {' or '.join(map(str, lockmodel.rates()))} on this Mac, not {rate}.")
        try:
            set_key(controller.SETTINGS_PATH, "maxPictureRate", int(rate))
        except (ValueError, OSError) as e:
            raise Refused(f"Pictures per second could not be saved: {e}.") from None

    def a_look_for(self, text: str) -> None:
        """settings.json lockLookFor, what the detector looks for (the page's Settings): the words between commas,
        trimmed, empty ones dropped, saved joined with ", "; none left is refused. The tracker reads it within a second."""
        from . import controller
        from .lockon import look_for_words
        from .setsetting import set_key
        words = look_for_words(str(text))
        if not words:
            raise Refused("Type at least one thing to look for.")
        try:
            set_key(controller.SETTINGS_PATH, "lockLookFor", ", ".join(words))
        except (ValueError, OSError) as e:
            raise Refused(f"Look for could not be saved: {e}.") from None

    def a_pick(self, name: str) -> None:
        self._refuse_if_task()
        if name == self.name:
            return
        self.use_camera(name, keep_panel=True, back=True)

    def a_add(self) -> None:
        self._refuse_if_task()
        self.stop("adding a camera")
        # the head step only when the head is not there now (HEAD-STEP-PLAN.md decision 1)
        self.task = {"kind": "new", "step": "camera" if W.head is not None else "head", "sub": {}, "draft": {},
                     "back": True, "prev": self.name}  # the camera in use before: in use again if this one is not kept
        self.open = True

    def a_zone_change(self) -> None:
        self._refuse_if_task()
        self._need_head()
        if head_entry(self.camera(), W.head_key) is None:
            return self.a_setup_head()
        self.stop("changing the safe zone")
        self.task = self._new_task("redo-zone", "zone")
        self.open = True
        self.apply_task_zone()

    def a_cal_run(self) -> None:
        self._refuse_if_task()
        self._need_head()
        if head_entry(self.camera(), W.head_key) is None:
            return self.a_setup_head()
        self.stop("calibrating again")
        self.task = self._new_task("redo-cal", "cal")
        self.open = True
        self.go_step("cal")

    def a_setup_head(self) -> None:
        self._refuse_if_task()
        self._need_head()
        self.stop("setting up for this head")
        self.task = self._new_task("newhead", "zone", back=True)
        self.open = True
        self._resume()
        self.apply_task_zone()

    def a_rename(self, new: str, old: str | None = None) -> None:
        self._refuse_if_task()
        old = old or self.name
        if old not in self.saved["cameras"]:
            raise Refused(f'There is no camera called "{old}".')
        v = (new or "").strip()
        if v == old:
            return
        problem = name_problem(v, set(self.saved["cameras"]) - {old})
        if problem:
            raise Refused(problem)
        self.saved["cameras"] = {(v if k == old else k): c for k, c in self.saved["cameras"].items()}
        if self.saved.get("last_used") == old:
            self.saved["last_used"] = v
        if self.name == old:
            self.name = v
        self.save()

    def a_delete(self, name: str | None = None) -> None:
        self._refuse_if_task()
        name = name or self.name
        if name not in self.saved["cameras"]:
            raise Refused(f'There is no camera called "{name}".')
        del self.saved["cameras"][name]
        if self.saved.get("last_used") == name:
            self.saved["last_used"] = None
        self.save()
        if name != self.name:
            return
        self.stop("camera deleted")
        self.drop_camera()
        self.name = None
        rest = ordered_names(self.saved)
        if not rest:
            self.home()
            return
        self.use_camera(rest[0], keep_panel=True, back=True)
        self.open = True

    def a_camera_set(self, name: str, key: str, value) -> None:
        """The follow's picture delay for camera NAME on the head in use (./smart-tracker camera set):
        value in s (0 < value <= CAMERA_DELAY_MAX_S), or 0 / "default" = not set (the default). Also while
        tracking: the tracking controller reads it again within a second (Spike.camera_delays)."""
        c = self.saved["cameras"].get(name)
        if c is None:
            raise Refused(f'There is no camera called "{name}".')
        if key not in CAMERA_DELAY_KEYS:
            raise Refused(f"{key} is not one of {', '.join(CAMERA_DELAY_KEYS)}.")
        if isinstance(value, str) and value.strip().lower() == "default":
            v = 0.0
        else:
            try:
                v = float(value)
            except (TypeError, ValueError):
                v = math.nan
            if isinstance(value, bool) or not math.isfinite(v) or v < 0 or v > CAMERA_DELAY_MAX_S:
                raise Refused(f"{key} takes seconds from 0 to {CAMERA_DELAY_MAX_S:g} (0 or default = the default), "
                              f"not {value}.")
        e = (c.get("heads") or {}).get(W.head_key)
        if head_entry(c, W.head_key) is None:
            raise Refused(f'"{name}" is not set up on the {W.head_key} head yet: finish its setup first.')
        old = e.get(key)
        if v > 0:
            e[key] = round(v, 4)
        else:
            e.pop(key, None)
        self.save()
        flog(f'camera "{name}" on {W.head_key}: {key} '
             f'{f"{float(old):.3f} s" if old is not None else "not set"} -> {f"{v:.3f} s" if v > 0 else "not set"}')

    # -- the safe zone and the calibration without driving (the commands) ----------------
    def a_zone_set(self, tilt: list, pan: list) -> None:
        """The safe zone from numbers (./smart-tracker safe-zone set): answers the zone step of the
        task being set up, or changes the current camera's zone."""
        z = {"tilt": [float(min(tilt)), float(max(tilt))], "pan": [float(pan[0]), float(pan[1])], "set": today()}
        self._end_if_saved()
        t = self.task
        if t is not None:
            if t["step"] != "zone":
                raise Refused("Finish or cancel what is being set up first.")
            t["zone"] = z
            self._after_zone()
            return
        if self.camera() is None:
            raise Refused("No camera yet.")
        if head_entry(self.camera(), W.head_key) is None:  # new on this head: the calibration step is next
            self.task = self._new_task("newhead", "zone")
            self.task["zone"] = z
            self._after_zone()
            return
        self.task = self._new_task("redo-zone", "zone")
        self.task["zone"] = z
        self._finish()
        self.end_task()

    def a_zone_clear(self) -> None:
        self._end_if_saved()
        t = self.task
        if t is not None:
            if t["step"] != "zone":
                raise Refused("Finish or cancel what is being set up first.")
            t["zone"] = None
            if t["kind"] == "redo-zone":
                t["zoneMsg"] = "Safe zone removed: the head may point anywhere."
            self._after_zone()
            return
        if self.camera() is None:
            raise Refused("No camera yet.")
        if head_entry(self.camera(), W.head_key) is None:  # new on this head: the calibration step is next
            self.task = self._new_task("newhead", "zone")
            self.task["zone"] = None
            self._after_zone()
            return
        self.task = self._new_task("redo-zone", "zone")
        self.task["zone"] = None
        self.task["zoneMsg"] = "Safe zone removed: the head may point anywhere."
        self._finish()
        self.end_task()

    def a_calibrate(self, skip: bool = False) -> None:
        """./smart-tracker calibrate [--skip]: the calibration step of the task being set up, or the
        current camera's calibration again."""
        self._end_if_saved()
        t = self.task
        if t is None:
            if self.camera() is None:
                raise Refused("No camera yet.")
            self._need_head()
            if head_entry(self.camera(), W.head_key) is None:
                raise Refused("Set the safe zone first (./smart-tracker safe-zone set or safe-zone clear).")
            self.task = self._new_task("redo-cal", "cal")
            self.go_step("cal")
            t = self.task
        elif t["step"] == "zone" and t["kind"] in self.SETUP_KINDS:
            raise Refused("Set the safe zone first (./smart-tracker safe-zone set or safe-zone clear).")
        elif t["step"] != "cal":
            raise Refused("Finish or cancel what is being set up first.")
        if skip:
            if t["kind"] == "redo-cal":
                t["cal"] = {"default": True}
                t["calMsg"] = "Skipped. Using average values for now."
                self._finish()
                return
            self.a_cal_skip()
            return
        if t["sub"].get("phase") == "small":
            raise Refused("Safe zone too small: calibration needs about {} by {} degrees, the safe zone is {} by {}."
                          .format(*t["sub"]["need"], *t["sub"]["have"]))
        self.a_cal_go()

    # -- the command row --------------------------------------------------------------------
    def _no_tracker_reason(self) -> str:
        """Why there is no tracking controller: the real reason (no camera, no head, still loading)."""
        if not self.live:
            if self.name is None:
                return "No camera yet."
            # a saved camera reconnecting: what the picture says meanwhile ("Checking the stream at …")
            return (self.connecting or {}).get("text") or "Waiting for the picture…"
        if W.head is None:
            return no_head_text(self.head_why)
        return "Starting the tracker…"

    def say(self, text: str, heard: str | None = None) -> dict | None:
        """Typed or spoken: the sentence -> one command (smart_tracker/commands.py interpret), carried out. -> the
        command line."""
        from . import commands
        if self.spike is None:
            raise Refused(self._no_tracker_reason())
        if self.spike.loading:
            raise Refused(LOADING)  # nothing on the page: no command line, nothing queued (it says it is loading)
        self.pending = {"text": text, "heard": heard, "t": time.time()}
        try:
            cmd = commands.interpret(text)
        except Refused as e:  # no key, OpenAI not reached, the key refused: that sentence is the line
            self.failed(str(e), text, heard)
            raise
        finally:
            self.pending = None
        return self.do(cmd, text, heard)

    def failed(self, sentence: str, text: str | None = None, heard: str | None = None) -> None:
        """A sentence could not be worked out (or a recording not heard): the command line says why."""
        flog(f"command {text!r}: {sentence}")
        sp = self.spike
        if sp is not None:
            self.last_cmd = {"text": text, "heard": heard, "msg": sentence, "t": time.time(), "prev_job": sp.last_job,
                             "command": None, "kind": "error"}

    def do(self, cmd, text: str | None = None, heard: str | None = None) -> dict | None:
        """Carry one command out (smart_tracker/commands.py execute; POST /command {"command"} comes here directly).
        -> the command line. Raises Refused (a plain sentence) when it can't be done at all; that sentence
        is the command line then too."""
        from . import commands
        sp = self.spike
        if sp is not None and sp.loading:
            raise Refused(LOADING)  # nothing on the page: no command line, nothing queued (it says it is loading)
        prev = sp.last_job if sp is not None else None
        try:
            msg = commands.execute(self, cmd, text)
        except Refused as e:
            flog(f"command {cmd.view()} ({text!r}): refused: {e}")
            if self.spike is not None:
                self.last_cmd = {"text": text, "heard": heard, "msg": str(e), "t": time.time(), "prev_job": prev,
                                 "command": cmd, "kind": "error"}
            raise
        flog(f"command {cmd.view()} ({text!r}): {msg}")
        self.last_cmd = {"text": text, "heard": heard, "msg": msg, "t": time.time(), "prev_job": prev, "command": cmd}
        return self.command_view()

    def lock_at(self, x: float, y: float, via: str = "click") -> str:
        """Click on the picture (or RT at the crosshair): lock on to what is there. Its answer shows
        in the command line on the picture (command_view)."""
        sp = self.spike
        if sp is None:
            raise Refused(self._no_tracker_reason())
        if sp.loading:
            raise Refused(LOADING)  # ignored: no command line on the page (the line on the picture says it)
        msg = sp.lock_at(x, y, via)
        self.last_cmd = {"text": "", "heard": None, "msg": msg, "t": time.time(), "prev_job": sp.last_job,
                         "kind": "lock"}
        flog(f"lock ({via}): {msg}")
        return msg

    def command_view(self) -> dict | None:
        """The line at the bottom left of the picture: what was heard and what it is doing (the lock-on
        state there too, plan 4.4)."""
        from .commands import goal_of
        sp, L = self.spike, self.last_cmd
        heard = L.get("heard") if L else None

        def line(text: str, ok: bool = False) -> dict:
            return {"heard": heard, "text": text, "ok": ok}
        pd = self.pending
        if pd is not None:  # at OpenAI: what was heard, and that it is being worked out
            return {"heard": pd["heard"], "text": "Working it out…", "ok": False, "working": True}
        if sp is not None and sp.lock is not None:
            lk = sp.lock
            st = getattr(lk, "state", "locked")
            if st == "refinding":
                left = lk.refind_left()
                return line(f"Finding it again: holding still, {left:.0f} s left" if left is not None
                            else "Finding it again: holding still")
            if st == "lost":
                return line("Lost it. Click it again.")
            if "head not following" in (sp.lock_msg or ""):
                return line(f"Locked on, not following: {plain_reason(sp.lock_msg.split('head not following:', 1)[-1])}.")
            return line("Following target", True)
        if L is None:
            return None
        msg = L["msg"]
        if self.stopped_t > L["t"] or msg == "stopped":
            return line("Stopped.")
        if L.get("kind") == "error":  # refused as a whole sentence (the zoom is fixed, no camera…)
            return line(msg)
        if msg == "didn't understand":
            return line("Didn't understand that.")
        if L.get("kind") == "lock":
            return line(plain_lock_answer(msg))
        name = L["command"].name if L.get("command") is not None else None
        if name in ("zoom", "move", "let_go"):  # their own sentences: "Zooming in.", "Moving left.", "Let go."
            if msg.startswith("refused"):
                verb = "move" if name == "move" else "let go"
                return line(f"Can't {verb} now: {plain_reason(msg.split(':', 1)[-1])}.")
            return line(msg, True)
        if msg.startswith("refused"):
            return line(f"Can't follow now: {plain_reason(msg)}.")
        goal = goal_of(L.get("command"))
        if goal is None:
            return line(msg)
        obj = goal.obj
        job = sp.last_job if sp is not None else None
        if job is not None and job is not L.get("prev_job") and job[0] == goal:  # this command has ended
            res = job[1]
            if res.startswith(f'"{obj}" not found'):
                return line(f'Cannot see "{obj}" in the picture.')
            if res.startswith("lost"):
                return line(f"Lost the {obj}.")
            if res.startswith(("stopped", "cancelled")):
                return line("Stopped.")
            if res.startswith("timeout"):
                return line(f"Couldn't centre the {obj}.")
            if res.startswith(f'"{obj}" in '):
                return line(f"Done: the {obj} is in the {goal.where}.", True)
            return line(res)
        return line(f"Following: the {obj}" if goal.track else f"Centring: the {obj}", True)

    # -- the action API: POST /setup/<name> ------------------------------------------------
    ACTIONS = {
        "pad": "a_pad", "input": "a_input", "devices": "a_devices", "connect": "a_connect",
        "input-back": "a_input_back", "to-zone": "a_to_zone", "zone-go": "a_zone_go", "zone-skip": "a_zone_skip",
        "edge": "a_edge", "zone-cancel": "a_zone_cancel", "zone-remove": "a_zone_remove", "cal-go": "a_cal_go",
        "cal-skip": "a_cal_skip", "zone-again": "a_zone_again", "look-again": "a_look_again",
        "close-task": "a_close_task", "cameras": "a_cameras", "expand": "a_expand", "collapse": "a_collapse",
        "pick": "a_pick", "add": "a_add", "zone-change": "a_zone_change", "cal-run": "a_cal_run",
        "setup-head": "a_setup_head", "rename": "a_rename", "delete": "a_delete", "zone-set": "a_zone_set",
        "zone-clear": "a_zone_clear", "calibrate": "a_calibrate", "cal-continue": "a_cal_continue",
        "cal-keep": "a_cal_keep", "back": "a_back", "camera-set": "a_camera_set", "lock-model": "a_lock_model",
        "look-for": "a_look_for", "frame-size": "a_frame_size", "picture-rate": "a_picture_rate",
    }

    def action(self, name: str, args: dict | None = None) -> dict:
        """Run one action: -> the new state. Raises Refused(plain sentence) when it can't."""
        fn = self.ACTIONS.get(name)
        if fn is None:
            raise Refused(f"There is no action called {name!r}.")
        with self.lock:
            t0 = self.task if self.task is not None and self.task["step"] != "saved" else None
            open0 = self.open
            try:
                getattr(self, fn)(**(args or {}))
            except TypeError as e:
                raise Refused(f"Wrong arguments for {name}: {e}.") from None
            except Refused:
                # a refused action leaves nothing open that was not open before it (the commands can open a
                # setup on the way, e.g. calibrate's "Run the calibration again"); one already open stays
                if t0 is None and self.task is not None and self.task["step"] != "saved":
                    flog(f"action {name} refused: the setup it opened is closed again")
                    self.task, self.open = None, open0
                    self.apply_task_zone()
                raise
            flog(f"action {name} {json.dumps(args or {})}")
        return self.state()

    # -- the whole state, for the page and the commands ----------------------------------
    def camera_view(self) -> dict:
        c = self.camera()
        cam = W.cam
        return {"name": self.name, "input": c["input"] if c else None,
                "describe": describe_input(c["input"]) if c else None, "live": self.live,
                "connecting": self.connecting, "error": self.cam_error, "size": [cam.w, cam.h] if cam else None,
                "phone_url": getattr(cam, "phone_url", None) if cam is not None else None,
                "fps": round(cam.fps_measured, 1) if cam is not None else None}

    def zoom_view(self) -> dict | None:
        c = self.camera()
        if c is None:
            return None
        z = c.get("zoom")
        zc = W.zoom
        out = {"kind": "fixed" if not z else ("phone" if z["plugin"] == own_key(c["input"]) else "plugin"),
               "plugin": z["plugin"] if z else None, "name": describe_zoom(c), "fault": self.zoom_fault}
        if zc is not None:
            v = zc.view()
            out.update(x=v["x"], min_x=v["min_x"], max_x=v["max_x"], rate=v["rate"], fault=v["fault"] or self.zoom_fault)
        return out

    def cameras_view(self) -> list[dict]:
        out = []
        for n in ordered_names(self.saved):
            c = self.saved["cameras"][n]
            hd = W.head.limits.picture_delay_s if W.head is not None else None  # the head in use's own default
            out.append({"name": n, "input": c["input"], "describe": describe_input(c["input"]),
                        "zoom": c.get("zoom"), "zoom_name": describe_zoom(c), "heads": c.get("heads") or {},
                        "on_this_head": head_entry(c, W.head_key) is not None,
                        # the follow's picture delay per head (set or the default), CAMERA-DELAY-PLAN.md
                        "delays": {hk: camera_delays_view(c, hk, hd if hk == W.head_key else None)
                                   for hk in (c.get("heads") or {}) if head_entry(c, hk) is not None}})
        return out

    def _plugins(self) -> list[dict]:
        """The installed zoom plugins (looked at again every few seconds: one may be added meanwhile)."""
        t, lst = getattr(self, "_plugins_cache", (0.0, []))
        if time.time() - t > 3.0:
            lst = [{"key": p.key, "name": p.name} for p in installed_plugins()]
            self._plugins_cache = (time.time(), lst)
        return lst

    def state(self) -> dict:
        with self.lock:
            c = self.camera()
            e = head_entry(c, W.head_key) if c is not None else None
            sp = self.spike
            note = shape_note(calibration_on(c, W.head_key) if c is not None else None)
            st = {"version": self.CONTRACT, "sim": SIM, "head": self.head_view(), "camera": self.camera_view(),
                  "zoom": self.zoom_view(),
                  "entry": e,  # the camera in use on this head: {"calibration", "safe_zone"}, None = not set up
                  "on_head": on_head(c, W.head_key),  # set_up / zone_done / safe_zone / calibration (one source)
                  "calibration_note": note,  # said after the calibration line (SHAPE_NOTE), None = nothing to say
                  "cameras": self.cameras_view(), "last_used": self.saved.get("last_used"),
                  "settings": {"invert_y": bool(sp.stick.invert_y) if sp is not None else _invert_y(),
                               "show_grid": bool(sp.stick.settings.get("showGrid")) if sp is not None else _setting("showGrid"),
                               "look_for": _look_for()},  # settings.json lockLookFor, as the tracker reads it
                  "plugins": self._plugins(),
                  "ai": {"key": ai.has_key()},  # OpenAI for typed and spoken commands (smart_tracker/ai.py); never the key
                  "lock_model": lock_model_view(),  # chosen yet, the one in use, the one for this machine, loaded, the Advanced options
                  "task": copy.deepcopy(self.task), "open": self.open, "command": self.command_view(),
                  "zone_in_force": self.safe.zone if self.safe is not None else None,
                  "moving_by_itself": self.moving_by_itself,
                  "defaults": {"stream_url": DEFAULT_STREAM_URL, "plugin_folder": PLUGIN_FOLDER},
                  "tracking": tracking_view(sp, note) if sp is not None else None}
            return st


def lock_model_view() -> dict:
    """settings.json lockModel for the page and the commands: "chosen" false until settings.json has one (the page
    asks first), "model" the one in use ("heavy" / "light"), "recommended" this machine's, "ready" its worker loaded;
    the Advanced options, each with what can be chosen: "frame_size" / "frame_sizes", "picture_rate" (0 = no limit,
    only by hand in settings.json) / "picture_rates"."""
    from . import controller, lock_dam_live, lockmodel
    from .stick import load_settings
    model, size, _ = lockmodel.settings_choice()
    env = {v: k for k, v in lockmodel.MODELS.items()}.get(os.environ.get("LOCK_MODEL", ""))
    if env and env != model:
        model, size = env, lockmodel.sizes(env)[0]
    return {"chosen": lockmodel.chosen(), "model": model, "recommended": lockmodel.recommended(),
            "ready": lock_dam_live.ready(), "frame_size": size, "frame_sizes": list(lockmodel.sizes(model)),
            "picture_rate": load_settings(controller.SETTINGS_PATH)["maxPictureRate"],
            "picture_rates": list(lockmodel.rates())}


def _look_for() -> str:
    from . import controller  # its SETTINGS_PATH: the simulator's own copy once it runs (Engine._make_spike)
    from .stick import load_settings
    return load_settings(controller.SETTINGS_PATH)["lockLookFor"]


def _setting(key: str) -> bool:
    from .stick import SETTINGS_PATH, load_settings
    return bool(load_settings(SETTINGS_PATH).get(key))


def toggle_show_grid(sp) -> bool:
    """Flip "Show grid" (the thirds grid drawn on the picture; off by default), saved in settings.json."""
    from .stick import SETTINGS_PATH, load_settings, save_settings
    s = sp.stick.settings if sp is not None else load_settings(SETTINGS_PATH)
    s["showGrid"] = not s.get("showGrid")
    try:
        save_settings(SETTINGS_PATH, s)
    except OSError:
        pass
    return bool(s["showGrid"])


def _invert_y() -> bool:
    from .stick import SETTINGS_PATH, load_settings
    return bool(load_settings(SETTINGS_PATH).get("invertY"))


def tracking_view(spike, shape: str | None = None) -> dict:
    """What GET /state returned before the overhaul, for the tracking view (+ `shape`: shape_note)."""
    st = spike.head.status()
    rep = spike.head.last_reported()
    cal = spike.cal_note
    if shape and cal is not None:
        cal = {"text": f"{cal['text']}; {shape}", "warn": True}
    o = spike.optics.for_size(spike.cam.w, spike.cam.h)  # what converts the current pictures
    return {
        "state": spike.state, "fault": (f := head_refusing(spike.head)) and f.label, "target": spike.target,
        "log": list(spike.log), "memory": spike.memory_view(), "stick": spike.stick.view(),
        "settings": dict(spike.stick.settings), "lockon": spike.lock_view(), "follow_end": spike.follow_end,
        "flip": list(spike.cam.flip),  # the camera's direction (its calibration's): (mirror, flip top-bottom)
        "cam_fps": spike.cam.fps_measured, "vision_fps": spike.det_fps,
        "det_ms": spike.det.last_ms if spike.det is not None else None,
        # the detector (YOLO-World + MobileSAM) still loads: the page's "Loading the tracker…"; lock-on and the
        # commands do nothing until it is false
        "loading": spike.loading,
        "frame_age_ms": int((time.time() - spike.v.frame_t) * 1000) if spike.v.frame_t else None,
        "camera": spike.cam.view(),
        "zoom": spike.zoom.view() if spike.zoom is not None else None,
        "sticky_zoom": spike.sticky_view(),  # EXPERIMENT (smart_tracker/stickyzoom.py): on, its state, reference and size now
        "calibration": cal,
        "optics": {"source": o.source, "f_px": [round(v, 1) for v in o.f_px], "frame": list(o.frame)},
        "picture_delay_s": spike.picture_delay_s,  # the follow's picture delay: measured, None = the head's own
        # the head: moving or not, its newest reported angle and its age, and its own diagnostics (HeadDriver.status)
        # as they come: opaque here, a name / value list for whoever shows them
        "head": {"moving": spike.head.air_rate() != (0.0, 0.0),
                 "pan": rep.pan if rep else None, "tilt": rep.tilt if rep else None,
                 "tel_age_s": round(time.time() - rep.t, 2) if rep else None, "status": st},
    }


# ---- running the program: the engine and its page, no terminal questions -----------------------


def shutdown(engine: Engine | None, srv=None) -> None:
    """Head and zoom stopped, the tracking controller, the zoom thread, the input and the head closed."""
    try:
        if engine is not None:
            engine.stop("quit")
            engine.drop_camera()
    except Exception:  # noqa: BLE001
        pass
    if W.head is not None:
        try:
            W.head.close()
        except Exception:  # noqa: BLE001
            pass
    try:
        from . import lock_dam_live as lock_dam
        lock_dam.close()
    except Exception:  # noqa: BLE001
        pass
    if srv is not None:
        srv.should_exit = True


def run_program(camera: str | None = None, head: str | None = None, port: int | None = None,
                on_ready=None, say=print) -> int:
    """Start Smart Tracker: the saved file, the web page (no camera needed for it), the head looked
    for in the background, the camera used last (or `camera`) started. Blocks until Ctrl-C / SIGTERM.
    -> exit code (1 when it could not start)."""
    import signal

    from . import lock_dam_live as lock_dam
    from .server import serve_in_thread
    os.chdir(HERE)  # logs/, settings.json, the models: relative to the spike folder
    port = port or PAGE_PORT
    flog(f"smart-tracker start (sim: {SIM}, config {STATE_FILE}, port {port})")
    try:
        state = load_state()
    except ConfigBroken as e:
        say(f"{e.title}: {e.body}")
        return 1
    state = state or empty_state()
    if BACKED_UP is not None:
        say(f"Your saved file was from an older version: it is kept as {BACKED_UP.name}. Set your cameras up again.")
    if camera and camera not in state["cameras"]:
        say(f'There is no camera called "{camera}".' + (f" Your cameras: {', '.join(ordered_names(state))}."
                                                       if state["cameras"] else " Nothing is set up yet."))
        return 1
    if head and (head.endswith(".py") or os.sep in head):
        head = str(Path(head).expanduser().resolve())  # saved: must not depend on the folder
    W.head_key = "sim" if SIM else (head or state.get("head") or DEFAULT_HEAD)
    W.head_saved = dict(state.get("heads") or {})
    if head and not SIM:
        state["head"] = W.head_key
    if not os.path.exists(lock_dam.DAM_PY):
        say(f"Lock-on can't start: the DAM4SAM tracker isn't installed where Smart Tracker expects it "
            f"({lock_dam.DAM_PY}). Run ./smart-tracker setup.")
        return 1
    eng = Engine(state)
    eng.load_tracker()  # the one detector, in the background, alongside the head and the camera opening
    preopen_head()  # the head port first: a board reset it may cause happens before the input opens
    eng.look_for_head()
    eng.home(camera)  # before the page answers: its first /state is already the start state
    try:
        srv = serve_in_thread(eng, "127.0.0.1", port)
    except OSError as e:
        say(f"The web page can't start: {e}")
        shutdown(eng)
        return 1
    lock_dam.SAY = say  # the Core ML fallback's line (smart_tracker/dam_worker.py)
    lock_dam.warm(log=flog)  # not before a lock model is chosen (smart_tracker/lockmodel.py chosen; Engine.a_lock_model)
    if on_ready is not None:
        on_ready(eng, f"http://127.0.0.1:{port}")
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    try:
        while not done.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    shutdown(eng, srv)
    return 0


if __name__ == "__main__":  # the engine and its page on their own (tests; ./smart-tracker start is the product)
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="python -m smart_tracker.engine")
    ap.add_argument("--camera")
    ap.add_argument("--head")
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    from smart_tracker import engine as _engine  # the one module instance the server imports too (not __main__)
    code = _engine.run_program(a.camera, a.head, a.port, on_ready=lambda e, url: print(f"ready {url}", flush=True))
    sys.stdout.flush()
    os._exit(code)
