"""Smart Tracker: the command line (UI-OVERHAUL-PLAN.md 4.5). People use the page; agents and
scripts use these commands, which print and exit and never ask a question.

    ./smart-tracker                          = start
    ./smart-tracker start [--camera NAME] [--head NAME|PATH] [--no-browser] [--port N]
    ./smart-tracker status [--json]          head, camera, zoom, safe zone, calibration, what is being set up
    ./smart-tracker cameras [--json]
    ./smart-tracker camera add --phone | --stream URL | --device NAME [--zoom PLUGIN|none] [--name NAME]
    ./smart-tracker camera use NAME | rename OLD NEW | delete NAME
    ./smart-tracker camera set NAME KEY VALUE  the follow's picture delay for NAME on this head: KEY followDelayS,
                                             VALUE in s (0 or default = back to the default)
    ./smart-tracker safe-zone set --tilt LOW,HIGH --pan LOW,HIGH | clear | show [--json]
    ./smart-tracker calibrate [--skip]       MOVES THE HEAD (--skip: average values, no motion)
    ./smart-tracker say "TEXT"               MOVES THE HEAD: the same as typing TEXT in the prompt box (OpenAI
                                             works it out: needs OPENAI_API_KEY, except for "stop")
    ./smart-tracker do NAME [--object ..]    MOVES THE HEAD: one command as it is (no sentence to work out)
    ./smart-tracker commands [--json]        the commands (smart_tracker/commands.py)
    ./smart-tracker stop                     head and zoom stop, whatever moves them
    ./smart-tracker head [look] [--json]
    ./smart-tracker plugins [--json]
    ./smart-tracker lock-model [heavy|light] the lock's model (no argument: the one in use); a change stops what
                                             is going on, as stop does, and reloads the lock

`start` runs the program: the engine and its page (smart_tracker/engine.py run_program, smart_tracker/server.py,
smart_tracker/web/); every other command talks to it over its API on 127.0.0.1:<port> (GET /state,
POST /setup/<action>, /command, /stop). Exit codes: 0 ok, 1 refused or failed (one sentence on
stderr), 2 usage, 3 not running.

Saved cameras: smart-tracker.json (the format: smart_tracker/engine.py, section "state file").

Environment (tests and the offline rig; not for operators):
    SMART_TRACKER_CONFIG     the saved file (default smart-tracker.json next to this folder)
    SMART_TRACKER_PLUGINS    the zoom plugins folder (default smart_tracker/zoom_plugins/)
    SMART_TRACKER_HEADS      the head drivers folder (default smart_tracker/head_plugins/)
    SMART_TRACKER_PORT       the page's port (default 8765)
    SMART_TRACKER_SIM=1      the simulator instead of hardware: sim head + a sim relay (smart_tracker/simrelay.py)
                             on SMART_TRACKER_SIM_PORT (8091) serving the sim camera as a stream URL with
                             the relay's zoom endpoints; the test plugins smart_tracker/testdata/zoom_plugins
    SMART_TRACKER_SIM_BLANK=1        the sim scene is featureless (calibration measures nothing)
    SMART_TRACKER_SIM_TILT_UP_LONG=1 the sim head reports its upward tilt 20 % long (the calibration's
                                     scale fails on up/down; its direction and delay still pass)
    SMART_TRACKER_SIM_NO_HEAD=N      the sim head does not answer the first N looks
    SMART_TRACKER_SIM_ZOOM_DOWN=N    the sim relay's zoom endpoints answer 503 for the first N checks
    SMART_TRACKER_SIM_STREAM_DOWN=N  the sim relay is not up yet for the first N stream checks
    SMART_TRACKER_SIM_DEVICES=a,b    capture devices the sim lists (the sim camera stands in for each)
    SMART_TRACKER_SIM_NO_DEVICES=N   the sim lists no devices for the first N looks
    SMART_TRACKER_SIM_DEVICE_GONE=N  a saved device is unplugged for the first N start checks
    SMART_TRACKER_SIM_LINK_DOWN=1    the sim head's radio link is down (link_down set, motion refused, no pose)
    SMART_TRACKER_SIM_HEAD_GONE=PATH the sim head is unplugged while the file PATH exists (lost set; looked
                                     for again until the file is gone)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import engine
from .engine import CMD, DEFAULT_HEAD, PAGE_PORT, PLUGIN_FOLDER, W, calibration_kind, describe_input, flog, installed_plugins

# ---- the commands (UI-OVERHAUL-PLAN.md 4.5): no questions, they print and exit ------------------
#
# `start` runs the program (the engine and its page, smart_tracker/engine.py run_program); every other
# command talks to the running program over its API on 127.0.0.1:<port> and prints the answer.
# Exit codes: 0 ok, 1 refused or failed (one sentence on stderr says why), 2 usage, 3 not running.

NOT_RUNNING = f"Smart Tracker is not running: start it with ./{CMD} start"


class CliError(Exception):
    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


def _client(port: int):
    import httpx
    return httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=httpx.Timeout(30.0, connect=2.0))


def _get_state(c) -> dict:
    import httpx
    try:
        r = c.get("/state")
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError:
        raise CliError(NOT_RUNNING, 3) from None


def _act(c, action: str, **args) -> dict:
    import httpx
    try:
        r = c.post(f"/setup/{action}", json=args)
    except httpx.HTTPError:
        raise CliError(NOT_RUNNING, 3) from None
    j = r.json()
    if r.status_code != 200:
        raise CliError(j.get("error") or f"{action} failed ({r.status_code})")
    return j


def _post(c, path: str, body: dict | None = None) -> dict:
    import httpx
    try:
        r = c.post(path, json=body or {})
    except httpx.HTTPError:
        raise CliError(NOT_RUNNING, 3) from None
    j = r.json()
    if r.status_code != 200:
        raise CliError((j.get("error") if isinstance(j, dict) else None)
                       or (j.get("detail", {}).get("error") if isinstance(j.get("detail"), dict) else None)
                       or f"{path} failed ({r.status_code})")
    return j


def _wait(c, pred, timeout: float, what: str) -> dict:
    t0 = time.time()
    while True:
        s = _get_state(c)
        if pred(s):
            return s
        if time.time() - t0 > timeout:
            raise CliError(f"Gave up waiting for {what} after {timeout:.0f} s.")
        time.sleep(0.3)


def deg(v: float) -> str:
    return f"{'+' if round(v) >= 0 else ''}{round(v)}°"


def zone_text(z: dict | None) -> str:
    if not z:
        return "none: the head may point anywhere"
    return f"tilt {deg(z['tilt'][0])} to {deg(z['tilt'][1])}, pan {deg(z['pan'][0])} to {deg(z['pan'][1])}"


def cal_text(cal: dict | None) -> str:
    if cal is None:
        return "not set up on this head yet"  # never done here (a skipped one is {"default": true})
    kind = calibration_kind(cal)
    if kind == "none":
        return "average values, not measured yet"
    d = cal.get("direction")
    name = d.get("name") if isinstance(d, dict) else None  # said only when the camera is not mounted normally
    return (f"{'partly measured' if kind == 'partly' else 'measured'} {cal.get('measured')}"
            + (f", {name}" if name and name != "normal" else ""))


STEP_NAMES = {"head": "Head", "controller": "Controller", "camera": "Camera", "zone": "Safe zone", "cal": "Calibration",
              "saved": "Saved"}
TASK_NAMES = {"first": "First run", "new": "Add a camera", "newhead": "Set up for this head",
              "redo-zone": "Change the safe zone", "redo-cal": "Run the calibration again"}


def _status(s: dict) -> dict:
    h, cam, t = s["head"], s["camera"], s.get("task")
    oh = s.get("on_head") or {"set_up": False, "zone_done": False, "safe_zone": None, "calibration": None}
    return {"head": {"state": h["state"], "label": h["label"], "describe": h["describe"], "pose": h["pose"],
                     "where": h["where"], "why": h["why"], "fault": h.get("fault")},
            "camera": {"name": cam["name"], "input": cam["input"], "picture_live": cam["live"],
                       "waiting": (cam["connecting"] or {}).get("text"), "error": cam["error"],
                       "phone_url": cam["phone_url"]},
            "zoom": s.get("zoom"),
            "safe_zone": oh["safe_zone"], "set_up_on_this_head": oh["set_up"], "safe_zone_done": oh["zone_done"],
            "calibration": oh["calibration"],
            "calibration_note": s.get("calibration_note"),  # e.g. the picture changed shape since it was measured
            "zone_in_force": s.get("zone_in_force"),
            "setting_up": None if t is None or t["step"] == "saved" else {"task": t["kind"], "step": t["step"],
                                                  "phase": t["sub"].get("phase")},
            "following": s.get("command"),
            "lock_model": s.get("lock_model")}  # chosen, model, recommended, ready (smart_tracker/engine.py)


def _print_status(st: dict, url: str) -> None:
    h, cam = st["head"], st["camera"]
    print(f"Smart Tracker at {url}")
    print("Head:        " + (f"found: {h['describe']}" + (f"; {h['fault'][:1].lower()}{h['fault'][1:]}" if h.get("fault") else "")
                             if h["state"] == "found" else
                             "looking for it…" if h["state"] in ("looking", "idle") else
                             f"not found ({h['label']}: {h['why']})"))
    if cam["name"] is None:
        print("Camera:      none yet")
    else:
        live = "picture live" if cam["picture_live"] else (cam["waiting"] or "no picture")
        print(f"Camera:      {cam['name']} ({describe_input(cam['input']) if cam['input'] else '-'}), {live}")
        if cam["error"] and not cam["picture_live"]:
            print(f"             ({cam['error']})")
    z = st["zoom"]
    if z:
        print(f"Zoom:        {z['name']}" + (f", {z['x']:.1f}x" if z.get("x") is not None else "")
              + (f" ({z['fault']})" if z.get("fault") else ""))
    if cam["name"] is not None:
        print("Safe zone:   " + (zone_text(st["safe_zone"]) if st["safe_zone_done"] else "not set up on this head yet"))
        print(f"Calibration: {cal_text(st['calibration'])}"
              + (f"; {st['calibration_note']}" if st.get("calibration_note") else ""))
    t = st["setting_up"]
    print("Setting up:  " + ("nothing" if t is None else f"{TASK_NAMES[t['task']]}, step: {STEP_NAMES[t['step']]}"
                             + (f" ({t['phase']})" if t["phase"] else "")))
    if st["following"]:
        print(f"Command:     {st['following']['text']}")
    if st.get("lock_model"):
        print(f"Lock model:  {lock_model_text(st['lock_model'])}")


def lock_model_text(m: dict) -> str:
    if not m["chosen"]:
        return f"not chosen yet (recommended on this Mac: {m['recommended']})"
    return m["model"] + ("" if m["ready"] else ", loading…")


def _next_steps(s: dict) -> str | None:
    m = s.get("lock_model")
    if m and not m["chosen"]:
        return (f"Next: choose the lock model: ./{CMD} lock-model {m['recommended']} (recommended on this Mac), or "
                f"./{CMD} lock-model {'light' if m['recommended'] == 'heavy' else 'heavy'}.")
    t = s.get("task")
    if t is None:
        return None
    if t["step"] in ("controller", "camera") or (t["step"] == "head" and s["head"]["state"] == "found"):
        return f"Next: add a camera: ./{CMD} camera add --phone | --stream URL | --device NAME"
    if t["step"] == "zone":
        return (f"Next: its safe zone: ./{CMD} safe-zone set --tilt LOW,HIGH --pan LOW,HIGH (or drive it on the "
                f"page), or ./{CMD} safe-zone clear for no limits.")
    if t["step"] == "cal":
        if t["sub"].get("phase") == "small":
            n, hv = t["sub"]["need"], t["sub"]["have"]
            return (f"The safe zone is too small for the calibration (it needs about {n[0]} by {n[1]} degrees, "
                    f"the zone is {hv[0]} by {hv[1]}): ./{CMD} safe-zone set again, or ./{CMD} calibrate --skip.")
        return f"Next: ./{CMD} calibrate (the head moves), or ./{CMD} calibrate --skip to use average values."
    return None


def cmd_status(c, a) -> int:
    s = _get_state(c)
    st = _status(s)
    if a.json:
        print(json.dumps({**st, "page": str(c.base_url)}))
    else:
        _print_status(st, str(c.base_url))
        nxt = _next_steps(s)
        if nxt:
            print(nxt)
    return 0


def cmd_cameras(c, a) -> int:
    s = _get_state(c)
    cams = s["cameras"]
    if a.json:
        print(json.dumps({"cameras": cams, "in_use": s["camera"]["name"], "head": s["head"]["key"]}))
        return 0
    if not cams:
        print("No cameras yet.")
        return 0
    for cm in cams:
        tag = "  [in use]" if cm["name"] == s["camera"]["name"] else ""
        print(f"{cm['name']}{tag}")
        print(f"    {cm['describe']} · zoom: {cm['zoom_name']}")
        if not cm["heads"]:
            print("    not set up on any head yet")
        for hk, e in cm["heads"].items():
            print(f"    on {hk}: safe zone {zone_text(e.get('safe_zone'))}; calibration {cal_text(e.get('calibration'))}")
            cd = (e.get("calibration") or {}).get("command_delay_s")
            if cd:
                print("      command -> picture delay: " + engine.command_delay_text(cd))
            d = (cm.get("delays") or {}).get(hk)
            if d:
                print("      delays: " + ", ".join(f"{k} {delay_text(v)}" for k, v in d.items()))
    return 0


DEFAULT_FROM = {"calibration": "the calibration's ", "head default": "the head's own "}


def delay_text(d: dict) -> str:
    """One of a camera's picture delays (engine.camera_delays_view): "0.200 s", or "not set: the calibration's
    0.050 s" (the default it resolves to; the head's own is known only on the head in use)."""
    v = d.get("value")
    if d.get("set"):
        return f"{v:.3f} s"
    src = DEFAULT_FROM.get(d.get("default_source"), "")
    return f"not set: {src}{v:.3f} s" if v is not None else f"not set: {src.strip() or 'the default'}"


def _start_adding(c) -> dict:
    """Open (or join) the setup task's camera step."""
    s = _get_state(c)
    t = s.get("task")
    if t is None or t["step"] == "saved":
        s = _act(c, "add")
        t = s["task"]
    if t["step"] == "head":  # the setup's head step (HEAD-STEP-PLAN.md): it moves on by itself once the head is found
        if s["head"]["state"] != "found":
            raise CliError("This step needs the head. " + engine.no_head_text(s["head"].get("why")))
        s = _wait(c, lambda s: not s["task"] or s["task"]["step"] != "head", 5, "the head step")
        t = s["task"]
        if t is None:
            raise CliError("Finish or cancel what is being set up first.")
    if t["step"] == "controller":
        s = _act(c, "pad", connected=False)
        t = s["task"]
    if t["step"] != "camera":
        raise CliError("Finish or cancel what is being set up first.")
    if t["sub"].get("pick"):
        s = _act(c, "input-back")
    return s


def cmd_camera_add(c, a) -> int:
    """camera add; when it fails, things are left as they were before it (the camera in use again,
    nothing being set up)."""
    before = _get_state(c)
    try:
        return _camera_add(c, a)
    except (CliError, KeyboardInterrupt):
        _undo_add(c, before)
        raise


def _undo_add(c, before: dict) -> None:
    try:
        t = _get_state(c).get("task")
        if t is None or t["step"] not in ("head", "camera"):
            return  # it got past the camera step: the camera is saved, nothing to undo
        bt = before.get("task")
        if t["kind"] == "new" and (bt is None or bt["step"] == "saved"):  # a "saved" message is a finished task
            _act(c, "cameras")  # leaves the unfinished add; the camera in use opens again
            if not before.get("open"):
                _act(c, "collapse")
        elif t["sub"].get("pick"):
            _act(c, "input-back")  # the first run: back to its camera choice, no camera in use yet
    except CliError:
        pass


def _camera_add(c, a) -> int:
    _start_adding(c)
    if a.phone:
        s = _act(c, "input", kind="phone", name=a.name or "")
        url = _wait(c, lambda s: s["camera"]["phone_url"], 10, "the phone link")["camera"]["phone_url"]
        print("On the phone that sits on the head, scan the code on the page or open this link:")
        print(f"  {url}")
        print("Waiting for the phone…", flush=True)
        s = _wait(c, lambda s: not s["task"] or s["task"]["sub"].get("msg"), a.timeout, "the phone")
    else:
        kind, arg = ("stream", {"url": a.stream}) if a.stream else ("device", {"device": a.device})
        _act(c, "input", kind=kind)
        _act(c, "connect", kind=kind, zoom=a.zoom or "none", name=a.name or "", name_given=a.name is not None, **arg)
        s = _wait(c, lambda s: not s["task"] or s["task"]["step"] != "camera" or s["task"]["sub"].get("error")
                  or (s["task"]["sub"].get("msg") and not s["task"]["sub"].get("busy")), a.timeout, "the camera")
        err = (s["task"] or {}).get("sub", {}).get("error")
        if err:
            raise CliError(err)
    t = s["task"]
    if t and t["sub"].get("msg"):
        print("✓ " + t["sub"]["msg"])
    s = _wait(c, lambda s: not s["task"] or s["task"]["step"] != "camera", 60, "the next step")
    name = s["camera"]["name"]
    print(f'Added "{name}"; it is the camera in use now.')
    nxt = _next_steps(s)
    if nxt:
        print(nxt)
    return 0


def cmd_camera_use(c, a) -> int:
    s = _act(c, "pick", name=a.name)
    print(f'Using "{a.name}".')
    nxt = _next_steps(s)
    if nxt:
        print(f"It is new on this head. {nxt}")
    return 0


def cmd_camera_rename(c, a) -> int:
    _act(c, "rename", old=a.old, new=a.new)
    print(f'Renamed "{a.old}" to "{a.new}".')
    return 0


def cmd_camera_set(c, a) -> int:
    def view(s: dict) -> dict | None:
        cm = next((cm for cm in s["cameras"] if cm["name"] == a.name), None)
        return ((cm or {}).get("delays") or {}).get(s["head"]["key"], {}).get(a.key)
    old = view(_get_state(c))
    s = _act(c, "camera-set", name=a.name, key=a.key, value=a.value)
    new = view(s)
    print(f'"{a.name}" on {s["head"]["key"]}: {a.key} {delay_text(old) if old else "not set"} -> '
          f'{delay_text(new) if new else "?"}')
    return 0


def cmd_camera_delete(c, a) -> int:
    _act(c, "delete", name=a.name)
    print(f'Deleted "{a.name}" with its safe zones and calibrations.')
    return 0


def _pair(text: str, what: str) -> list[float]:
    try:
        lo, hi = (float(v) for v in text.split(","))
    except ValueError:
        raise CliError(f"--{what} takes two numbers: LOW,HIGH (for example -10,24).", 2) from None
    return [lo, hi]


def cmd_zone(c, a) -> int:
    if a.zone_cmd == "show":
        s = _get_state(c)
        st = _status(s)
        t = s.get("task")
        z = t["zone"] if t and "zone" in t else st["safe_zone"]
        if a.json:
            print(json.dumps({"camera": st["camera"]["name"], "head": s["head"]["key"],
                              "set_up_on_this_head": st["set_up_on_this_head"], "safe_zone": z,
                              "in_force": s.get("zone_in_force")}))
        elif st["camera"]["name"] is None:
            print("No camera yet.")
        elif not st["safe_zone_done"] and not (t and "zone" in t):
            print(f"{st['camera']['name']}: not set up on this head yet.")
        else:
            print(f"{st['camera']['name']}: safe zone {zone_text(z)}" + (f" (set {z['set']})" if z else ""))
        return 0
    if a.zone_cmd == "set":
        s = _act(c, "zone-set", tilt=_pair(a.tilt, "tilt"), pan=_pair(a.pan, "pan"))
        print("Safe zone saved: " + zone_text({"tilt": sorted(_pair(a.tilt, "tilt")), "pan": _pair(a.pan, "pan")}) + ".")
    else:
        s = _act(c, "zone-clear")
        print("Safe zone removed: the head may point anywhere.")
    nxt = _next_steps(s)
    if nxt:
        print(nxt)
    return 0


def cli_calibrate(c, a) -> int:
    if a.skip:
        s = _act(c, "calibrate", skip=True)
        t = s.get("task")
        print((t or {}).get("msg") or "Skipped. Using average values for now.")
        return 0
    s = _act(c, "calibrate")
    print("Calibrating: the head makes a few small moves by itself, about a minute (./smart-tracker stop stops it).",
          flush=True)
    shown = 0
    while True:
        s = _get_state(c)
        t = s.get("task")
        sub = (t or {}).get("sub") or {}
        done = sub.get("done") or []
        for i in range(shown, len(done)):
            print(f"  ✓ {sub['all'][i]}: {done[i]}", flush=True)
        shown = len(done)
        if t is None or t["step"] == "saved":
            _print_results((t or {}).get("calResults"))
            print((t or {}).get("msg") or "Saved.")
            return 0
        ph = sub.get("phase")
        if ph == "stopped":
            raise CliError("Stopped. Nothing was measured.")
        if ph == "result":  # less than all three measured: what passed is saved, unless there was a calibration
            _print_results(sub["results"])
            print(sub["tip"])
            if sub.get("prev"):
                _act(c, "cal-keep")
                print("This camera keeps its previous calibration.")
            else:
                s = _act(c, "cal-continue")
                msg = ((s.get("task") or {}).get("msg") or "Saved.").removeprefix(sub["line"]).strip()
                print(msg or "Saved.")
            raise CliError(sub["line"])
        time.sleep(0.3)


def _print_results(results: list | None) -> None:
    """A calibration run's three results: a tick and the value when it passed, a cross when not; a rough
    scale an amber dot (as on the page) and the word rough."""
    for r in results or []:
        mark = ("●" if r.get("rough") else "✓") if r["ok"] else "✗"
        value = "rough" if r["ok"] and r.get("rough") else r["value"] if r["ok"] else ""
        print(f"  {mark} {r['what']}" + (f": {value}" if value else ""))


def _said(j: dict) -> int:
    """Print the command line's answer; 0 when it was taken."""
    line = j.get("line") or {}
    print(line.get("text") or j.get("msg"))
    return 0 if line.get("ok") or j.get("msg", "").startswith('"') or j.get("msg") == "stopped" else 1


def cmd_say(c, a) -> int:
    return _said(_post(c, "/command", {"text": a.text}))


def _options() -> dict[str, dict]:
    """Every argument of every command (smart_tracker/commands.py COMMANDS) -> its schema: `do`'s options. One
    name in two commands (zoom's and move's --direction) takes the choices of both; the program checks
    the command's own."""
    from . import commands
    opts: dict[str, dict] = {}
    for spec in commands.COMMANDS:
        for k, v in spec.params["properties"].items():
            o = opts.setdefault(k, dict(v))
            if "enum" in v and o is not v:
                o["enum"] = list(dict.fromkeys([*o.get("enum", []), *v["enum"]]))
                if o["description"] != v["description"]:
                    o["description"] = "; ".join(dict.fromkeys(f"{s.name}: {s.params['properties'][k]['description'].rstrip('.')}"
                                                               for s in commands.COMMANDS if k in s.params["properties"]))
    return opts


def cmd_do(c, a) -> int:
    from . import commands
    spec = commands.BY_NAME[a.name]
    given = {k: getattr(a, k) for k in _options() if getattr(a, k, None) is not None}
    extra = sorted(set(given) - set(spec.params["properties"]))
    if extra:
        raise CliError(f"{a.name} doesn't take --{', --'.join(extra)}.", 2)
    missing = [k for k in spec.params["required"] if k not in given]
    if missing:
        raise CliError(f"{a.name} needs --{', --'.join(missing)}.", 2)
    return _said(_post(c, "/command", {"command": {"name": a.name, "args": given}}))


def cmd_commands(c, a) -> int:
    from . import commands
    if a.json:
        print(json.dumps({"commands": [{"name": s.name, "description": s.description, "params": s.params}
                                       for s in commands.COMMANDS]}))
        return 0
    for s in commands.COMMANDS:
        print(f"{s.name}: {s.description}")
        for k, v in s.params["properties"].items():
            print(f"    --{k} {'|'.join(v['enum']) if 'enum' in v else 'TEXT'}")
    return 0


def cmd_stop(c, a) -> int:
    j = _post(c, "/stop", {"via": "command"})
    print("Stopped: head stopped, zoom stopped." if j.get("was_moving") else "Stopped.")
    return 0


def cmd_lock_model(c, a) -> int:
    """The lock's model: with MODEL it is chosen (the page's dialog does the same), else the one in use is printed."""
    s = _act(c, "lock-model", model=a.model) if a.model else _get_state(c)
    m = s["lock_model"]
    if a.json:
        print(json.dumps(m))
    else:
        print(f"Lock model: {lock_model_text(m)}")
        if not m["chosen"]:
            print(_next_steps(s))
    return 0


def cmd_head(c, a) -> int:
    if a.head_cmd == "look":
        _act(c, "look-again")
        s = _wait(c, lambda s: s["head"]["state"] not in ("looking", "idle"), 30, "the head")
    else:
        s = _get_state(c)
    h = s["head"]
    if a.json:
        print(json.dumps(h))
    elif h["state"] == "found":
        p = h["pose"]
        where = f"; pose pan {p[0]:.1f}°, tilt {p[1]:.1f}°" if p else ("; moving" if h.get("moving") else "; position not known yet")
        print(f"Head found: {h['describe']}{where}" + (f". {h['fault']}" if h.get("fault") else ""))
    elif h["state"] == "not found":
        print(f"No head found: Smart Tracker looked for the {h['label']} on {h['where']} and nothing answered. "
              f"{h['not_found_hint'].replace(chr(10), ' ')} ({h['why']}).")
        return 1 if a.head_cmd == "look" else 0
    else:
        print("Looking for the head…")
    return 0


def cmd_plugins(c, a) -> int:
    from . import heads as heads_mod
    zooms = [{"key": p.key, "name": p.name} for p in installed_plugins()]
    heads = [{"key": h.key, "path": str(h.path) if h.path else None, "ok": h.cls is not None, "error": h.error}
             for h in heads_mod.list_heads()]
    if a.json:
        print(json.dumps({"zoom_plugins": zooms, "head_drivers": heads}))
        return 0
    print("Zoom plugins (" + PLUGIN_FOLDER + "): " + (", ".join(f"{z['name']} ({z['key']})" for z in zooms) or "none"))
    print("Head drivers: " + ", ".join(f"{h['key']}" + ("" if h["ok"] else f" (doesn't load: {h['error']})")
                                         for h in heads))
    return 0


def cli_start(a) -> int:
    """Start the program and its page; stays in the foreground logging until Ctrl-C."""
    import httpx
    port = a.port
    url = f"http://127.0.0.1:{port}"
    try:
        httpx.get(f"{url}/state", timeout=1.5).raise_for_status()
        print(f"Smart Tracker is already running: {url}")
        return 0
    except httpx.HTTPError:
        pass
    real = sys.stdout

    def say(msg: str) -> None:
        real.write(f"{time.strftime('%H:%M:%S')}  {msg}\n")
        real.flush()
        flog(msg)

    def ready(eng, url: str) -> None:
        s = eng.state()
        real.write(f"Smart Tracker: open {url}\n")
        cam = s["camera"]["name"]
        real.write(("First run: set up your camera on the page." if s["task"] and s["task"]["kind"] == "first"
                    else f'Starting "{cam}".') + f" (./{CMD} status for more, Ctrl-C to quit)\n")
        real.flush()
        if not a.no_browser:
            import webbrowser
            webbrowser.open(url)
    W.say_log, W.zoom_log = say, say
    sys.stdout = flog  # library chatter (model loading, [track] lines) goes to the log file
    code = engine.run_program(a.camera, a.head, port, on_ready=ready, say=say)
    sys.stdout = real
    print("Stopping… head stopped, zoom stopped. Bye." if code == 0 else "")
    sys.stdout.flush()
    return code


def cli_parser() -> argparse.ArgumentParser:
    ex = lambda s: f"example: ./{CMD} {s}"  # noqa: E731
    ap = argparse.ArgumentParser(prog=CMD, description="Smart Tracker: a camera on a pan/tilt head follows a subject. "
                                 "Without a command: start.", epilog=ex("status"))
    ap.add_argument("--port", type=int, default=PAGE_PORT, help=f"the program's port (default {PAGE_PORT})")
    sub = ap.add_subparsers(dest="cmd", metavar="COMMAND")
    p = sub.add_parser("start", help="start the program and open its page", epilog=ex("start --no-browser"))
    p.add_argument("--camera", metavar="NAME", help="start this saved camera (default: the one used last)")
    p.add_argument("--head", metavar="NAME|PATH", help=f"the head driver (saved; default {DEFAULT_HEAD})")
    p.add_argument("--no-browser", action="store_true", help="don't open the page")
    p.add_argument("--port", type=int, default=argparse.SUPPRESS, help="the page's port")
    for name, hlp, e in (("status", "what is connected and set up", "status --json"),
                         ("cameras", "the saved cameras", "cameras --json")):
        p = sub.add_parser(name, help=hlp, epilog=ex(e))
        p.add_argument("--json", action="store_true", help="one JSON object")
    p = sub.add_parser("camera", help="add, use, rename or delete a camera, or set its picture delay",
                       epilog=ex("camera add --stream http://127.0.0.1:8081/"))
    csub = p.add_subparsers(dest="camera_cmd", metavar="add|use|rename|delete|set", required=True)
    q = csub.add_parser("add", help="add a camera and use it", epilog=ex("camera add --phone"))
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--phone", action="store_true", help="a phone: prints a link, waits until it connects")
    g.add_argument("--stream", metavar="URL", help="a stream address (MJPEG over HTTP)")
    g.add_argument("--device", metavar="NAME", help="a camera or capture device plugged into this computer")
    q.add_argument("--zoom", metavar="PLUGIN|none", help="its zoom plugin (default none: the zoom stays fixed)")
    q.add_argument("--name", metavar="NAME", help="its name (default: a suggested one)")
    q.add_argument("--timeout", type=float, default=300.0, metavar="S", help="how long to wait for it (default 300)")
    q = csub.add_parser("use", help="switch to a saved camera", epilog=ex('camera use "Pixel Fold"'))
    q.add_argument("name")
    q = csub.add_parser("rename", help="rename a camera", epilog=ex('camera rename "Pixel Fold" Fold'))
    q.add_argument("old")
    q.add_argument("new")
    q = csub.add_parser("delete", help="delete a camera (its safe zones and calibrations too)",
                        epilog=ex('camera delete "Pixel Fold"'))
    q.add_argument("name")
    q = csub.add_parser("set", help="the follow's picture delay for a camera on this head",
                        description="Set the follow's picture delay for camera NAME on the head in use. It "
                        "takes effect within a second, also while tracking.",
                        epilog=ex('camera set "Android phone" followDelayS 0.16'))
    q.add_argument("name")
    q.add_argument("key", choices=list(engine.CAMERA_DELAY_KEYS),
                   help="followDelayS = the follow's picture delay")
    q.add_argument("value", help=f"seconds, 0 to {engine.CAMERA_DELAY_MAX_S:g}; 0 or default = back to the default "
                   "(the calibration's, else the head's own)")
    p = sub.add_parser("safe-zone", help="the current camera's safe zone on this head",
                       epilog=ex("safe-zone set --tilt -10,24 --pan -60,56"))
    zsub = p.add_subparsers(dest="zone_cmd", metavar="set|clear|show", required=True)
    q = zsub.add_parser("set", help="set it from numbers (driving it is done on the page)",
                        epilog=ex("safe-zone set --tilt -10,24 --pan -60,56"))
    q.add_argument("--tilt", required=True, metavar="LOW,HIGH", help="lowest and highest tilt (degrees, as the head reports them)")
    q.add_argument("--pan", required=True, metavar="LOW,HIGH",
                   help="pan at the right edge and at the left edge (degrees, as the head reports them)")
    zsub.add_parser("clear", help="no limits: the head may point anywhere", epilog=ex("safe-zone clear"))
    q = zsub.add_parser("show", help="show it", epilog=ex("safe-zone show"))
    q.add_argument("--json", action="store_true", help="one JSON object")
    p = sub.add_parser("calibrate", help="measure the current camera (MOVES THE HEAD)", epilog=ex("calibrate"))
    p.add_argument("--skip", action="store_true", help="use average values instead (no motion)")
    p = sub.add_parser("say", help="the same as typing TEXT in the prompt box (MOVES THE HEAD)",
                       epilog=ex('say "follow the train"'))
    p.add_argument("text")
    from . import commands
    p = sub.add_parser("do", help="one command as it is, no sentence to work out (MOVES THE HEAD)",
                       epilog=ex("do place --object mug --horizontal left --vertical centre"))
    p.add_argument("name", choices=[s.name for s in commands.COMMANDS])
    for k, v in _options().items():
        p.add_argument(f"--{k}", choices=v.get("enum"), metavar=None if "enum" in v else "TEXT",
                       help=v.get("description"))
    p = sub.add_parser("commands", help="the commands that say and do understand (works without the program)",
                       epilog=ex("commands --json"))
    p.add_argument("--json", action="store_true", help="one JSON object")
    sub.add_parser("stop", help="stop the head and the zoom, whatever is moving them", epilog=ex("stop"))
    p = sub.add_parser("head", help="the head's state, or look for it again", epilog=ex("head look"))
    p.add_argument("head_cmd", nargs="?", choices=["look"], help="look = look for the head again")
    p.add_argument("--json", action="store_true", help="one JSON object")
    p = sub.add_parser("plugins", help="installed zoom plugins and head drivers", epilog=ex("plugins --json"))
    p.add_argument("--json", action="store_true", help="one JSON object")
    p = sub.add_parser("lock-model", help="the lock's model: heavy or light (no argument: the one in use)",
                       description="Choose the lock's model, or print the one in use. heavy is best with "
                       "obstructions and uses more of the Mac; light is easier on the Mac and best in clear conditions. "
                       "A change stops whatever is going on, as stop does, and reloads the lock.",
                       epilog=ex("lock-model light"))
    p.add_argument("model", nargs="?", choices=["heavy", "light"])
    p.add_argument("--json", action="store_true", help="one JSON object")
    return ap


COMMANDS = {"status": cmd_status, "cameras": cmd_cameras, "safe-zone": cmd_zone, "calibrate": cli_calibrate,
            "say": cmd_say, "do": cmd_do, "commands": cmd_commands, "stop": cmd_stop, "head": cmd_head, "plugins": cmd_plugins,
            "lock-model": cmd_lock_model}
CAMERA_COMMANDS = {"add": cmd_camera_add, "use": cmd_camera_use, "rename": cmd_camera_rename,
                   "delete": cmd_camera_delete, "set": cmd_camera_set}


VALUE_OPTIONS = ("--tilt", "--pan")  # their values may start with "-" (a negative angle): "--tilt -10,24"


def _join_values(argv: list[str]) -> list[str]:
    """argparse reads "-10,24" after --tilt as an option: hand it over as --tilt=-10,24."""
    out, it = [], iter(argv)
    for a in it:
        if a in VALUE_OPTIONS:
            v = next(it, None)
            out.append(a if v is None else f"{a}={v}")
        else:
            out.append(a)
    return out


def cli_main(argv: list[str] | None = None) -> int:
    argv = _join_values(sys.argv[1:] if argv is None else argv)
    ap = cli_parser()
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")
                    and not any(a in COMMANDS or a in ("camera", "start") for a in argv)):
        argv = ["start", *argv]  # ./smart-tracker [--camera ...] = start
    a = ap.parse_args(argv)
    if a.cmd is None:
        a = ap.parse_args(["start"])
    if a.cmd == "start":
        return cli_start(a)
    if a.cmd == "commands":  # the list itself: no program needed
        return cmd_commands(None, a)
    try:
        with _client(a.port) as c:
            if a.cmd == "camera":
                return CAMERA_COMMANDS[a.camera_cmd](c, a)
            return COMMANDS[a.cmd](c, a)
    except CliError as e:
        print(str(e), file=sys.stderr)
        return e.code
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001 - one sentence, never a traceback
        flog(f"command {argv}: {e!r}")
        print(f"Something went wrong: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


# read from a .env file by smart_tracker/ai.py alone and never put into the environment (a child process would
# inherit it)
ENV_FILE_KEEP_OUT = ("OPENAI_API_KEY",)


def load_env_file() -> None:
    """The .env file (found as smart_tracker/ai.py finds it: upward from this folder) into os.environ, for the names
    not already set, e.g. EDELKRONE_TRANSPORT (smart_tracker/head_plugins/edelkrone.py). Not OPENAI_API_KEY
    (ENV_FILE_KEEP_OUT). No .env file: nothing to do. Variables read when a module is imported (before main) are
    not affected."""
    try:
        from dotenv import dotenv_values, find_dotenv
    except ImportError:
        return
    path = find_dotenv()  # upward from this file's folder, as in ai.py
    if not path:
        return
    for k, v in dotenv_values(path).items():
        if v is not None and k not in ENV_FILE_KEEP_OUT and k not in os.environ:
            os.environ[k] = v


def main() -> None:
    load_env_file()
    code = cli_main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
