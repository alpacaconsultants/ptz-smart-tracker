"""The first-time setup through the program's API, on the simulator (UI-OVERHAUL-PLAN.md step 5).

    .venv/bin/python -m smart_tracker.tests enginetest      (~2 min; no hardware: the sim head, the sim camera behind
                                                          the sim relay as a stream URL, the sim relay's zoom plugin)

Runs the program (`python -m smart_tracker.engine`, the engine and its page with no terminal front end) on its own
ports with a scratch saved file and scratch settings, and drives it only through HTTP (POST /setup/<action>, /jog,
/lock, /command, /stop, GET /state), as the page does:

  first   one start, the whole first-time setup: the head found, a stream camera added (an rtsp address refused),
          the safe zone driven edge by edge with the jog, the calibration measured (all three results; a command
          refused while it moves the head), the saved file checked after each step; then a click on the red dot
          locks on to it
  reload  a second start on that saved file: the camera live, nothing to set up, its zone in force and its
          measured calibration in use, the file unchanged; then the head's link drops (the sim head unplugged):
          /state and `./smart-tracker status` say so, and once it is back the program finds it again by itself,
          stopped, the zone in force
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

from smart_tracker import lockmodel
from smart_tracker.dam_paths import intel
from smart_tracker.testrun import ROOT, SETTINGS_ENV, command

PAGE_PORT, SIM_PORT = 9451, 9452
URL = f"http://127.0.0.1:{PAGE_PORT}"
# the program runs this machine's recommended lock model (smart_tracker/lockmodel.py): LOCK_MODEL set makes it count
# as chosen, so the page's first-start question never waits (a LOCK_MODEL of the caller's wins)
LOCK_MODEL = lockmodel.MODELS[lockmodel.recommended()]
SIM_URL = f"http://127.0.0.1:{SIM_PORT}/"


def outside_env() -> dict:
    """This process's environment for the program, without the SMART_TRACKER_* settings and SIM_RELAY_URL (the
    program's sim zoom plugin must ask its own relay on SIM_PORT)."""
    return {k: v for k, v in os.environ.items() if not k.startswith("SMART_TRACKER") and k != "SIM_RELAY_URL"}


def follow(obj: str) -> dict:
    """POST /command's structured form (smart_tracker/commands.py): no sentence, no OpenAI."""
    return {"command": {"name": "follow", "args": {"object": obj}}}


class Program:
    def __init__(self, config: Path, extra: dict | None = None):
        e = outside_env()
        e.update({"SMART_TRACKER_SIM": "1", "SMART_TRACKER_SIM_PORT": str(SIM_PORT), "SMART_TRACKER_CONFIG": str(config),
                  SETTINGS_ENV: str(config.parent / "settings.json"), "HEADCAM_RELAY": "http://127.0.0.1:9459"})
        e.update(extra or {})
        e.setdefault("LOCK_MODEL", LOCK_MODEL)
        self.log = open(config.with_suffix(".log"), "a")
        self.p = subprocess.Popen(command("smart_tracker.engine", "--port", str(PAGE_PORT)), cwd=ROOT, env=e,
                                  stdout=self.log, stderr=subprocess.STDOUT)
        self.c = httpx.Client(base_url=URL, timeout=30)
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                self.c.get("/state").raise_for_status()
                return
            except httpx.HTTPError:
                if self.p.poll() is not None:
                    raise RuntimeError(f"the program ended ({self.p.returncode}); see {self.log.name}")
                time.sleep(0.3)
        raise RuntimeError("the program didn't come up")

    def state(self) -> dict:
        return self.c.get("/state").json()

    def act(self, action: str, **args) -> tuple[int, dict]:
        r = self.c.post(f"/setup/{action}", json=args)
        return r.status_code, r.json()

    def ok(self, action: str, **args) -> dict:
        code, j = self.act(action, **args)
        if code != 200:
            raise AssertionError(f"{action} {args}: {code} {j}")
        return j

    def post(self, path: str, body: dict | None = None) -> dict:
        return self.c.post(path, json=body or {}).json()

    def until(self, what: str, pred, timeout: float = 30.0) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            s = self.state()
            try:
                if pred(s):
                    return s
            except (KeyError, TypeError, IndexError):
                pass
            time.sleep(0.2)
        raise AssertionError(f"waited {timeout:.0f} s for {what}; task {json.dumps(s.get('task'))[:400]}")

    def close(self) -> None:
        self.p.terminate()
        try:
            self.p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.c.close()
        self.log.close()


def saved(config: Path) -> dict:
    return json.loads(config.read_text())


def ready(s: dict) -> bool:
    """The tracking controller is there and its detector loaded (lock-on and the commands do nothing until then)."""
    return s["tracking"] is not None and s["tracking"].get("loading") is False


def step_is(step: str, phase: str | None = None):
    return lambda s: s["task"] and s["task"]["step"] == step and (phase is None or s["task"]["sub"].get("phase") == phase)


def at_rest(p: Program) -> dict:
    return p.until("the head at rest", lambda s: s["head"]["pose"] is not None and not s["head"]["moving"], 10)


def drive_zone(p: Program, moves=((0, 14), (0, -26), (-42, 0), (42, 0))) -> list:
    """Drive with the jog (the arrow keys' endpoint) to each edge and confirm it."""
    p.until("the safe zone driving", step_is("zone", "drive"))
    p.until("the tracking controller (it drives the jogs)", lambda s: ready(s), 60)
    poses = []
    for dp, dt in moves:
        j = p.post("/jog", {"pan": dp, "tilt": dt})
        if not str(j.get("msg", "")).startswith("jog"):
            raise AssertionError(f"jog {dp:+d}/{dt:+d} refused: {j}")
        time.sleep(0.4)
        at_rest(p)
        poses.append(p.state()["head"]["pose"])
        p.ok("edge")
    return poses


def lock_on_the_dot(p: Program) -> list[str]:
    """Aim at the laptop screen the red dot runs on, click on the dot (its place from the sim relay's GET /truth):
    locked, still locked a few seconds later with the dot inside the lock's box."""
    bad = []
    p.post("/jog", {"pan": -25, "tilt": 12})  # from the calibration's pose to the screen, inside the zone
    time.sleep(0.4)
    at_rest(p)
    t0 = time.time()
    while time.time() - t0 < 30:
        tr = httpx.get(SIM_URL + "truth", timeout=5).json()
        if tr["in_view"]:
            break
        time.sleep(0.2)
    else:
        return [f"the red dot never in the picture after aiming at the screen: {tr}"]
    j = p.post("/lock", {"x": tr["x"] / tr["w"], "y": tr["y"] / tr["h"], "via": "click"})
    try:
        p.until("locked", lambda s: s["tracking"]["lockon"]["lock"]["state"] == "locked", 60)
    except AssertionError as e:
        return [f"a click on the red dot did not lock on ({j}): {e}"]
    time.sleep(3.0)
    lk = p.state()["tracking"]["lockon"]["lock"] or {}
    tr = httpx.get(SIM_URL + "truth", timeout=5).json()
    box = lk.get("box")
    if lk.get("state") != "locked" or not box or tr["x"] is None \
            or not (box[0] <= tr["x"] <= box[2] and box[1] <= tr["y"] <= box[3]):
        bad.append(f"3 s after the lock: lock {lk.get('state')} box {box}, the red dot at ({tr['x']}, {tr['y']})")
    bad += picture_rate(p)
    p.post("/stop")
    return bad


def picture_rate(p: Program) -> list[str]:
    """Pictures per second while locked (the page's Advanced options): 30 takes every picture of the sim's 30 a
    second, 15 (not on an Intel Mac) half of them, at once; a rate that is not offered is refused."""
    bad = []
    m = p.state()["lock_model"]
    offered = [30] if intel() else [30, 15]
    if (m["picture_rate"], m["picture_rates"]) != (30, offered):
        bad.append(f"pictures per second: 30 of {offered} expected, {m}")
    for rate in {20, 15} - set(offered):
        code, j = p.act("picture-rate", rate=rate)
        if code != 409:
            bad.append(f"picture-rate {rate} not refused: {code} {j}")
    for rate in reversed(offered):
        if p.ok("picture-rate", rate=rate)["lock_model"]["picture_rate"] != rate:
            bad.append(f"picture-rate {rate}: /state does not say so")
        time.sleep(5.5)  # read again within 1 s, then two of the 2 s windows vision_fps is measured over
        t = p.state()["tracking"]
        if t["lockon"]["lock"]["state"] != "locked" or abs(t["vision_fps"] - min(rate, t["cam_fps"])) > 1.5:
            bad.append(f"picture-rate {rate}: {t['vision_fps']:.1f} pictures a second of {t['cam_fps']:.1f}, "
                       f"lock {t['lockon']['lock']['state']}")
    return bad


def part_first(cfg: Path) -> list[str]:
    bad = []
    p = Program(cfg)
    try:
        s = p.state()
        # the head step first (HEAD-STEP-PLAN.md); with the sim head found it moves on to the controller by itself
        if not (s["task"] and s["task"]["kind"] == "first" and s["task"]["step"] in ("head", "controller") and s["open"]):
            bad.append(f"first start: not the first run's head step ({s['task']})")
        p.until("the head found", lambda s: s["head"]["state"] == "found")
        p.until("the head step moved on by itself", lambda s: s["task"] and s["task"]["step"] == "controller", 10)
        p.ok("pad", connected=False)
        p.ok("input", kind="stream")
        code, j = p.act("connect", kind="stream", url="rtsp://10.0.0.5/", zoom="none", name="Sim cam")
        if code != 409 or j.get("error") != "Start with http:// or https://":
            bad.append(f"rtsp url: {code} {j}")
        p.ok("connect", kind="stream", url=SIM_URL, zoom="sim_relay", name="Sim cam")
        s = p.until("the zone step after connecting", step_is("zone", "ask"), 30)
        if not s["camera"]["live"] or s["camera"]["name"] != "Sim cam":
            bad.append(f"camera not live after the camera step: {s['camera']}")
        f = saved(cfg)
        if f.get("version") != 2 or f["cameras"].get("Sim cam", {}).get("heads") != {}:
            bad.append(f"camera not saved at once with empty heads: {f}")
        p.ok("zone-go")
        poses = drive_zone(p)
        s = p.until("the calibration step", step_is("cal", "ask"))
        z = s["task"]["zone"]
        exp_tilt = sorted([poses[0][1], poses[1][1]])
        if [round(v) for v in z["tilt"]] != [round(v) for v in exp_tilt] or round(z["pan"][0]) != round(poses[3][0]) \
                or round(z["pan"][1]) != round(poses[2][0]):
            bad.append(f"zone {z} from the edges {poses}")
        p.ok("cal-go")
        p.until("the calibration running", step_is("cal", "run"), 5)
        if not str(p.post("/command", follow("box")).get("msg", "")).startswith("refused"):
            bad.append("a command was taken while the calibration moved the head")
        s = p.until("saved after the calibration", lambda s: s["task"] and s["task"]["step"] == "saved"
                    or step_is("cal", "result")(s), 120)
        if s["task"]["step"] != "saved":
            bad.append(f"calibration not all three measured: {s['task']['sub']}")
        elif s["task"]["msg"] != 'Calibrated. Saved as "Sim cam".':
            bad.append(f"saved message: {s['task']['msg']}")
        elif [(r["what"], r["ok"], bool(r["value"]), bool(r.get("rough"))) for r in s["task"].get("calResults") or []] != [
                ("Camera direction", True, True, False), ("Picture scale", True, False, False),
                ("Picture delay", True, True, False)]:
            bad.append(f"all three: the results shown {s['task'].get('calResults')}")
        s = p.until("the panel folded after setup", lambda s: s["task"] is None and not s["open"], 10)
        f = saved(cfg)
        e = f["cameras"]["Sim cam"]["heads"].get("sim") or {}
        if not (e.get("calibration", {}).get("f_px") and e.get("safe_zone", {}).get("tilt") and f["last_used"] == "Sim cam"):
            bad.append(f"saved file after the first run: {f}")
        if e.get("calibration", {}).get("direction") != {"flip": [False, False], "name": "normal"}:
            bad.append(f"the calibration did not save the (upright) sim camera's direction as normal: {e.get('calibration')}")
        if s["zone_in_force"] != e.get("safe_zone"):
            bad.append(f"the zone in force is not the saved one: {s['zone_in_force']}")
        bad += lock_on_the_dot(p)
    finally:
        p.close()
    return bad


def status_head_line() -> str:
    r = subprocess.run([str(ROOT / "smart-tracker"), "--port", str(PAGE_PORT), "status"], cwd=ROOT, env=outside_env(),
                       capture_output=True, text=True, timeout=30)
    return next((ln for ln in r.stdout.splitlines() if ln.startswith("Head:")), f"(no Head line: {r.stdout[-200:]!r})")


def head_lost_and_found(p: Program, gone: Path, zone: dict) -> list[str]:
    """The head's link drops (the sim head unplugged while the program runs): /state and status say so; plugged
    back in, the program finds it again by itself (it looks every few seconds), stopped, the zone in force."""
    bad = []
    gone.touch()
    s = p.until("the loss noticed", lambda s: s["head"]["lost"] and s["head"]["state"] == "not found", 15)
    if "unplugged" not in (s["head"]["why"] or "") or s["head"]["pose"] is not None:
        bad.append(f"head lost: /state says why {s['head']['why']!r}, pose {s['head']['pose']}")
    line = status_head_line()
    if not (line.startswith("Head:        not found (") and "unplugged" in line):
        bad.append(f"head lost: ./smart-tracker status says {line!r}")
    gone.unlink()
    s = p.until("the head found again by itself", lambda s: s["head"]["state"] == "found" and ready(s), 20)
    s = at_rest(p)
    if s["head"]["lost"] or s["head"]["moving"] or s["zone_in_force"] != zone:
        bad.append(f"head found again: lost {s['head']['lost']!r}, moving {s['head']['moving']}, zone {s['zone_in_force']}")
    line = status_head_line()
    if not line.startswith("Head:        found: "):
        bad.append(f"head found again: ./smart-tracker status says {line!r}")
    return bad


def part_reload(cfg: Path) -> list[str]:
    bad = []
    before = cfg.read_bytes()
    zone = saved(cfg)["cameras"]["Sim cam"]["heads"]["sim"]["safe_zone"]
    gone = cfg.with_suffix(".gone")  # while this file exists the sim head is unplugged (SMART_TRACKER_SIM_HEAD_GONE)
    gone.unlink(missing_ok=True)
    p = Program(cfg, {"SMART_TRACKER_SIM_HEAD_GONE": str(gone)})
    try:
        s = p.until("the saved camera live with its tracking controller",
                    lambda s: s["camera"]["live"] and s["head"]["state"] == "found" and s["tracking"] is not None, 60)
        if s["camera"]["name"] != "Sim cam" or s["task"] is not None or s["open"]:
            bad.append(f"second start: camera {s['camera']['name']}, task {s['task']}, open {s['open']}")
        if s["zone_in_force"] != zone:
            bad.append(f"second start: the zone in force {s['zone_in_force']}, saved {zone}")
        if s["tracking"]["optics"]["source"] != "measured":
            bad.append(f"second start: the optics in use are not the measured calibration: {s['tracking']['optics']}")
        bad += head_lost_and_found(p, gone, zone)
    finally:
        gone.unlink(missing_ok=True)
        p.close()
    if cfg.read_bytes() != before:
        bad.append("the second start changed the saved file")
    return bad


PARTS = [("first", part_first), ("reload", part_reload)]


def main() -> None:
    only = sys.argv[1:]
    tmp = Path(tempfile.mkdtemp(prefix="enginetest-"))
    cfg = tmp / "smart-tracker.json"
    fails = 0
    for name, fn in PARTS:
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            bad = fn(cfg)
        except Exception as e:  # noqa: BLE001
            bad = [f"{type(e).__name__}: {e}"]
        print(f"{'ok  ' if not bad else 'FAIL'} {name} ({time.time() - t0:.0f} s)", flush=True)
        for b in bad:
            print("     " + b)
        fails += bool(bad)
    print(f"(logs and saved files in {tmp})")
    print("ALL OK" if not fails else f"{fails} part(s) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
