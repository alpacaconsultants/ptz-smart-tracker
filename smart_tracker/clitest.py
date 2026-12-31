"""Every ./smart-tracker command once, against the running program on the simulator (UI-OVERHAUL-PLAN.md 4.5).

    .venv/bin/python -m smart_tracker.tests clitest       (~2.5 min; no hardware, no browser, no OpenAI key used)

Checks the exit codes (0 ok, 1 refused or failed, 2 usage, 3 not running), that --json prints one JSON object, that
every command's --help shows an example, and that nothing ever asks a question (stdin is closed). One start of the
program (scratch saved file and settings), then the setup by commands only: `camera add --stream` (the sim relay),
`safe-zone set`, one measured `calibrate`; then `do` with each command, `say "stop"`, `stop`, the refusals an agent
meets (a zone too small, a dead stream, no phone, a fixed zoom, an unknown camera, a taken name), a second camera by
`camera add --device`, `camera set / use / rename / delete`, `safe-zone show / clear`, `calibrate --skip`,
`head` / `head look`, `lock-model` (shown, changed and changed back, each model's frame sizes), `cameras`, `status`; then the program stopped: every command exits 3 with the one
sentence. (`say` with a sentence goes to OpenAI: only its refusal without a key is checked here.)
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
from smart_tracker.testrun import SETTINGS_ENV, command

HERE = Path(__file__).resolve().parent.parent
PORT, SIM_PORT = 9471, 9472
SIM_URL = f"http://127.0.0.1:{SIM_PORT}/"
NOT_RUNNING = "Smart Tracker is not running: start it with ./smart-tracker start"
# the lock model counts as chosen as after the first-start question: lockModel in the scratch settings (this machine's
# recommended one), no LOCK_MODEL (it would override the file, and `lock-model` could not change the model)
LOCK_MODEL = lockmodel.recommended()


def env(cfg: Path) -> dict:
    e = {k: v for k, v in os.environ.items() if not k.startswith("SMART_TRACKER") and k != "LOCK_MODEL"}
    e.update({"SMART_TRACKER_SIM": "1", "SMART_TRACKER_SIM_PORT": str(SIM_PORT), "SMART_TRACKER_CONFIG": str(cfg),
              SETTINGS_ENV: str(cfg.parent / "settings.json"), "SMART_TRACKER_PORT": str(PORT),
              "HEADCAM_RELAY": "http://127.0.0.1:9479", "SMART_TRACKER_SIM_DEVICES": "Sim Capture A"})
    return e


def run(cfg: Path, *args: str, timeout: float = 120) -> tuple[int, str, str]:
    r = subprocess.run([str(HERE / "smart-tracker"), *args], cwd=HERE, env=env(cfg), capture_output=True, text=True,
                       timeout=timeout, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout, r.stderr


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="clitest-"))
    cfg = tmp / "smart-tracker.json"
    bad: list[str] = []

    def check(what: str, ok: bool, detail: str = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {what}" + (f"  ({detail})" if detail and not ok else ""), flush=True)
        if not ok:
            bad.append(what)

    def expect(what: str, args: tuple, code: int = 0, out: str | None = None, err: str | None = None,
               timeout: float = 120) -> tuple[int, str, str]:
        c, o, e = run(cfg, *args, timeout=timeout)
        ok = c == code and (out is None or out in o) and (err is None or err in e)
        check(what, ok, f"exit {c}, stdout {o.strip()[-300:]!r}, stderr {e.strip()[-300:]!r}")
        return c, o, e

    def jget(what: str, args: tuple) -> dict:
        c, o, e = run(cfg, *args)
        try:
            j = json.loads(o)
            check(what + ": one JSON object", c == 0 and isinstance(j, dict) and len(o.strip().splitlines()) == 1, o[-200:])
            return j
        except ValueError:
            check(what + ": one JSON object", False, f"exit {c}, {o[-200:]!r} {e[-200:]!r}")
            return {}

    def state() -> dict:
        return httpx.get(f"http://127.0.0.1:{PORT}/state", timeout=10).json()

    def head_at_rest(secs: float) -> None:
        t0 = time.time()
        while time.time() - t0 < secs:
            h = state()["head"]
            if h["pose"] and not h["moving"]:
                return
            time.sleep(0.3)

    # without the program: usage errors (2), --help, the two commands that work without it
    expect("usage error -> 2", ("camera", "add"), 2)
    expect("usage error: an unknown command -> 2", ("dance",), 2)
    expect("usage error: lock-model takes heavy or light -> 2", ("lock-model", "sideways"), 2)
    # negative angles as documented (F1): a value, not an option (not running -> 3, not usage)
    expect("safe-zone set --tilt -10,24 --pan -60,56 parses", ("safe-zone", "set", "--tilt", "-10,24", "--pan", "-60,56"),
           3, err=NOT_RUNNING)
    for args in ((), ("start",), ("status",), ("cameras",), ("camera", "add"), ("camera", "use"), ("camera", "rename"),
                 ("camera", "delete"), ("camera", "set"), ("safe-zone", "set"), ("safe-zone", "clear"),
                 ("safe-zone", "show"), ("calibrate",), ("say",), ("do",), ("commands",), ("stop",), ("head",),
                 ("plugins",), ("lock-model",)):
        expect(f"--help with an example: {' '.join(args) or '(none)'}", (*args, "--help"), 0, out="example: ./smart-tracker")
    j = jget("commands --json (works without the program)", ("commands", "--json"))
    check("commands: all seven, each with a description and a strict schema",
          [x["name"] for x in j.get("commands", [])] == ["place", "follow", "stop", "let_go", "zoom", "move", "not_a_command"]
          and all(x["description"] and x["params"]["additionalProperties"] is False
                  and sorted(x["params"]["required"]) == sorted(x["params"]["properties"]) for x in j.get("commands", [])),
          str(j)[:300])
    expect("do: a missing argument -> 2", ("do", "place", "--object", "box"), 2, err="place needs --horizontal, --vertical")
    expect("do: an argument it doesn't take -> 2", ("do", "stop", "--object", "box"), 2, err="stop doesn't take --object")
    j = jget("plugins --json (works without the program)", ("plugins", "--json"))
    check("plugins: the test zoom plugin and the sim head driver listed",
          any(p["key"] == "sim_relay" for p in j.get("zoom_plugins", [])) and any(h["key"] == "sim" for h in j.get("head_drivers", [])))

    # the lock's frame sizes: only a size the model has on this Mac; an old one falls back to its default, with a line
    light = [512] if intel() else [768, 512]
    old = lockmodel.settings_choice({"lockModel": "light", "lockPictureSize": 448})
    check("an old lockPictureSize (448): the default frame size and one log line", old[:2] == ("light", light[0])
          and len(old[2]) == 1, str(old))
    (tmp / "settings.json").write_text(json.dumps({"lockModel": LOCK_MODEL}))
    # start, in the background (through smart_tracker.testrun: its own settings; ./smart-tracker start runs the same
    # `python -m smart_tracker start`)
    log = open(tmp / "start.log", "w")
    prog = subprocess.Popen(command("smart_tracker", "start", "--no-browser"), cwd=HERE, env=env(cfg),
                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while time.time() - t0 < 90:
            if run(cfg, "status")[0] == 0:
                break
            time.sleep(0.5)
        expect("start again while running: its address, exit 0", ("start", "--no-browser"), 0,
               out=f"already running: http://127.0.0.1:{PORT}")
        c, o, e = expect("status (first run)", ("status",), 0, out="Setting up:  First run")
        check("status says what to do next", "camera add" in o, o)
        j = jget("status --json", ("status", "--json"))
        check("status --json: the setting up step", (j.get("setting_up") or {}).get("step") in ("head", "controller"), str(j)[:300])
        t0 = time.time()
        while time.time() - t0 < 20 and run(cfg, "head", "--json")[1].find('"found"') < 0:
            time.sleep(0.5)
        expect("head", ("head",), 0, out="Head found: Simulated head (reports while moving)")
        jh = jget("head --json", ("head", "--json"))
        check("head --json: found with a pose", jh.get("state") == "found" and jh.get("pose") is not None, str(jh))
        j = jget("lock-model --json", ("lock-model", "--json"))
        check("lock-model --json: chosen, the model in use", j.get("chosen") is True and j.get("model") in ("heavy", "light"),
              str(j))
        expect("lock-model: the one in use", ("lock-model",), 0, out="Lock model: ")

        def lock_is(m: str, size: int, sizes: list[int]) -> None:  # the lock's worker ready again with it
            t0, j = time.time(), {}
            while time.time() - t0 < 180:  # a size used for the first time builds its Core ML files
                j = json.loads(run(cfg, "status", "--json")[1] or "{}").get("lock_model") or {}
                if j.get("model") == m and j.get("frame_size") == size and j.get("ready"):
                    break
                time.sleep(1.0)
            check(f"status --json: {m} at {size}, ready", j.get("chosen") is True and j.get("model") == m
                  and j.get("frame_size") == size and j.get("frame_sizes") == sizes and j.get("ready") is True, str(j))

        def frame_size(size: int) -> int:  # the page's Advanced options
            return httpx.post(f"http://127.0.0.1:{PORT}/setup/frame-size", json={"size": size}, timeout=30).status_code

        for m in ("light" if LOCK_MODEL == "heavy" else "heavy", LOCK_MODEL):
            expect(f"lock-model {m} (a change: the lock reloads)", ("lock-model", m), 0, out=f"Lock model: {m}")
            sizes = light if m == "light" else [512]
            lock_is(m, sizes[0], sizes)
            check(f"frame size 448 for {m}: refused", frame_size(448) == 409)
            for size in sizes[1:]:
                check(f"frame size {size} for {m}: taken", frame_size(size) == 200)
                lock_is(m, size, sizes)
        # the camera, by commands
        expect("camera add: a bad zoom plugin is refused (1)", ("camera", "add", "--stream", SIM_URL, "--zoom", "nope"), 1,
               err="The nope zoom plugin isn't in the plugins folder")
        c, o, e = expect("camera add --stream (with the sim relay's zoom plugin)",
                         ("camera", "add", "--stream", SIM_URL, "--zoom", "sim_relay", "--name", "Cli cam"), 0,
                         out='Added "Cli cam"')
        check("camera add says the safe zone is next", "safe-zone set" in o, o)
        expect("camera use while it is being set up: refused (1)", ("camera", "use", "Cli cam"), 1,
               err="Finish or cancel what is being set up first.")
        expect("calibrate before the safe zone: refused (1)", ("calibrate",), 1, err="Set the safe zone first")
        expect("safe-zone set: bad numbers -> 2", ("safe-zone", "set", "--tilt", "x", "--pan", "1,2"), 2)
        # point the camera at detail first, as a person would (the sim's start view ends its sideways sweep on the
        # laptop screen's periodic grid, where phase correlation aliases): one jog down through the page's API,
        # then the zone around where it rests
        t0 = time.time()
        while time.time() - t0 < 60 and not state().get("tracking"):
            time.sleep(0.5)
        j = httpx.post(f"http://127.0.0.1:{PORT}/jog", json={"pan": 0, "tilt": -12}, timeout=10).json()
        check("aim the camera at detail (jog through the API)", str(j.get("msg", "")).startswith("jog"), str(j))
        time.sleep(1.0)
        head_at_rest(15)
        st = jget("status --json", ("status", "--json"))
        pose = st["head"]["pose"]
        tilt = f"{pose[1] - 6:.0f},{pose[1] + 20:.0f}"
        pan = f"{pose[0] - 5:.0f},{pose[0] + 40:.0f}"
        expect("safe-zone set (numbers)", ("safe-zone", "set", "--tilt", tilt, "--pan", pan), 0, out="Safe zone saved")
        c, o, e = expect("calibrate (moves the head; measured)", ("calibrate",), 0, out='Calibrated. Saved as "Cli cam".',
                         timeout=180)
        check("calibrate printed the three results, all passed",
              "  ✓ Camera direction: normal\n" in o and "  ✓ Picture scale\n" in o and "  ✓ Picture delay: " in o
              and "✗" not in o and "●" not in o, o)
        f = json.loads(cfg.read_text())
        e_ = f["cameras"]["Cli cam"]["heads"]["sim"]
        check("saved: zone and measured calibration (direction normal) on the sim head",
              bool(e_["safe_zone"] and e_["calibration"].get("f_px"))
              and e_["calibration"].get("direction") == {"flip": [False, False], "name": "normal"}, str(e_))
        c, o, e = run(cfg, "status")
        check("status: the calibration line", f"Calibration: measured {e_['calibration'].get('measured')}\n" in o, o)
        jz = jget("safe-zone show --json", ("safe-zone", "show", "--json"))
        check("safe-zone show --json: the zone, in force", jz.get("safe_zone") == e_["safe_zone"] and jz.get("in_force") == e_["safe_zone"])
        expect("safe-zone show", ("safe-zone", "show"), 0, out="Cli cam: safe zone tilt")
        # each command of `do` once, `say "stop"`, `stop`
        expect("do follow (0)", ("do", "follow", "--object", "box"), 0, out="Following: the box")
        expect("stop", ("stop",), 0, out="Stopped")
        expect("do place (0)", ("do", "place", "--object", "box", "--horizontal", "left", "--vertical", "lower"),
               0, out="Centring: the box")
        expect("do let_go (0)", ("do", "let_go"), 0, out="Let go.")
        expect("do move (0)", ("do", "move", "--direction", "left", "--amount", "small"), 0, out="Moving left.")
        expect("do zoom (0; the sim relay's own zoom)", ("do", "zoom", "--direction", "in", "--amount", "small"), 0,
               out="Zooming in.")
        expect("do stop (0)", ("do", "stop"), 0, out="Stopped.")
        expect("do not_a_command: not understood (1)", ("do", "not_a_command", "--reason", "test"), 1,
               out="Didn't understand that.")
        expect('say "stop": fixed, no OpenAI needed (0)', ("say", "Stop!"), 0, out="Stopped.")
        from . import ai
        if not ai.has_key():  # the suites run without one
            expect("say without an OpenAI key: refused with the sentence (1)", ("say", "follow the box"), 1, err=ai.NO_KEY)
        head_at_rest(15)
        # a refused calibrate leaves nothing open that was not open before it (T1)
        p_ = state()["head"]["pose"]
        expect("safe-zone set (too small for the calibration)", ("safe-zone", "set", "--tilt", f"{p_[1] - 2:.0f},{p_[1] + 2:.0f}",
                                                                  "--pan", f"{p_[0] - 3:.0f},{p_[0] + 3:.0f}"), 0)
        expect("calibrate in a zone too small: refused (1)", ("calibrate",), 1, err="too small")
        jt = jget("status --json after the refused calibrate", ("status", "--json"))
        check("after the refused calibrate: nothing being set up", jt.get("setting_up") is None, str(jt.get("setting_up")))
        expect("safe-zone clear (back to no limits)", ("safe-zone", "clear"), 0, out="Safe zone removed")
        pose_before = jget("head --json before calibrate --skip", ("head", "--json")).get("pose")
        expect("calibrate --skip on a set-up camera", ("calibrate", "--skip"), 0, out="Skipped. Using average values")
        f = json.loads(cfg.read_text())
        check("calibrate --skip: the default saved, the head not moved",
              f["cameras"]["Cli cam"]["heads"]["sim"]["calibration"] == {"default": True}
              and pose_before is not None
              and jget("head --json after calibrate --skip", ("head", "--json")).get("pose") == pose_before,
              str(f["cameras"]["Cli cam"]["heads"]["sim"]["calibration"]))
        # a failed add leaves things as they were (F6): the previous camera in use again, nothing open
        expect("camera add: a dead stream fails (1)", ("camera", "add", "--stream", "http://127.0.0.1:9/"), 1,
               err="Can't reach the stream")
        expect("camera add --phone with no phone: the link, then it gives up (1)",
               ("camera", "add", "--phone", "--timeout", "3"), 1, out="open this link:")
        t0 = time.time()
        while time.time() - t0 < 30:
            j = json.loads(run(cfg, "status", "--json")[1] or "{}")
            if j.get("camera", {}).get("picture_live"):
                break
            time.sleep(0.5)
        check("after the failed adds: nothing being set up, the previous camera live again",
              j.get("setting_up") is None and j.get("camera", {}).get("name") == "Cli cam"
              and j.get("camera", {}).get("picture_live") is True, json.dumps({k: j.get(k) for k in ("camera", "setting_up")})[:600])
        # a second camera (a capture device, fixed zoom), then set / use / rename / delete
        expect("camera add --device --name", ("camera", "add", "--device", "Sim Capture A", "--name", "Dev cam"), 0,
               out='Added "Dev cam"')
        expect("safe-zone clear (its step)", ("safe-zone", "clear"), 0, out="Safe zone removed")
        expect("calibrate --skip (its step)", ("calibrate", "--skip"), 0, out='Saved as "Dev cam"')
        expect("do zoom: this camera's zoom is fixed (1)", ("do", "zoom", "--direction", "in", "--amount", "small"), 1,
               err="This camera's zoom is fixed.")
        j = jget("cameras --json", ("cameras", "--json"))
        names = [c_["name"] for c_ in j.get("cameras", [])]
        check("cameras --json: both, the second in use", sorted(names) == ["Cli cam", "Dev cam"] and j.get("in_use") == "Dev cam",
              str(names))
        expect("cameras", ("cameras",), 0, out="Cli cam")
        expect("camera set: a picture delay for this head", ("camera", "set", "Dev cam", "followDelayS", "0.3"), 0,
               out='"Dev cam" on sim: followDelayS')
        expect("camera set: a value out of range is refused (1)", ("camera", "set", "Dev cam", "followDelayS", "99"), 1)
        expect("camera use", ("camera", "use", "Cli cam"), 0, out='Using "Cli cam".')
        expect("camera use: unknown (1)", ("camera", "use", "Nope"), 1, err='There is no camera called "Nope".')
        expect("camera rename: onto a taken name (1)", ("camera", "rename", "Dev cam", "Cli cam"), 1,
               err='There is already one called "Cli cam"')
        expect("camera rename", ("camera", "rename", "Dev cam", "Second"), 0, out='Renamed')
        expect("camera delete", ("camera", "delete", "Second"), 0, out='Deleted "Second"')
        j = jget("cameras --json", ("cameras", "--json"))
        check("deleted", [c_["name"] for c_ in j.get("cameras", [])] == ["Cli cam"])
        expect("head look", ("head", "look"), 0, out="Head found")
        expect("status (set up)", ("status",), 0, out="Setting up:  nothing")
    finally:
        prog.terminate()
        try:
            prog.wait(timeout=20)
        except subprocess.TimeoutExpired:
            prog.kill()
        log.close()
    check("start: Ctrl-C / SIGTERM ends it cleanly (exit 0)", prog.returncode == 0, f"exit {prog.returncode}")
    # not running: every command that needs the program exits 3 with the sentence
    for args in (("status",), ("cameras",), ("camera", "use", "X"), ("camera", "set", "X", "followDelayS", "0.2"),
                 ("safe-zone", "show"), ("calibrate",), ("say", "follow the train"), ("do", "stop"), ("stop",), ("head",),
                 ("lock-model",)):
        expect(f"not running: {' '.join(args)} -> 3", args, 3, err=NOT_RUNNING)
    print(f"(saved file and log in {tmp})")
    print("ALL OK" if not bad else f"{len(bad)} check(s) FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
