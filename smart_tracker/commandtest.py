"""The commands (smart_tracker/commands.py) on the simulator, and the sentences through OpenAI.

    .venv/bin/python -m smart_tracker.commandtest          (~30 s; no hardware)

(a) no key needed: every command carried out on the simulator (sim head, sim camera, sim zoom) with
    the line the command line shows, the refusals, wrong arguments refused, and without a key: "stop"
    still works, anything else says the key is missing.
(b) only when there is a key (OPENAI_API_KEY, or a .env upward from here): about fifteen sentences
    through `interpret` with the command expected, and one spoken clip (macOS `say` + `afconvert`)
    through `transcribe`; the time each call took. This uses the key: about twenty calls.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time

from . import ai, commands, engine as E
from .commands import Command
from .safezonetest import _engine, rest

SENTENCES = [
    ("can you get the mug in the middle", "place", {"object": "mug", "horizontal": "centre", "vertical": "centre"}),
    ("keep the train in shot", "follow", {"object": "train"}),
    ("put the lamp bottom left", "place", {"object": "lamp", "horizontal": "left", "vertical": "lower"}),
    ("a bit closer", "zoom", {"direction": "in", "amount": "small"}),
    ("zoom all the way out", "zoom", {"direction": "out", "amount": "large"}),
    ("nudge it left", "move", {"direction": "left", "amount": "small"}),
    ("look up a little", "move", {"direction": "up", "amount": "small"}),
    ("let it go", "let_go", {}),
    ("stop", "stop", {}),
    ("what's the weather", "not_a_command", None),
    ("follow the red dot", "follow", {"object": "red dot"}),
    ("put the person in the right third", "place", {"object": "person", "horizontal": "right", "vertical": "centre"}),
    ("pan right a lot", "move", {"direction": "right", "amount": "large"}),
    ("zoom in", "zoom", {"direction": "in", "amount": "medium"}),
    ("track the wakeboarder", "follow", {"object": "wakeboarder"}),
    ("stop following", "stop", {}),
]


def part_a() -> list[str]:  # noqa: C901
    bad = []
    from .sim import SimZoom
    from .zoom import ZoomControl
    e, raw, cam = _engine()
    sp = e.spike
    sz = SimZoom()
    zc = ZoomControl(sz, sz.name, "sim", log=lambda m: None)
    zc.start()
    E.W.zoom = zc

    def do(name: str, args: dict | None = None):
        try:
            line = e.do(Command(name, args or {}))
            return line["text"], line["ok"]
        except E.Refused as x:
            return f"refused: {x}", False

    def want(what, got, text, ok=True):
        if got != (text, ok):
            bad.append(f"{what}: {got!r}, not {(text, ok)!r}")
    try:
        p0 = rest(raw)
        want("move left", do("move", {"direction": "left", "amount": "small"}), "Moving left.")
        time.sleep(0.2)
        p1 = rest(raw)
        dp = ((p1[0] - p0[0] + 180) % 360) - 180
        if not 3.0 <= dp <= 8.0:  # the head's pan grows to the left
            bad.append(f"move left small: pan moved {dp:+.1f} deg, not about +{commands.MOVE_PAN_DEG['small']:.0f}")
        want("move up", do("move", {"direction": "up", "amount": "medium"}), "Moving up.")
        time.sleep(0.2)
        p2 = rest(raw)
        if not 3.0 <= p2[1] - p1[1] <= 7.0:
            bad.append(f"move up medium: tilt moved {p2[1] - p1[1]:+.1f} deg, not about +5")
        x0 = sz.x_true()
        want("zoom in", do("zoom", {"direction": "in", "amount": "medium"}), "Zooming in.")
        time.sleep(1.4)
        x1 = sz.x_true()
        if not x1 > x0 * 1.3:
            bad.append(f"zoom in medium: {x0:.2f}x -> {x1:.2f}x")
        want("zoom out", do("zoom", {"direction": "out", "amount": "small"}), "Zooming out.")
        time.sleep(0.9)
        if not sz.x_true() < x1:
            bad.append(f"zoom out small: {x1:.2f}x -> {sz.x_true():.2f}x")
        want("zoom stopped by Stop", do("zoom", {"direction": "in", "amount": "large"}), "Zooming in.")
        time.sleep(0.3)
        want("stop", do("stop"), "Stopped.", False)
        xa = sz.x_true()
        time.sleep(0.8)
        if sz.x_true() > xa * 1.02:
            bad.append(f"the zoom went on after Stop: {xa:.2f}x -> {sz.x_true():.2f}x")
        want("place", do("place", {"object": "mug", "horizontal": "centre", "vertical": "centre"}), "Centring: the mug")
        if sp.goal is None or (sp.goal.tx, sp.goal.ty) != (0.5, 0.5):
            bad.append(f"place centre: the goal {sp.goal}")
        want("place a third", do("place", {"object": "box", "horizontal": "left", "vertical": "lower"}), "Centring: the box")
        if sp.goal is None or sp.goal.where != "lower left third":
            bad.append(f"place lower left: the goal {sp.goal}")
        want("follow", do("follow", {"object": "box"}), "Following: the box")
        time.sleep(1.5)
        want("let go", do("let_go"), "Let go.")
        time.sleep(0.3)
        if sp.state != "idle" or sp.target is not None or e.stopped_t > e.last_cmd["t"]:
            bad.append(f"let go: state {sp.state}, target {sp.target!r}, a Stop {e.stopped_t > e.last_cmd['t']}")
        want("not a command", do("not_a_command", {"reason": "test"}), "Didn't understand that.", False)
        # refusals from the existing entry points
        E.W.zoom = None
        want("zoom on a fixed zoom", do("zoom", {"direction": "in", "amount": "small"}), "refused: This camera's zoom is fixed.", False)
        if (e.command_view() or {}).get("text") != "This camera's zoom is fixed.":
            bad.append(f"the line after the fixed zoom: {e.command_view()}")
        E.W.zoom = zc
        e.moving_by_itself = "the calibration"
        want("follow while the calibration moves", do("follow", {"object": "box"}),
             "Can't follow now: the calibration is moving the head.", False)
        want("move while the calibration moves", do("move", {"direction": "left", "amount": "small"}),
             "Can't move now: the calibration is moving the head.", False)
        want("zoom while the calibration moves", do("zoom", {"direction": "in", "amount": "small"}),
             "refused: the calibration is moving the head", False)
        e.moving_by_itself = None
        # wrong arguments
        for name, args, err in (("dance", {}, "There is no command called 'dance'."),
                                ("zoom", {"direction": "left", "amount": "small"}, "Wrong arguments for zoom"),
                                ("place", {"object": "mug"}, "Wrong arguments for place"),
                                ("stop", {"now": True}, "Wrong arguments for stop"),
                                ("follow", {"object": 3}, "Wrong arguments for follow")):
            got = do(name, args)[0]
            if not got.startswith("refused: " + err):
                bad.append(f"{name} {args}: {got!r}")
        # without a key: "stop" works (no network), the rest says the key is missing
        real = ai.key
        ai.key = lambda: None  # type: ignore[assignment]
        try:
            if commands.interpret("Stop!").name != "stop":
                bad.append("stop without a key: not the stop command")
            try:
                commands.interpret("follow the train")
                bad.append("follow without a key: not refused")
            except E.Refused as x:
                if str(x) != ai.NO_KEY:
                    bad.append(f"follow without a key: {x}")
            if e.state()["ai"] != {"key": False}:
                bad.append(f"/state ai without a key: {e.state()['ai']}")
        finally:
            ai.key = real
        # no camera / no head: the reason
        e.spike = None
        got = do("follow", {"object": "box"})[0]
        if got != f"refused: {e._no_tracker_reason()}":
            bad.append(f"follow without a tracking controller: {got!r}")
    finally:
        E.W.zoom = None
        zc.close()
        sp.close()
        cam.close()
    return bad


def part_b() -> list[str]:
    bad = []
    print(f"     models: commands {ai.COMMAND_MODEL}, speech {ai.SPEECH_MODEL}")
    print(f"     {'sentence':38} {'ms':>5}  got")
    for text, name, args in SENTENCES:
        t0 = time.time()
        try:
            c = commands.interpret(text)
        except E.Refused as x:
            bad.append(f"{text!r}: {x}")
            continue
        ms = (time.time() - t0) * 1000
        ok = c.name == name and (args is None or c.args == args)
        print(f"  {'ok' if ok else '!!'} {text!r:38} {ms:5.0f}  {c.name} {c.args}")
        if not ok:
            bad.append(f"{text!r}: {c.name} {c.args}, expected {name} {args}")
        else:
            try:
                commands.validate(c)
            except E.Refused as x:
                bad.append(f"{text!r}: {x}")
    if not (shutil.which("say") and shutil.which("afconvert")):
        print("     (no macOS say / afconvert: the spoken clip is not checked)")
        return bad
    d = tempfile.mkdtemp(prefix="commandtest-")
    try:
        aiff, m4a = os.path.join(d, "clip.aiff"), os.path.join(d, "clip.m4a")
        subprocess.run(["say", "-o", aiff, "follow the train"], check=True)
        subprocess.run(["afconvert", "-f", "mp4f", "-d", "aac", aiff, m4a], check=True, capture_output=True)
        with open(m4a, "rb") as f:
            audio = f.read()
        t0 = time.time()
        try:
            heard = ai.transcribe(audio, "audio/mp4")
        except ai.AIError as x:
            return bad + [f"transcribe: {x}"]
        print(f"     transcribe {len(audio) // 1024} kB: {heard!r} {(time.time() - t0) * 1000:.0f} ms")
        if "follow the train" not in heard.lower().strip(" .!"):
            bad.append(f"transcribe: heard {heard!r}")
    finally:
        shutil.rmtree(d, ignore_errors=True)  # no recordings kept
    return bad


def main() -> None:
    os.environ.setdefault("SPIKE_REC", "0")
    fails = 0
    parts = [("a: every command, no key needed", part_a)]
    if ai.has_key():
        parts.append(("b: sentences through OpenAI", part_b))
    else:
        print("(no OpenAI key: part b, the sentences through OpenAI, not run)")
    for name, fn in parts:
        t0 = time.time()
        try:
            bad = fn()
        except Exception as x:  # noqa: BLE001
            bad = [f"{type(x).__name__}: {x}"]
        print(f"{'ok  ' if not bad else 'FAIL'} {name} ({time.time() - t0:.0f} s)", flush=True)
        for b in bad:
            print("     " + b)
        fails += bool(bad)
    print("ALL OK" if not fails else f"{fails} part(s) FAILED")
    sys.stdout.flush()
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()
