"""Smart Tracker's commands: the one place that lists them (AI-COMMANDS-PLAN.md).

Everything typed in the box under the picture, spoken with push to talk, sent with `./smart-tracker
say` / `do`, or posted to POST /command ends here as one `Command` (a name and its arguments):

    interpret(text) -> Command          a sentence -> one command (only "stop" is fixed, the rest asks the AI)
    execute(engine, command) -> str     checks the arguments against the command's schema, carries it out

Each entry of COMMANDS has:
    name         what the AI, the API and `./smart-tracker do NAME` call it
    description  one plain line: what the AI reads to choose, what `./smart-tracker commands` prints
    params       a JSON schema of its arguments (strict: every property required, no others, enums
                 where the choice is closed)
    run          run(engine, args) -> the message the command line shows; it goes through the
                 program's existing entry points (the tracking controller, the zoom thread, Stop), so
                 every refusal that exists there (no camera, no head, a setup moving the head, the
                 safe zone, a head that can't be driven) still applies.

To add a command: add an entry here. Nothing else lists them.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import jsonschema

from . import engine as E
from .controller import Goal

# -- how much "a bit" / "a lot" is (the arrows on the page jog 2 degrees; /jog allows +-90 pan, +-30 tilt) --
MOVE_PAN_DEG = {"small": 5.0, "medium": 15.0, "large": 30.0}
MOVE_TILT_DEG = {k: v / 3 for k, v in MOVE_PAN_DEG.items()}   # tilt: a third of the pan
ZOOM_S = {"small": 0.3, "medium": 0.8, "large": 2.0}           # seconds of zooming
ZOOM_RATE = 0.6        # the zoom speed (-1..1), as the + / - keys and the wheel on the page
ZOOM_REPEAT_S = 0.1    # the zoom thread stops by itself 0.4 s after the last rate (smart_tracker/zoom.py WATCHDOG_S)

# "stop" never waits for the network and works without a key: checked before anything is sent
STOP_RE = re.compile(r"^(?:ok(?:ay)? |please )?(?:stop|halt|freeze|cancel|enough|stop (?:tracking|following))\b")

# where "place" puts the object, as a fraction of the picture (thirds)
_X = {"left": 1 / 3, "centre": 0.5, "right": 2 / 3}
_Y = {"upper": 1 / 3, "centre": 0.5, "lower": 2 / 3}


@dataclass
class Command:
    name: str
    args: dict = field(default_factory=dict)

    def view(self) -> dict:
        return {"name": self.name, "args": dict(self.args)}


@dataclass(frozen=True)
class Spec:
    name: str
    description: str
    params: dict
    run: Callable[["E.Engine", dict], str]


def _schema(**props) -> dict:
    """A strict JSON schema: every property required, no others."""
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _text(desc: str) -> dict:
    return {"type": "string", "description": desc}


def _one_of(desc: str, *choices: str) -> dict:
    return {"type": "string", "enum": list(choices), "description": desc}


OBJECT = _text("The thing to look for, as a short name in the singular without 'the' (for example: mug, "
               "red dot, person, train).")
AMOUNT = _one_of("How much: small (a bit, a little, a touch), medium (unsaid), large (a lot, all the way).",
                 "small", "medium", "large")


# -- carrying them out ---------------------------------------------------------------------------------
def _tracker(engine):
    """The tracking controller of the camera in use (it drives the head), or the reason there is none."""
    sp = engine.spike
    if sp is None:
        raise E.Refused(engine._no_tracker_reason())
    return sp


def goal_of(cmd: Command | None) -> Goal | None:
    """The tracking controller's goal for a place / follow command (None for the others)."""
    if cmd is None:
        return None
    a = cmd.args
    if cmd.name == "follow":
        return Goal(a["object"], where="track", track=True)
    if cmd.name == "place":
        h, v = a["horizontal"], a["vertical"]
        if h == "centre" and v == "centre":
            return Goal(a["object"])
        where = " ".join(w for w in ((v if v != "centre" else ""), (h if h != "centre" else "")) if w) + " third"
        return Goal(a["object"], _X[h], _Y[v], where)
    return None


def _goal(engine, args: dict, cmd: str, said: str | None) -> str:
    g = goal_of(Command(cmd, args))
    return _tracker(engine).go(g, said)


def run_place(engine, a: dict, said: str | None = None) -> str:
    return _goal(engine, a, "place", said)


def run_follow(engine, a: dict, said: str | None = None) -> str:
    return _goal(engine, a, "follow", said)


def run_stop(engine, a: dict, said: str | None = None) -> str:
    engine.stop(f'STOP ("{said.strip()}")' if said else "STOP (command)")
    return "stopped"


def run_let_go(engine, a: dict, said: str | None = None) -> str:
    """Ends the follow / the lock as touching the stick does (smart_tracker/controller.py _stick_take: cancel),
    not a Stop: the zoom keeps going, the command line doesn't say Stopped."""
    sp = _tracker(engine)
    if (h := sp.hold()) is not None:  # the stick is refused then too
        return f"refused: {h}"
    sp.unlock("let go")
    return "Let go."


def run_move(engine, a: dict, said: str | None = None) -> str:
    """The head turns a fixed amount, as the arrows on the page do (POST /jog: through the safe zone)."""
    d, n = a["direction"], a["amount"]
    pan = {"left": -1, "right": 1}.get(d, 0) * MOVE_PAN_DEG[n]
    tilt = {"down": -1, "up": 1}.get(d, 0) * MOVE_TILT_DEG[n]
    msg = _tracker(engine).jog(pan, tilt)
    return msg if msg.startswith("refused") else f"Moving {d}."


_zoom_turn = [0]  # a newer zoom command ends the one before


def run_zoom(engine, a: dict, said: str | None = None) -> str:
    """Zooms in or out for a fixed time through the zoom thread (the same as holding + or -)."""
    zc = E.W.zoom
    if zc is None:
        raise E.Refused("This camera's zoom is fixed.")  # POST /zoom's own refusals
    if engine.moving_by_itself:
        raise E.Refused(engine.hold_reason())
    v = ZOOM_RATE if a["direction"] == "in" else -ZOOM_RATE
    secs = ZOOM_S[a["amount"]]
    _zoom_turn[0] += 1
    turn, stopped = _zoom_turn[0], engine.stopped_t

    def mine() -> bool:  # not stopped, no newer zoom command, the same camera
        return _zoom_turn[0] == turn and engine.stopped_t == stopped and E.W.zoom is zc

    def go() -> None:
        t_end = time.time() + secs
        try:
            while time.time() < t_end and mine():
                zc.rate(v)
                time.sleep(min(ZOOM_REPEAT_S, max(0.0, t_end - time.time())))
        finally:
            if mine():
                zc.stop()
    threading.Thread(target=go, daemon=True, name="zoom-command").start()
    return f"Zooming {a['direction']}."


def run_not_a_command(engine, a: dict, said: str | None = None) -> str:
    return "didn't understand"


COMMANDS: list[Spec] = [
    Spec("place", "Point the camera so an object sits at a place in the picture: the centre (the default) or a "
                  "third (left / right, upper / lower). Once; it does not keep following.",
         _schema(object=OBJECT,
                 horizontal=_one_of("Where across the picture.", "left", "centre", "right"),
                 vertical=_one_of("Where up and down the picture (upper = top, lower = bottom).",
                                  "upper", "centre", "lower")),
         run_place),
    Spec("follow", "Keep following an object: the camera keeps it in the picture as it moves, until told to stop "
                   "or let go.", _schema(object=OBJECT), run_follow),
    Spec("stop", "Stop everything at once: the head, the zoom, any following.", _schema(), run_stop),
    Spec("let_go", "Stop following (let it go, forget it, release it) without stopping anything else.",
         _schema(), run_let_go),
    Spec("zoom", "Zoom the camera in (closer, tighter) or out (wider).",
         _schema(direction=_one_of("in = closer, tighter; out = wider.", "in", "out"), amount=AMOUNT), run_zoom),
    Spec("move", "Turn the head a fixed amount: left, right, up or down (pan or tilt by hand).",
         _schema(direction=_one_of("Which way the camera turns.", "left", "right", "up", "down"), amount=AMOUNT),
         run_move),
    Spec("not_a_command", "The sentence is not one of the other commands.",
         _schema(reason=_text("Why, in a few words.")), run_not_a_command),
]
BY_NAME = {c.name: c for c in COMMANDS}


def validate(cmd: Command) -> Spec:
    spec = BY_NAME.get(cmd.name)
    if spec is None:
        raise E.Refused(f"There is no command called {cmd.name!r}.")
    try:
        jsonschema.validate(cmd.args, spec.params)
    except jsonschema.ValidationError as e:
        raise E.Refused(f"Wrong arguments for {cmd.name}: {e.message}.") from None
    return spec


def execute(engine, cmd: Command, said: str | None = None) -> str:
    """Carry one command out -> the message for the command line. Raises engine.Refused (a plain
    sentence) when its arguments are wrong or it can't be done at all now."""
    return validate(cmd).run(engine, cmd.args, said)


def is_stop(text: str) -> bool:
    return bool(STOP_RE.match(" ".join(re.sub(r"[^a-z ]", " ", text.lower()).split())))


def tools() -> list[dict]:
    """COMMANDS as the AI's function tools: one strict function per command."""
    return [{"type": "function", "name": c.name, "description": c.description, "parameters": c.params, "strict": True}
            for c in COMMANDS]


def interpret(text: str) -> Command:
    """A sentence -> one command. "stop" first, without the network; everything else the AI chooses
    (smart_tracker/ai.py). Raises engine.Refused with the sentence a person sees (no key, OpenAI unreachable…)."""
    from . import ai
    if is_stop(text):
        return Command("stop")
    if not ai.has_key():
        raise E.Refused(ai.NO_KEY)
    try:
        name, args = ai.choose(text, tools())
    except ai.AIError as e:
        raise E.Refused(str(e)) from None
    return Command(name, args)
