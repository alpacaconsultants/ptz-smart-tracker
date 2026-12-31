"""The web page's server: the page itself (smart_tracker/web/, static files) and its API, a thin view of the engine
(smart_tracker/engine.py Engine): GET /state is the engine's state (its contract: Engine.state), the
tracking endpoints talk to the tracking controller of the camera in use (409 while there is none).
`./smart-tracker start` runs it (smart_tracker/engine.py run_program).
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from . import ai
from . import engine as engine_mod
from .controller import Spike
from . import stick as stick_mod

WEB = Path(__file__).resolve().parent / "web"   # the page (UI-OVERHAUL-PLAN.md 4.4): static files, no build step
WEB_FILES = ("style.css", "app.js", "zoom-plugins.html")
NO_CACHE = {"Cache-Control": "no-store"}


class CommandIn(BaseModel):
    name: str
    args: dict = {}


class Cmd(BaseModel):
    text: str | None = None          # a sentence: interpreted (smart_tracker/commands.py interpret)
    command: CommandIn | None = None  # or the command itself: carried out directly (smart_tracker/commands.py COMMANDS)


class StickIn(BaseModel):
    x: float = 0.0  # Gamepad API right stick (axes[2]): x right = +1
    y: float = 0.0  # axes[3], y DOWN = +1 (the server flips it unless invertY: stick up = camera up)
    z: float = 0.0  # LEFT stick Y (axes[1]), y DOWN = +1: zoom, up = in (SMART-TRACKER-PLAN.md section 4)
    # held arrow keys: [pan, tilt] directions (-1 / 0 / 1; pan right +, tilt up +, invert Y does not apply); the
    # speed is the server's (smart_tracker/stick.py KEY_SPEED_DPS). Given and not [0, 0]: x and y are ignored
    keys: list[float] | None = None
    zk: float = 0.0  # W / S held: +1 zoom in, -1 out (smart_tracker/controller.py KEY_ZOOM_RATE); z is ignored then


class CrossIn(BaseModel):
    x: float = 0.5   # where the white box is (normalised on the video): the centre, or under the pointer
    y: float = 0.5
    how: str = "rt"  # rt (a controller) | enter (the keyboard: Space or Enter) | click (the pointer)


class LockIn(BaseModel):
    x: float = 0.5  # normalised position on the video (0..1)
    y: float = 0.5
    via: str = "click"  # click | rt | space | enter | api


class Flag(BaseModel):
    on: bool = True
    via: str = ""


class StickyIn(BaseModel):
    on: bool | None = None  # None = toggle
    via: str = ""


class ZoomIn(BaseModel):
    v: float = 0.0  # zoom rate -1..1, + = in


class Jog(BaseModel):
    pan: float = 0.0
    tilt: float = 0.0


def build(engine: "engine_mod.Engine") -> FastAPI:
    app = FastAPI()

    def tracker() -> Spike:
        sp = engine.spike
        if sp is None:
            raise HTTPException(409, {"error": engine._no_tracker_reason()})  # no camera / no head / still starting
        return sp

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html", headers=NO_CACHE)


    def refused(e: Exception) -> JSONResponse:
        return JSONResponse({"error": str(e)}, status_code=409)

    @app.post("/setup/{name}")
    def setup(name: str, body: dict | None = None):
        """The engine's actions (smart_tracker/engine.py Engine.ACTIONS): -> the new state, or {"error"} (409)."""
        try:
            return JSONResponse(engine.action(name, body or {}))
        except engine_mod.Refused as e:
            return refused(e)

    @app.post("/command")
    def command(c: Cmd):
        """{"text": "follow the train"} or {"command": {"name": "follow", "args": {"object": "train"}}}."""
        from .commands import Command
        if (c.text is None) == (c.command is None):
            return JSONResponse({"error": 'Send either "text" or "command".'}, status_code=422)
        try:
            line = engine.say(c.text) if c.text is not None else engine.do(Command(c.command.name, c.command.args))
        except engine_mod.Refused as e:
            return refused(e)
        sp = engine.spike
        return {"msg": engine.last_cmd["msg"] if engine.last_cmd else "", "line": line,
                "state": sp.state if sp is not None else None}

    @app.post("/zoom")
    def zoom(z: ZoomIn):
        """A short zoom burst (the wheel over the picture, + / - held): rate v (-1..1, + = in); the
        zoom thread stops it by itself 0.4 s after the last one (smart_tracker/zoom.py WATCHDOG_S)."""
        zc = engine_mod.W.zoom
        if zc is None:
            return refused(engine_mod.Refused("This camera's zoom is fixed."))
        if engine.moving_by_itself:
            return refused(engine_mod.Refused(engine.hold_reason()))
        if engine.spike is not None:
            engine.spike.zoom_hand()  # the hand zooms: zoom-out and sticky zoom wait, then take the zoom after it
        if z.v:
            zc.rate(max(-1.0, min(1.0, z.v)))
        else:
            zc.stop()
        return {"zoom": zc.view()}

    @app.post("/sticky_zoom")
    def sticky_zoom(s: StickyIn | None = None):
        """Sticky zoom on / off (the pad's RB; {"on": true|false} sets it, nothing toggles); EXPERIMENT."""
        sp = tracker()
        s = s or StickyIn()
        on = sp.sticky_toggle(s.on, (s.via or "page")[:16])
        return {"on": on, "sticky_zoom": sp.sticky_view()}

    @app.post("/voice")
    async def voice(request: Request):
        """Push to talk: the browser's recording -> OpenAI's speech to text (smart_tracker/ai.py) -> the same path as
        typed text (Engine.say)."""
        spike = tracker()
        if spike.loading:  # nothing is sent to OpenAI, nothing queued (the picture says it is loading)
            return refused(engine_mod.Refused(engine_mod.LOADING))
        if not ai.has_key():
            return refused(engine_mod.Refused(ai.NO_KEY))
        audio = await request.body()
        ctype = request.headers.get("content-type", "")
        t0 = time.time()
        try:
            text = await asyncio.to_thread(ai.transcribe, audio, ctype)
        except ai.AIError as e:
            spike.say(f"voice: transcription failed ({e.__cause__!r})")
            engine.failed(str(e))
            return {"text": "", "msg": str(e), "line": engine.command_view(), "timing": {}}
        timing = {"transcribe_ms": int((time.time() - t0) * 1000)}
        spike.say(f'voice: heard "{text}" ({timing["transcribe_ms"]} ms, {ai.SPEECH_MODEL})')
        t = time.time()
        line = None
        if text:
            try:
                line = await asyncio.to_thread(engine.say, text, text)
                msg = engine.last_cmd["msg"]
            except engine_mod.Refused as e:
                line, msg = engine.command_view(), str(e)
        else:
            msg = "nothing heard"
        timing["command_ms"] = int((time.time() - t) * 1000)
        return {"text": text, "msg": msg, "line": line, "timing": timing}

    @app.post("/jog")
    def jog(j: Jog):
        return {"msg": tracker().jog(max(-90, min(90, j.pan)), max(-30, min(30, j.tilt)))}

    @app.post("/stick")
    def stick(s: StickIn):
        spike = tracker()
        if s.keys and len(s.keys) == 2 and any(s.keys):
            v = spike.stick.drive_at(*stick_mod.key_speeds(spike.head, s.keys[0], s.keys[1]))
        else:
            v = spike.stick.update(s.x, s.y)
        zv = spike.zoom_key(s.zk) if s.zk else spike.zoom_stick(s.z)
        return {"stick": v, "msg": spike.stick._refused or "", "zoom": zv}

    @app.post("/invert_y")
    def invert_y(f: Flag | None = None):
        """Toggle invertY (the pad's View button); persisted in settings.json."""
        return {"invert_y": tracker().stick.toggle_invert_y((f.via if f else "")[:16] or "page")}

    @app.post("/show_grid")
    def show_grid():
        """Toggle the thirds grid on the picture (the panel's "Show grid"); persisted in settings.json."""
        return {"show_grid": engine_mod.toggle_show_grid(engine.spike)}

    @app.post("/lock")
    def lock(li: LockIn):
        try:
            msg = engine.lock_at(li.x, li.y, li.via[:16])
        except engine_mod.Refused as e:
            return refused(e)
        return {"msg": msg, "line": engine.command_view(), "lockon": tracker().lock_view()}

    @app.post("/unlock")
    def unlock(f: Flag | None = None):
        spike = tracker()
        spike.zoom_stop()  # B also stops the zoom
        return {"msg": spike.unlock(f"unlock ({(f.via if f else '') or 'page'})")}

    @app.post("/crosshair")
    def crosshair(c: CrossIn | None = None):
        """The page's heartbeat while picking is allowed (~1 s, a few a second while the pointer moves over the
        picture): the crosshair and the white box of what would be grabbed at (x, y), taken by `how`."""
        sp, c = tracker(), c or CrossIn()
        how = c.how if c.how in ("rt", "enter", "click") else "rt"
        x, y = (max(0.0, min(1.0, c.x)), max(0.0, min(1.0, c.y))) if how == "click" else (0.5, 0.5)
        sp.aim = (x, y, how)
        sp.crosshair_t = time.time()
        return {"ok": True}

    @app.post("/reddot")
    def reddot(f: Flag):
        spike = tracker()
        spike.red_enabled = f.on
        spike.say(f"red-dot test detector {'ON' if f.on else 'OFF'}")
        return {"red_dot_detector": "on" if f.on else "off"}

    @app.post("/rumble_test")
    def rumble_test():  # the page rumbles the pad as when following ends by itself
        spike = tracker()
        spike.follow_end = {**spike.follow_end, "n": spike.follow_end["n"] + 1, "why": "test"}
        return {"follow_end": spike.follow_end}

    @app.post("/stop")
    def stop(f: Flag | None = None):
        """Stop (the button, Esc, pad B, ./smart-tracker stop): works in every state."""
        moving = engine.stop(f"STOP ({(f.via if f else '') or 'button'})")
        return {"msg": "stopped", "was_moving": moving}

    @app.get("/state")
    def state():
        return JSONResponse(engine.state())

    @app.post("/mark")
    def mark(f: Flag | None = None):
        """Debug mark (pad Y / MARK button / M key): logs/marks/<ts>-<N>/ (smart_tracker/marks.py)."""
        spike = tracker()
        n, path = spike.mark(engine_mod.tracking_view(spike), (f.via if f else "")[:16] or "api")
        return {"mark": n, "path": path}

    @app.get("/qr.svg")
    def qr():
        import io

        import segno
        url = getattr(engine_mod.W.cam, "phone_url", None)
        if not url:
            return Response(status_code=404)
        buf = io.BytesIO()
        segno.make(url, error="m").save(buf, kind="svg", scale=6, border=2)
        return Response(buf.getvalue(), media_type="image/svg+xml")

    @app.get("/candidates")
    def cands():
        """The automatic candidate boxes (hidden COCO-80 vocabulary) the pick
        rule snaps to."""
        spike = tracker()
        f = spike.v.frame
        return {"t": spike._cands_t, "size": list(f.shape[:2][::-1]) if f is not None else None,
                "head_moving": spike.head.air_rate() != (0.0, 0.0),
                "boxes": [{"label": d["label"], "conf": d["conf"], "box": [round(v, 1) for v in d["box"]]}
                          for d in spike.cands]}

    @app.get("/frame.jpg")
    def frame(debug: int = 0):
        return StreamingResponse(iter([engine.jpeg(bool(debug))]), media_type="image/jpeg")

    @app.get("/raw.jpg")
    def raw():
        cam = engine_mod.W.cam
        f = cam.latest()[0] if cam is not None else None
        ok, buf = cv2.imencode(".jpg", f) if f is not None else (False, None)
        return StreamingResponse(iter([buf.tobytes() if ok else b""]), media_type="image/jpeg")

    @app.get("/video.mjpg")
    async def video(debug: int = 0):
        """The picture; ?debug=1 with the tracking controller's readout drawn on it."""
        async def gen():
            last = None
            while True:
                j = engine.jpeg(bool(debug))
                if j and j is not last:
                    last = j
                    yield b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n"
                await asyncio.sleep(0.02)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=f", headers=NO_CACHE)  # never into the disk cache (BLACK-FLASH-2.md)

    # the page's own files last: the API's /qr.svg, /video.mjpg, /frame.jpg match first
    @app.get("/{name}.{ext}")
    def static(name: str, ext: str):
        """The page's files (smart_tracker/web/): style.css, app.js, zoom-plugins.html."""
        f = WEB / f"{name}.{ext}"
        if f"{name}.{ext}" not in WEB_FILES or not f.is_file():
            return Response(status_code=404)
        return FileResponse(f, headers=NO_CACHE)

    @app.get("/fonts/{name}")
    def font(name: str):
        f = WEB / "fonts" / name
        if not name.endswith(".woff2") or "/" in name or not f.is_file():
            return Response(status_code=404)
        return FileResponse(f)

    @app.get("/prompts/{name}")
    def prompt_picture(name: str):
        """The walkthrough's pictures (smart_tracker/web/prompts/: Kenney's Input Prompts, CC0; WALKTHROUGH-PLAN.md)."""
        f = WEB / "prompts" / name
        if not name.endswith(".svg") or "/" in name or "\\" in name or not f.is_file():
            return Response(status_code=404)
        return FileResponse(f, media_type="image/svg+xml")

    return app


def serve_in_thread(engine: "engine_mod.Engine", host: str, port: int, timeout_s: float = 10.0):
    """uvicorn on its own thread (smart-tracker keeps the main thread for the terminal).
    -> the uvicorn.Server (set .should_exit to stop), or raises OSError when it could not start."""
    import threading
    server = uvicorn.Server(uvicorn.Config(build(engine), host=host, port=port, log_level="warning",
                                           timeout_graceful_shutdown=1))
    th = threading.Thread(target=server.run, daemon=True, name="uvicorn")
    th.start()
    t0 = time.time()
    while not server.started and th.is_alive() and time.time() - t0 < timeout_s:
        time.sleep(0.05)
    if not server.started:
        raise OSError(f"the web page could not start on {host}:{port} (port busy?)")
    return server
