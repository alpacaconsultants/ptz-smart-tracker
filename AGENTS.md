# Smart Tracker (ptz-smart-tracker): notes for coding agents

A camera on an edelkrone pan/tilt head follows a subject. `./smart-tracker` is the product command;
`README.md` is the manual. Python: `.venv/bin/python` (3.11 exactly). Comments in the code sometimes name design notes
(`*-PLAN.md` and the like) that are not in this repository.

## Using Smart Tracker (for an agent that has never seen it)

It is one running program with two views of the same state: a web page for people and plain
commands for scripts and agents. A change made by a command shows on the open page, and the other
way round. Run everything from this folder.

**Start it:** `./smart-tracker start` (or just `./smart-tracker`). It opens the page
(`http://127.0.0.1:8765`; `--no-browser` to skip that), prints the address and a status line,
then stays in the foreground logging; Ctrl-C stops it cleanly. If it is already running it prints
the address and exits 0. Every other command needs it running.

| Command | Does | Moves the head |
| --- | --- | --- |
| `./smart-tracker` / `start [--camera NAME] [--head NAME\|PATH] [--no-browser] [--port N]` | Starts the program and its page | no |
| `status [--json]` | Head, camera, zoom, safe zone, calibration, what is being set up, picture live or not | no |
| `cameras [--json]` | The saved cameras with input, zoom, and per head: calibration, safe zone, picture delays | no |
| `camera add --phone \| --stream URL \| --device NAME [--zoom PLUGIN\|none] [--name NAME]` | Adds a camera and makes it current (`--phone` prints a link and waits until the phone connects) | no |
| `camera use NAME` / `camera rename OLD NEW` / `camera delete NAME` | As named | no |
| `camera set NAME followDelayS VALUE` | The follow's picture delay for NAME on this head (VALUE s, 0 or `default` = the default: the calibration's, else the head's own); live while tracking | no |
| `safe-zone set --tilt LOW,HIGH --pan LOW,HIGH` / `safe-zone clear` / `safe-zone show` | The current camera's safe zone on the current head (numbers as the head reports them; pan: the right edge, then the left edge) | no |
| `calibrate` | Measures the current camera (and its direction: upright, upside down, mirrored); waits and prints its three results (direction, scale, delay); keeps what passed (exit 1 when not all three) | **YES** |
| `calibrate --skip` | Average values instead (and the camera assumed mounted upright) | no |
| `say "TEXT"` | The same as typing TEXT in the page's prompt box ("follow the train"): OpenAI works out which command it is; prints the result. Needs an OpenAI key, except for "stop" | **YES** |
| `do NAME [--object TEXT] [--horizontal ..] [--vertical ..] [--direction ..] [--amount ..]` | One command as it is, no sentence and no OpenAI (`do place --object mug --horizontal left --vertical centre`) | **YES** (`place`, `follow`, `move`; `zoom` zooms) |
| `commands [--json]` | The commands `say` and `do` understand, with their options (works without the program) | no |
| `stop` | Head and zoom stop, whatever is moving them; always works while it runs | stops it |
| `head [--json]` / `head look` | The head's state / look for it again | no |
| `plugins [--json]` | Installed zoom plugins and head drivers (works without the program) | no |
| `lock-model [heavy\|light] [--json]` | The lock's model: chooses it (first start: `status` says it is not chosen yet), or with no argument prints the one in use; a change stops whatever is going on, as `stop` does, and reloads the lock | stops it |

Rules: no command ever asks a question. Text by default, `--json` for one JSON object. Errors are
one sentence on stderr. Exit codes: 0 ok, 1 refused or failed, 2 usage, 3 "Smart Tracker is not
running: start it with ./smart-tracker start". `--help` on every command shows an example.

A new camera is set up in steps; the commands answer whichever step is open (`status` says which
and what to type next): `camera add ...`, then `safe-zone set ...` or `safe-zone clear`, then
`calibrate` or `calibrate --skip`. Only one thing is set up at a time: switching, renaming or
deleting is refused until the steps are finished.

**Only a person can:** scan the phone's QR code (or open its link on the phone), be present when
the head moves (`calibrate`, `say`; never move a real head or
zoom a real camera unless the person is there and has said so), and drive the safe zone's edges (that is done on the page with
the controller, the arrow keys or the on-screen arrows; `safe-zone set` takes numbers instead).

The API underneath (for tools): `GET /state` (the contract is `Engine.state` in
`smart_tracker/engine.py`), `POST /setup/<action>` (`Engine.ACTIONS`), `POST /command` (`{"text": "..."}`,
worked out by OpenAI, or `{"command": {"name": "...", "args": {...}}}`, carried out as it is: what
an agent that knows what it wants should send), `POST /stop`.

**The commands** live in one file, `smart_tracker/commands.py` (`COMMANDS`: name, description, JSON schema,
run). `interpret(text)` turns a sentence into one of them (only "stop" is fixed; the rest goes to
OpenAI through `smart_tracker/ai.py`, the only file that talks to it), `execute(engine, command)` carries
it out through the program's existing entry points. To add a command, add an entry there. The key:
`OPENAI_API_KEY`, or a `.env` file in this folder or above; `/state` says `ai.key` true or false,
never the key.

## The follow

`classic` (`smart_tracker/follow.py`) is the follow. `v3plain` (`smart_tracker/follow3.py`) is an experimental follow method, off by
default. settings.json `followVersion` chooses: `.venv/bin/python -m smart_tracker.setsetting followVersion v3plain` (or
`classic`), also while following (the lock stays); any other value runs classic.

## The lock's model, and what to change when following struggles

Two lock models are installed; settings.json `lockModel` chooses: `"heavy"` (DAM4SAM on SAM 2.1 tiny: best with
obstructions, uses more of the Mac; the default on Apple silicon) or `"light"` (EdgeTAM: easier on the Mac, best in clear
conditions; the recommended one on an Intel Mac). The setup asks nothing: while settings.json has no
`lockModel`, the page shows only a dialog that asks (the recommended model pre-selected), the lock's worker does not
start, and `status` says so; `./smart-tracker lock-model heavy|light` answers it the same way (`POST /setup/lock-model`
`{"model": ...}`, `Engine.a_lock_model`). Changing it later (the page's Settings, or the same command) stops whatever is
going on and reloads the worker with the other model: no restart. The page's Settings also holds "Look for"
(`lockLookFor`, `POST /setup/look-for` `{"text": ...}`: the words between commas, cleaned; none is refused; how sure the
detector must be, for every word but those for faces: `lockMinConf`, 0..1, default 0.1, not on the page, `setsetting` changes it within a
second; the exact words face, faces, head, heads and the like (`my face`, `human face`) go to YuNet, a small face
detector with its own limit, 0.7, `lockMinConf` does not count: `smart_tracker/faces.py`; every other word goes to YOLO-World;
the default is `face, person, toy car, toy train`; their boxes count at any size, only the COCO-80 list's big ones are dropped; of nested boxes the crosshair selects the inner
one only while it is in it, else the outer one nearest: `smart_tracker/lockon.py` `Tracks.select`), "Sticky zoom", "Show grid" and the Advanced options:

| | heavy | light, Apple silicon | light, Intel Mac |
| --- | --- | --- | --- |
| Frame size: `lockPictureSize`, `POST /setup/frame-size` `{"size": ...}` | 512 | 768 (default), 512 | 512 |
| Pictures per second while locked: `maxPictureRate`, `POST /setup/picture-rate` `{"rate": ...}` | 30 (default), 15 (an Intel Mac: 30) | 30 (default), 15 | 30 |

What can be chosen is decided in `smart_tracker/lockmodel.py` (`sizes()`, `rates()`) and given in `/state` `lock_model` (`chosen`,
`model`, `recommended`, `ready`, `frame_size`, `frame_sizes`, `picture_rate`, `picture_rates`); anything else is refused.
A model is chosen with its default frame size. A new frame size reloads the lock as a new model does; the pictures per
second apply within a second. Sizes of the two models can't be compared: heavy is the stronger one at 512. By hand: set
a key with `.venv/bin/python -m smart_tracker.setsetting KEY VALUE` (it refuses unknown keys and wrong values);
`lockModel` and `lockPictureSize` are then read at the next start (`./smart-tracker stop` does not end the program: Ctrl-C it
and start it again), `maxPictureRate` within a second (0 = no limit, for tests).

The detector, the light lock and, on Apple silicon, the heavy lock's picture encoder run on Core ML; nothing to set.
The Core ML files are built by the setup into `models/coreml/` (a start builds any that are missing). If one cannot be
built or loaded, that model runs the plain way (PyTorch) and one line says why ("Core ML not available for ..."); a
failed build leaves `models/coreml/NAME.failed` and is tried again only once that file is deleted.

If the Mac runs hot, in this order (no restart): `./smart-tracker lock-model light`, then, on Apple silicon, 15 pictures per second
(measured on an M3 Pro with the light model: the tracker's processor use 21 % -> 13 % of a core; with obstructions the light
model lost the rider at 15 in both test runs, at 30 it followed). If following struggles with obstructions: the heavy model.

Intel Mac: the platform check applies its own settings (the light model at 512, it and the detector on Core ML on the
graphics card, `OPENBLAS_NUM_THREADS=1`, OpenCV on one thread). For clear conditions only: not dependable with
obstructions. On one 2019 Intel MacBook Pro, from a cool start without obstructions, it followed for three laps at 30
pictures per second (one run) and in one of two runs at 15, so 15 is not offered there. The heavy model runs there but is not expected to follow. Environment variables
(`LOCK_MODEL`, `EDGETAM_IMG`, `SMART_TRACKER_MAX_FPS`, `SMART_TRACKER_DET=torch`, `DAM_COREML=0`, `EDGETAM_COREML=0`,
`SMART_TRACKER_TIDY=0`) override these settings for tests only; do not tell a user to use them.

## Map

| Where | What |
| --- | --- |
| `smart_tracker/smart_tracker.py` | the commands (`./smart-tracker`); `start` runs `smart_tracker/engine.py` `run_program` |
| `smart_tracker/engine.py` | the engine: saved file, head lookup, camera in use, tracking controller, setup tasks, actions, `/state` |
| `smart_tracker/server.py` | the page's server and API (thin) |
| `smart_tracker/commands.py`, `smart_tracker/ai.py` | the commands (the one list) and OpenAI (sentence to command, speech to text) |
| `smart_tracker/web/` | the page: `index.html`, `style.css`, `app.js` (no build step) |
| `smart_tracker/safezone.py` | Stop's partner: the safe zone clamp every motion goes through (`SafeHead`) |
| `smart_tracker/zoom.py` | zoom plugin loader, the zoom thread (`ZoomControl`), the check command |
| `smart_tracker/zoom_plugins/` | the zoom plugins installed on this machine (gitignored) |
| `examples/zoom_plugins/` | `template.py` (copy this), `phone.py`, `panasonic_fz_esp32_bridge.py` |
| `smart_tracker/camera.py`, `browsercam.py`, `capturecam.py`, `streamcam.py` | video inputs (`FrameSource`): phone, capture device, stream URL |
| `smart_tracker/head.py`, `heads.py` | the head interface (`HeadDriver`: speeds in deg/s, `move_by`, where it is, `limits`, `fault`) and the head driver loader (`python -m smart_tracker.heads NAME`) |
| `smart_tracker/head_kit.py` | helpers a head driver composes (speed steps, the estimate of a head silent while moving, `timed_move`, `measured_move`) |
| `smart_tracker/head_plugins/edelkrone.py` | the edelkrone head driver (two HeadONE V2 over Bluetooth, through the official SDK) |
| `examples/head_plugins/template.py` | the head driver contract (copy this) |
| `smart_tracker/controller.py`, `follow.py`, `follow3.py`, `followswitch.py`, `lockon.py` | tracking (the two follows, switching between them), lock-on |
| `smart_tracker/lock_dam_live.py`, `dam_worker.py`, `edgetam.py`, `lockmodel.py` | the lock: its worker process, the light model (EdgeTAM), which model runs at what frame size |
| `smart_tracker/faces.py` | the face detector (YuNet, `models/face_detection_yunet_2023mar.onnx`) for "Look for"'s face words |
| `smart_tracker/detector.py`, `detector_coreml.py`, `coreml_build.py`, `edgetam_parts.py` | the detector (PyTorch, Core ML), the Core ML files and their build (EdgeTAM's networks in the form that converts) |
| `smart_tracker/calibrate.py`, `optics.py` | measuring pixels per degree; the pinhole conversion |
| `smart_tracker/sim.py`, `simrelay.py` | the simulator (head, camera, zoom) for every test |
| `headcam/` | the phone page and its relay (deployed; leave alone) |

## Add a camera's zoom (the one pluggable part)

1. Copy `examples/zoom_plugins/template.py` to `smart_tracker/zoom_plugins/<key>.py`. Its docstring is
   the contract and the rules; follow them (fast calls, connect in `open()`, honest `x`).
2. `.venv/bin/python -m smart_tracker.zoom <key>` checks it without the head: direction, readout, stop.
3. Add a camera on the page and choose it under "Zoom control" (or `./smart-tracker camera add
   --stream URL --zoom <key>`).

`phone.py` shows a device that only takes levels; the Panasonic file one that takes a speed.

## Not pluggable

Video inputs are code, not plugins: a new input is a `FrameSource` subclass wired into
`smart_tracker/engine.py`; it hands every picture to `FrameSource._publish`, which keeps `w, h` the size of
the pictures delivered (an input never sets them itself). Heads are drivers loaded like zoom plugins (`smart_tracker/heads.py`, the contract in
`examples/head_plugins/template.py`); `./smart-tracker start --head NAME` chooses one.

## Tests (no hardware)

`.venv/bin/python -m smart_tracker.tests` runs them all, one line per suite (ok / FAIL, seconds), about 15 minutes,
exit 1 if any failed; `.venv/bin/python -m smart_tracker.tests NAME [NAME ...]` runs some. Each runs in a scratch
folder with its own settings and saved file (never this folder's `settings.json` or `smart-tracker.json`), on the
built-in simulator (its head: the edelkrone's measured dynamics, `smart_tracker/sim.py`); never move a real head or
zoom a real camera unless the person is there and has said so. The suites: `stick`, `lockon`, `optics`, `follow`, `follow3` (self-tests, seconds);
`headtest` (the head interface and its loader), `calibroomtest` (the calibration's room
to move), `edelkronetest` (the edelkrone driver on a fake SDK), `zoomtest`, `streamtest`, `commandtest` (every command on the simulator; its
OpenAI part runs only with a key, and the runner passes none), `safezonepredict` (the safe zone's stopping point),
`safezonetest` (Stop and the safe zone; about 2.5 min), `calibtest` (about 5 min), `enginetest` (the first-time setup
through the API to a lock, about 2 min), `clitest` (every command once, about 2.5 min).
