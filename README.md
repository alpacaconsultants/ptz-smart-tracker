# Smart Tracker

Smart Tracker makes a camera on an edelkrone pan/tilt head follow what you point it at. You see the camera's picture on
a page in your browser, click a person, a toy car or a pet, and the head turns to keep it in the picture. You can also
type or say what to follow. The picture can come from a phone, a network stream or a capture device, and Smart Tracker
runs on your own Mac.

**[Watch the tutorial](https://youtu.be/J-Ev9E8DYCw)**: the whole setup, in about 6 minutes.

[![Watch the tutorial on YouTube](https://i.ytimg.com/vi/J-Ev9E8DYCw/hqdefault.jpg)](https://youtu.be/J-Ev9E8DYCw)

The studio in the video is simulated; the app is real.

**Try it in your browser, no head needed:** https://smart-tracker.alpacalivestream.com. This is a simulation:
no real head moves.

## How to stop

Any of these stops the head and the zoom at once, whatever is moving them:

- the red **Stop** button on the page
- the **Esc** key (with the page in front)
- **B** on an Xbox controller, **○** on a PlayStation one
- `./smart-tracker stop` in another terminal window
- **Ctrl-C** in the terminal where Smart Tracker runs: it stops the head and quits

With an OpenAI key, typing or saying "stop" works too. Moving the head by hand (arrow keys or the right stick) also
ends the following.

Keep hands, hair and cables clear of the head: calibration, following and typed commands move it by themselves.

## What you need

- A Mac with macOS 15 or newer and an internet connection. Apple silicon is best; Intel Macs work with limits (see
  "Troubleshooting").
- Two edelkrone HeadONE V2 units, one for pan and one for tilt. With a single HeadONE mounted for pan, Smart Tracker
  works left and right only.
- A camera on the head: a phone (iPhone, or Android with Chrome), a camera that sends an MJPEG stream over the network,
  or a camera or capture device plugged into the Mac.
- Optional: an Xbox or PlayStation controller, and an OpenAI API key for typed and spoken commands.

No head at hand? See "Try it without a head".

## Quick start

You need git, which comes with Apple's command line tools: `xcode-select --install`. Smart Tracker uses Python 3.11
exactly; if your Mac does not have it, the first run fetches its own copy into this folder (`.tools/`).

    git clone https://github.com/alpacaconsultants/ptz-smart-tracker.git
    cd ptz-smart-tracker
    ./smart-tracker

The first run installs everything, then starts. It downloads about 1 GB, takes about 5 minutes on a fast connection and
needs about 3 GB of disk. Everything goes into this folder, except one model file of 354 MB in `~/.cache/clip`. If the
install stops, run `./smart-tracker setup` to finish it. Later runs start at once.

The page opens at http://127.0.0.1:8765. Use Chrome if you want to use a controller. The page first asks which lock
model to use: take the recommended one. Then it leads you through the steps below;
[the tutorial](https://youtu.be/J-Ev9E8DYCw) shows these steps.

## 1. Connect the heads

1. Mount the two HeadONE V2 units as a pan/tilt head and switch both on.
2. Close the edelkrone app on your phone. A head that is connected to the app refuses Smart Tracker.
3. Allow Bluetooth for the terminal you started Smart Tracker from: macOS may ask; otherwise System Settings, Privacy &
   Security, Bluetooth. Then start Smart Tracker again.

Smart Tracker finds the heads over the Mac's Bluetooth, joins them and remembers them. If it finds no head, the page says
why and keeps looking. With more than two HeadONEs switched on it does not guess: switch the others off.

## 2. Add a camera

The page offers a controller first; continue without one if you have none. Then choose where the picture comes from.

**Phone**

1. Put the phone on the head, with its main camera facing forward.
2. Connect it to the same Wi-Fi as the Mac. Guest and office networks often keep devices apart; that blocks it.
3. On the page choose Phone and scan the QR code with the phone. Open the link in Safari on an iPhone, in Chrome on
   Android.
4. Allow the camera. When the phone says "Connected to laptop", choose Continue on the Mac.
5. Keep that page open on the phone and its screen on.

**Stream address:** the address of an MJPEG stream over HTTP. RTSP does not work.

**Capture device:** a webcam or an HDMI capture device plugged into the Mac. It needs ffmpeg: `brew install ffmpeg`.
Without ffmpeg the list stays empty.

For a stream or a capture device you can also choose a zoom plugin (see "Zoom plugins"). Without one, set the zoom on the
camera yourself and leave it there.

## 3. Set the safe zone

The safe zone keeps the head away from a cable or a wall. Drive the head to each of the four edges and confirm each one;
Smart Tracker then does not point past them. "Skip (no limits)" lets the head point anywhere, so check that cables have
room.

## 4. Calibrate

The head makes a few small moves by itself, for about a minute. This measures how late your picture arrives, how far the
picture shifts per degree, and whether the camera is upside down or mirrored. Following is tighter with it. If you skip
it, Smart Tracker uses average values and assumes the camera is upright.

Point the camera at something still, with detail, a few metres away or more. If Smart Tracker can't control the zoom,
zoom out by hand first. If calibration fails, see "Troubleshooting".

## 5. Follow something

- **Click** it in the picture, or
- put it in the middle of the picture and press **Space** (RT or R2 on a controller). A white box shows what will be
  taken.

The head follows until you stop it, move the head by hand, or the subject stays out of sight for too long. "Show me how"
in the Controls box on the picture walks you through the controls.

**Only follow and film people who know about it and agree.**

## Controls

| Does | Keyboard and mouse | Xbox | PlayStation |
| --- | --- | --- | --- |
| **Stop** | Esc, or the Stop button | B | ○ |
| move the head | arrow keys, or the arrows on the picture | right stick | right stick |
| lock on and follow | click it, or Space or Enter for the white box | RT | R2 |
| zoom (if the camera's zoom can be controlled) | W / S, + / -, or scroll | left stick | left stick |
| hold to talk | hold Space, or the talk button | LB | L1 |
| sticky zoom on / off | Z | RB | R1 |
| confirm | Enter | A | ✕ |
| turn the stick's up / down round | - | View | Share / Create |
| open / close the panel | the strip at the left | Menu | Options |
| save a debug mark (saves pictures, see "What is saved") | M | Y | △ |

Connect a controller to the Mac, open the page in Chrome and press any button on it. Sticky zoom, an experiment, keeps
the subject the same size in the picture; it is off until you switch it on.

## Typed and spoken commands

Type in the box under the picture, or hold Space and talk: "follow the toy car", "put the mug on the left", "zoom in a
bit", "look up a little", "let it go", "stop". `./smart-tracker commands` lists what it can do.

This needs an OpenAI API key. Put it in a file called `.env` in this folder, then start Smart Tracker again:

    OPENAI_API_KEY=your key

Without a key these commands are off, except "stop" from the terminal (`./smart-tracker say stop`); everything else
works.

What is sent to OpenAI: the sentence you typed, with the list of commands Smart Tracker knows; or, when you talk, the
sound recording, and then the words heard in it. Never the picture. Nothing is sent to OpenAI until you type or talk.

## What it is best at

Following things that keep moving: a toy car, a toy train, a pet, somebody walking. Say what to look for in Settings,
"Look for" (separated by commas; it starts as "face, person, toy car, toy train"), or click anything in the picture.

- Try it on yourself, but keep moving: when the subject stops suddenly, the head can swing past it before it settles.
- For faces that mostly stay put, such as an interview, edelkrone's own face tracking is the better choice: Phone Mode
  in the edelkrone app with the HeadONE v2 (iOS), or the Vision Module with the HeadPLUS.
- A toy train is found best as "toy car"; "train" alone may not find it.

## Two lock models

The lock (what follows the subject once you have picked it) comes with two models. Both are installed; settings.json
`lockModel` says which one runs:

- `"heavy"`: DAM4SAM on SAM 2.1 tiny. Best with obstructions (the subject passing behind something); uses more of the
  Mac. The default on a Mac with Apple silicon.
- `"light"`: EdgeTAM. Easier on the Mac, best in clear conditions. The default on an Intel Mac.

At the first start the page asks which one to use, before anything else; the one recommended for your Mac is
already selected, so Continue takes it. Take that one: it is what the tutorial uses. Your answer goes into settings.json, with that model's usual frame size and
30 pictures per second. To change it later: Settings (the gear in the strip at the left of the page), Lock model,
Change. That stops whatever is going on, as Stop does (a lock is dropped), and loads the other model; no restart
needed. Without the page: `./smart-tracker lock-model light` (no argument: the one in use). Setting `lockModel` in
settings.json by hand takes effect at the next start.

At the bottom of Settings, "Advanced options" has two more (greyed out where there is only one choice):

| | Heavy | Light, Apple silicon | Light, Intel Mac |
| --- | --- | --- | --- |
| Frame size (`lockPictureSize`) | 512 | 768 (default) or 512 | 512 |
| Pictures per second (`maxPictureRate`) | 30 (default) or 15 (an Intel Mac: 30) | 30 (default) or 15 | 30 |

- Frame size: the size the lock model works at. Sizes can't be compared between models: heavy is still the stronger
  one at 512. A change reloads the lock, as changing the model does. In settings.json, 0 means the model's default; a
  size the model does not have is ignored, with one line in the terminal.
- Pictures per second: while a lock runs, no more than this many pictures a second are used. A change applies at once.

On Apple silicon, the detector, the light lock and the heavy lock's picture encoder run through Apple's Core ML on the
Neural Engine; on an Intel Mac, the detector and the light lock on its graphics card. That leaves the graphics card
and the processor freer. Measured on an M3 Pro, following a rider on the test venue for three laps without obstructions:
the heavy lock used 2.6 GB of memory and 23 % of the graphics card, the light lock at 768 0.75 GB and no graphics card.
If a Core ML file cannot be built or loaded, that model runs the plain way (PyTorch) and one line in the terminal says
why; Smart Tracker starts either way.

## Troubleshooting

**No head found.** The page says why. Check that both HeadONEs are on and charged, that the edelkrone app is closed, that
the Mac's Bluetooth is on and that the terminal may use it. Then choose "Look again".

**The phone's picture does not appear.** Open the link in Chrome (Android) or Safari (iPhone), not inside another app.
Check that phone and Mac are on the same Wi-Fi. On Android, allow "Nearby devices" for Chrome if the phone's page asks
for it.

**The page shows no controls, or keys do nothing.** Close other windows of the page: a browser allows only a few
connections to one address.

**Calibration fails or does not finish.**

- Point the camera at something still, with detail, not a blank wall.
- Keep things that travel with the head out of the picture. A phone mounted on top of a camera should not see that camera.
- Check that the camera has not gone to sleep.
- If the safe zone is too small for the moves, set a larger one.
- Then choose "Start again". What was measured is kept if you continue; average values fill in the rest.

**The camera does not turn as far as I expect.** That is the safe zone. The head slows down and stops a little before
each edge you set, on purpose: a moving head needs room to stop, so this keeps it from running past the edge.

- To let it turn further, set a larger safe zone (Cameras, Safe zone), or none if the cables have room.
- How far before the edge it stops is `safeZoneMarginDeg` in `settings.json`: 7.5 degrees. For a smaller gap, lower it, for
  example `.venv/bin/python -m smart_tracker.setsetting safeZoneMarginDeg 5`, then start Smart Tracker again. The lower
  it is, the more easily the head can run past the edge.

**Following goes the wrong way, or is too weak or too strong.** Calibrate. Skipping assumes an upright camera and an
average lens.

**Slow computer, or following struggles.**

If the Mac runs hot, or following struggles in clear conditions, try these in order (both in Settings on the page, no
restart needed):

1. Switch to the light model: Lock model, Change (or `./smart-tracker lock-model light`).
2. On Apple silicon: Advanced options, Pictures per second: 15. On the same M3 Pro with the light model, this took the tracker's processor
   use from 21 % to 13 % of a core (the lock's own stayed at 9 %). For clear conditions:
   with obstructions the light model at 15 lost the rider in both test runs (at 30 it followed).

If following struggles with obstructions, use the heavy model.

If the head reacts slowly: take game controllers off this computer's Bluetooth (connect them with a USB cable instead)
and restart Smart Tracker. With one connected over Bluetooth, commands to the head took about five times longer.

Intel Macs: use the light model (it is the default there), in clear conditions only; it is not dependable with
obstructions. On one 2019 Intel MacBook Pro with an AMD graphics card, started cool, it followed a rider on the test
venue for three laps without obstructions at 30 pictures per second (one run) and in one of two runs at 15. Other Intel
Macs are untested. The heavy model can be chosen on an Intel Mac; it runs, but is not expected to follow (a lock check
takes 360-480 ms there).

## Try it without a head

The simulator has its own head, camera and moving red dot. Nothing real moves:

    SMART_TRACKER_SIM=1 SMART_TRACKER_CONFIG=/tmp/smart-tracker-sim.json ./smart-tracker

1. Choose "Stream address", keep the address that is filled in, and choose "Sim camera plugin" under Zoom control.
2. Skip the safe zone, then calibrate.
3. Hold the left arrow key until you see the red dot on the black screen, then click the dot. The head follows it.

`SMART_TRACKER_CONFIG` keeps the simulated camera out of your own saved cameras.

## Commands for scripts and agents

While Smart Tracker runs, use a second terminal in this folder. Each command has `--help` with an example.

| Command | Does |
| --- | --- |
| `./smart-tracker status` | what is connected and set up, and what to do next |
| `./smart-tracker cameras` | the saved cameras |
| `./smart-tracker start --camera "NAME"` | starts with a saved camera |
| `./smart-tracker camera add --phone` | adds a camera (also `--stream URL`, `--device NAME`); `camera use`, `rename`, `delete` |
| `./smart-tracker safe-zone set --tilt -10,24 --pan -60,56` | sets the safe zone from numbers (also `clear`, `show`) |
| `./smart-tracker calibrate` | calibrates; **moves the head** (`--skip`: average values) |
| `./smart-tracker do follow --object "toy car"` | one command, without OpenAI; **moves the head** |
| `./smart-tracker say "follow the toy car"` | a sentence, worked out by OpenAI; **moves the head** |
| `./smart-tracker stop` | stops the head and the zoom |
| `./smart-tracker head look` | looks for the head again |
| `./smart-tracker lock-model light` | changes the lock model (also `heavy`) |

`AGENTS.md` has the full list, the API and a map of the code.

## Zoom plugins

A phone needs no plugin: Smart Tracker uses the phone's own zoom when its browser can zoom. Any other camera needs one, a
small Python file that zooms in or out, stops, and says where the zoom is. To add yours:

1. Copy `examples/zoom_plugins/template.py` into `smart_tracker/zoom_plugins/` and rename it, e.g. `my_camera.py`. The
   rules are written in it.
2. Fill in its methods for your camera.
3. Check it, no head needed: `.venv/bin/python -m smart_tracker.zoom my_camera`. It zooms in briefly, stops, and says
   whether direction, readout and stop were as expected.
4. Add a camera on the page and choose the plugin under "Zoom control" (or `./smart-tracker camera add --stream URL
   --zoom my_camera`).

Examples in `examples/zoom_plugins/`: `phone.py` (a device that only takes zoom levels) and
`panasonic_fz_esp32_bridge.py` (one that takes a zoom speed, behind a bridge).

## Settings

The usual ones are on the page (the gear at the left). The rest are in `settings.json`. Change one with
`.venv/bin/python -m smart_tracker.setsetting KEY VALUE`; most apply within a second, also while following.

| Key | Meaning |
| --- | --- |
| `invertY` | `true`: stick up tilts the camera down |
| `stickMaxPanDps`, `stickMaxTiltDps` | the right stick's top speed, degrees per second |
| `safeZoneMarginDeg` | how far before the safe zone's edge the head is stopped, degrees |
| `lockLookFor`, `lockMinConf` | what to look for, and how sure the detector must be (0 to 1) |
| `coastFullS`, `coastMaxS`, `refindGiveUpS` | seconds the head keeps going when the subject is hidden, and until it gives up |
| `followSmooth`, `followDeadZonePan`, `followDeadZoneTilt` | how the follow moves; best left alone |
| `followVersion` | `classic`, or `v3plain`, an experimental follow |
| `lockModel`, `lockPictureSize`, `maxPictureRate` | see "Two lock models" |

`invertY`, `coastFullS`, `coastMaxS`, `refindGiveUpS` and `safeZoneMarginDeg` are read at the start.

## What is saved, and what leaves your Mac

Saved in this folder, never uploaded by Smart Tracker:

- `smart-tracker.json`: your cameras, safe zones, calibrations and the heads' Bluetooth addresses. `settings.json`: settings.
- `logs/`: text logs, including what you typed or said, and tables of numbers about each follow.
- **Pictures:** each calibration saves the still pictures it measured, in `logs/smart-tracker-...-calib-.../`. A debug
  mark (M, Y or △) saves two pictures and the program's state in `logs/marks/`. Delete them whenever you like.
- **Video is not recorded.** To record every follow for your own tests, start with `SPIKE_REC=1 ./smart-tracker`: the
  video and a table go to `logs/rec-*`.

Leaves your Mac:

- **Phone camera:** the phone opens a page on `headcam.alpacaconsultants.com`, run by the author. That server introduces
  phone and Mac to each other: it sees a random room number and both sides' connection details, such as network
  addresses, which expire after 10 minutes. The picture goes directly from the phone to the Mac over your Wi-Fi and never
  through the server. To run your own, see `headcam/` (it needs an AWS account), then start with
  `HEADCAM_RELAY=https://your.domain ./smart-tracker`.
- **OpenAI:** only typed and spoken commands, see above.
- **Ultralytics**, the package that runs the detector, can send its own anonymous usage statistics (such as versions and
  the type of processor, not the picture). To switch that off: `.venv/bin/yolo settings sync=False`.

## About the demo video

The demo video also shows a Panasonic camera. Its picture and zoom reach the Mac over a separate link the author built
for that camera. That link is not included; the example zoom plugin for it only shows how such a plugin is written. To
try Smart Tracker, use a phone, a stream or a capture device.

## Tests

    .venv/bin/python -m smart_tracker.tests

runs every test on the simulator: no hardware, about 15 minutes. Add names to run only some, for example `stick optics`.
One check is known to fail, in `calibtest`: with a blank picture the calibration correctly refuses, but it moves the
head to make room before it does, and the test expects no movement.

## Licence

GNU Affero General Public License v3.0, see `LICENSE`. You may use, change and share Smart Tracker; if you share it or
offer it over a network, you must share your changes under the same licence. Other people's work in it, and what the
setup downloads, is listed in `THIRD-PARTY-NOTICES.md`.
