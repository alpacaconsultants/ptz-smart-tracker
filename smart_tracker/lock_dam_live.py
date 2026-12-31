"""Live DAM4SAM-T lock (v10 made live), the only lock: state (locked / refinding / lost), box, pred
(where it was last seen), size, events, update(frame, t), refind_left(), view(). The pick (point ->
box) is smart_tracker.lockon.Picker.

Identity: DAM4SAM-T (SAM2.1-tiny + distractor-aware memory, Videnovic et al. CVPR'25) runs in a
separate worker process (smart_tracker/dam_worker.py under the DAM4SAM venv, which has sam2; the project
venv does not). update() never waits for it:
  * when the worker is idle and >= 1/DAM_HZ since the last keyframe, the newest frame is sent;
  * TrackerVit carries the box on every frame in between;
  * when a keyframe result arrives (~0.1 s later, sometimes seconds), the ONE TrackerVit is
    re-seeded on the keyframe's own frame from the mask box and fast-forwarded through the frames
    buffered since (at most DAM_FF frames, evenly spaced), as v10's DAM_LAT replay did;
  * an empty mask = not in view: "refinding" (box None) until a keyframe finds it again, "lost"
    after DAM_REFIND_S;
  * a worker that died, or has not answered our request for DAM_HANG_S, makes the lock "lost"
    (logged); one stuck for DAM_KILL_S is killed and restarted.
No ego-motion or MotionMap veto: v10 had none. While hidden the follow coasts on its own filter
(smart_tracker/follow.py), not on anything here."""
from __future__ import annotations

import atexit
import os
import pickle
import queue
import struct
import subprocess
import threading
import time
from collections import deque

import numpy as np

from . import coreml_build, lockmodel
from .dam_paths import cpu_threads, dam_dir, dam_python, intel, mps_check, torch_device
from .lockon import LockEvent, _centre, _clip_box, make_vit

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the DAM4SAM folder and its venv's Python: DAM_DIR / DAM_PY, else third_party/dam4sam (./smart-tracker setup), else
# dam4sam next to this repository's folder (smart_tracker/dam_paths.py); the worker gets the same folder
DAM_DIR = dam_dir()
DAM_PY = dam_python()
DAM_HZ = float(os.environ.get("DAM_HZ", "5"))          # keyframe cap
DAM_HANG_S = float(os.environ.get("DAM_HANG_S", "2"))  # no answer this long -> lost
DAM_KILL_S = float(os.environ.get("DAM_KILL_S", "15")) # ... this long -> kill + restart the worker
DAM_WARM_S = 120.0                                     # model load + warm-up allowance
DAM_REFIND_S = float(os.environ.get("DAM_REFIND_S", "10"))
DAM_FF = int(os.environ.get("DAM_FF", "10"))           # max frames fast-forwarded per keyframe
SAY = None  # where a line for the person goes (the screen; smart_tracker/engine.py sets it), else the log
BUF_S = 3.0                                            # frames kept for the fast-forward


class DamWorker:
    """The worker process + its pipe. One request in flight at a time; replies land in `results`."""

    def __init__(self, log=None):
        self.log = log or (lambda m: print(m, flush=True))
        self.p: subprocess.Popen | None = None
        self.mu = threading.Lock()
        self.busy: tuple[int, float, str] | None = None   # (id, t_sent, op)
        self.results: dict[int, dict] = {}
        self.next_id = 0
        self.ready = False
        self.last_ms = 0.0
        self.restarts = 0
        self._wq: queue.Queue = queue.Queue()
        self.env: dict | None = None
        self.warm_s = DAM_WARM_S
        if intel():  # the worker decides the same way (smart_tracker/dam_worker.py)
            import torch
            dev = os.environ.get("DAM_DEVICE") or torch_device(torch)
            forced = os.environ.get("SMART_TRACKER_DEVICE") in ("mps", "cpu")
            why = "forced by SMART_TRACKER_DEVICE" if forced else mps_check(torch)[1]
            where = "GPU (MPS)" if dev == "mps" else f"CPU, {cpu_threads()} threads each for the app and DAM4SAM"
            self.log(f"lock_dam_live: Intel Mac: PyTorch 2.2.2 on the {where}: {why} "
                     "(SMART_TRACKER_DEVICE=mps or cpu forces it)")

    # -- process ------------------------------------------------------------
    def start(self) -> None:
        with self.mu:
            if self.p is not None and self.p.poll() is None:
                return
            os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
            err = open(os.path.join(HERE, "logs", "dam-worker.log"), "ab")
            if self.env is None:  # the lock model of settings.json lockModel, decided once (smart_tracker/lockmodel.py);
                #                     use_model() decides it again
                self.env, what, notes = lockmodel.worker_env()
                self.log(f"lock_dam_live: the {what} (settings.json lockModel)")
                for m in notes:
                    self.log(f"lock_dam_live: {m}")
            # a Core ML file to build first: more time before the warm-up counts as hung
            self.warm_s = DAM_WARM_S + (coreml_build.BUILD_S if lockmodel.coreml_pending(self.env) else 0)
            self.p = subprocess.Popen([DAM_PY, "-u", os.path.join(HERE, "smart_tracker", "dam_worker.py")],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, cwd=HERE,
                                      env={**os.environ, **self.env, "PYTORCH_ENABLE_MPS_FALLBACK": "1",
                                           "DAM_DIR": DAM_DIR})
            self.ready, self.busy, self.results = False, None, {}
            self._wq = queue.Queue()
            p, wq = self.p, self._wq
        threading.Thread(target=self._reader, args=(p,), daemon=True, name="dam-read").start()
        threading.Thread(target=self._writer, args=(p, wq), daemon=True, name="dam-write").start()
        self.log(f"lock_dam_live: worker pid {p.pid} starting (model load + warm-up)")
        self._submit({"op": "warm"}, force=True)

    def alive(self) -> bool:
        return self.p is not None and self.p.poll() is None

    def close(self) -> None:
        p, self.p = self.p, None
        if p is None:
            return
        try:
            p.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            p.wait(1.0)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(2.0)

    def restart(self, why: str) -> None:
        self.log(f"lock_dam_live: restarting worker ({why})")
        self.restarts += 1
        p = self.p
        self.p = None
        if p is not None:
            p.kill()
        self.start()

    def _reader(self, p) -> None:
        out = p.stdout
        while True:
            h = out.read(4)
            if len(h) < 4:
                break
            n = struct.unpack(">I", h)[0]
            b = out.read(n)
            if len(b) < n:
                break
            r = pickle.loads(b)
            with self.mu:
                if self.p is not p:
                    return
                if self.busy and self.busy[0] == r.get("id"):
                    self.busy = None
                self.last_ms = r.get("ms", 0.0)
                if r.get("op") == "warm":
                    self.ready = "error" not in r
                    for m in r.get("notes") or []:
                        self.log(f"lock_dam_live: {m}")
                    for m in r.get("warn") or []:
                        (SAY or self.log)(m)
                        if SAY:
                            self.log(f"lock_dam_live: {m}")
                    self.log(f"lock_dam_live: worker ready (warm-up {r.get('ms', 0) / 1000:.1f} s)"
                             if self.ready else f"lock_dam_live: worker warm-up failed {r.get('error')}")
                else:
                    self.results[r["id"]] = {**r, "t_back": time.time()}
                    for k in sorted(self.results)[:-8]:
                        self.results.pop(k, None)
        if self.p is p:
            self.log(f"lock_dam_live: worker exited (code {p.poll()})")

    def _writer(self, p, wq) -> None:
        while True:
            m = wq.get()
            if m is None or self.p is not p:
                return
            try:
                b = pickle.dumps(m, protocol=4)
                p.stdin.write(struct.pack(">I", len(b)) + b)
                p.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                return

    # -- requests -------------------------------------------------------------
    def _submit(self, msg: dict, force: bool = False) -> int | None:
        with self.mu:
            if self.p is None or self.p.poll() is not None or self.busy is not None or not (self.ready or force):
                return None
            self.next_id += 1
            rid = self.next_id
            self.busy = (rid, time.time(), msg["op"])
            self._wq.put({**msg, "id": rid})
            return rid

    def submit(self, op: str, frame: np.ndarray, box=None) -> int | None:
        f = np.ascontiguousarray(frame)
        m = {"op": op, "frame": f.tobytes(), "shape": tuple(f.shape)}
        if box is not None:
            m["box"] = [float(v) for v in box]
        return self._submit(m)

    def take(self, rid: int) -> dict | None:
        with self.mu:
            return self.results.pop(rid, None)

    def stuck_s(self) -> float:
        """How long the request in flight has gone unanswered (0 if idle; warm-up excluded)."""
        b = self.busy
        if b is None:
            return 0.0
        return time.time() - b[1] if b[2] != "warm" else 0.0

    def health(self) -> None:
        """Kill + restart a worker stuck far past the hang limit, or one that died."""
        b = self.busy
        if self.p is not None and self.p.poll() is not None:
            self.restart(f"exited with code {self.p.poll()}")
        elif b is not None and time.time() - b[1] > (self.warm_s if b[2] == "warm" else DAM_KILL_S):
            self.restart(f"{b[2]} unanswered for {time.time() - b[1]:.0f} s")


_W: DamWorker | None = None
_VIT = None          # ONE TrackerVit for the process, re-initialised per keyframe (a new one per keyframe crashed)
_VIT_OWNER = None


def worker(log=None) -> DamWorker:
    global _W
    if _W is None:
        _W = DamWorker(log)
        atexit.register(close)
    if log is not None:
        _W.log = log
    if not _W.alive() and lockmodel.chosen():  # no lock model chosen yet: no worker (a lock meanwhile is lost)
        _W.start()
    return _W


def use_model(log=None) -> None:
    """settings.json lockModel or lockPictureSize was just written: the worker started with it, or restarted with it if
    it runs."""
    if _W is not None:
        _W.env = None
        if _W.alive():
            _W.restart("the lock model or its frame size changed")
            return
    worker(log)


def ready() -> bool:
    """The worker runs and has warmed up (False while it loads, and before a lock model is chosen)."""
    return _W is not None and _W.alive() and bool(_W.ready)


def warm(log=None, wait_s: float = 0.0) -> bool:
    """Start the worker + warm the model up (server start-up). Optionally wait for it."""
    w = worker(log)
    t = time.time()
    while wait_s and not w.ready and time.time() - t < wait_s and w.alive():
        time.sleep(0.1)
    return w.ready


def close() -> None:
    if _W is not None:
        _W.close()


def _vit():
    global _VIT
    if _VIT is None:
        _VIT = make_vit()
    return _VIT


class Lock:
    def __init__(self, frame: np.ndarray, box, t: float, source: str = "sam", label: str | None = None, log=None):
        global _VIT_OWNER
        self.H, self.W = frame.shape[:2]
        box = _clip_box(box, self.W, self.H)
        self.source, self.label = source, label
        self.log = log or (lambda m: None)
        self.w = worker()
        self.w_gen = self.w.restarts
        self.size = (max(8.0, box[2] - box[0]), max(8.0, box[3] - box[1]))
        self.size0 = self.size
        self.state = "locked"
        self.t0 = t
        self.events: list[LockEvent] = [LockEvent(t, "lock", {"box": [round(v) for v in box], "source": source,
                                                              "core": "dam4sam-t"})]
        self.box: tuple | None = box
        self.pred = _centre(box)
        self.score = 1.0
        self.t_seen = t
        self.t_lost: float | None = None
        self.misses = self.steady = self.n = self.reinits = 0
        self.ms = 0.0
        self.buf: deque[tuple[float, np.ndarray]] = deque()
        self.req: tuple | None = None          # (id, t_key, frame, kind, t_sent)
        self._init = (frame, box, t)           # sent as soon as the worker is free
        self.t_key = -1e9
        self.keys = 0
        self.lat_ms = 0.0                      # last keyframe: sent -> applied
        self.t_keyframe: float | None = None   # frame time of the last keyframe applied (logged)
        self.t_confirmed = t                   # frame time of the last keyframe that returned a box (the
        #                                        follow rewinds to it on "hidden": nothing after it is confirmed)
        self.dam_ms = 0.0                      # last keyframe: worker compute
        # confidence scores, logged only (nothing decides on them): the last keyframe's SAM2 object
        # score + predicted mask IoU (None if the worker's DAM4SAM does not return them), and the
        # TrackerVit score of this frame's carry (None when nothing was carried)
        self.obj_score: float | None = None
        self.mask_iou: float | None = None
        self.vit_score: float | None = None
        _VIT_OWNER = self
        _vit().init(frame, self._xywh(box))
        self._sample(t, box)
        self._send(t)

    # -- helpers -----------------------------------------------------------------
    def _xywh(self, b):
        b = _clip_box(b, self.W, self.H)
        return (int(b[0]), int(b[1]), max(4, int(b[2] - b[0])), max(4, int(b[3] - b[1])))

    def _event(self, t, kind, **info):
        self.events.append(LockEvent(t, kind, info))
        self.log(f"lock: {kind} {info if info else ''}".rstrip())

    def _sample(self, t, box) -> None:
        self.pred = _centre(box)
        self.t_seen = t
        self.size = (max(8.0, box[2] - box[0]), max(8.0, box[3] - box[1]))

    def _send(self, t) -> None:
        if self.req is not None:
            return
        if self._init is not None:
            f, b, ti = self._init
            rid = self.w.submit("init", f, b)
            if rid is not None:
                self.req, self._init = (rid, ti, f, "init", time.time()), None
                self.t_key = t
            return
        if self.buf and t - self.t_key >= 1.0 / DAM_HZ - 1e-3:
            tf, f = self.buf[-1]
            rid = self.w.submit("track", f)
            if rid is not None:
                self.req = (rid, tf, f, "track", time.time())
                self.t_key = t

    def _carry(self, frame, t) -> None:
        if _VIT_OWNER is not self:
            return
        ok, r = _vit().update(frame)
        self.vit_score = float(_vit().getTrackingScore())
        if ok:
            x, y, w, h = r
            self.box = _clip_box((x, y, x + w, y + h), self.W, self.H)
            self._sample(t, self.box)
            self.misses = 0
        else:
            self.misses += 1

    def _apply(self, res, t) -> None:
        global _VIT_OWNER
        rid, t_key, kf, kind, t_sent = self.req
        self.req = None
        self.keys += 1
        self.lat_ms = (time.time() - t_sent) * 1000
        self.dam_ms = res.get("ms", 0.0)
        if "error" in res:
            self._event(t, "worker error", error=res["error"][:120])
            return  # keep carrying; the next keyframe tries again
        self.obj_score, self.mask_iou = res.get("obj_score"), res.get("iou")
        self.t_keyframe = t_key
        b = res.get("box")
        if b is None:
            if self.state == "locked":
                self.state, self.box, self.t_lost, self.steady = "refinding", None, self.t_seen, 0
                self._event(t, "hidden", on=kind)
            return
        b = _clip_box(b, self.W, self.H)
        self.t_confirmed = t_key
        if self.state != "locked":
            self._event(t, "refound", after_s=round(t - (self.t_lost or t), 2))
            self.reinits += 1
        self.state, self.t_lost, self.box = "locked", None, b
        # re-seed the ONE TrackerVit on the keyframe's own frame, then fast-forward to now
        _VIT_OWNER = self
        _vit().init(kf, self._xywh(b))
        later = [(tt, f) for tt, f in self.buf if tt > t_key + 1e-6]
        if len(later) > DAM_FF:
            idx = np.linspace(0, len(later) - 1, DAM_FF).round().astype(int)
            later = [later[i] for i in sorted(set(idx.tolist()))]
        self.box = b
        self._sample(t_key, b)
        for tt, f in later:
            self._carry(f, tt)
        self.steady += 1

    # -- per frame -----------------------------------------------------------------
    def update(self, frame: np.ndarray, t: float) -> None:
        if self.state == "lost":
            return
        t_in = time.time()
        self.n += 1
        self.vit_score = None
        self.buf.append((t, frame))
        while self.buf and self.buf[0][0] < t - BUF_S:
            self.buf.popleft()
        w = self.w
        w.health()
        if not w.alive() or w is not _W or w.restarts != self.w_gen:
            self._lose(t, "worker died" if not w.alive() else "worker restarted")
            return
        if self.req is not None and w.stuck_s() > DAM_HANG_S and w.busy and w.busy[0] == self.req[0]:
            self._lose(t, f"worker no answer for {w.stuck_s():.1f} s")
            return
        if self.req is None and self._init is None and w.stuck_s() > DAM_HANG_S:
            self._lose(t, f"worker busy elsewhere for {w.stuck_s():.1f} s")
            return
        res = w.take(self.req[0]) if self.req is not None else None
        if res is not None:
            self._apply(res, t)
        elif self.state == "locked":
            self._carry(frame, t)
        if self.state == "refinding" and self.t_lost is not None and t - self.t_lost > DAM_REFIND_S:
            self._lose(t, f"not seen for {t - self.t_lost:.1f} s")
            return
        self._send(t)
        self.score = 1.0 if self.state == "locked" else 0.0
        self.ms = (time.time() - t_in) * 1000

    def _lose(self, t, why: str) -> None:
        self.state, self.box, self.score = "lost", None, 0.0
        self._event(t, "lost", why=why)

    # -- views -----------------------------------------------------------------------
    def refind_left(self, t: float | None = None) -> float | None:
        if self.state != "refinding" or self.t_lost is None:
            return None
        return max(0.0, DAM_REFIND_S - ((t or time.time()) - self.t_lost))

    def view(self) -> dict:
        w = self.w
        return {"state": self.state, "source": self.source, "label": self.label, "core": "dam4sam-t",
                "box": [round(v) for v in self.box] if self.box else None,
                "pred": [round(v) for v in self.pred], "score": round(self.score, 2),
                "reinits": self.reinits, "refind_left_s": (
                    round(self.refind_left(), 1) if self.refind_left() is not None else None),
                "age_s": round(time.time() - self.t0, 1), "ms": round(self.ms, 1),
                "scores": {"obj": self.obj_score, "iou": self.mask_iou, "vit": self.vit_score},
                "dam": {"keyframes": self.keys, "lat_ms": round(self.lat_ms), "dam_ms": round(self.dam_ms),
                        "ready": w.ready, "alive": w.alive(), "restarts": w.restarts},
                "events": [{"t": round(e.t - self.t0, 2), "kind": e.kind, **e.info} for e in self.events[-12:]]}


# ============================================================================
# self-test (synthetic dot, real worker, paced at 30 fps): python -m smart_tracker.lock_dam_live
# ============================================================================
def _selftest() -> None:
    global DAM_KILL_S
    import signal

    from .lockon import _bg, _dot
    fps = 30.0
    print("worker ready:", warm(wait_s=120))
    bg = _bg()

    def frame(c):
        f = bg.copy()
        if c is not None:
            _dot(f, c)
        return f

    def run(lk, cs, check=None):
        worst = 0.0
        for c in cs:
            time.sleep(1 / fps)
            lk.update(frame(c), time.time())
            worst = max(worst, lk.ms)
            if check:
                check(lk, c)
        return worst

    # 1) follows a moving dot; update() stays cheap while keyframes run in the worker
    lk = Lock(frame((100, 180)), (86, 166, 114, 194), time.time())

    def near(lk, c):
        assert lk.state == "locked" and lk.box and abs(_centre(lk.box)[0] - c[0]) < 8, (c, lk.view())
    worst = run(lk, [(100 + 3 * i, 180) for i in range(1, 120)], near)
    assert lk.keys >= 8 and worst < 150, (lk.keys, worst)
    print(f"follow ok ({lk.keys} keyframes, latency {lk.lat_ms:.0f} ms, update worst {worst:.1f} ms)")
    # 2) hidden -> refinding -> refound
    run(lk, [None] * 30)
    assert lk.state == "refinding", lk.state
    run(lk, [(560, 180)] * 20)
    assert lk.state == "locked", lk.view()
    print("hide -> refinding -> refound ok:", [e.kind for e in lk.events])
    # 3) a frozen worker: lost after DAM_HANG_S, the frame loop never blocks; killed + restarted after DAM_KILL_S
    DAM_KILL_S = 4.0
    lk = Lock(frame((200, 180)), (186, 166, 214, 194), time.time())
    run(lk, [(200, 180)] * 10)
    os.kill(_W.p.pid, signal.SIGSTOP)
    t = time.time()
    worst = run(lk, [(200, 180)] * int(3.0 * fps))
    assert lk.state == "lost" and worst < 150, (lk.view(), worst)
    print(f"frozen worker -> lost ok ({[e.info for e in lk.events if e.kind == 'lost']}, update worst {worst:.1f} ms)")
    old = _W.p.pid
    while _W.p is not None and _W.p.pid == old and time.time() - t < 10:
        Lock(frame((200, 180)), (186, 166, 214, 194), time.time()).update(frame((200, 180)), time.time())
        time.sleep(0.2)
    assert _W.p.pid != old, "not restarted"
    print(f"killed + restarted after {time.time() - t:.1f} s: ready {warm(wait_s=120)}")
    # 4) a dead worker: the lock goes lost, a new lock restarts it
    lk = Lock(frame((200, 180)), (186, 166, 214, 194), time.time())
    run(lk, [(200, 180)] * 10)
    _W.p.kill()
    _W.p.wait()
    run(lk, [(200, 180)] * 3)
    assert lk.state == "lost", lk.view()
    print("dead worker -> lost ok:", [e.info for e in lk.events if e.kind == "lost"])
    print("restarted:", warm(wait_s=120))
    close()
    print("ALL OK")


if __name__ == "__main__":
    _selftest()
