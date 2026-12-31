"""Self-test of the zoom plugin loader and the zoom thread (no hardware):

    python -m smart_tracker.zoomtest

- loader: zero / one / two plugin files in the folder (smart_tracker/testdata/zoom_plugins*), and a
  broken file next to them;
- the zoom thread re-sends rate(v) about every 100 ms while commanded and calls stop() once
  commands stop for 400 ms (the watchdog);
- a stale status (the plugin stops answering) raises the fault within ~1 s: the zoom is stopped,
  x_at() returns None (no guessed zoom), and it clears when status comes back;
- the HTTP test plugin against the sim relay (smart_tracker/simrelay.py) end to end;
- the phone's plugin (examples/zoom_plugins/phone.py) against a stand-in phone (a WebCamera with
  a fake data channel and a fake page that reports every 200 ms, no network): its stepping, the
  watchdog and the stale fault through the zoom thread, its three plain errors, and a phone that
  connects only after open().
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from pathlib import Path

from . import browsercam
from . import zoom as Z
from .sim import SimZoom

TD = Path(__file__).resolve().parent / "testdata"


class StandInPage:
    """The phone page, faked: reports {t: zoom} every 200 ms and after each step, applies steps at
    once. Wired into a WebCamera as its data channel."""

    readyState = "open"

    def __init__(self, cam, mn=1.0, mx=10.0, z=1.0):
        self.cam, self.mn, self.mx, self.z = cam, mn, mx, z
        self.supported, self.reporting = True, True
        self.sets: list[tuple[float, float]] = []
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def report(self):
        if self.reporting:
            m = {"t": "zoom", "supported": self.supported}
            if self.supported:
                m.update(min=self.mn, max=self.mx, z=self.z)
            self.cam._on_dc(json.dumps(m))

    def send(self, s):  # the data channel, laptop -> page
        m = json.loads(s)
        if m.get("t") == "zoom":
            self.sets.append((time.time(), float(m["z"])))
            self.z = min(self.mx, max(self.mn, float(m["z"])))
            self.report()

    def call_soon_threadsafe(self, fn, *a):  # the event loop
        fn(*a)

    def _loop(self):
        while not self._stop.wait(0.2):
            self.report()

    def close(self):
        self._stop.set()


def stand_in_phone(connected: bool = True):
    """A Phone input that is open (connected_phone() returns it) without the relay or WebRTC."""
    cam = browsercam.WebCamera(None)
    browsercam._phone = cam
    page = StandInPage(cam)
    if connected:
        connect(cam, page)
    return cam, page


def connect(cam, page):
    cam._chan, cam._loop, cam.state = page, page, "connected"
    page.report()


def phone_checks() -> None:
    info = Z.load(Path(__file__).resolve().parent.parent / "examples" / "zoom_plugins" / "phone.py")
    assert info.cls is not None, info.error
    # -- the three plain errors, and no Phone input at all
    browsercam._phone = None
    errs = {}
    try:
        info.cls().open()
    except RuntimeError as e:
        errs["no Phone input"] = str(e)
    cam, page = stand_in_phone(connected=False)
    z = info.cls()
    z.open()  # the Phone input is open: fine even before a phone connects
    for what, setup in (("no phone", lambda: None),
                        ("stale report", lambda: (connect(cam, page), setattr(page, "reporting", False),
                                                  time.sleep(1.2))),
                        ("can't zoom", lambda: (setattr(page, "reporting", True), setattr(page, "supported", False),
                                                page.report()))):
        setup()
        try:
            z.status()
            raise AssertionError(f"{what}: status() did not raise")
        except (RuntimeError, TimeoutError) as e:
            errs[what] = str(e)
    assert errs == {"no Phone input": "no phone connected (the Phone input isn't open)",
                    "no phone": "no phone connected",
                    "stale report": "the phone page has not reported its zoom for 1 s",
                    "can't zoom": "this phone's browser can't zoom"}, errs
    print("phone: plain errors: " + "; ".join(f"{k}: {v!r}" for k, v in errs.items()))
    page.close()
    # -- stepping, watchdog, stale fault through the zoom thread
    cam, page = stand_in_phone()
    spy = Spy.__new__(Spy)
    spy.calls, impl = [], info.cls()
    spy.open, spy.status = impl.open, impl.status
    spy.rate = lambda v: (spy.calls.append((time.time(), "rate", v)), impl.rate(v))[1]
    spy.stop = lambda: (spy.calls.append((time.time(), "stop", 0.0)), impl.stop())[1]
    zc = Z.ZoomControl(spy, info.name, info.key, log=lambda m: None)
    zc.start()
    time.sleep(0.3)
    assert zc.x_now() == 1.0, zc.view()
    t0 = time.time()
    while time.time() - t0 < 1.0:
        zc.rate(1.0)
        t_last = time.time()
        time.sleep(0.1)
    time.sleep(0.7)
    lv = [z for t, z in page.sets]
    steps = [b / a for a, b in zip(lv, lv[1:])]
    stops = [c for c in spy.calls if c[1] == "stop" and c[0] > t_last]
    wd = stops[0][0] - t_last
    assert abs(lv[0] - 2 ** 0.1) < 1e-6, lv[:3]  # the first step: 0.1 s at full stick from where the phone is
    assert all(1.05 < r < 1.09 for r in steps), steps  # ~7 % per 100 ms resend: 1 octave per second
    assert 2.2 < zc.x_now() < 2.9 and Z.WATCHDOG_S - 0.05 <= wd <= Z.WATCHDOG_S + 0.15, (zc.x_now(), wd)
    print(f"phone: {len(lv)} steps over ~1.4 s at full stick, first {lv[0]:.4f}, each x{min(steps):.3f}..x{max(steps):.3f}, "
          f"now {zc.x_now():.2f}x; stop() {wd * 1000:.0f} ms after the last command")
    page.reporting = False
    t2 = time.time()
    while zc.fault is None and time.time() - t2 < 3.0:
        zc.rate(1.0)
        time.sleep(0.05)
    tf = time.time() - t2
    assert zc.fault is not None and 1.5 < tf < 2.4, (zc.fault, tf)  # page report 1 s old + 1 s without status
    page.reporting = True
    time.sleep(0.4)
    assert zc.fault is None
    print(f"phone: page silent -> zoom fault after {tf:.2f} s; cleared when it reported again")
    zc.close()
    page.close()
    # -- a phone that connects only after open()
    cam, page = stand_in_phone(connected=False)
    zc = Z.open_plugin(info, log=lambda m: None)
    time.sleep(1.4)
    assert zc.fault is not None and zc.x_now() is None, zc.view()
    connect(cam, page)
    t3 = time.time()
    while zc.fault is not None and time.time() - t3 < 2.0:
        time.sleep(0.05)
    assert zc.fault is None, zc.view()
    t_rec = time.time() - t3
    for _ in range(5):
        zc.rate(1.0)
        time.sleep(0.1)
    assert page.sets, "no zoom step reached the phone after it connected"
    print(f"phone: connected after open(): fault while absent, recovered {t_rec:.2f} s after it connected, "
          f"then zoomed to {zc.x_now():.2f}x")
    zc.close()
    page.close()
    browsercam._phone = None


class Spy(SimZoom):
    def __init__(self):
        super().__init__(max_x=10.0)
        self.calls: list[tuple[float, str, float]] = []

    def rate(self, v):
        self.calls.append((time.time(), "rate", v))
        super().rate(v)

    def stop(self):
        self.calls.append((time.time(), "stop", 0.0))
        super().stop()


def main() -> None:
    # -- loader
    assert Z.list_plugins(TD / "zoom_plugins_none") == []
    one = Z.installed(TD / "zoom_plugins")
    assert [p.name for p in one] == ["Sim camera (relay)"], one
    two = Z.installed(TD / "zoom_plugins_two")
    assert sorted(p.name for p in two) == ["Second sim camera (relay 2)", "Sim camera (relay)"], two
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "broken.py").write_text("import nope_not_a_module\n")
        (Path(d) / "noclass.py").write_text("X = 1\n")
        (Path(d) / "README.md").write_text("not a plugin\n")
        (Path(d) / "ok.py").write_text((TD / "zoom_plugins" / "sim_relay.py").read_text())
        allp = Z.list_plugins(Path(d))
        assert [p.key for p in allp] == ["broken", "noclass", "ok"], allp
        assert [p.key for p in Z.installed(Path(d))] == ["ok"]
        print(f"loader: 0 / 1 / 2 plugins ok; broken files reported: "
              + "; ".join(f"{p.key}: {p.error}" for p in allp if p.cls is None))
        # a plugin with `from __future__ import annotations` and a @dataclass (dataclasses look the
        # module up in sys.modules while the file runs)
        (Path(d) / "dc.py").write_text(
            "from __future__ import annotations\nfrom dataclasses import dataclass, field\n\n\n"
            "@dataclass\nclass Zoom:\n    name: str = 'Dataclass camera'\n    x: float = 1.0\n"
            "    log: list[str] = field(default_factory=list)\n\n"
            "    def rate(self, v: float) -> None:\n        self.x = max(1.0, self.x + v)\n\n"
            "    def stop(self) -> None:\n        pass\n\n"
            "    def status(self) -> dict:\n        return {'x': self.x, 'min_x': 1.0, 'max_x': 10.0}\n")
        dc = Z.load(Path(d) / "dc.py")
        assert dc.cls is not None, dc.error
        assert Z.load(Path(d) / "dc.py").cls is not None  # and again (plugin files are loaded more than once)
        assert Z.read_status(dc.cls())["x"] == 1.0
        print(f"loader: a @dataclass plugin with future annotations loads ({dc.name!r})")
    # -- watchdog + re-send
    spy = Spy()
    zc = Z.ZoomControl(spy, spy.name, "spy", log=lambda m: None)
    zc.start()
    time.sleep(0.3)
    t0 = time.time()
    while time.time() - t0 < 1.0:  # the stick sends at 10 Hz for 1 s
        zc.rate(1.0)
        t_last = time.time()
        time.sleep(0.1)
    time.sleep(0.8)
    rates = [c for c in spy.calls if c[1] == "rate"]
    stops = [c for c in spy.calls if c[1] == "stop" and c[0] > t_last]
    gaps = [b[0] - a[0] for a, b in zip(rates, rates[1:])]
    assert stops, "watchdog never stopped the zoom"
    wd = stops[0][0] - t_last
    assert Z.WATCHDOG_S - 0.05 <= wd <= Z.WATCHDOG_S + 0.15, wd
    assert max(gaps) <= Z.RESEND_S + 0.06, gaps
    print(f"watchdog: {len(rates)} rate() calls over 1 s (gaps {min(gaps) * 1000:.0f}-{max(gaps) * 1000:.0f} ms), "
          f"stop() {wd * 1000:.0f} ms after the last command; x went to {zc.x_now():.2f}x")
    # one command, then silence: stop after 400 ms, not later
    spy.calls.clear()
    zc.rate(-1.0)
    t1 = time.time()
    time.sleep(0.7)
    st = [c for c in spy.calls if c[1] == "stop"]
    assert st and Z.WATCHDOG_S - 0.05 <= st[0][0] - t1 <= Z.WATCHDOG_S + 0.15, st
    print(f"watchdog (single command): stop() {(st[0][0] - t1) * 1000:.0f} ms after it")
    # -- stale status -> fault
    logs: list[str] = []
    zc.log = logs.append
    zc.rate(1.0)
    time.sleep(0.2)
    spy.fail = True
    t2 = time.time()
    while zc.fault is None and time.time() - t2 < 3.0:
        zc.rate(1.0)
        time.sleep(0.05)
    tf = time.time() - t2
    assert zc.fault is not None and zc.x_at(time.time()) is None, zc.view()
    assert Z.STALE_S - Z.POLL_S - 0.05 <= tf <= Z.STALE_S + 0.3, tf  # from the last good status
    assert any("ZOOM FAULT" in m for m in logs)
    zc.rate(1.0)
    assert zc._want == 0.0  # commands refused while faulted
    spy.fail = False
    time.sleep(0.4)
    assert zc.fault is None and zc.x_at(time.time()) is not None
    print(f"stale status: fault after {tf:.2f} s, x_at None, commands refused; cleared when status came back "
          f"({[m for m in logs if 'FAULT' in m or 'back' in m]})")
    zc.close()
    # -- HTTP plugin <-> sim relay
    import os
    from . import simrelay
    r, head, sz, cam = simrelay.make(port=8093)
    os.environ["SIM_RELAY_URL"] = "http://127.0.0.1:8093"
    info = Z.find("sim_relay", TD / "zoom_plugins")
    st, err = Z.probe(info)
    assert st and st["x"] == 1.0, (st, err)
    zc = Z.open_plugin(info, log=lambda m: None)
    t0 = time.time()
    while time.time() - t0 < 1.5:
        zc.rate(1.0)
        time.sleep(0.1)
    zc.stop()
    time.sleep(0.4)
    x = zc.x_now()
    assert x and 2.3 < x < 3.3, x  # 1 octave/s for ~1.5 s
    r.zoom_down = True
    t0 = time.time()
    while zc.fault is None and time.time() - t0 < 3:
        time.sleep(0.05)
    assert zc.fault is not None
    r.zoom_down = False
    zc.close()
    cam.close()
    r.close()
    st, err = Z.probe(info, timeout=2.0)
    assert st is None and err, (st, err)
    print(f"HTTP plugin vs sim relay: probe ok, zoomed to {x:.2f}x in 1.5 s, fault on a 503 relay after "
          f"{time.time() - t0:.1f} s, probe of a dead relay: {err}")
    phone_checks()
    print("ALL OK")


if __name__ == "__main__":
    main()
