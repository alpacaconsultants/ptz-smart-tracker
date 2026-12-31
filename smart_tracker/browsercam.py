"""Phone BROWSER camera -> laptop over WebRTC (aiortc).

The phone opens https://headcam.alpacaconsultants.com/?room=<room> (QR code on
Smart Tracker's page), allows the camera, and offers a sendonly video track. Both
sides swap ONE offer and ONE answer through the tiny HTTP relay on the same
domain (non-trickle ICE, polling, no WebSockets); after that the video goes
phone -> laptop directly on the LAN. See WEB-CAMERA-PLAN.md.

The same interface as every input (smart_tracker/camera.py FrameSource), so controller,
calibration and detector don't know which source they have.

The phone's zoom is a plugin like any other (examples/zoom_plugins/phone.py). This input only
carries it: `connected_phone()` hands the plugin the open Phone input, which offers
`zoom_report()` and `set_zoom(level)` over the data channel.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import threading
import time
from pathlib import Path

import numpy as np

from .camera import FrameSource

DEFAULT_RELAY = "https://headcam.alpacaconsultants.com"
ROOM_FILE = Path(__file__).resolve().parent.parent / "logs" / "headcam-room.txt"
ZOOM_PLUGIN = Path(__file__).resolve().parent.parent / "examples" / "zoom_plugins" / "phone.py"
ZOOM_STALE_S = 1.0  # a zoom report older than this is no report (the page sends one every 200 ms)

_phone: WebCamera | None = None  # the Phone input while it is open (connected_phone)


def connected_phone() -> WebCamera:
    """The open Phone input, for the phone's zoom plugin. Raises only when there is no Phone
    input; the phone itself may connect or reconnect later (zoom_report() says when it isn't)."""
    if _phone is None:
        raise RuntimeError("no phone connected (the Phone input isn't open)")
    return _phone

MSG_INTERNET = ("This needs internet for a few seconds to connect your phone to the laptop "
                "(the video itself stays on your Wi-Fi).")


def _room() -> str:
    """Keep the room across restarts so a phone that already scanned the QR
    code reconnects by itself after a laptop app restart."""
    try:
        r = ROOM_FILE.read_text().strip()
        if len(r) == 32 and all(c in "0123456789abcdef" for c in r):
            return r
    except OSError:
        pass
    r = secrets.token_hex(16)
    ROOM_FILE.parent.mkdir(parents=True, exist_ok=True)
    ROOM_FILE.write_text(r + "\n")
    return r


def _rtp_diff(a: int, b: int) -> int:
    d = (a - b) & 0xFFFFFFFF
    return d - (1 << 32) if d >= 1 << 31 else d


# -- receive-side latency cuts (LATENCY.md, 2026-12-03 night; Mac side only, no page deploy; off by default):
# HEADCAM_FAST_RX=1 turns on all three:
#  1. frame completion on the RTP marker bit. aiortc 1.16's video JitterBuffer hands a frame to the decoder only
#     when the FIRST packet of the NEXT frame arrives (_remove_frame waits for a timestamp change): every frame
#     waits one frame interval (~33-40 ms at 25-30 fps). The marker bit is set on the last packet of a frame
#     (H.264: RFC 6184 5.1; VP8: RFC 7741 4.1), so a frame whose packets are all there up to its marker is complete.
#  2. the H.264 decoder's low_delay flag: no output reordering wait. The phone's
#     WebRTC H.264 has no B-frames, so this should change nothing; it is a guard.
#  3. the newest decoded frame only: when frames queued up behind a slow step (the event loop stalled), the older
#     ones are dropped instead of being converted and published one by one (each publish adds the backlog's age).
#     Dropped frames show in the frame stats as missing (they are gaps in the RTP times the vision loop sees).
FAST_RX = os.environ.get("HEADCAM_FAST_RX", "0").strip() not in ("", "0", "false", "no")


def _install_fast_rx() -> None:
    """Patch aiortc (this process only) for FAST_RX. Idempotent; any surprise in aiortc's internals leaves it as is."""
    try:
        import av
        from aiortc import rtcrtpreceiver
        from aiortc.codecs import h264
        from aiortc.jitterbuffer import JitterBuffer, JitterFrame
        from aiortc.utils import uint16_add
    except Exception as e:  # noqa: BLE001
        print(f"[browsercam] HEADCAM_FAST_RX: aiortc not as expected ({e!r}): unchanged", flush=True)
        return
    if getattr(rtcrtpreceiver, "_fast_rx", False):
        return

    class MarkerJitterBuffer(JitterBuffer):
        def add(self, packet):
            pli, frame = super().add(packet)
            if frame is not None or not self._is_video or not getattr(packet, "marker", 0) or self._origin is None:
                return pli, frame
            n = uint16_add(packet.sequence_number, -self._origin) + 1
            if not 0 < n <= self._capacity:
                return pli, None
            ts, pkts = packet.timestamp, []
            for i in range(n):
                p = self._packets[(self._origin + i) % self._capacity]
                if p is None or p.timestamp != ts:  # a gap, or an older frame still waiting at the front
                    return pli, None
                pkts.append(p)
            self.remove(n)
            return pli, JitterFrame(data=b"".join(p._data for p in pkts), timestamp=ts)

    init0 = h264.H264Decoder.__init__

    def init_low_delay(self, *a, **k):
        init0(self, *a, **k)
        try:
            self.codec.flags |= av.codec.context.Flags.low_delay
        except Exception:  # noqa: BLE001
            pass

    rtcrtpreceiver.JitterBuffer = MarkerJitterBuffer
    h264.H264Decoder.__init__ = init_low_delay
    rtcrtpreceiver._fast_rx = True
    print("[browsercam] HEADCAM_FAST_RX on: frames complete on the RTP marker, H.264 low_delay, newest frame only",
          flush=True)


def _start_fast(sdp: str) -> str:
    """Chrome starts at ~300 kbps and its REMB-driven ramp to 4 Mb/s took ~1 min
    (960x540 'limited: bandwidth' meanwhile). x-google-* bitrate hints in the
    ANSWER's video fmtp make the phone start near 4 Mb/s."""
    out = []
    for line in sdp.split("\r\n"):
        if line.startswith("a=fmtp:") and ("profile-level-id" in line or "max-fs" in line or "max-fr" in line):
            line += ";x-google-start-bitrate=3000;x-google-min-bitrate=1000;x-google-max-bitrate=4000"
        out.append(line)
    return "\r\n".join(out)


class WebCamera(FrameSource):
    source = "web"
    # The browser's picture of the same camera 0 is ~9 % tighter than the
    # Camera2 one (BENCHMARK-WEB-VS-ADB.md: ORB+RANSAC web->adb scale 0.909,
    # offset 58/33 px; probably the browser's stabilisation crop), so the same
    # pixel error is fewer degrees. Fold 5 + Samsung Internet; SPIKE_HFOV /
    # SPIKE_VFOV override (see FrameSource).
    FOV_SCALE = 0.909
    hfov_deg = FrameSource.hfov_deg * FOV_SCALE  # 63.6
    vfov_deg = FrameSource.vfov_deg * FOV_SCALE  # 36.4
    # the phone polls for its answer for 15 s after posting the offer, then
    # re-offers: an older offer is nobody's (e.g. the one a phone that was
    # connected to the previous laptop app left in the relay)
    OFFER_MAX_AGE_S = 16.0
    ZOOM_PLUGIN = ZOOM_PLUGIN

    def __init__(self, relay: str | None = None, width: int = 640, height: int = 360, fps: int = 30):
        super().__init__(width, height, fps)
        # the pictures' long side (px), the aspect kept; w / h follow the pictures (FrameSource)
        self.long_side = width
        self.relay = (relay or os.environ.get("HEADCAM_RELAY") or DEFAULT_RELAY).rstrip("/")
        self.room = _room()
        self.phone_url = f"{self.relay}/?room={self.room}"
        self.state = "starting"  # starting | no relay | waiting for phone | connecting | connected
        self.relay_error: str | None = None
        self.sessions = 0
        self.sid: str | None = None
        self.phone: dict = {}  # last stats message from the phone page
        self.phone_hidden = False
        self.rtt_ms: float | None = None
        self.clock_offset_ms: float | None = None  # phone wall clock - laptop wall clock
        self.codec: str | None = None
        self.frame_size: tuple[int, int] | None = None
        self.rtp: dict = {}
        self._pings: list[tuple[float, float]] = []  # (rtt, offset)
        # RTP timestamp -> phone wall clock: the phone page sends {rtp, Date.now()}
        # of an encoded frame once a second; keep the earliest-looking mapping
        # (closest to capture). Chrome's RTCP SR NTP clock is NOT usable: it
        # runs on the monotonic clock and lags the wall clock by the phone's
        # total sleep time (measured -2680 s on the Fold).
        self._maps: list[tuple[int, float]] = []  # (rtp ts, phone wall s)
        self._pc = None
        self._done: set[str] = set()
        self._last_frame = 0.0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_pts: int | None = None
        self._src_t = 0.0
        self.rx_dropped = 0  # HEADCAM_FAST_RX: decoded frames dropped for a newer one

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        global _phone
        _phone = self
        self._stop.clear()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._main()), name="browsercam", daemon=True)
        self._thread.start()

    def close(self) -> None:
        global _phone
        if _phone is self:
            _phone = None
        self._stop.set()
        if self._loop and self._pc:
            try:
                asyncio.run_coroutine_threadsafe(self._pc.close(), self._loop).result(2)
            except Exception:  # noqa: BLE001
                pass

    def say(self, msg: str) -> None:
        print(f"[browsercam] {msg}", flush=True)

    # the phone page's zoom report {"supported", "min", "max", "z"} and when it came
    zoom_rep: dict | None = None
    zoom_rep_t = 0.0
    _chan = None

    # -- zoom (for examples/zoom_plugins/phone.py) ----------------------------
    def zoom_report(self) -> dict:
        """{"min", "max", "z"}: the browser camera's zoom limits and level, from the page's last
        report. Raises with a plain message when no phone is connected, when the page has not
        reported for 1 s, or when this phone's browser can't zoom."""
        ch = self._chan
        if self.state != "connected" or ch is None or ch.readyState != "open":
            raise RuntimeError("no phone connected")
        r = self.zoom_rep
        if not r or time.time() - self.zoom_rep_t > ZOOM_STALE_S:
            raise TimeoutError(f"the phone page has not reported its zoom for {ZOOM_STALE_S:.0f} s")
        if not r.get("supported"):
            raise RuntimeError("this phone's browser can't zoom")
        return {"min": float(r["min"]), "max": float(r["max"]), "z": float(r["z"])}

    def set_zoom(self, level: float) -> None:
        """Ask the page for this zoom level (in the browser's own units, min..max). Returns at once."""
        self.send({"t": "zoom", "z": float(level)})

    def own_zoom_plugin(self) -> Path | None:
        """phone.py when the connected phone's browser can zoom, else None. Waits up to 3 s for
        the page's first zoom report after it connects."""
        t0 = time.time()
        while self.zoom_rep is None and self.state == "connected" and time.time() - t0 < 3.0:
            time.sleep(0.1)
        r = self.zoom_rep
        if r and r.get("supported") and float(r.get("max", 1)) > float(r.get("min", 1)):
            return self.ZOOM_PLUGIN
        return None

    def send(self, obj: dict) -> bool:
        """Send a JSON message to the phone page over the data channel (any thread)."""
        ch, loop = self._chan, getattr(self, "_loop", None)
        if ch is None or loop is None or ch.readyState != "open":
            return False
        loop.call_soon_threadsafe(ch.send, json.dumps(obj))
        return True

    def view(self) -> dict:
        v = super().view()
        v.update({
            "state": self.state, "phone_url": self.phone_url, "relay": self.relay, "relay_error": self.relay_error,
            "sessions": self.sessions, "codec": self.codec, "size": self.frame_size, "rtt_ms": self.rtt_ms,
            "clock_offset_ms": self.clock_offset_ms, "phone": self.phone, "phone_hidden": self.phone_hidden,
            "rtp": self.rtp,
        })
        return v

    # -- relay -------------------------------------------------------------
    async def _main(self) -> None:
        import httpx
        self._loop = asyncio.get_running_loop()
        self.say(f"phone URL: {self.phone_url}")
        asyncio.create_task(self._stats_loop())
        async with httpx.AsyncClient(timeout=6.0) as http:
            while not self._stop.is_set():
                connected = self.state == "connected" and time.time() - self._last_frame < 2.0
                try:
                    r = await http.get(f"{self.relay}/api/rooms/{self.room}/offer", params={"from": "laptop"})
                    r.raise_for_status()
                    offer = r.json().get("offer")
                    if self.relay_error:
                        self.say("relay reachable again")
                    self.relay_error = None
                    if self.state in ("starting", "no relay"):
                        self.state = "waiting for phone"
                except Exception as e:  # noqa: BLE001
                    if not self.relay_error:
                        self.say(f"relay {self.relay} unreachable ({e!r}). {MSG_INTERNET}")
                    self.relay_error = f"Can't reach {self.relay}. {MSG_INTERNET}"
                    if self.state != "connected":
                        self.state = "no relay"
                    await asyncio.sleep(3.0)
                    continue
                if (offer and offer["sid"] not in self._done and offer["sid"] != self.sid
                        and offer["age_s"] < self.OFFER_MAX_AGE_S):
                    try:
                        await self._answer(http, offer)
                    except Exception as e:  # noqa: BLE001 - this attempt is lost; the phone retries with a new sid
                        self.say(f"answering phone session {offer['sid']} failed: {e!r}")
                        self.state = "waiting for phone"
                    continue
                # idle: 1 poll/s; while video flows only every 3 s (a reloaded
                # phone page posts a new offer; frames stop -> fast again)
                await asyncio.sleep(3.0 if connected else 1.0)

    async def _answer(self, http, offer: dict) -> None:
        from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
        if FAST_RX:
            _install_fast_rx()

        sid = offer["sid"]
        self._done.add(sid)
        if self._pc is not None:
            self.say(f"new phone session {sid} replaces {self.sid}")
            await self._pc.close()
        self.sid, self.state, self.sessions = sid, "connecting", self.sessions + 1
        self._maps, self._pings, self.phone, self.rtp, self.phone_hidden = [], [], {}, {}, False
        self.zoom_rep, self.zoom_rep_t = None, 0.0  # a new phone reports its own zoom
        self.stats.reset_gap()
        self._last_pts, self._src_t = None, 0.0
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))  # LAN only, host candidates
        self._pc = pc
        t0 = time.time()

        @pc.on("connectionstatechange")
        async def _state():
            if pc is not self._pc:
                return
            s = pc.connectionState
            self.say(f"session {sid}: {s} ({time.time() - t0:.1f} s after the offer)")
            if s == "connected":
                self.state = "connected"
            elif s in ("failed", "closed"):
                self.state = "waiting for phone"

        @pc.on("track")
        def _track(track):
            if track.kind == "video":
                asyncio.create_task(self._consume(pc, track))

        @pc.on("datachannel")
        def _dc(ch):
            self._chan = ch
            ch.on("message", lambda m: self._on_dc(m))
            asyncio.create_task(self._ping(pc, ch))

        await pc.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"], type="offer"))
        await pc.setLocalDescription(await pc.createAnswer())  # aiortc gathers all candidates here
        r = await http.post(f"{self.relay}/api/rooms/{self.room}/answer",
                            json={"sid": sid, "sdp": _start_fast(pc.localDescription.sdp)})
        r.raise_for_status()
        self.say(f"answered phone session {sid} ({time.time() - t0:.2f} s)")

    # -- media -------------------------------------------------------------
    def _capture_t(self, pts: int | None) -> float | None:
        """Phone wall time when frame `pts` left its encoder, on the laptop clock."""
        if pts is None or not self._maps or self.clock_offset_ms is None:
            return None
        ref_rtp = self._maps[-1][0]
        # per map: phone wall time of RTP ts ref_rtp; the smallest = least encode/queue delay
        base = min(w - _rtp_diff(r, ref_rtp) / 90000.0 for r, w in self._maps)
        return base + _rtp_diff(pts, ref_rtp) / 90000.0 - self.clock_offset_ms / 1000.0

    async def _consume(self, pc, track) -> None:
        rx = next((r for r in pc.getReceivers() if r.track is track), None)
        mapper = getattr(rx, "_RTCRtpReceiver__timestamp_mapper", None)
        while pc is self._pc and not self._stop.is_set():
            try:
                fr = await track.recv()
            except Exception:  # noqa: BLE001 - MediaStreamError: the phone went away
                break
            if FAST_RX:  # newest frame only (see FAST_RX); a None (track ended) is put back for the next recv()
                q = getattr(track, "_queue", None)
                while q is not None and not q.empty():
                    nxt = q.get_nowait()
                    if nxt is None:
                        q.put_nowait(None)
                        break
                    fr, self.rx_dropped = nxt, self.rx_dropped + 1
            fw, fh = fr.width, fr.height
            self.frame_size = (fw, fh)
            n = self.long_side
            if fw >= fh:  # working size: 640 on the long side, keep the aspect
                w, h = n, int(round(n * fh / fw / 2)) * 2
            else:
                w, h = int(round(n * fw / fh / 2)) * 2, n
            img = await asyncio.to_thread(fr.to_ndarray, format="bgr24", width=w, height=h)
            self._last_frame = time.time()
            src_t = None
            if fr.pts is not None:  # unwrapped RTP time: gaps = frames the phone never sent / lost
                self._src_t = (self._src_t + _rtp_diff(fr.pts, self._last_pts) / 90000.0
                               if self._last_pts is not None else 0.0)
                self._last_pts, src_t = fr.pts, self._src_t
            # aiortc rebases pts to the first RTP timestamp it saw (TimestampMapper);
            # add the origin back to compare with the phone's encoded-frame RTP timestamps
            wire = None
            if fr.pts is not None and mapper is not None and getattr(mapper, "_origin", None) is not None:
                wire = (fr.pts + mapper._origin) & 0xFFFFFFFF
            self._publish(np.ascontiguousarray(img), self._capture_t(wire), src_t=src_t)
        if pc is self._pc:
            self.say(f"session {self.sid}: video ended")
            self.state = "waiting for phone"

    async def _ping(self, pc, ch) -> None:
        i = 0
        while pc is self._pc and ch.readyState != "closed":
            if ch.readyState == "open":
                i += 1
                ch.send(json.dumps({"t": "ping", "id": i, "lt": time.time()}))
            await asyncio.sleep(1.0)

    def _on_dc(self, m) -> None:
        try:
            j = json.loads(m)
        except (TypeError, ValueError):
            return
        if j.get("t") == "pong":
            now = time.time()
            rtt = now - j["lt"]
            off = j["pt"] / 1000.0 - (j["lt"] + now) / 2
            self._pings = sorted(self._pings[-29:] + [(rtt, off)])[:10]
            best = self._pings[0]
            self.rtt_ms, self.clock_offset_ms = round(rtt * 1000, 1), round(best[1] * 1000, 1)
        elif j.get("t") == "map":
            # last 10 only: the RTP clock is monotonic and stops while the phone
            # sleeps, so mappings from before a screen-off are stale
            self._maps = (self._maps + [(int(j["rtp"]) & 0xFFFFFFFF, j["pt"] / 1000.0)])[-10:]
        elif j.get("t") == "stats":
            self.phone, self.phone_hidden = j, bool(j.get("hidden"))
            self.codec = j.get("codec") or self.codec
        elif j.get("t") == "zoom":  # the page's browser-camera zoom (zoom_report)
            self.zoom_rep, self.zoom_rep_t = j, time.time()
        elif j.get("t") == "hidden":
            self.phone_hidden = True
            self._maps = []  # see "map" above
            self.say("phone page hidden / screen off: its camera pauses until it is visible again")

    async def _stats_loop(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(2.0)
            pc = self._pc
            if pc is None or pc.connectionState != "connected":
                continue
            try:
                rep = await pc.getStats()
            except Exception:  # noqa: BLE001
                continue
            for s in rep.values():
                if s.type == "inbound-rtp" and s.kind == "video":
                    self.rtp = {"packets": s.packetsReceived, "lost": s.packetsLost, "jitter": s.jitter}
