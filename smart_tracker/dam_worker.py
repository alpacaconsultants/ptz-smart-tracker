"""DAM4SAM-T worker process for the live lock (smart_tracker/lock_dam_live.py). Runs under the DAM4SAM venv
(DAM_PY; where it is found: smart_tracker/dam_paths.py; it has sam2 + torch MPS), never in the
project venv:
    <dam venv>/bin/python -u smart_tracker/dam_worker.py
Protocol on stdin/stdout: each message = 4-byte big-endian length + pickle of a dict holding only
built-in types (frames go as raw BGR bytes + shape, so numpy versions need not match):
    {"op": "init",  "id": n, "frame": bytes, "shape": (h, w, 3), "box": [x1, y1, x2, y2]}
    {"op": "track", "id": n, "frame": bytes, "shape": (h, w, 3)}
    {"op": "warm",  "id": n}
    -> {"id": n, "op": ..., "box": [x1, y1, x2, y2] | None, "area": mask px, "ms": compute ms,
        "obj_score": float, "iou": float}   (the two scores only when the tracker returns them)
       or {"id": n, "error": "..."}
box = the largest connected component of the mask (None = empty mask: not in view).
obj_score = SAM2's object-score logit (its occlusion head, < 0 = not there), iou = the predicted IoU of
the chosen mask, as the local DAM4SAM copy returns them (upstream DAM4SAM does not: then absent).
Logged only; nothing decides on them.
Anything the model prints goes to stderr; the protocol owns the real stdout. Exits on stdin EOF
(the server died or closed the pipe)."""
from __future__ import annotations

import os
import pickle
import struct
import sys
import time
import traceback

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# the DAM4SAM checkout: DAM_DIR (lock_dam_live passes the folder it chose), else found as smart_tracker/dam_paths.py
# says (this script's folder is on sys.path, so it imports as a plain module under DAM4SAM's Python)
DAM_DIR = os.environ.get("DAM_DIR") or __import__("dam_paths").dam_dir()
DAM_IMG = int(os.environ.setdefault("DAM_IMG", "512"))  # read by the patched DAM4SAM at import

# keep the protocol channel private: fd 1 -> stderr for every print from the model code
_out = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
sys.stdout = sys.stderr
_in = sys.stdin.buffer

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

# read only by install/dam4sam-intel.patch (an Intel Mac: the GPU when its start-up self-check passes, else the CPU;
# smart_tracker/dam_paths.py torch_device)
os.environ.setdefault("DAM_DEVICE", __import__("dam_paths").torch_device(torch))
if __import__("dam_paths").intel():
    if os.environ["DAM_DEVICE"] == "mps":
        # on the GPU, PyTorch 2.2.2's CPU threads only wait: one thread, the same keyframe time (446 against 450 ms)
        # and ~1/6 of the CPU, which the app's own picture loop needs (measured on an i7-9750H)
        torch.set_num_threads(1)
    else:  # on the CPU: its share of the cores (3 threads: 702 ms a keyframe for half the CPU of 6 threads' 715 ms)
        torch.set_num_threads(__import__("dam_paths").cpu_threads())


def _read():
    h = _in.read(4)
    if len(h) < 4:
        return None
    n = struct.unpack(">I", h)[0]
    b = _in.read(n)
    return pickle.loads(b) if len(b) == n else None


def _write(d: dict) -> None:
    b = pickle.dumps(d, protocol=4)
    _out.write(struct.pack(">I", len(b)) + b)


NOTES: list[str] = []  # lines for the app's log, sent with the warm-up's answer
WARN: list[str] = []   # lines for the person too (the Core ML fallback)


def _coreml(kind: str, size: int, what: str, where: str, use):
    """What runs from a Core ML file on `where` (`use(path)`), the file built at the first start that needs it
    (smart_tracker/coreml_build.py) -> use's result. Any failure: None, and one line says why."""
    import coreml_build
    try:
        path, why = coreml_build.ensure(kind, size, log=lambda m: print(m, file=sys.stderr, flush=True))
        if path:
            got = use(path)
            NOTES.append(f"{what} runs on Core ML ({where})")
            return got
    except Exception as e:  # noqa: BLE001 - any failure: the plain way
        traceback.print_exc()
        why = f"{type(e).__name__}: {e}"
    WARN.append(f"Core ML not available for {what} ({why}): it runs the plain way (PyTorch)")
    return None


class CoreMLImageEncoder(torch.nn.Module):
    """DAM4SAM's picture encoder (Hiera + FPN) run by Core ML from a file built at this picture size
    (smart_tracker/coreml_build.py), the rest of the model unchanged on its device. The position encodings do not
    depend on the picture: computed once by the model's own code for this size and kept. On the Neural Engine."""

    def __init__(self, enc, path: str, size: int, device: str):
        super().__init__()
        import coremltools as ct
        self.ml = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
        self.n = len(self.ml.get_spec().description.output)
        self.dev = device
        with torch.inference_mode():
            out = enc.to(device)(torch.zeros(1, 3, size, size, device=device))
        self.pos = [p.detach().clone() for p in out["vision_pos_enc"]]
        self.scalp = getattr(enc, "scalp", 0)
        if len(self.pos) != self.n:
            raise ValueError(f"the file has {self.n} feature levels, the model {len(self.pos)}")
        del out
        self.enc = None  # the PyTorch encoder's weights are not kept

    def forward(self, x):
        o = self.ml.predict({"image": x.detach().float().cpu().numpy()})
        feats = [torch.from_numpy(np.asarray(o[f"fpn{i}"], dtype=np.float32)).to(self.dev) for i in range(self.n)]
        return {"vision_features": feats[-1], "vision_pos_enc": [p.clone() for p in self.pos], "backbone_fpn": feats}


def _light():
    """EdgeTAM (smart_tracker/edgetam.py): its networks on Core ML, on the Neural Engine, on an Intel Mac on its
    graphics card. The plain way: PyTorch on the GPU, on an Intel Mac on the CPU (PyTorch 2.2.2 cannot run it on the
    GPU there)."""
    import dam_paths
    from edgetam import StreamEdgeTAM
    size, intel = int(os.environ.get("EDGETAM_IMG") or 512), dam_paths.intel()
    if os.environ.get("EDGETAM_COREML") == "1":
        unit, where = ("CPU_AND_GPU", "the graphics card") if intel else ("CPU_AND_NE", "the Neural Engine")
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # only the bookkeeping between the networks is PyTorch's
        tr = _coreml("light", size, "the light lock", where, lambda path: StreamEdgeTAM(size, "cpu", path, unit))
        if tr is not None:
            return tr
        torch.set_num_threads(threads)
    if intel:
        torch.set_num_threads(dam_paths.cpu_threads())
    return StreamEdgeTAM(size, "mps" if torch.backends.mps.is_available() and not intel else "cpu")


def _tracker():
    model = os.environ.get("LOCK_MODEL", "dam4sam")
    if model == "edgetam":
        return _light()
    cwd = os.getcwd()
    sys.path.insert(0, DAM_DIR)
    os.chdir(DAM_DIR)
    try:
        from dam4sam_tracker import DAM4SAMTracker
        tr = DAM4SAMTracker("sam21pp-T")
        tr.input_image_size = DAM_IMG
    finally:
        os.chdir(cwd)
    if os.environ.get("DAM_COREML") == "1":
        dev = str(next(tr.predictor.parameters()).device)
        enc = _coreml("heavy", DAM_IMG, "the heavy lock's picture encoder", "the Neural Engine",
                      lambda path: CoreMLImageEncoder(
            tr.predictor.image_encoder, path, DAM_IMG, "mps" if dev.startswith("mps") else dev))
        if enc is not None:
            tr.predictor.image_encoder = enc
    return tr


def _mask_box(m):
    m = (np.asarray(m) > 0).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None, 0
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (float(v) for v in st[k, :4])
    return [x, y, x + w, y + h], int(st[k, cv2.CC_STAT_AREA])


def _scores(o) -> dict:
    return {k: float(o[k]) for k in ("obj_score", "iou") if isinstance(o, dict) and o.get(k) is not None}


def _pil(msg):
    f = np.frombuffer(msg["frame"], np.uint8).reshape(msg["shape"])
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))


def _warm(tr) -> None:
    """A few frames on a synthetic scene: the MPS kernels compile here, not on the first lock."""
    img = np.full((360, 640, 3), 40, np.uint8)
    for i in range(6):
        f = img.copy()
        cv2.rectangle(f, (200 + 8 * i, 150), (260 + 8 * i, 200), (40, 40, 220), -1)
        p = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if i == 0:
            tr.initialize(p, None, bbox=[200, 150, 60, 50])
        else:
            tr.track(p)
    if os.environ.get("SMART_TRACKER_TIDY", "1").strip() != "0":  # give back what the warm-up left cached
        import gc
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def main() -> None:
    t0 = time.time()
    tr = _tracker()
    print(f"dam_worker: model {os.environ.get('LOCK_MODEL', 'dam4sam')} loaded in {time.time() - t0:.1f} s "
          f"(img {getattr(tr, 'S', DAM_IMG)})",
          file=sys.stderr, flush=True)
    while True:
        msg = _read()
        if msg is None:
            return
        op, rid = msg.get("op"), msg.get("id")
        t = time.time()
        try:
            with torch.inference_mode():
                if op == "warm":
                    _warm(tr)
                    box, area, sc = None, 0, {"notes": NOTES[:], "warn": WARN[:]}
                    NOTES.clear()
                    WARN.clear()
                elif op == "init":
                    x1, y1, x2, y2 = msg["box"]
                    o = tr.initialize(_pil(msg), None, bbox=[x1, y1, x2 - x1, y2 - y1])
                    box, area = _mask_box(o["pred_mask"])
                    sc = _scores(o)
                elif op == "track":
                    o = tr.track(_pil(msg))
                    box, area = _mask_box(o["pred_mask"])
                    sc = _scores(o)
                else:
                    raise ValueError(f"unknown op {op!r}")
            _write({"id": rid, "op": op, "box": box, "area": area, "ms": (time.time() - t) * 1000, **sc})
        except Exception as e:  # noqa: BLE001 - report it; the client decides
            traceback.print_exc()
            _write({"id": rid, "op": op, "error": repr(e), "ms": (time.time() - t) * 1000})


if __name__ == "__main__":
    main()
