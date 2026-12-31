"""The Core ML model files of the optimised path (Apple's Core ML runs them on the Neural Engine, or on an Intel Mac's
GPU): built from the models already installed, at the first start that needs each one, into models/coreml/ (ignored by
git). Each has the same model's own weights:

  detector     YOLO-World (yolov8s-worldv2) with the words' CLIP features as a second input (8 slots), so the words
               stay live; 384 x 640 input (a 640 x 360 picture letterboxed as Ultralytics' predict does). Built by the
               app's Python (.venv: Ultralytics).
  heavy SIZE   DAM4SAM's picture encoder (SAM 2.1 tiny: Hiera + FPN) at SIZE (512). Built by the lock's Python
               (DAM4SAM's .venv), in DAM_DIR.
  light SIZE   EdgeTAM's four networks at SIZE (768 or 512: lockPictureSize), a folder of four files
               (smart_tracker/edgetam_parts.py). Built by the lock's Python, from EDGETAM_DIR.

ensure() is what the app and the lock's worker call: the file when it is there, else it runs this script in a
separate process (so a failed or crashed build never touches the caller) and checks the result against PyTorch on a
made-up picture. A build that fails leaves NAME.failed with the reason and is not tried again until that file is
deleted. ./smart-tracker setup builds them at its end (<python> smart_tracker/coreml_build.py ensure KIND SIZE); the
start builds any still missing. One build by hand:  <python> smart_tracker/coreml_build.py detector|heavy|light SIZE OUT
Plain module (no package imports): the lock's worker imports it under DAM4SAM's Python."""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "models", "coreml")
BUILD_S = 900   # a build that takes longer than this has failed
MAX_ERR = 0.1   # the largest relative difference from PyTorch a file may have (fp16; measured 0.3-3 %)


def path(kind: str, size: int = 0) -> str:
    return os.path.join(DIR, {"detector": "yolo_world_384x640.mlpackage", "heavy": f"heavy_encoder_{size}.mlpackage",
                              "light": f"edgetam_{size}"}[kind])


def ensure(kind: str, size: int = 0, log=None) -> tuple[str | None, str]:
    """-> (the file or folder, "") when it is there or was just built; (None, why) when it is not available."""
    out = path(kind, size)
    if os.path.isdir(out):
        return out, ""
    failed = out + ".failed"
    if os.path.exists(failed):
        with open(failed) as f:
            why = (f.readline().strip() or "unknown reason")
        return None, f"its build failed before ({why}; delete {os.path.relpath(failed, ROOT)} to try again)"
    if importlib.util.find_spec("coremltools") is None:
        return None, "coremltools is not installed (run ./smart-tracker setup)"
    os.makedirs(DIR, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    stem, ext = os.path.splitext(out)
    tmp = f"{stem}.building-{os.getpid()}{ext}"  # Core ML wants the extension
    if log:
        log(f"Core ML: building {os.path.relpath(out, ROOT)} (only at the first start)")
    t = time.time()
    with open(os.path.join(ROOT, "logs", "coreml-build.log"), "ab") as err:
        try:
            r = subprocess.run([sys.executable, os.path.abspath(__file__), kind, str(size), tmp], cwd=ROOT,
                               stdout=err, stderr=err, timeout=BUILD_S)
            why = "" if r.returncode == 0 else f"the build exited with {r.returncode}, see logs/coreml-build.log"
        except subprocess.TimeoutExpired:
            why = f"the build took longer than {BUILD_S} s"
        except OSError as e:
            why = f"the build did not start: {e}"
    if not why and os.path.isdir(tmp):
        try:
            os.rename(tmp, out)
        except OSError:  # another start built it at the same time
            shutil.rmtree(tmp, ignore_errors=True)
        if log:
            log(f"Core ML: {os.path.relpath(out, ROOT)} built in {time.time() - t:.0f} s")
        return out, ""
    shutil.rmtree(tmp, ignore_errors=True)
    why = why or "the build made no file"
    with open(failed, "w") as f:
        f.write(why + "\n")
    return None, why


# ---- the builds (run as a script, in their own process) -------------------------------------------------------------

def _wrap(enc):
    import torch

    class Encoder(torch.nn.Module):  # the picture encoder's feature levels, in order
        def __init__(self):
            super().__init__()
            self.e = enc

        def forward(self, x):
            return tuple(self.e(x)["backbone_fpn"])
    return Encoder().eval()


def _numpy2_cast_fix() -> None:
    """coremltools 9.0 with NumPy 2: int() of a one-element array (a shape value folded to a constant) raises; the
    same cast done on the array's single item, as NumPy 1 did."""
    import numpy as np
    import coremltools.converters.mil.frontend.torch.ops as ops
    from coremltools.converters.mil import Builder as mb
    cast = ops._cast

    def fixed(context, node, dtype, dtype_name):
        x = ops._get_inputs(context, node, expected=1)[0]
        if x.can_be_folded_to_const() and isinstance(x.val, np.ndarray) and x.val.size == 1:
            context.add(mb.const(val=dtype(x.val.reshape(()).item()), name=node.name), node.name)
            return
        return cast(context, node, dtype, dtype_name)
    ops._cast = fixed


def _convert(module, inputs: dict, outputs: list[str], out: str, target, fp32: bool = False, units: str = "ALL") -> None:
    """Trace, convert to a Core ML program (fp16, or fp32), save, then check it against PyTorch on the same inputs, run
    on `units` (a coremltools ComputeUnit's name)."""
    import numpy as np
    import torch
    import coremltools as ct
    _numpy2_cast_fix()
    xs = tuple(inputs.values())
    with torch.no_grad():
        ref = module(*xs)
    ref = ref if isinstance(ref, tuple) else (ref,)
    traced = torch.jit.trace(module, xs)
    ml = ct.convert(traced, inputs=[ct.TensorType(k, shape=v.shape) for k, v in inputs.items()],
                    outputs=[ct.TensorType(n) for n in outputs], minimum_deployment_target=target,
                    compute_precision=ct.precision.FLOAT32 if fp32 else ct.precision.FLOAT16)
    ml.save(out)
    got = ct.models.MLModel(out, compute_units=getattr(ct.ComputeUnit, units)).predict(
        {k: np.ascontiguousarray(v.numpy()) for k, v in inputs.items()})
    for n, r in zip(outputs, ref):
        r = r.numpy()
        err = float(np.abs(got[n] - r).max() / (np.abs(r).max() + 1e-6))
        print(f"{n}: max relative difference from PyTorch {err:.4f}", flush=True)
        if not err < MAX_ERR:
            raise SystemExit(f"{n} differs from PyTorch by {err:.3f}")


def build_detector(out: str) -> None:
    import torch
    import coremltools as ct
    from ultralytics import YOLO
    slots, h, w = 8, 384, 640
    m = YOLO(os.path.join(ROOT, "yolov8s-worldv2.pt"))
    m.set_classes([f"slot{i}" for i in range(slots)])
    net = m.model.fuse().eval()
    for mod in net.modules():  # the detection head's export form (as Ultralytics' own Core ML export sets it)
        if hasattr(mod, "export") and hasattr(mod, "stride"):
            mod.export, mod.format = True, "coreml"

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.n = net

        def forward(self, img, txt):
            return self.n.predict(img, txt_feats=txt)
    txt = m.model.get_text_pe(["person", "bicycle", "dog"])
    txt = torch.cat([txt, txt[:, :1].repeat(1, slots - txt.shape[1], 1)], 1)
    _convert(Detector().eval(), {"images": torch.rand(1, 3, h, w), "txt": txt}, ["out"], out, ct.target.macOS13)


def build_heavy(out: str, size: int) -> None:
    import torch
    import coremltools as ct
    dam = os.environ.get("DAM_DIR") or __import__("dam_paths").dam_dir()
    os.environ["DAM_IMG"] = str(size)
    sys.path.insert(0, dam)
    os.chdir(dam)
    from dam4sam_tracker import DAM4SAMTracker
    enc = DAM4SAMTracker("sam21pp-T").predictor.image_encoder.to("cpu").eval()
    os.chdir(ROOT)
    # Hiera resizes its position table (bicubic) on every call, which does not convert; the picture size is fixed, so
    # the resized table is made once here by its own code and used as a constant
    trunk = enc.trunk
    with torch.no_grad():
        hw = trunk.patch_embed(torch.zeros(1, 3, size, size)).shape[1:3]
        table = trunk._get_pos_embed(tuple(hw)).detach().clone()
    trunk._get_pos_embed = lambda _hw: table
    wrapped = _wrap(enc)
    with torch.no_grad():
        n = len(wrapped(torch.zeros(1, 3, size, size)))
    _convert(wrapped, {"image": torch.rand(1, 3, size, size)}, [f"fpn{i}" for i in range(n)], out, ct.target.macOS14)


def build_light(out: str, size: int) -> None:
    """Apple silicon: fp16, for the Neural Engine. An Intel Mac: fp32, on its AMD graphics card faster than fp16.
    Checked on the graphics card on both: the Neural Engine rounds more than MAX_ERR allows in single numbers, while its
    masks stay the same (measured: median overlap 0.99)."""
    import platform
    import coremltools as ct
    import dam_paths
    from edgetam import PARTS, build
    from edgetam_parts import networks
    target = ct.target.macOS15 if int(platform.mac_ver()[0].split(".")[0]) >= 15 else ct.target.macOS14
    p = build(size, "cpu").requires_grad_(False)
    os.makedirs(out)
    for name, (net, inputs) in networks(p, size).items():
        _convert(net.eval().requires_grad_(False), inputs, PARTS[name], os.path.join(out, f"{name}.mlpackage"), target,
                 fp32=dam_paths.intel(), units="CPU_AND_GPU")


if __name__ == "__main__" and sys.argv[1] == "ensure":  # the setup: build it now if missing; never fails
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    got, why = ensure(sys.argv[2], int(sys.argv[3]))
    print(f"{sys.argv[2]}: " + ("ready" if got else f"not available ({why}); it will run the plain way"))
elif __name__ == "__main__":
    kind, size, dest = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    t0 = time.time()
    print(f"coreml_build {kind} {size} -> {dest}", flush=True)
    {"detector": lambda: build_detector(dest), "heavy": lambda: build_heavy(dest, size),
     "light": lambda: build_light(dest, size)}[kind]()
    print(f"built in {time.time() - t0:.0f} s", flush=True)
