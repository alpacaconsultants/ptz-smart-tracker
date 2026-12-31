"""Where the DAM4SAM tracker is (the lock's model: a separate research project with its own Python environment and
SAM 2.1 checkpoint, smart_tracker/lock_dam_live.py and dam_worker.py). Standard library only: the installer
(install/install.py) and the worker (run under DAM4SAM's own Python) read it too.

The order:
  1. DAM_DIR / DAM_PY from the environment (DAM_PY alone: the folder is found as below);
  2. third_party/dam4sam inside this repository: where `./smart-tracker setup` puts it;
  3. a dam4sam folder next to this repository's folder (the setup before the installer existed);
     SMART_TRACKER_DAM_NO_SIBLING=1 skips it (a test install next to a working one, as a fresh machine would see it).
A folder counts only when it is complete (its code, its .venv's Python and the checkpoint), so a half-finished install
in 2 never hides a working 3. Nothing complete: 2, so messages name where the installer puts it."""
from __future__ import annotations

import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_REPO = os.path.join(ROOT, "third_party", "dam4sam")
SIBLING = os.path.join(os.path.dirname(ROOT), "dam4sam")
CHECKPOINT = "sam2.1_hiera_tiny.pt"  # DAM4SAM's "sam21pp-T" reads it from its own folder (utils/utils.py)


def intel() -> bool:
    """An Intel Mac (x86_64): PyTorch 2.2.2, install/constraints-intel.txt, install/dam4sam-intel.patch. Judged from the
    Python running this (its wheels are the ones pip installs); SMART_TRACKER_PLATFORM=intel or apple forces it."""
    force = os.environ.get("SMART_TRACKER_PLATFORM", "")
    if force in ("intel", "apple"):
        return force == "intel"
    return platform.machine() == "x86_64"


def torch_device(torch) -> str:
    """Where the models run (YOLO-World, the click-to-pick outline, DAM4SAM): the Mac's GPU (MPS) where PyTorch has it.
    On an Intel Mac only when mps_check() passes, else the CPU: there PyTorch 2.2.2 gets some operations wrong on the
    GPU (smart_tracker/mps_fixes.py, install/dam4sam-intel.patch work around them). SMART_TRACKER_DEVICE=mps or cpu
    forces it."""
    force = os.environ.get("SMART_TRACKER_DEVICE", "")
    if force in ("mps", "cpu"):
        return force
    if intel():
        return "mps" if mps_check(torch)[0] else "cpu"
    return "mps" if torch.backends.mps.is_available() else "cpu"


_MPS_CHECK: tuple[bool, str] | None = None


def mps_check(torch) -> tuple[bool, str]:
    """An Intel Mac's start-up check of its GPU (MPS) against the CPU, < 1 s: (ok, why). ok = the forms the app runs
    there give the CPU's numbers: a clamp assigned to a column (Ultralytics' box clipping), torch.where (the prompt
    embeddings), pooling a contiguous copy of a channels-last view (SAM 2's image encoder), and a small chain of the
    models' main kernels (convolution, layer norm, attention, interpolation). why also says whether the known-bad
    in-place clamp_ on a column is wrong on this GPU (what the work-arounds are for). Once per process."""
    global _MPS_CHECK
    if _MPS_CHECK is None:
        _MPS_CHECK = _mps_check(torch)
    return _MPS_CHECK


def _mps_check(torch) -> tuple[bool, str]:
    if not torch.backends.mps.is_available():
        return False, "PyTorch finds no GPU it can use"
    try:
        g = torch.Generator().manual_seed(0)
        boxes = torch.rand(37, 6, generator=g) * 700
        pe = torch.rand(1, 3, 256, generator=g)
        lab = torch.tensor([[1.0, -1.0, 0.0]])
        w = torch.rand(1, 256, generator=g)
        feat = torch.rand(256, 8, 8, 96, generator=g)
        img = torch.rand(1, 3, 64, 64, generator=g)
        conv = torch.nn.Conv2d(3, 16, 3, padding=1)
        norm = torch.nn.LayerNorm(16)

        def run(dev):
            out = {}
            x = boxes.to(dev).clone()
            x[..., 0].clamp_(0, 640)
            out["bad"] = x
            x = boxes.to(dev).clone()
            x[..., 0] = x[..., 0].clamp(0, 640)
            x[..., 1] = x[..., 1].clamp(0, 360)
            out["column clamp"] = x
            p, lb = pe.to(dev), lab.to(dev).unsqueeze(-1)
            out["torch.where"] = torch.where(lb == -1, w.to(dev).expand_as(p), p) + (lb == 1).to(p.dtype) * w.to(dev)
            out["pooling"] = torch.nn.functional.max_pool2d(feat.to(dev).permute(0, 3, 1, 2).contiguous(), 2, 2)
            y = conv.to(dev)(img.to(dev)).flatten(2).transpose(1, 2)          # (1, 4096, 16)
            y = norm.to(dev)(y)
            a = torch.softmax(y @ y.transpose(1, 2) / 4.0, -1) @ y            # attention
            y = torch.nn.functional.interpolate(a.transpose(1, 2).reshape(1, 16, 64, 64), size=(32, 32), mode="bilinear")
            out["model kernels"] = y
            return {k: v.detach().cpu().float() for k, v in out.items()}
        c, m = run("cpu"), run("mps")
        differ = [k for k in c if not bool(((m[k] - c[k]).abs() <= 1e-3 * (1 + c[k].abs())).all())]
        bad = "bad" in differ
        differ = [k for k in differ if k != "bad"]
        if differ:
            return False, "the GPU self-check failed: " + ", ".join(differ) + " differ from the CPU"
        return True, ("the GPU self-check passed (its in-place clamp_ on a column is wrong here, as expected; the "
                      "work-arounds are on)" if bad else "the GPU self-check passed")
    except Exception as e:  # noqa: BLE001 - any failure: the CPU
        return False, f"the GPU self-check failed to run ({e!r:.80})"


def cpu_threads() -> int:
    """PyTorch threads for each of the two processes (the app; DAM4SAM's worker) when they run on the CPU (an Intel
    Mac): half the physical cores each, so together they never ask for more cores than there are. Left alone, the app
    ran 8 (Ultralytics' own setting) and the worker 6 on a 6-core i7: ~1 s of CPU per YOLO-World picture instead of
    0.5 s at 3, at about the same speed. SMART_TRACKER_THREADS=N forces it."""
    try:
        n = int(os.environ.get("SMART_TRACKER_THREADS", "0"))
    except ValueError:
        n = 0
    if n > 0:
        return n
    try:
        cores = int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True, timeout=5).stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        cores = max(1, (os.cpu_count() or 2) // 2)
    return max(1, cores // 2)


def limit_cpu_threads(torch, device: str) -> None:
    """On the CPU of an Intel Mac: cpu_threads() for this process, also where Ultralytics sets its own count."""
    if device != "cpu" or not intel():
        return
    n = cpu_threads()
    tu = sys.modules.get("ultralytics.utils.torch_utils")
    if tu is not None:
        tu.NUM_THREADS = n   # its select_device() sets torch's thread count to this on every model setup
    torch.set_num_threads(n)


def venv_python(d: str) -> str:
    return os.path.join(d, ".venv", "bin", "python")


def complete(d: str) -> bool:
    return (os.path.isfile(os.path.join(d, "dam4sam_tracker.py")) and os.access(venv_python(d), os.X_OK)
            and os.path.isfile(os.path.join(d, CHECKPOINT)))


def dam_dir() -> str:
    env = os.environ.get("DAM_DIR")
    if env:
        return env
    for d in (IN_REPO,) if os.environ.get("SMART_TRACKER_DAM_NO_SIBLING") == "1" else (IN_REPO, SIBLING):
        if complete(d):
            return d
    return IN_REPO


def dam_python() -> str:
    return os.environ.get("DAM_PY") or venv_python(dam_dir())
