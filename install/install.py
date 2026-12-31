"""Smart Tracker's installer: `./smart-tracker setup` (and the first `./smart-tracker`) runs it.

    <python 3.11> install/install.py             install what is missing, then exit 0 (non-zero on a failure)
    .venv/bin/python install/install.py --check  exit 0 at once if everything is in place (no output), else 1

Standard library only. Every step tests whether its result is really there (files present at their known size and
checksum, imports that work), so a second run does nothing and an interrupted run continues where it stopped.
What it puts where (all ignored by git):
  .venv/                          this repository's Python environment (pyproject.toml, install/constraints.txt)
  yolov8s-worldv2.pt, mobile_sam.pt   the detector and the click-to-pick outline (Ultralytics' release files)
  ~/.cache/clip/ViT-B-32.pt       YOLO-World's text encoder (where the clip package looks for it)
  third_party/dam4sam/            DAM4SAM at a fixed commit + install/dam4sam-mps-512.patch, its own .venv
                                  (install/dam4sam-requirements.txt) and the SAM 2.1 tiny checkpoint: the heavy lock
  third_party/edgetam/            EdgeTAM at a fixed commit, its checkpoint is part of it: the light lock (run by
                                  DAM4SAM's .venv, which gets timm for it)
coremltools (and the two packages it needs, COREML) goes into both environments without its other dependency pyaml
(WTFPL licence, not used); timm without the two it needs only to download weights. Then it builds the Core ML model
files (smart_tracker/coreml_build.py; a start builds any still missing; one that fails is not a setup failure: that
model runs the plain way). It asks nothing: which lock model to use is chosen on the page at the first start
(settings.json lockModel).
An Intel Mac (smart_tracker/dam_paths.py intel(); SMART_TRACKER_PLATFORM=intel or apple forces it) gets PyTorch 2.2.2,
the last for Intel Macs: install/constraints-intel.txt, install/dam4sam-requirements-intel.txt and
install/dam4sam-intel.patch instead. Every Mac: Python 3.11 exactly (./smart-tracker fetches one if needed).
A complete DAM4SAM found elsewhere (DAM_DIR / DAM_PY, or a dam4sam folder next to this repository) is used as it is:
see smart_tracker/dam_paths.py."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "install")
VENV = os.path.join(ROOT, ".venv")
VPY = os.path.join(VENV, "bin", "python")
STAMP = os.path.join(VENV, "smart-tracker-setup.json")
TESTED_PY = (3, 11)    # pyproject.toml requires-python; the pinned versions (install/constraints.txt, install/dam4sam-requirements.txt) are for this

ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0"  # ultralytics' own source for both files
MODELS = [  # (file in ROOT, url, bytes, sha256)
    ("yolov8s-worldv2.pt", f"{ASSETS}/yolov8s-worldv2.pt", 25923032,
     "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792"),
    ("mobile_sam.pt", f"{ASSETS}/mobile_sam.pt", 40728226,
     "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"),
]
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CLIP_FILE = os.path.expanduser("~/.cache/clip/ViT-B-32.pt")   # clip.load("ViT-B/32")'s download_root
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA}/ViT-B-32.pt"  # the clip package's own URL
CLIP_BYTES = 353976522

DAM_REPO = "https://github.com/jovanavidenovic/DAM4SAM.git"
DAM_COMMIT = "aad389b85c224bd408da8923e8fcb96410cf7e30"   # 2026-09-25 "Add Apache License 2.0 to the project"
DAM_PATCH = os.path.join(HERE, "dam4sam-mps-512.patch")     # runs on the Mac's GPU (MPS) at 512 px
DAM_REQS = os.path.join(HERE, "dam4sam-requirements.txt")
CONSTRAINTS = os.path.join(HERE, "constraints.txt")
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"  # DAM4SAM's download_ckpts.sh
SAM_BYTES = 156008466
SAM_SHA = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"

EDGETAM_REPO = "https://github.com/facebookresearch/EdgeTAM.git"
EDGETAM_COMMIT = "7711e012a30a2402c4eaab637bdb00a521302c91"  # 2026-01-26 "Add copyright headers"
EDGETAM_CKPT = os.path.join("checkpoints", "edgetam.pt")      # in the repository itself
EDGETAM_BYTES = 56116523
EDGETAM_SHA = "ed2d4850b8792c239689b043c47046ec239b6e808a3d9b6ae676c803fd8780df"
EDGETAM_DIR = os.environ.get("EDGETAM_DIR") or os.path.join(ROOT, "third_party", "edgetam")
# Core ML's tools (BSD-3-Clause) and what they need that the environments do not have already (MIT, BSD-3-Clause):
# installed without dependencies, so its pyaml (WTFPL) is left out
COREML = ["coremltools==9.0", "cattrs==26.2.1", "protobuf==7.37.0"]
# EdgeTAM's picture encoder (RepViT) is built with timm (Apache-2.0); it imports without huggingface_hub and
# safetensors, which it needs only to download weights, so neither is installed
TIMM = "timm==1.0.22"

# what `import` must find in .venv (pyproject.toml's dependencies, by module name)
MODULES = ["ultralytics", "torch", "cv2", "av", "fastapi", "uvicorn", "pydantic", "numpy", "scipy", "aiortc",
           "lap", "httpx", "segno", "jsonschema", "openai", "dotenv", "edelkrone", "clip", "coremltools"]
DAM_MODULES = "import torch, torchvision, hydra, sam2, vot.region, cv2, PIL, yaml, numpy, iopath, coremltools, timm"


def _dam_paths():
    spec = importlib.util.spec_from_file_location("dam_paths", os.path.join(ROOT, "smart_tracker", "dam_paths.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


INTEL = _dam_paths().intel()
if INTEL:  # PyPI has no newer PyTorch for Intel Macs: the pins and the DAM4SAM patch for 2.2.2
    CONSTRAINTS = os.path.join(HERE, "constraints-intel.txt")
    DAM_REQS = os.path.join(HERE, "dam4sam-requirements-intel.txt")
    DAM_PATCH = os.path.join(HERE, "dam4sam-intel.patch")


def py_ok(v: tuple[int, int] | None) -> bool:
    """A Python this install can use: exactly 3.11, the one the pinned versions were tested with."""
    return v == TESTED_PY


class Failed(Exception):
    pass


# ---- small helpers -----------------------------------------------------------------------------------------------

def mb(n: float) -> str:
    return f"{n / 1e6:.0f} MB" if n < 1e9 else f"{n / 1e9:.1f} GB"


def say(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list[str], cwd: str | None = None, quiet: bool = False) -> None:
    """A command whose output stays on screen (pip, git); a non-zero exit is a failure."""
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.DEVNULL if quiet else None,
                       stderr=subprocess.DEVNULL if quiet else None)
    if r.returncode != 0:
        raise Failed(f"'{' '.join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd))}' exited with {r.returncode}")


def ok(cmd: list[str], cwd: str | None = None) -> bool:
    try:
        return subprocess.run(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    except OSError:
        return False


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def file_ok(path: str, size: int, sha: str | None = None) -> bool:
    try:
        if os.path.getsize(path) != size:
            return False
    except OSError:
        return False
    return sha is None or sha256(path) == sha


def download(url: str, path: str, size: int, sha: str) -> None:
    """url -> path through path.part (continued after an interruption), checked against size and sha256."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have >= size:
        os.remove(part)
        have = 0
    req = urllib.request.Request(url, headers={"User-Agent": "smart-tracker-setup"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    t0, shown = time.time(), -1
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            if have and r.status != 206:   # the server ignored the range: start again
                have = 0
            with open(part, "ab" if have else "wb") as f:
                got = have
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    got += len(b)
                    pct = int(100 * got / size)
                    if sys.stdout.isatty() and pct != shown:
                        shown = pct
                        print(f"\r      {pct:3d} %  {mb(got)} of {mb(size)}", end="", flush=True)
    except OSError as e:
        if sys.stdout.isatty():
            print()
        raise Failed(f"download of {url} stopped: {e}") from e
    if sys.stdout.isatty():
        print()
    if not file_ok(part, size, sha):
        os.remove(part)
        raise Failed(f"{os.path.basename(path)} from {url} is not the expected file (size or checksum)")
    os.replace(part, path)
    say(f"      {mb(size)} in {time.time() - t0:.0f} s")


def fingerprint(*paths: str) -> str:
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def read_stamp(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def write_stamp(path: str, **kv) -> None:
    d = read_stamp(path)
    d.update(kv)
    with open(path, "w") as f:
        json.dump(d, f, indent=1)


def py_version(py: str) -> tuple[int, int] | None:
    try:
        out = subprocess.run([py, "-c", "import sys; print(*sys.version_info[:2])"], capture_output=True, text=True,
                             timeout=30)
        a, b = out.stdout.split()
        return int(a), int(b)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


# ---- the steps ---------------------------------------------------------------------------------------------------

def step_env() -> str:
    v = py_version(VPY) if os.path.exists(VPY) else None
    if py_ok(v):
        return "already there"
    if os.path.exists(VENV):
        shutil.rmtree(VENV)   # ours, and broken (its Python moved or is not 3.11)
    run([sys.executable, "-m", "venv", VENV])
    return f"created with Python {platform.python_version()}"


def packages_ok() -> bool:
    return ok([VPY, "-c", "import " + ", ".join(MODULES)], cwd=ROOT)


def step_packages() -> str:
    fp = fingerprint(os.path.join(ROOT, "pyproject.toml"), CONSTRAINTS)
    if read_stamp(STAMP).get("packages") == fp and packages_ok():
        return "already there"
    cmd = [VPY, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", "-e", ROOT, "-c", CONSTRAINTS]
    say("      PyTorch, Ultralytics, OpenCV and the rest from PyPI (about 1 GB on disk); pip's output follows")
    run(cmd)
    run([VPY, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", "--no-deps", *COREML])
    if not packages_ok():
        raise Failed("the packages installed but do not import (run: .venv/bin/python -c 'import ultralytics, torch')")
    write_stamp(STAMP, packages=fp)
    return "installed"


def step_model(name: str, url: str, size: int, sha: str) -> str:
    path = os.path.join(ROOT, name)
    if file_ok(path, size, sha):
        return "already there"
    if os.path.exists(path):
        os.remove(path)   # not the expected file
    say(f"      downloading {mb(size)} from {url.split('/releases')[0]}")
    download(url, path, size, sha)
    return "downloaded"


def step_clip() -> str:
    if file_ok(CLIP_FILE, CLIP_BYTES, CLIP_SHA):
        return f"already there ({CLIP_FILE})"
    say(f"      downloading {mb(CLIP_BYTES)} from openaipublic.azureedge.net (OpenAI CLIP ViT-B/32) to {CLIP_FILE}")
    download(CLIP_URL, CLIP_FILE, CLIP_BYTES, CLIP_SHA)
    return "downloaded"


def dam_imports_ok(d: str, py: str) -> bool:
    if INTEL:  # GPU or CPU there is decided at each start (smart_tracker/dam_paths.py torch_device)
        return ok([py, "-c", DAM_MODULES], cwd=d)
    return ok([py, "-c", DAM_MODULES + "; import torch; assert torch.backends.mps.is_available()"], cwd=d)


def step_dam() -> str:
    dp = _dam_paths()
    d, py = dp.dam_dir(), dp.dam_python()
    if os.environ.get("DAM_DIR") or os.environ.get("DAM_PY"):
        if os.path.isfile(os.path.join(d, dp.CHECKPOINT)) and dam_imports_ok(d, py):
            return f"using DAM_DIR / DAM_PY ({d})"
        raise Failed(f"DAM_DIR / DAM_PY are set but DAM4SAM there is not complete ({d}, {py}); unset them to let "
                     "the setup install it in third_party/dam4sam")
    if d != dp.IN_REPO:
        if dam_imports_ok(d, py):
            return f"using the one next to this folder ({d})"
        say(f"      {d} does not work (its imports fail): installing in third_party/dam4sam instead")
    d = dp.IN_REPO
    py = dp.venv_python(d)
    stamp = os.path.join(d, ".venv", "smart-tracker-setup.json")
    done = []

    # code: DAM4SAM at the pinned commit, patched for the Mac's GPU
    head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() \
        if os.path.isdir(os.path.join(d, ".git")) else ""
    patched = head == DAM_COMMIT and ok(["git", "-C", d, "apply", "--reverse", "--check", DAM_PATCH])
    if not patched:
        if shutil.which("git") is None:
            raise Failed("git is missing: install Apple's command line tools (xcode-select --install)")
        if head != DAM_COMMIT:
            say(f"      fetching DAM4SAM {DAM_COMMIT[:7]} from {DAM_REPO}")
            os.makedirs(d, exist_ok=True)
            run(["git", "-C", d, "init", "-q"])
            if not ok(["git", "-C", d, "fetch", "-q", "--depth", "1", DAM_REPO, DAM_COMMIT]):
                run(["git", "-C", d, "fetch", "-q", DAM_REPO])  # a server that will not hand out one commit
            run(["git", "-C", d, "checkout", "-q", "-f", DAM_COMMIT])
        else:
            run(["git", "-C", d, "checkout", "-q", "-f", DAM_COMMIT])  # back to the clean commit, then the patch
        run(["git", "-C", d, "apply", DAM_PATCH])
        done.append("code")

    # its own Python environment
    fp = " ".join([fingerprint(DAM_REQS), *COREML, TIMM])
    if not py_ok(py_version(py)):
        if os.path.exists(os.path.join(d, ".venv")):
            shutil.rmtree(os.path.join(d, ".venv"))
        run([sys.executable, "-m", "venv", os.path.join(d, ".venv")])
    if not (read_stamp(stamp).get("packages") == fp and dam_imports_ok(d, py)):
        say("      DAM4SAM's packages (PyTorch, SAM 2's needs, the VOT toolkit) from PyPI; pip's output follows")
        run([py, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", "-r", DAM_REQS])
        run([py, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", "--no-deps", *COREML, TIMM])
        write_stamp(stamp, packages=fp)
        done.append("packages")

    # the SAM 2.1 tiny checkpoint
    ck = os.path.join(d, dp.CHECKPOINT)
    if not file_ok(ck, SAM_BYTES, SAM_SHA):
        if os.path.exists(ck):
            os.remove(ck)
        say(f"      downloading the SAM 2.1 tiny checkpoint, {mb(SAM_BYTES)}, from dl.fbaipublicfiles.com (Meta)")
        download(SAM_URL, ck, SAM_BYTES, SAM_SHA)
        done.append("checkpoint")

    if not dam_imports_ok(d, py):
        raise Failed(f"DAM4SAM is installed but does not import, or this Mac's GPU (MPS) is not available "
                     f"(run: cd {d} && .venv/bin/python -c 'import torch, sam2; print(torch.backends.mps.is_available())')")
    res = ("installed: " + ", ".join(done)) if done else "already there"
    if INTEL:
        res += "; GPU or CPU is decided at each start (a self-check of the GPU)"
    return res


def step_edgetam() -> str:
    """The light lock: EdgeTAM's code at the pinned commit, its checkpoint with it (DAM4SAM's Python runs it)."""
    d = EDGETAM_DIR
    head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() \
        if os.path.isdir(os.path.join(d, ".git")) else ""
    ck = os.path.join(d, EDGETAM_CKPT)
    if head == EDGETAM_COMMIT and file_ok(ck, EDGETAM_BYTES, EDGETAM_SHA):
        return "already there"
    if shutil.which("git") is None:
        raise Failed("git is missing: install Apple's command line tools (xcode-select --install)")
    say(f"      fetching EdgeTAM {EDGETAM_COMMIT[:7]} and its checkpoint ({mb(EDGETAM_BYTES)}) from {EDGETAM_REPO}")
    os.makedirs(d, exist_ok=True)
    run(["git", "-C", d, "init", "-q"])
    if not ok(["git", "-C", d, "fetch", "-q", "--depth", "1", EDGETAM_REPO, EDGETAM_COMMIT]):
        run(["git", "-C", d, "fetch", "-q", EDGETAM_REPO])  # a server that will not hand out one commit
    run(["git", "-C", d, "checkout", "-q", "-f", EDGETAM_COMMIT])
    if not file_ok(ck, EDGETAM_BYTES, EDGETAM_SHA):
        raise Failed(f"{ck} is not the expected file (size or checksum)")
    return "installed"


def step_coreml() -> str:
    """The Core ML files (models/coreml/): the detector; the light lock at its default frame size
    (smart_tracker/lockmodel.py sizes()); on Apple silicon the heavy lock's picture encoder."""
    dam_py = _dam_paths().dam_python()
    jobs = [(VPY, "detector", 0)] + ([(dam_py, "light", 512)] if INTEL else [(dam_py, "heavy", 512), (dam_py, "light", 768)])
    res = []
    for py, kind, size in jobs:
        r = subprocess.run([py, os.path.join(ROOT, "smart_tracker", "coreml_build.py"), "ensure", kind, str(size)],
                           cwd=ROOT, capture_output=True, text=True)
        res.append((r.stdout.strip().splitlines() or [f"{kind}: not available (see logs/coreml-build.log)"])[-1])
    return "; ".join(res)


def check_ffmpeg() -> str:
    return "found" if shutil.which("ffmpeg") else "not found (needed only for a capture-device input: brew install ffmpeg)"


# ---- the two entry points ------------------------------------------------------------------------------------------

def quick_check() -> bool:
    """Everything in place, judged from files only (fast, every start): the environment and its stamp, every module
    findable, the model files at their size, a complete DAM4SAM."""
    if sys.prefix != VENV and os.path.realpath(sys.prefix) != os.path.realpath(VENV):
        return False
    fp = fingerprint(os.path.join(ROOT, "pyproject.toml"), CONSTRAINTS)
    if read_stamp(STAMP).get("packages") != fp:
        return False
    if any(importlib.util.find_spec(m) is None for m in MODULES):
        return False
    if not all(file_ok(os.path.join(ROOT, n), size) for n, _, size, _ in MODELS) or not file_ok(CLIP_FILE, CLIP_BYTES):
        return False
    dp = _dam_paths()
    d = dp.dam_dir()
    return os.access(dp.dam_python(), os.X_OK) and os.path.isfile(os.path.join(d, dp.CHECKPOINT)) \
        and file_ok(os.path.join(EDGETAM_DIR, EDGETAM_CKPT), EDGETAM_BYTES)


def main() -> int:
    if "--check" in sys.argv[1:]:
        return 0 if quick_check() else 1
    if platform.system() != "Darwin":
        say("Smart Tracker's installer is for macOS only.")
        return 1
    if not py_ok(sys.version_info[:2]):
        say(f"Smart Tracker needs Python {TESTED_PY[0]}.{TESTED_PY[1]} (this is {platform.python_version()}): run "
            "./smart-tracker setup, which finds or fetches it.")
        return 1
    t_all = time.time()
    say(f"Smart Tracker setup in {ROOT}")
    if INTEL:
        say("  Intel Mac: PyTorch 2.2.2 (the last for Intel Macs) and the versions in install/constraints-intel.txt; "
            "DAM4SAM with install/dam4sam-intel.patch.")
    elif platform.machine() != "arm64":
        say("  Note: this is not an Apple silicon Mac. Smart Tracker was only tested on Apple silicon; the lock runs on "
            "its GPU.")
    steps = [
        ("Python environment (.venv)", step_env),
        ("Python packages", step_packages),
        *[(f"model {n}", (lambda a=(n, u, s, h): step_model(*a))) for n, u, s, h in MODELS],
        ("YOLO-World's text encoder (CLIP ViT-B/32)", step_clip),
        ("DAM4SAM, the heavy lock (code, its own Python packages, SAM 2.1 checkpoint)", step_dam),
        ("EdgeTAM, the light lock (code, its checkpoint)", step_edgetam),
        ("Core ML files of the models (built on this Mac)", step_coreml),
    ]
    for i, (what, fn) in enumerate(steps, 1):
        say(f"[{i}/{len(steps)}] {what} ...")
        t = time.time()
        try:
            res = fn()
        except (Failed, OSError, subprocess.SubprocessError) as e:
            say(f"[{i}/{len(steps)}] FAILED: {what}: {e}")
            say("Setup stopped. Fix the problem above, then run ./smart-tracker setup again: it continues where it "
                "stopped.")
            return 1
        say(f"[{i}/{len(steps)}] {what}: {res} ({time.time() - t:.0f} s)")
    say(f"ffmpeg: {check_ffmpeg()}")
    say(f"Setup complete in {time.time() - t_all:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
