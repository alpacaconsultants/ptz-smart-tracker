"""Which lock model runs and at what frame size: settings.json lockModel and lockPictureSize (smart_tracker/stick.py),
read when the lock's worker starts. Turned into the environment of the worker (smart_tracker/dam_worker.py). Until
settings.json has a lockModel (chosen() is false) the worker does not start: the page asks at the first start (or
./smart-tracker lock-model), Engine.a_lock_model writes the answer and starts the worker with it; a change later
reloads the worker (lock_dam_live.use_model).

  heavy  DAM4SAM on SAM 2.1 tiny at 512: best with obstructions, uses more of the Mac.
  light  EdgeTAM at 768, or 512; on an Intel Mac at 512: easier on the Mac, best in clear conditions.

sizes() and rates() are what can be chosen (the page's Advanced options); sizes of different models can't be compared.

On Apple silicon the heavy lock's picture encoder and the light lock run on Core ML on the Neural Engine, the rest of
the heavy one on the GPU. On an Intel Mac the light lock runs on Core ML on its graphics card, the heavy one in PyTorch
on it. The environment wins over settings.json, for tests and comparisons only: LOCK_MODEL=dam4sam|edgetam,
EDGETAM_IMG=N, DAM_COREML=0 / EDGETAM_COREML=0 (the plain way, PyTorch).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .dam_paths import intel
from .stick import SETTINGS_PATH, load_settings

MODELS = {"heavy": "dam4sam", "light": "edgetam"}


def sizes(model: str) -> tuple[int, ...]:
    """The frame sizes a model can run at on this Mac, its default first."""
    return (768, 512) if model == "light" and not intel() else (512,)


def rates() -> tuple[int, ...]:
    """Pictures per second (settings.json maxPictureRate) as the page offers them on this Mac, the default first. Not
    15 on an Intel Mac: there the light lock lost the rider in clear conditions in one of two runs (2026-12-16)."""
    return (30,) if intel() else (30, 15)


def recommended() -> str:
    """The model for this machine: heavy on Apple silicon, light on an Intel Mac (DEFAULT_SETTINGS lockModel)."""
    return "light" if intel() else "heavy"


def chosen() -> bool:
    """settings.json itself has a lockModel (the file, not the defaults), or LOCK_MODEL is set (tests)."""
    if os.environ.get("LOCK_MODEL"):
        return True
    try:
        data = json.loads(Path(SETTINGS_PATH).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "lockModel" in data


def settings_choice(settings: dict | None = None) -> tuple[str, int, list[str]]:
    """-> (model "heavy" | "light", its frame size, notes for the log)."""
    st = settings if settings is not None else load_settings(SETTINGS_PATH)
    notes = []
    model = st["lockModel"]
    if model not in MODELS:
        notes.append(f"settings.json lockModel {model!r} is not heavy or light: the heavy lock runs")
        model = "heavy"
    offered = sizes(model)
    size = st["lockPictureSize"] or offered[0]
    if size not in offered:
        notes.append(f"settings.json lockPictureSize {size} is not a frame size of the {model} lock on this Mac "
                     f"({' or '.join(map(str, offered))}): {offered[0]} is used")
        size = offered[0]
    return model, size, notes


def worker_env() -> tuple[dict, str, list[str]]:
    """-> (environment for the lock's worker, a short description for the log, notes)."""
    model, size, notes = settings_choice()
    env = {"LOCK_MODEL": os.environ.get("LOCK_MODEL") or MODELS[model]}
    if env["LOCK_MODEL"] == MODELS["light"]:
        size = os.environ.get("EDGETAM_IMG") or (size if model == "light" else sizes("light")[0])
        env["EDGETAM_IMG"] = str(size)
        env["EDGETAM_COREML"] = os.environ.get("EDGETAM_COREML") or "1"
        return env, f"light lock (EdgeTAM, {size} px)", notes
    env["DAM_COREML"] = os.environ.get("DAM_COREML") or ("0" if intel() else "1")
    return env, "heavy lock (DAM4SAM, SAM 2.1 tiny)", notes


def coreml_pending(env: dict) -> bool:
    """The worker will build a Core ML file before it is ready (a longer first warm-up)."""
    from . import coreml_build
    if env.get("EDGETAM_COREML") == "1":
        return not os.path.isdir(coreml_build.path("light", int(env["EDGETAM_IMG"])))
    if env.get("DAM_COREML") == "1":
        return not os.path.isdir(coreml_build.path("heavy", int(os.environ.get("DAM_IMG", "512"))))
    return False
