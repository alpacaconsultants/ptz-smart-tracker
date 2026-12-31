"""Heads: the head driver loader + the check command (the same shape as the zoom loader, smart_tracker/zoom.py).

A head driver is one Python file with a `class Head(HeadDriver)` (smart_tracker/head.py). The contract and
its rules are written in one place: examples/head_plugins/template.py. Installed drivers live in
`smart_tracker/head_plugins/` (moved with SMART_TRACKER_HEADS, for tests). The key is the file name without
`.py`; smart-tracker.json names the head by it ("head": "edelkrone") and keeps what the driver wants
to remember under "heads": {"<key>": {...}}.

Built in (no file): `sim`, the simulated head (smart_tracker/sim.py SimHead). The drivers that ship with Smart
Tracker are in smart_tracker/head_plugins/ next to the README there.

Check a driver on its own: python -m smart_tracker.heads <name or path>. It opens the head, waits until it says where
it is at rest, prints what the driver says about itself (its limits, its room, its fault) and closes it again.
It never moves the head.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .head import HeadDriver, HeadNotFound

HEAD_DIR = Path(__file__).resolve().parent / "head_plugins"
BUILTIN = ("sim",)
DEFAULT = "edelkrone"  # the head when smart-tracker.json and --head name none
# what a driver must write (smart_tracker/head.py HeadDriver's abstract members)
REQUIRED = ("limits", "joystick", "drive", "move_by", "stop", "where_now", "last_reported", "wait_rest", "air_rate")


@dataclass
class HeadInfo:
    key: str          # file stem (or a built-in name): what smart-tracker.json stores ("head": key)
    path: Path | None  # None for a built-in
    cls: type | None  # the Head class, None if it failed to load
    error: str | None = None


def head_dir() -> Path:
    return Path(os.environ.get("SMART_TRACKER_HEADS") or HEAD_DIR)


def _builtin(key: str) -> HeadInfo:
    if key == "sim":
        from .sim import SimHead
        return HeadInfo(key, None, SimHead)
    raise KeyError(key)


def load(path: Path) -> HeadInfo:
    """One driver file, loaded. A broken one comes back with cls None and the error."""
    key = path.stem
    modname = f"head_plugin_{key}"
    try:
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[modname] = mod  # before it runs: @dataclass (and others) look the module up there
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(modname, None)
            raise
        cls = getattr(mod, "Head", None)
        if cls is None:
            return HeadInfo(key, path, None, "no class Head in the file")
        if not (isinstance(cls, type) and issubclass(cls, HeadDriver)):
            return HeadInfo(key, path, None, "class Head is not a HeadDriver (smart_tracker/head.py)")
        missing = [m for m in REQUIRED if m in getattr(cls, "__abstractmethods__", ())]
        if missing:
            return HeadInfo(key, path, None, f"class Head has no {', '.join(missing)}")
        return HeadInfo(key, path, cls)
    except Exception as e:  # noqa: BLE001 - a broken driver file must not take the program down
        return HeadInfo(key, path, None, f"{type(e).__name__}: {e}")


def list_heads(folder: Path | None = None) -> list[HeadInfo]:
    """The built-ins, then every *.py in the drivers folder (not README, not _private files), loaded."""
    out = [_builtin(k) for k in BUILTIN]
    d = folder or head_dir()
    if d.is_dir():
        for p in sorted(d.glob("*.py")):
            if not p.name.startswith(("_", ".")):
                out.append(load(p))
    return out


def migrate_legacy(data: dict) -> None:
    """An older smart-tracker.json: every installed driver that knows an older way of saving its settings (a
    module-level legacy_config(data) in its file) moves them where they belong now."""
    for info in list_heads():
        mod = sys.modules.get(info.cls.__module__) if info.cls is not None else None
        fn = getattr(mod, "legacy_config", None)
        if callable(fn):
            try:
                fn(data)
            except Exception:  # noqa: BLE001 - an old file must not take the program down
                pass


def find(target: str, folder: Path | None = None) -> HeadInfo:
    """A key or a path -> the driver, loaded (cls None + error when it can't be)."""
    if target.endswith(".py") or os.path.sep in target:
        p = Path(target).expanduser()
        if not p.is_file():
            p = _renamed_package_path(p)
        if not p.is_file():
            return HeadInfo(p.stem, p, None, f"no file {p}")
        return load(p)
    if target in BUILTIN:
        return _builtin(target)
    p = (folder or head_dir()) / f"{target}.py"
    if not p.is_file():
        return HeadInfo(target, p, None, f"the {target} head driver is not installed: no {_short(p)}")
    return load(p)


def _renamed_package_path(p: Path) -> Path:
    """The old name: a driver path saved in smart-tracker.json ("head", from --head PATH) before the package
    folder spike/ was renamed smart_tracker/ (2026-12-12) -> the same file in smart_tracker/head_plugins/, when
    that file is there. Anything else comes back unchanged."""
    if len(p.parts) >= 3 and p.parts[-3:-1] == ("spike", "head_plugins"):
        q = p.parent.parent.parent / "smart_tracker" / "head_plugins" / p.name
        if q.is_file():
            return q
    return p


def _short(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(p)


def open_head(target: str, saved: dict | None = None, log=print) -> HeadDriver:
    """Load, construct and open() a head. Raises HeadNotFound (where, why) when it can't."""
    info = find(target)
    if info.cls is None:
        raise HeadNotFound("this Mac", info.error or "it doesn't load")
    head = info.cls(saved, log=log)
    head.open()
    return head


def check(target: str, wait_s: float = 4.0) -> bool:
    info = find(target)
    print(f"Head driver: {info.key}  ({info.path or 'built in'})")
    if info.cls is None:
        print(f"FAIL  it doesn't load: {info.error}")
        return False
    head = info.cls(None, log=lambda m: print(f"      log: {m}"))
    try:
        head.open()
    except HeadNotFound as e:
        print(f"FAIL  open: {head.label} not found on {e.where} ({e.why})")
        return False
    try:
        print(f"Opened: {head.describe()}")
        pose = head.wait_rest(wait_s)
        good = pose is not None
        print(f"OK    at rest: pan {pose.pan:.2f}, tilt {pose.tilt:.2f} deg" if good
              else f"FAIL  it did not say where it is at rest within {wait_s:.0f} s")
        w = head.where_now()
        print(f"      where_now: {'measured (it reports its angle while it moves)' if w and w.measured else 'worked out by the driver while it moves (it reports at rest only)' if w else 'unknown'}")
        lim = head.limits
        print(f"      limits: speeds pan {lim.min_dps[0]:g}..{lim.max_dps[0]:g} deg/s, tilt {lim.min_dps[1]:g}..{lim.max_dps[1]:g} "
              f"deg/s; tilt travel {lim.tilt_range}; level tilt {lim.level_tilt}; picture delay {lim.picture_delay_s} s; "
              f"largest step in one move {lim.max_step}")
        print(f"      room: {head.room()}; fault: {head.fault}")
        print(f"      remember: {head.remember()}")
        print(f"      status: {head.status()}")
        print("All as expected." if good else "Not as expected: see FAIL above.")
        return good
    finally:
        head.close()


def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m smart_tracker.heads",
                                 description="Check a head driver: open, pose, what it says about itself, close. "
                                             "Never moves the head.")
    ap.add_argument("head", help="an installed driver's name (file name without .py), a path to a .py file, or 'sim'")
    ap.add_argument("--wait", type=float, default=4.0, metavar="S", help="how long to wait for a pose (s)")
    a = ap.parse_args()
    ok = check(a.head, a.wait)
    sys.stdout.flush()
    os._exit(0 if ok else 1)


if __name__ == "__main__":
    _main()
