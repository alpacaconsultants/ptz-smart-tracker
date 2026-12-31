"""Tests only: run a module (a suite, or the program a suite starts) with scratch settings and a scratch saved file,
never the folder's settings.json or smart-tracker.json.

    .venv/bin/python -m smart_tracker.testrun MODULE [ARGS ...]     (e.g. smart_tracker.engine --port 9451)

SMART_TRACKER_TEST_SETTINGS names the settings file to use in place of settings.json (missing = the defaults,
smart_tracker/stick.py DEFAULT_SETTINGS); unset, a new empty scratch folder holds it. SMART_TRACKER_CONFIG (the saved
file) is set to the same folder unless the caller set it. Both are put in the environment, so a program a suite
starts through this module uses the same files. Nothing in the product reads these names: the settings path is
swapped here, before the module runs (every module reads smart_tracker.stick.SETTINGS_PATH when it is imported or
used).
"""

from __future__ import annotations

import os
import runpy
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_ENV = "SMART_TRACKER_TEST_SETTINGS"


def env_for(scratch: Path, base: dict | None = None) -> dict:
    """An environment whose programs, run through this module, use scratch/settings.json and scratch/smart-tracker.json."""
    e = dict(os.environ if base is None else base)
    e[SETTINGS_ENV] = str(scratch / "settings.json")
    e.setdefault("SMART_TRACKER_CONFIG", str(scratch / "smart-tracker.json"))
    return e


def command(module: str, *args: str) -> list[str]:
    """The command line that runs `module` through this module with this folder's Python."""
    return [str(ROOT / ".venv" / "bin" / "python"), "-m", "smart_tracker.testrun", module, *args]


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python -m smart_tracker.testrun MODULE [ARGS ...]")
    if not os.environ.get(SETTINGS_ENV):
        os.environ.update(env_for(Path(tempfile.mkdtemp(prefix="smart-tracker-test-"))))
    os.environ.setdefault("SMART_TRACKER_CONFIG", str(Path(os.environ[SETTINGS_ENV]).parent / "smart-tracker.json"))
    if str(ROOT) not in sys.path:  # this folder's code, whatever the working folder
        sys.path.insert(0, str(ROOT))
    from smart_tracker import stick
    stick.SETTINGS_PATH = Path(os.environ[SETTINGS_ENV])
    module = sys.argv[1]
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
