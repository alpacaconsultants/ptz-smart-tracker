# Zoom plugins installed on this machine

Put a zoom plugin file here: a copy of `examples/zoom_plugins/template.py` filled in for your
camera. Everything in this folder except this README is gitignored: it
holds only what is installed on this machine. The phone's own zoom is not installed here; it is
used automatically with the Phone input. Check a plugin with `.venv/bin/python -m smart_tracker.zoom
<name>`. See "Zoom plugins" in the main `README.md`.

A plugin may also declare what speeds its zoom runs at (`speeds`, `shortest_move`; for sticky zoom, an
experiment: `smart_tracker/stickyzoom.py`). The rules are in `examples/zoom_plugins/template.py`. A plugin that
declares nothing is treated as a smooth zoom (any speed), so every plugin keeps working as it is.
