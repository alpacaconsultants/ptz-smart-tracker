# Head drivers installed on this machine

Put a head driver file here: a copy of `examples/head_plugins/template.py` filled in for your
pan/tilt head. The file name is the head's key: `./smart-tracker --head <key>` chooses it and
smart-tracker.json remembers it (`"head": "<key>"`, and what the driver wants to keep under
`"heads"`). Everything in this folder is gitignored except this README and the drivers that ship
with Smart Tracker. The simulated head (`sim`) is built in. Check a driver, without moving the
head, with `.venv/bin/python -m smart_tracker.heads <key>`.

The contract is in `examples/head_plugins/template.py`: Smart Tracker asks a head only for speeds in deg/s
(`drive`), turns by an amount (`move_by`, which returns what the head says it did), where it is (`where_now`,
`last_reported`, `wait_rest`), its `limits` and its `fault`. Whatever a head needs to make that happen stays in
its driver; `smart_tracker/head_kit.py` has helpers to compose (speed steps, an estimate for a head silent while it
moves, a timed move and a closed-loop move).
