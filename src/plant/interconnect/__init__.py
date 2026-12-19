"""Interconnection screens: IEEE 1547, FERC fast-track, Rule 21, SCR.

Not implemented. Phase 5 of ``docs/ROADMAP.md``.

The output is a screen-by-screen pass/fail with the margin on each, because
"fails screen 2 by 3%" is a different project from "fails by 60%". The
short-circuit screen is the one that most needs the equipment detail: an
inverter-based resource is current-limited, which changes the fault
contribution calculation fundamentally relative to a synchronous machine.
"""
