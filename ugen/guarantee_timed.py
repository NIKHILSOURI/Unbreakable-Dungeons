"""Timed copy of the guarantee for E15: the source of guarantee_v2.py with stage timers inserted before marker lines,
built at import time, so guarantee_v2.py itself stays unchanged (any change there forces every guarantee rerun).
`guarantee_timed(...)` returns (grid, objects, record, walk, {stage: seconds}). tests/test_guarantee_timed.py checks
that the output equals guarantee_v2's output exactly.
Stages: route (rebuild, separate, playable-before BFS), cleanup, repair, lock, objects (keys, doors, hazards, chests),
seal, door_drop, chest_recheck, dead_space, hazard_drop, witness (shortest walk, door re-check), checker, record."""
import os, time

MARKS = [  # (marker line as in guarantee_v2.py, stage that starts there)
    ("    W_raw = World(raw, o_in); par, hit", "route"),
    ("    base = raw if cleanup_fn is None", "cleanup"),
    ("        if overlaps_v2(path) and attempt == 0:", "repair"),
    ("        g = lock(base, path); route = set(path)", "lock"),
    ("        o = Objects(); o.keys, o.doors, moved", "objects"),
    ("        nec_before = [door_necessary", "seal"),
    ("        while o.doors:", "door_drop"),
    ("        for _ in range(4):", "chest_recheck"),
    ("        g, dead_joined, dead_filled = fix_dead_space", "dead_space"),
    ("        o_nh = o.copy(); o_nh.hazards = []", "hazard_drop"),
    ("        walk = shortest_path(g, o, s, t)\n", "witness"),
    ("        g2, rp = repair(base, s, t, D)                          # fall back", "repair"),
    ("    ok, why = (False, \"no walk\")", "checker"),
    ("    nopen = max(1, int((g == AIR).sum()))", "record"),
    ("    return g, o, rec, walk", None),
]
_TM = {"cur": None, "t": 0.0, "acc": {}}


def _T(stage):
    now = time.perf_counter()
    if _TM["cur"]: _TM["acc"][_TM["cur"]] = _TM["acc"].get(_TM["cur"], 0.0) + now - _TM["t"]
    _TM["cur"], _TM["t"] = stage, now


_src = open(os.path.join(os.path.dirname(__file__), "guarantee_v2.py"), encoding="utf-8").read()
_src = _src.replace("    t0 = time.perf_counter(); rec = {}", "    t0 = time.perf_counter(); rec = {}; _TM['acc'] = {}; _T('route')", 1)
for _m, _s in MARKS:
    assert _src.count(_m) == 1, f"marker not unique in guarantee_v2.py: {_m!r}"
    _ind = _m[:len(_m) - len(_m.lstrip())]
    _src = _src.replace(_m, f"{_ind}_T({_s!r})\n{_m}")
exec(compile(_src, __file__.replace(".py", "_src.py"), "exec"), globals())


def guarantee_timed(raw, wps, T_obj, D=32, cleanup_fn=None):
    g, o, rec, walk = guarantee_v2(raw, wps, T_obj, D, cleanup_fn)   # the exec'd copy with timers
    return g, o, rec, walk, dict(_TM["acc"])


def full_timed(args):
    """Pool task, as share_pool.full: (raw, wps, T, D, cleanup kwargs)."""
    from .share_pool import _cfn
    raw, wps, T, D, ck = args
    return guarantee_timed(raw, wps, T, D, cleanup_fn=_cfn(ck))
