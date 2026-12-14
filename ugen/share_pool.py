"""CPU process pool for the object guarantee, used to rank best-of-N candidates by their real guarantee share
(the cells the guarantee changes after cleanup, repair, objects and sealing), not by a proxy such as tube violations.
Workers import only numpy/scipy/networkx code (no torch). Each task: (raw grid, waypoints, object table, D, cleanup kwargs)."""
import multiprocessing as mp
from .guarantee_v2 import guarantee_v2
from .cleanup import make_cleanup

_CF = {}


def _cfn(ck):
    key = None if ck is None else tuple(sorted(ck.items()))
    if key not in _CF: _CF[key] = None if ck is None else make_cleanup(**ck)
    return _CF[key]


def full(args):
    raw, wps, T, D, ck, *budget = args
    if len(budget) > 1:
        raise ValueError("Expected at most one dead-space join budget")
    return guarantee_v2(raw, wps, T, D, cleanup_fn=_cfn(ck),
                        join_attempts=budget[0] if budget else None)


def share(args):
    return float(full(args)[2]["guarantee_share"])


def make_pool(n):
    """Spawn-safe on Windows: hide the calling script from the children so they do not re-run its top-level code."""
    import __main__
    f = __main__.__dict__.pop("__file__", None); spec = getattr(__main__, "__spec__", None); __main__.__spec__ = None
    try:
        return mp.get_context("spawn").Pool(n)
    finally:
        if f is not None: __main__.__file__ = f
        __main__.__spec__ = spec


def lock_stats(args):
    """(decoded grid, real waypoints, real object table, D): guarantee without cleanup on the real route, plus the
    realism stats of the decoded grid. Returns (share, playable_before, checker_ok, level_stats dict)."""
    from .metrics import level_stats
    raw, wps, T, D = args
    g, o, rec, walk = guarantee_v2(raw, wps, T, D)
    return float(rec["guarantee_share"]), bool(rec["playable_before"]), bool(rec["checker_ok"]), level_stats(raw, rec["start"])
