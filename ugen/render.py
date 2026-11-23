"""Matplotlib voxel renders: floor surfaces only (the block under each walkable cell), stairs orange,
start green, goal red, optional witness walk. Spec colours; view (30, -52)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .voxels import AIR, STAIR
from .validator import walkable

COL = dict(floor="#CBD5E1", stairs="#F28C28", start="#16A34A", goal="#DC2626", walk="#2563EB",
           key="#EAB308", door="#7C3AED", chest="#92400E", fire="#EF4444", poison="#22C55E")


def floor_mask(g):
    D = g.shape[0]; m = np.zeros(g.shape, bool)
    for z, y, x in zip(*np.nonzero(g == AIR)):
        if walkable(g, z, y, x): m[z - 1, y, x] = True
    return m


def render(g, s=None, t=None, path=None, ax=None, title=None, obj=None):
    own = ax is None
    if own:
        fig = plt.figure(figsize=(5, 5)); ax = fig.add_subplot(projection="3d")
    m = floor_mask(g); colors = np.empty(g.shape, object); colors[m] = COL["floor"]
    st = m & (g == STAIR); colors[st] = COL["stairs"]
    if obj is not None:
        D = g.shape[0]
        for z, y, x, sz, typ in obj.hazards:                      # colour the floor tiles under the zone
            for dy in range(sz):
                for dx in range(sz):
                    if 0 <= y + dy < D and 0 <= x + dx < D and m[z - 1, y + dy, x + dx]:
                        colors[z - 1, y + dy, x + dx] = COL["fire"] if typ == 0 else COL["poison"]
        for cells, c in ((obj.keys, "key"), (obj.chests, "chest")):
            for (z, y, x) in cells: m[z, y, x] = True; colors[z, y, x] = COL[c]
        for (z, y, x) in obj.doors:
            m[z, y, x] = m[z + 1, y, x] = True; colors[z, y, x] = colors[z + 1, y, x] = COL["door"]
    for p, c in ((s, "start"), (t, "goal")):
        if p is not None and 0 < p[0]:
            m[p[0] - 1, p[1], p[2]] = True; colors[p[0] - 1, p[1], p[2]] = COL[c]
    # matplotlib voxels index (x, y, z): transpose
    ax.voxels(m.transpose(2, 1, 0), facecolors=colors.transpose(2, 1, 0), edgecolor="#64748B", linewidth=0.15)
    if path:
        P = np.array(path); ax.plot(P[:, 2] + 0.5, P[:, 1] + 0.5, P[:, 0] + 0.3, color=COL["walk"], lw=1.2)
    ax.view_init(30, -52); ax.set_axis_off(); D = g.shape[0]
    ax.set_xlim(0, D); ax.set_ylim(0, D); ax.set_zlim(0, D); ax.set_box_aspect((1, 1, 0.8))
    if title: ax.set_title(title, fontsize=8)
    if own:
        return fig


def grid(levels, out, cols=4, titles=None, dpi=150):
    """levels: list of (grid, start, goal, path or None[, objects])."""
    rows = (len(levels) + cols - 1) // cols
    fig = plt.figure(figsize=(4 * cols, 4 * rows))
    for i, lv in enumerate(levels):
        g, s, t, p = lv[:4]; obj = lv[4] if len(lv) > 4 else None
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        render(g, s, t, p, ax=ax, title=titles[i] if titles else None, obj=obj)
    plt.subplots_adjust(wspace=0, hspace=0.05); fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white"); plt.close(fig)
