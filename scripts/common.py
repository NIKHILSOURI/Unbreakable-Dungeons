"""Shared helpers for experiment scripts: run directories, logging, data caches, generation + guarantee loop."""
import os, sys, json, time, subprocess, datetime
import numpy as np, torch, yaml
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from ugen.generator import sample_v1
from ugen.route import waypoints
from ugen.validator import shortest_path


def git_hash():
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).decode().strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "uncommitted"


class Run:
    def __init__(self, exp, cfg):
        self.id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = os.path.join(ROOT, "results", exp, self.id); os.makedirs(self.dir, exist_ok=True)
        self.t0 = time.time(); self.cfg = cfg; self.metrics = {}
        yaml.safe_dump(cfg, open(os.path.join(self.dir, "config.yaml"), "w"))
        self.logf = open(os.path.join(self.dir, "log.txt"), "a")

    def log(self, *a):
        s = f"[{time.time() - self.t0:7.0f}s] " + " ".join(str(x) for x in a); print(s, flush=True); self.logf.write(s + "\n"); self.logf.flush()

    def save(self):
        m = dict(self.metrics, run_id=self.id, git=git_hash(), wall_s=time.time() - self.t0,
                 torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
        json.dump(m, open(os.path.join(self.dir, "metrics.json"), "w"), indent=1, default=float)

    def path(self, name):
        return os.path.join(self.dir, name)


def v1_data(name, n, seed):
    """Cached v1 levels: grids (n,32,32,32) int8, starts, goals, route waypoints."""
    f = os.path.join(ROOT, "data", f"v1_{name}_{n}_{seed}.npz")
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True); return d["G"], d["S"], d["T"], list(d["W"])
    lv = sample_v1(n, seed)
    G = np.stack([g for g, _, _ in lv]); S = np.array([s for _, s, _ in lv]); T = np.array([t for _, _, t in lv])
    W = [waypoints(shortest_path(g, s, t)) for g, s, t in lv]
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez_compressed(f, G=G, S=S, T=T, W=np.array(W, dtype=object)); return G, S, T, W
