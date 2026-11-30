"""E15 timing protocol: every stage timed separately, for each version (TT, PCA, later each environment).
Rows per version: GPU N=1; GPU best of 16 by real share (12 CPU workers); GPU batch of 500 (tokens only); CPU (2 torch
threads) N=1 and best of 16 (same 12-worker pool for the guarantee). Optional endless-chunk row (chunk model, best of 16,
prefix FACE/DEPTH/entrance, stitch). Stages: tokens, decode, each guarantee step (ugen/guarantee_timed.py: route,
cleanup, repair, lock, objects, seal, door_drop, chest_recheck, dead_space, hazard_drop, witness, checker, record),
total. Protocol: warm-up and CUDA graphs captured before timing; `repeats` x `n_levels` per row, median and p95 over all
levels plus the median of each repeat; nvidia-smi temperature and clock before and after each row; each row starts only
below `start_below_C` (waits up to `max_wait_min`, then starts and records the temperature). Also: basis size, peak GPU
memory per row, process memory (RSS). For best of 16 the guarantee steps are per candidate (inside the workers) and
`guarantee_pool` is the wall time of the pool.
python -u e15_timing.py ../configs/e15_timing.yaml"""
import sys, os, time, json, subprocess
import numpy as np, torch, yaml, psutil
from common import Run, ROOT
from ugen.qtt import TTBasis, PCABasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2, FACE, DEPTH0
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen.route import waypoints
from ugen.cleanup import make_cleanup
from ugen.guarantee_timed import guarantee_timed, full_timed
from ugen import share_pool

D = 32; CK = dict(specks=True, debris=True, prune=True, connect=True); KEEP = 128


def route_wps(walk, T):
    sp = {tuple(int(v) for v in T[j, 1:4]) for j in range(4) if T[j, 0] == 1}
    wp = set(waypoints(walk)); return [tuple(int(v) for v in c) for c in walk if tuple(c) in wp or tuple(c) in sp]


def gpu_state():
    q = "temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu"
    v = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
    return dict(zip(("temp_C", "sm_MHz", "mem_MHz", "power_W", "util"), [float(x) for x in v]))


def stats(lists):
    """lists: [repeat][level] seconds -> median, p95 (ms) over all levels and per-repeat medians."""
    lists = [x for x in lists if len(x)]; a = np.concatenate([np.asarray(x, float) for x in lists]) * 1000
    return dict(median_ms=round(float(np.median(a)), 2), p95_ms=round(float(np.percentile(a, 95)), 2),
                repeat_medians_ms=[round(float(np.median(np.asarray(x) * 1000)), 2) for x in lists], n=int(len(a)))


class Version:
    def __init__(self, v, dev):
        self.name, self.dev = v["name"], dev
        tr = dict(np.load(os.path.join(ROOT, "data", f"{v.get('data', 'v2')}_train.npz"), allow_pickle=True))
        G, W, O = tr["G"], tr["WALK"], tr["OBJ"]
        kidx = [i for i in range(len(G)) if len(route_wps([tuple(int(c) for c in w) for w in W[i]], O[i])) <= 32]
        if v.get("tokenizer") == "pca": self.basis = PCABasis(torch.load(os.path.join(ROOT, v["pca_basis"])).to(dev), D)
        else: self.basis = TTBasis.load(os.path.join(ROOT, v.get("basis", "data/basis_v2_R512_M512.pt")), device=dev)
        self.M = v.get("M", self.basis.M); self.fmt = SeqV2(NW=32, M=self.M)
        self.qz = Quantizer(self.basis.encode(G)[kidx][:, :self.M], self.M)       # same rule as training (setup, not timed)
        self.sd = torch.load(os.path.join(ROOT, v["model"]), map_location="cpu")
        self.model = self.make_model(dev)

    def make_model(self, dev):
        m = LevelTransformer(self.fmt.V, self.fmt.L, **SIZES["M"]).to(dev); m.load_state_dict(self.sd); return m.eval()

    def to(self, dev):                                     # CPU copy for the CPU rows
        c = Version.__new__(Version); c.__dict__.update(self.__dict__); c.dev = dev; c.model = self.make_model(dev)
        c.basis = PCABasis(self.basis.L().to(dev), D) if isinstance(self.basis, PCABasis) else TTBasis([x.to(dev) for x in self.basis.cores], D)
        return c

    def decode(self, seq):
        c = self.qz.dq_t(seq[:, self.fmt.det_start:self.fmt.det_start + self.M] - self.fmt.OFF).clone(); c[:, KEEP:] = 0.0
        return self.basis.decode_t(c, self.M)


if __name__ == "__main__":
    cfg = yaml.safe_load(open(sys.argv[1])); run = Run(cfg["exp"], cfg); dev = "cuda"
    NL, REP, CNL, CREP = cfg["n_levels"], cfg["repeats"], cfg["cpu_levels"], cfg["cpu_repeats"]
    proc = psutil.Process(); sync = torch.cuda.synchronize; cf = make_cleanup(**CK); out = {}
    pool = share_pool.make_pool(cfg.get("cpu_workers", 12)); pool.map(full_timed, [])       # workers up before timing

    def begin(row):
        t0 = time.time()
        while gpu_state()["temp_C"] >= cfg["start_below_C"] and time.time() - t0 < 60 * cfg["max_wait_min"]: time.sleep(30)
        torch.cuda.reset_peak_memory_stats(); s = gpu_state(); run.log(row, "start", s); return dict(gpu_before=s, waited_s=round(time.time() - t0))

    def end(row, r):
        r.update(gpu_after=gpu_state(), peak_gpu_MB=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1), rss_MB=round(proc.memory_info().rss / 2 ** 20, 1))
        out[row] = r; run.metrics["rows"] = out; run.save(); run.log(row, json.dumps({k: (v["median_ms"] if isinstance(v, dict) and "median_ms" in v else v) for k, v in r.items() if k not in ("gpu_before", "gpu_after")}))

    def level_rows(V, N, nl, rep, cpu):
        """One row: N candidates per level; N=1 runs the guarantee in process, N>1 on the pool (best real share)."""
        sync_ = (lambda: None) if cpu else sync
        fs = FullGraphSampler(V.model, V.fmt, N); gen = torch.Generator(device=V.dev); gen.manual_seed(7)
        smp = (lambda: fs.sample_eager(T=1.0, generator=gen, share_route=True, stop=V.fmt.det_start + KEEP)) if cpu else \
              (lambda: fs.sample(T=1.0, generator=gen, share_route=True, stop=V.fmt.det_start + KEEP))
        for _ in range(3): smp()                                                    # warm-up + graph capture
        T_ = {k: [] for k in ("tokens", "decode", "guarantee", "total")}; ST = {}; ok = n = 0
        for _r in range(rep):
            cur = {k: [] for k in T_}; st = {}
            while len(cur["total"]) < nl:
                sync_(); t0 = time.perf_counter(); seq = smp(); sync_(); t1 = time.perf_counter()
                p = V.fmt.parse(seq[0].tolist()); wps, T = p["wps"], p["obj"]
                if len(wps) < 2: continue
                gn = V.decode(seq).cpu().numpy(); t2 = time.perf_counter()
                if N == 1: res = [guarantee_timed(gn[0], wps, T, D, cleanup_fn=cf)]
                else: res = pool.map(full_timed, [(x, wps, T, D, CK) for x in gn])
                b = min(res, key=lambda q: q[2]["guarantee_share"]); t3 = time.perf_counter()
                for o in res:
                    for k, v in o[4].items(): st.setdefault(k, []).append(v)
                ok += int(b[2]["checker_ok"] and b[2]["playable_final"]); n += 1
                for k, v in zip(T_, (t1 - t0, t2 - t1, t3 - t2, t3 - t0)): cur[k].append(v)
            for k in T_: T_[k].append(cur[k])
            for k, v in st.items(): ST.setdefault(k, []).append(v)
        del fs
        if not cpu: torch.cuda.empty_cache()
        r = {k: stats(v) for k, v in T_.items()}
        if N > 1: r["guarantee_pool"] = r.pop("guarantee")
        r["guarantee_steps_per_candidate"] = {k: stats(v) for k, v in ST.items()}; r["checker_ok"] = ok / n; return r

    for v in cfg["versions"]:
        V = Version(v, dev); nm = V.name
        run.metrics[f"{nm}_basis"] = dict(numbers=V.basis.numbers(), MB_fp32=round(V.basis.numbers() * 4 / 2 ** 20, 2), columns=V.M, keep=KEEP); run.save()
        for N in (1, 16):
            r = begin(f"{nm}_gpu_N{N}"); r.update(level_rows(V, N, NL, REP, False)); end(f"{nm}_gpu_N{N}", r)
        r = begin(f"{nm}_gpu_batch500"); B = 500; fs = FullGraphSampler(V.model, V.fmt, B); gen = torch.Generator(device=dev); gen.manual_seed(8)
        fs.sample(T=1.0, generator=gen, stop=V.fmt.det_start + KEEP); ts = []
        for _ in range(REP):
            sync(); t0 = time.perf_counter(); seq = fs.sample(T=1.0, generator=gen, stop=V.fmt.det_start + KEEP); sync(); ts.append(time.perf_counter() - t0)
        sync(); t0 = time.perf_counter(); V.decode(seq); sync(); td = time.perf_counter() - t0
        r.update(batch=B, tokens_s=[round(t, 3) for t in ts], levels_per_s=round(B / float(np.median(ts)), 1), decode_500_ms=round(1000 * td, 1))
        del fs, seq; torch.cuda.empty_cache(); end(f"{nm}_gpu_batch500", r)
        nt = torch.get_num_threads(); torch.set_num_threads(2); Vc = V.to("cpu")
        for N in (1, 16):
            r = begin(f"{nm}_cpu_N{N}"); r["torch_threads"] = 2; r.update(level_rows(Vc, N, CNL, CREP, True)); end(f"{nm}_cpu_N{N}", r)
        torch.set_num_threads(nt); del V, Vc; torch.cuda.empty_cache()

    if cfg.get("chunk_model"):                             # one endless chunk: E9 chunk loop (chunk model, FACE/DEPTH/entrance)
        from e9_endless import exit_cell, entrance_of, stitch, STEP
        V = Version(dict(name="chunk", model=cfg["chunk_model"]), dev); fmt = V.fmt; N = 16; stop = fmt.det_start + KEEP
        fs = FullGraphSampler(V.model, fmt, N)
        for P in ([FACE["+x"], DEPTH0], [FACE["+x"], DEPTH0, 1, 0, 0]): fs.sample(T=1.0, prefix=torch.tensor([P] * N, device=dev), share_route=True, stop=stop)
        r = begin("TT_chunk_N16"); T_ = {k: [] for k in ("tokens", "decode_stitch", "guarantee_pool", "total")}; ST = {}; ok = 0
        for rep in range(REP):
            cur = {k: [] for k in T_}; rng = np.random.default_rng(rep); gen = torch.Generator(device=dev); gen.manual_seed(5000 + rep)
            pos, occ, prev, prev_exit, face = (0, 0), {(0, 0)}, None, None, None
            for k in range(NL):
                sync(); t0 = time.perf_counter(); ent = None if prev is None else entrance_of(prev_exit, face)
                pre = [FACE[face or "+x"], DEPTH0 + min(k // 2, 3)] + (list(ent) if ent is not None else [])
                seq = fs.sample(T=1.0, prefix=torch.tensor([pre] * N, device=dev), generator=gen, share_route=True, stop=stop); sync(); t1 = time.perf_counter()
                p = fmt.parse(seq[0].tolist()); wps, T = list(p["wps"]), p["obj"]
                if ent is not None and (not wps or tuple(wps[0]) != ent): wps = [ent] + [w for w in wps if tuple(w) != ent]
                if not wps: wps = [(int(rng.integers(1, 30)), int(rng.integers(0, 32)), int(rng.integers(0, 32)))]
                allowed = [f for f in ("+x", "-y", "+y") if (pos[0] + STEP[f][0], pos[1] + STEP[f][1]) not in occ]
                if not allowed: pos, occ, prev, prev_exit, face = (0, 0), {(0, 0)}, None, None, None; continue   # boxed in: new chain
                lz, ly, lx = wps[-1]; own = {"+x": lx == D - 1, "-y": ly == 0, "+y": ly == D - 1}; hit = [f for f in allowed if own[f]]
                ef = hit[0] if hit else allowed[int(rng.integers(len(allowed)))]
                ex = exit_cell(tuple(wps[-1]), ef); wps = [tuple(w) for w in wps] + ([ex] if tuple(wps[-1]) != ex else [])
                raws = V.decode(seq).cpu().numpy()
                if prev is not None: raws = np.stack([stitch(x, prev, face) for x in raws])
                t2 = time.perf_counter(); res = pool.map(full_timed, [(x, wps, T, D, CK) for x in raws])
                b = min(res, key=lambda q: q[2]["guarantee_share"]); sync(); t3 = time.perf_counter()
                for o in res:
                    for kk, vv in o[4].items(): ST.setdefault(kk, [[] for _ in range(REP)])[rep].append(vv)
                ok += int(b[2]["checker_ok"] and b[2]["playable_final"])
                for kk, vv in zip(T_, (t1 - t0, t2 - t1, t3 - t2, t3 - t0)): cur[kk].append(vv)
                pos = (pos[0] + STEP[ef][0], pos[1] + STEP[ef][1]); occ.add(pos); prev, prev_exit, face = b[0], ex, ef
            for kk in T_: T_[kk].append(cur[kk])
        r.update({kk: stats(vv) for kk, vv in T_.items()}); r["guarantee_steps_per_candidate"] = {kk: stats(vv) for kk, vv in ST.items()}
        r["checker_ok"] = ok / sum(len(x) for x in T_["total"]); end("TT_chunk_N16", r)
    pool.close(); pool.join(); run.log("done", run.dir)
