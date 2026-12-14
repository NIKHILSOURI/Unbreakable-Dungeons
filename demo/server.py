"""E18: real-time endless dungeon server for the PC demo (demo/endless_fps.html), replaces the E14 Godot demo.

One background thread owns the GPU: it keeps `ahead` chunks generated beyond the chunk the player is in, with the E9
chunk loop of scripts/e9_endless.py ("ours", chunk model: FACE, DEPTH, entrance in the prefix, best of 16 by real
guarantee share, stitch, full guarantee with connect). Every chunk is stored on disk as one zlib blob: its 128 detail tokens, route,
object table and the cells the guarantee changed (a sparse diff against the decoded tokens), and is checked to reload
exactly. The server keeps only the last `keep` chunks in memory; older ones are rebuilt from disk when the player walks
back. The world is deterministic for a given seed.

python -u demo/server.py --design    # 32, 64 or 128 cubed, CPU or CUDA, no recordings
python -u demo/server.py [--port 8765] [--seed 0] [--ahead 3] [--keep 6] [--no-world]
Open http://localhost:8765/ ; results/e18_demo/<timestamp>/ gets metrics.json (server), client.jsonl (browser
measurements) and any recorded video. The world store is demo/world/seed<seed>/ (not in git)."""
import sys, os, time, json, threading, base64, argparse, queue, zlib
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common import Run
from ugen.qtt import TTBasis
from ugen.tokens import Quantizer
from ugen.tokens_v2 import SeqV2, FACE, DEPTH0
from ugen.model import LevelTransformer, SIZES
from ugen.fullgraph import FullGraphSampler
from ugen import share_pool
from e9_endless import route_wps, exit_cell, entrance_of, stitch, STEP, D, KEEP, N, CK

MODEL = os.path.join(ROOT, "results", "e9_chunks_long", "20261123-115403", "model_chunk.pt")


class World:
    def __init__(self, a, pool, run):
        self.a, self.pool, self.run = a, pool, run
        self.dir = os.path.join(ROOT, "demo", "world", f"seed{a.seed}"); os.makedirs(self.dir, exist_ok=True)
        self.mem, self.meta = {}, {}             # k -> grid (last `keep` chunks), k -> small per-chunk record (always)
        self.player, self.next = 0, 0
        self.cv = threading.Condition(); self.reloads = queue.Queue(); self.stats = []

    # ---------------- GPU thread ----------------
    def setup(self):
        dev = "cuda"; tr = dict(np.load(os.path.join(ROOT, "data", "v2_train.npz"), allow_pickle=True))
        kidx = [i for i in range(len(tr["G"])) if len(route_wps([tuple(c) for c in tr["WALK"][i]], tr["OBJ"][i])) <= 32]
        self.basis = TTBasis.load(os.path.join(ROOT, "data", "basis_v2_R512_M512.pt"))
        self.qz = Quantizer(self.basis.encode(tr["G"])[kidx][:, :512], 512); del tr
        self.fmt = SeqV2(NW=32, M=512); m = LevelTransformer(self.fmt.V, self.fmt.L, **SIZES["M"]).to(dev)
        m.load_state_dict(torch.load(MODEL)); m.eval(); self.fs = FullGraphSampler(m, self.fmt, N); self.stop = self.fmt.det_start + KEEP
        for P in ([FACE["+x"], DEPTH0], [FACE["+x"], DEPTH0, 1, 0, 0]):     # capture both graphs before the first chunk
            self.fs.sample(T=1.0, prefix=torch.tensor([P] * N, device=dev), share_route=True, stop=self.stop)
        self.pool.map(share_pool.share, [])

    def decode(self, Q):
        """(n, 128) detail tokens -> (n, D, D, D) grids, exactly as in E9 (codes beyond 128 are zero)."""
        q = torch.zeros((len(Q), 512), dtype=torch.long, device="cuda"); q[:, :KEEP] = torch.as_tensor(np.asarray(Q), device="cuda")
        cq = self.qz.dq_t(q).clone(); cq[:, KEEP:] = 0.0
        return self.basis.decode_t(cq, 512).cpu().numpy()

    def generate(self, k):
        t0 = time.perf_counter(); torch.cuda.synchronize()
        rng = np.random.default_rng([self.a.seed, k]); gen = torch.Generator(device="cuda"); gen.manual_seed(self.a.seed * 100003 + k)
        prev = self.meta.get(k - 1)
        if prev is None: pos, occ, face, ent = (0, 0), {(0, 0)}, None, None
        else:
            pos, occ, face = tuple(prev["next_pos"]), set(map(tuple, prev["occ"])), prev["exit_face"]
            ent = entrance_of(tuple(prev["exit"]), face)
        pre = [FACE[face or "+x"], DEPTH0 + min(k // 2, 3)] + (list(ent) if ent is not None else [])
        seq = self.fs.sample(T=1.0, prefix=torch.tensor([pre] * N, device="cuda"), generator=gen, share_route=True, stop=self.stop)
        p = self.fmt.parse(seq[0].tolist()); wps, T = [tuple(w) for w in p["wps"]], p["obj"]
        if ent is not None and (not wps or wps[0] != ent): wps = [ent] + [w for w in wps if w != ent]
        if not wps: wps = [(int(rng.integers(1, 30)), int(rng.integers(0, 32)), int(rng.integers(0, 32)))]
        allowed = [f for f in ("+x", "-y", "+y") if (pos[0] + STEP[f][0], pos[1] + STEP[f][1]) not in occ]
        ef = allowed[int(rng.integers(len(allowed)))]; lz, ly, lx = wps[-1]
        hit = [f for f in allowed if {"+x": lx == D - 1, "-y": ly == 0, "+y": ly == D - 1}[f]]
        if hit: ef = hit[0]
        ex = exit_cell(wps[-1], ef); wps = wps + ([ex] if wps[-1] != ex else [])
        Qs = (seq[:, self.fmt.det_start:self.fmt.det_start + KEEP] - self.fmt.OFF).cpu().numpy()
        raws0 = self.decode(Qs); raws = np.stack([stitch(r, self.mem[k - 1], face) for r in raws0]) if prev is not None else raws0
        outs = self.pool.map(share_pool.full, [(r, wps, T, D, CK) for r in raws])
        b = int(np.argmin([o[2]["guarantee_share"] for o in outs])); g, o, rec, walk = outs[b]
        torch.cuda.synchronize(); gen_ms = 1000 * (time.perf_counter() - t0)
        # ---- store: tokens + route + objects + sparse diff against the decoded tokens; check the reload is exact ----
        idx = np.nonzero((g != raws0[b]).ravel())[0]; val = g.ravel()[idx]
        f = os.path.join(self.dir, f"chunk_{k:05d}.bin"); W, Tm = np.array(wps, np.int8), T.astype(np.int16)
        open(f, "wb").write(pack([Qs[b].astype(np.uint16), W, Tm, np.diff(idx, prepend=0).astype(np.uint16), val.astype(np.int8)]))
        Q2, _, _, di, dv = unpack(open(f, "rb").read())
        rebuilt = self.decode(Q2[None])[0].ravel(); rebuilt[np.cumsum(di.astype(np.int64))] = dv
        exact = bool((rebuilt.reshape(g.shape) == g).all())
        vox_bytes = len(pack([g.astype(np.int8).ravel(), W, Tm]))       # same blob with the final voxels instead of tokens + diff
        nxt = (pos[0] + STEP[ef][0], pos[1] + STEP[ef][1])
        meta = dict(k=k, pos=list(pos), next_pos=list(nxt), occ=[list(c) for c in occ | {nxt}], entry_face=face, exit_face=ef,
                    start=list(rec["start"]), exit=list(ex), depth=min(k // 2, 3), walk=[list(map(int, c)) for c in walk],
                    keys=[list(map(int, c)) for c in o.keys], doors=[list(map(int, c)) for c in o.doors],
                    chests=[list(map(int, c)) for c in o.chests],
                    hazards=[list(map(int, h)) for h in o.hazards], hazard_off=[list(map(int, c)) for c in o.hazard_off],
                    share=float(rec["guarantee_share"]), checker_ok=bool(rec["checker_ok"]), gen_ms=round(gen_ms, 1),
                    store_bytes=os.path.getsize(f), voxel_bytes=int(g.size), voxel_store_bytes=vox_bytes, diff_cells=int(len(idx)),
                    reload_exact=exact)
        json.dump(meta, open(f[:-4] + ".json", "w"))
        return g.astype(np.int8), meta

    def reload(self, k):
        """Rebuild chunk k from disk (tokens + diff); timed."""
        t0 = time.perf_counter(); Q, _, _, di, dv = unpack(open(os.path.join(self.dir, f"chunk_{k:05d}.bin"), "rb").read())
        g = self.decode(Q[None])[0].ravel(); g[np.cumsum(di.astype(np.int64))] = dv
        return g.reshape(D, D, D).astype(np.int8), 1000 * (time.perf_counter() - t0)

    def loop(self):
        try: self._loop()
        except Exception:                                          # a dead GPU thread would only show up as client timeouts
            import traceback; self.run.log("GENERATOR CRASHED\n" + traceback.format_exc()); self.save()

    def _loop(self):
        self.setup(); self.run.log("generator ready")
        while True:
            try:                                                   # reload requests first: the player is waiting
                k, box = self.reloads.get_nowait(); box["g"], box["ms"] = self.reload(k); box["ev"].set(); continue
            except queue.Empty: pass
            with self.cv:
                if self.next > self.player + self.a.ahead: self.cv.wait(0.05); continue
                k = self.next
            g, meta = self.generate(k)
            with self.cv:
                self.mem[k] = g; self.meta[k] = meta; self.next = k + 1
                for old in [j for j in self.mem if j < k - self.a.keep]: del self.mem[old]
                self.stats.append(dict(k=k, gen_ms=meta["gen_ms"], ahead_when_done=k - self.player, share=meta["share"],
                                       checker_ok=meta["checker_ok"], store_bytes=meta["store_bytes"],
                                       voxel_store_bytes=meta["voxel_store_bytes"], reload_exact=meta["reload_exact"]))
                self.cv.notify_all()
            if k % 5 == 0: self.save()

    def save(self):
        s = self.stats
        if not s: return
        g = np.array([x["gen_ms"] for x in s])
        self.run.metrics["server"] = dict(chunks=len(s), gen_ms_median=float(np.median(g)), gen_ms_p95=float(np.percentile(g, 95)),
                                          share_mean=float(np.mean([x["share"] for x in s])),
                                          checker_ok=float(np.mean([x["checker_ok"] for x in s])),
                                          reload_exact=float(np.mean([x["reload_exact"] for x in s])),
                                          store_bytes_median=float(np.median([x["store_bytes"] for x in s])),
                                          voxel_store_bytes_median=float(np.median([x["voxel_store_bytes"] for x in s])), voxel_bytes=D ** 3)
        self.run.metrics["chunks"] = s; self.run.save()

    # ---------------- HTTP threads ----------------
    def chunk(self, k, timeout=30.0):
        t0 = time.perf_counter()
        with self.cv:
            self.cv.wait_for(lambda: k < self.next, timeout)
            if k >= self.next: return None
            meta, g = self.meta[k], self.mem.get(k)
        disk_ms = None
        if g is None:                                              # walked back past the memory window: rebuild from disk
            box = dict(ev=threading.Event()); self.reloads.put((k, box)); box["ev"].wait(); g, disk_ms = box["g"], box["ms"]
        return dict(meta, grid=base64.b64encode(g.tobytes()).decode(), from_disk=g is not None and disk_ms is not None,
                    disk_ms=disk_ms, wait_ms=round(1000 * (time.perf_counter() - t0), 1))


_DT = [np.uint16, np.int8, np.int16, np.uint16, np.int8]          # Q / route / object table / diff index steps / diff values


def pack(arrs):
    """One zlib blob: 5 uint32 element counts, then the arrays' bytes (arrays flattened)."""
    head = np.array([a.size for a in arrs], np.uint32).tobytes()
    return zlib.compress(head + b"".join(np.ascontiguousarray(a).tobytes() for a in arrs), 9)


def unpack(b):
    b = zlib.decompress(b); n = np.frombuffer(b[:20], np.uint32); out, o = [], 20
    for c, t in zip(n, _DT):
        a = np.frombuffer(b, t, int(c), o); out.append(a); o += a.nbytes
    out[1] = out[1].reshape(-1, 3); return out                   # object table stays flat (its width is SeqV2's)


LIB_DIR = os.getenv("DEMO_THREE_DIR", os.path.join(ROOT, "results", "route_study_v1", "browser-deps"))
LIBS = {"three.min.js": "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/",
        "PointerLockControls.js": "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/"}


def handler(world, run, designer=None, seed=0):
    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw): super().__init__(*a, directory=os.path.join(ROOT, "demo"), **kw)

        def log_message(self, *a): pass

        def send_json(self, obj, code=200):
            self.send_bytes(json.dumps(obj).encode(), "application/json", code)

        def send_bytes(self, b, content_type, code=200):
            self.send_response(code); self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if u.path == "/api/district":
                if designer is None: return self.send_json(dict(error="Start server.py --design"), 404)
                try: return self.send_json(designer.chunk(q))
                except (ValueError, FileNotFoundError) as ex: return self.send_json(dict(error=str(ex)), 400)
            if u.path == "/" and designer:
                self.send_response(302); self.send_header("Location", "/endless_fps.html?design=1&seed=" + str(seed)); self.end_headers()
                return
            if u.path == "/endless_fps.html" and designer:
                # Use the same pinned browser files as the offline regression if available.
                with open(os.path.join(ROOT, "demo", "endless_fps.html"), encoding="utf-8") as file: page = file.read()
                for name, prefix in LIBS.items():
                    if os.path.isfile(os.path.join(LIB_DIR, name)): page = page.replace(prefix + name, "/" + name)
                return self.send_bytes(page.encode(), "text/html; charset=utf-8")
            if designer and u.path[1:] in LIBS and os.path.isfile(os.path.join(LIB_DIR, u.path[1:])):
                with open(os.path.join(LIB_DIR, u.path[1:]), "rb") as file:
                    return self.send_bytes(file.read(), "text/javascript")
            if designer and u.path.startswith("/api/"): return self.send_json(dict(error="Unknown endpoint"), 404)
            if u.path == "/":
                self.path = "/endless_fps.html"; return super().do_GET()
            if u.path == "/api/chunk":
                r = world.chunk(int(q["k"][0])); return self.send_json(r if r else dict(error="timeout"), 200 if r else 504)
            if u.path == "/api/player":
                with world.cv: world.player = max(0, int(q["k"][0])); world.cv.notify_all()
                return self.send_json(dict(player=world.player, generated=world.next))
            if u.path == "/api/stats":
                world.save(); return self.send_json(dict(run.metrics.get("server", {}), generated=world.next, player=world.player))
            return super().do_GET()

        def do_POST(self):
            if designer: return self.send_json(dict(error="Read only"), 405)
            u = urlparse(self.path); n = int(self.headers.get("Content-Length", 0))
            if n > 512 * 2 ** 20: return self.send_json(dict(error="too large"), 413)
            body = self.rfile.read(n)
            if u.path == "/api/metrics":
                with open(run.path("client.jsonl"), "a") as f: f.write(json.dumps(json.loads(body)) + "\n")
                return self.send_json(dict(ok=True))
            if u.path == "/api/video":                             # ?ext=png for the client's periodic screenshots
                ext = "png" if parse_qs(u.query).get("ext") == ["png"] else "webm"
                p = run.path(f"demo_{time.strftime('%H%M%S')}.{ext}"); open(p, "wb").write(body); run.log("saved", p, len(body))
                return self.send_json(dict(ok=True, path=p))
            return self.send_json(dict(error="unknown"), 404)
    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ahead", type=int, default=3); ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--controls", default=os.path.join(ROOT, "results", "e20_controls", "model.pt"))
    ap.add_argument("--design", action="store_true", help="stream checked 32/64/128 cubed districts with designer controls")
    ap.add_argument("--no-world", action="store_true", help="only serve demo/ and save recordings (generation video)"); a = ap.parse_args()
    if a.design:
        if a.no_world or not 0 <= a.seed < 2**32: ap.error("Use --design with a 32-bit unsigned seed and without --no-world")
        from designer import Designer
        torch.set_num_threads(2)
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(None, None, Designer(ROOT, MODEL, a.controls), a.seed))
        print(f"Designer http://127.0.0.1:{srv.server_port}/", flush=True)
        try:
            with srv: srv.serve_forever()
        except KeyboardInterrupt: pass
        sys.exit(0)
    if a.no_world: run, pool, world = Run("gen_video", vars(a)), None, None
    else:
        run = Run("e18_demo", vars(a)); pool = share_pool.make_pool(12)   # the pool before any thread (Windows spawn)
        world = World(a, pool, run); threading.Thread(target=world.loop, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(world, run)); run.log(f"serving http://localhost:{a.port}/")
    try: srv.serve_forever()
    finally:
        if world: world.save(); pool.close()
        run.log("done", run.dir)
