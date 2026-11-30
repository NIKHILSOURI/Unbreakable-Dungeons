"""E18 report for one demo run (the latest results/e18_demo/<ts>/ unless given): reads the server's metrics.json and the
browser's client.jsonl (lines with auto=true from the measuring window only), asks the running server for `n_back` old
chunks (rebuilt from disk: tokens + diff) and writes report.json next to them.
python -u demo/e18_report.py [run_dir] [port] [n_back] [minutes: only the first minutes of the walk]"""
import sys, os, json, glob, time, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(ROOT, "results", "e18_demo", "*")))[-1]
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8766; n_back = int(sys.argv[3]) if len(sys.argv) > 3 else 20
max_min = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9

C = [json.loads(l) for l in open(os.path.join(d, "client.jsonl"))]
C = [c for c in C if c["auto"]]; C = [c for c in C if c["t"] - C[0]["t"] <= max_min * 60000]
assert C, "no auto-walk measurements in " + d
fps = np.concatenate([c["fps"] for c in C]); lat = [x for c in C for x in c["lat"]]
lat_ms = np.array([x["ms"] for x in lat]); minutes = (C[-1]["t"] - C[0]["t"]) / 60000 + 10 / 60
srv = json.load(open(os.path.join(d, "metrics.json")))["server"]

back = []
gen = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats"))["generated"] if n_back else 0
for k in range(min(n_back, max(0, gen - 8))):    # old chunks only: the server keeps the last few in memory
    t0 = time.perf_counter(); r = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/chunk?k={k}"))
    back.append(dict(k=k, from_disk=r["from_disk"], disk_ms=r["disk_ms"], http_ms=1000 * (time.perf_counter() - t0)))
dm = np.array([b["disk_ms"] for b in back if b["from_disk"]])

rep = dict(run=os.path.basename(d), walk_minutes=round(minutes, 1), chunks_walked=int(C[-1]["chunk"]),
           chunks_per_min=round(C[-1]["chunk"] / minutes, 2), canvas=C[-1]["canvas"],
           fps_median=float(np.median(fps)), fps_p5=float(np.percentile(fps, 5)), fps_min=int(fps.min()),
           stalls=int(C[-1]["stalls"]), stall_ms=int(C[-1]["stall_ms"]),
           request_to_mesh_ms_median=float(np.median(lat_ms)), request_to_mesh_ms_p95=float(np.percentile(lat_ms, 95)),
           requests=len(lat), server=srv,
           disk_reload=dict(n=int(len(dm)), ms_median=float(np.median(dm)) if len(dm) else None,
                            ms_p95=float(np.percentile(dm, 95)) if len(dm) else None,
                            http_ms_median=float(np.median([b["http_ms"] for b in back])) if back else None))
json.dump(rep, open(os.path.join(d, "report.json"), "w"), indent=1)
print(json.dumps(rep, indent=1))
