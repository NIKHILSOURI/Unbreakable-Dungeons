"""Run the quantum version of the level decoder on a real IBM quantum computer (or a fake one for testing).

Usage:
  export IBM_QUANTUM_TOKEN=...            # from quantum.cloud.ibm.com (Open Plan works)
  python run_on_ibm.py --backend ibm_kingston --levels 5 --chis 2,4 --shots 20000
  python run_on_ibm.py --fake               # local test with IBM Kingston's noise model, no account needed
Each job: one level at one bond size. Results (counts, timing, quality, playability raw and locked) go to results_ibm.json.
Budget: about 5 to 10 s of QPU time per job at 20,000 shots; the free plan gives 10 minutes per 28 days."""
import os, sys, json, time, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--backend", default="ibm_kingston"); ap.add_argument("--levels", type=int, default=5)
ap.add_argument("--chis", default="2,4"); ap.add_argument("--shots", type=int, default=20000); ap.add_argument("--fake", action="store_true")
args = ap.parse_args()
os.environ["NLEV"] = "0"
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qdecode.py")).read().split("SHOTS = int(")[0])
from qiskit_ibm_runtime import SamplerV2
if args.fake:                                     # local test: Kingston noise model, fast tensor-network simulator
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    from qiskit_aer import AerSimulator
    dev = FakeKingston(); local = AerSimulator.from_backend(dev, method="matrix_product_state")
else:
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ.get("QISKIT_IBM_TOKEN") or os.environ["IBM_QUANTUM_TOKEN"])
    dev = service.backend(args.backend)
sampler = None if args.fake else SamplerV2(mode=dev)
out = []
for li, (g, s, t) in enumerate(test[:args.levels]):
    psi = level_state(g); n_open = int((g != SOLID).sum()); sk = rebuild(waypoints(shortest_path(g, s, t)))[0]
    for chi in [int(c) for c in args.chis.split(",")]:
        cores = mps(psi, chi); qc = circuit(cores, chi)
        tq = transpile(qc, dev, optimization_level=3, seed_transpiler=1)
        t0 = time.time()
        if args.fake:
            counts = local.run(tq, shots=args.shots, seed_simulator=1).result().get_counts(); qpu_s = None
        else:
            job = sampler.run([tq], shots=args.shots); res = job.result(); counts = res[0].data.c.get_counts()
            try: qpu_s = job.usage()
            except Exception: qpu_s = None
        wall = time.time() - t0
        r = rebuild_level(counts, args.shots, max(2, int(0.25 * args.shots / n_open))); fin = lock(r, sk)
        A_, B_ = r != SOLID, g != SOLID
        rec = dict(level=li, chi=chi, backend=getattr(dev, "name", str(dev)), shots=args.shots, wall_s=wall, qpu_usage=qpu_s,
                   n2q=int(sum(v for k_, v in tq.count_ops().items() if k_ in ("cz", "ecr", "cx"))), depth=int(tq.depth()),
                   iou=float((A_ & B_).sum() / (A_ | B_).sum()), playable_raw=bool(playable(r, s, t)), playable_locked=bool(playable(fin, s, t)),
                   lock_share=float((fin != r).sum() / max(1, (fin == AIR).sum())))
        out.append(rec); print(rec, flush=True)
        json.dump(out, open("results_ibm.json", "w"), indent=1)
