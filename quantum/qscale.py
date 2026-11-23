import os, numpy as np, time
os.environ.setdefault("NLEV", "0")
exec(open("qdecode.py").read().split("SHOTS = int(")[0])
rng = np.random.default_rng(0); SHOTS = 20000
print("chi | state fidelity | ideal-sample IoU (20k shots) | 2-qubit gates on Kingston | depth | transpile s")
for chi in [2, 4, 8, 16, 32, 64]:
    fids, ious, gates, depths = [], [], [], []
    for g, s, t in test[:3]:
        psi = level_state(g); cores = mps(psi, chi); phi = contract(cores); fids.append(abs(phi @ psi) ** 2)
        p = phi ** 2; p /= p.sum(); smp = rng.choice(len(p), SHOTS, p=p)
        idx, c = np.unique(smp, return_counts=True); n_open = int((g != SOLID).sum()); thr = max(2, int(0.25 * SHOTS / n_open))
        r = np.full((D, D, D), SOLID, np.int8)
        for i_, c_ in zip(idx, c):
            if c_ >= thr:
                bits = [int(b) for b in format(i_, f"0{NQ}b")]; (z, y, x), cls = decode_bits(bits); r[z, y, x] = STAIR if cls else AIR
        A_, B_ = r != SOLID, g != SOLID; ious.append((A_ & B_).sum() / (A_ | B_).sum())
    if chi <= 16:
        t0 = time.time(); tq = transpile(circuit(mps(level_state(test[0][0]), chi), chi), backend, optimization_level=1, seed_transpiler=1); tt = time.time() - t0
        n2q = sum(v for k_, v in tq.count_ops().items() if k_ in ("cz", "ecr", "cx")); dp = tq.depth()
    else: n2q = dp = tt = float("nan")
    print(f"{chi:3d} | {np.mean(fids):.3f} | {np.mean(ious):.3f} | {n2q} | {dp} | {tt:.0f}", flush=True)
