"""Pilot: run the tensor-train (MPS) form of a 32^3 dungeon as a real quantum circuit.
16 qubits = 15 position qubits (quantics: z,y,x bits per zoom step) + 1 class qubit (air / stairs).
The state has equal amplitude on every open cell, so measuring it returns open cells; with enough shots we
rebuild the level, then lock the skeleton (classical) and validate."""
import os, sys, time, pickle, numpy as np
os.environ["DSIZE"] = "32"
SIM = os.environ.get("PILOT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pilot_code"))
sys.path.insert(0, SIM)
from skel import *
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import Isometry, StatePreparation
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeKingston
NQ = 3 * B + 1
def level_state(g):
    psi = np.zeros(2 ** NQ)
    for (z, y, x) in np.argwhere(g != SOLID):
        bits = []
        for i in range(B):                                     # MSB first: z_i, y_i, x_i per zoom step
            sh = B - 1 - i; bits += [(z >> sh) & 1, (y >> sh) & 1, (x >> sh) & 1]
        bits.append(int(g[z, y, x] == STAIR))
        psi[int("".join(map(str, bits)), 2)] = 1.0
    return psi / np.linalg.norm(psi)
def decode_bits(bits):                                          # bits: list s1..s16
    z = y = x = 0
    for i in range(B):
        z = 2 * z + bits[3 * i]; y = 2 * y + bits[3 * i + 1]; x = 2 * x + bits[3 * i + 2]
    return (z, y, x), bits[-1]
def mps(psi, chi):
    cores, cur, r = [], psi.reshape(1, -1), 1
    for i in range(NQ - 1):
        cur = cur.reshape(r * 2, -1); U, S, Vt = np.linalg.svd(cur, full_matrices=False)
        k = min(chi, int((S > 1e-12).sum())); cores.append(U[:, :k].reshape(r, 2, k)); cur = S[:k, None] * Vt[:k]; r = k
    last = cur.reshape(r, 2, 1); last /= np.linalg.norm(last); cores.append(last); return cores
def contract(cores):
    out = cores[0].reshape(2, -1)
    for c in cores[1:]: out = (out @ c.reshape(c.shape[0], -1)).reshape(-1, c.shape[2])
    return out.ravel()
def complete(M):                                                # pad columns to a full isometry
    m, n = M.shape; Q, _ = np.linalg.qr(np.hstack([M, np.random.default_rng(0).standard_normal((m, m))]))
    out = np.zeros((m, n), complex); r = M.shape[1]; return M
def circuit(cores, chi):
    k = max(1, int(np.ceil(np.log2(chi)))); D2 = 2 ** k
    qc = QuantumCircuit(NQ + k, NQ); bond = list(range(NQ, NQ + k))
    # start: last core as a state on (bond_{n-1} (k qubits) + qubit n)
    A = cores[-1]; v = np.zeros(2 * D2, complex)
    for b in range(A.shape[0]):
        for s in range(2): v[b + D2 * s] = A[b, s, 0]
    qc.append(StatePreparation(v / np.linalg.norm(v)), bond + [NQ - 1])
    for i in range(NQ - 2, -1, -1):                             # isometry bond_i -> bond_{i-1} (x) qubit i
        A = cores[i]; r0, _, r1 = A.shape; M = np.zeros((2 * D2, D2), complex)
        for b in range(r1):
            for b0 in range(r0):
                for s in range(2): M[b0 + D2 * s, b] = A[b0, s, b]
        # fill unused input columns with orthonormal vectors so M is an isometry
        used = M[:, :r1]; Q, _ = np.linalg.qr(np.hstack([used, np.eye(2 * D2)]))
        basis = [q for q in Q.T if np.linalg.norm(used.conj().T @ q) < 1e-9]
        for j, q in zip(range(r1, D2), basis): M[:, j] = q
        qc.append(Isometry(M, 0, 0), bond + [i])
    qc.measure(list(range(NQ)), list(range(NQ)))
    return qc
def rebuild_level(counts, shots, thr):
    g = np.full((D, D, D), SOLID, np.int8); tally = {}
    for key, c in counts.items():
        bits = [int(b) for b in key[::-1]]                      # clbit i = qubit i
        tally[tuple(bits)] = tally.get(tuple(bits), 0) + c
    for bits, c in tally.items():
        if c >= thr:
            (z, y, x), cls = decode_bits(list(bits)); g[z, y, x] = STAIR if cls else AIR
    return g
test = pickle.load(open(f"{SIM}/stage1_32.pkl", "rb"))["test"]
backend = FakeKingston(); noisy = AerSimulator.from_backend(backend, method="matrix_product_state"); ideal = AerSimulator(method="matrix_product_state")
SHOTS = int(os.environ.get("SHOTS", 20000)); rows = []
for li, (g, s, t) in enumerate(test[:int(os.environ.get("NLEV", 3))]):
    psi = level_state(g); n_open = int((g != SOLID).sum()); path = shortest_path(g, s, t)
    sk = rebuild(waypoints(path))[0]
    for chi in [int(c) for c in os.environ.get("CHIS", "2,4,8,16").split(",")]:
        cores = mps(psi, chi); phi = contract(cores); fid = abs(phi @ psi) ** 2
        qc = circuit(cores, chi)
        tq = transpile(qc, backend, optimization_level=3, seed_transpiler=1)
        n2q = sum(v for k_, v in tq.count_ops().items() if k_ in ("cz", "ecr", "cx")); depth = tq.depth()
        res = {}
        for name, simr in (("ideal", ideal), ("noisy", noisy)):
            t0 = time.time(); cnt = simr.run(tq, shots=SHOTS, seed_simulator=1).result().get_counts(); dt = time.time() - t0
            thr = max(2, int(0.25 * SHOTS / n_open))
            r = rebuild_level(cnt, SHOTS, thr); A_, B_ = r != SOLID, g != SOLID
            iou = (A_ & B_).sum() / (A_ | B_).sum(); fin = lock(r, sk)
            res[name] = (iou, playable(r, s, t), playable(fin, s, t), (fin != r).sum() / max(1, (fin == AIR).sum()), dt)
        rows.append((li, chi, fid, n2q, depth, res))
        print(f"level {li} chi {chi:2d}: state fidelity {fid:.3f} | 2-qubit gates {n2q:5d} depth {depth:5d} | "
              f"ideal IoU {res['ideal'][0]:.3f} play raw {res['ideal'][1]} locked {res['ideal'][2]} lockshare {res['ideal'][3]:.1%} | "
              f"noisy IoU {res['noisy'][0]:.3f} play raw {res['noisy'][1]} locked {res['noisy'][2]} lockshare {res['noisy'][3]:.1%} ({res['noisy'][4]:.0f}s sim)", flush=True)
pickle.dump(rows, open("qdecode_rows.pkl", "wb"))
