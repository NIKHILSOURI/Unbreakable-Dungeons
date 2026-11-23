# Quantum hardware pilot (optional experiment E13)

Runs the tensor-train (MPS) form of a 32³ dungeon as a 16-qubit circuit (15 position qubits + 1 class qubit, plus log2(bond) helper qubits), samples it, rebuilds the level, locks the skeleton and validates.

Needs `pilot_code/` next to this folder (or set `PILOT_DIR`) and `stage1_32.pkl` produced by `pilot_code/run32.py`. Install: `pip install qiskit qiskit-aer qiskit-ibm-runtime`.

| Script | What it does |
|---|---|
| `qdecode.py` | Ideal vs IBM Kingston noise model, per level and bond size (env: NLEV, CHIS, SHOTS) |
| `qscale.py` | Quality and circuit size vs bond size 2 to 64 (no hardware needed) |
| `run_on_ibm.py` | Real hardware run: `export IBM_QUANTUM_TOKEN=...; python run_on_ibm.py --backend ibm_kingston --levels 5 --chis 2,4 --shots 20000`. Test first with `--fake`. Writes `results_ibm.json` |

Pilot numbers (3 test levels, 20,000 shots):

| Bond size | State fidelity | Level overlap (ideal) | 2-qubit gates on Kingston |
|---|---|---|---|
| 2 | 0.31 | 0.32 | 84 |
| 4 | 0.53 | 0.49 | 711 |
| 8 | 0.71 | 0.70 | 3,791 |
| 16 | 0.92 | 0.96 | 19,621 |
| 32 | 1.00 | 1.00 | too deep |

With Kingston noise: bond 2 overlap 0.30 to 0.35, bond 4 drops from 0.47 to 0.31. After the classical skeleton lock, every result was playable.
