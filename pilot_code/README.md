# Pilot code (CPU, 32³)


Working reference implementation behind every pilot number in `SPEC.md` Section 15. Port its logic into the `ugen/` package; keep these files unchanged as the reference.

Set `DSIZE=32` (the scripts do it themselves). Run from this folder with `python -u <script> > <log> 2>&1`.

| Order | Script | What it does | Time (2 CPU cores) |
|---|---|---|---|
| 1 | `run32.py` | Tokenizer study at 32³ (per-level TT, shared basis 256/512/1024, RVQ). Writes `stage1_32.pkl` (shared basis L, test set). Stop it after "GPT" starts if you only need the basis. | about 6 min |
| 2 | `ceil_skel.py` | Ceiling with real skeletons: detail length 64/128/256/1024, lock change, open-space IoU | about 5 min |
| 3 | `gpt_skel.py` | Skeleton-first GPT: train 15 min, sample 500, lock, repair, all metrics. Writes `gpt_skel.pt`, `G_skel.npy`, `stage3_skel.pkl` | about 25 min |
| 5 | `speed.py` | Speed test: KV-cache sampling of 500 levels, decode, lock, validate (needs step 3 outputs). Pilot: about 24 ms per level on 2 CPU threads | about 3 min |
| 4 | `eval_skel.py` | Re-score saved samples without retraining (needs step 3 outputs) | about 3 min |
| - | `gpt32.py` | Baseline B1: no skeleton, 1,030 tokens (slow sampling, no KV cache) | about 50 min |
| - | `project.py` | Ablation B7: convex projection in code space vs lock | about 1 min |
| - | `sq.py`, `blocktok.py`, `blockdict.py` | Tokenizer side studies (scalar quantisation, 8³ block tokens) | a few min each |
| - | `figs_skel.py` | Figure renders (edit the absolute paths at the top) | about 3 min |

Core modules: `common.py` (generator v1, walkable, playable, quantics reshape), `skel.py` (shortest path, waypoints, rebuild, lock, overlaps (threshold 3), separate, repair).

Known limits of the pilot code: no KV cache, no YAML configs, absolute paths in `figs_skel.py`, the generator is v1 only (no keys, doors or 3 floors).
