#!/bin/bash
# After E3i: detail-temperature sweep on the E3i self-trained models (no training), then the chosen setting on all seeds.
cd "$(dirname "$0")"
until grep -qE "done D:|Traceback" ../results/e3i_s2_stdout.txt 2>/dev/null; do sleep 20; done
python - <<'PY'
import glob, os
for s in (0, 1, 2):
    d = sorted(glob.glob(f"../results/e3i_share_s{s}/*/model_seed{s}_selftrain.pt"))[-1].replace("\\", "/")
    src = open("../configs/e3i_share_s0.yaml").read().split("selftrain:")[0]
    src = src.replace("exp: e3i_share_s0", f"exp: e3j_temp_s{s}").replace("seeds: [0]", f"seeds: [{s}]")
    src = "\n".join(l for l in src.splitlines() if not l.startswith("load:") and not l.startswith("eval_before"))
    src += f"\nload_map: {{{s}: \"{os.path.abspath(d).replace(os.sep, '/')}\"}}\nevals:\n"
    for T in (1.0, 1.25, 1.5, 1.8):
        src += f"  - {{name: connect_share_T{str(T).replace('.', 'p')}, select: share, detail_T: {T}, cleanup: {{specks: true, debris: true, prune: true, connect: true}}, export: {str(T == 1.5).lower()}}}\n"
    src += "  - {name: plain_share_T1p5, select: share, detail_T: 1.5}\n"
    open(f"../configs/e3j_temp_s{s}.yaml", "w").write(src)
PY
for s in 0 1 2; do
  python -u e3_v2.py ../configs/e3j_temp_s$s.yaml > ../results/e3j_s${s}_stdout.txt 2>&1
done
echo ALLDONE
