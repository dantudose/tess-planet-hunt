"""Draw the held-out gate sample (known planets and impostors) from catalogues only, with a fixed seed.
No light curve is read here. Excludes every S108 scan star and every calibration target.
  .venv/bin/python -I scripts/make_holdout.py     ->  results/holdout/sample.csv
"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECTORS, N_PLANET, N_IMPOSTOR, SEED = (61, 75), 50, 125, 20261129
out = os.path.join(ROOT, "results", "holdout", "sample.csv")
if os.path.exists(out):
    sys.exit("sample already drawn; refusing to redraw")
cat = os.path.join(ROOT, "data", "catalogs")
toi = pd.read_csv(os.path.join(cat, "toi.csv"), comment="#", low_memory=False)
eb = pd.read_csv(os.path.join(cat, "tess_eb_prsa2022.csv")); eb["TIC"] = pd.to_numeric(eb.TIC, errors="coerce")
used = set(pd.read_csv(os.path.join(ROOT, "results/scans/scan_S108.csv"), low_memory=False).tic.astype(int))
used |= {100100827, 261136679, 150428135, 260304296, 382474101, 92359850, 281979481}
hosts = set(toi[toi["TFOPWG Disposition"].isin(["CP", "KP"])]["TIC ID"].astype(int))
ok = toi[toi["Period (days)"].between(0.5, 13.0)]
pl = set(ok[ok["TFOPWG Disposition"].isin(["CP", "KP"])]["TIC ID"].astype(int))
im = (set(ok[ok["TFOPWG Disposition"] == "FP"]["TIC ID"].astype(int)) | set(eb[eb.Per.between(0.5, 13)].TIC.astype(int))) - hosts
rng, rows, taken = np.random.default_rng(SEED), [], set(used)
for s in SECTORS:
    t = set(pd.read_csv(os.path.join(cat, "counts", f"all_targets_S{s:03d}.csv"), comment="#").TICID.astype(int))
    for kind, pool, n in (("planet", pl, N_PLANET), ("impostor", im, N_IMPOSTOR)):
        c = sorted((t & pool) - taken)
        for x in sorted(rng.choice(c, size=min(n, len(c)), replace=False)):
            rows.append(dict(tic=int(x), sector=s, kind=kind)); taken.add(int(x))
d = pd.DataFrame(rows).sample(frac=1, random_state=SEED)          # random run order: partial results stay unbiased
os.makedirs(os.path.dirname(out), exist_ok=True); d.to_csv(out, index=False)
print(d.groupby(["sector", "kind"]).size().to_string())
