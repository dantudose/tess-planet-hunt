"""Sample for the exploratory S109 check: stars that are new to 2-minute cadence, have a SPOC TCE in S109,
and host no TOI.

  new to 2-min : in the MAST S109 2-min light-curve bulk script and in none of the S1-S108 ones
  SPOC TCE     : listed in the S109 single-sector TCE statistics table (MAST)
  no TOI       : TIC ID not in data/catalogs/toi.csv (refresh it first)

Writes results/S109_new2min/sample.csv (tic, sector, kind) for run_sample.py and spoc_tces.csv (SPOC's own
period, depth, SNR per TCE, for comparison). Downloads are cached in data/catalogs.

  .venv/bin/python -I scripts/make_s109_new.py
"""
import os, re, subprocess, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT = os.path.join(ROOT, "data", "catalogs")
LISTS = os.path.join(CAT, "lc_lists")
OUT = os.path.join(ROOT, "results", "S109_new2min")
SECTOR = 109
MAST = "https://archive.stsci.edu/missions/tess"
TCE_URL = f"{MAST}/catalogs/tce/tess2026278012106-s0109-s0109_dvr-tcestats.csv"


def curl(url):
    return subprocess.run(["curl", "-s", "--fail", "--max-time", "300", "-A", "curl", url],
                          capture_output=True, text=True, check=True).stdout


def lc_tics(sector):
    """TIC IDs with a 2-min light curve in a sector, from the MAST bulk-download script."""
    path = os.path.join(LISTS, f"lc_{sector}.txt")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        ids = sorted(set(re.findall(r"s\d{4}-\d{16}", curl(f"{MAST}/download_scripts/sector/tesscurl_sector_{sector}_lc.sh"))))
        if not ids:
            sys.exit(f"sector {sector}: empty target list")
        with open(path, "w") as fh:
            fh.write("\n".join(ids) + "\n")
    return {int(line.strip()[-16:]) for line in open(path) if line.strip()}


def cached(name, url):
    path = os.path.join(CAT, name)
    if not os.path.exists(path):
        with open(path, "w") as fh:
            fh.write(curl(url))
    return pd.read_csv(path, comment="#", low_memory=False)


os.makedirs(LISTS, exist_ok=True); os.makedirs(OUT, exist_ok=True)
now = lc_tics(SECTOR)
before = set().union(*[lc_tics(s) for s in range(1, SECTOR)])
new = now - before
tce = cached(f"tcestats_S{SECTOR}.csv", TCE_URL)
targets = cached(f"all_targets_S{SECTOR}.csv", f"https://tess.mit.edu/public/target_lists/2m/all_targets_S{SECTOR:03d}_v1.csv").set_index("TICID")
toi = set(pd.read_csv(os.path.join(CAT, "toi.csv"), comment="#", low_memory=False)["TIC ID"].astype(int))
ctoi = set(pd.read_csv(os.path.join(CAT, "ctoi.csv"), comment="#", low_memory=False)["TIC ID"].astype(int))
with_tce = new & set(tce.ticid.astype(int))
sample = sorted(with_tce - toi)
print(f"S{SECTOR} 2-min targets {len(now)}; new to 2-min {len(new)}; with SPOC TCE {len(with_tce)}; no TOI {len(sample)}")
print("CTOI hosts in the sample:", sorted(set(sample) & ctoi))
pd.DataFrame(dict(tic=sample, sector=SECTOR, kind="new2min")).to_csv(os.path.join(OUT, "sample.csv"), index=False)
t = tce[tce.ticid.isin(sample)].copy()
t["tmag"] = t.ticid.map(targets["Tmag"])
t["ctoi_host"] = t.ticid.isin(ctoi)
cols = ["ticid", "tce_plnt_num", "tmag", "ctoi_host", "tce_period", "tce_time0bt", "tce_duration", "tce_depth", "tce_model_snr",
        "tce_num_transits", "tce_prad", "tce_sradius", "tce_steff", "tce_impact", "tce_max_mult_ev", "tce_bin_oedp_stat",
        "tce_dicco_msky", "tce_dicco_msky_err"]
t[cols].sort_values(["ticid", "tce_plnt_num"]).to_csv(os.path.join(OUT, "spoc_tces.csv"), index=False)
print(f"wrote {OUT}/sample.csv ({len(sample)} stars) and spoc_tces.csv ({len(t)} TCEs)")
