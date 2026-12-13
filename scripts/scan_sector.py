"""Systematic Tier-0/1 scan of every SPOC 2-minute target in one TESS sector.

Stage A (this script, `scan`):   detrend + BLS pre-filter + TLS for every target -> scan_S<N>.csv
Stage B (`inject`):              injection-recovery on a random subset -> injection_S<N>.csv
Stage C (`vet`):                 full Tier 2-5 vetting of threshold-crossing events (run_target)

Resumable: targets already in the CSV are skipped.  Light curves are deleted after
processing unless --keep is given (a full sector is ~40 GB).

  .venv/bin/python -I scripts/scan_sector.py scan 98 --workers 8
  .venv/bin/python -I scripts/scan_sector.py inject 98 --n 400
  .venv/bin/python -I scripts/scan_sector.py vet 98
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import csv
import shutil
import tempfile
import traceback
import urllib.request
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCAN_DIR = os.path.join(ROOT, "results", "scans")

# BLS SDE threshold recorded as 'bls_pass' for diagnostics only (no longer gates TLS; see _search_one).
PRE_SDE, PRE_SNR = 6.0, 5.0


def target_list(sector):
    os.makedirs(os.path.join(ROOT, "data", "catalogs"), exist_ok=True)
    path = os.path.join(ROOT, "data", "catalogs", f"all_targets_S{sector:03d}.csv")
    if not os.path.exists(path):
        url = f"https://tess.mit.edu/public/target_lists/2m/all_targets_S{sector:03d}_v1.csv"
        urllib.request.urlretrieve(url, path)
    rows = []
    with open(path) as fh:
        lines = [l for l in fh if not l.startswith("#")]
    for r in csv.DictReader(lines):
        rows.append(dict(tic=int(r["TICID"]), tmag=float(r["Tmag"]), cam=r["Camera"], ccd=r["CCD"]))
    return rows


def _search_one(tic, sector, inject=None, keep=False):
    """Returns a dict row. `inject` = dict(P, t0, rp_rs, a_rs, inc) to add a synthetic transit."""
    from tesspipe import data, detrend, search
    from tesspipe.config import DEFAULT as cfg
    tmpdir = None
    try:
        if not keep:
            tmpdir = tempfile.mkdtemp(prefix=f"tic{tic}_", dir=os.path.join(ROOT, "data"))
            data.MAST_DIR = tmpdir
        lcd = data.fetch(tic, sectors=[sector], product=("SPOC", 120), cfg=cfg)
        flux = lcd.flux
        if inject:
            inject = dict(inject)
            inject["t0"] = float(lcd.time.min() + inject["frac"] * inject["P"])
            import setuptools  # noqa
            import batman
            p = batman.TransitParams()
            p.t0, p.per, p.rp, p.a, p.inc = inject["t0"], inject["P"], inject["rp_rs"], inject["a_rs"], inject["inc"]
            p.ecc, p.w, p.limb_dark, p.u = 0.0, 90.0, "quadratic", [0.4, 0.2]
            flux = flux * batman.TransitModel(p, lcd.time).light_curve(p)
        flat, _ = detrend.detrend(lcd.time, flux, window=cfg.detrend_window_days)
        ok = detrend.clean_outliers(lcd.time, flat, lcd.flux_err) & np.isfinite(flat)
        t, y, e = lcd.time[ok], flat[ok], lcd.flux_err[ok]
        tb, yb, eb = detrend.bin_lc(t, y, e, cfg.search_bin_minutes / 1440)
        pmax = min(cfg.period_max_days, (t.max() - t.min()) / (cfg.min_transits - 1))
        b = search.run_bls(tb, yb, eb, cfg.period_min_days, pmax)
        row = dict(tic=tic, n=int(t.size), rms_ppm=float(np.std(y) * 1e6), bls_P=b["period"], bls_sde=b["sde"],
                   bls_depth_ppm=b["depth"] * 1e6, bls_t0=b["t0"])
        row["bls_pass"] = bool(b["sde"] >= PRE_SDE)
        # 2026-11-28: the BLS pre-filter was REMOVED from the decision path. On S108 it discarded the known
        # planet TOI-1201.01 (TLS SDE 9.7 / SNR 10.2, BLS locked onto a wrong period). TLS now runs on every
        # star; BLS is kept only as a recorded cross-check. Download time dominates, so the cost is small.
        star = search.stellar_params(tic)
        r = search.run_tls(tb, yb, eb, star, cfg.period_min_days, pmax, threads=1)
        ntr, _ = search.count_transits_with_data(t, r.period, r.T0, r.duration, lcd.exptime_s / 86400)
        tce = bool(r.SDE >= cfg.sde_min and r.snr >= cfg.snr_min and ntr >= cfg.min_transits)
        row.update(stage="tls", tls_P=float(r.period), tls_t0=float(r.T0), tls_sde=float(r.SDE),
                   tls_snr=float(r.snr), tls_depth_ppm=float((1 - r.depth) * 1e6), tls_dur_h=float(r.duration * 24),
                   n_transits=ntr, tce=tce)
        return _score(row, inject)
    except Exception as ex:
        return dict(tic=tic, stage="error", error=str(ex)[:200])
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _score(row, inject):
    """For injections: recovered = TCE at the injected period (or 1/2x, 2x) with matching epoch."""
    if not inject:
        return row
    P, t0 = inject["P"], inject["t0"]
    rec = False
    if row.get("tce"):
        pr = row["tls_P"]
        if abs(pr / P - 1) < 0.01:
            dt = abs(((row["tls_t0"] - t0 + 0.5 * P) % P) - 0.5 * P)
            rec = dt < 0.05 * P + 0.05
        elif any(abs(pr / P - r) < 0.01 * r for r in (0.5, 2.0)):
            rec = True
    row.update(inj_P=P, inj_t0=t0, inj_rp_earth=inject["rp_e"], inj_depth_ppm=inject["rp_rs"] ** 2 * 1e6,
               recovered_tls=rec, recovered=rec)
    return row


def _worker(args):
    return _search_one(*args)


FIELDS = ["tic", "stage", "n", "rms_ppm", "bls_P", "bls_sde", "bls_depth_ppm", "bls_t0", "tls_P", "tls_t0",
          "tls_sde", "tls_snr", "tls_depth_ppm", "tls_dur_h", "n_transits", "tce", "error",
          "bls_pass", "inj_P", "inj_t0", "inj_rp_earth", "inj_depth_ppm", "recovered_tls", "recovered"]


def _done(path):
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        # rows that ended in an error (e.g. archive disconnect) are retried on the next run
        return {int(r["tic"]) for r in csv.DictReader(fh) if r.get("stage") not in ("error", "bls_reject")}


def _append(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def cmd_scan(a):
    os.makedirs(SCAN_DIR, exist_ok=True)
    out = os.path.join(SCAN_DIR, f"scan_S{a.sector:03d}.csv")
    targets = target_list(a.sector)
    done = _done(out)
    todo = [t["tic"] for t in targets if t["tic"] not in done][: a.limit or None]
    print(f"sector {a.sector}: {len(targets)} targets, {len(done)} done, {len(todo)} to do", flush=True)
    with Pool(a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(_worker, [(t, a.sector, None, a.keep) for t in todo])):
            _append(out, row)
            if row.get("tce"):
                print(f"  TCE TIC {row['tic']}: P={row['tls_P']:.4f} SDE={row['tls_sde']:.1f} SNR={row['tls_snr']:.1f} "
                      f"depth={row['tls_depth_ppm']:.0f}ppm", flush=True)
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


def cmd_inject(a):
    """Inject planets with log-uniform P (0.5-13 d) and Rp (0.7-6 R_E) into random targets (Tmag < 13.5),
    then run exactly the same detrend + BLS pre-filter + TLS path as the scan."""
    from tesspipe.search import stellar_params
    from tesspipe.vet import a_rs_from_rho
    os.makedirs(SCAN_DIR, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    targets = [t for t in target_list(a.sector) if t["tmag"] < 13.5]
    pick = rng.choice(len(targets), size=min(a.n, len(targets)), replace=False)
    out = os.path.join(SCAN_DIR, f"injection_S{a.sector:03d}.csv")
    done = _done(out)
    jobs = []
    for i in pick:
        tic = targets[i]["tic"]
        P = float(np.exp(rng.uniform(np.log(0.5), np.log(13.0))))
        rp_e = float(np.exp(rng.uniform(np.log(0.7), np.log(6.0))))
        b, frac = float(rng.uniform(0, 0.9)), float(rng.uniform())
        if tic in done:
            continue
        st = stellar_params(tic)
        a_rs = float(a_rs_from_rho(1.41 * st["M"] / st["R"] ** 3, P))
        jobs.append((tic, a.sector, dict(P=P, frac=frac, rp_e=rp_e, rp_rs=rp_e / (st["R"] * 109.076), a_rs=a_rs,
                                          inc=float(np.degrees(np.arccos(min(b / a_rs, 1.0))))), False))
    print(f"{len(jobs)} injections", flush=True)
    with Pool(a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(_worker, jobs)):
            _append(out, row)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)


def cmd_vet(a):
    from tesspipe.pipeline import run_target
    path = os.path.join(SCAN_DIR, f"scan_S{a.sector:03d}.csv")
    with open(path) as fh:
        tces = [r for r in csv.DictReader(fh) if r.get("tce") == "True"]
    # Priority: TCEs on stars with no known TOI/CTOI first (the only ones that can be new); known
    # hosts afterwards (they measure recovery, not discovery). Ordering only -- every TCE is vetted.
    import pandas as pd
    cat = os.path.join(ROOT, "data", "catalogs")
    known = set(pd.read_csv(os.path.join(cat, "toi.csv"), comment="#", low_memory=False)["TIC ID"].astype(int))
    try:
        known |= set(pd.read_csv(os.path.join(cat, "ctoi.csv"), comment="#", low_memory=False)["TIC ID"].astype(int))
    except Exception:
        pass
    # Calibration objects first (TFOP CP/KP/FP TOI hosts and catalogued TESS EBs): they decide the gate.
    calib = set()
    toi = pd.read_csv(os.path.join(cat, "toi.csv"), comment="#", low_memory=False)
    calib |= set(toi[toi["TFOPWG Disposition"].isin(["CP", "KP", "FP"])]["TIC ID"].astype(int))
    ebp = os.path.join(cat, "tess_eb_prsa2022.csv")
    if os.path.exists(ebp):
        calib |= set(pd.to_numeric(pd.read_csv(ebp)["TIC"], errors="coerce").dropna().astype(int))
    def prio(r):
        t = int(r["tic"])
        return (0 if t in calib else 1 if t not in known else 2, t)
    tces = sorted(tces, key=prio)[a.shard::a.nshards]
    print(f"{len(tces)} TCEs to vet (shard {a.shard}/{a.nshards})", flush=True)
    for r in tces:
        tic = int(r["tic"])
        outdir = os.path.join(ROOT, "results", f"S{a.sector:03d}", f"TIC{tic}")
        if os.path.exists(os.path.join(outdir, "result.json")):
            continue
        try:
            from tesspipe.util import deadline
            with deadline(7200, f"vetting TIC {tic}"):
                run_target(tic, sectors=None if a.all_sectors else [a.sector], outdir=outdir)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("sector", type=int); s.add_argument("--workers", type=int, default=8)
    s.add_argument("--limit", type=int, default=0); s.add_argument("--keep", action="store_true")
    s = sub.add_parser("inject"); s.add_argument("sector", type=int); s.add_argument("--n", type=int, default=400)
    s.add_argument("--workers", type=int, default=8); s.add_argument("--seed", type=int, default=1)
    s = sub.add_parser("vet"); s.add_argument("sector", type=int)
    s.add_argument("--all-sectors", action="store_true", help="vet TCEs using every available sector of each star")
    s.add_argument("--shard", type=int, default=0); s.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    {"scan": cmd_scan, "inject": cmd_inject, "vet": cmd_vet}[a.cmd](a)
