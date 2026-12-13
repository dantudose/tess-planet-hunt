"""Tier 5: statistical false-positive probability with TRICERATOPS (Giacalone+2021).

Important: a low FPP from TESS photometry alone does NOT make a validated planet.
Validation in the literature uses FPP together with follow-up (high-resolution imaging
to exclude close companions, often ground-based photometry / spectroscopy). Without
those, the strongest label we can use is "planet candidate".
"""
from __future__ import annotations

import io
import contextlib
import os
import warnings

import numpy as np

from .config import DEFAULT
from .data import MAST_DIR
from .vet import phase_time
from .util import retry


EXPECTED_SCENARIOS = {"TP", "EB", "EBx2P", "PTP", "PEB", "PEBx2P", "STP", "SEB", "SEBx2P",
                      "DTP", "DEB", "DEBx2P", "BTP", "BEB", "BEBx2P"}


class _GaiaVizierShim:
    """Stands in for astroquery.gaia.Gaia inside TRICERATOPS when the ESA archive is down:
    answers its field-star ADQL query from VizieR's Gaia DR3 copy (CDS or CfA mirror)."""
    ROW_LIMIT = -1

    def launch_job(self, adql, verbose=False):
        import re
        from astropy.coordinates import SkyCoord
        from astropy.table import Table
        import astropy.units as u
        from .context import vizier_query
        m = re.search(r"CIRCLE\('ICRS',\s*([-\d.eE]+),\s*([-\d.eE]+),\s*([-\d.eE]+)\)", adql)
        g = re.search(r"phot_g_mean_mag\s*<\s*([-\d.eE]+)", adql)
        ra, dec, rad = map(float, m.groups())
        glim = float(g.group(1)) if g else 21.0
        r = vizier_query(SkyCoord(ra * u.deg, dec * u.deg), rad * 3600.0, "I/355/gaiadr3",
                         columns=["Gmag", "BPmag", "RPmag", "Plx", "RPlx"], column_filters={"Gmag": f"<{glim}"})
        t = r[0] if len(r) else Table(names=["Gmag", "BPmag", "RPmag", "Plx", "RPlx"])
        out = Table()
        out["phot_g_mean_mag"] = t["Gmag"]; out["phot_bp_mean_mag"] = t["BPmag"]
        out["phot_rp_mean_mag"] = t["RPmag"]; out["parallax"] = t["Plx"]; out["parallax_over_error"] = t["RPlx"]
        class _Job:
            def get_results(self_inner):
                return out
        return _Job()

    launch_job_async = launch_job


@contextlib.contextmanager
def _gaia_backend():
    """Use the real ESA archive if it answers; otherwise patch in the VizieR shim."""
    from . import context as ctxmod
    import astroquery.gaia as ag
    if not ctxmod._ESA_DOWN:
        yield "ESA Gaia archive"
        return
    orig = ag.Gaia
    ag.Gaia = _GaiaVizierShim()
    try:
        yield "VizieR I/355/gaiadr3 (ESA archive down)"
    finally:
        ag.Gaia = orig


def fill_target_params(target, star, plx):
    """TRICERATOPS gives up on a target without mass, radius, Teff and parallax. Supply the values this pipeline
    already uses (TIC, else Gaia DR3) -- never for values the TIC has, and never invented ones. Where TRICERATOPS
    estimated a target value from photometry, the pipeline's value replaces it."""
    idx = target.stars.index[0]
    est = str(target.stars.loc[idx].get("params_estimated", "") or "")
    used = []
    for col, v in (("mass", (star or {}).get("M")), ("rad", (star or {}).get("R")), ("Teff", (star or {}).get("Teff")), ("plx", plx)):
        have = target.stars.loc[idx, col]
        if v is None or not np.isfinite(v) or v <= 0:
            continue
        if not np.isfinite(have) or col in est:
            target.stars.loc[idx, col] = float(v); used.append(col)
    return used


def run_triceratops(tic, sectors, apertures, depth, P, t0, T14, t, f, e, exptime_s,
                    cfg=DEFAULT, log=print, star=None, plx=np.nan):
    """apertures: list (one per sector) of arrays of [column, row] CCD pixels."""
    import triceratops.triceratops as tr
    workdir = os.path.join(MAST_DIR, "..", "triceratops")
    os.makedirs(workdir, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(workdir)          # TRICERATOPS writes its background-population CSV to the cwd
    try:
        buf = io.StringIO()
        with _gaia_backend() as backend, warnings.catch_warnings(), contextlib.redirect_stdout(buf):
            warnings.simplefilter("ignore")
            def _build():
                tg = tr.target(ID=int(tic), sectors=np.array(sectors), search_radius=10,
                               lightkurve_cache_dir=MAST_DIR)
                # TRICERATOPS swallows a failed TessCut download and carries on with fewer sectors, so the
                # apertures would be paired with the wrong sector (or index past the end). Retry, else fail.
                if len(tg.pix_coords) != len(sectors):
                    raise RuntimeError(f"TessCut returned {len(tg.pix_coords)} of {len(sectors)} sectors")
                return tg
            target = retry(_build, what="TRICERATOPS set-up", log=log)
            filled = fill_target_params(target, star, plx)
            if filled:
                log(f"    TRICERATOPS target parameters from the pipeline (TIC/Gaia DR3): {filled}")
            target.calc_depths(tdepth=float(depth), all_ap_pixels=apertures)
        log(f"    background population from {backend}; trilegal_fname={target.trilegal_fname}")
        if not isinstance(target.trilegal_fname, str):
            log("    TRICERATOPS has NO background population -> blended scenarios would be skipped. Not reporting an FPP.")
            return dict(complete=False, note="background population unavailable; FPP not computed",
                        meets_statistical_threshold=False, FPP=np.nan, FPP_std=np.nan, NFPP=np.nan, NFPP_std=np.nan)
        return _run_probs(target, tic, depth, P, t0, T14, t, f, e, exptime_s, cfg, log)
    finally:
        os.chdir(cwd)


def _run_probs(target, tic, depth, P, t0, T14, t, f, e, exptime_s, cfg, log):
    # phase-folded data within +-1.5 T14, binned to ~ T14/30 to keep the likelihood tractable
    pt = phase_time(t, P, t0)
    sel = np.abs(pt) < 1.5 * T14
    x, y = pt[sel], f[sel]
    nb = 80
    edges = np.linspace(-1.5 * T14, 1.5 * T14, nb + 1)
    idx = np.digitize(x, edges) - 1
    xb = np.array([x[idx == i].mean() for i in range(nb) if np.any(idx == i)])
    yb = np.array([y[idx == i].mean() for i in range(nb) if np.any(idx == i)])
    nper = np.array([np.sum(idx == i) for i in range(nb) if np.any(idx == i)])
    err = float(np.std(y[np.abs(x) > 0.6 * T14]) / np.sqrt(np.median(nper)))
    fpps, nfpps, tables = [], [], []
    for k in range(cfg.triceratops_runs):
        np.random.seed(100 + k)
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            target.calc_probs(time=xb, flux_0=yb, flux_err_0=err, P_orb=float(P), parallel=True,
                              exptime=exptime_s / 86400.0, verbose=0)
        fpps.append(float(target.FPP)); nfpps.append(float(target.NFPP))
        tables.append(target.probs[["ID", "scenario", "prob"]].copy())
        log(f"    TRICERATOPS run {k+1}: FPP={target.FPP:.4f} NFPP={target.NFPP:.5f}")
    present = set(tables[-1]["scenario"].astype(str))
    missing = sorted(EXPECTED_SCENARIOS - present)
    if missing:
        log(f"    TRICERATOPS scenarios missing: {missing} -> FPP would be biased low. Not reporting it.")
        return dict(complete=False, note=f"scenarios missing: {missing}", meets_statistical_threshold=False,
                    FPP=np.nan, FPP_std=np.nan, NFPP=np.nan, NFPP_std=np.nan)
    probs = tables[-1].copy()
    probs["prob"] = np.mean([tb["prob"].values for tb in tables], axis=0)
    fpp, nfpp = float(np.mean(fpps)), float(np.mean(nfpps))
    return dict(complete=True, FPP=fpp, FPP_std=float(np.std(fpps)), NFPP=nfpp, NFPP_std=float(np.std(nfpps)),
                runs=cfg.triceratops_runs, top_scenarios=probs.sort_values("prob", ascending=False).head(8)
                .assign(ID=lambda d: d["ID"].astype(str)).to_dict("records"),
                n_nearby_stars=int(len(target.stars)),
                meets_statistical_threshold=bool(fpp < cfg.fpp_validated and nfpp < cfg.nfpp_validated),
                binned=dict(x=xb, y=yb, err=err))
