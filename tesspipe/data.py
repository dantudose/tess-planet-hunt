"""Tier 0: data access and quality control.

Downloads TESS light curves from MAST (cached under data/mast), applies the
quality mask, records momentum-dump times (needed later to check whether
transits coincide with spacecraft events), and normalises each sector.
"""
from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import lightkurve as lk
from lightkurve.utils import TessQualityFlags

from .config import DEFAULT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAST_DIR = os.path.join(ROOT, "data", "mast")

# Preference order of light-curve products: (author, exptime seconds)
PRODUCT_PREFERENCE = [("SPOC", 120), ("SPOC", 20), ("TESS-SPOC", 200), ("TESS-SPOC", 600),
                      ("TESS-SPOC", 1800), ("QLP", 200), ("QLP", 600), ("QLP", 1800)]


@dataclass
class LCData:
    tic: int
    time: np.ndarray            # BTJD
    flux: np.ndarray            # PDCSAP, normalised per sector
    flux_err: np.ndarray
    sap_flux: np.ndarray        # SAP, normalised per sector (for robustness checks)
    sector: np.ndarray          # sector number per point
    exptime_s: float
    author: str
    sectors: list
    dump_times: np.ndarray      # momentum-dump timestamps (BTJD)
    meta: dict = field(default_factory=dict)

    @property
    def baseline(self) -> float:
        return float(self.time.max() - self.time.min())


def sector_number(mission) -> int:
    """'TESS Sector 04' -> 4; malformed / blank (some HLSPs) -> -1."""
    m = re.search(r"(\d+)\s*$", str(mission))
    return int(m.group(1)) if m else -1


def search_products(tic: int):
    return lk.search_lightcurve(f"TIC {tic}", mission="TESS")


def fetch(tic: int, sectors: list | None = None, product: tuple | None = None,
          max_sectors: int | None = None, cfg=DEFAULT) -> LCData:
    """Download and assemble the best available light-curve product for a TIC."""
    os.makedirs(MAST_DIR, exist_ok=True)
    from .util import retry
    sr = retry(lambda: search_products(tic), what="light-curve search")
    if len(sr) == 0:
        raise RuntimeError(f"No TESS light curves for TIC {tic}")
    tab = sr.table
    authors = np.array([str(a) for a in tab["author"]])
    exptimes = np.array([float(np.asarray(e)) for e in tab["exptime"]])
    secs = np.array([sector_number(m) for m in tab["mission"]])

    prefs = [product] if product else PRODUCT_PREFERENCE
    chosen = None
    for author, exp in prefs:
        sel = (authors == author) & np.isclose(exptimes, exp)
        if sectors is not None:
            sel &= np.isin(secs, sectors)
        if sel.any():
            chosen = (author, exp, np.where(sel)[0])
            break
    if chosen is None:
        raise RuntimeError(f"No matching product for TIC {tic} (sectors={sectors})")
    author, exp, idx = chosen
    # one product per sector
    _, first = np.unique(secs[idx], return_index=True)
    idx = idx[first]
    idx = idx[np.argsort(secs[idx])]
    if max_sectors is not None:
        idx = idx[:max_sectors]

    T, F, E, S, SEC, DUMPS = [], [], [], [], [], []
    for i in idx:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lc = retry(lambda: sr[int(i)].download(quality_bitmask="none", download_dir=MAST_DIR),
                       what=f"light-curve download S{secs[i]}")
        q = np.asarray(lc.quality.value if hasattr(lc.quality, "value") else lc.quality).astype(int)
        t = np.asarray(lc.time.value, float)
        DUMPS.append(t[(q & TessQualityFlags.Desat) > 0])
        good = TessQualityFlags.create_quality_mask(q, bitmask=cfg.quality_bitmask)
        if author in ("SPOC", "TESS-SPOC"):
            f = np.asarray(lc.pdcsap_flux.value, float)
            e = np.asarray(lc.pdcsap_flux_err.value, float)
            s = np.asarray(lc.sap_flux.value, float)
        else:  # QLP: flux column is the detrended-ish KSPSAP; sap_flux available
            f = np.asarray(lc.flux.value, float)
            e = np.asarray(lc.flux_err.value, float)
            s = np.asarray(lc.sap_flux.value, float) if "sap_flux" in lc.columns else f.copy()
        ok = good & np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0) & np.isfinite(s)
        if ok.sum() < 100:
            continue
        t, f, e, s = t[ok], f[ok], e[ok], s[ok]
        med, smed = np.median(f), np.median(s)
        s = s / smed
        # SAP is NOT corrected for light from other stars in the aperture; PDCSAP is (CROWDSAP = fraction
        # of aperture flux from the target). Without this, SAP depths are diluted by CROWDSAP and every
        # crowded-field planet "fails" the PDCSAP-vs-SAP robustness test (found 2026-11-28: TOI-7719.01,
        # CROWDSAP 0.728, SAP/PDCSAP depth ratio 0.73).
        crowd = lc.meta.get("CROWDSAP") if author in ("SPOC", "TESS-SPOC") else None
        if crowd is not None and np.isfinite(crowd) and 0.05 < crowd <= 1:
            s = (s - (1 - crowd)) / crowd
        T.append(t); F.append(f / med); E.append(e / med); S.append(s)
        SEC.append(np.full(t.size, secs[i]))
    if not T:
        raise RuntimeError(f"No usable data for TIC {tic}")
    order = np.argsort(np.concatenate(T))
    cat = lambda xs: np.concatenate(xs)[order]
    return LCData(tic=tic, time=cat(T), flux=cat(F), flux_err=cat(E), sap_flux=cat(S),
                  sector=cat(SEC), exptime_s=exp, author=author,
                  sectors=sorted(set(int(x) for x in np.concatenate(SEC))),
                  dump_times=np.sort(np.concatenate(DUMPS)) if DUMPS else np.array([]))
