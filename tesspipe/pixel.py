"""Tier 3: pixel-level vetting -- is the transit on the target star?

TESS pixels are 21" wide, so several stars often share the photometric aperture.
A deep eclipse on a faint neighbour can mimic a shallow transit on the target.
Tests:
  1. Difference image (out-of-transit minus in-transit). Its light centroid marks the
     source of the dimming; compare with the Gaia position of the target.
  2. Aperture-size test: if depth grows with aperture size, the source is off-target.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import lightkurve as lk
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import optimize, ndimage

from .config import DEFAULT
from .data import MAST_DIR, sector_number
from .vet import phase_time, epoch_of

PIX_ARCSEC = 21.0
WCS_SYS_PX = 0.1    # systematic centroid / WCS floor in pixels (~2"), Kepler-DV-like


def _gauss2d(p, X, Y):
    amp, x0, y0, s, bg = p
    return amp * np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * s ** 2)) + bg


def fit_centroid(img, guess=None):
    ny, nx = img.shape
    Y, X = np.mgrid[0:ny, 0:nx]
    good = np.isfinite(img)
    if guess is None:
        sm = ndimage.gaussian_filter(np.nan_to_num(img), 0.7)
        y0, x0 = np.unravel_index(np.argmax(sm), sm.shape)
    else:
        x0, y0 = guess
    p0 = [np.nanmax(img) - np.nanmedian(img), x0, y0, 1.0, np.nanmedian(img)]
    res = optimize.least_squares(lambda p: (_gauss2d(p, X, Y) - img)[good], p0,
                                 bounds=([0, -0.5, -0.5, 0.4, -np.inf], [np.inf, nx - 0.5, ny - 0.5, 4.0, np.inf]))
    return float(res.x[1]), float(res.x[2])


def _download_tpfs(tic, sectors, max_n):
    from .util import retry
    sr = retry(lambda: lk.search_targetpixelfile(f"TIC {tic}", mission="TESS", author="SPOC"), what="TPF search")
    if len(sr) == 0:
        sr = lk.search_tesscut(f"TIC {tic}")
    out = []
    secs = [sector_number(m) for m in sr.table["mission"]]
    for s in [s for s in sectors if s in secs][:max_n]:
        i = secs.index(s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from .util import retry
            kw = {"cutout_size": 11} if "TESScut" in str(sr.table["author"][i]) else {}
            tpf = retry(lambda: sr[i].download(quality_bitmask="hard", download_dir=MAST_DIR, **kw),
                        what=f"TPF download S{s}")
        if tpf is not None:
            out.append((s, tpf))
    return out


def _epoch_images(tpf, P, t0, T14):
    t = tpf.time.value
    cube = np.asarray(tpf.flux.value, float)
    good = np.all(np.isfinite(cube.reshape(len(t), -1)), axis=1) | (np.isfinite(cube.reshape(len(t), -1)).mean(1) > 0.9)
    t, cube = t[good], cube[good]
    pt = phase_time(t, P, t0)
    ep = epoch_of(t, P, t0)
    intr = np.abs(pt) < 0.35 * T14                         # central part of the transit only
    oot = (np.abs(pt) > 0.75 * T14) & (np.abs(pt) < 0.75 * T14 + T14)   # local flanks, same epoch
    diffs, oots, eps = [], [], []
    for k in np.unique(ep[intr]):
        a = intr & (ep == k); b = oot & (ep == k)
        if a.sum() < 3 or b.sum() < 6:
            continue
        o = np.nanmean(cube[b], axis=0)
        diffs.append(o - np.nanmean(cube[a], axis=0)); oots.append(o); eps.append(k)
    return np.array(diffs), np.array(oots), eps


def _aperture_depths(tpf, P, t0, T14):
    t = tpf.time.value
    cube = np.asarray(tpf.flux.value, float)
    pm = tpf.pipeline_mask.copy()
    if pm.sum() == 0:
        med = np.nanmedian(cube, axis=0)
        pm = med > np.nanpercentile(med, 85)
    med = np.nanmedian(cube, axis=0)
    vals = np.where(pm, med, -np.inf)
    order = np.argsort(vals.ravel())[::-1]
    small = np.zeros_like(pm); small.ravel()[order[:min(4, pm.sum())]] = True
    large = ndimage.binary_dilation(pm, iterations=1)
    pt = phase_time(t, P, t0); ep = epoch_of(t, P, t0)
    intr = np.abs(pt) < 0.35 * T14
    oot = (np.abs(pt) > 0.75 * T14) & (np.abs(pt) < 0.75 * T14 + T14)
    out = {}
    for name, ap in [("small", small), ("pipeline", pm), ("large", large)]:
        lc = np.nansum(cube[:, ap], axis=1)
        d = []
        for k in np.unique(ep[intr]):
            a = intr & (ep == k); b = oot & (ep == k)
            if a.sum() >= 3 and b.sum() >= 6:
                ob = np.mean(lc[b]); d.append((ob - np.mean(lc[a])) / ob)
        d = np.array(d)
        if len(d) >= 2:
            out[name] = dict(depth_ppm=float(d.mean() * 1e6), err_ppm=float(d.std(ddof=1) / np.sqrt(len(d)) * 1e6),
                             npix=int(ap.sum()), n=int(len(d)))
    return out, dict(small=small, pipeline=pm, large=large)


def pixel_vet(tic, sectors, P, t0, T14, target_radec, neighbours=None, capable=None, cfg=DEFAULT,
              n_boot=200, log=print, rng=None, tmag=None):
    rng = rng or np.random.default_rng(7)
    tpfs = _download_tpfs(tic, sectors, cfg.max_tpf_sectors)
    if not tpfs:
        return dict(passed=None, note="no target pixel files available")
    tc = SkyCoord(target_radec[0] * u.deg, target_radec[1] * u.deg)
    per_sector = []
    for s, tpf in tpfs:
        diffs, oots, eps = _epoch_images(tpf, P, t0, T14)
        if len(diffs) < 2:
            continue
        D = np.nanmean(diffs, axis=0); O = np.nanmean(oots, axis=0)
        tx, ty = tpf.wcs.world_to_pixel(tc)
        tx, ty = float(tx), float(ty)
        try:
            dx, dy = fit_centroid(D, guess=(tx, ty))
            ox, oy = fit_centroid(O, guess=(tx, ty))
        except Exception as ex:
            log(f"    sector {s}: centroid fit failed ({ex})"); continue
        bx, by = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, len(diffs), len(diffs))
            try:
                x, y = fit_centroid(np.nanmean(diffs[idx], axis=0), guess=(dx, dy))
                bx.append(x); by.append(y)
            except Exception:
                pass
        sx = np.hypot(np.std(bx), WCS_SYS_PX); sy = np.hypot(np.std(by), WCS_SYS_PX)
        # sky offset of difference-image centroid from target
        dsky = tpf.wcs.pixel_to_world(dx, dy)
        osky = tpf.wcs.pixel_to_world(ox, oy)
        dra = ((dsky.ra - tc.ra) * np.cos(tc.dec.radian)).to(u.arcsec).value
        ddec = (dsky.dec - tc.dec).to(u.arcsec).value
        off_px = np.hypot(dx - tx, dy - ty)
        sig = np.hypot((dx - tx) / sx, (dy - ty) / sy)
        ap, masks = _aperture_depths(tpf, P, t0, T14)
        per_sector.append(dict(sector=s, n_transits=len(diffs), target_px=(tx, ty), diff_px=(dx, dy),
                               oot_px=(ox, oy), err_px=(float(sx), float(sy)),
                               offset_px=float(off_px), offset_arcsec=float(off_px * PIX_ARCSEC),
                               offset_sigma=float(sig), dra_arcsec=float(dra), ddec_arcsec=float(ddec),
                               err_arcsec=float(np.hypot(sx, sy) / np.sqrt(2) * PIX_ARCSEC),
                               oot_minus_target_arcsec=float(osky.separation(tc).arcsec),
                               aperture=ap, diff_img=D, oot_img=O, wcs=tpf.wcs,
                               aperture_masks=masks, column=int(tpf.column), row=int(tpf.row)))
        log(f"    sector {s}: {len(diffs)} transits, diff-centroid offset {off_px*PIX_ARCSEC:.1f}\" ({sig:.1f} sigma); "
            f"aperture depths " + ", ".join(f"{k}={v['depth_ppm']:.0f}+-{v['err_ppm']:.0f}" for k, v in ap.items()))
    if not per_sector:
        return dict(passed=None, note="not enough in-transit frames in TPFs")
    # combine sectors (sky-frame offsets, inverse-variance weighted)
    w = np.array([1 / p["err_arcsec"] ** 2 for p in per_sector])
    dra = np.sum(w * [p["dra_arcsec"] for p in per_sector]) / w.sum()
    ddec = np.sum(w * [p["ddec_arcsec"] for p in per_sector]) / w.sum()
    err = 1 / np.sqrt(w.sum())
    off = float(np.hypot(dra, ddec)); sig = float(off / err)
    centroid_fail = bool(sig > cfg.centroid_offset_sigma_max and off > cfg.centroid_offset_arcsec_floor)
    # which Gaia sources are consistent with the difference-image centroid?
    consistent = []
    if neighbours is not None and len(neighbours):
        csky = SkyCoord((tc.ra.deg + dra / 3600 / np.cos(tc.dec.radian)) * u.deg, (tc.dec.deg + ddec / 3600) * u.deg)
        ns = SkyCoord(neighbours["ra_ep"].values * u.deg, neighbours["dec_ep"].values * u.deg)
        sep = csky.separation(ns).arcsec
        r3 = max(3 * err, cfg.centroid_offset_arcsec_floor)
        for i in np.where(sep < r3)[0]:
            row = neighbours.iloc[i]
            consistent.append(dict(source_id=str(row["source_id"]), G=float(row["phot_g_mean_mag"]),
                                   sep_from_centroid=float(sep[i]), sep_from_target=float(row["sep"])))
    # aperture test (directional): depth growing with aperture => off-target
    ap_flags = []
    for p in per_sector:
        a = p["aperture"]
        if "small" in a and "large" in a:
            dd = a["large"]["depth_ppm"] - a["small"]["depth_ppm"]
            ee = np.hypot(a["large"]["err_ppm"], a["small"]["err_ppm"])
            ap_flags.append(_t_sigma(dd / ee, _n_transits(a, p)) > cfg.aperture_depth_sigma_max)
    aperture_fail = bool(np.mean(ap_flags) > 0.5) if ap_flags else False
    out = dict(per_sector=per_sector, combined=dict(dra_arcsec=float(dra), ddec_arcsec=float(ddec),
               offset_arcsec=off, err_arcsec=float(err), sigma=sig),
               sources_consistent_with_centroid=consistent, centroid_passed=not centroid_fail,
               aperture_passed=not aperture_fail, passed=bool(not centroid_fail and not aperture_fail))
    if tmag is not None and np.isfinite(tmag) and tmag < cfg.saturation_tmag:
        # Saturated core pixels bleed along columns: centroids and the small (4-pixel) aperture are not
        # meaningful. The pipeline -> large comparison still is: enlarging the aperture can only add target
        # flux (constant depth) or other stars' flux (shallower depth); a DEEPER signal in the larger
        # aperture means the extra pixels hold an eclipsing source. (pi Men c: 299 vs 299 ppm -> PASS.)
        sat = saturated_aperture_check(per_sector, cfg)
        out.update(passed=None, centroid_passed=None, aperture_passed=sat["passed"], saturated_aperture=sat,
                   note=f"target saturated (Tmag {tmag:.1f} < {cfg.saturation_tmag}): centroid and small-aperture "
                        f"tests not valid; pipeline-vs-large aperture test {sat['summary']}")
    return out


def _n_transits(a, p):
    ns = [v.get("n") for v in a.values() if isinstance(v, dict) and v.get("n")]
    return int(min(ns)) if ns else int(p.get("n_transits", 30))


def _t_sigma(z, n):
    """Aperture-depth errors are estimated from the scatter of only n transits, so z follows Student-t with
    n-1 degrees of freedom, not a Gaussian. Convert to the equivalent Gaussian sigma (found 2026-11-28:
    confirmed planet HD 15337 b failed at 't = 3.1' with 4 transits, which is p ~ 0.03 one-sided)."""
    from scipy import stats
    if not np.isfinite(z) or n < 2:
        return 0.0
    return float(stats.norm.isf(stats.t.sf(z, df=n - 1)))


def saturated_aperture_check(per_sector, cfg=DEFAULT):
    """One-sided: is the depth in the dilated aperture significantly AND substantially deeper than in the
    pipeline aperture? Majority vote over sectors. Returns passed=None if no sector has both apertures."""
    votes, parts = [], []
    for p in per_sector:
        a = p.get("aperture", {})
        if "pipeline" in a and "large" in a and a["pipeline"]["depth_ppm"] > 0:
            dp, dl = a["pipeline"]["depth_ppm"], a["large"]["depth_ppm"]
            z = _t_sigma((dl - dp) / np.hypot(a["pipeline"]["err_ppm"], a["large"]["err_ppm"]), _n_transits(a, p))
            rel = dl / dp - 1
            votes.append(bool(z > cfg.aperture_depth_sigma_max and rel > cfg.saturated_aperture_rel_min))
            parts.append(f"S{p['sector']}: {dp:.0f} -> {dl:.0f} ppm ({z:+.1f} sigma, {100 * rel:+.0f}%)")
    if not votes:
        return dict(passed=None, summary="not possible (aperture depths unavailable)")
    fail = bool(np.mean(votes) > 0.5)
    return dict(passed=not fail, summary=("FAIL" if fail else "PASS") + " [" + "; ".join(parts) + "]")
