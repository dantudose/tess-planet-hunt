"""Tier 1: periodic transit search with two independent algorithms (TLS and BLS)."""
from __future__ import annotations

import warnings

import numpy as np
from astropy.timeseries import BoxLeastSquares
from transitleastsquares import transitleastsquares, catalog_info, transit_mask

from .config import DEFAULT
from .detrend import bin_lc

BLS_DURATIONS = np.array([0.03, 0.045, 0.06, 0.08, 0.11, 0.15, 0.2, 0.27, 0.35])  # days


def stellar_params(tic: int) -> dict:
    """Limb darkening + mass/radius from TIC via TLS's catalog helper. Falls back to Sun-like."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ab, m, mmin, mmax, r, rmin, rmax = catalog_info(TIC_ID=int(tic))
        ok = lambda x: x is not None and np.isfinite(x) and x > 0
        if not (ok(m) and ok(r)):
            raise ValueError
        return dict(ab=tuple(ab), M=float(m), M_lo=float(mmin) if ok(mmin) else 0.1 * m,
                    M_hi=float(mmax) if ok(mmax) else 0.1 * m, R=float(r),
                    R_lo=float(rmin) if ok(rmin) else 0.1 * r, R_hi=float(rmax) if ok(rmax) else 0.1 * r,
                    source="TIC")
    except Exception:
        return dict(ab=(0.4, 0.2), M=1.0, M_lo=0.3, M_hi=0.3, R=1.0, R_lo=0.3, R_hi=0.3, source="default")


def count_transits_with_data(time, period, t0, duration, cadence_days, min_cov=0.5):
    """Number of epochs where >= min_cov of the expected in-transit cadences are present."""
    epochs = np.round((time - t0) / period)
    phase_t = time - (t0 + epochs * period)
    intr = np.abs(phase_t) < duration / 2
    expected = max(duration / cadence_days, 1.0)
    e, c = np.unique(epochs[intr], return_counts=True)
    good = e[c >= min_cov * expected]
    return int(good.size), good.astype(int)


def _period_relation(p1, p2, tol):
    for r, name in [(1, "same"), (2, "2x"), (0.5, "1/2x"), (3, "3x"), (1 / 3, "1/3x")]:
        if abs(p1 / p2 - r) / r < tol:
            return name
    return "none"


def run_bls(t, y, dy, pmin, pmax, oversample=3):
    bls = BoxLeastSquares(t, y, dy)
    durs = BLS_DURATIONS[BLS_DURATIONS < 0.5 * pmin + 0.15]
    baseline = t.max() - t.min()
    # frequency grid uniform in frequency, step set by shortest duration
    fmin, fmax = 1 / pmax, 1 / pmin
    df = durs.min() / (oversample * baseline ** 2)
    nf = int(min((fmax - fmin) / df, 3_000_000))
    freq = np.linspace(fmin, fmax, nf)
    periods = np.sort(1 / freq)
    res = bls.power(periods, durs, objective="snr")
    p_d = np.asarray(res.power)
    # standard signal detection efficiency on the raw spectrum (peak picked from raw power;
    # median-filter flattening was found to mis-pick the peak for deep signals)
    i = int(np.argmax(p_d))
    sde = float((p_d[i] - p_d.mean()) / p_d.std())
    return dict(period=float(res.period[i]), t0=float(res.transit_time[i]),
                duration=float(res.duration[i]), depth=float(res.depth[i]), sde=sde,
                periods=np.asarray(res.period), power=p_d)


def run_tls(t, y, dy, star, pmin, pmax, oversample=3, threads=8):
    model = transitleastsquares(t, y, dy, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = model.power(period_min=pmin, period_max=pmax, u=list(star["ab"]),
                        R_star=star["R"], R_star_min=max(star["R"] - 3 * star["R_lo"], 0.08),
                        R_star_max=star["R"] + 3 * star["R_hi"],
                        M_star=star["M"], M_star_min=max(star["M"] - 3 * star["M_lo"], 0.08),
                        M_star_max=star["M"] + 3 * star["M_hi"],
                        oversampling_factor=oversample, duration_grid_step=1.07,
                        use_threads=threads, show_progress_bar=False)
    return r


def search(lcd_time, flat, err, cadence_days, tic, cfg=DEFAULT, star=None, log=print):
    """Iterative TLS search with BLS cross-check. Returns (signals, star)."""
    star = star or stellar_params(tic)
    t, y, dy = np.asarray(lcd_time), np.asarray(flat), np.asarray(err)
    ok = np.isfinite(y)
    t, y, dy = t[ok], y[ok], dy[ok]
    baseline = t.max() - t.min()
    pmax = min(cfg.period_max_days, baseline / (cfg.min_transits - 1))
    pmin = cfg.period_min_days
    signals = []
    for k in range(cfg.max_planets_per_star):
        tb, yb, eb = bin_lc(t, y, dy, cfg.search_bin_minutes / 1440.0) if cfg.search_bin_minutes * 60 > cadence_days * 86400 * 1.5 else (t, y, dy)
        log(f"  [search {k+1}] {len(tb)} pts, P={pmin:.2f}-{pmax:.2f} d")
        r = run_tls(tb, yb, eb, star, pmin, pmax)
        b = run_bls(tb, yb, eb, pmin, pmax)
        if not np.isfinite(r.SDE) or r.period is None or not np.isfinite(r.period):
            break
        rel = _period_relation(r.period, b["period"], cfg.bls_tls_period_tol)
        ntr, epochs = count_transits_with_data(t, r.period, r.T0, r.duration, cadence_days)
        sysp = any(abs(r.period / sp - 1) < cfg.systematic_period_tol for sp in cfg.systematic_periods)
        sig = dict(index=k + 1, period=float(r.period), period_err=float(r.period_uncertainty),
                   t0=float(r.T0), duration=float(r.duration), depth=float(1 - r.depth),
                   sde=float(r.SDE), snr=float(r.snr), rp_rs_tls=float(r.rp_rs),
                   n_transits=ntr, epochs=epochs.tolist(),
                   bls_period=b["period"], bls_sde=b["sde"], bls_depth=b["depth"],
                   bls_relation=rel, near_systematic_period=bool(sysp),
                   tls_odd_even_mismatch=float(r.odd_even_mismatch),
                   periodogram=dict(tls_p=np.asarray(r.periods), tls_sde=np.asarray(r.power),
                                    bls_p=b["periods"], bls_sde=b["power"]))
        # Is this the same period (or a harmonic) as an earlier signal? Then it is most likely that
        # signal's secondary eclipse, a residual, or an alias -- NOT an independent planet.
        sig["related_to"] = None
        for prev in signals:
            relp = _period_relation(sig["period"], prev["period"], 0.003)
            if relp != "none":
                ph = ((sig["t0"] - prev["t0"]) / prev["period"]) % 1.0
                sig["related_to"] = dict(signal=prev["index"], relation=relp, phase_offset=float(ph))
                break
        passed = (sig["sde"] >= cfg.sde_min and sig["snr"] >= cfg.snr_min and ntr >= cfg.min_transits)
        sig["tier1_detected"] = bool(passed)
        log(f"    TLS P={r.period:.5f} SDE={r.SDE:.1f} SNR={r.snr:.1f} depth={1e6*(1-r.depth):.0f}ppm "
            f"Ntr={ntr} | BLS P={b['period']:.5f} SDE={b['sde']:.1f} rel={rel} -> {'DETECTED' if passed else 'below threshold'}"
            + (f"  [related to signal {sig['related_to']['signal']}: {sig['related_to']['relation']}, phase {sig['related_to']['phase_offset']:.3f}]" if sig["related_to"] else ""))
        if r.SDE < cfg.sde_min:
            break   # nothing significant left; stop searching
        signals.append(sig)
        m = transit_mask(t, r.period, 2.5 * r.duration, r.T0)
        t, y, dy = t[~m], y[~m], dy[~m]
        if len(t) < 500:
            break
    return signals, star
