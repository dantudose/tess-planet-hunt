"""Tier 2: light-curve vetting.

Priority (per the Cool Worlds critique): once >=3 strictly periodic transits are seen,
periodicity is not the main worry. The main worries are astrophysical false positives:
  - eclipsing binaries (odd/even depth difference, secondary eclipse, V shape)
  - grazing geometry and companions too large to be planets
  - blends / hierarchical triples (transit-derived stellar density inconsistent with the star)
plus instrumental coincidences (momentum dumps) and sensitivity to analysis choices.
"""
from __future__ import annotations

import numpy as np
import setuptools  # noqa: F401  (provides distutils shim needed by batman on py3.12)
import batman
import emcee
from scipy import optimize, stats

from .config import DEFAULT
from .detrend import detrend, clean_outliers

G = 6.674e-11
RSUN_REARTH = 109.076
RJUP_REARTH = 11.209


# ------------------------------------------------------------------ helpers
def phase_time(t, P, t0):
    """Time from nearest mid-transit (days)."""
    return (t - t0 + 0.5 * P) % P - 0.5 * P


def epoch_of(t, P, t0):
    return np.round((t - t0) / P).astype(int)


def a_rs_from_rho(rho_gcc, P_days):
    return ((G * rho_gcc * 1000.0 * (P_days * 86400.0) ** 2) / (3 * np.pi)) ** (1 / 3)


def rho_from_a_rs(a_rs, P_days):
    return 3 * np.pi * a_rs ** 3 / (G * (P_days * 86400.0) ** 2) / 1000.0


def red_noise_beta(t, resid, duration, cadence):
    """Time-averaging beta (Winn+2008): how much the scatter at transit-duration timescales
    exceeds the white-noise expectation. >=1 by construction."""
    if t.size < 20:          # e.g. fitted duration comparable to the period: nothing out of transit
        return 1.0
    s1 = np.std(resid)
    betas = []
    for scale in (0.5, 1.0, 2.0):
        w = scale * duration
        n_exp = max(w / cadence, 1)
        if n_exp < 2:
            continue
        edges = np.arange(t.min(), t.max() + w, w)
        idx = np.digitize(t, edges)
        u, inv, cnt = np.unique(idx, return_inverse=True, return_counts=True)
        means = np.bincount(inv, resid) / cnt
        good = cnt >= 0.7 * n_exp
        M = good.sum()
        if M < 5:
            continue
        sN = np.std(means[good])
        expect = s1 / np.sqrt(np.mean(cnt[good])) * np.sqrt(M / (M - 1))
        betas.append(sN / expect)
    return float(max(1.0, np.median(betas))) if betas else 1.0


# ------------------------------------------------------------------ transit model + MCMC
class TransitFit:
    """Circular-orbit transit fit. Parameters: t0, P, rp, b, log10(rho*[g/cc]), q1, q2, f0, ln_jitter."""
    names = ["t0", "P", "rp", "b", "log_rho", "q1", "q2", "f0", "ln_jit"]

    def __init__(self, t, f, e, P, t0, duration, exptime_s, P_err=None):
        self.t, self.f, self.e = t, f, e
        self.P0, self.t00, self.dur = P, t0, duration
        self.P_win = max(5 * (P_err or 0), 2e-4 * P)
        self.params = batman.TransitParams()
        p = self.params
        p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = t0, P, 0.1, 15, 89, 0.0, 90.0
        p.limb_dark, p.u = "quadratic", [0.4, 0.2]
        ss = int(np.ceil(exptime_s / 120.0))
        kw = dict(supersample_factor=ss, exp_time=exptime_s / 86400.0) if ss > 1 else {}
        self.m = batman.TransitModel(p, t, **kw)

    def model(self, th):
        t0, P, rp, b, lrho, q1, q2, f0, _ = th
        a = a_rs_from_rho(10 ** lrho, P)
        if b >= a:
            return None
        p = self.params
        p.t0, p.per, p.rp, p.a = t0, P, rp, a
        p.inc = np.degrees(np.arccos(b / a))
        sq = np.sqrt(q1)
        p.u = [2 * sq * q2, sq * (1 - 2 * q2)]
        return f0 * self.m.light_curve(p)

    def lnprob(self, th):
        t0, P, rp, b, lrho, q1, q2, f0, lj = th
        if not (abs(t0 - self.t00) < 0.5 * self.dur and abs(P - self.P0) < self.P_win
                and 1e-3 < rp < 0.9 and 0 <= b < 1 + rp and -3 < lrho < 2.5
                and 0 < q1 < 1 and 0 < q2 < 1 and 0.9 < f0 < 1.1 and -15 < lj < -2):
            return -np.inf
        mod = self.model(th)
        if mod is None:
            return -np.inf
        s2 = self.e ** 2 + np.exp(2 * lj)
        return -0.5 * np.sum((self.f - mod) ** 2 / s2 + np.log(s2))

    def run(self, rho_guess, depth_guess, cfg=DEFAULT, seed=42):
        rng = np.random.default_rng(seed)
        x0 = np.array([self.t00, self.P0, np.sqrt(max(depth_guess, 1e-5)), 0.3,
                       np.log10(max(rho_guess, 1e-3)), 0.36, 0.3, 1.0, np.log(np.std(self.f) * 0.1 + 1e-6)])
        nll = lambda x: -self.lnprob(x) if np.isfinite(self.lnprob(x)) else 1e25
        best = x0
        for b0 in (0.1, 0.5, 0.85):
            x = x0.copy(); x[3] = b0
            r = optimize.minimize(nll, x, method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-7, fatol=1e-3))
            if r.fun < nll(best):
                best = r.x
        nw, nd = cfg.mcmc_walkers, len(best)
        scales = np.array([1e-4, 1e-6, 1e-3, 0.02, 0.02, 0.02, 0.02, 1e-5, 0.1])
        p0 = []
        while len(p0) < nw:
            trial = best + scales * rng.standard_normal(nd)
            trial[3] = abs(trial[3])
            if np.isfinite(self.lnprob(trial)):
                p0.append(trial)
        sampler = emcee.EnsembleSampler(nw, nd, self.lnprob)
        sampler.run_mcmc(np.array(p0), cfg.mcmc_steps, progress=False)
        chain = sampler.get_chain(discard=cfg.mcmc_burn, thin=5, flat=True)
        lp = sampler.get_log_prob(discard=cfg.mcmc_burn, thin=5, flat=True)
        self.chain, self.best = chain, chain[np.argmax(lp)]
        self.acc = float(np.mean(sampler.acceptance_fraction))
        return chain


def summarize_fit(fit: TransitFit, star: dict, cfg=DEFAULT, rng=None) -> dict:
    rng = rng or np.random.default_rng(1)
    c = fit.chain
    t0, P, rp, b, lrho, q1, q2 = (c[:, i] for i in range(7))
    rho = 10 ** lrho
    a = a_rs_from_rho(rho, P)
    inc = np.degrees(np.arccos(np.clip(b / a, 0, 1)))
    arg = np.sqrt(np.clip((1 + rp) ** 2 - b ** 2, 0, None)) / (a * np.sin(np.radians(inc)))
    T14 = P / np.pi * np.arcsin(np.clip(arg, 0, 1))
    R = star.get("R", np.nan); eR = star.get("e_R", np.nan)
    if not np.isfinite(eR):
        eR = 0.1 * R
    Rs = R + eR * rng.standard_normal(len(rp))
    Rp_re = rp * Rs * RSUN_REARTH
    q = lambda x: [float(np.nanpercentile(x, 16)), float(np.nanpercentile(x, 50)), float(np.nanpercentile(x, 84))]
    out = dict(t0=q(t0), P=q(P), rp_rs=q(rp), b=q(b), rho_gcc=q(rho), a_rs=q(a), inc_deg=q(inc),
               T14_h=q(T14 * 24), Rp_earth=q(Rp_re), Rp_jup=q(Rp_re / RJUP_REARTH),
               depth_ppm=q(rp ** 2 * 1e6), p_grazing=float(np.mean(b > 1 - rp)),
               acceptance=fit.acc, best=dict(zip(TransitFit.names, map(float, fit.best))))
    # stellar density comparison
    if np.isfinite(star.get("rho", np.nan)):
        rs = star["rho"] + star["e_rho"] * rng.standard_normal(len(rho))
        rs = np.clip(rs, 1e-3, None)
        ratio = rho / rs
        lo, hi = cfg.density_ratio_bounds
        out["density_ratio"] = q(ratio)
        out["p_density_too_low"] = float(np.mean(ratio < lo))
        out["p_density_too_high"] = float(np.mean(ratio > hi))
    return out


# ------------------------------------------------------------------ template-scaling depth tests
def model_depth(fit: TransitFit) -> float:
    """Actual maximum flux deficit of the best-fit model (differs from rp^2 for grazing / limb-darkened)."""
    p = fit.params
    tt = np.linspace(fit.best[0] - 0.02 * fit.best[1], fit.best[0] + 0.02 * fit.best[1], 801)
    m = batman.TransitModel(p, tt)
    sub = TransitFit.__new__(TransitFit); sub.__dict__.update(fit.__dict__); sub.m = m
    return float(np.max(1.0 - sub.model(fit.best) / fit.best[7]))


def _template(fit: TransitFit):
    return 1.0 - fit.model(fit.best) / fit.best[7]   # flux deficit, >=0


def scaled_depths(t, f, e, fit: TransitFit, groups, beta=1.0):
    """For each group (array of bool masks), best-fit scale of the transit template.
    Returns list of (scale, sigma). Scale 1 == fitted depth."""
    d = _template(fit)
    y = 1.0 - f / fit.best[7]
    w = 1.0 / (e ** 2 + np.exp(2 * fit.best[8]))
    out = []
    for g in groups:
        den = np.sum(w[g] * d[g] ** 2)
        if den <= 0:
            out.append((np.nan, np.nan)); continue
        out.append((float(np.sum(w[g] * y[g] * d[g]) / den), float(beta / np.sqrt(den))))
    return out


def well_covered_epochs(t, P, t0, T14, cfg=DEFAULT):
    """Epochs whose transit is well sampled: >= min_transit_coverage of the in-transit cadences present AND
    out-of-transit baseline on both sides. Transits at gap edges have detrending-biased depths (found
    2026-11-28: TOI-398.01 epoch 0, 75% coverage, no post-transit data, depth 56% of the others)."""
    cad = float(np.median(np.diff(np.sort(t)))) if t.size > 1 else np.nan
    pt = phase_time(t, P, t0); ep = epoch_of(t, P, t0)
    n_exp = T14 / cad
    good, bad = [], []
    for k in np.unique(ep[np.abs(pt) < T14 / 2]):
        e_ = ep == k
        cov = np.sum(e_ & (np.abs(pt) < T14 / 2)) / n_exp
        pre = np.sum(e_ & (pt < -T14 / 2) & (pt > -1.5 * T14)) / n_exp
        post = np.sum(e_ & (pt > T14 / 2) & (pt < 1.5 * T14)) / n_exp
        ok = cov >= cfg.min_transit_coverage and min(pre, post) >= cfg.min_baseline_each_side
        (good if ok else bad).append(int(k))
    return np.array(good, int), bad


def odd_even_test(t, f, e, fit, beta, cfg=DEFAULT, T14=None):
    P, t0 = fit.best[1], fit.best[0]
    ep = epoch_of(t, P, t0)
    excluded = []
    keep = np.ones(t.size, bool)
    if T14 is not None and np.isfinite(T14) and T14 > 0:
        good, excluded = well_covered_epochs(t, P, t0, T14, cfg)
        if len(good) >= 2:
            keep = np.isin(ep, good) | (np.abs(phase_time(t, P, t0)) > T14)   # drop only the poorly covered transits
        else:
            excluded = []
    (so, eo), (se, ee) = scaled_depths(t, f, e, fit, [keep & (ep % 2 == 1), keep & (ep % 2 == 0)], beta)
    eo_formal, ee_formal = eo, ee
    # Excess-scatter (Birge-ratio) inflation: if individual transit depths scatter about their own
    # odd / even group means by more than their formal errors (spots, detrending wobbles), the formal
    # odd/even errors are too small and real planets fail (found 2026-11-28: TOI-398.01, a known planet,
    # 6% odd/even difference at "9 sigma", per-transit chi2 = 172 for 14 transits). Errors are multiplied
    # by sqrt(max(1, chi2_red)) and never shrunk. An EB at twice the period has tight scatter WITHIN each
    # group, so its odd/even difference stays significant.
    epochs = np.unique(ep[keep])
    res = scaled_depths(t, f, e, fit, [keep & (ep == k) for k in epochs], beta)
    s_k = np.array([r[0] for r in res]); e_k = np.array([r[1] for r in res])
    okk = np.isfinite(s_k) & np.isfinite(e_k) & (e_k > 0)
    s_k, e_k, ep_k = s_k[okk], e_k[okk], epochs[okk]
    birge = 1.0
    if len(s_k) >= 3 and (ep_k % 2 == 1).any() and (ep_k % 2 == 0).any():
        chi2 = 0.0
        for g in (ep_k % 2 == 1, ep_k % 2 == 0):
            w = 1 / e_k[g] ** 2
            m = np.sum(w * s_k[g]) / np.sum(w)
            chi2 += float(np.sum((s_k[g] - m) ** 2 * w))
        birge = float(np.sqrt(max(1.0, chi2 / (len(s_k) - 2))))
        eo, ee = eo * birge, ee * birge
    dfit = model_depth(fit)
    sig = abs(so - se) / np.hypot(eo, ee) if np.isfinite(eo) and np.isfinite(ee) else np.nan
    return dict(depth_odd_ppm=so * dfit * 1e6, err_odd_ppm=eo * dfit * 1e6,
                depth_even_ppm=se * dfit * 1e6, err_even_ppm=ee * dfit * 1e6,
                err_formal_ppm=(eo_formal * dfit * 1e6, ee_formal * dfit * 1e6),
                error_inflation=birge, n_transits_used=int(len(s_k)), excluded_epochs=excluded,
                sigma=float(sig), passed=bool(not np.isfinite(sig) or sig < cfg.odd_even_sigma_max))


def per_transit_test(t, f, e, fit, beta, duration, cfg=DEFAULT):
    P, t0 = fit.best[1], fit.best[0]
    ep = epoch_of(t, P, t0)
    pt = phase_time(t, P, t0)
    intr = np.abs(pt) < duration / 2
    epochs = np.unique(ep[intr])
    good, excluded = well_covered_epochs(t, P, t0, duration, cfg)
    if len(good) >= 2:
        epochs = good
    else:
        excluded = []
    res = scaled_depths(t, f, e, fit, [ep == k for k in epochs], beta)
    s = np.array([r[0] for r in res]); se = np.array([r[1] for r in res])
    ok = np.isfinite(s) & np.isfinite(se) & (se > 0)
    epochs, s, se = epochs[ok], s[ok], se[ok]
    if len(s) < 2:
        return dict(n=len(s), passed=True, note="too few transits for consistency test")
    # systematic floor (fraction of depth) added in quadrature: at very high SNR, percent-level
    # detrending wobbles would otherwise make every real planet "inconsistent" (found on WASP-18 b)
    st = np.hypot(se, cfg.per_transit_depth_floor)
    wm = np.sum(s / st ** 2) / np.sum(1 / st ** 2)
    chi2 = float(np.sum((s - wm) ** 2 / st ** 2))
    pval = float(stats.chi2.sf(chi2, len(s) - 1))
    snr2 = (s / se) ** 2
    dom = float(snr2.max() / snr2.sum())
    dfit = model_depth(fit)
    return dict(n=int(len(s)), epochs=epochs.tolist(), excluded_epochs=excluded, depths_ppm=(s * dfit * 1e6).tolist(),
                errs_ppm=(se * dfit * 1e6).tolist(), chi2=chi2, pvalue=pval,
                single_event_dominance=dom,
                # with 2 transits, dominance is ~0.5 by construction (found 2026-11-28: HATS-39 b), so it is
                # applied only from 3 transits; the chi2 consistency test still applies
                passed=bool(pval > cfg.per_transit_chi2_pvalue_min and (len(s) < 3 or dom < cfg.single_event_dominance_max)))


def _planck_ratio(T1, T2, lam=0.8e-6):
    h, c, k = 6.626e-34, 2.998e8, 1.381e-23
    x = h * c / (lam * k)
    return (np.exp(x / T2) - 1) / (np.exp(x / T1) - 1)  # B(T1)/B(T2)


def grazing_ceiling_scale(rp, depth, p_grazing):
    """Grazing eclipses: Rp/R* and b are degenerate, so a grazing eclipsing binary can have a huge fitted Rp and
    hence a huge planetary occultation ceiling (TIC 121048789, gate v2). The eclipsed area is the same at both
    conjunctions, so the ceiling is scaled from Rp^2 to the observed primary depth when that is smaller."""
    if p_grazing is None or p_grazing < 0.5 or not np.isfinite(depth) or depth <= 0:
        return 1.0
    return float(min(1.0, depth / max(rp ** 2, 1e-12)))


def secondary_test(t, f, e, fit, beta, duration, star, cfg=DEFAULT, depth=np.nan, p_grazing=None):
    """Search phases 0.2-0.8 for an occultation with the transit duration. If significant,
    ask whether a PLANET could produce it (max dayside thermal + albedo-1 reflection)."""
    P, t0, rp = fit.best[1], fit.best[0], fit.best[2]
    a = a_rs_from_rho(10 ** fit.best[4], P)
    ph = ((t - t0) / P) % 1.0
    y = f / fit.best[7]
    oot_primary = np.abs(phase_time(t, P, t0)) > duration
    base = np.median(y[oot_primary])
    resid_std = np.std(y[oot_primary])
    w = duration / P

    def box(p0):
        inb = (np.abs(ph - p0) < w / 2) & oot_primary
        n = inb.sum()
        if n < 5:
            return None
        nev = len(np.unique(epoch_of(t[inb], P, t0 + p0 * P)))
        sigma_box = beta * resid_std / np.sqrt(n)
        dep = base - np.mean(y[inb])
        return dict(phase=float(p0), depth_ppm=float(dep * 1e6), err_ppm=float(sigma_box * 1e6),
                    sigma=float(dep / sigma_box), n_events=nev)

    scan = [b for b in (box(p0) for p0 in np.arange(0.2, 0.8 + 1e-9, w / 4)) if b is not None]
    at_half = box(0.5)
    best = max(scan, key=lambda b: b["sigma"]) if scan else dict(sigma=0.0, phase=np.nan, depth_ppm=0.0, err_ppm=np.nan)
    brightest = min(scan, key=lambda b: b["sigma"]) if scan else dict(sigma=0.0)
    # look-elsewhere: number of independent phase trials in the scanned range
    n_indep = max(0.6 / max(w, 1e-4), 1.0)
    thr_scan = float(stats.norm.isf(stats.norm.sf(cfg.secondary_sigma_max) / n_indep))
    neg = abs(min(brightest["sigma"], 0.0))
    sig_half = at_half is not None and at_half["sigma"] > cfg.secondary_sigma_max and at_half["sigma"] > neg
    sig_scan = best["sigma"] > thr_scan and best["sigma"] > neg + 1.0
    out = dict(max=best, at_phase_half=at_half, strongest_brightening_sigma=-neg,
               n_independent_trials=float(n_indep), scan_threshold_sigma=thr_scan)
    sig = bool(sig_half or sig_scan)
    if sig_half and not (sig_scan and best["sigma"] > at_half["sigma"]):
        best = at_half
    out["significant"] = sig
    out["used"] = best
    if sig:
        Teff = star.get("Teff", np.nan)
        dsec = best["depth_ppm"] / 1e6
        refl_max = (rp / a) ** 2           # geometric albedo = 1
        if np.isfinite(Teff):
            Tmax = Teff * np.sqrt(1 / a) * (2 / 3) ** 0.25   # no albedo, no redistribution
            therm_max = rp ** 2 * _planck_ratio(Tmax, Teff)
            x = 6.626e-34 * 2.998e8 / (0.8e-6 * 1.381e-23)
            ratio = max(dsec / rp ** 2, 1e-12)
            Tb = x / np.log(1 + (np.exp(x / Teff) - 1) / ratio)
        else:
            Tmax, therm_max, Tb = np.nan, 0.0, np.nan
        gscale = grazing_ceiling_scale(rp, depth, p_grazing)
        refl_max, therm_max = refl_max * gscale, therm_max * gscale
        out["grazing_ceiling_scale"] = gscale
        planet_max = refl_max + therm_max                       # albedo 1: absolute ceiling
        planet_real = cfg.max_geometric_albedo * refl_max + therm_max   # realistic ceiling
        lowest = dsec - 2 * best["err_ppm"] / 1e6               # 2-sigma lower edge of measured depth
        out.update(planet_max_ppm=float(planet_max * 1e6), planet_realistic_max_ppm=float(planet_real * 1e6),
                   Tmax_dayside_K=float(Tmax), implied_brightness_temp_K=float(Tb))
        if not np.isfinite(Teff):
            out.update(status="FLAG", passed=True,
                       note="significant secondary but no stellar Teff: cannot test planetary origin")
        elif lowest <= planet_real:
            out.update(status="FLAG" if (p_grazing or 0) >= 0.5 else "PASS", passed=True,
                       note="secondary consistent with a hot planet's occultation (a self-luminous "
                            "low-mass star may also be consistent; only a mass measurement can tell)")
        elif lowest <= planet_max:
            out.update(status="FLAG", passed=True,
                       note=f"needs geometric albedo > {cfg.max_geometric_albedo}: unusual for a planet, suggests stellar companion")
        elif best is not at_half and best["sigma"] < cfg.secondary_offphase_fail_sigma:
            # Found by scanning the orbit, not at phase 0.5, and below 5 sigma: the look-elsewhere threshold
            # assumes Gaussian noise, which TESS residuals are not. Not strong enough for a hard rejection
            # (found 2026-11-28: confirmed planet TOI-466.01, 3.86 sigma 'secondary' at phase 0.26, 5 events).
            out.update(status="FLAG", passed=True,
                       note=f"possible secondary at phase {best['phase']:.2f} ({best['sigma']:.1f} sigma, below the "
                            f"{cfg.secondary_offphase_fail_sigma:.0f}-sigma off-phase rejection level) too deep for a planet")
        else:
            out.update(status="FAIL", passed=False,
                       note="secondary too deep for any planet: self-luminous companion (eclipsing binary)")
    else:
        out["passed"] = True
    return out


def momentum_dump_test(t, P, t0, duration, dump_times, epochs, cfg=DEFAULT):
    if dump_times is None or len(dump_times) == 0 or len(epochs) == 0:
        return dict(fraction=0.0, passed=True)
    mids = t0 + np.asarray(epochs) * P
    near = [np.any(np.abs(dump_times - m) < duration / 2 + 0.02) for m in mids]
    frac = float(np.mean(near))
    return dict(fraction=frac, n_coincident=int(np.sum(near)), n_transits=len(mids),
                passed=bool(frac < cfg.momentum_dump_fraction_max))


def robustness_test(lcd, fit, duration, base_window, beta, cfg=DEFAULT):
    """Does the transit depth survive changes of detrending window and flux type (PDCSAP vs SAP)?"""
    P, t0 = fit.best[1], fit.best[0]
    mask = np.abs(phase_time(lcd.time, P, t0)) < duration
    variants = {}
    for name, flux, win in [("window x0.6", lcd.flux, max(base_window * 0.6, 2.5 * duration)),
                            ("window x1.6", lcd.flux, base_window * 1.6),
                            ("SAP flux", lcd.sap_flux, base_window)]:
        if (~mask).sum() < 20:
            continue
        flat, _ = detrend(lcd.time, flux, window=win, mask=mask)
        ok = np.isfinite(flat) & clean_outliers(lcd.time, flat, lcd.flux_err)
        sel = ok & (np.abs(phase_time(lcd.time, P, t0)) < 3 * duration)
        tt, ff, ee = lcd.time[sel], flat[sel], lcd.flux_err[sel]
        sub = TransitFit.__new__(TransitFit)
        sub.__dict__.update(fit.__dict__)
        sub.m = batman.TransitModel(fit.params, tt, **({} if lcd.exptime_s <= 180 else
                                    dict(supersample_factor=int(np.ceil(lcd.exptime_s / 120)), exp_time=lcd.exptime_s / 86400)))
        (s, se), = scaled_depths(tt, ff, ee, sub, [np.ones(tt.size, bool)], beta)
        variants[name] = dict(scale=s, err=se)
    # 3% systematic floor in quadrature (CROWDSAP and detrending are themselves only good to a few percent;
    # found 2026-11-28: TOI-398.01, SAP/PDCSAP = 1.020 +- 0.003 -> "5.8 sigma" on a known planet)
    devs = [abs(v["scale"] - 1) / np.hypot(v["err"], cfg.robustness_depth_floor) for v in variants.values()
            if np.isfinite(v["err"])]
    worst = float(max(devs)) if devs else 0.0
    return dict(variants=variants, worst_sigma=worst,
                passed=bool(worst < cfg.robustness_depth_sigma_max))


# ------------------------------------------------------------------ orchestrator
def vet_signal(lcd, sig, star, cfg=DEFAULT, log=print):
    P, t0, dur = sig["period"], sig["t0"], sig["duration"]
    cadence = lcd.exptime_s / 86400
    window = max(cfg.detrend_window_days, cfg.detrend_window_factor * dur)
    # re-detrend with this signal's transits masked so the trend can't eat the transit
    mask = np.abs(phase_time(lcd.time, P, t0)) < dur
    flat, _ = detrend(lcd.time, lcd.flux, window=window, mask=mask)
    ok = np.isfinite(flat) & clean_outliers(lcd.time, flat, lcd.flux_err)
    t, f, e = lcd.time[ok], flat[ok], lcd.flux_err[ok]
    near = np.abs(phase_time(t, P, t0)) < 3 * dur
    # move reference epoch to the middle of the data to decorrelate P and t0
    nmid = np.round((np.median(t) - t0) / P)
    t0m = t0 + nmid * P
    log(f"  [vet] fitting P={P:.5f} with MCMC on {near.sum()} points ...")
    fit = TransitFit(t[near], f[near], e[near], P, t0m, dur, lcd.exptime_s, sig.get("period_err"))
    fit.run(star.get("rho", 1.41), sig["depth"], cfg)
    fs = summarize_fit(fit, star, cfg)
    fs["depth_model_ppm"] = model_depth(fit) * 1e6
    T14 = fs["T14_h"][1] / 24
    dur_v = T14 if np.isfinite(T14) and T14 > 0 else dur

    resid_oot = f[~(np.abs(phase_time(t, P, t0)) < dur_v)] - 1
    beta = red_noise_beta(t[~(np.abs(phase_time(t, P, t0)) < dur_v)], resid_oot, dur_v, cadence)

    # full-LC fit object for whole-light-curve tests
    full = TransitFit.__new__(TransitFit)
    full.__dict__.update(fit.__dict__)
    full.m = batman.TransitModel(fit.params, t, **({} if lcd.exptime_s <= 180 else
                                 dict(supersample_factor=int(np.ceil(lcd.exptime_s / 120)), exp_time=lcd.exptime_s / 86400)))
    tests = {}
    tests["odd_even"] = odd_even_test(t[near], f[near], e[near], fit, beta, cfg, T14=dur_v)
    tests["per_transit"] = per_transit_test(t[near], f[near], e[near], fit, beta, dur_v, cfg)
    tests["secondary"] = secondary_test(t, f, e, full, beta, dur_v, star, cfg, depth=fs["depth_model_ppm"] / 1e6,
                                        p_grazing=fs["p_grazing"])
    tests["momentum_dumps"] = momentum_dump_test(t, fit.best[1], fit.best[0], dur_v, lcd.dump_times,
                                                 tests["per_transit"].get("epochs", []), cfg)
    tests["robustness"] = robustness_test(lcd, fit, dur_v, window, beta, cfg)

    # shape / size / density
    rpj16 = fs["Rp_jup"][0]; rpj50 = fs["Rp_jup"][1]
    if np.isfinite(rpj16):
        too_large = bool(rpj16 > cfg.max_planet_radius_rjup)
        giant = bool(rpj50 > cfg.giant_radius_rjup)
        tests["radius"] = dict(Rp_earth=fs["Rp_earth"], Rp_jup=fs["Rp_jup"], too_large=too_large,
                               giant_bd_not_excludable=giant, passed=not too_large,
                               status="FAIL" if too_large else "PASS",
                               note=("companion too large to be a planet" if too_large else
                                     "giant: brown dwarf / low-mass star cannot be excluded by photometry; needs RV mass"
                                     if giant else ""))
    else:
        deep = bool(fs["depth_model_ppm"] > cfg.depth_fail_no_radius * 1e6)
        tests["radius"] = dict(Rp_earth=fs["Rp_earth"], Rp_jup=fs["Rp_jup"], too_large=deep,
                               giant_bd_not_excludable=False, passed=not deep, status="FAIL" if deep else "N/A",
                               note=f"no stellar radius; Rp/R* = {fs['rp_rs'][1]:.3f}"
                                    + (f"; depth > {cfg.depth_fail_no_radius:.0%} is too deep for a planet" if deep else ""))
    graz = fs["p_grazing"] >= 0.5
    tests["shape"] = dict(p_grazing=fs["p_grazing"], b=fs["b"], rp_rs=fs["rp_rs"], passed=True,
                          status="FLAG" if graz else "PASS",
                          note="grazing / V-shaped: common for eclipsing binaries; radius poorly constrained" if graz else "")
    if "density_ratio" in fs:
        bad = max(fs["p_density_too_low"], fs["p_density_too_high"]) > 0.977   # >2 sigma outside bounds
        tests["density"] = dict(ratio=fs["density_ratio"], rho_fit=fs["rho_gcc"],
                                rho_star=[star["rho"], star["e_rho"]],
                                p_too_low=fs["p_density_too_low"], p_too_high=fs["p_density_too_high"],
                                passed=True, status="FLAG" if bad else "PASS",
                                note=("transit-derived stellar density inconsistent with the star: possible blend / "
                                      "transit on a different star, wrong stellar parameters, or eccentric orbit") if bad else "")
    else:
        tests["density"] = dict(passed=True, status="N/A", note="no stellar density available")
    # A period near a spacecraft-systematic period (13.7 d orbit, harmonics) is a FLAG, not a FAIL: real planets
    # can have such periods (found 2026-11-28: confirmed planet TOI-480.01, P = 6.866 d vs 6.85 d). Systematics
    # are tested directly by the momentum-dump, per-transit and robustness tests.
    det_ok = bool(sig["tier1_detected"] and sig.get("related_to") is None)
    notes = []
    if sig["bls_relation"] == "none":
        notes.append("BLS did not recover this period")
    if sig["near_systematic_period"]:
        notes.append("period near a spacecraft-systematic period (13.7 d orbit or harmonic)")
    tests["detection"] = dict(sde=sig["sde"], snr=sig["snr"], n_transits=sig["n_transits"],
                              bls_relation=sig["bls_relation"], near_systematic=sig["near_systematic_period"],
                              related_to=sig.get("related_to"), passed=det_ok,
                              status=("FAIL" if not det_ok else "FLAG" if notes else "PASS"),
                              note="; ".join(notes) if det_ok else "")
    for k, v in tests.items():
        v.setdefault("status", "PASS" if v["passed"] else "FAIL")
        log(f"    {k:15s} {v['status']}  {v.get('note', '')}")
    return dict(fit=fs, tests=tests, beta=beta, window=window,
                lc=dict(t=t, f=f, e=e), fitobj=fit)
