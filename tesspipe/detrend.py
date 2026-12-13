"""Detrending (stellar variability / residual systematics removal) with wotan."""
from __future__ import annotations

import numpy as np
from wotan import flatten


def detrend(time, flux, window=0.75, method="biweight", mask=None, break_tolerance=0.5):
    """Return (flat_flux, trend). If `mask` (True = in transit) is given, the trend is
    computed without those points and interpolated across them, so transits are not
    partially fitted away."""
    time = np.asarray(time); flux = np.asarray(flux)
    if mask is None or not np.any(mask):
        flat, trend = flatten(time, flux, method=method, window_length=window,
                              break_tolerance=break_tolerance, edge_cutoff=0.0, return_trend=True)
    else:
        keep = ~mask
        _, tr = flatten(time[keep], flux[keep], method=method, window_length=window,
                        break_tolerance=break_tolerance, edge_cutoff=0.0, return_trend=True)
        ok = np.isfinite(tr)
        trend = np.interp(time, time[keep][ok], tr[ok])
        # don't interpolate across big gaps: leave NaN where nearest unmasked point is far
        idx = np.searchsorted(time[keep], time)
        idx = np.clip(idx, 1, keep.sum() - 1)
        gap = np.minimum(np.abs(time - time[keep][idx - 1]), np.abs(time[keep][idx] - time))
        trend[gap > window] = np.nan
        flat = flux / trend
    return flat, trend


def clean_outliers(time, flat, flux_err, sigma_upper=3.0):
    """Remove only UPWARD outliers (flares, cosmic rays). Never clip downward: transits are downward."""
    ok = np.isfinite(flat)
    med = np.nanmedian(flat[ok])
    mad = 1.4826 * np.nanmedian(np.abs(flat[ok] - med))
    ok &= flat < med + sigma_upper * mad
    return ok


def bin_lc(time, flux, err, bin_days):
    """Simple mean binning; returns arrays of bins with >=1 point."""
    if bin_days <= 0:
        return time, flux, err
    edges = np.arange(time.min(), time.max() + bin_days, bin_days)
    idx = np.digitize(time, edges)
    uniq, inv, counts = np.unique(idx, return_inverse=True, return_counts=True)
    tb = np.bincount(inv, time) / counts
    fb = np.bincount(inv, flux) / counts
    # error: scatter-based where possible, else propagated
    eb = np.sqrt(np.bincount(inv, err ** 2)) / counts
    return tb, fb, eb
