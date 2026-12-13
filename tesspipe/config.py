"""Fixed analysis thresholds.

These are set BEFORE looking at any search results and must not be tuned to
make a particular candidate pass. Change them only for a documented reason,
and re-run the calibration set afterwards.

References for the numbers:
  - SDE >= 9: Hippke & Heller 2019 (TLS), ~1e-4 false-alarm probability for white noise.
  - SNR >= 7.1: Kepler TPS multiple-event-statistic threshold (Jenkins et al. 2010).
  - >= 3 transits: Kepler/TESS planet-candidate convention.
  - FPP < 1% (0.01): conventional statistical-validation threshold (as used by
    Cool Worlds commentary); TRICERATOPS paper (Giacalone+2021) uses
    FPP < 0.015 and NFPP < 0.001. We report against the stricter FPP < 0.01.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Thresholds:
    # ---- Tier 0: data ----
    quality_bitmask: str = "hard"
    detrend_window_days: float = 0.75        # biweight window; must be >~3x transit duration
    detrend_window_factor: float = 3.0       # after detection: window = max(default, factor*T14)
    search_bin_minutes: float = 10.0         # bin for the period search only (fits use native cadence)

    # ---- Tier 1: detection ----
    period_min_days: float = 0.5
    period_max_days: float = 60.0            # also capped at baseline/2 (>=3 transits possible)
    sde_min: float = 9.0
    snr_min: float = 7.1
    min_transits: int = 3                    # transits with >=50% in-transit coverage
    bls_tls_period_tol: float = 0.005        # fractional agreement BLS vs TLS
    max_planets_per_star: int = 5            # iterative mask-and-search

    # Known TESS systematics periods (days): orbit and its harmonics
    systematic_periods: tuple = (13.7, 27.4, 6.85)
    systematic_period_tol: float = 0.02

    # ---- Tier 2: light-curve vetting ----
    odd_even_sigma_max: float = 3.0
    secondary_sigma_max: float = 3.0          # above this, the secondary must be explainable as planetary
    max_geometric_albedo: float = 0.5         # realistic ceiling for planetary reflected light (most hot Jupiters < 0.3)
    single_event_dominance_max: float = 0.5   # max fraction of total SNR^2 from one transit
    per_transit_chi2_pvalue_min: float = 0.001  # depths of individual transits mutually consistent
    per_transit_depth_floor: float = 0.03     # systematic error floor, fraction of depth (calibrated on WASP-18 b, 2026-11-27)
    max_planet_radius_rjup: float = 2.0       # above this -> stellar companion
    giant_radius_rjup: float = 0.8            # above this -> brown dwarf / low-mass star not excludable photometrically
    depth_fail_no_radius: float = 0.10        # no stellar radius: deeper dips FAIL (2 RJ needs R* < 0.65 Rsun)
    density_ratio_bounds: tuple = (0.25, 4.0)  # rho_fit / rho_TIC allowed range (eccentricity margin)
    robustness_depth_sigma_max: float = 3.0   # depth change across detrending/flux variants
    momentum_dump_fraction_max: float = 0.5   # fraction of transits coincident with momentum dumps

    # ---- Tier 3: pixel level ----
    centroid_offset_sigma_max: float = 3.0
    centroid_offset_arcsec_floor: float = 3.0  # offsets smaller than this are not meaningful (TESS px = 21")
    gaia_search_radius_arcsec: float = 150.0   # ~7 TESS pixels
    aperture_depth_sigma_max: float = 3.0
    max_tpf_sectors: int = 3
    robustness_depth_floor: float = 0.03        # systematic floor (fraction of depth), as for per-transit depths
    secondary_offphase_fail_sigma: float = 5.0  # a secondary found by SCANNING phases (not at 0.5) FAILs only at >= 5 sigma
    min_transit_coverage: float = 0.75          # per-transit / odd-even tests: fraction of in-transit cadences present
    min_baseline_each_side: float = 0.5         # ... and out-of-transit data on BOTH sides (units of T14 coverage)
    saturation_tmag: float = 6.8               # brighter targets saturate: pixel tests not valid
    saturated_aperture_rel_min: float = 0.2    # saturated: FAIL if large-aperture depth > pipeline by >3 sigma AND >20%

    # ---- Tier 5: statistical validation ----
    fpp_validated: float = 0.01
    nfpp_validated: float = 0.001
    triceratops_runs: int = 5

    # ---- MCMC ----
    mcmc_walkers: int = 32
    mcmc_steps: int = 3000
    mcmc_burn: int = 1000


DEFAULT = Thresholds()
