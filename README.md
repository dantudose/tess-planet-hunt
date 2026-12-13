# TESS transit search and vetting

A small, deliberately sceptical pipeline that searches NASA TESS light curves for transiting planets and then tries hard to talk itself out of every signal it finds. It was built and run in November and December 2026, and the story is told in the article [I went planet hunting in NASA data](https://dantudose.github.io/articles/planet-hunting-in-nasa-data/) on Signal & Noise.

> **Read this first.** The pipeline **failed** its own pre-registered test on known objects (it kept 49 of 55 confirmed planets, 89.1%, against a 90% requirement; see [`tables/gate_v3_verdict.txt`](tables/gate_v3_verdict.txt)). By the project's own rules, nothing it labels is a new planet candidate. The labels in the tables are what the code said, not claims.

## What's here

| Path | What it is |
| --- | --- |
| [`METHODS.md`](METHODS.md) | Every rule, threshold and test, and a dated log of every change and every result, good or bad. Written during the work; "the user" in it is me. |
| [`tesspipe/`](tesspipe/) | The pipeline: data download, detrending, search, light-curve vetting, pixel-level tests, catalogue context and false-positive probabilities |
| [`scripts/`](scripts/) | Command-line entry points: calibration, sector scans, the known-object gates, the sector 109 runs, the article figures |
| [`tables/`](tables/) | Result tables from the runs described in the article |
| [`examples/TIC55440696/`](examples/TIC55440696/) | Full output for the one two-transit signal discussed in the article: result, log and vetting sheet |

The pipeline in brief, tier by tier (details and references in `METHODS.md`):

1. **Data:** SPOC 2-minute PDCSAP light curves from MAST, cleaned and detrended with a biweight filter.
2. **Detection:** Transit Least Squares, with Box Least Squares as a cross-check. SDE ≥ 9, SNR ≥ 7.1, at least 3 transits.
3. **Light-curve vetting:** an MCMC transit fit, then odd/even depths, secondary eclipse against what a planet could produce, radius, shape, stellar density, transit-by-transit consistency, momentum dumps, robustness to analysis choices, and stellar variability.
4. **Pixel level:** difference-image centroids against Gaia DR3 positions, and depth in three apertures.
5. **Context:** Gaia neighbours able to mimic the signal, RUWE and non-single-star flags, the ExoFOP TOI and CTOI lists, the TESS eclipsing-binary catalogue, VSX and SIMBAD.
6. **Statistics:** TRICERATOPS false-positive probabilities, reported only when every scenario could be computed.

## Tables

| File | Contents |
| --- | --- |
| `S108_search.csv` | Search results for all 10,798 two-minute stars in sector 108 |
| `S108_injection_recovery.csv` | 399 synthetic transits injected into real sector 108 light curves, and whether they were recovered |
| `S108_vetting.csv` | All 567 vetted signals in sector 108, with label, failed tests, flags, false-positive probabilities and ExoFOP matches |
| `S108_known_object_check.csv` | The vetting checked against the sector's own known planets and false positives |
| `S108_summary.txt` | Summary of the sector 108 run, including the first gate (failed) |
| `gate_v3_holdout_*.csv`, `gate_v3_verdict.txt` | The second gate, on 350 stars from sectors 61 and 75 the pipeline had never seen (failed by one planet) |
| `calibration_summary.json` | The calibration set: WASP-18 b, π Men c, TOI-700, and three known impostors |
| `S109_new2min_*.csv` | The 81 sector 109 stars new to two-minute cadence with a SPOC detection and no TOI: sample, SPOC's own detections, and our results |
| `S109_two_transit_results.csv` | The separate two-transit track on 13 of those stars |

A label of PLANET CANDIDATE in these tables means only that the signal passed the tests that ran. Many such signals are already known TOIs, and every unknown one in sector 108 carries a flag or a high false-positive probability.

## Running it

Needs Python 3.11 or newer.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

.venv/bin/python -I scripts/run_target.py 100100827 --sectors 2,3 --tag calib_WASP18   # one star, end to end
.venv/bin/python -I scripts/calibrate.py                                               # the calibration set
.venv/bin/python -I scripts/scan_sector.py scan 108 --workers 8                        # search a whole sector
.venv/bin/python -I scripts/scan_sector.py inject 108 --n 400                          # injection-recovery
.venv/bin/python -I scripts/scan_sector.py vet 108                                     # vet the detections
.venv/bin/python -I scripts/summarize.py 108
```

Light curves, pixel files and catalogues are downloaded into `data/` on first use; a full sector is tens of gigabytes. Results go to `results/`. Neither folder is in this repository.

## Credits

This work uses TESS data from the Mikulski Archive for Space Telescopes (MAST), processed by the Science Processing Operations Center (SPOC) at NASA Ames, data from the European Space Agency mission Gaia, and the ExoFOP-TESS website. It relies on [lightkurve](https://github.com/lightkurve/lightkurve), [Transit Least Squares](https://github.com/hippke/tls), [wotan](https://github.com/hippke/wotan), [batman](https://github.com/lkreidberg/batman), [emcee](https://github.com/dfm/emcee), [TRICERATOPS](https://github.com/stevengiacalone/triceratops) (Giacalone et al. 2021), astropy and astroquery.

The code was written with an AI assistant (Claude, in Claude Code) and reviewed by me. The rules, and the decisions about what counts, are mine.

## Licence

GPL v3. See [`LICENSE`](LICENSE).
