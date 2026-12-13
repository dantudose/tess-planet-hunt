"""Tier 4: catalogue context -- stellar parameters, known objects, Gaia neighbours.

Every query here is to a public astronomical archive (MAST, Gaia, VizieR, SIMBAD)
and only sends coordinates / TIC IDs.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

from .data import ROOT

CAT_DIR = os.path.join(ROOT, "data", "catalogs")


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def tic_params(tic: int) -> dict:
    from astroquery.mast import Catalogs
    from .util import retry
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = retry(lambda: Catalogs.query_criteria(catalog="Tic", ID=int(tic)), what="TIC query")
    if len(r) == 0:
        return {}
    r = r[0]
    out = dict(tic=int(tic), ra=_f(r["ra"]), dec=_f(r["dec"]), Tmag=_f(r["Tmag"]),
               Teff=_f(r["Teff"]), e_Teff=_f(r["e_Teff"]), logg=_f(r["logg"]),
               R=_f(r["rad"]), e_R=_f(r["e_rad"]), M=_f(r["mass"]), e_M=_f(r["e_mass"]),
               dist=_f(r["d"]), gaia_id=str(r["GAIA"]), contratio=_f(r["contratio"]),
               lumclass=str(r["lumclass"]), disposition=str(r["disposition"]),
               pmra=_f(r["pmRA"]), pmdec=_f(r["pmDEC"]))
    if not np.isfinite(out["M"]) and np.isfinite(out["logg"]) and np.isfinite(out["R"]):
        # fallback: mass from surface gravity and radius (g_sun = 27420 cm/s^2), 25% error
        out["M"] = 10 ** out["logg"] * out["R"] ** 2 / 27420.0
        out["e_M"] = 0.25 * out["M"]
        out["M_source"] = "logg+R"
    if np.isfinite(out["M"]) and np.isfinite(out["R"]):
        rho = 1.41 * out["M"] / out["R"] ** 3   # g/cc
        eM = out["e_M"] if np.isfinite(out["e_M"]) else 0.15 * out["M"]
        eR = out["e_R"] if np.isfinite(out["e_R"]) else 0.1 * out["R"]
        out["rho"] = rho
        out["e_rho"] = rho * np.sqrt((eM / out["M"]) ** 2 + (3 * eR / out["R"]) ** 2)
    return out


# --------------------------------------------------------------------------- ExoFOP
def load_exofop(refresh=False):
    """Local copies of the ExoFOP TOI and CTOI tables (downloaded into data/catalogs)."""
    paths = {"toi": os.path.join(CAT_DIR, "toi.csv"), "ctoi": os.path.join(CAT_DIR, "ctoi.csv")}
    if refresh or not all(os.path.exists(p) for p in paths.values()):
        import urllib.request
        os.makedirs(CAT_DIR, exist_ok=True)
        urllib.request.urlretrieve("https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv", paths["toi"])
        urllib.request.urlretrieve("https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv", paths["ctoi"])
    return {k: pd.read_csv(p, comment="#", low_memory=False) for k, p in paths.items()}


def exofop_matches(tic: int, period: float | None = None, tables=None) -> dict:
    tables = tables or load_exofop()
    out = {}
    for k, df in tables.items():
        m = df[df["TIC ID"] == int(tic)]
        rows = []
        for _, r in m.iterrows():
            p = _f(r.get("Period (days)"))
            rel = None
            if period and np.isfinite(p) and p > 0:
                for ratio in (1, 2, 0.5, 3, 1 / 3):
                    if abs(period / p - ratio) / ratio < 0.01:
                        rel = ratio; break
            rows.append(dict(id=str(r.get("TOI", r.get("CTOI"))), period=p,
                             disposition=str(r.get("TFOPWG Disposition", "")),
                             tess_disposition=str(r.get("TESS Disposition", r.get("User Disposition", ""))),
                             comments=str(r.get("Comments", r.get("Notes", "")))[:300],
                             period_ratio_match=rel))
        out[k] = rows
    return out


def known_object_check(tic: int, period: float | None = None) -> dict:
    """Is this signal already in the public record? (ExoFOP TOI/CTOI + period match)"""
    m = exofop_matches(tic, period)
    same = [r for k in m for r in m[k] if r["period_ratio_match"] is not None]
    return dict(exofop=m, known_signal=bool(same), matching=same,
                star_has_toi_or_ctoi=bool(m["toi"] or m["ctoi"]))


# --------------------------------------------------------------------------- Gaia
VIZIER_SERVERS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")


def vizier_query(coord, radius_arcsec, catalog, columns=("**",), row_limit=-1, column_filters=None):
    """VizieR cone search, trying the CDS server then the CfA mirror."""
    from astroquery.vizier import Vizier
    import astropy.units as u
    last = None
    for srv in VIZIER_SERVERS:
        try:
            v = Vizier(columns=list(columns), row_limit=row_limit, vizier_server=srv,
                       column_filters=column_filters or {}, timeout=60)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog=catalog)
            return r
        except Exception as ex:
            last = ex
    raise RuntimeError(f"VizieR unavailable on all servers: {last}")


def _gaia_esa(ra, dec, radius_arcsec):
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = 5000
    q = f"""SELECT source_id, ra, dec, pmra, pmdec, parallax, phot_g_mean_mag, phot_bp_mean_mag,
                   phot_rp_mean_mag, ruwe, non_single_star, bp_rp
            FROM gaiadr3.gaia_source
            WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE({ra},{dec},{radius_arcsec/3600.0}))"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Gaia.launch_job(q).get_results().to_pandas()


def _gaia_vizier(ra, dec, radius_arcsec):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    cols = ["Source", "RA_ICRS", "DE_ICRS", "pmRA", "pmDE", "Plx", "Gmag", "BPmag", "RPmag", "RUWE", "NSS", "BP-RP"]
    r = vizier_query(SkyCoord(ra * u.deg, dec * u.deg), radius_arcsec, "I/355/gaiadr3", columns=cols)
    if len(r) == 0:
        return pd.DataFrame(columns=["source_id"])
    d = r[0].to_pandas()
    return pd.DataFrame(dict(source_id=d["Source"].astype("int64"), ra=d["RA_ICRS"], dec=d["DE_ICRS"],
                             pmra=d["pmRA"], pmdec=d["pmDE"], parallax=d["Plx"], phot_g_mean_mag=d["Gmag"],
                             phot_bp_mean_mag=d["BPmag"], phot_rp_mean_mag=d["RPmag"], ruwe=d["RUWE"],
                             non_single_star=d["NSS"], bp_rp=d["BP-RP"]))


_ESA_DOWN = False


def gaia_neighbours(ra, dec, radius_arcsec=150.0, epoch=2019.5, pmra_t=0.0, pmdec_t=0.0, log=print):
    """Gaia DR3 sources within radius of a J2000 TIC position, positions propagated to ~TESS epoch.
    Separations are measured from the target position propagated to the Gaia epoch (2016.0) using the
    TIC proper motion (matters for high-proper-motion stars). Tries ESA archive, then VizieR."""
    global _ESA_DOWN
    import io, contextlib
    tab, src = None, None
    sources = (("ESA Gaia archive", _gaia_esa), ("VizieR I/355/gaiadr3", _gaia_vizier))
    for name, fn in sources:
        if name.startswith("ESA") and _ESA_DOWN:
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tab = fn(ra, dec, radius_arcsec + 30.0); src = name
            break
        except Exception as ex:
            if name.startswith("ESA"):
                _ESA_DOWN = True
            log(f"  Gaia via {name} failed: {str(ex).splitlines()[0][:120]}")
    if tab is None:
        raise RuntimeError("Gaia DR3 unavailable from all sources")
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    pmra_t = 0.0 if not np.isfinite(pmra_t) else pmra_t
    pmdec_t = 0.0 if not np.isfinite(pmdec_t) else pmdec_t
    ra16 = ra + pmra_t * 16.0 / 3.6e6 / np.cos(np.radians(dec))
    dec16 = dec + pmdec_t * 16.0 / 3.6e6
    sep = SkyCoord(ra16 * u.deg, dec16 * u.deg).separation(SkyCoord(tab["ra"].values * u.deg, tab["dec"].values * u.deg))
    tab["sep"] = sep.arcsec
    tab = tab[tab["sep"] <= radius_arcsec]
    tab = tab.sort_values("phot_g_mean_mag").reset_index(drop=True)
    dt = epoch - 2016.0
    pmra = tab["pmra"].fillna(0); pmdec = tab["pmdec"].fillna(0)
    tab["ra_ep"] = tab["ra"] + pmra * dt / 3.6e6 / np.cos(np.radians(tab["dec"]))
    tab["dec_ep"] = tab["dec"] + pmdec * dt / 3.6e6
    tab.attrs["source"] = src
    return tab


def contaminant_analysis(neigh: pd.DataFrame, target_gmag: float, depth: float, target_id=None,
                         close_arcsec=3.0) -> dict:
    """Which neighbours are bright enough to produce the observed depth if they were a
    100%-deep eclipsing binary? delta_mag_max = -2.5 log10(depth).
    Only the matched target source is excluded (NOT everything near the target position:
    a companion at <1" is exactly the dangerous case)."""
    dm_max = -2.5 * np.log10(max(depth, 1e-6))
    if target_id is not None:
        others = neigh[neigh["source_id"].astype(str) != str(target_id)].copy()
    else:
        others = neigh[neigh["sep"] > 0.5].copy()
    others["dmag"] = others["phot_g_mean_mag"] - target_gmag
    capable = others[others["dmag"] <= dm_max]
    close = capable[capable["sep"] <= close_arcsec]
    return dict(delta_mag_max=float(dm_max), n_neighbours=int(len(others)),
                n_capable=int(len(capable)),
                close_capable=close[["source_id", "sep", "phot_g_mean_mag", "dmag"]].to_dict("records"),
                capable=capable[["source_id", "sep", "phot_g_mean_mag", "dmag", "ra_ep", "dec_ep"]]
                .head(30).to_dict("records"))


def target_gaia_row(neigh: pd.DataFrame, gaia_id: str | None):
    if gaia_id and gaia_id not in ("", "nan", "None", "--"):
        m = neigh[neigh["source_id"].astype(str) == str(gaia_id)]
        if len(m):
            return m.iloc[0]
    return neigh.sort_values("sep").iloc[0] if len(neigh) else None


def binarity_flags(row) -> dict:
    if row is None:
        return {}
    ruwe = _f(row.get("ruwe"))
    nss = int(row.get("non_single_star") or 0)
    return dict(ruwe=ruwe, non_single_star=nss,
                ruwe_flag=bool(np.isfinite(ruwe) and ruwe > 1.4), nss_flag=nss > 0)


# --------------------------------------------------------------------------- VizieR / SIMBAD
def variable_star_catalogs(ra, dec, radius_arcsec=30.0) -> dict:
    """TESS EB catalogue (Prsa+2022), VSX, and SIMBAD object type near the target."""
    from astroquery.vizier import Vizier
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(ra * u.deg, dec * u.deg)
    out = {}
    for key, cat in [("tess_eb", "J/ApJS/258/16"), ("vsx", "B/vsx/vsx")]:
        try:
            r = vizier_query(c, radius_arcsec, cat, columns=("*", "+_r"), row_limit=20)
            out[key] = [] if len(r) == 0 else r[0].to_pandas().astype(str).head(10).to_dict("records")
        except Exception as ex:
            out[key] = f"query failed: {ex}"
    try:
        from astroquery.simbad import Simbad
        r, last = None, None
        for srv in ("simbad.cds.unistra.fr", "simbad.cfa.harvard.edu"):
            try:
                s = Simbad(); s.SIMBAD_URL = f"https://{srv}/simbad/sim-tap/sync"
                s.add_votable_fields("otype")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = s.query_region(c, radius=10 * u.arcsec)
                break
            except Exception as ex:
                last = ex
        if r is None and last is not None:
            raise last
        out["simbad"] = [] if r is None else r.to_pandas().astype(str).head(5).to_dict("records")
    except Exception as ex:
        out["simbad"] = f"query failed: {ex}"
    return out


def gaia_astrophysical(source_id, ra=None, dec=None) -> dict:
    """Gaia DR3 FLAME / GSP-Phot stellar parameters for one source (ESA archive, else VizieR I/355/paramp)."""
    try:
        res = _gaia_astrophysical_esa(source_id)
        if res:
            return res
    except Exception:
        pass
    if ra is None:
        return {}
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    # VizieR cones are evaluated at J2000; use a generous radius and match on source_id
    r = vizier_query(SkyCoord(ra * u.deg, dec * u.deg), 30.0, "I/355/paramp",
                     columns=["Source", "Teff", "logg", "Rad", "Rad-Flame", "Mass-Flame"])
    if len(r) == 0:
        return {}
    d = r[0].to_pandas()
    d = d[d["Source"].astype("int64") == int(source_id)]
    if len(d) == 0:
        return {}
    d = d.iloc[0]
    return dict(teff_gspphot=d["Teff"], logg_gspphot=d["logg"], radius_gspphot=d["Rad"],
                radius_flame=d["Rad-Flame"], mass_flame=d["Mass-Flame"])


def _gaia_astrophysical_esa(source_id) -> dict:
    if _ESA_DOWN:
        raise RuntimeError("ESA archive down")
    from astroquery.gaia import Gaia
    q = f"""SELECT teff_gspphot, logg_gspphot, radius_gspphot, radius_flame, mass_flame
            FROM gaiadr3.astrophysical_parameters WHERE source_id = {int(source_id)}"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = Gaia.launch_job(q).get_results().to_pandas()
    return {} if len(r) == 0 else r.iloc[0].to_dict()


def fill_missing_star_params(star: dict, neighbours: pd.DataFrame, log=print) -> dict:
    """If the TIC lacks Teff / R / M, fall back to Gaia DR3 for the source at the target position.
    Provenance is recorded in star['param_source']."""
    star = dict(star)
    star.setdefault("param_source", "TIC")
    need = [k for k in ("Teff", "R", "M") if not np.isfinite(star.get(k, np.nan))]
    if not need or neighbours is None or len(neighbours) == 0:
        return star
    row = target_gaia_row(neighbours, star.get("gaia_id"))
    if row is None or row["sep"] > 3.0:
        return star
    ap = gaia_astrophysical(int(neighbours.at[row.name, "source_id"]), row["ra"], row["dec"])
    used = []
    if "Teff" in need and np.isfinite(_f(ap.get("teff_gspphot"))):
        star["Teff"], star["e_Teff"] = _f(ap["teff_gspphot"]), 200.0; used.append("Teff")
    if "R" in need:
        r = _f(ap.get("radius_flame"));  r = r if np.isfinite(r) else _f(ap.get("radius_gspphot"))
        if np.isfinite(r):
            star["R"], star["e_R"] = r, 0.1 * r; used.append("R")
    if "M" in need:
        m = _f(ap.get("mass_flame"))
        if not np.isfinite(m) and np.isfinite(_f(ap.get("logg_gspphot"))) and np.isfinite(star.get("R", np.nan)):
            m = 10 ** _f(ap["logg_gspphot"]) * star["R"] ** 2 / 27420.0
        if np.isfinite(m):
            star["M"], star["e_M"] = m, 0.2 * m; used.append("M")
    if np.isfinite(star.get("M", np.nan)) and np.isfinite(star.get("R", np.nan)):
        star["rho"] = 1.41 * star["M"] / star["R"] ** 3
        star["e_rho"] = star["rho"] * np.hypot(star["e_M"] / star["M"], 3 * star["e_R"] / star["R"])
    if used:
        star["param_source"] = f"TIC + Gaia DR3 ({', '.join(used)})"
        star["gaia_id"] = str(neighbours.at[row.name, "source_id"])
        log(f"  stellar parameters from Gaia DR3 for: {used}")
    return star
