import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (tesspipe)
import sys, time, json
import numpy as np
from tesspipe import data, detrend, search, vet, context
tic, secs = int(sys.argv[1]), [int(s) for s in sys.argv[2].split(",")]
t0 = time.time()
lcd = data.fetch(tic, sectors=secs)
print(f"TIC {tic}: {lcd.author} {lcd.exptime_s}s sectors={lcd.sectors} N={lcd.time.size}")
star = context.tic_params(tic)
print("TIC star:", {k: star.get(k) for k in ("Teff","R","M","rho","e_rho","Tmag","contratio")})
flat, trend = detrend.detrend(lcd.time, lcd.flux)
ok = detrend.clean_outliers(lcd.time, flat, lcd.flux_err)
sigs, s2 = search.search(lcd.time[ok], flat[ok], lcd.flux_err[ok], lcd.exptime_s/86400, tic)
for s in sigs[:int(sys.argv[3]) if len(sys.argv)>3 else 1]:
    v = vet.vet_signal(lcd, s, star)
    fs = v["fit"]
    print(f"   fit: P={fs['P'][1]:.6f} rp/rs={fs['rp_rs'][1]:.4f} b={fs['b'][1]:.2f} rho={fs['rho_gcc'][1]:.2f} Rp={fs['Rp_earth'][1]:.2f}Re ({fs['Rp_jup'][1]:.2f}RJ) T14={fs['T14_h'][1]:.2f}h acc={fs['acceptance']:.2f} beta={v['beta']:.2f}")
    for k, tv in v["tests"].items():
        print("     ", k, json.dumps({a: b for a, b in tv.items() if a not in ("epochs","depths_ppm","errs_ppm")}, default=lambda o: round(float(o),4) if isinstance(o,(float,np.floating)) else str(o))[:400])
print(f"elapsed {time.time()-t0:.0f}s")
