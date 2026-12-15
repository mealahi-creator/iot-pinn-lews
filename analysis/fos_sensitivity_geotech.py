"""Factor-of-safety sensitivity at Dev108 (Section 4.8 and Table S13 of the paper).

Reads results/chrono/fos_timeseries_main.csv (predicted theta of the main-run
physics-informed network) and recomputes the infinite-slope FoS (Eq. 13):
  1. one-at-a-time changes of the assumed c', phi', unit weight gamma and slip depth H
     (Table S13), with the values of c' and phi' at which the minimum reaches 1.3 / 1.0;
  2. the states above 0.50 m3 m-3 (upper limit of the probe's stated accuracy):
     excluded, or theta capped at 0.50 (Table S13, last two rows);
  3. probe calibration errors (Section 4.8): shift by +-0.03 m3 m-3 or scaling by
     +-5-10 %, with theta_s moved with the record (Section 2.3); and a non-linear error
     of +-0.03 m3 m-3 at mid-range (parabolic in theta, zero at the record extremes).
Nothing is retrained. Pore pressure u = Se * gamma_w * psi at the sensor depth is
applied at depth H (Section 3.8).

Usage:  python analysis/fos_sensitivity_geotech.py [results/chrono]
Output: <dir>/fos_sensitivity_geotech.csv and <dir>/fos_sensitivity_calibration.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq

d = sys.argv[1] if len(sys.argv) > 1 else "results/chrono"
f = pd.read_csv(f"{d}/fos_timeseries_main.csv")
theta = f["theta_piml"].to_numpy()
test = (f["split"] == "test").to_numpy()

# Dev108 parameters (Table 1)
ALPHA, N, TH_R, TH_S = 5.9, 1.48, 0.05, 0.55       # m-1, -, m3 m-3, m3 m-3
M, G_W, G = 1 - 1 / N, 9.81, 9.81                  # -, kN m-3, m s-2
BASE = dict(c=5.0, phi=28.0, gamma=14.715, H=1.0, beta=33.0)

def pore_pressure(th, th_s=TH_S, th_r=TH_R):
    se = np.clip((th - th_r) / (th_s - th_r), 1e-6, 1 - 1e-9)
    psi = -(1 / ALPHA) * (se ** (-1 / M) - 1) ** (1 / N)       # m (vGM, Eq. 3)
    return se * G_W * psi                                        # kPa

def fos(u, c, phi, gamma, H, beta):
    b, p = np.radians(beta), np.radians(phi)
    return (c + (gamma * H * np.cos(b) ** 2 - u) * np.tan(p)) / (gamma * H * np.sin(b) * np.cos(b))

u0 = pore_pressure(theta)
assert np.abs(u0 - f["u_piml_kPa"].to_numpy()).max() < 1e-4, "pore pressure does not match the saved series"
assert abs(fos(u0, **BASE).min() - f["FoS_piml"].min()) < 1e-6, "base case does not reproduce the saved FoS"

def row(name, value, u=u0, mask=None, **kw):
    p = {**BASE, **kw}
    x = fos(u, **p)
    keep = np.ones_like(x, bool) if mask is None else mask
    return dict(parameter=name, value=value, FoS_min_record=x[keep].min(), FoS_min_test=x[keep & test].min(),
                FoS_mean=x[keep].mean(), pct_time_below_1p3=100 * (x[keep] < 1.3).mean())

rows = [row("base case", "c' 5 kPa, phi' 28 deg, gamma 14.715 kN m-3, H 1.0 m")]
rows += [row("c' (kPa)", c, c=c) for c in (0, 2, 3, 4, 5, 7.5, 10)]
rows += [row("phi' (deg)", p, phi=p) for p in (24, 26, 28, 30, 32)]
rows += [row("gamma (kN m-3)", f"{rho * G:.1f} (rho {rho} g cm-3)", gamma=rho * G) for rho in (1.3, 1.5, 1.7, 1.9)]
rows += [row("H (m)", h, H=h) for h in (0.5, 1.0, 1.5, 2.0)]
hi = theta > 0.50
rows.append(row("theta > 0.50 excluded", f"{hi.sum():,} predicted states ({100 * hi.mean():.1f} %)", mask=~hi))
rows.append(row("theta capped at 0.50", "u from min(theta, 0.50)", u=pore_pressure(np.minimum(theta, 0.50))))
tab = pd.DataFrame(rows)
tab.to_csv(f"{d}/fos_sensitivity_geotech.csv", index=False)
pd.set_option("display.width", 160)
print(tab.round(3).to_string(index=False))
print(f"\nmeasured readings above 0.50 m3 m-3: {(f['theta_obs'] > 0.50).sum():,} of {len(f):,}")

fmin = lambda **kw: fos(u0, **{**BASE, **kw}).min()
print(f"whole-record minimum = 1.3 at c' = {brentq(lambda c: fmin(c=c) - 1.3, 0, 10):.2f} kPa "
      f"or phi' = {brentq(lambda p: fmin(phi=p) - 1.3, 5, 28):.1f} deg; "
      f"= 1.0 at c' = {brentq(lambda c: fmin(c=c) - 1.0, 0, 10):.2f} kPa")

# probe calibration errors (Section 4.8)
cal = []
for dlt in (-0.03, 0.03):
    cal.append(("shift", dlt, pore_pressure(theta + dlt, th_s=TH_S + dlt)))
for k in (0.90, 0.95, 1.05, 1.10):
    cal.append(("scale", k, pore_pressure(theta * k, th_s=TH_S * k)))
x = (theta - theta.min()) / (theta.max() - theta.min())
for s in (-0.03, 0.03):
    cal.append(("non-linear (mid-range)", s, pore_pressure(theta + s * 4 * x * (1 - x))))
F0 = fos(u0, **BASE)
cal = pd.DataFrame([dict(error=e, value=v, FoS_min=fos(u, **BASE).min(),
                         change_of_min=fos(u, **BASE).min() - F0.min(),
                         max_change_any_state=np.abs(fos(u, **BASE) - F0).max()) for e, v, u in cal])
cal.to_csv(f"{d}/fos_sensitivity_calibration.csv", index=False)
print("\nCalibration errors (base FoS_min %.3f, at theta = %.3f):" % (F0.min(), theta[F0.argmin()]))
print(cal.round(4).to_string(index=False))
