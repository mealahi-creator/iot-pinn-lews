"""Saturated hydraulic conductivity of the field site from the Saxton–Rawls (2006)
pedotransfer equations (Section 2.1 and Table 1 of the paper).

Saxton, K.E., Rawls, W.J., 2006. Soil water characteristic estimates by texture and
organic matter for hydrologic solutions. Soil Sci. Soc. Am. J. 70, 1569–1578.
Equations 1–16 of Table 1 of that paper, without density or gravel adjustment.

Inputs: composite texture of the site (clay 30.88 %, sand 61.12 %) and organic matter.
Organic matter was not measured; 0.5 % is the value used in the paper, and 1.5 % is
the lower bound of the medium class reported by the Land Development Department for
the upland soil series of the area (sensitivity check of Section 2.1).

Usage:  python analysis/saxton_rawls.py
"""
import math

def saxton_rawls(sand_pct, clay_pct, om_pct):
    S, C, OM = sand_pct / 100.0, clay_pct / 100.0, om_pct       # S, C as fractions, OM in %
    t1500t = -0.024*S + 0.487*C + 0.006*OM + 0.005*S*OM - 0.013*C*OM + 0.068*S*C + 0.031
    t1500 = t1500t + (0.14*t1500t - 0.02)                           # Eq. 1
    t33t = -0.251*S + 0.195*C + 0.011*OM + 0.006*S*OM - 0.027*C*OM + 0.452*S*C + 0.299
    t33 = t33t + (1.283*t33t**2 - 0.374*t33t - 0.015)               # Eq. 2
    tS33t = 0.278*S + 0.034*C + 0.022*OM - 0.018*S*OM - 0.027*C*OM - 0.584*S*C + 0.078
    tS33 = tS33t + (0.636*tS33t - 0.107)                            # Eq. 3
    tS = t33 + tS33 - 0.097*S + 0.043                               # Eq. 5
    B = (math.log(1500) - math.log(33)) / (math.log(t33) - math.log(t1500))   # Eq. 15
    lam = 1.0 / B                                                   # Eq. 18
    Ks = 1930.0 * (tS - t33) ** (3.0 - lam)                         # Eq. 16, mm h-1
    return dict(theta1500=t1500, theta33=t33, thetaS=tS, lam=lam, Ks_mm_h=Ks)

if __name__ == "__main__":
    SAND, CLAY = 61.12, 30.88
    base = None
    for om in (0.5, 1.5, 2.5, 3.5):
        r = saxton_rawls(SAND, CLAY, om)
        base = base or r["Ks_mm_h"]
        print(f"OM {om:3.1f} %:  Ks = {r['Ks_mm_h']:.2f} mm/h = {r['Ks_mm_h']/1000:.4f} m/h "
              f"({100*(r['Ks_mm_h']/base-1):+.0f} % vs OM 0.5 %);  theta_S = {r['thetaS']:.3f}, "
              f"theta_33 = {r['theta33']:.3f}, theta_1500 = {r['theta1500']:.3f}")
