"""Effect of the target smoothing on the classical models (Table S14).

The networks use a trailing 5-point (10-min) median of theta, applied before the target
and the 15 lagged inputs are formed (Section 2.4). This script refits persistence, a
ridge ARX model and a random forest (a) on the smoothed series, exactly as in the paper,
and (b) on the unsmoothed readings (window 1), and scores both on the chronological test
period (12-29 September 2026). For (a) the RMSE is also given against the raw readings.
The data preparation is taken unchanged from notebooks/01_main_chronological.ipynb
(PREP_ONLY = True, i.e. no network training); only ROLL_W differs between (a) and (b).

Usage:  python analysis/smoothing_check.py        (CPU, a few minutes)
Output: results/chrono/smoothing_check.csv
"""
import os, io, json, contextlib, tempfile
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "results", "chrono")
os.chdir(REPO)
nb = json.load(open(os.path.join(REPO, "notebooks", "01_main_chronological.ipynb"), encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

def features(roll_w):
    os.environ["PINN_RESULTS_DIR"] = tempfile.mkdtemp()
    g = {"__name__": "__main__", "display": lambda *a, **k: None}
    setup = cells[0].replace("PREP_ONLY = False", "PREP_ONLY = True").replace("\nREUSE_STORED = True\n", "\nREUSE_STORED = False\n")
    main = cells[1].replace("ROLL_W = 5", f"ROLL_W = {roll_w}")
    assert f"ROLL_W = {roll_w}" in main
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(setup, "setup", "exec"), g)
        try: exec(compile(main, "main", "exec"), g)
        except SystemExit: pass
    return g

def norm(X, g):
    Xn = X.astype(np.float64).copy(); vg = g["VG"]
    Xn[:, 0] /= g["RAIN_MAX"]; Xn[:, 1:] = (X[:, 1:] - vg["theta_r"]) / (vg["theta_s"] - vg["theta_r"])
    return Xn

rmse = lambda a, b: 1e3 * float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))   # x 10^-3 m3 m-3
rows = []
for setting, w in (("smoothed", 5), ("unsmoothed", 1)):
    g = features(w)
    Xtr, Xte = norm(g["X_tr_raw"], g), norm(g["X_te_raw"], g)
    ytr, yte = g["theta_tr"].astype(np.float64), g["theta_te"].astype(np.float64)
    raw = g["THETA_RAW_BY_TS"].reindex(pd.to_datetime(g["ts_te"])).to_numpy()
    preds = {"Persistence": g["X_te_raw"][:, 1].astype(np.float64),
             "ARX (ridge)": RidgeCV(alphas=np.logspace(-8, 1, 19)).fit(Xtr, ytr).predict(Xte),
             "Random forest (seed 42)": RandomForestRegressor(300, min_samples_leaf=5, max_features=1.0, n_jobs=-1,
                                                              random_state=42).fit(Xtr, ytr).predict(Xte)}
    p0 = rmse(yte, preds["Persistence"])
    for name, p in preds.items():
        ok = ~np.isnan(raw)
        rows.append(dict(setting=setting, model=name, n_test=len(yte), rmse_vs_target=rmse(yte, p),
                         ratio_to_persistence=rmse(yte, p) / p0, rmse_vs_raw=rmse(raw[ok], p[ok])))
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, "smoothing_check.csv"), index=False)
pd.set_option("display.width", 160)
print(tab.round(3).to_string(index=False))
