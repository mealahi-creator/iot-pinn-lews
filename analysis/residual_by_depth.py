"""Richards residual against depth after training (Table S12 and Fig. S5).

During training the residual is penalised only at the collocation depths 0.30 and
0.50 m. This script evaluates the squared normalised residual (Eq. 8, residual divided
by (theta_s - theta_r) / (t_max - t_min)) of the stored main-run networks (seed 42,
full budget) at 11 depths from 0 to 0.5 m, on the validation and test inputs of the
chronological split.

The data preparation, network class and residual are taken unchanged from
notebooks/01_main_chronological.ipynb (run with PREP_ONLY = True, i.e. no training).

Usage:  python analysis/residual_by_depth.py            (CPU, about 1-2 min)
Output: results/chrono/residual_by_depth.csv and results/chrono/fig_residual_by_depth.png
"""
import os, io, json, contextlib, tempfile
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "results", "chrono")
os.chdir(REPO)

# --- namespace of notebook 01: data, VG parameters, network class, residual (no training) ---
nb = json.load(open(os.path.join(REPO, "notebooks", "01_main_chronological.ipynb"), encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
os.environ["PINN_RESULTS_DIR"] = tempfile.mkdtemp()
G = {"__name__": "__main__", "display": lambda *a, **k: None}
setup = (cells[0].replace('SPLIT_MODE = "chrono"', 'SPLIT_MODE = "chrono"').replace("PREP_ONLY = False", "PREP_ONLY = True")
                 .replace("\nREUSE_STORED = True\n", "\nREUSE_STORED = False\n"))
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(setup, "setup", "exec"), G)
    try:
        exec(compile(cells[1], "main", "exec"), G)
    except SystemExit:
        pass

torch.set_grad_enabled(True)
DEV = G["DEVICE"]
def load(fname):
    ck = torch.load(os.path.join(OUT, fname), map_location=DEV, weights_only=False)
    a = ck["model_architecture"]
    m = G["RichardsPINN"](feat_dim=a["feat_dim"], width=a["width"], depth=a["depth"], act=a["act"], taper=a["taper"]).to(DEV)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m

nets = {"PIML": load("piml_slope_model_108_pinn_richards.pt"),
        "data-only": load("piml_slope_model_108_ml_baseline_final.pt")}
sets = {"val": (G["X_val"], G["t_sec_val"]), "test": (G["X_te"], G["t_sec_te"])}
T_MIN, T_MAX, Z_MAX, SCALE = G["T_MIN"], G["T_MAX"], G["Z_MAX"], G["DTHDT_SCALE"]
DEPTHS = np.round(np.arange(0.0, 0.501, 0.05), 2)

def sq_norm_residual(m, X, tsec, z, chunk=2048):
    out = []
    for i in range(0, len(X), chunk):
        n = min(chunk, len(X) - i)
        zc = torch.full((n, 1), z / Z_MAX, dtype=torch.float32, device=DEV, requires_grad=True)
        tc = torch.tensor(((tsec[i:i + n] - T_MIN) / (T_MAX - T_MIN))[:, None], dtype=torch.float32,
                          device=DEV, requires_grad=True)
        fc = torch.tensor(X[i:i + n], dtype=torch.float32, device=DEV)
        r, _, _ = G["richards_residual"](m, zc, tc, fc)
        out.append(((r / (SCALE + 1e-12)) ** 2).detach().cpu().numpy().ravel())
    return np.concatenate(out)

rows = []
for z in DEPTHS:
    row = {"z_m": z}
    for name, m in nets.items():
        for s, (X, t) in sets.items():
            r2 = sq_norm_residual(m, X, t, float(z))
            row[f"{name}_{s}_mean"] = r2.mean(); row[f"{name}_{s}_p95"] = np.percentile(r2, 95)
    rows.append(row)
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, "residual_by_depth.csv"), index=False)
pd.set_option("display.width", 200)
print(tab[["z_m", "PIML_val_mean", "PIML_val_p95", "PIML_test_mean", "PIML_test_p95",
           "data-only_val_mean", "data-only_test_mean"]].to_string(index=False, float_format=lambda v: f"{v:.2e}"))

fig, ax = plt.subplots(figsize=(4.5, 4.2))
for name, c in (("PIML", "#0f766e"), ("data-only", "#b91c1c")):
    for s, ls in (("val", "-"), ("test", "--")):
        ax.semilogx(tab[f"{name}_{s}_mean"], tab["z_m"], ls, color=c, marker="o", ms=3, label=f"{name}, {s}")
for zc in (0.30, 0.50):
    ax.axhline(zc, color="0.6", lw=0.8, ls=":")
ax.invert_yaxis(); ax.set_xlabel("Mean squared normalised Richards residual"); ax.set_ylabel("Depth z (m)")
ax.legend(fontsize=8, frameon=False); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_residual_by_depth.png"), dpi=300)
print("saved", os.path.join(OUT, "residual_by_depth.csv"))
