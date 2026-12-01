"""Phase 3: OOF age acceleration (sex contrast) + model comparison + top CpGs.
Mirrors phase2_own_clock.py helpers exactly (float32 matrix, train-only impute+select).
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from lightgbm import LGBMRegressor
import joblib

ROOT = "/Users/Apple/Desktop/科研项目/epigenetic-aging-clock"
t0 = time.time()
dnam = pd.read_pickle(ROOT + "/data/dnam.pkl")
meta = pd.read_pickle(ROOT + "/data/metadata.pkl")
age = pd.to_numeric(meta["age"], errors="coerce")
keep = age.notna().to_numpy()
cpg_ids = dnam.index.to_numpy()
X = dnam.T.to_numpy(dtype=np.float32)[keep]
y = age.to_numpy(dtype=np.float64)[keep]
samples = meta.index.to_numpy()[keep]
sex_raw = meta["sex"].to_numpy()[keep]
del dnam
SEX_MAP = {"0": "female", "1": "male"}  # biolearn standardize_sex: 0=female, 1=male
sex = pd.Series(sex_raw).astype(str).map(SEX_MAP).to_numpy()
print("X", X.shape, "sex counts", pd.Series(sex).value_counts().to_dict(), flush=True)

def fit_impute(Xtr):
    mu = np.nanmean(Xtr, axis=0)
    return np.where(np.isnan(mu), 0.0, mu)

def fill(X, mu):
    X = X.copy()
    m = np.isnan(X)
    if m.any():
        X[m] = np.take(mu, np.where(m)[1])
    return X

def top_k_corr(Xtr, ytr, k=2000):
    Xc = Xtr - Xtr.mean(axis=0)
    yc = ytr - ytr.mean()
    sx = np.sqrt((Xc * Xc).sum(axis=0))
    sy = np.sqrt((yc * yc).sum())
    denom = sx * sy
    cov = Xc.T @ yc
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
    sel = np.argsort(-np.abs(corr))[:k]
    return sel, corr

def metrics(ytrue, ypred):
    return {"MAE": round(float(mean_absolute_error(ytrue, ypred)), 3),
            "R2": round(float(r2_score(ytrue, ypred)), 4),
            "pearson_r": round(float(np.corrcoef(ytrue, ypred)[0, 1]), 4)}

def make_pipe():
    return Pipeline([("scaler", StandardScaler()),
                     ("enet", ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
                                           cv=5, max_iter=20000, random_state=42, n_jobs=-1))])

# ---------- A. out-of-fold predictions -> age acceleration ----------
idx = np.arange(len(y))
oof = np.empty(len(y))
fold_id = np.empty(len(y), dtype=int)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
for f, (tr, te) in enumerate(kf.split(idx)):
    tf = time.time()
    mu = fit_impute(X[tr])
    Xtr_f, Xte_f = fill(X[tr], mu), fill(X[te], mu)
    sel, _ = top_k_corr(Xtr_f, y[tr], 2000)
    pipe = make_pipe()
    pipe.fit(Xtr_f[:, sel], y[tr])
    oof[te] = pipe.predict(Xte_f[:, sel])
    fold_id[te] = f
    print(f"OOF fold {f}: n_train={len(tr)} n_test={len(te)} fold_MAE={mean_absolute_error(y[te], oof[te]):.3f} ({time.time()-tf:.0f}s)", flush=True)
    del Xtr_f, Xte_f, pipe

diff = oof - y
slope, intercept = np.polyfit(y, oof, 1)
resid = oof - (slope * y + intercept)
corr_diff_age = float(np.corrcoef(diff, y)[0, 1])
corr_resid_age = float(np.corrcoef(resid, y)[0, 1])
oof_metrics = metrics(y, oof)
print("OOF overall", oof_metrics, "corr(diff,age)", round(corr_diff_age, 4), "corr(resid,age)", round(corr_resid_age, 4), flush=True)

acc = pd.DataFrame({"sample": samples, "age": y, "sex": sex, "fold": fold_id,
                    "oof_pred": oof, "accel_diff": diff, "accel_resid": resid})
acc.to_csv(ROOT + "/results/age_acceleration.csv", index=False)

def group_test(values, label):
    f = values[sex == "female"]; m = values[sex == "male"]
    tt = stats.ttest_ind(f, m, equal_var=False)
    mw = stats.mannwhitneyu(f, m, alternative="two-sided")
    out = {"measure": label,
           "female": {"n": int(len(f)), "mean": round(float(f.mean()), 3), "sd": round(float(f.std(ddof=1)), 3)},
           "male": {"n": int(len(m)), "mean": round(float(m.mean()), 3), "sd": round(float(m.std(ddof=1)), 3)},
           "mean_diff_male_minus_female": round(float(m.mean() - f.mean()), 3),
           "welch_t": round(float(tt.statistic), 3), "welch_p": float(tt.pvalue),
           "mannwhitney_U": float(mw.statistic), "mannwhitney_p": float(mw.pvalue)}
    print("SEX", json.dumps(out), flush=True)
    return out

sex_resid = group_test(resid, "accel_resid")
sex_diff = group_test(diff, "accel_diff")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axes[0]
data_f = resid[sex == "female"]; data_m = resid[sex == "male"]
bp = ax.boxplot([data_f, data_m], tick_labels=["female (n=%d)" % len(data_f), "male (n=%d)" % len(data_m)],
                widths=0.5, patch_artist=True, showfliers=False)
for patch, c in zip(bp["boxes"], ["tab:pink", "tab:blue"]):
    patch.set_facecolor(c); patch.set_alpha(0.4)
rng = np.random.default_rng(0)
for i, d in enumerate([data_f, data_m], start=1):
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=5, alpha=0.25, color="gray", edgecolors="none")
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_ylabel("Age acceleration (residual, years)")
ax.set_title(f"Residual acceleration by sex\nWelch p={sex_resid['welch_p']:.3f}, MW p={sex_resid['mannwhitney_p']:.3f}")
ax = axes[1]
for s, c in [("female", "tab:pink"), ("male", "tab:blue")]:
    msk = sex == s
    ax.scatter(y[msk], diff[msk], s=8, alpha=0.4, color=c, edgecolors="none", label=s)
ax.axhline(0, color="k", lw=0.8, ls="--")
ax.set_xlabel("Chronological age (years)"); ax.set_ylabel("Simple difference (pred - age, years)")
ax.set_title(f"Simple diff is age-dependent: r={corr_diff_age:.3f}\nresidual removes it: r={corr_resid_age:.3f}")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT + "/figures/age_acceleration_by_sex.png", dpi=150)
plt.close(fig)

# ---------- B. model comparison on the Phase-2 split ----------
bundle = joblib.load(ROOT + "/results/own_clock_model.joblib")
sel_cpgs = bundle["selected_cpgs"]
pos = {c: i for i, c in enumerate(cpg_ids)}
sel_idx = np.array([pos[c] for c in sel_cpgs])
Xsel = fill(X[:, sel_idx], bundle["impute_mean_selected"])
tr, te = bundle["train_idx"], bundle["test_idx"]
del X
rows = []

tf = time.time()
pipe_en = make_pipe()
pipe_en.fit(Xsel[tr], y[tr])
pred_en = pipe_en.predict(Xsel[te])
enet = pipe_en.named_steps["enet"]
rows.append({"model": "ElasticNet (ours)", **metrics(y[te], pred_en),
             "features_used": int((enet.coef_ != 0).sum()), "fit_seconds": round(time.time() - tf, 1)})
mae_match = abs(rows[0]["MAE"] - 3.462) < 0.01
print("ENET refit matches phase2:", mae_match, rows[0], flush=True)

tf = time.time()
pipe_ridge = Pipeline([("scaler", StandardScaler()),
                       ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 13), cv=5))])
pipe_ridge.fit(Xsel[tr], y[tr])
pred_ridge = pipe_ridge.predict(Xsel[te])
rows.append({"model": "Ridge", **metrics(y[te], pred_ridge),
             "features_used": int(Xsel.shape[1]), "fit_seconds": round(time.time() - tf, 1),
             "alpha": float(pipe_ridge.named_steps["ridge"].alpha_)})
print("RIDGE", rows[-1], flush=True)

tf = time.time()
lgb = LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=42, n_jobs=-1, verbosity=-1)
lgb.fit(Xsel[tr], y[tr])
pred_lgb = lgb.predict(Xsel[te])
imp = lgb.booster_.feature_importance(importance_type="split")
rows.append({"model": "LightGBM", **metrics(y[te], pred_lgb),
             "features_used": int((imp > 0).sum()), "fit_seconds": round(time.time() - tf, 1)})
print("LGBM", rows[-1], flush=True)

comp = pd.DataFrame(rows)
comp.to_csv(ROOT + "/results/model_comparison.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
colors = ["tab:blue", "tab:orange", "tab:green"]
axes[0].bar(comp["model"], comp["MAE"], color=colors)
for i, v in enumerate(comp["MAE"]):
    axes[0].text(i, v + 0.05, f"{v:.2f}", ha="center")
axes[0].set_ylabel("Test MAE (years)"); axes[0].set_title("Accuracy (same 132-sample test set)")
axes[0].tick_params(axis="x", rotation=12)
axes[1].bar(comp["model"], comp["features_used"], color=colors)
for i, v in enumerate(comp["features_used"]):
    axes[1].text(i, v + 20, str(v), ha="center")
axes[1].set_ylabel("CpGs used (nonzero / split>0)"); axes[1].set_title("Assay cost proxy: fewer sites = cheaper panel")
axes[1].tick_params(axis="x", rotation=12)
fig.tight_layout()
fig.savefig(ROOT + "/figures/model_comparison.png", dpi=150)
plt.close(fig)

# ---------- C. top CpGs by effective weight ----------
scaler = pipe_en.named_steps["scaler"]
eff = enet.coef_ / scaler.scale_
order = np.argsort(-np.abs(eff))[:10]
corr_df = pd.read_csv(ROOT + "/results/selected_cpgs.csv").set_index("cpg")
import importlib.util
spec = importlib.util.find_spec("biolearn")
pkg = Path(spec.origin).parent
clock_sets = {}
for name, fname in [("Horvathv1", "Horvath1.csv"), ("Hannum", "Hannum.csv"), ("PhenoAge", "PhenoAge.csv")]:
    hits = list(pkg.rglob(fname))
    if hits:
        dfc = pd.read_csv(hits[0])
        clock_sets[name] = set(dfc.iloc[:, 0].astype(str))
    else:
        clock_sets[name] = set()
top = pd.DataFrame({"cpg": sel_cpgs[order], "weight_effective": eff[order],
                    "corr_train": [float(corr_df.loc[c, "corr_train"]) for c in sel_cpgs[order]]})
for name, s in clock_sets.items():
    top["in_" + name] = top["cpg"].isin(s)
top.to_csv(ROOT + "/results/top_cpgs.csv", index=False)
print("TOP10\n", top.to_string(index=False), flush=True)

gate_resid = abs(corr_resid_age) < abs(corr_diff_age)
summary = {"oof_overall": oof_metrics, "oof_regression_slope": round(float(slope), 4),
           "corr_diff_age": round(corr_diff_age, 4), "corr_resid_age": round(corr_resid_age, 4),
           "gate_resid_decorrelated": bool(gate_resid),
           "sex_test_resid": sex_resid, "sex_test_diff": sex_diff,
           "model_comparison": rows, "enet_refit_matches_phase2": bool(mae_match),
           "top10_cpgs": top.to_dict(orient="records"),
           "seconds": round(time.time() - t0, 1)}
with open(ROOT + "/results/phase3_summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
print("GATE resid_decorrelated", "PASS" if gate_resid else "FAIL", "| DONE", round(time.time() - t0, 1), "s", flush=True)
