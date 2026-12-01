"""Phase 2: leakage-safe own ElasticNet clock + two negative controls."""
import json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_absolute_error, r2_score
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
sex = meta["sex"].to_numpy()[keep]
del dnam
print("X", X.shape, "y", y.shape, flush=True)

idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=0.2, random_state=42)
Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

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

mu = fit_impute(Xtr)
Xtr_f, Xte_f = fill(Xtr, mu), fill(Xte, mu)
sel, corr = top_k_corr(Xtr_f, ytr, 2000)
pipe = make_pipe()
pipe.fit(Xtr_f[:, sel], ytr)
pred_te = pipe.predict(Xte_f[:, sel])
pred_tr = pipe.predict(Xtr_f[:, sel])
clean = metrics(yte, pred_te)
enet = pipe.named_steps["enet"]
n_nonzero = int((enet.coef_ != 0).sum())
base_mae = round(float(np.abs(yte - ytr.mean()).mean()), 3)
print("CLEAN", clean, "l1_ratio", float(enet.l1_ratio_), "alpha", float(enet.alpha_), "nonzero", n_nonzero, "baseline_MAE", base_mae, flush=True)

rng = np.random.default_rng(42)
ytr_sh = rng.permutation(ytr)
sel_sh, _ = top_k_corr(Xtr_f, ytr_sh, 2000)
pipe_sh = make_pipe()
pipe_sh.fit(Xtr_f[:, sel_sh], ytr_sh)
shuffle = metrics(yte, pipe_sh.predict(Xte_f[:, sel_sh]))
print("SHUFFLE_NEG_CTRL", shuffle, flush=True)

Xall_f = fill(X, mu)
sel_all, _ = top_k_corr(Xall_f, y, 2000)
del Xall_f
pipe_lk = make_pipe()
pipe_lk.fit(Xtr_f[:, sel_all], ytr)
leak = metrics(yte, pipe_lk.predict(Xte_f[:, sel_all]))
print("LEAK_DEMO", leak, "optimism_years", round(clean["MAE"] - leak["MAE"], 3), flush=True)

gate = clean["MAE"] < 8 and clean["R2"] > 0.6
neg1 = shuffle["MAE"] > clean["MAE"] + 3
neg2 = leak["MAE"] < clean["MAE"]
print("GATE", "PASS" if gate else "FAIL", "| negctrl_shuffle", "PASS" if neg1 else "FAIL", "| negctrl_leak", "PASS" if neg2 else "FAIL", flush=True)

joblib.dump({"pipeline": pipe, "selected_cpgs": cpg_ids[sel], "impute_mean_selected": mu[sel],
             "train_idx": tr, "test_idx": te, "samples": samples}, ROOT + "/results/own_clock_model.joblib")
pd.DataFrame({"cpg": cpg_ids[sel], "corr_train": corr[sel]}).to_csv(ROOT + "/results/selected_cpgs.csv", index=False)
pred_all = np.empty(len(y)); pred_all[tr] = pred_tr; pred_all[te] = pred_te
out = pd.DataFrame({"sample": samples, "age": y, "sex": sex,
                    "split": np.where(np.isin(idx, tr), "train", "test"), "pred_enet": pred_all})
out.to_csv(ROOT + "/results/own_clock_predictions.csv", index=False)
summary = {"n_train": int(len(tr)), "n_test": int(len(te)), "n_cpg_total": int(X.shape[1]), "n_cpg_selected": 2000,
           "clean_test": clean, "l1_ratio": float(enet.l1_ratio_), "alpha": float(enet.alpha_), "n_nonzero_weights": n_nonzero,
           "mean_predictor_baseline_MAE": base_mae, "shuffle_negative_control": shuffle,
           "leakage_demo_all_data_selection": leak, "leak_optimism_years": round(clean["MAE"] - leak["MAE"], 3),
           "gate_MAE_lt8_R2_gt0p6": gate, "seconds": round(time.time() - t0, 1)}
with open(ROOT + "/results/phase2_summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

fig, ax = plt.subplots(figsize=(6, 5.4))
ax.scatter(y[tr], pred_tr, s=8, alpha=0.25, color="gray", edgecolors="none", label="train")
ax.scatter(yte, pred_te, s=14, alpha=0.7, color="tab:blue", edgecolors="none", label="test")
lims = [15, 105]
ax.plot(lims, lims, "k--", lw=1)
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Chronological age (years)"); ax.set_ylabel("Predicted DNAm age (years)")
ax.set_title(f"Own ElasticNet clock (Top-2000 CpGs, train-only selection)\nTest MAE={clean['MAE']:.2f} y, R2={clean['R2']:.3f}, {n_nonzero} nonzero weights")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT + "/figures/own_clock_scatter.png", dpi=150)
print("DONE", json.dumps(summary), flush=True)
