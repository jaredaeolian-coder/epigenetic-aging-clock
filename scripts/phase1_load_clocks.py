"""Phase 1: load GSE40279 via biolearn, run classic clocks, save metrics + figure."""
import json, time, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from biolearn.data_library import DataLibrary
from biolearn.model_gallery import ModelGallery
from biolearn.util import get_data_file

ROOT = "/Users/Apple/Desktop/科研项目/epigenetic-aging-clock"
os.makedirs(ROOT + "/results", exist_ok=True)
os.makedirs(ROOT + "/figures", exist_ok=True)
t0 = time.time()

lib = DataLibrary()
src = lib.get("GSE40279")
src.path = ROOT + "/data/GSE40279_series_matrix.txt.gz"  # pre-downloaded local file
print("loading...", flush=True)
data = src.load()
print(f"loaded in {time.time()-t0:.1f}s", flush=True)
dnam, meta = data.dnam, data.metadata
print("dnam shape:", dnam.shape, "dtype:", dnam.dtypes.iloc[0])
print("metadata columns:", list(meta.columns))
print(meta.head(3).to_string())
age = pd.to_numeric(meta["age"], errors="coerce")
print("age: n=%d min=%.1f max=%.1f mean=%.2f nan=%d" % (age.notna().sum(), age.min(), age.max(), age.mean(), age.isna().sum()))
print("sex:", meta["sex"].value_counts().to_dict())
miss = float(dnam.isna().mean().mean())
print("missing fraction: %.5f" % miss)

dnam.to_pickle(ROOT + "/data/dnam.pkl")
meta.to_pickle(ROOT + "/data/metadata.pkl")
print("cached pickles", flush=True)

gallery = ModelGallery()
clock_files = {"Horvathv1": "Horvath1.csv", "Hannum": "Hannum.csv", "PhenoAge": "PhenoAge.csv"}
preds, metrics = {}, {}
for name in ["Horvathv1", "Hannum", "PhenoAge"]:
    t1 = time.time()
    try:
        clock = gallery.get(name)
        pred = clock.predict(data)
        if isinstance(pred, pd.DataFrame):
            pred = pred.iloc[:, 0]
        pred = pd.to_numeric(pred, errors="coerce")
        df = pd.DataFrame({"age": age, "pred": pred}).dropna()
        mae = float((df.pred - df.age).abs().mean())
        ss_res = float(((df.pred - df.age) ** 2).sum())
        ss_tot = float(((df.age - df.age.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot
        r = float(df.pred.corr(df.age))
        n_cpg = len(pd.read_csv(get_data_file(clock_files[name])))
        metrics[name] = {"n": int(len(df)), "MAE": round(mae, 3), "R2": round(r2, 4),
                         "pearson_r": round(r, 4), "clock_CpGs": n_cpg, "seconds": round(time.time()-t1, 1)}
        preds[name] = pred
        print(name, metrics[name], flush=True)
    except Exception as e:
        metrics[name] = {"error": repr(e)}
        print(name, "FAILED", repr(e), flush=True)

out = meta[["age", "sex"]].copy()
for name, p in preds.items():
    out[name] = p
out.to_csv(ROOT + "/results/classic_clock_predictions.csv")
summary = {"dataset": "GSE40279", "n_samples": int(dnam.shape[1]), "n_cpgs": int(dnam.shape[0]),
           "age_min": float(age.min()), "age_max": float(age.max()), "age_mean": float(age.mean()),
           "sex_counts": {str(k): int(v) for k, v in meta["sex"].value_counts().items()},
           "missing_fraction": miss, "clocks": metrics, "load_seconds": round(time.time()-t0, 1)}
with open(ROOT + "/results/phase1_summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

ok = [n for n in preds]
if ok:
    fig, axes = plt.subplots(1, len(ok), figsize=(5*len(ok), 4.6))
    if len(ok) == 1: axes = [axes]
    for ax, name in zip(axes, ok):
        df = pd.DataFrame({"age": age, "pred": preds[name]}).dropna()
        ax.scatter(df.age, df.pred, s=8, alpha=0.45, edgecolors="none")
        lims = [0, 105]
        ax.plot(lims, lims, "k--", lw=1)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("Chronological age (years)")
        ax.set_ylabel("Predicted DNAm age (years)")
        m = metrics[name]
        ax.set_title(f"{name}\nMAE={m['MAE']:.2f} y, R2={m['R2']:.3f}")
    fig.suptitle("Classic epigenetic clocks on GSE40279 (whole blood, n=%d)" % dnam.shape[1])
    fig.tight_layout()
    fig.savefig(ROOT + "/figures/classic_clocks_scatter.png", dpi=150)
print("DONE", json.dumps(metrics), flush=True)
