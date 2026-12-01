
"""Build the deliverable notebook (self-contained, Colab-compatible, relative paths)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
C = []

def md(s): C.append(nbf.v4.new_markdown_cell(s))
def code(s): C.append(nbf.v4.new_code_cell(s))

md(r'''# 表观遗传衰老时钟：从经典模型到自己的 ElasticNet

**数据**：GSE40279（Hannum et al., *Molecular Cell* 2013）——656 名 19–101 岁人类全血样本，Illumina 450k 甲基化芯片（biolearn 过滤后约 47.3 万个 CpG 位点）。

**思路**：把它当成一个带真实科研背景的回归任务——X = 甲基化 beta 矩阵（0–1），y = 实际年龄。本 notebook 依次完成：

1. 用 [biolearn](https://bio-learn.github.io/) 复现三个经典时钟（Horvath / Hannum / PhenoAge）；
2. 自建 ElasticNet 时钟，**防数据泄露**为第一原则（缺失填充与特征筛选只在训练集上拟合），并用两个负控验证结论可信；
3. 计算年龄加速（简单差值 + 回归残差两种定义），按性别对比；ElasticNet / Ridge / LightGBM 对比准确率与「检测成本」（位点数）；
4. 讨论局限：时钟预测得准 ≠ 能当临床替代终点。

**运行方式**：Python 3.10+，安装 biolearn、scikit-learn、lightgbm、matplotlib、pandas、scipy、joblib；Colab 只需补一行 !pip install biolearn。数据自动从 GEO 下载（约 1.2GB）；若本地已有 data/GSE40279_series_matrix.txt.gz 则优先使用。无需 GPU，峰值内存约 6GB，全程约 12 分钟。

**许可提示**：Horvathv1 / PhenoAge 的时钟系数带 CLOCK Foundation 非商业使用限制（商业需授权）；本项目仅用于学习与科研。''')

code(r'''%matplotlib inline
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from lightgbm import LGBMRegressor
import joblib

ROOT = Path(".").resolve()
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "figures").mkdir(exist_ok=True)
RS = 42        # 全局随机种子：保证可复现
TOP_K = 2000   # 特征筛选保留的 CpG 数
print("ROOT:", ROOT)''')

md(r'''## 1. 加载数据：一张标准的二维表

DataLibrary().get("GSE40279") 返回数据源，.load() 得到 GeoData：metadata（样本 × 临床字段）与 dnam（**CpG × 样本** 的甲基化 beta 矩阵）。注意方向：行是位点、列是样本，建模前要转置。''')

code(r'''from biolearn.data_library import DataLibrary

DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
src = DataLibrary().get("GSE40279")
local = DATA / "GSE40279_series_matrix.txt.gz"
if local.exists():
    src.path = str(local)   # 优先用已下载的本地文件
    print("using local file:", local)
else:
    print("downloading from GEO via biolearn (~1.2GB)...")
t0 = time.time()
data = src.load()
dnam, meta = data.dnam, data.metadata
print(f"loaded in {time.time()-t0:.1f}s")
print("dnam (CpG x samples):", dnam.shape)
age = pd.to_numeric(meta["age"], errors="coerce")
print("age: n=%d range=%.0f-%.0f mean=%.1f" % (age.notna().sum(), age.min(), age.max(), age.mean()))
print("sex (0=female, 1=male):", meta["sex"].value_counts().to_dict())
print("missing fraction: %.5f" % float(dnam.isna().mean().mean()))''')

md(r'''## 2. 经典时钟：站在巨人肩膀上

- **Horvathv1 (2013)**：353 个 CpG，多组织通用，最经典的「DNAm 年龄」；
- **Hannum (2013)**：71 个 CpG，就在本数据集的全血上训练（所以它有主场优势）；
- **PhenoAge (2018)**：514 个 CpG，训练目标是**死亡/临床风险**而非实际年龄——对年龄的 MAE 偏大是预期行为，不是 bug。

散点图虚线为 y=x：点越贴线，时钟越准。''')

code(r'''from biolearn.model_gallery import ModelGallery
from biolearn.util import get_data_file

gallery = ModelGallery()
clock_files = {"Horvathv1": "Horvath1.csv", "Hannum": "Hannum.csv", "PhenoAge": "PhenoAge.csv"}
preds, classic_metrics = {}, {}
for name in ["Horvathv1", "Hannum", "PhenoAge"]:
    t1 = time.time()
    clock = gallery.get(name)
    pred = clock.predict(data)
    if isinstance(pred, pd.DataFrame):
        pred = pred.iloc[:, 0]
    pred = pd.to_numeric(pred, errors="coerce")
    df = pd.DataFrame({"age": age, "pred": pred}).dropna()
    mae = float((df.pred - df.age).abs().mean())
    ss_res = float(((df.pred - df.age) ** 2).sum())
    ss_tot = float(((df.age - df.age.mean()) ** 2).sum())
    classic_metrics[name] = {"n": int(len(df)), "MAE": round(mae, 3), "R2": round(1 - ss_res / ss_tot, 4),
                             "pearson_r": round(float(df.pred.corr(df.age)), 4),
                             "clock_CpGs": len(pd.read_csv(get_data_file(clock_files[name]))),
                             "seconds": round(time.time() - t1, 1)}
    preds[name] = pred
    print(name, classic_metrics[name])

out = meta[["age", "sex"]].copy()
for name, p in preds.items():
    out[name] = p
out.to_csv(ROOT / "results/classic_clock_predictions.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, name in zip(axes, preds):
    df = pd.DataFrame({"age": age, "pred": preds[name]}).dropna()
    ax.scatter(df.age, df.pred, s=8, alpha=0.45, edgecolors="none")
    lims = [0, 105]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Chronological age (years)")
    ax.set_ylabel("Predicted DNAm age (years)")
    m = classic_metrics[name]
    ax.set_title(f"{name}\nMAE={m['MAE']:.2f} y, R2={m['R2']:.3f}")
fig.suptitle("Classic epigenetic clocks on GSE40279 (whole blood, n=%d)" % dnam.shape[1])
fig.tight_layout()
fig.savefig(ROOT / "figures/classic_clocks_scatter.png", dpi=150)
plt.show()''')

md(r'''## 3. 自己的时钟：防泄露是第一原则

三个最容易踩的坑：

1. **特征筛选泄露**：在全量数据上算相关性挑 Top-2000 再划分训练/测试 → 测试误差虚高（乐观偏差）。正确做法：先划分，只在 train 上算相关性。
2. **填充泄露**：用全量均值填缺失同样是泄露；要用训练集均值。
3. **内存**：47 万列全量 float64 约 2.5GB；用 float32 并尽早降维。

管线：8:2 划分（种子 42）→ train-only nanmean 填充 → 按 |Pearson r| 取 Top-2000 → StandardScaler + ElasticNetCV（l1_ratio 与 alpha 双网格，5 折 CV）。ElasticNet 是经典衰老时钟的核心算法：L1 带来稀疏性（位点少 = 检测便宜），L2 处理共线特征。''')

code(r'''keep = age.notna().to_numpy()
cpg_ids = dnam.index.to_numpy()
X = dnam.T.to_numpy(dtype=np.float32)[keep]
y = age.to_numpy(dtype=np.float64)[keep]
samples = meta.index.to_numpy()[keep]
sex_raw = meta["sex"].to_numpy()[keep]
del dnam
print("X", X.shape, "y", y.shape)

idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=0.2, random_state=RS)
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

def top_k_corr(Xtr, ytr, k=TOP_K):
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
                                           cv=5, max_iter=20000, random_state=RS, n_jobs=-1))])

t_fit = time.time()
mu = fit_impute(Xtr)
Xtr_f, Xte_f = fill(Xtr, mu), fill(Xte, mu)
sel, corr = top_k_corr(Xtr_f, ytr, TOP_K)
pipe = make_pipe()
pipe.fit(Xtr_f[:, sel], ytr)
t_fit = round(time.time() - t_fit, 1)
pred_te = pipe.predict(Xte_f[:, sel])
pred_tr = pipe.predict(Xtr_f[:, sel])
clean = metrics(yte, pred_te)
enet = pipe.named_steps["enet"]
n_nonzero = int((enet.coef_ != 0).sum())
base_mae = round(float(np.abs(yte - ytr.mean()).mean()), 3)
print("CLEAN TEST:", clean, "| l1_ratio", float(enet.l1_ratio_), "| alpha", round(float(enet.alpha_), 4),
      "| nonzero weights", n_nonzero, "| mean-predictor baseline MAE", base_mae)

joblib.dump({"pipeline": pipe, "selected_cpgs": cpg_ids[sel], "impute_mean_selected": mu[sel],
             "train_idx": tr, "test_idx": te, "samples": samples}, ROOT / "results/own_clock_model.joblib")
pd.DataFrame({"cpg": cpg_ids[sel], "corr_train": corr[sel]}).to_csv(ROOT / "results/selected_cpgs.csv", index=False)
pred_all = np.empty(len(y)); pred_all[tr] = pred_tr; pred_all[te] = pred_te
pd.DataFrame({"sample": samples, "age": y, "sex": sex_raw,
              "split": np.where(np.isin(idx, tr), "train", "test"),
              "pred_enet": pred_all}).to_csv(ROOT / "results/own_clock_predictions.csv", index=False)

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
fig.savefig(ROOT / "figures/own_clock_scatter.png", dpi=150)
plt.show()''')

md(r'''### 负控：证明检查真的能「红」

- **乱序 y**：把训练集年龄随机打乱后重训。若模型仍能「预测准」，说明它学的是数据结构而非年龄信号——MAE 应恶化到均值预测基线（约 13.4 岁）。
- **泄露演示**：故意在全量数据上筛特征，与干净管线对比，量化乐观偏差。''')

code(r'''rng = np.random.default_rng(RS)
ytr_sh = rng.permutation(ytr)
sel_sh, _ = top_k_corr(Xtr_f, ytr_sh, TOP_K)
pipe_sh = make_pipe()
pipe_sh.fit(Xtr_f[:, sel_sh], ytr_sh)
shuffle = metrics(yte, pipe_sh.predict(Xte_f[:, sel_sh]))
print("SHUFFLE NEGATIVE CONTROL:", shuffle, "(baseline MAE =", base_mae, ")")

Xall_f = fill(X, mu)
sel_all, _ = top_k_corr(Xall_f, y, TOP_K)
del Xall_f
pipe_lk = make_pipe()
pipe_lk.fit(Xtr_f[:, sel_all], ytr)
leak = metrics(yte, pipe_lk.predict(Xte_f[:, sel_all]))
print("LEAKAGE DEMO (all-data selection):", leak, "| optimism =", round(clean["MAE"] - leak["MAE"], 3), "years")

gate = clean["MAE"] < 8 and clean["R2"] > 0.6
neg1 = shuffle["MAE"] > clean["MAE"] + 3
neg2 = leak["MAE"] < clean["MAE"]
print("GATE", "PASS" if gate else "FAIL", "| shuffle negctrl", "PASS" if neg1 else "FAIL",
      "| leak negctrl", "PASS" if neg2 else "FAIL")''')

md(r'''## 4. 年龄加速：两种定义，残差更干净

- **简单差值** = 预测 − 实际：直观，但与年龄相关（回归到均值：老人容易被预测年轻）；
- **回归残差** = 预测 − (a·年龄 + b)：去掉年龄的线性依赖，组间对比更公平。

为了让每个样本都拿到「没见过自己」的预测，用 5 折 out-of-fold（OOF）：每折的填充/筛选/训练只在该折训练集上做。然后按性别对比残差（Welch t + Mann-Whitney，不预设方向）。''')

code(r'''SEX_MAP = {"0": "female", "1": "male"}   # biolearn standardize_sex: 0=female, 1=male
sex = pd.Series(sex_raw).astype(str).map(SEX_MAP).to_numpy()

oof = np.empty(len(y))
fold_id = np.empty(len(y), dtype=int)
kf = KFold(n_splits=5, shuffle=True, random_state=RS)
for f, (ftr, fte) in enumerate(kf.split(idx)):
    tf = time.time()
    fmu = fit_impute(X[ftr])
    Xftr, Xfte = fill(X[ftr], fmu), fill(X[fte], fmu)
    fsel, _ = top_k_corr(Xftr, y[ftr], TOP_K)
    fpipe = make_pipe()
    fpipe.fit(Xftr[:, fsel], y[ftr])
    oof[fte] = fpipe.predict(Xfte[:, fsel])
    fold_id[fte] = f
    print(f"OOF fold {f}: n_train={len(ftr)} n_test={len(fte)} MAE={mean_absolute_error(y[fte], oof[fte]):.3f} ({time.time()-tf:.0f}s)")
    del Xftr, Xfte, fpipe

diff = oof - y
slope, intercept = np.polyfit(y, oof, 1)
resid = oof - (slope * y + intercept)
corr_diff_age = float(np.corrcoef(diff, y)[0, 1])
corr_resid_age = float(np.corrcoef(resid, y)[0, 1])
oof_metrics = metrics(y, oof)
print("OOF overall:", oof_metrics)
print("corr(simple diff, age) =", round(corr_diff_age, 4), "| corr(residual, age) =", round(corr_resid_age, 4))

pd.DataFrame({"sample": samples, "age": y, "sex": sex, "fold": fold_id,
              "oof_pred": oof, "accel_diff": diff, "accel_resid": resid}).to_csv(ROOT / "results/age_acceleration.csv", index=False)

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
    print(json.dumps(out, ensure_ascii=False))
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
rng2 = np.random.default_rng(0)
for i, d in enumerate([data_f, data_m], start=1):
    ax.scatter(i + rng2.uniform(-0.12, 0.12, len(d)), d, s=5, alpha=0.25, color="gray", edgecolors="none")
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
fig.savefig(ROOT / "figures/age_acceleration_by_sex.png", dpi=150)
plt.show()''')

md(r'''## 5. 模型对比：准确率 vs 检测成本

同一划分、同一 Top-2000 特征：ElasticNet（稀疏）vs Ridge（全 2000 位点）vs LightGBM（非线性）。产业界关心位点数：71 位点的检测面板远比 2000 位点便宜——**稀疏性就是钱**。''')

code(r'''Xsel = fill(X[:, sel], mu[sel])
rows = [{"model": "ElasticNet (ours)", **metrics(y[te], pipe.predict(Xsel[te])),
         "features_used": n_nonzero, "fit_seconds": t_fit}]

tf = time.time()
pipe_ridge = Pipeline([("scaler", StandardScaler()),
                       ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 13), cv=5))])
pipe_ridge.fit(Xsel[tr], y[tr])
rows.append({"model": "Ridge", **metrics(y[te], pipe_ridge.predict(Xsel[te])),
             "features_used": int(Xsel.shape[1]), "fit_seconds": round(time.time() - tf, 1),
             "alpha": float(pipe_ridge.named_steps["ridge"].alpha_)})

tf = time.time()
lgb = LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=10,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=RS, n_jobs=-1, verbosity=-1)
lgb.fit(Xsel[tr], y[tr])
imp = lgb.booster_.feature_importance(importance_type="split")
rows.append({"model": "LightGBM", **metrics(y[te], lgb.predict(Xsel[te])),
             "features_used": int((imp > 0).sum()), "fit_seconds": round(time.time() - tf, 1)})

comp = pd.DataFrame(rows)
comp.to_csv(ROOT / "results/model_comparison.csv", index=False)
print(comp.to_string(index=False))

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
fig.savefig(ROOT / "figures/model_comparison.png", dpi=150)
plt.show()''')

md(r'''## 6. Top 权重 CpG：它们落在什么基因上？

有效权重 = 系数 / 标准化尺度（跨位点可比）。用 Illumina 官方 450k manifest（hg19）注释基因与基因组位置；若本地没有 manifest，参见仓库内 results/top_cpgs_annotated.csv。''')

code(r'''eff = enet.coef_ / pipe.named_steps["scaler"].scale_
order = np.argsort(-np.abs(eff))[:10]
corr_map = dict(zip(cpg_ids[sel], corr[sel]))
top = pd.DataFrame({"cpg": cpg_ids[sel][order], "weight_effective": eff[order],
                    "corr_train": [float(corr_map[c]) for c in cpg_ids[sel][order]]})
for name, fname in clock_files.items():
    s = set(pd.read_csv(get_data_file(fname)).iloc[:, 0].astype(str))
    top["in_" + name] = top["cpg"].isin(s)
top.to_csv(ROOT / "results/top_cpgs.csv", index=False)

mp = ROOT / "data/illumina450k_manifest_v1-2.csv"
if mp.exists():
    skip = 0
    with open(mp) as f:
        for i, line in enumerate(f):
            if line.startswith("IlmnID"):
                skip = i
                break
    cols = ["Name", "UCSC_RefGene_Name", "UCSC_RefGene_Group", "CHR", "MAPINFO", "Relation_to_UCSC_CpG_Island"]
    mf = pd.read_csv(mp, skiprows=skip, usecols=cols, dtype=str)
    ann = top.merge(mf, left_on="cpg", right_on="Name", how="left").drop(columns=["Name"])
    ann.to_csv(ROOT / "results/top_cpgs_annotated.csv", index=False)
    print(ann.to_string(index=False))
else:
    print("manifest not present locally; see results/top_cpgs_annotated.csv in the repo")
    print(top.to_string(index=False))''')

md(r'''## 7. 结论与局限

**本次运行结果**：

- 经典时钟：Horvathv1 MAE 4.77 岁 / Hannum 5.51 岁 / PhenoAge 9.04 岁（PhenoAge 的目标是死亡风险而非年龄，MAE 偏大属预期）；
- 自建 ElasticNet：测试集 MAE **3.46 岁**、R² **0.916**，971 个非零权重；乱序负控恶化到 13.6 岁（≈均值基线 13.4 岁），证明学到的是真实的年龄信号；
- 泄露演示的乐观偏差在本设置下仅 0.03 岁——强正则 + 大样本时泄露危害小，但它随模型容量增大、样本量减小而放大，纪律必须保留；
- 年龄加速：残差定义去掉了年龄依赖（r≈0），简单差值没有；性别差异见上图与 results/age_acceleration.csv（如实报告，不预设方向）。

**局限（比准确率更重要）**：

1. **时钟预测得准 ≠ 能评估抗衰药是否真延寿**。要成为 FDA 认可的临床替代终点，必须证明「时钟的变化跟踪临床结局的变化」——这是当前行业最大的痛点，也是转化型课题组真正关心的问题。
2. 横断面数据分不清「衰老更快」与「队列效应」，需要纵向随访验证。
3. 全血训练的时钟未必迁移到其他组织；批次效应与血细胞组成会混杂年龄加速。
4. Hannum 在本数据集上有主场优势（它就是在这里训练的）；自建时钟的测试集也来自同一分布——**独立队列的外部验证才是真正的考验**。

**参考**：Hannum et al. 2013 *Mol Cell*；Horvath 2013 *Genome Biol*；Levine et al. 2018 *Aging*；biolearn（*Nature Aging* 2025）；GEO [GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279)。''')

code(r'''summary = {
    "classic_clocks": classic_metrics,
    "own_clock_clean_test": clean, "l1_ratio": float(enet.l1_ratio_), "alpha": float(enet.alpha_),
    "n_nonzero_weights": n_nonzero, "mean_predictor_baseline_MAE": base_mae,
    "shuffle_negative_control": shuffle, "leakage_demo": leak,
    "leak_optimism_years": round(clean["MAE"] - leak["MAE"], 3),
    "oof_overall": oof_metrics, "corr_diff_age": round(corr_diff_age, 4), "corr_resid_age": round(corr_resid_age, 4),
    "sex_test_resid": sex_resid, "sex_test_diff": sex_diff,
    "model_comparison": rows,
    "gates": {"MAE_lt8_R2_gt0p6": bool(gate), "shuffle_negctrl": bool(neg1),
              "leak_negctrl": bool(neg2), "resid_decorrelated": bool(abs(corr_resid_age) < abs(corr_diff_age))},
}
with open(ROOT / "results/notebook_run_summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
print("ALL GATES:", summary["gates"])
print("NOTEBOOK RUN COMPLETE")''')

nb.cells = C
nbf.write(nb, ROOT / "epigenetic_aging_clock.ipynb")
print("notebook written:", len(C), "cells")
