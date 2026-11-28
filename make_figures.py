"""Regenerates Figures 2, 3, 4, 5b and 8b from the saved revision outputs (no retraining).
Run from the Training folder after train_model.py and fg_enrichment.py: python make_figures.py
"""
import glob, json, os, numpy as np, pandas as pd, joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score
import train_model as T
S = "saved_models/"; O = S + "figures/"; os.makedirs(O, exist_ok=True)
info = json.load(open(S + "feature_info.json")); feats = info["feature_columns"]; w = info["ensemble_weights"]
df = T.curate(pd.read_csv("ferroptosis_features.csv")); fps = [T.GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in df.SMILES]
g = T.cluster(fps, T.distances(fps), T.SIM_THR); tr, te = T.split_by_cluster(g, T.SEED)
X = T._inf2nan(df[feats].values.astype(float)); y = df.Class.eq("Ferroptosis-Inducer").astype(int).values; yt = y[te]
M = {k: joblib.load(S + f + "_model_pipeline.pkl") for k, f in [("Random Forest", "random_forest"), ("XGBoost", "xgboost"), ("Ensemble", "ensemble")]}
# ---- Figure 2
mets = ["Accuracy", "Precision", "Recall", "F1", "AUROC"]
cv = pd.read_csv(S + "cv_results.csv", index_col=0); assert len(cv) == 3
cvv = pd.DataFrame({"Accuracy": cv.accuracy, "Precision": cv.precision, "Recall": cv.recall, "F1": cv.f1, "AUROC": cv.roc_auc}); cvv.index = list(M)
tv = {}
for k, m in M.items():
    p, pr_ = m.predict(X[te]), m.predict_proba(X[te])[:, 1]
    tv[k] = [accuracy_score(yt, p), precision_score(yt, p), recall_score(yt, p), f1_score(yt, p), roc_auc_score(yt, pr_)]
tv = pd.DataFrame(tv, index=mets).T
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a, d, t in zip(ax, (cvv, tv), ("Cluster-grouped cross-validation", "Cluster-disjoint test set")):
    x = np.arange(3)
    for i, mn in enumerate(mets): a.bar(x + (i - 2) * .15, d[mn], .15, label=mn)
    a.set_xticks(x); a.set_xticklabels(d.index); a.set_ylim(.5, 1); a.set_title(t, fontweight="bold"); a.grid(axis="y", alpha=.3)
ax[0].legend(ncol=5, fontsize=8, loc="upper left"); plt.tight_layout(); plt.savefig(O + "figure2_performance.png", dpi=600); plt.close()
# ---- Figure 3 (a: ECDF, b: performance by similarity bin) and Figure 4
sim = T.nn_sim(fps, tr, te); pr = M["Ensemble"].predict_proba(X[te])[:, 1]; p = (pr >= .5).astype(int)
bins = [(0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, 1.01)]; lab = ["<0.3", "0.3–0.4", "0.4–0.5", "0.5–0.6", "≥0.6"]
R = [T.perf(yt[(sim >= a) & (sim < b)], p[(sim >= a) & (sim < b)], pr[(sim >= a) & (sim < b)]) for a, b in bins]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); xs = np.sort(sim)
ax[0].plot(xs, np.arange(1, len(xs) + 1) / len(xs)); ax[0].axvline(T.SIM_THR, color="red", ls="--", label=f"Clustering threshold ({T.SIM_THR})")
ax[0].set_xlabel("Nearest-neighbour Tanimoto similarity to training set"); ax[0].set_ylabel("Cumulative fraction of test compounds"); ax[0].legend(); ax[0].set_title("(a)", loc="left")
x = np.arange(len(R)); ax[1].bar(x - .2, [r.get("auc", np.nan) for r in R], .4, label="AUROC"); ax[1].bar(x + .2, [r.get("bal_acc", np.nan) for r in R], .4, label="Balanced accuracy")
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{l}\n(n={r['n']})" for l, r in zip(lab, R)]); ax[1].set_ylim(.4, 1.02); ax[1].legend(); ax[1].set_title("(b)", loc="left"); ax[1].set_xlabel("Nearest-neighbour similarity bin")
plt.tight_layout(); plt.savefig(O + "figure3_similarity.png", dpi=600); plt.close()
perm = np.loadtxt(S + "permutation_auc.csv"); true = roc_auc_score(yt, pr)
plt.figure(figsize=(6, 4)); plt.hist(perm, bins=10, color="gray", edgecolor="black", alpha=.85); plt.axvline(true, color="red", lw=2, label=f"True-label AUROC = {true:.3f}")
plt.xlabel("Permutation AUROC (20 runs, cluster-grouped CV)"); plt.ylabel("Count"); plt.legend(); plt.tight_layout(); plt.savefig(O + "figure4_permutation.png", dpi=600); plt.close()
# ---- Figure 5b
xi, ri = M["XGBoost"].named_steps["clf"].feature_importances_, M["Random Forest"].named_steps["clf"].feature_importances_
ei = (w["xgb"] * xi + w["rf"] * ri) / (w["xgb"] + w["rf"]); top = np.argsort(ei)[::-1][:50]; isM = np.array([f.startswith("MORGAN") for f in feats])
cnt = [int(isM[top].sum()), int(50 - isM[top].sum())]; mag = [ei[top][isM[top]].sum(), ei[top][~isM[top]].sum()]
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, v, t in zip(ax, (cnt, mag), ("By feature count (top 50)", "By importance magnitude (top 50)")): a.pie(v, labels=["Morgan", "Descriptors"], autopct="%1.0f%%"); a.set_title(t)
plt.tight_layout(); plt.savefig(O + "figure5b_composition.png", dpi=600); plt.close()
# ---- Figure 8b (groups meeting the enrichment criteria)
rows = []
for b in [1683, 1357, 198, 1114, 202]:
    f = f"fp_analysis/bit_{b}_functional_groups.csv"
    if os.path.exists(f):
        t = pd.read_csv(f); t = t[(t.CI_low > 1) & (t.Fold_Change > 1) & (t["folds_with_FC>1"] >= 4)].nlargest(5, "Fold_Change")
        if len(t): rows.append((b, t))
fig, axes = plt.subplots(len(rows), 1, figsize=(7, 3 * len(rows)), squeeze=False)
for a, (b, t) in zip(axes[:, 0], rows):
    x = np.arange(len(t)); a.bar(x - .2, t[f"Bit_{b}_Present"], .4, label="Bit present"); a.bar(x + .2, t[f"Bit_{b}_Absent"], .4, label="Bit absent")
    a.set_xticks(x); a.set_xticklabels(t.Functional_Group, rotation=30, ha="right"); a.set_ylabel("Mean count"); a.set_title(f"MORGAN_bit_{b}", loc="left"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(O + "figure8b_presence.png", dpi=600); plt.close()
print("saved to", O, sorted(os.listdir(O)))
