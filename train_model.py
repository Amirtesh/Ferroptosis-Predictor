"""Ferroptosis QSAR - revision-2 pipeline.
Fixes/additions: in-fold imputation (R1#7), label-ambiguity sensitivity (R1#1), strict re-splits + NN-similarity bins
(R1#2), benchmark-vs-partition leakage check + AD (R1#3,#6), AD threshold sweep (R1#6), SHAP on one probability scale
with additivity check (R1#5), flow table + per-class metrics + cluster-bootstrap CIs (R2#1-3).
Usage: python train_model_revised.py          (QUICK=1 for a fast smoke test)
Inputs: ferroptosis_features.csv ; optional benchmark_features.csv (same columns as the main CSV + optional Name)
"""
import json, os, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, matthews_corrcoef, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

RDLogger.DisableLog("rdApp.*")
import warnings; warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
QUICK = os.environ.get("QUICK") == "1"
Q = lambda full, quick: quick if QUICK else full
CSV, BENCH, OUT, SEED = "ferroptosis_features.csv", "benchmark_features.csv", "saved_models", 42
SIM_THR, MW_MAX, TEST_FRAC, AD_DIST = 0.5, 1500, 0.2, 0.7
os.makedirs(OUT, exist_ok=True)
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def savefig(name, dpi=300):
    plt.tight_layout(); plt.savefig(f"{OUT}/{name}", dpi=dpi, bbox_inches="tight"); plt.close()


def _inf2nan(a):
    return np.where(np.isinf(a), np.nan, a)


def pre():  # imputer is fitted inside every CV fold; inf->NaN is stateless so it is applied beforehand (keeps pickles sklearn-only)
    return Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True))])


# ---------------------------------------------------------------- data
def curate(df):
    df = df.assign(ambiguous=False)
    cls = ["Ferroptosis-Inducer", "Ferroptosis-Inhibitor"]
    flow = [("raw", len(df), *df.Class.value_counts().reindex(cls))]
    dup = df[df.duplicated("SMILES", keep=False)]
    conflict = dup.groupby("SMILES")["Class"].transform(lambda x: x.nunique() > 1)
    conf = dup.loc[conflict, "SMILES"].unique()
    rows, dropped = [], 0
    for s in conf:
        sub = df[df.SMILES == s]; vote = sub.Class.value_counts()
        if vote.iloc[0] == vote.sum() / 2: dropped += 1; continue
        r = sub.iloc[0].copy(); r["Class"] = vote.idxmax(); r["ambiguous"] = True; rows.append(r)
    clean = df[~df.SMILES.isin(conf)].drop_duplicates("SMILES")
    df = pd.concat([clean, pd.DataFrame(rows)], ignore_index=True) if rows else clean
    print(f"Conflicting SMILES groups: {len(conf)} (majority-resolved {len(rows)}, tied/dropped {dropped})")
    vc = df.Class.value_counts(); flow.append(("dedup + conflict resolution", len(df), vc[cls[0]], vc[cls[1]]))
    mw = df.SMILES.apply(lambda s: Descriptors.MolWt(m) if (m := Chem.MolFromSmiles(s)) else np.nan)
    df = df[mw <= MW_MAX].reset_index(drop=True)
    vc = df.Class.value_counts(); flow.append((f"MW <= {MW_MAX}", len(df), vc[cls[0]], vc[cls[1]]))
    ft = pd.DataFrame(flow, columns=["step", "n", "inducers", "inhibitors"]); print(ft.to_string(index=False))
    ft.to_csv(f"{OUT}/flow_table.csv", index=False)
    return df


def distances(fps):
    d = []
    for i in range(1, len(fps)):
        d.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    return d


def cluster(fps, dists, sim_thr):
    cl = Butina.ClusterData(dists, len(fps), 1 - sim_thr, isDistData=True)
    g = np.zeros(len(fps), dtype=int)
    for c, mem in enumerate(cl): g[list(mem)] = c
    return g


def split_by_cluster(groups, seed):
    rng = np.random.RandomState(seed); c2i = {}
    for i, c in enumerate(groups): c2i.setdefault(c, []).append(i)
    order = list(c2i); rng.shuffle(order); tr, te, cnt = [], [], 0
    for c in order:
        if cnt < int(TEST_FRAC * len(groups)): te += c2i[c]; cnt += len(c2i[c])
        else: tr += c2i[c]
    return np.array(tr), np.array(te)


def nn_sim(fps, tr, te):
    trf = [fps[i] for i in tr]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], trf)) for i in te])


# ---------------------------------------------------------------- metrics
def perf(y, p, pr):
    if len(y) == 0: return {"n": 0}
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    si, sh = (tp / (tp + fn) if tp + fn else np.nan), (tn / (tn + fp) if tn + fp else np.nan)
    two = len(set(y)) > 1
    return {"n": len(y), "acc": (tp + tn) / len(y), "bal_acc": np.nanmean([si, sh]),
            "mcc": matthews_corrcoef(y, p) if two else np.nan, "auc": roc_auc_score(y, pr) if two else np.nan,
            "sens_inducer": si, "sens_inhibitor": sh, "spec_inducer": sh, "spec_inhibitor": si}


def cluster_ci(y, p, pr, g, n):
    rng = np.random.RandomState(SEED); cl = np.unique(g); idx = {c: np.where(g == c)[0] for c in cl}
    keys = ["acc", "bal_acc", "mcc", "auc", "sens_inducer", "sens_inhibitor"]; res = []
    for _ in range(n):
        s = np.concatenate([idx[c] for c in rng.choice(cl, len(cl))])
        if len(set(y[s])) < 2: continue
        d = perf(y[s], p[s], pr[s]); res.append([d[k] for k in keys])
    lo, hi = np.nanpercentile(np.array(res), [2.5, 97.5], axis=0); b = perf(y, p, pr)
    return pd.DataFrame({"estimate": [b[k] for k in keys], "ci_low": lo, "ci_high": hi}, index=keys)


def similarity_analysis(y, p, pr, sim):
    rows = []
    for lo, hi in [(0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, 1.01)]:
        m = (sim >= lo) & (sim < hi); rows.append({"analysis": "NN-sim bin", "setting": f"[{lo},{min(hi, 1)})", **perf(y[m], p[m], pr[m])})
    for t in [.5, .6, .7, .8]:
        m = (1 - sim) <= t
        rows.append({"analysis": "in-AD (dist<=t)", "setting": t, **perf(y[m], p[m], pr[m])})
        rows.append({"analysis": "out-of-AD", "setting": t, **perf(y[~m], p[~m], pr[~m])})
    for t in [.4, .5, .6, .7, .8]:
        m = sim < t; rows.append({"analysis": "test excl. NN-sim>=t", "setting": t, **perf(y[m], p[m], pr[m])})
    return pd.DataFrame(rows)


def strict_resplits(fps, dists, X, y, proto):
    rows = []
    for thr in Q([.6, .5, .4, .3], [.5, .3]):
        g = cluster(fps, dists, thr)
        for seed in range(Q(10, 2)):
            tr, te = split_by_cluster(g, seed); m = clone(proto).fit(X[tr], y[tr])
            pr = m.predict_proba(X[te])[:, 1]; s = nn_sim(fps, tr, te)
            rows.append({"cluster_sim_thr": thr, "seed": seed, "n_clusters": len(set(g)), "mean_nn_sim": s.mean(),
                         "max_nn_sim": s.max(), **perf(y[te], (pr >= .5).astype(int), pr)})
    r = pd.DataFrame(rows); r.to_csv(f"{OUT}/strict_resplits_raw.csv", index=False)
    return r.groupby("cluster_sim_thr")[["mean_nn_sim", "max_nn_sim", "auc", "bal_acc", "mcc", "sens_inducer", "sens_inhibitor"]].agg(["mean", "std"]).round(3)


def label_sensitivity(df, X, y, tr, te, ens):
    amb = df.ambiguous.values; rows = []
    pr = ens.predict_proba(X[te])[:, 1]; p = (pr >= .5).astype(int)
    rows.append({"setting": "full test", **perf(y[te], p, pr)})
    k = ~amb[te]; rows.append({"setting": "test w/o ambiguous (same model)", **perf(y[te][k], p[k], pr[k])})
    tr2, te2 = tr[~amb[tr]], te[~amb[te]]; m = clone(ens).fit(X[tr2], y[tr2]); pr2 = m.predict_proba(X[te2])[:, 1]
    rows.append({"setting": f"retrain+test w/o ambiguous (train {len(tr2)}/{len(tr)})", **perf(y[te2], (pr2 >= .5).astype(int), pr2)})
    return pd.DataFrame(rows)


def benchmark(df, feats, tr, te, fps, ens):
    if not os.path.exists(BENCH): print(f"[skip] {BENCH} not found"); return
    b = pd.read_csv(BENCH); ik = lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s)).split("-")[0]
    ktr, kte = {ik(s) for s in df.SMILES.iloc[tr]}, {ik(s) for s in df.SMILES.iloc[te]}
    keys = b.SMILES.map(ik); trf = [fps[i] for i in tr]
    b["in_train"], b["in_test"] = keys.isin(ktr), keys.isin(kte)
    b["max_sim_train"] = [max(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(Chem.MolFromSmiles(s)), trf)) for s in b.SMILES]
    b["in_AD"] = (1 - b.max_sim_train) <= AD_DIST
    pr = ens.predict_proba(_inf2nan(b[feats].values.astype(float)))[:, 1]; b["P_inducer"] = pr; b["pred"] = (pr >= .5).astype(int)
    b["y"] = (b.Class == "Ferroptosis-Inducer").astype(int); b["correct"] = b.pred == b.y
    sets = {"all": np.ones(len(b), bool), "not in train": ~b.in_train.values,
            "not in train/test": ~(b.in_train | b.in_test).values,
            "unseen (not in data, max sim<0.7)": (~(b.in_train | b.in_test) & (b.max_sim_train < .7)).values}
    rows = [{"set": k, **perf(b.y.values[m], b.pred.values[m], pr[m])} for k, m in sets.items()]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    pd.DataFrame(rows).to_csv(f"{OUT}/benchmark_metrics.csv", index=False)
    b.drop(columns=feats).to_csv(f"{OUT}/benchmark_per_compound.csv", index=False)


# ---------------------------------------------------------------- SHAP (probability scale, additive)
def explain(xp, rp, ens, Xtr, Xte, wx, wr, feats, yte):
    Xtr_i, Xte_i = xp[:-1].transform(Xtr), xp[:-1].transform(Xte)
    xm, rm = xp.named_steps["clf"], rp.named_steps["clf"]
    bg = shap.sample(Xtr_i, Q(100, 20), random_state=SEED)
    ex_x = shap.TreeExplainer(xm, data=bg, feature_perturbation="interventional", model_output="probability")
    ex_r = shap.TreeExplainer(rm)
    sx, sr = ex_x.shap_values(Xte_i), ex_r.shap_values(Xte_i)
    sr = sr[1] if isinstance(sr, list) else (sr[:, :, 1] if sr.ndim == 3 else sr)
    bx, br = float(np.ravel(ex_x.expected_value)[-1]), float(np.ravel(ex_r.expected_value)[-1])
    se, base = (wx * sx + wr * sr) / (wx + wr), (wx * bx + wr * br) / (wx + wr)
    pe = ens.predict_proba(Xte)[:, 1]
    errs = {"xgb": np.abs(bx + sx.sum(1) - xp.predict_proba(Xte)[:, 1]).max(),
            "rf": np.abs(br + sr.sum(1) - rp.predict_proba(Xte)[:, 1]).max(),
            "ensemble": np.abs(base + se.sum(1) - pe).max()}
    print("SHAP additivity max|err| (probability scale):", {k: round(v, 5) for k, v in errs.items()})
    assert max(errs.values()) < 0.02, "SHAP values do not reconstruct predictions - check explainer settings"
    for n_, v in [("ensemble", se), ("xgboost", sx), ("rf", sr)]:
        plt.figure(figsize=(10, 8)); shap.summary_plot(v, Xte_i, feature_names=feats, max_display=20, show=False)
        plt.title(f"{n_} - SHAP (probability of inducer)"); savefig(f"shap_summary_{n_}.png")
        plt.figure(figsize=(10, 8)); shap.summary_plot(v, Xte_i, feature_names=feats, plot_type="bar", max_display=20, show=False)
        savefig(f"shap_bar_{n_}.png"); np.save(f"{OUT}/shap_values_{n_}.npy", v)
    ms = np.abs(se).mean(0); o = np.argsort(ms)[::-1][:50]
    pd.DataFrame({"feature": [feats[i] for i in o], "mean_abs_shap_ens": ms[o]}).to_csv(f"{OUT}/shap_top50_ensemble.csv", index=False)
    for tag, idx in [("inducer", np.where((yte == 1) & (pe > .9))[0]), ("inhibitor", np.where((yte == 0) & (pe < .1))[0])]:
        if len(idx):
            i = idx[0]; shap.force_plot(base, se[i], Xte_i[i], feature_names=feats, matplotlib=True, show=False)
            savefig(f"shap_force_{tag}.png"); print(f"{tag} example idx {i}: base {base:.3f} + sum {se[i].sum():.3f} = P(inducer) {pe[i]:.3f}")


# ---------------------------------------------------------------- main
def main():
    df = curate(pd.read_csv(CSV))
    feats = [c for c in df.columns if c not in ("SMILES", "Class", "ambiguous")]
    X, y = _inf2nan(df[feats].values.astype(float)), (df.Class == "Ferroptosis-Inducer").astype(int).values
    fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in df.SMILES]; dists = distances(fps)
    groups = cluster(fps, dists, SIM_THR); tr, te = split_by_cluster(groups, SEED)
    print(f"clusters {len(set(groups))}; train {len(tr)}, test {len(te)}; shared clusters {len(set(groups[tr]) & set(groups[te]))}")
    part = df[["SMILES", "Class", "ambiguous"]].copy(); part["cluster"] = groups; part["split"] = "train"; part.loc[te, "split"] = "test"
    part.to_csv(f"{OUT}/partition.csv", index=False)
    sim = nn_sim(fps, tr, te); print(f"NN sim test->train: mean {sim.mean():.2f} median {np.median(sim):.2f} max {sim.max():.2f}")
    Xtr, Xte, ytr, yte, gtr, gte = X[tr], X[te], y[tr], y[te], groups[tr], groups[te]

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    rf_p = Pipeline([("pre", pre()), ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))])
    xg_p = Pipeline([("pre", pre()), ("clf", XGBClassifier(colsample_bytree=.8, scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum(),
                                                           random_state=SEED, eval_metric="logloss", n_jobs=-1))])
    rf_g = {"clf__max_depth": Q([5, 10, 15, 20], [5]), "clf__min_samples_leaf": Q([1, 2, 4], [1]), "clf__n_estimators": Q([200, 300], [50])}
    xg_g = {"clf__n_estimators": Q([200, 300, 500], [50]), "clf__max_depth": Q([3, 5, 7], [3]),
            "clf__learning_rate": Q([.03, .05, .1], [.1]), "clf__subsample": Q([.7, .8, 1.], [.8])}
    rf_s = GridSearchCV(rf_p, rf_g, cv=cv, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr, groups=gtr)
    xg_s = GridSearchCV(xg_p, xg_g, cv=cv, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr, groups=gtr)
    rf, xgb = rf_s.best_estimator_, xg_s.best_estimator_
    print("RF", rf_s.best_params_, round(rf_s.best_score_, 3), "| XGB", xg_s.best_params_, round(xg_s.best_score_, 3))
    ws = {}
    for wx, wr in Q([(1, 1), (2, 1), (1, 2), (3, 1), (1, 3)], [(1, 1)]):
        e = VotingClassifier([("xgb", xgb), ("rf", rf)], voting="soft", weights=[wx, wr], n_jobs=-1)
        ws[(wx, wr)] = cross_val_score(e, Xtr, ytr, groups=gtr, cv=cv, scoring="roc_auc").mean()
    wx, wr = max(ws, key=ws.get); print("weights", ws, "->", (wx, wr))
    ens = VotingClassifier([("xgb", xgb), ("rf", rf)], voting="soft", weights=[wx, wr], n_jobs=-1).fit(Xtr, ytr)

    cvr = {}
    for k, m in {"RF": rf, "XGB": xgb, "Ensemble": ens}.items():
        s = cross_validate(m, Xtr, ytr, groups=gtr, cv=cv, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
        cvr[k] = {n[5:]: v.mean() for n, v in s.items() if n.startswith("test_")} | {"auc_std": s["test_roc_auc"].std()}
    cvr = pd.DataFrame(cvr).T.round(3); print("In-fold-imputed CV:\n", cvr); cvr.to_csv(f"{OUT}/cv_results.csv")

    pr = ens.predict_proba(Xte)[:, 1]; p = (pr >= .5).astype(int)
    ci = cluster_ci(yte, p, pr, gte, Q(2000, 100)); print("Test metrics + cluster-bootstrap 95% CI:\n", ci.round(3)); ci.to_csv(f"{OUT}/test_metrics_ci.csv")
    pd.DataFrame([{"model": k, **perf(yte, m.predict(Xte), m.predict_proba(Xte)[:, 1])} for k, m in
                  {"RF": rf, "XGB": xgb, "Ensemble": ens}.items()]).round(3).to_csv(f"{OUT}/test_results.csv", index=False)

    rng = np.random.RandomState(SEED)
    perm = np.array([cross_val_score(ens, Xtr, rng.permutation(ytr), groups=gtr, cv=cv, scoring="roc_auc", n_jobs=-1).mean() for _ in range(Q(20, 3))])
    print(f"Y-randomisation AUROC {perm.mean():.2f} +/- {perm.std():.2f} (true test {roc_auc_score(yte, pr):.2f})")
    np.savetxt(f"{OUT}/permutation_auc.csv", perm)

    sa = similarity_analysis(yte, p, pr, sim); print(sa.round(3).to_string(index=False)); sa.to_csv(f"{OUT}/similarity_ad_analysis.csv", index=False)
    ss = strict_resplits(fps, dists, X, y, ens); print("Stricter/looser re-splits (mean/std over seeds):\n", ss); ss.to_csv(f"{OUT}/strict_resplits_summary.csv")
    ls = label_sensitivity(df, X, y, tr, te, ens); print(ls.round(3).to_string(index=False)); ls.to_csv(f"{OUT}/label_sensitivity.csv", index=False)
    benchmark(df, feats, tr, te, fps, ens)

    xi, ri = xgb.named_steps["clf"].feature_importances_, rf.named_steps["clf"].feature_importances_
    ei = (wx * xi + wr * ri) / (wx + wr); cum = np.cumsum(np.sort(ei)[::-1])
    print(f"impurity/gain importance: 50% by {np.argmax(cum >= .5) + 1} feats, 80% by {np.argmax(cum >= .8) + 1}")
    o = np.argsort(ei)[::-1][:30]
    pd.DataFrame({"feature": [feats[i] for i in o], "ensemble": ei[o], "xgb": xi[o], "rf": ri[o]}).to_csv(f"{OUT}/feature_importance.csv", index=False)
    plt.figure(figsize=(8, 5)); plt.plot(range(1, len(feats) + 1), cum); plt.axhline(.5, color="r", ls="--"); plt.axhline(.8, color="orange", ls="--")
    plt.xlabel("Number of features"); plt.ylabel("Cumulative importance"); savefig("cumulative_importance.png")

    explain(xgb, rf, ens, Xtr, Xte, wx, wr, feats, yte)
    for n_, m in [("random_forest", rf), ("xgboost", xgb), ("ensemble", ens)]:
        pickle.dump(m, open(f"{OUT}/{n_}_model_pipeline.pkl", "wb"))
    json.dump({"feature_columns": feats, "ensemble_weights": {"xgb": wx, "rf": wr}, "sim_threshold": SIM_THR,
               "note": "apply np.where(np.isinf(x), np.nan, x) to raw features before predict; pipelines then median-impute"},
              open(f"{OUT}/feature_info.json", "w"), indent=2)


if __name__ == "__main__":
    main()
