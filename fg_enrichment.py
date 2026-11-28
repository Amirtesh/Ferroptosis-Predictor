"""Functional-group enrichment - revision-2 (R1#4, R2#4).
Changes: uses the curated partition (saved_models/partition.csv from train_model_revised.py), cluster-bootstrap CIs,
fold-change repeated across 5 independent cluster groups, bit environments with atom-level drawings,
class direction derived from the data. Run train_model_revised.py first.  QUICK=1 for a smoke test.
"""
import os
from collections import Counter
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger
from rdkit.Chem import Fragments, Descriptors, Lipinski, Draw, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
QUICK = os.environ.get("QUICK") == "1"
CSV, PART, OUT = "ferroptosis_features.csv", "saved_models/partition.csv", "fp_analysis"
BITS, EPS, NBOOT, NFOLD, SEED = [1683, 1357, 198, 1114, 202], 0.01, (100 if QUICK else 1000), 5, 42

# PASTE the full SMARTS from the original notebook (truncated in the PDF):
TERTIARY_AMINE_SMARTS = "[NX3;H0;!$([N+]);!$(N[C,S]=[O,S,N])]([#6])([#6])[#6]"
ANILINE_SMARTS = "[NX3;H0,H1,H2;!$(N[C,S]=[O,S,N]);!$(N=*)]-c"
assert TERTIARY_AMINE_SMARTS and ANILINE_SMARTS, "Paste the full SMARTS strings above (or set TERT_SMARTS / ANIL_SMARTS)."
TERT, ANIL = Chem.MolFromSmarts(TERTIARY_AMINE_SMARTS), Chem.MolFromSmarts(ANILINE_SMARTS)
FRAGS = {"Primary_Amine": Fragments.fr_NH2, "Secondary_Amine": Fragments.fr_NH1, "Phenol": Fragments.fr_phenol,
         "Alcohol": Fragments.fr_Al_OH, "Carbonyl": Fragments.fr_C_O, "Carboxylic_Acid": Fragments.fr_COO,
         "Ester": Fragments.fr_ester, "Ether": Fragments.fr_ether, "Ketone": Fragments.fr_ketone,
         "Aldehyde": Fragments.fr_aldehyde, "Amide": Fragments.fr_amide, "Nitro": Fragments.fr_nitro,
         "Halogen": Fragments.fr_halogen, "Sulfone": Fragments.fr_sulfone, "HBD": Descriptors.NumHDonors,
         "HBA": Descriptors.NumHAcceptors}


def count_groups(smiles):
    m = Chem.MolFromSmiles(smiles)
    d = {"Aromatic_Rings": Lipinski.NumAromaticRings(m), "Aliphatic_Rings": Lipinski.NumAliphaticRings(m),
         "Tertiary_Amine": len(m.GetSubstructMatches(TERT)), "Aniline": len(m.GetSubstructMatches(ANIL))}
    d.update({k: f(m) for k, f in FRAGS.items()}); return d


def fold_change(G, mask, min_n=5):
    if mask.sum() < min_n or (~mask).sum() < min_n: return np.full(G.shape[1], np.nan)
    return G[mask].mean(0) / (G[~mask].mean(0) + EPS)


def bit_environments(df, bit, top=3):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    envs, ex = Counter(), {}
    for s in df.loc[df[f"MORGAN_bit_{bit}"] == 1, "SMILES"]:
        m = Chem.MolFromSmiles(s); ao = rdFingerprintGenerator.AdditionalOutput(); ao.AllocateBitInfoMap()
        gen.GetFingerprint(m, additionalOutput=ao)
        for a, r in ao.GetBitInfoMap().get(bit, ()):
            key = (f"[{m.GetAtomWithIdx(a).GetSymbol()}] r0" if r == 0 else
                   Chem.MolToSmiles(Chem.PathToSubmol(m, Chem.FindAtomEnvironmentOfRadiusN(m, r, a))) + f" r{r}")
            envs[key] += 1; ex.setdefault(key, (m, bit, {bit: [(a, r)]}))
    tot, best = sum(envs.values()), envs.most_common(top)
    if not tot: return {"bit": bit, "n_hits": 0, "n_distinct_envs": 0, "top1_share": np.nan, "top_envs": ""}
    try:
        img = Draw.DrawMorganBits([ex[k] for k, _ in best], molsPerRow=3, legends=[f"{k} ({c}/{tot})" for k, c in best])
        path = f"{OUT}/bit_{bit}_environments"
        if hasattr(img, "save"): img.save(path + ".png")
        elif isinstance(img, str): open(path + ".svg", "w").write(img)
        else: open(path + ".png", "wb").write(img.data)
    except Exception as e:
        print(f"[warn] drawing bit {bit} failed: {e}")
    return {"bit": bit, "n_hits": tot, "n_distinct_envs": len(envs), "top1_share": best[0][1] / tot if tot else np.nan,
            "top_envs": "; ".join(f"{k} ({c})" for k, c in best)}


def main():
    os.makedirs(OUT, exist_ok=True)
    raw = pd.read_csv(CSV).drop(columns="Class").drop_duplicates("SMILES")
    df = raw.merge(pd.read_csv(PART), on="SMILES").reset_index(drop=True)   # curated compounds only
    print(f"curated compounds: {len(df)}")
    names = list(count_groups(df.SMILES[0])); G = np.array([list(count_groups(s).values()) for s in df.SMILES], float)
    ind, base = (df.Class == "Ferroptosis-Inducer").values, (df.Class == "Ferroptosis-Inducer").mean()
    cl = df.cluster.values; ucl = np.unique(cl); idx = {c: np.where(cl == c)[0] for c in ucl}
    rng = np.random.RandomState(SEED)
    boots = [np.concatenate([idx[c] for c in rng.choice(ucl, len(ucl))]) for _ in range(NBOOT)]
    fold_of = {c: i % NFOLD for i, c in enumerate(rng.permutation(ucl))}; fold = np.array([fold_of[c] for c in cl])

    rows, tabs, summ = [], {}, []
    for bit in BITS:
        b = df[f"MORGAN_bit_{bit}"].values == 1
        if b.sum() == 0: print(f"[skip] bit {bit} absent from curated set"); continue
        fcs = np.array([fold_change(G[s], b[s]) for s in boots]); lo, hi = np.nanpercentile(fcs, [2.5, 97.5], axis=0)
        fc = fold_change(G, b, 1); ff = np.array([fold_change(G[fold == k], b[fold == k]) for k in range(NFOLD)])
        mp, ma = G[b].mean(0), G[~b].mean(0)
        t = pd.DataFrame({"Functional_Group": names, f"Bit_{bit}_Present": mp, f"Bit_{bit}_Absent": ma, "Difference": mp - ma,
                          "Fold_Change": fc, "CI_low": lo, "CI_high": hi, "folds_with_FC>1": (ff > 1).sum(0),
                          "folds_evaluable": (~np.isnan(ff)).sum(0), "FC_by_fold": [" / ".join(f"{v:.2f}" for v in ff[:, j]) for j in range(len(names))]
                          }).sort_values("Difference", ascending=False)
        t.to_csv(f"{OUT}/bit_{bit}_functional_groups.csv", index=False); tabs[bit] = t
        frac = ind[b].mean(); cls = "Inducer" if frac > base else "Inhibitor"
        e = bit_environments(df, bit); e.update({"n_molecules": int(b.sum()), "inducer_fraction": frac, "base_rate": base,
                                                  "derived_class": cls, "n_train": int((b & (df.split == "train")).sum()),
                                                  "n_test": int((b & (df.split == "test")).sum())}); rows.append(e)
        top = t.nlargest(3, "Fold_Change")
        summ.append({"Marker": f"MORGAN_bit_{bit}", "Class(derived)": cls, "n": int(b.sum()), "inducer_frac": round(frac, 3),
                     **{f"Top_{i+1}": f"{r.Functional_Group} {r.Fold_Change:.2f}x [{r.CI_low:.2f}-{r.CI_high:.2f}], folds>1: {r['folds_with_FC>1']}/{r.folds_evaluable}"
                        for i, (_, r) in enumerate(top.iterrows())}})
        print(f"\n== bit {bit}: n={int(b.sum())}, inducer fraction {frac:.2f} (base {base:.2f}) ==")
        print(t.nlargest(6, "Fold_Change")[["Functional_Group", "Fold_Change", "CI_low", "CI_high", "folds_with_FC>1", "folds_evaluable"]].round(2).to_string(index=False))
    pd.DataFrame(rows).to_csv(f"{OUT}/bit_environments_summary.csv", index=False)
    pd.DataFrame(summ).to_csv(f"{OUT}/functional_group_summary_table.csv", index=False)
    print("\n", pd.DataFrame(rows)[["bit", "n_molecules", "n_distinct_envs", "top1_share", "derived_class"]].round(2).to_string(index=False))

    fig, axes = plt.subplots(3, 2, figsize=(18, 20)); axes = axes.flatten()   # single merged figure (R2#4)
    for a, bit in zip(axes, list(tabs)):
        top = tabs[bit].nlargest(10, "Fold_Change")
        a.barh(top.Functional_Group, top.Fold_Change, xerr=[top.Fold_Change - top.CI_low, top.CI_high - top.Fold_Change], color="#2e83aa")
        a.axvline(1, color="red", ls="--"); a.invert_yaxis(); a.set_xlabel("Fold enrichment (95% cluster-bootstrap CI)"); a.set_title(f"MORGAN_bit_{bit}")
    axes[5].axis("off"); plt.tight_layout(); plt.savefig(f"{OUT}/functional_group_enrichment.png", dpi=600, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    main()
