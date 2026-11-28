import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
ev, pt = pd.read_csv("External-validation-dataset.csv"), pd.read_csv("partition.csv")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
ik = lambda m: Chem.MolToInchiKey(m).split("-")[0]
pt["m"] = pt.SMILES.map(Chem.MolFromSmiles); pt["ik"] = pt.m.map(ik); pt["fp"] = pt.m.map(gen.GetFingerprint)
tr, rows = pt[pt.split == "train"], []
for _, r in ev.iterrows():
    m = Chem.MolFromSmiles(r.Smiles); fp = gen.GetFingerprint(m); hit = pt[pt.ik == ik(m)]
    st = max(DataStructs.BulkTanimotoSimilarity(fp, list(tr.fp)))
    rows.append({"Drug": r.Drug, "in_dataset": len(hit) > 0, "split": ",".join(hit.split.unique()),
                 "label_in_dataset": ",".join(hit.Class.unique()), "max_sim_train": st, "in_AD": (1 - st) <= 0.7})
o = pd.DataFrame(rows); o.to_csv("benchmark_overlap.csv", index=False); print(o.round(2).to_string(index=False))
print(f"\nin dataset: {o.in_dataset.sum()}/{len(o)} | in train: {o.split.str.contains('train').sum()} | in test: {o.split.str.contains('test').sum()} | max_sim_train<0.7: {(o.max_sim_train < .7).sum()}")
