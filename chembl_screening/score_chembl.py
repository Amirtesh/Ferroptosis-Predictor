import sys, numpy as np, pandas as pd, joblib
from multiprocessing import Pool
sys.path.insert(0, "../external_validation")
from predict import build_feature_vector, load_feature_info
cols, nf, _ = load_feature_info("../saved_models/feature_info.json")
def feat(s):
    try: return build_feature_vector(s, cols, nf)
    except Exception: return None
if __name__ == "__main__":
    df = pd.read_csv("chembl_druglike_smiles.csv"); m = joblib.load("../saved_models/ensemble_model_pipeline.pkl")
    keep, probs, C = [], [], 5000
    with Pool() as p:
        for i in range(0, len(df), C):
            X = p.map(feat, df.smiles.iloc[i:i+C], chunksize=200); ok = [x is not None for x in X]
            keep += ok
            if any(ok):
                X = np.where(np.isinf(X := np.vstack([x for x in X if x is not None])), np.nan, X)
                probs += list(m.predict_proba(X)[:, 1])
            print(min(i + C, len(df)), "/", len(df), flush=True)
    out = df[np.array(keep)].copy(); out["p_inducer"] = probs; out.to_csv("chembl_scored.csv", index=False)
    print("scored", len(out), "of", len(df), "| predicted inhibitor:", round((out.p_inducer < .5).mean(), 3))
