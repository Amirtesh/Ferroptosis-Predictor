#!/usr/bin/env python3

import pandas as pd
from rdkit import Chem

INPUT_CSV = "chembl_druglike_smiles.csv"
OUTPUT_CSV = "chembl_inhibitor_like_filtered.csv"

ANILINE_SMARTS = "[c][NH2]"
ANILINE_PATTERN = Chem.MolFromSmarts(ANILINE_SMARTS)
HALOGEN_ATOMS = {"F", "Cl", "Br", "I"}

SECONDARY_AMINE_SMARTS = "[NX3;H1;!$(NC=O)]"
SECONDARY_AMINE_PATTERN = Chem.MolFromSmarts(SECONDARY_AMINE_SMARTS)

AROMATIC_RING_SMARTS = "c1ccccc1"
AROMATIC_RING_PATTERN = Chem.MolFromSmarts(AROMATIC_RING_SMARTS)

PHENOL_SMARTS = "c[OH]"
PHENOL_PATTERN = Chem.MolFromSmarts(PHENOL_SMARTS)

def count_halogens(mol):
    return sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() in HALOGEN_ATOMS)

def count_pattern(mol, pattern):
    if mol is None or pattern is None:
        return 0
    return len(mol.GetSubstructMatches(pattern))

def count_aromatic_rings(mol):
    ri = mol.GetRingInfo()
    count = 0
    for ring in ri.AtomRings():
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            count += 1
    return count

df = pd.read_csv(INPUT_CSV)
if "smiles" not in df.columns:
    raise ValueError("Input CSV must contain a 'smiles' column")

records = []

for smi in df["smiles"]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        continue

    aniline_count = count_pattern(mol, ANILINE_PATTERN)
    halogen_count = count_halogens(mol)
    secondary_amine_count = count_pattern(mol, SECONDARY_AMINE_PATTERN)
    aromatic_ring_count = count_aromatic_rings(mol)
    phenol_count = count_pattern(mol, PHENOL_PATTERN)

    keep = (
        (aniline_count >= 1) and
        (halogen_count <= 1) and
        (secondary_amine_count >= 1) and
        (aromatic_ring_count >= 1) and
        (phenol_count <= 2)
    )

    records.append({
        "smiles": smi,
        "aniline_count": aniline_count,
        "halogen_count": halogen_count,
        "secondary_amine_count": secondary_amine_count,
        "aromatic_ring_count": aromatic_ring_count,
        "phenol_count": phenol_count,
        "keep": keep
    })

processed_df = pd.DataFrame(records)
filtered_df = processed_df[processed_df["keep"]].reset_index(drop=True)

filtered_df.to_csv(OUTPUT_CSV, index=False)

print("Input molecules:", len(df))
print("Valid RDKit molecules:", len(processed_df))
print("Filtered hits:", len(filtered_df))
print("Saved to:", OUTPUT_CSV)
