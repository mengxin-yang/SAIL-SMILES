"""Frozen four-view chemical teachers; retrieval proxies never define targets."""

import math

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as FG

NAMES = ("TT", "FM", "Morgan", "AP")
SETTINGS = {
    "TT": {
        "representation": "packed_tt",
        "similarity_metric": "kulczynski",
        "fingerprint": {
            "type": "topological_torsion_scnt",
            "radius": 2,
            "bits": 2048,
            "count_simulation": True,
            "torsion_atoms": 4,
            "includeChirality": False,
        },
    },
    "FM": {
        "representation": "sparse_feature_morgan",
        "similarity_metric": "tanimoto",
        "fingerprint": {
            "type": "feature_morgan_r2_sparse",
            "radius": 2,
            "bits": None,
            "presence_only": True,
            "includeChirality": False,
        },
    },
    "Morgan": {
        "representation": "sparse_morgan",
        "similarity_metric": "tanimoto",
        "fingerprint": {
            "type": "morgan_r2_sparse",
            "radius": 2,
            "bits": None,
            "presence_only": True,
            "includeChirality": False,
        },
    },
    "AP": {
        "representation": "sparse_atom_pair_count",
        "similarity_metric": "cosine",
        "fingerprint": {
            "type": "atom_pair_count_sparse",
            "radius": 2,
            "bits": None,
            "presence_only": False,
            "includeChirality": False,
            "min_distance": 1,
            "max_distance": 30,
            "use2D": True,
        },
    },
}


def generators():
    return (
        FG.GetTopologicalTorsionGenerator(
            torsionAtomCount=4, countSimulation=True, fpSize=2048, includeChirality=False
        ),
        FG.GetMorganGenerator(
            radius=2, includeChirality=False, atomInvariantsGenerator=FG.GetMorganFeatureAtomInvGen()
        ),
        FG.GetMorganGenerator(radius=2, includeChirality=False),
        FG.GetAtomPairGenerator(minDistance=1, maxDistance=30, includeChirality=False, use2D=True),
    )


def fingerprints(smiles, gens):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid molecule in verified source")
    return (
        gens[0].GetFingerprint(mol),
        set(gens[1].GetSparseCountFingerprint(mol).GetNonzeroElements()),
        set(gens[2].GetSparseCountFingerprint(mol).GetNonzeroElements()),
        gens[3].GetSparseCountFingerprint(mol).GetNonzeroElements(),
    )


def similarity(a, b, name):
    if name == "TT":
        return (
            float(DataStructs.KulczynskiSimilarity(a, b)) if a.GetNumOnBits() and b.GetNumOnBits() else 0.0
        )
    if name in ("FM", "Morgan"):
        intersection = len(a & b)
        union = len(a) + len(b) - intersection
        return intersection / union if union else 0.0
    aa = sum(v * v for v in a.values())
    bb = sum(v * v for v in b.values())
    return sum(v * b.get(k, 0) for k, v in a.items()) / math.sqrt(aa * bb) if aa and bb else 0.0
