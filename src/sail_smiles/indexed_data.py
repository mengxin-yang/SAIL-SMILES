"""Verified, read-only training caches; only selected batch rows enter RAM."""

import json
from pathlib import Path

import numpy as np
import torch
from rdkit import rdBase
from torch.utils.data import Dataset

from .indexed_corpus import IndexedSmilesCorpus, contained_path, sha256
from .neighbors import validate_neighbors


class IndexedContrastiveDataset(Dataset):
    def __init__(self, corpus_root, cache_root, require_neighbors=True, allow_smoke=False):
        self.corpus = IndexedSmilesCorpus(corpus_root)
        self.cache_root = Path(cache_root)
        self.metadata = json.loads((self.cache_root / "READY.json").read_text())
        manifest = self.metadata
        ready = self.corpus.ready
        unique = ready.get("audit", {}).get("unique_identities", {})
        smoke = bool(ready.get("smoke_only"))
        if smoke and not allow_smoke:
            raise ValueError("Synthetic corpus is restricted to --smoke")
        if not smoke and not (
            ready.get("benchmark_exclusions_applied")
            and ready.get("strict_canonical_reencoding_verified_before_selection")
            and ready.get("audit", {}).get("benchmark_overlaps") == 0
            and unique.get("canonical_unique") == len(self.corpus)
            and unique.get("inchikey_unique") == len(self.corpus)
        ):
            raise ValueError("Corpus lacks required chemical/exclusion/uniqueness verification")
        if (
            not manifest.get("training_ready")
            or manifest["rows"] != len(self.corpus)
            or manifest["corpus_ready_sha256"] != sha256(self.corpus.root / "READY.json")
        ):
            raise ValueError("Cache is not bound to this verified corpus")
        if (
            require_neighbors
            and manifest.get("graph_summary", {}).get("mean_tie_aware_recall_at16", 0.0) < 0.8
        ):
            raise ValueError("Cache has not passed exact-probe retrieval audit")
        required = {"neighbors.npy", "retrieval_audit.json"} if require_neighbors else set()
        required |= (
            {"packed.npy"} if manifest["representation"] == "packed_tt" else {"features.npy", "indptr.npy"}
        )
        if manifest["representation"] == "sparse_atom_pair_count":
            required.add("counts.npy")
        if not required.issubset(manifest["files"]):
            raise ValueError("Cache manifest omits required files")
        self.corpus.verify()
        for name, digest in manifest["files"].items():
            if sha256(contained_path(self.cache_root, name)) != digest:
                raise ValueError(f"Training cache hash mismatch: {name}")
        self.fingerprint_config = manifest["signature"]["fingerprint"]
        self.precomputed_signature = dict(manifest["signature"])
        if self.precomputed_signature["rdkit_version"] != rdBase.rdkitVersion:
            raise ValueError("Training RDKit differs from fingerprint cache runtime")
        if self.precomputed_signature["molecules"] != len(self):
            raise ValueError("Cache signature count mismatch")
        self._arrays = {}
        if require_neighbors:
            graph = self.array("neighbors.npy")
            validate_neighbors(graph)
            if graph.shape != (len(self), manifest["keep"]):
                raise ValueError("Wrong indexed neighbor graph shape")
        if manifest["representation"] == "packed_tt":
            if self.array("packed.npy").shape != (len(self), 256):
                raise ValueError("Wrong packed TT cache shape")
        elif manifest["representation"] in {
            "sparse_feature_morgan",
            "sparse_morgan",
            "sparse_atom_pair_count",
        }:
            offsets = self.array("indptr.npy")
            features = self.array("features.npy")
            if offsets.shape != (len(self) + 1,) or offsets[0] != 0 or offsets[-1] != len(features):
                raise ValueError("Wrong sparse fingerprint offsets")
            if (
                manifest["representation"] == "sparse_atom_pair_count"
                and self.array("counts.npy").shape != features.shape
            ):
                raise ValueError("Wrong sparse Atom Pair counts")
        else:
            raise ValueError("Unknown cached fingerprint representation")

    def __len__(self):
        return len(self.corpus)

    @property
    def canonical_smiles(self):
        return self.corpus

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return {
            "mol_id": index,
            "canonical_smiles": self.corpus[index],
            "fingerprint": np.zeros(1, dtype=np.float32),
            "scaffold": "",
        }

    def array(self, name):
        if name not in self._arrays:
            self._arrays[name] = np.load(self.cache_root / name, mmap_mode="r", allow_pickle=False)
        return self._arrays[name]

    def __getstate__(self):
        return {**self.__dict__, "_arrays": {}}


class IndexedCollator:
    def __init__(self, base, dataset):
        self.base = base
        self.dataset = dataset

    def __call__(self, rows):
        batch = self.base(rows)
        ids = np.asarray([row["mol_id"] for row in rows], dtype=np.int64)
        if self.dataset.metadata["representation"] == "packed_tt":
            packed = self.dataset.array("packed.npy")[ids]
            batch["fingerprints"] = torch.from_numpy(
                np.unpackbits(packed, axis=1, bitorder="little").astype(np.float32)
            )
        else:
            from scipy import sparse

            offsets = self.dataset.array("indptr.npy")
            features = self.dataset.array("features.npy")
            selected = [features[offsets[i] : offsets[i + 1]] for i in ids]
            counts = np.asarray([len(row) for row in selected], dtype=np.int64)
            unique, inverse = np.unique(np.concatenate(selected), return_inverse=True)
            atom_pair = self.dataset.metadata["representation"] == "sparse_atom_pair_count"
            if atom_pair:
                values = self.dataset.array("counts.npy")
                weights = np.concatenate([values[offsets[i] : offsets[i + 1]] for i in ids]).astype(
                    np.float64
                )
            else:
                weights = np.ones(len(inverse), dtype=np.float64)
            matrix = sparse.csr_matrix(
                (weights, inverse, np.r_[0, np.cumsum(counts)]), shape=(len(ids), len(unique))
            )
            intersection = (matrix @ matrix.T).toarray().astype(np.float64)
            if atom_pair:
                norms = np.sqrt(np.diag(intersection))
                union = norms[:, None] * norms[None, :]
            else:
                union = counts[:, None] + counts[None, :] - intersection
            similarity = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
            batch["chemical_similarity"] = torch.from_numpy(similarity.astype(np.float32))
        return batch
