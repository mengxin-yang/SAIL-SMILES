# Input ledger and data preparation

[Home](../README.md) · [Training](training.md) · [Figure index](reproduction.md)

All paths below are **local examples**, relative to the checkout. No downloader silently replaces a source. Verify files by SHA-256, not by their names. Obtain data from the respective providers under their terms. An archive digest does not imply that the provider retains a byte-identical copy.

| Purpose | Expected input | Verification record |
|---|---|---|
| PubChem parent | `inputs/pubchem/CID-SMILES.gz` | [Source, ranked pool, parent, subset and calibration](../src/sail_smiles/resources/corpus.json) |
| Pretraining exclusions | `inputs/benchmarks/raw/<dataset>/<file>` | [17-source catalog and exclusion hashes](../src/sail_smiles/resources/exclusions.json) |
| Transfer | `inputs/transfer/<dataset>/<file>` and `inputs/legacy.parquet` | [Sources, labels, hashes, partitions and metric tasks](../src/sail_smiles/resources/transfer.json) |
| Nested subsets | Generated from the verified transfer cohorts | [Ordered training subset hashes](../src/sail_smiles/resources/budgets.json) |
| Representation analyses | Four prepared cohorts, BBBP, legacy archive | [Panel and query digests](../src/sail_smiles/resources/panels.json) |
| Activity cliffs | `inputs/ace/<cohort>.csv` and verified 5M metadata | [30-cohort ledger](../src/sail_smiles/resources/ace.json) |

## 1. Parent corpus and benchmark exclusion

The [PubChem distribution directory](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/) changes. The recorded compressed source was `CID-SMILES.gz`, HTTP Last-Modified 2026-09-27 07:55:20 GMT, 1,486,837,335 bytes, SHA-256 `36b683a59272b196ed7ece140903a249f7df475a06c312c963a5c761f1037f1a`. A current download is not a substitute without this match.

Consult the [MoleculeNet dataset documentation](https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html) for benchmark provenance. The exclusion catalog, not a contemporary loader's defaults, defines the files. Include **all partitions** of the 11 listed below plus QM7, QM7b, MUV, BBBP, SIDER and PDBbind. Here ESOL and BACE require `delaney-processed.csv` and `bace.csv`, not the evaluation workbooks. QM7 has both MAT and CSV sources. Supply the two PDBbind archives only if authorized. [Input extraction](../src/sail_smiles/benchmark_inputs.py) reads the ligand SDF members directly. Where connectivity cannot be recovered reliably, conservative graph/composition checks are used; they do not establish molecular identity.

These are **large Linux jobs**, not a quick start. Use a dedicated volume with room for the source, SQLite pool, sort scratch, indexed shards, calibration pairs and caches. The curation free-space guard is not an estimate of total storage demand.

```bash
python -m sail_smiles.corpus parent --root data/corpus --workers 16 \
  --pubchem inputs/pubchem/CID-SMILES.gz --benchmarks inputs/benchmarks
python -m sail_smiles.corpus subset --root data/corpus --workers 16
python -m sail_smiles.corpus calibrate --root data/corpus --workers 16
```

- [Screening](../src/sail_smiles/screen.py), [deduplication](../src/sail_smiles/curate.py) and [ranking](../src/sail_smiles/selection.py) enforce structural validity, canonical isomeric SMILES and full Standard InChIKey uniqueness, round trips and the 1,024-token limit. The original exclusion scope precedes selection of pretraining examples.
- [Refinement](../src/sail_smiles/refine.py) checks 32/256/512 enumerations and 8/64/128 independent validation views for lengths 1-511/512-767/768-1,024. The release preserves [115 historical failure hashes](../src/sail_smiles/resources/view_failure_hashes.json) rather than releasing the structures or pretending all failure decisions can be derived from fresh random draws. The ranked input, 2,183 original replacements and final parent file are checked.
- [Sampling](../src/sail_smiles/subset.py) uses PCG64 seed 2026101701 for 5 million distinct parent indices. The 100-million-molecule parent is **not** the training size of these encoders. The result is `data/corpus/5m/READY.json` with five indexed shards.
- [Calibration](../src/sail_smiles/calibrate.py) uses 100 million unique unordered, nonself pairs from the parent, seed 2026101702. The 0.99999 quantile uses `higher`. `data/corpus/calibration/thresholds.json` must agree with the full-precision [cutoffs](../src/sail_smiles/protocol.py); the gate is inclusive. Rerunning calibration is not required to use these constants.

## 2. Reported transfer panel

The historical transfer program also included QM7, SIDER, BBBP and MUV. This release defaults to the **reported 11-dataset analysis**, not a claim that only 11 were screened or that this subset was prospectively selected. The wider exclusion set remains intact. BBBP also contributes unlabeled structures to the representation analyses.

| Domain | Dataset | Evaluation input under dataset directory | Outputs | Split | Primary metric |
|---|---|---|---:|---|---|
| Quantum mechanics | QM8 | qm8.csv | 12 | Random | Standardized MAE |
| Quantum mechanics | QM9 | qm9.csv | 12 | Random | Standardized MAE |
| Physical chemistry | ESOL | ESOL.xlsx | 1 | Random | RMSE |
| Physical chemistry | FreeSolv | SAMPL.csv | 1 | Random | RMSE |
| Physical chemistry | Lipophilicity | Lipophilicity.csv | 1 | Random | RMSE |
| Biophysics | HIV | HIV.csv | 1 | Scaffold | ROC-AUC |
| Biophysics | BACE | BACE.xlsx | 1 | Scaffold | ROC-AUC |
| Biophysics | PCBA | pcba.csv.gz | 128 | Random | Trapezoidal PRC-AUC |
| Physiology | ToxCast | toxcast_data.csv.gz | 617 | Random | ROC-AUC |
| Physiology | Tox21 | tox21.csv.gz | 12 | Random | ROC-AUC |
| Physiology | ClinTox | clintox.csv.gz | 2 | Random | ROC-AUC |

ESOL and BACE were read from archived workbooks. Their original download URLs and dates could not be established. For the other nine datasets the historical cleaning pipeline uses an **earlier one-million-molecule overlap index** (`legacy.parquet` with `smiles` and `inchikey`). This is not the 5M pretraining set or a new evaluation. Neither workbook nor this parquet file is included. Without these exact sources or the corresponding prepared tables, full replication of those cohorts is blocked.

```bash
python -m sail_smiles.prepare --raw inputs/transfer --legacy inputs/legacy.parquet --data data/transfer
python -m sail_smiles.prepare --data data/transfer --audit-only
python paper_checks/identities.py data/transfer
```

Use `--dataset QM8 QM9`, for example, to restrict preparation. To audit archived prepared tables, place `evaluation.csv` (BACE: `BACE.xlsx`) under `data/transfer/<dataset>/` and run only the second command in a separate working copy. This rebuilds and checks ordered split indices. The last command requires the full panel. A missing stored BACE identity field is reported as unavailable, not zero overlap.

The [preparation code](../src/sail_smiles/prepare.py) reproduces the original row order and serialization, including line endings. Ordered zero-based index lists are hashed as compact JSON, e.g. `hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode("ascii")).hexdigest()`. Seeds 42, 43 and 44 affect **both partitioning and training**. All models at a given seed share the same partitions for a dataset. Do not convert row splits into a different deduplication or scaffold protocol.

## 3. Activity-cliff inputs

Obtain the 30 benchmark CSVs from [MoleculeACE](https://github.com/molML/MoleculeACE), revision `7e6de0bd2968c56589c580f2a397f01c531ede26`. Match the exact CSV names and hashes in the ledger above. Keep the original split and row order.

```bash
python -m sail_smiles.ace prepare --raw inputs/ace --corpus data/corpus/5m --data data/ace
```

[Preparation](../src/sail_smiles/ace.py) checks identities and activity units, excludes pretraining matches by canonical SMILES, full InChIKey or connectivity, removes cross-partition connectivity conflicts and reports exclusions. It retains original test membership, holding out 20% of the remaining training connectivity groups (rounded up) for validation by seed. It recomputes cliffs on the filtered cohorts. The [overlap check](../src/sail_smiles/overlap.py) needs the **actual ordered 5M metadata**, not just its digest. See [Figures 6 and 7](reproduction.md) for downstream calculations.
