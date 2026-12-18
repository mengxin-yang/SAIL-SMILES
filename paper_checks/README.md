# Numerical checks

Run from the repository root with Python 3.11 or 3.12. The [main checker](check.py) and [contrasts](contrasts.py) use the standard library. They need **external** CSV files. No scores, proprietary inputs or example result rows are bundled. For the research pipeline see the [figure and table index](../docs/reproduction.md).

## Supply external scores

Use lossless exports of the unrounded numeric values from the corresponding Supplementary Data S1 tables, if available to you. Keep UTF-8 CSV headers, identifiers, decimal precision and the following field order. Do not use the rounded SI display tables. The workbook digest in [checksums.json](checksums.json) identifies the reported source version; the checker does not read or authenticate an XLSX file.

```text
inputs/seed_tables/
  transfer.csv      dataset,metric,better,arm,mode,seed_42,seed_43,seed_44
  curves.csv        dataset,fraction,train_n,metric,arm,mode,seed_42,seed_43,seed_44
  moleculeace.csv   cohort,subset,test_n,arm,mode,seed_42,seed_43,seed_44
  macro.csv         subset,arm,mode,cohorts,entries,seed_42,seed_43,seed_44
```

| File | Expected keys | Rows |
|---|---|---:|
| transfer | 11 datasets; A/B/C/D/E/F/H/S with `LoRA` and `Full`; G with `Scratch` | 187 |
| curves | Five datasets; ten fractions; A Full, C-F LoRA and Full, G Scratch, and RF/ET/SVM/LINEAR with `Morgan` | 700 |
| moleculeace | 30 exact cohort stems; `All`, `Cliff`, `Noncliff`; A/C/H/S with `Ridge` and `LoRA` | 720 |
| macro | Same subsets, arms and modes, equal cohort weights within each seed | 24 |

Use exact dataset case from [the ledger](../src/sail_smiles/resources/transfer.json). Metric names are `RMSE`, `Std. MAE`, `ROC-AUC` and `PRC-AUC`; `better` is `Lower` for errors and `Higher` for AUCs. Fractions are decimal proportions (0.05 through 1.0); `train_n` is an integer. `test_n` is the subset size within one cohort; `entries` sums that subset's counts over cohorts. The same fit can contribute across tables, subsets and comparisons.

```bash
python paper_checks/check.py inputs/seed_tables --reference --output results/summary
python paper_checks/contrasts.py inputs/seed_tables results/comparisons
```

The output directories must not exist. The checks reject duplicate or missing keys, invalid metrics, incoherent sample counts, inconsistent shared 100% runs, and disagreement between individual and equally weighted cohort summaries. `--reference` additionally verifies SHA-256 digests of the four keyed seed matrices and selected aggregate statistics. For each matrix, sort rows by their parsed key, format the three values with `.12g`, serialize the list of key/value pairs as compact JSON, and hash its UTF-8 bytes. This checks the normalized numbers, not the original text formatting or bit-level floating-point identity. Do not regenerate the reference hashes to accommodate another run.

`check.py` prints selected checks and optionally writes `statistics.json` and per-table summaries. `contrasts.py` writes local matched differences and comparison counts. A positive gain always favors the first method; for errors it is the reference minus the candidate. Dataset wins compare three-seed means, seed wins compare matched runs. Ties are reported separately. Use sample SD (denominator two), not standard error. Never pool raw differences in incompatible units.

## Starting from actual runs

Use [collect.py](collect.py) to produce the four inputs from `result.json`, `config.json` or `selection.json` and `boundary.json`. The [grid commands](../docs/reproduction.md) specify folders and additional controls. Use `check.py` without `--reference` to validate a new, complete run. Matching a digest does not validate split construction, underlying labels, model identity or optimization history.

Other checks have different input requirements:

- [streams.py](streams.py): complete pretraining epoch logs for all eight arms. `--original` verifies the 128 archived hashes over ordered IDs and padded token tensors, not checkpoint file hashes.
- [identities.py](identities.py): prepared transfer tables and ordered splits.
- [pcba.py](pcba.py): saved test arrays, training receipts and the research dependencies. It recomputes trapezoidal PRC-AUC and AP from identical probabilities without modifying ties, dropping constant tasks or selecting a new checkpoint.
- Fingerprint ridge, matched-pair errors, molecular examples and frozen geometry need separate inputs. They cannot be reconstructed from the four score tables alone.
