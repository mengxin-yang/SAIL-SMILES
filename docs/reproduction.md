# Reproduce the paper by figure and table

[Home](../README.md) · [Data](data.md) · [Training](training.md) · [Score-only checks](../paper_checks/README.md)

There are two starting points. **Recompute summaries** from externally supplied, unrounded score tables using [paper_checks](../paper_checks/README.md), or **run the models** from prepared inputs and checkpoints as below. The outputs are numerical inputs to the figures, not copies of the manuscript artwork. Do not use a successful score checksum as evidence that training was repeated.

## Index

| Item | Source and procedure | Numerical output or check |
|---|---|---|
| Fig. 1; Eqs. 1-6 | [Method](training.md), [encoder](../src/sail_smiles/model.py), [objective](../src/sail_smiles/losses.py) | `python -m pytest -q tests/test_targets.py tests/test_distributed.py`. The 0.80/0.10/0.10 case is schematic. |
| Fig. 2 | Transfer grid below, LoRA subset and same-seed A | `transfer_summary.csv`, `adaptation_counts.csv` |
| Fig. 3a,b | Eight complete pretraining histories, not downstream scores | `python paper_checks/streams.py runs/pretrain --original`; coverage times 100 and mean external probability |
| Fig. 3c | LoRA, pair means and signs | `matched_gains.csv`, `matched_counts.csv` |
| Fig. 4; Eq. 7 | Frozen h512 panel, canonical references and seven randomized queries per molecule | `results.json`, `encoder_invariance.npz` and `encoder_rdk_path_independent.npz` |
| Fig. 5; Fig. S1 | Frozen panel, queries 00699 and 06746, respectively | `retrieval.csv`, first three ranks for each encoder; use the mean of their RDK scores |
| Fig. 6 | Activity panel below; equal weight per cohort | `macro.csv`, `pairwise_macro.csv`. Percent reduction is 100 times (A minus C) divided by A on the same subset and method. |
| Fig. 7 | Paired LoRA predictions from the retained test sets | `examples.json` and `all_pairs.csv`, not a sample of typical model error |
| Fig. 8 | C-F versus matched A, shared G, and their own LoRA runs | `transfer_summary.csv`, `adaptation_gains.csv` and `adaptation_counts.csv` |
| Fig. 9 | Five learning-curve datasets, full fine-tuning, shared G, fingerprint range | `curves_summary.csv`, `morgan_range.csv` and `curve_counts.csv` |
| Figs. S2, S3 | Same budgets; C-F LoRA and Full, oriented against G or the paired LoRA fit | `curve_gains.csv`, `curve_counts.csv` |
| Table S1 | [Length strata and randomized views](../src/sail_smiles/refine.py) | `view_counts`, screening and validation counts |
| Table S2 | `corpus calibrate`, [pair sampling](../src/sail_smiles/subset.py) | `calibration/thresholds.json`; count values at or above the cutoff |
| Table S3 | [Treatment map](../src/sail_smiles/protocol.py) | `ARMS`, `pretraining_args`; verify the matched streams |
| Table S4 | [Cache generation](training.md) | `retrieval_audit.json`, graph hashes, probe recall and coverage |
| Table S5 | [Prepared transfer cohorts](data.md) | [Counts and end points](../src/sail_smiles/resources/transfer.json), `splits.json` |
| Tables S6, S7a | `python paper_checks/identities.py data/transfer` | Counts of distinct shared keys by split pair, not counts of row pairs |
| Table S7b | `python paper_checks/pcba.py runs/transfer results/pcba.csv` | Trapezoidal PRC-AUC, AP and constant assay-seed counts from saved probabilities |
| Table S8 | [Trainable sets](../src/sail_smiles/finetune.py), [test](../tests/test_downstream.py) | Sum `parameter_count` in the saved optimizer groups, by output width |
| Tables S9a-c | Transfer grid, both adaptations, one G baseline | `adaptation_counts.csv`; split `transfer_summary.csv` by mode |
| Table S10a | Same histories as Fig. 3a,b | `streams.py` also reports recipients per anchor, including zeros |
| Tables S10b,c | Matched transfer contrasts | `matched_counts.csv` and C minus A/H/S in `matched_gains.csv`, with favorable direction unified |
| Tables S11a,b | Frozen panel below | `spaces.encoder` in `results.json`: invariance, spectral, rank correlations and local gaps |
| Table S12 | Frozen ridge panel below | Three `result.json` files per setting, aggregate `score` by arithmetic mean and sample SD |
| Table S13a | Activity grid with encoder and fingerprint baselines | `macro.csv` plus `fingerprint_macro.csv` |
| Table S13b; Eq. S6 | Ridge only, both compounds in test | `pairwise_macro.csv`: large_gap, matched_large, matched_small for A and C |
| Table S14a | Full A/C/H/S at 10% | `controls.csv`; reuse the 10% A/C curves |
| Tables S14b,c | Fixed retrospective examples | `panels.json` with `retrieval.csv`; `examples.json` with cohort metadata |
| Table S15 | [Ordered nested subsets](../src/sail_smiles/budgets.py) | `train_n` in `curves.csv`; fixed validation/test counts from the transfer ledger |
| Table S16 | Same comparisons as Figs. 9, S2 and S3 | `curve_counts.csv`, four priors by ten fractions per dataset |

## Transfer grid

Start after [data preparation](data.md) and [pretraining or checkpoint verification](training.md). Use Bash, a new output root and the same working directory throughout. Each invocation is a separate training job. These loops enumerate the design; they are **not** run by the tests. The shared shell function supplies a checkpoint only for pretrained models.

```bash
set -e
fit() {
  local arm="$1" ds="$2" mode="$3" pct="$4" seed="$5"
  local ckpt=()
  if [[ "$arm" != G ]]; then
    ckpt=(--checkpoint "runs/pretrain/$arm/model.pt")
  fi
  python -m sail_smiles.finetune "$arm" "$ds" --mode "$mode" --percent "$pct" \
    --seed "$seed" --data data/transfer --output runs/transfer "${ckpt[@]}"
}
for ds in QM8 QM9 ESOL FreeSolv Lipophilicity HIV BACE PCBA ToxCast Tox21 ClinTox; do
  for seed in 42 43 44; do
    for arm in A B C D E F H S; do
      fit "$arm" "$ds" lora 100 "$seed"
      fit "$arm" "$ds" full 100 "$seed"
    done
    fit G "$ds" full 100 "$seed"
  done
done
python paper_checks/collect.py transfer runs/transfer results/tables
python paper_checks/pcba.py runs/transfer results/pcba.csv
```

This yields 11 × (8 × 2 + 1) × 3 scores. G is shared between adaptations, not trained twice. Compare unrounded scores from the same split before aggregation. There is one pretrained checkpoint per arm; the three downstream seeds are not pretraining replicates.

## Frozen geometry and probes

```bash
python -m sail_smiles.geometry prepare --raw inputs/benchmarks/raw --legacy inputs/legacy.parquet \
  --data data/transfer --corpus data/corpus/5m --output runs/geometry
for arm in A C H S; do
  python -m sail_smiles.geometry infer "$arm" --output runs/geometry --checkpoint "runs/pretrain/$arm/model.pt"
done
python -m sail_smiles.geometry infer R --output runs/geometry
for ds in FreeSolv ESOL QM8 BACE; do
  for arm in A C H S; do
    python -m sail_smiles.probes "$arm" "$ds" --data data/transfer --output runs/probes \
      --checkpoint "runs/pretrain/$arm/model.pt"
  done
  python -m sail_smiles.probes R "$ds" --data data/transfer --output runs/probes
  python -m sail_smiles.probes FP "$ds" --data data/transfer --output runs/probes
done
```

[Geometry](../src/sail_smiles/geometry.py) pools FreeSolv, Lipophilicity, BBBP, ClinTox and Tox21 without labels. It verifies a connectivity-unique panel of 11,189 records. Omit `--corpus` only for a panel-hash check without fresh overlap screening. Under `runs/geometry/<arm>/` read the **encoder**, not the auxiliary projection. The identity panel uses 1,024 × 8 views (seed 20261011). It averages 28 within-molecule and 64 cross-molecule cosine values per comparison, counting ties conservatively for top-1. Local panels contain 1,024 disjoint triplets each for TT and folded Morgan, and 256 for the non-teacher RDK path fingerprint. The global panel uses 20,000 unordered pairs (seed 20261021). Effective rank uses the centered, unnormalized representations.

For the illustrations, sample up to 1,024 eligible queries with 12-32 heavy atoms (seed 20261027). Rank all other entries by exact cosine, break ties by index, then compute RDK/Tanimoto. The two fixed, retrospectively chosen examples are checked by identity hashes; they are not a random estimate of superiority. Source structures are in the locally generated pool. Shared substructures are chemical annotations, not attention attributions.

[Probes](../src/sail_smiles/probes.py) write `runs/probes/<dataset>/<arm>/<feature>/<seed>/`. For S12 take `encoder` for A/C/H/S/R, `TT_plus_encoder` for C, and TT/FM/Morgan/AP under FP. Dense features are centered and scaled on training data; sparse inputs and the stacked TT plus encoder matrix lose training-absent columns and are scaled without centering. Fit LSQR ridge per end point on observed training labels, with an intercept. Select one penalty from 0.1, 1, 10, 100 on validation; prefer the smaller penalty on ties. Do not refit on validation. Classification uses continuous ridge scores, not probabilities.

## MoleculeACE activity panel

After [preparing the 30 cohorts](data.md), a fit command defaults to all cohorts and seeds 42, 43, 44. Do not repeat a completed output path.

```bash
for arm in A C H S; do
  for mode in ridge lora; do
    python -m sail_smiles.ace fit "$arm" --mode "$mode" --checkpoint "runs/pretrain/$arm/model.pt" \
      --data data/ace --output runs/ace
  done
done
for fp in TT FM Morgan AP; do
  python -m sail_smiles.ace fit "$fp" --mode ridge --data data/ace --output runs/ace
done
python paper_checks/collect.py ace runs/ace results/tables
python paper_checks/collect.py ace-fingerprints runs/ace results/tables
python -m sail_smiles.examples --data data/ace --runs runs/ace --output results/examples
```

[Activity evaluation](../src/sail_smiles/ace.py) defines similarity as the maximum of molecule and graph/scaffold Morgan Tanimotos and normalized SMILES string similarity. The structural cutoff is inclusive (at least 0.90), whereas the absolute log-activity gap must **exceed** 1.0 for a cliff. The original test assignment is retained after filtering. A test compound can be flagged by a partner elsewhere in the cohort; difference errors require **both** members in test.

For Fig. 6d use the RMSE of predicted minus observed **signed differences**, not the difference between two RMSEs. Match large (>1) and small (at most 0.3) gaps by TT, Morgan, mean heavy-atom count and size ratio within each cohort, seed 20261021. Compute means over three seeds within a cohort and weight contributing cohorts equally. Empty subsets are not zeros. Repeated compounds do not constitute independent pair replicates.

[Figure 7](../src/sail_smiles/examples.py) retains the manuscript's original pair identifiers even if another run changes which predictions pass the filters. The small-gap and linker examples used a median-gap shortlist followed by common-substructure ranking and visual review. The third used a separate screen against all three controls. The latter two screens explicitly favored lower C error; none supports a population-level estimate. Each seed contributes the prediction for compound 2 minus that for compound 1. Report the mean and sample SD of those differences, not a difference of independently estimated error bars.

## Learning curves and 10% controls

Run after the transfer grid, in the same Bash session with `fit` defined above. Reuse neural fits at 100%. The fingerprint baselines do require 100% fits. Reuse A/C at 10% and add only H/S for S14a.

```bash
for ds in FreeSolv ESOL Lipophilicity BACE Tox21; do
  for seed in 42 43 44; do
    for pct in 5 10 15 20 30 40 50 60 80 100; do
      if [[ "$pct" != 100 ]]; then
        for arm in A C D E F G; do
          fit "$arm" "$ds" full "$pct" "$seed"
        done
        for arm in C D E F; do
          fit "$arm" "$ds" lora "$pct" "$seed"
        done
      fi
      for family in RF ET SVM LINEAR; do
        python -m sail_smiles.classical "$family" "$ds" --percent "$pct" --seed "$seed" \
          --data data/transfer --output runs/transfer
      done
    done
    for arm in H S; do
      fit "$arm" "$ds" full 10 "$seed"
    done
  done
done
python paper_checks/collect.py curves runs/transfer results/tables
python paper_checks/collect.py controls runs/transfer results/tables
python paper_checks/check.py results/tables --output results/summary
python paper_checks/contrasts.py results/tables results/comparisons
```

[Subsets](../src/sail_smiles/budgets.py) are nested within seed. Regression takes a seeded permutation prefix; classification recursively stratifies observed positives, observed negatives and missing indicators, correcting small size deviations. Order follows the original training list. No held-out rows are moved. The evaluation task mask stays fixed. Regression scaling is recomputed at each budget.

[Conventional predictors](../src/sail_smiles/classical.py) use chiral, binary 2,048-bit radius-two Morgan features, distinct from the achiral sparse pretraining teacher. RF and ET use the same candidate grid. LINEAR selects ridge or logistic regression, and SVM selects a support-vector regressor or classifier. Compare all six [settings per family](../src/sail_smiles/resources/classical.json) on validation only. The shaded range in Fig. 9 is the min/max of the four **family means over seeds**, not a confidence interval.

The final two checks expect four complete local CSVs (transfer, curves, moleculeace, macro). `controls.csv`, fingerprint and pair summaries are separate. New runs need not satisfy the original score digest. Check same-seed pairings and diagnose any disagreement before interpreting differences.
