# SAIL-SMILES

**Beyond Molecular Identity: Learning from Structural Similarity in Contrastive SMILES Pretraining**

Mengxin Yang and Haichao Wu

[Data preparation](docs/data.md) · [Training and inference](docs/training.md) · [Reproduce figures and tables](docs/reproduction.md) · [Validation and limits](docs/validation.md)

In a batch of SMILES strings, two views of the same molecule are a positive pair. But what should happen to two *different* molecules that share much of their structure? SAIL-SMILES keeps molecular identity as the primary target and allocates a small, fixed share of probability to structurally similar molecules **only when eligible neighbors occur in the batch**.

![Two augmented SMILES views pass through a shared encoder and projection. A separate structure branch guides batching and target probabilities. The pooled encoder is used for downstream prediction.](docs/architecture.svg)

Neighbor-assisted sampling and soft supervision are separate interventions. Compare **C with H** to change the targets at fixed batches, and **C with S** to change who receives the soft mass at fixed row weights. **C versus A** changes both the batch composition and the objective. Fingerprints are not inputs to the Transformer.

## What is available

This repository provides code for the 11 MoleculeNet datasets reported in the manuscript and the activity-cliff analysis across 30 MoleculeACE cohorts.

This is a **source-only** release. It contains the research implementation, frozen configurations, verification hashes, tests and commands. It does **not** contain datasets, molecular record lists, model weights, predictions, seed-level scores or manuscript files. [Input requirements](docs/data.md) distinguish recoverable public sources from exact historical files. Some paper runs require archives not distributed here.

| Starting point | What you can do |
|---|---|
| This checkout alone, with dependencies | Test the objective, run a one-step synthetic example, or exercise an untrained encoder. |
| A verified final checkpoint | Extract 512-dimensional features or export encoder-only tensors locally. |
| Matching data and checkpoints | Run paired downstream experiments, frozen probes, neighborhood analyses and activity-cliff evaluation. |
| Four external CSV exports | Recalculate paper comparisons without PyTorch, GPUs or a new fit. |

## Install

Use Python 3.11 or 3.12. These examples use a POSIX shell. Use the research extra for data preparation, retrieval, training and analysis. For inference only, install `.` instead.

```bash
git clone https://github.com/mengxin-yang/SAIL-SMILES.git
cd SAIL-SMILES
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[research,test]'
python -m pip check
python -m pytest -q
```

For GPU runs, install the appropriate PyTorch 2.7.1 build before installing the project. The corpus builder needs Linux and GNU sort. See [runtime notes](docs/validation.md) for platform-sensitive initialization and numerical checks.

## Quick start without weights

The following generates 64 synthetic structures, builds a topological-torsion cache and runs one real CPU/FP32 optimization step. Use fresh output paths. No pretrained checkpoint is created.

```bash
python -m sail_smiles.demo scratch/demo
python -m sail_smiles.cache --corpus scratch/demo --arm TT --output scratch/cache --workers 1
python -m sail_smiles.pretrain C --corpus scratch/demo --cache scratch/cache --output scratch/smoke --smoke
```

To check tokenization and pooling independently, run this Python example. The encoder is **untrained**; these vectors are not paper features.

```python
import torch
from sail_smiles.encode import embed, get_encoder, tokenize

torch.manual_seed(42)
model = get_encoder("G")
h = embed(model, tokenize(["CCO", "CC(=O)O"]))
print(h.shape)  # (2, 512)
```

## Use a trained encoder

With your own matching final C checkpoint, replace the untrained initialization above with `get_encoder("C", "runs/pretrain/C/model.pt")`. Alternatively, use the CLI:

```bash
python -m sail_smiles.encode C --checkpoint runs/pretrain/C/model.pt --smiles CCO 'CC(=O)O' --output features.npy
```

The output contains pooled **h512** vectors, in input order. The contrastive projection **z128** is not used for prediction. See [checkpoint hashes](src/sail_smiles/resources/checkpoints.json) and [local export instructions](docs/training.md). Hashes identify files; they are not download links.

## Experiments

| Arm | Batches | Target or control |
|---|---|---|
| A | Random | Molecular identity |
| B | Same as A | Topological torsion / Kulczynski |
| C | TT neighbors | Topological torsion / Kulczynski |
| D | Feature Morgan neighbors | Feature Morgan / Tanimoto |
| E | Morgan neighbors | Morgan / Tanimoto |
| F | Atom pair neighbors | Atom pair counts / cosine |
| H | Same as C | Molecular identity |
| S | Same as C | C's external weights reassigned across nonself molecules |
| G | Downstream only | Random initialization, full supervised training |
| R | Frozen only | Fixed random encoder, no supervised encoder updates |

The paper reports **11 transfer datasets**: QM8 and QM9; ESOL, FreeSolv and Lipophilicity; HIV, BACE and PCBA; ToxCast, Tox21 and ClinTox. The **17-source** pretraining exclusion set is broader. Learning curves use **five** datasets. One pretraining seed per arm is distinct from three paired downstream splits and seeds.

After [preparing the inputs](docs/data.md) and [building the TT cache](docs/training.md), a C run and one downstream fit look like this:

```bash
python -m sail_smiles.pretrain C --corpus data/corpus/5m --cache data/cache --output runs/pretrain/C
python -m sail_smiles.finetune C FreeSolv --mode lora --seed 42 --data data/transfer \
  --checkpoint runs/pretrain/C/model.pt --output runs/transfer
```

For the complete workflow, see [training](docs/training.md), the [figure and table index](docs/reproduction.md) and the [external score checks](paper_checks/README.md). To check numerical exports separately:

```bash
python paper_checks/check.py inputs/seed_tables --reference --output results/summary
```

## Citation and rights

Yang, Mengxin; Wu, Haichao. *Beyond Molecular Identity: Learning from Structural Similarity in Contrastive SMILES Pretraining*. Manuscript. For software citations use [CITATION.cff](CITATION.cff) and the exact version or commit.

All rights reserved. Public visibility is not an additional license. See [LICENSE](LICENSE). Third-party software and datasets remain subject to their own terms.
