# SAIL-SMILES

**Beyond Molecular Identity: Learning from Structural Similarity in Contrastive SMILES Pretraining**

Mengxin Yang and Haichao Wu

[Data preparation](docs/data.md) · [Training and inference](docs/training.md) · [Reproduce figures and tables](docs/reproduction.md) · [Validation and limits](docs/validation.md)

Similarity-Aware Identity Learning for SMILES (SAIL-SMILES) is a chemistry-guided contrastive pretraining framework that preserves molecular identity as the primary learning signal while incorporating structural similarity as complementary supervision. The model shifts a small, fixed share of the target probability from the paired SMILES view to structurally similar molecules **only when eligible neighbors occur in the batch**.

![Two augmented SMILES views pass through a shared encoder and projection. A separate structure branch guides batching and target probabilities. The pooled encoder is used for downstream prediction.](docs/architecture.svg)

Neighbor-assisted sampling and soft supervision are separate interventions. Compare **C with H** to change the targets at fixed batches, and **C with S** to change who receives the soft mass at fixed row weights. **C versus A** changes both the batch composition and the objective. Fingerprints are not inputs to the Transformer.

## What is available

This repository provides code for the 11 MoleculeNet datasets reported in the manuscript and the activity-cliff analysis across 30 MoleculeACE cohorts.

The [v1.0.0 release](https://github.com/mengxin-yang/SAIL-SMILES/releases/tag/v1.0.0) provides **four pretrained models** as separate assets. The Git checkout contains code, configurations, hashes and tests, not weights, datasets, molecule lists, predictions, score tables or manuscripts. Exact reproduction of some experiments requires [external inputs](docs/data.md).

| Starting point | What you can do |
|---|---|
| This checkout alone, with dependencies | Test the objective, run a one-step synthetic example, or exercise an untrained encoder. |
| A, C, H or S weights | Extract 512-dimensional features, inspect the contrastive projection or initialize a downstream model. |
| Matching data and checkpoints | Run paired downstream experiments, frozen probes, neighborhood analyses and activity-cliff evaluation. |
| Four external CSV exports | Recalculate paper comparisons without PyTorch, GPUs or a new fit. |

## Pretrained models

Each file contains the FP32 encoder and projection head after 16 epochs on five million PubChem molecules (seed 42). **C** uses topological torsion (TT) similarity with the Kulczynski coefficient. H and S share C's batches and SMILES views. No weights are provided for B, D, E or F.

| Model | Pretraining batches | Target | FP32 weights |
|---|---|---|---|
| A | Random | Molecular identity only | [SAIL-SMILES-A.safetensors](https://github.com/mengxin-yang/SAIL-SMILES/releases/download/v1.0.0/SAIL-SMILES-A.safetensors) |
| C | TT neighbors | TT/Kulczynski soft targets | [SAIL-SMILES-C.safetensors](https://github.com/mengxin-yang/SAIL-SMILES/releases/download/v1.0.0/SAIL-SMILES-C.safetensors) |
| H | Matched to C | Molecular identity only | [SAIL-SMILES-H.safetensors](https://github.com/mengxin-yang/SAIL-SMILES/releases/download/v1.0.0/SAIL-SMILES-H.safetensors) |
| S | Matched to C | Shuffled soft-target recipients | [SAIL-SMILES-S.safetensors](https://github.com/mengxin-yang/SAIL-SMILES/releases/download/v1.0.0/SAIL-SMILES-S.safetensors) |

The `v1.0.0` source archives predate the combined weights format. Use the [verified loader](https://github.com/mengxin-yang/SAIL-SMILES/blob/261777c2a161733a694753f69689053b4a7973e2/src/sail_smiles/encode.py) pinned below or a compatible later checkout. Keep this guide open: it was added after the loader commit. All rights reserved; no additional license is granted for the weights.

## Install

Use Python 3.11 or 3.12. These examples use a POSIX shell. Use the research extra for data preparation, retrieval, training and analysis. For inference only, install `.` instead.

```bash
git clone https://github.com/mengxin-yang/SAIL-SMILES.git
cd SAIL-SMILES
git switch --detach 261777c2a161733a694753f69689053b4a7973e2
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[research,test]'
python -m pip check
python -m pytest -q
```

For GPU runs, install the appropriate PyTorch 2.7.1 build before installing the project. The corpus builder needs Linux and GNU sort. See [runtime notes](docs/validation.md) for platform-sensitive initialization and numerical checks.

## Use a trained encoder

Download one file from the table above, or run the following in a fresh directory for all four (about 416 MB). Verify against [SHA256SUMS.txt](https://github.com/mengxin-yang/SAIL-SMILES/releases/download/v1.0.0/SHA256SUMS.txt). The loader also checks each file against the [pinned digests](src/sail_smiles/resources/release_weights.json).

```bash
base=https://github.com/mengxin-yang/SAIL-SMILES/releases/download/v1.0.0
curl -fLO "$base/SHA256SUMS.txt"
for arm in A C H S; do
  curl -fLO "$base/SAIL-SMILES-$arm.safetensors"
done
sha256sum -c SHA256SUMS.txt
```

On CPU, the encoder returns one **h512** vector per input in the original order. Request the projection explicitly to also obtain **z128** before contrastive normalization.

```python
from sail_smiles.encode import embed, get_encoder, tokenize

path = "SAIL-SMILES-C.safetensors"
encoder = get_encoder("C", path)
one = embed(encoder, tokenize(["CCO"]))
print(one.shape)  # (1, 512)

model = get_encoder("C", path, projection=True)
h, z = embed(model, tokenize(["CCO", "CC(=O)O", "c1ccccc1"]), projection=True)
print(h.shape, z.shape)  # (3, 512) (3, 128)
```

To write features to disk:

```bash
python -m sail_smiles.encode C --checkpoint SAIL-SMILES-C.safetensors --smiles CCO 'CC(=O)O' --output features.npy
```

These are pretrained representations, **not fitted property predictors**. See [tokenization and downstream initialization](docs/training.md#released-weights) for LoRA and full fine-tuning.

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
