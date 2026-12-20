# What was verified

[Home](../README.md) · [Data](data.md) · [Protocols](training.md) · [Paper index](reproduction.md)

This release separates three questions: does the implementation run, does it agree with archived inputs and outputs, and can a reader regenerate the entire study from this checkout? The first two have specific checks below. The last requires external materials.

## Environments

| | Historical run metadata | Release checks |
|---|---|---|
| Hardware | RTX 5090; the F run used two ranks | x86-64 CPU; local two-process Gloo |
| Python / PyTorch | 3.12.12 / 2.7.1+cu128, CUDA 12.8 (C) | Clean Windows Python 3.11.4 environment, PyTorch 2.7.1+cpu; additional Linux CPU checks |
| Chemistry | RDKit 2026.03.3, SMIRK 0.2.0, tokenizers 0.22.2 | Same versions |
| Numerical libraries | NumPy 2.4.6, SciPy 1.18.1 (C) | NumPy 2.4.6, SciPy 1.17.1 for Python 3.11 |
| Precision | BF16 autocast with FP32 loss for pretraining; FP32 supervised runs | FP32 smoke runs, synthetic and archived-input checks |

The metadata column is not a lock for every historical job. The [project pins](../pyproject.toml) select SciPy by Python version. To mirror the [Windows CPU test environment](../constraints-win311-cpu.txt), from a fresh Python 3.11 x64 virtual environment run:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -c constraints-win311-cpu.txt '.[research,test]'
python -m pip check
python -m pytest -q
python -m ruff check src tests paper_checks
```

The unit tests require no private inputs. The two-process test requires local loopback networking. Run Python without `-O` or `PYTHONOPTIMIZE`: the original research code uses assertions for some data-integrity checks. The [quick start](../README.md) exercises cache creation and a training step separately. Do not interpret its synthetic inputs as held-out measurements.

## Pretrained weight supplement

The [four release assets](../README.md#pretrained-models) were traced from downstream configurations to their final pretraining records. The original `v1.0.0` loader accepts local encoder-only exports, not these combined files. The [verified loader](https://github.com/mengxin-yang/SAIL-SMILES/blob/261777c2a161733a694753f69689053b4a7973e2/src/sail_smiles/encode.py) was tested from a fresh anonymous clone on Windows CPU with the dependencies above and safetensors 0.6.2.

- **File identity.** For each of A, C, H and S, all 104 FP32 tensors matched the archived keys, shapes, dtypes and bytes. Each separate download passed its [SHA-256 check](https://github.com/mengxin-yang/SAIL-SMILES/releases/download/v1.0.0/SHA256SUMS.txt). The four encoders have distinct tensor digests.
- **Features.** For ten test SMILES, the original and downloaded models agreed exactly on h512 and z128 under identical CPU/FP32 evaluation, both individually and in a mixed-length batch. Eleven extra padding positions did not change either output. Switching between single and batched execution gave a maximum absolute difference of about `2.86e-6`, consistent with floating-point rounding. Bitwise agreement is not assumed across platforms.
- **Adaptation.** For each file, a synthetic one-task example exercised initialization, forward and backward passes and one optimizer update in both LoRA and full modes. This checks the training path, not prediction accuracy.

## Release audit

The comparisons below used author-held records, not fresh paper-scale training. Counts describe checks, not performance. These inputs are **not** embedded in the package.

| Stage | Checked against the archive | Boundary |
|---|---|---|
| Corpus | Rebuilt the connectivity, composition and graph exclusions from the 17 source sets. Recovered the ordered 5M sample index digest from the parent size and sampling seed. | Did not rebuild the full parent snapshot or repeat the large calibration draw. |
| Pretraining | Matched eight final checkpoint file digests and 128 epoch stream digests. A/B shared their input streams, as did C/H/S. Compared C/S target mass and recipient counts. | Did not recompute four paper-scale graphs, launch 16-epoch training or retest CUDA/NCCL. |
| Implementation | Ran all four cache types and a CPU optimization step for each arm on small inputs. Compared two-rank global loss and gradients against a single-process reference. | Local distributed checks do not measure multi-GPU throughput or guarantee bitwise agreement. |
| Features | Loaded the original C checkpoint. Compared h512 in the historical encoder, the release and an encoder-only export on identical CPU inputs. Matched the archived R initialization on Linux CPU. | The same R seed did **not** reproduce its checksum on Windows. The R guard intentionally rejects that mismatch. |
| Transfer | Matched the 11 prepared datasets, 33 full-data splits and all 150 learning-curve split triplets, including ordered training subsets. Exercised C LoRA, C Full and G on short runs; checked head initialization and trainable sets. | Checked selected low-budget classical fits on FreeSolv and BACE, not a retraining of every downstream model. |
| PCBA | Independently recomputed test PRC-AUC, AP and constant-output checks from all 51 archived prediction sets. | This is rescoring, not AP-based checkpoint selection. |
| Geometry | Recovered the 11,189-molecule pool, view and pair selections. Re-encoded C on CPU. Both illustrated top-three neighborhoods agreed with archived representations. | CPU and archived GPU vectors were close but not bitwise identical. |
| Probes | Verified decoded fingerprint matrices and checked representative frozen fits. | Floating-point differences were visible across platforms even with matched regularization choices. |
| Activity cliffs | Reconstructed 30 cohorts using archived overlap decisions, verified retained indices and pairs, recomputed 360 fingerprint ridge fits and checked the LoRA deltas for the 4,382 retained test pairs. | Did not repeat the complete 5M overlap scan. The three illustrated pairs are selected examples, not a population estimate. |
| Numerical exports | Cross-checked 561 transfer, 2,100 learning-curve and 2,160 cohort/subset seed values against experiment records, plus macro summaries and selected SI comparisons. | Entries are not independent runs. [Reference digests](../paper_checks/checksums.json) check external CSVs, not an independently authenticated workbook. |

## How to interpret differences

Run [the checks](../paper_checks/README.md) in stages. First verify source identities, retained molecules, labels and split indices. Then check the retrieval graph, training streams, checkpoint metadata and seed pairing. Compare floating-point outputs only after those checks pass. Never change a reference checksum to make a mismatch disappear.

FAISS proposal order, tied neighbors, random initialization, BLAS, GPU kernels and library builds can affect results. An exact input digest is necessary for claims of identical inputs, not sufficient for identical trained parameters. Report software and hardware, disclose new graphs or changed snapshots, and label new estimates separately. Downstream seed variation does not measure uncertainty across pretraining runs.
