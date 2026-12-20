# Training and feature extraction

[Home](../README.md) · [Inputs](data.md) · [All experiments](reproduction.md) · [Validation](validation.md)

Commands assume a checkout with the research dependencies. The examples below use the paths from [data preparation](data.md). Run in fresh output directories; keep inputs and irreplaceable artifacts outside the repository. The examples define individual jobs, not a cluster scheduler.

## Chemical similarity and retrieval

Use one cache per prior, not one per checkpoint. `--output` names the parent directory. Generation requires the indexed ordered 5M set. The four cache names are case sensitive.

```bash
for prior in TT FM Morgan AP; do
  python -m sail_smiles.cache --arm "$prior" --corpus data/corpus/5m --output data/cache --workers 16
done
```

| Prior | Definition | Similarity | Arms |
|---|---|---|---|
| TT | Topological torsion, 2,048 bits, count simulation | Kulczynski | A, B, C, H, S |
| FM | Feature Morgan, radius 2, sparse presence | Tanimoto | D |
| Morgan | Morgan, radius 2, sparse presence | Tanimoto | E |
| AP | Atom pairs, sparse counts, 2D distances 1-30 | Cosine | F |

All four [pretraining priors](../src/sail_smiles/chemistry.py) are achiral. Approximate retrieval is a proposal mechanism. The [builder](../src/sail_smiles/cache.py) reranks by the specified similarity, keeps at most 16 threshold-qualified neighbors and audits tie-aware recall against exhaustive query scans. TT combines a global Hamming shortlist with bit-count strata. Other priors use sparse features with a signed projection for candidate generation. Read `data/cache/<prior>/retrieval_audit.json` and `READY.json`, including `matches_archived_graph`. A passing recall check is **not** proof of the same graph.

[A cached neighbor](../src/sail_smiles/resources/cache_hashes.json) is not necessarily a training target. The [sampler](../src/sail_smiles/neighbors.py) schedules disjoint pairs, up to 16 per batch of 64, fills remaining slots and visits each molecule once per epoch. The [collator](../src/sail_smiles/indexed_data.py) recomputes all in-batch similarities from the fingerprint arrays. A/B use random batching, C/D/E/F/H/S use their respective graphs. TT in A and H monitors availability; it does not soften their targets.

## Views and targets

- [SMIRK](../src/sail_smiles/data.py): 159 vocabulary entries, maximum 1,024 tokens, dynamic padding. Each molecule supplies two views. The mixed rule selects two randomized SMILES with probability 0.8, otherwise canonical plus randomized. Randomized views have an eight-attempt limit and a validated canonical fallback.
- The [encoder](../src/sail_smiles/model.py) uses eight post-LN Transformer blocks, width 512, eight heads, FFN width 2,048, GELU, dropout 0.1 and learned positions. Final layer normalization and masked mean pooling give **h512**. The 512-256-128 projection gives **z128**.
- [Eqs. 1-6](../src/sail_smiles/losses.py): for each anchor retain up to five nonself molecules at or above the prior-specific cutoff. Ties at the boundary follow `torch.topk`. With an empty set, place unit mass on the second view of the same molecule. Otherwise keep 0.8 on that view and distribute 0.2 over eligible molecules by softmax of similarity divided by 0.2. Split each share equally over its two views. Each prediction is a softmax over **127** other views at temperature 0.2. Use one cross-entropy against the detached targets.
- S permutes each anchor's off-diagonal molecular weights **including zeros**, independently by row, with a CPU generator seeded by `2026102401 + global_step` (one-based). Both views share the permutation. The identity mass, eligibility and row multiset are preserved, not necessarily the recipients. One should not interpret this as random batching.

## Pretrain

Use the [frozen arm definitions](../src/sail_smiles/protocol.py). The following runs all arms serially except for the two ranks of F. Do not run these commands as a smoke test.

```bash
for arm in A B C D E H S; do
  python -m sail_smiles.pretrain "$arm" --corpus data/corpus/5m --cache data/cache \
    --output "runs/pretrain/$arm"
done
torchrun --standalone --nproc-per-node=2 -m sail_smiles.pretrain F \
  --corpus data/corpus/5m --cache data/cache --output runs/pretrain/F
python paper_checks/streams.py runs/pretrain
```

Seed 42, 16 epochs of 78,125 global updates, final step 1,250,000. AdamW, weight decay 0.0001, gradient norm limit 1. Warm up for 10,000 steps to 0.00003 then decay by cosine to 0.000003. Forward computations use BF16 autocast; contrastive arithmetic uses FP32. [F splits the encoder work](../src/sail_smiles/parallel.py) with differentiable gathering, not eight or two independent negative pools. The global batch stays 64.

Outputs under each arm include `model.metrics.jsonl`, `model.vocab.json`, complete-epoch states and `model.pt`. Use the **last** epoch, not an intermediate checkpoint. To continue a local interrupted run, pass `--resume runs/pretrain/C/recovery/model.pt` to the same invocation with **a new output path**. [Resume checks](../src/sail_smiles/checkpoint.py) bind training settings, input manifests, source files, runtime and random states. Mid-epoch and unrelated legacy snapshots are not resumable.

The default requires archived fingerprint bytes and, for assisted batches, an identical graph. If a freshly built approximate graph differs, `--allow-new-graph` explicitly opts into a **different experiment**, still subject to retrieval quality checks. Do not assert historical batch identity for that run. For an original log audit, pass `--original` to `streams.py`. Stochastic training on a different stack is not guaranteed to produce identical weights.

## Released weights

Download [A, C, H or S from the release assets](https://github.com/mengxin-yang/SAIL-SMILES/releases/tag/v1.0.0) and use the [pinned checkout and CPU example](../README.md#pretrained-models), not the original tag archive. For a downstream run, replace `runs/pretrain/C/model.pt` below with the path to `SAIL-SMILES-C.safetensors`. For another released model, change **both** the arm and the file. Inference does not require a fingerprint cache.

- **Input.** By default, [tokenize](../src/sail_smiles/encode.py) canonicalizes isomeric SMILES with RDKit and uses SMIRK 0.2.0 from the installed package. The [159-token vocabulary](../src/sail_smiles/vocabulary.py) is reconstructed locally and verified by SHA-256. `[PAD]` has ID 0. There are no added start or end tokens. Invalid, unencodable and overlength strings are rejected, not truncated. See [data preparation](data.md) for corpus-specific filters.
- **Model.** The [architecture](../src/sail_smiles/protocol.py) uses learned token and position embeddings (1,024 positions) and eight post-norm blocks with width 512, eight heads, a 2,048-unit GELU feed-forward layer and dropout 0.1. After the final LayerNorm, nonpadding tokens are mean-pooled to **h512** (25,825,792 encoder parameters). The **z128** projector is Linear(512,256), GELU, dropout 0.1 and Linear(256,128) (164,224 parameters).
- **Contents.** Each file preserves all 104 parameter tensors in FP32, with the original keys. The [file hashes](../src/sail_smiles/resources/release_weights.json) identify these exports, not the original training files. No optimizer, scheduler or downstream prediction head is included. These files are not resumable training states.

With the research extra, initialize a new one-task predictor in each mode from the same encoder. Re-seed before each call for matching initial prediction heads. The projection is discarded. Supply your task count instead of `1` for a multitask model.

```python
from sail_smiles.finetune import adapt_model, seed_everything

for mode in ("lora", "full"):
    seed_everything(42)
    predictor, layers = adapt_model("C", mode, "SAIL-SMILES-C.safetensors", tasks=1)
    print(mode, layers)  # lora 8; full 0
```

## Local checkpoints

[SHA-256 values](../src/sail_smiles/resources/checkpoints.json) refer to the original training files, not to a re-serialization. Only load trusted checkpoints. The loader checks arm identity, vocabulary, architecture, initialization, corpus signature and completed budget. A matching final run generated by this code can be used even if its file digest differs. Record the new digest and provenance separately. The original training files are not distributed.

```bash
python -m sail_smiles.encode C --checkpoint runs/pretrain/C/model.pt --export C.safetensors
python -m sail_smiles.encode C --checkpoint C.safetensors --smiles CCO OCC --output pooled.npy
```

The [local exporter](../src/sail_smiles/encode.py) produces an **encoder-only** file from a trusted training checkpoint. It strips the projector and optimizer, verifies the encoder tensors and writes `C.json` with the parent file, encoder-content and export digests. Retain both files locally. The output array is FP32 in input order. Canonicalization is on by default, so equivalent input SMILES need not yield distinct features. For z128 use a released combined file or a complete pretraining checkpoint.

## Supervised adaptation

For example, run two adaptations of C and the shared supervised baseline on a single matched split:

```bash
for mode in lora full; do
  python -m sail_smiles.finetune C FreeSolv --mode "$mode" --seed 42 \
    --checkpoint runs/pretrain/C/model.pt --data data/transfer --output runs/transfer
done
python -m sail_smiles.finetune G FreeSolv --mode full --seed 42 \
  --data data/transfer --output runs/transfer
```

[Fine-tuning](../src/sail_smiles/finetune.py) uses a single stored canonical representation per molecule, without view averaging. The projection does not enter supervised prediction. The head is Linear(512,256), GELU, dropout 0.1, Linear(256,T). All methods use FP32, batch 32, AdamW, constant learning rates 0.0001 for the trainable encoder components and 0.001 for the head, weight decay 0.0001 and gradient clipping at 1. Maximum 100 epochs; only a strict improvement on the primary **validation** metric replaces the best state. Stop after 20 unimproved epochs and evaluate that state on test.

- [LoRA](../src/sail_smiles/lora.py): rank 64, alpha 16, all eight Q/V blocks, no additional adapter dropout. Train 1,048,576 adapter weights, the 1,024 final LayerNorm parameters and the head.
- Full: train the whole encoder and head. An unused temporary copy consumes the same initialization draws as adapter construction, preserving the paired head initialization without installing adapters in the full model.
- G: randomly initialize and train the whole network except the unused projector. No checkpoint is allowed. R is an independent, fixed random feature control, not G.

Regression uses masked squared error on standardized targets, with training-only means and population SDs (SD at most 1e-12 becomes 1). Evaluate RMSE in original units or average the per-task MAE divided by the training SD for QM8/QM9. Classification uses masked binary cross-entropy with logits. Missing labels are not negative examples. For macroaveraging, a task must have both classes in all three full partitions for that seed. Test labels determine evaluability only, never checkpoint selection. PCBA uses trapezoidal PRC-AUC; AP is a separate sensitivity analysis at the same checkpoint.

Under `runs/transfer/<dataset>/<percent>/<arm>-<mode>/<seed>/`, inspect `config.json`, `seed_<seed>.metrics.jsonl`, `seed_<seed>.pt`, `seed_<seed>.predictions.npz` and `result.json`. The path for G is `G-full` and its result is labeled scratch. See the [experiment grids](reproduction.md) before expanding to additional runs.
