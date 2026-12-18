"""Paper protocols. S3 maps treatment labels to interventions, not to separate trainers."""

import argparse
import os
from pathlib import Path

from .chemistry import SETTINGS

# (prior, neighbor-assisted sampling, target rule); identity arms use TT for monitoring only.
ARMS = {
    "A": ("TT", False, "identity"),
    "B": ("TT", False, "chemical"),
    "C": ("TT", True, "chemical"),
    "D": ("FM", True, "chemical"),
    "E": ("Morgan", True, "chemical"),
    "F": ("AP", True, "chemical"),
    "H": ("TT", True, "identity"),
    "S": ("TT", True, "shuffled"),
}
CUTOFFS = {"TT": 0.8278598795840175, "FM": 0.72, "Morgan": 0.6545454545454545, "AP": 0.9534542273939748}
SEEDS = (42, 43, 44)
SHUFFLE_SEED = 2026102401
CORPUS_HASH = "bc771b86b8231c1f94403b6da1a2d5eb4b7ca368a3cc9b4e499bfc4002c7778b"
INITIAL_HASH = "13b0714d55c7cca28882a7941519ff777f2e857530c5fbd4174970dfebe08276"
ARCH = dict(
    max_len=1024, d_model=512, n_heads=8, n_layers=8, dim_feedforward=2048, dropout=0.1, projection_dim=128
)


def pretraining_args(argv=None):
    parser = argparse.ArgumentParser(description="5M contrastive pretraining (Tables S3-S5).")
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--corpus", type=Path, required=True, help="Indexed 5M directory")
    parser.add_argument(
        "--cache", type=Path, required=True, help="Parent containing TT, FM, Morgan, AP directories"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", help="Trusted, local complete-epoch training state only")
    parser.add_argument(
        "--smoke", action="store_true", help="CPU/FP32 single-process test, one update, not a paper run"
    )
    parser.add_argument(
        "--allow-new-graph",
        action="store_true",
        help="Permit a recall-audited but nonidentical neighbor graph for a new run",
    )
    a = parser.parse_args(argv)
    prior, neighbors, target = ARMS[a.arm]
    meta = SETTINGS[prior]
    fp = meta["fingerprint"]
    world = 2 if a.arm == "F" and not a.smoke else 1
    if int(os.environ.get("WORLD_SIZE", "1")) != world:
        parser.error(f"Expected {world} process(es); use torchrun with two processes for F only.")
    if a.smoke and a.resume:
        parser.error("Do not resume a paper run in smoke mode")
    if a.allow_new_graph and (a.smoke or not neighbors):
        parser.error("--allow-new-graph is only meaningful for real, neighbor-assisted runs")
    return argparse.Namespace(
        allow_new_graph=a.allow_new_graph,
        arm=a.arm,
        smoke=a.smoke,
        indexed_corpus=str(a.corpus),
        training_cache=str(a.cache / prior),
        smirk_vocab_path=str(a.corpus / "smirk_vocab.txt"),
        tokenizer="smirk",
        dynamic_padding=True,
        strict_length=True,
        augmentation_attempts=8,
        view_mode="mixed",
        random_random_fraction=0.8,
        similarity_mode="fingerprint",
        fingerprint_type=fp["type"],
        fingerprint_radius=fp["radius"],
        fingerprint_bits=fp["bits"] or 0,
        similarity_metric=meta["similarity_metric"],
        soft_min_similarity=CUTOFFS[prior],
        sampling="neighbor" if neighbors else "random",
        loss_type="simson" if target == "identity" else "sail_gated",
        target_shuffle_seed=SHUFFLE_SEED if target == "shuffled" else None,
        tau=0.2,
        tau_s=0.2,
        beta=0.2,
        soft_top_k=5,
        batch_size=64,
        seed=42,
        lr=3e-5,
        weight_decay=1e-4,
        grad_clip=1.0,
        lr_schedule="warmup_cosine",
        warmup_steps=10_000,
        schedule_steps=1_250_000,
        end_lr_ratio=0.1,
        distributed=world == 2,
        activation_checkpointing=True,
        audit_batch_stream=True,
        stability_diagnostics=world == 1,
        diagnostic_checkpoint_steps=[],
        output_dir=str(a.output),
        checkpoint_name="model.pt",
        checkpoint_every=1,
        log_every=1000,
        max_steps=1 if a.smoke else 1_250_000,
        epochs=1 if a.smoke else 16,
        resume=a.resume,
        device="cpu" if a.smoke else "cuda",
        precision="float32" if a.smoke else "bfloat16",
        num_workers=0 if a.smoke else 4,
        **ARCH,
    )
