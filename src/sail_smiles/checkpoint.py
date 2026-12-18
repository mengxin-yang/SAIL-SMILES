from __future__ import annotations

import hashlib
import os
import platform
import random
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def capture_rng(loader, device: torch.device) -> dict:
    kind, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": (kind, keys.tolist(), position, has_gauss, cached),
        "torch_rng_state": torch.get_rng_state(),
        "loader_rng_state": loader.generator.get_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def restore_rng(checkpoint: dict, loader, device: torch.device) -> None:
    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    loader.generator.set_state(checkpoint["loader_rng_state"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])


def resume_contract(args, device: torch.device, root: Path) -> dict:
    # Paths are bound by content below, not by the machine's directory layout.
    ignored = {
        "resume",
        "epochs",
        "max_steps",
        "output_dir",
        "checkpoint_name",
        "log_every",
        "checkpoint_every",
        "csv",
        "neighbor_cache",
        "spe_codes_path",
        "smirk_vocab_path",
        "device",
        "indexed_corpus",
        "training_cache",
    }
    files = [
        name + ".py"
        for name in (
            "pretrain",
            "protocol",
            "checkpoint",
            "data",
            "model",
            "losses",
            "neighbors",
            "indexed_data",
            "indexed_corpus",
            "parallel",
            "stability",
            "chemistry",
        )
    ]
    assets = {}
    if args.indexed_corpus:
        assets["corpus_ready"] = file_sha256(Path(args.indexed_corpus) / "READY.json")
        assets["cache_ready"] = file_sha256(Path(args.training_cache) / "READY.json")
    if args.tokenizer == "smirk":
        assets["smirk_vocab"] = file_sha256(args.smirk_vocab_path)
    return {
        "training_args": {key: value for key, value in vars(args).items() if key not in ignored},
        "source_sha256": {name: file_sha256(root / name) for name in files},
        "assets_sha256": assets,
        "runtime": {
            "python": platform.python_version(),
            "packages": {
                name: version(name) for name in ("torch", "numpy", "rdkit", "smirk", "tokenizers", "scipy")
            },
            "device_type": device.type,
            "threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cuda_version": torch.version.cuda,
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if device.type == "cuda"
            else [],
        },
    }


def validate_resume(
    checkpoint: dict, contract: dict, signature: dict, vocab: dict, neighbor_metadata: dict | None
) -> int:
    if checkpoint.get("diagnostic_only"):
        raise ValueError("Mid-epoch diagnostic snapshot is not a resumable checkpoint")
    if checkpoint.get("resume_version") != 1:
        raise ValueError(
            "Checkpoint lacks complete resume state; legacy weights remain usable for finetuning"
        )
    history = checkpoint.get("history", [])
    if not history or not all(row.get("epoch_complete") for row in history):
        raise ValueError("Resume requires a complete-epoch checkpoint; use recovery/ or an epoch snapshot")
    if (
        checkpoint.get("completed_epoch") != history[-1]["epoch"]
        or checkpoint.get("global_step") != history[-1]["global_step"]
    ):
        raise ValueError("Checkpoint epoch/step metadata is inconsistent")
    for key, expected in (
        ("resume_contract", contract),
        ("dataset_signature", signature),
        ("vocab", vocab),
        ("neighbor_metadata", neighbor_metadata),
    ):
        if checkpoint.get(key) != expected:
            raise ValueError(
                f"Resume mismatch: {key}; use the original data, code, environment and training settings"
            )
    for key in (
        "model_state_dict",
        "optimizer_state_dict",
        "python_rng_state",
        "numpy_rng_state",
        "torch_rng_state",
        "loader_rng_state",
        "cuda_rng_state",
    ):
        if key not in checkpoint:
            raise ValueError(f"Checkpoint missing resume state: {key}")
    return checkpoint["completed_epoch"]
