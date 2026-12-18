from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import rdBase
from torch.utils.data import DataLoader


from . import parallel
from .checkpoint import (
    atomic_torch_save,
    capture_rng,
    restore_rng,
    resume_contract,
    validate_resume,
)
from .data import SmilesCollator, Vocabulary, load_smirk_tokenizer, move_batch_to_device
from .files import reference
from .indexed_data import IndexedCollator, IndexedContrastiveDataset
from .losses import (
    batch_fingerprint_similarity,
    gated_sail_loss,
    gated_similarity_loss,
    ntxent_loss,
    topk_neighbor_mask,
)
from .model import SmilesTransformerEncoder
from .neighbors import (
    NeighborBatchSampler,
    dataset_signature,
)
from .protocol import ARMS, CORPUS_HASH, INITIAL_HASH, pretraining_args
from .stability import geometry, gradient_norm, scheduled_lr

ROOT = Path(__file__).resolve().parent


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    rdBase.SeedRandomNumberGenerator(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**31)
    random.seed(seed)
    np.random.seed(seed)
    rdBase.SeedRandomNumberGenerator(seed)


def format_metrics(epoch: int, step: int, metrics: dict[str, float], lr: float) -> str:
    ordered = [
        f"epoch={epoch}",
        f"step={step}",
        f"loss={metrics.get('loss', 0.0):.4f}",
        f"instance_loss={metrics.get('instance_loss', 0.0):.4f}",
        f"pos_sim={metrics.get('pos_sim', 0.0):.4f}",
    ]
    if "soft_loss" in metrics:
        ordered.append(f"soft_loss={metrics['soft_loss']:.4f}")
    if "avg_fingerprint_similarity_offdiag" in metrics:
        ordered.append(f"avg_fp_sim_offdiag={metrics['avg_fingerprint_similarity_offdiag']:.4f}")
    if "avg_chem_offdiag" in metrics:
        ordered.append(f"avg_chem_offdiag={metrics['avg_chem_offdiag']:.4f}")
    if "avg_soft_neighbors" in metrics:
        ordered.append(f"soft_neighbors={metrics['avg_soft_neighbors']:.2f}")
    if "avg_selected_chem" in metrics:
        ordered.append(f"selected_chem={metrics['avg_selected_chem']:.4f}")
    if "random_random_view_fraction" in metrics:
        ordered.append(f"rr_view_frac={metrics['random_random_view_fraction']:.2f}")
    if "neighbor_coverage" in metrics:
        ordered.append(f"neighbor_coverage={metrics['neighbor_coverage']:.4f}")
    if "external_target_mass" in metrics:
        ordered.append(f"external_mass={metrics['external_target_mass']:.4f}")
    ordered.append(f"lr={lr:.2e}")
    return " ".join(ordered)


def main() -> None:
    args = pretraining_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / args.checkpoint_name
    recovery_path = checkpoint_path.parent / "recovery" / checkpoint_path.name
    metrics_path = checkpoint_path.with_suffix(".metrics.jsonl")
    vocab_path = checkpoint_path.with_suffix(".vocab.json")
    if checkpoint_path.exists() or metrics_path.exists() or vocab_path.exists() or recovery_path.exists():
        raise FileExistsError("Training outputs already exist; use a new output_dir or checkpoint_name")

    seed_everything(args.seed)
    device = resolve_device(args.device)
    device, rank, world = parallel.initialize(args.distributed, device)
    args.world_size = world
    if args.precision == "bfloat16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("BFloat16 is not supported on this GPU")

    def log(*values, **kwargs):
        if rank == 0:
            print(*values, **kwargs)

    dataset = IndexedContrastiveDataset(
        args.indexed_corpus,
        args.training_cache,
        require_neighbors=args.sampling == "neighbor",
        allow_smoke=args.smoke,
    )
    neighbor_metadata = None
    sampler = None
    if args.sampling == "neighbor":
        neighbors, neighbor_metadata = dataset.array("neighbors.npy"), dataset.metadata
        sampler = NeighborBatchSampler(neighbors, args.batch_size, args.seed)
    expected = dataset.metadata
    if args.smoke != bool(dataset.corpus.ready.get("smoke_only")):
        raise ValueError("Use --smoke only with the demonstration corpus")
    if not args.smoke and (
        len(dataset) != 5_000_000 or expected["signature"]["smiles_sha256"] != CORPUS_HASH
    ):
        raise ValueError("Paper run requires the exact ordered 5M sample")
    if not args.smoke:
        archived = reference("cache_hashes.json")[ARMS[args.arm][0]]
        for name, digest in archived.items():
            if expected["files"].get(name) == digest:
                continue
            if name == "neighbors.npy":
                if sampler is None:
                    continue
                if args.allow_new_graph:
                    log("Using a different neighbor graph: this is not an exact replay.")
                    continue
                raise ValueError("Graph differs from archive; --allow-new-graph starts a different run")
            raise ValueError(f"Fingerprint array differs from archive: {name}")
    if (
        expected["threshold"] != args.soft_min_similarity
        or expected["similarity_metric"] != args.similarity_metric
        or dataset.fingerprint_config["type"] != args.fingerprint_type
        or dataset.fingerprint_config["radius"] != args.fingerprint_radius
        or (dataset.fingerprint_config["bits"] or 0) != args.fingerprint_bits
    ):
        raise ValueError("Indexed cache fingerprint/metric/threshold differs from training settings")
    if (
        expected["smirk_vocab_sha256"]
        != hashlib.sha256(Path(args.smirk_vocab_path).read_bytes()).hexdigest()
    ):
        raise ValueError("Indexed cache vocabulary differs from training vocabulary")
    smirk = load_smirk_tokenizer()
    vocab = Vocabulary.load(args.smirk_vocab_path)
    collator = SmilesCollator(
        vocab=vocab,
        max_len=args.max_len,
        tokenizer=args.tokenizer,
        spe=None,
        smirk=smirk,
        view_mode=args.view_mode,
        random_random_fraction=args.random_random_fraction,
        dynamic_padding=args.dynamic_padding,
        strict_length=args.strict_length,
        augmentation_attempts=args.augmentation_attempts,
    )
    collator = IndexedCollator(collator, dataset)

    batching = (
        {"batch_sampler": sampler}
        if sampler is not None
        else {
            "batch_size": args.batch_size,
            "shuffle": True,
            "drop_last": False,
        }
    )
    loader = DataLoader(
        dataset,
        num_workers=args.num_workers,
        collate_fn=collator,
        generator=torch.Generator().manual_seed(args.seed),
        worker_init_fn=seed_worker,
        **batching,
    )

    seed_everything(args.seed)
    model = SmilesTransformerEncoder(
        vocab_size=len(vocab),
        max_len=args.max_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        projection_dim=args.projection_dim,
        pad_token_id=vocab.pad_id,
        activation_checkpointing=args.activation_checkpointing,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    initial_hash = hashlib.sha256()
    for key, value in model.state_dict().items():
        initial_hash.update(key.encode() + value.detach().cpu().numpy().tobytes())
    initial_model_sha256 = initial_hash.hexdigest()
    if not args.smoke and initial_model_sha256 != INITIAL_HASH:
        raise ValueError("Initial state differs from the paper; check the runtime and seed")
    log(f"initial_model_sha256={initial_model_sha256}", flush=True)
    signature = dataset_signature(dataset)
    contract = resume_contract(args, device, ROOT)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    log(
        f"molecules={len(dataset)} vocab_size={len(vocab)} "
        f"tokenization={args.tokenizer} view_mode={args.view_mode} "
        f"random_random_fraction={args.random_random_fraction} "
        f"fingerprint={args.fingerprint_type} similarity={args.similarity_metric} "
        f"similarity_mode={args.similarity_mode} "
        f"soft_top_k={args.soft_top_k} soft_min_similarity={args.soft_min_similarity} "
        f"loss_type={args.loss_type} sampling={args.sampling} beta={args.beta} device={device} "
        f"world_size={world} precision={args.precision} global_batch_size={args.batch_size} "
        f"parameters={sum(p.numel() for p in model.parameters())}",
        flush=True,
    )

    global_step = 0
    last_metrics: dict[str, float] = {}
    history = []
    completed_epoch = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        completed_epoch = validate_resume(saved, contract, signature, vocab.to_dict(), neighbor_metadata)
        if args.epochs <= completed_epoch or (
            args.max_steps is not None and args.max_steps <= saved["global_step"]
        ):
            raise ValueError(
                "Resume target epochs/max_steps must exceed the saved progress (totals, not additions)"
            )
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history = saved["history"]
        global_step = saved["global_step"]
        last_metrics = saved["last_metrics"]
        initial_model_sha256 = saved["initial_model_sha256"]
        states = saved.get("distributed_rng_states", [saved])
        if len(states) != world:
            raise ValueError("Resume world size changed")
        restore_rng(states[rank], loader, device)
        if rank == 0:
            with metrics_path.open("x", encoding="utf-8") as handle:
                for summary in history:
                    handle.write(json.dumps(summary) + "\n")
        del saved
        log(f"resumed_epoch={completed_epoch} global_step={global_step}", flush=True)

    training_model = parallel.wrap(model, args.precision, device, world)
    diagnostic_features = []
    measure_health = False

    def capture_features(module, inputs):
        if measure_health:
            diagnostic_features.append(inputs[0].detach())

    if args.stability_diagnostics:
        model.projection.register_forward_pre_hook(capture_features)
    if world > 1 and not args.resume and device.type == "cuda":
        torch.cuda.manual_seed(args.seed + rank)

    def checkpoint_payload():
        states = parallel.collect_rng(capture_rng(loader, device), world)
        return {
            "resume_version": 1,
            "completed_epoch": completed_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
            "vocab": vocab.to_dict(),
            "last_metrics": last_metrics,
            "history": history,
            "global_step": global_step,
            "dataset_signature": signature,
            "neighbor_metadata": neighbor_metadata,
            "initial_model_sha256": initial_model_sha256,
            "resume_contract": contract,
            **states[0],
            "distributed_rng_states": states,
        }

    def save_checkpoint(path):
        payload = checkpoint_payload()
        if rank == 0:
            atomic_torch_save(payload, path)

    for epoch in range(completed_epoch + 1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch - 1)
        model.train()
        epoch_start = time.perf_counter()
        seen = 0
        sums: dict[str, float] = {}
        selected_similarity_sum = selected_edges = 0.0
        stream_hash = hashlib.sha256()
        augmentation_totals = {}
        for step, batch in enumerate(loader, start=1):
            global_step += 1
            if args.lr_schedule == "warmup_cosine":
                lr = scheduled_lr(
                    global_step, args.lr, args.warmup_steps, args.schedule_steps, args.end_lr_ratio
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
            measure_health = args.stability_diagnostics and (
                step == 1 or step % args.log_every == 0 or step == len(loader)
            )
            diagnostic_features.clear()
            if args.audit_batch_stream or world > 1:
                stream_hash.update(np.asarray(batch["mol_ids"], dtype="<i8").tobytes())
                for key in ("input_ids_1", "input_ids_2"):
                    value = batch[key].numpy().astype("<i8", copy=False)
                    stream_hash.update(np.asarray(value.shape, dtype="<i8").tobytes() + value.tobytes())
            batch = move_batch_to_device(batch, device)
            z1, z2 = parallel.forward_global(training_model, batch, rank, world)

            if args.loss_type == "simson":
                loss, metrics = ntxent_loss(z1, z2, tau=args.tau)
            else:
                loss_function = gated_similarity_loss if "chemical_similarity" in batch else gated_sail_loss
                similarity_args = (
                    {} if "chemical_similarity" in batch else {"similarity_metric": args.similarity_metric}
                )
                loss, metrics = loss_function(
                    z1,
                    z2,
                    batch.get("chemical_similarity", batch["fingerprints"]),
                    tau=args.tau,
                    tau_s=args.tau_s,
                    beta=args.beta,
                    soft_top_k=args.soft_top_k,
                    soft_min_similarity=args.soft_min_similarity,
                    target_shuffle_seed=args.target_shuffle_seed,
                    target_shuffle_step=global_step,
                    **similarity_args,
                )

            metrics = dict(metrics)
            if "neighbor_coverage" not in metrics:
                with torch.no_grad():
                    similarity = batch.get("chemical_similarity")
                    if similarity is None:
                        similarity = batch_fingerprint_similarity(
                            batch["fingerprints"], args.similarity_metric
                        )
                    mask = topk_neighbor_mask(similarity, args.soft_top_k, args.soft_min_similarity)
                    metrics["neighbor_coverage"] = mask.any(dim=1).float().mean().item()
            metrics["random_random_view_fraction"] = batch["view_types"].count("random_random") / len(
                batch["view_types"]
            )

            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {global_step}")
            loss.backward()
            if measure_health:
                health = {
                    "step": global_step,
                    "epoch": epoch,
                    "mode": "train_before_update",
                    "loss": loss.item(),
                    "lr": optimizer.param_groups[0]["lr"],
                    "encoder": geometry(diagnostic_features[0]),
                    "projection": geometry(z1),
                    "first_layer_grad_norm": gradient_norm(model.encoder.layers[0].parameters()),
                    "embedding_grad_norm": gradient_norm(model.token_embedding.parameters()),
                    "batch_stream_prefix_sha256": stream_hash.hexdigest(),
                }
            if args.grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=args.grad_clip, error_if_nonfinite=True
                )
                if measure_health:
                    health["total_grad_norm_before_clip"] = grad_norm.item()
            optimizer.step()
            if measure_health:
                with (output_dir / "stability.metrics.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(health, allow_nan=False) + "\n")

            last_metrics = metrics
            count = len(batch["mol_ids"])
            seen += count
            for key, value in batch["augmentation_stats"].items():
                augmentation_totals[key] = augmentation_totals.get(key, 0) + value
            edge_count = metrics.get("avg_soft_neighbors", 0.0) * count
            selected_edges += edge_count
            selected_similarity_sum += metrics.get("avg_selected_chem", 0.0) * edge_count
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + value * count
            if step == 1 or step % args.log_every == 0 or step == len(loader):
                log(
                    format_metrics(epoch, global_step, metrics, optimizer.param_groups[0]["lr"]), flush=True
                )
            if global_step in args.diagnostic_checkpoint_steps:
                payload = checkpoint_payload()
                payload.update(
                    diagnostic_only=True,
                    mid_epoch_resume_supported=False,
                    current_epoch=epoch,
                    batch_stream_prefix_sha256=stream_hash.hexdigest(),
                )
                atomic_torch_save(
                    payload, output_dir / "diagnostic_checkpoints" / f"step_{global_step:07d}.pt"
                )
            if args.max_steps is not None and global_step >= args.max_steps and step < len(loader):
                break
        summary = {
            "epoch": epoch,
            "global_step": global_step,
            "molecules_processed": seen,
            "epoch_complete": seen == len(dataset),
            "molecules_per_second": seen / (time.perf_counter() - epoch_start),
            **{key: value / seen for key, value in sums.items()},
            **augmentation_totals,
        }
        if "avg_selected_chem" in summary:
            summary["avg_selected_chem"] = (
                selected_similarity_sum / selected_edges if selected_edges else 0.0
            )
        if sampler is not None:
            summary["scheduled_pairs"] = sum(sampler.last_pair_quotas)
        if args.audit_batch_stream or world > 1:
            summary["batch_stream_sha256"] = stream_hash.hexdigest()
            parallel.verify_stream(summary["batch_stream_sha256"], world)
        if device.type == "cuda":
            summary["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
        history.append(summary)
        if rank == 0:
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary) + "\n")
        log(json.dumps(summary), flush=True)
        if summary["epoch_complete"]:
            completed_epoch = epoch
            if not args.smoke:
                save_checkpoint(recovery_path)
        if (
            args.checkpoint_every
            and epoch % args.checkpoint_every == 0
            and epoch < args.epochs
            and summary["epoch_complete"]
        ):
            stage_path = checkpoint_path.with_name(f"{checkpoint_path.stem}.epoch_{epoch:03d}.pt")
            if stage_path.exists():
                raise FileExistsError(f"Checkpoint already exists: {stage_path}")
            save_checkpoint(stage_path)
            log(f"saved_checkpoint={stage_path}", flush=True)
        if args.max_steps is not None and global_step >= args.max_steps:
            break

    if rank == 0:
        vocab.save(vocab_path)

    if not args.smoke:
        save_checkpoint(checkpoint_path)
        log(f"saved_checkpoint={checkpoint_path}")
    log(f"saved_vocab={vocab_path}")
    parallel.finish(world)


if __name__ == "__main__":
    main()
