"""Load a verified checkpoint, export encoder tensors locally, or extract pooled h512."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .data import Vocabulary, canonicalize_smiles, load_smirk_tokenizer, tokenize_smiles
from .files import atomic_json, reference, verify
from .indexed_corpus import sha256
from .model import SmilesTransformerEncoder
from .protocol import ARCH, ARMS, CORPUS_HASH, INITIAL_HASH
from .vocabulary import VOCAB_SHA256, tokens, vocabulary_bytes


def vocabulary():
    items = tokens()
    return Vocabulary({token: i for i, token in enumerate(items)}, items)


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode() + tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def get_encoder(arm, checkpoint=None, *, projection=False):
    """G uses the caller's downstream seed. R is the fixed, untrained control."""
    if arm not in (*ARMS, "G", "R"):
        raise ValueError("Unknown model")
    if (arm in ARMS) != (checkpoint is not None):
        raise ValueError("Supply a checkpoint for a pretrained arm only")
    if arm == "R":
        torch.manual_seed(42)
    vocab = vocabulary()
    model = SmilesTransformerEncoder(vocab_size=len(vocab), pad_token_id=vocab.pad_id, **ARCH)
    if arm == "R" and state_digest(model) != INITIAL_HASH:
        raise ValueError("Random control differs from the archived initialization")
    if checkpoint is None:
        return model
    path = Path(checkpoint)
    archived = reference("checkpoints.json")
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("format") == "SAIL-SMILES/h512+z128":
                expected = reference("release_weights.json").get(arm)
                if not expected or meta.get("arm") != arm or meta.get("source_sha256") != archived[arm]:
                    raise ValueError("Wrong released checkpoint")
                verify(path, expected)
                vocabulary_bytes()  # Check the locally reconstructed token order.
                if meta.get("vocab_sha256") != VOCAB_SHA256:
                    raise ValueError("Wrong release vocabulary")
                model.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, strict=True)
                if not projection:
                    model.projection = torch.nn.Identity()
                return model
            if projection:
                raise ValueError("z128 requires a complete pretraining checkpoint")
            if meta.get("arm") != arm or meta.get("format") != "SAIL-SMILES/h512":
                raise ValueError("Wrong exported encoder")
            source = meta.get("source_sha256", "")
            if len(source) != 64 or (source in archived.values() and source != archived[arm]):
                raise ValueError("Inconsistent source checkpoint")
            state = {k: f.get_tensor(k) for k in f.keys()}
        model.projection = torch.nn.Identity()
        model.load_state_dict(state, strict=True)
        if state_digest(model) != meta["encoder_sha256"]:
            raise ValueError("Inconsistent encoder digest")
        return model

    digest = sha256(path)
    if digest in archived.values() and digest != archived[arm]:
        raise ValueError("Original checkpoint belongs to a different arm")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    args = saved["args"]
    if digest != archived[arm] and (args.get("arm") != arm or args.get("smoke", True)):
        raise ValueError("Expected the archived checkpoint or a matching local paper run")
    if (
        saved.get("vocab") != vocab.to_dict()
        or saved["completed_epoch"] != 16
        or saved["global_step"] != 1_250_000
        or saved["initial_model_sha256"] != INITIAL_HASH
        or saved["dataset_signature"]["smiles_sha256"] != CORPUS_HASH
        or any(args[k] != v for k, v in ARCH.items())
    ):
        raise ValueError("Not a final 5M checkpoint")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model


def export_encoder(arm, source, destination):
    source, destination = Path(source), Path(destination)
    if source.suffix == ".safetensors" or arm not in ARMS:
        raise ValueError("Use a complete pretrained model")
    if (
        destination.suffix != ".safetensors"
        or destination.exists()
        or destination.with_suffix(".json").exists()
    ):
        raise ValueError("Choose an unused .safetensors output path")
    model = get_encoder(arm, source)
    model.projection = torch.nn.Identity()
    meta = {
        "format": "SAIL-SMILES/h512",
        "arm": arm,
        "source_sha256": sha256(source),
        "encoder_sha256": state_digest(model),
    }
    save_file(model.state_dict(), str(destination), metadata=meta)
    get_encoder(arm, destination)
    atomic_json(destination.with_suffix(".json"), {**meta, "file_sha256": sha256(destination)})


def tokenize(strings, canonical=True):
    vocab, smirk = vocabulary(), load_smirk_tokenizer()
    result = []
    for text in strings:
        tokens_ = tokenize_smiles(canonicalize_smiles(text) if canonical else text, "smirk", smirk=smirk)
        if (
            not tokens_
            or len(tokens_) > ARCH["max_len"]
            or any(x not in vocab.token_to_id for x in tokens_)
        ):
            raise ValueError("Empty, overlength or out-of-vocabulary sequence")
        result.append([vocab.token_to_id[t] for t in tokens_])
    return result


@torch.inference_mode()
def embed(model, sequences, device="cpu", projection=False):
    """Length-sort for batching, then restore input order without changing pooling."""
    model = model.eval().to(device)
    h = np.empty((len(sequences), 512), np.float32)
    z = np.empty((len(sequences), 128), np.float32) if projection else None
    order = sorted(range(len(sequences)), key=lambda i: (len(sequences[i]), i))
    for start in range(0, len(order), 32):
        indices = order[start : start + 32]
        length = max(len(sequences[i]) for i in indices)
        ids = torch.tensor(
            [sequences[i] + [0] * (length - len(sequences[i])) for i in indices], device=device
        )
        pooled = model.encode(ids, ids.ne(0))
        h[indices] = pooled.cpu().numpy()
        if projection:
            z[indices] = model.projection(pooled).cpu().numpy()
    if not np.isfinite(h).all() or (projection and not np.isfinite(z).all()):
        raise FloatingPointError("Nonfinite representations")
    return (h, z) if projection else h


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=(*ARMS, "R"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--smiles", nargs="+")
    p.add_argument("--output", type=Path)
    p.add_argument("--export", type=Path)
    args = p.parse_args()
    if args.export:
        if not args.checkpoint or args.smiles or args.output:
            p.error("Use --export with --checkpoint alone")
        export_encoder(args.arm, args.checkpoint, args.export)
        return
    if not args.smiles or not args.output or args.output.suffix != ".npy":
        p.error("Provide --smiles and --output features.npy")
    model = get_encoder(args.arm, args.checkpoint)
    h = embed(model, tokenize(args.smiles), args.device)
    with args.output.open("xb") as f:
        np.save(f, h, allow_pickle=False)
    print("Random control" if args.arm == "R" else args.arm, h.shape, h.dtype)


if __name__ == "__main__":
    main()
