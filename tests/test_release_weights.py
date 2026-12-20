"""Offline loader checks. No pretrained weights are needed for the test suite."""

import pytest
from safetensors.torch import save_file
from torch import nn

from sail_smiles import encode
from sail_smiles.files import reference


def tiny_encoder(**_):
    model = nn.Module()
    model.encoder = nn.Linear(2, 2)
    model.projection = nn.Linear(2, 1)
    return model


def test_released_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(encode, "SmilesTransformerEncoder", tiny_encoder)
    model = tiny_encoder()
    path = tmp_path / "model.safetensors"
    meta = {
        "format": "SAIL-SMILES/h512+z128",
        "arm": "C",
        "source_sha256": reference("checkpoints.json")["C"],
        "vocab_sha256": encode.VOCAB_SHA256,
    }
    save_file(model.state_dict(), path, metadata=meta)
    digests = {"C": encode.sha256(path)}
    monkeypatch.setattr(
        encode, "reference", lambda name: digests if name == "release_weights.json" else reference(name)
    )

    full = encode.get_encoder("C", path, projection=True)
    assert encode.state_digest(full) == encode.state_digest(model)
    encoder = encode.get_encoder("C", path)
    assert isinstance(encoder.projection, nn.Identity)
    assert encode.state_digest(encoder.encoder) == encode.state_digest(model.encoder)
    with pytest.raises(ValueError, match="Wrong released checkpoint"):
        encode.get_encoder("A", path)

    state = model.state_dict()
    del state["projection.bias"]
    save_file(state, path, metadata=meta)
    with pytest.raises(ValueError, match="SHA-256"):
        encode.get_encoder("C", path)
    digests["C"] = encode.sha256(path)
    with pytest.raises(RuntimeError, match="Missing key"):
        encode.get_encoder("C", path)


def test_local_encoder_only_export(tmp_path, monkeypatch):
    monkeypatch.setattr(encode, "SmilesTransformerEncoder", tiny_encoder)
    model = tiny_encoder()
    model.projection = nn.Identity()
    path = tmp_path / "encoder.safetensors"
    meta = {
        "format": "SAIL-SMILES/h512",
        "arm": "C",
        "source_sha256": reference("checkpoints.json")["C"],
        "encoder_sha256": encode.state_digest(model),
    }
    save_file(model.state_dict(), path, metadata=meta)
    assert encode.state_digest(encode.get_encoder("C", path)) == meta["encoder_sha256"]
    with pytest.raises(ValueError, match="z128"):
        encode.get_encoder("C", path, projection=True)
