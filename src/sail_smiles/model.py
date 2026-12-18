from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def masked_mean_pooling(x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class SmilesTransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dim_feedforward: int,
        dropout: float,
        projection_dim: int,
        pad_token_id: int,
        activation_checkpointing: bool = False,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.max_len = max_len
        self.pad_token_id = pad_token_id
        self.activation_checkpointing = activation_checkpointing
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_len, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, projection_dim),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled = self.encode(input_ids, attention_mask)
        return self.projection(pooled)

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.size(1) > self.max_len:
            raise ValueError(f"Input length {input_ids.size(1)} exceeds max_len={self.max_len}.")

        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_token_id)

        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        padding_mask = ~attention_mask.bool()
        if self.activation_checkpointing and self.training and torch.is_grad_enabled() and x.size(1) >= 512:
            for layer in self.encoder.layers:
                x = checkpoint(layer, x, src_key_padding_mask=padding_mask, use_reentrant=False)
        else:
            x = self.encoder(x, src_key_padding_mask=padding_mask)
        x = self.final_norm(x)
        return masked_mean_pooling(x, attention_mask)
