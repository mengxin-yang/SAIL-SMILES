from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa
from torch import nn


class LoRAMultiheadAttention(nn.MultiheadAttention):
    def __init__(
        self,
        base_attn: nn.MultiheadAttention,
        r: int,
        alpha: float,
    ):
        nn.Module.__init__(self)
        self.base_attn = base_attn
        self.embed_dim = base_attn.embed_dim
        self.kdim = base_attn.kdim
        self.vdim = base_attn.vdim
        self.num_heads = base_attn.num_heads
        self.dropout = base_attn.dropout
        self.batch_first = base_attn.batch_first
        self.head_dim = base_attn.head_dim
        self.add_zero_attn = base_attn.add_zero_attn
        self.bias_k = base_attn.bias_k
        self.bias_v = base_attn.bias_v
        self._qkv_same_embed_dim = (
            base_attn.kdim == base_attn.embed_dim and base_attn.vdim == base_attn.embed_dim
        )

        self.r = r
        self.scaling = alpha / r
        self.q_lora_a = nn.Linear(self.embed_dim, r, bias=False)
        self.q_lora_b = nn.Linear(r, self.embed_dim, bias=False)
        self.v_lora_a = nn.Linear(self.embed_dim, r, bias=False)
        self.v_lora_b = nn.Linear(r, self.embed_dim, bias=False)

        nn.init.kaiming_uniform_(self.q_lora_a.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q_lora_b.weight)
        nn.init.zeros_(self.v_lora_b.weight)

        for parameter in self.base_attn.parameters():
            parameter.requires_grad = False

    @property
    def in_proj_weight(self) -> torch.Tensor:
        # TransformerEncoder's evaluation fast path reads this instead of forward().
        q_weight, k_weight, v_weight = self.base_attn.in_proj_weight.chunk(3, dim=0)
        return torch.cat(
            (q_weight + self._q_delta_weight(), k_weight, v_weight + self._v_delta_weight()),
            dim=0,
        )

    @property
    def in_proj_bias(self) -> torch.Tensor | None:
        return self.base_attn.in_proj_bias

    @property
    def out_proj(self) -> nn.Linear:
        return self.base_attn.out_proj

    def _q_delta_weight(self) -> torch.Tensor:
        return (self.q_lora_b.weight @ self.q_lora_a.weight) * self.scaling

    def _v_delta_weight(self) -> torch.Tensor:
        return (self.v_lora_b.weight @ self.v_lora_a.weight) * self.scaling

    def merge_masks(
        self,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        query: torch.Tensor,
    ):
        return self.base_attn.merge_masks(attn_mask, key_padding_mask, query)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = True,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        is_batched = query.dim() == 3
        if self.batch_first and is_batched:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        embed_dim = self.embed_dim
        q_weight = self.base_attn.in_proj_weight[:embed_dim] + self._q_delta_weight()
        k_weight = self.base_attn.in_proj_weight[embed_dim : 2 * embed_dim]
        v_weight = self.base_attn.in_proj_weight[2 * embed_dim :] + self._v_delta_weight()

        attn_output, attn_weights = F.multi_head_attention_forward(
            query=query,
            key=key,
            value=value,
            embed_dim_to_check=self.embed_dim,
            num_heads=self.num_heads,
            in_proj_weight=None,
            in_proj_bias=self.base_attn.in_proj_bias,
            bias_k=self.base_attn.bias_k,
            bias_v=self.base_attn.bias_v,
            add_zero_attn=self.base_attn.add_zero_attn,
            dropout_p=self.base_attn.dropout,
            out_proj_weight=self.base_attn.out_proj.weight,
            out_proj_bias=self.base_attn.out_proj.bias,
            training=self.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
            use_separate_proj_weight=True,
            q_proj_weight=q_weight,
            k_proj_weight=k_weight,
            v_proj_weight=v_weight,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )

        if self.batch_first and is_batched:
            attn_output = attn_output.transpose(0, 1)
        return attn_output, attn_weights


def add_lora_to_attention_qv(
    model: nn.Module,
    r: int = 64,
    alpha: float = 16.0,
    num_lora_layers: int | None = None,
) -> int:
    layers = list(model.encoder.layers)
    if num_lora_layers is not None and num_lora_layers > 0:
        layers = layers[-num_lora_layers:]

    count = 0
    for layer in layers:
        layer.self_attn = LoRAMultiheadAttention(layer.self_attn, r=r, alpha=alpha)
        count += 1
    return count


def freeze_for_lora_finetuning(
    model: nn.Module,
    train_final_norm: bool = True,
) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False

    for module in model.modules():
        if isinstance(module, LoRAMultiheadAttention):
            for parameter in module.q_lora_a.parameters():
                parameter.requires_grad = True
            for parameter in module.q_lora_b.parameters():
                parameter.requires_grad = True
            for parameter in module.v_lora_a.parameters():
                parameter.requires_grad = True
            for parameter in module.v_lora_b.parameters():
                parameter.requires_grad = True

    if train_final_norm:
        for parameter in model.final_norm.parameters():
            parameter.requires_grad = True


def trainable_parameter_summary(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return trainable, total
