# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Vendored from the Apache-2.0 Ultrabert reference distributed by the Vela model authors.
# See families/ultrabert/NOTICE for the exact revision and local modifications.

from collections.abc import Callable

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutput
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from transformers.cache_utils import Cache
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_rope_utils import dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import maybe_autocast
from .configuration_ultrabert import UltrabertConfig


class RotaryEmbedding(nn.Module):
    @deprecate_kwarg("device", version="5.18")
    def __init__(self, base: float, dim: int, device: torch.device | None = None):
        super().__init__()
        self.rope_type = "default"
        self.attention_scaling = 1
        self.base, self.dim = base, dim

        inv_freq = torch.arange(0, dim, 2, dtype=torch.int64)
        inv_freq = 1.0 / (base ** (inv_freq.to(device=device, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    @deprecate_kwarg("device", version="5.18")
    def compute_default_rope_parameters(
        config: UltrabertConfig, device=None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        """
        Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )

        attention_factor = 1.0  # Unused in this type of RoPE
        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = (
            self.inv_freq[None, :, None]
            .expand(position_ids.shape[0], -1, 1)
            .to(dtype=torch.float, device=x.device)
        )
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = (
            x.device.type
            if isinstance(x.device.type, str) and x.device.type != "mps"
            else "cpu"
        )
        # Disable any outside autocast context if any, to really force fp32
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query.dtype
    )
    attn_weights = nn.functional.dropout(
        attn_weights, p=dropout, training=module.training
    )
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class UltrabertAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: UltrabertConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = False

        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin
        )

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx
            )

        attention_interface: Callable = (
            blocked_attention
            if kwargs.pop("blocked", False)
            else ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class UltrabertRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        """
        UltrabertRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class UltrabertMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=config.mlp_bias
        )
        self.up_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=config.mlp_bias
        )
        self.down_proj = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=config.mlp_bias
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class UltrabertLayer(GradientCheckpointingLayer):
    def __init__(self, config: UltrabertConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = UltrabertAttention(config=config, layer_idx=layer_idx)

        self.mlp = UltrabertMLP(config)
        self.input_layernorm = UltrabertRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = UltrabertRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class UltrabertPreTrainedModel(PreTrainedModel):
    config: UltrabertConfig
    base_model_prefix = "ultrabert"
    supports_gradient_checkpointing = True
    _no_split_modules = ["UltrabertLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": UltrabertLayer,
        "attentions": UltrabertAttention,
    }
    config_class = UltrabertConfig

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, RotaryEmbedding):
            inv_freq = torch.arange(0, module.dim, 2, dtype=torch.int64)
            inv_freq = 1.0 / (
                module.base
                ** (
                    inv_freq.to(device=module.inv_freq.device, dtype=torch.float)
                    / module.dim
                )
            )
            module.inv_freq.copy_(inv_freq)


# Rows of this many tokens or more skip the dense [B, 1, L, L] masks on a GPU under SDPA (blocked_attention): one row of
# 3,072 tokens is still faster with them on MI300X and on an RTX 4070 Ti SUPER. The CPU always keeps them.
BLOCKED_FROM = 4096
BLOCK = 128


def blocked_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    **kwargs,
):
    """SDPA without the dense masks. ``attention_mask`` is the [B, L] padding mask. A global layer reads a [B, 1, 1, L] key mask
    (none without padding). A local layer attends in 128-query blocks over the keys within ``sliding_window`` of the block, the
    blocks folded into the batch axis, with the mask values of the dense path (0 and the dtype's minimum)."""
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    rows, heads, length, dim = query.shape
    valid = None if bool(attention_mask.all()) else attention_mask.bool()
    minimum = torch.finfo(query.dtype).min
    if sliding_window is None:
        mask = None if valid is None else torch.where(valid, 0.0, minimum).to(query.dtype)[:, None, None, :]
        out = nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=dropout, scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    w = sliding_window
    count = -(-length // BLOCK)
    tail, span = count * BLOCK - length, BLOCK + 2 * w

    def windows(x):
        x = nn.functional.pad(x, (0, 0, w, tail + w)).unfold(2, span, BLOCK)
        return x.permute(0, 2, 1, 4, 3).reshape(rows * count, heads, span, dim)

    blocks = torch.arange(count, device=query.device)[:, None, None] * BLOCK
    q_pos = blocks + torch.arange(BLOCK, device=query.device)[None, :, None]
    k_pos = blocks - w + torch.arange(span, device=query.device)[None, None, :]
    ok = ((q_pos - k_pos).abs() <= w) & (k_pos >= 0) & (k_pos < length)
    ok = ok[None].expand(rows, count, BLOCK, span)
    if valid is not None:
        ok = ok & nn.functional.pad(valid, (w, tail + w), value=False).unfold(1, span, BLOCK)[:, :, None, :]
    mask = torch.where(ok, 0.0, minimum).to(query.dtype).reshape(rows * count, 1, BLOCK, span)
    q = nn.functional.pad(query, (0, 0, 0, tail)).view(rows, heads, count, BLOCK, dim)
    q = q.transpose(1, 2).reshape(rows * count, heads, BLOCK, dim)
    out = nn.functional.scaled_dot_product_attention(q, windows(key), windows(value), attn_mask=mask, dropout_p=dropout, scale=scaling)
    out = out.view(rows, count, heads, BLOCK, dim).transpose(1, 2).reshape(rows, heads, count * BLOCK, dim)[:, :, :length]
    return out.transpose(1, 2).contiguous(), None


def create_local_attention_mask(
    seq_len: int,
    sliding_window: int | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    attention_mask = torch.ones(1, seq_len, seq_len, dtype=torch.bool, device=device)
    if sliding_window:
        attention_mask = attention_mask.tril(sliding_window).triu(-sliding_window)
    return attention_mask


@auto_docstring
class UltrabertModel(UltrabertPreTrainedModel):
    def __init__(self, config: UltrabertConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, self.padding_idx
        )

        self.layers = nn.ModuleList(
            [UltrabertLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = UltrabertRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = nn.ModuleDict()
        self.gradient_checkpointing = False
        for base in set(config.rope_theta):
            name = str(base).replace(".", "_")
            self.rotary_emb[name] = RotaryEmbedding(base, config.head_dim)

        # Initialize weights and apply final processing
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutput:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.size(1))
            position_ids = position_ids.to(inputs_embeds.device).unsqueeze(0)
        if (
            attention_mask is None
            and self.config._attn_implementation != "flash_attention_2"
        ):
            attention_mask = inputs_embeds.new_ones(inputs_embeds.shape[:2])
        varlen_kwargs = {
            k: kwargs[k]
            for k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
            if kwargs.get(k) is not None
        }

        blocked = (
            self.config._attn_implementation == "sdpa"
            and inputs_embeds.is_cuda
            and inputs_embeds.size(1) >= BLOCKED_FROM
        )
        if blocked:
            varlen_kwargs["blocked"] = True
        # Create attention masks for different local window sizes and store by window.
        attention_mask_dict = {}
        for local_window in list(set(self.config.attention_windows)) + [None]:
            if self.config._attn_implementation == "flash_attention_2" or blocked:
                # For FlashAttention 2, rely on the `sliding_window` keyword instead of
                # constructing masks manually.
                attention_mask_dict[local_window] = attention_mask
            else:
                window_mask = create_local_attention_mask(
                    seq_len=attention_mask.size(1),
                    sliding_window=local_window,
                    device=attention_mask.device,
                )
                window_mask = window_mask & attention_mask.bool().unsqueeze(1)
                attention_mask_dict[local_window] = (
                    torch.where(window_mask, 0.0, torch.finfo(inputs_embeds.dtype).min)
                    .to(inputs_embeds.dtype)
                    .unsqueeze(1)
                )

        # Create position embeddings to be shared across the decoder layers.
        hidden_states, position_embeddings = inputs_embeds, {}
        for base in set(self.config.rope_theta):
            rotary_emb = self.rotary_emb[str(base).replace(".", "_")]
            position_embeddings[base] = rotary_emb(hidden_states, position_ids)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            local_window = self.config.attention_windows[i]
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=attention_mask_dict[local_window],
                position_ids=position_ids,
                position_embeddings=position_embeddings[self.config.rope_theta[i]],
                sliding_window=(
                    local_window + 1
                    if local_window is not None
                    and self.config._attn_implementation == "flash_attention_2"
                    else local_window
                ),
                **varlen_kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)
