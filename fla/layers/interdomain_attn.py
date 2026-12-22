# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.layers.utils import get_layer_cache, index_first_axis, repad_hidden_states, update_layer_cache
from fla.modules import ShortConvolution
from fla.ops.interdomain_attn import (
    chunk_interdomain_attn,
    fused_recurrent_interdomain_attn,
    naive_chunk_interdomain_attn,
    naive_recurrent_interdomain_attn,
)
from fla.ops.interdomain_attn.utils import check_state_overlap, validate_cu_seqlens, validate_initial_state
from fla.ops.utils.index import prepare_position_ids

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


def _apply_interleaved_rope_fp32(
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_theta: float = 10000.0,
) -> torch.Tensor:
    """Apply interleaved complex-pair RoPE in FP32 with on-demand positions."""
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"Interleaved RoPE requires an even head dimension, got {head_dim}.")
    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim))
    angles = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq  # [..., half]
    cos = torch.cos(angles).unsqueeze(-2)  # [..., 1, half]
    sin = torch.sin(angles).unsqueeze(-2)

    x_f = x.float().reshape(*x.shape[:-1], half, 2)
    x_r = x_f[..., 0]
    x_i = x_f[..., 1]
    out_r = x_r * cos - x_i * sin
    out_i = x_r * sin + x_i * cos
    return torch.stack((out_r, out_i), dim=-1).reshape_as(x).to(x.dtype)


def _apply_short_conv_cpu(
    conv: ShortConvolution,
    x: torch.Tensor,
    cache: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure-PyTorch depthwise causal conv matching ShortConvolution `[N, D, W]` cache semantics on CPU."""
    B, T, D = x.shape
    W = conv.kernel_size[0]
    weight = conv.weight  # [D, 1, W]
    bias = conv.bias

    def _conv_segment(seg: torch.Tensor, seg_cache: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        # seg: [Bs, Ts, D], seg_cache: [Bs, D, W] where slot 0 is unused and slots 1..W-1 hold prior W-1 inputs.
        Bs, Ts, _ = seg.shape
        x_bdt = seg.transpose(1, 2)  # [Bs, D, Ts]
        if W > 1:
            if seg_cache is None:
                prefix = x_bdt.new_zeros((Bs, D, W - 1))
            else:
                prefix = seg_cache[..., 1:]
            padded = torch.cat((prefix, x_bdt), dim=-1)  # [Bs, D, Ts + W - 1]
        else:
            padded = x_bdt

        y_bdt = F.conv1d(padded, weight, bias=bias, groups=D)
        if conv.activation in ('silu', 'swish'):
            y_bdt = F.silu(y_bdt)
        y = y_bdt.transpose(1, 2).contiguous()

        if not output_final_state:
            return y, None

        # match ShortConvolution: trailing W inputs, zero-padded on the left if fewer than W tokens exist.
        if Ts >= W:
            new_cache = x_bdt[..., -W:].contiguous()
        else:
            if seg_cache is None:
                history = x_bdt.new_zeros((Bs, D, W))
            else:
                history = seg_cache
            new_cache = torch.cat((history[..., Ts:], x_bdt), dim=-1).contiguous()
        return y, new_cache

    if cu_seqlens is None:
        return _conv_segment(x, cache)

    bounds = cu_seqlens.detach().cpu().tolist()
    outs: list[torch.Tensor] = []
    caches: list[torch.Tensor] = []
    for i, (bos, eos) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        seg_cache = None if cache is None else cache[i:i + 1]
        y_i, c_i = _conv_segment(x[:, bos:eos], seg_cache)
        outs.append(y_i)
        if output_final_state:
            caches.append(c_i)
    y_all = torch.cat(outs, dim=1)
    c_all = torch.cat(caches, dim=0) if output_final_state else None
    return y_all, c_all


class InterdomainAttention(nn.Module):
    """Interdomain Attention with complex diagonal key and value memories.

    See `Interdomain Attention <https://arxiv.org/abs/2605.24330>`_, section 3.2.
    A 2-D `attention_mask` uses 1 for valid tokens and 0 for padding.
    Each prompt row needs at least one valid token. With a populated cache, pass one token and a full-length mask.
    Only the last mask bit controls whether a row advances. Unmasked continuations can span multiple tokens.
    The cache stores valid token counts in `row_lens` alongside the recurrent pair and Q/K convolution histories.
    Packed inputs accept `cu_seqlens` and an optional matching CPU copy `cu_seqlens_cpu` without caching.
    ShortConvolution can still synchronize when every packed sequence has length one.

    Args:
        hidden_size (int, Optional):
            Model hidden dimension. Default: 1024.
        num_heads (int, Optional):
            Number of query heads. Default: 16.
        num_kv_heads (int, Optional):
            Number of KV heads for GQA (`num_heads % num_kv_heads == 0`). Default: `None` (equals `num_heads`).
        head_dim (int, Optional):
            Even per-head dimension for interleaved RoPE. Default: `None` uses `hidden_size // num_heads`.
        d_state (int, Optional):
            Number of complex S4D modes `M`. Default: 64.
        mode (str, Optional):
            Default inference operator mode: `chunk` or `fused_recurrent`. Training always uses `chunk`.
            Default: `chunk`.
        use_short_conv (bool, Optional):
            Apply biased depthwise convolutions before SiLU on Q and K. Default: `True`.
        conv_size (int, Optional):
            Kernel width `W` for the causal Q/K short convolutions. Default: 4.
        rope_theta (float, Optional):
            Base frequency for FP32 interleaved RoPE. Default: 10000.0.
        norm_eps (float, Optional):
            Epsilon for pre-SSM K/V RMSNorm. Default: 1e-5.
        layer_idx (int, Optional):
            Layer index used to index into `past_key_values`. Default: `None`.
    """

    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int | None = None,
        head_dim: int | None = None,
        d_state: int = 64,
        mode: str = 'chunk',
        use_short_conv: bool = True,
        conv_size: int = 4,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-5,
        layer_idx: int | None = None,
    ) -> None:
        super().__init__()

        if hidden_size <= 0:
            raise ValueError(f"`hidden_size` must be positive, got {hidden_size}.")
        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be positive, got {num_heads}.")
        resolved_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        if resolved_kv_heads <= 0:
            raise ValueError(f"`num_kv_heads` must be positive, got {resolved_kv_heads}.")
        if num_heads % resolved_kv_heads != 0:
            raise ValueError(f"`num_heads` ({num_heads}) must be divisible by `num_kv_heads` ({resolved_kv_heads}).")

        if head_dim is None:
            if hidden_size % num_heads != 0:
                raise ValueError(
                    f"`hidden_size` ({hidden_size}) must be divisible by `num_heads` ({num_heads}) "
                    "when `head_dim` is None.",
                )
            head_dim = hidden_size // num_heads
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"`head_dim` must be a positive even integer for interleaved RoPE, got {head_dim}.")
        if d_state <= 0:
            raise ValueError(f"`d_state` must be positive, got {d_state}.")
        if mode not in ('chunk', 'fused_recurrent'):
            raise ValueError(f"Unsupported mode `{mode}`; expected 'chunk' or 'fused_recurrent'.")
        if conv_size <= 0:
            raise ValueError(f"`conv_size` must be positive, got {conv_size}.")
        if not math.isfinite(rope_theta) or rope_theta <= 0:
            raise ValueError(f"`rope_theta` must be finite and positive, got {rope_theta}.")
        if not math.isfinite(norm_eps) or norm_eps <= 0:
            raise ValueError(f"`norm_eps` must be finite and positive, got {norm_eps}.")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = resolved_kv_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = head_dim
        self.d_state = d_state
        self.mode = mode
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.rope_theta = rope_theta
        self.norm_eps = norm_eps
        self.layer_idx = layer_idx

        self.key_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.key_dim, self.hidden_size, bias=False)

        if self.use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=self.conv_size,
                bias=True,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.kv_dim,
                kernel_size=self.conv_size,
                bias=True,
                activation='silu',
            )

        # shared-across-heads RMSNorm weights with per-KV-head biases
        self.k_norm_weight = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_bias = nn.Parameter(torch.zeros(self.num_kv_heads, self.head_dim))
        self.v_norm_weight = nn.Parameter(torch.ones(self.head_dim))
        self.v_norm_bias = nn.Parameter(torch.zeros(self.num_kv_heads, self.head_dim))

        # S4D-Inv parameters in FP32 with paper log-uniform dt in [0.001, 0.1]
        dt_min, dt_max = 0.001, 0.1
        log_dt = torch.rand(self.num_kv_heads, dtype=torch.float32) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)
        self.log_dt._no_weight_decay = True

        self.log_A_real = nn.Parameter(torch.full((self.num_kv_heads, self.d_state), math.log(0.5), dtype=torch.float32))
        self.log_A_real._no_weight_decay = True

        spectrum = (
            self.d_state / math.pi * (self.d_state / (2 * torch.arange(self.d_state, dtype=torch.float32) + 1) - 1)
        )
        self.A_imag = nn.Parameter(spectrum.unsqueeze(0).expand(self.num_kv_heads, -1).clone())
        self.A_imag._no_weight_decay = True

        self.C = nn.Parameter(torch.view_as_real(torch.randn(self.num_heads, self.d_state, self.d_state, dtype=torch.cfloat)))

    def _discretize_s4d(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute FP32 ZOH `log_decay` [Hkv, M, 2] and column-folded `readout` [H, M, M, 2]."""
        dt = torch.exp(self.log_dt.float())[:, None]
        a_r = -torch.exp(self.log_A_real.float())
        a_i = self.A_imag.float()

        ell_r = dt * a_r
        ell_i = dt * a_i
        log_decay = torch.stack((ell_r, ell_i), dim=-1)

        mag = torch.exp(ell_r)
        u = mag * torch.cos(ell_i) - 1.0
        v = mag * torch.sin(ell_i)
        a_sq = a_r * a_r + a_i * a_i
        # expand dt * (exp(z) - 1) / z near zero to preserve both the response and its derivative
        small = ell_r.square() + ell_i.square() < 1e-6
        denom = a_sq.masked_fill(small, 1.0)
        series_r = dt * (1 + ell_r / 2 + (ell_r.square() - ell_i.square()) / 6)
        series_i = dt * (ell_i / 2 + ell_r * ell_i / 3)
        b_bar_r = torch.where(small, series_r, (u * a_r + v * a_i) / denom)
        b_bar_i = torch.where(small, series_i, (v * a_r - u * a_i) / denom)

        if self.num_kv_groups > 1:
            b_r = b_bar_r.repeat_interleave(self.num_kv_groups, dim=0)
            b_i = b_bar_i.repeat_interleave(self.num_kv_groups, dim=0)
        else:
            b_r, b_i = b_bar_r, b_bar_i

        c_r = self.C[..., 0].float()
        c_i = self.C[..., 1].float()
        ct_r = c_r * b_r[:, None, :] - c_i * b_i[:, None, :]
        ct_i = c_r * b_i[:, None, :] + c_i * b_r[:, None, :]
        readout = torch.stack((ct_r, ct_i), dim=-1)
        return log_decay, readout

    def _pre_ssm_norm(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        x_norm = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.norm_eps)
        return x_norm.to(x.dtype) * weight + bias

    def _validate_cache(self, state: dict, batch_size: int, q: torch.Tensor):
        """Check all histories before either convolution can update its cache."""
        recurrent = state.get('recurrent_state')
        if recurrent is None:
            raise ValueError("Missing recurrent state in cache.")
        validate_initial_state(
            initial_state=recurrent,
            num_seqs=batch_size,
            num_kv_heads=self.num_kv_heads,
            K=self.head_dim,
            V=self.head_dim,
            M=self.d_state,
            device=q.device,
            require_contiguous=True,
        )
        check_state_overlap(recurrent)
        lens = state.get('row_lens')
        if lens is not None:
            if not isinstance(lens, torch.Tensor) or lens.shape != (batch_size,) or lens.device != q.device:
                raise ValueError("Expected one cached row length per batch element on the input device.")
            if lens.dtype != torch.long:
                raise ValueError("Cached row lengths must have dtype int64.")
        if self.use_short_conv:
            conv = state.get('conv_state')
            if not isinstance(conv, tuple) or len(conv) != 2:
                raise ValueError("Expected both Q and K convolution histories.")
            for history, dim in zip(conv, (self.key_dim, self.kv_dim), strict=True):
                if not isinstance(history, torch.Tensor) or history.shape != (batch_size, dim, self.conv_size):
                    raise ValueError(f"Expected convolution history of shape {(batch_size, dim, self.conv_size)}.")
                if history.device != q.device or history.dtype != q.dtype or not history.is_contiguous():
                    raise ValueError("Convolution history must be contiguous and match the projected input device and dtype.")
            check_state_overlap(conv, *recurrent)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        if kwargs.get('padding_mask') is not None:
            raise ValueError("`padding_mask` is not supported; pass a 2-D `attention_mask` or `cu_seqlens` instead.")

        cu_seqlens = kwargs.get('cu_seqlens')
        cu_seqlens_cpu = kwargs.get('cu_seqlens_cpu')

        use_cache = bool(use_cache)
        batch_size, q_len, _ = hidden_states.shape
        last_state = get_layer_cache(self, past_key_values)
        seqlen_offset = past_key_values.get_seq_length(self.layer_idx) if past_key_values is not None else 0
        device = hidden_states.device
        if cu_seqlens is None and cu_seqlens_cpu is not None:
            raise ValueError("`cu_seqlens_cpu` requires `cu_seqlens`.")
        if cu_seqlens is not None and (use_cache or past_key_values is not None):
            raise ValueError("`cu_seqlens` is not supported with caching.")

        active = indices = row_lens = None
        if attention_mask is not None:
            if cu_seqlens is not None:
                raise ValueError("`attention_mask` and `cu_seqlens` cannot be provided simultaneously.")
            if attention_mask.ndim != 2 or attention_mask.is_complex():
                raise ValueError("Expected a 2-D 0/1 padding mask.")
            if attention_mask.device != device or attention_mask.shape[0] != batch_size:
                raise ValueError("`attention_mask` must match the input device and batch size.")
            if attention_mask.shape[1] != seqlen_offset + q_len:
                raise ValueError(f"Expected `attention_mask` length {seqlen_offset + q_len}.")
            if last_state is not None:
                if q_len > 1:
                    raise ValueError("Cached masked continuation with q_len > 1 is unsupported.")
                active = attention_mask[:, -1].bool()
            else:
                # nonzero has a dynamic output size, so padded prefill can synchronize
                valid = attention_mask.bool()
                if attention_mask.dtype != torch.bool and not torch.equal(attention_mask, valid):
                    raise ValueError("Expected a 0/1 padding mask.")
                row_lens = valid.sum(-1)
                indices = torch.nonzero(valid.flatten(), as_tuple=True)[0]
                cu_seqlens = F.pad(row_lens.cumsum(0), (1, 0))
                hidden_states = index_first_axis(hidden_states.flatten(0, 1), indices).unsqueeze(0)

        if cu_seqlens is not None:
            cu_seqlens, cu_seqlens_cpu, _ = validate_cu_seqlens(
                cu_seqlens=cu_seqlens,
                batch_size=hidden_states.shape[0],
                seq_len=hidden_states.shape[1],
                device=device,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
            positions = prepare_position_ids(cu_seqlens, cu_seqlens_cpu).unsqueeze(0)
        elif last_state is None:
            positions = torch.arange(q_len, device=device).unsqueeze(0)
            if use_cache:
                row_lens = torch.full((batch_size,), q_len, device=device, dtype=torch.long)

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        recurrent_state = conv_state_q = conv_state_k = None
        if last_state is not None:
            self._validate_cache(last_state, batch_size, q)
            recurrent_state = last_state['recurrent_state']
            row_lens = last_state.get('row_lens')
            if row_lens is None:
                row_lens = torch.full((batch_size,), seqlen_offset, device=device, dtype=torch.long)
            positions = row_lens.unsqueeze(1)
            if q_len > 1:
                positions = positions + torch.arange(q_len, device=device)
            if use_cache:
                row_lens = row_lens + (q_len if active is None else active.long())

        if self.use_short_conv:
            if last_state is not None:
                conv_state_q, conv_state_k = last_state['conv_state']
                # clone because ShortConvolution.step writes its histories in place
                if not use_cache or active is not None:
                    conv_state_q, conv_state_k = conv_state_q.clone(), conv_state_k.clone()

            if hidden_states.device.type == 'cpu':
                q, conv_state_q = _apply_short_conv_cpu(
                    self.q_conv1d,
                    q,
                    conv_state_q,
                    output_final_state=use_cache,
                    cu_seqlens=cu_seqlens,
                )
                k, conv_state_k = _apply_short_conv_cpu(
                    self.k_conv1d,
                    k,
                    conv_state_k,
                    output_final_state=use_cache,
                    cu_seqlens=cu_seqlens,
                )
            else:
                q, conv_state_q = self.q_conv1d(
                    x=q,
                    cache=conv_state_q,
                    output_final_state=use_cache,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )
                k, conv_state_k = self.k_conv1d(
                    x=k,
                    cache=conv_state_k,
                    output_final_state=use_cache,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )
        else:
            q = F.silu(q)
            k = F.silu(k)

        q = rearrange(q, 'b t (h d) -> b t h d', h=self.num_heads)
        k = rearrange(k, 'b t (h d) -> b t h d', h=self.num_kv_heads)
        v = rearrange(v, 'b t (h d) -> b t h d', h=self.num_kv_heads)

        q = _apply_interleaved_rope_fp32(q, positions, rope_theta=self.rope_theta)
        k = _apply_interleaved_rope_fp32(k, positions, rope_theta=self.rope_theta)

        q = F.normalize(q, dim=-1, eps=1e-12)
        k = F.normalize(k, dim=-1, eps=1e-12)

        k = self._pre_ssm_norm(k, self.k_norm_weight, self.k_norm_bias)
        v = self._pre_ssm_norm(v, self.v_norm_weight, self.v_norm_bias)

        log_decay, readout = self._discretize_s4d()
        options = {}
        if device.type == 'cpu':
            op = naive_recurrent_interdomain_attn if q.shape[1] == 1 else naive_chunk_interdomain_attn
        elif self.training or torch.is_grad_enabled() or (q.shape[1] > 1 and self.mode == 'chunk'):
            op = chunk_interdomain_attn
        else:
            op = fused_recurrent_interdomain_attn
            options['inplace_final_state'] = use_cache and recurrent_state is not None and active is None

        o, recurrent_state = op(
            q=q,
            k=k,
            v=v,
            log_decay=log_decay,
            readout=readout,
            initial_state=recurrent_state,
            output_final_state=use_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            **options,
        )
        if use_cache and past_key_values is not None:
            conv_state = (conv_state_q, conv_state_k) if self.use_short_conv else None
            if active is not None:
                recurrent_state = tuple(
                    torch.where(active[:, None, None, None, None], new, old)
                    for new, old in zip(recurrent_state, last_state['recurrent_state'], strict=True)
                )
                if self.use_short_conv:
                    conv_state = tuple(
                        torch.where(active[:, None, None], new, old)
                        for new, old in zip(conv_state, last_state['conv_state'], strict=True)
                    )
            state = update_layer_cache(
                self,
                past_key_values,
                recurrent_state=recurrent_state,
                conv_state=conv_state,
                offset=q_len,
            )
            state['row_lens'] = row_lens

        o = rearrange(o, 'b t h d -> b t (h d)')
        o = self.o_proj(o)
        if active is not None:
            o = o.masked_fill(~active[:, None, None], 0)
        o = repad_hidden_states(o, indices, batch_size, q_len)
        return o, None, past_key_values
