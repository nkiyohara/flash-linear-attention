# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange

from fla.layers import InterdomainAttention
from fla.layers.interdomain_attn import _apply_interleaved_rope_fp32
from fla.layers.utils import get_unpad_indices_and_cu
from fla.models.cache_utils import Cache
from fla.ops.interdomain_attn import naive_chunk_interdomain_attn
from fla.utils import IS_NVIDIA, assert_close, device

_GPU_ONLY = pytest.mark.skipif(not IS_NVIDIA, reason='GPU layer tests require an NVIDIA GPU')


@pytest.mark.parametrize(
    ('num_heads', 'num_kv_heads', 'head_dim', 'use_short_conv'),
    [
        pytest.param(4, 4, None, True, id='mha-conv-default-headdim'),
        pytest.param(4, 2, 48, True, id='gqa-conv-d48'),
        pytest.param(4, 2, 32, False, id='gqa-noconv'),
    ],
)
def test_layer_cpu_forward_backward_and_streaming(num_heads, num_kv_heads, head_dim, use_short_conv):
    """Check Interdomain Attention (§3.2) gradients, prefill and decode parity, and read-only caching on CPU."""
    torch.manual_seed(42)
    resolved_hd = 32 if head_dim is None else head_dim
    hidden_size = num_heads * resolved_hd
    layer = InterdomainAttention(
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        d_state=16,
        use_short_conv=use_short_conv,
        conv_size=4,
        layer_idx=0,
    )
    assert layer.head_dim == resolved_hd
    x = torch.randn(2, 11, hidden_size, requires_grad=True)
    y, _, _ = layer(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in layer.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    layer.eval()
    with torch.no_grad():
        full_y, _, _ = layer(x.detach())
        cache = Cache()
        pre_y, _, _ = layer(x.detach()[:, :7], past_key_values=cache, use_cache=True)
        step_ys = [pre_y]
        for t in range(7, 11):
            yt, _, _ = layer(x.detach()[:, t:t + 1], past_key_values=cache, use_cache=True)
            step_ys.append(yt)
        stream_y = torch.cat(step_ys, dim=1)
        assert_close('stream_vs_full', full_y, stream_y, 1e-5)

        if not use_short_conv:
            assert cache[0]['conv_state'] is None

        # read-only cache semantics when use_cache=False
        seen_before = cache.get_seq_length(0)
        hk_before = cache[0]['recurrent_state'][0].clone()
        hv_before = cache[0]['recurrent_state'][1].clone()
        conv_before = tuple(c.clone() for c in cache[0]['conv_state']) if use_short_conv else None

        probe_x = torch.randn(2, 1, hidden_size)
        y_ro, _, _ = layer(probe_x, past_key_values=cache, use_cache=False)
        assert torch.isfinite(y_ro).all()
        assert cache.get_seq_length(0) == seen_before
        assert torch.equal(cache[0]['recurrent_state'][0], hk_before)
        assert torch.equal(cache[0]['recurrent_state'][1], hv_before)
        if use_short_conv:
            for c_old, c_now in zip(conv_before, cache[0]['conv_state'], strict=True):
                assert torch.equal(c_old, c_now)


def test_layer_use_short_conv_false_matches_manual_silu():
    """Disabling short conv must still apply SiLU to Q/K, leave V linear, and allocate no conv cache."""
    torch.manual_seed(42)
    layer = InterdomainAttention(
        hidden_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        d_state=16,
        use_short_conv=False,
        layer_idx=0,
    ).eval()
    assert not hasattr(layer, 'q_conv1d') and not hasattr(layer, 'k_conv1d')

    x = torch.randn(2, 9, 128)
    with torch.no_grad():
        cache = Cache()
        y, _, _ = layer(x, past_key_values=cache, use_cache=True)
        assert cache[0]['conv_state'] is None

        q = rearrange(F.silu(layer.q_proj(x)), 'b t (h d) -> b t h d', h=4)
        k = rearrange(F.silu(layer.k_proj(x)), 'b t (h d) -> b t h d', h=2)
        v = rearrange(layer.v_proj(x), 'b t (h d) -> b t h d', h=2)
        pos = torch.arange(9).unsqueeze(0)
        q = F.normalize(_apply_interleaved_rope_fp32(q, pos, rope_theta=layer.rope_theta), p=2, dim=-1, eps=1e-12)
        k = F.normalize(_apply_interleaved_rope_fp32(k, pos, rope_theta=layer.rope_theta), p=2, dim=-1, eps=1e-12)
        k = layer._pre_ssm_norm(k, layer.k_norm_weight, layer.k_norm_bias)
        v = layer._pre_ssm_norm(v, layer.v_norm_weight, layer.v_norm_bias)
        log_decay, readout = layer._discretize_s4d()
        o, _ = naive_chunk_interdomain_attn(q=q, k=k, v=v, log_decay=log_decay, readout=readout)
        expected = layer.o_proj(rearrange(o, 'b t h d -> b t (h d)'))
        assert_close('noconv_silu_exact', expected, y, 1e-6)


def test_layer_s4d_inv_init_and_safe_zoh_limit():
    """Verify S4D-Inv initialization and finite ZOH readout/gradients when |A|^2 underflows."""
    torch.manual_seed(42)
    M = 64
    layer = InterdomainAttention(hidden_size=128, num_heads=4, num_kv_heads=2, d_state=M, layer_idx=0)
    assert layer.C.detach().std().item() == pytest.approx(2 ** -0.5, abs=0.02)
    expected_spectrum = M / math.pi * (M / (2 * torch.arange(M, dtype=torch.float32) + 1) - 1)
    assert torch.allclose(layer.A_imag[0], expected_spectrum, atol=1e-5, rtol=1e-6)
    assert torch.allclose(layer.A_imag[1], expected_spectrum, atol=1e-5, rtol=1e-6)

    with torch.no_grad():
        layer.log_A_real.fill_(-60.0)
        layer.A_imag.zero_()
    log_decay, readout = layer._discretize_s4d()
    assert torch.isfinite(log_decay).all() and torch.isfinite(readout).all()
    dt = layer.log_dt.detach().float().exp().repeat_interleave(2, dim=0)
    expected_readout = layer.C.detach().float() * dt[:, None, None, None]
    assert torch.allclose(readout, expected_readout, atol=1e-6, rtol=1e-6)

    x = torch.randn(1, 5, 128, requires_grad=True)
    y, _, _ = layer(x)
    assert torch.isfinite(y).all()
    y.sum().backward()
    for name, param in layer.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


def test_layer_small_zoh_gradient():
    layer = InterdomainAttention(hidden_size=32, num_heads=2, d_state=8)
    with torch.no_grad():
        layer.log_dt.fill_(math.log(0.01))
        layer.log_A_real.fill_(-15)
        layer.A_imag.zero_()
        layer.C.fill_(1)

    _, readout = layer._discretize_s4d()
    grad, = torch.autograd.grad(readout[0, 0, 0, 0], layer.A_imag)
    imag = layer.A_imag[0, 0].detach().double().requires_grad_()
    a = torch.complex(-layer.log_A_real[0, 0].detach().double().exp(), imag)
    dt = layer.log_dt[0].detach().double().exp()
    ref = (1 + 1j) * torch.expm1(dt * a) / a
    expected, = torch.autograd.grad(ref.real, imag)
    torch.testing.assert_close(readout[0, 0, 0], torch.view_as_real(ref).float(), atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(grad[0, 0], expected.float(), atol=1e-10, rtol=1e-5)


def test_layer_constructor_validation():
    for bad_kwargs in (
        {'hidden_size': 0, 'num_heads': 2},
        {'hidden_size': 64, 'num_heads': 0},
        {'hidden_size': 64, 'num_heads': 3},
        {'hidden_size': 64, 'num_heads': 4, 'num_kv_heads': 3},
        {'hidden_size': 64, 'num_heads': 4, 'num_kv_heads': 0},
        {'hidden_size': 64, 'num_heads': 2, 'head_dim': 15},
        {'hidden_size': 64, 'num_heads': 2, 'd_state': 0},
        {'hidden_size': 64, 'num_heads': 2, 'conv_size': 0},
        {'hidden_size': 64, 'num_heads': 2, 'mode': 'parallel'},
        {'hidden_size': 64, 'num_heads': 2, 'rope_theta': 0.0},
        {'hidden_size': 64, 'num_heads': 2, 'rope_theta': float('nan')},
        {'hidden_size': 64, 'num_heads': 2, 'norm_eps': -1e-5},
        {'hidden_size': 64, 'num_heads': 2, 'norm_eps': float('inf')},
    ):
        with pytest.raises(ValueError):
            InterdomainAttention(**bad_kwargs)


def test_layer_small_fixed_weight_equation():
    """Check full layer output against an independent complex128 step-by-step equation evaluation."""
    torch.manual_seed(42)
    layer = InterdomainAttention(
        hidden_size=16,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        d_state=4,
        conv_size=4,
        layer_idx=0,
    ).eval()
    x = torch.randn(1, 6, 16)
    with torch.no_grad():
        layer.k_norm_bias.normal_()
        layer.v_norm_bias.normal_()
        y, _, _ = layer(x)

        # independent FP64 / complex128 evaluation of Interdomain Attention (§3.2)
        xd = x.double()
        q_raw = F.linear(xd, layer.q_proj.weight.double())
        k_raw = F.linear(xd, layer.k_proj.weight.double())
        v_raw = F.linear(xd, layer.v_proj.weight.double())

        def _conv(u, mod):
            u_t = F.pad(u.transpose(1, 2), (3, 0))
            out = F.silu(F.conv1d(u_t, mod.weight.double(), mod.bias.double(), groups=u.shape[-1]))
            return out.transpose(1, 2).contiguous()

        q_c = _conv(q_raw, layer.q_conv1d).view(1, 6, 4, 8)
        k_c = _conv(k_raw, layer.k_conv1d).view(1, 6, 2, 8)
        v_c = v_raw.view(1, 6, 2, 8)

        inv_freq = 1.0 / (layer.rope_theta ** (torch.arange(0, 8, 2, dtype=torch.float64) / 8))
        rot = torch.exp(1j * (torch.arange(6, dtype=torch.float64)[:, None] * inv_freq[None, :]))[None, :, None, :]
        q_r = torch.view_as_real(torch.view_as_complex(q_c.reshape(1, 6, 4, 4, 2)) * rot).reshape(1, 6, 4, 8)
        k_r = torch.view_as_real(torch.view_as_complex(k_c.reshape(1, 6, 2, 4, 2)) * rot).reshape(1, 6, 2, 8)
        q_n = F.normalize(q_r, p=2, dim=-1, eps=1e-12)
        k_n = F.normalize(k_r, p=2, dim=-1, eps=1e-12)
        k_s = k_n * torch.rsqrt(k_n.square().mean(-1, keepdim=True) + layer.norm_eps) * layer.k_norm_weight.double()
        k_s = k_s + layer.k_norm_bias.double()[None, None]
        v_s = v_c * torch.rsqrt(v_c.square().mean(-1, keepdim=True) + layer.norm_eps) * layer.v_norm_weight.double()
        v_s = v_s + layer.v_norm_bias.double()[None, None]

        dt = layer.log_dt.double().exp()[:, None]
        A = torch.complex(-layer.log_A_real.double().exp(), layer.A_imag.double())
        lam = torch.exp(dt * A)  # [2, 4]
        b_bar = (lam - 1.0) / A
        c_tilde = torch.view_as_complex(layer.C.double().contiguous()) * b_bar.repeat_interleave(2, dim=0)[:, None, :]

        hk = torch.zeros(1, 2, 8, 4, dtype=torch.complex128)
        hv = torch.zeros(1, 2, 4, 8, dtype=torch.complex128)
        outs = []
        for t in range(6):
            hk = hk * lam[None, :, None, :] + k_s[:, t, :, :, None]
            hv = lam[None, :, :, None] * hv + v_s[:, t, :, None, :]
            k_eff = 2.0 * torch.einsum('hnm,bhkm->bhnk', c_tilde, hk.repeat_interleave(2, dim=1)).real
            v_eff = 2.0 * torch.einsum('hnm,bhmv->bhnv', c_tilde, hv.repeat_interleave(2, dim=1)).real
            score = torch.einsum('bhnk,bhk->bhn', k_eff, q_n[:, t])
            outs.append(torch.einsum('bhn,bhnv->bhv', score, v_eff))
        o = torch.stack(outs, dim=1).reshape(1, 6, 32)
        expected = F.linear(o, layer.o_proj.weight.double()).float()
        assert_close('fixed_weight_equation', expected, y, 1e-5)


@pytest.mark.parametrize(
    ('use_gpu', 'lengths', 'decode_steps'),
    [
        pytest.param(False, (4, 7), 1, id='cpu-len4-7-step1'),
        pytest.param(False, (10, 6), 3, id='cpu-len10-6-step3'),
        pytest.param(True, (10, 6), 3, id='gpu-len10-6-step3', marks=_GPU_ONLY),
    ],
)
def test_layer_padded_prefill_and_decode_parity(use_gpu, lengths, decode_steps):
    """Left-padded prefill + multi-step cached decode must match unpadded single-row forward."""
    torch.manual_seed(42)
    dev = device if use_gpu else 'cpu'
    layer = InterdomainAttention(
        hidden_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        d_state=16,
        layer_idx=0,
    ).to(dev).eval()

    max_prompt = max(lengths)
    total_len = max_prompt + decode_steps
    B = len(lengths)
    x = torch.randn(B, total_len, 128, device=dev)
    mask = torch.ones(B, total_len, device=dev, dtype=torch.long)
    for row, length in enumerate(lengths):
        pad = max_prompt - length
        if pad > 0:
            mask[row, :pad] = 0

    with torch.no_grad():
        # reference: run each row alone without any padding tokens
        row_refs = []
        for row, length in enumerate(lengths):
            pad = max_prompt - length
            row_x = x[row:row + 1, pad:]
            row_refs.append(layer(row_x)[0])

        cache = Cache()
        pre_y, _, _ = layer(x[:, :max_prompt], attention_mask=mask[:, :max_prompt], past_key_values=cache, use_cache=True)
        for row, length in enumerate(lengths):
            pad = max_prompt - length
            assert_close(f'prefill_row{row}', row_refs[row][:, :length], pre_y[row:row + 1, pad:], 1e-5)

        for step in range(decode_steps):
            t = max_prompt + step
            step_y, _, _ = layer(
                x[:, t:t + 1],
                attention_mask=mask[:, :t + 1],
                past_key_values=cache,
                use_cache=True,
            )
            for row, length in enumerate(lengths):
                ref_pos = length + step
                assert_close(
                    f'decode_step{step}_row{row}',
                    row_refs[row][:, ref_pos:ref_pos + 1],
                    step_y[row:row + 1],
                    1e-5,
                )


def test_layer_rejects_unsupported_masks_and_cached_cu_seqlens():
    torch.manual_seed(42)
    layer_no_idx = InterdomainAttention(hidden_size=64, num_heads=2, head_dim=32, d_state=8)
    x = torch.randn(2, 8, 64)
    with pytest.raises(ValueError, match='layer_idx'):
        layer_no_idx(x, past_key_values=Cache(), use_cache=True)

    layer = InterdomainAttention(hidden_size=64, num_heads=2, head_dim=32, d_state=8, layer_idx=0).eval()
    with pytest.raises(ValueError, match='cu_seqlens_cpu'):
        layer(x, attention_mask=torch.ones(2, 8), cu_seqlens_cpu=torch.tensor([0, 8]))
    with pytest.raises(ValueError, match='padding_mask'):
        layer(x, padding_mask=torch.ones(2, 8, dtype=torch.bool))
    with pytest.raises(ValueError, match='2-D'):
        layer(x, attention_mask=torch.ones(2, 8, 8, dtype=torch.bool))
    with pytest.raises(ValueError, match='batch size'):
        layer(x, attention_mask=torch.ones(1, 8, dtype=torch.long))
    with pytest.raises(ValueError, match='length'):
        layer(x, attention_mask=torch.ones(2, 5, dtype=torch.long))
    with pytest.raises(ValueError, match='simultaneously'):
        layer(
            x[:1],
            attention_mask=torch.ones(1, 8, dtype=torch.bool),
            cu_seqlens=torch.tensor([0, 8], dtype=torch.long),
        )
    # the numeric row sums can match the total number of nonzeros while moving a token across rows
    with pytest.raises(ValueError, match='0/1'):
        layer(x[:, :2], attention_mask=torch.tensor([[1., .5], [2., 0.]]))
    # all-zero mask row produces an empty packed segment, which must be rejected before compute
    with pytest.raises(ValueError):
        layer(x, attention_mask=torch.tensor([[1] * 8, [0] * 8], dtype=torch.bool))

    # populated cache must reject cu_seqlens and multi-token masked continuation without mutating cache
    with torch.no_grad():
        cache = Cache()
        layer(x[:, :6], past_key_values=cache, use_cache=True)
        seen_before = cache.get_seq_length(0)
        hk_before = cache[0]['recurrent_state'][0].clone()
        hv_before = cache[0]['recurrent_state'][1].clone()
        conv_before = tuple(c.clone() for c in cache[0]['conv_state'])

        with pytest.raises(ValueError, match='cu_seqlens'):
            layer(
                x[:1, 6:8],
                past_key_values=cache,
                use_cache=True,
                cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.long),
            )
        with pytest.raises(ValueError, match='q_len > 1'):
            layer(
                x[:, 6:8],
                attention_mask=torch.ones(2, 8, dtype=torch.long),
                past_key_values=cache,
                use_cache=True,
            )
        with pytest.raises(ValueError, match='length'):
            layer(
                x[:, 6:7],
                attention_mask=torch.ones(2, 5, dtype=torch.long),
                past_key_values=cache,
                use_cache=True,
            )

        assert cache.get_seq_length(0) == seen_before
        assert torch.equal(cache[0]['recurrent_state'][0], hk_before)
        assert torch.equal(cache[0]['recurrent_state'][1], hv_before)
        for c_old, c_now in zip(conv_before, cache[0]['conv_state'], strict=True):
            assert torch.equal(c_old, c_now)

        # packed prefill with use_cache=True or any Cache (even empty) must raise before mutation
        empty_cache = Cache()
        packed = torch.cat((x[0, 3:7], x[1, :7]), dim=0).unsqueeze(0)
        cu = torch.tensor([0, 4, 11], dtype=torch.long)
        with pytest.raises(ValueError, match='cu_seqlens'):
            layer(packed, past_key_values=empty_cache, use_cache=True, cu_seqlens=cu)
        assert len(empty_cache) == 0 and empty_cache.get_seq_length(0) == 0
        with pytest.raises(ValueError, match='cu_seqlens'):
            layer(packed, past_key_values=empty_cache, use_cache=False, cu_seqlens=cu)
        assert len(empty_cache) == 0 and empty_cache.get_seq_length(0) == 0
        with pytest.raises(ValueError, match='cu_seqlens'):
            layer(packed, past_key_values=None, use_cache=True, cu_seqlens=cu)


@pytest.mark.parametrize('use_gpu', [False, pytest.param(True, marks=_GPU_ONLY)], ids=['cpu', 'gpu'])
def test_layer_padded_prefill_then_unmasked_decode_preserves_positions(use_gpu):
    """Dropping `attention_mask` on decode after padded prefill must preserve per-row RoPE positions."""
    torch.manual_seed(42)
    dev = device if use_gpu else 'cpu'
    layer = InterdomainAttention(
        hidden_size=128,
        num_heads=2,
        num_kv_heads=2,
        head_dim=64,
        d_state=32,
        layer_idx=0,
    ).to(dev).eval()

    max_prompt = 7
    decode_steps = 3
    x = torch.randn(2, max_prompt + decode_steps, 128, device=dev)
    mask = torch.ones(2, max_prompt, device=dev, dtype=torch.long)
    mask[0, :3] = 0

    with torch.no_grad():
        ref_row0 = layer(x[0:1, 3:])[0]
        ref_row1 = layer(x[1:2, :])[0]

        cache = Cache()
        pre_y, _, _ = layer(x[:, :max_prompt], attention_mask=mask, past_key_values=cache, use_cache=True)
        assert_close('prefill_row0', ref_row0[:, :4], pre_y[0:1, 3:], 1e-5)
        assert_close('prefill_row1', ref_row1[:, :7], pre_y[1:2, :], 1e-5)

        # read-only unmasked probe must match step 0 and leave tracked row lengths unchanged
        probe_y, _, _ = layer(x[:, 7:8], attention_mask=None, past_key_values=cache, use_cache=False)
        assert_close('readonly_probe_row0', ref_row0[:, 4:5], probe_y[0:1], 1e-5)
        assert_close('readonly_probe_row1', ref_row1[:, 7:8], probe_y[1:2], 1e-5)

        for step in range(decode_steps):
            t = max_prompt + step
            step_y, _, _ = layer(x[:, t:t + 1], attention_mask=None, past_key_values=cache, use_cache=True)
            assert_close(f'unmasked_step{step}_row0', ref_row0[:, 4 + step:5 + step], step_y[0:1], 1e-5)
            assert_close(f'unmasked_step{step}_row1', ref_row1[:, 7 + step:8 + step], step_y[1:2], 1e-5)

        cache_multi = Cache()
        layer(x[:, :max_prompt], attention_mask=mask, past_key_values=cache_multi, use_cache=True)
        cont_y, _, _ = layer(x[:, max_prompt:], attention_mask=None, past_key_values=cache_multi, use_cache=True)
        assert_close('unmasked_multi_row0', ref_row0[:, 4:], cont_y[0:1], 1e-5)
        assert_close('unmasked_multi_row1', ref_row1[:, 7:], cont_y[1:2], 1e-5)

        # A fresh prompt must not inherit row lengths from the padded prompt.
        cache.reset()
        full_y, _, _ = layer(x)
        fresh_pre, _, _ = layer(x[:, :max_prompt], past_key_values=cache, use_cache=True)
        fresh_dec, _, _ = layer(x[:, max_prompt:max_prompt + 1], past_key_values=cache, use_cache=True)
        assert_close('post_reset_pre', full_y[:, :max_prompt], fresh_pre, 1e-5)
        assert_close('post_reset_dec', full_y[:, max_prompt:max_prompt + 1], fresh_dec, 1e-5)


def test_interleaved_rope_matches_complex_rotation():
    torch.manual_seed(42)
    x = torch.randn(1, 16, 2, 64, dtype=torch.float32)
    rope_theta = 10000.0
    inv_freq_f32 = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    inv_freq_f64 = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float64) / 64))

    for pos in (torch.arange(0, 16).unsqueeze(0), torch.arange(8190, 8206).unsqueeze(0)):
        y = _apply_interleaved_rope_fp32(x, pos, rope_theta=rope_theta)
        angles_f32 = pos.float().unsqueeze(-1) * inv_freq_f32
        rot_c64 = torch.exp(1j * angles_f32).unsqueeze(-2)
        expected_c64 = torch.view_as_real(torch.view_as_complex(x.reshape(1, 16, 2, 32, 2)) * rot_c64).reshape_as(x)
        assert torch.isfinite(y).all()
        assert_close('rope_vs_complex64', expected_c64, y, 1e-6)

    pos_short = torch.arange(0, 16).unsqueeze(0)
    angles_f64 = pos_short.double().unsqueeze(-1) * inv_freq_f64
    rot_c128 = torch.exp(1j * angles_f64).unsqueeze(-2)
    expected_c128 = (
        torch.view_as_real(torch.view_as_complex(x.double().reshape(1, 16, 2, 32, 2)) * rot_c128).reshape_as(x).float()
    )
    y_short = _apply_interleaved_rope_fp32(x, pos_short, rope_theta=rope_theta)
    assert_close('rope_vs_complex128', expected_c128, y_short, 1e-5)
    assert torch.equal(y_short[:, :8], _apply_interleaved_rope_fp32(x[:, :8], pos_short[:, :8], rope_theta=rope_theta))


@_GPU_ONLY
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16], ids=['fp32', 'bf16'])
def test_layer_gpu_forward_backward_and_cache(dtype):
    torch.manual_seed(42)
    layer = InterdomainAttention(
        hidden_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        d_state=32,
        conv_size=4,
        layer_idx=0,
    ).to(device=device, dtype=dtype)
    x = torch.randn(2, 70, 256, device=device, dtype=dtype, requires_grad=True)
    y, _, _ = layer(x)
    assert y.shape == x.shape and y.dtype == dtype
    assert torch.isfinite(y).all()
    y.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for param in layer.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()

    layer.eval()
    tol = 1e-4 if dtype == torch.float32 else 0.02
    with torch.no_grad():
        full_y, _, _ = layer(x.detach())
        cache = Cache()
        pre_y, _, _ = layer(x.detach()[:, :65], past_key_values=cache, use_cache=True)
        step_ys = [pre_y]
        for t in range(65, 70):
            yt, _, _ = layer(x.detach()[:, t:t + 1], past_key_values=cache, use_cache=True)
            step_ys.append(yt)
        assert_close('gpu_stream_vs_full', full_y.float(), torch.cat(step_ys, dim=1).float(), tol)

        # read-only cache check on GPU single-token decode (ShortConvolution.step must not mutate)
        conv_snap = tuple(c.clone() for c in cache[0]['conv_state'])
        rec_snap = tuple(s.clone() for s in cache[0]['recurrent_state'])
        seen_snap = cache.get_seq_length(0)
        layer(torch.randn(2, 1, 256, device=device, dtype=dtype), past_key_values=cache, use_cache=False)
        assert cache.get_seq_length(0) == seen_snap
        for c0, c1 in zip(conv_snap, cache[0]['conv_state'], strict=True):
            assert torch.equal(c0, c1)
        for s0, s1 in zip(rec_snap, cache[0]['recurrent_state'], strict=True):
            assert torch.equal(s0, s1)


@_GPU_ONLY
def test_layer_gpu_autocast_bfloat16():
    """FP32 layer must run forward+backward cleanly under `torch.autocast('cuda', dtype=torch.bfloat16)`."""
    torch.manual_seed(42)
    layer = InterdomainAttention(
        hidden_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        d_state=32,
        conv_size=4,
        layer_idx=0,
    ).to(device=device, dtype=torch.float32)
    x = torch.randn(2, 70, 256, device=device, dtype=torch.float32, requires_grad=True)

    with torch.autocast('cuda', dtype=torch.bfloat16):
        y, _, _ = layer(x)
        with torch.no_grad():
            reference = layer.eval()
            reference.mode = 'fused_recurrent'
            expected, _, _ = reference(x)
    assert_close('autocast', expected.float(), y.float(), 0.006)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    y.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in layer.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


@_GPU_ONLY
def test_layer_eval_with_grad_uses_chunk():
    """Eval mode with autograd enabled must route `mode='fused_recurrent'` through chunk and match `mode='chunk'`."""
    torch.manual_seed(42)
    layer = InterdomainAttention(
        hidden_size=128,
        num_heads=2,
        head_dim=64,
        d_state=32,
        mode='chunk',
        layer_idx=0,
    ).to(device=device, dtype=torch.float32).eval()
    x_chunk = torch.randn(1, 16, 128, device=device, dtype=torch.float32, requires_grad=True)
    x_fused = x_chunk.detach().clone().requires_grad_(True)

    y_chunk, _, _ = layer(x_chunk)
    g_chunk = torch.autograd.grad(y_chunk.sum(), (x_chunk, *layer.parameters()))

    layer.mode = 'fused_recurrent'
    y_fused, _, _ = layer(x_fused)
    g_fused = torch.autograd.grad(y_fused.sum(), (x_fused, *layer.parameters()))

    assert torch.equal(y_chunk, y_fused)
    for gc, gf in zip(g_chunk, g_fused, strict=True):
        assert torch.equal(gc, gf)


@pytest.mark.parametrize('use_gpu', [False, pytest.param(True, marks=_GPU_ONLY)], ids=['cpu', 'gpu'])
@torch.no_grad()
def test_layer_masked_cache(use_gpu):
    torch.manual_seed(42)
    dev = device if use_gpu else 'cpu'
    layer = InterdomainAttention(hidden_size=64, num_heads=4, num_kv_heads=2, d_state=16, layer_idx=0).to(dev).eval()
    x = torch.randn(2, 9, 64, device=dev)
    mask = torch.ones(2, 7, dtype=torch.long, device=dev)
    mask[0, :3] = 0
    indices, offsets = get_unpad_indices_and_cu(mask, 7)
    # corrupt the shared unpadding cache to verify that the layer computes its own offsets
    indices.zero_()
    offsets.zero_()
    cache = Cache()
    y, _, _ = layer(x[:, :7], attention_mask=mask, past_key_values=cache, use_cache=True)
    ref, _, _ = layer(x[:1, 3:])
    assert_close('unpad', ref[:, :4], y[:1, 3:], 1e-5)
    counts = torch.tensor([4, 7], device=dev)
    assert torch.equal(cache[0]['row_lens'], counts)
    cache.reorder_cache(torch.tensor([1, 0]))
    cache.batch_repeat_interleave(2)
    assert torch.equal(cache[0]['row_lens'], counts.flip(0).repeat_interleave(2))
    cache.batch_select_indices(torch.tensor([2, 1]))
    cache = Cache.from_legacy_cache(cache.to_legacy_cache(), seen_tokens=7)
    assert torch.equal(cache[0]['row_lens'], counts)
    mask = torch.ones(2, 8, device=dev)
    probe, _, _ = layer(x[:, 7:8], attention_mask=mask, past_key_values=cache, use_cache=False)
    assert_close('readonly', ref[:, 4:5], probe[:1], 1e-5)
    assert torch.equal(cache[0]['row_lens'], counts)
    before = [t[1].clone() for name in ('conv_state', 'recurrent_state') for t in cache[0][name]]
    mask[1, -1] = 0
    x[1, 7] = torch.nan
    step, _, _ = layer(x[:, 7:8], attention_mask=mask, past_key_values=cache, use_cache=True)
    assert_close('active', ref[:, 4:5], step[:1], 1e-5)
    assert torch.count_nonzero(step[1]) == 0
    assert torch.equal(cache[0]['row_lens'], torch.tensor([5, 7], device=dev))
    after = [t[1] for name in ('conv_state', 'recurrent_state') for t in cache[0][name]]
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    step, _, _ = layer(x[:, 8:], past_key_values=cache, use_cache=True)
    resumed, _, _ = layer(torch.cat((x[1:, :7], x[1:, 8:]), dim=1))
    assert_close('resumed', resumed[:, -1:], step[1:], 1e-5)
    cache.reset()
    assert cache.get_seq_length(0) == 0 and cache[0] is None


@torch.no_grad()
def test_layer_cache_validation():
    torch.manual_seed(42)
    layer = InterdomainAttention(hidden_size=64, num_heads=2, d_state=16, layer_idx=0).to(device).eval()
    x = torch.randn(2, 5, 64, device=device)
    cache = Cache()
    layer(x[:, :4], past_key_values=cache, use_cache=True)
    state = cache[0]
    previous = [t.clone() for name in ('conv_state', 'recurrent_state') for t in state[name]]
    for name in ('conv_state', 'recurrent_state'):
        first, second = state[name]
        for invalid in (None, second.bfloat16(), second[:1], second.transpose(-1, -2).contiguous().transpose(-1, -2)):
            state[name] = (first, invalid)
            with pytest.raises(ValueError):
                layer(x[:, 4:], past_key_values=cache, use_cache=True)
            state[name] = (first, second)
            assert cache.get_seq_length(0) == 4
            current = [t for key in ('conv_state', 'recurrent_state') for t in state[key]]
            torch.testing.assert_close(previous, current, atol=0, rtol=0)
