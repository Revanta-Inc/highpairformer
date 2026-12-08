"""Drop-in ``cuequivariance_torch``-compatible ops backed by Metal MPS shaders."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from highpairformer._precision import Precision
from highpairformer.torch import _mps

__all__ = [
    "Precision",
    "available",
    "biased_attention",
    "swiglu_transition",
    "triangle_attention",
    "triangle_multiplicative_update",
]

_TRUNCNORM_STD = 0.87962566
_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def available() -> bool:
    """Return True when Metal MPS shaders can execute on this machine."""
    return _mps.available()


def _use_mps(tensors: tuple[torch.Tensor | None, ...], fallback: bool | None, reason: str | None) -> bool:
    if fallback is True:
        return False
    if any(t is not None and t.device.type != "mps" for t in tensors):
        if fallback is False:
            raise RuntimeError("Metal kernels require all tensors on 'mps'; move tensors or pass fallback=None")
        return False
    if not _mps.available():
        if fallback is False:
            raise RuntimeError("PyTorch MPS Metal shader compiler is unavailable")
        return False
    if reason is not None:
        if fallback is False:
            raise RuntimeError(reason)
        return False
    return True


def _recompute_backward(
    ref_fn: Any,
    saved: tuple[torch.Tensor | None, ...],
    needs_grad: tuple[bool, ...],
    grad_outputs: tuple[torch.Tensor | None, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Recompute forward in PyTorch autograd to obtain exact gradients for custom Metal ops."""
    with torch.enable_grad():
        rebuilt: list[torch.Tensor | None] = []
        diff_inputs: list[tuple[int, torch.Tensor]] = []
        for idx, (t, need) in enumerate(zip(saved, needs_grad, strict=True)):
            if t is None:
                rebuilt.append(None)
            elif need and t.is_floating_point():
                leaf = t.detach().requires_grad_(True)
                rebuilt.append(leaf)
                diff_inputs.append((idx, leaf))
            else:
                rebuilt.append(t.detach())

        if not diff_inputs:
            return (None,) * len(saved)

        outs = ref_fn(*rebuilt)
        if not isinstance(outs, tuple):
            outs = (outs,)

        valid_outs: list[torch.Tensor] = []
        valid_grads: list[torch.Tensor] = []
        for out, g in zip(outs, grad_outputs, strict=True):
            if g is not None and out.requires_grad:
                valid_outs.append(out)
                valid_grads.append(g)

        if not valid_outs:
            return (None,) * len(saved)

        computed = torch.autograd.grad(
            valid_outs,
            [t for _, t in diff_inputs],
            grad_outputs=valid_grads,
            allow_unused=True,
        )
        grads: list[torch.Tensor | None] = [None] * len(saved)
        for (idx, _), g in zip(diff_inputs, computed, strict=True):
            grads[idx] = g
        return tuple(grads)


def _triattn_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    keep: torch.Tensor | None,
    *,
    scale: float,
    sequence_major: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    if sequence_major:
        q = q.transpose(2, 3)
        k = k.transpose(2, 3)
        v = v.transpose(2, 3)
    batch, rows, heads, sq, _ = q.shape
    sk = k.shape[-2]
    bias_b = bias[:, None]
    row_chunk = max(1, (1 << 20) // max(1, batch * heads * sq * sk))
    outs: list[torch.Tensor] = []
    lses: list[torch.Tensor] = []
    amaxes: list[torch.Tensor] = []
    for start in range(0, rows, row_chunk):
        stop = start + row_chunk
        qi = q[:, start:stop].float()
        ki = k[:, start:stop].float()
        vi = v[:, start:stop].float()
        logits = torch.matmul(qi, ki.transpose(-1, -2)) * scale + bias_b
        if keep is not None:
            logits = torch.where(keep[:, start:stop, None, None, :], logits, logits.new_full((), -1e9))
        amax = logits.max(dim=-1, keepdim=True).values
        shifted = torch.exp(logits - amax)
        total = shifted.sum(dim=-1, keepdim=True)
        out_i = torch.matmul(shifted / total, vi).to(dtype)
        outs.append(out_i)
        lses.append(amax + torch.log(total))
        amaxes.append(amax)
    if outs:
        out = torch.cat(outs, dim=1)
        lse = torch.cat(lses, dim=1)
        amax = torch.cat(amaxes, dim=1)
    else:
        out = q
        lse = torch.zeros((*q.shape[:-1], 1), device=q.device, dtype=torch.float32)
        amax = torch.zeros_like(lse)
    if sequence_major:
        out = out.transpose(2, 3)
    return out, lse, amax


def _needs_grad(tensors: tuple[torch.Tensor | None, ...]) -> bool:
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)


class _TriangleAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bias: torch.Tensor,
        keep: torch.Tensor,
        scale: float,
        sequence_major: bool,
        has_mask: bool,
        stats: bool,
    ) -> tuple[torch.Tensor, ...]:
        out, lse, amax = _mps.mps_attention_forward(
            q, k, v, bias, keep, scale, sequence_major=sequence_major, has_mask=has_mask, stats=True
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(q, k, v, bias, keep if has_mask else None, out, lse)
        ctx.scale = scale
        ctx.sequence_major = sequence_major
        ctx.has_mask = has_mask
        ctx.stats = stats
        return (out, lse, amax) if stats else (out,)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        q, k, v, bias, keep, out, lse = ctx.saved_tensors
        dout = grad_outputs[0]
        dlse = grad_outputs[1] if ctx.stats and len(grad_outputs) > 1 else None
        damax = grad_outputs[2] if ctx.stats and len(grad_outputs) > 2 else None
        if damax is not None:
            def ref(*xs: Any) -> tuple[torch.Tensor, ...]:
                r_out, r_lse, r_amax = _triattn_reference(*xs, scale=ctx.scale, sequence_major=ctx.sequence_major)
                return (r_out, r_lse, r_amax) if ctx.stats else (r_out,)

            grads = _recompute_backward(ref, (q, k, v, bias, keep), ctx.needs_input_grad[:5], grad_outputs)
            return (*grads, None, None, None, None)

        needs = ctx.needs_input_grad[:4]
        if not any(needs) or (dout is None and dlse is None):
            return (None,) * 9

        dq, dk, dv, db = _mps.mps_attention_backward(
            q,
            k,
            v,
            bias,
            keep,
            ctx.scale,
            out,
            lse,
            dout,
            dlse,
            sequence_major=ctx.sequence_major,
            has_mask=ctx.has_mask,
            additive_mask=False,
        )
        return (
            dq if needs[0] else None,
            dk if needs[1] else None,
            dv if needs[2] else None,
            db if needs[3] else None,
            None,
            None,
            None,
            None,
            None,
        )


def triangle_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: torch.Tensor | None = None,
    scale: float | None = None,
    return_aux: bool = False,
    *,
    kv_lengths: torch.Tensor | None = None,
    layout: str = "BNHSD",
    fallback: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in ``cuequivariance_torch.triangle_attention``.

    Default Q/K/V layout is ``[B, N, H, S, D]`` (``BNHSD``) or unbatched 4D
    ``[N, H, S, D]``; ``BNSHD`` is also supported. Returns ``out`` when
    ``return_aux=False`` (matching ``cuequivariance_torch``) or
    ``(out, lse, amax)`` when ``return_aux=True``.
    """
    if layout not in ("BNHSD", "BNSHD"):
        raise ValueError(f"layout must be 'BNHSD' or 'BNSHD', got {layout!r}")
    sequence_major = layout == "BNSHD"
    unbatched = q.ndim == 4
    if unbatched:
        if k.ndim != 4 or k.shape != v.shape:
            raise ValueError("q, k and v must all be rank 4 or rank 5, and k and v must have the same shape")
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        if bias.ndim == 4:
            bias = bias.unsqueeze(0)
        if mask is not None and mask.ndim == 4:
            mask = mask.unsqueeze(0)
    elif q.ndim != 5 or k.ndim != 5 or k.shape != v.shape:
        raise ValueError("q, k and v must be rank 4 or rank 5, and k and v must have the same shape")
    batch, rows = q.shape[:2]
    seq_axis, head_axis = (2, 3) if sequence_major else (3, 2)
    heads, sq, sk, width = q.shape[head_axis], q.shape[seq_axis], k.shape[seq_axis], q.shape[-1]
    if k.shape[:2] != (batch, rows) or k.shape[head_axis] != heads or k.shape[-1] != width:
        raise ValueError("q, k and v must have the same batch, pair rows, heads and head width")
    if not width or not sk:
        raise ValueError("head width and key length must be positive")

    has_mask = mask is not None or kv_lengths is not None
    bias_b = bias.float().expand(batch, 1, heads, sq, sk)[:, 0]
    if not has_mask:
        keep = torch.ones((1, 1, 1), device=q.device, dtype=torch.bool)
    else:
        keep_mask: torch.Tensor | None = None
        if mask is not None:
            keep_mask = (mask != 0).expand(batch, rows, 1, 1, sk).reshape(batch, rows, sk)
        if kv_lengths is not None:
            pos = torch.arange(sk, device=kv_lengths.device)
            len_keep = pos < kv_lengths.reshape(*kv_lengths.shape, 1)
            len_keep = len_keep.expand(batch, rows, sk).to(device=q.device)
            keep_mask = len_keep if keep_mask is None else (keep_mask & len_keep)
        assert keep_mask is not None
        keep = keep_mask
    scale_f = (width**-0.5) if scale is None else float(scale)
    k = k.to(dtype=q.dtype)
    v = v.to(dtype=q.dtype)

    reason = None
    if q.dtype not in _SUPPORTED_DTYPES or width > 128 or q.numel() == 0:
        reason = "Metal attention requires nonempty float32, float16 or bfloat16 inputs with head width at most 128"

    if _use_mps((q, k, v, bias_b, keep), fallback, reason):
        if _needs_grad((q, k, v, bias_b)):
            res = _TriangleAttentionFn.apply(q, k, v, bias_b, keep, scale_f, sequence_major, has_mask, return_aux)
            assert isinstance(res, tuple)
        else:
            res = _mps.mps_attention_forward(
                q, k, v, bias_b, keep, scale_f, sequence_major=sequence_major, has_mask=has_mask, stats=return_aux
            )
        if return_aux:
            out, lse, amax = res[0], res[1], res[2]
            return (out.squeeze(0), lse.squeeze(0), amax.squeeze(0)) if unbatched else (out, lse, amax)
        return res[0].squeeze(0) if unbatched else res[0]

    out, lse, amax = _triattn_reference(
        q, k, v, bias_b, keep if has_mask else None, scale=scale_f, sequence_major=sequence_major
    )
    if unbatched:
        out, lse, amax = out.squeeze(0), lse.squeeze(0), amax.squeeze(0)
    return (out, lse, amax) if return_aux else out


def biased_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    fallback: bool | None = None,
) -> torch.Tensor:
    """Output-only multi-head attention with additive pair bias (``[..., S, H, D]``)."""
    if q.ndim < 3 or k.ndim != q.ndim or k.shape != v.shape:
        raise ValueError("q, k and v must be [..., S, H, D], and k and v must match")
    batch = q.shape[:-3]
    sq, heads, width = q.shape[-3:]
    sk = k.shape[-3]
    if k.shape[:-3] != batch or k.shape[-2:] != (heads, width) or not sk or not width:
        raise ValueError("inputs must share their batch, heads and positive width, with at least one key")
    size = math.prod(batch)
    q5 = q.reshape(size, 1, sq, heads, width)
    k5 = k.to(dtype=q.dtype).reshape(size, 1, sk, heads, width)
    v5 = v.to(dtype=q.dtype).reshape(size, 1, sk, heads, width)
    bias_target = (*batch, heads, sq, sk) if batch else (1, heads, sq, sk)
    bias5 = bias.float().expand(*bias_target).reshape(size, 1, heads, sq, sk)
    if mask is None:
        mask5 = None
    else:
        mask_target = (*batch, 1, 1, sk) if batch else (1, 1, 1, sk)
        mask5 = mask.expand(*mask_target).reshape(size, 1, 1, 1, sk)
    out = triangle_attention(
        q5, k5, v5, bias5, mask=mask5, scale=scale, return_aux=False, layout="BNSHD", fallback=fallback
    )
    assert isinstance(out, torch.Tensor)
    return out.reshape(q.shape)


def _lecun_normal(shape: tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    w = torch.empty(shape, device=device, dtype=torch.float32)
    std = math.sqrt(1.0 / max(1, shape[1])) / _TRUNCNORM_STD
    torch.nn.init.trunc_normal_(w, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
    return w.to(dtype)


def _layer_norm(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float) -> torch.Tensor:
    w = None if weight is None else weight.float()
    b = None if bias is None else bias.float()
    return F.layer_norm(x.float(), (x.shape[-1],), w, b, eps).to(x.dtype)


def _trimul_reference(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    nw_in: torch.Tensor | None,
    nb_in: torch.Tensor | None,
    wp_in: torch.Tensor,
    wg_in: torch.Tensor,
    nw_out: torch.Tensor | None,
    nb_out: torch.Tensor | None,
    wp_out: torch.Tensor,
    wg_out: torch.Tensor,
    *,
    p_in_bias: torch.Tensor | None = None,
    g_in_bias: torch.Tensor | None = None,
    p_out_bias: torch.Tensor | None = None,
    g_out_bias: torch.Tensor | None = None,
    direction: str,
    eps: float,
    residual: bool,
) -> torch.Tensor:
    dtype = x.dtype
    xn = _layer_norm(x, nw_in, nb_in, eps).float()
    p = F.linear(xn, wp_in.float(), None if p_in_bias is None else p_in_bias.float())
    g = torch.sigmoid(F.linear(xn, wg_in.float(), None if g_in_bias is None else g_in_bias.float()))
    ab = p * g
    if mask is not None:
        ab = ab * mask[..., None].float()
    ab = ab.to(dtype).float()
    d_hid = wp_in.shape[0] // 2
    a, b = ab[..., :d_hid], ab[..., d_hid:]
    spec = "...ikd,...jkd->...ijd" if direction == "outgoing" else "...kid,...kjd->...ijd"
    y = torch.einsum(spec, a, b)
    y = _layer_norm(y, nw_out, nb_out, eps).float()
    gate = torch.sigmoid(F.linear(xn, wg_out.float(), None if g_out_bias is None else g_out_bias.float()))
    out = (gate * F.linear(y, wp_out.float(), None if p_out_bias is None else p_out_bias.float())).to(dtype)
    return x + out if residual else out


class _FusedTrimulFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        nw_in: torch.Tensor,
        nb_in: torch.Tensor,
        wp_in: torch.Tensor,
        wg_in: torch.Tensor,
        nw_out: torch.Tensor,
        nb_out: torch.Tensor,
        wp_out: torch.Tensor,
        wg_out: torch.Tensor,
        eps: float,
        outgoing: bool,
        residual: bool,
    ) -> torch.Tensor:
        out, *states = _mps.mps_fused_fp16_trimul_forward_with_states(
            x, mask, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out, eps,
            outgoing=outgoing, residual=residual,
        )
        ctx.save_for_backward(x, mask, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out, *states)
        ctx.eps = eps
        ctx.outgoing = outgoing
        ctx.residual = residual
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor | None, ...]:
        dout = grad_outputs[0]
        if dout is None:
            return (None,) * 13
        needs_grad = tuple(ctx.needs_input_grad[:10])
        if needs_grad[1]:
            direction = "outgoing" if ctx.outgoing else "incoming"
            grads = _recompute_backward(
                lambda *xs: _trimul_reference(*xs, direction=direction, eps=ctx.eps, residual=ctx.residual),
                ctx.saved_tensors[:10],
                needs_grad,
                (dout,),
            )
            return (*grads, None, None, None)
        grads = _mps.mps_fused_fp16_trimul_backward(
            *ctx.saved_tensors,
            dout,
            ctx.eps,
            outgoing=ctx.outgoing,
            residual=ctx.residual,
            needs_grad=needs_grad,
        )
        return (*grads, None, None, None)


def triangle_multiplicative_update(
    x: torch.Tensor,
    direction: str = "outgoing",
    mask: torch.Tensor | None = None,
    norm_in_weight: torch.Tensor | None = None,
    norm_in_bias: torch.Tensor | None = None,
    p_in_weight: torch.Tensor | None = None,
    p_in_bias: torch.Tensor | None = None,
    g_in_weight: torch.Tensor | None = None,
    g_in_bias: torch.Tensor | None = None,
    norm_out_weight: torch.Tensor | None = None,
    norm_out_bias: torch.Tensor | None = None,
    p_out_weight: torch.Tensor | None = None,
    p_out_bias: torch.Tensor | None = None,
    g_out_weight: torch.Tensor | None = None,
    g_out_bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    precision: Precision | None = None,
    *,
    residual: bool = False,
    fallback: bool | None = None,
) -> torch.Tensor:
    """Drop-in ``cuequivariance_torch.triangle_multiplicative_update``."""
    del precision  # Accepted for cuequivariance_torch API parity.
    if direction not in ("outgoing", "incoming"):
        raise ValueError(f"direction must be 'outgoing' or 'incoming', got {direction!r}")
    if x.ndim < 3 or x.shape[-3] != x.shape[-2] or not x.shape[-1]:
        raise ValueError(f"x must be [..., N, N, C] with positive C, got {x.shape}")
    n, _, d_in = x.shape[-3:]
    batch = x.shape[:-3]
    if mask is not None:
        if mask.shape[-2:] != (n, n):
            raise ValueError(f"mask must be [..., {n}, {n}], got {mask.shape}")
        batch = torch.broadcast_shapes(batch, mask.shape[:-2])
        x = x.expand(*batch, n, n, d_in)
        mask = mask.expand(*batch, n, n)

    d_out = next((w.shape[0] for w in (p_out_weight, g_out_weight) if w is not None), d_in)
    d_hid = next(
        (w.shape[0] // div for w, div in ((p_in_weight, 2), (g_in_weight, 2), (norm_out_weight, 1)) if w is not None),
        d_in,
    )
    dev, dtype = x.device, x.dtype
    wp_in = p_in_weight if p_in_weight is not None else _lecun_normal((2 * d_hid, d_in), dev, dtype)
    wg_in = g_in_weight if g_in_weight is not None else _lecun_normal((2 * d_hid, d_in), dev, dtype)
    wp_out = p_out_weight if p_out_weight is not None else _lecun_normal((d_out, d_hid), dev, dtype)
    wg_out = g_out_weight if g_out_weight is not None else _lecun_normal((d_out, d_in), dev, dtype)

    if wp_in.shape != (2 * d_hid, d_in) or wg_in.shape != (2 * d_hid, d_in):
        raise ValueError(
            f"expected input projection weight shape {(2 * d_hid, d_in)}, got {wp_in.shape} / {wg_in.shape}"
        )
    if wp_out.shape != (d_out, d_hid) or wg_out.shape != (d_out, d_in):
        raise ValueError(
            f"expected output projection weight shapes {(d_out, d_hid)} and {(d_out, d_in)}, "
            f"got {wp_out.shape} and {wg_out.shape}"
        )
    for name, arr, expected in (
        ("norm_in_weight", norm_in_weight, (d_in,)),
        ("norm_in_bias", norm_in_bias, (d_in,)),
        ("norm_out_weight", norm_out_weight, (d_hid,)),
        ("norm_out_bias", norm_out_bias, (d_hid,)),
    ):
        if arr is not None and arr.shape != expected:
            raise ValueError(f"expected {name} shape {expected}, got {arr.shape}")

    has_bias = any(b is not None for b in (p_in_bias, g_in_bias, p_out_bias, g_out_bias))
    reason = None
    if (
        x.numel() == 0
        or dtype != torch.float16
        or math.prod(batch) != 1
        or d_in != d_hid
        or d_out != d_in
        or d_in % 64 != 0
        or d_in > 512
        or has_bias
        or n * n >= 2**32
    ):
        reason = "Fused Metal FP16 TriMul requires nonempty unbatched float16 inputs with C in {64, ..., 512}"

    if _use_mps(
        (x, mask, norm_in_weight, norm_in_bias, wp_in, wg_in, norm_out_weight, norm_out_bias, wp_out, wg_out),
        fallback,
        reason,
    ):
        nw_in = torch.ones((d_in,), device=dev, dtype=torch.float32) if norm_in_weight is None else norm_in_weight
        nb_in = torch.zeros((d_in,), device=dev, dtype=torch.float32) if norm_in_bias is None else norm_in_bias
        nw_out = torch.ones((d_in,), device=dev, dtype=torch.float32) if norm_out_weight is None else norm_out_weight
        nb_out = torch.zeros((d_in,), device=dev, dtype=torch.float32) if norm_out_bias is None else norm_out_bias
        x3 = x.reshape(n, n, d_in)
        m2 = None if mask is None else mask.reshape(n, n)
        tensors = (x3, m2, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out)
        if _needs_grad(tensors):
            out = _FusedTrimulFn.apply(*tensors, float(eps), direction == "outgoing", residual)
        else:
            out = _mps.mps_fused_fp16_trimul_forward(
                *tensors, float(eps), outgoing=(direction == "outgoing"), residual=residual
            )
        return out.reshape(*batch, n, n, d_out)

    return _trimul_reference(
        x, mask, norm_in_weight, norm_in_bias, wp_in, wg_in, norm_out_weight, norm_out_bias, wp_out, wg_out,
        p_in_bias=p_in_bias, g_in_bias=g_in_bias, p_out_bias=p_out_bias, g_out_bias=g_out_bias,
        direction=direction, eps=eps, residual=residual,
    )


def _swiglu_reference(
    x: torch.Tensor,
    update: torch.Tensor | None,
    nw: torch.Tensor,
    nb: torch.Tensor,
    w12: torch.Tensor,
    w3: torch.Tensor,
    *,
    eps: float,
    residual: bool,
    matmul_dtype: torch.dtype,
) -> torch.Tensor:
    stream = x if update is None else x + update
    normed = _layer_norm(stream, nw, nb, eps).to(matmul_dtype)
    ab = F.linear(normed.float(), w12.to(matmul_dtype).float())
    a, b = ab.chunk(2, dim=-1)
    gated = (F.silu(a) * b).to(matmul_dtype)
    out = F.linear(gated.float(), w3.to(matmul_dtype).float()).to(stream.dtype)
    return stream + out if residual else out


class _FusedSwigluFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        update: torch.Tensor | None,
        nw: torch.Tensor,
        nb: torch.Tensor,
        w12: torch.Tensor,
        w3: torch.Tensor,
        eps: float,
        residual: bool,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, update, nw, nb, w12, w3)
        ctx.eps = eps
        ctx.residual = residual
        return _mps.mps_fused_fp16_swiglu_forward(x, update, nw, nb, w12, w3, eps, residual=residual)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor | None, ...]:
        dout = grad_outputs[0]
        needs = tuple(bool(n) for n in ctx.needs_input_grad[:6])
        if dout is None or not any(needs):
            return (None,) * 8
        x, update, nw, nb, w12, w3 = ctx.saved_tensors
        grads = _mps.mps_fused_fp16_swiglu_backward(
            x,
            update,
            nw,
            nb,
            w12,
            w3,
            dout,
            ctx.eps,
            residual=ctx.residual,
            needs_grad=needs,
        )
        return (*grads, None, None)


def swiglu_transition(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    w12: torch.Tensor,
    w3: torch.Tensor,
    *,
    eps: float = 1e-5,
    residual: bool = True,
    update: torch.Tensor | None = None,
    matmul_dtype: torch.dtype | None = None,
    fallback: bool | None = None,
) -> torch.Tensor:
    """Normalized SwiGLU transition on ``[..., C]`` with fused FP16 Metal kernels on MPS."""
    if not x.ndim or not x.shape[-1]:
        raise ValueError("the transition requires an input with positive channel width")
    channels = x.shape[-1]
    hidden = w3.shape[1]
    if w3.ndim != 2 or w3.shape[0] != channels or not hidden or w12.shape != (2 * hidden, channels):
        raise ValueError("weights must have shapes [2H, C] and [C, H] with positive H")
    if norm_weight.shape != (channels,) or norm_bias.shape != (channels,):
        raise ValueError("normalization weight and bias must have shape [C]")
    if update is not None and update.shape != x.shape:
        raise ValueError("the residual update must have the same shape as x")

    comp = x.dtype if matmul_dtype is None else matmul_dtype
    stream_dtype = x.dtype if update is None else torch.promote_types(x.dtype, update.dtype)
    shape = x.shape
    rows = math.prod(shape[:-1])
    fused_tiles = ((rows + 63) // 64) * (channels // 64)

    reason = None
    if (
        not rows
        or comp != torch.float16
        or stream_dtype not in _SUPPORTED_DTYPES
        or channels % 64 != 0
        or channels > 512
        or hidden % 32 != 0
        or (fallback is None and fused_tiles < 64)
        or rows >= 2**32
    ):
        reason = "Fused Metal FP16 SwiGLU requires float16 projections, C in {64, ..., 512}, and H divisible by 32"

    if _use_mps((x, update, norm_weight, norm_bias, w12, w3), fallback, reason):
        x2d = x.reshape(rows, channels)
        u2d = None if update is None else update.reshape(rows, channels)
        fuse_res = residual and stream_dtype == torch.float16
        tensors = (x2d, u2d, norm_weight, norm_bias, w12, w3)
        if _needs_grad(tensors):
            out_h = _FusedSwigluFn.apply(*tensors, float(eps), fuse_res)
        else:
            out_h = _mps.mps_fused_fp16_swiglu_forward(*tensors, float(eps), residual=fuse_res)
        if fuse_res:
            return out_h.reshape(shape)
        if residual:
            stream = x2d.to(stream_dtype) if u2d is None else (x2d.to(stream_dtype) + u2d.to(stream_dtype))
            return (stream + out_h.to(stream_dtype)).reshape(shape)
        return out_h.to(stream_dtype).reshape(shape)

    return _swiglu_reference(
        x, update, norm_weight, norm_bias, w12, w3, eps=eps, residual=residual, matmul_dtype=comp
    )
