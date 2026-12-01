"""Regression tests for the native MLX Metal frontend."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import highpairformer.mlx as hp
from tests.conftest import requires_mlx_metal

pytestmark = requires_mlx_metal


@pytest.mark.parametrize("layout", ["BNHSD", "BNSHD"])
@pytest.mark.parametrize("dtype,atol", [(mx.float32, 1e-4), (mx.float16, 2e-2), (mx.bfloat16, 4e-2)])
@pytest.mark.parametrize("masked", [False, True])
def test_triangle_attention_parity_and_vjp(layout: str, dtype: mx.Dtype, atol: float, masked: bool) -> None:
    rng = np.random.default_rng(11)
    b, n, h, s, d = 1, 4, 2, 19, 32
    q_shape = (b, n, h, s, d) if layout == "BNHSD" else (b, n, s, h, d)
    q = mx.array(rng.standard_normal(q_shape).astype(np.float32)).astype(dtype)
    k = mx.array(rng.standard_normal(q_shape).astype(np.float32)).astype(dtype)
    v = mx.array(rng.standard_normal(q_shape).astype(np.float32)).astype(dtype)
    bias = mx.array(rng.standard_normal((b, 1, h, s, s)).astype(np.float32))
    mask = mx.array((rng.random((b, n, 1, 1, s)) > 0.25).astype(np.float32)) if masked else None

    out, lse, amax = hp.triangle_attention(q, k, v, bias, mask, layout=layout, fallback=False)
    ref_out, ref_lse, ref_amax = hp.triangle_attention(q, k, v, bias, mask, layout=layout, fallback=True)
    mx.eval(out, lse, amax, ref_out, ref_lse, ref_amax)

    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref_out.astype(mx.float32)), atol=atol, rtol=atol
    )
    np.testing.assert_allclose(np.asarray(lse), np.asarray(ref_lse), atol=atol, rtol=atol)
    np.testing.assert_allclose(np.asarray(amax), np.asarray(ref_amax), atol=atol, rtol=atol)

    if dtype == mx.float32 and layout == "BNHSD":
        def loss(qa: mx.array, ka: mx.array, va: mx.array, ba: mx.array, *, fb: bool) -> mx.array:
            o, _, _ = hp.triangle_attention(qa, ka, va, ba, mask, layout=layout, fallback=fb)
            return mx.sum(o * o)

        grads_m = mx.grad(lambda qa, ka, va, ba: loss(qa, ka, va, ba, fb=False), argnums=(0, 1, 2, 3))(q, k, v, bias)
        grads_r = mx.grad(lambda qa, ka, va, ba: loss(qa, ka, va, ba, fb=True), argnums=(0, 1, 2, 3))(q, k, v, bias)
        mx.eval(*grads_m, *grads_r)
        for gm, gr in zip(grads_m, grads_r, strict=True):
            np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("masked", [False, True])
def test_biased_attention_parity_and_vjp(masked: bool) -> None:
    rng = np.random.default_rng(23)
    b, s, h, d = 2, 23, 4, 32
    q = mx.array(rng.standard_normal((b, s, h, d)).astype(np.float32)).astype(mx.float16)
    k = mx.array(rng.standard_normal((b, s, h, d)).astype(np.float32)).astype(mx.float16)
    v = mx.array(rng.standard_normal((b, s, h, d)).astype(np.float32)).astype(mx.float16)
    bias = mx.array(rng.standard_normal((b, h, s, s)).astype(np.float32))
    mask = mx.array((rng.random((b, 1, 1, s)) > 0.2).astype(np.float32)) if masked else None

    out = hp.biased_attention(q, k, v, bias, mask, fallback=False)
    ref = hp.biased_attention(q, k, v, bias, mask, fallback=True)
    mx.eval(out, ref)
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=2e-2, rtol=2e-2
    )

    q32, k32, v32 = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)

    def attn_loss(a: mx.array, b_: mx.array, c: mx.array, bi: mx.array, *, fb: bool) -> mx.array:
        return mx.sum(hp.biased_attention(a, b_, c, bi, mask, fallback=fb))

    gm = mx.grad(lambda a, b_, c, bi: attn_loss(a, b_, c, bi, fb=False), argnums=(0, 1, 2, 3))(q32, k32, v32, bias)
    gr = mx.grad(lambda a, b_, c, bi: attn_loss(a, b_, c, bi, fb=True), argnums=(0, 1, 2, 3))(q32, k32, v32, bias)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b_), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
@pytest.mark.parametrize("dtype,atol", [(mx.float16, 3e-2), (mx.bfloat16, 5e-2), (mx.float32, 2e-3)])
@pytest.mark.parametrize("residual", [False, True])
def test_trimul_parity(direction: str, dtype: mx.Dtype, atol: float, residual: bool) -> None:
    rng = np.random.default_rng(37)
    n, c = 37, 64
    scale = 1.0 / np.sqrt(c)
    x = mx.array(rng.standard_normal((n, n, c)).astype(np.float32)).astype(dtype)
    mask = mx.array((rng.random((n, n)) > 0.2).astype(np.float32))
    kwargs = {
        "direction": direction,
        "mask": mask,
        "norm_in_weight": mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32)),
        "norm_in_bias": mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1),
        "p_in_weight": mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(dtype),
        "g_in_weight": mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(dtype),
        "norm_out_weight": mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32)),
        "norm_out_bias": mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1),
        "p_out_weight": mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(dtype),
        "g_out_weight": mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(dtype),
        "residual": residual,
    }
    out = hp.triangle_multiplicative_update(x, **kwargs, fallback=False)
    ref = hp.triangle_multiplicative_update(x, **kwargs, fallback=True)
    mx.eval(out, ref)
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=atol, rtol=atol
    )


def test_trimul_fp16_bmm_overflow_safe() -> None:
    """Contracted BMM sums exceeding FP16 max (65504) must stay finite via FP32 accumulation."""
    n, c = 64, 64
    x = mx.ones((n, n, c), dtype=mx.float16)
    x = x.at[0, 0, 0].add(mx.array(1.0, mx.float16))
    nw = mx.ones((c,), dtype=mx.float32) * 40.0
    nb = mx.ones((c,), dtype=mx.float32) * 40.0
    wp = mx.ones((2 * c, c), dtype=mx.float16) * mx.array(0.5, mx.float16)
    wg = mx.ones((2 * c, c), dtype=mx.float16) * mx.array(0.5, mx.float16)
    w_out = mx.ones((c, c), dtype=mx.float16) * mx.array(0.01, mx.float16)

    out = hp.triangle_multiplicative_update(
        x,
        direction="outgoing",
        norm_in_weight=nw,
        norm_in_bias=nb,
        p_in_weight=wp,
        g_in_weight=wg,
        norm_out_weight=mx.ones((c,), dtype=mx.float32),
        norm_out_bias=mx.zeros((c,), dtype=mx.float32),
        p_out_weight=w_out,
        g_out_weight=w_out,
        fallback=False,
    )
    mx.eval(out)
    assert np.all(np.isfinite(np.asarray(out.astype(mx.float32))))


def test_trimul_weight_shape_validation_and_vjp() -> None:
    rng = np.random.default_rng(77)
    n, c = 17, 64
    x = mx.array(rng.standard_normal((n, n, c)).astype(np.float32)).astype(mx.float16)
    bad_w = mx.zeros((4 * c, c), dtype=mx.float16)
    good_w = mx.zeros((c, c), dtype=mx.float16)
    with pytest.raises(ValueError, match="expected input projection weight shape"):
        hp.triangle_multiplicative_update(
            x, p_in_weight=bad_w, g_in_weight=bad_w, p_out_weight=good_w, g_out_weight=good_w, fallback=False
        )

    scale = 1.0 / np.sqrt(c)
    wp_in = mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(mx.float16)
    wg_in = mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(mx.float16)
    wp_out = mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(mx.float16)
    wg_out = mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(mx.float16)

    def loss(a: mx.array, *, fb: bool) -> mx.array:
        y = hp.triangle_multiplicative_update(
            a, p_in_weight=wp_in, g_in_weight=wg_in, p_out_weight=wp_out, g_out_weight=wg_out, fallback=fb
        )
        return mx.sum(y.astype(mx.float32))

    gm = mx.grad(lambda a: loss(a, fb=False))(x)
    gr = mx.grad(lambda a: loss(a, fb=True))(x)
    mx.eval(gm, gr)
    np.testing.assert_allclose(
        np.asarray(gm.astype(mx.float32)), np.asarray(gr.astype(mx.float32)), atol=2e-2, rtol=2e-2
    )


@pytest.mark.parametrize("dtype,atol", [(mx.float16, 3e-2), (mx.bfloat16, 5e-2), (mx.float32, 1e-3)])
@pytest.mark.parametrize("with_update", [False, True])
@pytest.mark.parametrize("residual", [False, True])
def test_swiglu_transition_parity_and_vjp(dtype: mx.Dtype, atol: float, with_update: bool, residual: bool) -> None:
    rng = np.random.default_rng(53)
    m, c, h = 73, 64, 128
    scale = 1.0 / np.sqrt(c)
    x = mx.array(rng.standard_normal((m, c)).astype(np.float32)).astype(dtype)
    upd = mx.array(rng.standard_normal((m, c)).astype(np.float32)).astype(dtype) if with_update else None
    nw = mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb = mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    w12 = mx.array((rng.standard_normal((2 * h, c)) * scale).astype(np.float32)).astype(dtype)
    w3 = mx.array((rng.standard_normal((c, h)) * (1.0 / np.sqrt(h))).astype(np.float32)).astype(dtype)

    out = hp.swiglu_transition(x, nw, nb, w12, w3, residual=residual, update=upd, fallback=False)
    ref = hp.swiglu_transition(x, nw, nb, w12, w3, residual=residual, update=upd, fallback=True)
    mx.eval(out, ref)
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=atol, rtol=atol
    )

    if dtype == mx.float16 and not with_update and residual:
        def swiglu_loss(a: mx.array, m12: mx.array, m3: mx.array, *, fb: bool) -> mx.array:
            return mx.sum(hp.swiglu_transition(a, nw, nb, m12, m3, fallback=fb).astype(mx.float32))

        gm = mx.grad(lambda a, m12, m3: swiglu_loss(a, m12, m3, fb=False), argnums=(0, 1, 2))(x, w12, w3)
        gr = mx.grad(lambda a, m12, m3: swiglu_loss(a, m12, m3, fb=True), argnums=(0, 1, 2))(x, w12, w3)
        mx.eval(*gm, *gr)
        for a, b_ in zip(gm, gr, strict=True):
            np.testing.assert_allclose(
                np.asarray(a.astype(mx.float32)), np.asarray(b_.astype(mx.float32)), atol=1e-1, rtol=5e-2
            )
