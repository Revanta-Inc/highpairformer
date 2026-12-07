"""Regression tests for the native MLX Metal frontend."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import highpairformer.mlx as hp
from highpairformer.mlx import _tensorops
from tests.conftest import requires_mlx_metal

pytestmark = requires_mlx_metal


@pytest.mark.parametrize(
    "dtype,scale_shape", [(mx.float32, (2, 1, 31)), (mx.bfloat16, (2, 1, 31)), (mx.float32, (31,))]
)
def test_adaptive_layer_norm_broadcast_conditioning(dtype, scale_shape):
    rng = np.random.default_rng(91)
    x = mx.array(rng.normal(size=(2, 5, 31)).astype(np.float32)).astype(dtype)
    scale = mx.array(rng.normal(size=scale_shape).astype(np.float32))
    shift = mx.array(rng.normal(size=31).astype(np.float32))
    cotangent = mx.array(rng.normal(size=x.shape).astype(np.float32))
    eps = 2e-4

    def reference(x, scale, shift):
        xf = x.astype(mx.float32)
        centered = xf - mx.mean(xf, axis=-1, keepdims=True)
        normalized = centered * mx.rsqrt(mx.mean(mx.square(centered), axis=-1, keepdims=True) + eps)
        return normalized.astype(x.dtype) * scale + shift

    def actual(x, scale, shift):
        return hp.adaptive_layer_norm(x, scale, shift, eps=eps)

    got, expected = actual(x, scale, shift), reference(x, scale, shift)
    _, grad = mx.vjp(actual, (x, scale, shift), (cotangent,))
    _, expected_grad = mx.vjp(reference, (x, scale, shift), (cotangent,))
    assert got.shape == x.shape and got.dtype == mx.float32
    tol = 3e-5 if dtype == mx.float32 else 2e-2
    for a, b in zip((got, *grad), (expected, *expected_grad), strict=True):
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), np.asarray(b.astype(mx.float32)), atol=tol, rtol=tol
        )


def test_adaptive_layer_norm_rejects_conditioning_that_expands_input():
    with pytest.raises(ValueError, match="broadcast"):
        hp.adaptive_layer_norm(mx.ones((1, 3, 8)), mx.ones((2, 3, 8)), mx.zeros((8,)))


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


@pytest.mark.parametrize(("width", "layout"), [(31, "BNSHD"), (32, "BNSHD"), (64, "BNSHD"), (64, "BNHSD")])
def test_triangle_attention_offset_and_rectangular_tail(width: int, layout: str) -> None:
    rng = np.random.default_rng(81)

    def tensor(length: int) -> mx.array:
        shape = (2, 3, length, 2, width)
        storage = mx.array(rng.standard_normal(1 + np.prod(shape)).astype(np.float32))
        array = storage[1:].reshape(shape)
        return array if layout == "BNSHD" else array.swapaxes(2, 3)

    q, k, v = tensor(65), tensor(35), tensor(35)
    bias = mx.array(rng.standard_normal((1, 1, 2, 65, 35)).astype(np.float32))
    mask = mx.array(rng.random((2, 3, 1, 1, 35)) > 0.3)
    mask[:, 0] = False
    metal = hp.triangle_attention(q, k, v, bias, mask, layout=layout, fallback=False)
    reference = hp.triangle_attention(q, k, v, bias, mask, layout=layout, fallback=True)
    for actual, expected in zip(metal, reference, strict=True):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(not _tensorops.supported_os(), reason="TensorOps requires macOS 26.3 or later")
@pytest.mark.parametrize(
    "layout,dtype,width,sq,sk,step,masked",
    [
        ("BNSHD", mx.float16, 32, 96, 64, 1, True),
        ("BNHSD", mx.float16, 32, 64, 96, 2, False),
        ("BNSHD", mx.bfloat16, 31, 35, 69, 2, True),
        ("BNHSD", mx.float16, 64, 49, 65, 1, True),
    ],
)
def test_tensorops_softmax_tiles(
    layout: str, dtype: mx.Dtype, width: int, sq: int, sk: int, step: int, masked: bool
) -> None:
    rng = np.random.default_rng(83)

    def operand(length: int) -> mx.array:
        shape = (1, 2, length, 2, width * step) if layout == "BNSHD" else (1, 2, 2, length, width * step)
        storage = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dtype)
        mx.eval(storage)
        return storage[..., step - 1 :: step]

    q, k, v = operand(sq), operand(sk), operand(sk)
    bias = mx.array(rng.standard_normal((1, 1, 2, sq, sk)).astype(np.float32))
    bias[..., -1] += 8  # Force a new softmax maximum in the final key tile.
    bias[..., 0, 0] = float("nan")
    mask = None
    if masked:
        mask = mx.array(rng.random((1, 2, 1, 1, sk)) > 0.2)
        mask[:, 0] = False
        mask[:, 1, ..., 0] = True
        mask[:, 1, ..., -1] = True

    actual = hp.triangle_attention(q, k, v, bias, mask, layout=layout, backend="tensorops")
    expected = hp.triangle_attention(q, k, v, bias, mask, layout=layout, fallback=True)
    tol = 2e-2 if dtype == mx.bfloat16 else 2e-3
    for got, ref in zip(actual, expected, strict=True):
        np.testing.assert_allclose(
            np.asarray(got.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=tol, rtol=tol
        )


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


@pytest.mark.parametrize("dtype,c,masked", [(mx.float32, 64, True), (mx.bfloat16, 128, True), (mx.float32, 256, False)])
def test_trimul_packed_tail_and_projection_gradients(dtype: mx.Dtype, c: int, masked: bool) -> None:
    rng = np.random.default_rng(83)
    n = 35
    x = mx.array(rng.standard_normal((1, n, n, c)).astype(np.float32)).astype(dtype)
    mask = mx.array(rng.uniform(0, 1, (2, n, n)).astype(np.float32)) if masked else None
    wp, wg, po, go = [
        mx.array((rng.standard_normal((out, c)) * c**-0.5).astype(np.float32)) for out in (2 * c, 2 * c, c, c)
    ]
    nw = mx.array(rng.uniform(0.8, 1.2, c).astype(np.float32))
    nb = mx.array(rng.normal(0, 0.1, c).astype(np.float32))

    def update(x, wp, nw, *, fallback):
        return hp.triangle_multiplicative_update(
            x, direction="incoming", mask=mask, p_in_weight=wp, g_in_weight=wg, p_out_weight=po, g_out_weight=go,
            norm_out_weight=nw, norm_out_bias=nb, eps=3e-4, residual=True, fallback=fallback,
        )

    got, ref = (update(x, wp, nw, fallback=flag).astype(mx.float32) for flag in (False, True))
    tol = 3e-2 if dtype == mx.bfloat16 else 4e-5
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=tol, rtol=tol)
    if c == 64:
        cotangent = mx.array(rng.standard_normal(ref.shape).astype(np.float32))
        for got_grad, ref_grad in zip(
            mx.vjp(lambda x, wp, nw: update(x, wp, nw, fallback=False), (x, wp, nw), (cotangent,))[1],
            mx.vjp(lambda x, wp, nw: update(x, wp, nw, fallback=True), (x, wp, nw), (cotangent,))[1],
            strict=True,
        ):
            np.testing.assert_allclose(np.asarray(got_grad), np.asarray(ref_grad), atol=2e-3, rtol=3e-4)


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


@pytest.mark.parametrize(("m", "c", "h", "expect_fused"), [(1024, 256, 512, False), (2048, 128, 512, True)])
def test_swiglu_fp16_dispatch_parity_and_vjp(
    monkeypatch: pytest.MonkeyPatch, m: int, c: int, h: int, expect_fused: bool
) -> None:
    from highpairformer.mlx import swiglu as swiglu_mod

    calls = 0
    orig = swiglu_mod._fused_fp16_swiglu

    def spy(has_update: bool, residual: bool):
        nonlocal calls
        calls += 1
        return orig(has_update, residual)

    monkeypatch.setattr(swiglu_mod, "_fused_fp16_swiglu", spy)
    rng = np.random.default_rng(71 + c)
    scale = 1.0 / np.sqrt(c)
    x = mx.array(rng.standard_normal((m, c)).astype(np.float32)).astype(mx.float16)
    upd = mx.array(rng.standard_normal((m, c)).astype(np.float32)).astype(mx.float16)
    nw = mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb = mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    w12 = mx.array((rng.standard_normal((2 * h, c)) * scale).astype(np.float32)).astype(mx.float16)
    w3 = mx.array((rng.standard_normal((c, h)) * (1.0 / np.sqrt(h))).astype(np.float32)).astype(mx.float16)

    out = hp.swiglu_transition(x, nw, nb, w12, w3, residual=True, update=upd, fallback=False)
    ref = hp.swiglu_transition(x, nw, nb, w12, w3, residual=True, update=upd, fallback=True)
    mx.eval(out, ref)
    assert calls == (1 if expect_fused else 0)
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=4e-2, rtol=4e-2
    )

    def loss(a: mx.array, m12: mx.array, m3: mx.array, *, fb: bool) -> mx.array:
        return mx.sum(hp.swiglu_transition(a, nw, nb, m12, m3, fallback=fb).astype(mx.float32))

    gm = mx.grad(lambda a, m12, m3: loss(a, m12, m3, fb=False), argnums=(0, 1, 2))(x, w12, w3)
    gr = mx.grad(lambda a, m12, m3: loss(a, m12, m3, fb=True), argnums=(0, 1, 2))(x, w12, w3)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), np.asarray(b_.astype(mx.float32)), atol=1e-1, rtol=5e-2
        )


def test_trimul_dynamic_caching_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from highpairformer.kernels.metal._device import apple_gpu_capabilities
    from highpairformer.mlx import _metal, trimul

    project_calls = 0
    orig_project = trimul._project_pack

    def spy_project(*args, **kwargs):
        nonlocal project_calls
        project_calls += 1
        return orig_project(*args, **kwargs)

    monkeypatch.setattr(trimul, "_project_pack", spy_project)
    rng = np.random.default_rng(79)
    n, c = 32, 64
    x = mx.array(rng.standard_normal((n, n, c)).astype(np.float32))
    scale = 1.0 / np.sqrt(c)
    ws = {
        "p_in_weight": mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)),
        "g_in_weight": mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)),
        "p_out_weight": mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)),
        "g_out_weight": mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)),
    }

    monkeypatch.setattr(_metal, "gpu_capabilities", lambda: apple_gpu_capabilities("applegpu_g14g"))
    out_m2 = hp.triangle_multiplicative_update(x, **ws, fallback=False)
    assert project_calls == 1
    monkeypatch.setattr(_metal, "gpu_capabilities", lambda: apple_gpu_capabilities("applegpu_g15s"))
    out_m3 = hp.triangle_multiplicative_update(x, **ws, fallback=False)
    assert project_calls == 1
    mx.eval(out_m2, out_m3)
    np.testing.assert_allclose(np.asarray(out_m2), np.asarray(out_m3), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("direction,masked,residual", [("outgoing", True, True), ("incoming", False, False)])
def test_trimul_dynamic_caching_bf16_fused_parity_and_vjp(
    monkeypatch: pytest.MonkeyPatch, direction: str, masked: bool, residual: bool
) -> None:
    from highpairformer.kernels.metal._device import apple_gpu_capabilities
    from highpairformer.mlx import _metal, trimul

    monkeypatch.setattr(_metal, "gpu_capabilities", lambda: apple_gpu_capabilities("applegpu_g15s"))
    fused_calls = 0
    orig_fused = trimul._fused_16bit_trimul

    def spy_fused(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(trimul, "_fused_16bit_trimul", spy_fused)
    rng = np.random.default_rng(83)
    n, c = 65, 64
    scale = 1.0 / np.sqrt(c)
    x = mx.array(rng.standard_normal((n, n, c)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    mask = mx.array((rng.random((n, n)) > 0.2).astype(np.float32)) if masked else None
    nw = mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb = mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    wpi = mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(mx.bfloat16)
    wgi = mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(mx.bfloat16)
    wpo = mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(mx.bfloat16)
    wgo = mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(mx.bfloat16)

    out = hp.triangle_multiplicative_update(
        x, direction=direction, mask=mask,
        norm_in_weight=nw, norm_in_bias=nb, p_in_weight=wpi, g_in_weight=wgi,
        norm_out_weight=nw, norm_out_bias=nb, p_out_weight=wpo, g_out_weight=wgo,
        residual=residual, fallback=False,
    )
    ref = hp.triangle_multiplicative_update(
        x, direction=direction, mask=mask,
        norm_in_weight=nw, norm_in_bias=nb, p_in_weight=wpi, g_in_weight=wgi,
        norm_out_weight=nw, norm_out_bias=nb, p_out_weight=wpo, g_out_weight=wgo,
        residual=residual, fallback=True,
    )
    mx.eval(out, ref)
    assert fused_calls == 1
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=5e-2, rtol=5e-2
    )

    def loss(inp: mx.array, po: mx.array, *, fb: bool) -> mx.array:
        return mx.sum(
            hp.triangle_multiplicative_update(
                inp, direction=direction, mask=mask,
                norm_in_weight=nw, norm_in_bias=nb, p_in_weight=wpi, g_in_weight=wgi,
                norm_out_weight=nw, norm_out_bias=nb, p_out_weight=po, g_out_weight=wgo,
                residual=residual, fallback=fb,
            ).astype(mx.float32)
        )

    gm = mx.grad(lambda inp, po: loss(inp, po, fb=False), argnums=(0, 1))(x, wpo)
    gr = mx.grad(lambda inp, po: loss(inp, po, fb=True), argnums=(0, 1))(x, wpo)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        got = np.asarray(a.astype(mx.float32))
        want = np.asarray(b_.astype(mx.float32))
        assert np.max(np.abs(got - want)) <= 2e-2 * max(1.0, float(np.max(np.abs(want))))


@pytest.mark.parametrize("c", [384, 512])
@pytest.mark.parametrize("direction,masked,residual", [("outgoing", True, True), ("incoming", False, False)])
def test_trimul_static_gpu_wide_bf16_steel_parity_and_vjp(
    monkeypatch: pytest.MonkeyPatch, c: int, direction: str, masked: bool, residual: bool
) -> None:
    from highpairformer.kernels.metal._device import apple_gpu_capabilities
    from highpairformer.mlx import _metal, trimul

    monkeypatch.setattr(_metal, "gpu_capabilities", lambda: apple_gpu_capabilities("applegpu_g13s"))
    assert trimul._trimul_backend(mx.bfloat16, 33, c) == "metal_steel_bf16"

    rng = np.random.default_rng(91 + c)
    n = 33
    scale = 1.0 / np.sqrt(c)
    x = mx.array(rng.standard_normal((n, n, c)).astype(np.float32) * 0.5).astype(mx.bfloat16)
    mask = mx.array((rng.random((n, n)) > 0.2).astype(np.float32)) if masked else None
    nw = mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb = mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    wpi = mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(mx.bfloat16)
    wgi = mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(mx.bfloat16)
    wpo = mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(mx.bfloat16)
    wgo = mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(mx.bfloat16)

    out = hp.triangle_multiplicative_update(
        x, direction=direction, mask=mask,
        norm_in_weight=nw, norm_in_bias=nb, p_in_weight=wpi, g_in_weight=wgi,
        norm_out_weight=nw, norm_out_bias=nb, p_out_weight=wpo, g_out_weight=wgo,
        residual=residual, fallback=False,
    )
    ref = hp.triangle_multiplicative_update(
        x, direction=direction, mask=mask,
        norm_in_weight=nw, norm_in_bias=nb, p_in_weight=wpi, g_in_weight=wgi,
        norm_out_weight=nw, norm_out_bias=nb, p_out_weight=wpo, g_out_weight=wgo,
        residual=residual, fallback=True,
    )
    mx.eval(out, ref)
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=6e-2, rtol=5e-2
    )

    if c == 384 and direction == "outgoing":
        def loss(inp: mx.array, po: mx.array, *, fb: bool) -> mx.array:
            return mx.sum(
                hp.triangle_multiplicative_update(
                    inp, direction=direction, mask=mask,
                    norm_in_weight=nw, norm_in_bias=nb, p_in_weight=wpi, g_in_weight=wgi,
                    norm_out_weight=nw, norm_out_bias=nb, p_out_weight=po, g_out_weight=wgo,
                    residual=residual, fallback=fb,
                ).astype(mx.float32)
            )

        gm = mx.grad(lambda inp, po: loss(inp, po, fb=False), argnums=(0, 1))(x, wpo)
        gr = mx.grad(lambda inp, po: loss(inp, po, fb=True), argnums=(0, 1))(x, wpo)
        mx.eval(*gm, *gr)
        for a, b_ in zip(gm, gr, strict=True):
            got = np.asarray(a.astype(mx.float32))
            want = np.asarray(b_.astype(mx.float32))
            assert np.max(np.abs(got - want)) <= 2e-2 * max(1.0, float(np.max(np.abs(want))))


def test_production_trimul_dispatch_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every production 16-bit pair width must hit a fast Metal path on M1-M5+ (never FP32 metal_pack)."""
    from highpairformer.kernels.metal._device import apple_gpu_capabilities
    from highpairformer.mlx import _metal, trimul

    widths = (64, 128, 256, 384, 512)
    for arch in ("applegpu_g13s", "applegpu_g14g", "applegpu_g15s", "applegpu_g16s"):
        caps = apple_gpu_capabilities(arch)
        monkeypatch.setattr(_metal, "gpu_capabilities", lambda c=caps: c)
        for c in widths:
            assert trimul._trimul_backend(mx.float16, 256, c) == "metal_fused_fp16"
            bf16_be = trimul._trimul_backend(mx.bfloat16, 256, c)
            assert bf16_be != "metal_pack", f"unexpected FP32 fallback for {arch} bf16 c={c}"
            if caps.dynamic_caching:
                assert bf16_be == "metal_fused_bf16"
            elif c < 256:
                assert bf16_be == "metal_fused_project"
            else:
                assert bf16_be == "metal_steel_bf16"


def test_large_buffer_dispatch_allows_over_32bit_elements() -> None:
    """Custom Metal kernels must not reject buffers exceeding 2**32 elements (lazy dispatch check)."""
    # SwiGLU: (2900, 2900, 128) -> hidden=512 has gated > 2**32 and 2*hidden > 2**33 elements.
    x_sw = mx.zeros((2900, 2900, 128), dtype=mx.float16)
    nw128 = mx.ones((128,), dtype=mx.float32)
    nb128 = mx.zeros((128,), dtype=mx.float32)
    w12 = mx.zeros((1024, 128), dtype=mx.float16)
    w3 = mx.zeros((128, 512), dtype=mx.float16)
    y_sw = hp.swiglu_transition(x_sw, nw128, nb128, w12, w3, fallback=False)
    assert y_sw.shape == (2900, 2900, 128)

    # TriMul: (2056, 2056, 512) has packed > 2**32 and 4*x.size > 2**33 elements.
    x_tm = mx.zeros((2056, 2056, 512), dtype=mx.float16)
    nw512 = mx.ones((512,), dtype=mx.float32)
    nb512 = mx.zeros((512,), dtype=mx.float32)
    w2 = mx.zeros((1024, 512), dtype=mx.float16)
    w1 = mx.zeros((512, 512), dtype=mx.float16)
    y_tm = hp.triangle_multiplicative_update(
        x_tm,
        norm_in_weight=nw512,
        norm_in_bias=nb512,
        p_in_weight=w2,
        g_in_weight=w2,
        norm_out_weight=nw512,
        norm_out_bias=nb512,
        p_out_weight=w1,
        g_out_weight=w1,
        fallback=False,
    )
    assert y_tm.shape == (2056, 2056, 512)

    # Triangle & biased attention: q.size > 2**32 elements.
    q_ta = mx.zeros((1, 131080, 2, 256, 64), dtype=mx.float16)
    bias_ta = mx.zeros((1, 1, 2, 256, 256), dtype=mx.float32)
    y_ta, lse_ta, amax_ta = hp.triangle_attention(q_ta, q_ta, q_ta, bias_ta, fallback=False)
    assert y_ta.shape == q_ta.shape and lse_ta.shape == amax_ta.shape == (1, 131080, 2, 256, 1)

    q_ba = mx.zeros((131080, 256, 2, 64), dtype=mx.float16)
    bias_ba = mx.zeros((131080, 2, 256, 256), dtype=mx.float32)
    y_ba = hp.biased_attention(q_ba, q_ba, q_ba, bias_ba, fallback=False)
    assert y_ba.shape == q_ba.shape


@pytest.mark.skipif(
    not mx.metal.is_available() or int(mx.device_info(mx.gpu).get("memory_size", 0)) < 32 * 1024**3,
    reason="requires >= 32 GiB unified memory to materialize >2^32 element buffers",
)
def test_metal_kernels_64bit_element_indexing() -> None:
    """Verify exact GPU reads/writes past the 2**32 element boundary without 32-bit wraparound."""
    import gc

    from highpairformer.mlx import swiglu, trimul

    rows, c = (1 << 23) + 16, 512  # 4,294,975,488 elements (> 2^32)
    x = mx.zeros((rows, c), dtype=mx.float16)
    tail = mx.arange(c, dtype=mx.float16) * mx.array(0.01, mx.float16)
    x = x.at[-4:].add(tail)
    nw = mx.ones((c,), dtype=mx.float32) * 1.5
    nb = mx.ones((c,), dtype=mx.float32) * 0.25
    eps = mx.array([1e-5], dtype=mx.float32)
    mx.eval(x, nw, nb, eps)

    y = trimul.ln_half(x, nw, nb, eps)
    mx.eval(y)
    ref_tail = mx.fast.layer_norm(x[-4:].astype(mx.float32), nw, nb, 1e-5).astype(mx.float16)
    ref_head = mx.fast.layer_norm(x[:4].astype(mx.float32), nw, nb, 1e-5).astype(mx.float16)
    mx.eval(ref_tail, ref_head)
    np.testing.assert_allclose(
        np.asarray(y[-4:].astype(mx.float32)), np.asarray(ref_tail.astype(mx.float32)), atol=1e-2, rtol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(y[:4].astype(mx.float32)), np.asarray(ref_head.astype(mx.float32)), atol=1e-2, rtol=1e-2
    )
    del x, y, ref_tail, ref_head
    gc.collect()
    mx.clear_cache()

    gate_rows, width = (1 << 22) + 16, 1024  # 4,294,983,680 input elements (> 2^32)
    ab = mx.zeros((gate_rows, width), dtype=mx.float16)
    row_v = mx.linspace(-1.0, 1.0, width, dtype=mx.float16)
    ab = ab.at[-4:].add(row_v)
    mx.eval(ab)

    gated = swiglu._gate()(ab)
    mx.eval(gated)
    ref_g_tail = swiglu._gate_reference(ab[-4:])
    ref_g_head = swiglu._gate_reference(ab[:4])
    mx.eval(ref_g_tail, ref_g_head)
    np.testing.assert_allclose(
        np.asarray(gated[-4:].astype(mx.float32)), np.asarray(ref_g_tail.astype(mx.float32)), atol=1e-2, rtol=1e-2
    )
    np.testing.assert_allclose(
        np.asarray(gated[:4].astype(mx.float32)), np.asarray(ref_g_head.astype(mx.float32)), atol=1e-2, rtol=1e-2
    )
    del ab, gated, ref_g_tail, ref_g_head
    gc.collect()
    mx.clear_cache()


@pytest.mark.parametrize("bias_shape", [(1, 4, 32, 32), (4, 32, 32)])
def test_biased_attention_broadcast_batch_and_chunked_fallback(bias_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(121)
    q = mx.array(rng.standard_normal((8, 32, 4, 32)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((8, 32, 4, 32)).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((8, 32, 4, 32)).astype(np.float32)).astype(mx.bfloat16)
    bias = mx.array(rng.standard_normal(bias_shape).astype(np.float32))
    mask = mx.array((rng.random((8, 1, 1, 32)) > 0.2).astype(np.float32))
    mx.eval(q, k, v, bias, mask)

    out = hp.biased_attention(q, k, v, bias, mask, fallback=False)
    ref = hp.biased_attention(q, k, v, bias, mask, fallback=True)
    mx.eval(out, ref)
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=3e-2, rtol=3e-2
    )

    # 5D batch with mixed broadcast/non-broadcast bias prefix: q=(2, 4, 32, 4, 32), bias=(4, 1, 4, 32, 32)
    q5 = mx.array(rng.standard_normal((2, 4, 3, 16, 4, 32)).astype(np.float32)).astype(mx.float16)
    b5 = mx.array(rng.standard_normal((4, 1, 4, 16, 16)).astype(np.float32))
    o5_m = hp.biased_attention(q5, q5, q5, b5, fallback=False)
    o5_r = hp.biased_attention(q5, q5, q5, b5, fallback=True)
    mx.eval(o5_m, o5_r)
    np.testing.assert_allclose(
        np.asarray(o5_m.astype(mx.float32)), np.asarray(o5_r.astype(mx.float32)), atol=2e-2, rtol=2e-2
    )

    # VJP with broadcast bias must reduce gradients back to bias.shape cleanly.
    q32, k32, v32 = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    gm = mx.grad(lambda bi: mx.sum(hp.biased_attention(q32, k32, v32, bi, mask, fallback=False)))(bias)
    gr = mx.grad(lambda bi: mx.sum(hp.biased_attention(q32, k32, v32, bi, mask, fallback=True)))(bias)
    mx.eval(gm, gr)
    assert gm.shape == bias.shape
    np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("channels", [768, 1024])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_swiglu_wide_channels_and_up_gate_parity(channels: int, dtype: mx.Dtype) -> None:
    from highpairformer.mlx import swiglu

    rng = np.random.default_rng(131 + channels)
    rows, hidden = 77, channels * 2
    x = mx.array(rng.standard_normal((rows, channels)).astype(np.float32) * 0.5).astype(dtype)
    nw = mx.array(rng.uniform(0.8, 1.2, (channels,)).astype(np.float32))
    nb = mx.array(rng.standard_normal((channels,)).astype(np.float32) * 0.1)
    w12 = mx.array((rng.standard_normal((2 * hidden, channels)) * (channels**-0.5)).astype(np.float32)).astype(dtype)
    w3 = mx.array((rng.standard_normal((channels, hidden)) * (hidden**-0.5)).astype(np.float32)).astype(dtype)
    mx.eval(x, nw, nb, w12, w3)

    out_m = hp.swiglu_transition(x, nw, nb, w12, w3, residual=True, matmul_dtype=dtype, fallback=False)
    out_r = hp.swiglu_transition(x, nw, nb, w12, w3, residual=True, matmul_dtype=dtype, fallback=True)
    mx.eval(out_m, out_r)
    tol = 6e-2 if dtype == mx.bfloat16 else 2e-2
    np.testing.assert_allclose(
        np.asarray(out_m.astype(mx.float32)), np.asarray(out_r.astype(mx.float32)), atol=tol, rtol=tol
    )

    # Directly verify fused _up_gate_16bit (both NativeTile=True and False) on non-multiple-of-64 rows.
    native = dtype == mx.float16
    g_m = swiglu._up_gate_16bit(dtype, native)(x, w12)
    g_r = swiglu._gate_reference(x @ w12.T)
    mx.eval(g_m, g_r)
    np.testing.assert_allclose(
        np.asarray(g_m.astype(mx.float32)), np.asarray(g_r.astype(mx.float32)), atol=tol, rtol=tol
    )


@pytest.mark.parametrize("layout", ["BNHSD", "BNSHD"])
@pytest.mark.parametrize("masked", [False, True])
def test_triangle_attention_output_only_parity(layout: str, masked: bool) -> None:
    from highpairformer.mlx.triattn import _triangle_attention_output_only

    rng = np.random.default_rng(141)
    q_shape = (1, 5, 19, 4, 32) if layout == "BNSHD" else (1, 5, 4, 19, 32)
    q = mx.array(rng.standard_normal(q_shape).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal(q_shape).astype(np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal(q_shape).astype(np.float32)).astype(mx.bfloat16)
    bias = mx.array(rng.standard_normal((1, 1, 4, 19, 19)).astype(np.float32))
    mask = mx.array((rng.random((1, 5, 1, 1, 19)) > 0.2).astype(np.float32)) if masked else None

    out_only = _triangle_attention_output_only(q, k, v, bias, mask, layout=layout, fallback=False)
    out_full, _, _ = hp.triangle_attention(q, k, v, bias, mask, layout=layout, fallback=False)
    mx.eval(out_only, out_full)
    np.testing.assert_allclose(
        np.asarray(out_only.astype(mx.float32)), np.asarray(out_full.astype(mx.float32)), atol=1e-3, rtol=1e-3
    )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_attention_d32_nan_inf_scale_and_unaligned_offset(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(151)

    # 1. All-NaN row (both sk=1 tail and sk=32 FullTiles) + +inf bias row must match reference amax/lse.
    for sq, sk in ((8, 1), (64, 32)):
        q = mx.array(rng.standard_normal((1, 2, sq, 2, 32)).astype(np.float32) * 0.5).astype(dtype)
        k = mx.array(rng.standard_normal((1, 2, sk, 2, 32)).astype(np.float32) * 0.5).astype(dtype)
        v = mx.array(rng.standard_normal((1, 2, sk, 2, 32)).astype(np.float32) * 0.5).astype(dtype)
        # Odd-offset contiguous bias storage tests alignment safety on FullTiles=True.
        b_storage = mx.array(rng.standard_normal(1 + 2 * sq * sk).astype(np.float32))
        bias_np = np.asarray(b_storage[1:]).reshape(1, 1, 2, sq, sk).copy()
        bias_np[0, 0, 0, 0, :] = np.nan
        bias_np[0, 0, 0, 1, 0] = np.inf
        bias = mx.array(np.concatenate([np.zeros((1,), np.float32), bias_np.ravel()]))[1:].reshape(1, 1, 2, sq, sk)
        mx.eval(q, k, v, bias)

        out_m, lse_m, amax_m = hp.triangle_attention(q, k, v, bias, layout="BNSHD", fallback=False)
        out_r, lse_r, amax_r = hp.triangle_attention(q, k, v, bias, layout="BNSHD", fallback=True)
        mx.eval(out_m, lse_m, amax_m, out_r, lse_r, amax_r)

        assert np.all(np.isnan(np.asarray(amax_m)[0, :, 0, 0, 0]))
        assert np.all(np.isnan(np.asarray(lse_m)[0, :, 0, 0, 0]))
        assert np.all(np.isposinf(np.asarray(amax_m)[0, :, 0, 1, 0]))
        assert np.all(np.isnan(np.asarray(lse_m)[0, :, 0, 1, 0]))
        tol = 4e-2 if dtype == mx.bfloat16 else (2e-2 if dtype == mx.float16 else 1e-4)
        np.testing.assert_allclose(
            np.asarray(out_m.astype(mx.float32))[..., 2:, :, :],
            np.asarray(out_r.astype(mx.float32))[..., 2:, :, :],
            atol=tol,
            rtol=tol,
        )

    # 2. Extreme scales must not overflow/underflow pre-scaled 16-bit Q registers.
    if dtype in (mx.float16, mx.bfloat16):
        q = mx.array(rng.standard_normal((1, 2, 16, 2, 32)).astype(np.float32) * 2.0).astype(dtype)
        k = mx.array(rng.standard_normal((1, 2, 16, 2, 32)).astype(np.float32) * 2.0).astype(dtype)
        v = mx.array(rng.standard_normal((1, 2, 16, 2, 32)).astype(np.float32) * 0.5).astype(dtype)
        bias = mx.zeros((1, 1, 2, 16, 16), dtype=mx.float32)
        for custom_scale in (1.0, 1e-4):
            om, lm, am = hp.triangle_attention(q, k, v, bias, scale=custom_scale, layout="BNSHD", fallback=False)
            or_, lr, ar = hp.triangle_attention(q, k, v, bias, scale=custom_scale, layout="BNSHD", fallback=True)
            mx.eval(om, lm, am, or_, lr, ar)
            tol = 5e-2 if dtype == mx.bfloat16 else 2e-2
            np.testing.assert_allclose(
                np.asarray(om.astype(mx.float32)), np.asarray(or_.astype(mx.float32)), atol=tol, rtol=tol
            )
            np.testing.assert_allclose(np.asarray(am), np.asarray(ar), atol=tol, rtol=tol)
