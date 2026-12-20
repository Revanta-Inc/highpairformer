"""Regression tests for the native MLX Metal frontend."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import highpairformer.mlx as hp
from highpairformer.kernels.metal._device import apple_gpu_capabilities
from highpairformer.mlx import _metal, swiglu, trimul
from highpairformer.mlx.triattn import _triangle_attention_output_only
from tests.conftest import requires_mlx_metal, requires_tensorops

pytestmark = requires_mlx_metal


def _count_calls(monkeypatch: pytest.MonkeyPatch, obj: object, attr: str) -> list[int]:
    calls = [0]
    orig = getattr(obj, attr)

    def wrapper(*args, **kwargs):
        calls[0] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(obj, attr, wrapper)
    return calls


def _trimul_inputs(
    rng: np.random.Generator,
    n: int,
    c: int,
    dtype: mx.Dtype,
    *,
    masked: bool = True,
    scale_x: float = 1.0,
    share_norms: bool = False,
) -> tuple[mx.array, dict[str, object]]:
    scale = 1.0 / np.sqrt(c)
    x = mx.array(rng.standard_normal((n, n, c)).astype(np.float32) * scale_x).astype(dtype)
    mask = mx.array((rng.random((n, n)) > 0.2).astype(np.float32)) if masked else None
    nw_in = mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb_in = mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    nw_out = nw_in if share_norms else mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb_out = nb_in if share_norms else mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    weights = {
        "mask": mask,
        "norm_in_weight": nw_in,
        "norm_in_bias": nb_in,
        "p_in_weight": mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(dtype),
        "g_in_weight": mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(dtype),
        "norm_out_weight": nw_out,
        "norm_out_bias": nb_out,
        "p_out_weight": mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(dtype),
        "g_out_weight": mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(dtype),
    }
    return x, weights


def _check_trimul_vjp(x: mx.array, kwargs: dict[str, object]) -> None:
    wpo = kwargs["p_out_weight"]
    other = {k: v for k, v in kwargs.items() if k != "p_out_weight"}

    def loss(inp: mx.array, po: mx.array, *, fb: bool) -> mx.array:
        return mx.sum(hp.triangle_multiplicative_update(inp, p_out_weight=po, **other, fallback=fb).astype(mx.float32))

    gm = mx.grad(lambda inp, po: loss(inp, po, fb=False), argnums=(0, 1))(x, wpo)
    gr = mx.grad(lambda inp, po: loss(inp, po, fb=True), argnums=(0, 1))(x, wpo)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        got = np.asarray(a.astype(mx.float32))
        want = np.asarray(b_.astype(mx.float32))
        assert np.max(np.abs(got - want)) <= 2e-2 * max(1.0, float(np.max(np.abs(want))))


def _swiglu_inputs(
    rng: np.random.Generator,
    m: int,
    c: int,
    h: int,
    dtype: mx.Dtype,
    *,
    with_update: bool = False,
    scale_x: float = 1.0,
) -> tuple[mx.array, mx.array | None, mx.array, mx.array, mx.array, mx.array]:
    x = mx.array(rng.standard_normal((m, c)).astype(np.float32) * scale_x).astype(dtype)
    upd = mx.array(rng.standard_normal((m, c)).astype(np.float32)).astype(dtype) if with_update else None
    nw = mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb = mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    w12 = mx.array((rng.standard_normal((2 * h, c)) * (c**-0.5)).astype(np.float32)).astype(dtype)
    w3 = mx.array((rng.standard_normal((c, h)) * (h**-0.5)).astype(np.float32)).astype(dtype)
    return x, upd, nw, nb, w12, w3


def _check_swiglu_vjp(x: mx.array, nw: mx.array, nb: mx.array, w12: mx.array, w3: mx.array) -> None:
    def loss(a: mx.array, m12: mx.array, m3: mx.array, *, fb: bool) -> mx.array:
        return mx.sum(hp.swiglu_transition(a, nw, nb, m12, m3, fallback=fb).astype(mx.float32))

    gm = mx.grad(lambda a, m12, m3: loss(a, m12, m3, fb=False), argnums=(0, 1, 2))(x, w12, w3)
    gr = mx.grad(lambda a, m12, m3: loss(a, m12, m3, fb=True), argnums=(0, 1, 2))(x, w12, w3)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), np.asarray(b_.astype(mx.float32)), atol=1e-1, rtol=5e-2
        )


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


@pytest.mark.parametrize(
    ("width", "layout"),
    [(31, "BNSHD"), (32, "BNSHD"), (48, "BNSHD"), (48, "BNHSD"), (64, "BNSHD"), (64, "BNHSD")],
)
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


@requires_tensorops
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


@pytest.mark.parametrize("d", [32, 48])
@pytest.mark.parametrize("masked", [False, True])
def test_biased_attention_parity_and_vjp(d: int, masked: bool) -> None:
    rng = np.random.default_rng(23 + d)
    b, s, h = 2, 32 if d == 48 else 23, 4
    dt = mx.bfloat16 if d == 48 else mx.float16
    q = mx.array(rng.standard_normal((b, s, h, d)).astype(np.float32)).astype(dt)
    k = mx.array(rng.standard_normal((b, s, h, d)).astype(np.float32)).astype(dt)
    v = mx.array(rng.standard_normal((b, s, h, d)).astype(np.float32)).astype(dt)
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
    x, weights = _trimul_inputs(rng, 37, 64, dtype)
    kwargs = {"direction": direction, "residual": residual, **weights}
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
    x, upd, nw, nb, w12, w3 = _swiglu_inputs(rng, 73, 64, 128, dtype, with_update=with_update)

    out = hp.swiglu_transition(x, nw, nb, w12, w3, residual=residual, update=upd, fallback=False)
    ref = hp.swiglu_transition(x, nw, nb, w12, w3, residual=residual, update=upd, fallback=True)
    mx.eval(out, ref)
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=atol, rtol=atol
    )

    if dtype == mx.float16 and not with_update and residual:
        _check_swiglu_vjp(x, nw, nb, w12, w3)


@pytest.mark.parametrize(("m", "c", "h", "expect_fused"), [(1024, 256, 512, False), (2048, 128, 512, True)])
def test_swiglu_fp16_dispatch_parity_and_vjp(
    monkeypatch: pytest.MonkeyPatch, m: int, c: int, h: int, expect_fused: bool
) -> None:
    calls = _count_calls(monkeypatch, swiglu, "_fused_fp16_swiglu")
    x, upd, nw, nb, w12, w3 = _swiglu_inputs(np.random.default_rng(71 + c), m, c, h, mx.float16, with_update=True)

    out = hp.swiglu_transition(x, nw, nb, w12, w3, residual=True, update=upd, fallback=False)
    ref = hp.swiglu_transition(x, nw, nb, w12, w3, residual=True, update=upd, fallback=True)
    mx.eval(out, ref)
    assert calls[0] == (1 if expect_fused else 0)
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=4e-2, rtol=4e-2
    )
    _check_swiglu_vjp(x, nw, nb, w12, w3)


def test_trimul_dynamic_caching_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    project_calls = _count_calls(monkeypatch, trimul, "_project_pack")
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
    assert project_calls[0] == 1
    monkeypatch.setattr(_metal, "gpu_capabilities", lambda: apple_gpu_capabilities("applegpu_g15s"))
    out_m3 = hp.triangle_multiplicative_update(x, **ws, fallback=False)
    assert project_calls[0] == 1
    mx.eval(out_m2, out_m3)
    np.testing.assert_allclose(np.asarray(out_m2), np.asarray(out_m3), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("direction,masked,residual", [("outgoing", True, True), ("incoming", False, False)])
def test_trimul_dynamic_caching_bf16_fused_parity_and_vjp(
    monkeypatch: pytest.MonkeyPatch, direction: str, masked: bool, residual: bool
) -> None:
    monkeypatch.setattr(_metal, "gpu_capabilities", lambda: apple_gpu_capabilities("applegpu_g15s"))
    fused_calls = _count_calls(monkeypatch, trimul, "_fused_16bit_trimul")
    x, weights = _trimul_inputs(
        np.random.default_rng(83), 65, 64, mx.bfloat16, masked=masked, scale_x=0.5, share_norms=True
    )
    kwargs = {"direction": direction, "residual": residual, **weights}

    out = hp.triangle_multiplicative_update(x, **kwargs, fallback=False)
    ref = hp.triangle_multiplicative_update(x, **kwargs, fallback=True)
    mx.eval(out, ref)
    assert fused_calls[0] == 1
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=5e-2, rtol=5e-2
    )
    _check_trimul_vjp(x, kwargs)


@pytest.mark.parametrize("c", [384, 512])
@pytest.mark.parametrize("direction,masked,residual", [("outgoing", True, True), ("incoming", False, False)])
def test_trimul_static_gpu_wide_bf16_steel_parity_and_vjp(
    monkeypatch: pytest.MonkeyPatch, c: int, direction: str, masked: bool, residual: bool
) -> None:
    monkeypatch.setattr(_metal, "gpu_capabilities", lambda: apple_gpu_capabilities("applegpu_g13s"))
    assert trimul._trimul_backend(mx.bfloat16, 33, c) == "metal_steel_bf16"

    x, weights = _trimul_inputs(
        np.random.default_rng(91 + c), 33, c, mx.bfloat16, masked=masked, scale_x=0.5, share_norms=True
    )
    kwargs = {"direction": direction, "residual": residual, **weights}

    out = hp.triangle_multiplicative_update(x, **kwargs, fallback=False)
    ref = hp.triangle_multiplicative_update(x, **kwargs, fallback=True)
    mx.eval(out, ref)
    np.testing.assert_allclose(
        np.asarray(out.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=6e-2, rtol=5e-2
    )

    if c == 384 and direction == "outgoing":
        _check_trimul_vjp(x, kwargs)


def test_production_trimul_dispatch_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every production 16-bit pair width must hit a fast Metal path on M1-M5+ (never FP32 metal_pack)."""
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

    # 6D batch with mixed broadcast/non-broadcast bias prefix: q=(2, 4, 3, 16, 4, 32), bias=(4, 1, 4, 16, 16)
    q6 = mx.array(rng.standard_normal((2, 4, 3, 16, 4, 32)).astype(np.float32)).astype(mx.float16)
    b5 = mx.array(rng.standard_normal((4, 1, 4, 16, 16)).astype(np.float32))
    o6_m = hp.biased_attention(q6, q6, q6, b5, fallback=False)
    o6_r = hp.biased_attention(q6, q6, q6, b5, fallback=True)
    mx.eval(o6_m, o6_r)
    np.testing.assert_allclose(
        np.asarray(o6_m.astype(mx.float32)), np.asarray(o6_r.astype(mx.float32)), atol=2e-2, rtol=2e-2
    )

    if bias_shape == (1, 4, 32, 32):
        # > 2^20 logits elements exercises the chunked reference fallback path.
        qc = mx.array(rng.standard_normal((33, 64, 8, 32)).astype(np.float32)).astype(mx.float16)
        bc = mx.array(rng.standard_normal((1, 8, 64, 64)).astype(np.float32))
        oc_m = hp.biased_attention(qc, qc, qc, bc, fallback=False)
        oc_r = hp.biased_attention(qc, qc, qc, bc, fallback=True)
        mx.eval(oc_m, oc_r)
        np.testing.assert_allclose(
            np.asarray(oc_m.astype(mx.float32)), np.asarray(oc_r.astype(mx.float32)), atol=2e-2, rtol=2e-2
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
    x, _, nw, nb, w12, w3 = _swiglu_inputs(
        np.random.default_rng(131 + channels), 77, channels, channels * 2, dtype, scale_x=0.5
    )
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
def test_attention_d32_nan_inf_and_unaligned_offset(dtype: mx.Dtype) -> None:
    rng = np.random.default_rng(151)
    tol = 4e-2 if dtype == mx.bfloat16 else (2e-2 if dtype == mx.float16 else 1e-4)

    # All-NaN row (sk=1 tail and sk=32 FullTiles) + +inf bias row must match reference amax/lse.
    for sq, sk in ((8, 1), (64, 32)):
        q = mx.array(rng.standard_normal((1, 2, sq, 2, 32)).astype(np.float32) * 0.5).astype(dtype)
        k = mx.array(rng.standard_normal((1, 2, sk, 2, 32)).astype(np.float32) * 0.5).astype(dtype)
        v = mx.array(rng.standard_normal((1, 2, sk, 2, 32)).astype(np.float32) * 0.5).astype(dtype)
        # Odd-offset contiguous bias storage tests alignment safety on FullTiles=True.
        bias_np = rng.standard_normal((1, 1, 2, sq, sk)).astype(np.float32)
        bias_np[0, 0, 0, 0, :] = np.nan
        bias_np[0, 0, 0, 1, 0] = np.inf
        bias = mx.array(np.concatenate([np.zeros((1,), np.float32), bias_np.ravel()]))[1:].reshape(1, 1, 2, sq, sk)
        mx.eval(q, k, v, bias)

        out_m, lse_m, amax_m = hp.triangle_attention(q, k, v, bias, layout="BNSHD", fallback=False)
        out_r, _, _ = hp.triangle_attention(q, k, v, bias, layout="BNSHD", fallback=True)
        mx.eval(out_m, lse_m, amax_m, out_r)

        assert np.all(np.isnan(np.asarray(amax_m)[0, :, 0, 0, 0]))
        assert np.all(np.isnan(np.asarray(lse_m)[0, :, 0, 0, 0]))
        assert np.all(np.isposinf(np.asarray(amax_m)[0, :, 0, 1, 0]))
        assert np.all(np.isnan(np.asarray(lse_m)[0, :, 0, 1, 0]))
        np.testing.assert_allclose(
            np.asarray(out_m.astype(mx.float32))[..., 2:, :, :],
            np.asarray(out_r.astype(mx.float32))[..., 2:, :, :],
            atol=tol,
            rtol=tol,
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_attention_d32_extreme_scales(dtype: mx.Dtype) -> None:
    """Extreme scales must not overflow/underflow pre-scaled 16-bit Q registers."""
    rng = np.random.default_rng(157)
    q = mx.array(rng.standard_normal((1, 2, 16, 2, 32)).astype(np.float32) * 2.0).astype(dtype)
    k = mx.array(rng.standard_normal((1, 2, 16, 2, 32)).astype(np.float32) * 2.0).astype(dtype)
    v = mx.array(rng.standard_normal((1, 2, 16, 2, 32)).astype(np.float32) * 0.5).astype(dtype)
    bias = mx.zeros((1, 1, 2, 16, 16), dtype=mx.float32)
    tol = 5e-2 if dtype == mx.bfloat16 else 2e-2

    for custom_scale in (1.0, 1e-4):
        om, lm, am = hp.triangle_attention(q, k, v, bias, scale=custom_scale, layout="BNSHD", fallback=False)
        or_, lr, ar = hp.triangle_attention(q, k, v, bias, scale=custom_scale, layout="BNSHD", fallback=True)
        mx.eval(om, lm, am, or_, lr, ar)
        np.testing.assert_allclose(
            np.asarray(om.astype(mx.float32)), np.asarray(or_.astype(mx.float32)), atol=tol, rtol=tol
        )
        np.testing.assert_allclose(np.asarray(lm), np.asarray(lr), atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(am), np.asarray(ar), atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "dtype,layout,d,sq,sk,tol",
    [
        (mx.float32, "BNHSD", 16, 19, 23, 2e-4),
        (mx.float32, "BNSHD", 31, 41, 35, 3e-4),
        (mx.float16, "BNSHD", 32, 35, 39, 3e-2),
        (mx.bfloat16, "BNHSD", 32, 35, 39, 8e-2),
        (mx.float32, "BNSHD", 64, 35, 33, 3e-4),
        (mx.float16, "BNHSD", 128, 19, 21, 4e-2),
        (mx.float32, "BNSHD", 128, 19, 21, 5e-4),
    ],
)
def test_triangle_attention_fused_metal_backward_parity(
    monkeypatch: pytest.MonkeyPatch,
    dtype: mx.Dtype,
    layout: str,
    d: int,
    sq: int,
    sk: int,
    tol: float,
) -> None:
    from highpairformer.mlx import triattn

    bwd_calls = _count_calls(monkeypatch, triattn, "_simd_backward")
    rng = np.random.default_rng(163 + d)
    b, n, h = 1, 5, 2
    q_shape = (b, n, h, sq, d) if layout == "BNHSD" else (b, n, sq, h, d)
    k_shape = (b, n, h, sk, d) if layout == "BNHSD" else (b, n, sk, h, d)
    q = mx.array(rng.standard_normal(q_shape).astype(np.float32) * 0.5).astype(dtype)
    k = mx.array(rng.standard_normal(k_shape).astype(np.float32) * 0.5).astype(dtype)
    v = mx.array(rng.standard_normal(k_shape).astype(np.float32) * 0.5).astype(dtype)
    bias = mx.array(rng.standard_normal((b, 1, h, sq, sk)).astype(np.float32) * 0.5)
    mask_np = rng.random((b, n, 1, 1, sk)) > 0.25
    mask_np[:, 0] = False  # Exercise fully-masked row handling in backward.
    mask = mx.array(mask_np.astype(np.float32))
    w_out = mx.array(rng.standard_normal(q_shape).astype(np.float32) * 0.5)
    w_lse = mx.array(rng.standard_normal((b, n, h, sq, 1)).astype(np.float32) * 0.25)

    def loss(qa: mx.array, ka: mx.array, va: mx.array, ba: mx.array, *, fb: bool) -> mx.array:
        o, lse, _ = hp.triangle_attention(qa, ka, va, ba, mask, layout=layout, fallback=fb)
        return mx.sum(o.astype(mx.float32) * w_out) + mx.sum(lse * w_lse)

    gm = mx.grad(lambda qa, ka, va, ba: loss(qa, ka, va, ba, fb=False), argnums=(0, 1, 2, 3))(q, k, v, bias)
    assert bwd_calls[0] == 1
    gr = mx.grad(lambda qa, ka, va, ba: loss(qa, ka, va, ba, fb=True), argnums=(0, 1, 2, 3))(q, k, v, bias)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), np.asarray(b_.astype(mx.float32)), atol=tol, rtol=tol
        )


def test_biased_attention_fused_metal_backward_full_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    from highpairformer.mlx import attention as attn_mod

    lse_calls = _count_calls(monkeypatch, attn_mod, "_simd_lse")
    bwd_calls = _count_calls(monkeypatch, attn_mod, "_simd_backward")
    rng = np.random.default_rng(179)
    q = mx.array(rng.standard_normal((2, 23, 4, 32)).astype(np.float32) * 0.5)
    k = mx.array(rng.standard_normal((2, 19, 4, 32)).astype(np.float32) * 0.5)
    v = mx.array(rng.standard_normal((2, 19, 4, 32)).astype(np.float32) * 0.5)
    bias = mx.array(rng.standard_normal((1, 4, 23, 19)).astype(np.float32) * 0.5)
    mask_np = rng.random((2, 1, 1, 19)) > 0.3
    mask_np[0] = False
    mask = mx.array(mask_np.astype(np.float32))
    w_out = mx.array(rng.standard_normal((2, 23, 4, 32)).astype(np.float32) * 0.5)

    gm = mx.grad(
        lambda qa, ka, va, ba: mx.sum(hp.biased_attention(qa, ka, va, ba, mask, fallback=False) * w_out),
        argnums=(0, 1, 2, 3),
    )(q, k, v, bias)
    assert lse_calls[0] == 1 and bwd_calls[0] == 1
    gr = mx.grad(
        lambda qa, ka, va, ba: mx.sum(hp.biased_attention(qa, ka, va, ba, mask, fallback=True) * w_out),
        argnums=(0, 1, 2, 3),
    )(q, k, v, bias)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b_), atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize(
    "m,c,h,dtype,tol",
    [
        (73, 50, 70, mx.float32, 3e-4),
        (73, 64, 128, mx.float16, 4e-2),
        (73, 64, 128, mx.bfloat16, 1e-1),
        (2048, 128, 512, mx.float16, 6e-2),
    ],
)
@pytest.mark.parametrize("with_update", [False, True])
@pytest.mark.parametrize("residual", [False, True])
def test_swiglu_fused_metal_backward_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    c: int,
    h: int,
    dtype: mx.Dtype,
    tol: float,
    with_update: bool,
    residual: bool,
) -> None:
    bwd_calls = _count_calls(monkeypatch, swiglu, "_swiglu_metal_backward")
    rng = np.random.default_rng(191 + c + int(with_update) * 7 + int(residual) * 13)
    x, upd, nw, nb, w12, w3 = _swiglu_inputs(rng, m, c, h, dtype, with_update=with_update, scale_x=0.5)
    w_out = mx.array(rng.standard_normal((m, c)).astype(np.float32) * 0.25)

    def loss(a, u, nw_, nb_, m12, m3, *, fb: bool) -> mx.array:
        out = hp.swiglu_transition(
            a, nw_, nb_, m12, m3, residual=residual, update=u if with_update else None, fallback=fb
        )
        return mx.sum(out.astype(mx.float32) * w_out)

    u_arg = upd if upd is not None else mx.zeros_like(x)
    argnums = (0, 1, 2, 3, 4, 5) if with_update else (0, 2, 3, 4, 5)
    gm = mx.grad(lambda a, u, nw_, nb_, m12, m3: loss(a, u, nw_, nb_, m12, m3, fb=False), argnums=argnums)(
        x, u_arg, nw, nb, w12, w3
    )
    assert bwd_calls[0] == 1
    gr = mx.grad(lambda a, u, nw_, nb_, m12, m3: loss(a, u, nw_, nb_, m12, m3, fb=True), argnums=argnums)(
        x, u_arg, nw, nb, w12, w3
    )
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), np.asarray(b_.astype(mx.float32)), atol=tol, rtol=tol
        )


@pytest.mark.parametrize("dtype,tol", [(mx.float16, 4e-2), (mx.bfloat16, 1e-1)])
def test_swiglu_up_gate_16bit_vjp_tail_parity(monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, tol: float) -> None:
    bwd_calls = _count_calls(monkeypatch, swiglu, "_run_up_gate_bwd_16bit")
    rng = np.random.default_rng(211)
    m, c, h = 77, 64, 96  # Non-multiple-of-64 rows exercises tail smem path in SWIGLU_BWD_UP_GATE_FP16.
    x = mx.array(rng.standard_normal((m, c)).astype(np.float32) * 0.5).astype(dtype)
    w12 = mx.array((rng.standard_normal((2 * h, c)) * (c**-0.5)).astype(np.float32)).astype(dtype)
    w_g = mx.array(rng.standard_normal((m, h)).astype(np.float32) * 0.25)
    native = dtype == mx.float16 or _metal.gpu_capabilities().dynamic_caching

    gm = mx.grad(
        lambda a, m12: mx.sum(swiglu._up_gate_16bit(dtype, native)(a, m12).astype(mx.float32) * w_g),
        argnums=(0, 1),
    )(x, w12)
    assert bwd_calls[0] == 1
    gr = mx.grad(
        lambda a, m12: mx.sum(swiglu._gate_reference(a @ m12.T).astype(mx.float32) * w_g),
        argnums=(0, 1),
    )(x, w12)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), np.asarray(b_.astype(mx.float32)), atol=tol, rtol=tol
        )


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 3e-3), (mx.float16, 4e-2), (mx.bfloat16, 1.5e-1)])
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
@pytest.mark.parametrize("masked,residual", [(True, True), (False, False)])
def test_trimul_metal_backward_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, tol: float, direction: str, masked: bool, residual: bool
) -> None:
    bwd_calls = _count_calls(monkeypatch, trimul, "_trimul_metal_backward")
    rng = np.random.default_rng(307 + int(masked) + 3 * int(residual))
    n, c = 32, 64
    scale = c**-0.5
    x = mx.array(rng.standard_normal((n, n, c)).astype(np.float32) * 0.5).astype(dtype)
    mask = mx.array((rng.random((n, n)) > 0.2).astype(np.float32)) if masked else None
    nw_in = mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb_in = mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    wp_in = mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(dtype)
    wg_in = mx.array((rng.standard_normal((2 * c, c)) * scale).astype(np.float32)).astype(dtype)
    nw_out = mx.array(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb_out = mx.array(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    wp_out = mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(dtype)
    wg_out = mx.array((rng.standard_normal((c, c)) * scale).astype(np.float32)).astype(dtype)
    w_out = mx.array(rng.standard_normal((n, n, c)).astype(np.float32) * 0.25)
    args = (x, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out)

    def loss(xa, nwi, nbi, wpi, wgi, nwo, nbo, wpo, wgo, *, fb: bool) -> mx.array:
        out = hp.triangle_multiplicative_update(
            xa,
            direction=direction,
            mask=mask,
            norm_in_weight=nwi,
            norm_in_bias=nbi,
            p_in_weight=wpi,
            g_in_weight=wgi,
            norm_out_weight=nwo,
            norm_out_bias=nbo,
            p_out_weight=wpo,
            g_out_weight=wgo,
            residual=residual,
            fallback=fb,
        )
        return mx.sum(out.astype(mx.float32) * w_out)

    gm = mx.grad(lambda *a: loss(*a, fb=False), argnums=tuple(range(9)))(*args)
    assert bwd_calls[0] == 1
    gr = mx.grad(lambda *a: loss(*a, fb=True), argnums=tuple(range(9)))(*args)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), np.asarray(b_.astype(mx.float32)), atol=tol, rtol=tol
        )


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 2e-3), (mx.float16, 3e-2), (mx.bfloat16, 1e-1)])
@pytest.mark.parametrize("layout", ["BNHSD", "BNSHD"])
@pytest.mark.parametrize("sq,sk", [(64, 64), (19, 37)])
def test_triattn_d32_specialized_backward_full_and_tail(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, tol: float, layout: str, sq: int, sk: int
) -> None:
    from highpairformer.mlx import triattn

    dq_calls = _count_calls(monkeypatch, triattn, "_attention_bwd_dq_d32_kernel")
    dkdv_calls = _count_calls(monkeypatch, triattn, "_attention_bwd_dkdv_d32_kernel")
    rng = np.random.default_rng(409 + sq + sk)
    b, r, h, d = 1, 5, 4, 32
    q_shape = (b, r, sq, h, d) if layout == "BNSHD" else (b, r, h, sq, d)
    kv_shape = (b, r, sk, h, d) if layout == "BNSHD" else (b, r, h, sk, d)
    q = mx.array(rng.standard_normal(q_shape).astype(np.float32) * 0.5).astype(dtype)
    k = mx.array(rng.standard_normal(kv_shape).astype(np.float32) * 0.5).astype(dtype)
    v = mx.array(rng.standard_normal(kv_shape).astype(np.float32) * 0.5).astype(dtype)
    bias = mx.array(rng.standard_normal((b, 1, h, sq, sk)).astype(np.float32) * 0.3)
    mask_np = (rng.random((b, r, 1, 1, sk)) > 0.25).astype(np.float32)
    mask_np[0, 0] = 0.0  # Exercise fully masked row path.
    mask = mx.array(mask_np)
    w_out = mx.array(rng.standard_normal(q_shape).astype(np.float32) * 0.25)

    def loss(qa, ka, va, ba, *, fb: bool) -> mx.array:
        out, _, _ = hp.triangle_attention(qa, ka, va, ba, mask=mask, layout=layout, fallback=fb)
        return mx.sum(out.astype(mx.float32) * w_out)

    gm = mx.grad(lambda *a: loss(*a, fb=False), argnums=(0, 1, 2, 3))(q, k, v, bias)
    assert dq_calls[0] == 1 and dkdv_calls[0] == 1
    gr = mx.grad(lambda *a: loss(*a, fb=True), argnums=(0, 1, 2, 3))(q, k, v, bias)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), np.asarray(b_.astype(mx.float32)), atol=tol, rtol=tol
        )


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 2e-3), (mx.bfloat16, 4e-2)])
@pytest.mark.parametrize("layout", ["BNHSD", "BNSHD"])
@pytest.mark.parametrize("sk", [128, 37])
def test_triattn_d32_nsg8_forward_parity(dtype: mx.Dtype, tol: float, layout: str, sk: int) -> None:
    rng = np.random.default_rng(421 + sk)
    b, r, h, sq, d = 1, 2, 4, 128, 32
    q_shape = (b, r, sq, h, d) if layout == "BNSHD" else (b, r, h, sq, d)
    kv_shape = (b, r, sk, h, d) if layout == "BNSHD" else (b, r, h, sk, d)
    q = mx.array(rng.standard_normal(q_shape).astype(np.float32) * 0.5).astype(dtype)
    k = mx.array(rng.standard_normal(kv_shape).astype(np.float32) * 0.5).astype(dtype)
    v = mx.array(rng.standard_normal(kv_shape).astype(np.float32) * 0.5).astype(dtype)
    bias = mx.array(rng.standard_normal((b, 1, h, sq, sk)).astype(np.float32) * 0.3)
    mask = mx.array((rng.random((b, r, 1, 1, sk)) > 0.25).astype(np.float32))
    out_m, lse_m, amax_m = hp.triangle_attention(q, k, v, bias, mask=mask, layout=layout, fallback=False)
    out_r, lse_r, amax_r = hp.triangle_attention(q, k, v, bias, mask=mask, layout=layout, fallback=True)
    mx.eval(out_m, lse_m, amax_m, out_r, lse_r, amax_r)
    np.testing.assert_allclose(
        np.asarray(out_m.astype(mx.float32)), np.asarray(out_r.astype(mx.float32)), atol=tol, rtol=tol
    )
    np.testing.assert_allclose(np.asarray(lse_m), np.asarray(lse_r), atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(amax_m), np.asarray(amax_r), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 2e-3), (mx.float16, 3e-2), (mx.bfloat16, 1e-1)])
@pytest.mark.parametrize("layout", ["BNHSD", "BNSHD"])
@pytest.mark.parametrize("sq,sk", [(64, 64), (23, 37)])
def test_triattn_d64_specialized_backward_full_and_tail(
    monkeypatch: pytest.MonkeyPatch, dtype: mx.Dtype, tol: float, layout: str, sq: int, sk: int
) -> None:
    from highpairformer.mlx import triattn

    dq_calls = _count_calls(monkeypatch, triattn, "_attention_bwd_dq_d64_kernel")
    dkdv_calls = _count_calls(monkeypatch, triattn, "_attention_bwd_dkdv_d64_kernel")
    fwd_calls = _count_calls(monkeypatch, triattn, "_attention_d64_8q_kernel")
    rng = np.random.default_rng(433 + sq + sk)
    b, r, h, d = 1, 4, 4, 64
    q_shape = (b, r, sq, h, d) if layout == "BNSHD" else (b, r, h, sq, d)
    kv_shape = (b, r, sk, h, d) if layout == "BNSHD" else (b, r, h, sk, d)
    q = mx.array(rng.standard_normal(q_shape).astype(np.float32) * 0.5).astype(dtype)
    k = mx.array(rng.standard_normal(kv_shape).astype(np.float32) * 0.5).astype(dtype)
    v = mx.array(rng.standard_normal(kv_shape).astype(np.float32) * 0.5).astype(dtype)
    bias = mx.array(rng.standard_normal((b, 1, h, sq, sk)).astype(np.float32) * 0.3)
    mask_np = (rng.random((b, r, 1, 1, sk)) > 0.25).astype(np.float32)
    mask_np[0, 0] = 0.0  # Exercise fully masked row path.
    mask = mx.array(mask_np)
    w_out = mx.array(rng.standard_normal(q_shape).astype(np.float32) * 0.25)

    def loss(qa, ka, va, ba, *, fb: bool) -> mx.array:
        out, _, _ = hp.triangle_attention(qa, ka, va, ba, mask=mask, layout=layout, fallback=fb)
        return mx.sum(out.astype(mx.float32) * w_out)

    gm = mx.grad(lambda *a: loss(*a, fb=False), argnums=(0, 1, 2, 3))(q, k, v, bias)
    assert fwd_calls[0] == 1 and dq_calls[0] == 1 and dkdv_calls[0] == 1
    gr = mx.grad(lambda *a: loss(*a, fb=True), argnums=(0, 1, 2, 3))(q, k, v, bias)
    mx.eval(*gm, *gr)
    for a, b_ in zip(gm, gr, strict=True):
        np.testing.assert_allclose(
            np.asarray(a.astype(mx.float32)), np.asarray(b_.astype(mx.float32)), atol=tol, rtol=tol
        )


@pytest.mark.parametrize(
    ("dtype", "tol"),
    [(mx.float32, 2e-4), (mx.float16, 5e-3), (mx.bfloat16, 2e-2)],
)
@pytest.mark.parametrize("use_optional", [False, True])
def test_windowed_biased_attention_metal_parity(dtype, tol, use_optional):
    if not hp.available():
        pytest.skip("Metal GPU unavailable")
    rng = np.random.default_rng(701 + int(use_optional))
    m, n, h, d, wq, wk = 4, 128, 4, 32, 32, 128
    nw = n // wq
    q = mx.array(rng.standard_normal((m, n, h, d)).astype(np.float32) * 0.5).astype(dtype)
    k = mx.array(rng.standard_normal((m, n, h, d)).astype(np.float32) * 0.5).astype(dtype)
    v = mx.array(rng.standard_normal((m, n, h, d)).astype(np.float32) * 0.5).astype(dtype)
    bias = mx.array(rng.standard_normal((1, nw, h, wq, wk)).astype(np.float32) * 0.3)
    mask = mx.array(np.arange(n) < 90)[None] if use_optional else None
    qb = mx.array(rng.standard_normal((h, d)).astype(np.float32) * 0.2) if use_optional else None
    gate = mx.array(rng.standard_normal((m, n, h, d)).astype(np.float32) * 0.5).astype(dtype) if use_optional else None

    out_m = hp.windowed_biased_attention(
        q, k, v, bias, mask, window_queries=wq, window_keys=wk, q_bias=qb, gate=gate, fallback=False
    )
    out_r = hp.windowed_biased_attention(
        q, k, v, bias, mask, window_queries=wq, window_keys=wk, q_bias=qb, gate=gate, fallback=True
    )
    mx.eval(out_m, out_r)
    assert np.isfinite(np.asarray(out_m.astype(mx.float32))).all()
    np.testing.assert_allclose(
        np.asarray(out_m.astype(mx.float32)), np.asarray(out_r.astype(mx.float32)), atol=tol, rtol=tol
    )


@pytest.mark.parametrize(("n", "wq", "wk"), [(48, 16, 64), (60, 20, 40)])
def test_windowed_biased_attention_non32_wq_and_all_masked_window(n, wq, wk):
    if not hp.available():
        pytest.skip("Metal GPU unavailable")
    rng = np.random.default_rng(705 + wq)
    m, h, d = 2, 4, 32
    nw = n // wq
    q = mx.array(rng.standard_normal((m, n, h, d)).astype(np.float32) * 0.5)
    k = mx.array(rng.standard_normal((m, n, h, d)).astype(np.float32) * 0.5)
    v = mx.array(rng.standard_normal((m, n, h, d)).astype(np.float32) * 0.5)
    bias = mx.array(rng.standard_normal((1, nw, h, wq, wk)).astype(np.float32) * 0.3)
    # Leave batch 0 completely masked (exercises tot == 0) and batch 1 partially masked.
    mask_np = np.zeros((m, n), dtype=np.bool_)
    mask_np[1, :wq] = True
    mask = mx.array(mask_np)

    out_m = hp.windowed_biased_attention(q, k, v, bias, mask, window_queries=wq, window_keys=wk, fallback=False)
    out_r = hp.windowed_biased_attention(q, k, v, bias, mask, window_queries=wq, window_keys=wk, fallback=True)
    mx.eval(out_m, out_r)
    assert np.isfinite(np.asarray(out_m)).all()
    np.testing.assert_array_equal(np.asarray(out_m)[0], 0.0)
    np.testing.assert_allclose(np.asarray(out_m), np.asarray(out_r), atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize(
    ("dtype", "tol", "hdim"),
    [(mx.float32, 1e-5, 128), (mx.float16, 5e-3, 128), (mx.bfloat16, 2e-2, 128), (mx.float32, 1e-5, 130)],
)
@pytest.mark.parametrize("mc", [1, 4])
def test_factored_swiglu_gather_metal_parity(dtype, tol, hdim, mc):
    if not hp.available():
        pytest.skip("Metal GPU unavailable")
    rng = np.random.default_rng(709 + hdim + mc)
    m, t1, n = 4, 17, 96
    a = mx.array(rng.standard_normal((m, t1, 2 * hdim)).astype(np.float32) * 0.4).astype(dtype)
    b = mx.array(rng.standard_normal((mc, t1, 2 * hdim)).astype(np.float32) * 0.4).astype(dtype)
    c = mx.array(rng.standard_normal((mc, t1, 2 * hdim)).astype(np.float32) * 0.4).astype(dtype)
    hq = mx.array(rng.standard_normal((m, n, 2 * hdim)).astype(np.float32) * 0.4).astype(dtype)
    ca = mx.array(rng.standard_normal((m, n)).astype(np.float32) * 0.5)
    cb = mx.array(rng.standard_normal((m, n)).astype(np.float32) * 0.5)
    ids_np = rng.integers(0, t1, size=(n,), dtype=np.int32)
    ids_np[0] = -1  # Exercise negative index normalization in-kernel.
    ids = mx.array(ids_np)
    inv_scale = 1.0 / 64.0 if dtype == mx.float16 else 1.0

    out_m = hp.factored_swiglu_gather(a, b, c, hq, ca, cb, ids, inv_scale=inv_scale, out_dtype=dtype, fallback=False)
    out_r = hp.factored_swiglu_gather(a, b, c, hq, ca, cb, ids, inv_scale=inv_scale, out_dtype=dtype, fallback=True)
    mx.eval(out_m, out_r)
    np.testing.assert_allclose(
        np.asarray(out_m.astype(mx.float32)), np.asarray(out_r.astype(mx.float32)), atol=tol, rtol=tol
    )


@pytest.mark.parametrize(
    ("dtype", "tol"),
    [(mx.float32, 5e-5), (mx.float16, 1e-2), (mx.bfloat16, 5e-2)],
)
@pytest.mark.parametrize("n_atoms", [10, 76, 311])
@pytest.mark.parametrize("shared_weights", [True, False])
def test_weighted_rigid_align_metal_parity(dtype, tol, n_atoms, shared_weights):
    if not hp.available():
        pytest.skip("Metal GPU unavailable")
    rng = np.random.default_rng(719 + n_atoms + int(shared_weights))
    batch = 5
    src_np = rng.standard_normal((batch, n_atoms, 3)).astype(np.float32) * 4.0
    q = rng.standard_normal((batch, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rot = np.stack(
        [
            1 - 2 * (qy**2 + qz**2), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy),
            2 * (qx * qy + qw * qz), 1 - 2 * (qx**2 + qz**2), 2 * (qy * qz - qw * qx),
            2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx**2 + qy**2),
        ],
        axis=-1,
    ).reshape(batch, 3, 3)
    trans = rng.standard_normal((batch, 1, 3)).astype(np.float32) * 3.0
    dst_np = (
        np.einsum("bni,bji->bnj", src_np, rot)
        + trans
        + rng.standard_normal((batch, n_atoms, 3)).astype(np.float32) * 0.2
    )
    dst_np[0, :, 0] *= -1.0
    w_shape = (1, n_atoms) if shared_weights else (batch, n_atoms)
    w_np = (rng.random(w_shape) > 0.2).astype(np.float32) * rng.uniform(0.5, 2.0, w_shape).astype(np.float32)
    if not shared_weights:
        w_np[-1] = 0.0

    src = mx.array(src_np).astype(dtype)
    dst = mx.array(dst_np).astype(dtype)
    w = mx.array(w_np)
    out_m = hp.weighted_rigid_align(src, dst, w, min_weight=1e-8, fallback=False)
    out_r = hp.weighted_rigid_align(src, dst, w, min_weight=1e-8, fallback=True)
    mx.eval(out_m, out_r)
    assert np.isfinite(np.asarray(out_m.astype(mx.float32))).all()
    np.testing.assert_allclose(
        np.asarray(out_m.astype(mx.float32)), np.asarray(out_r.astype(mx.float32)), atol=tol, rtol=tol
    )


def test_weighted_rigid_align_mlx_transforms_and_mixed_dtype():
    if not hp.available():
        pytest.skip("Metal GPU unavailable")
    rng = np.random.default_rng(733)
    src_f32 = mx.array(rng.standard_normal((3, 24, 3)).astype(np.float32) * 2.0)
    dst_f32 = mx.array(rng.standard_normal((3, 24, 3)).astype(np.float32) * 2.0)
    w = mx.array(np.ones((3, 24), dtype=np.float32))

    # Mixed-dtype (float16 src, float32 dst) promotes to float32 rather than downcasting dst.
    out_mix_m = hp.weighted_rigid_align(src_f32.astype(mx.float16), dst_f32, w, min_weight=1e-8, fallback=False)
    out_mix_r = hp.weighted_rigid_align(src_f32.astype(mx.float16), dst_f32, w, min_weight=1e-8, fallback=True)
    mx.eval(out_mix_m, out_mix_r)
    assert out_mix_m.dtype == mx.float16
    np.testing.assert_allclose(
        np.asarray(out_mix_m.astype(mx.float32)), np.asarray(out_mix_r.astype(mx.float32)), atol=1e-2, rtol=1e-2
    )

    # Pure MLX vmap falls back cleanly via with_transforms.
    out_v = mx.vmap(lambda s, d, wi: hp.weighted_rigid_align(s, d, wi, min_weight=1e-8))(src_f32, dst_f32, w)
    out_d = hp.weighted_rigid_align(src_f32, dst_f32, w, min_weight=1e-8, fallback=True)
    mx.eval(out_v, out_d)
    np.testing.assert_allclose(np.asarray(out_v), np.asarray(out_d), atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize(("dtype", "tol"), [(mx.float32, 2e-4), (mx.bfloat16, 4e-2)])
def test_folding_ops_metal_parity(dtype, tol):
    if not hp.available():
        pytest.skip("Metal GPU unavailable")
    from highpairformer.mlx import folding_ops

    rng = np.random.default_rng(911)
    arr = lambda sh, s=0.3: mx.array((rng.standard_normal(sh) * s).astype(np.float32)).astype(dtype)  # noqa: E731
    f32 = lambda sh, s=0.3: mx.array((rng.standard_normal(sh) * s).astype(np.float32))  # noqa: E731

    def _ln(x, eps=1e-5):
        xf = x.astype(mx.float32)
        m = mx.mean(xf, axis=-1, keepdims=True)
        d = xf - m
        return d * mx.rsqrt(mx.mean(d * d, axis=-1, keepdims=True) + eps)

    def _rms(x, eps=1.1920928955078125e-7):
        xf = x.astype(mx.float32)
        return xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)

    def _chk(got, ref, t=tol):
        mx.eval(got, ref)
        np.testing.assert_allclose(
            np.asarray(got.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=t, rtol=t
        )

    # 1. DiffusionTransformer pre & post (modes 0, 1, pre_sigmoid) + non-leading (B, 1, C) broadcast
    s, n, c, h = 2, 16, 128, 512
    a = arr((s, n, c))
    w_qkvg, qb = arr((4 * c, c)), arr((c,))
    for cond_sh in ((1, n, c), (s, 1, c)):
        sc, sh_ = arr(cond_sh), arr(cond_sh)
        for pre_sigmoid in (False, True):
            q, k, v, g = folding_ops.dt_pre_attn(a, sc, sh_, w_qkvg, qb, pre_sigmoid=pre_sigmoid)
            scf = sc.astype(mx.float32) if pre_sigmoid else mx.sigmoid(sc.astype(mx.float32))
            ad = _ln(a) * scf + sh_.astype(mx.float32)
            p = (ad.astype(dtype) @ w_qkvg.T).reshape(s, n, 4, c)
            _chk(q, p[:, :, 0] + qb)
            _chk(k, p[:, :, 1])
            _chk(v, p[:, :, 2])
            _chk(g, mx.sigmoid(p[:, :, 3].astype(mx.float32)).astype(dtype))

    attn = arr((s, n, c))
    g_in, g1, sc2, sh2, g2 = arr((s, n, c)), arr((s, n, c)), arr((s, n, c)), arr((s, n, c)), arr((s, n, c))
    wo, wdn = arr((c, c), 0.1), arr((c, h), 0.1)
    for ffn_mode, pre_sigmoid in ((0, False), (1, False), (1, True)):
        wup = arr(((2 if ffn_mode == 0 else 3) * h, c), 0.1)
        got = folding_ops.dt_post_attn_ffn(
            attn, g_in, a, g1, sc2, sh2, g2, wo, wup, wdn, ffn_mode=ffn_mode, pre_sigmoid=pre_sigmoid
        )
        g1f = g1.astype(mx.float32) if pre_sigmoid else mx.sigmoid(g1.astype(mx.float32))
        mid = a.astype(mx.float32) + g1f * ((attn * g_in).astype(dtype) @ wo.T).astype(mx.float32)
        sc2f = sc2.astype(mx.float32) if pre_sigmoid else mx.sigmoid(sc2.astype(mx.float32))
        ad2 = _ln(mid) * sc2f + sh2.astype(mx.float32)
        up = ad2.astype(dtype) @ wup.T
        if ffn_mode == 0:
            u1, u2 = mx.split(up, 2, axis=-1)
            u1f = u1.astype(mx.float32)
            ffn = ((u1f * mx.sigmoid(u1f)) * u2.astype(mx.float32)).astype(dtype) @ wdn.T
        else:
            h0, h1, h2 = mx.split(up, 3, axis=-1)
            h1f = h1.astype(mx.float32)
            ffn = (((h1f * mx.sigmoid(h1f)) * h0.astype(mx.float32)) * h2.astype(mx.float32)).astype(dtype) @ wdn.T
        g2f = g2.astype(mx.float32) if pre_sigmoid else mx.sigmoid(g2.astype(mx.float32))
        _chk(got, (mid + g2f * ffn.astype(mx.float32)).astype(dtype))

    # 2. RMSNorm + 3D RoPE QKVG & SWA atom pre/post (both h=256 and h=512, full value checks)
    na = 32
    cos_r, sin_r = f32((na, 16), 0.7), f32((na, 16), 0.7)
    qkvg = arr((s, na, 4, 4, 32))
    rq, rk, rv, rg = folding_ops.rmsnorm_rope_3d_qkvg(qkvg, cos_r, sin_r)

    def _rope(x):
        xf = _rms(x).astype(dtype).astype(mx.float32)
        x1, x2 = xf[..., :16], xf[..., 16:]
        c_, s_ = cos_r[None, :, None, :], sin_r[None, :, None, :]
        return mx.concatenate([x1 * c_ - x2 * s_, x2 * c_ + x1 * s_], axis=-1).astype(dtype)

    _chk(rq, _rope(qkvg[:, :, 0]))
    _chk(rk, _rope(qkvg[:, :, 1]))
    _chk(rv, qkvg[:, :, 2])
    _chk(rg, qkvg[:, :, 3])

    a_swa, mod_swa, w_swa = arr((s, na, 128)), arr((1, na, 768)), arr((512, 128))
    sq, sk, sv, sg = folding_ops.swa_atom_pre(a_swa, mod_swa, w_swa, cos_r, sin_r)
    sh0, sc0 = mod_swa[..., :128].astype(mx.float32), mod_swa[..., 128:256].astype(mx.float32)
    qkvg_ref = ((_rms(a_swa) * (1.0 + sc0) + sh0).astype(dtype) @ w_swa.T).reshape(s, na, 4, 4, 32)
    _chk(sq, _rope(qkvg_ref[:, :, 0]))
    _chk(sk, _rope(qkvg_ref[:, :, 1]))
    _chk(sv, qkvg_ref[:, :, 2])
    _chk(sg, qkvg_ref[:, :, 3])

    mask_swa = mx.array((rng.random((na,)) > 0.2).astype(np.float32))
    attn_swa = arr((s, na, 4, 32))
    for h_swa in (256, 512):
        wo_s, wup_s, wdn_s = arr((128, 128), 0.1), arr((2 * h_swa, 128), 0.1), arr((128, h_swa), 0.1)
        got_sp = folding_ops.swa_atom_post(attn_swa, a_swa, mod_swa, mask_swa, wo_s, wup_s, wdn_s)
        af = mx.where(mask_swa[None, :, None] != 0, attn_swa.reshape(s, na, 128), mx.zeros((), dtype=dtype))
        mid_s = a_swa.astype(mx.float32) + mod_swa[..., 256:384].astype(mx.float32) * (af @ wo_s.T).astype(mx.float32)
        ad_s = _rms(mid_s) * (1.0 + mod_swa[..., 512:640].astype(mx.float32)) + mod_swa[..., 384:512].astype(mx.float32)
        u1, u2 = mx.split(ad_s.astype(dtype) @ wup_s.T, 2, axis=-1)
        u1f = u1.astype(mx.float32)
        ffn_s = ((u1f * mx.sigmoid(u1f)) * u2.astype(mx.float32)).astype(dtype) @ wdn_s.T
        _chk(got_sp, (mid_s + mod_swa[..., 640:768].astype(mx.float32) * ffn_s.astype(mx.float32)).astype(dtype))

    # 3. BioEmu-2 indexed atom/token blocks & readout (with negative ids + value parity)
    nt = 10
    ids_np = rng.integers(0, nt, size=(na,), dtype=np.int32)
    ids_np[0] = -1  # verify safe negative-index normalization
    ids = mx.array(ids_np)
    ids_norm = mx.array(np.where(ids_np < 0, ids_np + nt, ids_np))
    mod_tok = arr((s, nt, 768))
    lns = mx.array(0.8, mx.float32)
    iq, ik, iv, ig = folding_ops.indexed_atom_pre(a_swa, mod_tok, ids, w_swa, lns)
    mod_g = mod_tok[:, ids_norm, :].astype(mx.float32)
    ad_i = (_ln(a_swa) * (1.0 + mod_g[..., :128]) + mod_g[..., 128:256]).astype(dtype).astype(mx.float32) * lns
    ref_iqkvg = (ad_i.astype(dtype) @ w_swa.T).reshape(s, na, 4, 4, 32)
    for got_i, ref_i in zip((iq, ik, iv, ig), (ref_iqkvg[:, :, j] for j in range(4)), strict=True):
        _chk(got_i, ref_i)

    wo_i, wup_i, wdn_i = arr((128, 128), 0.1), arr((1024, 128), 0.1), arr((128, 512), 0.1)
    got_ip = folding_ops.indexed_atom_post(attn_swa, a_swa, mod_tok, ids, wo_i, wup_i, wdn_i, lns)
    mid_i = a_swa.astype(mx.float32) + mod_g[..., 256:384] * (attn_swa.reshape(s, na, 128) @ wo_i.T).astype(mx.float32)
    ad_ip = (_ln(mid_i) * (1.0 + mod_g[..., 384:512]) + mod_g[..., 512:640]).astype(dtype).astype(mx.float32) * lns
    u1, u2 = mx.split(ad_ip.astype(dtype) @ wup_i.T, 2, axis=-1)
    u1f = u1.astype(mx.float32)
    ffn_ip = ((u1f * mx.sigmoid(u1f)) * u2.astype(mx.float32)).astype(dtype) @ wdn_i.T
    _chk(got_ip, (mid_i + mod_g[..., 640:768] * ffn_ip.astype(mx.float32)).astype(dtype))

    a_tok, mod_t768 = arr((s, nt, 768)), arr((s, nt, 4608))
    m_tok = mx.array((rng.random((nt,)) > 0.1).astype(np.float32))
    wt_qkvg, wt_qb = arr((3072, 768), 0.05), arr((768,), 0.05)
    tq, tk, tv, tg = folding_ops.indexed_token_pre(a_tok, mod_t768, m_tok, wt_qkvg, wt_qb, lns)
    ad_t = (
        (_ln(a_tok) * (1.0 + mod_t768[..., :768].astype(mx.float32)) + mod_t768[..., 768:1536].astype(mx.float32))
        .astype(dtype)
        .astype(mx.float32)
        * lns
    )
    pt = (ad_t.astype(dtype) @ wt_qkvg.T).reshape(s, nt, 4, 768)
    mt3 = m_tok[None, :, None] != 0
    _chk(tq, (pt[:, :, 0] + wt_qb).reshape(s, nt, 16, 48))
    _chk(tk, mx.where(mt3, pt[:, :, 1], 0.0).reshape(s, nt, 16, 48))
    _chk(tv, mx.where(mt3, pt[:, :, 2], 0.0).reshape(s, nt, 16, 48))
    _chk(tg, mx.sigmoid(pt[:, :, 3].astype(mx.float32)).astype(dtype))

    attn_t = arr((s, nt, 768))
    wo_t, wup_t, wdn_t = arr((768, 768), 0.05), arr((6144, 768), 0.05), arr((768, 3072), 0.05)
    got_tp = folding_ops.indexed_token_post(attn_t, tg, a_tok, mod_t768, wo_t, wup_t, wdn_t, lns)
    mid_t = a_tok.astype(mx.float32) + mod_t768[..., 1536:2304].astype(mx.float32) * (
        (attn_t * tg).astype(dtype) @ wo_t.T
    ).astype(mx.float32)
    ad_tp = (
        (_ln(mid_t) * (1.0 + mod_t768[..., 2304:3072].astype(mx.float32)) + mod_t768[..., 3072:3840].astype(mx.float32))
        .astype(dtype)
        .astype(mx.float32)
        * lns
    )
    u1, u2 = mx.split(ad_tp.astype(dtype) @ wup_t.T, 2, axis=-1)
    u1f = u1.astype(mx.float32)
    ffn_tp = ((u1f * mx.sigmoid(u1f)) * u2.astype(mx.float32)).astype(dtype) @ wdn_t.T
    _chk(got_tp, (mid_t + mod_t768[..., 3840:4608].astype(mx.float32) * ffn_tp.astype(mx.float32)).astype(dtype))

    h_ro, ah_ro, nw_ro, w_ro = arr((s, na, 384)), arr((s, nt, 384)), f32((384,)), arr((3, 384), 0.05)
    r_got = folding_ops.indexed_readout(h_ro, ah_ro, ids, mask_swa, nw_ro, w_ro)
    ah_g = mx.where(mask_swa[None, :, None] != 0, ah_ro[:, ids_norm, :].astype(mx.float32), 0.0)
    x_ro = h_ro.astype(mx.float32) + ah_g
    _chk(r_got, (_ln(x_ro) * nw_ro) @ w_ro.astype(mx.float32).T, t=1e-3 if dtype == mx.float32 else tol)

    # Large-mean / small-variance row verifies exact 2-pass centered variance (no catastrophic cancellation)
    if dtype == mx.float32:
        a_hi = mx.array((1000.0 + 0.01 * rng.standard_normal((1, 4, 128))).astype(np.float32))
        sc_hi, sh_hi = mx.ones((1, 4, 128), mx.float32), mx.zeros((1, 4, 128), mx.float32)
        w_id = mx.concatenate([mx.eye(128, dtype=mx.float32)] * 4, axis=0)
        q_hi, *_ = folding_ops.dt_pre_attn(a_hi, sc_hi, sh_hi, w_id, mx.zeros((128,), mx.float32), pre_sigmoid=True)
        _chk(q_hi, _ln(a_hi), t=1e-4)

    # 4. General public MLX ops: token_atom_mean & outer_product_mean
    idx_m = mx.array(rng.integers(0, na, size=(nt, 14), dtype=np.int32))
    msk_m = mx.array((rng.random((nt, 14)) > 0.3).astype(np.float32))
    q_m = arr((s, na, 128))
    tam_got = hp.token_atom_mean(q_m, idx_m, msk_m, eps=1e-6)
    tam_ref = (
        mx.sum(q_m[:, idx_m, :].astype(mx.float32) * msk_m[None, :, :, None], axis=-2)
        / (mx.sum(msk_m, axis=-1)[None, :, None] + 1e-6)
    ).astype(dtype)
    _chk(tam_got, tam_ref)

    a_o, b_o = arr((12, 20, 16)), arr((12, 20, 16))
    den = mx.array(rng.uniform(1.0, 5.0, (20, 20)).astype(np.float32))
    wp, bp, add_o = arr((64, 256)), f32((64,)), arr((20, 20, 64))
    opm_got = hp.outer_product_mean(
        a_o,
        b_o,
        den,
        proj_weight=wp,
        proj_bias=bp,
        bias_div_num=True,
        add_to=add_o,
        scale=mx.array(0.5, mx.float32),
        chunk_size=7,
    )
    op_ref = mx.einsum("sic,sjd->ijcd", a_o.astype(mx.float32), b_o.astype(mx.float32)).reshape(20, 20, 256)
    opm_ref = (
        add_o.astype(mx.float32)
        + 0.5 * ((op_ref / den[..., None]).astype(dtype) @ wp.T).astype(mx.float32)
        + 0.5 * (bp / den[..., None])
    ).astype(dtype)
    _chk(opm_got, opm_ref)

    # float16 deep-MSA outer_product_mean must not overflow (pre-scaled by 1/S)
    if dtype == mx.float32:
        a_fp16 = mx.full((512, 8, 16), 2.0, dtype=mx.float16)
        b_fp16 = mx.full((512, 8, 16), 2.0, dtype=mx.float16)
        d_fp16 = mx.full((8, 8), 512.0, dtype=mx.float32)
        w_fp16 = mx.full((32, 256), 0.1, dtype=mx.float16)
        out_fp16 = hp.outer_product_mean(a_fp16, b_fp16, d_fp16, proj_weight=w_fp16)
        mx.eval(out_fp16)
        assert np.isfinite(np.asarray(out_fp16.astype(mx.float32))).all()
        np.testing.assert_allclose(np.asarray(out_fp16.astype(mx.float32)), 4.0 * 256 * 0.1, atol=2.0, rtol=2e-2)


@pytest.mark.parametrize(("dtype", "tol"), [(mx.float32, 2e-4), (mx.bfloat16, 4e-2)])
@pytest.mark.parametrize("bias_mode", ["batched", "shared", "multi_axis"])
def test_windowed_biased_attention_metal_backward(dtype, tol, bias_mode):
    if not hp.available():
        pytest.skip("Metal GPU unavailable")
    rng = np.random.default_rng(919 + len(bias_mode))
    n, h, d, wq, wk = 96, 4, 32, 32, 128
    nw = n // wq
    batch = (2, 3, 2) if bias_mode == "multi_axis" else (2,)
    b_sh = (
        (1, 3, 1, nw, h, wq, wk)
        if bias_mode == "multi_axis"
        else ((nw, h, wq, wk) if bias_mode == "shared" else (*batch, nw, h, wq, wk))
    )
    q = mx.array((rng.standard_normal((*batch, n, h, d)) * 0.4).astype(np.float32)).astype(dtype)
    k = mx.array((rng.standard_normal((*batch, n, h, d)) * 0.4).astype(np.float32)).astype(dtype)
    v = mx.array((rng.standard_normal((*batch, n, h, d)) * 0.4).astype(np.float32)).astype(dtype)
    bias = mx.array((rng.standard_normal(b_sh) * 0.2).astype(np.float32))
    mask_np = np.broadcast_to(np.arange(n) < 75, (*batch, n)).copy()
    mask_np[0] = False  # all-masked batch row: must produce finite zero gradients, no NaNs
    mask = mx.array(mask_np)
    qb = mx.array((rng.standard_normal((h, d)) * 0.2).astype(np.float32))
    gate = mx.array((rng.standard_normal((*batch, n, h, d)) * 0.4).astype(np.float32)).astype(dtype)
    dy = mx.array((rng.standard_normal((*batch, n, h, d)) * 0.3).astype(np.float32))

    def loss(qa, ka, va, ba, qba, ga, *, fb: bool):
        y = hp.windowed_biased_attention(
            qa, ka, va, ba, mask, window_queries=wq, window_keys=wk, q_bias=qba, gate=ga, fallback=fb
        )
        return mx.sum(y.astype(mx.float32) * dy)

    v_m, g_m = mx.value_and_grad(lambda *xs: loss(*xs, fb=False), argnums=(0, 1, 2, 3, 4, 5))(q, k, v, bias, qb, gate)
    v_r, g_r = mx.value_and_grad(lambda *xs: loss(*xs, fb=True), argnums=(0, 1, 2, 3, 4, 5))(q, k, v, bias, qb, gate)
    mx.eval(v_m, v_r, *g_m, *g_r)
    np.testing.assert_allclose(float(v_m), float(v_r), atol=tol, rtol=tol)
    for gm, gr in zip(g_m, g_r, strict=True):
        gm_np = np.asarray(gm.astype(mx.float32))
        assert np.isfinite(gm_np).all()
        np.testing.assert_allclose(gm_np, np.asarray(gr.astype(mx.float32)), atol=tol, rtol=tol)
