"""Regression tests for the JAX cuequivariance drop-in frontend and Jaxpr-to-MLX runtime."""

from __future__ import annotations

import functools
import itertools
import sys
import types
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import highpairformer as cueq
from highpairformer import jax as hpf_jax
from highpairformer.jax import _mlx, _runtime
from tests.conftest import requires_mlx_metal, requires_stage_backend


def _count_calls(monkeypatch: pytest.MonkeyPatch, obj: object, attr: str) -> list[int]:
    calls = [0]
    orig = getattr(obj, attr)

    def wrapper(*args, **kwargs):
        calls[0] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(obj, attr, wrapper)
    return calls


def _trimul_weights(rng: np.random.Generator, c: int, dtype: jnp.dtype) -> dict[str, jax.Array]:
    scale = 1.0 / np.sqrt(c)
    nw = jnp.asarray(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb = jnp.asarray(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    return {
        "norm_in_weight": nw,
        "norm_in_bias": nb,
        "p_in_weight": jnp.asarray((rng.standard_normal((2 * c, c)) * scale).astype(np.float32), dtype=dtype),
        "g_in_weight": jnp.asarray((rng.standard_normal((2 * c, c)) * scale).astype(np.float32), dtype=dtype),
        "norm_out_weight": nw,
        "norm_out_bias": nb,
        "p_out_weight": jnp.asarray((rng.standard_normal((c, c)) * scale).astype(np.float32), dtype=dtype),
        "g_out_weight": jnp.asarray((rng.standard_normal((c, c)) * scale).astype(np.float32), dtype=dtype),
    }


def _ref_layer_norm(
    x: jax.Array, w: jax.Array, b: jax.Array, *, has_w: bool = True, has_b: bool = True
) -> jax.Array:
    xf = x.astype(jnp.float32)
    centered = xf - xf.mean(axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(centered), axis=-1, keepdims=True)
    out = centered * jax.lax.rsqrt(var + 1e-5)
    if has_w:
        out = out * w.astype(jnp.float32)
    if has_b:
        out = out + b.astype(jnp.float32)
    return out.astype(x.dtype)


@requires_stage_backend
def test_dropin_triangle_attention_parity() -> None:
    rng = np.random.default_rng(101)
    q = jnp.asarray(rng.standard_normal((1, 4, 2, 17, 32)).astype(np.float32), dtype=jnp.float16)
    k = jnp.asarray(rng.standard_normal((1, 4, 2, 17, 32)).astype(np.float32), dtype=jnp.float16)
    v = jnp.asarray(rng.standard_normal((1, 4, 2, 17, 32)).astype(np.float32), dtype=jnp.float16)
    bias = jnp.asarray(rng.standard_normal((1, 1, 2, 17, 17)).astype(np.float32))
    mask = jnp.asarray((rng.random((1, 4, 1, 1, 17)) > 0.2).astype(np.float32))

    @cueq.jit
    def run_mlx(qa, ka, va, ba, ma):
        return cueq.triangle_attention(qa, ka, va, ba, mask=ma)

    out_m, lse_m, amax_m = run_mlx(q, k, v, bias, mask)
    out_r, lse_r, amax_r = cueq.triangle_attention(q, k, v, bias, mask=mask, fallback=True)

    np.testing.assert_allclose(np.asarray(out_m, np.float32), np.asarray(out_r, np.float32), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(lse_m), np.asarray(lse_r), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(amax_m), np.asarray(amax_r), atol=2e-2, rtol=2e-2)


@requires_stage_backend
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
def test_dropin_trimul_and_swiglu_parity(direction: str) -> None:
    rng = np.random.default_rng(202)
    n, c, h = 24, 64, 128
    x = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32), dtype=jnp.bfloat16)
    mask = jnp.asarray((rng.random((n, n)) > 0.2).astype(np.float32))
    tm = _trimul_weights(rng, c, jnp.bfloat16)
    w12 = jnp.asarray((rng.standard_normal((2 * h, c)) * (c**-0.5)).astype(np.float32), dtype=jnp.bfloat16)
    w3 = jnp.asarray((rng.standard_normal((c, h)) * (h**-0.5)).astype(np.float32), dtype=jnp.bfloat16)

    def block(z, m, tm_w, m12, m3, *, fb: bool | None = None):
        upd = cueq.triangle_multiplicative_update(z, direction=direction, mask=m, **tm_w, fallback=fb)
        return cueq.swiglu_transition(
            z, tm_w["norm_in_weight"], tm_w["norm_in_bias"], m12, m3, update=upd, residual=True, fallback=fb
        )

    out_m = cueq.jit(block)(x, mask, tm, w12, w3)
    out_r = block(x, mask, tm, w12, w3, fb=True)

    np.testing.assert_allclose(np.asarray(out_m, np.float32), np.asarray(out_r, np.float32), atol=6e-2, rtol=5e-2)


@requires_mlx_metal
@pytest.mark.parametrize("direction,with_mask", [("outgoing", True), ("incoming", False)])
def test_dropin_trimul_float32_lowers_and_matches(
    monkeypatch: pytest.MonkeyPatch, direction: str, with_mask: bool
) -> None:
    import highpairformer.mlx as hpf_mlx

    mlx_calls = _count_calls(monkeypatch, hpf_mlx, "triangle_multiplicative_update")
    rng = np.random.default_rng(209)
    n, c = 32, 64
    x = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32) * 0.5)
    mask = jnp.asarray((rng.random((n, n)) > 0.2).astype(np.float32)) if with_mask else None
    tm = _trimul_weights(rng, c, jnp.float32)
    wp_out = tm.pop("p_out_weight")

    def forward(z, wpo, *, fb: bool | None = None):
        upd = cueq.triangle_multiplicative_update(
            z, direction=direction, mask=mask, p_out_weight=wpo, **tm, fallback=fb
        )
        return z + upd

    out_m = cueq.jit(forward)(x, wp_out)
    assert mlx_calls[0] == 1
    out_r = forward(x, wp_out, fb=True)
    np.testing.assert_allclose(np.asarray(out_m), np.asarray(out_r), atol=1e-4, rtol=1e-4)

    vg_mlx = cueq.jit(cueq.value_and_grad(lambda z, w: jnp.sum(forward(z, w)), argnums=(0, 1)))
    val_m, (dz_m, dw_m) = vg_mlx(x, wp_out)
    val_r, (dz_r, dw_r) = jax.value_and_grad(
        lambda z, w: jnp.sum(forward(z, w, fb=True)), argnums=(0, 1)
    )(x, wp_out)
    np.testing.assert_allclose(np.asarray(val_m), np.asarray(val_r), atol=2e-3, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(dz_m), np.asarray(dz_r), atol=2e-3, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(dw_m), np.asarray(dw_r), atol=2e-3, rtol=1e-3)


def test_dropin_trimul_rejects_empty_channels() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        cueq.triangle_multiplicative_update(jnp.zeros((4, 4, 0), dtype=jnp.float32))


@requires_stage_backend
def test_value_and_grad_with_checkpoint_scan_and_linalg() -> None:
    rng = np.random.default_rng(303)
    w_layers = jnp.asarray(rng.standard_normal((3, 16, 16)).astype(np.float32) * 0.2)
    x = jnp.asarray(rng.standard_normal((6, 16)).astype(np.float32))
    mat = jnp.asarray(np.eye(4, dtype=np.float32) * 2.0 + rng.standard_normal((4, 4)).astype(np.float32) * 0.1)

    def loss_fn(params: tuple[jax.Array, jax.Array], inp: jax.Array) -> jax.Array:
        wl, m = params

        @jax.checkpoint
        def step(carry: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
            y = jax.nn.silu(carry @ w)
            top, _ = jax.lax.top_k(y, 4)
            return carry + 0.1 * y, jnp.sum(top)

        final, extras = jax.lax.scan(step, inp, wl)
        _, svals, _ = jnp.linalg.svd(m, full_matrices=False)
        lu, piv = jax.scipy.linalg.lu_factor(m)
        solved = jax.scipy.linalg.lu_solve((lu, piv), jnp.ones((4,), jnp.float32))
        return jnp.sum(final**2) + jnp.sum(extras) + jnp.sum(svals) + jnp.sum(solved**2)

    val_m, grad_m = cueq.value_and_grad(loss_fn)((w_layers, mat), x)
    val_r, grad_r = jax.value_and_grad(loss_fn)((w_layers, mat), x)

    np.testing.assert_allclose(np.asarray(val_m), np.asarray(val_r), atol=1e-4, rtol=1e-4)
    for gm, gr in zip(grad_m, grad_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=1e-3, rtol=1e-3)


@requires_stage_backend
def test_threefry_prng_bit_exact() -> None:
    @cueq.jit
    def sample_mlx(key: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.random.bits(key, (32, 32)), jax.random.normal(key, (32, 32), dtype=jnp.float32)

    key = jax.random.PRNGKey(42)
    bits_m, norm_m = sample_mlx(key)
    bits_r = jax.random.bits(key, (32, 32))
    norm_r = jax.random.normal(key, (32, 32), dtype=jnp.float32)
    np.testing.assert_array_equal(np.asarray(bits_m), np.asarray(bits_r))
    np.testing.assert_allclose(np.asarray(norm_m), np.asarray(norm_r), atol=1e-6, rtol=1e-6)


@requires_mlx_metal
def test_disable_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIGHPAIRFORMER_MLX", "0")
    assert not cueq.jax.available()

    @cueq.jit
    def add_one(x: jax.Array) -> jax.Array:
        return x + 1.0

    res = add_one(jnp.asarray([1.0, 2.0], jnp.float32))
    np.testing.assert_allclose(np.asarray(res), np.asarray([2.0, 3.0], np.float32))


@requires_stage_backend
def test_jit_and_grad_without_equinox(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "equinox", None)

    @cueq.jit
    def f(x: jax.Array) -> jax.Array:
        return jnp.sum(x * x)

    val, g = cueq.value_and_grad(f)(jnp.asarray([2.0, -3.0], jnp.float32))
    np.testing.assert_allclose(np.asarray(val), 13.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g), np.asarray([4.0, -6.0], jnp.float32), atol=1e-5)


@requires_stage_backend
def test_biased_attention_1d_mask_and_grad() -> None:
    rng = np.random.default_rng(404)
    q = jnp.asarray(rng.standard_normal((1, 16, 4, 32)).astype(np.float32), dtype=jnp.float16)
    k = jnp.asarray(rng.standard_normal((1, 16, 4, 32)).astype(np.float32), dtype=jnp.float16)
    v = jnp.asarray(rng.standard_normal((1, 16, 4, 32)).astype(np.float32), dtype=jnp.float16)
    bias = jnp.asarray(rng.standard_normal((1, 4, 16, 16)).astype(np.float32))
    mask_1d = jnp.asarray((rng.random((16,)) > 0.2).astype(np.float32))

    @cueq.jit
    def run_attn(qa, ka, va, ba, ma):
        return cueq.biased_attention(qa, ka, va, ba, mask=ma)

    out_m = run_attn(q, k, v, bias, mask_1d)
    out_r = cueq.biased_attention(q, k, v, bias, mask=mask_1d, fallback=True)
    np.testing.assert_allclose(np.asarray(out_m, np.float32), np.asarray(out_r, np.float32), atol=2e-2, rtol=2e-2)

    q32, k32, v32 = q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32)
    val_m, gm = cueq.value_and_grad(lambda qa: jnp.sum(cueq.biased_attention(qa, k32, v32, bias, mask=mask_1d)))(q32)
    val_r, gr = jax.value_and_grad(
        lambda qa: jnp.sum(cueq.biased_attention(qa, k32, v32, bias, mask=mask_1d, fallback=True))
    )(q32)
    np.testing.assert_allclose(np.asarray(val_m), np.asarray(val_r), atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=1e-3, rtol=1e-3)


@requires_stage_backend
def test_signed_integer_div_truncates_toward_zero() -> None:
    @cueq.jit
    def idiv(a: jax.Array, b: jax.Array) -> jax.Array:
        return jax.lax.div(a, b)

    got = idiv(jnp.asarray([-3, -5, 7], jnp.int32), jnp.asarray([2, -2, -2], jnp.int32))
    np.testing.assert_array_equal(np.asarray(got), np.asarray([-1, 2, -3], jnp.int32))


def test_kernel_backend_discovery_and_runtime_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys

    import highpairformer.kernels as kernels_pkg

    pkg_dir = tmp_path / "mock_kernels"
    be_dir = pkg_dir / "mockbe"
    be_dir.mkdir(parents=True)
    (be_dir / "__init__.py").write_text("def available() -> bool:\n    return True\n")

    monkeypatch.setattr(kernels_pkg, "__path__", [*kernels_pkg.__path__, str(pkg_dir)])
    _runtime._kernel_backend_modules.cache_clear()
    try:
        discovered = dict(_runtime._kernel_backend_modules())
        assert "mockbe" in discovered
        assert "metal" not in discovered

        monkeypatch.setattr(_runtime, "_mlx_backend", lambda: None)
        monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
        monkeypatch.setenv("HIGHPAIRFORMER_CUDA", "0")
        monkeypatch.setenv("HIGHPAIRFORMER_CUEQ", "0")

        assert cueq.available()
        assert cueq.jax.available()
        assert cueq.active_backend() == "mockbe"

        # Env var disables the discovered backend by name.
        monkeypatch.setenv("HIGHPAIRFORMER_MOCKBE", "0")
        assert not cueq.available()
        assert cueq.active_backend() is None
        monkeypatch.delenv("HIGHPAIRFORMER_MOCKBE")

        # Pinning execution to CPU disables GPU kernel backends.
        with jax.default_device(jax.devices("cpu")[0]):
            assert not cueq.available()
            assert cueq.active_backend() is None

        # jit / filter_jit / value_and_grad / grad run via XLA/Equinox when MLX is inactive.
        @cueq.jit
        def sq(x: jax.Array) -> jax.Array:
            return jnp.sum(x * x)

        @cueq.filter_jit
        def fsq(x: jax.Array, scale: float) -> jax.Array:
            return jnp.sum(x * x) * scale

        x = jnp.asarray([2.0, -3.0], jnp.float32)
        np.testing.assert_allclose(np.asarray(sq(x)), 13.0, atol=1e-5)
        np.testing.assert_allclose(np.asarray(fsq(x, 2.0)), 26.0, atol=1e-5)
        val, g = cueq.value_and_grad(sq)(x)
        np.testing.assert_allclose(np.asarray(val), 13.0, atol=1e-5)
        np.testing.assert_allclose(np.asarray(g), np.asarray([4.0, -6.0], jnp.float32), atol=1e-5)
    finally:
        sys.modules.pop("highpairformer.kernels.mockbe", None)
        _runtime._kernel_backend_modules.cache_clear()


def test_ops_dispatch_to_active_kernel_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def fake_triattn(q, k, v, bias, mask=None, scale=None, precision=None, *, layout="BNHSD", fallback=None):
        calls.append(
            (
                "triangle_attention",
                {
                    "layout": layout,
                    "fallback": fallback,
                    "shape": q.shape,
                    "bias_shape": bias.shape,
                    "precision": precision,
                },
            )
        )
        from highpairformer.jax import _ops

        return _ops._triattn_reference(
            q,
            k,
            v,
            bias,
            mask,
            scale=1.0 / (q.shape[-1] ** 0.5) if scale is None else scale,
            layout=layout,
            precision=cueq.Precision.DEFAULT,
        )

    def fake_trimul(x, direction="outgoing", **kwargs):
        calls.append(("triangle_multiplicative_update", {"direction": direction, "fallback": kwargs.get("fallback")}))
        return jnp.zeros_like(x)

    def fake_swiglu_supported(channels, w12, w3, *, matmul_dtype=jnp.bfloat16):
        return jnp.dtype(matmul_dtype) == jnp.bfloat16 and channels in (64, 768)

    def fake_swiglu_bf16(x, norm_weight, norm_bias, w12, w3, *, eps=1e-5, residual=True, update=None):
        calls.append(("swiglu_bf16", {"residual": residual, "has_update": update is not None}))
        return jnp.zeros_like(x, dtype=x.dtype if residual else jnp.bfloat16)

    fake_backend = types.SimpleNamespace(
        available=lambda: True,
        triangle_attention=fake_triattn,
        triangle_multiplicative_update=fake_trimul,
        supports_triangle_attention=lambda dt, d: d <= 32 or jnp.dtype(dt) != jnp.float32,
        swiglu_bf16_supported=fake_swiglu_supported,
        swiglu_bf16=fake_swiglu_bf16,
    )

    monkeypatch.setattr(_runtime, "_kernel_backend_modules", lambda: (("mockbe", fake_backend),))
    monkeypatch.setattr(_runtime, "_mlx_backend", lambda: None)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

    q = jnp.zeros((1, 2, 2, 4, 32), jnp.float16)
    bias = jnp.zeros((1, 1, 2, 4, 4), jnp.float32)
    cueq.triangle_attention(q, q, q, bias)
    assert calls[-1] == (
        "triangle_attention",
        {
            "layout": "BNHSD",
            "fallback": None,
            "shape": (1, 2, 2, 4, 32),
            "bias_shape": (1, 1, 2, 4, 4),
            "precision": None,
        },
    )

    # Backend-specific precision values (e.g. CUDA's "fp16x3") are forwarded untouched.
    cueq.triangle_attention(q, q, q, bias, precision="fp16x3")  # ty: ignore[invalid-argument-type]
    assert calls[-1][1]["precision"] == "fp16x3"

    # supports_triangle_attention respects masked inf != 1e9 on kernel backends.
    assert hpf_jax.supports_triangle_attention(jnp.float16, 32, masked=True, inf=1e9)
    assert not hpf_jax.supports_triangle_attention(jnp.float16, 32, masked=True, inf=1e12)

    # fallback=True bypasses the backend and uses the pure-JAX reference.
    calls.clear()
    cueq.triangle_attention(q, q, q, bias, fallback=True)
    assert calls == []

    # biased_attention routes through BNSHD triangle_attention when supported, else reference when fallback=None.
    q_ba = jnp.zeros((2, 4, 2, 32), jnp.float16)
    b_ba = jnp.zeros((2, 2, 4, 4), jnp.float32)
    cueq.biased_attention(q_ba, q_ba, q_ba, b_ba)
    assert calls[-1] == (
        "triangle_attention",
        {
            "layout": "BNSHD",
            "fallback": None,
            "shape": (2, 1, 4, 2, 32),
            "bias_shape": (2, 1, 2, 4, 4),
            "precision": None,
        },
    )

    # Shared bias axes map into triangle_attention's N axis without expanding bias over batch.
    rng = np.random.default_rng(311)
    q_sh = jnp.asarray(rng.standard_normal((4, 6, 2, 32)).astype(np.float32), jnp.float16)
    b_sh = jnp.asarray(rng.standard_normal((1, 2, 6, 6)).astype(np.float32))
    m_sh = jnp.asarray(rng.random((4, 1, 1, 6)) > 0.2)
    out_sh = cueq.biased_attention(q_sh, q_sh, q_sh, b_sh, mask=m_sh)
    ref_sh = cueq.biased_attention(q_sh, q_sh, q_sh, b_sh, mask=m_sh, fallback=True)
    assert calls[-1][1]["shape"] == (1, 4, 6, 2, 32)
    assert calls[-1][1]["bias_shape"] == (1, 1, 2, 6, 6)
    np.testing.assert_allclose(np.asarray(out_sh, np.float32), np.asarray(ref_sh, np.float32), atol=1e-3, rtol=1e-3)

    # Interleaved shared/unshared batch dims permute cleanly and preserve exact parity.
    q_il = jnp.asarray(rng.standard_normal((2, 3, 4, 5, 2, 32)).astype(np.float32), jnp.float16)
    b_il = jnp.asarray(rng.standard_normal((2, 1, 4, 2, 5, 5)).astype(np.float32))
    m_il = jnp.asarray(rng.random((2, 3, 1, 1, 1, 5)) > 0.2)
    out_il = cueq.biased_attention(q_il, q_il, q_il, b_il, mask=m_il)
    ref_il = cueq.biased_attention(q_il, q_il, q_il, b_il, mask=m_il, fallback=True)
    assert calls[-1][1]["shape"] == (8, 3, 5, 2, 32)
    assert calls[-1][1]["bias_shape"] == (8, 1, 2, 5, 5)
    np.testing.assert_allclose(np.asarray(out_il, np.float32), np.asarray(ref_il, np.float32), atol=1e-3, rtol=1e-3)

    calls.clear()
    q_fp32_d64 = jnp.zeros((2, 4, 2, 64), jnp.float32)
    cueq.biased_attention(q_fp32_d64, q_fp32_d64, q_fp32_d64, b_ba)
    assert calls == []

    cueq.biased_attention(q_fp32_d64, q_fp32_d64, q_fp32_d64, b_ba, fallback=False)
    assert calls[-1] == (
        "triangle_attention",
        {
            "layout": "BNSHD",
            "fallback": False,
            "shape": (2, 1, 4, 2, 64),
            "bias_shape": (2, 1, 2, 4, 4),
            "precision": None,
        },
    )

    # triangle_multiplicative_update dispatches to backend.
    calls.clear()
    z = jnp.zeros((4, 4, 64), jnp.bfloat16)
    cueq.triangle_multiplicative_update(z, key=jax.random.PRNGKey(0))
    assert calls[-1] == ("triangle_multiplicative_update", {"direction": "outgoing", "fallback": None})

    # supports_swiglu permits channels > 512 on kernel backends and respects matmul precision.
    w12_768 = jnp.zeros((3072, 768), jnp.bfloat16)
    w3_768 = jnp.zeros((768, 1536), jnp.bfloat16)
    assert hpf_jax.supports_swiglu(jnp.bfloat16, 768, w12_768, w3_768)
    with jax.default_matmul_precision("highest"):
        assert not hpf_jax.supports_swiglu(jnp.bfloat16, 768, w12_768, w3_768)

    # swiglu_transition dispatches to swiglu_bf16 and restores stream dtype when residual=False.
    calls.clear()
    x32 = jnp.zeros((4, 64), jnp.float32)
    nw = jnp.ones((64,), jnp.float32)
    nb = jnp.zeros((64,), jnp.float32)
    w12 = jnp.zeros((128, 64), jnp.bfloat16)
    w3 = jnp.zeros((64, 128), jnp.bfloat16)
    out_sw = cueq.swiglu_transition(x32, nw, nb, w12, w3, residual=False, matmul_dtype=jnp.bfloat16)
    assert out_sw.dtype == jnp.float32
    assert calls[-1] == ("swiglu_bf16", {"residual": False, "has_update": False})

    # cueq.jit fast path handles pure array args, None, and mixed static args on non-MLX hosts.
    @cueq.jit
    def add_scaled(a: jax.Array, b: jax.Array | None, factor: float = 1.0) -> jax.Array:
        return (a if b is None else a + b) * factor

    arr = jnp.asarray([1.0, 2.0], jnp.float32)
    np.testing.assert_allclose(np.asarray(add_scaled(arr, None)), np.asarray([1.0, 2.0]))
    np.testing.assert_allclose(np.asarray(add_scaled(arr, arr)), np.asarray([2.0, 4.0]))
    np.testing.assert_allclose(np.asarray(add_scaled(arr, arr, 3.0)), np.asarray([6.0, 12.0]))


@requires_stage_backend
def test_scalar_random_bits_and_batched_dynamic_loop():
    def run(key, limits):
        bits = jax.random.bits(key, (), dtype=jnp.uint32)

        def one(limit):
            return jax.lax.fori_loop(0, limit, lambda i, x: x + jnp.arcsinh(i.astype(jnp.float32)), 0.0)

        return bits, jax.vmap(one)(limits)

    args = jax.random.key(42), jnp.array([0, 2, 4])
    got_bits, got_loop = cueq.jit(run)(*args)
    bits, loop = run(*args)
    np.testing.assert_array_equal(got_bits, bits)
    np.testing.assert_allclose(got_loop, loop, rtol=1e-6, atol=1e-6)


@requires_stage_backend
def test_gather_retains_unit_slice_dimensions():
    def run(x, i):
        dims = jax.lax.GatherDimensionNumbers(offset_dims=(0, 1), collapsed_slice_dims=(), start_index_map=(1,))
        return jax.lax.gather(x, i, dims, (1, 1)) + jnp.empty((1, 1), x.dtype)

    args = jnp.arange(6).reshape(1, 6), jnp.array([3])
    np.testing.assert_array_equal(cueq.jit(run)(*args), run(*args))


@requires_stage_backend
def test_gather_windows_with_nonzero_start_and_clipping():
    dims = jax.lax.GatherDimensionNumbers(offset_dims=(1, 2), collapsed_slice_dims=(), start_index_map=(0, 1))

    def read(x, starts):
        return jax.lax.gather(x, starts, dims, (1, 3), mode="clip")

    args = jnp.arange(20).reshape(4, 5), jnp.array([[1, 1], [9, 4], [-2, -1]])
    np.testing.assert_array_equal(cueq.jit(read)(*args), read(*args))


@requires_stage_backend
def test_scaled_bessel_value_and_gradient_across_series_boundary():
    x = jnp.array([-1000.0, -16.01, -15.99, -1.0, 0.0, 1.0, 16.0, 1000.0])
    fn = jax.value_and_grad(lambda a: jax.scipy.special.i0e(a).sum())
    actual = cueq.jit(fn)(x)
    ref = fn(x)
    for got, expected in zip(actual, ref, strict=True):
        np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-7)


@requires_stage_backend
def test_host_callbacks_inside_scan() -> None:
    seen_debug: list[tuple[int, float]] = []
    seen_io: list[int] = []

    def on_debug(idx, val) -> None:
        seen_debug.append((int(idx), float(val)))

    def on_io(idx):
        seen_io.append(int(idx))
        return np.int32(int(idx) + 1)

    def run(x: jax.Array) -> jax.Array:
        def body(carry: jax.Array, i: jax.Array) -> tuple[jax.Array, None]:
            next_val = carry + 1.0
            jax.debug.callback(on_debug, i, next_val[0])
            step_plus = jax.experimental.io_callback(on_io, jax.ShapeDtypeStruct((), jnp.int32), i)
            return next_val + step_plus.astype(carry.dtype), None

        out, _ = jax.lax.scan(body, x, jnp.arange(4))
        return out

    x = jnp.asarray([1.0, 2.0], dtype=jnp.bfloat16)
    got = cueq.jit(run)(x)
    np.testing.assert_allclose(np.asarray(got, np.float32), np.array([15.0, 16.0], np.float32))
    assert seen_debug == [(0, 2.0), (1, 4.0), (2, 7.0), (3, 11.0)]
    assert seen_io == [0, 1, 2, 3]


@requires_mlx_metal
def test_host_callbacks_short_scan_sync_and_io_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    sync_calls = _count_calls(monkeypatch, mx, "synchronize")
    events: list[tuple[str, int, int]] = []

    def on_progress(i) -> None:
        # Must receive a concrete host ndarray (not an mx tracer) after Metal sync ran.
        assert isinstance(i, np.ndarray)
        events.append(("debug", int(i), sync_calls[0]))

    def on_none(i) -> None:
        events.append(("io_none", int(i), sync_calls[0]))

    def on_pair(val):
        arr = np.asarray(val, dtype=np.float32)
        return (val, np.asarray(arr * 2.0, dtype=val.dtype))

    @jax.jit
    def nested_log(idx: jax.Array) -> None:
        jax.debug.callback(on_progress, idx)

    def run(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        def body(carry: jax.Array, i: jax.Array) -> tuple[jax.Array, jax.Array]:
            z = carry @ jnp.ones((8, 8), dtype=carry.dtype) * 0.25 + 1.0
            nested_log(i)
            jax.experimental.io_callback(on_none, None, i, ordered=True)
            a, b = jax.experimental.io_callback(
                on_pair,
                (jax.ShapeDtypeStruct(carry.shape, carry.dtype), jax.ShapeDtypeStruct(carry.shape, carry.dtype)),
                z,
            )
            return a, b[0]

        return jax.lax.scan(body, x, jnp.arange(3))

    x = jnp.ones((8, 8), dtype=jnp.bfloat16)
    got, got_ys = cueq.jit(run)(x)
    np.testing.assert_allclose(np.asarray(got, np.float32), np.full((8, 8), 15.0, np.float32), atol=5e-2, rtol=5e-2)
    expected_ys = np.broadcast_to(np.array([[6.0], [14.0], [30.0]], np.float32), (3, 8))
    np.testing.assert_allclose(np.asarray(got_ys, np.float32), expected_ys, atol=5e-2, rtol=5e-2)
    # 3 iterations x 3 callbacks each, each triggering mx.synchronize before executing the callback.
    assert [tag for tag, _, _ in events] == ["debug", "io_none"] * 3
    assert [idx for _, idx, _ in events] == [0, 0, 1, 1, 2, 2]
    sync_counts = [sc for _, _, sc in events]
    assert all(b > a for a, b in itertools.pairwise(sync_counts))
    assert sync_calls[0] >= 9


@requires_mlx_metal
def test_jaxpr_liveness_frees_dead_intermediates() -> None:
    import mlx.core as mx

    def chain(x: jax.Array) -> jax.Array:
        y = x
        for _ in range(16):
            y = jnp.sin(y) + 0.1
        return y

    x = jnp.ones((512, 512, 8), dtype=jnp.float32)  # 8 MiB per tensor; 16 steps = 128+ MiB if retained
    exe = _mlx.compile_stage(chain, (x,))
    plan = _mlx._get_jaxpr_plan(exe._closed.jaxpr, exe._cache)
    assert plan.release_after
    mx.clear_cache()
    mx.reset_peak_memory()
    base = mx.get_active_memory()
    out = exe(x)
    mx.synchronize()
    peak_delta_mb = (mx.get_peak_memory() - base) / (1024**2)
    ref = chain(x)
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), atol=1e-5, rtol=1e-5)
    assert peak_delta_mb < 64.0


@requires_mlx_metal
@pytest.mark.parametrize("dtype,has_w,has_b", [
    (jnp.bfloat16, True, True),
    (jnp.bfloat16, True, False),
    (jnp.float16, True, True),
    (jnp.float32, True, True),
    (jnp.float32, False, False),
])
def test_layer_norm_peephole_fusion_parity_and_grad(dtype: jnp.dtype, has_w: bool, has_b: bool) -> None:
    rng = np.random.default_rng(404)
    c = 64
    x = jnp.asarray(rng.standard_normal((12, 16, c)).astype(np.float32), dtype=dtype)
    w = jnp.asarray(rng.uniform(0.7, 1.3, (c,)).astype(np.float32))
    b = jnp.asarray(rng.standard_normal((c,)).astype(np.float32) * 0.1)

    def ln(inp: jax.Array, wt: jax.Array, bs: jax.Array) -> jax.Array:
        return _ref_layer_norm(inp, wt, bs, has_w=has_w, has_b=has_b)

    exe = _mlx.compile_stage(ln, (x, w, b))
    plan = _mlx._get_jaxpr_plan(exe._closed.jaxpr, exe._cache)
    assert any(name.startswith("hpf_mlx_ln_") for name, _, _ in plan.overrides.values())

    got = exe(x, w, b)
    want = ln(x, w, b)
    tol = 1e-5 if dtype == jnp.float32 else 2e-2
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(want, np.float32), atol=tol, rtol=tol)

    if dtype == jnp.float32:
        val_m, g_m = cueq.value_and_grad(lambda a, wt, bs: jnp.sum(ln(a, wt, bs) ** 2), argnums=(0, 1, 2))(x, w, b)
        val_r, g_r = jax.value_and_grad(lambda a, wt, bs: jnp.sum(ln(a, wt, bs) ** 2), argnums=(0, 1, 2))(x, w, b)
        np.testing.assert_allclose(np.asarray(val_m), np.asarray(val_r), atol=1e-4, rtol=1e-4)
        for gm, gr in zip(g_m, g_r, strict=True):
            np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=1e-3, rtol=1e-3)


@requires_mlx_metal
def test_dynamic_slice_compilable_in_scan_with_clamping() -> None:
    rng = np.random.default_rng(505)
    arr = jnp.asarray(rng.standard_normal((10, 8)).astype(np.float32))
    starts = jnp.asarray([-2, 0, 3, 9], dtype=jnp.int32)

    def run(x: jax.Array, idx: jax.Array) -> jax.Array:
        def step(acc: jax.Array, s: jax.Array) -> tuple[jax.Array, jax.Array]:
            sl = jax.lax.dynamic_slice_in_dim(x, s, 4, axis=0)
            return acc + sl, sl

        total, slabs = jax.lax.scan(step, jnp.zeros((4, 8), jnp.float32), idx)
        return total + jnp.sum(slabs, axis=0)

    exe = _mlx.compile_stage(run, (arr, starts))
    scan_eqns = [e for e in exe._closed.jaxpr.eqns if e.primitive.name == "scan"]
    assert scan_eqns
    assert _mlx._compilable_scan_cost(scan_eqns[0].params["jaxpr"].jaxpr) is not None

    got = exe(arr, starts)
    want = run(arr, starts)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-5, rtol=1e-5)


@requires_mlx_metal
@pytest.mark.parametrize("rows,n,compilable", [(1, 76, True), (256, 256, False)])
def test_triangle_attention_keeps_a_scan_uncompiled_only_when_its_output_is_flushed(
    rows: int, n: int, compilable: bool
) -> None:
    # A diffusion transformer's token attention (one row) used to keep its whole denoising loop uncompiled.
    q = jnp.zeros((1, rows, n, 4, 32), jnp.bfloat16)
    bias = jnp.zeros((1, 1, 4, n, n), jnp.float32)

    def run(x: jax.Array, b: jax.Array) -> jax.Array:
        def step(carry: jax.Array, _: None) -> tuple[jax.Array, None]:
            return cueq.triangle_attention(carry, carry, carry, b, layout="BNSHD")[0], None

        return jax.lax.scan(step, x, None, length=3)[0]

    exe = _mlx.compile_stage(run, (q, bias))
    (scan,) = [e for e in exe._closed.jaxpr.eqns if e.primitive.name == "scan"]
    assert (_mlx._compilable_scan_cost(scan.params["jaxpr"].jaxpr) is not None) == compilable


@requires_mlx_metal
def test_nested_uncompiled_outer_jaxpr_releases_dead_buffers_before_scan() -> None:
    """Dead tensors from an uncompiled outer Jaxpr must not stay pinned while an inner scan executes."""
    import mlx.core as mx

    active_in_scan: list[float] = []

    def record_active(_step) -> None:
        active_in_scan.append(mx.get_active_memory() / (1024**2))

    def stage(x: jax.Array) -> jax.Array:
        # Produce 16 x 16 MiB = 256 MiB of dead intermediates before the inner scan.
        y = x
        for _ in range(16):
            y = jnp.sin(y) + 0.05

        def step(carry: jax.Array, i: jax.Array) -> tuple[jax.Array, None]:
            out = carry * 0.99 + 0.01
            jax.debug.callback(record_active, i)
            return out, None

        out, _ = jax.lax.scan(step, y, jnp.arange(3))
        return out

    x = jnp.ones((512, 512, 16), dtype=jnp.float32)  # 16 MiB
    exe = _mlx.compile_stage(stage, (x,))
    mx.clear_cache()
    base_mb = mx.get_active_memory() / (1024**2)
    out = exe(x)
    mx.synchronize()
    assert len(active_in_scan) == 3
    # Without dead-variable freeing, active delta inside the scan would be >= 256 MiB.
    assert max(active_in_scan) - base_mb < 96.0
    np.testing.assert_allclose(np.asarray(out), np.asarray(stage(x)), atol=1e-4, rtol=1e-4)


@requires_mlx_metal
def test_forward_stage_without_host_callbacks_avoids_host_syncs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A forward stage with scan, dynamic_slice, LayerNorm, trimul, triattn, and swiglu must not host-sync."""
    import mlx.core as mx

    rng = np.random.default_rng(606)
    n, c, h, d = 16, 64, 2, 32
    dtype = jnp.bfloat16

    def mk(shape: tuple[int, ...], scale: float = 0.05, dt: jnp.dtype = dtype) -> jax.Array:
        return jnp.asarray(rng.standard_normal(shape).astype(np.float32) * scale, dtype=dt)

    z0 = mk((n, n, c), 0.2)
    mask = jnp.ones((n, n), dtype=jnp.float32)
    table = mk((8, n, c), 0.1)
    starts = jnp.asarray([0, 2, 4], dtype=jnp.int32)
    w_tm = (
        jnp.ones((3, c), jnp.float32),
        jnp.zeros((3, c), jnp.float32),
        mk((3, 2 * c, c)),
        mk((3, 2 * c, c)),
        jnp.ones((3, c), jnp.float32),
        jnp.zeros((3, c), jnp.float32),
        mk((3, c, c)),
        mk((3, c, c)),
    )
    w_sw = (
        jnp.ones((3, c), jnp.float32),
        jnp.zeros((3, c), jnp.float32),
        mk((3, 2 * 2 * c, c)),
        mk((3, c, 2 * c)),
    )
    w_qkv = mk((3, 3 * h * d, c))
    w_bias = mk((3, h, c))

    def stage(z, m, tbl, idxs, tm, sw, qkv_w, bias_w):
        def step(carry, xs):
            idx, nw1, nb1, wp1, wg1, nw2, nb2, wp2, wg2, snw, snb, w12, w3, wqkv, wb = xs
            sl = jax.lax.dynamic_slice_in_dim(tbl, idx, 2, axis=0).mean(axis=0)
            carry = carry + sl[None, :, :]
            carry = carry + cueq.triangle_multiplicative_update(
                carry,
                direction="outgoing",
                mask=m,
                norm_in_weight=nw1,
                norm_in_bias=nb1,
                p_in_weight=wp1,
                g_in_weight=wg1,
                norm_out_weight=nw2,
                norm_out_bias=nb2,
                p_out_weight=wp2,
                g_out_weight=wg2,
            )
            normed = _ref_layer_norm(carry, nw1, nb1)
            qkv = jnp.einsum("ijc,dc->ijd", normed, wqkv).reshape(n, n, 3, h, d)
            bias = jnp.einsum("ijc,hc->hij", normed, wb)[None, None].astype(jnp.float32)
            attn, _, _ = cueq.triangle_attention(
                qkv[:, :, 0][None],
                qkv[:, :, 1][None],
                qkv[:, :, 2][None],
                bias=bias,
                mask=m.astype(jnp.bool_).reshape(1, n, 1, 1, n),
                scale=d**-0.5,
                layout="BNSHD",
            )
            carry = carry + attn.reshape(n, n, h * d).astype(carry.dtype)
            carry = cueq.swiglu_transition(carry, snw, snb, w12, w3, residual=True, matmul_dtype=dtype)
            return carry, None

        out, _ = jax.lax.scan(step, z, (idxs, *tm, *sw, qkv_w, bias_w))
        return out

    args = (z0, mask, table, starts, w_tm, w_sw, w_qkv, w_bias)
    exe = _mlx.compile_stage(stage, args)
    # Warm up once (kernel compilation / constant upload).
    warm = exe(*args)
    assert np.isfinite(np.asarray(warm, np.float32)).all()

    sync_calls = _count_calls(monkeypatch, mx, "synchronize")
    eval_calls = _count_calls(monkeypatch, mx, "eval")
    out = exe(*args)
    assert np.isfinite(np.asarray(out, np.float32)).all()
    assert sync_calls[0] == 0
    # Only the single final output materialization at stage exit may call mx.eval.
    assert eval_calls[0] <= 1


def test_cueq_backend_dispatch_padding_and_wide_trimul(monkeypatch: pytest.MonkeyPatch) -> None:
    from highpairformer.jax import _ops
    from highpairformer.kernels import cueq as cueq_be

    seen: list[dict[str, object]] = []

    def fake_cueq_triattn(q, k, v, *, bias, mask, scale, precision=None):
        seen.append({"q": q.shape, "k": k.shape, "bias": bias.shape, "mask": None if mask is None else mask.shape})
        return _ops._triattn_reference(
            q, k, v, bias, mask, scale=scale, layout="BNHSD", precision=cueq.Precision.DEFAULT
        )

    def fake_lnt(x, w, b, *, eps=1e-5, layout="bijd->bijd"):
        if layout == "bijd->bdij":
            return jnp.moveaxis(_ops._layer_norm(x, w, b, eps), -1, 1)
        if layout == "bdij->bijd":
            return _ops._layer_norm(jnp.moveaxis(x, 1, -1), w, b, eps)
        raise ValueError(layout)

    fake_cueq = types.SimpleNamespace(Precision=cueq.Precision, triangle_attention=fake_cueq_triattn)
    monkeypatch.setattr(cueq_be, "load_cueq", lambda: fake_cueq)
    monkeypatch.setattr(cueq_be, "_layer_norm_transpose", lambda: fake_lnt)
    monkeypatch.setattr(cueq_be, "available", lambda: True)
    monkeypatch.setattr(_runtime, "_mlx_backend", lambda: None)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setenv("HIGHPAIRFORMER_CUDA", "0")

    assert cueq.active_backend() == "cueq"
    assert cueq_be.supports_triangle_attention(jnp.bfloat16, 32)
    assert cueq_be.supports_triangle_attention(jnp.float32, 32)
    assert not cueq_be.supports_triangle_attention(jnp.float32, 64)
    assert cueq_be.supports_trimul(jnp.zeros((8, 8, 512), jnp.bfloat16))
    assert not cueq_be.supports_trimul(jnp.zeros((8, 8, 512), jnp.bfloat16), c_hidden=128)

    # BNSHD + non-multiple-of-8 S_kv pads K/V/bias to 16 and matches the unpadded reference.
    rng = np.random.default_rng(707)
    q = jnp.asarray(rng.standard_normal((1, 4, 13, 2, 32)).astype(np.float32), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((1, 4, 13, 2, 32)).astype(np.float32), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((1, 4, 13, 2, 32)).astype(np.float32), jnp.bfloat16)
    bias = jnp.asarray(rng.standard_normal((1, 1, 2, 13, 13)).astype(np.float32))
    out, lse, amax = cueq.triangle_attention(q, k, v, bias, mask=None, layout="BNSHD")
    ref_out, ref_lse, ref_amax = cueq.triangle_attention(q, k, v, bias, mask=None, layout="BNSHD", fallback=True)
    assert seen[-1] == {"q": (1, 4, 2, 13, 32), "k": (1, 4, 2, 16, 32), "bias": (1, 1, 2, 13, 16), "mask": None}
    np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref_out, np.float32), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(lse), np.asarray(ref_lse), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(amax), np.asarray(ref_amax), atol=1e-4, rtol=1e-4)

    # Wide-channel (c_z=256) BF16 TriMul matches the reference in both directions.
    n, c = 12, 256
    x = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32), jnp.bfloat16)
    mask = jnp.asarray((rng.random((n, n)) > 0.2).astype(np.float32), jnp.bfloat16)
    weights = {"mask": mask, **_trimul_weights(rng, c, jnp.bfloat16)}
    for direction in ("outgoing", "incoming"):
        got = cueq.triangle_multiplicative_update(x, direction=direction, **weights)
        want = cueq.triangle_multiplicative_update(x, direction=direction, **weights, fallback=True)
        np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(want, np.float32), atol=5e-2, rtol=5e-2)


def test_cueq_cuda_parity() -> None:
    from highpairformer.kernels import cueq as cueq_be

    if not cueq_be.available():
        pytest.skip("cuEquivariance CUDA backend not available")

    assert cueq.active_backend() in ("cuda", "cueq")
    rng = np.random.default_rng(808)

    # Triangle attention (BNHSD + BNSHD, non-multiple-of-8 S_kv, mask=None and mask=bool, plus grad).
    for layout in ("BNHSD", "BNSHD"):
        shape = (1, 13, 4, 13, 32) if layout == "BNHSD" else (1, 13, 13, 4, 32)
        q = jnp.asarray(rng.standard_normal(shape).astype(np.float32), jnp.bfloat16)
        k = jnp.asarray(rng.standard_normal(shape).astype(np.float32), jnp.bfloat16)
        v = jnp.asarray(rng.standard_normal(shape).astype(np.float32), jnp.bfloat16)
        bias = jnp.asarray(rng.standard_normal((1, 1, 4, 13, 13)).astype(np.float32))
        def run_attn(qa, ka, va, ba, ma, lay=layout):
            return cueq.triangle_attention(qa, ka, va, ba, mask=ma, layout=lay)

        run_attn_jit = jax.jit(run_attn)
        for mask in (None, jnp.asarray(rng.random((1, 13, 1, 1, 13)) > 0.2)):
            out, lse, amax = run_attn_jit(q, k, v, bias, mask)
            ref_out, ref_lse, ref_amax = cueq.triangle_attention(q, k, v, bias, mask=mask, layout=layout, fallback=True)
            np.testing.assert_allclose(
                np.asarray(out, np.float32), np.asarray(ref_out, np.float32), atol=3e-2, rtol=3e-2
            )
            np.testing.assert_allclose(np.asarray(lse), np.asarray(ref_lse), atol=2e-2, rtol=2e-2)
            np.testing.assert_allclose(np.asarray(amax), np.asarray(ref_amax), atol=2e-2, rtol=2e-2)
        g_q = jax.jit(
            jax.grad(
                lambda qa, ka=k, va=v, ba=bias, lay=layout: jnp.sum(
                    cueq.triangle_attention(qa, ka, va, ba, layout=lay)[0].astype(jnp.float32)
                )
            )
        )(q)
        assert np.isfinite(np.asarray(g_q, np.float32)).all()

    # Wide (c_z=256) and standard (c_z=64) TriMul forward parity + finite backward.
    for c in (64, 256):
        n = 16
        x = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32), jnp.bfloat16)
        mask = jnp.asarray((rng.random((n, n)) > 0.2).astype(np.float32), jnp.bfloat16)
        weights = {"mask": mask, **_trimul_weights(rng, c, jnp.bfloat16)}
        for direction in ("outgoing", "incoming"):
            got = jax.jit(
                lambda z, d=direction, kw=weights: cueq.triangle_multiplicative_update(z, direction=d, **kw)
            )(x)
            want = cueq.triangle_multiplicative_update(x, direction=direction, fallback=True, **weights)
            np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(want, np.float32), atol=5e-2, rtol=5e-2)

            g_got = jax.jit(
                jax.grad(
                    lambda z, d=direction, kw=weights: jnp.sum(
                        cueq.triangle_multiplicative_update(z, direction=d, **kw).astype(jnp.float32)
                    )
                )
            )(x)
            assert np.isfinite(np.asarray(g_got, np.float32)).all()

    # vmap + grad over zero-copy BNSHD triangle_attention.
    q_vm = jnp.asarray(rng.standard_normal((2, 1, 16, 16, 4, 32)).astype(np.float32), jnp.bfloat16)
    b_vm = jnp.asarray(rng.standard_normal((2, 1, 1, 4, 16, 16)).astype(np.float32), jnp.bfloat16)
    got_vm = jax.jit(jax.vmap(lambda qa, ba: cueq.triangle_attention(qa, qa, qa, ba, layout="BNSHD")[0]))(q_vm, b_vm)
    ref_vm = jax.vmap(lambda qa, ba: cueq.triangle_attention(qa, qa, qa, ba, layout="BNSHD", fallback=True)[0])(
        q_vm, b_vm
    )
    np.testing.assert_allclose(np.asarray(got_vm, np.float32), np.asarray(ref_vm, np.float32), atol=3e-2, rtol=3e-2)
    g_vm = jax.jit(
        jax.vmap(
            jax.grad(
                lambda qa, ba: jnp.sum(cueq.triangle_attention(qa, qa, qa, ba, layout="BNSHD")[0].astype(jnp.float32))
            )
        )
    )(q_vm, b_vm)
    assert np.isfinite(np.asarray(g_vm, np.float32)).all()

    # SwiGLU transition (unchunked + chunked broadcast update & c_out != c).
    x_sw = jnp.asarray(rng.standard_normal((16, 16, 128)).astype(np.float32), jnp.bfloat16)
    u_sw = jnp.asarray(rng.standard_normal((16, 16, 128)).astype(np.float32), jnp.bfloat16)
    nw_sw, nb_sw = jnp.ones((128,), jnp.float32), jnp.zeros((128,), jnp.float32)
    w12_sw = jnp.asarray((rng.standard_normal((1024, 128)) * (128**-0.5)).astype(np.float32), jnp.bfloat16)
    w3_sw = jnp.asarray((rng.standard_normal((128, 512)) * (512**-0.5)).astype(np.float32), jnp.bfloat16)
    got_sw = jax.jit(
        lambda xa, ua: cueq.swiglu_transition(xa, nw_sw, nb_sw, w12_sw, w3_sw, residual=True, update=ua)
    )(x_sw, u_sw)
    ref_sw = cueq.swiglu_transition(x_sw, nw_sw, nb_sw, w12_sw, w3_sw, residual=True, update=u_sw, fallback=True)
    np.testing.assert_allclose(np.asarray(got_sw, np.float32), np.asarray(ref_sw, np.float32), atol=8e-2, rtol=5e-2)

    orig_budget = cueq_be._SWIGLU_CHUNK_BUDGET
    try:
        cueq_be._SWIGLU_CHUNK_BUDGET = 16 * 1024
        u_bcast = u_sw[:1]
        got_sw_ch = jax.jit(
            lambda xa, ua: cueq.swiglu_transition(xa, nw_sw, nb_sw, w12_sw, w3_sw, residual=True, update=ua)
        )(x_sw, u_bcast)
        ref_sw_ch = cueq.swiglu_transition(
            x_sw, nw_sw, nb_sw, w12_sw, w3_sw, residual=True, update=u_bcast, fallback=True
        )
        np.testing.assert_allclose(
            np.asarray(got_sw_ch, np.float32), np.asarray(ref_sw_ch, np.float32), atol=8e-2, rtol=5e-2
        )
        w3_out = w3_sw[:64]
        got_sw_out = jax.jit(lambda xa: cueq.swiglu_transition(xa, nw_sw, nb_sw, w12_sw, w3_out, residual=False))(x_sw)
        ref_sw_out = cueq.swiglu_transition(x_sw, nw_sw, nb_sw, w12_sw, w3_out, residual=False, fallback=True)
        np.testing.assert_allclose(
            np.asarray(got_sw_out, np.float32), np.asarray(ref_sw_out, np.float32), atol=8e-2, rtol=5e-2
        )
    finally:
        cueq_be._SWIGLU_CHUNK_BUDGET = orig_budget

    # Windowed attention: einsum path + cuDNN path (total_win >= 256) with NaN at masked K/V positions.
    q_w = jnp.asarray(rng.standard_normal((2, 64, 4, 32)).astype(np.float32), jnp.bfloat16)
    k_w = jnp.asarray(rng.standard_normal((2, 64, 4, 32)).astype(np.float32), jnp.bfloat16).at[:, -16:].set(jnp.nan)
    v_w = jnp.asarray(rng.standard_normal((2, 64, 4, 32)).astype(np.float32), jnp.bfloat16).at[:, -16:].set(jnp.nan)
    b_w = jnp.asarray(rng.standard_normal((1, 2, 4, 32, 64)).astype(np.float32), jnp.bfloat16)
    m_w = jnp.ones((64,), jnp.bool_).at[-16:].set(False)
    got_w = jax.jit(
        lambda qa, ka, va, ba: hpf_jax.windowed_biased_attention(qa, ka, va, ba, m_w, window_queries=32, window_keys=64)
    )(q_w, k_w, v_w, b_w)
    ref_w = hpf_jax.windowed_biased_attention(q_w, k_w, v_w, b_w, m_w, window_queries=32, window_keys=64, fallback=True)
    np.testing.assert_allclose(np.asarray(got_w, np.float32), np.asarray(ref_w, np.float32), atol=3e-2, rtol=3e-2)

    q_wc = jnp.asarray(rng.standard_normal((8, 1024, 4, 32)).astype(np.float32), jnp.bfloat16)
    k_wc = jnp.asarray(rng.standard_normal((8, 1024, 4, 32)).astype(np.float32), jnp.bfloat16).at[:, -32:].set(jnp.nan)
    v_wc = jnp.asarray(rng.standard_normal((8, 1024, 4, 32)).astype(np.float32), jnp.bfloat16).at[:, -32:].set(jnp.nan)
    b_wc = jnp.asarray(rng.standard_normal((1, 32, 4, 32, 64)).astype(np.float32), jnp.bfloat16)
    m_wc = jnp.ones((8, 1024), jnp.bool_).at[:, -32:].set(False)
    got_wc = jax.jit(
        lambda qa, ka, va, ba, ma: hpf_jax.windowed_biased_attention(
            qa, ka, va, ba, ma, window_queries=32, window_keys=64
        )
    )(q_wc, k_wc, v_wc, b_wc, m_wc)
    ref_wc = hpf_jax.windowed_biased_attention(
        q_wc, k_wc, v_wc, b_wc, m_wc, window_queries=32, window_keys=64, fallback=True
    )
    np.testing.assert_allclose(np.asarray(got_wc, np.float32), np.asarray(ref_wc, np.float32), atol=3e-2, rtol=3e-2)

    q_24 = jnp.asarray(rng.standard_normal((1, 32, 4, 24)).astype(np.float32), jnp.bfloat16)
    b_24 = jnp.asarray(rng.standard_normal((1, 4, 32, 32)).astype(np.float32), jnp.bfloat16)
    got_24 = jax.jit(lambda qa, ba: cueq.biased_attention(qa, qa, qa, ba))(q_24, b_24)
    ref_24 = cueq.biased_attention(q_24, q_24, q_24, b_24, fallback=True)
    np.testing.assert_allclose(np.asarray(got_24, np.float32), np.asarray(ref_24, np.float32), atol=3e-2, rtol=3e-2)

    a_opm = jnp.asarray(rng.standard_normal((16, 32, 32)).astype(np.float32), jnp.bfloat16)
    b_opm = jnp.asarray(rng.standard_normal((16, 32, 32)).astype(np.float32), jnp.bfloat16)
    d_opm = jnp.full((32, 32), 16.0, jnp.float32)
    pw_opm = jnp.asarray((rng.standard_normal((64, 1024)) * 0.03).astype(np.float32), jnp.bfloat16)
    got_opm = jax.jit(lambda: hpf_jax.outer_product_mean(a_opm, b_opm, d_opm, proj_weight=pw_opm))()
    ref_opm = hpf_jax.outer_product_mean(a_opm, b_opm, d_opm, proj_weight=pw_opm, fallback=True)
    np.testing.assert_allclose(np.asarray(got_opm, np.float32), np.asarray(ref_opm, np.float32), atol=5e-2, rtol=5e-2)
    # Mixed add_to dtype preserves add_to.dtype; FP16 deep MSA does not overflow.
    add_f16 = jnp.zeros((32, 32, 64), jnp.float16)
    got_opm_mix = jax.jit(
        lambda: hpf_jax.outer_product_mean(a_opm, b_opm, d_opm, proj_weight=pw_opm, add_to=add_f16)
    )()
    assert got_opm_mix.dtype == jnp.float16
    a_deep = jnp.full((4096, 8, 32), 5.0, jnp.float16)
    d_deep = jnp.full((8, 8), 4096.0, jnp.float32)
    got_deep = jax.jit(
        lambda: hpf_jax.outer_product_mean(a_deep, a_deep, d_deep, proj_weight=pw_opm.astype(jnp.float16))
    )()
    assert np.isfinite(np.asarray(got_deep, np.float32)).all()

    z_pb = jnp.asarray(rng.standard_normal((32, 32, 64)).astype(np.float32), jnp.bfloat16)
    nw_pb, nb_pb = jnp.ones((64,), jnp.float32), jnp.zeros((64,), jnp.float32)
    lw_pb = jnp.asarray((rng.standard_normal((8, 64)) * (64**-0.5)).astype(np.float32), jnp.bfloat16)
    for pb_dt in (jnp.bfloat16, jnp.float32):
        got_pb = jax.jit(lambda dt=pb_dt: hpf_jax.pair_bias_projection(z_pb, nw_pb, nb_pb, lw_pb, out_dtype=dt))()
        ref_pb = hpf_jax.pair_bias_projection(z_pb, nw_pb, nb_pb, lw_pb, out_dtype=pb_dt, fallback=True)
        np.testing.assert_allclose(np.asarray(got_pb, np.float32), np.asarray(ref_pb, np.float32), atol=3e-2, rtol=3e-2)


@requires_mlx_metal
def test_mx_array_inputs_jit_filter_jit_and_value_and_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    eqx = pytest.importorskip("equinox")
    rng = np.random.default_rng(707)
    w_np = rng.standard_normal((8, 6)).astype(np.float32)
    b_np = rng.standard_normal((8,)).astype(np.float32)
    x_np = rng.standard_normal((4, 6)).astype(np.float32)

    w_mx = mx.array(w_np).astype(mx.bfloat16)
    b_mx = mx.array(b_np)
    mx.eval(w_mx, b_mx)

    assert hpf_jax.is_mlx_array(w_mx)
    assert not hpf_jax.is_mlx_array(jnp.zeros(2))

    # to_abstract converts mx.array leaves into ShapeDtypeStruct usable directly in jax.eval_shape.
    class Affine(eqx.Module):
        weight: object
        bias: object
        scale: float = eqx.field(static=True)

        def __call__(self, x):
            return self.scale * ((x.astype(jnp.bfloat16) @ self.weight.T).astype(jnp.float32) + self.bias)

    mod_mx = Affine(w_mx, b_mx, 0.5)
    out_shape = jax.eval_shape(
        lambda m, inp: m(inp), hpf_jax.to_abstract(mod_mx), jax.ShapeDtypeStruct((4, 6), jnp.float32)
    )
    assert out_shape.shape == (4, 8)
    assert out_shape.dtype == jnp.float32

    # hpf_jax.jit with mx.array weights does not populate _ARRAY_CACHE for those weights.
    _mlx._ARRAY_CACHE.clear()

    @hpf_jax.jit
    def lin(w, b, x):
        return (x.astype(jnp.bfloat16) @ w.T).astype(jnp.float32) + b

    out_mx = lin(w_mx, b_mx, jnp.asarray(x_np))
    assert id(w_mx) not in _mlx._ARRAY_CACHE
    assert id(b_mx) not in _mlx._ARRAY_CACHE
    w_jax = jnp.asarray(w_np, dtype=jnp.bfloat16)
    b_jax = jnp.asarray(b_np)
    out_ref = (jnp.asarray(x_np, dtype=jnp.bfloat16) @ w_jax.T).astype(jnp.float32) + b_jax
    np.testing.assert_allclose(np.asarray(out_mx), np.asarray(out_ref), atol=1e-5, rtol=1e-5)

    # Differentiate w.r.t. both jax.Array (arg 0) and mx.array (arg 2).
    def loss_fn(x, w, b):
        y = (x.astype(jnp.bfloat16) @ w.T).astype(jnp.float32) + b
        return jnp.mean(y**2)

    val_mx, grad_x = hpf_jax.value_and_grad(loss_fn, argnums=0)(jnp.asarray(x_np), w_mx, b_mx)
    val_ref, grad_x_ref = jax.value_and_grad(loss_fn, argnums=0)(jnp.asarray(x_np), w_jax, b_jax)
    np.testing.assert_allclose(np.asarray(val_mx), np.asarray(val_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(grad_x), np.asarray(grad_x_ref), atol=1e-5, rtol=1e-5)

    grad_b = hpf_jax.grad(loss_fn, argnums=2)(jnp.asarray(x_np), w_mx, b_mx)
    grad_b_ref = jax.grad(loss_fn, argnums=2)(jnp.asarray(x_np), w_jax, b_jax)
    np.testing.assert_allclose(np.asarray(grad_b), np.asarray(grad_b_ref), atol=1e-4, rtol=1e-4)

    # filter_jit with mx.array Equinox module: forward, nested filter_jit, closed-over module, and outer jax.grad.
    mod_jax = Affine(w_jax, b_jax, 0.5)

    @hpf_jax.filter_jit
    def inner_apply(model, inp):
        return model(inp)

    @hpf_jax.filter_jit
    def outer_eval_and_grad(model, inp):
        return jax.value_and_grad(lambda z: jnp.mean(inner_apply(model, z) ** 2))(inp)

    @hpf_jax.filter_jit
    def outer_closed_grad(inp):
        return jax.value_and_grad(lambda z: jnp.mean(inner_apply(mod_mx, z) ** 2))(inp)

    v1, g1 = outer_eval_and_grad(mod_mx, jnp.asarray(x_np))
    v0, g0 = eqx.filter_jit(lambda m, x: jax.value_and_grad(lambda inp: jnp.mean(m(inp) ** 2))(x))(
        mod_jax, jnp.asarray(x_np)
    )
    np.testing.assert_allclose(np.asarray(v1), np.asarray(v0), atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g0), atol=1e-3, rtol=1e-3)

    v2, g2 = outer_closed_grad(jnp.asarray(x_np))
    np.testing.assert_allclose(np.asarray(v2), np.asarray(v0), atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(g2), np.asarray(g0), atol=1e-3, rtol=1e-3)

    g_outer = jax.grad(lambda inp: jnp.mean(inner_apply(mod_mx, inp) ** 2))(jnp.asarray(x_np))
    np.testing.assert_allclose(np.asarray(g_outer), np.asarray(g0), atol=1e-3, rtol=1e-3)

    # Fallback when HIGHPAIRFORMER_MLX=0 still succeeds by materializing mx.array leaves.
    monkeypatch.setenv("HIGHPAIRFORMER_MLX", "0")
    out_fb = lin(w_mx, b_mx, jnp.asarray(x_np))
    out_jit_ref = jax.jit(lambda w, b, x: (x.astype(jnp.bfloat16) @ w.T).astype(jnp.float32) + b)(
        w_jax, b_jax, jnp.asarray(x_np)
    )
    v_fb, g_fb = outer_eval_and_grad(mod_mx, jnp.asarray(x_np))
    v_fb2, g_fb2 = outer_closed_grad(jnp.asarray(x_np))
    np.testing.assert_allclose(np.asarray(out_fb), np.asarray(out_jit_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(v_fb), np.asarray(v0), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g_fb), np.asarray(g0), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(v_fb2), np.asarray(v0), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g_fb2), np.asarray(g0), atol=1e-5, rtol=1e-5)


@requires_mlx_metal
def test_mx_array_edge_dtypes_and_none_cache_keys() -> None:
    import mlx.core as mx

    s_bf16 = mx.array(np.array([1.5], dtype=np.float32)).astype(mx.bfloat16).reshape(())
    e_bf16 = mx.zeros((0, 3), dtype=mx.bfloat16)
    i64_mx = mx.array([1, 2, 3], dtype=mx.int64)
    u64_mx = mx.array([4, 5, 6], dtype=mx.uint64)
    mx.eval(s_bf16, e_bf16, i64_mx, u64_mx)

    @hpf_jax.jit
    def edge_fn(sc, emp, i64, u64):
        return sc.astype(jnp.float32) + jnp.sum(i64) + jnp.sum(u64.astype(jnp.int32)), emp

    out_sum, out_emp = edge_fn(s_bf16, e_bf16, i64_mx, u64_mx)
    np.testing.assert_allclose(np.asarray(out_sum), 22.5, atol=1e-5)
    assert out_emp.shape == (0, 3) and out_emp.dtype == jnp.bfloat16

    if hasattr(mx, "float64"):
        with mx.stream(mx.cpu):
            f64_mx = mx.array([1.25, 2.5], dtype=mx.float64)
            mx.eval(f64_mx)
        out_f64 = hpf_jax.jit(lambda a: a * 2.0)(f64_mx)
        np.testing.assert_allclose(np.asarray(out_f64), np.array([2.5, 5.0], dtype=np.float32), atol=1e-5)

    # Cache key distinguishes None vs dynamic argument positions.
    @hpf_jax.filter_jit
    def choose(a, b):
        return (a if a is not None else 0.0) + 10.0 * (b if b is not None else 0.0)

    np.testing.assert_allclose(np.asarray(choose(mx.array([2.0]), None)), [2.0], atol=1e-5)
    np.testing.assert_allclose(np.asarray(choose(None, mx.array([2.0]))), [20.0], atol=1e-5)


@requires_stage_backend
def test_prng_key_batched_gather() -> None:
    keys = jax.random.split(jax.random.key(0), 6)
    idx = jnp.array([[0, 2], [5, 1]], dtype=jnp.int32)
    gathered_mlx = hpf_jax.jit(lambda k, i: jax.vmap(jax.vmap(jax.random.uniform))(k[i]))(keys, idx)
    gathered_ref = jax.jit(lambda k, i: jax.vmap(jax.vmap(jax.random.uniform))(k[i]))(keys, idx)
    np.testing.assert_array_equal(np.asarray(gathered_mlx), np.asarray(gathered_ref))


def test_is_mlx_array_does_not_import_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    assert not hpf_jax.is_mlx_array(jnp.zeros(2))
    assert "mlx.core" not in sys.modules


@requires_mlx_metal
def test_threefry_prng_all_widths_split_fold_in_and_memory() -> None:
    import mlx.core as mx

    key = jax.random.key(1234)
    for dt in (jnp.uint8, jnp.uint16, jnp.uint32):
        fn = cueq.jit(lambda k, d=dt: jax.random.bits(k, (17, 29), dtype=d))
        np.testing.assert_array_equal(np.asarray(fn(key)), np.asarray(jax.random.bits(key, (17, 29), dtype=dt)))

    # Batched keys + split + fold_in
    @cueq.jit
    def prng_ops(k: jax.Array, vals: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        ks = jax.random.split(k, (3, 5))
        folded = jax.vmap(jax.random.fold_in)(ks[0], vals)
        bits = jax.vmap(lambda kk: jax.random.bits(kk, (11,), dtype=jnp.uint32))(folded)
        return jax.random.key_data(ks), jax.random.key_data(folded), bits

    vals = jnp.arange(5, dtype=jnp.int32)
    ks_m, fd_m, bt_m = prng_ops(key, vals)
    ks_r = jax.random.split(key, (3, 5))
    fd_r = jax.vmap(jax.random.fold_in)(ks_r[0], vals)
    bt_r = jax.vmap(lambda kk: jax.random.bits(kk, (11,), dtype=jnp.uint32))(fd_r)
    np.testing.assert_array_equal(np.asarray(ks_m), np.asarray(jax.random.key_data(ks_r)))
    np.testing.assert_array_equal(np.asarray(fd_m), np.asarray(jax.random.key_data(fd_r)))
    np.testing.assert_array_equal(np.asarray(bt_m), np.asarray(bt_r))

    # Empty key batch must not launch a 0-sized Metal grid.
    empty_keys = jax.random.split(key, 0)
    empty_split = cueq.jit(lambda k: jax.vmap(lambda kk: jax.random.split(kk, 3))(k))(empty_keys)
    empty_bits = cueq.jit(lambda k: jax.vmap(lambda kk: jax.random.bits(kk, (4,), dtype=jnp.uint32))(k))(empty_keys)
    assert empty_split.shape == (0, 3) and empty_bits.shape == (0, 4)

    # Peak memory for an 8 MiB uint8 random tensor must stay near 1x output (not 52x = 416 MiB).
    big_bits = cueq.jit(lambda k: jax.random.bits(k, (256, 256, 128), dtype=jnp.uint8))
    _ = big_bits(key)
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    out = big_bits(key)
    peak_mb = (max(mx.get_peak_memory(), mx.get_active_memory()) - base) / (1024**2)
    del out
    mx.synchronize()
    mx.clear_cache()
    assert peak_mb < 24.0


@requires_stage_backend
@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted_binary_search_parity(side: str) -> None:
    a = jnp.asarray([1.0, 2.0, 2.0, 5.0, 10.0], dtype=jnp.float32)
    v = jnp.asarray([[-1.0, 1.0, 2.0, 2.5], [5.0, 10.0, 12.0, float("nan")]], dtype=jnp.float32)
    got = cueq.jit(lambda x, y: jnp.searchsorted(x, y, side=side))(a, v)
    ref = jnp.searchsorted(a, v, side=side)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    # Batched searchsorted via vmap + empty array edge case
    a_b = jnp.asarray([[0.0, 1.0, 3.0], [2.0, 2.0, 4.0]], dtype=jnp.float32)
    v_b = jnp.asarray([[0.0, 2.0, 5.0], [1.0, 2.0, 4.0]], dtype=jnp.float32)
    got_b = cueq.jit(lambda x, y: jax.vmap(lambda r, q: jnp.searchsorted(r, q, side=side))(x, y))(a_b, v_b)
    ref_b = jax.vmap(lambda r, q: jnp.searchsorted(r, q, side=side))(a_b, v_b)
    np.testing.assert_array_equal(np.asarray(got_b), np.asarray(ref_b))

    # vmap over 2D query tensors (a.ndim=2, v.ndim=3)
    v_2d = jnp.asarray([[[0.0, 2.0], [3.0, 5.0]], [[1.0, 2.0], [2.5, 4.0]]], dtype=jnp.float32)
    got_2d = cueq.jit(lambda x, y: jax.vmap(lambda r, q: jnp.searchsorted(r, q, side=side))(x, y))(a_b, v_2d)
    ref_2d = jax.vmap(lambda r, q: jnp.searchsorted(r, q, side=side))(a_b, v_2d)
    np.testing.assert_array_equal(np.asarray(got_2d), np.asarray(ref_2d))

    for in_axes in ((0, None), (1, None), (None, 0)):
        batched = jax.vmap(lambda r, q: jnp.searchsorted(r, q, side=side), in_axes=in_axes)
        args = (a if in_axes[0] is None else a_b, v)
        got_one = cueq.jit(batched)(*args)
        np.testing.assert_array_equal(np.asarray(got_one), np.asarray(batched(*args)))

    # Shared outer batch dim + unshared inner sorted-array batch dim (a.ndim - 1 > batch_dims).
    a_3d = jnp.stack([a_b, a_b + 0.5], axis=0)
    nested = jax.vmap(jax.vmap(lambda r, q: jnp.searchsorted(r, q, side=side), in_axes=(0, None)), in_axes=(0, 0))
    np.testing.assert_array_equal(np.asarray(cueq.jit(nested)(a_3d, v_b)), np.asarray(nested(a_3d, v_b)))

    empty_got = cueq.jit(lambda x, y: jnp.searchsorted(x, y, side=side))(jnp.zeros((0,), jnp.float32), v)
    np.testing.assert_array_equal(np.asarray(empty_got), np.zeros(v.shape, dtype=np.int32))


@requires_stage_backend
@pytest.mark.parametrize("size", [3, 40])
def test_nonzero_parity(size: int) -> None:
    mask = jax.random.bernoulli(jax.random.key(0), 0.4, (3, 4, 5))
    fill = jnp.asarray([7, 8, 9])
    fns = {
        "1d": lambda m: jnp.nonzero(m[0, 0], size=size),
        "3d": lambda m: jnp.nonzero(m, size=size, fill_value=(-1, -2, -3)),
        "vmap": jax.vmap(lambda m: jnp.nonzero(m, size=size, fill_value=-1)),
        "vmap_axis_1": jax.vmap(lambda m: jnp.nonzero(m, size=size, fill_value=-1), in_axes=1),
        "vmap_fill": lambda m: jax.vmap(lambda r, f: jnp.nonzero(r, size=size, fill_value=f))(m[0, :3], fill),
        "empty": lambda m: jnp.nonzero(m[:, :0], size=size, fill_value=5),
    }
    for name, fn in fns.items():
        for got, want in zip(cueq.jit(fn)(mask), fn(mask), strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=name)


@requires_stage_backend
def test_dot_general_to_scalar() -> None:
    x = jnp.arange(4.0)
    value, grad = cueq.jit(jax.value_and_grad(lambda w: jnp.dot(w, x) + jnp.vdot(w, w)))(x)
    assert float(value) == 28.0
    np.testing.assert_array_equal(np.asarray(grad), 3 * np.asarray(x))


@requires_mlx_metal
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("trans_b", [False, True])
def test_dot_general_preferred_f32_fused_gemm_parity(dtype: jnp.dtype, trans_b: bool) -> None:
    rng = np.random.default_rng(707)
    # > 4 MiB operands: both non-multiple-of-64 edge tiles and K%4==0 vectorized fast path.
    spec = "mk,nk->mn" if trans_b else "mk,kn->mn"
    for m, k, n in ((16400, 130, 70), (16384, 128, 128)):
        a = jnp.asarray((rng.standard_normal((m, k)) * (k**-0.5)).astype(np.float32), dtype=dtype)
        b_shape = (n, k) if trans_b else (k, n)
        b = jnp.asarray((rng.standard_normal(b_shape) * (k**-0.5)).astype(np.float32), dtype=dtype)

        got = cueq.jit(lambda x, y: jnp.einsum(spec, x, y, preferred_element_type=jnp.float32))(a, b)
        ref = jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)
        assert got.dtype == jnp.float32
        tol = 2e-2 if dtype == jnp.bfloat16 else 5e-3
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=tol, rtol=tol)

    if not trans_b:
        # Small-output, large-K contraction (out_tiles < 32) falls back cleanly to mx.matmul.
        a_dw = jnp.asarray((rng.standard_normal((64, 16384)) * (16384**-0.5)).astype(np.float32), dtype=dtype)
        b_dw = jnp.asarray((rng.standard_normal((16384, 64)) * (16384**-0.5)).astype(np.float32), dtype=dtype)
        got_dw = cueq.jit(lambda x, y: jnp.einsum("mk,kn->mn", x, y, preferred_element_type=jnp.float32))(a_dw, b_dw)
        ref_dw = jnp.einsum("mk,kn->mn", a_dw, b_dw, preferred_element_type=jnp.float32)
        np.testing.assert_allclose(np.asarray(got_dw), np.asarray(ref_dw), atol=2e-2, rtol=2e-2)


@requires_mlx_metal
def test_wide_layernorm_fusion_and_duplicated_sub_form() -> None:
    rng = np.random.default_rng(717)

    def duplicated_sub_ln(x: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
        xf = x.astype(jnp.float32)
        mean = xf.mean(axis=-1, keepdims=True)
        var = jnp.mean(jnp.square(xf - mean), axis=-1, keepdims=True)
        return ((xf - mean) * jax.lax.rsqrt(var + 1e-5) * w.astype(jnp.float32) + b.astype(jnp.float32)).astype(x.dtype)

    for channels in (100, 1536):
        x = jnp.asarray(rng.standard_normal((8, channels)).astype(np.float32), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.uniform(0.8, 1.2, (channels,)).astype(np.float32), dtype=jnp.bfloat16)
        b = jnp.asarray(rng.standard_normal((channels,)).astype(np.float32) * 0.1, dtype=jnp.bfloat16)
        closed = jax.make_jaxpr(duplicated_sub_ln)(x, w, b)
        plan = _mlx._build_jaxpr_plan(closed.jaxpr)
        assert any(name.startswith("hpf_mlx_ln_") for name, _, _ in plan.overrides.values())

        got = cueq.jit(duplicated_sub_ln)(x, w, b)
        ref = duplicated_sub_ln(x, w, b)
        np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32), atol=5e-2, rtol=5e-2)


@requires_mlx_metal
def test_triattn_dead_stats_rewritten_to_output_only() -> None:
    rng = np.random.default_rng(727)
    q = jnp.asarray(rng.standard_normal((1, 4, 17, 2, 32)).astype(np.float32), dtype=jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((1, 4, 17, 2, 32)).astype(np.float32), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((1, 4, 17, 2, 32)).astype(np.float32), dtype=jnp.bfloat16)
    bias = jnp.asarray(rng.standard_normal((1, 1, 2, 17, 17)).astype(np.float32))

    def out_only_fn(qa, ka, va, ba):
        return cueq.triangle_attention(qa, ka, va, ba, layout="BNSHD")[0]

    with _mlx.tracing():
        closed = jax.make_jaxpr(out_only_fn)(q, k, v, bias)
    plan = _mlx._build_jaxpr_plan(closed.jaxpr)
    assert any(name.endswith("_out_only") for name, _, _ in plan.overrides.values())

    got = cueq.jit(out_only_fn)(q, k, v, bias)
    ref = cueq.triangle_attention(q, k, v, bias, layout="BNSHD", fallback=True)[0]
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(ref, np.float32), atol=4e-2, rtol=4e-2)

    # Empty q (rows=0 or sq=0) with unused stats must not poison env with None.
    q_empty = jnp.zeros((1, 0, 17, 2, 32), dtype=jnp.bfloat16)
    got_empty = cueq.jit(out_only_fn)(q_empty, q_empty, q_empty, bias)
    assert got_empty.shape == q_empty.shape


@requires_stage_backend
def test_scan_cast_and_while_loop_parity() -> None:
    def run_scan(z: jax.Array, ws: jax.Array) -> jax.Array:
        def step(carry: jax.Array, w: jax.Array) -> tuple[jax.Array, None]:
            return carry + w.astype(jnp.bfloat16), None

        out, _ = jax.lax.scan(step, z, ws)
        return out

    z0 = jnp.zeros((4, 4), dtype=jnp.bfloat16)
    ws = jnp.ones((3, 4, 4), dtype=jnp.float32)
    np.testing.assert_allclose(
        np.asarray(cueq.jit(run_scan)(z0, ws), np.float32), np.asarray(run_scan(z0, ws), np.float32), atol=1e-3
    )

    @cueq.jit
    def run_while(x0: jax.Array) -> jax.Array:
        _, fin = jax.lax.while_loop(lambda s: s[0] < 5, lambda s: (s[0] + 1, s[1] * 2.0 + 1.0), (jnp.int32(0), x0))
        return fin

    np.testing.assert_allclose(np.asarray(run_while(jnp.asarray([1.0, 2.0], jnp.float32))), [63.0, 95.0], atol=1e-5)


@requires_stage_backend
def test_remat_grad_swiglu_hoisted_broadcast_norm_weights() -> None:
    """jax.checkpoint + value_and_grad hoists broadcast_in_dim(nw/nb, (1, 1, C)) outside SwiGLU jit nodes."""
    rng = np.random.default_rng(771)
    c, h = 64, 128
    x0 = jnp.asarray(rng.standard_normal((8, 8, c)).astype(np.float32) * 0.2)
    u0 = jnp.asarray(rng.standard_normal((8, 8, c)).astype(np.float32) * 0.2)
    nw = jnp.asarray(rng.standard_normal((c,)).astype(np.float32) * 0.1 + 1.0)
    nb = jnp.asarray(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    w12 = jnp.asarray(rng.standard_normal((2 * h, c)).astype(np.float32) * 0.05, dtype=jnp.bfloat16)
    w3 = jnp.asarray(rng.standard_normal((c, h)).astype(np.float32) * 0.05, dtype=jnp.bfloat16)

    @jax.checkpoint
    def block(x: jax.Array, u: jax.Array, nw_: jax.Array, nb_: jax.Array, m12: jax.Array, m3: jax.Array) -> jax.Array:
        return cueq.swiglu_transition(x, nw_, nb_, m12, m3, residual=True, update=u, matmul_dtype=jnp.bfloat16)

    def objective(
        x: jax.Array, u: jax.Array, nw_: jax.Array, nb_: jax.Array, m12: jax.Array, m3: jax.Array
    ) -> jax.Array:
        return jnp.sum(jnp.square(block(x, u, nw_, nb_, m12, m3)))

    val_mlx, grad_mlx = cueq.jit(jax.value_and_grad(objective))(x0, u0, nw, nb, w12, w3)
    val_ref, grad_ref = jax.jit(jax.value_and_grad(objective))(x0, u0, nw, nb, w12, w3)
    np.testing.assert_allclose(float(val_mlx), float(val_ref), rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(np.asarray(grad_mlx, np.float32), np.asarray(grad_ref, np.float32), rtol=3e-2, atol=3e-2)


def test_has_ad_tracer_detects_forward_and_reverse_mode() -> None:
    seen: dict[str, bool] = {}

    def probe(tag: str, x: jax.Array) -> jax.Array:
        seen[tag] = _mlx._has_ad_tracer((x,))
        return jnp.sum(x * x)

    x = jnp.ones((2, 3), dtype=jnp.float32)
    seen["concrete"] = _mlx._has_ad_tracer((x,))
    jax.make_jaxpr(lambda a: probe("jit", a))(x)
    jax.grad(lambda a: probe("grad", a))(x)
    jax.jvp(lambda a: probe("jvp", a), (x,), (x,))
    jax.vmap(jax.grad(lambda a: probe("vmap_grad", a)))(x)
    jax.grad(lambda a: jnp.sum(jax.vmap(lambda row: probe("grad_vmap", row))(a)))(x)

    assert seen == {
        "concrete": False,
        "jit": False,
        "grad": True,
        "jvp": True,
        "vmap_grad": True,
        "grad_vmap": True,
    }

    # Under forward-mode AD (JVP), custom_jvp markers emit fused forward + hpf_linear_call
    # (plain JVP tangent, no custom_lin or backward node); under value_and_grad they emit
    # both fused forward and fused backward nodes.
    q = jnp.ones((2, 8, 2, 16), jnp.float32)
    bias = jnp.ones((2, 2, 8, 8), jnp.float32)

    def attn_loss(qa: jax.Array, ba: jax.Array) -> jax.Array:
        return jnp.sum(cueq.biased_attention(qa, qa, qa, ba) ** 2)

    def collect_hpf_jits(jpr) -> list[str]:
        names: list[str] = []
        for eqn in jpr.eqns:
            if eqn.primitive.name == "jit":
                jname = eqn.params.get("name", "")
                if jname.startswith("hpf_mlx_"):
                    names.append(jname)
                names.extend(collect_hpf_jits(eqn.params["jaxpr"].jaxpr))
            for key in ("jaxpr", "call_jaxpr", "callee"):
                if key in eqn.params:
                    sub = eqn.params[key]
                    names.extend(collect_hpf_jits(sub.jaxpr if hasattr(sub, "jaxpr") else sub))
        return names

    def collect_prims(jpr) -> set[str]:
        prims: set[str] = set()
        for eqn in jpr.eqns:
            prims.add(eqn.primitive.name)
            for key in ("jaxpr", "call_jaxpr", "callee"):
                if key in eqn.params:
                    sub = eqn.params[key]
                    prims.update(collect_prims(sub.jaxpr if hasattr(sub, "jaxpr") else sub))
        return prims

    with _mlx.tracing():
        jvp_closed = jax.make_jaxpr(lambda qa, ba: jax.jvp(attn_loss, (qa, ba), (qa, ba)))(q, bias)
        vg_closed = jax.make_jaxpr(jax.value_and_grad(attn_loss))(q, bias)

    assert "custom_lin" not in collect_prims(jvp_closed.jaxpr)
    assert not any("_bwd_" in n for n in collect_hpf_jits(jvp_closed.jaxpr))
    vg_names = collect_hpf_jits(vg_closed.jaxpr)
    assert any(n.startswith("hpf_mlx_biased_attn_fwd_") for n in vg_names)
    assert any(n.startswith("hpf_mlx_biased_attn_bwd_") for n in vg_names)

    # TriMul uses custom_jvp + hpf_linear_call: no custom_lin under jvp, fused fwd+bwd under value_and_grad.
    z = jnp.ones((8, 8, 64), jnp.float32)
    tm = _trimul_weights(np.random.default_rng(7), 64, jnp.float32)
    with _mlx.tracing():
        tm_jvp_closed = jax.make_jaxpr(
            lambda za: jax.jvp(lambda a: jnp.sum(cueq.triangle_multiplicative_update(a, **tm)), (za,), (za,))
        )(z)
        tm_vg_closed = jax.make_jaxpr(
            jax.value_and_grad(lambda za: jnp.sum(cueq.triangle_multiplicative_update(za, **tm)))
        )(z)
    assert "custom_lin" not in collect_prims(tm_jvp_closed.jaxpr)
    assert not any("_bwd_" in n for n in collect_hpf_jits(tm_jvp_closed.jaxpr))
    tm_vg_names = collect_hpf_jits(tm_vg_closed.jaxpr)
    assert any(n.startswith("hpf_mlx_trimul_fwd_outgoing_") for n in tm_vg_names)
    assert any(n.startswith("hpf_mlx_trimul_bwd_outgoing_") for n in tm_vg_names)

    # Plain _named_jit ops without custom_jvp still inline under reverse-mode AD.
    with _mlx.tracing():
        plain_vg_closed = jax.make_jaxpr(
            jax.value_and_grad(lambda za: jnp.sum(_mlx._named_jit("hpf_mlx_plain_test", lambda a: a * a)(za)))
        )(z)
    assert collect_hpf_jits(plain_vg_closed.jaxpr) == []


def test_attention_custom_matcher_validates_shapes() -> None:
    def _jit_eqn(name: str, fn, *args):
        fn.__name__ = name
        closed = jax.make_jaxpr(jax.jit(fn, inline=False))(*args)
        return next(e for e in closed.jaxpr.eqns if e.primitive.name == "jit")

    # Ensure handlers are registered for masked biased_attention and BNSHD triangle_attention.
    q4 = jnp.ones((2, 8, 4, 32), jnp.bfloat16)
    k4 = jnp.ones((2, 10, 4, 32), jnp.bfloat16)
    b4 = jnp.ones((1, 4, 8, 10), jnp.float32)
    m4 = jnp.ones((2, 1, 1, 10), jnp.float32)
    with _mlx.tracing():
        ba_closed = jax.make_jaxpr(cueq.biased_attention)(q4, k4, k4, b4, m4)
    ba_name = next(name for e in ba_closed.jaxpr.eqns if (name := _mlx._matches_custom(e)))
    assert ba_name.startswith("hpf_mlx_biased_attn_1_") and ba_name in _mlx._CUSTOM_HANDLERS

    # Valid biased_attention matches; rewritten shapes/outputs with exp in body must be rejected.
    valid_ba = _jit_eqn(ba_name, lambda q, k, v, b, m: jnp.exp(q * 0.0) + q, q4, k4, k4, b4, m4)
    assert _mlx._matches_custom(valid_ba) == ba_name
    bad_ba_cases = [
        # Wrong q rank (5D)
        _jit_eqn(
            ba_name, lambda q, k, v, b, m: jnp.exp(q * 0.0), jnp.ones((1, 2, 8, 4, 32), jnp.bfloat16), k4, k4, b4, m4
        ),
        # k and v shape mismatch
        _jit_eqn(
            ba_name, lambda q, k, v, b, m: jnp.exp(q * 0.0), q4, k4, jnp.ones((2, 8, 4, 32), jnp.bfloat16), b4, m4
        ),
        # Non-broadcastable bias (swapped sq/h)
        _jit_eqn(ba_name, lambda q, k, v, b, m: jnp.exp(q * 0.0), q4, k4, k4, jnp.ones((2, 8, 4, 10), jnp.float32), m4),
        # Wrong mask shape (full attention matrix instead of [..., 1, 1, sk])
        _jit_eqn(ba_name, lambda q, k, v, b, m: jnp.exp(q * 0.0), q4, k4, k4, b4, jnp.ones((2, 4, 8, 10), jnp.float32)),
        # Output shape != q shape (e.g. residual softmax probs instead of attention output)
        _jit_eqn(ba_name, lambda q, k, v, b, m: jnp.exp(b * 0.0), q4, k4, k4, b4, m4),
        # Output dtype != q dtype
        _jit_eqn(ba_name, lambda q, k, v, b, m: jnp.exp(q.astype(jnp.float32) * 0.0), q4, k4, k4, b4, m4),
    ]
    assert all(_mlx._matches_custom(eqn) is None for eqn in bad_ba_cases)

    q5 = jnp.ones((1, 3, 8, 4, 32), jnp.bfloat16)
    k5 = jnp.ones((1, 3, 10, 4, 32), jnp.bfloat16)
    b5 = jnp.ones((1, 1, 4, 8, 10), jnp.float32)
    m5 = jnp.ones((1, 3, 1, 1, 10), jnp.float32)
    stat = jnp.ones((1, 3, 4, 8, 1), jnp.float32)
    with _mlx.tracing():
        ta_closed = jax.make_jaxpr(lambda q, k, v, b, m: cueq.triangle_attention(q, k, v, b, m, layout="BNSHD"))(
            q5, k5, k5, b5, m5
        )
    ta_name = next(name for e in ta_closed.jaxpr.eqns if (name := _mlx._matches_custom(e)))
    assert ta_name.startswith("hpf_mlx_triattn_1_BNSHD_") and ta_name in _mlx._CUSTOM_HANDLERS

    valid_ta = _jit_eqn(ta_name, lambda q, k, v, b, m: (jnp.exp(q * 0.0), stat, stat), q5, k5, k5, b5, m5)
    assert _mlx._matches_custom(valid_ta) == ta_name
    bad_ta_cases = [
        # Layout mismatch: BNHSD tensor passed to BNSHD marker (bias (1,1,4,8,10) cannot match h=8, sq=4)
        _jit_eqn(
            ta_name,
            lambda q, k, v, b, m: (jnp.exp(q * 0.0), stat, stat),
            jnp.ones((1, 3, 4, 8, 32), jnp.bfloat16),
            jnp.ones((1, 3, 4, 10, 32), jnp.bfloat16),
            jnp.ones((1, 3, 4, 10, 32), jnp.bfloat16),
            b5,
            m5,
        ),
        # Wrong lse/amax dtype (bfloat16 instead of float32)
        _jit_eqn(
            ta_name,
            lambda q, k, v, b, m: (jnp.exp(q * 0.0), stat.astype(jnp.bfloat16), stat),
            q5,
            k5,
            k5,
            b5,
            m5,
        ),
        # Wrong lse/amax shape
        _jit_eqn(
            ta_name,
            lambda q, k, v, b, m: (jnp.exp(q * 0.0), jnp.ones((1, 3, 4, 8), jnp.float32), stat),
            q5,
            k5,
            k5,
            b5,
            m5,
        ),
        # Wrong mask shape
        _jit_eqn(
            ta_name,
            lambda q, k, v, b, m: (jnp.exp(q * 0.0), stat, stat),
            q5,
            k5,
            k5,
            b5,
            jnp.ones((1, 3, 4, 8, 10), jnp.float32),
        ),
    ]
    assert all(_mlx._matches_custom(eqn) is None for eqn in bad_ta_cases)


@requires_stage_backend
def test_grad_of_jitted_custom_ops_parity() -> None:
    """jax.value_and_grad over jax.jit emits named hpf_mlx_* nodes before AD linearizes/transposes them."""
    rng = np.random.default_rng(789)
    n, c, h, d = 8, 64, 2, 32
    z0 = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32) * 0.2)
    q5 = jnp.asarray(rng.standard_normal((1, n, n, h, d)).astype(np.float32) * 0.2)
    b5 = jnp.asarray(rng.standard_normal((1, 1, h, n, n)).astype(np.float32) * 0.2)
    q4 = jnp.asarray(rng.standard_normal((2, n, h, d)).astype(np.float32) * 0.2)
    b4 = jnp.asarray(rng.standard_normal((1, h, n, n)).astype(np.float32) * 0.2)
    tm = _trimul_weights(rng, c, jnp.float32)
    w12 = jnp.asarray((rng.standard_normal((2 * 2 * c, c)) * 0.05).astype(np.float32), jnp.bfloat16)
    w3 = jnp.asarray((rng.standard_normal((c, 2 * c)) * 0.05).astype(np.float32), jnp.bfloat16)

    @jax.jit
    def inner(z: jax.Array, qa: jax.Array, ba: jax.Array, qb: jax.Array, bb: jax.Array) -> jax.Array:
        z1 = cueq.triangle_multiplicative_update(z, **tm)
        z2 = cueq.swiglu_transition(
            z, tm["norm_in_weight"], tm["norm_in_bias"], w12, w3, residual=True, update=z1, matmul_dtype=jnp.bfloat16
        )
        ta, _, _ = cueq.triangle_attention(qa, qa, qa, ba, layout="BNSHD")
        ab = cueq.biased_attention(qb, qb, qb, bb)
        return (
            jnp.sum(z2.astype(jnp.float32) ** 2)
            + jnp.sum(ta.astype(jnp.float32) ** 2)
            + jnp.sum(ab.astype(jnp.float32) ** 2)
        )

    vg = jax.value_and_grad(inner, argnums=(0, 1, 3))
    val_m, grads_m = cueq.jit(vg)(z0, q5, b5, q4, b4)
    val_r, grads_r = jax.jit(vg)(z0, q5, b5, q4, b4)
    np.testing.assert_allclose(float(val_m), float(val_r), rtol=3e-2, atol=3e-2)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm, np.float32), np.asarray(gr, np.float32), rtol=5e-2, atol=5e-2)


@requires_mlx_metal
@pytest.mark.parametrize("layout", ["BNHSD", "BNSHD"])
@pytest.mark.parametrize("dtype,tol", [(jnp.float32, 3e-4), (jnp.float16, 4e-2), (jnp.bfloat16, 1e-1)])
def test_triangle_attention_custom_vjp_dispatches_metal_fwd_and_bwd(
    monkeypatch: pytest.MonkeyPatch, layout: str, dtype: jnp.dtype, tol: float
) -> None:
    import highpairformer.mlx as hpf_mlx
    from highpairformer.mlx import triattn

    fwd_calls = _count_calls(monkeypatch, hpf_mlx, "triangle_attention")
    bwd_calls = _count_calls(monkeypatch, triattn, "_simd_backward")
    rng = np.random.default_rng(811)
    b, n, h, sq, sk, d = 1, 5, 2, 23, 19, 32
    q_shape = (b, n, h, sq, d) if layout == "BNHSD" else (b, n, sq, h, d)
    k_shape = (b, n, h, sk, d) if layout == "BNHSD" else (b, n, sk, h, d)
    q = jnp.asarray(rng.standard_normal(q_shape).astype(np.float32) * 0.5, dtype=dtype)
    k = jnp.asarray(rng.standard_normal(k_shape).astype(np.float32) * 0.5, dtype=dtype)
    v = jnp.asarray(rng.standard_normal(k_shape).astype(np.float32) * 0.5, dtype=dtype)
    bias = jnp.asarray(rng.standard_normal((b, 1, h, sq, sk)).astype(np.float32) * 0.5)
    mask_np = rng.random((b, n, 1, 1, sk)) > 0.25
    mask_np[:, 0] = False
    mask = jnp.asarray(mask_np.astype(np.float32))
    w_out = jnp.asarray(rng.standard_normal(q_shape).astype(np.float32) * 0.5)
    w_lse = jnp.asarray(rng.standard_normal((b, n, h, sq, 1)).astype(np.float32) * 0.2)

    def loss(qa, ka, va, ba, *, fb: bool | None = None):
        o, lse, _ = cueq.triangle_attention(qa, ka, va, ba, mask=mask, layout=layout, fallback=fb)
        return jnp.sum(o.astype(jnp.float32) * w_out) + jnp.sum(lse * w_lse)

    val_m, grads_m = cueq.value_and_grad(loss, argnums=(0, 1, 2, 3))(q, k, v, bias)
    assert fwd_calls[0] == 1 and bwd_calls[0] == 1
    val_r, grads_r = jax.value_and_grad(lambda qa, ka, va, ba: loss(qa, ka, va, ba, fb=True), argnums=(0, 1, 2, 3))(
        q, k, v, bias
    )
    np.testing.assert_allclose(float(val_m), float(val_r), atol=tol, rtol=tol)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm, np.float32), np.asarray(gr, np.float32), atol=tol, rtol=tol)


@requires_mlx_metal
def test_biased_attention_custom_vjp_checkpoint_and_scan_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from highpairformer.mlx import attention as hpf_attn

    fwd_calls = _count_calls(monkeypatch, hpf_attn, "_biased_attention_with_lse")
    bwd_calls = _count_calls(monkeypatch, hpf_attn, "_biased_attention_backward")
    rng = np.random.default_rng(823)
    q = jnp.asarray(rng.standard_normal((2, 17, 4, 32)).astype(np.float32) * 0.4)
    bias = jnp.asarray(rng.standard_normal((1, 4, 17, 17)).astype(np.float32) * 0.3)
    ws = jnp.asarray(rng.standard_normal((2, 32, 32)).astype(np.float32) * 0.1)
    mask_np = rng.random((2, 1, 1, 17)) > 0.25
    mask_np[0] = False
    mask = jnp.asarray(mask_np.astype(np.float32))

    def loss(qa, ba, weights, *, fb: bool | None = None):
        @jax.checkpoint
        def step(carry, w):
            k = jnp.einsum("bshd,de->bshe", carry, w)
            out = cueq.biased_attention(carry, k, carry, ba, mask=mask, fallback=fb)
            return carry + 0.1 * out, None

        final, _ = jax.lax.scan(step, qa, weights)
        return jnp.sum(final * final)

    val_m, grads_m = cueq.value_and_grad(loss, argnums=(0, 1, 2))(q, bias, ws)
    # Scan bodies are traced once by mx.compile, so each handler fires at least once across scan steps.
    assert fwd_calls[0] >= 1 and bwd_calls[0] >= 1
    val_r, grads_r = jax.value_and_grad(lambda qa, ba, w: loss(qa, ba, w, fb=True), argnums=(0, 1, 2))(q, bias, ws)
    np.testing.assert_allclose(float(val_m), float(val_r), atol=1e-3, rtol=1e-3)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=2e-3, rtol=2e-3)


@requires_mlx_metal
@pytest.mark.parametrize("batched_bias", [True, False])
def test_vmap_value_and_grad_attention_dispatches_metal_fwd_and_bwd(
    monkeypatch: pytest.MonkeyPatch, batched_bias: bool
) -> None:
    """mufold design wraps value_and_grad in jax.vmap; leading batch axes must fold into Metal kernels."""
    import highpairformer.mlx as hpf_mlx
    from highpairformer.mlx import attention as hpf_attn
    from highpairformer.mlx import triattn

    ta_fwd = _count_calls(monkeypatch, hpf_mlx, "triangle_attention")
    ta_bwd = _count_calls(monkeypatch, triattn, "_simd_backward")
    ba_fwd = _count_calls(monkeypatch, hpf_attn, "_biased_attention_with_lse")
    ba_bwd = _count_calls(monkeypatch, hpf_attn, "_biased_attention_backward")

    rng = np.random.default_rng(853 + int(batched_bias))
    v_batch, n, h, s, d = 2, 5, 2, 17, 32
    q5 = jnp.asarray(rng.standard_normal((v_batch, 1, n, s, h, d)).astype(np.float32) * 0.4)
    b5_shape = (v_batch, 1, 1, h, s, s) if batched_bias else (1, 1, h, s, s)
    b5 = jnp.asarray(rng.standard_normal(b5_shape).astype(np.float32) * 0.3)
    m5_np = rng.random((1, n, 1, 1, s)) > 0.25
    m5_np[:, 0] = False
    m5 = jnp.asarray(m5_np.astype(np.float32))

    q4 = jnp.asarray(rng.standard_normal((v_batch, 2, s, h, d)).astype(np.float32) * 0.4)
    b4_shape = (v_batch, 1, h, s, s) if batched_bias else (1, h, s, s)
    b4 = jnp.asarray(rng.standard_normal(b4_shape).astype(np.float32) * 0.3)
    m4 = jnp.asarray((rng.random((2, 1, 1, s)) > 0.25).astype(np.float32))

    in_axes = (0, 0, 0, 0) if batched_bias else (0, None, 0, None)

    def make_vmapped(fb: bool | None):
        def single(qa5, ba5, qa4, ba4):
            def obj(x5, p5, x4, p4):
                o5, _, _ = cueq.triangle_attention(x5, x5, x5, p5, mask=m5, layout="BNSHD", fallback=fb)
                o4 = cueq.biased_attention(x4, x4, x4, p4, mask=m4, fallback=fb)
                return jnp.sum(o5 * o5) + jnp.sum(o4 * o4)

            return jax.value_and_grad(obj, argnums=(0, 1, 2, 3))(qa5, ba5, qa4, ba4)

        return jax.vmap(single, in_axes=in_axes)

    vals_m, grads_m = cueq.jit(make_vmapped(None))(q5, b5, q4, b4)
    assert ta_fwd[0] == 1 and ba_fwd[0] == 1 and ba_bwd[0] == 1 and ta_bwd[0] == 1
    vals_r, grads_r = jax.jit(make_vmapped(True))(q5, b5, q4, b4)
    np.testing.assert_allclose(np.asarray(vals_m), np.asarray(vals_r), atol=2e-3, rtol=2e-3)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=3e-3, rtol=3e-3)

    # Also verify joint value_and_grad(vmap(...)) (summed gradients over vmap axis).
    def joint_loss(qa5, ba5, qa4, ba4, *, fb: bool | None = None):
        def one(x5, p5, x4, p4):
            o5, _, _ = cueq.triangle_attention(x5, x5, x5, p5, mask=m5, layout="BNSHD", fallback=fb)
            o4 = cueq.biased_attention(x4, x4, x4, p4, mask=m4, fallback=fb)
            return jnp.sum(o5 * o5) + jnp.sum(o4 * o4)

        return jnp.sum(jax.vmap(one, in_axes=in_axes)(qa5, ba5, qa4, ba4))

    jval_m, jgrads_m = cueq.value_and_grad(joint_loss, argnums=(0, 1, 2, 3))(q5, b5, q4, b4)
    assert ta_fwd[0] == 2 and ba_fwd[0] == 2 and ba_bwd[0] == 2 and ta_bwd[0] == 2
    jval_r, jgrads_r = jax.value_and_grad(
        lambda x5, p5, x4, p4: joint_loss(x5, p5, x4, p4, fb=True), argnums=(0, 1, 2, 3)
    )(q5, b5, q4, b4)
    np.testing.assert_allclose(float(jval_m), float(jval_r), atol=2e-3, rtol=2e-3)
    for gm, gr in zip(jgrads_m, jgrads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=3e-3, rtol=3e-3)


@requires_mlx_metal
@pytest.mark.parametrize("matmul_dtype,tol", [(jnp.float16, 5e-2), (jnp.bfloat16, 1e-1)])
@pytest.mark.parametrize("with_update", [False, True])
@pytest.mark.parametrize("residual", [False, True])
def test_swiglu_custom_vjp_dispatches_metal_fwd_and_bwd(
    monkeypatch: pytest.MonkeyPatch, matmul_dtype: jnp.dtype, tol: float, with_update: bool, residual: bool
) -> None:
    import highpairformer.mlx as hpf_mlx
    from highpairformer.mlx import swiglu as swiglu_mod

    fwd_calls = _count_calls(monkeypatch, hpf_mlx, "swiglu_transition")
    bwd_calls = _count_calls(monkeypatch, swiglu_mod, "_swiglu_metal_backward")
    rng = np.random.default_rng(877 + int(with_update) * 5 + int(residual) * 11)
    m, c, h = 73, 64, 128
    x = jnp.asarray(rng.standard_normal((m, c)).astype(np.float32) * 0.4)
    u = jnp.asarray(rng.standard_normal((m, c)).astype(np.float32) * 0.4)
    nw = jnp.asarray(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb = jnp.asarray(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    w12 = jnp.asarray((rng.standard_normal((2 * h, c)) * (c**-0.5)).astype(np.float32), dtype=matmul_dtype)
    w3 = jnp.asarray((rng.standard_normal((c, h)) * (h**-0.5)).astype(np.float32), dtype=matmul_dtype)
    w_out = jnp.asarray(rng.standard_normal((m, c)).astype(np.float32) * 0.25)

    def loss(a, ua, nw_, nb_, m12, m3, *, fb: bool | None = None):
        out = cueq.swiglu_transition(
            a,
            nw_,
            nb_,
            m12,
            m3,
            residual=residual,
            update=ua if with_update else None,
            matmul_dtype=matmul_dtype,
            fallback=fb,
        )
        return jnp.sum(out.astype(jnp.float32) * w_out)

    # Verify JVP uses custom_jvp + hpf_linear_call (no custom_lin or backward node) and matches fallback.
    with _mlx.tracing():
        jvp_closed = jax.make_jaxpr(lambda a: jax.jvp(lambda z: loss(z, u, nw, nb, w12, w3), (a,), (a,)))(x)
    assert all(eqn.primitive.name != "custom_lin" for eqn in jvp_closed.jaxpr.eqns)
    assert all(
        not eqn.params.get("name", "").startswith("hpf_mlx_swiglu_bwd_")
        for eqn in jvp_closed.jaxpr.eqns
        if eqn.primitive.name == "jit"
    )
    jvp_y_m, jvp_dy_m = cueq.jit(lambda a: jax.jvp(lambda z: loss(z, u, nw, nb, w12, w3), (a,), (a,)))(x)
    jvp_y_r, jvp_dy_r = jax.jit(lambda a: jax.jvp(lambda z: loss(z, u, nw, nb, w12, w3, fb=True), (a,), (a,)))(x)
    np.testing.assert_allclose(float(jvp_y_m), float(jvp_y_r), atol=tol, rtol=tol)
    np.testing.assert_allclose(float(jvp_dy_m), float(jvp_dy_r), atol=tol, rtol=tol)
    fwd_calls[0] = 0

    argnums = (0, 1, 2, 3, 4, 5) if with_update else (0, 2, 3, 4, 5)
    val_m, grads_m = cueq.value_and_grad(loss, argnums=argnums)(x, u, nw, nb, w12, w3)
    assert fwd_calls[0] == 1 and bwd_calls[0] == 1
    val_r, grads_r = jax.value_and_grad(
        lambda a, ua, nw_, nb_, m12, m3: loss(a, ua, nw_, nb_, m12, m3, fb=True), argnums=argnums
    )(x, u, nw, nb, w12, w3)
    np.testing.assert_allclose(float(val_m), float(val_r), atol=tol, rtol=tol)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm, np.float32), np.asarray(gr, np.float32), atol=tol, rtol=tol)


@requires_mlx_metal
@pytest.mark.parametrize("batched_weights", [False, True])
def test_vmap_value_and_grad_swiglu_dispatches_metal_fwd_and_bwd(
    monkeypatch: pytest.MonkeyPatch, batched_weights: bool
) -> None:
    import highpairformer.mlx as hpf_mlx
    from highpairformer.mlx import swiglu as swiglu_mod

    fwd_calls = _count_calls(monkeypatch, hpf_mlx, "swiglu_transition")
    bwd_calls = _count_calls(monkeypatch, swiglu_mod, "_swiglu_metal_backward")
    rng = np.random.default_rng(883 + int(batched_weights))
    v_batch, n, c, h = 2, 8, 64, 128
    x = jnp.asarray(rng.standard_normal((v_batch, n, n, c)).astype(np.float32) * 0.3)
    u = jnp.asarray(rng.standard_normal((v_batch, n, n, c)).astype(np.float32) * 0.3)
    w_prefix = (v_batch,) if batched_weights else ()
    nw = jnp.asarray(rng.uniform(0.8, 1.2, (*w_prefix, c)).astype(np.float32))
    nb = jnp.asarray(rng.standard_normal((*w_prefix, c)).astype(np.float32) * 0.1)
    w12 = jnp.asarray((rng.standard_normal((*w_prefix, 2 * h, c)) * (c**-0.5)).astype(np.float32), dtype=jnp.float16)
    w3 = jnp.asarray((rng.standard_normal((*w_prefix, c, h)) * (h**-0.5)).astype(np.float32), dtype=jnp.float16)
    in_axes = (0, 0, 0, 0, 0, 0) if batched_weights else (0, 0, None, None, None, None)

    def make_vmapped(fb: bool | None):
        def single(xa, ua, nwa, nba, m12a, m3a):
            def obj(x_, u_, nw_, nb_, m12_, m3_):
                out = cueq.swiglu_transition(
                    x_, nw_, nb_, m12_, m3_, residual=True, update=u_, matmul_dtype=jnp.float16, fallback=fb
                )
                return jnp.sum(out * out)

            return jax.value_and_grad(obj, argnums=(0, 1, 2, 3, 4, 5))(xa, ua, nwa, nba, m12a, m3a)

        return jax.vmap(single, in_axes=in_axes)

    vals_m, grads_m = cueq.jit(make_vmapped(None))(x, u, nw, nb, w12, w3)
    assert bwd_calls[0] == v_batch
    if not batched_weights:
        assert fwd_calls[0] == 1
    vals_r, grads_r = jax.jit(make_vmapped(True))(x, u, nw, nb, w12, w3)
    np.testing.assert_allclose(np.asarray(vals_m), np.asarray(vals_r), atol=5e-2, rtol=5e-2)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm, np.float32), np.asarray(gr, np.float32), atol=5e-2, rtol=5e-2)


@requires_mlx_metal
def test_checkpoint_inside_scan_dispatches_metal_fwd_and_bwd_for_swiglu_and_triattn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """jax.lax.scan stages its body with DynamicJaxprTracer before AD; custom_vjp must survive."""
    import highpairformer.mlx as hpf_mlx
    from highpairformer.mlx import swiglu as swiglu_mod
    from highpairformer.mlx import triattn as triattn_mod

    sw_fwd = _count_calls(monkeypatch, hpf_mlx, "swiglu_transition")
    sw_bwd = _count_calls(monkeypatch, swiglu_mod, "_swiglu_metal_backward")
    ta_out = _count_calls(monkeypatch, triattn_mod, "_triangle_attention_output_only")
    ta_fwd = _count_calls(monkeypatch, hpf_mlx, "triangle_attention")
    ta_bwd = _count_calls(monkeypatch, triattn_mod, "_simd_backward")

    rng = np.random.default_rng(887)
    layers, n, c, h, heads, d = 2, 16, 64, 128, 2, 32
    z0 = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32) * 0.2, dtype=jnp.bfloat16)
    nws = jnp.ones((layers, c), jnp.float32)
    nbs = jnp.zeros((layers, c), jnp.float32)
    w12s = jnp.asarray((rng.standard_normal((layers, 2 * h, c)) * (c**-0.5)).astype(np.float32), dtype=jnp.bfloat16)
    w3s = jnp.asarray((rng.standard_normal((layers, c, h)) * (h**-0.5)).astype(np.float32), dtype=jnp.bfloat16)
    bias = jnp.asarray(rng.standard_normal((1, 1, heads, n, n)).astype(np.float32) * 0.2)
    mask = jnp.ones((1, n, 1, 1, n), jnp.float32)

    def loss(z, nw, nb, w12, w3, b, m, *, fb: bool | None = None):
        @jax.checkpoint
        def body(carry, params):
            nw_i, nb_i, w12_i, w3_i = params
            qkv = carry.reshape(1, n, n, heads, d)
            attn_out, _, _ = cueq.triangle_attention(qkv, qkv, qkv, b, mask=m, layout="BNSHD", fallback=fb)
            next_z = cueq.swiglu_transition(
                carry,
                nw_i,
                nb_i,
                w12_i,
                w3_i,
                residual=True,
                update=attn_out.reshape(n, n, c),
                matmul_dtype=jnp.bfloat16,
                fallback=fb,
            )
            return next_z, None

        fin, _ = jax.lax.scan(body, z, (nw, nb, w12, w3))
        return jnp.mean(fin.astype(jnp.float32) ** 2)

    val_m, grads_m = cueq.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5))(z0, nws, nbs, w12s, w3s, bias, mask)
    assert sw_fwd[0] == layers and sw_bwd[0] == layers
    assert ta_out[0] == layers and ta_fwd[0] == layers and ta_bwd[0] == layers
    val_r, grads_r = jax.value_and_grad(
        lambda z, nw, nb, w12, w3, b: loss(z, nw, nb, w12, w3, b, mask, fb=True), argnums=(0, 1, 2, 3, 4, 5)
    )(z0, nws, nbs, w12s, w3s, bias)
    np.testing.assert_allclose(float(val_m), float(val_r), atol=1e-1, rtol=5e-2)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm, np.float32), np.asarray(gr, np.float32), atol=1e-1, rtol=5e-2)


@requires_stage_backend
@pytest.mark.parametrize("dtype,tol", [(jnp.float32, 1e-5), (jnp.float16, 5e-3), (jnp.bfloat16, 2e-2)])
def test_tanh_one_minus_square_and_extra_unary_grads(dtype: jnp.dtype, tol: float) -> None:
    x = jnp.asarray([-3.0, -0.7, 0.0, 0.4, 2.5], dtype=dtype)
    xp = jnp.asarray([1.2, 1.8, 3.0], dtype=dtype)
    xu = jnp.asarray([-0.6, 0.0, 0.5], dtype=dtype)

    def loss(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
        return (
            jnp.sum(jnp.tanh(a) * 2.0)
            + jnp.sum(jnp.exp2(a * 0.25))
            + jnp.sum(jnp.log2(b) + jnp.log10(b) + jnp.arccosh(b))
            + jnp.sum(jnp.arctanh(c))
        ).astype(jnp.float32)

    val_m, grads_m = cueq.value_and_grad(loss, argnums=(0, 1, 2))(x, xp, xu)
    val_r, grads_r = jax.value_and_grad(loss, argnums=(0, 1, 2))(x, xp, xu)
    np.testing.assert_allclose(float(val_m), float(val_r), atol=tol, rtol=tol)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm, np.float32), np.asarray(gr, np.float32), atol=tol, rtol=tol)


@requires_mlx_metal
@pytest.mark.parametrize("dtype,tol", [(jnp.float32, 3e-3), (jnp.float16, 4e-2), (jnp.bfloat16, 1.5e-1)])
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
@pytest.mark.parametrize("masked", [True, False])
def test_trimul_custom_vjp_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch, dtype: jnp.dtype, tol: float, direction: str, masked: bool
) -> None:
    from highpairformer.mlx import trimul as trimul_mod

    fwd_calls = _count_calls(monkeypatch, trimul_mod, "_trimul_metal_forward_with_states")
    bwd_calls = _count_calls(monkeypatch, trimul_mod, "_trimul_metal_backward")

    rng = np.random.default_rng(701 + int(masked))
    n, c = 16, 64
    z = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32) * 0.5, dtype=dtype)
    mask = jnp.asarray((rng.random((n, n)) > 0.2).astype(np.float32)) if masked else None
    w = _trimul_weights(rng, c, dtype)
    w_tuple = (
        w["norm_in_weight"],
        w["norm_in_bias"],
        w["p_in_weight"],
        w["g_in_weight"],
        w["norm_out_weight"],
        w["norm_out_bias"],
        w["p_out_weight"],
        w["g_out_weight"],
    )
    w_out = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32) * 0.25)

    def make_loss(fb: bool | None):
        def loss(za, nwi, nbi, wpi, wgi, nwo, nbo, wpo, wgo):
            out = cueq.triangle_multiplicative_update(
                za,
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
                fallback=fb,
            )
            return jnp.sum((za + out).astype(jnp.float32) * w_out)

        return loss

    val_m, grads_m = cueq.value_and_grad(make_loss(None), argnums=tuple(range(9)))(z, *w_tuple)
    assert fwd_calls[0] == 1 and bwd_calls[0] == 1
    val_r, grads_r = jax.value_and_grad(make_loss(True), argnums=tuple(range(9)))(z, *w_tuple)
    np.testing.assert_allclose(float(val_m), float(val_r), atol=tol, rtol=tol)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm, np.float32), np.asarray(gr, np.float32), atol=tol, rtol=tol)


@requires_mlx_metal
@pytest.mark.parametrize("batched_weights", [False, True])
def test_trimul_vmapped_custom_vjp_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch, batched_weights: bool
) -> None:
    from highpairformer.mlx import trimul as trimul_mod

    bwd_calls = _count_calls(monkeypatch, trimul_mod, "_trimul_metal_backward")
    rng = np.random.default_rng(733 + int(batched_weights))
    v_batch, n, c = 2, 12, 64
    scale = c**-0.5
    z = jnp.asarray(rng.standard_normal((v_batch, n, n, c)).astype(np.float32) * 0.5, dtype=jnp.float16)
    mask = jnp.asarray((rng.random((v_batch, n, n)) > 0.2).astype(np.float32))
    wp = (v_batch,) if batched_weights else ()
    nw_in = jnp.asarray(rng.uniform(0.8, 1.2, (*wp, c)).astype(np.float32))
    nb_in = jnp.asarray(rng.standard_normal((*wp, c)).astype(np.float32) * 0.1)
    wp_in = jnp.asarray((rng.standard_normal((*wp, 2 * c, c)) * scale).astype(np.float32), dtype=jnp.float16)
    wg_in = jnp.asarray((rng.standard_normal((*wp, 2 * c, c)) * scale).astype(np.float32), dtype=jnp.float16)
    nw_out = jnp.asarray(rng.uniform(0.8, 1.2, (*wp, c)).astype(np.float32))
    nb_out = jnp.asarray(rng.standard_normal((*wp, c)).astype(np.float32) * 0.1)
    wp_out = jnp.asarray((rng.standard_normal((*wp, c, c)) * scale).astype(np.float32), dtype=jnp.float16)
    wg_out = jnp.asarray((rng.standard_normal((*wp, c, c)) * scale).astype(np.float32), dtype=jnp.float16)
    in_axes = (0, 0) + ((0,) * 8 if batched_weights else (None,) * 8)

    def make_vmapped(fb: bool | None):
        def single(za, ma, nwi, nbi, wpi, wgi, nwo, nbo, wpo, wgo):
            def obj(z_, nwi_, nbi_, wpi_, wgi_, nwo_, nbo_, wpo_, wgo_):
                out = cueq.triangle_multiplicative_update(
                    z_,
                    direction="outgoing",
                    mask=ma,
                    norm_in_weight=nwi_,
                    norm_in_bias=nbi_,
                    p_in_weight=wpi_,
                    g_in_weight=wgi_,
                    norm_out_weight=nwo_,
                    norm_out_bias=nbo_,
                    p_out_weight=wpo_,
                    g_out_weight=wgo_,
                    fallback=fb,
                )
                return jnp.sum(out.astype(jnp.float32) ** 2)

            return jax.value_and_grad(obj, argnums=tuple(range(9)))(za, nwi, nbi, wpi, wgi, nwo, nbo, wpo, wgo)

        return jax.vmap(single, in_axes=in_axes)

    args = (z, mask, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out)
    vals_m, grads_m = cueq.jit(make_vmapped(None))(*args)
    assert bwd_calls[0] == v_batch
    vals_r, grads_r = jax.jit(make_vmapped(True))(*args)
    np.testing.assert_allclose(np.asarray(vals_m), np.asarray(vals_r), atol=5e-2, rtol=5e-2)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm, np.float32), np.asarray(gr, np.float32), atol=5e-2, rtol=5e-2)


@requires_mlx_metal
def test_checkpoint_inside_scan_dispatches_metal_for_full_pairformer_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """@jax.checkpoint inside jax.lax.scan must dispatch Metal fwd+bwd for TriMul, TriAttn, and SwiGLU."""
    import highpairformer.mlx as hpf_mlx
    from highpairformer.mlx import swiglu as swiglu_mod
    from highpairformer.mlx import triattn as triattn_mod
    from highpairformer.mlx import trimul as trimul_mod

    tm_out = _count_calls(monkeypatch, hpf_mlx, "triangle_multiplicative_update")
    tm_fwd = _count_calls(monkeypatch, trimul_mod, "_trimul_metal_forward_with_states")
    tm_bwd = _count_calls(monkeypatch, trimul_mod, "_trimul_metal_backward")
    ta_out = _count_calls(monkeypatch, triattn_mod, "_triangle_attention_output_only")
    ta_fwd = _count_calls(monkeypatch, hpf_mlx, "triangle_attention")
    ta_bwd = _count_calls(monkeypatch, triattn_mod, "_simd_backward")
    sw_fwd = _count_calls(monkeypatch, hpf_mlx, "swiglu_transition")
    sw_bwd = _count_calls(monkeypatch, swiglu_mod, "_swiglu_metal_backward")

    rng = np.random.default_rng(911)
    layers, n, c, h, heads, d = 2, 16, 64, 128, 2, 32
    scale = c**-0.5
    z0 = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32) * 0.2, dtype=jnp.bfloat16)
    nws = jnp.ones((layers, c), jnp.float32)
    nbs = jnp.zeros((layers, c), jnp.float32)
    wp_ins = jnp.asarray((rng.standard_normal((layers, 2 * c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    wg_ins = jnp.asarray((rng.standard_normal((layers, 2 * c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    wp_outs = jnp.asarray((rng.standard_normal((layers, c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    wg_outs = jnp.asarray((rng.standard_normal((layers, c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    w12s = jnp.asarray((rng.standard_normal((layers, 2 * h, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    w3s = jnp.asarray((rng.standard_normal((layers, c, h)) * (h**-0.5)).astype(np.float32), dtype=jnp.bfloat16)
    bias = jnp.asarray(rng.standard_normal((1, 1, heads, n, n)).astype(np.float32) * 0.2)
    pair_mask = jnp.asarray((rng.random((n, n)) > 0.2).astype(np.float32))
    attn_mask = jnp.ones((1, n, 1, 1, n), jnp.float32)

    def loss(z, nw, nb, wpi, wgi, wpo, wgo, w12, w3, b, pm, am, *, fb: bool | None = None):
        @jax.checkpoint
        def body(carry, params):
            nw_i, nb_i, wpi_i, wgi_i, wpo_i, wgo_i, w12_i, w3_i = params
            carry = carry + cueq.triangle_multiplicative_update(
                carry,
                direction="outgoing",
                mask=pm,
                norm_in_weight=nw_i,
                norm_in_bias=nb_i,
                p_in_weight=wpi_i,
                g_in_weight=wgi_i,
                norm_out_weight=nw_i,
                norm_out_bias=nb_i,
                p_out_weight=wpo_i,
                g_out_weight=wgo_i,
                fallback=fb,
            )
            qkv = carry.reshape(1, n, n, heads, d)
            attn_out, _, _ = cueq.triangle_attention(qkv, qkv, qkv, b, mask=am, layout="BNSHD", fallback=fb)
            next_z = cueq.swiglu_transition(
                carry,
                nw_i,
                nb_i,
                w12_i,
                w3_i,
                residual=True,
                update=attn_out.reshape(n, n, c),
                matmul_dtype=jnp.bfloat16,
                fallback=fb,
            )
            return next_z, None

        fin, _ = jax.lax.scan(body, z, (nw, nb, wpi, wgi, wpo, wgo, w12, w3))
        return jnp.mean(fin.astype(jnp.float32) ** 2)

    argnums = tuple(range(10))
    val_m, grads_m = cueq.value_and_grad(loss, argnums=argnums)(
        z0, nws, nbs, wp_ins, wg_ins, wp_outs, wg_outs, w12s, w3s, bias, pair_mask, attn_mask
    )
    assert tm_out[0] == layers and tm_fwd[0] == layers and tm_bwd[0] == layers
    assert ta_out[0] == layers and ta_fwd[0] == layers and ta_bwd[0] == layers
    assert sw_fwd[0] == layers and sw_bwd[0] == layers
    val_r, grads_r = jax.value_and_grad(
        lambda *a: loss(*a, pair_mask, attn_mask, fb=True), argnums=argnums
    )(z0, nws, nbs, wp_ins, wg_ins, wp_outs, wg_outs, w12s, w3s, bias)
    np.testing.assert_allclose(float(val_m), float(val_r), atol=1e-1, rtol=5e-2)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm, np.float32), np.asarray(gr, np.float32), atol=1.5e-1, rtol=5e-2)


@requires_stage_backend
def test_prng_key_select_n_and_array_ops_under_vmap() -> None:
    """PRNG key arrays have a trailing uint32[2] axis on stage backends; select_n/cond/scatter/tile/clamp match JAX."""

    def fn(keys: jax.Array, flags: jax.Array, idx: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        def step(carry_key: jax.Array, flag: jax.Array) -> tuple[jax.Array, jax.Array]:
            k1, k2 = jax.random.split(carry_key)
            next_key = jax.lax.cond(flag, lambda _: k1, lambda _: k2, None)
            val = jax.random.uniform(next_key, ())
            return next_key, val

        def single(k: jax.Array, f: jax.Array) -> tuple[jax.Array, jax.Array]:
            return jax.lax.scan(step, k, f)

        final_keys, vals = jax.vmap(single)(keys, flags)
        # Exercise N-way select_n (switch), scatter-set, dynamic_update_slice, clamp, and tile on PRNG keys.
        k_a, k_b, k_c = jax.random.split(jax.random.key(9), 3)
        chosen = jax.vmap(lambda i: jax.lax.switch(i, (lambda: k_a, lambda: k_b, lambda: k_c)))(idx)
        updated = final_keys.at[1].set(k_a)
        tiled = jnp.tile(chosen, (2,))
        clamped = jax.lax.clamp(0.1, vals, 0.9)
        out_chosen = jax.vmap(lambda k: jax.random.uniform(k, ()))(chosen)
        out_extra = jax.vmap(lambda k: jax.random.uniform(k, ()))(updated) + jax.vmap(
            lambda k: jax.random.uniform(k, ())
        )(tiled[:3])
        return clamped, out_chosen, out_extra

    keys = jax.random.split(jax.random.key(42), 3)
    flags = jnp.array([[True, False, True], [False, True, True], [True, True, False]])
    idx = jnp.array([0, 2, 1], dtype=jnp.int32)
    got = cueq.jit(fn)(keys, flags, idx)
    ref = jax.jit(fn)(keys, flags, idx)
    for g, r in zip(got, ref, strict=True):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), atol=1e-6, rtol=1e-6)


@requires_mlx_metal
def test_disable_jit_honored_by_jit_and_filter_jit() -> None:
    """jax.disable_jit() must run cueq.jit, cueq.value_and_grad, and cueq.filter_jit eagerly without tracing."""
    import mlx.core as mx

    seen: list[np.ndarray] = []

    def f(x: jax.Array) -> jax.Array:
        seen.append(np.asarray(x))
        return x * 2.0 + 1.0

    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    with jax.disable_jit():
        y1 = cueq.jit(f)(x)
        y2 = cueq.jit(f)(mx.array([1.0, 2.0, 3.0], dtype=mx.float32))
        val, g = cueq.value_and_grad(lambda a: jnp.sum((a * 2.0 + 1.0) ** 2))(x)
        np.testing.assert_allclose(np.asarray(y1), [3.0, 5.0, 7.0])
        np.testing.assert_allclose(np.asarray(y2), [3.0, 5.0, 7.0])
        np.testing.assert_allclose(float(val), 83.0)
        np.testing.assert_allclose(np.asarray(g), [12.0, 20.0, 28.0])
    assert len(seen) == 2

    try:
        import equinox as eqx  # noqa: F401
    except ImportError:
        return

    seen_eqx: list[np.ndarray] = []

    @cueq.filter_jit
    def g_eqx(a: jax.Array, scale: float) -> jax.Array:
        seen_eqx.append(np.asarray(a))
        return a * scale

    with jax.disable_jit():
        out = g_eqx(mx.array([2.0, 4.0], dtype=mx.float32), 3.0)
        np.testing.assert_allclose(np.asarray(out), [6.0, 12.0])
    assert len(seen_eqx) == 1


@requires_stage_backend
def test_empty2_cond_reverse_mode_and_linear_call() -> None:
    """Reverse mode through plain lax.cond emits empty2, and linear_call must evaluate on stage backends."""

    def cond_fn(pred: jax.Array, x: jax.Array) -> jax.Array:
        out = jax.lax.cond(pred, lambda a: jnp.sin(a * a) + jnp.tanh(a), lambda a: a * 2.0, x)
        return jnp.sum(out)

    x = jnp.linspace(-0.5, 0.8, 12, dtype=jnp.float32).reshape(3, 4)
    for flag in (True, False):
        pred = jnp.array(flag)
        val_m, g_m = cueq.value_and_grad(cond_fn, argnums=1)(pred, x)
        val_r, g_r = jax.value_and_grad(cond_fn, argnums=1)(pred, x)
        np.testing.assert_allclose(float(val_m), float(val_r), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(g_m), np.asarray(g_r), atol=1e-5, rtol=1e-5)

    # Direct jax.custom_derivatives.linear_call (forward + reverse mode) on MLX runtime.
    def lin_f(r: jax.Array, a: jax.Array) -> jax.Array:
        return a * r

    def lin_t(r: jax.Array, ct: jax.Array) -> jax.Array:
        return ct * r

    def wrap(r: jax.Array, a: jax.Array) -> jax.Array:
        return jax.custom_derivatives.linear_call(lin_f, lin_t, r, a)

    r = jnp.linspace(0.5, 2.0, 12, dtype=jnp.float32).reshape(3, 4)
    y_m = cueq.jit(wrap)(r, x)
    y_r = jax.jit(wrap)(r, x)
    np.testing.assert_allclose(np.asarray(y_m), np.asarray(y_r), atol=1e-6, rtol=1e-6)
    val_m, g_m = cueq.value_and_grad(lambda a: jnp.sum(wrap(r, a) ** 2))(x)
    val_r, g_r = jax.value_and_grad(lambda a: jnp.sum(wrap(r, a) ** 2))(x)
    np.testing.assert_allclose(float(val_m), float(val_r), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g_m), np.asarray(g_r), atol=1e-5, rtol=1e-5)


@requires_stage_backend
@pytest.mark.parametrize("op_name", ["trimul", "triattn", "biased_attn", "swiglu"])
@pytest.mark.parametrize("context", ["direct", "scan", "cond", "checkpoint", "scan_checkpoint"])
def test_fused_ops_jvp_and_vjp_all_contexts(op_name: str, context: str) -> None:
    """All 4 fused markers must support both forward-mode JVP and reverse-mode VJP in all 5 staging contexts."""
    ops = ("trimul", "triattn", "biased_attn", "swiglu")
    contexts = ("direct", "scan", "cond", "checkpoint", "scan_checkpoint")
    rng = np.random.default_rng(1200 + ops.index(op_name) * 10 + contexts.index(context))

    if op_name == "trimul":
        n, c = 8, 64
        x0 = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32) * 0.25)
        dx0 = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32) * 0.2)
        tm = _trimul_weights(rng, c, jnp.float32)
        mask = jnp.asarray((rng.random((n, n)) > 0.2).astype(np.float32))
        tol = 2e-2

        def call_op(a: jax.Array, fb: bool | None) -> jax.Array:
            return cueq.triangle_multiplicative_update(a, mask=mask, **tm, fallback=fb)

    elif op_name == "triattn":
        n, s, h, d = 4, 8, 2, 32
        x0 = jnp.asarray(rng.standard_normal((1, n, s, h, d)).astype(np.float32) * 0.3)
        dx0 = jnp.asarray(rng.standard_normal((1, n, s, h, d)).astype(np.float32) * 0.2)
        bias = jnp.asarray(rng.standard_normal((1, 1, h, s, s)).astype(np.float32) * 0.2)
        mask = jnp.asarray((rng.random((1, n, 1, 1, s)) > 0.2).astype(np.float32))
        tol = 5e-3

        def call_op(a: jax.Array, fb: bool | None) -> jax.Array:
            out, _, _ = cueq.triangle_attention(a, a, a, bias, mask=mask, layout="BNSHD", fallback=fb)
            return out

    elif op_name == "biased_attn":
        b, s, h, d = 2, 12, 2, 32
        x0 = jnp.asarray(rng.standard_normal((b, s, h, d)).astype(np.float32) * 0.3)
        dx0 = jnp.asarray(rng.standard_normal((b, s, h, d)).astype(np.float32) * 0.2)
        bias = jnp.asarray(rng.standard_normal((1, h, s, s)).astype(np.float32) * 0.2)
        mask = jnp.asarray((rng.random((b, 1, 1, s)) > 0.2).astype(np.float32))
        tol = 5e-3

        def call_op(a: jax.Array, fb: bool | None) -> jax.Array:
            return cueq.biased_attention(a, a, a, bias, mask=mask, fallback=fb)

    else:
        m, c, h = 32, 64, 128
        x0 = jnp.asarray(rng.standard_normal((m, c)).astype(np.float32) * 0.3)
        dx0 = jnp.asarray(rng.standard_normal((m, c)).astype(np.float32) * 0.2)
        nw = jnp.asarray(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
        nb = jnp.asarray(rng.standard_normal((c,)).astype(np.float32) * 0.1)
        w12 = jnp.asarray((rng.standard_normal((2 * h, c)) * (c**-0.5)).astype(np.float32), dtype=jnp.float16)
        w3 = jnp.asarray((rng.standard_normal((c, h)) * (h**-0.5)).astype(np.float32), dtype=jnp.float16)
        tol = 5e-2

        def call_op(a: jax.Array, fb: bool | None) -> jax.Array:
            return cueq.swiglu_transition(a, nw, nb, w12, w3, residual=True, matmul_dtype=jnp.float16, fallback=fb)

    def make_fn(fb: bool | None, pred_val: bool = True):
        if context == "direct":
            return lambda a: call_op(a, fb)
        if context in ("scan", "scan_checkpoint"):

            def fn_scan(a: jax.Array) -> jax.Array:
                def body(carry, _):
                    return carry + 0.2 * call_op(carry, fb), None

                step = jax.checkpoint(body) if context == "scan_checkpoint" else body
                out, _ = jax.lax.scan(step, a, None, length=2)
                return out

            return fn_scan
        if context == "cond":
            pred = jnp.array(pred_val)
            return lambda a: jax.lax.cond(pred, lambda z: call_op(z, fb), lambda z: z * 0.5, a)
        return jax.checkpoint(lambda a: call_op(a, fb))

    def _check_modes(fn_m, fn_r) -> None:
        y_m, dy_m = cueq.jit(lambda a, da: jax.jvp(fn_m, (a,), (da,)))(x0, dx0)
        y_r, dy_r = jax.jit(lambda a, da: jax.jvp(fn_r, (a,), (da,)))(x0, dx0)
        np.testing.assert_allclose(np.asarray(y_m, np.float32), np.asarray(y_r, np.float32), atol=tol, rtol=tol)
        np.testing.assert_allclose(np.asarray(dy_m, np.float32), np.asarray(dy_r, np.float32), atol=tol, rtol=tol)

        v_m, g_m = cueq.value_and_grad(lambda a: jnp.sum(fn_m(a).astype(jnp.float32) ** 2))(x0)
        v_r, g_r = jax.value_and_grad(lambda a: jnp.sum(fn_r(a).astype(jnp.float32) ** 2))(x0)
        np.testing.assert_allclose(float(v_m), float(v_r), atol=tol * 2, rtol=tol)
        np.testing.assert_allclose(np.asarray(g_m, np.float32), np.asarray(g_r, np.float32), atol=tol * 2, rtol=tol)

        # Second JVP call after VJP verifies cached traced body stays valid in forward mode.
        _, dy_m2 = cueq.jit(lambda a, da: jax.jvp(fn_m, (a,), (da,)))(x0, dx0)
        np.testing.assert_allclose(np.asarray(dy_m2, np.float32), np.asarray(dy_r, np.float32), atol=tol, rtol=tol)

    preds = (True, False) if context == "cond" else (True,)
    for pred_val in preds:
        # Reuse the SAME function object across JVP -> VJP -> JVP to test cached scan/cond/checkpoint reuse.
        _check_modes(make_fn(None, pred_val), make_fn(True, pred_val))


@requires_stage_backend
def test_fused_ops_vmap_jvp_and_grad_of_vmap() -> None:
    """Verify vmap(jvp), jvp(vmap), and grad(vmap) with shared weights across fused markers."""
    rng = np.random.default_rng(1337)
    b, n, c = 2, 8, 64
    zb = jnp.asarray(rng.standard_normal((b, n, n, c)).astype(np.float32) * 0.25)
    dzb = jnp.asarray(rng.standard_normal((b, n, n, c)).astype(np.float32) * 0.2)
    tm = _trimul_weights(rng, c, jnp.float32)
    w_keys = (
        "norm_in_weight",
        "norm_in_bias",
        "p_in_weight",
        "g_in_weight",
        "norm_out_weight",
        "norm_out_bias",
        "p_out_weight",
        "g_out_weight",
    )
    w_tuple = tuple(tm[k] for k in w_keys)
    dw_tuple = tuple(jnp.asarray(rng.standard_normal(w.shape).astype(np.float32) * 0.1) for w in w_tuple)

    def tm_call(z: jax.Array, ws: tuple[jax.Array, ...], fb: bool | None) -> jax.Array:
        kw = dict(zip(w_keys, ws, strict=True))
        return cueq.triangle_multiplicative_update(z, **kw, fallback=fb)

    # 1. grad(vmap(..., in_axes=(0, None))) — shared weights summed across batch axis in transpose
    v_m, (gz_m, gws_m) = cueq.value_and_grad(
        lambda z, ws: jnp.sum(jax.vmap(lambda zi: tm_call(zi, ws, None))(z) ** 2), argnums=(0, 1)
    )(zb, w_tuple)
    v_r, (gz_r, gws_r) = jax.value_and_grad(
        lambda z, ws: jnp.sum(jax.vmap(lambda zi: tm_call(zi, ws, True))(z) ** 2), argnums=(0, 1)
    )(zb, w_tuple)
    np.testing.assert_allclose(float(v_m), float(v_r), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(gz_m), np.asarray(gz_r), atol=2e-2, rtol=2e-2)
    for gm, gr in zip(gws_m, gws_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=2e-2, rtol=2e-2)

    # 2. jvp(vmap(..., in_axes=(0, None)))
    y_m, dy_m = cueq.jit(
        lambda z, ws, dz, dws: jax.jvp(lambda a, b_: jax.vmap(lambda ai: tm_call(ai, b_, None))(a), (z, ws), (dz, dws))
    )(zb, w_tuple, dzb, dw_tuple)
    y_r, dy_r = jax.jit(
        lambda z, ws, dz, dws: jax.jvp(lambda a, b_: jax.vmap(lambda ai: tm_call(ai, b_, True))(a), (z, ws), (dz, dws))
    )(zb, w_tuple, dzb, dw_tuple)
    np.testing.assert_allclose(np.asarray(y_m), np.asarray(y_r), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(dy_m), np.asarray(dy_r), atol=2e-2, rtol=2e-2)

    # 3. vmap(jvp(...))
    y_vm, dy_vm = cueq.jit(
        jax.vmap(
            lambda zi, dzi: jax.jvp(lambda a: tm_call(a, w_tuple, None), (zi,), (dzi,)),
            in_axes=(0, 0),
        )
    )(zb, dzb)
    y_vr, dy_vr = jax.jit(
        jax.vmap(
            lambda zi, dzi: jax.jvp(lambda a: tm_call(a, w_tuple, True), (zi,), (dzi,)),
            in_axes=(0, 0),
        )
    )(zb, dzb)
    np.testing.assert_allclose(np.asarray(y_vm), np.asarray(y_vr), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(dy_vm), np.asarray(dy_vr), atol=2e-2, rtol=2e-2)


@requires_mlx_metal
def test_jax_windowed_biased_attention_and_factored_swiglu_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    import highpairformer.mlx as hpf_mlx

    win_calls = _count_calls(monkeypatch, hpf_mlx, "windowed_biased_attention")
    fsg_calls = _count_calls(monkeypatch, hpf_mlx, "factored_swiglu_gather")
    rng = np.random.default_rng(811)
    m, n, h, d, wq, wk = 3, 96, 4, 32, 32, 128
    nw = n // wq
    q = jnp.asarray(rng.standard_normal((m, n, h, d)) * 0.4, jnp.float16)
    k = jnp.asarray(rng.standard_normal((m, n, h, d)) * 0.4, jnp.float16)
    v = jnp.asarray(rng.standard_normal((m, n, h, d)) * 0.4, jnp.float16)
    bias = jnp.asarray(rng.standard_normal((nw, h, wq, wk)) * 0.2, jnp.float32)
    mask = jnp.arange(n) < 70
    qb = jnp.asarray(rng.standard_normal((h, d)) * 0.2, jnp.float32)
    gate = jnp.asarray(rng.standard_normal((m, n, h, d)) * 0.4, jnp.float16)

    @cueq.jit
    def run_win(qa, ka, va, ba, ma, qba, ga):
        return jax.vmap(
            lambda qi, ki, vi, gi: cueq.windowed_biased_attention(
                qi, ki, vi, ba, ma, window_queries=wq, window_keys=wk, q_bias=qba, gate=gi
            )
        )(qa, ka, va, ga)

    out_w = np.asarray(run_win(q, k, v, bias, mask, qb, gate), dtype=np.float32)
    ref_w = np.asarray(
        jax.vmap(
            lambda qi, ki, vi, gi: cueq.windowed_biased_attention(
                qi, ki, vi, bias, mask, window_queries=wq, window_keys=wk, q_bias=qb, gate=gi, fallback=True
            )
        )(q, k, v, gate),
        dtype=np.float32,
    )
    assert win_calls[0] == 1
    np.testing.assert_allclose(out_w, ref_w, atol=5e-3, rtol=5e-3)

    # Unbatched gate under vmap works cleanly without raising ValueError.
    out_w_bcast = np.asarray(
        cueq.jit(
            lambda qa, ka, va, ba, ma, ga: jax.vmap(
                lambda qi, ki, vi: cueq.windowed_biased_attention(
                    qi, ki, vi, ba, ma, window_queries=wq, window_keys=wk, gate=ga
                )
            )(qa, ka, va)
        )(q, k, v, bias, mask, gate[0]),
        dtype=np.float32,
    )
    ref_w_bcast = np.asarray(
        jax.vmap(
            lambda qi, ki, vi: cueq.windowed_biased_attention(
                qi, ki, vi, bias, mask, window_queries=wq, window_keys=wk, gate=gate[0], fallback=True
            )
        )(q, k, v),
        dtype=np.float32,
    )
    np.testing.assert_allclose(out_w_bcast, ref_w_bcast, atol=5e-3, rtol=5e-3)

    # Differentiation matches fallback numerically (plain, inside checkpoint, and inside scan; grad + jvp).
    q0 = q[0].astype(jnp.float32)
    k0 = k[0].astype(jnp.float32)
    v0 = v[0].astype(jnp.float32)
    dq0 = jnp.asarray(rng.standard_normal(q0.shape).astype(np.float32) * 0.2)

    def win_loss(qi, *, fb: bool | None = None):
        return jnp.sum(
            cueq.windowed_biased_attention(qi, k0, v0, bias, mask, window_queries=wq, window_keys=wk, fallback=fb) ** 2
        )

    gw = np.asarray(cueq.grad(win_loss)(q0))
    gw_ref = np.asarray(jax.grad(lambda qi: win_loss(qi, fb=True))(q0))
    np.testing.assert_allclose(gw, gw_ref, atol=1e-4, rtol=1e-4)

    gw_ckpt = np.asarray(cueq.grad(jax.checkpoint(win_loss))(q0))
    np.testing.assert_allclose(gw_ckpt, gw_ref, atol=1e-4, rtol=1e-4)

    def win_scan_loss(qi, *, fb: bool | None = None):
        def step(carry, _):
            y = cueq.windowed_biased_attention(
                carry, k0, v0, bias, mask, window_queries=wq, window_keys=wk, fallback=fb
            )
            return carry + 0.1 * y, None

        fin, _ = jax.lax.scan(step, qi, None, length=2)
        return jnp.sum(fin**2)

    gw_scan = np.asarray(cueq.grad(win_scan_loss)(q0))
    gw_scan_ref = np.asarray(jax.grad(lambda qi: win_scan_loss(qi, fb=True))(q0))
    np.testing.assert_allclose(gw_scan, gw_scan_ref, atol=1e-4, rtol=1e-4)

    p_m, t_m = cueq.jit(lambda qi, dqi: jax.jvp(jax.checkpoint(win_loss), (qi,), (dqi,)))(q0, dq0)
    p_r, t_r = jax.jvp(lambda qi: win_loss(qi, fb=True), (q0,), (dq0,))
    np.testing.assert_allclose(float(p_m), float(p_r), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(float(t_m), float(t_r), atol=1e-4, rtol=1e-4)

    t1, hdim = 13, 64
    a = jnp.asarray(rng.standard_normal((m, t1, 2 * hdim)) * 0.4, jnp.float16)
    b = jnp.asarray(rng.standard_normal((t1, 2 * hdim)) * 0.4, jnp.float16)
    c = jnp.asarray(rng.standard_normal((t1, 2 * hdim)) * 0.4, jnp.float16)
    hq = jnp.asarray(rng.standard_normal((m, n, 2 * hdim)) * 0.4, jnp.float16)
    ca = jnp.asarray(rng.standard_normal((m, n)) * 0.5, jnp.float32)
    cb = jnp.asarray(rng.standard_normal((m, n)) * 0.5, jnp.float32)
    ids = jnp.asarray(rng.integers(0, t1, size=(n,)), jnp.int32)

    @cueq.jit
    def run_fsg(aa, ba, ca_, hqa, caa, cba, idsa):
        return jax.vmap(
            lambda ai, hqi, cai, cbi: cueq.factored_swiglu_gather(
                ai, ba, ca_, hqi, cai, cbi, idsa, inv_scale=1.0 / 32.0, out_dtype=jnp.float16
            )
        )(aa, hqa, caa, cba)

    out_f = np.asarray(run_fsg(a, b, c, hq, ca, cb, ids), dtype=np.float32)
    ref_f = np.asarray(
        jax.vmap(
            lambda ai, hqi, cai, cbi: cueq.factored_swiglu_gather(
                ai, b, c, hqi, cai, cbi, ids, inv_scale=1.0 / 32.0, out_dtype=jnp.float16, fallback=True
            )
        )(a, hq, ca, cb),
        dtype=np.float32,
    )
    assert fsg_calls[0] == 1
    np.testing.assert_allclose(out_f, ref_f, atol=5e-3, rtol=5e-3)

    # Valid JAX broadcasts outside the Metal kernel's batch constraints fall back cleanly without ValueError.
    out_f_bcast = np.asarray(
        cueq.jit(
            lambda aa, ba, ca_, hqa, caa, cba, idsa: jax.vmap(
                lambda hqi: cueq.factored_swiglu_gather(aa, ba, ca_, hqi, caa, cba, idsa, out_dtype=jnp.float16)
            )(hqa)
        )(a[0], b, c, hq, ca[0], cb[0], ids),
        dtype=np.float32,
    )
    ref_f_bcast = np.asarray(
        jax.vmap(
            lambda hqi: cueq.factored_swiglu_gather(
                a[0], b, c, hqi, ca[0], cb[0], ids, out_dtype=jnp.float16, fallback=True
            )
        )(hq),
        dtype=np.float32,
    )
    np.testing.assert_allclose(out_f_bcast, ref_f_bcast, atol=5e-3, rtol=5e-3)

    a0 = a[0].astype(jnp.float32)
    b0 = b.astype(jnp.float32)
    c0 = c.astype(jnp.float32)
    hq0 = hq[0].astype(jnp.float32)
    da0 = jnp.asarray(rng.standard_normal(a0.shape).astype(np.float32) * 0.2)

    def fsg_loss(ai, *, fb: bool | None = None):
        return jnp.sum(cueq.factored_swiglu_gather(ai, b0, c0, hq0, ca[0], cb[0], ids, fallback=fb) ** 2)

    gf = np.asarray(cueq.grad(fsg_loss)(a0))
    gf_ref = np.asarray(jax.grad(lambda ai: fsg_loss(ai, fb=True))(a0))
    np.testing.assert_allclose(gf, gf_ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(cueq.grad(jax.checkpoint(fsg_loss))(a0)), gf_ref, atol=1e-4, rtol=1e-4)

    def fsg_scan_loss(ai, *, fb: bool | None = None):
        def step(carry, _):
            y = cueq.factored_swiglu_gather(carry, b0, c0, hq0, ca[0], cb[0], ids, fallback=fb)
            return carry + 0.01 * jnp.mean(y), None

        fin, _ = jax.lax.scan(step, ai, None, length=2)
        return jnp.sum(fin**2)

    np.testing.assert_allclose(
        np.asarray(cueq.grad(fsg_scan_loss)(a0)),
        np.asarray(jax.grad(lambda ai: fsg_scan_loss(ai, fb=True))(a0)),
        atol=1e-4,
        rtol=1e-4,
    )
    fp_m, ft_m = cueq.jit(lambda ai, dai: jax.jvp(jax.checkpoint(fsg_loss), (ai,), (dai,)))(a0, da0)
    fp_r, ft_r = jax.jvp(lambda ai: fsg_loss(ai, fb=True), (a0,), (da0,))
    np.testing.assert_allclose(float(fp_m), float(fp_r), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(float(ft_m), float(ft_r), atol=1e-4, rtol=1e-4)


@requires_mlx_metal
def test_jax_weighted_rigid_align_dispatch_vmap_and_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    import highpairformer.mlx as hpf_mlx

    calls = _count_calls(monkeypatch, hpf_mlx, "weighted_rigid_align")
    rng = np.random.default_rng(827)
    b, n = 6, 96
    src = jnp.asarray(rng.standard_normal((b, n, 3)).astype(np.float32) * 3.0)
    dst = jnp.asarray(rng.standard_normal((b, n, 3)).astype(np.float32) * 3.0)
    w_shared = jnp.asarray((rng.random((n,)) > 0.25).astype(np.float32))
    w_batched = jnp.asarray((rng.random((b, n)) > 0.25).astype(np.float32))

    @cueq.jit
    def run_shared(sa, da, wa):
        return jax.vmap(lambda si, di: cueq.weighted_rigid_align(si, di, wa, min_weight=1e-8))(sa, da)

    @cueq.jit
    def run_batched(sa, da, wa):
        return cueq.weighted_rigid_align(sa, da, wa, min_weight=1e-8)

    got_s = np.asarray(run_shared(src, dst, w_shared))
    ref_s = np.asarray(
        jax.vmap(lambda si, di: cueq.weighted_rigid_align(si, di, w_shared, min_weight=1e-8, fallback=True))(src, dst)
    )
    got_b = np.asarray(run_batched(src, dst, w_batched))
    ref_b = np.asarray(cueq.weighted_rigid_align(src, dst, w_batched, min_weight=1e-8, fallback=True))
    assert calls[0] == 2
    np.testing.assert_allclose(got_s, ref_s, atol=5e-5, rtol=5e-5)
    np.testing.assert_allclose(got_b, ref_b, atol=5e-5, rtol=5e-5)

    # Differentiation matches fallback numerically (plain, checkpoint, scan; grad + jvp).
    s0, d0 = src[0], dst[0]
    ds0 = jnp.asarray(rng.standard_normal(s0.shape).astype(np.float32) * 0.2)

    def align_loss(sa, *, fb: bool | None = None):
        return jnp.sum(cueq.weighted_rigid_align(sa, d0, w_shared, min_weight=1e-8, fallback=fb) ** 2)

    g_src = np.asarray(cueq.grad(align_loss)(s0))
    g_ref = np.asarray(jax.grad(lambda sa: align_loss(sa, fb=True))(s0))
    np.testing.assert_allclose(g_src, g_ref, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(cueq.grad(jax.checkpoint(align_loss))(s0)), g_ref, atol=1e-3, rtol=1e-3)

    def align_scan_loss(sa, *, fb: bool | None = None):
        def step(carry, _):
            aligned = cueq.weighted_rigid_align(carry, d0, w_shared, min_weight=1e-8, fallback=fb)
            return 0.5 * carry + 0.5 * aligned, None

        fin, _ = jax.lax.scan(step, sa, None, length=2)
        return jnp.sum(fin**2)

    np.testing.assert_allclose(
        np.asarray(cueq.grad(align_scan_loss)(s0)),
        np.asarray(jax.grad(lambda sa: align_scan_loss(sa, fb=True))(s0)),
        atol=1e-3,
        rtol=1e-3,
    )
    ap_m, at_m = cueq.jit(lambda sa, dsa: jax.jvp(jax.checkpoint(align_loss), (sa,), (dsa,)))(s0, ds0)
    ap_r, at_r = jax.jvp(lambda sa: align_loss(sa, fb=True), (s0,), (ds0,))
    np.testing.assert_allclose(float(ap_m), float(ap_r), atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(float(at_m), float(at_r), atol=1e-3, rtol=1e-3)

    # Complex64 eigh/svd preserve imaginary components; complex lu/triangular_solve raise NotImplementedError.
    herm = jnp.array([[2.0 + 0.0j, 1.0 - 2.0j], [1.0 + 2.0j, 3.0 + 0.0j]], dtype=jnp.complex64)
    w_m, v_m = cueq.jit(jnp.linalg.eigh)(herm)
    w_r, _ = jnp.linalg.eigh(herm)
    assert w_m.dtype == jnp.float32 and v_m.dtype == jnp.complex64
    np.testing.assert_allclose(np.asarray(w_m), np.asarray(w_r), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(
        np.asarray(v_m @ jnp.diag(w_m) @ jnp.conj(v_m.T)), np.asarray(herm), atol=1e-5, rtol=1e-5
    )

    cmat = jnp.array([[1.0 + 2.0j, -1.0 + 0.5j], [0.5 - 1.5j, 2.0 + 1.0j]], dtype=jnp.complex64)
    u_m, s_m, vt_m = cueq.jit(jnp.linalg.svd)(cmat)
    _, s_r, _ = jnp.linalg.svd(cmat)
    assert s_m.dtype == jnp.float32 and u_m.dtype == jnp.complex64 and vt_m.dtype == jnp.complex64
    np.testing.assert_allclose(np.asarray(s_m), np.asarray(s_r), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(u_m @ jnp.diag(s_m) @ vt_m), np.asarray(cmat), atol=1e-5, rtol=1e-5)
    with pytest.raises(NotImplementedError, match="complex lu"):
        cueq.jit(jax.lax.linalg.lu)(cmat)
    with pytest.raises(NotImplementedError, match="complex triangular_solve"):
        cueq.jit(lambda a, b: jax.lax.linalg.triangular_solve(a, b, lower=True, left_side=True))(cmat, cmat)

    # SwiGLU with unbatched update under vmap falls back cleanly instead of raising ValueError.
    x_sw = jnp.asarray(rng.standard_normal((3, 8, 64)) * 0.3, jnp.float16)
    u_sw = jnp.asarray(rng.standard_normal((8, 64)) * 0.3, jnp.float16)
    nw_sw = jnp.ones((64,), jnp.float32)
    nb_sw = jnp.zeros((64,), jnp.float32)
    w12_sw = jnp.asarray(rng.standard_normal((256, 64)) * 0.1, jnp.float16)
    w3_sw = jnp.asarray(rng.standard_normal((64, 128)) * 0.1, jnp.float16)
    got_sw = np.asarray(
        cueq.jit(
            lambda xa, ua: jax.vmap(
                lambda xi: cueq.swiglu_transition(xi, nw_sw, nb_sw, w12_sw, w3_sw, update=ua)
            )(xa)
        )(x_sw, u_sw),
        dtype=np.float32,
    )
    ref_sw = np.asarray(
        jax.vmap(lambda xi: cueq.swiglu_transition(xi, nw_sw, nb_sw, w12_sw, w3_sw, update=u_sw, fallback=True))(x_sw),
        dtype=np.float32,
    )
    np.testing.assert_allclose(got_sw, ref_sw, atol=2e-2, rtol=2e-2)


def test_canonical_predicates_stage_helpers_and_unbiased_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hpf_jax.supports_triangle_multiplicative_update is hpf_jax.supports_trimul
    assert hpf_jax.supports_swiglu_transition is hpf_jax.supports_swiglu

    # CPU-only context (no kernel backend, no MLX): all predicates return False and helpers are safe no-ops.
    monkeypatch.setattr(_runtime, "active_kernel_backend", lambda: None)
    monkeypatch.setattr(_runtime, "_mlx_backend", lambda: None)
    x = jnp.zeros((8, 8, 64), jnp.bfloat16)
    w12 = jnp.zeros((256, 64), jnp.bfloat16)
    w3 = jnp.zeros((64, 128), jnp.bfloat16)
    assert not hpf_jax.supports_triangle_multiplicative_update(x)
    assert not hpf_jax.supports_biased_attention(jnp.bfloat16, 32)
    assert not hpf_jax.supports_unbiased_attention()
    assert not hpf_jax.supports_swiglu_transition(jnp.bfloat16, 64, w12, w3)
    assert not hpf_jax.supports_windowed_biased_attention()
    assert not hpf_jax.supports_factored_swiglu_gather()
    assert not hpf_jax.is_stage_array(x)
    assert not hpf_jax.is_stage_tracing()
    assert hpf_jax.evict_stage_graphs() is None
    assert hpf_jax.device_mem_info() is None

    # Plugin kernel backend dispatch respects canonical predicate names.
    fake_backend = types.SimpleNamespace(
        supports_triangle_multiplicative_update=lambda arr, **_kw: arr.shape[-1] == 64,
        supports_biased_attention=lambda dt, d: dt == jnp.bfloat16 and d == 32,
        supports_unbiased_attention=lambda: True,
        supports_windowed_biased_attention=lambda dt, d: dt == jnp.bfloat16 and d == 32,
        supports_factored_swiglu_gather=lambda: True,
    )
    monkeypatch.setattr(_runtime, "active_kernel_backend", lambda: fake_backend)
    assert hpf_jax.supports_triangle_multiplicative_update(x)
    assert hpf_jax.supports_biased_attention(jnp.bfloat16, 32)
    assert not hpf_jax.supports_biased_attention(jnp.bfloat16, 32, has_bias=False)
    assert hpf_jax.supports_unbiased_attention()
    assert hpf_jax.supports_windowed_biased_attention(jnp.bfloat16, 32)
    assert not hpf_jax.supports_windowed_biased_attention(jnp.bfloat16, 64)
    assert hpf_jax.supports_factored_swiglu_gather()

    # biased_attention(..., bias=None) matches an explicit zero bias.
    monkeypatch.setattr(_runtime, "active_kernel_backend", lambda: None)
    rng = np.random.default_rng(909)
    q = jnp.asarray(rng.standard_normal((2, 8, 4, 16)).astype(np.float32))
    k = jnp.asarray(rng.standard_normal((2, 8, 4, 16)).astype(np.float32))
    v = jnp.asarray(rng.standard_normal((2, 8, 4, 16)).astype(np.float32))
    mask = jnp.asarray(rng.random((2, 1, 1, 8)) > 0.25)
    got = hpf_jax.biased_attention(q, k, v, None, mask=mask)
    ref = hpf_jax.biased_attention(q, k, v, jnp.zeros((2, 4, 8, 8), jnp.float32), mask=mask, fallback=True)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=1e-5)


@requires_mlx_metal
def test_mlx_stage_helpers_and_evict_cached_arrays() -> None:
    import mlx.core as mx

    assert hpf_jax.supports_biased_attention(jnp.bfloat16, 32)
    assert not hpf_jax.supports_biased_attention(jnp.bfloat16, 32, has_bias=False)
    assert not hpf_jax.supports_unbiased_attention()
    assert hpf_jax.supports_windowed_biased_attention(jnp.bfloat16, 32)
    assert hpf_jax.supports_factored_swiglu_gather()

    arr_mx = mx.zeros((4,), dtype=mx.float32)
    assert hpf_jax.is_stage_array(arr_mx)
    assert not hpf_jax.is_stage_tracing()
    with _mlx.tracing():
        assert hpf_jax.is_stage_tracing()

    w = jnp.ones((32, 32), dtype=jnp.float32)
    _mlx._ARRAY_CACHE.clear()
    _ = hpf_jax.jit(lambda a, x: a @ x)(w, jnp.ones((32, 4), dtype=jnp.float32))
    assert id(w) in _mlx._ARRAY_CACHE
    freed = hpf_jax.evict_cached_arrays({"w": w})
    assert freed == w.nbytes
    assert id(w) not in _mlx._ARRAY_CACHE
    assert hpf_jax.evict_cached_arrays({"w": w}) == 0


def test_trimul_workspace_bytes_counts_the_updates_pair_sized_buffers_and_plans_inside_a_trace() -> None:
    c = 32
    ws = hpf_jax.trimul_workspace_bytes(96, c, jnp.bfloat16) or 0
    # At least the output pair, and pair-sized buffers dominate: doubling n nearly quadruples it.
    assert ws >= 96 * 96 * c * 2
    assert 3 * ws < (hpf_jax.trimul_workspace_bytes(192, c, jnp.bfloat16) or 0) <= 4 * ws
    plan = jax.jit(lambda x: x * hpf_jax.trimul_workspace_bytes(x.shape[0], x.shape[-1], x.dtype))
    assert plan(jnp.ones((96, 2, c), jnp.float32))[0, 0, 0] == hpf_jax.trimul_workspace_bytes(96, c, jnp.float32)


def _host_residual_case() -> tuple[tuple[jax.Array, jax.Array], jax.Array, jax.Array]:
    x = jnp.arange(10 * 3 * 2, dtype=jnp.float32).reshape(10, 3, 2) / 7
    return (x, -x[..., :1]), x, x.sum()


def _host_residual(pair: tuple[jax.Array, jax.Array], x: jax.Array, scale: jax.Array) -> jax.Array:
    return hpf_jax.host_residual(
        pair, lambda a, s: jnp.tanh(a) * s, lambda p, y, _i0, _size: p[0] + p[1] * y, x, scale, chunk_size=4
    )


def test_host_residual_matches_the_device_residual_and_moves_its_input_to_host() -> None:
    pair, x, scale = _host_residual_case()
    want = pair[0] + pair[1] * (jnp.tanh(x) * scale)
    np.testing.assert_allclose(jax.jit(_host_residual)(pair, x, scale), want, rtol=1e-6)
    assert jax.jit(_host_residual)((x[:0], x[:0, :, :1]), x[:0], scale).shape == (0, 3, 2)

    jaxpr = jax.make_jaxpr(lambda p, s: _host_residual(p, p[0] + 1, s))(pair, scale).jaxpr
    names = [e.primitive.name for e in jaxpr.eqns]
    barrier = names.index("optimization_barrier")
    # The pair goes to host before the barrier, and nothing after it reads the device copy.
    assert any("Host" in str(e.params.get("devices")) for e in jaxpr.eqns[:barrier] if e.primitive.name == "device_put")
    assert all(v not in e.invars for v in jaxpr.invars[:2] for e in jaxpr.eqns[barrier:])


def test_host_residual_moves_nothing_on_unified_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_runtime, "is_mlx_tracing", lambda: True)
    pair, x, scale = _host_residual_case()
    jaxpr = jax.make_jaxpr(lambda *a: _host_residual(*a))(pair, x, scale).jaxpr  # not the cached trace
    assert not any(e.primitive.name == "device_put" for e in jaxpr.eqns)
    np.testing.assert_allclose(_host_residual(pair, x, scale), pair[0] + pair[1] * (jnp.tanh(x) * scale), rtol=1e-6)

def test_allow_fp8_is_differentiating_and_cache_key() -> None:
    assert not hpf_jax.is_differentiating()
    assert hpf_jax.fp8_allowed()
    base_key = hpf_jax.cache_key()

    with hpf_jax.allow_fp8(False):
        assert not hpf_jax.fp8_allowed()
        assert hpf_jax.cache_key() != base_key
        with hpf_jax.allow_fp8(True):
            assert hpf_jax.fp8_allowed()
        assert not hpf_jax.fp8_allowed()
    assert hpf_jax.fp8_allowed()
    assert hpf_jax.cache_key() == base_key

    seen: list[tuple[bool, bool, bool]] = []

    def fn(x: jax.Array) -> jax.Array:
        with hpf_jax.allow_fp8(True):
            forced_on = hpf_jax.fp8_allowed()
        seen.append((hpf_jax.is_differentiating(), hpf_jax.fp8_allowed(), forced_on))
        return jnp.sum(x * x)

    jax.grad(fn)(jnp.ones((4,), jnp.float32))
    assert seen == [(True, False, True)]

    seen.clear()
    jax.jvp(fn, (jnp.ones((4,), jnp.float32),), (jnp.ones((4,), jnp.float32),))
    assert seen == [(True, False, True)]

    # XLA filter_jit & jit must not replay stale traces across allow_fp8 toggles.
    trace_fp8: list[bool] = []
    f_jit = hpf_jax.jit(lambda a: (trace_fp8.append(hpf_jax.fp8_allowed()), a + 1.0)[1])
    f_eqx = hpf_jax.filter_jit(lambda a: (trace_fp8.append(hpf_jax.fp8_allowed()), a + 1.0)[1])
    orig_mlx = _runtime._mlx_backend
    try:
        _runtime._mlx_backend = lambda: None  # ty: ignore[invalid-assignment]
        x = jnp.ones((2,), jnp.float32)
        f_jit(x)
        with hpf_jax.allow_fp8(False):
            f_jit(x)
        f_eqx(x)
        with hpf_jax.allow_fp8(False):
            f_eqx(x)
    finally:
        _runtime._mlx_backend = orig_mlx
    assert trace_fp8 == [True, False, True, False]

    # Stage _cache_key distinguishes jax_default_matmul_precision.
    k_default = _runtime._cache_key(None, jnp.ones((2,), jnp.float32))
    with jax.default_matmul_precision("highest"):
        k_highest = _runtime._cache_key(None, jnp.ones((2,), jnp.float32))
    assert k_default != k_highest

    # jit/filter_jit .lower() and 2F+1B split VJP under allow_fp8(False) work on active/XLA backends.
    jf = hpf_jax.jit(lambda a, w: jnp.sum(jnp.tanh(a @ w)), compiler_options={})
    assert jf.lower(jnp.ones((4, 4)), jnp.ones((4, 4))) is not None

    class TinyMod(eqx.Module):
        w: jax.Array

        def __call__(self, a: jax.Array) -> jax.Array:
            return jnp.tanh(a @ self.w)

    mod = TinyMod(jnp.eye(4, dtype=jnp.float32) * 0.5)
    xm = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    fwd_res = hpf_jax.filter_jit(lambda m, a: jax.vjp(lambda a_: m(a_), a))
    bwd_res = hpf_jax.filter_jit(lambda vjp_fn, ct: vjp_fn(ct)[0])
    assert fwd_res.lower(mod, xm) is not None
    with hpf_jax.allow_fp8(False):
        ym, vjp_fn = fwd_res(mod, xm)
        gx = bwd_res(vjp_fn, jnp.ones_like(ym))
    np.testing.assert_allclose(np.asarray(gx), np.asarray(jax.grad(lambda a: jnp.sum(mod(a)))(xm)), atol=1e-5)


def test_stage_array_utilities_and_plugin_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    arr_jax = jnp.asarray(orig_np, dtype=jnp.bfloat16)

    tree = {"np": orig_np, "jax": arr_jax, "none": None, "int": 7, "str": "ok"}
    np_tree = hpf_jax.to_numpy(tree)
    assert np_tree["np"] is orig_np
    assert np_tree["none"] is None and np_tree["int"] == 7 and np_tree["str"] == "ok"
    assert isinstance(np_tree["jax"], np.ndarray) and np_tree["jax"].dtype == np.dtype(jnp.bfloat16)
    np.testing.assert_allclose(np_tree["jax"].astype(np.float32), orig_np)

    # to_jax is a fast-path identity no-op when no stage arrays exist.
    assert hpf_jax.to_jax(tree) is tree

    # Duck-typed foreign stage arrays exposing to_numpy() convert cleanly via to_jax/to_abstract/to_numpy.
    class DuckStageArray:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data
            self.shape = data.shape
            self.dtype = data.dtype

        def to_numpy(self) -> np.ndarray:
            return self._data

    duck = DuckStageArray(orig_np)
    assert isinstance(hpf_jax.to_jax(duck), jax.Array)
    assert hpf_jax.to_abstract(duck) == jax.ShapeDtypeStruct((2, 3), jnp.float32)
    assert hpf_jax.to_numpy(duck) is orig_np

    # cast_array & concat_arrays across JAX, NumPy, and ShapeDtypeStruct.
    assert hpf_jax.cast_array(None, jnp.bfloat16) is None
    sds = jax.ShapeDtypeStruct((2, 3), jnp.float32)
    assert hpf_jax.cast_array(sds, jnp.float32) is sds
    sds_bf16 = hpf_jax.cast_array(sds, jnp.bfloat16)
    assert isinstance(sds_bf16, jax.ShapeDtypeStruct) and sds_bf16.dtype == jnp.bfloat16
    assert hpf_jax.cast_array(orig_np, jnp.float32) is orig_np
    assert hpf_jax.cast_array(orig_np, jnp.float16).dtype == np.float16

    cat_sds = hpf_jax.concat_arrays([sds, jax.ShapeDtypeStruct((2, 5), jnp.float32)], axis=-1)
    assert cat_sds == jax.ShapeDtypeStruct((2, 8), jnp.float32)
    cat_np = hpf_jax.concat_arrays([orig_np, orig_np], axis=-2)
    assert isinstance(cat_np, np.ndarray) and cat_np.shape == (4, 3)

    # Custom StageRuntime plugin protocol without monkeypatching _runtime internals.
    class FakeStageArray:
        def __init__(self, data: np.ndarray) -> None:
            self.data = data
            self.shape = data.shape
            self.dtype = data.dtype

    class FakeStageRuntime:
        def available(self) -> bool:
            return True

        def is_tracing(self) -> bool:
            return False

        def is_array(self, x: Any) -> bool:
            return isinstance(x, FakeStageArray)

        def to_jax_aval(self, leaf: FakeStageArray) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(leaf.shape, jnp.dtype(leaf.dtype))

        def to_jax(self, leaf: FakeStageArray) -> jax.Array:
            return jnp.asarray(leaf.data)

        def to_numpy(self, leaf: FakeStageArray) -> np.ndarray:
            return leaf.data

        def cast_array(self, leaf: FakeStageArray, dtype: Any) -> FakeStageArray:
            return FakeStageArray(leaf.data.astype(np.dtype(dtype)))

        def concat_arrays(self, xs: list[FakeStageArray], axis: int = 0) -> FakeStageArray:
            return FakeStageArray(np.concatenate([x.data for x in xs], axis=axis))

        def compile_stage(self, fn: Any, stage_args: tuple[Any, ...]) -> Any:
            return fn

        def device_mem_info(self) -> tuple[int, int]:
            return (1234, 5678)

        def preferred_bias_dtype(self, _dtype: Any) -> Any:
            return jnp.float32

    monkeypatch.setattr(_runtime, "_STAGE_RUNTIMES", {"fake_rt": FakeStageRuntime()})
    monkeypatch.setattr(_runtime, "_mlx_backend", lambda: None)
    monkeypatch.setattr(_runtime, "active_kernel_backend", lambda: None)

    fa = FakeStageArray(orig_np)
    assert hpf_jax.is_stage_backend()
    assert hpf_jax.active_backend() == "fake_rt"
    assert hpf_jax.is_stage_array(fa)
    assert hpf_jax.to_abstract(fa) == jax.ShapeDtypeStruct((2, 3), jnp.float32)
    assert isinstance(hpf_jax.to_jax(fa), jax.Array)
    assert hpf_jax.to_numpy(fa) is orig_np
    assert isinstance(hpf_jax.cast_array(fa, jnp.float16), FakeStageArray)
    assert isinstance(hpf_jax.concat_arrays([fa, fa], axis=-1), FakeStageArray)
    assert hpf_jax.device_mem_info() == (1234, 5678)

    # prepare_attention_bias uses backend preferred_bias_dtype.
    bf16_bias = jnp.ones((1, 2, 4, 4), jnp.bfloat16)
    prepared = hpf_jax.prepare_attention_bias(bf16_bias)
    assert prepared.dtype == jnp.float32


def test_jit_materialize_jax_uses_the_runtimes_stage_array_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    x = jnp.ones((2,), jnp.float32)

    class Executable:
        def __call__(self, *_args: Any) -> str:
            return "jax"

    class DeviceExecutable(Executable):
        def call_stage_arrays(self, *_args: Any) -> str:
            return "stage"

        def call_consuming(self, box: list[Any]) -> str:
            box.clear()
            return "consuming"

    class ConsumingDeviceExecutable(DeviceExecutable):
        def call_consuming_stage_arrays(self, box: list[Any]) -> str:
            box.clear()
            return "consuming_stage"

    def activate(executable: Executable | None) -> None:
        runtime = types.SimpleNamespace(is_tracing=lambda: False, compile_stage=lambda _fn, _args: executable)
        monkeypatch.setattr(_runtime, "_stage_backend", lambda: None if executable is None else runtime)

    def outputs() -> list[Any]:
        jits = (
            hpf_jax.jit(jnp.tanh),
            hpf_jax.jit(materialize_jax=False)(jnp.tanh),
            hpf_jax.filter_jit(jnp.tanh),
            hpf_jax.filter_jit(materialize_jax=False)(jnp.tanh),
        )
        return [f(x) for f in jits for _ in range(2)]  # the second call of each reuses its compiled stage

    activate(DeviceExecutable())
    assert outputs() == ["jax", "jax", "stage", "stage", "jax", "jax", "stage", "stage"]
    assert hpf_jax.jit(jnp.tanh, materialize_jax=False).call_consuming([x]) == "stage"
    assert hpf_jax.filter_jit(jnp.tanh, materialize_jax=False).call_consuming([x]) == "stage"
    activate(ConsumingDeviceExecutable())
    assert hpf_jax.jit(jnp.tanh, materialize_jax=False).call_consuming([x]) == "consuming_stage"
    assert hpf_jax.filter_jit(jnp.tanh, materialize_jax=False).call_consuming([x]) == "consuming_stage"
    activate(Executable())  # a runtime without the hook keeps working
    assert outputs() == ["jax"] * 8
    activate(None)  # XLA
    for out in outputs():
        assert isinstance(out, jax.Array)
        np.testing.assert_allclose(out, np.tanh(np.ones(2)), rtol=1e-6)


def test_mlx_jit_can_hand_stage_arrays_to_the_next_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mlx.core")
    monkeypatch.setattr(_runtime, "active_kernel_backend", lambda: None)
    monkeypatch.setattr(_runtime, "_mlx_backend", lambda: _mlx)

    def first(x: jax.Array, key: jax.Array) -> dict[str, Any]:
        return {"f32": x @ x.T, "bf16": x.astype(jnp.bfloat16), "i32": jnp.argmax(x, -1), "gt": x > 0, "key": key}

    def second(outs: dict[str, Any]) -> jax.Array:
        return jnp.where(outs["gt"], outs["f32"] @ outs["bf16"].astype(jnp.float32), outs["i32"][:, None])

    x = jnp.asarray(np.random.default_rng(0).standard_normal((4, 4)), jnp.float32)
    key = jax.random.key(3)
    want = hpf_jax.jit(first)(x, key)
    got = hpf_jax.jit(first, materialize_jax=False)(x, key)

    assert all(isinstance(v, jax.Array) for v in want.values())
    assert {k for k, v in got.items() if hpf_jax.is_mlx_array(v)} == {"f32", "bf16", "i32", "gt"}
    assert isinstance(got["key"], jax.Array)  # MLX has no typed PRNG keys
    np.testing.assert_array_equal(jax.random.key_data(got.pop("key")), jax.random.key_data(want.pop("key")))
    for name, value in hpf_jax.to_jax(got).items():
        assert value.dtype == want[name].dtype
        np.testing.assert_array_equal(value, want[name], err_msg=name)

    out = hpf_jax.jit(second)(got)
    assert isinstance(out, jax.Array)
    np.testing.assert_array_equal(out, hpf_jax.jit(second)(want))
    np.testing.assert_allclose(out, second(want), rtol=1e-5)


def test_device_mem_info_xla_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_runtime, "active_kernel_backend", lambda: None)
    monkeypatch.setattr(_runtime, "_mlx_backend", lambda: None)
    monkeypatch.setattr(_runtime, "_STAGE_RUNTIMES", {})
    assert hpf_jax.device_mem_info() is None

    fake_dev = types.SimpleNamespace(memory_stats=lambda: {"bytes_limit": 80_000, "bytes_in_use": 15_000})
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "local_devices", lambda: [fake_dev])
    assert hpf_jax.device_mem_info() == (65_000, 80_000)


@requires_mlx_metal
def test_mlx_stage_arrays_tensorferry_and_split_vjp_under_allow_fp8_false(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    assert hpf_jax.is_stage_backend()

    # MLX cast_array / concat_arrays / to_numpy / to_jax preserve bfloat16 and backend type.
    a_mx = mx.array(np.arange(12, dtype=np.float32).reshape(3, 4))
    a_bf16 = hpf_jax.cast_array(a_mx, jnp.bfloat16)
    assert hpf_jax.is_mlx_array(a_bf16) and a_bf16.dtype == mx.bfloat16
    assert hpf_jax.cast_array(a_bf16, jnp.bfloat16) is a_bf16

    cat_mx = hpf_jax.concat_arrays([a_bf16, a_bf16], axis=-2)
    assert hpf_jax.is_mlx_array(cat_mx) and cat_mx.shape == (6, 4) and cat_mx.dtype == mx.bfloat16

    np_bf16 = hpf_jax.to_numpy(a_bf16)
    assert isinstance(np_bf16, np.ndarray) and np_bf16.dtype == np.dtype(jnp.bfloat16)
    jax_bf16 = hpf_jax.to_jax(a_bf16)
    assert isinstance(jax_bf16, jax.Array) and jax_bf16.dtype == jnp.bfloat16
    np.testing.assert_allclose(np.asarray(jax_bf16, np.float32), np_bf16.astype(np.float32))

    # tensorferry_backend returns MlxBackend() when tensorferry.mlx is available.
    class FakeMlxBackend:
        pass

    monkeypatch.setitem(sys.modules, "tensorferry.mlx", types.SimpleNamespace(MlxBackend=FakeMlxBackend))
    assert isinstance(hpf_jax.tensorferry_backend(), FakeMlxBackend)

    # 2F+1B split VJP + remat_vjp + .lower() run unconditionally on MLX under allow_fp8(False).
    compile_calls = [0]
    orig_compile = _mlx.compile_stage

    def counted_compile(*args: Any, **kwargs: Any) -> Any:
        compile_calls[0] += 1
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(_mlx, "compile_stage", counted_compile)

    class TinyBlock(eqx.Module):
        w: Any

        def __call__(self, x: jax.Array) -> jax.Array:
            return jnp.tanh(x @ self.w.T) * 1.25

    block_mx = TinyBlock(w=mx.array(np.linspace(-0.3, 0.3, 64, dtype=np.float32).reshape(8, 8)))
    x_mx = mx.array(np.linspace(-0.5, 0.5, 16, dtype=np.float32).reshape(2, 8))

    fwd_with_res = hpf_jax.filter_jit(lambda m, x: jax.vjp(lambda mod, inp: mod(inp), m, x))
    bwd_from_res = hpf_jax.filter_jit(lambda vjp_fn, ct: vjp_fn(ct))
    remat_vjp = hpf_jax.filter_jit(lambda m, x, ct: jax.vjp(lambda mod, inp: mod(inp), m, x)[1](ct))
    jitted_fn = hpf_jax.jit(lambda w, x: jnp.tanh(x @ w.T), compiler_options={"xla_gpu_enable_triton_gemm": False})

    with hpf_jax.allow_fp8(False):
        y, vjp_fn = fwd_with_res(block_mx, x_mx)
        ct = jnp.ones_like(y)
        gm, gx = bwd_from_res(vjp_fn, ct)
        gm_r, gx_r = remat_vjp(block_mx, x_mx, ct)
        y_jit = jitted_fn(block_mx.w, x_mx)

    assert compile_calls[0] == 4  # fwd_with_res, bwd_from_res, remat_vjp, jit all compiled on MLX

    block_jax = TinyBlock(w=hpf_jax.to_jax(block_mx.w))
    x_jax = hpf_jax.to_jax(x_mx)
    y_ref, vjp_ref = jax.vjp(lambda mod, inp: mod(inp), block_jax, x_jax)
    gm_ref, gx_ref = vjp_ref(ct)
    np.testing.assert_allclose(np.asarray(y), np.asarray(y_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(gm.w), np.asarray(gm_ref.w), atol=1e-5)
    np.testing.assert_allclose(np.asarray(gx), np.asarray(gx_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(gm_r.w), np.asarray(gm_ref.w), atol=1e-5)
    np.testing.assert_allclose(np.asarray(gx_r), np.asarray(gx_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(y_jit), np.asarray(jnp.tanh(x_jax @ block_jax.w.T)), atol=1e-5)

    # .lower() accepts stage arrays directly without host materialization.
    assert fwd_with_res.lower(block_mx, x_mx).out_info[0].shape == (2, 8)
    assert jitted_fn.lower(block_mx.w, x_mx).out_info.shape == (2, 8)


def test_weighted_rigid_align_mask_implicit_ad_and_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(707)
    src = jnp.asarray(rng.standard_normal((2, 24, 3)).astype(np.float32) * 2.0)
    dst = jnp.asarray(rng.standard_normal((2, 24, 3)).astype(np.float32) * 2.0)
    weights = jnp.asarray(rng.uniform(0.2, 2.0, (2, 24)).astype(np.float32))
    mask = jnp.asarray((rng.random((2, 24)) > 0.2).astype(np.float32))

    # 4-arg mask matches weights * mask.
    out_masked = hpf_jax.weighted_rigid_align(src, dst, weights, mask, min_weight=1e-6, fallback=True)
    out_prod = hpf_jax.weighted_rigid_align(src, dst, weights * mask, min_weight=1e-6, fallback=True)
    np.testing.assert_allclose(np.asarray(out_masked), np.asarray(out_prod), atol=1e-6)

    # Implicit custom_jvp matches finite differences for both grad and jvp (both Jacobi and eigh paths).
    s0, d0, w0, m0 = src[0], dst[0], weights[0], mask[0]
    probe = jnp.asarray(rng.standard_normal(s0.shape).astype(np.float32))

    def loss(sa: jax.Array, da: jax.Array, *, stop_grad: bool = False) -> jax.Array:
        aligned = hpf_jax.weighted_rigid_align(
            sa, da, w0, m0, min_weight=1e-6, stop_alignment_gradient=stop_grad, precision=jax.lax.Precision.HIGHEST
        )
        return jnp.sum(aligned * probe)

    eps = 1e-3
    fd_src = (loss(s0 + eps * probe, d0) - loss(s0 - eps * probe, d0)) / (2 * eps)
    fd_dst = (loss(s0, d0 + eps * probe) - loss(s0, d0 - eps * probe)) / (2 * eps)

    for use_mlx in (True, False):
        if not use_mlx:
            monkeypatch.setattr(_runtime, "_mlx_backend", lambda: None)
        g_src, g_dst = jax.grad(loss, argnums=(0, 1))(s0, d0)
        np.testing.assert_allclose(float(jnp.sum(g_src * probe)), float(fd_src), atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(float(jnp.sum(g_dst * probe)), float(fd_dst), atol=2e-3, rtol=2e-3)
        _, tang = jax.jvp(lambda sa: loss(sa, d0), (s0,), (probe,))
        np.testing.assert_allclose(float(tang), float(fd_src), atol=2e-3, rtol=2e-3)

    # stop_alignment_gradient=True zeroes gradient w.r.t. dst.
    g_src_stop, g_dst_stop = jax.grad(lambda sa, da: loss(sa, da, stop_grad=True), argnums=(0, 1))(s0, d0)
    np.testing.assert_allclose(np.asarray(g_dst_stop), 0.0, atol=1e-7)
    assert float(jnp.linalg.norm(g_src_stop)) > 0.0

    # All-zero weights/mask with min_weight=0.0 must yield finite (non-NaN) gradients w.r.t. weights.
    g_w_zero = jax.grad(
        lambda wa: jnp.sum(hpf_jax.weighted_rigid_align(s0, d0, wa, min_weight=0.0, fallback=True))
    )(jnp.zeros_like(w0))
    assert np.all(np.isfinite(np.asarray(g_w_zero)))

    # Plugin dispatch fires outside AD and is bypassed inside AD.
    plugin_calls: list[Any] = []
    fake_backend = types.SimpleNamespace(
        weighted_rigid_align=lambda sa, da, wa, mask=None, **_kw: (plugin_calls.append(mask is not None) or sa)
    )
    monkeypatch.setattr(_runtime, "active_kernel_backend", lambda: fake_backend)
    hpf_jax.weighted_rigid_align(src, dst, weights, mask)
    assert plugin_calls == [True]
    jax.grad(lambda sa: jnp.sum(hpf_jax.weighted_rigid_align(sa, d0, w0, m0)))(s0)
    assert len(plugin_calls) == 1  # bypassed during AD


def test_biased_attention_general_masks_cudnn_and_prepare_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(708)
    q = jnp.asarray(rng.standard_normal((2, 7, 4, 16)).astype(np.float32), dtype=jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((2, 9, 4, 16)).astype(np.float32), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((2, 9, 4, 16)).astype(np.float32), dtype=jnp.bfloat16)
    bias = jnp.asarray(rng.standard_normal((1, 4, 7, 9)).astype(np.float32), dtype=jnp.bfloat16)

    # Default bias=None matches explicit zero bias.
    np.testing.assert_allclose(
        np.asarray(hpf_jax.biased_attention(q, k, v), np.float32),
        np.asarray(hpf_jax.biased_attention(q, k, v, jnp.zeros((1, 4, 7, 9), jnp.bfloat16)), np.float32),
        atol=1e-5,
    )

    # General 4D query-key mask including an all-False query row stays finite in forward + grad.
    mask4d = jnp.ones((2, 1, 7, 9), dtype=jnp.bool_).at[0, 0, 3, :].set(False)
    out4d, g_q = jax.value_and_grad(lambda qa: jnp.sum(hpf_jax.biased_attention(qa, k, v, None, mask4d)))(q)
    assert np.isfinite(float(out4d)) and np.all(np.isfinite(np.asarray(g_q, np.float32)))

    # prepare_attention_bias handles [..., K] auto-expansion and bool/numeric masks.
    tok_mask = jnp.array([[1, 1, 1, 0, 0, 0, 1, 1, 0]], dtype=jnp.float32)
    prep = hpf_jax.prepare_attention_bias(bias, tok_mask, neg_inf=-1e6)
    assert prep.dtype == jnp.bfloat16 and prep.shape == bias.shape
    np.testing.assert_allclose(np.asarray(prep[:, :, :, 3], np.float32), -1e6, rtol=1e-2)
    np.testing.assert_allclose(np.asarray(prep[:, :, :, 0], np.float32), np.asarray(bias[:, :, :, 0], np.float32))

    # XLA GPU cuDNN SDPA path: odd-length padding + broadcast-bias retry.
    monkeypatch.setattr(_runtime, "active_kernel_backend", lambda: None)
    monkeypatch.setattr(_runtime, "_mlx_backend", lambda: None)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    cudnn_calls: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []

    def fake_dpa(qa: jax.Array, ka: jax.Array, va: jax.Array, bias: jax.Array | None = None, **kw: Any) -> jax.Array:
        assert kw.get("implementation") == "cudnn"
        cudnn_calls.append((tuple(qa.shape), None if bias is None else tuple(bias.shape)))
        if bias is not None and bias.shape[0] == 1 and qa.shape[0] > 1:
            raise ValueError("simulated broadcast bias rejection")
        return jnp.zeros_like(qa)

    monkeypatch.setattr(jax.nn, "dot_product_attention", fake_dpa)
    out_cudnn = hpf_jax.biased_attention(q, k, v, bias)
    assert out_cudnn.shape == q.shape
    # First attempt used padded even (8, 10) with size-1 bias; retry expanded bias batch to 2.
    assert cudnn_calls == [((2, 8, 4, 16), (1, 4, 8, 10)), ((2, 8, 4, 16), (2, 4, 8, 10))]

    # Masked attention skips cuDNN (stays on reference with finite -1e9 masking).
    cudnn_calls.clear()
    out_masked = hpf_jax.biased_attention(q, k, v, None, mask4d)
    assert cudnn_calls == [] and np.all(np.isfinite(np.asarray(out_masked, np.float32)))

    # FP16 cuDNN bias cast clamps finite -1e6 sentinels instead of overflowing to -inf.
    captured_bias: list[jax.Array] = []

    def capture_dpa(qa: jax.Array, ka: jax.Array, va: jax.Array, bias: jax.Array | None = None, **kw: Any) -> jax.Array:
        assert bias is not None
        captured_bias.append(bias)
        return jnp.zeros_like(qa)

    monkeypatch.setattr(jax.nn, "dot_product_attention", capture_dpa)
    q16 = q[:, :6].astype(jnp.float16)
    k16 = k[:, :8].astype(jnp.float16)
    v16 = v[:, :8].astype(jnp.float16)
    b32 = jnp.full((2, 4, 6, 8), -1e6, dtype=jnp.float32)
    hpf_jax.biased_attention(q16, k16, v16, b32)
    assert len(captured_bias) == 1 and np.all(np.isfinite(np.asarray(captured_bias[0])))


@requires_mlx_metal
def test_windowed_pad_to_window_and_trimul_fp32_norms() -> None:
    rng = np.random.default_rng(709)
    n, wq, wk, h, d = 19, 8, 16, 2, 32
    nw = (n + wq - 1) // wq
    q = jnp.asarray(rng.standard_normal((2, n, h, d)).astype(np.float32), dtype=jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((2, n, h, d)).astype(np.float32), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((2, n, h, d)).astype(np.float32), dtype=jnp.bfloat16)
    gate = jnp.asarray(rng.standard_normal((2, n, h, d)).astype(np.float32), dtype=jnp.bfloat16)
    bias = jnp.asarray(rng.standard_normal((2, nw, h, wq, wk)).astype(np.float32), dtype=jnp.bfloat16)

    out_mlx = hpf_jax.jit(
        lambda qa, ka, va, ba, ga: hpf_jax.windowed_biased_attention(
            qa, ka, va, ba, window_queries=wq, window_keys=wk, gate=ga, pad_to_window=True
        )
    )(q, k, v, bias, gate)
    out_ref = hpf_jax.windowed_biased_attention(
        q, k, v, bias, window_queries=wq, window_keys=wk, gate=gate, pad_to_window=True, fallback=True
    )
    assert out_mlx.shape == q.shape
    np.testing.assert_allclose(np.asarray(out_mlx, np.float32), np.asarray(out_ref, np.float32), atol=3e-2, rtol=3e-2)

    # triangle_multiplicative_update accepts uncast fp32 norm weights/biases with bf16 x.
    c = 64
    x = jnp.asarray(rng.standard_normal((16, 16, c)).astype(np.float32), dtype=jnp.bfloat16)
    nw = jnp.asarray(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb = jnp.asarray(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    scale = c**-0.5
    wp_in = jnp.asarray((rng.standard_normal((2 * c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    wg_in = jnp.asarray((rng.standard_normal((2 * c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    wp_out = jnp.asarray((rng.standard_normal((c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    wg_out = jnp.asarray((rng.standard_normal((c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)

    tm_mlx = hpf_jax.jit(
        lambda z: hpf_jax.triangle_multiplicative_update(
            z,
            norm_in_weight=nw,
            norm_in_bias=nb,
            p_in_weight=wp_in,
            g_in_weight=wg_in,
            norm_out_weight=nw,
            norm_out_bias=nb,
            p_out_weight=wp_out,
            g_out_weight=wg_out,
        )
    )(x)
    tm_ref = hpf_jax.triangle_multiplicative_update(
        x,
        norm_in_weight=nw,
        norm_in_bias=nb,
        p_in_weight=wp_in,
        g_in_weight=wg_in,
        norm_out_weight=nw,
        norm_out_bias=nb,
        p_out_weight=wp_out,
        g_out_weight=wg_out,
        fallback=True,
    )
    np.testing.assert_allclose(np.asarray(tm_mlx, np.float32), np.asarray(tm_ref, np.float32), atol=5e-2, rtol=5e-2)

    # 3D (S, H, D) biased_attention dispatches to MLX Metal attention instead of falling back to reference.
    import highpairformer.mlx as hpf_mlx

    q3 = q[0]
    k3 = k[0]
    v3 = v[0]
    b3 = jnp.asarray(rng.standard_normal((h, n, n)).astype(np.float32), dtype=jnp.bfloat16)
    orig_attn = hpf_mlx.biased_attention
    mlx_attn_calls = [0]

    def counted_attn(*a: Any, **kw: Any) -> Any:
        mlx_attn_calls[0] += 1
        return orig_attn(*a, **kw)

    hpf_mlx.biased_attention = counted_attn  # ty: ignore[invalid-assignment]
    try:
        out3_mlx = hpf_jax.jit(lambda qa, ka, va, ba: hpf_jax.biased_attention(qa, ka, va, ba))(q3, k3, v3, b3)
    finally:
        hpf_mlx.biased_attention = orig_attn
    out3_ref = hpf_jax.biased_attention(q3, k3, v3, b3, fallback=True)
    assert mlx_attn_calls[0] == 1 and out3_mlx.shape == q3.shape
    np.testing.assert_allclose(np.asarray(out3_mlx, np.float32), np.asarray(out3_ref, np.float32), atol=3e-2, rtol=3e-2)


def test_promoted_folding_ops_and_plan_pair_block(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(710)

    # 1. outer_product_mean (unprojected, projected, bias_div_num, scale, add_to, chunked parity).
    s, n_i, n_j, c, c_out = 6, 11, 9, 4, 8
    a = jnp.asarray(rng.standard_normal((s, n_i, c)).astype(np.float32))
    b = jnp.asarray(rng.standard_normal((s, n_j, c)).astype(np.float32))
    denom = jnp.asarray(rng.uniform(1.0, 5.0, (n_i, n_j)).astype(np.float32))
    w_proj = jnp.asarray(rng.standard_normal((c_out, c * c)).astype(np.float32) * 0.2)
    b_proj = jnp.asarray(rng.standard_normal((c_out,)).astype(np.float32) * 0.1)
    add_to = jnp.asarray(rng.standard_normal((n_i, n_j, c_out)).astype(np.float32))
    scale = jnp.asarray(0.5, jnp.float32)

    raw_opm = hpf_jax.outer_product_mean(a, b, denom)
    expected_raw = jnp.einsum("sic,sjd->ijcd", a, b).reshape(n_i, n_j, c * c) / denom[..., None]
    np.testing.assert_allclose(np.asarray(raw_opm), np.asarray(expected_raw), atol=1e-5)

    for bdn in (False, True):
        full = hpf_jax.outer_product_mean(
            a, b, denom, w_proj, b_proj, bias_div_num=bdn, add_to=add_to, scale=scale, chunk_size=0
        )
        chunked = hpf_jax.outer_product_mean(
            a, b, denom, w_proj, b_proj, bias_div_num=bdn, add_to=add_to, scale=scale, chunk_size=4
        )
        np.testing.assert_allclose(np.asarray(chunked), np.asarray(full), atol=1e-5)
    cj_opm = jax.make_jaxpr(
        lambda a_, b_, d_, w_, z_: hpf_jax.outer_product_mean(a_, b_, d_, w_, add_to=z_, chunk_size=4, fallback=True)
    )(a, b, denom, w_proj, add_to)
    prims_in_scan = {
        e.primitive.name
        for eq in cj_opm.jaxpr.eqns
        if eq.primitive.name == "scan"
        for e in eq.params["jaxpr"].jaxpr.eqns
    }
    assert "dynamic_update_slice" in prims_in_scan

    # 2. pair_weighted_averaging (unpacked, flat/4D gate, batched, packed vg).
    v = jnp.asarray(rng.standard_normal((2, 5, 7, 4, 8)).astype(np.float32))
    w = jnp.asarray(rng.uniform(0.0, 1.0, (2, 4, 7, 7)).astype(np.float32))
    g_4d = jnp.asarray(rng.standard_normal((2, 5, 7, 4, 8)).astype(np.float32))
    g_flat = g_4d.reshape(2, 5, 7, 32)
    vg_packed = jnp.stack([v, g_4d], axis=-3)

    pwa_flat = hpf_jax.pair_weighted_averaging(v, w, g_flat)
    pwa_4d = hpf_jax.pair_weighted_averaging(v, w, g_4d)
    pwa_packed = hpf_jax.pair_weighted_averaging(vg_packed, w)
    pwa_ungated = hpf_jax.pair_weighted_averaging(v, w)
    assert pwa_flat.shape == (2, 5, 7, 32)
    np.testing.assert_allclose(np.asarray(pwa_4d), np.asarray(pwa_flat), atol=1e-6)
    np.testing.assert_allclose(np.asarray(pwa_packed), np.asarray(pwa_flat), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(pwa_ungated) * np.asarray(jax.nn.sigmoid(g_flat)), np.asarray(pwa_flat), atol=1e-5
    )

    # 3. pair_bias_projection (heads_first, norm_bias=None, out_dtype, chunked parity).
    z = jnp.asarray(rng.standard_normal((10, 10, 16)).astype(np.float32))
    nw = jnp.asarray(rng.uniform(0.5, 1.5, (16,)).astype(np.float32))
    nb = jnp.asarray(rng.standard_normal((16,)).astype(np.float32) * 0.1)
    wl = jnp.asarray(rng.standard_normal((4, 16)).astype(np.float32) * 0.2)
    pb_full = hpf_jax.pair_bias_projection(z, nw, nb, wl, out_dtype=jnp.bfloat16, heads_first=True, row_chunk=0)
    pb_chunk = hpf_jax.pair_bias_projection(z, nw, nb, wl, out_dtype=jnp.bfloat16, heads_first=True, row_chunk=3)
    pb_last = hpf_jax.pair_bias_projection(z, nw, None, wl, heads_first=False, row_chunk=0)
    assert pb_full.shape == (4, 10, 10) and pb_full.dtype == jnp.bfloat16
    assert pb_last.shape == (10, 10, 4)
    np.testing.assert_allclose(np.asarray(pb_chunk, np.float32), np.asarray(pb_full, np.float32), atol=1e-5)

    # 4. token_atom_mean.
    q_atoms = jnp.asarray(rng.standard_normal((2, 15, 6)).astype(np.float32))
    idx = jnp.asarray(rng.integers(0, 15, (5, 4), dtype=np.int32))
    amask = jnp.asarray((rng.random((5, 4)) > 0.3).astype(np.float32))
    tam = hpf_jax.token_atom_mean(q_atoms, idx, amask)
    assert tam.shape == (2, 5, 6)
    ref_tam = jnp.sum(jnp.take(q_atoms, idx, axis=-2) * amask[..., None], axis=-2) / (amask.sum(-1)[:, None] + 1e-6)
    np.testing.assert_allclose(np.asarray(tam), np.asarray(ref_tam), atol=1e-5)

    # 5. Weight structs PyTree round-trip and plan_pair_block plugin dispatch.
    arr = jnp.zeros((4, 4), jnp.float32)
    tm_w = hpf_jax.TriMulWeights(
        wp_in=arr, wg_in=arr, wo=arr, wg_out=arr, nw_in=arr, nb_in=arr, nw_out=arr, nb_out=arr
    )
    leaves, treedef = jax.tree.flatten(tm_w)
    assert len(leaves) == 8 and jax.tree.unflatten(treedef, leaves).bp_in is None
    assert len(jax.tree.leaves(hpf_jax.TriAttnWeights(arr, arr, arr, arr, arr, arr, arr, arr))) == 8
    assert len(jax.tree.leaves(hpf_jax.SwiGluWeights(arr, arr, arr, arr, arr))) == 5

    assert hpf_jax.plan_pair_block(z) is None
    fake_plan = object()
    monkeypatch.setattr(
        _runtime,
        "active_kernel_backend",
        lambda: types.SimpleNamespace(
            plan_pair_block=lambda *_a, **_kw: fake_plan, supports_biased_attention=lambda *_: True
        ),
    )
    assert hpf_jax.plan_pair_block(z, n_heads=4, trimul_bias=True, triattn_bias=True) is fake_plan
    assert hpf_jax.supports_biased_attention(jnp.bfloat16, 32) is True
    with jax.default_matmul_precision("highest"):
        assert hpf_jax.plan_pair_block(z) is None
        assert hpf_jax.supports_biased_attention(jnp.bfloat16, 32) is False


@requires_stage_backend
@pytest.mark.parametrize(
    "fn",
    [
        lambda x, i, u: x[:, i],
        lambda x, i, u: x[i, i],
        lambda x, i, u: jax.grad(lambda x: jnp.sum(x[:, i] ** 2))(x),
        lambda x, i, u: x.at[:, i].add(u),
        lambda x, i, u: x.at[:, i].set(u, mode="drop"),
        lambda x, i, u: jax.vmap(lambda x, u: x.at[i].multiply(u))(x, u),
        lambda x, i, u: jax.lax.scatter_add(
            x, i[:4, None], u[:, :2, :2], jax.lax.ScatterDimensionNumbers((1, 2), (0,), (1,)), mode="drop"
        ),
    ],
)
def test_out_of_range_indices_match_jax(fn) -> None:
    x, u = jax.random.normal(jax.random.key(0), (2, 4, 7, 3))
    i = jnp.array([0, 5, 7, 12, -1, -9, -20])
    np.testing.assert_allclose(hpf_jax.jit(fn)(x, i, u), jax.jit(fn)(x, i, u), rtol=1e-6)


@requires_stage_backend
def test_round_away_gather_fill_scatter_clip_and_bitwise_reduces_parity() -> None:
    # 1. lax.round honors AWAY_FROM_ZERO and TO_NEAREST_EVEN across f32/f16/bf16 (incl. -0.0, nan, inf).
    raw_vals = [
        -3.5, -2.5, -1.5, -0.5, -0.49999997, -0.1, -0.0, 0.0, 0.1, 0.49999997, 0.5, 1.5, 2.5, 3.5,
        np.nan, np.inf, -np.inf,
    ]  # fmt: skip
    for dt in (jnp.float32, jnp.float16, jnp.bfloat16):
        xs = jnp.array(raw_vals, dtype=dt)
        for rm in (jax.lax.RoundingMethod.AWAY_FROM_ZERO, jax.lax.RoundingMethod.TO_NEAREST_EVEN):
            fn_r = lambda a, r=rm: jax.lax.round(a, r)  # noqa: E731
            got = hpf_jax.jit(fn_r)(xs)
            ref = jax.jit(fn_r)(xs)
            assert got.dtype == dt
            g_np, r_np = np.asarray(got, np.float32), np.asarray(ref, np.float32)
            np.testing.assert_array_equal(g_np, r_np)
            finite = ~np.isnan(r_np)
            np.testing.assert_array_equal(np.signbit(g_np[finite]), np.signbit(r_np[finite]))

    # 2. Bitwise reduce_and / reduce_or / reduce_xor across bool, signed/unsigned ints, and empty axes.
    for red_fn in (jax.lax.reduce_and, jax.lax.reduce_or, jax.lax.reduce_xor):
        for dt in (jnp.bool_, jnp.int32, jnp.uint8, jnp.int8):
            if dt == jnp.bool_:
                arr = jnp.array([[True, False, True], [True, True, True], [False, False, False]])
            else:
                arr = jnp.array([[3, 6, 5], [7, 7, 3], [0, 0, 0]], dtype=dt)
            fn_red = lambda x, f=red_fn: (f(x, (1,)), f(x[:, :0], (1,)))  # noqa: E731
            g1, g0 = hpf_jax.jit(fn_red)(arr)
            r1, r0 = jax.jit(fn_red)(arr)
            assert g1.dtype == arr.dtype and g0.dtype == arr.dtype
            np.testing.assert_array_equal(np.asarray(g1), np.asarray(r1))
            np.testing.assert_array_equal(np.asarray(g0), np.asarray(r0))

    # 3. 2-arg gather(mode=FILL_OR_DROP) across dtypes, custom fill_value, 2D indices, and empty slice.
    dnums_1d = jax.lax.GatherDimensionNumbers(offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,))
    idx_1d = jnp.array([[-5], [-1], [0], [2], [3], [99]], dtype=jnp.int32)
    for dt in (jnp.float32, jnp.bfloat16, jnp.int32, jnp.uint32, jnp.bool_):
        x = (jnp.arange(6).reshape(3, 2) % 2 == 0) if dt == jnp.bool_ else jnp.arange(1, 7, dtype=dt).reshape(3, 2)
        g_fn = lambda a, i: jax.lax.gather(a, i, dnums_1d, (1, 2), mode=jax.lax.GatherScatterMode.FILL_OR_DROP)  # noqa: E731
        got = hpf_jax.jit(g_fn)(x, idx_1d)
        ref = jax.jit(g_fn)(x, idx_1d)
        assert got.dtype == dt
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(ref, np.float32))

    x2 = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    dnums_2d = jax.lax.GatherDimensionNumbers(offset_dims=(), collapsed_slice_dims=(0, 1), start_index_map=(0, 1))
    idx_2d = jnp.array([[-1, 0], [1, 2], [2, 4], [3, 1]], dtype=jnp.int32)
    fn_2d = lambda a, i: jax.lax.gather(  # noqa: E731
        a, i, dnums_2d, (1, 1), mode=jax.lax.GatherScatterMode.FILL_OR_DROP, fill_value=-9.0
    )
    np.testing.assert_array_equal(np.asarray(hpf_jax.jit(fn_2d)(x2, idx_2d)), np.asarray(jax.jit(fn_2d)(x2, idx_2d)))

    dnums_emp = jax.lax.GatherDimensionNumbers(offset_dims=(1, 2), collapsed_slice_dims=(), start_index_map=(0,))
    fn_emp = lambda a, i: jax.lax.gather(  # noqa: E731
        a[:0], i, dnums_emp, (0, 4), mode=jax.lax.GatherScatterMode.FILL_OR_DROP, fill_value=-3.0
    )
    assert hpf_jax.jit(fn_emp)(x2, idx_1d).shape == (6, 0, 4)

    # 4. scatter(mode="clip") parity (unique clipped indices for set, duplicate OOB indices for add).
    xa, ua = jax.random.normal(jax.random.key(1), (2, 4, 7, 3))
    i_uniq = jnp.array([-9, 2, 12], dtype=jnp.int32)
    np.testing.assert_allclose(
        np.asarray(hpf_jax.jit(lambda a, i, u: a.at[:, i].set(u, mode="clip"))(xa, i_uniq, ua[:, :3, :])),
        np.asarray(jax.jit(lambda a, i, u: a.at[:, i].set(u, mode="clip"))(xa, i_uniq, ua[:, :3, :])),
        rtol=1e-5,
        atol=1e-5,
    )
    i_dup = jnp.array([0, 5, 7, 12, -1, -9, -20], dtype=jnp.int32)
    for fn_s in (
        lambda a, i, u: a.at[:, i].add(u, mode="clip"),
        lambda a, i, u: a.at[i, i].add(u[0], mode="clip"),
    ):
        np.testing.assert_allclose(
            np.asarray(hpf_jax.jit(fn_s)(xa, i_dup, ua)),
            np.asarray(jax.jit(fn_s)(xa, i_dup, ua)),
            rtol=1e-5,
            atol=1e-5,
        )


@requires_mlx_metal
def test_dropped_updates_do_not_write_into_other_arrays() -> None:
    import mlx.core as mx

    drop = hpf_jax.jit(lambda x, i: x.at[i].set(7.0, mode="drop"))
    for _ in range(20):
        others = [mx.zeros((4, 8)) + 0.0 for _ in range(64)]
        mx.eval(others)
        others = others[::2]
        jax.block_until_ready(drop(jnp.zeros((4, 8)), jnp.arange(4, 68)))
        assert not any(mx.any(x).item() for x in others)


@requires_mlx_metal
def test_mlx_gather_clip_oob_and_bitwise_reduces() -> None:
    # 1. GatherScatterMode.CLIP clamps negative and high OOB indices on both fast and general paths.
    x = jnp.arange(15, dtype=jnp.float32).reshape(5, 3)
    oob = jnp.array([-999999, 0, 2, 999999], dtype=jnp.int32)
    dnums_1d = jax.lax.GatherDimensionNumbers(offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,))
    got_1d = hpf_jax.jit(
        lambda a, i: jax.lax.gather(a, i[:, None], dnums_1d, (1, 3), mode=jax.lax.GatherScatterMode.CLIP)
    )(x, oob)
    ref_1d = jax.lax.gather(x, oob[:, None], dnums_1d, (1, 3), mode=jax.lax.GatherScatterMode.CLIP)
    np.testing.assert_allclose(np.asarray(got_1d), np.asarray(ref_1d))

    # Multi-axis CLIP gather.
    oob2 = jnp.array([[-999, -999], [2, 1], [999, 999]], dtype=jnp.int32)
    dnums_2d = jax.lax.GatherDimensionNumbers(offset_dims=(), collapsed_slice_dims=(0, 1), start_index_map=(0, 1))
    got_2d = hpf_jax.jit(
        lambda a, i: jax.lax.gather(a, i, dnums_2d, (1, 1), mode=jax.lax.GatherScatterMode.CLIP)
    )(x, oob2)
    ref_2d = jax.lax.gather(x, oob2, dnums_2d, (1, 1), mode=jax.lax.GatherScatterMode.CLIP)
    np.testing.assert_allclose(np.asarray(got_2d), np.asarray(ref_2d))

    # Scatter CLIP clamps OOB indices to [0, dim - 1].
    sdnums = jax.lax.ScatterDimensionNumbers(
        update_window_dims=(1,), inserted_window_dims=(0,), scatter_dims_to_operand_dims=(0,)
    )
    upd = jnp.ones((4, 3), dtype=jnp.float32) * 2.0
    got_sc = hpf_jax.jit(
        lambda a, i, u: jax.lax.scatter_add(a, i[:, None], u, sdnums, mode=jax.lax.GatherScatterMode.CLIP)
    )(x, oob, upd)
    ref_sc = jax.lax.scatter_add(x, oob[:, None], upd, sdnums, mode=jax.lax.GatherScatterMode.CLIP)
    np.testing.assert_allclose(np.asarray(got_sc), np.asarray(ref_sc))

    # Vmapped + differentiated chunked outer_product_mean(..., add_to=...) lowers to windowed scatter.
    rng = np.random.default_rng(712)
    a_b = jnp.asarray(rng.standard_normal((2, 6, 9, 4)).astype(np.float32))
    b_b = jnp.asarray(rng.standard_normal((2, 6, 9, 4)).astype(np.float32))
    d_b = jnp.asarray(rng.uniform(1.0, 3.0, (2, 9, 9)).astype(np.float32))
    w_p = jnp.asarray(rng.standard_normal((8, 16)).astype(np.float32) * 0.2)
    p_b = jnp.asarray(rng.standard_normal((2, 9, 9, 8)).astype(np.float32))
    opm_loss = lambda aa, bb, dd, ww, pp: jnp.sum(  # noqa: E731
        hpf_jax.outer_product_mean(aa, bb, dd, proj_weight=ww, add_to=pp, chunk_size=4) ** 2
    )
    vm_grad = jax.vmap(jax.grad(opm_loss, argnums=(0, 4)), in_axes=(0, 0, 0, None, 0))
    ga_m, gp_m = hpf_jax.jit(vm_grad)(a_b, b_b, d_b, w_p, p_b)
    ga_r, gp_r = vm_grad(a_b, b_b, d_b, w_p, p_b)
    np.testing.assert_allclose(np.asarray(ga_m), np.asarray(ga_r), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(gp_m), np.asarray(gp_r), atol=1e-4, rtol=1e-4)

    # 2. Bitwise reduce_and / reduce_or / reduce_xor preserve signed/unsigned integer dtypes and bool.
    for dt in (jnp.int32, jnp.uint32):
        vals = jnp.array([[0b1110, 0b1011, 0b1111], [0b0101, 0b0011, 0b0111]], dtype=dt)
        for fn in (
            lambda a: jax.lax.reduce_and(a, axes=(1,)),
            lambda a: jax.lax.reduce_or(a, axes=(1,)),
            lambda a: jax.lax.reduce_xor(a, axes=(1,)),
            lambda a: jax.lax.reduce_xor(a, axes=(0, 1)),
        ):
            got = hpf_jax.jit(fn)(vals)
            ref = fn(vals)
            assert got.dtype == ref.dtype
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    bvals = jnp.array([[True, False, True], [True, True, True]], dtype=jnp.bool_)
    for fn in (
        lambda a: jax.lax.reduce_and(a, axes=(1,)),
        lambda a: jax.lax.reduce_or(a, axes=(1,)),
        lambda a: jax.lax.reduce_xor(a, axes=(1,)),
    ):
        got = hpf_jax.jit(fn)(bvals)
        ref = fn(bvals)
        assert got.dtype == jnp.bool_
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


@requires_mlx_metal
def test_mlx_folding_ops_dispatch_and_grad(monkeypatch: pytest.MonkeyPatch) -> None:
    from highpairformer.mlx import folding_ops

    opm_calls = _count_calls(monkeypatch, folding_ops, "outer_product_mean")
    tam_calls = _count_calls(monkeypatch, folding_ops, "token_atom_mean")

    rng = np.random.default_rng(923)
    f16 = lambda sh, s=0.3: jnp.asarray((rng.standard_normal(sh) * s).astype(np.float32), jnp.bfloat16)  # noqa: E731
    f32 = lambda sh, s=0.3: jnp.asarray((rng.standard_normal(sh) * s).astype(np.float32), jnp.float32)  # noqa: E731

    # 1. outer_product_mean (with bias, scale, add_to, chunk_size) + vmap fallback guard
    a, b = f16((12, 16, 16)), f16((12, 16, 16))
    denom = jnp.asarray(rng.uniform(1.0, 4.0, (16, 16)).astype(np.float32))
    wp, bp, z0 = f16((64, 256)), f32((64,)), f16((16, 16, 64))
    got_opm = hpf_jax.jit(
        lambda aa, ba, da, w, bi, z: hpf_jax.outer_product_mean(
            aa, ba, da, proj_weight=w, proj_bias=bi, bias_div_num=True, add_to=z, scale=jnp.float32(0.5), chunk_size=6
        )
    )(a, b, denom, wp, bp, z0)
    ref_opm = hpf_jax.outer_product_mean(
        a,
        b,
        denom,
        proj_weight=wp,
        proj_bias=bp,
        bias_div_num=True,
        add_to=z0,
        scale=jnp.float32(0.5),
        chunk_size=6,
        fallback=True,
    )
    assert opm_calls[0] == 1
    np.testing.assert_allclose(np.asarray(got_opm, np.float32), np.asarray(ref_opm, np.float32), atol=4e-2, rtol=4e-2)

    # Vmapped 4D outer_product_mean unbatches via custom_vmap and still dispatches the fused Metal kernel cleanly.
    a_v, b_v, d_v = f32((2, 6, 8, 4)), f32((2, 6, 8, 4)), jnp.ones((2, 8, 8), jnp.float32)
    wp_v = f32((8, 16))
    got_opm_v = hpf_jax.jit(
        lambda aa, ba, da, w: jax.vmap(lambda ai, bi, di: hpf_jax.outer_product_mean(ai, bi, di, proj_weight=w))(
            aa, ba, da
        )
    )(a_v, b_v, d_v, wp_v)
    ref_opm_v = jax.vmap(lambda ai, bi, di: hpf_jax.outer_product_mean(ai, bi, di, proj_weight=wp_v, fallback=True))(
        a_v, b_v, d_v
    )
    assert opm_calls[0] >= 2
    np.testing.assert_allclose(np.asarray(got_opm_v), np.asarray(ref_opm_v), atol=1e-4, rtol=1e-4)

    # 2. token_atom_mean + grad guard (purely linear -> tests AD transpose safety)
    qm = f32((2, 32, 64))
    idxm = jnp.asarray(rng.integers(0, 32, size=(10, 8), dtype=np.int32))
    mskm = jnp.asarray((rng.random((10, 8)) > 0.25).astype(np.float32))
    got_tam = hpf_jax.jit(lambda q, i, m: hpf_jax.token_atom_mean(q, i, m, eps=1e-6))(qm, idxm, mskm)
    ref_tam = hpf_jax.token_atom_mean(qm, idxm, mskm, eps=1e-6, fallback=True)
    assert tam_calls[0] == 1
    np.testing.assert_allclose(np.asarray(got_tam), np.asarray(ref_tam), atol=1e-5, rtol=1e-5)

    g_tam = hpf_jax.jit(jax.grad(lambda q: jnp.sum(hpf_jax.token_atom_mean(q, idxm, mskm) ** 2)))(qm)
    g_tam_ref = jax.grad(lambda q: jnp.sum(hpf_jax.token_atom_mean(q, idxm, mskm, fallback=True) ** 2))(qm)
    np.testing.assert_allclose(np.asarray(g_tam), np.asarray(g_tam_ref), atol=1e-4, rtol=1e-4)

    # 3. Windowed biased attention Metal backward (plain + vmap with unbatched bias/q_bias/gate)
    from highpairformer.mlx import window_attention

    win_fwd_calls = _count_calls(monkeypatch, window_attention, "windowed_biased_attention_with_lse")
    win_bwd_calls = _count_calls(monkeypatch, window_attention, "windowed_biased_attention_backward")
    qw, kw, vw = f32((2, 64, 4, 32)), f32((2, 64, 4, 32)), f32((2, 64, 4, 32))
    bw = f32((2, 4, 32, 128), 0.2)
    mw = jnp.arange(64) < 50
    qbw = f32((4, 32), 0.2)
    gw = f32((2, 64, 4, 32))

    def _wloss(qa, ka, va, ba, qba, ga, *, fb: bool | None = None):
        y = hpf_jax.windowed_biased_attention(
            qa, ka, va, ba, mw, window_queries=32, window_keys=128, q_bias=qba, gate=ga, fallback=fb
        )
        return jnp.sum(y**2)

    val_m, grads_m = hpf_jax.jit(jax.value_and_grad(_wloss, argnums=(0, 1, 2, 3, 4, 5)))(qw, kw, vw, bw, qbw, gw)
    val_r, grads_r = jax.value_and_grad(lambda *xs: _wloss(*xs, fb=True), argnums=(0, 1, 2, 3, 4, 5))(
        qw, kw, vw, bw, qbw, gw
    )
    assert win_fwd_calls[0] == 1 and win_bwd_calls[0] == 1
    np.testing.assert_allclose(float(val_m), float(val_r), atol=2e-4, rtol=2e-4)
    for gm, gr in zip(grads_m, grads_r, strict=True):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=2e-4, rtol=2e-4)

    # Vmapped value_and_grad with unbatched bias, q_bias, and gate preserves vmapped gradient shapes.
    vm_vg = jax.vmap(
        jax.value_and_grad(_wloss, argnums=(0, 1, 2, 3, 4, 5)), in_axes=(0, 0, 0, None, None, None)
    )
    vm_vg_r = jax.vmap(
        jax.value_and_grad(lambda *xs: _wloss(*xs, fb=True), argnums=(0, 1, 2, 3, 4, 5)),
        in_axes=(0, 0, 0, None, None, None),
    )
    vv_m, vg_m = hpf_jax.jit(vm_vg)(qw, kw, vw, bw, qbw, gw[0])
    vv_r, vg_r = vm_vg_r(qw, kw, vw, bw, qbw, gw[0])
    assert win_fwd_calls[0] == 2 and win_bwd_calls[0] == 2
    np.testing.assert_allclose(np.asarray(vv_m), np.asarray(vv_r), atol=2e-4, rtol=2e-4)
    for gm, gr in zip(vg_m, vg_r, strict=True):
        assert gm.shape == gr.shape
        np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), atol=2e-4, rtol=2e-4)


@requires_mlx_metal
def test_mlx_fusion_boundary_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from highpairformer.mlx import folding_ops

    counts = {
        name: _count_calls(monkeypatch, folding_ops, name)
        for name in (
            "dt_pre_attn",
            "dt_post_attn_ffn",
            "rmsnorm_rope_3d_qkvg",
            "swa_atom_pre",
            "swa_atom_post",
            "indexed_atom_pre",
            "indexed_atom_post",
            "indexed_token_pre",
            "indexed_token_post",
            "indexed_readout",
        )
    }

    rng = np.random.default_rng(929)
    bf = lambda sh, s=0.3: jnp.asarray((rng.standard_normal(sh) * s).astype(np.float32), jnp.bfloat16)  # noqa: E731
    f32 = lambda sh, s=0.3: jnp.asarray((rng.standard_normal(sh) * s).astype(np.float32), jnp.float32)  # noqa: E731

    def _ln(x, eps=1e-5):
        xf = x.astype(jnp.float32)
        m = jnp.mean(xf, axis=-1, keepdims=True)
        d = xf - m
        return d * jax.lax.rsqrt(jnp.mean(d * d, axis=-1, keepdims=True) + eps)

    def _rms(x, eps=1.1920928955078125e-7):
        xf = x.astype(jnp.float32)
        return xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)

    def _chk(got, ref, tol=4e-2):
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
            np.testing.assert_allclose(np.asarray(g, np.float32), np.asarray(r, np.float32), atol=tol, rtol=tol)

    # 1. hpf_dt_pre_attn & hpf_dt_post_attn_ffn_0
    @functools.partial(jax.jit, inline=False)
    def hpf_dt_pre_attn(a, sc, sh_, w, qb):
        ad = (_ln(a) * jax.nn.sigmoid(sc.astype(jnp.float32)) + sh_.astype(jnp.float32)).astype(w.dtype)
        p = (ad @ w.T).reshape(*a.shape[:-1], 4, a.shape[-1])
        g = jax.nn.sigmoid(p[..., 3, :].astype(jnp.float32)).astype(w.dtype)
        return p[..., 0, :] + qb, p[..., 1, :], p[..., 2, :], g

    @functools.partial(jax.jit, inline=False)
    def hpf_dt_post_attn_ffn_0(attn, g, a, g1, sc2, sh2, g2, wo, wup, wdn):
        mid = a.astype(jnp.float32) + jax.nn.sigmoid(g1.astype(jnp.float32)) * (
            ((attn * g).astype(wo.dtype) @ wo.T).astype(jnp.float32)
        )
        ad2 = (_ln(mid) * jax.nn.sigmoid(sc2.astype(jnp.float32)) + sh2.astype(jnp.float32)).astype(wup.dtype)
        u1, u2 = jnp.split(ad2 @ wup.T, 2, axis=-1)
        ffn = (jax.nn.silu(u1.astype(jnp.float32)) * u2.astype(jnp.float32)).astype(wdn.dtype) @ wdn.T
        return (mid + jax.nn.sigmoid(g2.astype(jnp.float32)) * ffn.astype(jnp.float32)).astype(a.dtype)

    s, n, c, h = 2, 16, 128, 256
    a, sc, sh_ = bf((s, n, c)), bf((1, n, c)), bf((1, n, c))
    w_qkvg, qb = bf((4 * c, c)), bf((c,))
    _chk(hpf_jax.jit(hpf_dt_pre_attn)(a, sc, sh_, w_qkvg, qb), hpf_dt_pre_attn(a, sc, sh_, w_qkvg, qb))
    assert counts["dt_pre_attn"][0] == 1

    # Respects explicit matmul precision guard (does not dispatch fused Metal)
    with jax.default_matmul_precision("highest"):
        hpf_jax.jit(hpf_dt_pre_attn)(a, sc, sh_, w_qkvg, qb)
    assert counts["dt_pre_attn"][0] == 1

    # AD falls back safely without crashing
    def _dt_loss(aa):
        return jnp.sum(hpf_dt_pre_attn(aa, sc, sh_, w_qkvg, qb)[0].astype(jnp.float32) ** 2)

    g_dt = hpf_jax.jit(jax.grad(_dt_loss))(a.astype(jnp.float32))
    g_dt_ref = jax.grad(_dt_loss)(a.astype(jnp.float32))
    np.testing.assert_allclose(np.asarray(g_dt), np.asarray(g_dt_ref), atol=5e-2, rtol=5e-2)

    dt_post_args = (
        bf((s, n, c)),
        bf((s, n, c)),
        a,
        bf((1, n, c)),
        sc,
        sh_,
        bf((1, n, c)),
        bf((c, c), 0.1),
        bf((2 * h, c), 0.1),
        bf((c, h), 0.1),
    )
    _chk(hpf_jax.jit(hpf_dt_post_attn_ffn_0)(*dt_post_args), hpf_dt_post_attn_ffn_0(*dt_post_args))
    assert counts["dt_post_attn_ffn"][0] == 1

    # 2. hpf_rmsnorm_rope_3d_qkvg, hpf_swa_atom_{pre,post}
    na = 32
    cos_r, sin_r = f32((na, 16), 0.7), f32((na, 16), 0.7)

    def _rope(x):
        xf = _rms(x).astype(x.dtype).astype(jnp.float32)
        x1, x2 = xf[..., :16], xf[..., 16:]
        c_, s_ = cos_r[None, :, None, :], sin_r[None, :, None, :]
        return jnp.concatenate([x1 * c_ - x2 * s_, x2 * c_ + x1 * s_], axis=-1).astype(x.dtype)

    @functools.partial(jax.jit, inline=False)
    def hpf_rmsnorm_rope_3d_qkvg(qkvg, cr, sr):
        return _rope(qkvg[..., 0, :, :]), _rope(qkvg[..., 1, :, :]), qkvg[..., 2, :, :], qkvg[..., 3, :, :]

    qkvg = bf((s, na, 4, 4, 32))
    _chk(hpf_jax.jit(hpf_rmsnorm_rope_3d_qkvg)(qkvg, cos_r, sin_r), hpf_rmsnorm_rope_3d_qkvg(qkvg, cos_r, sin_r))
    assert counts["rmsnorm_rope_3d_qkvg"][0] == 1

    @functools.partial(jax.jit, inline=False)
    def hpf_swa_atom_pre(aa, mod, w, cr, sr):
        sh0, sc0 = mod[..., :128].astype(jnp.float32), mod[..., 128:256].astype(jnp.float32)
        ad = (_rms(aa) * (1.0 + sc0) + sh0).astype(w.dtype)
        p = (ad @ w.T).reshape(*aa.shape[:-1], 4, 4, 32)
        return _rope(p[..., 0, :, :]), _rope(p[..., 1, :, :]), p[..., 2, :, :], p[..., 3, :, :]

    @functools.partial(jax.jit, inline=False)
    def hpf_swa_atom_post(attn, aa, mod, msk, wo, wup, wdn):
        af = jnp.where(msk[None, :, None] != 0, attn.reshape(*aa.shape), 0.0)
        mid = aa.astype(jnp.float32) + mod[..., 256:384].astype(jnp.float32) * (af @ wo.T).astype(jnp.float32)
        sh2, sc2 = mod[..., 384:512].astype(jnp.float32), mod[..., 512:640].astype(jnp.float32)
        ad2 = (_rms(mid) * (1.0 + sc2) + sh2).astype(wup.dtype)
        u1, u2 = jnp.split(ad2 @ wup.T, 2, axis=-1)
        ffn = (jax.nn.silu(u1.astype(jnp.float32)) * u2.astype(jnp.float32)).astype(wdn.dtype) @ wdn.T
        return (mid + mod[..., 640:768].astype(jnp.float32) * ffn.astype(jnp.float32)).astype(aa.dtype)

    a_swa, mod_swa, w_swa = bf((s, na, 128)), bf((1, na, 768)), bf((512, 128))
    msk_swa = jnp.asarray((rng.random((na,)) > 0.2).astype(np.float32))
    _chk(
        hpf_jax.jit(hpf_swa_atom_pre)(a_swa, mod_swa, w_swa, cos_r, sin_r),
        hpf_swa_atom_pre(a_swa, mod_swa, w_swa, cos_r, sin_r),
    )
    swa_post_args = (
        bf((s, na, 4, 32)),
        a_swa,
        mod_swa,
        msk_swa,
        bf((128, 128), 0.1),
        bf((512, 128), 0.1),
        bf((128, 256), 0.1),
    )
    _chk(hpf_jax.jit(hpf_swa_atom_post)(*swa_post_args), hpf_swa_atom_post(*swa_post_args))
    assert counts["swa_atom_pre"][0] == 1 and counts["swa_atom_post"][0] == 1

    # 3. BioEmu-2 indexed boundaries (atom pre/post, token pre/post, readout)
    nt = 8
    ids = jnp.asarray(rng.integers(0, nt, size=(na,), dtype=np.int32))
    mod_tok = bf((s, nt, 768))
    lns = jnp.float32(1.0)

    @functools.partial(jax.jit, inline=False)
    def hpf_indexed_atom_pre(aa, mt, id_, w, ln_s):
        mg = mt[:, id_, :].astype(jnp.float32)
        ad = ((_ln(aa) * (1.0 + mg[..., :128]) + mg[..., 128:256]) * ln_s).astype(w.dtype)
        p = (ad @ w.T).reshape(*aa.shape[:-1], 4, 4, 32)
        return p[..., 0, :, :], p[..., 1, :, :], p[..., 2, :, :], p[..., 3, :, :]

    @functools.partial(jax.jit, inline=False)
    def hpf_indexed_atom_post(attn, aa, mt, id_, wo, wup, wdn, ln_s):
        mg = mt[:, id_, :].astype(jnp.float32)
        mid = aa.astype(jnp.float32) + mg[..., 256:384] * (attn.reshape(*aa.shape) @ wo.T).astype(jnp.float32)
        ad2 = ((_ln(mid) * (1.0 + mg[..., 384:512]) + mg[..., 512:640]) * ln_s).astype(wup.dtype)
        u1, u2 = jnp.split(ad2 @ wup.T, 2, axis=-1)
        ffn = (jax.nn.silu(u1.astype(jnp.float32)) * u2.astype(jnp.float32)).astype(wdn.dtype) @ wdn.T
        return (mid + mg[..., 640:768] * ffn.astype(jnp.float32)).astype(aa.dtype)

    @functools.partial(jax.jit, inline=False)
    def hpf_indexed_token_pre(aa, mt, msk, w, qb_, ln_s):
        m0, m1 = mt[..., :768].astype(jnp.float32), mt[..., 768:1536].astype(jnp.float32)
        ad = ((_ln(aa) * (1.0 + m0) + m1) * ln_s).astype(w.dtype)
        p = (ad @ w.T).reshape(*aa.shape[:-1], 4, 768)
        m3 = msk[None, :, None] != 0
        k_ = jnp.where(m3, p[..., 1, :], 0.0)
        v_ = jnp.where(m3, p[..., 2, :], 0.0)
        return (
            (p[..., 0, :] + qb_).reshape(*aa.shape[:-1], 16, 48),
            k_.reshape(*aa.shape[:-1], 16, 48),
            v_.reshape(*aa.shape[:-1], 16, 48),
            jax.nn.sigmoid(p[..., 3, :].astype(jnp.float32)).astype(w.dtype),
        )

    @functools.partial(jax.jit, inline=False)
    def hpf_indexed_token_post(attn, g, aa, mt, wo, wup, wdn, ln_s):
        attn_g = (attn * g).astype(wo.dtype)
        mid = aa.astype(jnp.float32) + mt[..., 1536:2304].astype(jnp.float32) * (attn_g @ wo.T).astype(jnp.float32)
        m3, m4 = mt[..., 2304:3072].astype(jnp.float32), mt[..., 3072:3840].astype(jnp.float32)
        ad2 = ((_ln(mid) * (1.0 + m3) + m4) * ln_s).astype(wup.dtype)
        u1, u2 = jnp.split(ad2 @ wup.T, 2, axis=-1)
        ffn = (jax.nn.silu(u1.astype(jnp.float32)) * u2.astype(jnp.float32)).astype(wdn.dtype) @ wdn.T
        return (mid + mt[..., 3840:4608].astype(jnp.float32) * ffn.astype(jnp.float32)).astype(aa.dtype)

    @functools.partial(jax.jit, inline=False)
    def hpf_indexed_readout(h_, ah_, id_, pad_, nw, w):
        x = h_.astype(jnp.float32) + jnp.where(pad_[None, :, None] != 0, ah_[:, id_, :].astype(jnp.float32), 0.0)
        return (_ln(x) * nw) @ w.astype(jnp.float32).T

    _chk(
        hpf_jax.jit(hpf_indexed_atom_pre)(a_swa, mod_tok, ids, w_swa, lns),
        hpf_indexed_atom_pre(a_swa, mod_tok, ids, w_swa, lns),
    )
    iap_args = (
        bf((s, na, 4, 32)),
        a_swa,
        mod_tok,
        ids,
        bf((128, 128), 0.1),
        bf((1024, 128), 0.1),
        bf((128, 512), 0.1),
        lns,
    )
    _chk(hpf_jax.jit(hpf_indexed_atom_post)(*iap_args), hpf_indexed_atom_post(*iap_args))

    a_tok = bf((s, nt, 768))
    mod_t768 = bf((s, nt, 4608))
    m_tok = jnp.asarray((rng.random((nt,)) > 0.1).astype(np.float32))
    itp_pre = (a_tok, mod_t768, m_tok, bf((3072, 768), 0.05), bf((768,), 0.05), lns)
    _chk(hpf_jax.jit(hpf_indexed_token_pre)(*itp_pre), hpf_indexed_token_pre(*itp_pre))
    itp_post = (
        bf((s, nt, 768)),
        bf((s, nt, 768)),
        a_tok,
        mod_t768,
        bf((768, 768), 0.05),
        bf((6144, 768), 0.05),
        bf((768, 3072), 0.05),
        lns,
    )
    _chk(hpf_jax.jit(hpf_indexed_token_post)(*itp_post), hpf_indexed_token_post(*itp_post))

    ro_args = (bf((s, na, 384)), bf((s, nt, 384)), ids, msk_swa, f32((384,)), bf((3, 384), 0.05))
    _chk(hpf_jax.jit(hpf_indexed_readout)(*ro_args), hpf_indexed_readout(*ro_args))

    for k, v in counts.items():
        expected = 2 if k == "rmsnorm_rope_3d_qkvg" else 1  # swa_atom_pre also calls rmsnorm_rope_3d_qkvg
        assert v[0] == expected, f"{k} expected {expected} Metal dispatch(es), got {v[0]}"


def test_vmap_tracing_and_mlx_marker_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    from highpairformer.jax import _runtime

    seen: list[bool] = []

    def _probe(x: jax.Array) -> jax.Array:
        seen.append(_runtime.is_vmap_tracing())
        return x + 1.0

    jax.make_jaxpr(_probe)(jnp.ones((2, 3), dtype=jnp.float32))
    jax.make_jaxpr(jax.vmap(_probe))(jnp.ones((2, 3), dtype=jnp.float32))
    assert seen == [False, True]

    rng = np.random.default_rng(771)
    pw = jnp.asarray(rng.standard_normal((16, 64)).astype(np.float32) * 0.1)

    def _walk_opm_markers(j: Any) -> list[tuple[tuple[int, ...], ...]]:
        found: list[tuple[tuple[int, ...], ...]] = []
        for e in j.eqns:
            if e.primitive.name == "jit" and e.params.get("name", "").startswith("hpf_mlx_opm_"):
                found.append(tuple(tuple(v.aval.shape) for v in e.invars))
            for v in e.params.values():
                if hasattr(v, "jaxpr"):
                    found.extend(_walk_opm_markers(v.jaxpr))
                elif hasattr(v, "eqns"):
                    found.extend(_walk_opm_markers(v))
        return found

    # Fixed-rank OPM marker preserves fused unbatched dispatch under vmap(B=1), vmap(B=2), and lax.map(batch_size=1).
    for b_dim in (1, 2):
        a = jnp.asarray(rng.standard_normal((b_dim, 4, 6, 8)).astype(np.float32))
        b = jnp.asarray(rng.standard_normal((b_dim, 4, 6, 8)).astype(np.float32))
        denom = jnp.ones((b_dim, 6, 6), dtype=jnp.float32) * 4.0
        vfn = jax.vmap(lambda aa, bb, dd: hpf_jax.outer_product_mean(aa, bb, dd, pw))
        with _mlx.tracing():
            closed = jax.make_jaxpr(vfn)(a, b, denom)
        markers = _walk_opm_markers(closed.jaxpr)
        assert markers == [((4, 6, 8), (4, 6, 8), (6, 6), (16, 64))]
        if _mlx.available():
            from highpairformer.mlx import folding_ops

            calls = _count_calls(monkeypatch, folding_ops, "outer_product_mean")
            got = hpf_jax.jit(vfn)(a, b, denom)
            ref = jax.vmap(lambda aa, bb, dd: hpf_jax.outer_product_mean(aa, bb, dd, pw, fallback=True))(a, b, denom)
            assert calls[0] >= 1
            np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=2e-3, rtol=2e-3)

    # lax.map(batch_size=1) and grad(vmap(...)) both work without bypassing fused inference or breaking AD.
    a2 = jnp.asarray(rng.standard_normal((2, 4, 6, 8)).astype(np.float32))
    b2 = jnp.asarray(rng.standard_normal((2, 4, 6, 8)).astype(np.float32))
    d2 = jnp.ones((2, 6, 6), dtype=jnp.float32) * 4.0
    mfn = lambda xs: jax.lax.map(  # noqa: E731
        lambda item: hpf_jax.outer_product_mean(item[0], item[1], item[2], pw), xs, batch_size=1
    )
    with _mlx.tracing():
        closed_map = jax.make_jaxpr(mfn)((a2, b2, d2))
    assert _walk_opm_markers(closed_map.jaxpr) == [((4, 6, 8), (4, 6, 8), (6, 6), (16, 64))]
    if _mlx.available():
        from highpairformer.mlx import folding_ops

        calls = _count_calls(monkeypatch, folding_ops, "outer_product_mean")
        got_m = hpf_jax.jit(mfn)((a2, b2, d2))
        ref_m = jax.vmap(lambda aa, bb, dd: hpf_jax.outer_product_mean(aa, bb, dd, pw, fallback=True))(a2, b2, d2)
        assert calls[0] >= 1
        np.testing.assert_allclose(np.asarray(got_m), np.asarray(ref_m), atol=2e-3, rtol=2e-3)

        g_got = hpf_jax.jit(
            jax.grad(lambda aa: jnp.sum(jax.vmap(lambda x, y, z: hpf_jax.outer_product_mean(x, y, z, pw))(aa, b2, d2)))
        )(a2)
        g_ref = jax.grad(
            lambda aa: jnp.sum(
                jax.vmap(lambda x, y, z: hpf_jax.outer_product_mean(x, y, z, pw, fallback=True))(aa, b2, d2)
            )
        )(a2)
        np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), atol=2e-3, rtol=2e-3)

    # Non-leading vmap axis bypasses allow_vmap=True _named_jit so markers expecting leading batch dims stay safe.
    seen_nl = [0]

    def _ref(x: jax.Array) -> jax.Array:
        seen_nl[0] += 1
        return x * 2.0

    marked = _mlx._named_jit("hpf_mlx_nonleading_vmap_test", _ref)
    closed_nl = jax.make_jaxpr(jax.vmap(marked, in_axes=1, out_axes=1))(jnp.ones((3, 2, 4), dtype=jnp.float32))
    assert seen_nl[0] == 1
    assert not any(
        e.primitive.name == "jit" and e.params.get("name") == "hpf_mlx_nonleading_vmap_test"
        for e in closed_nl.jaxpr.eqns
    )


def test_nested_stage_jit_and_filter_jit_inline_during_stage_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nested ``hpf_jax.jit`` / ``filter_jit`` / ``value_and_grad`` inline during stage tracing without nested pjit."""
    import equinox as eqx

    opts = {"xla_gpu_enable_triton_gemm": False}

    class Scale(eqx.Module):
        w: Any

        def __call__(self, x: jax.Array) -> jax.Array:
            return jnp.tanh(x * self.w)

    def _make_nested_fns() -> tuple[Any, Any, Any, list[bool]]:
        seen_fp8_in_vg: list[bool] = []

        @hpf_jax.filter_jit(compiler_options=opts)
        def inner_eqx(mod: Scale, x: jax.Array) -> jax.Array:
            return mod(x)

        @hpf_jax.jit(compiler_options=opts)
        def inner_jit(x: jax.Array) -> jax.Array:
            return x * 2.0 + 1.0

        def _inner_loss(x: jax.Array) -> jax.Array:
            seen_fp8_in_vg.append(hpf_jax.fp8_allowed())
            return jnp.sum(inner_jit(x) ** 2)

        inner_vg = hpf_jax.value_and_grad(_inner_loss)

        @hpf_jax.filter_jit(compiler_options=opts)
        def outer_eqx(mod: Scale, x: jax.Array) -> tuple[jax.Array, jax.Array]:
            return jax.value_and_grad(lambda a: jnp.sum(inner_jit(inner_eqx(mod, a))))(x)

        @hpf_jax.jit(compiler_options=opts)
        def outer_jit(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            return inner_vg(x)

        return inner_eqx, outer_eqx, outer_jit, seen_fp8_in_vg

    seen_jaxprs: list[Any] = []
    tracing_flag = [False]

    def _compile_stage(fn: Any, args: tuple[Any, ...]) -> Any:
        tracing_flag[0] = True
        try:
            closed, out_struct = jax.make_jaxpr(fn, return_shape=True)(*args)
        finally:
            tracing_flag[0] = False
        seen_jaxprs.append(closed.jaxpr)
        return lambda *a: jax.tree.unflatten(
            jax.tree.structure(out_struct),
            jax.core.eval_jaxpr(closed.jaxpr, closed.consts, *jax.tree.leaves(a)),
        )

    mock_stage = types.SimpleNamespace(is_tracing=lambda: tracing_flag[0], compile_stage=_compile_stage)
    monkeypatch.setattr(_runtime, "_stage_backend", lambda: mock_stage)

    inner_eqx, outer_eqx, outer_jit, seen_fp8_in_vg = _make_nested_fns()
    mod = Scale(jnp.asarray([0.5, -0.3, 0.8, 1.2], dtype=jnp.float32))
    x = jnp.asarray([0.2, 0.4, -0.1, 0.7], dtype=jnp.float32)

    val, grad = outer_eqx(mod, x)
    want_val, want_grad = jax.value_and_grad(lambda a: jnp.sum(jnp.tanh(a * mod.w) * 2.0 + 1.0))(x)
    np.testing.assert_allclose(np.asarray(val), np.asarray(want_val), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(grad), np.asarray(want_grad), rtol=1e-5, atol=1e-6)

    val2, grad2 = outer_jit(x)
    want_v2, want_g2 = jax.value_and_grad(lambda a: jnp.sum((a * 2.0 + 1.0) ** 2))(x)
    np.testing.assert_allclose(np.asarray(val2), np.asarray(want_v2), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(grad2), np.asarray(want_g2), rtol=1e-5, atol=1e-6)

    assert len(seen_jaxprs) == 2  # Only outer stages compiled; inner wrappers inlined directly.
    assert seen_fp8_in_vg == [False]  # Inner hpf_jax.value_and_grad still enforces allow_fp8(False).
    for jp in seen_jaxprs:
        assert not any(e.primitive.name in ("jit", "pjit") for e in jp.eqns)

    # Outside stage tracing (XLA), nesting compiler_options inside jax.jit still raises JAX's ValueError.
    monkeypatch.setattr(_runtime, "_stage_backend", lambda: None)
    with pytest.raises(ValueError, match="compiler_options"):
        jax.jit(lambda a: inner_eqx(mod, a))(x)

    # Also verify live end-to-end execution on MLX (including fresh caches and closed-over mx.array leaves).
    if _mlx.available():
        import mlx.core as mx

        monkeypatch.undo()
        assert hpf_jax.active_backend() == "mlx"
        mlx_compiles = [0]
        orig_compile = _mlx.compile_stage

        def _spy_compile(fn: Any, args: tuple[Any, ...]) -> Any:
            mlx_compiles[0] += 1
            return orig_compile(fn, args)

        monkeypatch.setattr(_mlx, "compile_stage", _spy_compile)
        inner_eqx_mx, outer_eqx_mx, outer_jit_mx, seen_fp8_mx = _make_nested_fns()

        v_mx, g_mx = outer_eqx_mx(mod, x)
        np.testing.assert_allclose(np.asarray(v_mx), np.asarray(want_val), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(g_mx), np.asarray(want_grad), rtol=1e-5, atol=1e-5)

        v2_mx, g2_mx = outer_jit_mx(x)
        np.testing.assert_allclose(np.asarray(v2_mx), np.asarray(want_v2), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(g2_mx), np.asarray(want_g2), rtol=1e-5, atol=1e-5)

        mod_mx = Scale(mx.array(np.asarray(mod.w)))
        mx.eval(mod_mx.w)

        @hpf_jax.filter_jit(compiler_options=opts)
        def outer_closed_mx(a: jax.Array) -> tuple[jax.Array, jax.Array]:
            return jax.value_and_grad(lambda z: jnp.sum(inner_eqx_mx(mod_mx, z) * 2.0 + 1.0))(a)

        vc_mx, gc_mx = outer_closed_mx(x)
        np.testing.assert_allclose(np.asarray(vc_mx), np.asarray(want_val), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(gc_mx), np.asarray(want_grad), rtol=1e-5, atol=1e-5)
        assert mlx_compiles[0] == 3
        assert seen_fp8_mx == [False]


def test_checkpoint_name_and_native_reduce_precision_on_mlx() -> None:
    """jax.ad_checkpoint.checkpoint_name + save_only_these_names works on MLX without recomputing saved residuals."""
    from jax.ad_checkpoint import checkpoint_name, checkpoint_policies

    w = jnp.eye(4, dtype=jnp.float32) * 0.5
    x = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(4, 4)
    policy = checkpoint_policies.save_only_these_names("detached_coords")

    def member(a: jax.Array) -> jax.Array:
        z = jnp.tanh(a @ w)
        coords = checkpoint_name(jax.lax.stop_gradient(jnp.sin(z) + jnp.cos(z)), "detached_coords")
        return jnp.sum(jnp.tanh(z * coords) ** 2)

    vg = jax.value_and_grad(lambda a: jax.checkpoint(member, policy=policy)(a))
    cj = jax.make_jaxpr(vg)(x)
    remat_eqns = [e for e in cj.jaxpr.eqns if e.primitive.name == "remat2"]
    assert len(remat_eqns) == 1
    assert not any(se.primitive.name in ("sin", "cos") for se in remat_eqns[0].params["jaxpr"].eqns)

    want_v, want_g = vg(x)
    if _mlx.available():
        got_v, got_g = hpf_jax.jit(vg)(x)
        np.testing.assert_allclose(np.asarray(got_v), np.asarray(want_v), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(got_g), np.asarray(want_g), rtol=1e-5, atol=1e-5)
        with pytest.raises(NotImplementedError, match="reduce_precision"):
            hpf_jax.jit(lambda a: jax.lax.reduce_precision(a, 5, 10))(x)
