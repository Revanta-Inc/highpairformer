"""Regression tests for the JAX cuequivariance drop-in frontend and Jaxpr-to-MLX runtime."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import highpairformer as cueq
from tests.conftest import requires_mlx_metal

pytestmark = requires_mlx_metal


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


@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
def test_dropin_trimul_and_swiglu_parity(direction: str) -> None:
    rng = np.random.default_rng(202)
    n, c, h = 24, 64, 128
    scale = 1.0 / np.sqrt(c)
    x = jnp.asarray(rng.standard_normal((n, n, c)).astype(np.float32), dtype=jnp.bfloat16)
    mask = jnp.asarray((rng.random((n, n)) > 0.2).astype(np.float32))
    nw = jnp.asarray(rng.uniform(0.8, 1.2, (c,)).astype(np.float32))
    nb = jnp.asarray(rng.standard_normal((c,)).astype(np.float32) * 0.1)
    wp_in = jnp.asarray((rng.standard_normal((2 * c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    wg_in = jnp.asarray((rng.standard_normal((2 * c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    wp_out = jnp.asarray((rng.standard_normal((c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    wg_out = jnp.asarray((rng.standard_normal((c, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    w12 = jnp.asarray((rng.standard_normal((2 * h, c)) * scale).astype(np.float32), dtype=jnp.bfloat16)
    w3 = jnp.asarray((rng.standard_normal((c, h)) * (1.0 / np.sqrt(h))).astype(np.float32), dtype=jnp.bfloat16)

    def block(z, m, a, b, c1, c2, c3, c4, m12, m3, *, fb: bool | None = None):
        upd = cueq.triangle_multiplicative_update(
            z,
            direction=direction,
            mask=m,
            norm_in_weight=a,
            norm_in_bias=b,
            p_in_weight=c1,
            g_in_weight=c2,
            norm_out_weight=a,
            norm_out_bias=b,
            p_out_weight=c3,
            g_out_weight=c4,
            fallback=fb,
        )
        return cueq.swiglu_transition(z, a, b, m12, m3, update=upd, residual=True, fallback=fb)

    run_mlx = cueq.jit(block)
    out_m = run_mlx(x, mask, nw, nb, wp_in, wg_in, wp_out, wg_out, w12, w3)
    out_r = block(x, mask, nw, nb, wp_in, wg_in, wp_out, wg_out, w12, w3, fb=True)

    np.testing.assert_allclose(np.asarray(out_m, np.float32), np.asarray(out_r, np.float32), atol=6e-2, rtol=5e-2)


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


def test_disable_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HIGHPAIRFORMER_MLX", "0")
    assert not cueq.jax.available()

    @cueq.jit
    def add_one(x: jax.Array) -> jax.Array:
        return x + 1.0

    res = add_one(jnp.asarray([1.0, 2.0], jnp.float32))
    np.testing.assert_allclose(np.asarray(res), np.asarray([2.0, 3.0], np.float32))



def test_jit_and_grad_without_equinox(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "equinox", None)

    @cueq.jit
    def f(x: jax.Array) -> jax.Array:
        return jnp.sum(x * x)

    val, g = cueq.value_and_grad(f)(jnp.asarray([2.0, -3.0], jnp.float32))
    np.testing.assert_allclose(np.asarray(val), 13.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g), np.asarray([4.0, -6.0], jnp.float32), atol=1e-5)


def test_biased_attention_1d_mask_and_grad_and_integer_div() -> None:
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

    # Signed integer division must truncate toward zero (matching XLA).
    @cueq.jit
    def idiv(a: jax.Array, b: jax.Array) -> jax.Array:
        return jax.lax.div(a, b)

    got = idiv(jnp.asarray([-3, -5, 7], jnp.int32), jnp.asarray([2, -2, -2], jnp.int32))
    np.testing.assert_array_equal(np.asarray(got), np.asarray([-1, 2, -3], jnp.int32))
