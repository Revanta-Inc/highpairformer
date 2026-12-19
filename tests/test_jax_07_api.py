"""Targeted tests for the highpairformer.jax 0.7 runtime, stage-array, and promoted folding API."""

from __future__ import annotations

import sys
import types
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from highpairformer import jax as hpf_jax
from highpairformer.jax import _mlx, _runtime
from tests.conftest import requires_mlx_metal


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
        _runtime, "active_kernel_backend", lambda: types.SimpleNamespace(plan_pair_block=lambda *_a, **_kw: fake_plan)
    )
    assert hpf_jax.plan_pair_block(z, n_heads=4, trimul_bias=True, triattn_bias=True) is fake_plan
    with jax.default_matmul_precision("highest"):
        assert hpf_jax.plan_pair_block(z) is None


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
