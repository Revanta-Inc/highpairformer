"""Regression tests for the PyTorch MPS Metal drop-in frontend."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import highpairformer.torch as hpt
from tests.conftest import requires_torch_mps


def _assert_forward_and_grad_parity(
    fn_metal,
    fn_ref,
    tensors: tuple[torch.Tensor, ...],
    *,
    fwd_atol: float | None = None,
    grad_atol: float = 1e-3,
    grad_rtol: float = 1e-3,
    square_loss: bool = True,
) -> None:
    metal_in = tuple(t.detach().clone().requires_grad_(True) for t in tensors)
    ref_in = tuple(t.detach().clone().requires_grad_(True) for t in tensors)
    om = fn_metal(*metal_in)
    or_ = fn_ref(*ref_in)
    if fwd_atol is not None:
        np.testing.assert_allclose(
            om.detach().float().cpu().numpy(), or_.detach().float().cpu().numpy(), atol=fwd_atol, rtol=fwd_atol
        )
    loss_m = (om.float() * om.float()).sum() if square_loss else om.float().sum()
    loss_r = (or_.float() * or_.float()).sum() if square_loss else or_.float().sum()
    loss_m.backward()
    loss_r.backward()
    for tm, tr in zip(metal_in, ref_in, strict=True):
        assert tm.grad is not None and tr.grad is not None
        np.testing.assert_allclose(
            tm.grad.float().cpu().numpy(), tr.grad.float().cpu().numpy(), atol=grad_atol, rtol=grad_rtol
        )


@requires_torch_mps
@pytest.mark.parametrize("layout", ["BNHSD", "BNSHD"])
@pytest.mark.parametrize(
    "dtype,atol,s,d",
    [
        (torch.float32, 1e-4, 19, 32), (torch.float16, 2e-2, 19, 32),
        (torch.bfloat16, 4e-2, 19, 32), (torch.float32, 1e-4, 65, 64),
    ],
)
@pytest.mark.parametrize("masked", [False, True])
def test_triangle_attention_mps_parity_and_backward(
    layout: str, dtype: torch.dtype, atol: float, s: int, d: int, masked: bool
) -> None:
    torch.manual_seed(11)
    dev = torch.device("mps")
    b, n, h = 1, 4, 2
    shape = (b, n, h, s, d) if layout == "BNHSD" else (b, n, s, h, d)
    q = torch.randn(shape, device=dev, dtype=dtype)
    k = torch.randn(shape, device=dev, dtype=dtype)
    v = torch.randn(shape, device=dev, dtype=dtype)
    bias = torch.randn((b, 1, h, s, s), device=dev, dtype=torch.float32)
    mask = (torch.rand((b, n, 1, 1, s), device=dev) > 0.25).float() if masked else None

    out_only = hpt.triangle_attention(q, k, v, bias, mask, return_aux=False, layout=layout, fallback=False)
    out, lse, amax = hpt.triangle_attention(q, k, v, bias, mask, return_aux=True, layout=layout, fallback=False)
    ref_out, ref_lse, ref_amax = hpt.triangle_attention(
        q, k, v, bias, mask, return_aux=True, layout=layout, fallback=True
    )

    np.testing.assert_allclose(out_only.float().cpu().numpy(), ref_out.float().cpu().numpy(), atol=atol, rtol=atol)
    np.testing.assert_allclose(out.float().cpu().numpy(), ref_out.float().cpu().numpy(), atol=atol, rtol=atol)
    np.testing.assert_allclose(lse.cpu().numpy(), ref_lse.cpu().numpy(), atol=atol, rtol=atol)
    np.testing.assert_allclose(amax.cpu().numpy(), ref_amax.cpu().numpy(), atol=atol, rtol=atol)

    if dtype == torch.float32 and layout == "BNHSD":
        _assert_forward_and_grad_parity(
            lambda qm, km, vm, bm: hpt.triangle_attention(
                qm, km, vm, bm, mask, return_aux=False, layout=layout, fallback=False
            ),
            lambda qr, kr, vr, br: hpt.triangle_attention(
                qr, kr, vr, br, mask, return_aux=False, layout=layout, fallback=True
            ),
            (q, k, v, bias),
        )


@requires_torch_mps
@pytest.mark.parametrize("masked", [False, True])
def test_biased_attention_mps_parity_and_backward(masked: bool) -> None:
    torch.manual_seed(23)
    dev = torch.device("mps")
    b, s, h, d = 2, 23, 4, 32
    q = torch.randn((b, s, h, d), device=dev, dtype=torch.float32)
    k = torch.randn((b, s, h, d), device=dev, dtype=torch.float32)
    v = torch.randn((b, s, h, d), device=dev, dtype=torch.float32)
    bias = torch.randn((b, h, s, s), device=dev, dtype=torch.float32)
    mask = (torch.rand((b, 1, 1, s), device=dev) > 0.2).float() if masked else None

    _assert_forward_and_grad_parity(
        lambda qm, km, vm, bm: hpt.biased_attention(qm, km, vm, bm, mask, fallback=False),
        lambda qr, kr, vr, br: hpt.biased_attention(qr, kr, vr, br, mask, fallback=True),
        (q, k, v, bias),
        fwd_atol=1e-4,
    )


@requires_torch_mps
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
@pytest.mark.parametrize("residual", [False, True])
def test_trimul_mps_fp16_parity_and_backward(direction: str, residual: bool) -> None:
    torch.manual_seed(37)
    dev = torch.device("mps")
    n, c = 37, 64
    scale = c**-0.5
    x = torch.randn((n, n, c), device=dev, dtype=torch.float16)
    mask = (torch.rand((n, n), device=dev) > 0.2).float()
    nw_in = torch.empty((c,), device=dev).uniform_(0.8, 1.2)
    nb_in = torch.randn((c,), device=dev) * 0.1
    wp_in = (torch.randn((2 * c, c), device=dev) * scale).half()
    wg_in = (torch.randn((2 * c, c), device=dev) * scale).half()
    nw_out = torch.empty((c,), device=dev).uniform_(0.8, 1.2)
    nb_out = torch.randn((c,), device=dev) * 0.1
    wp_out = (torch.randn((c, c), device=dev) * scale).half()
    wg_out = (torch.randn((c, c), device=dev) * scale).half()

    common = {
        "direction": direction,
        "mask": mask,
        "norm_in_weight": nw_in,
        "norm_in_bias": nb_in,
        "p_in_weight": wp_in,
        "g_in_weight": wg_in,
        "norm_out_weight": nw_out,
        "norm_out_bias": nb_out,
        "g_out_weight": wg_out,
        "residual": residual,
    }
    _assert_forward_and_grad_parity(
        lambda xm, wpm: hpt.triangle_multiplicative_update(xm, p_out_weight=wpm, **common, fallback=False),
        lambda xr, wpr: hpt.triangle_multiplicative_update(xr, p_out_weight=wpr, **common, fallback=True),
        (x, wp_out),
        fwd_atol=3e-2,
        grad_atol=8e-2,
        grad_rtol=3e-2,
        square_loss=False,
    )


@requires_torch_mps
def test_trimul_mps_fp16_bmm_overflow_safe() -> None:
    """Contracted BMM sums exceeding FP16 max (65504) must stay finite via FP32 accumulation."""
    dev = torch.device("mps")
    n, c = 64, 64
    x = torch.ones((n, n, c), device=dev, dtype=torch.float16)
    x[0, 0, 0] = 2.0
    nw = torch.full((c,), 40.0, device=dev, dtype=torch.float32)
    nb = torch.full((c,), 40.0, device=dev, dtype=torch.float32)
    wp = torch.full((2 * c, c), 0.5, device=dev, dtype=torch.float16)
    wg = torch.full((2 * c, c), 0.5, device=dev, dtype=torch.float16)
    w_out = torch.full((c, c), 0.01, device=dev, dtype=torch.float16)

    out = hpt.triangle_multiplicative_update(
        x,
        direction="outgoing",
        norm_in_weight=nw,
        norm_in_bias=nb,
        p_in_weight=wp,
        g_in_weight=wg,
        norm_out_weight=torch.ones((c,), device=dev),
        norm_out_bias=torch.zeros((c,), device=dev),
        p_out_weight=w_out,
        g_out_weight=w_out,
        fallback=False,
    )
    assert torch.isfinite(out).all()


@requires_torch_mps
@pytest.mark.parametrize("with_update", [False, True])
@pytest.mark.parametrize("residual", [False, True])
def test_swiglu_mps_fp16_parity_and_backward(with_update: bool, residual: bool) -> None:
    torch.manual_seed(53)
    dev = torch.device("mps")
    m, c, h = 73, 64, 128
    x = torch.randn((m, c), device=dev, dtype=torch.float16)
    upd = torch.randn((m, c), device=dev, dtype=torch.float16) if with_update else None
    nw = torch.empty((c,), device=dev).uniform_(0.8, 1.2)
    nb = torch.randn((c,), device=dev) * 0.1
    w12 = (torch.randn((2 * h, c), device=dev) * (c**-0.5)).half()
    w3 = (torch.randn((c, h), device=dev) * (h**-0.5)).half()

    _assert_forward_and_grad_parity(
        lambda xm, w3m: hpt.swiglu_transition(xm, nw, nb, w12, w3m, residual=residual, update=upd, fallback=False),
        lambda xr, w3r: hpt.swiglu_transition(xr, nw, nb, w12, w3r, residual=residual, update=upd, fallback=True),
        (x, w3),
        fwd_atol=3e-2,
        grad_atol=2e-2,
        grad_rtol=2e-2,
        square_loss=False,
    )


def test_cpu_fallback_works() -> None:
    torch.manual_seed(7)
    x = torch.randn((8, 8, 16), dtype=torch.float32, requires_grad=True)
    out = hpt.triangle_multiplicative_update(x, direction="outgoing")
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Empty N=0 tensor should not crash.
    empty = torch.empty((0, 0, 64), dtype=torch.float16)
    assert hpt.triangle_multiplicative_update(empty).shape == empty.shape


@requires_torch_mps
def test_torch_cueq_4d_triattn_kv_lengths_and_3d_biased_attn() -> None:
    torch.manual_seed(71)
    dev = torch.device("mps")
    n, h, s, d = 4, 2, 16, 32
    q4 = torch.randn((n, h, s, d), device=dev, dtype=torch.float32, requires_grad=True)
    k4 = torch.randn((n, h, s, d), device=dev, dtype=torch.float32)
    v4 = torch.randn((n, h, s, d), device=dev, dtype=torch.float32)
    bias4 = torch.randn((1, h, s, s), device=dev, dtype=torch.float32)
    kv_len = torch.tensor([12, 8, 16, 4], device=dev, dtype=torch.int32)

    out_m, lse_m, amax_m = hpt.triangle_attention(q4, k4, v4, bias4, return_aux=True, kv_lengths=kv_len, fallback=False)
    out_r, lse_r, amax_r = hpt.triangle_attention(q4, k4, v4, bias4, return_aux=True, kv_lengths=kv_len, fallback=True)
    assert out_m.shape == (n, h, s, d)
    np.testing.assert_allclose(out_m.detach().cpu().numpy(), out_r.detach().cpu().numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(lse_m.detach().cpu().numpy(), lse_r.detach().cpu().numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(amax_m.detach().cpu().numpy(), amax_r.detach().cpu().numpy(), atol=1e-4, rtol=1e-4)
    (out_m.sum() + 0.1 * lse_m.sum()).backward()
    assert q4.grad is not None and torch.isfinite(q4.grad).all()

    # 3D biased_attention with 4D size-1 batched bias
    q3 = torch.randn((s, h, d), device=dev, dtype=torch.float16)
    b4 = torch.randn((1, h, s, s), device=dev, dtype=torch.float32)
    o3 = hpt.biased_attention(q3, q3, q3, b4, fallback=False)
    o3_ref = hpt.biased_attention(q3, q3, q3, b4, fallback=True)
    assert o3.shape == (s, h, d)
    np.testing.assert_allclose(o3.float().cpu().numpy(), o3_ref.float().cpu().numpy(), atol=2e-2, rtol=2e-2)


@requires_torch_mps
@pytest.mark.parametrize("residual", [False, True])
def test_swiglu_mps_mixed_stream_dtype_backward(residual: bool) -> None:
    torch.manual_seed(89)
    dev = torch.device("mps")
    m, c, h = 128, 64, 128
    x = torch.randn((m, c), device=dev, dtype=torch.float32, requires_grad=True)
    upd = torch.randn((m, c), device=dev, dtype=torch.float32, requires_grad=True)
    nw = torch.ones((c,), device=dev, dtype=torch.float32)
    nb = torch.zeros((c,), device=dev, dtype=torch.float32)
    w12 = (torch.randn((2 * h, c), device=dev) * (c**-0.5)).half()
    w3 = (torch.randn((c, h), device=dev) * (h**-0.5)).half()

    out = hpt.swiglu_transition(
        x, nw, nb, w12, w3, residual=residual, update=upd, matmul_dtype=torch.float16, fallback=False
    )
    assert out.dtype == torch.float32
    out.sum().backward()
    assert x.grad is not None and x.grad.dtype == torch.float32 and torch.isfinite(x.grad).all()
    assert upd.grad is not None and upd.grad.dtype == torch.float32 and torch.isfinite(upd.grad).all()


@requires_torch_mps
def test_mps_attention_register_q_follows_gpu_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    from highpairformer.torch import _mps

    seen: list[bool] = []
    orig_tile = _mps.simd_attention_tile

    def spy_tile(*args, **kwargs):
        seen.append(bool(kwargs.get("register_q", False)))
        return orig_tile(*args, **kwargs)

    monkeypatch.setattr(_mps, "simd_attention_tile", spy_tile)
    dev = torch.device("mps")
    q = torch.randn((1, 1, 16, 2, 32), device=dev, dtype=torch.bfloat16)
    bias = torch.randn((1, 2, 16, 16), device=dev, dtype=torch.float32)

    keep = torch.ones((1, 1, 1), dtype=torch.bool, device=dev)
    for chip_name, expected in (("Apple M1 Max", True), ("Apple M2", True), ("Apple M3 Pro", False), (None, False)):
        if chip_name is None:
            monkeypatch.delattr(torch.backends.mps, "get_name", raising=False)
        else:
            monkeypatch.setattr(torch.backends.mps, "get_name", lambda c=chip_name: c)
        _mps.mps_attention_forward(
            q, q, q, bias, keep, 1.0, sequence_major=True, has_mask=False, stats=False
        )
        assert seen[-1] is expected


@requires_torch_mps
@pytest.mark.parametrize(
    "layout,dtype,d,tol",
    [
        ("BNSHD", torch.float32, 32, 2e-4),
        ("BNHSD", torch.float16, 32, 3e-2),
        ("BNSHD", torch.bfloat16, 32, 8e-2),
        ("BNSHD", torch.float32, 64, 3e-4),
        ("BNHSD", torch.float16, 128, 4e-2),
    ],
)
def test_mps_attention_fused_backward_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch, layout: str, dtype: torch.dtype, d: int, tol: float
) -> None:
    from highpairformer.torch import _mps

    calls = [0]
    orig = _mps.mps_attention_backward

    def spy(*args, **kwargs):
        calls[0] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(_mps, "mps_attention_backward", spy)
    torch.manual_seed(97 + d)
    dev = torch.device("mps")
    b, n, h, sq, sk = 1, 5, 2, 23, 19
    q_shape = (b, n, h, sq, d) if layout == "BNHSD" else (b, n, sq, h, d)
    k_shape = (b, n, h, sk, d) if layout == "BNHSD" else (b, n, sk, h, d)
    q = (torch.randn(q_shape, device=dev) * 0.5).to(dtype)
    k = (torch.randn(k_shape, device=dev) * 0.5).to(dtype)
    v = (torch.randn(k_shape, device=dev) * 0.5).to(dtype)
    bias = torch.randn((b, 1, h, sq, sk), device=dev, dtype=torch.float32) * 0.5
    mask = (torch.rand((b, n, 1, 1, sk), device=dev) > 0.25).float()
    mask[:, 0] = 0.0  # Fully-masked row.
    w_out = torch.randn(q_shape, device=dev, dtype=torch.float32) * 0.5
    w_lse = torch.randn((b, n, h, sq, 1), device=dev, dtype=torch.float32) * 0.25

    def run(fb: bool):
        xs = tuple(t.detach().clone().requires_grad_(True) for t in (q, k, v, bias))
        o, lse, _ = hpt.triangle_attention(*xs, mask=mask, return_aux=True, layout=layout, fallback=fb)
        ((o.float() * w_out).sum() + (lse * w_lse).sum()).backward()
        return [t.grad for t in xs]

    gm = run(False)
    assert calls[0] == 1
    gr = run(True)
    for a, b_ in zip(gm, gr, strict=True):
        assert a is not None and b_ is not None
        np.testing.assert_allclose(a.float().cpu().numpy(), b_.float().cpu().numpy(), atol=tol, rtol=tol)


@requires_torch_mps
@pytest.mark.parametrize("m,c,h,stream_dtype", [(73, 64, 128, torch.float16), (128, 128, 256, torch.float32)])
@pytest.mark.parametrize("with_update", [False, True])
@pytest.mark.parametrize("residual", [False, True])
def test_mps_swiglu_fused_backward_dispatch_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    c: int,
    h: int,
    stream_dtype: torch.dtype,
    with_update: bool,
    residual: bool,
) -> None:
    from highpairformer.torch import _mps

    calls = [0]
    orig = _mps.mps_fused_fp16_swiglu_backward

    def spy(*args, **kwargs):
        calls[0] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(_mps, "mps_fused_fp16_swiglu_backward", spy)
    torch.manual_seed(113 + m + int(with_update) * 3 + int(residual) * 7)
    dev = torch.device("mps")
    x = (torch.randn((m, c), device=dev) * 0.5).to(stream_dtype)
    upd = (torch.randn((m, c), device=dev) * 0.5).to(stream_dtype) if with_update else None
    nw = torch.empty((c,), device=dev, dtype=torch.float32).uniform_(0.8, 1.2)
    nb = torch.randn((c,), device=dev, dtype=torch.float32) * 0.1
    w12 = (torch.randn((2 * h, c), device=dev) * (c**-0.5)).half()
    w3 = (torch.randn((c, h), device=dev) * (h**-0.5)).half()
    w_out = torch.randn((m, c), device=dev, dtype=torch.float32) * 0.25

    def run(fb: bool):
        xs = [t.detach().clone().requires_grad_(True) for t in (x, nw, nb, w12, w3)]
        u_t = upd.detach().clone().requires_grad_(True) if upd is not None else None
        out = hpt.swiglu_transition(
            xs[0],
            xs[1],
            xs[2],
            xs[3],
            xs[4],
            residual=residual,
            update=u_t,
            matmul_dtype=torch.float16,
            fallback=fb,
        )
        (out.float() * w_out).sum().backward()
        grads = [t.grad for t in xs]
        if u_t is not None:
            grads.append(u_t.grad)
        return grads

    gm = run(False)
    assert calls[0] == 1
    gr = run(True)
    for a, b_ in zip(gm, gr, strict=True):
        assert a is not None and b_ is not None
        np.testing.assert_allclose(a.float().cpu().numpy(), b_.float().cpu().numpy(), atol=5e-2, rtol=5e-2)


@requires_torch_mps
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
@pytest.mark.parametrize("masked,residual", [(True, True), (False, False)])
def test_mps_trimul_fused_backward_dispatch_and_all_grads(
    monkeypatch: pytest.MonkeyPatch, direction: str, masked: bool, residual: bool
) -> None:
    from highpairformer.torch import _mps

    calls = [0]
    orig = _mps.mps_fused_fp16_trimul_backward

    def spy(*args, **kwargs):
        calls[0] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(_mps, "mps_fused_fp16_trimul_backward", spy)
    torch.manual_seed(149 + int(masked) * 5 + int(residual) * 11)
    dev = torch.device("mps")
    n, c = 24, 64
    scale = c**-0.5
    x = (torch.randn((n, n, c), device=dev) * 0.5).half()
    mask = (torch.rand((n, n), device=dev) > 0.2).float() if masked else None
    nw_in = torch.empty((c,), device=dev).uniform_(0.8, 1.2)
    nb_in = torch.randn((c,), device=dev) * 0.1
    wp_in = (torch.randn((2 * c, c), device=dev) * scale).half()
    wg_in = (torch.randn((2 * c, c), device=dev) * scale).half()
    nw_out = torch.empty((c,), device=dev).uniform_(0.8, 1.2)
    nb_out = torch.randn((c,), device=dev) * 0.1
    wp_out = (torch.randn((c, c), device=dev) * scale).half()
    wg_out = (torch.randn((c, c), device=dev) * scale).half()
    w_out = torch.randn((n, n, c), device=dev, dtype=torch.float32) * 0.25

    def run(fb: bool):
        xs = [
            t.detach().clone().requires_grad_(True)
            for t in (x, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out)
        ]
        out = hpt.triangle_multiplicative_update(
            xs[0],
            direction=direction,
            mask=mask,
            norm_in_weight=xs[1],
            norm_in_bias=xs[2],
            p_in_weight=xs[3],
            g_in_weight=xs[4],
            norm_out_weight=xs[5],
            norm_out_bias=xs[6],
            p_out_weight=xs[7],
            g_out_weight=xs[8],
            residual=residual,
            fallback=fb,
        )
        (out.float() * w_out).sum().backward()
        return [t.grad for t in xs]

    gm = run(False)
    assert calls[0] == 1
    gr = run(True)
    for a, b_ in zip(gm, gr, strict=True):
        assert a is not None and b_ is not None
        np.testing.assert_allclose(a.float().cpu().numpy(), b_.float().cpu().numpy(), atol=5e-2, rtol=5e-2)


@requires_torch_mps
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-3), (torch.float16, 3e-2)])
@pytest.mark.parametrize("layout", ["BNHSD", "BNSHD"])
@pytest.mark.parametrize("sq,sk", [(64, 64), (23, 37)])
def test_mps_triattn_d32_backward_full_and_tail(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, tol: float, layout: str, sq: int, sk: int
) -> None:
    from highpairformer.torch import _mps

    dq_calls = [0]
    dkdv_calls = [0]
    orig_dq = _mps._compile_attention_bwd_dq_d32
    orig_dkdv = _mps._compile_attention_bwd_dkdv_d32

    def spy_dq(*args, **kwargs):
        dq_calls[0] += 1
        return orig_dq(*args, **kwargs)

    def spy_dkdv(*args, **kwargs):
        dkdv_calls[0] += 1
        return orig_dkdv(*args, **kwargs)

    monkeypatch.setattr(_mps, "_compile_attention_bwd_dq_d32", spy_dq)
    monkeypatch.setattr(_mps, "_compile_attention_bwd_dkdv_d32", spy_dkdv)
    torch.manual_seed(173 + sq + sk)
    dev = torch.device("mps")
    b, r, h, d = 1, 4, 4, 32
    q_shape = (b, r, sq, h, d) if layout == "BNSHD" else (b, r, h, sq, d)
    kv_shape = (b, r, sk, h, d) if layout == "BNSHD" else (b, r, h, sk, d)
    q = (torch.randn(q_shape, device=dev) * 0.5).to(dtype)
    k = (torch.randn(kv_shape, device=dev) * 0.5).to(dtype)
    v = (torch.randn(kv_shape, device=dev) * 0.5).to(dtype)
    bias = torch.randn((b, 1, h, sq, sk), device=dev, dtype=torch.float32) * 0.3
    mask = (torch.rand((b, r, 1, 1, sk), device=dev) > 0.25).float()
    mask[0, 0] = 0.0
    w_out = torch.randn(q_shape, device=dev, dtype=torch.float32) * 0.25

    def run(fb: bool):
        xs = [t.detach().clone().requires_grad_(True) for t in (q, k, v, bias)]
        out = hpt.triangle_attention(xs[0], xs[1], xs[2], xs[3], mask=mask, layout=layout, fallback=fb)
        (out.float() * w_out).sum().backward()
        return [t.grad for t in xs]

    gm = run(False)
    assert dq_calls[0] == 1 and dkdv_calls[0] == 1
    gr = run(True)
    for a, b_ in zip(gm, gr, strict=True):
        assert a is not None and b_ is not None
        np.testing.assert_allclose(a.float().cpu().numpy(), b_.float().cpu().numpy(), atol=tol, rtol=tol)


@requires_torch_mps
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-3), (torch.float16, 3e-2)])
@pytest.mark.parametrize("layout", ["BNHSD", "BNSHD"])
@pytest.mark.parametrize("sq,sk", [(64, 64), (23, 37)])
def test_mps_triattn_d64_backward_full_and_tail(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, tol: float, layout: str, sq: int, sk: int
) -> None:
    from highpairformer.torch import _mps

    dq_calls = [0]
    dkdv_calls = [0]
    orig_dq = _mps._compile_attention_bwd_dq_d64
    orig_dkdv = _mps._compile_attention_bwd_dkdv_d64

    def spy_dq(*args, **kwargs):
        dq_calls[0] += 1
        return orig_dq(*args, **kwargs)

    def spy_dkdv(*args, **kwargs):
        dkdv_calls[0] += 1
        return orig_dkdv(*args, **kwargs)

    monkeypatch.setattr(_mps, "_compile_attention_bwd_dq_d64", spy_dq)
    monkeypatch.setattr(_mps, "_compile_attention_bwd_dkdv_d64", spy_dkdv)
    torch.manual_seed(273 + sq + sk)
    dev = torch.device("mps")
    b, r, h, d = 1, 4, 4, 64
    q_shape = (b, r, sq, h, d) if layout == "BNSHD" else (b, r, h, sq, d)
    kv_shape = (b, r, sk, h, d) if layout == "BNSHD" else (b, r, h, sk, d)
    q = (torch.randn(q_shape, device=dev) * 0.5).to(dtype)
    k = (torch.randn(kv_shape, device=dev) * 0.5).to(dtype)
    v = (torch.randn(kv_shape, device=dev) * 0.5).to(dtype)
    bias = torch.randn((b, 1, h, sq, sk), device=dev, dtype=torch.float32) * 0.3
    mask = (torch.rand((b, r, 1, 1, sk), device=dev) > 0.25).float()
    mask[0, 0] = 0.0
    w_out = torch.randn(q_shape, device=dev, dtype=torch.float32) * 0.25

    def run(fb: bool):
        xs = [t.detach().clone().requires_grad_(True) for t in (q, k, v, bias)]
        out = hpt.triangle_attention(xs[0], xs[1], xs[2], xs[3], mask=mask, layout=layout, fallback=fb)
        (out.float() * w_out).sum().backward()
        return [t.grad for t in xs]

    gm = run(False)
    assert dq_calls[0] == 1 and dkdv_calls[0] == 1
    gr = run(True)
    for a, b_ in zip(gm, gr, strict=True):
        assert a is not None and b_ is not None
        np.testing.assert_allclose(a.float().cpu().numpy(), b_.float().cpu().numpy(), atol=tol, rtol=tol)
