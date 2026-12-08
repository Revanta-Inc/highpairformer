"""Regression tests for the benchmark CLI, telemetry sanitization, and publishing."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

import pytest

from highpairformer import benchmark
from tests.conftest import requires_mlx_metal, requires_tensorops


def _result_rows(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [rec for line in lines if (rec := json.loads(line))["type"] == "result"]


def test_sanitize_hardware_profile_strips_identifiers() -> None:
    raw = {
        "_name": "hardware_overview",
        "chip_type": "Apple M1 Max",
        "machine_model": "MacBookPro18,2",
        "machine_name": "MacBook Pro",
        "number_processors": "proc 10:8:2",
        "physical_memory": "64 GB",
        "serial_number": "C02SECRET1234",
        "platform_UUID": "11111111-2222-3333-4444-555555555555",
        "provisioning_UDID": "00008103-000000000000001E",
        "activation_lock_status": "activation_lock_enabled",
        "nested": {"board_serial": "SECRET_BOARD", "custom_uuid": "SECRET_UUID", "keep": "ok"},
    }
    clean = benchmark.sanitize_hardware_profile(raw)
    serialized = json.dumps(clean)
    assert "C02SECRET1234" not in serialized
    assert "11111111-2222-3333-4444-555555555555" not in serialized
    assert "00008103-000000000000001E" not in serialized
    assert "SECRET_BOARD" not in serialized
    assert "SECRET_UUID" not in serialized
    assert clean["chip_type"] == "Apple M1 Max"
    assert clean["nested"] == {"keep": "ok"}


def test_hash_hardware_uuid_scrypt_deterministic() -> None:
    u = "11111111-2222-3333-4444-555555555555"
    h1 = benchmark.hash_hardware_uuid(u)
    h2 = benchmark.hash_hardware_uuid(f"  {u.upper()} ")
    h3 = benchmark.hash_hardware_uuid("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
    assert h1 is not None and len(h1) == 32
    assert h1 == h2
    assert h1 != h3
    assert u not in h1
    assert benchmark.hash_hardware_uuid(None) is None
    assert benchmark.hash_hardware_uuid("   ") is None


def test_parse_compare_flag() -> None:
    assert benchmark.parse_compare("reference,cpu") == (True, True)
    assert benchmark.parse_compare("reference") == (True, False)
    assert benchmark.parse_compare("cpu") == (False, True)
    assert benchmark.parse_compare("none") == (False, False)
    assert benchmark.parse_compare("") == (False, False)
    with pytest.raises(ValueError, match="invalid --compare"):
        benchmark.parse_compare("reference,bogus")
    assert benchmark._parse_cpu_cores("proc 10:0:8:2") == {"total": 10, "performance": 8, "efficiency": 2}
    assert benchmark._parse_cpu_cores("proc 10:8:2") == {"total": 10, "performance": 8, "efficiency": 2}


def test_low_power_mode_parsing_and_warning(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert benchmark.parse_low_power_mode(" lowpowermode         1\n") is True
    assert benchmark.parse_low_power_mode(" lowpowermode         0\n") is False
    assert benchmark.parse_low_power_mode("unrelated output") is None
    assert benchmark.parse_power_source("Now drawing from 'AC Power'\n") == "AC Power"

    monkeypatch.setattr(
        benchmark,
        "collect_system_info",
        lambda: {
            "chip": "Apple M1 Max",
            "gpu_cores": 32,
            "memory_gb": 64.0,
            "os_version": "15.0",
            "low_power_mode": True,
            "hardware_profiler": {"chip_type": "Apple M1 Max"},
        },
    )
    monkeypatch.setattr(
        benchmark,
        "run_benchmarks",
        lambda **_: (
            [{"op": "triangle_attention", "tflops": 2.0, "median_ms": 1.0}],
            {"total_cases": 1, "peak_tflops": 2.0},
        ),
    )
    called_publish = False

    def _forbid_publish(*_a: Any, **_kw: Any) -> dict[str, Any]:
        nonlocal called_publish
        called_publish = True
        return {}

    monkeypatch.setattr(benchmark, "publish_benchmark", _forbid_publish)
    rc = benchmark.main(["--quick", "--tokens", "64", "--repeats", "1", "--warmup", "0"])
    assert rc == 0
    assert not called_publish
    captured = capsys.readouterr()
    assert "Low Power Mode is ON" in captured.err


def _decompress_zstd(data: bytes) -> bytes:
    try:
        import compression.zstd as std_zstd  # type: ignore[import-not-found]
    except ImportError:
        import zstandard

        return bytes(zstandard.ZstdDecompressor().decompress(data))
    return bytes(std_zstd.decompress(data))


def test_publish_benchmark_posts_jsonl(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeResp:
        status = 201

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps(
                {
                    "id": "b-01hxyz00000000000000000000",
                    "key": "highpairformer/b-01hxyz00000000000000000000.jsonl",
                }
            ).encode()

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        text = _decompress_zstd(req.data).decode("utf-8")
        captured["raw_text"] = text
        captured["lines"] = [json.loads(line) for line in text.splitlines()]
        captured["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr(benchmark.urllib.request, "urlopen", _fake_urlopen)
    payload = benchmark.build_payload(
        system_info={"chip": "Apple M1 Max", "hardware_profiler": {"chip_type": "Apple M1 Max"}},
        config={"tokens": [128]},
        results=[{"op": "triangle_attention", "median_ms": 1.25}],
        summary={"geometric_mean_speedup": 2.5},
    )
    resp = benchmark.publish_benchmark(payload)
    assert resp["id"] == "b-01hxyz00000000000000000000"
    assert captured["url"] == "https://bench.revanta.bio/v1/highpairformer"
    assert captured["method"] == "POST"
    assert captured["headers"]["content-encoding"] == "zstd"
    assert captured["headers"]["content-type"] == "application/x-ndjson"
    assert [line["type"] for line in captured["lines"]] == ["meta", "result", "summary"]
    assert captured["lines"][0]["schema_version"] == benchmark.SCHEMA_VERSION
    assert captured["lines"][1]["op"] == "triangle_attention"
    assert captured["lines"][2]["geometric_mean_speedup"] == 2.5


@pytest.mark.parametrize(
    "argv",
    [
        ["--dtypes", "bfloat16"],
        ["--compare-attention-backends", "--dtypes", "fp32"],
        ["--compare-query-tiles", "--dtypes", "fp8"],
        ["--compare-query-tiles", "--compare-attention-backends"],
    ],
)
def test_benchmark_cli_rejects_invalid_args(tmp_path: Path, argv: list[str]) -> None:
    out = tmp_path / "results.jsonl"
    with pytest.raises(SystemExit) as error:
        benchmark.main([*argv, "--output", str(out)])
    assert error.value.code == 2
    assert not out.exists()


def test_d64_fp32_simd_dispatch() -> None:
    from highpairformer.kernels.metal._attention import simd_attention_tile

    for stats in (False, True):
        for width, dtype, sq, expected in [
            (64, "float", 64, 64), (64, "float", 512, 64),
            (64, "float", 63, 16), (63, "float", 512, 16), (64, "half", 512, 32), (64, "bfloat", 512, 32),
        ]:
            tile = simd_attention_tile(width, dtype, sq, stats=stats)
            assert (tile.queries_per_threadgroup, tile.keys_per_tile) == (expected, 16 if dtype == "half" else 32)
        for dtype in ("float", "half", "bfloat"):
            tile = simd_attention_tile(32, dtype, 256, stats=stats, register_q=False)
            assert (tile.queries_per_threadgroup, tile.keys_per_tile) == (64, 32)
            reg_tile = simd_attention_tile(32, dtype, 256, stats=stats, register_q=True)
            assert (reg_tile.queries_per_threadgroup, reg_tile.keys_per_tile) == (64, 32)


def test_apple_gpu_capability_classification() -> None:
    from highpairformer.kernels.metal._device import apple_gpu_capabilities, apple_gpu_generation

    assert apple_gpu_generation("applegpu_g13s") == 1
    assert apple_gpu_generation("applegpu_g14g") == 2
    assert apple_gpu_generation("applegpu_g15s") == 3
    assert apple_gpu_generation("Apple M1 Max") == 1
    assert apple_gpu_generation("Apple M2 Pro") == 2
    assert apple_gpu_generation("Apple M4") == 4
    assert apple_gpu_generation("") is None
    assert apple_gpu_generation("unknown") is None

    for name in ("applegpu_g13s", "applegpu_g14g", "Apple M1", "Apple M2 Max", None):
        caps = apple_gpu_capabilities(name)
        assert not caps.dynamic_caching

    for name in ("applegpu_g15s", "applegpu_g17g", "Apple M3", "Apple M5"):
        caps = apple_gpu_capabilities(name)
        assert caps.dynamic_caching


@requires_mlx_metal
def test_triattn_dispatch_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    from highpairformer.kernels.metal._device import apple_gpu_capabilities
    from highpairformer.mlx import _metal, _tensorops, triattn, trimul
    from highpairformer.mlx.swiglu import _swiglu_backend

    with monkeypatch.context() as patch:
        patch.setattr(_tensorops, "supported_os", lambda: True)
        patch.setattr(mx.metal, "is_nax_available", lambda: True)
        assert not triattn._use_tensorops(mx.float16, "auto", 32)
        assert triattn._use_tensorops(mx.float16, "auto", 48)
        assert triattn._use_tensorops(mx.float16, "auto", 64)
        assert triattn._use_tensorops(mx.float16, "tensorops", 32)

        cases = (("applegpu_g13s", True), ("applegpu_g14g", True), ("applegpu_g15s", False), (None, False))
        for arch, expect_reg_q in cases:
            caps = apple_gpu_capabilities(arch)
            patch.setattr(_metal, "gpu_capabilities", lambda c=caps: c)
            tile = triattn._attention_tile(32, mx.bfloat16, 64, tensorops=False)
            assert tile.register_q is expect_reg_q
            expected_fp32 = "metal_fused_project" if expect_reg_q else "metal_pack"
            assert trimul._trimul_backend(mx.float32, 64, 128) == expected_fp32
            expected_bf16 = (
                "metal_fused_bf16" if caps.dynamic_caching else expected_fp32
            )
            assert trimul._trimul_backend(mx.bfloat16, 64, 128) == expected_bf16

    assert _swiglu_backend(mx.float16, 32 * 32, 64, 256) == "metal_gate"
    assert _swiglu_backend(mx.float16, 256 * 256, 128, 512) == "metal_fused_fp16"
    assert _swiglu_backend(mx.float16, 256 * 256, 256, 1024) == "metal_gate"

    out = tmp_path / "small.jsonl"
    assert benchmark.main([
        "--tokens", "32", "--pair-widths", "64", "--dtypes", "fp16",
        "--warmup", "0", "--repeats", "1", "--compare", "none", "--jsonl", "--output", str(out),
    ]) == 0
    rows = _result_rows(out)
    swiglu_rows = [r for r in rows if r["op"] == "swiglu_transition"]
    assert swiglu_rows and all(r["backend"] == "metal_gate" for r in swiglu_rows)


@requires_mlx_metal
def test_query_tile_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from highpairformer.mlx import triattn

    original = triattn._attention_kernel
    calls = []

    def kernel(*, stats=True):
        dispatch = original(stats=stats)

        def trace(*, inputs, template, **kwargs):
            geometry = dict(template)
            calls.append((tuple(map(id, inputs)), geometry["BQ"], geometry["BK"]))
            return dispatch(inputs=inputs, template=template, **kwargs)

        return trace

    monkeypatch.setattr(triattn, "_attention_kernel", kernel)
    out = tmp_path / "tiles.jsonl"
    assert benchmark.main([
        "--compare-query-tiles", "--tokens", "65", "--warmup", "0", "--repeats", "3", "--jsonl", "--output", str(out),
    ]) == 0
    assert capsys.readouterr().out == out.read_text()
    meta, row, summary = [json.loads(line) for line in out.read_text().splitlines()]
    assert meta["config"]["dtypes"] == ["fp32"] and meta["config"]["compare_query_tiles"]
    assert meta["config"]["compare_reference"] is False
    assert summary["total_cases"] == 1 and row["variant"] == "d64_bnshd" and row["dtype"] == "fp32"
    assert row["params"]["heads"] == 4 and row["params"]["head_width"] == 64
    assert {key for _, _, key in calls} == {32}
    assert len({inputs for inputs, _, _ in calls}) == 1
    assert [bq for _, bq, _ in calls[:9]] == [16, 32, 64, 32, 64, 16, 64, 16, 32]
    timings = row["query_tiles"]
    selected = row["params"]["attention_tiles"]["simd"]["queries_per_threadgroup"]
    assert selected == 64
    assert row["median_ms"] == timings[str(selected)]["median_ms"]
    assert set(timings) == {"16", "32", "64"}
    for result in timings.values():
        assert len(result["samples_ms"]) == 3
        pairs = zip(timings["16"]["samples_ms"], result["samples_ms"], strict=True)
        assert result["paired_speedup_vs_bq16"] == round(median(old / new for old, new in pairs), 3)
        assert max(result["max_abs_diff_vs_bq16"].values()) < 1e-5


@requires_mlx_metal
def test_attention_comparison_reports_os_minimum(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from highpairformer.mlx import _tensorops

    monkeypatch.setattr(_tensorops, "supported_os", lambda: False)
    monkeypatch.setattr(benchmark.platform, "mac_ver", lambda: ("26.2", ("", "", ""), "arm64"))
    with pytest.raises(SystemExit) as error:
        benchmark.main(["--compare-attention-backends"])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "requires macOS 26.3 or later" in message and "detected macOS 26.2" in message


def test_kernel_errors_other_than_compilation_propagate() -> None:
    failure = RuntimeError("device out of memory")

    def fail():
        raise failure

    with pytest.raises(RuntimeError) as error:
        benchmark._evaluate_kernel("metal_tensorops", fail)
    assert error.value is failure


@requires_mlx_metal
@requires_tensorops
@pytest.mark.parametrize("tokens", [32, 33])
def test_attention_backend_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, tokens: int) -> None:
    import mlx.core as mx

    import highpairformer.mlx as hp

    dispatch = hp.triangle_attention
    calls = {}

    def trace(q, k, v, bias, mask, **kwargs):
        if q.dtype == mx.float16 and not kwargs["fallback"]:
            # Retain each input set so its identity can also check the block's two attention calls.
            tensors = (q, k, v, bias, mask)
            _, order = calls.setdefault(tuple(map(id, tensors)), (tensors, []))
            order.append(kwargs["backend"])
        return dispatch(q, k, v, bias, mask, **kwargs)

    monkeypatch.setattr(hp, "triangle_attention", trace)
    out = tmp_path / "paired.jsonl"
    assert benchmark.main([
        "--compare-attention-backends", "--tokens", str(tokens), "--pair-widths", "128",
        "--warmup", "0", "--repeats", "3", "--jsonl", "--output", str(out),
    ]) == 0
    assert capsys.readouterr().out == out.read_text()
    meta, *rows, summary = [json.loads(line) for line in out.read_text().splitlines()]
    assert meta["config"]["compare_attention_backends"] and not meta["config"]["compare_reference"]
    hashes = meta["package"]["attention_shader_sha256"]
    assert set(hashes) == {"simd", "tensorops"} and all(len(value) == 64 for value in hashes.values())
    assert {r["op"] for r in rows} == {"triangle_attention", "pairformer_block"}
    assert summary["total_cases"] == len(rows) == 10
    assert len(calls) == 5
    alternating = ["tensorops", "simd", "simd", "tensorops", "tensorops", "simd"]
    orders = [order for _, order in calls.values()]
    assert sum(order[:6] == alternating for order in orders) == 4
    assert sum(order[:12] == [name for name in alternating for _ in range(2)] for order in orders) == 1
    for row in rows:
        tiles = row["params"]["attention_tiles"]
        assert tiles["simd"]["queries_per_simdgroup"] == 8
        if row["dtype"] == "fp32":
            assert row["backend"].endswith("metal_simd") and set(tiles) == {"simd"}
            assert "simd" not in row and "samples_ms" not in row
        else:
            assert row["backend"].endswith("metal_tensorops") and tiles["tensorops"]["full_tiles"] == (tokens == 32)
            tensor_tile = tiles["tensorops"]
            assert tensor_tile["msl_version"] >= 400
            assert not tensor_tile["stages_qk_inputs"] and not tensor_tile["stages_v_input"]
            assert all(isinstance(tensor_tile[k], bool) for k in (
                "row_max_in_registers", "rescale_in_registers", "probabilities_in_registers",
            ))
            assert len(row["simd"]["samples_ms"]) == len(row["samples_ms"]) == 3
            pairs = zip(row["simd"]["samples_ms"], row["samples_ms"], strict=True)
            assert row["paired_speedup_vs_simd"] == round(median(s / t for s, t in pairs), 3)
            assert max(row["max_abs_diff_vs_simd"].values()) < 0.02


@requires_mlx_metal
@requires_tensorops
@pytest.mark.parametrize(("fail_probe", "label"), [(True, "TensorOps layout probe"), (False, "metal_tensorops")])
def test_attention_comparison_explains_metal_compile_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], fail_probe: bool, label: str
) -> None:
    import mlx.core as mx

    from highpairformer.mlx import _tensorops

    original = _tensorops.kernel

    def kernel(*, probe: bool = False):
        if probe != fail_probe:
            return original(probe=probe)
        return mx.fast.metal_kernel(
            name="hpf_test_compile_failure",
            input_names=["q", "k", "v", "bias", "keep", "scale"],
            output_names=["layout_info"] if probe else ["out", "lse", "amax"],
            source="#warning hpf_test_unused\n#error hpf_test_compiler_error\n",
        )

    monkeypatch.setattr(_tensorops, "kernel", kernel)
    monkeypatch.setattr(benchmark, "collect_system_info", lambda: {
        "chip": "Apple M3", "os_version": "26.7", "nax_available": False,
    })
    rc = benchmark.main([
        "--compare-attention-backends", "--dtypes", "fp16", "--tokens", "32",
        "--warmup", "0", "--repeats", "1", "--jsonl",
    ])
    captured = capsys.readouterr()
    assert rc == 1
    assert "Apple M3 (macOS 26.7)" in captured.err and label in captured.err
    assert "hpf_test_compiler_error" in captured.err and "hpfbench --dtypes fp16" in captured.err
    assert "hpf_test_unused" not in captured.err and "Traceback" not in captured.err
    assert [json.loads(line)["type"] for line in captured.out.splitlines()] == ["meta"]


@requires_mlx_metal
@pytest.mark.parametrize(
    ("args", "expected_dtypes"),
    [
        ([], ["fp32", "fp16"]),
        (["--dtypes", "fp16"], ["fp16"]),
    ],
)
def test_benchmark_cli_smoke_end_to_end(tmp_path: Path, args: list[str], expected_dtypes: list[str]) -> None:
    out_file = tmp_path / "bench.jsonl"
    rc = benchmark.main(
        [
            *args,
            "--tokens",
            "64",
            "--pair-widths",
            "128",
            "--repeats",
            "1",
            "--warmup",
            "0",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    records = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert records[0]["type"] == "meta"
    assert records[-1]["type"] == "summary"
    meta = records[0]
    results = records[1:-1]
    assert all(r["type"] == "result" for r in results)
    assert meta["schema_version"] == benchmark.SCHEMA_VERSION
    assert meta["config"]["tokens"] == [64]
    assert meta["config"]["dtypes"] == expected_dtypes
    assert {r["dtype"] for r in results} == set(expected_dtypes)
    assert list(records[-1]["pairformer_block_ms"]) == expected_dtypes
    assert meta["system"]["chip"]
    assert "gpu_generation" in meta["system"] and "dynamic_caching" in meta["system"]
    assert "hardware_profiler" not in meta["system"]
    hw_uuid_hash = meta["system"]["hardware_uuid_hash"]
    assert isinstance(hw_uuid_hash, str) and len(hw_uuid_hash) == 32
    serialized = json.dumps(meta).lower()
    assert "serial_number" not in serialized
    assert "platform_uuid" not in serialized
    assert "provisioning_udid" not in serialized
    ops = {r["op"] for r in results}
    assert ops == {
        "triangle_attention",
        "biased_attention",
        "triangle_multiplicative_update",
        "swiglu_transition",
        "pairformer_block",
    }
    assert all("attention_tiles" in r["params"] for r in results if r["op"] == "biased_attention")
    # Default run uses --compare none to avoid reference/CPU overhead.
    assert all("reference_median_ms" not in r and "cpu_median_ms" not in r for r in results)


@requires_mlx_metal
def test_benchmark_cli_bf16_ops_and_compare_reference(tmp_path: Path) -> None:
    out_file = tmp_path / "bf16_ref.jsonl"
    rc = benchmark.main([
        "--dtypes", "bf16", "--ops", "triangle_attention", "--compare", "reference",
        "--tokens", "32", "--warmup", "0", "--repeats", "1", "--output", str(out_file),
    ])
    assert rc == 0
    rows = _result_rows(out_file)
    assert rows and {r["op"] for r in rows} == {"triangle_attention"}
    assert {r["dtype"] for r in rows} == {"bf16"}
    assert all("reference_median_ms" in r and "cpu_median_ms" not in r for r in rows)

    tile_out = tmp_path / "fp16_tiles.jsonl"
    rc = benchmark.main([
        "--compare-query-tiles", "--dtypes", "fp16",
        "--tokens", "33", "--warmup", "0", "--repeats", "1", "--output", str(tile_out),
    ])
    assert rc == 0
    tile_rows = _result_rows(tile_out)
    assert len(tile_rows) == 1 and tile_rows[0]["variant"] == "af3_bnshd"
    assert set(tile_rows[0]["query_tiles"]) == {"16", "32", "64"}


@requires_mlx_metal
def test_benchmark_cli_jax_runtime_op(tmp_path: Path) -> None:
    out_file = tmp_path / "jax_rt.jsonl"
    rc = benchmark.main([
        "--ops", "jax_runtime", "--dtypes", "bf16", "--tokens", "32",
        "--pair-widths", "64", "--warmup", "0", "--repeats", "1", "--output", str(out_file),
    ])
    assert rc == 0
    rows = _result_rows(out_file)
    assert {r["op"] for r in rows} == {"jax_runtime"}
    assert {r["variant"] for r in rows} == {
        "prng_bits_u8_c64",
        "searchsorted_63bins",
        "dot_f32_c64",
        "layernorm_c1536",
        "biased_attn_bcast64",
        "triattn_out_only",
        "nested_scan_c64",
    }


@requires_mlx_metal
def test_benchmark_cli_backward_and_jax_training_ops(tmp_path: Path) -> None:
    bwd_out = tmp_path / "bwd.jsonl"
    rc = benchmark.main([
        "--backward", "--dtypes", "fp16", "--tokens", "32", "--pair-widths", "64",
        "--warmup", "0", "--repeats", "1", "--compare", "reference", "--output", str(bwd_out),
    ])
    assert rc == 0
    bwd_rows = _result_rows(bwd_out)
    assert {r["op"] for r in bwd_rows} == {
        "triangle_attention_bwd",
        "biased_attention_bwd",
        "triangle_multiplicative_update_bwd",
        "swiglu_transition_bwd",
    }
    assert all("reference_median_ms" in r and r["median_ms"] > 0 for r in bwd_rows)

    jax_out = tmp_path / "jax_train.jsonl"
    rc = benchmark.main([
        "--ops", "jax_training", "--dtypes", "bf16", "--tokens", "32", "--pair-widths", "64",
        "--warmup", "0", "--repeats", "1", "--compare", "reference", "--output", str(jax_out),
    ])
    assert rc == 0
    jax_rows = _result_rows(jax_out)
    assert {r["op"] for r in jax_rows} == {"jax_training"}
    assert {r["variant"] for r in jax_rows} == {
        "triattn_vg_bnshd",
        "swiglu_vg_c64",
        "trimul_vg_outgoing_c64",
        "ckpt_scan_4l_c64",
    }
    assert all("reference_median_ms" in r and r["median_ms"] > 0 for r in jax_rows)
