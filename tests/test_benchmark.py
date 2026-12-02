"""Regression tests for the benchmark CLI, telemetry sanitization, and publishing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from highpairformer import benchmark
from tests.conftest import requires_mlx_metal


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


def test_publish_benchmark_posts_json(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class _FakeResp:
        status = 201

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps({"id": "abc123", "url": "https://highpairformer.revanta.xyz/benchmarks/abc123"}).encode()

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr(benchmark.urllib.request, "urlopen", _fake_urlopen)
    payload = benchmark.build_payload(
        system_info={"chip": "Apple M1 Max", "hardware_profiler": {"chip_type": "Apple M1 Max"}},
        config={"tokens": [128]},
        results=[],
        summary={"geometric_mean_speedup": 2.5},
    )
    resp = benchmark.publish_benchmark(payload)
    assert resp["id"] == "abc123"
    assert captured["url"] == benchmark.DEFAULT_ENDPOINT
    assert captured["method"] == "POST"
    assert captured["body"]["schema_version"] == benchmark.SCHEMA_VERSION
    assert "serial_number" not in json.dumps(captured["body"])


@pytest.mark.parametrize("dtype", ["bf16", "bfloat16"])
def test_benchmark_cli_rejects_bfloat16(dtype: str) -> None:
    with pytest.raises(SystemExit) as error:
        benchmark.main(["--dtypes", dtype])
    assert error.value.code == 2


@requires_mlx_metal
@pytest.mark.parametrize(
    ("args", "expected_dtypes"),
    [
        ([], ["fp32", "fp16"]),
        (["--quick"], ["fp32", "fp16"]),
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
    # Default run includes GPU reference comparison and skips CPU unless requested.
    assert all("reference_median_ms" in r and "cpu_median_ms" not in r for r in results)
