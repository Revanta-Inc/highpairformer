"""CLI benchmark suite for highpairformer Metal/MLX and CUDA/JAX (``cueq``) backends with opt-in publishing.

Invoke via ``uvx --from "highpairformer[mlx]" hpfbench`` on Apple Silicon or
``hpfbench`` on CUDA/JAX (auto-detects ``cueq`` / ``cuda`` / ``mlx``).
Runs real-world biomolecular pairformer shapes (Boltz-2, AlphaFold3, ESMFold2,
and Protenix-v2), collects sanitized hardware metadata, warns when macOS Low
Power Mode is enabled, and optionally publishes results to
``https://bench.revanta.bio/v1/highpairformer`` with ``--publish``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

DEFAULT_ENDPOINT = "https://bench.revanta.bio/v1/highpairformer"
SCHEMA_VERSION = 1
MLX_DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
DEFAULT_DTYPES = ("fp32", "fp16")
DEFAULT_JAX_DTYPES = ("bf16", "fp16")
BACKEND_CHOICES = ("auto", "mlx", "jax")
DEFAULT_OPS = (
    "triangle_attention",
    "biased_attention",
    "triangle_multiplicative_update",
    "swiglu_transition",
    "pairformer_block",
)
BACKWARD_OPS = (
    "triangle_attention_bwd",
    "biased_attention_bwd",
    "triangle_multiplicative_update_bwd",
    "swiglu_transition_bwd",
)
OP_CHOICES = (
    *DEFAULT_OPS,
    *BACKWARD_OPS,
    "jax_runtime",
    "jax_training",
)

# Real-world biomolecular pairformer profiles matching Boltz-2, AF3, ESMFold2, and Protenix-v2.
TRIATTN_PROFILES: tuple[tuple[str, int, int, str], ...] = (
    ("af3_bnshd", 4, 32, "BNSHD"),       # Boltz-2 / AF3 pairformer (c_z=128), native layout
    ("af3_bnhsd", 4, 32, "BNHSD"),       # Boltz-2 / AF3 pairformer (c_z=128), cueq default layout
    ("wide_bnshd", 8, 32, "BNSHD"),      # ESMFold2 / Protenix-v2 wide pairformer (c_z=256)
    ("d64_bnshd", 4, 64, "BNSHD"),       # Wider head dim (DP=64 Metal tile)
)
BIASED_ATTN_PROFILES: tuple[tuple[str, int, int], ...] = (
    ("single_384", 16, 24),              # Boltz-2 / AF3 single stream (c_s=384)
    ("diff_768", 16, 48),                # ESMFold2 / Protenix-v2 diffusion transformer (c_token=768)
    ("msa_256", 8, 32),                  # ESMFold2 / AF3 MSA attention
)
PAIRFORMER_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "name": "boltz2",
        "pair_width": 128,
        "pair_heads": 4,
        "pair_head_width": 32,
        "single_heads": 16,
        "single_head_width": 24,
        "transition_mult": 4,
    },
    {
        "name": "esmfold2",
        "pair_width": 256,
        "pair_heads": 8,
        "pair_head_width": 32,
        "single_heads": 16,
        "single_head_width": 48,
        "transition_mult": 4,
    },
    {
        "name": "opendde_v1",
        "pair_width": 384,
        "pair_heads": 12,
        "pair_head_width": 32,
        "single_heads": 16,
        "single_head_width": 24,
        "transition_mult": 4,
    },
    {
        "name": "opendde_v2",
        "pair_width": 512,
        "pair_heads": 16,
        "pair_head_width": 32,
        "single_heads": 16,
        "single_head_width": 32,
        "transition_mult": 4,
    },
)

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "_name",
        "activation_lock_status",
        "model_number",
        "platform_UUID",
        "provisioning_UDID",
        "serial_number",
    }
)
_SENSITIVE_KEY_SUBSTRINGS = ("serial", "uuid", "udid", "mac_address", "ethernet")


def _package_version() -> str:
    try:
        return importlib.metadata.version("highpairformer")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0+dev"


def _is_sensitive_key(key: str) -> bool:
    if key in _SENSITIVE_KEY_EXACT:
        return True
    low = key.lower()
    return any(tok in low for tok in _SENSITIVE_KEY_SUBSTRINGS)


_HARDWARE_UUID_SALT = b"highpairformer:hardware_uuid:v1"


def hash_hardware_uuid(raw_uuid: str | None) -> str | None:
    """Derive a deterministic scrypt hash of macOS Hardware UUID (``platform_UUID``).

    Uses a domain-separated fixed salt so repeated runs from the same Mac
    deduplicate reliably without exposing the raw ``Hardware UUID`` from
    ``system_profiler SPHardwareDataType``.
    """
    if not raw_uuid or not raw_uuid.strip():
        return None
    normalized = raw_uuid.strip().lower().encode("utf-8")
    return hashlib.scrypt(normalized, salt=_HARDWARE_UUID_SALT, n=16384, r=8, p=1, dklen=16).hex()


def sanitize_hardware_profile(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a ``system_profiler`` dictionary stripped of serials and UUIDs."""
    cleaned: dict[str, Any] = {}
    for key, value in raw.items():
        if _is_sensitive_key(key):
            continue
        if isinstance(value, dict):
            cleaned[key] = sanitize_hardware_profile(value)
        elif isinstance(value, list):
            cleaned[key] = [sanitize_hardware_profile(item) if isinstance(item, dict) else item for item in value]
        else:
            cleaned[key] = value
    return cleaned


def _run_cmd(cmd: list[str], *, timeout: float = 10.0) -> str | None:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


def _parse_cpu_cores(raw: str | None) -> dict[str, int] | None:
    if not raw:
        return None
    # macOS 26+ formats `number_processors` as "proc total:super:perf:eff" (e.g. "proc 10:0:8:2");
    # earlier macOS uses "proc total:perf:eff" (e.g. "proc 10:8:2").
    match4 = re.search(r"(\d+):(\d+):(\d+):(\d+)", raw)
    if match4:
        out = {
            "total": int(match4.group(1)),
            "performance": int(match4.group(3)),
            "efficiency": int(match4.group(4)),
        }
        if int(match4.group(2)) > 0:
            out["super"] = int(match4.group(2))
        return out
    match3 = re.search(r"(\d+):(\d+):(\d+)", raw)
    if match3:
        return {
            "total": int(match3.group(1)),
            "performance": int(match3.group(2)),
            "efficiency": int(match3.group(3)),
        }
    match1 = re.search(r"(\d+)", raw)
    if match1:
        return {"total": int(match1.group(1))}
    return None


def _parse_memory_gb(raw: str | None) -> float | None:
    if not raw:
        return None
    match = re.search(r"([\d.]+)\s*(TB|GB|MB)", raw, re.IGNORECASE)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2).upper()
    if unit == "TB":
        return val * 1024.0
    if unit == "MB":
        return val / 1024.0
    return val


def parse_low_power_mode(pmset_output: str | None) -> bool | None:
    """Parse ``lowpowermode`` from ``pmset -g`` output."""
    if not pmset_output:
        return None
    match = re.search(r"\blowpowermode\s+(\d+)", pmset_output)
    if not match:
        return None
    return match.group(1) != "0"


def parse_power_source(pmset_batt_output: str | None) -> str | None:
    """Parse AC vs Battery power source from ``pmset -g batt`` output."""
    if not pmset_batt_output:
        return None
    match = re.search(r"Now drawing from '([^']+)'", pmset_batt_output)
    return match.group(1) if match else None


def _resolve_backend(backend: str = "auto") -> str:
    """Resolve ``'auto'`` to ``'mlx'`` (Apple Silicon Metal) or ``'jax'`` (CUDA/``cueq``/XLA)."""
    if backend in ("mlx", "jax"):
        return backend
    if backend != "auto":
        raise ValueError(f"invalid --backend {backend!r} (expected auto, mlx, or jax)")
    if sys.platform == "darwin":
        try:
            from highpairformer.mlx import available as mlx_available

            if mlx_available():
                return "mlx"
        except Exception:
            pass
    try:
        import jax  # noqa: F401

        return "jax"
    except ImportError:
        return "mlx"


def _collect_jax_system_info() -> dict[str, Any]:
    """Collect sanitized CUDA/JAX hardware, OS, GPU, and backend metadata."""
    gpu_name: str | None = None
    gpu_mem_gb: float | None = None
    gpu_arch: str | None = None
    cuda_driver: str | None = None

    smi = _run_cmd(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"]
    )
    if smi:
        parts = [p.strip() for p in smi.strip().splitlines()[0].split(",")]
        if len(parts) >= 4:
            gpu_name = parts[0] or None
            with contextlib.suppress(ValueError):
                gpu_mem_gb = round(float(parts[1]) / 1024.0, 1)
            gpu_arch = f"sm_{parts[2].replace('.', '')}" if parts[2] else None
            cuda_driver = parts[3] or None

    backend_name: str | None = None
    jax_platform: str | None = None
    try:
        import jax

        import highpairformer.jax as hpf_jax

        dev = jax.devices()[0]
        jax_platform = getattr(dev, "platform", None)
        gpu_name = gpu_name or getattr(dev, "device_kind", None)
        backend_name = hpf_jax.active_backend() or jax_platform
    except Exception:
        pass

    host_mem_gb: float | None = None
    with contextlib.suppress(AttributeError, OSError, ValueError):
        pages, page_size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            host_mem_gb = round((pages * page_size) / (1024**3), 1)
    cpu_total = os.cpu_count()
    return {
        "hardware_uuid_hash": None,
        "chip": gpu_name or platform.processor() or "Unknown GPU",
        "machine_name": None,
        "machine_model": platform.machine(),
        "cpu_cores": {"total": cpu_total} if cpu_total else None,
        "gpu_cores": None,
        "gpu_architecture": gpu_arch,
        "gpu_generation": None,
        "dynamic_caching": None,
        "metal_family": None,
        "nax_available": None,
        "cuda_driver": cuda_driver,
        "backend": backend_name,
        "jax_platform": jax_platform,
        "memory_gb": gpu_mem_gb if gpu_mem_gb is not None else host_mem_gb,
        "host_memory_gb": host_mem_gb,
        "max_recommended_working_set_gb": gpu_mem_gb,
        "os_version": f"{platform.system()} {platform.release()}",
        "os_build": None,
        "low_power_mode": None,
        "power_source": None,
    }


def collect_system_info() -> dict[str, Any]:
    """Collect sanitized hardware, OS, GPU, and power metadata for Apple Silicon or CUDA/JAX hosts."""
    if sys.platform != "darwin":
        return _collect_jax_system_info()
    hw_raw: dict[str, Any] = {}
    hw_out = _run_cmd(["system_profiler", "SPHardwareDataType", "-json"])
    if hw_out:
        try:
            items = json.loads(hw_out).get("SPHardwareDataType", [])
            if items and isinstance(items[0], dict):
                hw_raw = items[0]
        except json.JSONDecodeError:
            hw_raw = {}
    hw_clean = sanitize_hardware_profile(hw_raw)
    hardware_uuid_hash = hash_hardware_uuid(hw_raw.get("platform_UUID"))

    gpu_cores: int | None = None
    metal_family: str | None = None
    disp_out = _run_cmd(["system_profiler", "SPDisplaysDataType", "-json"])
    if disp_out:
        try:
            items = json.loads(disp_out).get("SPDisplaysDataType", [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                if gpu_cores is None and item.get("sppci_cores") is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        gpu_cores = int(item["sppci_cores"])
                if metal_family is None and item.get("spdisplays_mtlgpufamilysupport"):
                    metal_family = str(item["spdisplays_mtlgpufamilysupport"])
        except json.JSONDecodeError:
            pass

    gpu_arch: str | None = None
    max_ws_gb: float | None = None
    nax_available: bool | None = None
    device_name: str | None = None
    try:
        import mlx.core as mx

        info = mx.device_info()
        device_name = str(info.get("device_name", "")) or None
        gpu_arch = str(info.get("architecture", "")) or None
        max_ws = info.get("max_recommended_working_set_size")
        if isinstance(max_ws, (int, float)) and max_ws > 0:
            max_ws_gb = round(float(max_ws) / (1024**3), 2)
        if hasattr(mx.metal, "is_nax_available"):
            nax_available = bool(mx.metal.is_nax_available())
    except Exception:
        pass

    from highpairformer.kernels.metal._device import apple_gpu_capabilities

    caps = apple_gpu_capabilities(gpu_arch)
    os_version = platform.mac_ver()[0] or platform.release()
    os_build = (_run_cmd(["sw_vers", "-buildVersion"]) or "").strip() or None
    low_power_mode = parse_low_power_mode(_run_cmd(["pmset", "-g"]))
    power_source = parse_power_source(_run_cmd(["pmset", "-g", "batt"]))

    return {
        "hardware_uuid_hash": hardware_uuid_hash,
        "chip": hw_clean.get("chip_type") or device_name or platform.processor(),
        "machine_name": hw_clean.get("machine_name"),
        "machine_model": hw_clean.get("machine_model"),
        "cpu_cores": _parse_cpu_cores(hw_clean.get("number_processors")),
        "gpu_cores": gpu_cores,
        "gpu_architecture": gpu_arch,
        "gpu_generation": caps.generation,
        "dynamic_caching": caps.dynamic_caching,
        "metal_family": metal_family,
        "nax_available": nax_available,
        "memory_gb": _parse_memory_gb(hw_clean.get("physical_memory")),
        "max_recommended_working_set_gb": max_ws_gb,
        "os_version": os_version,
        "os_build": os_build,
        "low_power_mode": low_power_mode,
        "power_source": power_source,
    }


def _evaluate(output: Any) -> None:
    import mlx.core as mx

    arrays: list[Any] = []

    def _collect(value: Any) -> None:
        if isinstance(value, mx.array):
            arrays.append(value)
        elif isinstance(value, (tuple, list)):
            for item in value:
                _collect(item)

    _collect(output)
    if arrays:
        mx.eval(*arrays)
    else:
        mx.synchronize()


class _MetalCompileError(RuntimeError):
    """A shader failed to compile while running the named benchmark operation."""

    def __init__(self, kernel: str, reason: str) -> None:
        self.kernel = kernel
        super().__init__(f"{kernel}: {reason}")


def _evaluate_kernel(name: str, fn: Callable[[], Any]) -> Any:
    try:
        output = fn()
        _evaluate(output)
    except RuntimeError as exc:
        log = str(exc)
        if "unable to build metal library" not in log.lower():
            raise
        # Clang can emit many warnings before the diagnostic that stopped compilation.
        error = re.search(r"\b(?:fatal )?error:[ \t]*([^\n]+)", log, re.IGNORECASE)
        reason = error[1].strip() if error else log.strip()
        raise _MetalCompileError(name, reason) from exc
    return output


def _measure_cpu_median_ms(fn: Callable[[], Any], *, warmup: int, repeats: int) -> float:
    import mlx.core as mx

    with mx.stream(mx.cpu):
        for _ in range(warmup):
            _evaluate(fn())
        mx.synchronize()
        timings_ms: list[float] = []
        for _ in range(repeats):
            start = time.perf_counter()
            _evaluate(fn())
            timings_ms.append(1000.0 * (time.perf_counter() - start))
    return round(statistics.median(timings_ms), 3)


class _TimingStats(TypedDict):
    median_ms: float
    min_ms: float
    p95_ms: float
    peak_memory_mb: float
    samples_ms: NotRequired[list[float]]


def _measure_interleaved(
    fns: dict[str, Callable[[], Any]],
    *,
    warmup: int,
    repeats: int,
    measure_memory: set[str],
    paired: bool = False,
    keep_samples: bool = False,
) -> dict[str, _TimingStats]:
    """Interleave GPU contenders per repeat so thermal/clock drift affects all equally."""
    import mlx.core as mx

    names = tuple(fns)
    for name, fn in fns.items():
        for _ in range(warmup):
            _evaluate_kernel(name, fn)
    mx.synchronize()

    timings: dict[str, list[float]] = {name: [] for name in names}
    for idx in range(repeats):
        if paired:
            # Keep the two GPU backends adjacent even when a reference is also requested.
            order = names if idx % 2 == 0 else names[::-1]
        else:
            shift = idx % len(names)
            order = names[shift:] + names[:shift]
        for name in order:
            start = time.perf_counter()
            _evaluate_kernel(name, fns[name])
            timings[name].append(1000.0 * (time.perf_counter() - start))

    stats: dict[str, _TimingStats] = {}
    for name in names:
        peak_bytes = 0
        if name in measure_memory:
            mx.synchronize()
            mx.clear_cache()
            baseline = mx.get_active_memory()
            mx.reset_peak_memory()
            out = _evaluate_kernel(name, fns[name])
            peak_bytes = max(0, max(mx.get_peak_memory(), mx.get_active_memory()) - baseline)
            del out
            mx.synchronize()
            mx.clear_cache()
        sorted_t = sorted(timings[name])
        p95_idx = min(len(sorted_t) - 1, max(0, math.ceil(0.95 * len(sorted_t)) - 1))
        stats[name] = {
            "median_ms": round(statistics.median(sorted_t), 3),
            "min_ms": round(sorted_t[0], 3),
            "p95_ms": round(sorted_t[p95_idx], 3),
            "peak_memory_mb": round(peak_bytes / (1024**2), 2),
        }
        if paired or keep_samples:
            stats[name]["samples_ms"] = timings[name]
    return stats


def _max_abs_differences(names: tuple[str, ...], actual: Any, reference: Any) -> dict[str, float | None]:
    import mlx.core as mx

    differences = {}
    for name, x, y in zip(names, actual, reference, strict=True):
        delta = cast(float, mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32))).item())
        differences[name] = delta if math.isfinite(delta) else None
    return differences


class _BenchRuntime:
    """Thin MLX or JAX array/op adapter so every benchmark profile shares one implementation."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        if kind == "jax":
            import jax
            import jax.numpy as jnp

            import highpairformer.jax as hpf_jax
            from highpairformer.jax import _runtime as hpf_rt

            self._jax: Any = jax
            self._jnp: Any = jnp
            self._hpf_rt: Any = hpf_rt
            self._key = jax.random.PRNGKey(42)
            self.float32: Any = jnp.float32
            self.float16: Any = jnp.float16
            self.bfloat16: Any = jnp.bfloat16
            self.backend_name: str = hpf_jax.active_backend() or jax.default_backend()
            self.primary_fb: bool | None = None
            self.biased_attention: Callable[..., Any] = hpf_jax.biased_attention
            self.swiglu_transition: Callable[..., Any] = hpf_jax.swiglu_transition

            def _triattn(*a: Any, backend: str = "auto", **kw: Any) -> Any:
                del backend
                return hpf_jax.triangle_attention(*a, **kw)

            def _trimul(x: Any, *a: Any, residual: bool = False, **kw: Any) -> Any:
                out = hpf_jax.triangle_multiplicative_update(x, *a, **kw)
                return x + out if residual else out

            self.triangle_attention: Callable[..., Any] = _triattn
            self.triangle_multiplicative_update: Callable[..., Any] = _trimul
            self._trimul_be: Any = None
            self._swiglu_be: Any = None
        else:
            import mlx.core as mx

            from highpairformer.mlx import (
                available,
                biased_attention,
                swiglu_transition,
                triangle_attention,
                triangle_multiplicative_update,
            )
            from highpairformer.mlx.swiglu import _swiglu_backend
            from highpairformer.mlx.trimul import _trimul_backend

            if not available():
                raise RuntimeError("highpairformer benchmark requires an active Apple Silicon Metal GPU")
            mx.random.seed(42)
            self._mx: Any = mx
            self.float32 = mx.float32
            self.float16 = mx.float16
            self.bfloat16 = mx.bfloat16
            self.backend_name = "metal"
            self.primary_fb = False
            self.triangle_attention = triangle_attention
            self.biased_attention = biased_attention
            self.triangle_multiplicative_update = triangle_multiplicative_update
            self.swiglu_transition = swiglu_transition
            self._trimul_be = _trimul_backend
            self._swiglu_be = _swiglu_backend

    def dtype(self, name: str) -> Any:
        mod = self._jnp if self.kind == "jax" else self._mx
        return getattr(mod, MLX_DTYPES[name])

    def bias_dtype(self, dt: Any) -> Any:
        return self._hpf_rt.preferred_bias_dtype(dt) if self.kind == "jax" else self.float32

    def _next_key(self) -> Any:
        self._key, sub = self._jax.random.split(self._key)
        return sub

    def normal(self, shape: tuple[int, ...], dtype: Any) -> Any:
        if self.kind == "jax":
            return self._jax.random.normal(self._next_key(), shape, dtype=dtype)
        return self._mx.random.normal(shape, dtype=dtype)

    def uniform(self, low: float = 0.0, high: float = 1.0, shape: tuple[int, ...] = (), dtype: Any = None) -> Any:
        dt = self.float32 if dtype is None else dtype
        if self.kind == "jax":
            return self._jax.random.uniform(self._next_key(), shape, minval=low, maxval=high, dtype=dt)
        return self._mx.random.uniform(low, high, shape, dtype=dt)

    def ones(self, shape: tuple[int, ...], dtype: Any) -> Any:
        return (self._jnp if self.kind == "jax" else self._mx).ones(shape, dtype=dtype)

    def zeros(self, shape: tuple[int, ...], dtype: Any) -> Any:
        return (self._jnp if self.kind == "jax" else self._mx).zeros(shape, dtype=dtype)

    def linspace(self, start: float, stop: float, num: int, dtype: Any) -> Any:
        return (self._jnp if self.kind == "jax" else self._mx).linspace(start, stop, num, dtype=dtype)

    def sum(self, x: Any) -> Any:
        return (self._jnp if self.kind == "jax" else self._mx).sum(x)

    def eval(self, *arrays: Any) -> None:
        if self.kind != "jax" and arrays:
            self._mx.eval(*arrays)

    def clear_cache(self) -> None:
        if self.kind != "jax":
            self._mx.clear_cache()

    def value_and_grad(self, fn: Callable[..., Any], argnums: Any) -> Callable[..., Any]:
        return (self._jax if self.kind == "jax" else self._mx).value_and_grad(fn, argnums=argnums)

    def trimul_backend(self, dt: Any, n: int, c: int) -> str:
        return self.backend_name if self.kind == "jax" else str(self._trimul_be(dt, n, c))

    def swiglu_backend(self, dt: Any, rows: int, c: int, hidden: int) -> str:
        return self.backend_name if self.kind == "jax" else str(self._swiglu_be(dt, rows, c, hidden))


def _compile_jax_call(fn: Callable[[], Any], *, device: Any = None) -> tuple[Callable[[], Any], float]:
    """Unwrap nested ``partial``s, partition dynamic JAX arrays, and compile once for timing + memory analysis."""
    import jax

    from highpairformer.jax import _runtime

    args: tuple[Any, ...] = ()
    kw: dict[str, Any] = {}
    cur: Any = fn
    while isinstance(cur, partial):
        args = cur.args + args
        kw = {**cur.keywords, **kw}
        cur = cur.func
    dyn, static = _runtime._partition_arrays((args, kw))
    if device is not None:
        dyn = jax.tree.map(lambda a: jax.device_put(a, device) if isinstance(a, jax.Array) else a, dyn)

    def _call(d: Any) -> Any:
        a, k = _runtime._combine_arrays(d, static)
        return cur(*a, **k)

    jitted = jax.jit(_call, device=device) if device is not None else jax.jit(_call)
    compiled = jitted.lower(dyn).compile()
    mem_mb = 0.0
    with contextlib.suppress(Exception):
        stats = compiled.memory_analysis()
        if stats is not None:
            mem_mb = round((int(stats.temp_size_in_bytes) + int(stats.output_size_in_bytes)) / (1024**2), 2)
    return (lambda: compiled(dyn)), mem_mb


def _measure_jax_interleaved(
    fns: dict[str, Callable[[], Any]], *, warmup: int, repeats: int
) -> dict[str, _TimingStats]:
    import jax

    names = tuple(fns)
    compiled = {name: _compile_jax_call(fn) for name, fn in fns.items()}
    for exe, _ in compiled.values():
        for _ in range(max(1, warmup)):
            jax.block_until_ready(exe())

    timings: dict[str, list[float]] = {name: [] for name in names}
    for idx in range(repeats):
        shift = idx % len(names)
        for name in names[shift:] + names[:shift]:
            exe, _ = compiled[name]
            start = time.perf_counter()
            jax.block_until_ready(exe())
            timings[name].append(1000.0 * (time.perf_counter() - start))

    stats: dict[str, _TimingStats] = {}
    for name in names:
        _, mem_mb = compiled[name]
        sorted_t = sorted(timings[name])
        p95_idx = min(len(sorted_t) - 1, max(0, math.ceil(0.95 * len(sorted_t)) - 1))
        stats[name] = {
            "median_ms": round(statistics.median(sorted_t), 3),
            "min_ms": round(sorted_t[0], 3),
            "p95_ms": round(sorted_t[p95_idx], 3),
            "peak_memory_mb": mem_mb,
        }
    return stats


def _measure_jax_cpu_median_ms(fn: Callable[[], Any], *, warmup: int, repeats: int) -> float | None:
    import jax

    try:
        cpu_dev = jax.devices("cpu")[0]
    except Exception:
        return None
    exe, _ = _compile_jax_call(fn, device=cpu_dev)
    for _ in range(max(1, warmup)):
        jax.block_until_ready(exe())
    timings_ms = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(exe())
        timings_ms.append(1000.0 * (time.perf_counter() - start))
    return round(statistics.median(timings_ms), 3)


def _record_case(
    *,
    op: str,
    variant: str,
    backend: str,
    dtype_name: str,
    tokens: int,
    params: dict[str, Any],
    flops: float,
    metal_fn: Callable[[], Any],
    ref_fn: Callable[[], Any] | None,
    warmup: int,
    repeats: int,
    compare_cpu: bool,
    compare_reference: bool,
    simd_fn: Callable[[], Any] | None = None,
    query_tile_fns: dict[int, Callable[[], Any]] | None = None,
    rt: _BenchRuntime | None = None,
) -> dict[str, Any]:
    is_jax = rt is not None and rt.kind == "jax"
    if query_tile_fns is None:
        primary = backend
        gpu_fns = {primary: metal_fn}
    else:
        primary = f"BQ{params['attention_tiles']['simd']['queries_per_threadgroup']}"
        gpu_fns = {f"BQ{bq}": fn for bq, fn in query_tile_fns.items()}
    if simd_fn is not None:
        gpu_fns["simd"] = simd_fn
    if compare_reference and ref_fn is not None:
        gpu_fns["ref"] = ref_fn
    if is_jax:
        gpu_stats = _measure_jax_interleaved(gpu_fns, warmup=warmup, repeats=repeats)
    else:
        gpu_stats = _measure_interleaved(
            gpu_fns,
            warmup=warmup,
            repeats=repeats,
            measure_memory=set(gpu_fns),
            paired=simd_fn is not None,
            keep_samples=query_tile_fns is not None,
        )
    m_stats = gpu_stats[primary]
    tflops = round(flops / (m_stats["median_ms"] * 1e9), 3) if m_stats["median_ms"] > 0 else 0.0
    entry: dict[str, Any] = {
        "op": op,
        "variant": variant,
        "backend": backend,
        "dtype": dtype_name,
        "tokens": tokens,
        "params": params,
        **m_stats,
        "tflops": tflops,
    }
    if simd_fn is not None:
        import mlx.core as mx

        simd = gpu_stats["simd"]
        entry["simd"] = simd
        pairs = zip(simd["samples_ms"], m_stats["samples_ms"], strict=True)
        entry["paired_speedup_vs_simd"] = round(statistics.median(s / t for s, t in pairs), 3)
        tensor_outputs = metal_fn()
        mx.eval(*tensor_outputs)
        simd_outputs = simd_fn()
        names = ("out", "lse", "amax") if op == "triangle_attention" else ("pair", "triangle_attention", "single")
        entry["max_abs_diff_vs_simd"] = _max_abs_differences(names, tensor_outputs, simd_outputs)
        del tensor_outputs, simd_outputs
    if query_tile_fns is not None:
        import mlx.core as mx

        baseline = query_tile_fns[16]()
        mx.eval(*baseline)
        outputs = baseline
        entry["query_tiles"] = {}
        for bq, fn in query_tile_fns.items():
            timing = gpu_stats[f"BQ{bq}"]
            pairs = zip(gpu_stats["BQ16"]["samples_ms"], timing["samples_ms"], strict=True)
            outputs = baseline if bq == 16 else fn()
            entry["query_tiles"][str(bq)] = {
                **timing,
                "paired_speedup_vs_bq16": round(statistics.median(old / new for old, new in pairs), 3),
                "max_abs_diff_vs_bq16": _max_abs_differences(("out", "lse", "amax"), outputs, baseline),
            }
        del baseline, outputs
    if "ref" in gpu_stats:
        r_stats = gpu_stats["ref"]
        entry["reference_median_ms"] = r_stats["median_ms"]
        entry["reference_peak_memory_mb"] = r_stats["peak_memory_mb"]
        entry["speedup_vs_reference"] = (
            round(r_stats["median_ms"] / m_stats["median_ms"], 2) if m_stats["median_ms"] > 0 else None
        )
    if compare_cpu and ref_fn is not None:
        cpu_repeats = max(1, min(repeats, 2 if tokens <= 256 else 1))
        cpu_warmup = min(warmup, 1)
        cpu_ms = (
            _measure_jax_cpu_median_ms(ref_fn, warmup=cpu_warmup, repeats=cpu_repeats)
            if is_jax
            else _measure_cpu_median_ms(ref_fn, warmup=cpu_warmup, repeats=cpu_repeats)
        )
        if cpu_ms is not None:
            entry["cpu_median_ms"] = cpu_ms
            entry["speedup_vs_cpu"] = round(cpu_ms / m_stats["median_ms"], 2) if m_stats["median_ms"] > 0 else None
    if not is_jax:
        import mlx.core as mx

        mx.clear_cache()
    return entry


def _check_attention_comparison(dtypes: list[str]) -> None:
    if not any(dt in ("fp16", "bf16") for dt in dtypes):
        raise ValueError("--compare-attention-backends requires fp16 or bf16 in --dtypes")
    requirement = "--compare-attention-backends requires macOS 26.3 or later for Metal TensorOps"
    if sys.platform != "darwin":
        raise ValueError(requirement)
    from highpairformer.mlx._tensorops import supported_os

    if not supported_os():
        raise ValueError(f"{requirement} (detected macOS {platform.mac_ver()[0] or 'unknown'})")


def _run_jax_runtime_benchmarks(
    *,
    rt: _BenchRuntime,
    n: int,
    dtype: Any,
    dtype_name: str,
    pair_width: int,
    pair_mask: Any,
    warmup: int,
    repeats: int,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    """Benchmark JAX runtime ops (Threefry, searchsorted, mixed dot, LayerNorm, nested scan)."""
    import jax
    import jax.numpy as jnp

    import highpairformer as cueq

    j_dtype = getattr(jnp, MLX_DTYPES[dtype_name])
    b_dt = rt.bias_dtype(dtype)
    is_jax = rt.kind == "jax"

    def _emit_case(
        variant: str,
        backend: str,
        params: dict[str, Any],
        flops: float,
        fn: Callable[[], Any],
        rep: int = repeats,
    ) -> None:
        emit(
            _record_case(
                op="jax_runtime",
                variant=variant,
                backend=rt.backend_name if is_jax else backend,
                dtype_name=dtype_name,
                tokens=n,
                params=params,
                flops=flops,
                metal_fn=fn,
                ref_fn=None,
                warmup=warmup,
                repeats=rep,
                compare_cpu=False,
                compare_reference=False,
                rt=rt,
            )
        )

    # 1. Threefry2x32 PRNG bits (uint8 [N, N, C])
    key = jax.random.PRNGKey(0)
    f_prng = cueq.jit(lambda k, s=(n, n, pair_width): jax.random.bits(k, s, dtype=jnp.uint8))
    _emit_case(
        f"prng_bits_u8_c{pair_width}",
        "metal_threefry",
        {"shape": [n, n, pair_width], "bit_width": 8},
        0.0,
        partial(f_prng, key),
    )

    # 2. Binary searchsorted on [N, N] x 63 boundaries
    bounds = rt.linspace(2.0, 22.0, 63, dtype=rt.float32)
    dists = rt.uniform(0.0, 25.0, (n, n), dtype=rt.float32)
    rt.eval(bounds, dists)
    f_ss = cueq.jit(lambda b, d: jnp.searchsorted(b, d, side="left"))
    _emit_case("searchsorted_63bins", "metal_bsearch", {"bins": 63}, 0.0, partial(f_ss, bounds, dists))
    del bounds, dists

    # 3. dot_general preferred_element_type=float32 on 16-bit pair tensor
    x_dot = rt.normal((n, n, pair_width), dtype=dtype)
    w_dot = rt.normal((pair_width, pair_width), dtype=dtype) * (pair_width**-0.5)
    rt.eval(x_dot, w_dot)
    f_dot = cueq.jit(lambda a, b: jnp.einsum("ijc,cd->ijd", a, b, preferred_element_type=jnp.float32))
    uses_gemm_f32 = (
        not is_jax
        and dtype in (rt.float16, rt.bfloat16)
        and (x_dot.nbytes + w_dot.nbytes) >= (4 << 20)
        and ((n * n + 63) // 64) * ((pair_width + 63) // 64) >= 32
    )
    _emit_case(
        f"dot_f32_c{pair_width}",
        "metal_gemm_f32" if uses_gemm_f32 else "mlx_matmul",
        {"pair_width": pair_width},
        2.0 * (n**2) * (pair_width**2),
        partial(f_dot, x_dot, w_dot),
    )
    del w_dot

    # 4. Wide fused LayerNorm (C=1536)
    xw = rt.normal((n, 16, 1536), dtype=dtype)
    gw = rt.ones((1536,), dtype=dtype)
    bw = rt.zeros((1536,), dtype=dtype)
    rt.eval(xw, gw, bw)

    def _wide_ln(a: jax.Array, g: jax.Array, b: jax.Array) -> jax.Array:
        af = a.astype(jnp.float32)
        m = af.mean(-1, keepdims=True)
        v = jnp.mean(jnp.square(af - m), -1, keepdims=True)
        return ((af - m) * jax.lax.rsqrt(v + 1e-5) * g.astype(jnp.float32) + b.astype(jnp.float32)).astype(a.dtype)

    f_ln = cueq.jit(_wide_ln)
    _emit_case("layernorm_c1536", "mlx_fast_ln", {"channels": 1536, "rows": n * 16}, 0.0, partial(f_ln, xw, gw, bw))
    del xw, gw, bw

    # 5. Broadcast-batch biased attention (batch=64 sharing one [1, 8, N, N] bias)
    qb = rt.normal((64, n, 8, 32), dtype=dtype)
    kb = rt.normal((64, n, 8, 32), dtype=dtype)
    vb = rt.normal((64, n, 8, 32), dtype=dtype)
    bb = rt.normal((1, 8, n, n), dtype=b_dt)
    rt.eval(qb, kb, vb, bb)
    f_ba = cueq.jit(lambda q_, k_, v_, b_: cueq.biased_attention(q_, k_, v_, b_))
    _emit_case(
        "biased_attn_bcast64",
        "metal_simd",
        {"batch": 64, "heads": 8, "head_width": 32},
        4.0 * 64.0 * (n**2) * 8 * 32,
        partial(f_ba, qb, kb, vb, bb),
    )
    del qb, kb, vb, bb

    # 6. Output-only triangle attention (dead lse/amax eliminated)
    qt = rt.normal((1, n, n, 8, 32), dtype=dtype)
    kt = rt.normal((1, n, n, 8, 32), dtype=dtype)
    vt = rt.normal((1, n, n, 8, 32), dtype=dtype)
    bt = rt.normal((1, 1, 8, n, n), dtype=b_dt)
    rt.eval(qt, kt, vt, bt)
    f_ta = cueq.jit(lambda q_, k_, v_, b_: cueq.triangle_attention(q_, k_, v_, b_, layout="BNSHD")[0])
    _emit_case(
        "triattn_out_only",
        "metal_simd_out_only",
        {"heads": 8, "head_width": 32},
        4.0 * (n**3) * 8 * 32,
        partial(f_ta, qt, kt, vt, bt),
    )
    del qt, kt, vt, bt

    # 7. Nested scan (2 recycles x 4 pairformer layers) with stacked fp32 xs weights
    n_layers, n_recycles = 4, 2
    hid_p = 4 * pair_width
    nw_s = rt.ones((n_layers, pair_width), dtype=rt.float32)
    nb_s = rt.zeros((n_layers, pair_width), dtype=rt.float32)
    wpi_s = rt.normal((n_layers, 2 * pair_width, pair_width), dtype=rt.float32) * (pair_width**-0.5)
    wgi_s = rt.normal((n_layers, 2 * pair_width, pair_width), dtype=rt.float32) * (pair_width**-0.5)
    wpo_s = rt.normal((n_layers, pair_width, pair_width), dtype=rt.float32) * (pair_width**-0.5)
    wgo_s = rt.normal((n_layers, pair_width, pair_width), dtype=rt.float32) * (pair_width**-0.5)
    w12_s = rt.normal((n_layers, 2 * hid_p, pair_width), dtype=rt.float32) * (pair_width**-0.5)
    w3_s = rt.normal((n_layers, pair_width, hid_p), dtype=rt.float32) * (hid_p**-0.5)
    rt.eval(nw_s, nb_s, wpi_s, wgi_s, wpo_s, wgo_s, w12_s, w3_s)

    def _nested_trunk(z0: jax.Array, m: jax.Array, *ws: jax.Array, _dt: Any = j_dtype) -> jax.Array:
        def recycle(z: jax.Array, _: None) -> tuple[jax.Array, None]:
            def layer(z_in: jax.Array, lw: tuple[jax.Array, ...]) -> tuple[jax.Array, None]:
                nwi, nbi, wpi, wgi, wpo, wgo, m12, m3 = lw
                for direction in ("outgoing", "incoming"):
                    z_in = z_in + cueq.triangle_multiplicative_update(
                        z_in,
                        direction=direction,
                        mask=m,
                        norm_in_weight=nwi,
                        norm_in_bias=nbi,
                        p_in_weight=wpi.astype(_dt),
                        g_in_weight=wgi.astype(_dt),
                        norm_out_weight=nwi,
                        norm_out_bias=nbi,
                        p_out_weight=wpo.astype(_dt),
                        g_out_weight=wgo.astype(_dt),
                    )
                z_in = cueq.swiglu_transition(z_in, nwi, nbi, m12.astype(_dt), m3.astype(_dt), residual=True)
                return z_in, None

            z_out, _ = jax.lax.scan(layer, z, ws)
            return z_out, None

        z_fin, _ = jax.lax.scan(recycle, z0, None, length=n_recycles)
        return z_fin

    f_nested = cueq.jit(_nested_trunk)
    nested_flops = (
        n_recycles
        * n_layers
        * (2.0 * (12.0 * (n**2) * (pair_width**2) + 2.0 * (n**3) * pair_width) + 6.0 * (n**2) * pair_width * hid_p)
    )
    _emit_case(
        f"nested_scan_c{pair_width}",
        "mlx_jax_runtime",
        {"recycles": n_recycles, "layers": n_layers, "pair_width": pair_width},
        nested_flops,
        partial(f_nested, x_dot, pair_mask, nw_s, nb_s, wpi_s, wgi_s, wpo_s, wgo_s, w12_s, w3_s),
        rep=max(1, min(repeats, 2)),
    )
    del x_dot, nw_s, nb_s, wpi_s, wgi_s, wpo_s, wgo_s, w12_s, w3_s


def _run_jax_training_benchmarks(
    *,
    rt: _BenchRuntime,
    n: int,
    dtype: Any,
    dtype_name: str,
    pair_width: int,
    mask: Any,
    warmup: int,
    repeats: int,
    compare_reference: bool,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    """Benchmark JAX reverse-mode AD (value_and_grad, checkpoint+scan) with fused backward kernels."""
    import jax
    import jax.numpy as jnp

    import highpairformer as cueq

    j_dtype = getattr(jnp, MLX_DTYPES[dtype_name])
    b_dt = rt.bias_dtype(dtype)
    is_jax = rt.kind == "jax"

    def _emit_case(
        variant: str,
        backend: str,
        params: dict[str, Any],
        flops: float,
        metal_fn: Callable[[], Any],
        ref_fn: Callable[[], Any],
        rep: int = repeats,
    ) -> None:
        emit(
            _record_case(
                op="jax_training",
                variant=variant,
                backend=f"{rt.backend_name}_bwd" if is_jax else backend,
                dtype_name=dtype_name,
                tokens=n,
                params=params,
                flops=flops,
                metal_fn=metal_fn,
                ref_fn=ref_fn,
                warmup=warmup,
                repeats=rep,
                compare_cpu=False,
                compare_reference=compare_reference,
                rt=rt,
            )
        )

    # 1. Triangle attention value_and_grad (BNSHD, H=4, D=32)
    heads_t, d_t = 4, 32
    q_t = rt.normal((1, n, n, heads_t, d_t), dtype=dtype)
    k_t = rt.normal((1, n, n, heads_t, d_t), dtype=dtype)
    v_t = rt.normal((1, n, n, heads_t, d_t), dtype=dtype)
    b_t = rt.normal((1, 1, heads_t, n, n), dtype=b_dt)
    w_t = rt.normal((1, n, n, heads_t, d_t), dtype=rt.float32) * 0.25
    rt.eval(q_t, k_t, v_t, b_t, w_t)

    def _triattn_vg(fb: bool | None) -> Callable[..., Any]:
        def loss(qa: jax.Array, ka: jax.Array, va: jax.Array, ba: jax.Array, ma: jax.Array, wa: jax.Array) -> jax.Array:
            out, _, _ = cueq.triangle_attention(qa, ka, va, ba, mask=ma, layout="BNSHD", fallback=fb)
            return jnp.sum(out.astype(jnp.float32) * wa)

        return cueq.value_and_grad(loss, argnums=(0, 1, 2, 3))

    vg_ta_m = _triattn_vg(None)
    vg_ta_r = _triattn_vg(True)
    _emit_case(
        "triattn_vg_bnshd",
        "metal_simd_bwd",
        {"heads": heads_t, "head_width": d_t, "layout": "BNSHD", "masked": True},
        14.0 * (n**3) * heads_t * d_t,
        partial(vg_ta_m, q_t, k_t, v_t, b_t, mask, w_t),
        partial(vg_ta_r, q_t, k_t, v_t, b_t, mask, w_t),
    )
    del q_t, k_t, v_t, b_t, w_t, vg_ta_m, vg_ta_r

    # 2. SwiGLU transition value_and_grad (pair [N, N, C], 4x hidden, residual + update)
    hid = 4 * pair_width
    x_s = rt.normal((n, n, pair_width), dtype=dtype)
    u_s = rt.normal((n, n, pair_width), dtype=dtype)
    nw_s = rt.ones((pair_width,), dtype=rt.float32)
    nb_s = rt.zeros((pair_width,), dtype=rt.float32)
    w12_s, w3_s = _init_swiglu_weights(pair_width, hid, dtype, rt)
    w_o = rt.normal((n, n, pair_width), dtype=rt.float32) * 0.25
    rt.eval(x_s, u_s, nw_s, nb_s, w12_s, w3_s, w_o)

    def _swiglu_vg(fb: bool | None) -> Callable[..., Any]:
        def loss(
            xa: jax.Array,
            ua: jax.Array,
            nwa: jax.Array,
            nba: jax.Array,
            m12: jax.Array,
            m3: jax.Array,
            wa: jax.Array,
        ) -> jax.Array:
            out = cueq.swiglu_transition(
                xa, nwa, nba, m12, m3, residual=True, update=ua, matmul_dtype=j_dtype, fallback=fb
            )
            return jnp.sum(out.astype(jnp.float32) * wa)

        return cueq.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5))

    vg_sw_m = _swiglu_vg(None)
    vg_sw_r = _swiglu_vg(True)
    _emit_case(
        f"swiglu_vg_c{pair_width}",
        "metal_swiglu_bwd",
        {"pair_width": pair_width, "hidden_width": hid, "residual": True, "has_update": True},
        22.0 * (n**2) * pair_width * hid,
        partial(vg_sw_m, x_s, u_s, nw_s, nb_s, w12_s, w3_s, w_o),
        partial(vg_sw_r, x_s, u_s, nw_s, nb_s, w12_s, w3_s, w_o),
    )
    del u_s, nw_s, nb_s, w12_s, w3_s, w_o, vg_sw_m, vg_sw_r

    # 3. Triangle multiplicative update value_and_grad (pair [N, N, C], outgoing, masked)
    pair_mask = mask.reshape(n, n)
    nw_t, nb_t, wp_in_t, wg_in_t, wp_out_t, wg_out_t = _init_trimul_weights(pair_width, dtype, rt)
    w_tm = rt.normal((n, n, pair_width), dtype=rt.float32) * 0.25
    rt.eval(pair_mask, nw_t, nb_t, wp_in_t, wg_in_t, wp_out_t, wg_out_t, w_tm)

    def _trimul_vg(fb: bool | None) -> Callable[..., Any]:
        def loss(
            xa: jax.Array,
            nwi: jax.Array,
            nbi: jax.Array,
            wpi: jax.Array,
            wgi: jax.Array,
            nwo: jax.Array,
            nbo: jax.Array,
            wpo: jax.Array,
            wgo: jax.Array,
            ma: jax.Array,
            wa: jax.Array,
        ) -> jax.Array:
            out = cueq.triangle_multiplicative_update(
                xa,
                direction="outgoing",
                mask=ma,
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
            return jnp.sum((xa + out).astype(jnp.float32) * wa)

        return cueq.value_and_grad(loss, argnums=tuple(range(9)))

    vg_tm_m = _trimul_vg(None)
    vg_tm_r = _trimul_vg(True)
    trimul_bwd_flops = 3.0 * (2.0 * (n**3) * pair_width + 12.0 * (n**2) * (pair_width**2))
    _emit_case(
        f"trimul_vg_outgoing_c{pair_width}",
        "metal_trimul_bwd",
        {"pair_width": pair_width, "direction": "outgoing", "masked": True},
        trimul_bwd_flops,
        partial(vg_tm_m, x_s, nw_t, nb_t, wp_in_t, wg_in_t, nw_t, nb_t, wp_out_t, wg_out_t, pair_mask, w_tm),
        partial(vg_tm_r, x_s, nw_t, nb_t, wp_in_t, wg_in_t, nw_t, nb_t, wp_out_t, wg_out_t, pair_mask, w_tm),
    )
    del nw_t, nb_t, wp_in_t, wg_in_t, wp_out_t, wg_out_t, w_tm, vg_tm_m, vg_tm_r

    # 4. 4-layer @jax.checkpoint + jax.lax.scan Pairformer block (trimul + triattn + swiglu) value_and_grad
    if pair_width % 32 == 0:
        n_layers = 4
        heads_c = pair_width // 32
        tm_scale = pair_width**-0.5
        nws = rt.ones((n_layers, pair_width), dtype=rt.float32)
        nbs = rt.zeros((n_layers, pair_width), dtype=rt.float32)
        wp_ins = rt.normal((n_layers, 2 * pair_width, pair_width), dtype=dtype) * tm_scale
        wg_ins = rt.normal((n_layers, 2 * pair_width, pair_width), dtype=dtype) * tm_scale
        wp_outs = rt.normal((n_layers, pair_width, pair_width), dtype=dtype) * tm_scale
        wg_outs = rt.normal((n_layers, pair_width, pair_width), dtype=dtype) * tm_scale
        w12s = rt.normal((n_layers, 2 * hid, pair_width), dtype=dtype) * tm_scale
        w3s = rt.normal((n_layers, pair_width, hid), dtype=dtype) * (hid**-0.5)
        b_c = rt.normal((1, 1, heads_c, n, n), dtype=b_dt) * 0.2
        rt.eval(nws, nbs, wp_ins, wg_ins, wp_outs, wg_outs, w12s, w3s, b_c)

        def _ckpt_scan_vg(fb: bool | None) -> Callable[..., Any]:
            def loss(
                z0: jax.Array,
                nw_: jax.Array,
                nb_: jax.Array,
                wpi_: jax.Array,
                wgi_: jax.Array,
                wpo_: jax.Array,
                wgo_: jax.Array,
                m12_: jax.Array,
                m3_: jax.Array,
                ba: jax.Array,
                pm: jax.Array,
                ma: jax.Array,
            ) -> jax.Array:
                @jax.checkpoint
                def body(carry: jax.Array, params: tuple[jax.Array, ...]) -> tuple[jax.Array, None]:
                    nwi, nbi, wpii, wgii, wpoi, wgoi, m12i, m3i = params
                    carry = carry + cueq.triangle_multiplicative_update(
                        carry,
                        direction="outgoing",
                        mask=pm,
                        norm_in_weight=nwi,
                        norm_in_bias=nbi,
                        p_in_weight=wpii,
                        g_in_weight=wgii,
                        norm_out_weight=nwi,
                        norm_out_bias=nbi,
                        p_out_weight=wpoi,
                        g_out_weight=wgoi,
                        fallback=fb,
                    )
                    qkv = carry.reshape(1, n, n, heads_c, 32)
                    attn_out, _, _ = cueq.triangle_attention(qkv, qkv, qkv, ba, mask=ma, layout="BNSHD", fallback=fb)
                    next_z = cueq.swiglu_transition(
                        carry,
                        nwi,
                        nbi,
                        m12i,
                        m3i,
                        residual=True,
                        update=attn_out.reshape(n, n, pair_width),
                        matmul_dtype=j_dtype,
                        fallback=fb,
                    )
                    return next_z, None

                fin, _ = jax.lax.scan(body, z0, (nw_, nb_, wpi_, wgi_, wpo_, wgo_, m12_, m3_))
                return jnp.sum(fin.astype(jnp.float32) ** 2)

            return cueq.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9))

        vg_cs_m = _ckpt_scan_vg(None)
        vg_cs_r = _ckpt_scan_vg(True)
        scan_flops = n_layers * (trimul_bwd_flops + 14.0 * (n**3) * heads_c * 32 + 22.0 * (n**2) * pair_width * hid)
        _emit_case(
            f"ckpt_scan_4l_c{pair_width}",
            "metal_ckpt_scan_bwd",
            {"layers": n_layers, "pair_width": pair_width, "heads": heads_c, "head_width": 32},
            scan_flops,
            partial(vg_cs_m, x_s, nws, nbs, wp_ins, wg_ins, wp_outs, wg_outs, w12s, w3s, b_c, pair_mask, mask),
            partial(vg_cs_r, x_s, nws, nbs, wp_ins, wg_ins, wp_outs, wg_outs, w12s, w3s, b_c, pair_mask, mask),
            rep=max(1, min(repeats, 2)),
        )
        del nws, nbs, wp_ins, wg_ins, wp_outs, wg_outs, w12s, w3s, b_c, vg_cs_m, vg_cs_r
    del x_s


def _run_backward_benchmarks(
    *,
    rt: _BenchRuntime,
    selected_ops: set[str],
    n: int,
    dtype: Any,
    dtype_name: str,
    pair_widths: list[int],
    mask: Any,
    warmup: int,
    repeats: int,
    compare_cpu: bool,
    compare_reference: bool,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    """Benchmark value_and_grad ops on MLX/Metal or JAX/CUDA."""
    b_dt = rt.bias_dtype(dtype)
    attn_bwd_be = f"{rt.backend_name}_bwd" if rt.kind == "jax" else "metal_simd_bwd"

    if "triangle_attention_bwd" in selected_ops:
        for variant, heads, head_width, layout in TRIATTN_PROFILES:
            q_shape = (1, n, n, heads, head_width) if layout == "BNSHD" else (1, n, heads, n, head_width)
            q, k, v = (rt.normal(q_shape, dtype=dtype) for _ in range(3))
            bias = rt.normal((1, 1, heads, n, n), dtype=b_dt)
            w_out = rt.normal(q_shape, dtype=rt.float32) * 0.25
            rt.eval(q, k, v, bias, w_out)

            def _ta_loss(
                qa: Any, ka: Any, va: Any, ba: Any, ma: Any, wa: Any, *, _layout: str = layout, _fb: bool | None = None
            ) -> Any:
                out, _, _ = rt.triangle_attention(qa, ka, va, ba, ma, layout=_layout, fallback=_fb)
                return rt.sum(out.astype(rt.float32) * wa)

            vg_m = rt.value_and_grad(partial(_ta_loss, _fb=rt.primary_fb), argnums=(0, 1, 2, 3))
            vg_r = rt.value_and_grad(partial(_ta_loss, _fb=True), argnums=(0, 1, 2, 3))
            emit(
                _record_case(
                    op="triangle_attention_bwd",
                    variant=variant,
                    backend=attn_bwd_be,
                    dtype_name=dtype_name,
                    tokens=n,
                    params={"heads": heads, "head_width": head_width, "layout": layout, "masked": True},
                    flops=14.0 * (n**3) * heads * head_width,
                    metal_fn=partial(vg_m, q, k, v, bias, mask, w_out),
                    ref_fn=partial(vg_r, q, k, v, bias, mask, w_out),
                    warmup=warmup,
                    repeats=repeats,
                    compare_cpu=compare_cpu,
                    compare_reference=compare_reference,
                    rt=rt,
                )
            )
            del q, k, v, bias, w_out

    if "biased_attention_bwd" in selected_ops:
        for variant, s_heads, s_dim in BIASED_ATTN_PROFILES:
            qs, ks, vs = (rt.normal((1, n, s_heads, s_dim), dtype=dtype) for _ in range(3))
            bs = rt.normal((1, s_heads, n, n), dtype=b_dt)
            ms = (rt.uniform(shape=(1, 1, 1, n)) > 0.1).astype(rt.float32)
            w_out = rt.normal((1, n, s_heads, s_dim), dtype=rt.float32) * 0.25
            rt.eval(qs, ks, vs, bs, ms, w_out)

            def _ba_loss(qa: Any, ka: Any, va: Any, ba: Any, ma: Any, wa: Any, *, _fb: bool | None = None) -> Any:
                out = rt.biased_attention(qa, ka, va, ba, ma, fallback=_fb)
                return rt.sum(out.astype(rt.float32) * wa)

            vg_m = rt.value_and_grad(partial(_ba_loss, _fb=rt.primary_fb), argnums=(0, 1, 2, 3))
            vg_r = rt.value_and_grad(partial(_ba_loss, _fb=True), argnums=(0, 1, 2, 3))
            emit(
                _record_case(
                    op="biased_attention_bwd",
                    variant=variant,
                    backend=attn_bwd_be,
                    dtype_name=dtype_name,
                    tokens=n,
                    params={"heads": s_heads, "head_width": s_dim, "masked": True},
                    flops=14.0 * (n**2) * s_heads * s_dim,
                    metal_fn=partial(vg_m, qs, ks, vs, bs, ms, w_out),
                    ref_fn=partial(vg_r, qs, ks, vs, bs, ms, w_out),
                    warmup=warmup,
                    repeats=repeats,
                    compare_cpu=compare_cpu,
                    compare_reference=compare_reference,
                    rt=rt,
                )
            )
            del qs, ks, vs, bs, ms, w_out

    if "triangle_multiplicative_update_bwd" in selected_ops:
        pair_mask = mask.reshape(n, n)
        for c in pair_widths:
            x = rt.normal((n, n, c), dtype=dtype)
            nw, nb, wp_in, wg_in, wp_out, wg_out = _init_trimul_weights(c, dtype, rt)
            w_out = rt.normal((n, n, c), dtype=rt.float32) * 0.25
            rt.eval(pair_mask, x, nw, nb, wp_in, wg_in, wp_out, wg_out, w_out)
            for direction in ("outgoing", "incoming"):

                def _tm_loss(
                    xa: Any,
                    nwi: Any,
                    nbi: Any,
                    wpi: Any,
                    wgi: Any,
                    nwo: Any,
                    nbo: Any,
                    wpo: Any,
                    wgo: Any,
                    ma: Any,
                    wa: Any,
                    *,
                    _d: str = direction,
                    _fb: bool | None = None,
                ) -> Any:
                    out = rt.triangle_multiplicative_update(
                        xa,
                        direction=_d,
                        mask=ma,
                        norm_in_weight=nwi,
                        norm_in_bias=nbi,
                        p_in_weight=wpi,
                        g_in_weight=wgi,
                        norm_out_weight=nwo,
                        norm_out_bias=nbo,
                        p_out_weight=wpo,
                        g_out_weight=wgo,
                        residual=True,
                        fallback=_fb,
                    )
                    return rt.sum(out.astype(rt.float32) * wa)

                vg_m = rt.value_and_grad(partial(_tm_loss, _fb=rt.primary_fb), argnums=tuple(range(9)))
                vg_r = rt.value_and_grad(partial(_tm_loss, _fb=True), argnums=tuple(range(9)))
                emit(
                    _record_case(
                        op="triangle_multiplicative_update_bwd",
                        variant=f"{direction}_c{c}",
                        backend=f"{rt.trimul_backend(dtype, n, c)}_bwd",
                        dtype_name=dtype_name,
                        tokens=n,
                        params={"pair_width": c, "direction": direction, "masked": True, "residual": True},
                        flops=3.0 * (2.0 * (n**3) * c + 12.0 * (n**2) * (c**2)),
                        metal_fn=partial(vg_m, x, nw, nb, wp_in, wg_in, nw, nb, wp_out, wg_out, pair_mask, w_out),
                        ref_fn=partial(vg_r, x, nw, nb, wp_in, wg_in, nw, nb, wp_out, wg_out, pair_mask, w_out),
                        warmup=warmup,
                        repeats=repeats,
                        compare_cpu=compare_cpu,
                        compare_reference=compare_reference,
                        rt=rt,
                    )
                )
            del x, nw, nb, wp_in, wg_in, wp_out, wg_out, w_out

    if "swiglu_transition_bwd" in selected_ops:
        for variant, shape, c, hidden in [
            *((f"pair_c{cw}_4x", (n, n, cw), cw, 4 * cw) for cw in pair_widths),
            ("single_c384_4x", (n, 384), 384, 1536),
        ]:
            x = rt.normal(shape, dtype=dtype)
            upd = rt.normal(shape, dtype=dtype)
            nw_in, nb_in = rt.ones((c,), rt.float32), rt.zeros((c,), rt.float32)
            w12, w3 = _init_swiglu_weights(c, hidden, dtype, rt)
            w_out = rt.normal(shape, dtype=rt.float32) * 0.25
            rt.eval(x, upd, nw_in, nb_in, w12, w3, w_out)
            rows = math.prod(shape[:-1])

            def _sg_loss(
                xa: Any, ua: Any, nwa: Any, nba: Any, m12: Any, m3: Any, wa: Any, *, _fb: bool | None = None
            ) -> Any:
                out = rt.swiglu_transition(
                    xa, nwa, nba, m12, m3, residual=True, update=ua, matmul_dtype=dtype, fallback=_fb
                )
                return rt.sum(out.astype(rt.float32) * wa)

            vg_m = rt.value_and_grad(partial(_sg_loss, _fb=rt.primary_fb), argnums=(0, 1, 2, 3, 4, 5))
            vg_r = rt.value_and_grad(partial(_sg_loss, _fb=True), argnums=(0, 1, 2, 3, 4, 5))
            emit(
                _record_case(
                    op="swiglu_transition_bwd",
                    variant=variant,
                    backend=f"{rt.swiglu_backend(dtype, rows, c, hidden)}_bwd",
                    dtype_name=dtype_name,
                    tokens=n,
                    params={"width": c, "hidden_width": hidden, "residual": True, "has_update": True},
                    flops=22.0 * rows * c * hidden,
                    metal_fn=partial(vg_m, x, upd, nw_in, nb_in, w12, w3, w_out),
                    ref_fn=partial(vg_r, x, upd, nw_in, nb_in, w12, w3, w_out),
                    warmup=warmup,
                    repeats=repeats,
                    compare_cpu=compare_cpu,
                    compare_reference=compare_reference,
                    rt=rt,
                )
            )
            del x, upd, nw_in, nb_in, w12, w3, w_out


def _tile_info(tile: Any) -> dict[str, Any]:
    info = tile._asdict()
    info["queries_per_threadgroup"] = tile.queries_per_threadgroup
    return info


def _table_header(
    *,
    compare_attention_backends: bool,
    compare_query_tiles: bool,
    compare_reference: bool,
    compare_cpu: bool,
    backend_label: str = "metal",
) -> str:
    cols = [f"{'op':30s}", f"{'variant':18s}", f"{'dtype':8s}", f"{'N':>4s}"]
    if compare_attention_backends:
        cols.extend([f"{'SIMD ms':>9s}", f"{'TensorOps ms':>12s}", f"{'SIMD/TO':>8s}"])
    elif compare_query_tiles:
        cols.extend([f"{'BQ16 ms':>9s}", f"{'BQ32 ms':>9s}", f"{'BQ64 ms':>9s}", f"{'16/64':>8s}", "default BQ"])
    else:
        cols.append(f"{f'{backend_label} ms':>9s}")
    if compare_reference:
        cols.extend([f"{'ref ms':>9s}", f"{'vs ref':>8s}"])
    if compare_cpu:
        cols.extend([f"{'cpu ms':>9s}", f"{'vs cpu':>8s}"])
    cols.extend([f"{'TFLOPS':>7s}", f"{'MiB':>7s}"])
    if compare_attention_backends:
        cols.append("attention tiles (Q/SG x K x SG/group)")
    return " ".join(cols)


def _format_table_row(
    rec: dict[str, Any],
    *,
    compare_attention_backends: bool,
    compare_query_tiles: bool,
    compare_reference: bool,
    compare_cpu: bool,
) -> str:
    parts = [f"{rec['op']:30s}", f"{rec['variant']:18s}", f"{rec['dtype']:8s}", f"{rec['tokens']:4d}"]
    if compare_attention_backends:
        if "simd" in rec:
            parts.extend([
                f"{rec['simd']['median_ms']:9.2f}",
                f"{rec['median_ms']:12.2f}",
                f"{rec['paired_speedup_vs_simd']:7.2f}x",
            ])
        else:
            parts.extend([f"{rec['median_ms']:9.2f}", f"{'—':>12s}", f"{'—':>8s}"])
    elif compare_query_tiles:
        tiles = rec["query_tiles"]
        parts.extend(f"{tiles[str(bq)]['median_ms']:9.2f}" for bq in (16, 32, 64))
        parts.append(f"{tiles['64']['paired_speedup_vs_bq16']:7.2f}x")
        parts.append(f"{rec['params']['attention_tiles']['simd']['queries_per_threadgroup']:10d}")
    else:
        parts.append(f"{rec['median_ms']:9.2f}")
    for flag, ms_key, spd_key in (
        (compare_reference, "reference_median_ms", "speedup_vs_reference"),
        (compare_cpu, "cpu_median_ms", "speedup_vs_cpu"),
    ):
        if flag:
            ms, spd = rec.get(ms_key), rec.get(spd_key)
            parts.append(f"{ms:9.2f}" if isinstance(ms, (int, float)) else f"{'—':>9s}")
            parts.append(f"{spd:7.2f}x" if isinstance(spd, (int, float)) else f"{'—':>8s}")
    parts.extend([f"{rec['tflops']:7.2f}", f"{rec['peak_memory_mb']:7.1f}"])
    if compare_attention_backends:
        for name, tile in rec["params"]["attention_tiles"].items():
            q, k, groups = tile["queries_per_simdgroup"], tile["keys_per_tile"], tile["simdgroups_per_threadgroup"]
            parts.append(f"{name}={q}x{k}x{groups}")
    return " ".join(parts)


def _geomean_speedup(results: list[dict[str, Any]], key: str) -> float | None:
    spds = [r[key] for r in results if isinstance(r.get(key), (int, float)) and r[key] > 0]
    if not spds:
        return None
    return round(math.exp(sum(math.log(s) for s in spds) / len(spds)), 2)


def _init_trimul_weights(c: int, dtype: Any, rt: _BenchRuntime) -> tuple[Any, ...]:
    scale = c**-0.5
    return (
        rt.ones((c,), rt.float32),
        rt.zeros((c,), rt.float32),
        rt.normal((2 * c, c), dtype=dtype) * scale,
        rt.normal((2 * c, c), dtype=dtype) * scale,
        rt.normal((c, c), dtype=dtype) * scale,
        rt.normal((c, c), dtype=dtype) * scale,
    )


def _init_swiglu_weights(c: int, hidden: int, dtype: Any, rt: _BenchRuntime) -> tuple[Any, Any]:
    return (
        rt.normal((2 * hidden, c), dtype=dtype) * (c**-0.5),
        rt.normal((c, hidden), dtype=dtype) * (hidden**-0.5),
    )


def _run_pairformer_block(
    ops: tuple[Callable[..., Any], ...],
    tensors: tuple[Any, ...],
    dtype: Any,
    *,
    fb: bool | None,
    backend: str = "auto",
) -> tuple[Any, Any, Any]:
    trimul, triattn, swiglu, biased_attn = ops
    (
        z, pair_mask, q, k, v, b_pair, mask, qs, ks, vs, b_single, m_single,
        nw, nb, wp_in, wg_in, wp_out, wg_out, w12, w3,
    ) = tensors
    tm_kw: dict[str, Any] = {
        "mask": pair_mask,
        "norm_in_weight": nw,
        "norm_in_bias": nb,
        "p_in_weight": wp_in,
        "g_in_weight": wg_in,
        "norm_out_weight": nw,
        "norm_out_bias": nb,
        "p_out_weight": wp_out,
        "g_out_weight": wg_out,
        "residual": True,
        "fallback": fb,
    }
    z1 = trimul(z, direction="outgoing", **tm_kw)
    z2 = trimul(z1, direction="incoming", **tm_kw)
    a1, _, _ = triattn(q, k, v, b_pair, mask, layout="BNSHD", fallback=fb, backend=backend)
    a2, _, _ = triattn(q, k, v, b_pair, mask, layout="BNSHD", fallback=fb, backend=backend)
    z3 = swiglu(z2, nw, nb, w12, w3, residual=True, matmul_dtype=dtype, fallback=fb)
    s1 = biased_attn(qs, ks, vs, b_single, m_single, fallback=fb)
    return z3, a1 + a2, s1


def run_benchmarks(
    *,
    tokens: list[int],
    dtypes: list[str],
    pair_widths: list[int],
    repeats: int,
    warmup: int,
    ops: list[str] | None = None,
    backend: str = "auto",
    compare_cpu: bool = False,
    compare_reference: bool = False,
    compare_attention_backends: bool = False,
    compare_query_tiles: bool = False,
    on_result: Callable[[dict[str, Any]], None] | None = None,
    quiet: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run standardized Metal/MLX or JAX/CUDA (``cueq``) benchmarks across real pairformer shapes."""
    resolved = _resolve_backend(backend)
    is_jax = resolved == "jax"
    if is_jax and compare_attention_backends:
        raise ValueError("--compare-attention-backends is only supported on the MLX/Metal backend")
    if is_jax and compare_query_tiles:
        raise ValueError("--compare-query-tiles is only supported on the MLX/Metal backend")
    if compare_attention_backends:
        _check_attention_comparison(dtypes)
    if compare_query_tiles and compare_attention_backends:
        raise ValueError("--compare-query-tiles cannot be combined with --compare-attention-backends")

    rt = _BenchRuntime(resolved)
    selected_ops = set(DEFAULT_OPS) if ops is None else set(ops)
    results: list[dict[str, Any]] = []
    pairformer_block_ms: dict[str, dict[str, dict[str, float]]] = {}

    _attention_tile: Any = None
    _simd_forward: Any = None
    _tensorops_forward: Any = None
    _use_tensorops: Any = None
    if not is_jax:
        from highpairformer.mlx.triattn import _attention_tile, _simd_forward, _tensorops_forward, _use_tensorops

    def _tile_params(
        q: Any, k: Any, v: Any, bias: Any, mask: Any, layout: str, backends: tuple[str, ...], *, stats: bool = True
    ) -> dict[str, Any]:
        width = q.shape[-1]
        axis = 2 if layout == "BNSHD" else 3
        sq, sk = q.shape[axis], k.shape[axis]
        tiles = {}
        for name in backends:
            tile = _attention_tile(width, q.dtype, sq, tensorops=name == "tensorops", stats=stats)
            info = _tile_info(tile)
            if name == "tensorops":
                info["full_tiles"] = tile.full_tiles(width, sq, sk)
                if compare_attention_backends:

                    def probe() -> Any:
                        return _tensorops_forward(
                            q,
                            k,
                            v,
                            bias[:, 0],
                            (mask != 0).reshape(*q.shape[:2], sk),
                            rt._mx.array(width**-0.5, rt.float32),
                            sequence_major=layout == "BNSHD",
                            has_mask=True,
                            probe=True,
                        )[0]

                    flags = _evaluate_kernel(f"TensorOps layout probe ({layout}, head width {width})", probe).tolist()
                    msl, direct, map_max, map_rescale, stage_qk, stage_v = cast(list[int], flags)
                    info.update(
                        msl_version=msl,
                        probabilities_in_registers=bool(direct),
                        row_max_in_registers=bool(map_max),
                        rescale_in_registers=bool(map_rescale),
                        stages_qk_inputs=bool(stage_qk),
                        stages_v_input=bool(stage_v),
                    )
            tiles[name] = info
        return tiles

    def _attention_dispatch(dtype: Any, width: int, *, paired: bool) -> tuple[str, str, tuple[str, ...]]:
        if is_jax:
            return "auto", rt.backend_name, ()
        att_be = "tensorops" if _use_tensorops(dtype, "tensorops" if paired else "auto", width) else "simd"
        return att_be, f"metal_{att_be}", (att_be, "simd") if paired else (att_be,)

    table_opts: dict[str, Any] = {
        "compare_attention_backends": compare_attention_backends,
        "compare_query_tiles": compare_query_tiles,
        "compare_reference": compare_reference,
        "compare_cpu": compare_cpu,
    }
    if not quiet:
        header = _table_header(**table_opts, backend_label=rt.backend_name)
        print(header)
        print("-" * len(header))

    def _emit(rec: dict[str, Any]) -> None:
        results.append(rec)
        if on_result is not None:
            on_result(rec)
        if not quiet:
            print(_format_table_row(rec, **table_opts), flush=True)

    for dtype_name in dtypes:
        dtype = rt.dtype(dtype_name)
        b_dt = rt.bias_dtype(dtype)
        pairformer_block_ms[dtype_name] = {}
        paired = compare_attention_backends and dtype in (rt.float16, rt.bfloat16)

        for n in tokens:
            mask = (rt.uniform(shape=(1, n, 1, 1, n)) > 0.1).astype(rt.float32)
            pair_mask = mask.reshape(n, n)
            rt.eval(mask, pair_mask)

            # 1. Triangle Attention across Boltz-2/AF3, ESMFold2/Protenix, BNSHD vs BNHSD, and D=64
            target_tile_variant = "d64_bnshd" if dtype == rt.float32 else "af3_bnshd"
            if compare_query_tiles or "triangle_attention" in selected_ops:
                for variant, heads, head_width, layout in TRIATTN_PROFILES:
                    if compare_query_tiles and variant != target_tile_variant:
                        continue
                    attention, attn_backend, attention_backends = _attention_dispatch(dtype, head_width, paired=paired)
                    q_shape = (1, n, n, heads, head_width) if layout == "BNSHD" else (1, n, heads, n, head_width)
                    q, k, v = (rt.normal(q_shape, dtype=dtype) for _ in range(3))
                    bias = rt.normal((1, 1, heads, n, n), dtype=b_dt)
                    rt.eval(q, k, v, bias)
                    fn = partial(rt.triangle_attention, q, k, v, bias, mask, layout=layout)
                    tile_fns: dict[int, Callable[[], Any]] | None = None
                    if compare_query_tiles:
                        simd_tile = _attention_tile(head_width, dtype, n, tensorops=False)
                        operands = (
                            q,
                            k,
                            v,
                            bias[:, 0],
                            (mask != 0).reshape(1, n, n),
                            rt._mx.array(head_width**-0.5, rt.float32),
                        )
                        rt.eval(*operands)
                        tile_specs = (
                            ((16, 32), (32, 32), (64, 32))
                            if dtype == rt.float32
                            else ((16, 16), (32, 16), (64, 32))
                        )
                        tile_fns = {
                            bq: partial(
                                _simd_forward,
                                *operands,
                                sequence_major=True,
                                has_mask=True,
                                tile=simd_tile._replace(
                                    keys_per_tile=bk,
                                    simdgroups_per_threadgroup=bq // simd_tile.queries_per_simdgroup,
                                ),
                            )
                            for bq, bk in tile_specs
                        }
                        del operands
                    ta_params: dict[str, Any] = {
                        "heads": heads,
                        "head_width": head_width,
                        "layout": layout,
                        "masked": True,
                    }
                    if not is_jax:
                        ta_params["attention_tiles"] = _tile_params(q, k, v, bias, mask, layout, attention_backends)
                    _emit(
                        _record_case(
                            op="triangle_attention",
                            variant=variant,
                            backend=attn_backend,
                            dtype_name=dtype_name,
                            tokens=n,
                            params=ta_params,
                            flops=4.0 * (n**3) * heads * head_width,
                            metal_fn=partial(fn, fallback=rt.primary_fb, backend=attention),
                            simd_fn=partial(fn, fallback=False, backend="simd") if paired else None,
                            query_tile_fns=tile_fns,
                            ref_fn=partial(fn, fallback=True),
                            warmup=warmup,
                            repeats=repeats,
                            compare_cpu=compare_cpu,
                            compare_reference=compare_reference,
                            rt=rt,
                        )
                    )
                    del q, k, v, bias, fn, tile_fns

            if compare_query_tiles:
                del mask, pair_mask
                rt.clear_cache()
                continue

            if not compare_attention_backends:
                # 2. Biased Attention (single-stream, diffusion token transformer, MSA attention)
                if "biased_attention" in selected_ops:
                    for variant, s_heads, s_dim in BIASED_ATTN_PROFILES:
                        qs, ks, vs = (rt.normal((1, n, s_heads, s_dim), dtype=dtype) for _ in range(3))
                        bs = rt.normal((1, s_heads, n, n), dtype=b_dt)
                        ms = (rt.uniform(shape=(1, 1, 1, n)) > 0.1).astype(rt.float32)
                        rt.eval(qs, ks, vs, bs, ms)
                        biased_fn = partial(rt.biased_attention, qs, ks, vs, bs, ms)
                        ba_params: dict[str, Any] = {"heads": s_heads, "head_width": s_dim, "masked": True}
                        if not is_jax:
                            simd_tile = _attention_tile(s_dim, dtype, n, tensorops=False, stats=False)
                            ba_params["attention_tiles"] = {"simd": _tile_info(simd_tile)}
                        _emit(
                            _record_case(
                                op="biased_attention",
                                variant=variant,
                                backend=rt.backend_name if is_jax else "metal_simd",
                                dtype_name=dtype_name,
                                tokens=n,
                                params=ba_params,
                                flops=4.0 * (n**2) * s_heads * s_dim,
                                metal_fn=partial(biased_fn, fallback=rt.primary_fb),
                                ref_fn=partial(biased_fn, fallback=True),
                                warmup=warmup,
                                repeats=repeats,
                                compare_cpu=compare_cpu,
                                compare_reference=compare_reference,
                                rt=rt,
                            )
                        )
                        del qs, ks, vs, bs, ms

                # 3. Triangle Multiplicative Update & SwiGLU across real pair widths (64, 128, 256)
                if "triangle_multiplicative_update" in selected_ops or "swiglu_transition" in selected_ops:
                    for c in pair_widths:
                        x = rt.normal((n, n, c), dtype=dtype)
                        nw_in, nb_in = rt.ones((c,), rt.float32), rt.zeros((c,), rt.float32)
                        if "triangle_multiplicative_update" in selected_ops:
                            nw_out, nb_out, wp_in, wg_in, wp_out, wg_out = _init_trimul_weights(c, dtype, rt)
                            rt.eval(x, nw_in, nb_in, nw_out, nb_out, wp_in, wg_in, wp_out, wg_out)

                            trimul_flops = 12.0 * (n**2) * (c**2) + 2.0 * (n**3) * c
                            for direction in ("outgoing", "incoming"):
                                tm_fn = partial(
                                    rt.triangle_multiplicative_update,
                                    x,
                                    direction=direction,
                                    mask=pair_mask,
                                    norm_in_weight=nw_in,
                                    norm_in_bias=nb_in,
                                    p_in_weight=wp_in,
                                    g_in_weight=wg_in,
                                    norm_out_weight=nw_out,
                                    norm_out_bias=nb_out,
                                    p_out_weight=wp_out,
                                    g_out_weight=wg_out,
                                    residual=True,
                                )
                                _emit(
                                    _record_case(
                                        op="triangle_multiplicative_update",
                                        variant=f"{direction}_c{c}",
                                        backend=rt.trimul_backend(dtype, n, c),
                                        dtype_name=dtype_name,
                                        tokens=n,
                                        params={
                                            "pair_width": c, "direction": direction, "residual": True, "masked": True,
                                        },
                                        flops=trimul_flops,
                                        metal_fn=partial(tm_fn, fallback=rt.primary_fb),
                                        ref_fn=partial(tm_fn, fallback=True),
                                        warmup=warmup,
                                        repeats=repeats,
                                        compare_cpu=compare_cpu,
                                        compare_reference=compare_reference,
                                        rt=rt,
                                    )
                                )
                            del nw_out, nb_out, wp_in, wg_in, wp_out, wg_out

                        if "swiglu_transition" in selected_ops:
                            hidden = 4 * c
                            upd = rt.normal((n, n, c), dtype=dtype)
                            w12, w3 = _init_swiglu_weights(c, hidden, dtype, rt)
                            rt.eval(x, nw_in, nb_in, upd, w12, w3)
                            sg_fn = partial(
                                rt.swiglu_transition,
                                x,
                                nw_in,
                                nb_in,
                                w12,
                                w3,
                                residual=True,
                                update=upd,
                                matmul_dtype=dtype,
                            )
                            _emit(
                                _record_case(
                                    op="swiglu_transition",
                                    variant=f"pair_c{c}_4x",
                                    backend=rt.swiglu_backend(dtype, n * n, c, hidden),
                                    dtype_name=dtype_name,
                                    tokens=n,
                                    params={
                                        "pair_width": c, "hidden_width": hidden, "residual": True, "has_update": True,
                                    },
                                    flops=6.0 * (n**2) * c * hidden,
                                    metal_fn=partial(sg_fn, fallback=rt.primary_fb),
                                    ref_fn=partial(sg_fn, fallback=True),
                                    warmup=warmup,
                                    repeats=repeats,
                                    compare_cpu=compare_cpu,
                                    compare_reference=compare_reference,
                                    rt=rt,
                                )
                            )
                            del upd, w12, w3
                        del x, nw_in, nb_in

                # 4. Single-stream SwiGLU transition (Boltz-2 / AF3 / ESMFold2 c_s=384, 4x)
                if "swiglu_transition" in selected_ops:
                    cs, hs = 384, 1536
                    xs = rt.normal((n, cs), dtype=dtype)
                    us = rt.normal((n, cs), dtype=dtype)
                    nws, nbs = rt.ones((cs,), rt.float32), rt.zeros((cs,), rt.float32)
                    w12s, w3s = _init_swiglu_weights(cs, hs, dtype, rt)
                    rt.eval(xs, us, nws, nbs, w12s, w3s)
                    sgs_fn = partial(
                        rt.swiglu_transition, xs, nws, nbs, w12s, w3s, residual=True, update=us, matmul_dtype=dtype
                    )
                    _emit(
                        _record_case(
                            op="swiglu_transition",
                            variant="single_c384_4x",
                            backend=rt.swiglu_backend(dtype, n, cs, hs),
                            dtype_name=dtype_name,
                            tokens=n,
                            params={"width": cs, "hidden_width": hs, "residual": True, "has_update": True},
                            flops=6.0 * n * cs * hs,
                            metal_fn=partial(sgs_fn, fallback=rt.primary_fb),
                            ref_fn=partial(sgs_fn, fallback=True),
                            warmup=warmup,
                            repeats=repeats,
                            compare_cpu=compare_cpu,
                            compare_reference=compare_reference,
                            rt=rt,
                        )
                    )
                    del xs, us, nws, nbs, w12s, w3s

                # 5. Backward (value_and_grad) benchmarks
                if selected_ops.intersection(BACKWARD_OPS):
                    _run_backward_benchmarks(
                        rt=rt,
                        selected_ops=selected_ops,
                        n=n,
                        dtype=dtype,
                        dtype_name=dtype_name,
                        pair_widths=pair_widths,
                        mask=mask,
                        warmup=warmup,
                        repeats=repeats,
                        compare_cpu=compare_cpu,
                        compare_reference=compare_reference,
                        emit=_emit,
                    )

            # Full Pairformer blocks matching presets for selected pair widths.
            if "pairformer_block" in selected_ops:
                block_ops = (
                    rt.triangle_multiplicative_update,
                    rt.triangle_attention,
                    rt.swiglu_transition,
                    rt.biased_attention,
                )
                for preset in PAIRFORMER_PRESETS:
                    c = preset["pair_width"]
                    if c not in pair_widths:
                        continue
                    ph, pd = preset["pair_heads"], preset["pair_head_width"]
                    sh, sd = preset["single_heads"], preset["single_head_width"]
                    hid = preset["transition_mult"] * c
                    attention, attn_backend, attention_backends = _attention_dispatch(dtype, pd, paired=paired)
                    z = rt.normal((n, n, c), dtype=dtype)
                    q, k, v = (rt.normal((1, n, n, ph, pd), dtype=dtype) for _ in range(3))
                    b_pair = rt.normal((1, 1, ph, n, n), dtype=b_dt)
                    qs, ks, vs = (rt.normal((1, n, sh, sd), dtype=dtype) for _ in range(3))
                    b_single = rt.normal((1, sh, n, n), dtype=b_dt)
                    m_single = (rt.uniform(shape=(1, 1, 1, n)) > 0.1).astype(rt.float32)
                    nw, nb, wp_in, wg_in, wp_out, wg_out = _init_trimul_weights(c, dtype, rt)
                    w12, w3 = _init_swiglu_weights(c, hid, dtype, rt)
                    block_tensors = (
                        z, pair_mask, q, k, v, b_pair, mask, qs, ks, vs, b_single, m_single,
                        nw, nb, wp_in, wg_in, wp_out, wg_out, w12, w3,
                    )
                    rt.eval(*block_tensors)
                    block_fn = partial(_run_pairformer_block, block_ops, block_tensors, dtype)

                    block_flops = (
                        2.0 * (12.0 * (n**2) * (c**2) + 2.0 * (n**3) * c)
                        + 2.0 * (4.0 * (n**3) * ph * pd)
                        + 6.0 * (n**2) * c * hid
                        + 4.0 * (n**2) * sh * sd
                    )
                    pb_params: dict[str, Any] = {
                        "pair_width": c,
                        "pair_heads": ph,
                        "pair_head_width": pd,
                        "single_heads": sh,
                        "single_head_width": sd,
                        "hidden_width": hid,
                    }
                    if not is_jax:
                        pb_params["attention_tiles"] = _tile_params(
                            q, k, v, b_pair, mask, "BNSHD", attention_backends
                        )
                    rec = _record_case(
                        op="pairformer_block",
                        variant=preset["name"],
                        backend=rt.backend_name if is_jax else f"{rt.trimul_backend(dtype, n, c)}+{attn_backend}",
                        dtype_name=dtype_name,
                        tokens=n,
                        params=pb_params,
                        flops=block_flops,
                        metal_fn=partial(block_fn, fb=rt.primary_fb, backend=attention),
                        simd_fn=partial(block_fn, fb=False, backend="simd") if paired else None,
                        ref_fn=partial(block_fn, fb=True),
                        warmup=warmup,
                        repeats=repeats,
                        compare_cpu=compare_cpu,
                        compare_reference=compare_reference,
                        rt=rt,
                    )
                    _emit(rec)
                    pairformer_block_ms[dtype_name].setdefault(preset["name"], {})[str(n)] = rec["median_ms"]
                    del block_tensors, block_fn, z, q, k, v, b_pair, qs, ks, vs, b_single, m_single
                    del nw, nb, wp_in, wg_in, wp_out, wg_out, w12, w3

            if not compare_attention_backends and "jax_runtime" in selected_ops:
                _run_jax_runtime_benchmarks(
                    rt=rt,
                    n=n,
                    dtype=dtype,
                    dtype_name=dtype_name,
                    pair_width=pair_widths[-1],
                    pair_mask=pair_mask,
                    warmup=warmup,
                    repeats=repeats,
                    emit=_emit,
                )

            if not compare_attention_backends and "jax_training" in selected_ops:
                _run_jax_training_benchmarks(
                    rt=rt,
                    n=n,
                    dtype=dtype,
                    dtype_name=dtype_name,
                    pair_width=pair_widths[-1],
                    mask=mask,
                    warmup=warmup,
                    repeats=repeats,
                    compare_reference=compare_reference,
                    emit=_emit,
                )

            del mask, pair_mask
            rt.clear_cache()

    summary: dict[str, Any] = {
        "total_cases": len(results),
        "peak_tflops": max((r["tflops"] for r in results), default=0.0),
        "pairformer_block_ms": pairformer_block_ms,
    }
    if compare_reference and (gm := _geomean_speedup(results, "speedup_vs_reference")) is not None:
        summary["geometric_mean_speedup_vs_reference"] = gm
    if compare_cpu and (gm := _geomean_speedup(results, "speedup_vs_cpu")) is not None:
        summary["geometric_mean_speedup_vs_cpu"] = gm
    return results, summary


def build_payload(
    *,
    system_info: dict[str, Any],
    config: dict[str, Any],
    results: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the versioned JSON payload for benchmark submission."""
    mlx_version: str | None = None
    try:
        import mlx.core as mx

        mlx_version = getattr(mx, "__version__", None)
    except Exception:
        pass

    jax_version: str | None = None
    try:
        import jax

        jax_version = getattr(jax, "__version__", None)
    except Exception:
        pass

    cueq_version: str | None = None
    try:
        import cuequivariance_jax

        cueq_version = getattr(cuequivariance_jax, "__version__", None)
    except Exception:
        pass

    package: dict[str, Any] = {
        "name": "highpairformer",
        "version": _package_version(),
        "mlx_version": mlx_version,
        "python_version": platform.python_version(),
    }
    if jax_version is not None:
        package["jax_version"] = jax_version
    if cueq_version is not None:
        package["cueq_version"] = cueq_version
    if config.get("compare_attention_backends") or config.get("compare_query_tiles"):
        from highpairformer.kernels.metal._shaders import ATTENTION, ATTENTION_D32_16Q, ATTENTION_D32_16Q_HEADER

        hashes = {
            "simd": hashlib.sha256((ATTENTION + ATTENTION_D32_16Q_HEADER + ATTENTION_D32_16Q).encode()).hexdigest()
        }
        if config.get("compare_attention_backends"):
            from highpairformer.mlx import _tensorops

            hashes["tensorops"] = hashlib.sha256((_tensorops._HEADER + _tensorops._SOURCE).encode()).hexdigest()
        package["attention_shader_sha256"] = hashes

    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package": package,
        "system": system_info,
        "config": config,
        "results": results,
        "summary": summary,
    }


def _jsonl_record(kind: str, body: dict[str, Any]) -> str:
    return json.dumps({"type": kind, **body}, separators=(",", ":"))


def payload_to_jsonl_lines(payload: dict[str, Any]) -> list[str]:
    """Serialize a benchmark payload into JSONL lines (``meta``, ``result``..., ``summary``)."""
    meta = {k: payload[k] for k in ("schema_version", "timestamp_utc", "package", "system", "config")}
    return [
        _jsonl_record("meta", meta),
        *(_jsonl_record("result", rec) for rec in payload["results"]),
        _jsonl_record("summary", payload["summary"]),
    ]


def _compress_zstd(data: bytes) -> bytes:
    """Compress *data* with zstd (stdlib ``compression.zstd`` on Python 3.14+, else ``zstandard``)."""
    try:
        std_zstd = importlib.import_module("compression.zstd")
    except ImportError:
        zstandard = importlib.import_module("zstandard")
        return bytes(zstandard.ZstdCompressor().compress(data))
    return bytes(std_zstd.compress(data))


def publish_benchmark(
    payload: dict[str, Any], endpoint: str = DEFAULT_ENDPOINT, *, timeout: float = 20.0
) -> dict[str, Any]:
    """POST the zstd-compressed sanitized JSONL payload to the remote endpoint."""
    jsonl = "\n".join(payload_to_jsonl_lines(payload)) + "\n"
    body = _compress_zstd(jsonl.encode("utf-8"))
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/x-ndjson",
            "Content-Encoding": "zstd",
            "Accept": "application/json",
            "User-Agent": f"highpairformer/{payload['package']['version']}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
        if not raw:
            return {"status": resp.status}
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"status": resp.status, "body": parsed}
        except json.JSONDecodeError:
            return {"status": resp.status, "body": raw}


def parse_compare(spec: str) -> tuple[bool, bool]:
    """Parse ``--compare`` comma-separated spec into ``(compare_reference, compare_cpu)``."""
    tokens = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    if not tokens or tokens == ["none"]:
        return False, False
    valid = {"reference", "cpu"}
    unknown = [tok for tok in tokens if tok not in valid]
    if unknown:
        raise ValueError(f"invalid --compare value(s): {', '.join(unknown)} (expected reference, cpu, or none)")
    return "reference" in tokens, "cpu" in tokens


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hpfbench",
        description="Benchmark highpairformer Metal/MLX or CUDA/JAX (cueq) kernels across pairformer profiles.",
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_CHOICES,
        default="auto",
        help="Execution backend: auto (mlx on Apple Silicon, jax/cueq on CUDA), mlx, or jax",
    )
    parser.add_argument(
        "--tokens",
        nargs="+",
        type=int,
        default=None,
        help="Sequence lengths N (default: 256 384 512; with --quick: 128 256)",
    )
    parser.add_argument(
        "--dtypes",
        nargs="+",
        choices=MLX_DTYPES,
        help="Select the precisions to benchmark (defaults to fp32 fp16, or fp32 with --compare-query-tiles)",
    )
    parser.add_argument(
        "--ops",
        nargs="+",
        choices=OP_CHOICES,
        default=None,
        help="Select operations to benchmark (default: core MLX ops; pass jax_runtime to include JAX-to-MLX runtime)",
    )
    parser.add_argument(
        "--pair-widths",
        nargs="+",
        type=int,
        default=None,
        help="Pair channel widths c_z for TriMul and SwiGLU (default: 64 128 256; with --quick: 128)",
    )
    parser.add_argument("--repeats", type=int, default=None, help="Timed repeats per case (default: 5; --quick: 3)")
    parser.add_argument("--warmup", type=int, default=None, help="Warmup iterations (default: 2; --quick: 1)")
    parser.add_argument("--quick", action="store_true", help="Use smaller defaults (N=128,256, c_z=128)")
    parser.add_argument(
        "--backward",
        action="store_true",
        help="Benchmark fused Metal backward (value_and_grad) ops instead of forward-only defaults",
    )
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument(
        "--compare-attention-backends",
        action="store_true",
        help="Compare FP16/BF16 SIMD and TensorOps on macOS 26.3+ for triangle attention and Pairformer blocks.",
    )
    comparisons.add_argument(
        "--compare-query-tiles",
        action="store_true",
        help="Compare SIMD query/key tiles (BQ=16/32/64 at D=64 FP32, or D=32 FP16/BF16)",
    )
    parser.add_argument(
        "--compare",
        help="Comma-separated reference, cpu, or none (default: none)",
    )
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="Benchmark submission URL")
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Opt in to publish sanitized results (no serial/raw UUID) to the leaderboard endpoint",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print JSONL output without uploading")
    parser.add_argument("--jsonl", action="store_true", help="Stream JSONL records to stdout instead of a table")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to stream JSONL results locally")
    args = parser.parse_args(argv)

    resolved_backend = _resolve_backend(args.backend)
    if args.dtypes is None:
        if args.compare_query_tiles:
            args.dtypes = ["fp32"]
        elif resolved_backend == "jax":
            args.dtypes = list(DEFAULT_JAX_DTYPES)
        else:
            args.dtypes = list(DEFAULT_DTYPES)
    if args.backward and args.ops is None:
        args.ops = list(BACKWARD_OPS)
    args.tokens = args.tokens if args.tokens is not None else ([128, 256] if args.quick else [256, 384, 512])
    args.pair_widths = args.pair_widths if args.pair_widths is not None else ([128] if args.quick else [64, 128, 256])
    args.repeats = args.repeats if args.repeats is not None else (3 if args.quick else 5)
    args.warmup = args.warmup if args.warmup is not None else (1 if args.quick else 2)

    if min(*args.tokens, *args.pair_widths, args.repeats) < 1:
        parser.error("token lengths, pair widths, and repeat count must be positive")
    if args.warmup < 0:
        parser.error("warmup iterations must be non-negative")
    compare = args.compare if args.compare is not None else "none"
    try:
        if args.compare_attention_backends:
            _check_attention_comparison(args.dtypes)
        if args.compare_query_tiles and resolved_backend == "jax":
            raise ValueError("--compare-query-tiles is only supported on the MLX/Metal backend")
        compare_reference, compare_cpu = parse_compare(compare)
    except ValueError as exc:
        parser.error(str(exc))

    system_info = collect_system_info()
    status_out = sys.stderr if args.jsonl else sys.stdout
    chip = system_info.get("chip") or ("Unknown GPU" if resolved_backend == "jax" else "Unknown Apple Silicon")
    if resolved_backend == "jax" and not system_info.get("metal_family") and sys.platform != "darwin":
        details = [
            f"backend={system_info.get('backend') or 'jax'}",
            *([] if not system_info.get("gpu_architecture") else [str(system_info["gpu_architecture"])]),
            *([] if not system_info.get("memory_gb") else [f"{system_info['memory_gb']:.0f} GB"]),
            str(system_info.get("os_version") or platform.system()),
        ]
        print(f"highpairformer v{_package_version()} benchmark — {chip} ({', '.join(details)})", file=status_out)
    else:
        mem = f"{system_info['memory_gb']:.0f} GB" if system_info.get("memory_gb") else "unknown RAM"
        gpu = f"{system_info['gpu_cores']}-core GPU" if system_info.get("gpu_cores") else "Apple GPU"
        os_ver = system_info["os_version"]
        print(
            f"highpairformer v{_package_version()} benchmark — {chip} ({gpu}, {mem}, macOS {os_ver})",
            file=status_out,
        )

    if system_info.get("low_power_mode") is True:
        print(
            "\nWARNING: macOS Low Power Mode is ON! GPU clocks are throttled and benchmark results will be "
            "significantly slower.\n         Disable Low Power Mode in System Settings -> Battery for accurate "
            "measurements.\n",
            file=sys.stderr,
        )

    config = {
        "backend": resolved_backend,
        "tokens": args.tokens,
        "dtypes": args.dtypes,
        "pair_widths": args.pair_widths,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "compare_cpu": compare_cpu,
        "compare_reference": compare_reference,
        "compare_attention_backends": args.compare_attention_backends,
        "compare_query_tiles": args.compare_query_tiles,
    }
    if args.ops is not None:
        config["ops"] = args.ops
    meta_payload = build_payload(system_info=system_info, config=config, results=[], summary={})
    meta_line = payload_to_jsonl_lines(meta_payload)[0]

    with contextlib.ExitStack() as stack:
        out_fh = stack.enter_context(args.output.open("w", encoding="utf-8")) if args.output is not None else None

        def _write_jsonl(line: str) -> None:
            if out_fh is not None:
                out_fh.write(line + "\n")
                out_fh.flush()
            if args.jsonl:
                print(line, flush=True)

        _write_jsonl(meta_line)

        try:
            results, summary = run_benchmarks(
                tokens=args.tokens,
                dtypes=args.dtypes,
                pair_widths=args.pair_widths,
                repeats=args.repeats,
                warmup=args.warmup,
                ops=args.ops,
                backend=resolved_backend,
                compare_cpu=compare_cpu,
                compare_reference=compare_reference,
                compare_attention_backends=args.compare_attention_backends,
                compare_query_tiles=args.compare_query_tiles,
                on_result=(lambda rec: _write_jsonl(_jsonl_record("result", rec))) if (out_fh or args.jsonl) else None,
                quiet=args.jsonl,
            )
        except _MetalCompileError as exc:
            print(
                f"hpfbench: Metal compilation failed on {chip} (macOS {system_info['os_version']}).\n{exc}",
                file=sys.stderr,
            )
            if "tensorops" in exc.kernel.lower():
                dtype = "fp16" if system_info.get("nax_available") is False else "fp32"
                print(f"For SIMD triangle attention on this Mac, run `hpfbench --dtypes {dtype}`.", file=sys.stderr)
            return 1

        _write_jsonl(_jsonl_record("summary", summary))

    payload = {**meta_payload, "results": results, "summary": summary}

    if not args.jsonl:
        print(f"\nCompleted {summary['total_cases']} cases (peak {summary['peak_tflops']:.2f} TFLOPS).")
        if "geometric_mean_speedup_vs_reference" in summary:
            print(f"Geometric mean speedup vs GPU reference: {summary['geometric_mean_speedup_vs_reference']:.2f}x")
        if "geometric_mean_speedup_vs_cpu" in summary:
            print(f"Geometric mean speedup vs CPU: {summary['geometric_mean_speedup_vs_cpu']:.2f}x")

    if args.output is not None:
        print(f"Saved JSONL benchmark results to {args.output}", file=status_out)

    if args.dry_run:
        if not args.jsonl:
            for line in payload_to_jsonl_lines(payload):
                print(line)
        return 0

    if not args.publish:
        return 0

    print(
        f"\nPublishing sanitized results (serial stripped, hardware UUID scrypt-hashed) to {args.endpoint} ...",
        file=status_out,
    )
    try:
        resp = publish_benchmark(payload, endpoint=args.endpoint)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"Failed to publish benchmark results: {exc}", file=sys.stderr)
        print("Results were not uploaded; pass --output results.jsonl to save locally.", file=sys.stderr)
        return 1

    url = resp.get("url")
    bench_id = resp.get("id")
    if url:
        print(f"Published: {url}", file=status_out)
    elif bench_id:
        print(f"Published benchmark id: {bench_id}", file=status_out)
    else:
        print(f"Published successfully: {resp}", file=status_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
