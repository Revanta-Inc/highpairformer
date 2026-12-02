# highpairformer

Apple Silicon Metal kernels for biomolecular pairformer models — a drop-in replacement for NVIDIA `cuequivariance-jax` and `cuequivariance-torch` on macOS, with native **JAX**, **PyTorch (MPS)**, and **MLX** frontends.

No Xcode installation or C++ build toolchain is required: Metal Shading Language (MSL) kernels compile in-process via Apple's Metal framework on first use (`mx.fast.metal_kernel` for MLX/JAX, `torch.mps.compile_shader` for PyTorch).

## Features

- **Drop-in `cuequivariance` ops**:
  - `triangle_attention` — FlashAttention-style triangle attention with pair bias and mask
  - `triangle_multiplicative_update` — outgoing and incoming triangle multiplicative updates with fused FP16 packing, FP32-accumulated BMM (overflow-safe past `65504`), and fused output gating
  - `biased_attention` — pair-biased multi-head self-attention
  - `swiglu_transition` — fused LayerNorm + SwiGLU up/gate projection + down GEMM with optional residual addition
- **Three first-class frontends** sharing one MSL kernel library (`highpairformer.kernels.metal`):
  - **JAX (`highpairformer` / `highpairformer.jax`)**: drop-in `cuequivariance_jax` API plus a pure-Python Jaxpr-to-MLX runtime (`jit`, `filter_jit`, `grad`, `value_and_grad`) running forward passes on custom Metal kernels and standard JAX reverse-mode autodiff (`jax.grad`, `jax.checkpoint`, `lax.scan`) on Apple GPU without `jax-mps`.
  - **PyTorch (`highpairformer.torch`)**: drop-in `cuequivariance_torch` API backed by `torch.mps.compile_shader` on MPS with `torch.autograd` support (zero MLX dependency) and automatic CPU/non-MPS fallback.
  - **MLX (`highpairformer.mlx`)**: zero-overhead native MLX kernels with VJP, JVP, and `vmap` support.

## Requirements

- **Hardware**: Apple Silicon (`arm64` — M1, M2, M3, M4, M5 or newer; native `arm64` Python, not Rosetta)
- **macOS**: **macOS 14.0 (Sonoma)** or newer for Metal SIMD-group kernels (`mlx` and PyTorch MPS `torch.mps.compile_shader`, Metal 3.1 `bfloat` support)
  - **macOS 26.3** or newer is required for optional Metal TensorOps / Neural Accelerator (`NAX`) triangle attention (`backend="tensorops"`); earlier macOS versions automatically use the SIMD-group Metal kernels.
- **Python**: 3.12 or newer
- **Xcode**: Not required (kernels compile in-process via Apple's Metal framework)
- **Non-macOS / CPU**: Pure-JAX and pure-PyTorch reference fallbacks run automatically on Linux/CPU/CUDA for portable codebases.

## Installation

Install only the framework extra you need:

```bash
# JAX on Apple Silicon (uses MLX Metal backend)
uv add "highpairformer[jax,mlx]"
# Optional: Equinox filter_jit support
uv add "highpairformer[jax,mlx,equinox]"

# PyTorch on Apple Silicon (MPS Metal shaders)
uv add "highpairformer[torch]"

# Native MLX only
uv add "highpairformer[mlx]"
```

## Quick Start

### JAX (`cuequivariance_jax` drop-in)

```python
import highpairformer as cueq  # or: import highpairformer.jax as cueq

@cueq.jit
def pair_block(q, k, v, bias, mask):
    out, lse, amax = cueq.triangle_attention(q, k, v, bias, mask=mask)
    return out
```

Reverse-mode autodiff works out of the box with `cueq.grad` / `cueq.value_and_grad` (or standard `jax.grad` inside `cueq.jit`):

```python
loss, grads = cueq.value_and_grad(loss_fn)(params, x)
```

### PyTorch (`cuequivariance_torch` drop-in)

```python
import torch
import highpairformer.torch as cueq

device = torch.device("mps")
out = cueq.triangle_attention(q, k, v, bias, mask=mask)
out.sum().backward()
# Pass return_aux=True for (out, lse, amax)
```

### Native MLX

```python
import highpairformer.mlx as hp

out, lse, amax = hp.triangle_attention(q, k, v, bias, mask=mask)
```

## Performance Tips: Native Layouts & Fusion

While `highpairformer` defaults to `cuequivariance`-compatible shapes so existing models run as a drop-in replacement, using its native layouts and fused residual options avoids redundant memory traffic on Apple Silicon's unified memory:

- **Prefer `layout="BNSHD"` over `layout="BNHSD"` in `triangle_attention`**:
  `cuequivariance` expects `BNHSD` (`[B, N, H, S, D]`), which forces callers to transpose `Q`, `K`, and `V` out of linear projection order (`[B, N, S, H, D]`) before attention and transpose the output back afterward — four full `O(N^2 H D)` pair-tensor copies per layer. `highpairformer`'s Metal attention kernel reads and writes `BNSHD` (`[B, N, S, H, D]`) directly with zero transpose:

  ```python
  # Zero-transpose path (no BNHSD permutes before or after attention):
  out, lse, amax = cueq.triangle_attention(q, k, v, bias, mask=mask, layout="BNSHD")
  ```

- **Skip unused softmax statistics**:
  During inference, use `biased_attention` (always output-only `BNSHD`) or keep `return_aux=False` in `highpairformer.torch.triangle_attention`. Both compile the Metal kernel with `HPF_OUTPUT_ONLY`, avoiding allocating and writing `lse` and `amax` and unlocking wider query tiles (`BQ=64`).

- **Fuse residual additions**:
  Pass `residual=True` to `triangle_multiplicative_update` (and `update=...`, `residual=True` to `swiglu_transition`) to fold residual additions into the LayerNorm load and output GEMM epilogue instead of launching separate elementwise passes over the pair tensor.

## Benchmarks

![Median Boltz-2 prediction time on Apple M1 Max. PyTorch MPS vs. highpairformer.mlx in seconds. FP32 fresh CLI, 58.79 vs. 47.77. FP32 model resident, 40.30 vs. 27.46. BF16 mixed fresh CLI, 61.73 vs. 49.30. BF16 mixed model resident, 39.19 vs. 29.82.](docs/benchmarks/boltz2-mps.svg)

Both backends used `--accelerator mps` to predict one 238-residue GFP monomer without an MSA. The highpairformer variant ran triangle attention and multiplication in MLX. BF16 mixed precision used a local MPS override and kept diffusion sampling in FP32. Each bar shows the median of four timings, with backend order alternated between blocks. Resident timings use two repeats in each of two loaded-model sessions per backend. [Boltz-2 revision](https://github.com/Novel-Therapeutics/boltz-community/commit/d91963a31900df736accc2eaf6e722b8ebf9f586) · [Vega source](docs/benchmarks/boltz2-mps.vg.json)

### Kernel benchmark suite

Run the standardized Apple Silicon Metal benchmark suite directly via `uvx` / `uv tool run`:

```bash
uv tool run --from "highpairformer[mlx]" highpairformer-benchmark
# or:
uvx --from "highpairformer[mlx]" highpairformer-benchmark
```

The benchmark sweeps real biomolecular pairformer shapes across `N ∈ {256, 384, 512}`, `c_z ∈ {64, 128, 256}`, and `float16`/`bfloat16` — covering Boltz-2 / AlphaFold3 (`c_z=128`, `H=4×32`, `c_s=384`) and ESMFold2 / Protenix-v2 (`c_z=256`, `H=8×32`, `c_token=768`) layouts (`BNSHD` and `BNHSD`), `biased_attention`, `triangle_multiplicative_update`, `swiglu_transition`, and full `pairformer_block` presets. It collects sanitized hardware metadata via `system_profiler SPHardwareDataType` (never sending serial numbers or raw UUIDs, and deriving a deterministic scrypt-hashed `hardware_uuid_hash` for deduplication) and warns if macOS Low Power Mode is enabled.

Results stay local by default. Useful flags:
- `--publish`: opt in to upload the sanitized benchmark report to `https://highpairformer.revanta.xyz/v1/benchmarks`.
- `--compare reference` (default): choose comma-separated baselines (`reference`, `cpu`, `reference,cpu`, or `none`).
- `--quick`: smaller grid (`N=128, 256`, `float16`, `c_z=128`).
- `--jsonl`: stream JSONL records (`meta`, `result`, `summary`) directly to stdout instead of a table.
- `--output results.jsonl` / `--dry-run`: stream JSONL to a file or print the full JSONL report.

## Architecture

```text
src/highpairformer/
├── _precision.py           # Shared Precision enum (cuequivariance-compatible)
├── kernels/metal/          # Shared MSL kernel source (_shaders.py)
├── mlx/                    # Native MLX frontend (mx.fast.metal_kernel)
├── jax/                    # JAX cueq ops + Jaxpr-to-MLX runtime & autodiff
└── torch/                  # PyTorch cueq ops + torch.mps.compile_shader backend
```

## Environment Variables

- `HIGHPAIRFORMER_MLX=0`: disable the JAX-to-MLX runtime and fall back to standard JAX execution.
- `HIGHPAIRFORMER_MLX_FP16=0`: disable fused FP16 Metal kernels in the JAX runtime (keep native BF16/FP32).

## License

Apache License 2.0. See [LICENSE](LICENSE).
