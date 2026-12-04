# highpairformer

highpairformer runs biomolecular Pairformer layers on Apple Silicon. Use its Metal kernels as drop-in replacements for the NVIDIA cuEquivariance triangle operations in JAX and PyTorch, or call them directly from MLX.

## Installation

The Metal kernels require an Apple Silicon Mac (M1 or later) and Python 3.12 or newer. Choose the extra for your model.

| Model framework | Install with uv | How it runs |
| --- | --- | --- |
| JAX | `uv add "highpairformer[jax,mlx]"` | `highpairformer.jit` runs traced JAX computations on the GPU through MLX, using a standard CPU installation of JAX. |
| JAX with Equinox | `uv add "highpairformer[jax,mlx,equinox]"` | Adds `highpairformer.filter_jit` support for Equinox models. |
| PyTorch | `uv add "highpairformer[torch]"` | Uses PyTorch’s own MPS shader compiler (`torch.mps.compile_shader`) and falls back to native PyTorch operations on other devices. |
| MLX | `uv add "highpairformer[mlx]"` | Operates on MLX arrays and supports `mx.vjp`, `mx.jvp`, and `mx.vmap`. |

## Quick start

Triangle attention takes queries, keys, and values in cuEquivariance’s `BNHSD` layout (`[batch, pair row, head, sequence position, head width]`). Try any frontend below with the same inputs for one 16-residue chain and four heads of width 32.

```python
import numpy as np

rng = np.random.default_rng(0)
shape = (1, 16, 4, 16, 32)
q, k, v = (rng.standard_normal(shape, dtype=np.float32) for _ in range(3))
bias = np.zeros((1, 1, 4, 16, 16), dtype=np.float32)
mask = np.ones((1, 16, 1, 1, 16), dtype=bool)
inputs = (q, k, v, bias, mask)
```

The additive bias is shared across pair rows. The optional mask selects which keys each row can attend to. The output has the same shape as `q`. The two softmax statistics, `lse` and `amax`, give the log-sum-exp and maximum logit for each query.

### JAX

Replace `cuequivariance_jax` with `highpairformer` (also available as `highpairformer.jax`) and wrap the function in `cueq.jit` to run it on the GPU.

```python
import jax.numpy as jnp
import highpairformer as cueq

@cueq.jit
def pair_block(q, k, v, bias, mask):
    out, lse, amax = cueq.triangle_attention(q, k, v, bias, mask=mask)
    return out

q, k, v, bias, mask = map(jnp.asarray, inputs)
out = pair_block(q, k, v, bias, mask)
```

Use `cueq.value_and_grad` to get a scalar loss and its gradient with respect to the queries. The runtime also supports `cueq.grad`, `jax.grad`, `jax.checkpoint`, and `jax.lax.scan`.

```python
def loss_fn(q, k, v, bias, mask):
    return pair_block(q, k, v, bias, mask).sum()

loss, dq = cueq.value_and_grad(loss_fn)(q, k, v, bias, mask)
```

### PyTorch

Replace `cuequivariance_torch` with `highpairformer.torch` and place the inputs on `mps`. By default, the call returns only the attention output. Pass `return_aux=True` for `(out, lse, amax)`.

```python
import torch
import highpairformer.torch as cueq

q, k, v, bias, mask = (torch.as_tensor(x, device="mps") for x in inputs)
q.requires_grad_()
out = cueq.triangle_attention(q, k, v, bias, mask=mask)
out.sum().backward()
```

The backward pass writes the query gradient to `q.grad`.

### Native MLX

Pass MLX arrays to `highpairformer.mlx` and evaluate the returned arrays with `mx.eval`.

```python
import mlx.core as mx
import highpairformer.mlx as hp

q, k, v, bias, mask = map(mx.array, inputs)
out, lse, amax = hp.triangle_attention(q, k, v, bias, mask=mask)
mx.eval(out, lse, amax)
```

## Choosing operations and layouts

If your model projects queries, keys, and values in `[B, N, S, H, D]` order, pass those projections directly with `layout="BNSHD"`. The Metal kernel preserves that order, saving three input transposes and one output transpose per layer.

```python
out, lse, amax = hp.triangle_attention(q_proj, k_proj, v_proj, bias, mask=mask, layout="BNSHD")
```

- `triangle_attention` uses FlashAttention-style tiling along each pair row. For a token stream shaped `[..., S, H, D]`, use `biased_attention`. It skips writing the softmax statistics, as does PyTorch triangle attention with `return_aux=False`. Both allow wider query tiles on eligible shapes.
- `triangle_multiplicative_update` applies an incoming or outgoing update to a square pair tensor. The fused FP16 path packs the projections, accumulates the batched matrix product in FP32 so intermediate sums can exceed 65,504, and gates the output. MLX and PyTorch can fuse the residual addition with `residual=True`.
- `swiglu_transition` applies LayerNorm, the SwiGLU gate and up projections, and the down projection. Pass `update` to add a previous update before normalization. With `residual=True`, the fused FP16 path can add the residual while writing the output.
- In MLX, `adaptive_layer_norm(x, scale, shift)` normalizes the last axis and applies broadcastable conditioning. A denoiser can supply `mx.sigmoid(scale_logits)` for a gate or `1 + delta` for residual scaling, pack conditioning projections across layers, and follow with `biased_attention`.

## Benchmarks

### Boltz-2 prediction

On an M1 Max with a 32-core GPU, the Boltz MLX adapter achieved a **1.68× speedup for GFP** and **2.29× for pancreatic α-amylase** over PyTorch MPS. The chart times the trunk and diffusion sampler with the model and input already resident in memory.

![Median resident FP32 Boltz-2 trunk and diffusion time on Apple M1 Max. For GFP, PyTorch MPS took 36.64 seconds and the MLX adapter took 21.85 seconds. For pancreatic α-amylase, they took 166.43 and 72.58 seconds, respectively.](https://raw.githubusercontent.com/Revanta-Inc/highpairformer/main/docs/benchmarks/boltz2-mps.svg)

Each prediction used FP32, `--accelerator mps`, seed 42, three recycles, 200 denoising steps, one diffusion sample, and an empty MSA. Each backend ran GFP (238 residues) four times and mature human pancreatic α-amylase (496 residues, AMY2A positions 16–511) twice. [GFP sequence](https://www.uniprot.org/uniprotkb/P42212/entry) · [α-amylase sequence](https://www.uniprot.org/uniprotkb/P04746/entry)

Each bar shows the median combined time. Its trunk and diffusion segments average the stage times of the two runs that determine that median. [Boltz revision](https://github.com/Novel-Therapeutics/boltz-community/commit/d91963a31900df736accc2eaf6e722b8ebf9f586)


### Kernel benchmark suite

Run the latest compatible release of `hpfbench` with `uvx` (the short form of `uv tool run`).

```sh
uvx --upgrade --from "highpairformer[mlx]" hpfbench
```

The default suite measures `fp32` and `fp16` (`bf16` is opt-in via `--dtypes`) at 256, 384, and 512 tokens with pair widths of 64, 128, and 256, and skips baseline comparisons (`--compare none`) by default. It covers both triangle attention layouts, biased attention, triangle multiplication, SwiGLU, and complete Pairformer blocks. The Boltz-2 and AlphaFold 3 profiles use 128 pair channels (4 heads × 32) and 384 single channels. The ESMFold2 and Protenix-v2 profiles include 256 pair channels (8 × 32) and 768 diffusion token channels.

| Option | Effect |
| --- | --- |
| `--quick` | Run at 128 and 256 tokens, pair width 128, 1 warmup, and 3 repeats. |
| `--dtypes fp32 fp16 bf16` | Choose one or more precisions (defaults to `fp32 fp16`, or `fp32` with `--compare-query-tiles`). |
| `--ops ...` | Filter operations (`triangle_attention`, `biased_attention`, `triangle_multiplicative_update`, `swiglu_transition`, `pairformer_block`). |
| `--tokens ...` / `--pair-widths ...` | Override sequence lengths `N` and pair channel widths `c_z`. |
| `--compare` | Choose `reference` (MLX on GPU), `cpu`, `reference,cpu`, or `none` (default: `none`). |
| `--compare-query-tiles` | Compare SIMD query/key tiles (`16x32`, `32x32`, `64x32` at `D=64` `fp32`; `16x16`, `32x16`, `64x32` at `D=32` `fp16`/`bf16`). |
| `--jsonl` | Stream `meta`, `result`, and `summary` records to stdout. |
| `--output results.jsonl` | Stream the records to a file. |
| `--dry-run` | Run the benchmark and print the full JSONL report locally. |
| `--publish` | Upload the zstd-compressed JSONL report to `https://bench.revanta.xyz/v1/highpairformer`. Results stay local by default. |

The report strips serial numbers and raw UUIDs from `system_profiler` metadata. A deterministic scrypt hash identifies repeat submissions from the same Mac. The CLI warns when Low Power Mode is on.

#### Compare attention backends

On macOS 26.3 or later, compare `fp16` and/or `bf16` SIMD and TensorOps on the same triangle attention and Pairformer block cases from this checkout.

```sh
uv run --extra mlx hpfbench --compare-attention-backends --dtypes fp16 bf16 --tokens 256 384 512 --repeats 15 --output attention.jsonl
```

The TensorOps kernel passes softmax row values and probabilities through threadgroup memory on Metal 4.0. On Metal 4.1 it can keep them in registers when the tensor layouts match.

## Architecture

All three frontends share the Metal shader sources.

```text
src/highpairformer/
├── _precision.py     # cuEquivariance-compatible Precision enum
├── kernels/metal/    # Shared Metal shaders and SIMD attention tile selection
├── mlx/              # Native MLX operations built with mx.fast.metal_kernel
├── jax/              # JAX operations, Jaxpr-to-MLX runtime, and autodiff
└── torch/            # PyTorch operations and torch.mps.compile_shader backend
```

## Environment variables

These settings apply to the JAX runtime.

| Setting | Effect |
| --- | --- |
| `HIGHPAIRFORMER_MLX=0` | Run through standard JAX on its configured backend. |

## License

[Apache License 2.0](https://github.com/Revanta-Inc/highpairformer/blob/main/LICENSE)
