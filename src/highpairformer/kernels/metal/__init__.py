"""Shared Metal Shading Language (MSL) sources for MLX and PyTorch MPS."""

from highpairformer.kernels.metal._shaders import (
    ATTENTION,
    GEMM_RESIDUAL_FP16,
    LN_CHFIRST_HALF,
    LN_HALF,
    NORMALIZE,
    SWIGLU_GATE,
    SWIGLU_UP_GATE_FP16,
    TRIMUL_BMM_FP16_TO_FP32,
    TRIMUL_IN_PACK_FP16,
    TRIMUL_OUT_GATE_FP16,
)

__all__ = [
    "ATTENTION",
    "GEMM_RESIDUAL_FP16",
    "LN_CHFIRST_HALF",
    "LN_HALF",
    "NORMALIZE",
    "SWIGLU_GATE",
    "SWIGLU_UP_GATE_FP16",
    "TRIMUL_BMM_FP16_TO_FP32",
    "TRIMUL_IN_PACK_FP16",
    "TRIMUL_OUT_GATE_FP16",
]
