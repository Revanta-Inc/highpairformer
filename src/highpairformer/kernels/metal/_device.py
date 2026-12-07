"""Framework-independent Apple Silicon GPU capability classification."""

import re
from dataclasses import dataclass
from functools import cache

_ARCH_RE = re.compile(r"^applegpu_g(\d+)")
_NAME_RE = re.compile(r"^Apple\s+M(\d+)\b")


@dataclass(frozen=True, slots=True)
class AppleGPUCapabilities:
    """Architectural capability flags derived from an Apple GPU generation."""

    generation: int | None
    dynamic_caching: bool

    @property
    def static_registers(self) -> bool:
        return self.generation is not None and not self.dynamic_caching


@cache
def apple_gpu_generation(identifier: str | None) -> int | None:
    """Return Apple Silicon generation (1=M1, 2=M2, ...) from an MLX arch or MPS device name."""
    if not identifier:
        return None
    text = identifier.strip()
    if match := _ARCH_RE.match(text):
        # Apple GPU family numbers start at g13 for M1, g14 for M2, g15 for M3, etc.
        gen = int(match.group(1)) - 12
        return gen if gen >= 1 else None
    if match := _NAME_RE.match(text):
        return int(match.group(1))
    return None


@cache
def apple_gpu_capabilities(identifier: str | None) -> AppleGPUCapabilities:
    """Classify Apple GPU hardware capabilities without importing MLX or PyTorch."""
    gen = apple_gpu_generation(identifier)
    # M1 (g13) and M2 (g14) use static register allocation and lack Dynamic Caching
    # introduced with M3 (g15). Unknown GPUs also report dynamic_caching=False.
    return AppleGPUCapabilities(
        generation=gen,
        dynamic_caching=gen is not None and gen >= 3,
    )
